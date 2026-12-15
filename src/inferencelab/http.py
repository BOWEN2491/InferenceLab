from contextlib import contextmanager, suppress
from dataclasses import replace
from threading import Event, Lock, Thread
from time import perf_counter_ns
from urllib.parse import urlsplit
from uuid import uuid4

from .engines import ParsedFinal
from .gate import CloudGate, NullGate
from .schema import (
    ConfigError, DependencyUnavailable, ErrorClass, GateRefused,
    ProtocolError, RequestResult, RequestSpec, StreamEvent,
)


class PerfCounterClock:
    now_ns = staticmethod(perf_counter_ns)


class FakeClock:
    def __init__(self, start_ns: int = 0):
        self._time = start_ns
        self._lock = Lock()

    def now_ns(self) -> int:
        with self._lock:
            return self._time

    def advance_ns(self, duration_ns: int) -> None:
        with self._lock:
            self._time += duration_ns

    def advance(self, seconds: float) -> None:
        self.advance_ns(round(seconds * 1_000_000_000))


class RequestFailure(Exception):
    def __init__(self, error_class: ErrorClass, detail: str):
        super().__init__(detail)
        self.error_class = error_class


class CancelToken(Event):
    cancel = Event.set
    cancelled = property(Event.is_set)


class _Watchdog:
    interval_s = 0.05

    def __init__(self, source, spec, result, gate, clock, cancel):
        self.source = source
        self.timeouts = spec.timeouts
        self.result = result
        self.gate = gate
        self.clock = clock
        self.cancel = cancel
        self.last_line = None
        self.failure = None
        self.stopped = Event()
        self._lock = Lock()
        self._closed = False
        self.thread = Thread(target=self._watch, name="inferencelab-watchdog")

    def close(self):
        """Thread-safe close must unblock a pending read."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self.source.close()

    def _timing_failure(self, now):
        start = self.result.t0_ns
        if start is None:
            return None
        if now - start >= self.timeouts.total_s * 1e9:
            return ErrorClass.TIMEOUT_TOTAL, "total deadline exceeded"
        # First-byte covers headers and, for streams, the first body line (vLLM sends headers
        # before prefill finishes, so headers alone are not progress).
        if self.last_line is None:
            if now - start >= self.timeouts.first_byte_s * 1e9:
                return ErrorClass.TIMEOUT_FIRST_BYTE, "first-byte deadline exceeded"
        if self.last_line is not None and now - self.last_line >= self.timeouts.stall_s * 1e9:
            return ErrorClass.TIMEOUT_STALL, "no stream lines arrived before stall deadline"
        if self.cancel is not None and self.cancel.cancelled:
            return ErrorClass.CANCELLED_USER, "cancel token was set"
        return None

    def _check_gate(self):
        try:
            evidence = self.gate.check_running()
        except Exception as exc:
            return ErrorClass.CANCELLED_GATE, str(exc)
        if evidence:
            self.result.gate_evidence["last_running"] = evidence
        return None

    def boundary(self, now, *, check_gate=False):
        failure = self._timing_failure(now)
        if failure is None and check_gate:
            failure = self._check_gate()
        if failure is not None:
            with self._lock:
                if self.failure is None:
                    self.failure = failure
        if self.failure is not None:
            raise RequestFailure(*self.failure)

    def _watch(self):
        while not self.stopped.wait(self.interval_s):
            try:
                self.boundary(self.clock.now_ns(), check_gate=True)
            except RequestFailure:
                with suppress(Exception):  # Preserve the initiating failure.
                    self.close()
                return


def _merge_usage(previous, incoming):
    if previous is None or incoming.source != previous.source:
        return incoming
    updates = {key: value for key, value in incoming.to_dict().items() if value is not None}
    return replace(previous, **updates)


def consume_stream(source, adapter, result, clock, watchdog, *, capture_events=True):
    terminal = False
    content_parts = []
    seq = 0
    try:
        for line in source.iter_lines():
            now = clock.now_ns()
            watchdog.boundary(now)
            watchdog.last_line = now
            if terminal:
                if adapter.framing == "ndjson" and line.strip():
                    if capture_events:
                        result.events.append(StreamEvent(seq + 1, now, "other", line))
                    raise ProtocolError("frame after Ollama done=true")
                continue
            try:
                parsed = adapter.parse_line(line)
            except ProtocolError:
                result.t_first_event_ns = now if result.t_first_event_ns is None else result.t_first_event_ns
                if capture_events:
                    result.events.append(StreamEvent(seq + 1, now, "error", line))
                raise
            for event in parsed:
                seq += 1
                if result.t_first_event_ns is None:
                    result.t_first_event_ns = now
                if capture_events:
                    result.events.append(StreamEvent(seq, now, event.kind, line, event.content,
                                                     event.usage, event.finish_reason))
                if event.kind == "error":
                    raise RequestFailure(ErrorClass.STREAM_SERVER_ERROR, event.error_detail or "stream error")
                if event.kind == "content" and event.content:
                    if result.t_first_content_ns is None:
                        result.t_first_content_ns = now
                    result.t_last_content_ns = now
                    content_parts.append(event.content)
                    count = event.usage.completion_tokens if event.usage else None
                    result.content_events.append((now, len(event.content), count))
                if event.usage is not None:
                    result.usage = _merge_usage(result.usage, event.usage)
                if event.finish_reason is not None:
                    result.finish_reason = event.finish_reason
                result.engine_reported.update(event.engine_reported)
                terminal |= adapter.is_terminal(event)
            if terminal and adapter.framing == "sse" and not getattr(source, "drain_sse", False):
                break
        watchdog.boundary(clock.now_ns())
        if not terminal:
            raise RequestFailure(ErrorClass.INCOMPLETE_STREAM, "stream ended before terminal event")
    finally:
        result.content_text = "".join(content_parts)


def record_failure(result, exc, *, running=False):
    if isinstance(exc, RequestFailure):
        kind = exc.error_class
    elif isinstance(exc, GateRefused):
        kind = ErrorClass.CANCELLED_GATE if running else ErrorClass.GATE_REFUSED
    elif isinstance(exc, (ConfigError, DependencyUnavailable)):
        kind = ErrorClass.CONFIG_ERROR
    elif isinstance(exc, OSError) and (running or result.t0_ns is None):
        kind = ErrorClass.CONNECT_ERROR
    else:
        kind = ErrorClass.PROTOCOL_ERROR
    result.error_class, result.error_detail = kind, str(exc)


def execute(source, adapter, spec, result, gate, clock, cancel=None, *, capture_events=True):
    """Open and consume one response under a single watchdog."""
    watchdog = _Watchdog(source, spec, result, gate, clock, cancel)
    try:
        watchdog.thread.start()
        result.t0_ns = clock.now_ns()
        watchdog.boundary(result.t0_ns)
        open_response = getattr(source, "open", None)
        if open_response is not None:
            result.http_status = open_response()
            now = clock.now_ns()
            watchdog.boundary(now)
            result.t_headers_ns = now
            if not 200 <= result.http_status < 300:
                raise RequestFailure(ErrorClass.HTTP_ERROR, f"HTTP {result.http_status}")
        if spec.stream:
            consume_stream(source, adapter, result, clock, watchdog, capture_events=capture_events)
        else:
            body = source.read()
            watchdog.boundary(clock.now_ns())
            final = adapter.parse_nonstream(body)
            if final.error_detail is not None:
                raise RequestFailure(ErrorClass.STREAM_SERVER_ERROR, final.error_detail)
            result.content_text, result.usage = final.content, final.usage
            result.finish_reason = final.finish_reason
            result.engine_reported.update(final.engine_reported)
        watchdog.boundary(clock.now_ns(), check_gate=True)
    except Exception as exc:
        record_failure(result, exc, running=True)
    finally:
        result.t_end_ns = clock.now_ns()
        watchdog.stopped.set()
        try:
            watchdog.close()
        except Exception as exc:
            if result.error_class == ErrorClass.OK:
                result.error_class, result.error_detail = ErrorClass.PROTOCOL_ERROR, str(exc)
        if watchdog.thread.ident is not None:
            watchdog.thread.join()
        if watchdog.failure is not None:
            result.error_class, result.error_detail = watchdog.failure
        if result.error_class == ErrorClass.CANCELLED_GATE:
            result.gate_evidence["running_refusal"] = result.error_detail
    return result


def _load_httpx():
    try:
        import httpx
    except ImportError as exc:
        raise DependencyUnavailable("httpx is required for HttpxTransport") from exc
    return httpx


class HttpxTransport:
    def __init__(self, base_url, transport=None, *, before_send=None):
        self._httpx = httpx = _load_httpx()
        self.is_mock = isinstance(transport, httpx.MockTransport)
        try:
            url = urlsplit(base_url)
            port = url.port
        except (TypeError, ValueError) as exc:
            raise ConfigError("invalid base URL") from exc
        if (url.scheme not in ("http", "https") or not url.hostname
            or url.username is not None or url.password is not None
            or url.query or url.fragment or port == 0):
            raise ConfigError("base URL must be an HTTP(S) URL without credentials, query, or fragment")
        if not self.is_mock and url.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise ConfigError("real HTTP transport requires a loopback base URL")
        self._network = None
        self.before_send = before_send
        self._client = httpx.Client(
            base_url=base_url, transport=transport,
            limits=httpx.Limits(max_connections=1, max_keepalive_connections=1),
            follow_redirects=False, trust_env=False,
        )

    def request(self, path, body, timeouts, *, method="POST"):
        if not path.startswith("/") or path.startswith("//"):
            raise ConfigError("request path must be relative to the configured host")
        timeout = self._httpx.Timeout(
            connect=min(timeouts.connect_s, timeouts.first_byte_s, timeouts.total_s),
            read=max(timeouts.first_byte_s, timeouts.stall_s),
            write=timeouts.total_s, pool=timeouts.connect_s,
        )
        return _HttpxSource(self, method, path, body, timeout)

    def close(self):
        self._client.close()
        self._network = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class _HttpxSource:
    # HTTP response framing must reach EOF before the pool can reuse the connection.
    drain_sse = True

    def __init__(self, transport, method, path, body, timeout):
        self._transport = transport
        self._response = None
        self._closed = False
        self._active = False
        self._lock = Lock()
        extensions = {} if transport.is_mock else {"trace": self._trace}
        kwargs = {} if body is None else {"json": body}
        self._context = transport._client.stream(method, path, timeout=timeout, extensions=extensions, **kwargs)
        self._seen_line = False

    def _trace(self, event, info):
        if event == "http11.send_request_headers.started" and self._transport.before_send is not None:
            self._transport.before_send()
        # Track the socket before response headers, including reused connections.
        with self._lock:
            if event == "connection.connect_tcp.started":
                self._transport._network = None
            elif event in ("connection.connect_tcp.complete", "connection.start_tls.complete"):
                self._transport._network = info["return_value"]
            closed = self._closed
            network = self._transport._network
        if closed:
            self._shutdown(network)
            if event in ("connection.connect_tcp.started", "connection.connect_tcp.complete",
                         "connection.start_tls.complete", "http11.send_request_headers.started"):
                raise RequestFailure(ErrorClass.CANCELLED_USER, "response source was closed")

    @staticmethod
    def _shutdown(network):
        if network is not None:
            from socket import SHUT_RDWR

            sock = network.get_extra_info("socket")
            if sock is not None:
                with suppress(OSError):
                    sock.shutdown(SHUT_RDWR)

    @contextmanager
    def _operation(self):
        httpx = self._transport._httpx
        with self._lock:
            if self._closed:
                raise RequestFailure(ErrorClass.CANCELLED_USER, "response source was closed")
            self._active = True
        try:
            yield
        except httpx.RequestError as exc:
            kinds = (
                ((httpx.ConnectTimeout, httpx.PoolTimeout), ErrorClass.TIMEOUT_CONNECT),
                (httpx.ConnectError, ErrorClass.CONNECT_ERROR),
                (httpx.ReadTimeout, ErrorClass.TIMEOUT_STALL if self._seen_line else ErrorClass.TIMEOUT_FIRST_BYTE),
                (httpx.TimeoutException, ErrorClass.TIMEOUT_TOTAL),
            )
            kind = next((kind for cls, kind in kinds if isinstance(exc, cls)), ErrorClass.PROTOCOL_ERROR)
            raise RequestFailure(kind, str(exc) or type(exc).__name__) from exc
        finally:
            with self._lock:
                self._active = False

    def open(self):
        if self._transport.before_send is not None:
            self._transport.before_send()
        with self._operation():
            response = self._context.__enter__()
            with self._lock:
                closed = self._closed
                if not closed:
                    self._response = response
                    if not self._transport.is_mock:
                        self._transport._network = response.extensions.get("network_stream")
            if closed:
                self._context.__exit__(None, None, None)
                raise RequestFailure(ErrorClass.CANCELLED_USER, "response source was closed")
        return response.status_code

    def iter_lines(self):
        lines = iter(self._response.iter_lines())
        while True:
            with self._operation():
                try:
                    line = next(lines)
                except StopIteration:
                    return
                self._seen_line = True
            yield line

    def read(self):
        with self._operation():
            return self._response.read()

    def close(self):
        with self._lock:
            self._closed = True
            response = self._response
            network = self._transport._network if self._active else None
        self._shutdown(network)
        if response is not None:
            self._context.__exit__(None, None, None)


class InferenceClient:
    def __init__(self, adapter, transport, gate, clock=None, *, capture_events=True):
        if isinstance(gate, NullGate) and not getattr(transport, "is_mock", False):
            raise ConfigError("NullGate requires a mock or fixture transport")
        self.adapter = adapter
        self.transport = transport
        self.gate = gate
        self.clock = clock if clock is not None else PerfCounterClock()
        self.capture_events = capture_events

    def fetch_text(self, path, body, timeouts, model, run_id, experiment_id):
        """Fetch a gated auxiliary response using the same persistent transport."""
        request_id = f"{run_id}-aux-{uuid4().hex}"
        if isinstance(self.gate, CloudGate):
            timeouts = self.gate.bound_timeouts(timeouts)
        spec = RequestSpec(run_id, request_id, experiment_id, "auxiliary", self.adapter.name,
                           model, [{"role": "user", "content": ""}], False, 1, None, False, 0,
                           None, timeouts, "warmup")
        self.gate.check_presend()
        result = RequestResult.from_spec(spec)
        with self.gate.register_active_client(request_id):
            self.gate.check_running()
            source = self.transport.request(path, body, timeouts, method="GET" if body is None else "POST")
            execute(source, _TextResponse(), spec, result, self.gate, self.clock)
        if result.error_class != ErrorClass.OK:
            raise RequestFailure(result.error_class, result.error_detail or "auxiliary HTTP request failed")
        return result.content_text

    def run(self, spec, cancel=None, *, require_model_load=False):
        result = RequestResult.from_spec(spec)
        if not spec.stream:
            result.unavailable.update({
                name: "non_stream_response"
                for name in ("first_event_ms", "ttfc_ms", "icl_ms", "itl_ms", "tpot_ms", "decode_rate_tps")
            })
        try:
            spec.validate()
            if spec.engine not in (self.adapter.name, "fixture"):
                raise ConfigError("request engine does not match adapter")
            evidence = self.gate.check_presend()
            if evidence:
                result.gate_evidence["presend"] = evidence
            if isinstance(self.gate, CloudGate):
                spec = replace(spec, timeouts=self.gate.bound_timeouts(spec.timeouts))
            if cancel is not None and cancel.cancelled:
                raise RequestFailure(ErrorClass.CANCELLED_USER, "cancel token was set")
            with self.gate.register_active_client(spec.request_id):
                if require_model_load:
                    result.gate_evidence["model_load"] = self.gate.check_model_load()
                elif callable(getattr(self.gate, "check_model_load", None)):
                    self.gate.check_running()
                source = self.transport.request(self.adapter.path(spec), self.adapter.build_body(spec), spec.timeouts)
                execute(source, self.adapter, spec, result, self.gate, self.clock, cancel,
                        capture_events=self.capture_events)
        except KeyboardInterrupt:
            if not isinstance(self.gate, CloudGate):
                raise
            self.gate.interrupted.set()
            result.error_class, result.error_detail = ErrorClass.CANCELLED_USER, "cloud run interrupted"
        except Exception as exc:
            record_failure(result, exc)
            if isinstance(exc, GateRefused):
                result.gate_evidence["presend_refusal"] = str(exc)
        return result


class _TextResponse:
    def parse_nonstream(self, body):
        return ParsedFinal(content=body.decode("utf-8"))
