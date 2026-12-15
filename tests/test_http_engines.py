import json
import unittest
from dataclasses import replace
from threading import Event, Thread
from time import monotonic
from unittest.mock import Mock

import httpx
import pytest

from inferencelab.analysis import request_metrics
from inferencelab.engines import OllamaAdapter, OpenAICompatAdapter, parse_tokenize, tokenize_request
from inferencelab.gate import NullGate
from inferencelab.http import CancelToken, FakeClock, HttpxTransport, InferenceClient
from inferencelab.schema import ConfigError, ErrorClass, GateRefused, ProtocolError, RequestSpec, Timeouts


def make_spec(engine="vllm", **kwargs):
    spec = RequestSpec(
        "run", "request", "E02", "workload", engine, "model", [{"role": "user", "content": "text"}],
        True, 16, None, False, 0, 42, Timeouts(0.05, 0.15, 0.15, 0.5), "measured",
    )
    return replace(spec, **kwargs)


def sse(delta=None, *, usage=None, reason=None):
    chunk = {"choices": [] if delta is None else [{"delta": delta, "finish_reason": reason}]}
    if usage is not None:
        chunk["usage"] = usage
    return "data: " + json.dumps(chunk)


def fake_source(lines=(), *, status=200, clock=None, body=b""):
    def stream():
        for line in lines:
            if clock:
                clock.advance(.01)
            yield line

    source = Mock(drain_sse=False)
    source.open.return_value = status
    source.read.return_value = body
    source.iter_lines.side_effect = stream
    return source


def fake_transport(source):
    transport = Mock(is_mock=True)
    transport.request.return_value = source
    return transport


class AdapterAndClientTests(unittest.TestCase):
    def run_fake(self, source, spec=None, adapter=None, *, clock=None, capture=True):
        return InferenceClient(adapter or OpenAICompatAdapter(), fake_transport(source), NullGate(),
                               clock, capture_events=capture).run(spec or make_spec())

    def test_openai_build_and_tokenize(self):
        adapter = OpenAICompatAdapter()
        spec = make_spec(min_tokens=16, ignore_eos=True, extra={"continuous_usage_stats": False})
        body = adapter.build_body(spec)
        self.assertEqual(adapter.path(spec), "/v1/chat/completions")
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(body["min_tokens"], 16)
        self.assertTrue(body["ignore_eos"])
        self.assertEqual(body["stream_options"], {"include_usage": True, "continuous_usage_stats": False})
        self.assertNotIn("min_tokens", adapter.build_body(make_spec()))
        self.assertNotIn("stream_options", adapter.build_body(replace(spec, stream=False)))
        path, token_body = tokenize_request(spec.model, spec.messages)
        self.assertEqual(path, "/tokenize")
        self.assertTrue(token_body["add_generation_prompt"])
        self.assertEqual(parse_tokenize(b'{"tokens":[10,20],"count":2}'), ([10, 20], 2))
        with self.assertRaises(ProtocolError):
            parse_tokenize(b'{"tokens":[10,20],"count":1}')

    def test_sse_visible_content_usage_and_metrics(self):
        usage = {"prompt_tokens": 25, "completion_tokens": 6, "prompt_tokens_details": {"cached_tokens": 16}}
        chunks = [sse({"content": text}, usage={"completion_tokens": n})
                  for text, n in zip(["A", "B", "CD", "E", "F"], [1, 2, 4, 5, 6])]
        lines = [": preserved  ", "", "id: 17", "event: message", "retry: 50", sse({"role": "assistant"}),
                 sse({"content": ""}), sse({"reasoning_content": ""}), sse({"reasoning": ""}), *chunks,
                 sse({}, reason="length"), sse(usage=usage), "data: [DONE]", ""]
        clock = FakeClock()
        source = fake_source(lines, clock=clock)
        result = self.run_fake(source, clock=clock)
        source.close.assert_called_once()
        assert result.error_class == "OK" and result.content_text == "ABCDEF"
        assert result.content_events[2] == (120_000_000, 2, 4)
        assert result.usage.cached_tokens == 16 and result.finish_reason == "length"
        assert result.events[0].raw == lines[0] and result.events[-1].kind == "done"
        assert [e.raw for e in result.events if e.kind == "content"] == chunks
        assert sum(e.kind == "other" for e in result.events) == 6
        m = request_metrics(result)
        assert (m["first_event_ms"], m["ttfc_ms"], m["e2e_ms"]) == (10, 100, 170)
        assert m["icl_ms"] == [10] * 4 and m["single_token_chunk_icl_ms"] == [10, 10]
        assert m["itl_ms"] is m["strict_ttft_ms"] is None and m["multi_token_chunks"] == 1
        assert m["tpot_ms"] == 8 and m["decode_rate_tps"] == 125
        assert m["output_rate_tps"] == pytest.approx(6 / .17)

    def test_sse_failures_and_missing_usage(self):
        for lines, expected in (
            (["data: {broken"], ErrorClass.PROTOCOL_ERROR),
            (['data: {"error":{"message":"failure"}}'], ErrorClass.STREAM_SERVER_ERROR),
            ([sse({"content": "fine"})], ErrorClass.INCOMPLETE_STREAM),
        ):
            with self.subTest(expected=expected):
                source = fake_source(lines)
                result = self.run_fake(source)
                self.assertEqual(result.error_class, expected)
                source.close.assert_called_once()
                self.assertEqual(result.events[0].raw, lines[0])
        result = self.run_fake(fake_source([sse({"content": "fine"}), "data: [DONE]"]), capture=False)
        self.assertIsNone(result.usage)
        assert not result.events and result.content_text == "fine" and result.t_first_content_ns is not None
        metrics = request_metrics(result)
        self.assertIsNone(metrics["itl_ms"])
        self.assertEqual(metrics["unavailable"]["itl_ms"], "no_per_token_arrival_evidence")
        self.assertEqual(metrics["unavailable"]["single_token_chunk_icl_ms"], "no_per_chunk_token_counts")
        self.assertIsNone(metrics["tpot_ms"])
        self.assertEqual(metrics["unavailable"]["tpot_ms"], "no_engine_completion_tokens")
        self.assertIsNone(metrics["output_rate_tps"])

    def test_ollama_frames_and_namespaced_timers(self):
        adapter = OllamaAdapter()
        spec = make_spec("ollama")
        body = adapter.build_body(spec)
        self.assertEqual(adapter.path(spec), "/api/chat")
        self.assertFalse(body["think"])
        self.assertEqual(body["options"]["num_ctx"], 4096)
        terminal = '{"done":true,"done_reason":"stop","prompt_eval_count":11,"eval_count":2,"eval_duration":123456}'
        normal = ['{"message":{"thinking":"secret","content":""},"done":false}',
                  '{"message":{"content":"A"}}', '{"message":{"content":"B"}}', terminal]
        clock = FakeClock()
        result = self.run_fake(fake_source(normal, clock=clock), spec, adapter, clock=clock)
        self.assertEqual(result.content_text, "AB")
        self.assertEqual(result.events[0].kind, "reasoning")
        self.assertEqual(result.usage.source, "ollama_final_counts")
        self.assertIsNone(result.usage.cached_tokens)
        self.assertEqual(result.engine_reported["ollama"]["eval_duration"], 123456)
        self.assertEqual(request_metrics(result)["tpot_ms"], 10.0)
        self.assertIsNone(request_metrics(result)["itl_ms"])
        for lines, expected in (
            (normal + ['{"message":{"content":"after"}}'], ErrorClass.PROTOCOL_ERROR),
            (["definitely not JSON"], ErrorClass.PROTOCOL_ERROR),
            (['{"error":"failed"}'], ErrorClass.STREAM_SERVER_ERROR),
            (normal[:-1], ErrorClass.INCOMPLETE_STREAM),
        ):
            with self.subTest(expected=expected):
                self.assertEqual(self.run_fake(fake_source(lines), spec, adapter).error_class, expected)

    def test_nonstream_records_headers_and_end(self):
        body = b'{"choices":[{"message":{"content":"text"},"finish_reason":"stop"}],"usage":{"completion_tokens":3}}'
        result = self.run_fake(fake_source(body=body), make_spec(stream=False))
        self.assertEqual(result.content_text, "text")
        self.assertEqual(result.usage.completion_tokens, 3)
        self.assertIsNone(result.usage.prompt_tokens)
        self.assertIsNone(result.t_first_event_ns)
        self.assertIsNone(result.t_first_content_ns)
        self.assertIsNotNone(result.t_headers_ns)
        self.assertIsNotNone(result.t_end_ns)
        self.assertEqual(result.unavailable["ttfc_ms"], "non_stream_response")
        result = self.run_fake(fake_source(body=b'{"done":true,"message":{"content":"x"}}'),
                               make_spec("ollama", stream=False), OllamaAdapter())
        self.assertEqual(result.content_text, "x")
        self.assertIsNone(result.usage.completion_tokens)

    def test_refusal_invalid_spec_and_no_retry(self):
        source = fake_source(status=503)
        client = InferenceClient(OpenAICompatAdapter(), fake_transport(source), NullGate())
        for spec in (make_spec(messages=[]), make_spec(min_tokens=17), make_spec(max_tokens=0),
                     make_spec("unknown"), make_spec("ollama", ignore_eos=True), make_spec(stream="yes")):
            assert client.run(spec).error_class == "CONFIG_ERROR"
        result = client.run(make_spec())
        assert result.error_class == "HTTP_ERROR" and result.http_status == 503
        source.close.assert_called_once()
        client.gate.check_presend = Mock(side_effect=GateRefused("denied"))
        result = client.run(make_spec())
        assert result.error_class == "GATE_REFUSED" and result.t0_ns is None
        assert result.gate_evidence["presend_refusal"] == "denied"
        client.transport.request.assert_called_once()
        with pytest.raises(ConfigError):
            InferenceClient(client.adapter, Mock(is_mock=False), NullGate())


@pytest.mark.parametrize("stage,error", [
    ("open", "TIMEOUT_FIRST_BYTE"), ("headers", "TIMEOUT_FIRST_BYTE"), ("no-open", "TIMEOUT_FIRST_BYTE"),
    ("total", "TIMEOUT_TOTAL"), ("stall", "TIMEOUT_STALL"), ("gate", "CANCELLED_GATE"),
    ("cancel", "CANCELLED_USER"), ("done", "OK"),
])
def test_blocked_read(stage, error):
    closed, blocked, token = Event(), Event(), CancelToken()
    source = fake_source()
    source.close.side_effect = closed.set

    def block():
        blocked.set()
        if stage == "cancel":
            token.cancel()
        assert closed.wait(2)

    def lines():
        if stage in ("stall", "gate"):
            yield sse({"content": "partial"})
        if stage == "done":
            yield "data: [DONE]"
        block()

    class Gate(NullGate):
        def check_running(self):
            if stage == "gate" and blocked.is_set():
                raise GateRefused("monitor tripped")

    source.iter_lines.side_effect = lines
    if stage == "open":
        source.open.side_effect = block
    if stage == "no-open":
        source.open = None
    # Total wins when both deadlines expire. Headers alone do not end the first-byte deadline.
    total = .15 if stage == "total" else .8
    client = InferenceClient(OpenAICompatAdapter(), fake_transport(source), Gate())
    start = monotonic()
    result = client.run(make_spec(timeouts=Timeouts(.05, .15, .1, total)), token)
    assert monotonic() - start < 1.5 and result.t_end_ns is not None
    source.close.assert_called_once()
    assert result.error_class == error and blocked.is_set() == (stage != "done")
    assert (result.t_headers_ns is None) == (stage in ("open", "no-open"))
    if stage == "gate":
        assert result.gate_evidence["running_refusal"] == "monitor tripped" and result.content_text == "partial"


class HttpxTransportTests(unittest.TestCase):
    def test_mock_stream_uses_persistent_client(self):
        seen = []

        def handler(request):
            seen.append(request)
            return httpx.Response(200, content=b'data: {"choices":[{"delta":{"content":"text"}}]}\n\ndata: [DONE]\n\n')

        with HttpxTransport("https://offline.invalid", transport=httpx.MockTransport(handler)) as transport:
            client = InferenceClient(OpenAICompatAdapter(), transport, NullGate())
            persistent = transport._client
            for _ in range(2):
                self.assertEqual(client.run(make_spec()).content_text, "text")
                self.assertIs(transport._client, persistent)
            self.assertEqual(len(seen), 2)
            self.assertEqual(seen[0].url.path, "/v1/chat/completions")
            self.assertFalse(persistent.is_closed)
        self.assertTrue(persistent.is_closed)

    def test_mock_closes_response_on_cancel(self):
        closed, token = Event(), CancelToken()

        class Stream(httpx.SyncByteStream):
            calls = 0

            def __iter__(self):
                yield b": heartbeat\n\n"
                token.cancel()
                assert closed.wait(2)

            def close(self):
                self.calls += 1
                closed.set()

        stream = Stream()
        mock = httpx.MockTransport(lambda _: httpx.Response(200, stream=stream))
        with HttpxTransport("http://fixture.invalid", transport=mock) as transport:
            result = InferenceClient(OpenAICompatAdapter(), transport, NullGate()).run(make_spec(), token)
        assert result.error_class == "CANCELLED_USER" and closed.is_set() and stream.calls == 1


@pytest.mark.parametrize("failure,error", [
    (httpx.ConnectError, "CONNECT_ERROR"), (httpx.ConnectTimeout, "TIMEOUT_CONNECT"),
    (httpx.ReadTimeout, "TIMEOUT_FIRST_BYTE"), (httpx.RemoteProtocolError, "PROTOCOL_ERROR"),
])
def test_transport_error(failure, error):
    handler = Mock(side_effect=failure("synthetic"))
    with HttpxTransport("http://localhost", httpx.MockTransport(handler)) as transport:
        assert InferenceClient(OpenAICompatAdapter(), transport, NullGate()).run(make_spec()).error_class == error
    handler.assert_called_once()


@pytest.mark.parametrize("adapter,line", [
    (OpenAICompatAdapter(), 'data: {"choices":[{"delta":{"reasoning_content":"thought"}}]}'),
    (OllamaAdapter(), '{"message":{"thinking":"thought"}}'),
])
def test_reasoning_is_not_visible_content(adapter, line):
    event, = adapter.parse_line(line)
    assert event.kind == "reasoning"


def test_loopback_stalled_stream(tmp_path):
    from datetime import UTC, datetime, timedelta
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from inferencelab.gate import CloudGate

    sent, release = Event(), Event()
    token = CancelToken()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            self.wfile.write((sse({"content": "partial"}) + "\n\n").encode())
            self.wfile.flush()
            sent.set()
            release.wait(6)

    class Gate(CloudGate):
        def check_running(self):
            if sent.is_set():
                token.cancel()
            return super().check_running()

    gate = Gate(datetime.now(UTC) + timedelta(seconds=20), tmp_path / "STOP")
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            with HttpxTransport(f"http://127.0.0.1:{server.server_port}") as transport:
                client = InferenceClient(OpenAICompatAdapter(), transport, gate)
                start = monotonic()
                result = client.run(make_spec(timeouts=Timeouts(2, 5, 5, 10)), token)
                assert monotonic() - start < 2
                assert sent.is_set() and result.error_class == ErrorClass.CANCELLED_USER
        finally:
            release.set()
            server.shutdown()
            thread.join()
