"""Loopback HTTP/SSE gateway and bounded data plane.

Responsibilities and authority: HTTP response, first delivered content and request timing.
Non-responsibilities: selecting capacity, settling leases without evidence, and publishing telemetry.
Invariant: optional observation cannot change HTTP handling or normal task cancellation.
"""

import asyncio
import json
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from math import isfinite
from time import perf_counter
from uuid import uuid4

import httpx
from starlette.applications import Starlette
from starlette.requests import ClientDisconnect, Request as HTTPRequest
from starlette.responses import JSONResponse
from starlette.routing import Route

from .engines import OpenAICompatAdapter, decode_object, token_count
from .schema import ProtocolError
from .serving_core import Control, Outcome, notify

CHAT = "/v1/chat/completions"
CLAIM = "/_worker/claim"
CANCEL = "/_worker/cancel"
HEALTH = "/_worker/health"
STOPPED = "/_worker/stopped"
DONE = b"data: [DONE]\n\n"
CONTENT_TYPE = "text/event-stream"


@dataclass(frozen=True)
class Settings:
    model: str = "c1-mock"
    max_body: int = 65536
    max_context_bytes: int = 32768
    max_tokens: int = 128
    max_frame: int = 8192
    total: float = 3.0
    connect: float = 0.5
    first_content: float = 1.0
    stall: float = 1.0
    write: float = 0.5
    cancel: float = 0.75

    def __post_init__(self):
        limits = (self.max_body, self.max_context_bytes, self.max_tokens, self.max_frame)
        if any(type(limit) is not int or limit <= 0 for limit in limits) or self.max_frame < 128:
            raise ValueError("invalid byte or token limit")
        times = (self.total, self.connect, self.first_content, self.stall, self.write, self.cancel)
        if not self.model or any(not isfinite(value) or value <= 0 for value in times):
            raise ValueError("invalid model or deadline")


class Rejection(Exception):
    def __init__(self, status, code):
        self.status = status
        self.code = code


class WriteFailed(Exception):
    def __init__(self, outcome):
        self.outcome = outcome


def sse(data):
    return b"data: " + json.dumps(data, separators=(",", ":")).encode("ascii") + b"\n\n"


def media_type(headers):
    return headers.get("content-type", "").split(";", 1)[0].strip().lower()


async def read_chat(scope, receive, settings):
    raw = bytearray()
    async for chunk in HTTPRequest(scope, receive).stream():
        if len(raw) + len(chunk) > settings.max_body:
            raise Rejection(413, "body_too_large")
        raw.extend(chunk)
    try:
        body = decode_object(raw.decode("utf-8"))
        if body.keys() != {"model", "messages", "stream", "max_tokens"}:
            raise ValueError
        if body["model"] != settings.model or body["stream"] is not True:
            raise ValueError
        tokens = body["max_tokens"]
        if type(tokens) is not int or tokens < 1:
            raise ValueError
        if tokens > settings.max_tokens:
            raise Rejection(413, "max_tokens_exceeded")
        messages = body["messages"]
        if not isinstance(messages, list) or not messages:
            raise ValueError
        context_bytes = 0
        for message in messages:
            if (not isinstance(message, dict) or message.keys() != {"role", "content"} or
                    message["role"] not in ("system", "user", "assistant") or
                    not isinstance(message["content"], str)):
                raise ValueError
            context_bytes += len(message["content"].encode("utf-8"))
        if context_bytes > settings.max_context_bytes:
            raise Rejection(413, "context_too_large")
    except (ProtocolError, ValueError) as exc:
        raise Rejection(400, "invalid_chat_request") from exc
    return bytes(raw)


class Frames:
    """Incrementally delimit the C1 SSE subset with a fixed per-frame byte limit."""

    def __init__(self, limit):
        self.limit = limit
        self.buffer = bytearray()
        self.line_start = 0

    def feed(self, chunk):
        offset = 0
        while offset < len(chunk):
            newline = chunk.find(b"\n", offset)
            end = len(chunk) if newline == -1 else newline + 1
            if len(self.buffer) + end - offset > self.limit:
                raise ProtocolError("upstream frame too large")
            self.buffer.extend(memoryview(chunk)[offset:end])
            offset = end
            if newline == -1:
                return
            line_size = len(self.buffer) - self.line_start
            if line_size == 1 or (line_size == 2 and self.buffer[-2] == 13):
                frame = bytes(self.buffer)
                self.buffer.clear()
                self.line_start = 0
                yield frame
            else:
                self.line_start = len(self.buffer)


class Stream:
    """Validate and hold finish and usage until the matching mock sends DONE."""

    adapter = OpenAICompatAdapter()

    def __init__(self):
        self.has_content = False
        self.finish = None
        self.usage = None
        self.done = False

    def accept(self, frame):
        if self.done:
            raise ProtocolError("frame after upstream DONE")
        lines = [line for line in frame.decode("utf-8").split("\n")
                 if line.rstrip("\r") and not line.startswith(":")]
        if not lines:
            return None
        if len(lines) != 1 or not lines[0].startswith("data:"):
            raise ProtocolError("invalid C1 SSE frame")
        line = lines[0].rstrip("\r")
        events = self.adapter.parse_line(line)
        kinds = [event.kind for event in events]
        if kinds == ["content"] and self.finish is None:
            self.has_content = True
            return frame
        if not self.has_content:
            raise ProtocolError("content required before terminal frames")
        if kinds == ["finish"] and self.finish is None and events[0].finish_reason:
            self.finish = frame
            return None
        if kinds == ["usage"] and self.finish is not None and self.usage is None:
            usage = events[0].usage
            raw = decode_object(line.partition(":")[2])
            total = token_count(raw["usage"].get("total_tokens"), "total_tokens")
            if (raw.get("choices") == [] and usage.prompt_tokens is not None and
                    usage.completion_tokens is not None and
                    total == usage.prompt_tokens + usage.completion_tokens):
                self.usage = frame
                return None
        if kinds == ["done"] and self.usage is not None:
            self.done = True
            return None
        raise ProtocolError("invalid C1 stream sequence")


class Reply:
    def __init__(self, send, request_id, deadline, write_timeout):
        self.send = send
        self.deadline = deadline
        self.write_timeout = write_timeout
        self.committed = False
        self.ended = False
        self.status = None
        self.headers = [(b"x-request-id", request_id.encode("ascii"))]

    async def write(self, message, *, terminal=False):
        now = asyncio.get_running_loop().time()
        limit = min(self.deadline, now + self.write_timeout)
        if now >= limit and not terminal:
            raise TimeoutError
        try:
            async with asyncio.timeout_at(limit):
                if message["type"] == "http.response.start":
                    self.committed = True
                elif not message["more_body"]:
                    self.ended = True
                await self.send(message)
                if message["type"] == "http.response.start":
                    self.status = message["status"]
        except TimeoutError as exc:
            raise WriteFailed(Outcome.TIMEOUT) from exc
        except OSError as exc:
            raise WriteFailed(Outcome.DISCONNECTED) from exc

    async def start(self, status, content_type, *, terminal=False):
        await self.write({"type": "http.response.start", "status": status,
                          "headers": self.headers + [(b"content-type", content_type.encode("ascii"))]},
                         terminal=terminal)

    async def body(self, body, *, final=False, terminal=False):
        await self.write({"type": "http.response.body", "body": body, "more_body": not final},
                         terminal=terminal)

    async def error(self, status, code):
        if self.ended:
            return
        if self.committed:
            await self.body(sse({"error": {"code": code}}), final=True, terminal=True)
        else:
            await self.start(status, "application/json", terminal=True)
            await self.body(json.dumps({"error": {"code": code}}).encode(), final=True, terminal=True)


def worker_client(url):
    parsed = httpx.URL(url)
    if (parsed.scheme != "http" or parsed.host != "127.0.0.1" or
            parsed.port is None or parsed.raw_path != b"/" or parsed.userinfo):
        raise ValueError("C1 requires an HTTP worker on 127.0.0.1 with an explicit port")
    return httpx.AsyncClient(
        base_url=parsed, timeout=None, follow_redirects=False, trust_env=False,
        transport=httpx.AsyncHTTPTransport(retries=0, trust_env=False),
    )


class Gateway:
    release_on_done = True

    def __init__(self, url, settings, trace, *, observe_state=None, telemetry=None):
        self.url = url
        self.settings = settings
        self.trace = trace
        self.observe_state = observe_state
        self.telemetry = telemetry
        self.core = Control(observer=telemetry)
        self.clients = {}
        self.cancels = set()
        self.relays = set()
        self.changed = asyncio.Event()

    def apply(self, event, *args, **kwargs):
        revision = self.core.revision
        result = event(*args, **kwargs)
        if self.core.revision != revision:
            previous = self.changed
            self.changed = asyncio.Event()
            previous.set()
            if self.observe_state is not None:
                _, active, isolated = self.core.counts
                self.observe_state({"changed_at": perf_counter(), "queue_depth": len(self.core.queue),
                                    "active": active, "isolated": isolated})
        return result

    @asynccontextmanager
    async def lifespan(self, app):
        self.core = Control(observer=self.telemetry)
        async with worker_client(self.url) as client:
            self.clients["default"] = client
            session = uuid4().hex
            with suppress(httpx.RequestError, TimeoutError):
                async with asyncio.timeout(self.settings.connect):
                    async with client.stream("POST", CLAIM, headers={"x-worker-session": session}) as reply:
                        generation = reply.headers.get("x-worker-generation", "")
                        if (reply.status_code == 204 and len(generation) == 32 and
                                all(char in "0123456789abcdef" for char in generation) and
                                reply.headers.get("x-worker-session") == session):
                            self.core.qualify(generation, session)
            try:
                yield
            finally:
                await asyncio.gather(*self.cancels)

    async def cancel(self, ticket):
        with suppress(httpx.RequestError, TimeoutError):
            async with asyncio.timeout(self.settings.cancel):
                async with self.clients[ticket.worker_id].stream("POST", CANCEL, headers=ticket.headers()) as reply:
                    if reply.status_code == 204 and self.matches(reply.headers, ticket):
                        self.apply(self.core.stopped, ticket)

    @staticmethod
    def matches(headers, ticket):
        return all(headers.get(key) == value for key, value in ticket.headers().items())

    def upstream_request(self, client, body, ticket, timeout):
        headers = ticket.headers() | {"accept-encoding": "identity", "content-type": "application/json"}
        return client.build_request("POST", CHAT, content=body, headers=headers, timeout=timeout)

    def stream_for(self, ticket, body):
        return Stream()

    def complete_execution(self, ticket, timing, stream):
        timing["execution_completed_at"] = perf_counter()
        self.apply(self.core.stopped, ticket)

    async def relay(self, body, request, reply, timing):
        now = asyncio.get_running_loop().time
        ticket = self.apply(self.core.dispatch, request, now())
        if ticket is None:
            raise Rejection(request.status or 503, "worker_unavailable" if request.status != 504 else "deadline")
        self.relays.add(ticket)
        settings = self.settings
        timing["dispatched_at"] = perf_counter()
        timing["worker_id"] = ticket.worker_id
        timing["worker_generation"] = ticket.generation
        first = min(request.deadline, request.dispatched_at + settings.first_content)
        connect = httpx.Timeout(None, connect=min(settings.connect, first - request.dispatched_at),
                                pool=min(settings.connect, first - request.dispatched_at))
        client = self.clients[ticket.worker_id]
        outbound = self.upstream_request(client, body, ticket, connect)
        async with asyncio.timeout_at(first):
            upstream = await client.send(outbound, stream=True)
        try:
            if (upstream.status_code != 200 or media_type(upstream.headers) != CONTENT_TYPE or
                    upstream.headers.get("content-encoding", "identity") != "identity" or
                    not self.matches(upstream.headers, ticket)):
                raise ProtocolError("unexpected upstream response")
            timing["upstream_headers_at"] = perf_counter()
            stream = self.stream_for(ticket, body)
            frames = Frames(settings.max_frame)
            source = upstream.aiter_raw()
            deadline = first
            while True:
                async with asyncio.timeout_at(deadline):
                    chunk = await anext(source, None)
                if now() >= deadline:
                    raise TimeoutError
                if chunk is None:
                    break
                for frame in frames.feed(chunk):
                    if now() >= deadline:
                        raise TimeoutError
                    content = stream.accept(frame)
                    if stream.done and self.release_on_done:
                        self.complete_execution(ticket, timing, stream)
                    if content is not None:
                        deadline = min(request.deadline, now() + settings.stall)
                        first_content = not reply.committed
                        if first_content:
                            timing["first_upstream_content_at"] = perf_counter()
                            await reply.start(200, CONTENT_TYPE)
                        await reply.body(content)
                        if first_content and self.telemetry is not None:
                            timing["first_delivered_at"] = perf_counter()
                            notify(self.telemetry, "first_content", request, timing["first_delivered_at"])
            if not stream.done or frames.buffer:
                raise ProtocolError("incomplete upstream stream")
            if not self.release_on_done:
                self.complete_execution(ticket, timing, stream)
            await reply.body(stream.finish)
            await reply.body(stream.usage)
            await reply.body(DONE, final=True)
            self.core.end(request, now(), Outcome.SUCCESS)
            timing["ended_at"] = perf_counter()
        finally:
            await upstream.aclose()

    async def respond(self, body, request, reply, timing):
        now = asyncio.get_running_loop().time
        if request.outcome is not None:
            return
        status = self.apply(self.core.admit, request, now())
        if request.queue_deadline is not None:
            queued_at = perf_counter()
            timing["queue_entered_at"] = queued_at
            while status is None and request.ticket is None and request.outcome is None:
                with suppress(TimeoutError):
                    async with asyncio.timeout_at(request.queue_deadline):
                        await self.changed.wait()
                status = self.apply(self.core.promote, request, now())
            timing["queue_left_at"] = perf_counter()
            timing["queue_wait_s"] = timing["queue_left_at"] - queued_at
        if request.outcome == Outcome.DISCONNECTED:
            return
        if status is not None:
            await reply.error(status, {429: "busy", 503: "worker_unavailable", 504: "deadline"}[status])
            return
        try:
            await self.relay(body, request, reply, timing)
        except Rejection as exc:
            await reply.error(exc.status, exc.code)
        except (httpx.TimeoutException, TimeoutError):
            self.end(request, Outcome.TIMEOUT)
            await reply.error(504, "deadline")
        except (httpx.RequestError, ProtocolError, UnicodeError):
            self.end(request, Outcome.FAILURE)
            await reply.error(502, "upstream_failure")

    def end(self, request, outcome):
        ticket = self.apply(self.core.end, request, asyncio.get_running_loop().time(), outcome)
        if ticket is not None:
            task = asyncio.create_task(self.cancel(ticket))
            self.cancels.add(task)
            task.add_done_callback(self.cancels.discard)

    async def connected(self, body, receive, request, reply, timing):
        async def disconnect():
            while (await receive())["type"] != "http.disconnect":
                pass
            self.end(request, Outcome.DISCONNECTED)

        watcher = asyncio.create_task(disconnect())
        response = asyncio.create_task(self.respond(body, request, reply, timing))
        try:
            await asyncio.wait((watcher, response), return_when=asyncio.FIRST_COMPLETED)
            if response.done():
                await response
        finally:
            for task in (watcher, response):
                if not task.done():
                    task.cancel()
            await asyncio.gather(watcher, response, return_exceptions=True)

    async def __call__(self, scope, receive, send):
        clock = asyncio.get_running_loop().time
        request = self.core.open(uuid4().hex, clock(), self.settings.total)
        reply = Reply(send, request.request_id, request.deadline, self.settings.write)
        timing = {"entered_at": perf_counter()}
        try:
            try:
                async with asyncio.timeout_at(request.deadline):
                    body = await read_chat(scope, receive, self.settings)
            except TimeoutError:
                self.end(request, Outcome.TIMEOUT)
                await reply.error(504, "deadline")
            except Rejection as exc:
                self.end(request, Outcome.FAILURE)
                await reply.error(exc.status, exc.code)
            else:
                await self.connected(body, receive, request, reply, timing)
        except ClientDisconnect:
            self.end(request, Outcome.DISCONNECTED)
        except asyncio.CancelledError:
            self.end(request, Outcome.DISCONNECTED)
            raise
        except WriteFailed as exc:
            timing["write_failed"] = True
            self.end(request, exc.outcome)
        finally:
            self.relays.discard(request.ticket)
            self.end(request, Outcome.FAILURE)
            if self.telemetry is not None:
                notify(self.telemetry, "completed", request, reply.status, timing)
            if self.trace is not None:
                self.trace({
                    "request_id": request.request_id, "outcome": request.outcome.name.lower(),
                    "dispatched_at": None, "ended_at": perf_counter(), **timing,
                })


def gateway_app(worker_url, settings=Settings(), *, trace=None):
    gateway = Gateway(worker_url, settings, trace)
    app = Starlette(routes=[Route(CHAT, gateway, methods=["POST"])], lifespan=gateway.lifespan)
    app.state.gateway = gateway
    return app
