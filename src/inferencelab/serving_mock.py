"""CPU fixture and its private claim, health, and stop protocol."""

import asyncio
import json
import sys
from dataclasses import dataclass, field
from uuid import uuid4

from starlette.applications import Starlette
from starlette.datastructures import Headers
from starlette.requests import ClientDisconnect
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from .serving import (
    CANCEL, CHAT, CLAIM, CONTENT_TYPE, DONE, HEALTH, STOPPED, Rejection, Reply, Settings, read_chat, sse,
)
from .serving_core import Ticket


@dataclass(frozen=True)
class MockProfile:
    first: float = 0.025
    tail: float = 0.05
    # In-process test configuration. No caller-supplied fault selection.
    fault: str = ""
    stop_delay: float = 0.0


@dataclass
class Execution:
    ticket: Ticket | None
    stop: asyncio.Event = field(default_factory=asyncio.Event)
    stopped: asyncio.Event = field(default_factory=asyncio.Event)

    async def pause(self, duration):
        try:
            await asyncio.wait_for(self.stop.wait(), duration)
        except TimeoutError:
            if not self.stop.is_set():
                return
        raise Stopped


class Stopped(Exception):
    pass


class MockWorker:
    def __init__(self, settings, profile, capacity, version, generation):
        self.settings = settings
        self.profile = profile
        self.generation = generation or uuid4().hex
        self.managed = generation is not None
        self.capacity = capacity
        self.version = version
        self.session = None
        self.latest = {}
        self.executions = {}
        self.started = 0
        self.cancel_received = 0

    @property
    def active(self):
        return next(iter(self.executions.values()), None)

    def identity(self):
        return {
            "x-worker-generation": self.generation, "x-worker-session": self.session or "",
            "x-worker-model": self.settings.model, "x-worker-version": self.version,
            "x-worker-capacity": str(self.capacity),
        }

    async def health(self, request):
        return Response(status_code=503 if self.profile.fault == "unhealthy" else 204,
                        headers=self.identity())

    async def claim(self, request):
        session = request.headers.get("x-worker-session")
        generation = request.headers.get("x-worker-generation")
        if self.managed and generation != self.generation:
            return Response(status_code=409)
        if self.profile.fault == "unhealthy" or not session:
            return Response(status_code=503)
        if self.session == session:
            return Response(status_code=204, headers=self.identity())
        if self.active is not None or (self.managed and self.session is not None):
            return Response(status_code=503)
        # Fence previous holders, including any dispatch that arrives after this claim.
        self.session = session
        self.latest.clear()
        return Response(status_code=204, headers=self.identity())

    def ticket(self, headers):
        generation = headers.get("x-worker-generation")
        session = headers.get("x-worker-session")
        request_id = headers.get("x-request-id")
        try:
            sequence = int(headers.get("x-lease-sequence", "0"))
            slot = int(headers.get("x-worker-slot", "0"))
        except ValueError:
            return None
        if (generation == self.generation and session and session == self.session and sequence > 0
                and request_id and 0 <= slot < self.capacity):
            return Ticket(generation, session, sequence, request_id, slot=slot)
        return None

    async def cancel(self, request):
        ticket = self.ticket(request.headers)
        if ticket is None:
            return Response(status_code=409)
        self.cancel_received += 1
        active = self.executions.get(ticket.slot)
        latest = self.latest.get(ticket.slot)
        if active is not None:
            if active.ticket != ticket:
                return Response(status_code=409)
            active.stop.set()
            if self.profile.fault == "cancel_accepted":
                return Response(status_code=202, headers=ticket.headers())
            await active.stopped.wait()
        else:
            # Prevent a dispatch which has yet to arrive from starting.
            if latest is not None and ticket != latest and ticket.sequence <= latest.sequence:
                return Response(status_code=409)
            self.latest[ticket.slot] = ticket
        return Response(status_code=204, headers=ticket.headers())

    async def stopped(self, request):
        ticket = self.ticket(request.headers)
        if ticket is None:
            return Response(status_code=409)
        if self.latest.get(ticket.slot) == ticket and ticket.slot not in self.executions:
            return Response(status_code=204, headers=ticket.headers())
        return Response(status_code=202)

    def finish(self, slot, execution):
        if self.executions.get(slot) is execution:
            del self.executions[slot]
            execution.stopped.set()

    async def stream(self, reply, slot, execution):
        profile = self.profile
        if profile.fault == "status":
            await reply.error(500, "injected_status")
            return
        await reply.start(200, CONTENT_TYPE)
        if profile.fault == "oversize_first":
            await reply.body(b"data: " + b"x" * self.settings.max_frame)
        if profile.fault == "heartbeat_first":
            for _ in range(50):
                await reply.body(b": heartbeat\n\n")
                await execution.pause(profile.first)
        await execution.pause(profile.first)
        await reply.body(sse({"choices": [{"delta": {"content": "fixture"}}]}))
        if profile.fault == "heartbeat_tail":
            for _ in range(50):
                await reply.body(b": heartbeat\n\n")
                await execution.pause(profile.tail)
        if profile.fault == "eof":
            await reply.body(b"", final=True)
            return
        if profile.fault == "bad_after_content":
            await reply.body(b"data: {\n\n", final=True)
            return
        if profile.fault == "socket_drop":
            raise ConnectionError("injected incomplete HTTP chunked response")
        if profile.fault == "flood":
            burst = sse({"choices": [{"delta": {"content": "x" * (self.settings.max_frame // 2)}}]})
            for _ in range(16384):
                await reply.body(burst)
                if execution.stop.is_set():
                    raise Stopped
        await execution.pause(profile.tail)
        await reply.body(sse({"choices": [{"delta": {}, "finish_reason": "stop"}]}))
        if profile.fault != "missing_usage":
            counts = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            if profile.fault == "bad_usage":
                counts["total_tokens"] = 99
            await reply.body(sse({"choices": [], "usage": counts}))
        # This worker's DONE is positive completion proof. Do not emit it while executing.
        self.finish(slot, execution)
        if profile.fault == "duplicate_done":
            await reply.body(DONE)
        if profile.fault == "linger_after_done":
            await reply.body(DONE)
            await asyncio.sleep(profile.tail)
            await reply.body(b"", final=True)
        else:
            await reply.body(DONE, final=True)

    async def __call__(self, scope, receive, send):
        try:
            await read_chat(scope, receive, self.settings)
        except ClientDisconnect:
            return
        except Rejection as exc:
            await JSONResponse({"error": {"code": exc.code}}, status_code=exc.status)(scope, receive, send)
            return
        headers = Headers(scope=scope)
        ticket = self.ticket(headers)
        if self.managed or "x-worker-generation" in headers:
            latest = self.latest.get(ticket.slot) if ticket is not None else None
            if ticket is None or (latest is not None and ticket.sequence <= latest.sequence):
                await Response(status_code=409)(scope, receive, send)
                return
        request_id = ticket.request_id if ticket else uuid4().hex
        now = asyncio.get_running_loop().time()
        reply = Reply(send, request_id, now + self.settings.total, self.settings.write)
        slot = (ticket.slot if ticket is not None else
                next((index for index in range(self.capacity) if index not in self.executions), None))
        if slot is None or slot in self.executions:
            await reply.error(429, "busy")
            return
        if ticket is not None:
            self.latest[slot] = ticket
            reply.headers.extend((key.encode(), value.encode()) for key, value in ticket.headers().items()
                                 if key != "x-request-id")
        execution = Execution(ticket)
        self.executions[slot] = execution
        self.started += 1
        try:
            await self.stream(reply, slot, execution)
        except Stopped:
            if self.profile.stop_delay:
                await asyncio.sleep(self.profile.stop_delay)
            self.finish(slot, execution)
            await reply.body(b"", final=True, terminal=True)
        finally:
            self.finish(slot, execution)


def mock_app(settings=Settings(), profile=MockProfile(), *, capacity=1, version="1", generation=None):
    worker = MockWorker(settings, profile, capacity, version, generation)
    app = Starlette(routes=[
        Route(CHAT, worker, methods=["POST"]),
        Route(CLAIM, worker.claim, methods=["POST"]),
        Route(CANCEL, worker.cancel, methods=["POST"]),
        Route(HEALTH, worker.health, methods=["GET"]),
        Route(STOPPED, worker.stopped, methods=["GET"]),
    ])
    app.state.worker = worker
    return app


if __name__ == "__main__":
    # Only the managed pool uses this child entry point.
    import uvicorn

    config = json.loads(sys.argv[1])
    app = mock_app(Settings(**config["settings"]), MockProfile(**config["profile"]),
                   capacity=config["capacity"], version=config["version"], generation=config["generation"])
    uvicorn.run(app, host="127.0.0.1", port=config["port"], http="h11", ws="none",
                access_log=False, log_level="warning")
