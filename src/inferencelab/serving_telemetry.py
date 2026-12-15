"""Read-only observation of committed CPU serving facts.

Responsibilities and authority: epoch ordering, bounded retention and presentation.
Non-responsibilities: request handling, routing, process control and lease reconciliation.
Invariants: state comes from the ledger, wire values use an allowlist, and publication
never awaits a subscriber. An epoch scopes all cursor and pseudonymous identifiers.
"""

import asyncio
import json
import re
from collections import OrderedDict
from contextlib import suppress
from dataclasses import dataclass, field
from hashlib import blake2s
from secrets import token_bytes
from sys import getsizeof
from time import perf_counter
from uuid import uuid4

from starlette.responses import Response, StreamingResponse
from starlette.routing import Route

from .serving_core import POLICIES
from .serving_metrics import Metrics

SNAPSHOT = "/api/v1/telemetry/snapshot"
STREAM = "/api/v1/telemetry/stream"
METRICS = "/metrics"
NO_CACHE = {"cache-control": "no-store", "x-content-type-options": "nosniff"}
CURSOR = re.compile(r"([0-9a-f]{32}):([0-9]{1,18})")
HOST = re.compile(r"(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?", re.IGNORECASE)
MAX_EVENT_BYTES = 16 * 1024


@dataclass(eq=False)
class Subscriber:
    pending: asyncio.Queue
    closed: bool = False


def encoded(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode("ascii")


def sse_frame(kind, cursor, data):
    return f"id: {cursor}\nevent: {kind}\ndata: ".encode("ascii") + encoded(data) + b"\n\n"


class Telemetry:
    def __init__(self, core, *, entries=2048, byte_limit=4 * 1024**2, recent=200, queue=256,
                 subscribers=8, heartbeat=5.0, stale=15.0, write_timeout=2.0, clock=perf_counter):
        if not (1 <= entries <= 2048 and 1024 <= byte_limit <= 4 * 1024**2 and 1 <= recent <= 200
                and 1 <= queue <= 256 and 1 <= subscribers <= 8 and 0 < heartbeat < stale
                and 0 < write_timeout <= 5):
            raise ValueError("invalid telemetry bounds")
        self.core = core
        self.epoch = uuid4().hex
        self.key = token_bytes(16)
        self.clock = clock
        self.sequence = 0
        self.ring = OrderedDict()
        self.frame_bytes = 0
        self.entries = entries
        self.byte_limit = byte_limit
        self.recent = OrderedDict()
        self.pending_proof = OrderedDict()
        self.recent_limit = recent
        self.subscribers = set()
        self.subscriber_limit = subscribers
        self.queue_size = queue
        self.heartbeat = heartbeat
        self.stale = stale
        self.write_timeout = write_timeout
        self.last_pulse = clock()
        self.healthy = True
        self.metrics = Metrics()

    def alias(self, kind, value):
        if value is None:
            return None
        return blake2s(value.encode(), key=self.key, person=kind, digest_size=12).hexdigest()

    def request_id(self, request):
        return self.alias(b"request", request)

    def cursor(self, sequence=None):
        return f"{self.epoch}:{self.sequence if sequence is None else sequence}"

    @property
    def retained_bytes(self):
        return self.frame_bytes + getsizeof(self.ring)

    def ledger(self):
        core = self.core()
        workers = []
        leases = []
        totals = dict(slots=0, active=0, quarantined=0, eligible_free=0, ineligible_free=0)
        for name, worker in core.workers.items():
            eligible, active, quarantined = core.worker_counts(name)
            physical_free = worker.capacity - active - quarantined
            worker_id = self.alias(b"worker", name)
            generation = self.alias(b"gen", worker.generation)
            if worker.exited:
                state = "exited"
            elif worker.draining:
                state = "draining"
            elif worker.generation is None:
                state = "unqualified"
            else:
                state = "ready" if worker.healthy else "unhealthy"
            counts = dict(slots=worker.capacity, active=active, quarantined=quarantined,
                          eligible_free=eligible, ineligible_free=physical_free - eligible)
            for key, count in counts.items():
                totals[key] += count
            workers.append(dict(worker=worker_id, generation=generation, state=state, **counts))
            for lease in worker.leases.values():
                leases.append(dict(worker=worker_id, generation=generation, slot=lease.ticket.slot,
                                   request=self.request_id(lease.ticket.request_id),
                                   state=lease.state.name.lower()))
        return dict(revision=core.revision, capacity=totals, workers=workers, leases=leases,
                    queue=[self.request_id(request_id) for request_id in core.queue])

    def availability(self, ledger):
        active = bool(ledger["leases"] or ledger["queue"])
        freshness = "fresh" if self.healthy and self.clock() - self.last_pulse < self.stale else "stale"
        return dict(freshness=freshness, activity="active" if active else "idle")

    def snapshot(self, reason=None):
        ledger = self.ledger()
        return dict(epoch=self.epoch, sequence=self.sequence, published_at=self.clock(),
                    status=self.availability(ledger), ledger=ledger, recent=list(self.recent.values()),
                    resync_reason=reason)

    def _signal(self):
        for subscriber in self.subscribers:
            if subscriber.closed:
                continue
            try:
                subscriber.pending.put_nowait(None)
            except asyncio.QueueFull:
                subscriber.closed = True
                self.metrics.dropped["subscriber_overflow"] += 1
                self.metrics.resync["slow"] += 1

    def fault(self):
        self.healthy = False
        self.sequence += 1
        self.metrics.dropped["observer_fault"] += 1
        self._signal()

    def publish(self, kind, data):
        self.sequence += 1
        frame = sse_frame(kind, self.cursor(), dict(epoch=self.epoch, sequence=self.sequence,
                                                   published_at=self.clock(), **data))
        cost = getsizeof(frame) + getsizeof(self.sequence)
        if len(frame) > MAX_EVENT_BYTES or cost + getsizeof(OrderedDict()) + 128 > self.byte_limit:
            self.metrics.dropped["oversize"] += 1
        else:
            self.ring[self.sequence] = frame
            self.frame_bytes += cost
            while len(self.ring) > self.entries or self.retained_bytes > self.byte_limit:
                index, removed = self.ring.popitem(last=False)
                self.frame_bytes -= getsizeof(removed) + getsizeof(index)
                self.metrics.dropped["retention"] += 1
            if not self.ring:
                # OrderedDict can retain an oversized index allocation after eviction.
                self.ring = OrderedDict()
        self._signal()

    def _bounded(self, records, request, value):
        records[request] = value
        records.move_to_end(request)
        if len(records) > self.recent_limit:
            records.popitem(last=False)

    def _proof(self, key, evidence):
        if key in self.recent:
            self.recent[key] = self.recent[key] | {"execution_termination": evidence}
        else:
            self._bounded(self.pending_proof, key, evidence)

    def transition(self, core, kind, request, ticket, worker, detail):
        key = self.request_id(request.request_id if request is not None else ticket.request_id if ticket else None)
        data = {"ledger": self.ledger()}
        if key is not None:
            data["request"] = key
        if worker is not None:
            data["worker"] = self.alias(b"worker", worker)
        if kind == "route_committed":
            data["decision"] = {
                "policy": core.policy if core.policy in POLICIES else "other",
                "selected_worker": self.alias(b"worker", ticket.worker_id),
                "generation": self.alias(b"gen", ticket.generation), "slot": ticket.slot,
                "candidates": [{"worker": self.alias(b"worker", name), "score": [numerator, denominator]}
                               for name, numerator, denominator in request.observed_candidates],
            }
        if kind in ("route_committed", "queue_left"):
            self.metrics.histograms["queue_wait"].observe(detail)
        if kind == "generation_replaced":
            self.metrics.replacements += 1
            data["released_leases"] = [self.request_id(item.request_id) for item in detail]
        if kind == "generation_exited":
            data["execution_termination"] = "generation_exit_confirmed"
            data["affected_requests"] = [self.request_id(item.request_id) for item in detail]
            for affected in data["affected_requests"]:
                # A reserved slot is not evidence an execution started.
                if any(lease["request"] == affected and lease["state"] != "reserved"
                       for lease in data["ledger"]["leases"]):
                    self._proof(affected, "generation_exit_confirmed")
        if kind == "lease_stopped_and_released":
            self._proof(key, "worker_stop_confirmed")
            data["execution_termination"] = "worker_stop_confirmed"
        self.publish(kind, data)

    def first_content(self, request, delivered):
        self.publish("first_content", dict(request=self.request_id(request.request_id),
                                           delivered_at=delivered))

    def completed(self, request, status, timing):
        key = self.request_id(request.request_id)
        entered = timing["entered_at"]
        ended = timing.get("ended_at", self.clock())
        first = timing.get("first_delivered_at")
        outcome = request.outcome.name.lower()
        proof = self.pending_proof.pop(key, None)
        if "execution_completed_at" in timing:
            proof = "completion_confirmed"
        if proof is None:
            proof = "not_dispatched" if request.dispatched_at is None else "unconfirmed"
        usable_timing = ended >= entered and (first is None or entered <= first <= ended)
        record = dict(request=key, client_outcome=outcome, http_status=status, execution_termination=proof,
                      measurement_validity="valid" if usable_timing else "invalid",
                      ttfc_s=first - entered if usable_timing and first is not None else None,
                      e2e_s=ended - entered if usable_timing else None)
        self.metrics.outcomes[outcome] += 1
        self.metrics.histograms["gateway_e2e"].observe(record["e2e_s"])
        self.metrics.histograms["gateway_ttfc"].observe(record["ttfc_s"])
        self._bounded(self.recent, key, record)
        self.publish("request_completed", record)

    async def pulse(self):
        while True:
            await asyncio.sleep(self.heartbeat)
            try:
                ledger = self.ledger()
                self.last_pulse = self.clock()
                self.healthy = True
                self.publish("heartbeat", {"status": self.availability(ledger)})
            except Exception:
                self.fault()

    def subscribe(self):
        if len(self.subscribers) >= self.subscriber_limit:
            return None
        subscriber = Subscriber(asyncio.Queue(self.queue_size))
        self.subscribers.add(subscriber)
        return subscriber

    def initial_cursor(self, last_id):
        if last_id is None:
            return None, None
        match = CURSOR.fullmatch(last_id) if len(last_id) <= 51 else None
        if match is None:
            return None, "invalid"
        epoch, number = match.groups()
        index = int(number)
        if epoch != self.epoch:
            return None, "epoch"
        if index > self.sequence:
            return None, "future"
        if index + 1 < next(iter(self.ring), self.sequence + 1):
            return None, "expired"
        return index, None

    async def stream(self, subscriber, last_id):
        position, reason = self.initial_cursor(last_id)
        try:
            while not subscriber.closed:
                if position is None:
                    if reason is not None:
                        self.metrics.resync[reason] += 1
                    position = self.sequence
                    yield sse_frame("snapshot", self.cursor(position), self.snapshot(reason))
                while position < self.sequence and not subscriber.closed:
                    frame = self.ring.get(position + 1)
                    if frame is None:
                        reason = "gap" if position + 1 >= next(iter(self.ring), position + 1) else "expired"
                        position = None
                        break
                    position += 1
                    yield frame
                if position is not None and not subscriber.closed:
                    while not subscriber.pending.empty():
                        subscriber.pending.get_nowait()
                    await subscriber.pending.get()
        finally:
            self.subscribers.discard(subscriber)

    def prometheus(self):
        return self.metrics.render(self.ledger(), entries=len(self.ring), entry_limit=self.entries,
                                   size=self.retained_bytes, byte_limit=self.byte_limit)


class EventResponse(StreamingResponse):
    def __init__(self, telemetry, subscriber, cursor):
        self.telemetry = telemetry
        self.subscriber = subscriber
        super().__init__(telemetry.stream(subscriber, cursor), media_type="text/event-stream", headers=NO_CACHE)

    async def stream_response(self, send):
        async def bounded_send(message):
            async with asyncio.timeout(self.telemetry.write_timeout):
                await send(message)

        with suppress(TimeoutError):
            await super().stream_response(bounded_send)

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self.body_iterator.aclose()
            self.telemetry.subscribers.discard(self.subscriber)


def same_origin(request):
    host = request.headers.get("host", "")
    origin = request.headers.get("origin")
    return (request.client is not None and request.client.host == "127.0.0.1"
            and bool(HOST.fullmatch(host))
            and request.headers.get("sec-fetch-site") in (None, "same-origin", "none")
            and (origin is None or origin == f"http://{host}"))


def observation_routes(telemetry):
    async def snapshot(request):
        if not same_origin(request):
            return Response(status_code=403)
        return Response(encoded(telemetry.snapshot()), media_type="application/json", headers=NO_CACHE)

    async def stream(request):
        if not same_origin(request):
            return Response(status_code=403)
        if request.method == "HEAD":
            return Response(media_type="text/event-stream", headers=NO_CACHE)
        subscriber = telemetry.subscribe()
        if subscriber is None:
            return Response(status_code=503, headers=NO_CACHE | {"retry-after": "5"})
        return EventResponse(telemetry, subscriber, request.headers.get("last-event-id"))

    async def metrics(request):
        if not same_origin(request):
            return Response(status_code=403)
        return Response(telemetry.prometheus(), media_type="text/plain; version=0.0.4; charset=utf-8",
                        headers=NO_CACHE)

    return [Route(SNAPSHOT, snapshot), Route(STREAM, stream), Route(METRICS, metrics)]
