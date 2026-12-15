"""Deterministic pool admission, FIFO routing and execution accounting.

Responsibilities and authority: commit queue, route, capacity, lease and generation facts.
Non-responsibilities: HTTP delivery, observation retention and publication.
Invariant: observation cannot change the ledger, routing choice or revision protocol.
"""

from collections import Counter
from dataclasses import dataclass, field
from enum import Enum, auto
from fractions import Fraction

POLICIES = ("round-robin", "least-occupancy", "token-aware")


def notify(observer, method, *args):
    """Isolate synchronous observation errors without catching cancellation."""
    try:
        getattr(observer, method)(*args)
    except Exception:
        try:
            observer.fault()
        except Exception:
            pass


@dataclass(frozen=True)
class Ticket:
    generation: str
    session: str
    sequence: int
    request_id: str
    worker_id: str = "default"
    slot: int = 0

    def headers(self):
        return {
            "x-worker-generation": self.generation,
            "x-worker-session": self.session,
            "x-lease-sequence": str(self.sequence),
            "x-worker-slot": str(self.slot),
            "x-request-id": self.request_id,
        }


class Outcome(Enum):
    SUCCESS = auto()
    FAILURE = auto()
    TIMEOUT = auto()
    DISCONNECTED = auto()
    REJECTED = auto()


class LeaseState(Enum):
    RESERVED = auto()
    DISPATCHED = auto()
    ISOLATED = auto()


@dataclass
class Request:
    request_id: str
    entered_at: float
    deadline: float
    outcome: Outcome | None = None
    ended_at: float | None = None
    dispatched_at: float | None = None
    ticket: Ticket | None = None
    queue_deadline: float | None = None
    status: int | None = None
    estimated_work: int = 1
    affinity_key: str | None = None
    affinity_selected: bool = False
    observed_queue_at: float | None = None
    observed_candidates: tuple = ()


@dataclass
class _Lease:
    ticket: Ticket
    state: LeaseState = LeaseState.RESERVED
    estimated_work: int = 1


@dataclass
class _Worker:
    capacity: int
    generation: str | None = None
    session: str | None = None
    healthy: bool = False
    draining: bool = False
    exited: bool = False
    leases: dict[int, _Lease] = field(default_factory=dict)


class Control:
    def __init__(self, capacities=None, *, model="c1-mock", version="1", queue_limit=0, queue_timeout=0.5,
                 policy="least-occupancy", observer=None):
        if policy not in POLICIES:
            raise ValueError("unknown routing policy")
        self.policy = policy
        self.model = model
        self.version = version
        self.workers = {name: _Worker(slots) for name, slots in
                        ({"default": 1} if capacities is None else capacities).items()}
        self.queue_limit = queue_limit
        self.queue_timeout = queue_timeout
        self.queue = {}
        self.revision = 0
        self.peak_queue = 0
        self._cursor = 0
        self._sequence = 0
        self.outcomes = Counter()
        self.cancellations = 0
        self.peak_active = 0
        self.peak_isolated = 0
        self.observer = observer

    def _observed(self, kind, *, request=None, ticket=None, worker=None, detail=None):
        notify(self.observer, "transition", self, kind, request, ticket, worker, detail)

    def qualify(self, generation, session, *, worker_id="default", model=None, version=None):
        """Install a claim, replacing leases only after a verified old-generation exit."""
        worker = self.workers[worker_id]
        if worker.generation is not None and (not worker.exited or generation == worker.generation):
            return False
        if (model, version) != (None, None) and (model, version) != (self.model, self.version):
            return False
        replaced = worker.generation is not None
        retired = tuple(lease.ticket for lease in worker.leases.values()) if self.observer is not None else ()
        worker.generation = generation
        worker.session = session
        worker.healthy = True
        worker.draining = worker.exited = False
        worker.leases.clear()
        self.revision += 1
        if self.observer is not None:
            self._observed("generation_replaced" if replaced else "worker_qualified",
                           worker=worker_id, detail=retired)
        return True

    def health(self, worker_id, generation, session, healthy):
        worker = self.workers[worker_id]
        if (generation, session) == (worker.generation, worker.session) and not worker.exited:
            if worker.healthy != healthy:
                worker.healthy = healthy
                self.revision += 1
                if self.observer is not None:
                    self._observed("worker_health", worker=worker_id)

    def drain(self, worker_id):
        worker = self.workers[worker_id]
        if not worker.draining:
            worker.draining = True
            self.revision += 1
            if self.observer is not None:
                self._observed("worker_draining", worker=worker_id)

    def exited(self, worker_id, generation):
        worker = self.workers[worker_id]
        if worker.generation == generation and not worker.exited:
            worker.exited = True
            worker.healthy = False
            self.revision += 1
            if self.observer is not None:
                self._observed("generation_exited", worker=worker_id,
                               detail=tuple(lease.ticket for lease in worker.leases.values()))

    def allow_replacement(self, worker_id):
        worker = self.workers[worker_id]
        if worker.generation is not None and not worker.exited:
            raise RuntimeError("replacement requires the previous generation to exit")
        worker.draining = False
        self.revision += 1
        if self.observer is not None:
            self._observed("replacement_allowed", worker=worker_id)

    def _eligible(self, worker):
        return worker.healthy and not worker.draining and not worker.exited

    def worker_counts(self, worker_id):
        worker = self.workers[worker_id]
        isolated = sum(lease.state == LeaseState.ISOLATED for lease in worker.leases.values())
        active = len(worker.leases) - isolated
        free = worker.capacity - active - isolated if self._eligible(worker) else 0
        return free, active, isolated

    @property
    def counts(self):
        totals = [self.worker_counts(worker_id) for worker_id in self.workers]
        return tuple(sum(column) for column in zip(*totals))

    def isolated(self, worker_id):
        return tuple(lease.ticket for lease in self.workers[worker_id].leases.values()
                     if lease.state == LeaseState.ISOLATED)

    def open(self, request_id, now, total):
        return Request(request_id, now, now + total)

    def admit(self, request, now):
        """Reserve, enqueue, or return a terminal HTTP status."""
        if request.outcome is not None or request.ticket is not None:
            raise RuntimeError("request already decided")
        if now >= request.deadline:
            return self._reject(request, now, 504)
        self._expire(now)
        if not self.queue and self._reserve(request, now):
            if self.observer is not None:
                self._observed("route_committed", request=request, ticket=request.ticket)
            return None
        if not self._viable():
            return self._reject(request, now, 503)
        if len(self.queue) >= self.queue_limit:
            return self._reject(request, now, 429)
        request.queue_deadline = min(request.deadline, now + self.queue_timeout)
        self.queue[request.request_id] = request
        self.peak_queue = max(self.peak_queue, len(self.queue))
        self.revision += 1
        if self.observer is not None:
            request.observed_queue_at = now
            self._observed("queue_entered", request=request)
        return None

    def promote(self, request, now):
        self._expire(now)
        if request.request_id not in self.queue:
            return request.status
        if not self._viable():
            return self._reject(request, now, 503)
        if next(iter(self.queue)) == request.request_id and self._reserve(request, now):
            del self.queue[request.request_id]
            self.revision += 1
            if self.observer is not None:
                self._observed("route_committed", request=request, ticket=request.ticket,
                               detail=now - request.observed_queue_at if request.observed_queue_at is not None else None)
        return None

    def _expire(self, now):
        for request in tuple(self.queue.values()):
            if now >= request.queue_deadline:
                self._reject(request, now, 504)

    def _reject(self, request, now, status):
        request.status = status
        self.end(request, now, Outcome.TIMEOUT if status == 504 else Outcome.REJECTED)
        return status

    def _viable(self):
        return any(self._eligible(worker) and self.worker_counts(worker_id)[2] < worker.capacity
                   for worker_id, worker in self.workers.items())

    def _choose(self, request, candidates, now):
        return min(candidates)

    def _reserve(self, request, now):
        ordered = tuple(self.workers)
        candidates = []
        for offset in range(len(ordered)):
            index = (self._cursor + offset) % len(ordered)
            worker_id = ordered[index]
            worker = self.workers[worker_id]
            if self._eligible(worker) and len(worker.leases) < worker.capacity:
                if self.policy == "round-robin":
                    score = 0
                elif self.policy == "token-aware":
                    score = Fraction(sum(lease.estimated_work for lease in worker.leases.values()), worker.capacity)
                else:
                    score = Fraction(len(worker.leases), worker.capacity)
                candidates.append((score, offset, index, worker_id))
        if not candidates:
            return False
        _, _, index, worker_id = self._choose(request, candidates, now)
        worker = self.workers[worker_id]
        slot = next(slot for slot in range(worker.capacity) if slot not in worker.leases)
        self._sequence += 1
        request.ticket = Ticket(worker.generation, worker.session, self._sequence, request.request_id, worker_id, slot)
        worker.leases[slot] = _Lease(request.ticket, estimated_work=request.estimated_work)
        self._cursor = (index + 1) % len(ordered)
        self.peak_active = max(self.peak_active, self.counts[1])
        self.revision += 1
        if self.observer is not None:
            request.observed_candidates = tuple(
                (name, score.numerator, score.denominator) for score, _, _, name in candidates
            )
        return True

    def _lease(self, ticket):
        worker = self.workers.get(ticket.worker_id) if ticket is not None else None
        lease = worker.leases.get(ticket.slot) if worker is not None else None
        if lease is not None and lease.ticket == ticket:
            return lease
        return None

    def dispatch(self, request, now):
        """Return the dispatch ticket exactly once, after reservation."""
        if request.outcome is not None:
            return None
        lease = self._lease(request.ticket)
        if request.ticket is None or (lease is not None and lease.state != LeaseState.RESERVED):
            return None
        deadline = request.deadline if request.queue_deadline is None else request.queue_deadline
        if now >= deadline:
            self._reject(request, now, 504)
            return None
        if lease is None or not self._eligible(self.workers[lease.ticket.worker_id]):
            self._reject(request, now, 503)
            return None
        lease.state = LeaseState.DISPATCHED
        request.dispatched_at = now
        if self.observer is not None:
            self._observed("lease_dispatched", request=request, ticket=lease.ticket)
        return lease.ticket

    def end(self, request, now, outcome):
        """Record the client terminal once and return any required cancel command."""
        if request.outcome is not None:
            return None
        request.outcome = outcome
        request.ended_at = now
        self.outcomes[outcome] += 1
        dequeued = self.queue.pop(request.request_id, None) is not None
        if dequeued:
            self.revision += 1
        lease = self._lease(request.ticket)
        if lease is None:
            if self.observer is not None and dequeued:
                self._observed("queue_left", request=request,
                               detail=now - request.observed_queue_at if request.observed_queue_at is not None else None)
            return None
        if lease.state == LeaseState.RESERVED:
            self._release(lease)
            if self.observer is not None:
                self._observed("reservation_released", request=request, ticket=lease.ticket)
        elif lease.state == LeaseState.DISPATCHED:
            lease.state = LeaseState.ISOLATED
            self.revision += 1
            self.peak_isolated = max(self.peak_isolated, self.counts[2])
            self.cancellations += 1
            if self.observer is not None:
                self._observed("lease_quarantined", request=request, ticket=lease.ticket)
            return lease.ticket
        return None

    def stopped(self, ticket):
        """Consume positive proof of execution completion or stop."""
        lease = self._lease(ticket)
        if lease is None or lease.state == LeaseState.RESERVED:
            return False
        self._release(lease)
        if self.observer is not None:
            self._observed("lease_stopped_and_released", ticket=ticket)
        return True

    def _release(self, lease):
        del self.workers[lease.ticket.worker_id].leases[lease.ticket.slot]
        self.revision += 1
