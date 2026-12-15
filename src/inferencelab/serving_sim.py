"""Simulate the C3 steady CPU fixture using the production admission core."""

import heapq
import random
from dataclasses import dataclass

from .serving_core import Control, Outcome


@dataclass(frozen=True)
class Service:
    ingress: float
    first: float
    release: float
    terminal: float


def calibrate(run):
    """Keep correlated ingress, first content, lease release and terminal observations together."""
    if run["plan"]["role"] != "calibration":
        raise ValueError("only calibration arrivals can fit the service model")
    measured = next(window for window in run["plan"]["windows"] if window["name"] == "steady")
    traces = {trace["request_id"]: trace for trace in run["gateway_traces"]}
    samples = []
    for row in run["requests"]:
        if not (measured["start_s"] - 1e-7 <= row["planned_at"] < measured["end_s"] - 1e-7
                and row["result"] == "success"):
            continue
        trace = traces.get(row["request_id"], {})
        if any(trace.get(key) is None for key in ("entered_at", "dispatched_at", "execution_completed_at")):
            continue
        dispatch = trace["dispatched_at"]
        first = row["first_content_at"] - dispatch
        release = trace["execution_completed_at"] - dispatch
        terminal = row["ended_at"] - dispatch
        if 0 <= first <= terminal and 0 < release <= terminal:
            samples.append(Service(max(0, trace["entered_at"] - row["planned_at"]), first, release, terminal))
    if not samples:
        raise ValueError("no matched successful CPU traces; held-out validation requires calibration evidence")
    return tuple(samples)


class Simulation:
    def __init__(self, plan, samples, settings, limits, seed):
        self.plan = plan
        self.settings = settings
        self.seed = seed
        self.core = Control(limits["capacity"], model=settings["model"], queue_limit=limits["queue_limit"],
                            queue_timeout=limits["queue_timeout"])
        for worker in limits["capacity"]:
            self.core.qualify(worker, worker, worker_id=worker)
        randomizer = random.Random(seed)
        self.samples = [randomizer.choice(samples) for _ in plan["offsets_s"]]
        self.events, self.rows, self.traces, self.requests, self.states = [], [], [], {}, []
        for index, (planned, sample) in enumerate(zip(plan["offsets_s"], self.samples, strict=True)):
            arrival = planned + sample.ingress
            self.rows.append({"arrival": index, "request_id": str(index), "planned_at": planned,
                              "launched_at": planned, "sent_at": arrival, "first_content_at": None,
                              "ended_at": None, "status": None, "result": None})
            self.traces.append({"request_id": str(index), "entered_at": arrival, "dispatched_at": None})
            self._schedule(arrival, "arrival", index)

    def _schedule(self, when, event, index):
        priority = {"release": 0, "terminal": 1, "queue_deadline": 2, "arrival": 3}[event]
        heapq.heappush(self.events, (when, priority, index, event))

    def _leave_queue(self, index, now):
        trace = self.traces[index]
        if "queue_entered_at" in trace:
            trace.update(queue_left_at=now, queue_wait_s=now - trace["queue_entered_at"])

    def _reject(self, index, now, status):
        row = self.rows[index]
        if row["ended_at"] is not None:
            return
        self._leave_queue(index, now)
        row.update(status=status, ended_at=now, result="error" if status == 504 else "rejected")
        self.traces[index].update(ended_at=now, outcome="timeout" if status == 504 else "rejected")

    def _dispatch(self, index, now):
        self._leave_queue(index, now)
        request = self.requests[index]
        ticket = self.core.dispatch(request, now)
        if ticket is None:
            self._reject(index, now, request.status)
            return
        self.traces[index].update(dispatched_at=now, worker_id=ticket.worker_id)
        sample = self.samples[index]
        if now + sample.first < request.deadline:
            self.rows[index]["first_content_at"] = now + sample.first
        self._schedule(now + sample.release, "release", index)
        self._schedule(min(request.deadline, now + sample.terminal), "terminal", index)

    def _arrive(self, index, now):
        request = self.core.open(str(index), now, self.settings["total"])
        self.requests[index] = request
        status = self.core.admit(request, now)
        if status is not None:
            self._reject(index, now, status)
        elif request.ticket is not None:
            self._dispatch(index, now)
        else:
            self.traces[index]["queue_entered_at"] = now
            self._schedule(request.queue_deadline, "queue_deadline", index)

    def _terminal(self, index, now):
        row = self.rows[index]
        request = self.requests[index]
        success = now < request.deadline
        status = 200 if row["first_content_at"] is not None else 504
        row.update(status=status, ended_at=now, result="success" if success else "error")
        outcome = Outcome.SUCCESS if success else Outcome.TIMEOUT
        self.core.end(request, now, outcome)
        self.traces[index].update(ended_at=now, outcome=outcome.name.lower())

    def _promote(self, now):
        while self.core.queue:
            request = next(iter(self.core.queue.values()))
            index = int(request.request_id)
            status = self.core.promote(request, now)
            if status is not None:
                self._reject(index, now, status)
            elif request.ticket is not None:
                self._dispatch(index, now)
            else:
                return

    def _record_state(self, now):
        _, active, isolated = self.core.counts
        self.states.append({"changed_at": now, "queue_depth": len(self.core.queue),
                            "active": active, "isolated": isolated})

    def run(self):
        self._record_state(0)
        while self.events:
            now, _, index, event = heapq.heappop(self.events)
            if event == "arrival":
                self._arrive(index, now)
            elif event == "release":
                self.traces[index]["execution_completed_at"] = now
                self.core.stopped(self.requests[index].ticket)
            elif event == "terminal":
                self._terminal(index, now)
            elif self.requests[index].ticket is None and self.rows[index]["ended_at"] is None:
                request = self.requests[index]
                self._reject(index, now, self.core.promote(request, now))
            self._promote(now)
            self._record_state(now)
        return {"plan": self.plan, "seed": self.seed, "requests": self.rows, "gateway_traces": self.traces,
                "state_changes": self.states, "cancellations": self.core.cancellations}


def simulate(plan, samples, settings, limits, seed):
    if plan["role"] != "holdout":
        raise ValueError("validation requires a held-out workload")
    return Simulation(plan, samples, settings, limits, seed).run()
