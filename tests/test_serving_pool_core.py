from dataclasses import replace

from inferencelab.serving_core import Control, Outcome


def qualified(core, name, generation):
    assert core.qualify(generation, name, worker_id=name, model="c1-mock", version="1")


def reserve(core, name, now=0, total=10):
    request = core.open(name, now, total)
    assert core.admit(request, now) is None
    return request


def replay():
    core = Control({"a": 5, "b": 2, "wrong": 1, "down": 1})
    qualified(core, "a", "a0")
    qualified(core, "b", "b0")
    qualified(core, "down", "d0")
    assert not core.qualify("bad", "bad", worker_id="wrong", model="c1-mock", version="2")
    core.health("down", "d0", "down", False)
    tickets = []
    for index in range(7):
        request = reserve(core, str(index))
        tickets.append(core.dispatch(request, 0))
    assert [ticket.worker_id for ticket in tickets] == ["a", "b", "a", "a", "b", "a", "a"]
    assert core.counts == (0, 7, 0)
    assert core.admit(core.open("overflow", 0, 10), 0) == 429
    assert len({(ticket.worker_id, ticket.slot) for ticket in tickets}) == len(tickets)
    return tickets


def test_pool_replay_is_deterministic_and_never_oversubscribes():
    assert replay() == replay()


def test_fifo_expires_by_remaining_total_and_stage_budget():
    core = Control({"a": 1}, queue_limit=2, queue_timeout=3)
    qualified(core, "a", "g")
    live = reserve(core, "live")
    ticket = core.dispatch(live, 0)
    first = reserve(core, "first", now=1)
    expired = reserve(core, "expired", now=2, total=1)
    assert core.admit(core.open("overflow", 2, 10), 2) == 429
    assert core.stopped(ticket)
    last = reserve(core, "last", now=3)
    assert core.promote(last, 3) is None and last.ticket is None
    assert expired.outcome == Outcome.TIMEOUT and core.dispatch(expired, 3) is None
    assert core.promote(first, 3) is None and first.ticket is not None
    assert core.dispatch(first, 4) is None and first.status == 504
    assert core.promote(last, 4) is None and last.ticket is not None
    assert core.end(last, 4, Outcome.DISCONNECTED) is None
    assert core.counts == (1, 0, 0)
    assert core.peak_queue == 2


def test_health_drain_and_generation_transitions_require_qualifying_evidence():
    core = Control({"a": 1})
    qualified(core, "a", "old")
    request = reserve(core, "live")
    ticket = core.dispatch(request, 0)
    assert core.end(request, 1, Outcome.DISCONNECTED) == ticket
    core.health("a", "old", "a", False)
    core.health("a", "old", "a", True)
    assert core.counts == (0, 0, 1)
    core.drain("a")
    assert not core.qualify("new", "a", worker_id="a")
    core.exited("a", "wrong")
    assert not core.qualify("new", "a", worker_id="a")
    core.exited("a", "old")
    assert core.counts == (0, 0, 1)
    assert not core.qualify("old", "a", worker_id="a")
    qualified(core, "a", "new")
    new = reserve(core, "current", now=2)
    current = core.dispatch(new, 2)
    assert not core.stopped(ticket)
    assert not core.stopped(replace(current, slot=1))
    assert core.counts == (0, 1, 0)
    assert core.stopped(current) and not core.stopped(current)
    assert core.end(new, 3, Outcome.SUCCESS) is None
    assert core.end(request, 3, Outcome.SUCCESS) is None
    assert request.outcome == Outcome.DISCONNECTED
    assert core.counts == (1, 0, 0)
