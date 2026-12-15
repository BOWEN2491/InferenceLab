from dataclasses import replace

from inferencelab.serving_core import Control, Outcome


def replay():
    core = Control()
    absent = core.open("unavailable", 0, 10)
    assert core.admit(absent, 0) == 503
    core.qualify("generation", "session")
    assert core.counts == (1, 0, 0)

    expired = core.open("expired-before-dispatch", 1, 2)
    assert core.admit(expired, 1) is None
    assert not core.stopped(expired.ticket)
    assert core.dispatch(expired, 3) is None
    assert expired.outcome == Outcome.TIMEOUT
    assert core.counts == (1, 0, 0)

    live = core.open("live", 4, 10)
    assert core.admit(live, 4) is None
    assert core.counts == (0, 1, 0)
    ticket = core.dispatch(live, 5)
    assert core.dispatch(live, 5) is None
    assert core.admit(core.open("busy", 5, 10), 5) == 429
    assert core.end(live, 6, Outcome.DISCONNECTED) == ticket
    assert core.end(live, 7, Outcome.TIMEOUT) is None
    assert core.counts == (0, 0, 1)
    assert core.admit(core.open("isolated", 7, 10), 7) == 503
    assert not core.stopped(replace(ticket, generation="stale"))
    assert not core.stopped(replace(ticket, request_id="other"))
    assert not core.stopped(replace(ticket, sequence=1))
    assert core.counts == (0, 0, 1)
    assert core.stopped(ticket)
    assert live.outcome == Outcome.DISCONNECTED and live.ended_at == 6

    next_request = core.open("completion-wins", 8, 10)
    assert core.admit(next_request, 8) is None
    new_ticket = core.dispatch(next_request, 8)
    assert not core.stopped(ticket)
    assert core.stopped(new_ticket)
    assert not core.stopped(new_ticket)
    assert core.end(next_request, 9, Outcome.SUCCESS) is None
    assert core.end(next_request, 10, Outcome.DISCONNECTED) is None
    assert core.counts == (1, 0, 0)
    assert core.cancellations == 1
    return (core.outcomes, expired, live, next_request)


def test_deterministic_replay_and_lease_invariants():
    first = replay()
    assert first == replay()
    assert first[0] == {Outcome.REJECTED: 3, Outcome.DISCONNECTED: 1,
                        Outcome.SUCCESS: 1, Outcome.TIMEOUT: 1}


def test_verified_stop_can_precede_client_disconnect_without_cancelling_next_request():
    core = Control()
    core.qualify("g", "s")
    first = core.open("first", 0, 10)
    core.admit(first, 0)
    ticket = core.dispatch(first, 0)
    assert core.stopped(ticket)
    second = core.open("second", 1, 10)
    core.admit(second, 1)
    core.dispatch(second, 1)
    assert core.end(first, 2, Outcome.DISCONNECTED) is None
    assert core.counts == (0, 1, 0)
