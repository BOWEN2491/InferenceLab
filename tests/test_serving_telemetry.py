"""C7 regressions for authority, observation boundaries and the native CPU composition."""

import asyncio
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from inferencelab.serving import CHAT, worker_client
from inferencelab.serving_bench import chat, loopback
from inferencelab.serving_core import Control, Outcome
from inferencelab.serving_cpu_demo import SETTINGS, demo_app, events, wait_for
from inferencelab.serving_telemetry import METRICS, SNAPSHOT, STREAM, EventResponse, Telemetry
from inferencelab.serving_telemetry_analysis import analyze, nearest
from inferencelab.serving_telemetry_study import design, offsets


def test_import_runtime_boundary():
    source = """
import sys
class Guard:
    def find_spec(self, fullname, *args):
        forbidden = ('inferencelab.serving_c4', 'inferencelab.serving_c5',
                     'inferencelab.serving_c6', 'inferencelab.serving_vllm',
                     'deploy.runpod', 'torch', 'vllm', 'sglang')
        if fullname.startswith(forbidden):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
from inferencelab.serving_cpu_demo import demo_app
from inferencelab.serving_telemetry_study import design
demo_app()
demo_app(enabled=True)
"""
    project_src = Path(importlib.util.find_spec("inferencelab").origin).resolve().parents[1]
    subprocess.run([sys.executable, "-c", source], check=True,
                   env=os.environ | {"PYTHONPATH": str(project_src), "PYTHONDONTWRITEBYTECODE": "1"})


def test_committed_routes_leases_outcomes_and_sanitization():
    private = "SECRET_CANARY@10.22.33.44/D:/private/cache/path"

    def scenario(observer):
        core = Control({private: 2}, queue_limit=2, observer=observer)
        return core

    observed = Telemetry(lambda: observed_core)
    observed_core = scenario(observed)
    baseline = scenario(None)

    def drive(core):
        core.qualify(private, private + "session", worker_id=private)
        first, second, queued = [core.open(private + str(i), 0, 3) for i in range(3)]
        for request in (first, second, queued):
            core.admit(request, 0.1)
        assert len(core.queue) == 1
        revision = core.revision
        ticket = core.dispatch(first, 0.12)
        assert core.revision == revision
        core.end(first, 0.13, Outcome.DISCONNECTED)
        core.exited(private, private)
        assert core.worker_counts(private) == (0, 1, 1)
        core.allow_replacement(private)
        core.qualify(private + "generation2", private + "session2", worker_id=private)
        core.promote(queued, 0.2)
        return first, second, queued, ticket

    request, _, _, _ = drive(observed_core)
    drive(baseline)
    assert observed_core.revision == baseline.revision
    assert observed_core.counts == baseline.counts
    observed.completed(request, 200, {"entered_at": 0.10, "first_delivered_at": 0.12, "ended_at": 0.14})
    snapshot = observed.snapshot()
    ledger = snapshot["ledger"]
    capacity = ledger["capacity"]
    assert capacity["slots"] == sum(capacity[label] for label in
                                    ("active", "quarantined", "eligible_free", "ineligible_free"))
    assert len(ledger["leases"]) == capacity["active"] + capacity["quarantined"]
    record, = snapshot["recent"]
    assert (record["client_outcome"], record["execution_termination"], record["measurement_validity"]) == (
        "disconnected", "generation_exit_confirmed", "valid")
    wire = json.dumps(snapshot).encode() + b"".join(observed.ring.values()) + observed.prometheus()
    for value in ("SECRET_CANARY", "10.22.33.44", "D:/private", "session2"):
        assert value.encode() not in wire
    metrics = observed.prometheus().decode()
    assert 'inferencelab_requests_total{outcome="disconnected"} 1' in metrics
    assert 'inferencelab_generation_replacements_total 1' in metrics
    for metric in ("queue_wait", "gateway_ttfc", "gateway_e2e"):
        assert f'inferencelab_{metric}_seconds_bucket{{le="+Inf"}} 1' in metrics
        assert f'inferencelab_{metric}_seconds_count 1' in metrics
    labels = set(re.findall(r"\{([a-z_]+)=", metrics))
    assert labels == {"le", "outcome", "state", "eligibility", "limit", "reason"}
    route = next(frame for frame in observed.ring.values() if b"event: route_committed\n" in frame)
    data = json.loads(route.split(b"\ndata: ")[1])["decision"]
    assert data["selected_worker"] == ledger["workers"][0]["worker"]
    assert data["policy"] == "least-occupancy" and data["candidates"]
    old_snapshot = observed.snapshot()
    old_snapshot["recent"].clear()
    assert len(observed.snapshot()["recent"]) == 1


def test_cursor_bounds_sse_timeout_gap_and_stale():
    async def scenario():
        now = [10.0]
        core = Control()
        telemetry = Telemetry(lambda: core, entries=3, byte_limit=4096, queue=2, subscribers=1,
                              write_timeout=0.02, clock=lambda: now[0])
        subscriber = telemetry.subscribe()
        assert telemetry.subscribe() is None
        reader = telemetry.stream(subscriber, None)
        assert b"event: snapshot\n" in await anext(reader)
        telemetry.publish("heartbeat", {"status": {"freshness": "fresh"}})
        assert b"event: heartbeat\n" in await anext(reader)
        reconnect_at = telemetry.cursor()
        await reader.aclose()

        telemetry.publish("test", {})
        suffix = []
        for _ in range(2):
            replay = telemetry.stream(telemetry.subscribe(), reconnect_at)
            suffix.append(await anext(replay))
            await replay.aclose()
        assert suffix[0] == suffix[1]
        assert f"id: {telemetry.cursor()}".encode() in suffix[0]
        gap_at = telemetry.cursor()
        telemetry.publish("test", {"oversize": "x" * 17000})
        telemetry.publish("test", {})
        replay = telemetry.stream(telemetry.subscribe(), gap_at)
        assert b'"resync_reason":"gap"' in await anext(replay)
        await replay.aclose()
        for _ in range(35):
            telemetry.publish("test", {"payload": "z" * 100})
        assert len(telemetry.ring) <= 3 and telemetry.retained_bytes <= 4096
        for cursor, reason in ((reconnect_at, "expired"), ("a" * 32 + ":5", "epoch"),
                               (telemetry.cursor(telemetry.sequence + 1), "future"), ("broken", "invalid")):
            reader = telemetry.stream(telemetry.subscribe(), cursor)
            assert f'"resync_reason":"{reason}"'.encode() in await anext(reader)
            await reader.aclose()
        now[0] = 30
        assert telemetry.snapshot()["status"] == {"freshness": "stale", "activity": "idle"}

        started = asyncio.Event()
        stall = asyncio.Event()

        async def send(message):
            if message["type"] == "http.response.body":
                started.set()
                await stall.wait()

        response = EventResponse(telemetry, telemetry.subscribe(), None)
        task = asyncio.create_task(response({"type": "http", "asgi": {"spec_version": "2.4"}}, None, send))
        await started.wait()
        for _ in range(3):
            telemetry.publish("test", {})
        assert telemetry.metrics.dropped["subscriber_overflow"] == 1
        await asyncio.wait_for(task, 0.5)
        assert not telemetry.subscribers

    asyncio.run(scenario())


def test_observer_failure_isolated_and_cancellation_propagates():
    class Broken:
        def __init__(self, error):
            self.error = error
            self.faults = 0

        def transition(self, *_):
            raise self.error

        def fault(self):
            self.faults += 1

    broken = Broken(RuntimeError("canary"))
    core = Control(observer=broken)
    assert core.qualify("generation", "session")
    assert core.admit(core.open("request", 0, 2), 1) is None
    assert core.counts == (0, 1, 0) and broken.faults == 2
    cancelled = Control(observer=Broken(asyncio.CancelledError()))
    with pytest.raises(asyncio.CancelledError):
        cancelled.qualify("generation", "session")


def test_cpu_demo_http_equivalence_observation_and_shutdown():
    async def drive(enabled):
        app = demo_app(enabled=enabled, limits={"heartbeat": 0.05, "stale": 0.3})
        gateway = app.state.gateway
        async with loopback(app) as url:
            await wait_for(lambda: gateway.core.counts == (2, 0, 0), 8)
            async with worker_client(url) as client:
                assert (await client.post("/_pool/cpu-0/drain")).status_code == 404
                content = chat(SETTINGS.model)
                content["messages"][0]["content"] = "PROMPT_CANARY_4fc5"
                responses = await asyncio.gather(*(client.post(CHAT, json=content) for _ in range(4)))
                summaries = [(row.status_code, row.content) for row in responses]
                await wait_for(lambda: sum(gateway.core.outcomes.values()) == 4, 2)
                if not enabled:
                    assert (await client.get(SNAPSHOT)).status_code == 404
                    additional = await client.post(CHAT, json=content)
                else:
                    assert (await client.get(SNAPSHOT, headers={"origin": "http://malicious.test"})).status_code == 403
                    assert (await client.get(STREAM, headers={"sec-fetch-site": "same-site"})).status_code == 403
                    assert (await client.get(METRICS, headers={"host": "malicious.test"})).status_code == 403
                    assert (await client.post(SNAPSHOT)).status_code == 405
                    good = await client.get(SNAPSHOT, headers={"origin": url})
                    assert good.status_code == 200 and "access-control-allow-origin" not in good.headers
                    assert "PROMPT_CANARY_4fc5" not in good.text and "fixture" not in good.text
                    assert len(good.json()["recent"]) == 4
                    assert all(row["execution_termination"] == "completion_confirmed"
                               for row in good.json()["recent"])
                    async with client.stream("GET", STREAM) as response:
                        iterator = events(response)
                        kind, cursor, _ = await anext(iterator)
                        assert kind == "snapshot"
                    async with client.stream("GET", STREAM, headers={"last-event-id": cursor}) as response:
                        kind, next_cursor, _ = await asyncio.wait_for(anext(events(response)), 1)
                        assert kind == "heartbeat" and cursor != next_cursor
                    metrics = await client.get(METRICS)
                    assert metrics.headers["content-type"] == "text/plain; version=0.0.4; charset=utf-8"
                    assert 'inferencelab_requests_total{outcome="success"} 4' in metrics.text
                    async with client.stream("GET", STREAM, headers={"last-event-id": next_cursor}) as response:
                        iterator = events(response)
                        watched = asyncio.create_task(client.post(CHAT, json=content))
                        try:
                            async with asyncio.timeout(2):
                                async for kind, _, event in iterator:
                                    if kind == "request_completed":
                                        break
                            additional = await watched
                        finally:
                            if not watched.done():
                                watched.cancel()
                            await asyncio.gather(watched, return_exceptions=True)
                        latest = (await client.get(SNAPSHOT)).json()["recent"][-1]
                        assert all(event[key] == value for key, value in latest.items())

                    def broken_publish(*_):
                        raise RuntimeError("simulated publication outage")

                    app.state.telemetry.publish = broken_publish
                summaries.append((additional.status_code, additional.content))
                additional = await client.post(CHAT, json=content)
                summaries.append((additional.status_code, additional.content))
                if enabled:
                    assert app.state.telemetry.metrics.dropped["observer_fault"] > 0
        assert all(item.child.returncode is not None for item in gateway.processes.values())
        return summaries, gateway.core.outcomes

    async def scenario():
        assert await drive(False) == await drive(True)

    asyncio.run(scenario())


def test_formal_design_and_paired_block_unit():
    runs = list(design("formal", [11.5, 20.125], 42))
    assert len(runs) == 48 and sum(run["count"] for run in runs) == 57600
    for i in range(0, len(runs), 4):
        block = runs[i:i + 4]
        assert {run["arm"] for run in block} == {"A", "A-prime", "B", "C"}
        assert all(offsets(run) == offsets(block[0]) for run in block)
    from inferencelab.serving_telemetry_analysis import COMMON
    records = [dict(run, summary={metric: float(run["block"] + (run["arm"] == "C")) for metric in COMMON})
               for run in runs]
    result = analyze(records, 42)
    latency = result["L1"]["metrics"]["ttfc_p95_ms"]
    assert result["L1"]["matched_blocks"] == 6
    assert latency["contrasts"]["C-A"]["absolute"]["ci95"] == [1, 1]
    assert latency["contrasts"]["C-A"]["clears_null_envelope"] is True
    assert latency["empirical_null_abs_max"] == 0
    assert nearest([1, 2, 200], 95) == 200
