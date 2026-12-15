import asyncio
import json
import os
import socket
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("starlette")
pytest.importorskip("uvicorn")

from inferencelab.serving import CHAT, DONE, HEALTH, STOPPED, Settings, worker_client
from inferencelab.serving_bench import chat, loopback
from inferencelab.serving_core import Outcome
from inferencelab.serving_mock import MockProfile
from inferencelab.serving_pool import WorkerSpec, pool_app
from tests.test_serving_http import raw_request


@pytest.fixture(autouse=True)
def child_import_path(monkeypatch):
    source = str(Path(__file__).resolve().parents[1] / "src")
    previous = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", source + os.pathsep + previous if previous else source)


async def until(predicate):
    async with asyncio.timeout(8):
        while not predicate():
            await asyncio.sleep(0.01)


def specs(*workers):
    result = []
    with ExitStack() as sockets:
        for name, kwargs in workers:
            listener = sockets.enter_context(socket.socket())
            listener.bind(("127.0.0.1", 0))
            result.append(WorkerSpec(name, listener.getsockname()[1], **kwargs))
    return result


@asynccontextmanager
async def managed(workers, settings=Settings(), **limits):
    traces = []
    app = pool_app(workers, settings, trace=traces.append, probe_interval=0.04, **limits)
    gateway = app.state.gateway
    async with loopback(app) as url, worker_client(url) as client:
        yield gateway, client, url, traces


async def first_chunk(stack, client):
    response = await stack.enter_async_context(client.stream("POST", CHAT, json=chat("c1-mock")))
    assert response.status_code == 200
    chunks = response.aiter_raw()
    assert b"fixture" in await anext(chunks)
    return response, chunks


async def rest(chunks):
    return b"".join([chunk async for chunk in chunks])


def admin(name, action):
    return f"/_pool/{name}/{action}"


def test_http_pool_filters_metadata_and_health_and_routes_by_occupancy():
    async def exercise():
        slow = MockProfile(tail=1.3)
        workers = specs(
            ("a", {"capacity": 5, "profile": slow}), ("b", {"capacity": 2, "profile": slow}),
            ("wrong-model", {"model": "other"}), ("wrong-version", {"version": "2"}),
            ("unhealthy", {"profile": MockProfile(fault="unhealthy")}),
        )
        settings = replace(Settings(), total=6, stall=2.2)
        async with managed(workers, settings) as (pool, client, _, traces):
            await until(lambda: pool.core.counts == (7, 0, 0))
            async with AsyncExitStack() as streams:
                opened = [await first_chunk(streams, client) for _ in range(4)]
                assert pool.core.worker_counts("a") == (2, 3, 0)
                assert pool.core.worker_counts("b") == (1, 1, 0)
                for name in ("wrong-model", "wrong-version", "unhealthy"):
                    assert pool.core.worker_counts(name) == (0, 0, 0)
                for _, chunks in opened:
                    assert (await rest(chunks)).endswith(DONE)
            await until(lambda: len(traces) == 4)
            observed = {trace["request_id"]: trace["worker_id"] for trace in traces}
            assert [observed[response.headers["x-request-id"]] for response, _ in opened] == ["a", "b", "a", "a"]
            # The cursor advances after a non-tie selection and breaks the next idle tie.
            for expected in ("b", "a"):
                reply = await client.post(CHAT, json=chat("c1-mock"))
                assert reply.content.endswith(DONE)
                await until(lambda: traces[-1]["request_id"] == reply.headers["x-request-id"])
                assert traces[-1]["worker_id"] == expected

    asyncio.run(exercise())


def test_http_fifo_overflow_and_queued_disconnect():
    async def exercise():
        workers = specs(("one", {"profile": MockProfile(tail=0.46)}))
        async with managed(workers, queue_limit=2, queue_timeout=1.8) as (pool, client, url, traces):
            await until(lambda: pool.core.counts == (1, 0, 0))
            async with AsyncExitStack() as streams:
                _, live = await first_chunk(streams, client)
                _, writer = await raw_request(url, json.dumps(chat("c1-mock")).encode())
                await until(lambda: len(pool.core.queue) == 1)
                writer.close()
                await writer.wait_closed()
                await until(lambda: not pool.core.queue)
                first = asyncio.create_task(client.post(CHAT, json=chat("c1-mock")))
                await until(lambda: len(pool.core.queue) == 1)
                second = asyncio.create_task(client.post(CHAT, json=chat("c1-mock")))
                await until(lambda: len(pool.core.queue) == 2)
                overflow = await client.post(CHAT, json=chat("c1-mock"))
                assert overflow.status_code == 429
                assert (await rest(live)).endswith(DONE)
                responses = await asyncio.gather(first, second)
            assert all(reply.content.endswith(DONE) for reply in responses)
            await until(lambda: len(traces) == 5)
            queued = [trace for trace in traces if trace.get("queue_wait_s") and trace["dispatched_at"] is not None]
            assert [trace["request_id"] for trace in queued] == [r.headers["x-request-id"] for r in responses]
            assert queued[0]["dispatched_at"] < queued[1]["dispatched_at"]
            assert pool.core.peak_queue == 2 and pool.core.cancellations == 0
            assert pool.core.outcomes[Outcome.DISCONNECTED] == 1

    asyncio.run(exercise())


def test_http_expired_queue_request_is_never_dispatched():
    async def exercise():
        workers = specs(("one", {"profile": MockProfile(tail=0.65)}))
        async with managed(workers, queue_limit=2, queue_timeout=0.17) as (pool, client, _, traces):
            await until(lambda: pool.core.counts == (1, 0, 0))
            async with AsyncExitStack() as streams:
                _, live = await first_chunk(streams, client)
                expired = await client.post(CHAT, json=chat("c1-mock"))
                assert expired.status_code == 504
                assert pool.core.counts == (0, 1, 0) and not pool.core.queue
                assert (await rest(live)).endswith(DONE)
            await until(lambda: len(traces) == 2)
            terminal = next(trace for trace in traces if trace["outcome"] == "timeout")
            assert terminal["request_id"] == expired.headers["x-request-id"]
            assert terminal["dispatched_at"] is None and pool.core.cancellations == 0

    asyncio.run(exercise())


@pytest.mark.parametrize("fault", ["cancel_accepted", ""])
def test_http_late_stop_evidence_releases_quarantine_after_acceptance_or_rpc_timeout(fault):
    async def exercise():
        settings = replace(Settings(), cancel=0.15)
        workers = specs(("one", {"profile": MockProfile(tail=0.9, fault=fault, stop_delay=0.66)}))
        async with managed(workers, settings) as (pool, client, _, traces):
            await until(lambda: pool.core.counts == (1, 0, 0))
            async with AsyncExitStack() as streams:
                response, _ = await first_chunk(streams, client)
                old_request = response.headers["x-request-id"]
            await until(lambda: pool.core.counts == (0, 0, 1))
            ticket, = pool.core.isolated("one")
            worker = pool.clients["one"]
            assert (await worker.get(HEALTH)).status_code == 204
            assert (await worker.get(STOPPED, headers=ticket.headers())).status_code == 202
            assert (await client.post(CHAT, json=chat("c1-mock"))).status_code == 503
            await until(lambda: not pool.cancels)
            assert pool.core.counts == (0, 0, 1)
            await until(lambda: pool.core.counts == (1, 0, 0))
            assert (await worker.get(STOPPED, headers=ticket.headers())).status_code == 204
            assert (await client.post(CHAT, json=chat("c1-mock"))).content.endswith(DONE)
            assert pool.core.cancellations == 1
            assert [row["outcome"] for row in traces if row["request_id"] == old_request] == ["disconnected"]

    asyncio.run(exercise())


def test_http_drain_and_real_process_exit_before_generation_recovery():
    async def exercise():
        workers = specs(("one", {"profile": MockProfile(tail=0.52, fault="linger_after_done")}))
        settings = replace(Settings(), stall=1.7)
        async with managed(workers, settings) as (pool, client, _, traces):
            await until(lambda: pool.core.counts == (1, 0, 0))
            async with AsyncExitStack() as streams:
                _, live = await first_chunk(streams, client)
                assert (await client.post(admin("one", "drain"))).status_code == 204
                assert (await client.post(CHAT, json=chat("c1-mock"))).status_code == 503
                assert (await client.post(admin("one", "restart"))).status_code == 409
                await until(lambda: pool.core.counts == (0, 0, 0))
                assert pool.relays and (await client.post(admin("one", "restart"))).status_code == 409
                assert (await rest(live)).endswith(DONE)
            await until(lambda: not pool.relays)
            process = pool.processes["one"]
            original = process.child
            first_generation = process.generation
            assert (await client.post(admin("one", "restart"))).status_code == 202
            assert original.returncode is not None and process.generation != first_generation
            await until(lambda: pool.core.counts == (1, 0, 0))
            async with AsyncExitStack() as streams:
                response, live = await first_chunk(streams, client)
                request_id = response.headers["x-request-id"]
                crashed = process.child
                old_generation = process.generation
                crashed.kill()
                await crashed.wait()
                output = await rest(live)
                assert b'"error"' in output and DONE not in output
            await until(lambda: pool.core.workers["one"].exited and pool.core.counts == (0, 0, 1))
            old_ticket, = pool.core.isolated("one")
            assert old_ticket.generation == old_generation
            assert (await client.post(CHAT, json=chat("c1-mock"))).status_code == 503
            assert (await client.post(admin("one", "drain"))).status_code == 204
            assert (await client.post(admin("one", "restart"))).status_code == 202
            await until(lambda: pool.core.counts == (1, 0, 0))
            assert process.generation != old_generation
            assert (await pool.clients["one"].get(STOPPED, headers=old_ticket.headers())).status_code == 409
            assert (await client.post(CHAT, json=chat("c1-mock"))).content.endswith(DONE)
            assert [row["outcome"] for row in traces if row["request_id"] == request_id] == ["failure"]

    asyncio.run(exercise())
