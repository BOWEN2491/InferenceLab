import asyncio
import json
import socket
from contextlib import asynccontextmanager
from dataclasses import replace

import httpx
import pytest

pytest.importorskip("starlette")
pytest.importorskip("uvicorn")

from inferencelab.schema import ProtocolError
from inferencelab.serving import (
    CANCEL, CHAT, CLAIM, DONE, Frames, Reply, Settings, WriteFailed, gateway_app, worker_client,
)
from inferencelab.serving_bench import baseline, chat, loopback, open_loop
from inferencelab.serving_core import Outcome, Ticket
from inferencelab.serving_mock import MockProfile, mock_app


@asynccontextmanager
async def running(settings=Settings(), profile=MockProfile(), *, trace=None):
    worker = mock_app(settings, profile)
    async with loopback(worker) as worker_url:
        gateway = gateway_app(worker_url, settings, trace=trace)
        async with loopback(gateway) as url, worker_client(url) as client:
            yield client, worker.state.worker, gateway.state.gateway.core, worker_url, url


async def until(condition):
    async with asyncio.timeout(2):
        while not condition():
            await asyncio.sleep(0.005)


async def raw_request(url, body, *, buffer_size=None, content_length=None):
    parsed = httpx.URL(url)
    connection = socket.socket()
    if buffer_size:
        connection.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, buffer_size)
    connection.setblocking(False)
    await asyncio.get_running_loop().sock_connect(connection, (parsed.host, parsed.port))
    reader, writer = await asyncio.open_connection(sock=connection)
    size = len(body) if content_length is None else content_length
    writer.write((f"POST {CHAT} HTTP/1.1\r\nHost: localhost\r\n"
                  f"Content-Type: application/json\r\nContent-Length: {size}\r\n\r\n").encode() + body)
    await writer.drain()
    return reader, writer


def test_streams_before_tail_and_rejects_busy_without_dispatch():
    async def exercise():
        async with running(profile=MockProfile(tail=0.35)) as (client, worker, core, _, _):
            body = chat("c1-mock")
            async with client.stream("POST", CHAT, json=body) as response:
                assert response.status_code == 200 and response.headers["x-request-id"]
                chunks = response.aiter_raw()
                first = await anext(chunks)
                assert b"fixture" in first and b"finish_reason" not in first
                assert worker.active is not None and core.counts == (0, 1, 0)
                busy = await client.post(CHAT, json=body)
                assert busy.status_code == 429 and busy.headers["x-request-id"]
                assert worker.started == 1
                stream = first + b"".join([chunk async for chunk in chunks])
            assert stream.count(DONE) == 1 and stream.endswith(DONE)
            assert stream.index(b"fixture") < stream.index(b"finish_reason") < stream.index(b'"usage"')
            assert core.outcomes == {Outcome.SUCCESS: 1, Outcome.REJECTED: 1}
            assert core.counts == (1, 0, 0)

    asyncio.run(exercise())


@pytest.mark.parametrize(("fault", "status"), [
    ("status", 502), ("oversize_first", 502), ("heartbeat_first", 504),
    ("eof", 200), ("socket_drop", 200), ("bad_after_content", 200),
    ("missing_usage", 200), ("bad_usage", 200), ("duplicate_done", 200), ("heartbeat_tail", 200),
])
def test_http_failure_respects_commit_and_has_one_terminal(fault, status):
    async def exercise():
        settings = replace(Settings(), first_content=0.22, stall=0.16)
        async with running(settings, MockProfile(fault=fault)) as (client, worker, core, _, _):
            response = await client.post(CHAT, json=chat(settings.model))
            assert response.status_code == status and response.headers["x-request-id"]
            assert DONE not in response.content
            assert response.content.count(b'"error"') == 1
            if status == 200:
                assert b"fixture" in response.content
                assert b"finish_reason" not in response.content
                assert b'"usage"' not in response.content
            else:
                assert response.headers["content-type"] == "application/json"
            expected = Outcome.TIMEOUT if fault.startswith("heartbeat") else Outcome.FAILURE
            assert core.outcomes == {expected: 1}
            cancel_count = int(fault != "duplicate_done")
            assert core.cancellations == cancel_count and worker.started == 1
            await until(lambda: core.counts == (1, 0, 0))
            assert worker.cancel_received == cancel_count

    asyncio.run(exercise())


def test_ingress_deadline_and_input_limits_do_not_dispatch():
    async def exercise():
        settings = replace(Settings(), max_body=256, max_context_bytes=24, total=0.30)
        async with running(settings) as (client, worker, core, _, url):
            valid = chat(settings.model)
            for body, status in [
                (valid | {"extra": False}, 400), (valid | {"max_tokens": True}, 400),
                (valid | {"max_tokens": 129}, 413), (valid | {"model": "unknown"}, 400),
                (valid | {"stream": False}, 400),
                (valid | {"messages": [{"role": "user", "content": "中文" * 5}]}, 413),
            ]:
                response = await client.post(CHAT, json=body)
                assert response.status_code == status and response.headers["x-request-id"]
            assert (await client.post(CHAT, content=b"x" * 257)).status_code == 413
            reader, writer = await raw_request(url, b"{", content_length=10)
            try:
                async with asyncio.timeout(2):
                    assert (await reader.readline()).startswith(b"HTTP/1.1 504")
            finally:
                writer.close()
                await writer.wait_closed()
            assert worker.started == 0 and core.counts == (1, 0, 0)
            assert core.outcomes[Outcome.TIMEOUT] == 1

    asyncio.run(exercise())


@pytest.mark.parametrize("accepted_only", [False, True])
def test_disconnect_isolates_until_confirmed_stop(accepted_only):
    async def exercise():
        profile = MockProfile(tail=0.80, stop_delay=0.30,
                              fault="cancel_accepted" if accepted_only else "")
        async with running(profile=profile) as (client, worker, core, worker_url, _):
            async with client.stream("POST", CHAT, json=chat("c1-mock")) as response:
                assert b"fixture" in await anext(response.aiter_raw())
            await until(lambda: core.counts == (0, 0, 1))
            assert (await client.post(CHAT, json=chat("c1-mock"))).status_code == 503
            assert worker.started == 1 and core.cancellations == 1
            assert core.outcomes[Outcome.DISCONNECTED] == 1
            await until(lambda: worker.active is None)
            if accepted_only:
                assert worker.cancel_received == 1
                assert core.counts == (0, 0, 1)
                assert (await client.post(CHAT, json=chat("c1-mock"))).status_code == 503
                # A fresh gateway must qualify the verified idle mock again.
                async with loopback(gateway_app(worker_url)) as url, worker_client(url) as fresh:
                    assert (await fresh.post(CHAT, json=chat("c1-mock"))).content.endswith(DONE)
            else:
                await until(lambda: core.counts == (1, 0, 0))
                assert (await client.post(CHAT, json=chat("c1-mock"))).content.endswith(DONE)

    asyncio.run(exercise())


def test_worker_claim_fences_previous_session_and_cancel_before_arrival():
    async def exercise():
        app = mock_app()
        async with loopback(app) as url, worker_client(url) as client:
            first = await client.post(CLAIM, headers={"x-worker-session": "old"})
            generation = first.headers["x-worker-generation"]
            await client.post(CLAIM, headers={"x-worker-session": "new"})
            old = Ticket(generation, "old", 1, "old")
            current = Ticket(generation, "new", 1, "new")
            assert (await client.post(CHAT, json=chat("c1-mock"), headers=old.headers())).status_code == 409
            assert (await client.post(CANCEL, headers=old.headers())).status_code == 409
            stopped = await client.post(CANCEL, headers=current.headers())
            assert stopped.status_code == 204
            assert all(stopped.headers[key] == value for key, value in current.headers().items())
            blocked = await client.post(CHAT, json=chat("c1-mock"), headers=current.headers())
            assert blocked.status_code == 409 and app.state.worker.started == 0

    asyncio.run(exercise())


def test_total_deadline_caps_stream_even_when_first_content_arrives():
    async def exercise():
        settings = replace(Settings(), total=0.26, stall=1.0)
        async with running(settings, MockProfile(first=0.04, tail=0.75)) as (client, _, core, _, _):
            response = await client.post(CHAT, json=chat(settings.model))
            assert response.status_code == 200 and b"fixture" in response.content
            assert b'"deadline"' in response.content and DONE not in response.content
            assert core.outcomes == {Outcome.TIMEOUT: 1}
            await until(lambda: core.counts == (1, 0, 0))

    asyncio.run(exercise())


def test_gateway_starts_unavailable_when_claim_cannot_verify_worker():
    async def exercise():
        with socket.socket() as unused:
            unused.bind(("127.0.0.1", 0))
            port = unused.getsockname()[1]
            gateway = gateway_app(f"http://127.0.0.1:{port}", replace(Settings(), connect=0.15))
            async with loopback(gateway) as url, worker_client(url) as client:
                response = await client.post(CHAT, json=chat("c1-mock"))
                assert response.status_code == 503
                assert gateway.state.gateway.core.counts == (0, 0, 0)

    asyncio.run(exercise())


def test_slow_tcp_reader_reaches_write_deadline_and_cancels_worker():
    async def exercise():
        settings = replace(Settings(), total=4.0, write=0.12)
        traces = []
        async with running(settings, MockProfile(fault="flood"), trace=traces.append) as (_, worker, core, _, url):
            _, writer = await raw_request(url, json.dumps(chat(settings.model)).encode(), buffer_size=1024)
            try:
                await until(lambda: core.outcomes[Outcome.TIMEOUT] == 1)
                assert core.cancellations == 1
                await until(lambda: core.counts == (1, 0, 0))
                assert worker.started == worker.cancel_received == 1
                await until(lambda: bool(traces))
                assert traces[0]["write_failed"]
            finally:
                writer.close()
                await writer.wait_closed()

    asyncio.run(exercise())


def test_frame_limit_applies_across_fragmented_input():
    frames = Frames(16)
    assert list(frames.feed(b"data: x\r")) == []
    assert list(frames.feed(b"\n\r")) == []
    assert list(frames.feed(b"\n\n")) == [b"data: x\r\n\r\n", b"\n"]
    assert list(frames.feed(b"x" * 16)) == []
    with pytest.raises(ProtocolError):
        list(frames.feed(b"\n"))


def test_first_send_invocation_commits_even_if_send_fails():
    async def exercise():
        messages = []

        async def fail(message):
            messages.append(message)
            raise OSError

        reply = Reply(fail, "request", asyncio.get_running_loop().time() + 1, 1)
        with pytest.raises(WriteFailed):
            await reply.start(200, "text/event-stream")
        assert reply.committed
        assert [message["type"] for message in messages] == ["http.response.start"]

    asyncio.run(exercise())


def test_open_loop_accounts_for_overlap_and_pairing():
    async def exercise():
        result = await baseline(5, 0.004, 0.30)
        for arm in result["summary"]["arms"].values():
            assert arm["planned"] == arm["sent"] == sum(arm["results"].values()) == 5
            assert arm["results"]["success"] >= 1 and arm["results"]["rejected"] >= 1
        matched = sum(a["result"] == b["result"] == "success" for a, b in
                      zip(result["requests"]["direct"], result["requests"]["gateway"], strict=True))
        assert result["summary"]["paired_gateway_minus_direct"]["ttfc"]["n"] == matched
        quiet = await baseline(3, 0.18, 0.30)
        assert quiet["summary"]["paired_gateway_minus_direct"]["ttfc"]["n"] == 3
        missed = await open_loop("http://127.0.0.1:1", [-1.0], 0.001, Settings())
        assert missed[0]["result"] == "missed" and missed[0]["sent_at"] is None

    asyncio.run(exercise())
