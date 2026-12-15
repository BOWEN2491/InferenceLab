"""Run the C1 loopback servers or a matched, open-loop CPU baseline."""

import argparse
import asyncio
import json
import platform
import socket
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import asdict
from importlib.metadata import version
from math import ceil, isfinite
from pathlib import Path
from statistics import median
from time import perf_counter

import httpx
import uvicorn

from .schema import ProtocolError
from .serving import CHAT, CONTENT_TYPE, Frames, Settings, Stream, gateway_app, media_type, worker_client
from .serving_mock import MockProfile, mock_app
from .serving_core import Outcome


@asynccontextmanager
async def loopback(app):
    """Run Uvicorn on a real, kernel-assigned loopback port."""
    config = uvicorn.Config(app, http="h11", ws="none", lifespan="on", access_log=False, log_config=None)
    server = uvicorn.Server(config)
    # asyncio enables TCP_NODELAY on accepted TCP sockets when proto is explicit.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(5):
                while not server.started:
                    if task.done():
                        await task
                        raise RuntimeError("loopback server failed to start")
                    await asyncio.sleep(0.005)
            yield f"http://127.0.0.1:{port}"
        finally:
            server.should_exit = True
            await task


def chat(model):
    return {"model": model, "messages": [{"role": "user", "content": "C1 fixture"}],
            "stream": True, "max_tokens": 1}


async def arrival(index, planned, launch_slack, settings, client):
    now = perf_counter
    row = {"arrival": index, "planned_at": planned, "launched_at": None, "sent_at": None, "first_content_at": None,
           "ended_at": None, "status": None, "request_id": None, "result": "missed"}

    async def trace(event, _):
        if event == "http11.send_request_headers.started" and row["sent_at"] is None:
            row["sent_at"] = now()

    while (remaining := planned - now()) > 0:
        await asyncio.sleep(max(0.001, remaining))
    row["woke_at"] = now()
    if row["woke_at"] - planned > launch_slack:
        return row
    row["launched_at"] = now()
    try:
        async with asyncio.timeout(settings.total + settings.write):
            async with client.stream("POST", CHAT, json=chat(settings.model),
                                     headers={"accept-encoding": "identity"},
                                     extensions={"trace": trace}) as response:
                row.update(status=response.status_code, request_id=response.headers.get("x-request-id"))
                if response.status_code in (429, 503):
                    row["result"] = "rejected"
                elif response.status_code == 200 and media_type(response.headers) == CONTENT_TYPE:
                    stream = Stream()
                    frames = Frames(settings.max_frame)
                    async for chunk in response.aiter_raw():
                        for frame in frames.feed(chunk):
                            stream.accept(frame)
                            if stream.has_content and row["first_content_at"] is None:
                                row["first_content_at"] = now()
                    row["result"] = "success" if stream.done and not frames.buffer else "error"
                else:
                    row["result"] = "error"
    except (TimeoutError, httpx.RequestError, UnicodeError, ProtocolError) as exc:
        row.update(result="error", error=type(exc).__name__)
    row["ended_at"] = now()
    return row


async def open_loop(url, offsets, launch_slack, settings, *, start=None):
    async with worker_client(url) as client:
        if start is None:
            start = perf_counter() + 0.05
        # Every arrival is scheduled against the same clock origin before any completes.
        return await asyncio.gather(*(arrival(i, start + offset, launch_slack, settings, client)
                                      for i, offset in enumerate(offsets)))


def distribution(samples):
    values = sorted(1000 * value for value in samples)
    if not values:
        return {"n": 0, "median_ms": None, "p95_ms": None}
    return {"n": len(values), "median_ms": median(values), "p95_ms": values[ceil(0.95 * len(values)) - 1]}


def private_output(path):
    destination = path.resolve()
    for origin in (Path.cwd(), Path(__file__).resolve().parent):
        if any((parent / ".git").exists() and destination.is_relative_to(parent)
               for parent in (origin, *origin.parents)):
            raise ValueError("write request traces outside the repository")
    return destination


def summarize(rows, traces, counts):
    arms = {}
    for name, arm in rows.items():
        results = Counter(row["result"] for row in arm)
        ok = [row for row in arm if row["result"] == "success"]
        arms[name] = {
            "planned": len(arm),
            "launched": sum(row["launched_at"] is not None for row in arm),
            "sent": sum(row["sent_at"] is not None for row in arm),
            "results": {key: results[key] for key in ("success", "rejected", "error", "missed")},
            "http_status": dict(Counter(str(row["status"]) for row in arm if row["status"] is not None)),
            "launch_skew": distribution(row["launched_at"] - row["planned_at"]
                                        for row in arm if row["launched_at"] is not None),
            "send_skew": distribution(row["sent_at"] - row["planned_at"]
                                      for row in arm if row["sent_at"] is not None),
            "ttfc": distribution(row["first_content_at"] - row["sent_at"] for row in ok),
            "e2e": distribution(row["ended_at"] - row["sent_at"] for row in ok),
        }
    direct, gateway = rows["direct"], rows["gateway"]
    pairs = [(a, b) for a, b in zip(direct, gateway, strict=True)
             if a["result"] == b["result"] == "success"]
    return {
        "arms": arms,
        "paired_gateway_minus_direct": {
            name: distribution((b[key] - b["sent_at"]) - (a[key] - a["sent_at"]) for a, b in pairs)
            for name, key in (("ttfc", "first_content_at"), ("e2e", "ended_at"))
        },
        "gateway_internal": {
            **counts,
            "ingress_to_dispatch": distribution(t["dispatched_at"] - t["entered_at"] for t in traces
                                               if t["dispatched_at"] is not None),
            "dispatch_to_upstream_content": distribution(t["first_upstream_content_at"] - t["dispatched_at"]
                                                        for t in traces if "first_upstream_content_at" in t),
            "ingress_to_client_terminal": distribution(t["ended_at"] - t["entered_at"] for t in traces
                                                       if t["outcome"] == "success"),
        },
    }


async def baseline(count, interval, launch_slack):
    settings, profile = Settings(), MockProfile()
    offsets = [i * interval for i in range(count)]
    traces = []
    async with loopback(mock_app(settings, profile)) as direct:
        gateway = gateway_app(direct, settings, trace=traces.append)
        async with loopback(gateway) as url:
            rows = {"direct": await open_loop(direct, offsets, launch_slack, settings),
                    "gateway": await open_loop(url, offsets, launch_slack, settings)}
    core = gateway.state.gateway.core
    counts = {"capacity": 1, "peak_queue_depth": 0, "queue_wait_ms": 0, "peak_active": core.peak_active,
              "peak_isolated": core.peak_isolated, "cancellation_commands": core.cancellations,
              "timeouts": core.outcomes[Outcome.TIMEOUT]}
    return {
        "source": "synthetic-fixture",
        "evidence": "measured CPU HTTP loopback, client and both servers share one event loop",
        "strict_ttft": "unavailable: the mock emits fixed text, with no observed token production",
        "platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version(),
        "dependencies": {package: version(package) for package in ("httpx", "starlette", "uvicorn")},
        "settings": asdict(settings), "mock_profile": asdict(profile),
        "run": {"count": count, "interval_s": interval, "launch_slack_s": launch_slack,
                "order": ["direct", "gateway"]},
        "summary": summarize(rows, traces, counts), "requests": rows, "gateway_traces": traces,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    bench = commands.add_parser("baseline")
    bench.add_argument("--out", type=Path, required=True)
    bench.add_argument("--count", type=int, default=25)
    bench.add_argument("--interval", type=float, default=0.10)
    bench.add_argument("--launch-slack", type=float, default=0.20)
    for command, port in (("mock", 8001), ("gateway", 8000)):
        server = commands.add_parser(command)
        server.add_argument("--port", type=int, default=port)
        if command == "gateway":
            server.add_argument("--worker-port", type=int, default=8001)
    pool = commands.add_parser("pool")
    pool.add_argument("--port", type=int, default=8000)
    pool.add_argument("--worker-port", type=int, action="append", required=True)
    pool.add_argument("--queue-limit", type=int, default=8)
    pool.add_argument("--queue-timeout", type=float, default=0.5)
    args = parser.parse_args()
    if args.command != "baseline":
        if args.command == "pool":
            from .serving_pool import WorkerSpec, pool_app

            if args.port in args.worker_port:
                parser.error("gateway and worker ports must be distinct")
            workers = [WorkerSpec(f"worker-{index}", port) for index, port in enumerate(args.worker_port, 1)]
            app = pool_app(workers, queue_limit=args.queue_limit, queue_timeout=args.queue_timeout)
        else:
            app = (mock_app() if args.command == "mock"
                   else gateway_app(f"http://127.0.0.1:{args.worker_port}"))
        uvicorn.run(app, host="127.0.0.1", port=args.port, http="h11", ws="none", access_log=False)
        return
    if not 1 <= args.count <= 1000 or any(
            not isfinite(value) or value <= 0 for value in (args.interval, args.launch_slack)):
        parser.error("use 1–1000 arrivals and positive finite intervals")
    try:
        destination = private_output(args.out)
    except ValueError as exc:
        parser.error(str(exc))
    result = asyncio.run(baseline(args.count, args.interval, args.launch_slack))
    with destination.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
