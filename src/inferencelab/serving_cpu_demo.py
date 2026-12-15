"""Native loopback composition of the Serving Gateway and managed CPU Mock workers.

Responsibilities: bind ports, qualify workers, drive a bounded fixture or record its SSE.
Authority: the gateway and pool own serving facts. The scripted scenario owns its faults.
Non-responsibilities: GPU instrumentation, operational HTTP controls and study analysis.
"""

import argparse
import asyncio
import json
import socket
from contextlib import ExitStack, asynccontextmanager, suppress
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import uvicorn
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from .serving import CHAT, Settings, worker_client
from .serving_bench import chat, open_loop, private_output
from .serving_mock import MockProfile
from .serving_pool import WorkerSpec, pool_app
from .serving_telemetry import STREAM, Telemetry, same_origin

SETTINGS = Settings()
PROFILE = MockProfile()
CAPACITY = 2
QUEUE_LIMIT = 8
QUEUE_TIMEOUT = 0.30
PROBE_INTERVAL = 0.10
LAUNCH_SLACK = 0.20


def configuration():
    return dict(settings=asdict(SETTINGS), worker_profile=asdict(PROFILE), capacity=CAPACITY,
                queue_limit=QUEUE_LIMIT, queue_timeout=QUEUE_TIMEOUT, probe_interval=PROBE_INTERVAL,
                launch_slack=LAUNCH_SLACK, routing_policy="least-occupancy")


def demo_app(*, enabled=False, scripted=False, limits=None):
    profile = MockProfile(first=0.08, tail=0.6, fault="cancel_accepted", stop_delay=0.9) if scripted else PROFILE
    with ExitStack() as sockets:
        workers = []
        for index in range(1 if scripted else CAPACITY):
            port = sockets.enter_context(socket.socket())
            port.bind(("127.0.0.1", 0))
            workers.append(WorkerSpec(f"cpu-{index}", port.getsockname()[1], profile=profile))

    telemetry = Telemetry(lambda: app.state.gateway.core, **(limits or {})) if enabled else None
    app = pool_app(workers, SETTINGS, queue_limit=QUEUE_LIMIT, queue_timeout=QUEUE_TIMEOUT,
                   probe_interval=PROBE_INTERVAL, telemetry=telemetry, operational_routes=False, native_workers=True)
    gateway = app.state.gateway

    async def ready(request):
        if not same_origin(request):
            return Response(status_code=403)
        core = gateway.core
        qualified = all(worker.healthy and not worker.draining and not worker.exited
                        for worker in core.workers.values())
        return JSONResponse({"qualified": qualified, "queue": len(core.queue), "leases": sum(core.counts[1:])},
                            status_code=200 if qualified else 503)

    app.router.routes.append(Route("/ready", ready))
    app.state.telemetry = telemetry
    if telemetry is not None:
        from .serving_telemetry import observation_routes

        app.router.routes.extend(observation_routes(telemetry))
        pool_lifespan = app.router.lifespan_context

        @asynccontextmanager
        async def observe_lifespan(application):
            async with pool_lifespan(application):
                pulse = asyncio.create_task(telemetry.pulse())
                try:
                    yield
                finally:
                    pulse.cancel()
                    with suppress(asyncio.CancelledError):
                        await pulse

        app.router.lifespan_context = observe_lifespan
    return app


async def events(response):
    """Yield named SSE events with their cursor and decoded data."""
    fields = {}
    async for line in response.aiter_lines():
        if not line:
            if {"event", "id", "data"} <= fields.keys():
                yield fields["event"], fields["id"], json.loads(fields["data"])
            fields.clear()
        elif ":" in line:
            field, value = line.split(":", 1)
            if field in ("event", "id", "data"):
                fields[field] = value.removeprefix(" ")


async def wait_for(predicate, seconds):
    async with asyncio.timeout(seconds):
        while not predicate():
            await asyncio.sleep(0.01)


async def scripted_workload(url, gateway):
    """Stage a real HTTP queue, disconnect, quarantine and process replacement locally."""
    name = next(iter(gateway.core.workers))
    async with worker_client(url) as client:
        async with client.stream("POST", CHAT, json=chat(SETTINGS.model)) as first:
            first.raise_for_status()
            await anext(first.aiter_raw())
            queued = asyncio.create_task(client.post(CHAT, json=chat(SETTINGS.model)))
            try:
                await wait_for(lambda: bool(gateway.core.queue), 0.25)
                await first.aclose()
                await wait_for(lambda: gateway.core.counts[2] == 1 and not gateway.relays, 1)
                gateway.apply(gateway.core.drain, name)
                if await gateway.replace_worker(name) != 202:
                    raise RuntimeError("scripted worker replacement failed")
                await wait_for(lambda: gateway.core.counts == (1, 0, 0), 8)
                await queued
                response = await client.post(CHAT, json=chat(SETTINGS.model))
                response.raise_for_status()
            finally:
                if not queued.done():
                    queued.cancel()
                await asyncio.gather(queued, return_exceptions=True)


async def serve(args):
    app = demo_app(enabled=args.telemetry or args.scripted, scripted=args.scripted)
    config = uvicorn.Config(app, http="h11", ws="none", lifespan="on", proxy_headers=False,
                            access_log=False, log_level="warning", timeout_graceful_shutdown=2)
    server = uvicorn.Server(config)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP) as listener:
        listener.bind(("127.0.0.1", args.port))
        listener.listen()
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"

        async def lifecycle():
            gateway = app.state.gateway
            target = 1 if args.scripted else CAPACITY
            try:
                await wait_for(lambda: server.started and gateway.core.counts == (target, 0, 0), 10)
                if args.ready_file:
                    path = private_output(args.ready_file)
                    temporary = path.with_suffix(".pending")
                    temporary.write_text(url, encoding="ascii")
                    temporary.replace(path)
                print(url, flush=True)
                if args.scripted:
                    if args.ready_file is None or args.script_trigger is None:
                        raise ValueError("scripted mode requires a readiness file and a recorder trigger")
                    await wait_for(private_output(args.script_trigger).exists, 15)
                    await scripted_workload(url, gateway)
                if args.stop_file:
                    path = private_output(args.stop_file)
                    while not path.exists():
                        await asyncio.sleep(0.1)
                else:
                    return
                server.should_exit = True
            except Exception:
                server.should_exit = True
                raise

        task = asyncio.create_task(lifecycle())
        try:
            await server.serve(sockets=[listener])
            if task.done():
                await task
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


async def record(args):
    destination = private_output(args.output)
    async with worker_client(args.url) as client:
        with destination.open("x", encoding="utf-8") as output:
            async with client.stream("GET", STREAM) as response:
                response.raise_for_status()
                try:
                    async with asyncio.timeout(args.seconds):
                        async for index, (kind, cursor, data) in enumerate_async(events(response)):
                            output.write(json.dumps(dict(event=kind, cursor=cursor, data=data)) + "\n")
                            if index == 0 and args.script_trigger:
                                private_output(args.script_trigger).touch(exist_ok=False)
                            if index + 1 >= args.count:
                                return
                except TimeoutError:
                    return


async def enumerate_async(source):
    index = 0
    async for item in source:
        yield index, item
        index += 1


async def load(args):
    rows = await open_loop(args.url, [i / args.rate for i in range(args.count)], LAUNCH_SLACK, SETTINGS,
                           start=perf_counter() + 0.1)
    totals = {}
    for row in rows:
        key = row["result"]
        totals[key] = totals.get(key, 0) + 1
    print(json.dumps(totals))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    server = commands.add_parser("serve")
    server.add_argument("--port", type=int, default=0)
    server.add_argument("--telemetry", action="store_true")
    server.add_argument("--scripted", action="store_true")
    for flag in ("ready-file", "stop-file", "script-trigger"):
        server.add_argument(f"--{flag}", type=Path)
    recorder = commands.add_parser("record")
    recorder.add_argument("url")
    recorder.add_argument("output", type=Path)
    recorder.add_argument("--count", type=int, default=500)
    recorder.add_argument("--seconds", type=float, default=30)
    recorder.add_argument("--script-trigger", type=Path)
    workload = commands.add_parser("load")
    workload.add_argument("url")
    workload.add_argument("--count", type=int, default=60)
    workload.add_argument("--rate", type=float, default=12)
    args = parser.parse_args()
    if args.command == "serve":
        if not 0 <= args.port <= 65535:
            parser.error("port out of bounds")
    elif args.command == "record":
        if not (1 <= args.count <= 4096 and 0 < args.seconds <= 300):
            parser.error("recording bounds exceeded")
    elif not (1 <= args.count <= 1200 and 1 <= args.rate <= 100):
        parser.error("workload bounds exceeded")
    asyncio.run({"serve": serve, "record": record, "load": load}[args.command](args))


if __name__ == "__main__":
    main()
