"""Serve the built Flight Recorder and existing CPU Demo on the same HTTP origin.

Authority stays in the Gateway and Worker Pool. This composition only serves static
assets and adapts the explicitly selected container's ingress address.
"""

import argparse
import asyncio
from contextlib import suppress
from ipaddress import IPv4Address
from pathlib import Path
import sys

import uvicorn
from starlette.responses import Response
from starlette.staticfiles import StaticFiles

from .serving_cpu_demo import demo_app
from .serving_telemetry import HOST


class ContainerIngress:
    """Accept the container loopback and its configured bridge gateway only."""

    def __init__(self, app, gateway):
        self.app = app
        self.gateway = str(IPv4Address(gateway))

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        client = scope.get("client")
        host = next((v.decode("latin-1") for k, v in scope["headers"] if k == b"host"), "")
        if not client or client[0] not in ("127.0.0.1", self.gateway) or not HOST.fullmatch(host):
            await Response(status_code=403)(scope, receive, send)
            return
        await self.app(scope | {"client": ("127.0.0.1", client[1])}, receive, send)


def container_gateway():
    if sys.platform != "linux":
        raise ValueError("container ingress requires Linux")
    for row in Path("/proc/net/route").read_text(encoding="ascii").splitlines()[1:]:
        _, destination, gateway, flags, *_ = row.split()
        if destination == "00000000" and int(flags, 16) & 2:
            return IPv4Address(bytes.fromhex(gateway)[::-1])
    raise ValueError("no configured IPv4 container gateway")


def flight_recorder_app(dist, *, container=False):
    dist = Path(dist).resolve()
    if not (dist / "index.html").is_file():
        raise ValueError("build the Flight Recorder frontend before launching")
    app = demo_app(enabled=True)
    # Keep static delivery last so the existing Gateway, readiness and observation routes own their paths.
    app.mount("/", StaticFiles(directory=dist, html=True), name="flight-recorder")
    return ContainerIngress(app, container_gateway()) if container else app


async def run_server(server, stop_file):
    """Allow an owning local smoke harness to request graceful shutdown without HTTP writes."""
    async def check_stop():
        while not server.should_exit and (stop_file is None or not stop_file.exists()):
            await asyncio.sleep(0.1)
        app = server.config.app
        telemetry = (app.app if isinstance(app, ContainerIngress) else app).state.telemetry
        # Wake idle streams so Uvicorn can finish their chunked response before stopping workers.
        for subscriber in telemetry.subscribers:
            subscriber.closed = True
            if not subscriber.pending.full():
                subscriber.pending.put_nowait(None)
        server.should_exit = True

    task = asyncio.create_task(check_stop())
    try:
        await server.serve()
        if not server.started:
            raise RuntimeError("Flight Recorder failed to bind or start")
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=Path("frontend/dist"))
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--container", action="store_true", help="use the foreground Compose server")
    parser.add_argument("--stop-file", type=Path, help="owning local harness graceful-stop signal")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("invalid port")
    app = flight_recorder_app(args.dist, container=args.container)
    config = uvicorn.Config(app, host="0.0.0.0" if args.container else "127.0.0.1", port=args.port,
                            http="h11", ws="none", lifespan="on", proxy_headers=False,
                            access_log=False, timeout_graceful_shutdown=3)
    asyncio.run(run_server(uvicorn.Server(config), args.stop_file))


if __name__ == "__main__":
    main()
