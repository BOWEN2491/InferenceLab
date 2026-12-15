"""Lifecycle authority for locally managed CPU Mock worker processes.

Responsibilities: process ownership, identity-bound probes and generation qualification.
Non-responsibilities: admission, lease accounting and telemetry publication.
Invariant: replacement requires the previous owned process to exit.
"""

import asyncio
import json
import os
import sys
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import asdict, dataclass, field, replace
from math import isfinite
from uuid import uuid4

import httpx
from starlette.applications import Starlette
from starlette.responses import Response
from starlette.routing import Route

from .serving import CHAT, CLAIM, HEALTH, STOPPED, Gateway, Settings, worker_client
from .serving_core import Control
from .serving_mock import MockProfile


@dataclass(frozen=True)
class WorkerSpec:
    name: str
    port: int
    model: str = "c1-mock"
    version: str = "1"
    capacity: int = 1
    profile: MockProfile = MockProfile()

    def __post_init__(self):
        if (not self.name or not 1 <= self.port <= 65535 or type(self.capacity) is not int
                or self.capacity < 1 or any(not text or not text.isascii() for text in (self.model, self.version))):
            raise ValueError("invalid mock worker configuration")


@dataclass
class _Process:
    spec: WorkerSpec
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    child: asyncio.subprocess.Process | None = None
    generation: str = ""
    session: str = ""
    qualified: bool = False


class PoolGateway(Gateway):
    def __init__(self, specs, settings, version, queue_limit, queue_timeout, probe_interval, trace, observe_state,
                 *, telemetry=None, native_workers=False):
        super().__init__(None, settings, trace, observe_state=observe_state, telemetry=telemetry)
        if (not specs or len({spec.name for spec in specs}) != len(specs)
                or len({spec.port for spec in specs}) != len(specs)):
            raise ValueError("the pool requires unique worker names and ports")
        if (type(queue_limit) is not int or queue_limit < 0 or
                any(not isfinite(value) or value <= 0 for value in (queue_timeout, probe_interval))):
            raise ValueError("invalid queue or probe limits")
        self.specs = specs
        self.version = version
        self.queue_limit = queue_limit
        self.queue_timeout = queue_timeout
        self.probe_interval = probe_interval
        self.processes = {}
        self.native_workers = native_workers

    async def launch(self, process):
        spec = process.spec
        process.generation = uuid4().hex
        process.session = uuid4().hex
        process.qualified = False
        process.child = None
        config = {
            "settings": asdict(replace(self.settings, model=spec.model)),
            "profile": asdict(spec.profile), "capacity": spec.capacity,
            "port": spec.port, "generation": process.generation, "version": spec.version,
        }
        executable = sys.executable
        options = {}
        if self.native_workers and os.name == "nt":
            # A venv redirector can outlive or be terminated ahead of the interpreter it launches.
            executable = sys._base_executable
            options["env"] = os.environ | {"__PYVENV_LAUNCHER__": sys.executable}
        process.child = await asyncio.create_subprocess_exec(
            executable, "-m", "inferencelab.serving_mock", json.dumps(config), **options,
        )

    async def stop(self, process):
        child = process.child
        if child is None:
            return
        if child.returncode is None:
            with suppress(ProcessLookupError):
                child.terminate()
        try:
            async with asyncio.timeout(2):
                await child.wait()
        except TimeoutError:
            with suppress(ProcessLookupError):
                child.kill()
            async with asyncio.timeout(2):
                await child.wait()
        self.apply(self.core.exited, process.spec.name, process.generation)

    @asynccontextmanager
    async def lifespan(self, app):
        self.core = Control({spec.name: spec.capacity for spec in self.specs},
                            model=self.settings.model, version=self.version,
                            queue_limit=self.queue_limit, queue_timeout=self.queue_timeout, observer=self.telemetry)
        self.processes = {spec.name: _Process(spec) for spec in self.specs}
        tasks = []
        async with AsyncExitStack() as stack:
            try:
                for name, process in self.processes.items():
                    self.clients[name] = await stack.enter_async_context(
                        worker_client(f"http://127.0.0.1:{process.spec.port}"))
                    await self.launch(process)
                    tasks.append(asyncio.create_task(self.monitor(process)))
                yield
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                await asyncio.gather(*self.cancels)
                await asyncio.gather(*(self.stop(process) for process in self.processes.values()))

    async def monitor(self, process):
        while True:
            async with process.lock:
                await self.probe(process)
            await asyncio.sleep(self.probe_interval)

    def matches_process(self, headers, process):
        return (headers.get("x-worker-generation") == process.generation
                and headers.get("x-worker-model") == self.settings.model
                and headers.get("x-worker-version") == self.version
                and headers.get("x-worker-capacity") == str(process.spec.capacity))

    async def probe(self, process):
        name = process.spec.name
        child = process.child
        if child is None:
            return
        if child.returncode is not None:
            await child.wait()
            self.apply(self.core.exited, name, process.generation)
            return
        client = self.clients[name]
        healthy = False
        bound = False
        with suppress(httpx.RequestError, TimeoutError):
            async with asyncio.timeout(self.settings.connect):
                async with client.stream("GET", HEALTH) as response:
                    compatible = self.matches_process(response.headers, process)
                    bound = compatible and response.headers.get("x-worker-session") == process.session
                    healthy = compatible and response.status_code == 204
                if not process.qualified and healthy and not self.core.workers[name].draining:
                    headers = {"x-worker-generation": process.generation, "x-worker-session": process.session}
                    async with client.stream("POST", CLAIM, headers=headers) as response:
                        if (child.returncode is None and response.status_code == 204
                                and self.matches_process(response.headers, process)
                                and response.headers.get("x-worker-session") == process.session):
                            process.qualified = self.apply(
                                self.core.qualify, process.generation, process.session, worker_id=name,
                                model=response.headers["x-worker-model"], version=response.headers["x-worker-version"],
                            )
                    return
        self.apply(self.core.health, name, process.generation, process.session, healthy and bound)
        if process.qualified and bound:
            for ticket in self.core.isolated(name):
                # A health response never settles a lease. Query exact stop evidence separately.
                with suppress(httpx.RequestError, TimeoutError):
                    async with asyncio.timeout(self.settings.connect):
                        async with client.stream("GET", STOPPED, headers=ticket.headers()) as response:
                            if response.status_code == 204 and self.matches(response.headers, ticket):
                                self.apply(self.core.stopped, ticket)

    async def drain_worker(self, request):
        name = request.path_params["worker"]
        if name not in self.processes:
            return Response(status_code=404)
        async with self.processes[name].lock:
            self.apply(self.core.drain, name)
        return Response(status_code=204)

    async def restart_worker(self, request):
        return Response(status_code=await self.replace_worker(request.path_params["worker"]))

    async def replace_worker(self, name):
        process = self.processes.get(name)
        if process is None:
            return 404
        async with process.lock:
            worker = self.core.workers[name]
            alive = process.child is not None and process.child.returncode is None
            busy = self.core.worker_counts(name)[1] or any(ticket.worker_id == name for ticket in self.relays)
            if not worker.draining or (alive and busy):
                return 409
            try:
                await self.stop(process)
                await self.launch(process)
            except (OSError, TimeoutError):
                return 503
            # Keep the old generation in the ledger until a qualifying claim arrives.
            # The replacement may now claim, without reopening the old generation.
            self.apply(self.core.allow_replacement, name)
        return 202


def pool_app(workers, settings=Settings(), *, version="1", queue_limit=8, queue_timeout=0.5,
             probe_interval=0.1, trace=None, observe_state=None, telemetry=None, operational_routes=True,
             native_workers=False):
    gateway = PoolGateway(tuple(workers), settings, version, queue_limit, queue_timeout, probe_interval,
                          trace, observe_state, telemetry=telemetry, native_workers=native_workers)
    routes = [Route(CHAT, gateway, methods=["POST"])]
    if operational_routes:
        routes.extend([
            Route("/_pool/{worker}/drain", gateway.drain_worker, methods=["POST"]),
            Route("/_pool/{worker}/restart", gateway.restart_worker, methods=["POST"]),
        ])
    app = Starlette(routes=routes, lifespan=gateway.lifespan)
    app.state.gateway = gateway
    return app
