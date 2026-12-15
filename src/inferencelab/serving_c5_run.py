"""Pod-local C5 supervisor. Every engine generation owns one GPU and process group."""

import argparse
import asyncio
import importlib.metadata as metadata
import json
import os
import re
import shutil
import signal
import socket
import sys
from contextlib import AsyncExitStack, suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter, time
from uuid import uuid4

from .serving import worker_client
from .serving_bench import loopback
from .serving_c5 import (VERSION, ReplicaGateway, arrival, attest, calibrate, compare,
                         holdout_plans, null_envelopes, prompt_key, run_period)
from .serving_vllm import MODEL, REVISION

GIB = 1024 ** 3
LOOPBACK = "0100007F"


def process_start(pgid):
    fields = (Path("/proc") / str(pgid) / "stat").read_text().rsplit(")", 1)[1].split()
    if fields[0] in ("Z", "X") or (int(fields[2]), int(fields[3])) != (pgid, pgid):
        raise RuntimeError("engine session leader is no longer live")
    return int(fields[19])


def tcp_sockets(port, state, peer=None):
    """Return IPv4 socket inodes for the loopback listener or exact peer."""
    local = f"{LOOPBACK}:{port:04X}"
    remote = f"{LOOPBACK}:{peer:04X}" if peer is not None else None
    addresses = {local} if peer is not None else {local, f"00000000:{port:04X}"}
    return [(fields[1], int(fields[9])) for line in Path("/proc/net/tcp").read_text().splitlines()[1:]
            if (fields := line.split())[1] in addresses and fields[3] == state
            and (remote is None or fields[2] == remote)]


def owns_socket(pgid, inode):
    if not inode:
        return False
    for fd in (Path("/proc") / str(pgid) / "fd").iterdir():
        with suppress(FileNotFoundError):
            if os.readlink(fd) == f"socket:[{inode}]":
                return True
    return False


def check_port_free(port):
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            # Match vLLM's restart behavior for sockets in TIME_WAIT.
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", port))
            probe.listen(1)
    except OSError as exc:
        raise RuntimeError(f"replica port {port} is unavailable before startup") from exc


@dataclass(frozen=True)
class Readiness:
    pgid: int
    start_ticks: int
    generation: str
    gpu_uuid: str
    port: int
    listener_inode: int
    health_socket_inode: int


@dataclass
class Replica:
    gpu: str
    port: int
    generation: str = ""
    process: asyncio.subprocess.Process | None = None
    readiness: Readiness | None = None
    cache_enabled: bool = False

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"

    def command(self, executable):
        cache = (["--enable-prefix-caching", "--enable-prompt-tokens-details"] if self.cache_enabled else
                 ["--no-enable-prefix-caching"])
        return [executable, "serve", MODEL, "--revision", REVISION, "--tokenizer-revision", REVISION,
                "--dtype", "bfloat16", "--max-model-len", "4096", "--max-num-seqs", "2",
                "--kv-cache-memory-bytes", "1380188160", "--block-size", "16", "--enforce-eager",
                *cache, "--host", "127.0.0.1", "--port", str(self.port)]

    def environment(self):
        return os.environ | {"CUDA_VISIBLE_DEVICES": self.gpu, "HF_HUB_OFFLINE": "1",
                             "VLLM_SERVER_DEV_MODE": "0"}

    def leader_start(self):
        if self.process is None or self.process.returncode is not None:
            raise RuntimeError("replica exited before identity verification")
        try:
            return process_start(self.process.pid)
        except (OSError, ValueError, IndexError) as exc:
            raise RuntimeError("cannot verify replica process identity") from exc

    def listener(self):
        sockets = tcp_sockets(self.port, "0A")
        if not sockets:
            return None
        if (len(sockets) != 1 or sockets[0][0] != f"{LOOPBACK}:{self.port:04X}" or
                not owns_socket(self.process.pid, sockets[0][1])):
            raise RuntimeError("replica listener identity mismatch")
        return sockets[0][1]

    def require_ready(self):
        proof = self.readiness
        if (proof is None or self.leader_start() != proof.start_ticks or self.process.pid != proof.pgid or
                (self.generation, self.gpu, self.port) != (proof.generation, proof.gpu_uuid, proof.port) or
                self.listener() != proof.listener_inode):
            raise RuntimeError("replica readiness is stale or unverified")
        return proof

    async def check_health(self):
        """Send health only after this connection's server socket belongs to the leader."""
        async with asyncio.timeout(3):
            reader, writer = await asyncio.open_connection("127.0.0.1", self.port, limit=8192)
            try:
                while True:
                    self.leader_start()
                    sockets = tcp_sockets(self.port, "01", writer.get_extra_info("sockname")[1])
                    if len(sockets) == 1 and owns_socket(self.process.pid, sockets[0][1]):
                        break
                    if reader.at_eof():
                        raise RuntimeError("replica health connection closed before identity verification")
                    await asyncio.sleep(.025)
                writer.write(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                await writer.drain()
                headers = await reader.readuntil(b"\r\n\r\n")
                status = headers.split(b"\r\n", 1)[0].split(b" ", 2)
                return sockets[0][1] if status[:2] == [b"HTTP/1.1", b"200"] else None
            finally:
                writer.close()
                await writer.wait_closed()


def select_replicas(devices, *, cache_enabled=False):
    with socket.socket() as first, socket.socket() as second:
        for listener in (first, second):
            listener.bind(("127.0.0.1", 0))
        return {f"worker-{i}": Replica(gpu, listener.getsockname()[1], cache_enabled=cache_enabled)
                for i, (gpu, listener) in enumerate(zip(sorted(devices), (first, second), strict=True), 1)}


async def command(*argv, env=None, timeout=10):
    process = await asyncio.create_subprocess_exec(*argv, env=env, stdout=asyncio.subprocess.PIPE)
    try:
        output, _ = await asyncio.wait_for(process.communicate(), timeout)
    finally:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.kill()
            await process.wait()
    if process.returncode != 0:
        raise RuntimeError(f"{argv[0]} failed")
    return output.decode()


async def inventory():
    data = await command("nvidia-smi", "--query-gpu=uuid,name,memory.total,memory.free",
                         "--format=csv,noheader,nounits")
    devices = {}
    for line in data.splitlines():
        uuid, name, total, free = (value.strip() for value in line.split(","))
        if (not re.fullmatch(r"GPU-[a-f0-9-]{36}", uuid) or uuid in devices or
                name != "NVIDIA A40" or int(total) < 44 * 1024):
            raise RuntimeError("unexpected GPU inventory")
        devices[uuid] = int(free)
    if len(devices) != 2:
        raise RuntimeError("C5 requires exactly two separate A40 UUIDs")
    return devices


async def group_live(pgid):
    rows = await command("ps", "-eo", "pgid=,stat=")
    return any(int(group) == pgid and not state.startswith("Z")
               for group, state in (line.split() for line in rows.splitlines()))


class Supervisor:
    def __init__(self, args):
        self.args = args
        self.replicas = {}

    def save(self, name, value):
        with (self.args.out / f"{name}.json").open("x", encoding="utf-8") as out:
            json.dump(value, out, allow_nan=False)

    def check(self, minimum=0):
        if self.args.stop_file.exists() or time() + minimum >= self.args.deadline:
            raise RuntimeError("C5 stop or workload cutoff")

    async def start_replicas(self):
        if len({replica.port for replica in self.replicas.values()}) != 2:
            raise RuntimeError("C5 requires two separate replica ports")
        for replica in self.replicas.values():
            check_port_free(replica.port)
        for name in self.replicas:
            await self.start(name)

    async def start(self, name):
        self.check(90)
        replica = self.replicas[name]
        engine_env = replica.environment()
        check_port_free(replica.port)
        if (replica.process is not None or (await inventory()).get(replica.gpu, 0) < 24 * 1024 or
                shutil.disk_usage(self.args.out).free < 20 * GIB):
            raise RuntimeError("C5 GPU or disk admission refused")
        probe = await command(sys.executable, "-c",
                              "import torch; assert torch.cuda.device_count()==1; "
                              "assert torch.cuda.get_device_name(0)=='NVIDIA A40'; "
                              "assert torch.cuda.get_device_capability(0)==(8,6); "
                              "assert torch.cuda.is_bf16_supported(including_emulation=False); "
                              "a=torch.ones((32,32),dtype=torch.bfloat16,device='cuda'); "
                              "assert ((a@a)==32).all().item(); print(torch.__version__)",
                              env=engine_env, timeout=35)
        if probe.strip() != "2.13.0+cu129":
            raise RuntimeError("unexpected Torch build")
        self.check(60)
        check_port_free(replica.port)
        replica.readiness = None
        generation = replica.generation = uuid4().hex
        label = f"{name}-{generation}"
        log = self.args.out / f"{label}.server.log"
        argv = replica.command(self.args.vllm)
        with log.open("xb") as out:
            spawn = asyncio.create_task(asyncio.create_subprocess_exec(
                *argv, env=engine_env, stdout=out, stderr=out, start_new_session=True))
            try:
                replica.process = await asyncio.shield(spawn)
            except asyncio.CancelledError:
                replica.process = await spawn
                raise
        pgid = replica.process.pid
        start_ticks = None
        try:
            start_ticks = replica.leader_start()
        finally:
            self.save(f"{label}.start", dict(gpu_uuid=engine_env["CUDA_VISIBLE_DEVICES"], command=argv,
                                            pgid=pgid, start_ticks=start_ticks, generation=generation,
                                            bf16_smoke=True, checked_at=time()))
        async with asyncio.timeout(240):
            while True:
                self.check()
                if replica.leader_start() != start_ticks:
                    raise RuntimeError("replica startup process identity changed")
                inode = replica.listener()
                if inode is not None:
                    counts = re.findall(r"GPU KV cache size: ([0-9,]+) tokens", log.read_text(errors="replace"))
                    if any(int(count.replace(",", "")) != 9360 for count in counts):
                        raise RuntimeError("replica KV capacity mismatch")
                    if counts:
                        health_inode = await replica.check_health()
                        if health_inode is not None:
                            replica.readiness = Readiness(pgid, start_ticks, generation,
                                                          engine_env["CUDA_VISIBLE_DEVICES"], replica.port,
                                                          inode, health_inode)
                            proof = replica.require_ready()
                            self.save(f"{label}.qualified", dict(kv_capacity_tokens=9360, checked_at=time(),
                                                                **asdict(proof)))
                            return
                await asyncio.sleep(.5)

    async def stop(self, name):
        replica = self.replicas[name]
        replica.readiness = None
        process = replica.process
        if process is None:
            return
        for sig, grace in ((signal.SIGTERM, 12), (signal.SIGKILL, 5)):
            if await group_live(process.pid):
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, sig)
            until = perf_counter() + grace
            while await group_live(process.pid) and perf_counter() < until:
                await asyncio.sleep(.1)
            if not await group_live(process.pid):
                async with asyncio.timeout(3):
                    await process.wait()
                self.save(f"{name}-{replica.generation}.exit", dict(pgid=process.pid,
                          verified_group_exit=True, checked_at=time()))
                replica.process = None
                return
        raise RuntimeError(f"replica process group remains live for {name}")

    async def fault(self, prompt, counts, weights):
        traces = []
        gateway = ReplicaGateway(self.replicas, "round-robin", counts, weights, traces.append)
        first, other = self.replicas
        async with loopback(gateway.app()) as url, worker_client(url) as client:
            row = await arrival(client, prompt, 128, 0, perf_counter(), disconnect=True)
            async with asyncio.timeout(5):
                while gateway.relays or not traces:
                    await asyncio.sleep(.01)
            old = self.replicas[first].generation
            lease, = gateway.core.isolated(first)
            session = lease.session
            quarantined = gateway.core.worker_counts(first)
            # A passing health check for the old generation cannot settle its lease.
            self.replicas[first].require_ready()
            (await gateway.clients[first].get("/health", timeout=3)).raise_for_status()
            gateway.apply(gateway.core.health, first, old, session, True)
            if (row["result"] != "disconnected" or traces[0]["worker_id"] != first or
                    quarantined != (1, 0, 1) or gateway.core.worker_counts(first) != quarantined):
                raise RuntimeError("fault did not prove cancellation quarantine")
            gateway.apply(gateway.core.drain, first)
            drained_at = perf_counter()
            canary = await arrival(client, prompt, 32, 1, perf_counter())
            async with asyncio.timeout(3):
                while len(traces) < 2:
                    await asyncio.sleep(.01)
            if canary["result"] != "success" or traces[-1]["worker_id"] != other:
                raise RuntimeError("healthy replica did not serve during peer drain")
            # Drain the old HTTP pool before binding a new generation at the same address.
            await gateway.clients[first].aclose()
            await self.stop(first)
            gateway.apply(gateway.core.exited, first, old)
            await self.start(first)
            async with worker_client(self.replicas[first].url) as fresh:
                gateway.clients[first] = fresh
                await gateway.qualify(first)
                if gateway.apply(gateway.core.stopped, lease):
                    raise RuntimeError("stale lease confirmation settled new-generation capacity")
                recovered = await arrival(client, prompt, 32, 2, perf_counter())
                async with asyncio.timeout(3):
                    while len(traces) < 3:
                        await asyncio.sleep(.01)
                if (recovered["result"] != "success" or traces[-1]["worker_id"] != first or
                        traces[-1]["worker_generation"] == old or gateway.core.counts != (4, 0, 0)):
                    raise RuntimeError("replacement generation failed the recovery canary")
        self.save("fault", dict(disconnect=row, client_execution="unknown", quarantine=quarantined,
                                healthy_canary=canary, recovered_canary=recovered, traces=traces,
                                drain_to_recovered_s=recovered["ended_at"] - drained_at))

    async def measure(self):
        self.check(120)
        if sys.version_info[:3] != (3, 12, 3) or metadata.version("vllm") != VERSION:
            raise RuntimeError("pinned runtime mismatch")
        devices = await inventory()
        cache_enabled = self.args.cache_workloads is not None
        self.replicas = select_replicas(devices, cache_enabled=cache_enabled)
        self.save("devices", devices)
        try:
            await self.start_replicas()
            if cache_enabled:
                from .serving_c6 import measure_cache
                compared_blocks = await measure_cache(self)
            else:
                compared_blocks = await self.measure_routing()
        finally:
            errors = [error for error in await asyncio.gather(*(self.stop(name) for name in self.replicas),
                      return_exceptions=True) if isinstance(error, BaseException)]
            if errors:
                raise RuntimeError("replica shutdown verification failed") from errors[0]
        self.save("acceptance", dict(verified_exit=True, compared_blocks=compared_blocks, complete=True))

    async def measure_routing(self):
        async with AsyncExitStack() as stack:
            for replica in self.replicas.values():
                replica.require_ready()
            clients = [await stack.enter_async_context(worker_client(replica.url))
                       for replica in self.replicas.values()]
            calibration_prompts = await attest(clients, 5101, 4)
            holdout = await attest(clients, 5102, 6)
            if {p[2] for p in calibration_prompts} & {p[2] for p in holdout}:
                raise RuntimeError("calibration and holdout prompts overlap")
            counts = {prompt_key(p[0]): p[1] for p in calibration_prompts + holdout}
            calibration = await calibrate(self.replicas, clients, calibration_prompts, counts)
        self.save("calibration", calibration)
        weights = calibration["weights"]
        await self.fault(calibration_prompts[0], counts, weights)
        schedule = list(holdout_plans(calibration["capacity"], 5103))
        self.save("schedule", schedule)
        blocks = {}
        for index, (plan, policies) in enumerate(schedule):
            arms = []
            for arm, policy in enumerate(policies):
                self.check(plan["windows"][-1]["end_s"] + 50)
                for replica in self.replicas.values():
                    replica.require_ready()
                result = await run_period(self.replicas, policy, plan, holdout, counts, weights, calibration["slo"])
                self.save(f"block-{index}-arm-{arm}", result)
                arms.append(result)
                if not result["valid"]:
                    raise RuntimeError("holdout arm invalid")
            comparison = compare(arms)
            self.save(f"block-{index}-comparison", comparison)
            blocks.setdefault(plan["name"], []).append(comparison)
        self.save("comparisons", {scenario: null_envelopes(rows) for scenario, rows in blocks.items()})
        return len(schedule)


async def run(args):
    args.out.mkdir(mode=0o700)
    supervisor = Supervisor(args)
    task = asyncio.create_task(supervisor.measure())
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, lambda: task.cancel() if task.cancelling() == 0 else None)
    try:
        while not task.done():
            if args.stop_file.exists() or time() >= args.deadline:
                if task.cancelling() == 0:
                    task.cancel()
            await asyncio.wait((task,), timeout=.5)
        await task
    finally:
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.remove_signal_handler(sig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm", required=True)
    parser.add_argument("--deadline", required=True, type=int)
    parser.add_argument("--stop-file", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cache-workloads", type=Path)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
