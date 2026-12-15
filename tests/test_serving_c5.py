import asyncio
import json
from contextlib import AsyncExitStack
from pathlib import Path
import socket
from time import time
from types import SimpleNamespace

import pytest
from starlette.responses import JSONResponse
from starlette.routing import Route

from inferencelab.serving_bench import loopback
from inferencelab.serving_c5 import VERSION, compare, holdout_plans, prompt_key, run_period
from inferencelab.serving_c5_run import Replica, Supervisor, inventory
from inferencelab.serving_core import Control, Outcome, POLICIES
from inferencelab.serving_study import workload
from inferencelab.serving_vllm import REVISION
from tests.test_serving_c4 import fixture


@pytest.mark.parametrize(("policy", "expected"), [
    ("round-robin", "a"), ("least-occupancy", "b"), ("token-aware", "b"),
])
def test_policy_uses_only_eligible_capacity_and_outstanding_work(policy, expected):
    core = Control({"a": 3, "b": 3}, policy=policy)
    for name in core.workers:
        assert core.qualify(name, name, worker_id=name)
    first = core.open("first", 0, 3)
    first.estimated_work = 100
    assert core.admit(first, 0) is None and first.ticket.worker_id == "a"
    lease = core.dispatch(first, 0)
    assert core.end(first, .1, Outcome.DISCONNECTED) == lease
    second = core.open("second", .2, 3)
    assert core.admit(second, .2) is None and second.ticket.worker_id == "b"
    assert core.stopped(core.dispatch(second, .2))
    third = core.open("third", .3, 3)
    assert core.admit(third, .3) is None and third.ticket.worker_id == expected
    core.drain(expected)
    assert core.dispatch(third, .4) is None
    assert third.status == 503 and core.worker_counts("a")[2] == 1


def test_token_policy_breaks_equal_occupancy_by_causal_work():
    core = Control({"a": 2, "b": 2}, policy="token-aware")
    for name in core.workers:
        core.qualify(name, name, worker_id=name)
    for i, cost in enumerate((200, 1)):
        request = core.open(str(i), 0, 2)
        request.estimated_work = cost
        core.admit(request, 0)
        core.dispatch(request, 0)
    request = core.open("new", 0, 2)
    core.admit(request, 0)
    assert request.ticket.worker_id == "b"


async def version(_):
    return JSONResponse({"version": VERSION})


def engine(fault=None):
    app = fixture(fault)
    app.routes.append(Route("/version", version))
    return app


PROMPT = ([{"role": "user", "content": "test"}], 256, "fixture")


def http_replica(url, generation):
    return SimpleNamespace(url=url, generation=generation, require_ready=lambda: generation)


def test_matched_http_policies_and_accounting():
    async def exercise():
        async with AsyncExitStack() as stack:
            replicas = {name: http_replica(await stack.enter_async_context(loopback(engine())), name)
                        for name in ("a", "b")}
            plan = workload("fixture", "holdout", ("steady", .15, 20), warmup_rate=2)
            plan["budgets"] = [32, 128, 32, 32, 32]
            plan["prompt_slots"] = [0] * len(plan["offsets_s"])
            arms = [await run_period(replicas, policy, plan, [PROMPT], {prompt_key(PROMPT[0]): 256}, (1, 4),
                                     {"ttfc_ms": 1000, "e2e_ms": 1000})
                    for policy in (*POLICIES, "least-occupancy")]
            assert all(arm["valid"] and arm["summary"]["windows"]["steady"]["planned"] == 3 for arm in arms)
            assert all({trace["worker_id"] for trace in arm["gateway_traces"]} == {"a", "b"} for arm in arms)
            assert compare(arms)["valid"]
            assert "null_delta" in compare(arms)["windows"]["steady"]["slo_goodput_rps_in_window"]

    asyncio.run(exercise())


def test_http_quarantine_peer_service_and_replacement(tmp_path):
    class FixtureSupervisor(Supervisor):
        async def stop(self, name):
            assert name == "a"
            await old.aclose()
            events.append("old-http-server-exited")

        async def start(self, name):
            assert events == ["old-http-server-exited"]
            self.replicas[name] = http_replica(new_url, "new")

    async def exercise():
        nonlocal new_url, old
        async with AsyncExitStack() as stack:
            old = await stack.enter_async_context(AsyncExitStack())
            old_url = await old.enter_async_context(loopback(engine("hang")))
            new_url = await stack.enter_async_context(loopback(engine()))
            peer = await stack.enter_async_context(loopback(engine()))
            supervisor = FixtureSupervisor(SimpleNamespace(out=tmp_path))
            supervisor.replicas = {"a": http_replica(old_url, "old"), "b": http_replica(peer, "other")}
            await supervisor.fault(PROMPT, {}, (1, 1))
        result = json.loads((tmp_path / "fault.json").read_text())
        assert result["quarantine"] == [1, 0, 1] and result["client_execution"] == "unknown"
        assert result["traces"][-1]["worker_generation"] == "new"

    old = new_url = None
    events = []
    asyncio.run(exercise())


def test_holdout_order_balanced_with_matched_null():
    designs = list(holdout_plans(4.5, 5103))
    assert len(designs) == 9
    for plan, arms in designs:
        assert sorted(arms) == sorted((*POLICIES, "least-occupancy"))
        assert len(plan["offsets_s"]) == len(plan["prompt_slots"]) == len(plan["budgets"])
    for start in (0, 3, 6):
        orders = [arms.copy() for _, arms in designs[start:start + 3]]
        # Each unique policy occurs exactly once per position before null insertion.
        assert len({next(policy for policy in arms if policy != "least-occupancy") for arms in orders}) == 2


@pytest.mark.parametrize("duplicate", [True, False])
def test_gpu_inventory_and_command_isolation(monkeypatch, duplicate):
    first, second = ("GPU-" + ch * 36 for ch in "ab")

    async def fake(*args, **kwargs):
        assert args == ("nvidia-smi", "--query-gpu=uuid,name,memory.total,memory.free",
                        "--format=csv,noheader,nounits")
        return f"{first}, NVIDIA A40, 46068, 45000\n{first if duplicate else second}, NVIDIA A40, 46068, 45000\n"

    monkeypatch.setattr("inferencelab.serving_c5_run.command", fake)
    if duplicate:
        with pytest.raises(RuntimeError, match="inventory"):
            asyncio.run(inventory())
        return
    gpus = asyncio.run(inventory())
    replicas = [Replica(gpu, 8000 + i) for i, gpu in enumerate(gpus)]
    assert [r.environment()["CUDA_VISIBLE_DEVICES"] for r in replicas] == [first, second]
    for i, replica in enumerate(replicas):
        assert replica.environment()["VLLM_SERVER_DEV_MODE"] == "0"
        argv = replica.command("/engine")
        assert argv[argv.index("--port") + 1] == str(8000 + i)
        assert argv.count(REVISION) == 2 and argv[argv.index("--max-num-seqs") + 1] == "2"
        assert argv[argv.index("--kv-cache-memory-bytes") + 1] == "1380188160"


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="requires Linux process groups")
@pytest.mark.parametrize("case", ["success", "occupied", "racing-listener", "exit-before-ready",
                                  "exit-during-health", "wrong-kv", "missing-kv"])
def test_supervisor_dual_replica_readiness(tmp_path, monkeypatch, case):
    from inferencelab import serving_c5_run as runner

    executable = tmp_path / "vllm"
    executable.write_text("""#!/usr/bin/python3
import http.server, json, os, subprocess, sys, time
from pathlib import Path
port = int(sys.argv[sys.argv.index("--port") + 1])
case = Path(__file__).with_name("case").read_text() if "b"*36 in os.environ["CUDA_VISIBLE_DEVICES"] else ""
if case == "exit-before-ready":
    sys.exit(27)
if case == "racing-listener":
    Path(__file__).with_name("racing").touch()
    time.sleep(30)
child = subprocess.Popen(["/bin/sleep", "120"])
Path(__file__).with_name(f"mock-{port}.json").write_text(json.dumps(
    {"gpu": os.environ["CUDA_VISIBLE_DEVICES"], "pgid": os.getpgrp(), "child": child.pid,
     "dev_mode": os.environ["VLLM_SERVER_DEV_MODE"]}))
if case != "missing-kv":
    print("GPU KV cache size: " + ("9,344" if case == "wrong-kv" else "9,360") + " tokens", flush=True)
class Health(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def do_GET(self):
        assert self.path == "/health"
        if case == "missing-kv":
            Path(__file__).with_name("probed-without-kv").touch()
        if case == "exit-during-health":
            os._exit(28)
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()
server = http.server.HTTPServer(("127.0.0.1", port), Health)
if case == "missing-kv":
    server.timeout = 1
    server.handle_request()
else:
    server.serve_forever()
""")
    executable.chmod(0o700)
    (tmp_path / "case").write_text(case)
    devices = ["GPU-" + c * 36 for c in "ab"]
    probed = []
    real_command = runner.command

    async def fake_gpu_commands(*args, **kwargs):
        if args[0] == "nvidia-smi":
            return "".join(f"{gpu}, NVIDIA A40, 46068, 45000\n" for gpu in devices)
        if args[1] == "-c":
            probed.append(kwargs["env"]["CUDA_VISIBLE_DEVICES"])
            return "2.13.0+cu129"
        return await real_command(*args, **kwargs)

    monkeypatch.setattr(runner, "command", fake_gpu_commands)
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda _: SimpleNamespace(free=50 * runner.GIB))

    async def exercise():
        supervisor = Supervisor(SimpleNamespace(out=tmp_path, deadline=time() + 120,
                                              stop_file=tmp_path/"STOP", vllm=str(executable)))
        supervisor.replicas = runner.select_replicas(devices)
        first, second = supervisor.replicas.values()
        ports = [first.port, second.port]
        foreign_contacts = []

        async def foreign_health(reader, writer):
            foreign_contacts.append(True)
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
            writer.close()
            await writer.wait_closed()

        try:
            if case == "occupied":
                async with await asyncio.start_server(foreign_health, "127.0.0.1", second.port):
                    with pytest.raises(RuntimeError, match="unavailable before startup"):
                        await supervisor.start_replicas()
                assert not probed and not foreign_contacts
                assert all(replica.process is None for replica in supervisor.replicas.values())
                return
            if case == "racing-listener":
                task = asyncio.create_task(supervisor.start_replicas())
                try:
                    async with asyncio.timeout(8):
                        while not (tmp_path / "racing").exists() and not task.done():
                            await asyncio.sleep(.005)
                    async with await asyncio.start_server(foreign_health, "127.0.0.1", second.port):
                        with pytest.raises(RuntimeError, match="listener identity mismatch"):
                            await task
                    assert not foreign_contacts
                finally:
                    if not task.done():
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
            elif case == "exit-before-ready":
                with pytest.raises(RuntimeError, match="exited|process identity|no longer live"):
                    await supervisor.start_replicas()
            elif case == "exit-during-health":
                with pytest.raises((RuntimeError, asyncio.IncompleteReadError, ConnectionError)):
                    await supervisor.start_replicas()
            elif case == "wrong-kv":
                with pytest.raises(RuntimeError, match="KV capacity mismatch"):
                    await supervisor.start_replicas()
            elif case == "missing-kv":
                with pytest.raises(RuntimeError, match="exited|process identity|no longer live"):
                    await supervisor.start_replicas()
                assert not (tmp_path / "probed-without-kv").exists()
            else:
                await supervisor.start_replicas()
            if case != "success":
                assert first.require_ready() and second.readiness is None
                assert len(list(tmp_path.glob("*.qualified.json"))) == 1
                return
            observations = [json.loads((tmp_path / f"mock-{port}.json").read_text()) for port in ports]
            assert [obs["gpu"] for obs in observations] == probed == devices
            assert all(obs["dev_mode"] == "0" for obs in observations)
            assert len({obs["pgid"] for obs in observations}) == 2
            for replica, obs in zip(supervisor.replicas.values(), observations, strict=True):
                proof = replica.require_ready()
                assert (proof.pgid, proof.gpu_uuid, proof.generation) == (obs["pgid"], obs["gpu"], replica.generation)
                assert proof.listener_inode > 0 and proof.health_socket_inode > 0
            old = second.require_ready()
            await supervisor.stop("worker-2")
            with pytest.raises(RuntimeError, match="stale or unverified"):
                second.require_ready()
            await supervisor.start("worker-2")
            new = second.require_ready()
            second.readiness = old
            with pytest.raises(RuntimeError, match="stale or unverified"):
                second.require_ready()
            second.readiness = new
            assert new.port == old.port and new.gpu_uuid == old.gpu_uuid and new.generation != old.generation
            assert new.listener_inode != old.listener_inode
            observations.append(json.loads((tmp_path / f"mock-{second.port}.json").read_text()))
            second.process.kill()
            await second.process.wait()
            with pytest.raises(RuntimeError, match="replica exited"):
                second.require_ready()
        finally:
            await asyncio.gather(*(supervisor.stop(name) for name in supervisor.replicas))
        for replica in supervisor.replicas.values():
            assert replica.process is None
        for obs in observations:
            child = Path("/proc", str(obs["child"]), "stat")
            assert not child.exists() or child.read_text().split(") ")[-1].startswith("Z")
        proofs = [json.loads(path.read_text()) for path in tmp_path.glob("*.exit.json")]
        assert {proof["pgid"] for proof in proofs if proof["verified_group_exit"]} == {x["pgid"] for x in observations}

    asyncio.run(exercise())
