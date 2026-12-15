"""Synthetic provider and sealed inputs. No live provider transport is constructed."""

import importlib.util
import json
import tarfile
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

import httpx
import pytest

from tests.test_pod_script import C5, C6, SHUTDOWN


spec = importlib.util.spec_from_file_location("controller", Path(__file__).parents[1] / "deploy/runpod/controller.py")
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
SECRET = "synthetic-credential-canary"


class Provider:
    def __init__(self):
        self.calls = []
        self.row = None
        self.change = {}
        self.lost = self.fail_delete = False
        self.expected_count = 1
        self.visible_count = None

    def __call__(self, request):
        method, path = request.method, request.url.path.removeprefix("/v2")
        self.calls.append((method, path))
        if method == "POST":
            if path == "/pods/exact-id/exec":
                assert str(json.loads(request.content)["command"][0]) == "nvidia-smi"
                return httpx.Response(200, json={"exitCode": 0, "timedOut": False, "truncated": False,
                                                "stdout": (c.GPU + "\n") * self.visible_count})
            assert path == "/pods" and c.ATTEMPT.exists()
            payload = json.loads(request.content)
            assert payload == c.read(c.ATTEMPT)["payload"]
            self.row = dict(payload, id="exact-id", status="RUNNING", createdAt=c.stamp(c.utc()),
                            template=None, cost=.6, args="")
            self.row.update(self.change)
            if self.lost:
                raise httpx.ReadTimeout(SECRET)
            return httpx.Response(201, json=self.row)
        if method == "DELETE":
            assert path == "/pods/exact-id"
            if self.fail_delete:
                return httpx.Response(500)
            self.row = None
            return httpx.Response(204)
        if path == "/pods/exact-id":
            return httpx.Response(200, json=self.row) if self.row else httpx.Response(404)
        if path == "/catalog/gpus/NVIDIA A40":
            assert request.url.params["count"] == str(self.expected_count)
            assert request.url.params["cloud"] == "SECURE"
        data = {
            "/account": {"id": "fixture"},
            "/billing/balance": {"billingMode": "PREPAID", "balanceAmount": 5},
            "/account/limits": {"spendRate": {"current": 0}},
            "/catalog/gpus/NVIDIA A40": {"id": c.GPU, "availability": "HIGH", "price": {"secure": .6}},
            "/catalog/templates/" + c.TEMPLATE: {"image": c.IMAGE, "serverless": False},
            "/catalog/datacenters": {"dataCenters": [{"podDiskPrice": {"containerDiskPerGbMonth": .1}}]},
            "/billing/pods": {"records": []},
        }
        for key in ("pods", "queuedPods", "networkVolumes", "globalVolumes", "externalVolumes"):
            endpoint = "".join("-" + x.lower() if x.isupper() else x for x in key)
            data["/" + endpoint] = {key: [self.row] if key == "pods" and self.row else [],
                                    "pagination": {"hasNextPage": False}}
        return httpx.Response(200, json=data[path])


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    plan = c.read(c.HERE / "plan.example.json")
    plan.update(run_id="test-run", checkpoint="a" * 40, controller_sha256=c.sha(Path(c.__file__)),
                approval_expires_utc=c.stamp(c.utc() + timedelta(minutes=10)))
    plan["payload_fixed"]["name"] = plan["run_id"]
    c.record(tmp_path / "launch-plan.json", plan)
    c.record(tmp_path / "historical-workloads.json", {"synthetic": True})
    archive = c.io.BytesIO()
    with c.tarfile.open(fileobj=archive, mode="w", pax_headers={"comment": plan["checkpoint"]}) as tar:
        for config in plan["source"]["configs"]:
            tar.add(c.REPO / config, arcname=config)
    monkeypatch.setattr(c.subprocess, "check_output", lambda args, cwd: archive.getvalue())
    pod = (c.HERE / "pod.sh").read_bytes().replace(b"\r\n", b"\n")
    cases = [dict(case=k, exit=x, engines_started=n, archive_hash_verified=a) for k, x, n, a in SHUTDOWN]
    return dict(pilot_sha256=c.hashlib.sha256(pod).hexdigest(), bash_syntax="PASS", shellcheck=False, cases=cases)


@pytest.mark.parametrize("fault", ["missing", "stale", "failed"])
def test_refuse_seal(inputs, tmp_path, fault):
    if fault == "stale":
        inputs["pilot_sha256"] = "0" * 64
    elif fault == "failed":
        inputs["cases"][0]["exit"] = 1
    if fault != "missing":
        c.record(tmp_path / "offline-acceptance.json", inputs)
    c.configure(tmp_path, None)
    with pytest.raises(c.NoGo, match="offline acceptance"):
        c.seal()


def test_preapproval_preflight_is_get_only(inputs, tmp_path):
    c.record(tmp_path / "offline-acceptance.json", inputs)
    assert c.main(["seal", "--run-dir", str(tmp_path)]) == 0
    plan_hash = c.sha(tmp_path / "launch-plan.json")
    c.configure(tmp_path, plan_hash)
    provider = Provider()
    with httpx.Client(transport=httpx.MockTransport(provider)) as client:
        c.quote_preflight(client)
        with pytest.raises(c.NoGo, match="Owner approval"):
            c.preflight(client)
    assert provider.calls and all(method == "GET" for method, _ in provider.calls)
    assert not c.APPROVAL.exists() and not c.ATTEMPT.exists()
    assert c.read(tmp_path / "preflight.json")["status"] == "PASS"


@pytest.mark.parametrize("fault", [None, "missing", "other_experiment"])
def test_e05_seal_binds_only_cache_configs_and_workloads(inputs, tmp_path, monkeypatch, fault):
    path = tmp_path / "launch-plan.json"
    workloads = tmp_path / "e05-workloads.json"
    plan = c.read(path)
    plan["phases"] = "cache"
    configs = ["experiments/plans/E05_cloud_formal.toml", "experiments/plans/E05_sglang_formal.toml"]
    plan["source"]["configs"] = configs + (
        ["experiments/plans/E01_sglang_formal.toml"] if fault == "other_experiment" else [])
    c.record(path, plan)
    c.record(tmp_path / "offline-acceptance.json", inputs)
    if fault != "missing":
        c.record(workloads, {"synthetic": True})
    archive = c.io.BytesIO()
    with c.tarfile.open(fileobj=archive, mode="w", pax_headers={"comment":plan["checkpoint"]}) as tar:
        for config in configs:
            tar.add(c.REPO / config, arcname=config)
    monkeypatch.setattr(c.subprocess, "check_output", lambda args, cwd: archive.getvalue())
    c.configure(tmp_path, None)
    if fault:
        with pytest.raises(c.NoGo, match="workload input" if fault == "missing" else "config list"):
            c.seal()
        return
    c.seal()
    assert c.read(path)["source"]["e05_workloads_sha256"] == c.sha(workloads)
    with c.tarfile.open(tmp_path / "source.tar.gz") as sealed:
        assert {x.name for x in sealed if x.isfile()} == {*configs, "workloads/e05-workloads.json"}
        assert sealed.extractfile("workloads/e05-workloads.json").read() == workloads.read_bytes()


@pytest.fixture
def session(tmp_path, capsys, inputs):
    path = tmp_path / "launch-plan.json"
    c.record(tmp_path / "offline-acceptance.json", inputs)
    assert c.main(["seal", "--run-dir", str(tmp_path)]) == 0
    c.configure(tmp_path, c.sha(path))
    receipt = c.read(tmp_path / "prepared-inputs.json")
    assert receipt["launcher_sha256"] == c.PLAN["launcher_sha256"] == c.sha(c.HERE / "launch.ps1")
    assert receipt["plan_sha256"] == c.sha(path)
    for config in c.PLAN["source"]["configs"]:
        assert c.PLAN["source"]["shipped_configs_sha256"][Path(config).name] == c.sha(c.REPO / config)
    c.record(c.APPROVAL, dict(run_id=c.RUN_ID, plan_sha256=c.PLAN_SHA, pods_write=True, auto_recharge=False))
    c.record(c.PREARM, {"account_id": "fixture"})
    c.record(tmp_path / "watcher-armed.json", {"pod_id": "exact-id"})
    provider = Provider()
    with httpx.Client(transport=httpx.MockTransport(provider), headers={"Authorization": SECRET}) as client:
        yield client, provider
    assert SECRET not in str(capsys.readouterr())
    assert all(SECRET.encode() not in p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())


def test_acceptance_binding(session):
    c.verify()
    path = c.ROOT / "offline-acceptance.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(c.NoGo, match="acceptance hash"):
        c.verify()


@pytest.mark.parametrize("fault", ["missing", "invalid", "expired", "hash", "source.tar.gz", "pod.sh", "sglang-cu129.txt"])
def test_no_create(session, monkeypatch, fault):
    client, provider = session
    if fault == "missing":
        c.APPROVAL.unlink()
    elif fault == "invalid":
        c.record(c.APPROVAL, {})
    elif fault == "expired":
        monkeypatch.setattr(c, "utc", lambda: c.as_time(c.PLAN["approval_expires_utc"]))
    elif fault == "hash":
        c.PLAN_PATH.write_bytes(c.PLAN_PATH.read_bytes() + b" ")
    else:
        (c.ROOT / fault).write_bytes(b"modified")
    for actor in (c.run, c.watch):
        with pytest.raises(c.NoGo):
            actor(client)
    assert not provider.calls and not c.ATTEMPT.exists()


@pytest.mark.parametrize("change", [
    {"cost": 1}, {"gpu": {"id": SECRET}}, {"disk": 81}, {"template": SECRET}, {"status": "EXITED"},
    {"mounts": {"network": [SECRET]}}, {"ports": [80]}, {"stopAt": None}, {"args": SECRET},
])
def test_reject_readback_and_spend_slot_once(session, change):
    client, provider = session
    provider.change = change
    with pytest.raises(c.NoGo, match="admission failed"):
        c.run(client)
    with pytest.raises(c.NoGo, match="spent"):
        c.run(client)
    assert provider.calls.count(("POST", "/pods")) == 1
    assert provider.calls.count(("DELETE", "/pods/exact-id")) == 1
    assert c.read(c.ROOT / "reconciliation.json")["termination_verified"]


@pytest.mark.parametrize("fail", [True, False])
def test_ambiguous_create_and_watcher_recovery(session, fail):
    client, provider = session
    provider.lost = True
    provider.fail_delete = fail
    with pytest.raises(c.NoGo if fail else httpx.ReadTimeout):
        c.run(client)
    assert provider.calls.count(("POST", "/pods")) == 1
    assert c.read(c.CREATE_ACK)["id"] == "exact-id"
    assert c.read(c.ROOT / "reconciliation.json")["termination_verified"] is not fail
    if fail:
        provider.fail_delete = False
        attempt = c.read(c.ATTEMPT)
        c.record(c.ATTEMPT, attempt | {"terminate_utc": c.stamp(c.utc())})
        c.watch(client)
        assert provider.calls.count(("DELETE", "/pods/exact-id")) == 2
        assert c.read(c.ROOT / "watcher-result.json")["termination_verified"]


def test_nullable_template_and_hard_deadline(session):
    client, provider = session
    stop = c.stamp(c.utc() + timedelta(minutes=5))
    pod = dict(id="exact-id", name=c.RUN_ID, stop_at_utc=stop)
    provider.row = dict(c.PLAN["payload_fixed"], id=pod["id"], stopAt=stop, template=None, status="RUNNING",
                        args="", cost=.6)
    response = c.call(client, "GET", c.pod_path(pod["id"]))
    assert c.readback_admission(response, pod, Decimal(".75"), Decimal(".01")) == Decimal(".6")
    with pytest.raises(c.NoGo, match="deadline"):
        c.wait_admission(client, pod, c.utc(), 1, 0)
    assert len(provider.calls) == 1


@pytest.mark.parametrize("readback,visible", [(2, 2), (1, 2), (2, 1), (None, 2)])
@pytest.mark.parametrize("phase,cases", [("c5", C5), ("c6", C6)])
def test_exact_two_gpu_admission_and_cleanup(inputs, tmp_path, monkeypatch, readback, visible, phase, cases):
    path = tmp_path / "launch-plan.json"
    plan = c.read(path)
    plan.update(engines="vllm", phases=phase, source={"configs": []},
                controls={"max_combined_usd_h": 1.5, "hard_budget_usd": 1.5, "max_lifecycle_minutes": 60})
    plan["payload_fixed"]["gpu"]["count"] = 2
    inputs["cases"].extend(dict(case=k, exit=x, engines_started=n, archive_hash_verified=a) for k, x, n, a in cases)
    c.record(path, plan)
    c.record(tmp_path / "offline-acceptance.json", inputs)
    c.configure(tmp_path, None)
    if phase == "c6":
        with pytest.raises(c.NoGo, match="qualified E05"):
            c.seal()
        (tmp_path / "source.tar.gz").unlink()
        c.record(tmp_path / "e05-workloads.json", {"synthetic": True})
    c.seal()
    if phase == "c6":
        with tarfile.open(tmp_path / "source.tar.gz") as bundle:
            assert bundle.extractfile("workloads/e05-workloads.json").read() == (
                tmp_path / "e05-workloads.json").read_bytes()
    c.configure(tmp_path, c.sha(path))
    c.record(c.APPROVAL, {"run_id": c.RUN_ID, "plan_sha256": c.PLAN_SHA, "pods_write": True,
                          "auto_recharge": False})
    provider = Provider()
    provider.expected_count = 2
    provider.visible_count = visible
    provider.change = {"cost": 1.2}
    if readback != 2:
        provider.change["gpu"] = {"id": c.GPU, **({"count": readback} if readback else {})}
    calls = []
    monkeypatch.setattr(c, "wait_watcher", lambda *args: None)
    monkeypatch.setattr(c, "bootstrap", lambda client, pod: calls.append(pod["id"]))
    monkeypatch.setattr(c, "monitor_pilot", lambda *_: c.record(c.RESULT, {"verified": True}))
    with httpx.Client(transport=httpx.MockTransport(provider)) as client:
        c.quote_preflight(client)
        assert c.read(tmp_path / "preflight.json")["gpu_usd_h"] == "1.2"
        if (readback, visible) == (2, 2):
            c.run(client)
            assert calls == ["exact-id"]
        else:
            with pytest.raises(c.NoGo, match="admission failed"):
                c.run(client)
            assert not calls
    assert provider.calls.count(("POST", "/pods")) == 1
    assert provider.calls.count(("DELETE", "/pods/exact-id")) == 1
    assert c.read(c.ROOT / "reconciliation.json")["termination_verified"]
