import json
from datetime import UTC, datetime, timedelta

import pytest

from inferencelab.cli import _cloud_runtime
from inferencelab.config import load_config
from inferencelab.gate import CloudGate, OllamaGate, STATUS_SCHEMA
from inferencelab.http import HttpxTransport
from inferencelab.schema import ConfigError, GateRefused, Timeouts
from tests.test_runner_e2e import PLANS, plan, runtime_file


@pytest.mark.parametrize("path", sorted(PLANS.glob("*.toml")), ids=lambda path: path.stem)
def test_plans(path, tmp_path):
    config = load_config(path)
    assert config.experiment_id == path.name[:3]
    if config.sampling_policy == "formal":
        invalid = tmp_path / "invalid.toml"
        invalid.write_bytes(path.read_bytes().replace(b"measured = ", b"measured = 9"))
        with pytest.raises(ConfigError, match="matrix"):
            load_config(invalid)


def test_identity(tmp_path):
    with pytest.raises(ConfigError, match="loopback"):
        HttpxTransport("http://192.0.2.1")
    path = runtime_file(tmp_path, "E01", False)
    runtime = json.loads(path.read_bytes())
    for field, wrong in (("gpu", "other"), ("gpu_vram_mib", 16), ("prefix_caching", True), ("thinking", 0)):
        path.write_text(json.dumps(runtime | {field: wrong}))
        with pytest.raises(ConfigError):
            _cloud_runtime(path, load_config(plan("E01")))


def test_deadline_gate_fails_closed_and_never_dispatches_after_cutoff(tmp_path):
    moment = datetime(2026, 1, 1, tzinfo=UTC)
    elapsed = [0.0]
    stop = tmp_path / "STOP"
    for deadline, path in ((moment, stop), (moment.replace(tzinfo=None), stop),
                           (moment + timedelta(seconds=1), tmp_path / "missing" / "STOP")):
        with pytest.raises(ConfigError):
            CloudGate(deadline, path, clock_wall=moment.timestamp)
    gate = CloudGate(moment + timedelta(seconds=2), stop,
                               clock=lambda: elapsed[0], clock_wall=moment.timestamp)
    assert gate.bound_timeouts(Timeouts(3, 25, 12, 40)) == Timeouts(2, 2, 2, 2)
    stop.touch()
    with pytest.raises(GateRefused, match="stop file"):
        gate.check_presend()
    stop.unlink()
    elapsed[0] = 2
    with pytest.raises(GateRefused, match="deadline"):
        gate.check_running()
    gate.interrupted.set()
    with pytest.raises(GateRefused, match="interrupted"):
        gate.check_running()


@pytest.fixture
def monitor(tmp_path, monkeypatch):
    monkeypatch.setattr("inferencelab.gate.process_start_ticks", lambda pid: pid * 100000)
    gate = OllamaGate(tmp_path, "a" * 32, clock_wall=lambda: 1000)
    status = dict(schema=STATUS_SCHEMA, run_id=gate.expected_run_id, seq=2, unix_ms=1000000, faults=[],
                  profile="ollama", permit=True, inference_permit=True, phase="INFERENCE", tripped=False,
                  supervisor=dict(pid=1, start_ticks=100000), sampler=dict(pid=2, start_ticks=200000))
    (tmp_path / "status.json").write_text(json.dumps(status))
    assert gate.check_running()["seq"] == 2
    return gate, status


@pytest.mark.parametrize("change", [
    {"schema": ""}, {"run_id": "b" * 32}, {"seq": 1}, {"seq": "2"}, {"profile": "other"},
    {"permit": False}, {"inference_permit": 1}, {"tripped": True}, {"faults": ["bad"]}, {"phase": "READY"},
    {"unix_ms": 997999}, {"unix_ms": 1000501}, {"supervisor": {"pid": 1, "start_ticks": 110001}},
    {"sampler": {"pid": 3, "start_ticks": 200000}},
])
def test_status(monitor, tmp_path, change):
    gate, status = monitor
    (tmp_path / "status.json").write_text(json.dumps(status | change))
    with pytest.raises(GateRefused):
        gate.check_running()


@pytest.mark.parametrize("marker", ["finish", "tripped", "release", "stop-request"])
def test_marker(monitor, tmp_path, marker):
    (tmp_path / marker).touch()
    with pytest.raises(GateRefused):
        monitor[0].check_running()


def test_cold_admission(monitor, tmp_path):
    gate, status = monitor
    values = dict(ram={"available_mib": 3072}, gpu={"used_mib": 499}, disk={"c_free_bytes": 30000000000},
                  paging={}, docker={})
    for name, value in values.items():
        sample = dict(utc=datetime.fromtimestamp(1000, UTC).isoformat(), run_id=status["run_id"],
                      consecutive=3, ok=True, value=value)
        (tmp_path / f"{name}.latest.json").write_text(json.dumps(sample))
    assert gate.check_model_load()["cold_load_ram_mib"] == 3072
    for name, age in dict(ram=3, gpu=2.5, disk=3, paging=3, docker=6).items():
        path = tmp_path / f"{name}.latest.json"
        original = json.loads(path.read_bytes())
        expired = datetime.fromtimestamp(999.99 - age, UTC).isoformat()
        for change in ({"utc": expired}, {"consecutive": 2}, {"run_id": "b" * 32}):
            path.write_text(json.dumps(original | change))
            with pytest.raises(GateRefused):
                gate.check_presend()
        for field, limit in values[name].items():
            invalid = limit + (1 if name == "gpu" else -1)
            path.write_text(json.dumps(original | {"value": {field: invalid}}))
            gate.check_presend()
            with pytest.raises(GateRefused):
                gate.check_model_load()
        path.write_text(json.dumps(original))


def test_exclusive_registration(monitor, tmp_path):
    gate, _ = monitor
    path = tmp_path / "active-client.json"
    with gate.register_active_client("first"):
        assert json.loads(path.read_bytes())["request_id"] == "first"
        with pytest.raises(GateRefused), gate.register_active_client("second"):
            pytest.fail("second registration succeeded")
    assert not path.exists()
    with gate.register_active_client("third"):
        path.write_text("{}")
    assert path.read_text() == "{}"
