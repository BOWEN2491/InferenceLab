import csv
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import httpx
import pytest
from httpcore._backends.sync import SyncBackend

from inferencelab import cli
from inferencelab.config import load_config
from inferencelab.engines import OpenAICompatAdapter, SGLangAdapter
from inferencelab.fixtures import FixtureTransport
from inferencelab.gate import CloudGate
from inferencelab.http import HttpxTransport, InferenceClient
from inferencelab.schema import ConfigError, ErrorClass
from inferencelab.workload import MatchedWorkloads, attest_workloads, token_fingerprint, workload_id
from tests.test_http_engines import make_spec, sse


PLANS = Path(__file__).resolve().parents[1] / "experiments" / "plans"


def plan(name):
    return PLANS / f"{name}_cloud_pilot.toml"


def test_httpcore_trace_rechecks_deadline_before_writing_headers(tmp_path, monkeypatch):
    moment = datetime(2026, 1, 1, tzinfo=UTC)
    elapsed = [0.0]
    gate = CloudGate(moment + timedelta(seconds=2), tmp_path / "STOP",
                               clock=lambda: elapsed[0], clock_wall=moment.timestamp)
    writes = []

    def fake_connect(*args, **kwargs):
        elapsed[0] = 2
        return SimpleNamespace(close=lambda: None, get_extra_info=lambda key: None,
                               write=lambda buffer, timeout=None: writes.append(buffer))

    monkeypatch.setattr(SyncBackend, "connect_tcp", fake_connect)
    with HttpxTransport("http://127.0.0.1:8000", before_send=gate.check_presend) as transport:
        result = InferenceClient(OpenAICompatAdapter(), transport, gate).run(make_spec())
    assert elapsed[0] == 2
    assert result.error_class == ErrorClass.CANCELLED_GATE
    assert not writes


def runtime_file(tmp_path, name, cache):
    revision = "c1899de289a04d12100db370d81485cdf75e47ca"
    path = tmp_path / f"runtime-{name}-{cache}.json"
    path.write_text(json.dumps({
        "template_id": "runpod-torch-v280", "image": "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404",
        "gpu": "NVIDIA A40", "gpu_vram_mib": 46068, "driver_version": "595.112.07",
        "python_version": "3.12.3", "torch_version": "2.13.0+cu129", "cuda_version": "12.9",
        "vllm_version": "0.32.0+cu129", "model": "Qwen/Qwen3-0.6B", "model_revision": revision,
        "tokenizer_revision": revision, "dtype": "bfloat16", "max_model_len": 4096,
        "max_num_seqs": 2 if name == "E04" else 1, "kv_cache_memory_bytes": 1073741824,
        "enforce_eager": True, "thinking": False, "prefix_caching": cache, "block_size": 16,
    }), encoding="utf-8")
    return path


class MockEngine:
    def __init__(self, name, cache_setting, interrupt=None):
        self.name = name
        self.cache_setting = cache_setting
        self.fixtures = FixtureTransport()
        self.requests = []
        self.interrupt = interrupt
        self.parallel = Barrier(2, timeout=2)

    def __call__(self, request):
        path = request.url.path
        if path == "/metrics":
            config = ("" if self.cache_setting is None else
                      f'\nvllm:cache_config_info{{block_size="16",enable_prefix_caching="{self.cache_setting}"}} 1\n')
            return httpx.Response(200, text=self.fixtures.metrics_text() + config)
        body = json.loads(request.content)
        ids = self.fixtures.tokenize(body["messages"])
        if path == "/tokenize":
            return httpx.Response(200, json={"tokens": ids, "count": len(ids)})
        assert path == "/v1/chat/completions"
        self.requests.append(body)
        if self.interrupt:
            marker = self.interrupt

            class InterruptedStream(httpx.SyncByteStream):
                def __iter__(self):
                    yield (sse({"content": "partial result"}) + "\n\n").encode("utf-8")
                    marker.touch()
                    yield b"data: [DONE]\n\n"

            return httpx.Response(200, stream=InterruptedStream())
        if self.name == "E04" and len(self.requests) > 6:
            self.parallel.wait()
        if self.cache_setting is True:
            self.fixtures._record_cache(ids)
        completion = body["max_tokens"] if body.get("ignore_eos") else 3
        usage = {"prompt_tokens": len(ids), "completion_tokens": completion, "total_tokens": len(ids) + completion}
        reason = "length" if completion == body["max_tokens"] else "stop"
        lines = [sse({"role": "assistant"}), sse({"content": ""}), sse({"content": "three mocked tokens"}, usage=usage),
                 sse({}, reason=reason), sse(usage=usage), "data: [DONE]"]
        return httpx.Response(200, text="\n\n".join([*lines, ""]))


def invoke_cloud(tmp_path, monkeypatch, name, *, cache=False, metrics_setting=False, linux=True, stop=False,
                 interrupt=False, config_path=None, engine=None):
    marker = tmp_path / "STOP"
    engine = engine or MockEngine(name, metrics_setting, marker if interrupt else None)
    monkeypatch.setattr(cli, "sys", SimpleNamespace(platform="linux" if linux else "win32", stderr=sys.stderr))
    monkeypatch.setattr(cli, "HttpxTransport", lambda url, **kw: HttpxTransport(
        url, transport=httpx.MockTransport(engine), **kw))
    output = tmp_path / ("SYNTHETIC-" + name + str(cache) + str(metrics_setting))
    if stop:
        marker.touch()
    args = ["run-cloud", "--config", str(config_path or plan(name)), "--out", str(output), "--git-head", "a" * 40,
            "--deadline", (datetime.now(UTC) + timedelta(seconds=25)).isoformat(), "--stop-file", str(marker),
            "--runtime", str(runtime_file(tmp_path, name, cache))]
    if name == "E01":
        lifecycle = tmp_path / "lifecycle.jsonl"
        lifecycle.write_text('{"run_id":"test","event":"ENGINE_START","mono_ms":1}\n'
                             '{"run_id":"test","event":"READY","mono_ms":101}\n', encoding="utf-8")
        args.extend(("--lifecycle", str(lifecycle), "--lifecycle-run-id", "test"))
    rc = cli.main(args)
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
    return rc, output, manifest, engine


@pytest.mark.parametrize("name,prompts,budgets,requests", [
    ("E01", {256}, {32}, 4), ("E02", {128, 512, 2048}, {32}, 12), ("E03", {256}, {16, 64, 128}, 12),
])
def test_serial_pilots_and_reproducibility(tmp_path, monkeypatch, name, prompts, budgets, requests):
    rc, output, manifest, engine = invoke_cloud(tmp_path, monkeypatch, name)
    assert rc == 0
    assert manifest["execution_mode"] == "cloud-disposable"
    assert manifest["data_origin"] == "synthetic-fixture"
    assert manifest["git_head"] == "a" * 40 and manifest["config_sha256"] == load_config(plan(name)).config_sha256
    assert manifest["runtime"]["gpu"] == "NVIDIA A40"
    assert manifest["runtime"]["model_revision"] == manifest["runtime"]["tokenizer_revision"]
    assert manifest["started_utc"] < manifest["ended_utc"]
    assert manifest["sampling_policy"] == "pilot" and manifest["metric_definition"] == "client-arrival-v2"
    assert len(engine.requests) == requests
    assert {body["max_tokens"] for body in engine.requests} == budgets
    tolerance = load_config(plan(name)).token_tolerance
    for body in engine.requests:
        actual = len(engine.fixtures.tokenize(body["messages"]))
        assert any(abs(actual - target) <= tolerance for target in prompts)
        assert actual + body["max_tokens"] <= 4096
        if name == "E03":
            assert "ignore_eos" not in body
    with (output / "requests.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert all((row["completion_tokens"], row["finish_reason"]) ==
               (("3", "stop") if name == "E03" else ("32", "length")) for row in rows)
    assert all(row["strict_ttft_ms"] == "" and row["tpot_ms"] == "" for row in rows)
    assert {row["sample_kind"] for row in rows} == ({"pilot"} if name == "E01" else {"warmup", "pilot"})
    if name == "E01":
        assert all(body["messages"] == engine.requests[0]["messages"] for body in engine.requests)
        assert manifest["lifecycle_phases"]["durations_ms"]["engine_start_to_ready_ms"] == 100
        assert manifest["lifecycle_phases"]["durations_ms"]["engine_start_to_weights_loaded_ms"] is None
    if name == "E03":
        prompts = [body["messages"] for body in engine.requests]
        assert prompts[:4] == prompts[4:8] == prompts[8:]


def test_concurrency_pilot_pairs_inputs_and_separates_throughput(tmp_path, monkeypatch):
    rc, output, manifest, engine = invoke_cloud(tmp_path, monkeypatch, "E04")
    assert rc == 0 and manifest["runtime"]["max_num_seqs"] == 2
    ordered = [json.dumps(body, sort_keys=True) for body in engine.requests]
    assert sorted(ordered[:6]) == sorted(ordered[6:])
    with (output / "aggregate.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["condition"] for row in rows} == {"client-concurrency-1", "client-concurrency-2"}
    assert all(float(row["request_throughput_rps"]) > 0 for row in rows)


def test_prefix_pilot_requires_observed_cache_reuse(tmp_path, monkeypatch):
    arms = []
    for cache, observed, wanted in ((False, False, "DISABLED_CONTROL"), (True, True, "REUSE_VERIFIED"),
                                    (True, None, "INCONCLUSIVE"), (True, False, "INCONCLUSIVE")):
        rc, _, manifest, engine = invoke_cloud(tmp_path, monkeypatch, "E05", cache=cache, metrics_setting=observed)
        assert manifest["cache_assessment"] == wanted
        assert rc == (1 if cache and observed is False else 0)
        arms.append(engine.requests)
    assert arms[0] == arms[1] == arms[2] and len(arms[0]) == 4
    assert not arms[3]


def test_explicit_windows_refusal_and_stop_file_manifest(tmp_path, monkeypatch):
    rc, _, manifest, engine = invoke_cloud(tmp_path, monkeypatch, "E02", linux=False)
    assert rc == 2 and manifest is None and not engine.requests
    rc, output, manifest, engine = invoke_cloud(tmp_path, monkeypatch, "E02", stop=True)
    assert rc == 1 and manifest["status"] == "aborted" and not engine.requests
    assert "stop file present" in manifest["abort_reason"]
    assert (output / "raw.jsonl").read_text()


def test_cloud_concurrency_config_rejects_extra_slots(tmp_path):
    path = tmp_path / "invalid.toml"
    path.write_text(plan("E02").read_text().replace("[1]", "[1, 2]"), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


def test_cloud_stop_preserves_partial_stream_in_artifact(tmp_path, monkeypatch):
    rc, output, manifest, engine = invoke_cloud(tmp_path, monkeypatch, "E02", interrupt=True)
    assert rc == 1 and manifest["status"] == "aborted" and len(engine.requests) == 1
    row = json.loads((output / "raw.jsonl").read_text())
    assert row["error_class"] == ErrorClass.CANCELLED_GATE
    assert row["content_text"] == "partial result"
    assert any(event["kind"] == "content" for event in row["events"])


def _plan(name, size="pilot"):
    return PLANS / f"{name}_sglang_{size}.toml"


def test_approved_sample_matrix_and_generation_controls():
    plans = [load_config(_plan(f"E0{i}", "formal")) for i in range(1, 5)]
    assert sum(c.planned_measured() * (c.target_restarts or 1) for c in plans) == 270
    assert [load_config(_plan(f"E0{i}")).planned_measured() for i in range(1, 5)] == [2, 3, 3, 12]
    adapter = SGLangAdapter()
    body = adapter.build_body(make_spec(engine="sglang", max_tokens=32, min_tokens=32, ignore_eos=True))
    assert (body["max_tokens"], body["min_tokens"], body["ignore_eos"]) == (32, 32, True)
    assert body["seed"] == 42 and body["chat_template_kwargs"] == {"enable_thinking": False}
    endpoint, tokenize = adapter.tokenize_body(body["model"], body["messages"])
    assert endpoint == "/v1/tokenize" and "add_generation_prompt" not in tokenize


def test_sglang_final_usage_and_finish_reason():
    adapter = SGLangAdapter()
    assert adapter.parse_line(sse({"role": "assistant"}))[0].kind == "role"
    assert adapter.parse_line(sse({"content": "example"}))[0].content == "example"
    assert adapter.parse_line(sse({}, reason="length"))[-1].finish_reason == "length"
    event = adapter.parse_line(sse(usage={"prompt_tokens": 12, "completion_tokens": 3}))[0]
    assert event.engine_reported == {"sglang_final_usage": True} and event.usage.source == "sglang_usage"
    assert adapter.parse_line("data: [DONE]")[0].kind == "done"


def _matched_input(tmp_path, config, engine):
    rows = {}
    for point in config.points:
        for phase, count in (("warmup", config.warmups), ("measured", config.measured)):
            for index in range(count):
                messages = [{"role": "user", "content": "alpha " * (point.input_tokens - 4)}]
                tokens = len(engine.fixtures.tokenize(messages))
                slot = f"E02:{point.input_tokens}:{point.output_tokens}:{phase}:0:1:{index}"
                rows[slot] = {"messages": messages, "prompt_tokens": tokens, "workload_id": "a" * 16}
    path = tmp_path / "recovered.json"
    path.write_text(json.dumps({"seed": config.seed, "temperature": config.temperature,
                               "tokenizer_revision": config.model_revision, "source_commit": "a" * 40,
                               "source_archive_sha256": "b" * 64, "rows": rows}), encoding="utf-8")
    return path


class SGFixture(MockEngine):
    def __init__(self, fault):
        super().__init__("E02", False)
        self.fault = fault

    def __call__(self, request):
        path = request.url.path
        if path == "/health":
            return httpx.Response(200)
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "Qwen/Qwen3-0.6B"}]})
        if path == "/server_info":
            return httpx.Response(200, json={
                "version": "0.5.19", "disable_radix_cache": True, "cuda_graph_backend_prefill": "disabled",
                "cuda_graph_backend_decode": "default" if self.fault == "graph" else "disabled",
                "skip_server_warmup": True, "context_length": 4096,
                "max_running_requests": 1, "max_total_num_tokens": 9360, "dtype": "bfloat16",
                "kv_cache_dtype": "auto", "attention_backend": "triton", "sampling_backend": "pytorch",
            })
        if path == "/v1/tokenize":
            messages = json.loads(request.content)["messages"]
            tokens = self.fixtures.tokenize(messages)
            if self.fault == "tokens":
                tokens[-1] += 1  # Same count, different IDs.
            return httpx.Response(200, json={"tokens": tokens, "count": len(tokens)})
        if self.fault == "usage" and path == "/v1/chat/completions":
            self.requests.append(json.loads(request.content))
            return httpx.Response(200, text="\n\n".join([sse({"content": "a"}, reason="length"), "data: [DONE]", ""]))
        return super().__call__(request)


@pytest.mark.parametrize("engine,fault", [("vllm", None), ("sglang", None), ("sglang", "hit"),
                                         ("sglang", "salt"), ("sglang", "page")])
def test_e05_shared_workloads_and_salted_cache_accounting(tmp_path, monkeypatch, engine, fault):
    runtime = runtime_file(tmp_path, "E05", True)
    observed = json.loads(runtime.read_text())
    observed["kv_capacity_tokens"] = 9360
    observed.update(sglang_version="0.5.19", sglang_kernel_version="0.4.6.post1+cu129",
                    kv_cache_dtype="bfloat16", cuda_graph_disabled=True, health_generation_disabled=True)
    runtime.write_text(json.dumps(observed))
    prompts, pairs = {}, []
    for length in (512, 1024):
        for slot in range(10):
            key = f"{length}-{slot}"
            row = []
            for side in (0, 1):
                name = f"{key}-{side}"
                ids = [length, slot] + [3]*(length-2) + [4+side]*64
                prompts[name] = ids
                row.append({"messages": [{"role": "system", "content": key}, {"role": "user", "content": name}],
                            "sha256": token_fingerprint(ids)})
            pairs.append(dict(pair_id=workload_id([42, length, slot]), prefix_tokens=length,
                              salt=f"{length*10+slot:048x}", suffix_order="BA" if slot % 2 else "AB",
                              prompts=row[::-1] if slot % 2 else row))
    work = tmp_path / "e05.json"
    work.write_text(json.dumps(dict(model_revision=observed["model_revision"], seed=42, pairs=pairs)))
    requests, cache = [], {}
    counts = {"queries": 0, "hits": 0, "requests": 0}

    def handle(req):
        path = req.url.path
        if path == "/health":
            return httpx.Response(200)
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": observed["model"]}]})
        if path == "/server_info":
            return httpx.Response(200, json=dict(
                version="0.5.19", disable_radix_cache=False, cuda_graph_backend_decode="disabled",
                cuda_graph_backend_prefill="disabled", skip_server_warmup=True, context_length=4096,
                max_running_requests=1, max_total_num_tokens=9360, dtype="bfloat16", attention_backend="triton",
                sampling_backend="pytorch", kv_cache_dtype="bfloat16", page_size=3 if fault=="page" else 16,
                enable_cache_report=True, enable_hierarchical_cache=False))
        if path == "/metrics":
            if engine == "vllm":
                response = (f'vllm:cache_config_info{{block_size="16",enable_prefix_caching="True"}} 1\n'
                            f'vllm:prefix_cache_queries_total {counts["queries"]}\n'
                            f'vllm:prefix_cache_hits_total {counts["hits"]}\n')
            else:
                response = (f'sglang:prompt_tokens_total{{is_streaming="true"}} {counts["queries"]}\n'
                            f'sglang:num_requests_total{{is_streaming="true"}} {counts["requests"]}\n')
                if counts["hits"]:
                    response += f'sglang:cached_tokens_total{{cache_source="device"}} {counts["hits"]}\n'
            return httpx.Response(200, text=response)
        body = json.loads(req.content)
        name = body["messages"][-1]["content"]
        ids = prompts[name]
        if path in ("/tokenize", "/v1/tokenize"):
            return httpx.Response(200, json={"tokens": ids})
        assert path == "/v1/chat/completions"
        salt = body["cache_salt"]
        requests.append(body)
        key = body["messages"][0]["content"] if fault == "salt" else salt
        previous = cache.get(key)
        hits = len(ids) - (64 if previous != name else 0) if previous else 0
        if hits and fault == "hit":
            hits -= 16
        cache[key] = name
        counts["queries"] += len(ids)
        counts["hits"] += hits
        counts["requests"] += 1
        usage = dict(prompt_tokens=len(ids), completion_tokens=32)
        if hits:
            usage["prompt_tokens_details"] = {"cached_tokens": hits}
        return httpx.Response(200, text="\n\n".join(
            [sse({"content": "result"}), sse({}, reason="length"), sse(usage=usage), "data: [DONE]", ""]))

    monkeypatch.setattr(cli, "sys", SimpleNamespace(platform="linux", stderr=sys.stderr))
    monkeypatch.setattr(cli, "HttpxTransport", lambda url, **kw: HttpxTransport(
        url, transport=httpx.MockTransport(handle), **kw))
    monkeypatch.setattr("inferencelab.runner.sleep", lambda _: None)
    output = tmp_path / "SYNTHETIC-E05"
    config = PLANS / ("E05_cloud_formal.toml" if engine == "vllm" else "E05_sglang_formal.toml")
    rc = cli.main(["run-cloud", "--config", str(config), "--runtime", str(runtime), "--out", str(output),
                   "--deadline", (datetime.now(UTC) + timedelta(seconds=25)).isoformat(),
                   "--stop-file", str(tmp_path / "STOP"), "--git-head", "a"*40, "--cache-workloads", str(work)])
    if fault == "page":
        assert rc == 2 and not requests
        return
    manifest = json.loads((output / "manifest.json").read_text())
    if fault:
        assert rc == 1 and manifest["aggregate"]["measured"] == 0
        assert len(requests) == (2 if fault == "hit" else 3)
        return
    assert rc == 0 and manifest["aggregate"]["completed"] == 40 and manifest["aggregate"]["warmups"] == 6
    assert manifest["formal_analysis"]["complete_valid_cache_pairs"] == 20
    assert all(requests[n]["cache_salt"] == requests[n+1]["cache_salt"] for n in range(6,46,2))
    assert len({req["cache_salt"] for req in requests}) == 24


@pytest.mark.parametrize("fault,rc", [(None, 0), ("graph", 2), ("tokens", 1), ("usage", 1)])
def test_cloud_sglang_requires_readback_matched_tokens_and_final_usage(tmp_path, monkeypatch, fault, rc):
    config_path = _plan("E02")
    engine = SGFixture(fault)
    manifest = tmp_path / "matched.json"
    ref = load_config(PLANS / "E02_cloud_pilot.toml")
    monkeypatch.setattr(cli, "sys", SimpleNamespace(platform="linux", stderr=sys.stderr))
    monkeypatch.setattr(cli, "HttpxTransport", lambda url, **kw: HttpxTransport(
        url, transport=httpx.MockTransport(engine), **kw))
    assert cli.main(["run-cloud", "--config", str(plan("E02")), "--out", str(manifest),
                     "--deadline", (datetime.now(UTC) + timedelta(seconds=20)).isoformat(),
                     "--git-head", "a" * 40, "--runtime", str(runtime_file(tmp_path, "E02", False)),
                     "--stop-file", str(tmp_path / "STOP"), "--comparison-session", "pod-evidence",
                     "--attest-workloads", str(_matched_input(tmp_path, ref, engine))]) == 0
    runtime = runtime_file(tmp_path, "E02", False)
    facts = json.loads(runtime.read_bytes())
    facts.update(sglang_version="0.5.19", sglang_kernel_version="0.4.6.post1+cu129",
                 kv_capacity_tokens=9360, kv_cache_dtype="bfloat16", cuda_graph_disabled=True,
                 health_generation_disabled=True)
    runtime.write_text(json.dumps(facts), encoding="utf-8")
    out = tmp_path / "SYNTHETIC-sglang"
    assert cli.main(["run-cloud", "--config", str(config_path), "--out", str(out),
                     "--deadline", (datetime.now(UTC) + timedelta(seconds=20)).isoformat(),
                     "--git-head", "a" * 40, "--runtime", str(runtime), "--stop-file", str(tmp_path / "STOP"),
                     "--matched-workloads", str(manifest), "--comparison-session", "pod-evidence"]) == rc
    if fault in ("graph", "tokens"):
        assert engine.requests == []
    if fault is None:
        result = json.loads((out / "manifest.json").read_bytes())
        assert result["aggregate"]["completed"] == 3 and len(engine.requests) == 6
        assert result["matched_workloads"]["reference_session"] == "pod-evidence"
        row = json.loads((out / "raw.jsonl").read_text().splitlines()[0])
        assert row["engine_reported"]["sglang_final_usage"] is True
        assert row["metrics"]["strict_ttft_ms"] is None and row["metrics"]["itl_ms"] is None
    if fault == "usage":
        rows = [json.loads(line) for line in (out / "raw.jsonl").read_text().splitlines()]
        assert all(row["error_class"] == ErrorClass.PROTOCOL_ERROR for row in rows)


def test_reference_session_must_match(tmp_path):
    ref = load_config(PLANS / "E02_cloud_pilot.toml")
    config = load_config(_plan("E02"))
    engine = SGFixture(None)
    path = tmp_path / "matched.json"
    attest_workloads(_matched_input(tmp_path, ref, engine), path, ref, "test-pod-a", engine.fixtures.tokenize)
    with pytest.raises(ConfigError, match="from this session"):
        MatchedWorkloads(path, config, "test-pod-b")


@pytest.mark.parametrize("name", ["E01", "E02", "E03", "E04", "E05"])
def test_fixture_csv_and_report(tmp_path, monkeypatch, name):
    output = tmp_path / ("SYNTHETIC-" + name)
    config = load_config(plan(name))
    assert cli.main(["run-fixture", "--config", str(plan(name)), "--out", str(output)]) == 0
    manifest = json.loads((output / "manifest.json").read_bytes())
    assert manifest["data_origin"] == "synthetic-fixture"
    assert manifest["aggregate"]["completed"] == config.planned_measured()
    with (output / "requests.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    measured = [row for row in rows if row["phase"] == "measured"]
    assert len(measured) == config.planned_measured()
    assert len(rows) - len(measured) == manifest["aggregate"]["warmups"]
    if name == "E04":
        assert {row["client_concurrency"] for row in rows} == {"1", "2"}
        raw = [json.loads(line) for line in (output / "raw.jsonl").read_bytes().splitlines()]
        pairs = [row for row in raw if row["tags"]["client_concurrency"] == 2]
        assert all(max(a["t0_ns"], b["t0_ns"]) < min(a["t_end_ns"], b["t_end_ns"])
                   for a, b in zip(pairs[::2], pairs[1::2]))
    if name == "E05":
        assert manifest["cache_assessment"] == "REUSE_VERIFIED"
    if name == "E02":
        monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path))
        assert cli.main(["report", "--run", str(output)]) == 0
        assert "SYNTHETIC" in (output / "summary.md").read_text(encoding="utf-8")
        assert any(p.read_bytes().startswith(b"\x89PNG") for p in output.rglob("*.png"))


@pytest.mark.parametrize("change", [{"prompt_tokens": 1}, {"completion_tokens": 1}, {"missing_usage": True}])
def test_three_bad_usage_records_abort(tmp_path, monkeypatch, change):
    from inferencelab.fixtures import FixtureOptions
    monkeypatch.setattr(cli, "FixtureTransport", lambda **kw: FixtureTransport(options=FixtureOptions(**change), **kw))
    out = tmp_path / "SYNTHETIC-aborted"
    args = ["run-fixture", "--config", str(plan("E02")), "--out"]
    assert cli.main(args + [str(tmp_path / "unlabelled")]) == 2
    assert cli.main(args + [str(out)]) == 1
    assert len((out / "raw.jsonl").read_bytes().splitlines()) == 3
    assert "3 consecutive" in json.loads((out / "manifest.json").read_bytes())["abort_reason"]
