import csv
import json
import math
import unittest
from dataclasses import replace
from threading import Lock

import pytest

from inferencelab.analysis import aggregate_run, compare, compare_scaling, engine_start_summary, request_metrics, summarize
from inferencelab.config import R35_MODEL, R35_REVISION, load_config
from inferencelab.engine_metrics import delta, snapshot
from inferencelab.schema import ConfigError, ErrorClass, RequestResult, Usage
from inferencelab.workload import (
    CalibratedPrompt, WorkloadGenerator, build_prompt_for_tokens, classify_cache,
    common_prefix_len, expected_hit_tokens, prefix_messages, workload_id,
)
from tests.test_http_engines import make_spec
from tests.test_runner_e2e import MockEngine, PLANS, invoke_cloud


def formal_plan(name):
    return PLANS / f"{name}_cloud_formal.toml"


def test_e05_comparison_uses_verified_pairs_only(tmp_path):
    dirs = [tmp_path / engine for engine in ("vllm", "sglang")]
    runtime = dict(gpu="NVIDIA A40", model_revision="pinned", tokenizer_revision="pinned", dtype="bfloat16",
                   max_model_len=4096, max_num_seqs=1, kv_capacity_tokens=9360, prefix_caching=True)
    for path, difference in zip(dirs, (-3, -8)):
        path.mkdir()
        pair = dict(pair_id="same", prefix_tokens=512, suffix_order="AB", valid=True,
                    warm_minus_cold_ms={"ttfc_ms": difference, "e2e_ms": difference*2})
        manifest = dict(engine=path.name, experiment_id="E05", data_origin="synthetic-fixture",
                        runtime=runtime, cache_workloads_sha256="f"*64, cache_pairs=[pair,
                        pair | dict(pair_id="rejected", valid=False)])
        (path / "manifest.json").write_text(json.dumps(manifest))
        (path / "raw.jsonl").touch()
    result = compare(*dirs)["conditions"]
    assert result["512"]["paired"] == 1 and result["1024"]["paired"] == 0
    assert result["512"]["sglang_minus_vllm_warm_minus_cold_ms"]["ttfc_ms"]["p50"] == -5


def test_r35_compares_the_cache_savings_of_identical_verified_pairs(tmp_path):
    for engine in ("vllm", "sglang"):
        for scale in (False, True):
            suffix = "-4b" if scale else ""
            arm = tmp_path / f"{engine}-e05{suffix}"
            arm.mkdir()
            model, revision = (R35_MODEL, R35_REVISION) if scale else ("Qwen/Qwen3-0.6B", "baseline")
            runtime = dict(gpu="NVIDIA A40", driver_version="595.112.13", model=model, model_revision=revision,
                           tokenizer_revision=revision, dtype="bfloat16", max_model_len=4096, max_num_seqs=1,
                           kv_capacity_tokens=9360, prefix_caching=True)
            manifest = dict(engine=engine, experiment_id="E05", data_origin="synthetic-fixture", runtime=runtime,
                            status="complete", git_head="a"*40, cache_workloads_sha256="f"*64, cache_pairs=[
                                dict(pair_id=f"{length}-{n}", prefix_tokens=length, suffix_order="AB", valid=True,
                                     warm_minus_cold_ms={"ttfc_ms": -6 if scale else -2, "e2e_ms": -3 if scale else -1})
                                for length in (512, 1024) for n in range(10)])
            (arm / "manifest.json").write_text(json.dumps(manifest))
            (arm / "raw.jsonl").touch()
    results = compare_scaling(tmp_path)
    for conditions in results["engines"].values():
        for summary in conditions.values():
            assert summary["paired"] == 10
            assert summary["4b_minus_0_6b_cache_savings_ms"]["ttfc_ms"]["p50"] == 4
            assert summary["4b_minus_0_6b_cache_savings_ms"]["e2e_ms"]["p50"] == 2
    manifest["cache_pairs"][0]["valid"] = False
    (arm / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="ten verified matched pairs"):
        compare_scaling(tmp_path)


def test_approved_matrix_and_quantiles():
    plans = [load_config(formal_plan(f"E0{n}")) for n in range(1, 6)]
    assert [plan.planned_measured() for plan in plans] == [6, 90, 90, 60, 40]
    assert (plans[0].target_restarts, plans[3].blocks) == (5, 5)
    assert all(plan.force_output_tokens and plan.sampling_policy == "formal" for plan in plans)
    sample = summarize([1, 2, None, 7, 8], formal=True)
    assert (sample["p50"], sample["iqr"], sample["min"], sample["max"]) == (4.5, 5.5, 1, 8)
    assert "p99" not in sample


class SuffixOptions(WorkloadGenerator):
    def _words(self, length, key):
        _, (_, condition, variant) = key
        return " ".join([f"{'double' if variant == 0 else 'single'}-{condition}"] * length)


def tokenize_rendered(messages, *, exact=False, distinct=True, boundary_stable=True):
    words = messages[-1]["content"].split()
    ids = list(range(512)) + [3000]
    for word in words:
        base = 5000 if "warm" in word and distinct else 4500
        if not boundary_stable and "warm" in word:
            ids[511] = 9000
        ids.extend([base, base + 1] if word.startswith("double") or not exact else [base])
    return ids


def test_alternate_suffix_validates_rendered_length_and_pair_identity():
    prefix = CalibratedPrompt(prefix_messages("fixed", ""), 512, 512)
    attempts = {}
    (cold, a), (warm, b) = SuffixOptions(42).cache_pair(
        prefix, 64, lambda messages: tokenize_rendered(messages, exact=True), key="paired", attempts=attempts)
    assert cold.calibrated_tokens == warm.calibrated_tokens == len(a) == len(b) == 576
    assert cold.messages[0] == warm.messages[0] == prefix.messages[0]
    assert a[:512] == b[:512] and a[512:] != b[512:]
    assert attempts["cold"] > 2 and attempts["warm"] > 2


@pytest.mark.parametrize("tokenizer", [
    tokenize_rendered,
    lambda messages: tokenize_rendered(messages, exact=True, distinct=False),
    lambda messages: tokenize_rendered(messages, exact=True, boundary_stable=False),
])
def test_alternate_suffix_rejects_unreachable_or_uncontrolled_pair(tokenizer):
    prefix = CalibratedPrompt(prefix_messages("fixed", ""), 512, 512)
    attempts = {}
    with pytest.raises(ConfigError, match="controlled 576-token prompt"):
        SuffixOptions(42).cache_pair(prefix, 64, tokenizer, key="paired", attempts=attempts)
    assert 0 < sum(attempts.values()) <= 256


class FormalConcurrencyEngine(MockEngine):
    def __init__(self):
        super().__init__("formal-E04", False)
        self.dispatches = 0
        self.lock = Lock()

    def __call__(self, request):
        if request.url.path == "/v1/chat/completions":
            with self.lock:
                block, slot = divmod(self.dispatches, 16)
                self.dispatches += 1
            if (slot >= 8) != bool(block % 2):
                self.parallel.wait()
        return super().__call__(request)


@pytest.mark.parametrize("name, expected, warmups", [("E01", 6, 0), ("E02", 90, 9), ("E03", 90, 9)])
def test_formal_serial_count_and_compatible_report(tmp_path, monkeypatch, name, expected, warmups):
    from inferencelab.report import text_summary

    rc, output, manifest, engine = invoke_cloud(tmp_path, monkeypatch, name, config_path=formal_plan(name))
    assert rc == 0 and manifest["sampling_policy"] == "formal"
    assert (manifest["aggregate"]["planned"], manifest["aggregate"]["attempted"],
            manifest["aggregate"]["valid"], manifest["aggregate"]["warmups"]) == (expected, expected, expected, warmups)
    assert len(engine.requests) == expected + warmups
    assert "Sampling policy · formal" in text_summary(output)
    if name == "E03":
        assert all(row["complete_pairs"] == 30 for row in manifest["formal_analysis"]["paired_output_differences"])
        assert manifest["generation"]["conditions"] == [
            {"max_tokens": tokens, "min_tokens": tokens, "ignore_eos": True} for tokens in (16, 64, 128)]
        assert all(body["min_tokens"] == body["max_tokens"] and body["ignore_eos"] for body in engine.requests)
        groups = [[body["messages"] for body in engine.requests if body["max_tokens"] == n] for n in (16, 64, 128)]
        assert groups[0] == groups[1] == groups[2]
    if name == "E01":
        summary = engine_start_summary([manifest])
        assert (summary["valid_paired_starts"], summary["incomplete_starts"]) == (1, 4)


def test_block_level_throughput_overlap_and_order(tmp_path, monkeypatch):
    rc, output, manifest, _ = invoke_cloud(tmp_path, monkeypatch, "E04", config_path=formal_plan("E04"),
                                            engine=FormalConcurrencyEngine())
    assert rc == 0 and manifest["aggregate"]["valid"] == 60
    analysis = manifest["formal_analysis"]
    assert [block["condition_order"] for block in analysis["concurrency_paired_blocks"]] == [[1, 2], [2, 1]]*2+[[1, 2]]
    assert all(block["matched"] and block["throughput_difference_2_minus_1"] is not None
               for block in analysis["concurrency_paired_blocks"])
    for row in analysis["conditions"]:
        assert (row["planned"], row["attempted"], row["valid"], row["warmups"]) == (6, 6, 6, 2)
        assert row["aggregate_output_tps"] == pytest.approx(192 / row["window_s"])
        assert len(row["overlap"]) == (3 if row["condition"].endswith("-2") else 0)
    with (output / "aggregate.csv").open(newline="") as source:
        assert all(row["sampling_block"] and not row["e2e_p99_ms"] for row in csv.DictReader(source))


def test_formal_e05_requires_observed_cache_configuration(tmp_path, monkeypatch):
    rc, _, manifest, engine = invoke_cloud(tmp_path, monkeypatch, "E05", config_path=formal_plan("E05"),
                                            cache=True, metrics_setting=None)
    assert rc == 1 and not engine.requests
    assert manifest["cache_assessment"] == "INCONCLUSIVE"
    assert manifest["formal_analysis"]["incomplete_cache_pairs"] == 20


def test_formal_cache_arms_pair_the_same_prompts_and_verify_counters(tmp_path, monkeypatch):
    pairs = []
    for enabled in (False, True):
        rc, _, manifest, engine = invoke_cloud(tmp_path, monkeypatch, "E05", config_path=formal_plan("E05"),
                                               cache=enabled, metrics_setting=enabled)
        assert rc == 0 and len(engine.requests) == 40
        assert manifest["formal_analysis"]["complete_valid_cache_pairs"] == 20
        observations = manifest["cache_pairs"]
        assert len({item["shared_prefix_sha256"] for item in observations}) == 20
        for item in observations:
            assert item["prompt_tokens"] == item["prefix_tokens"] + 64
            assert item["cold_suffix_sha256"] != item["warm_suffix_sha256"]
            assert item["shared_token_prefix"] >= item["prefix_tokens"]
            if enabled:
                assert item["counter_deltas"]["warm"]["hits"] == item["aligned_warm_tokens"]
                assert item["cold_evidence"] == "MISS"
        pairs.append([(item["pair_id"], item["cold_prompt_sha256"], item["warm_prompt_sha256"]) for item in observations])
    assert pairs[0] == pairs[1]


def test_formal_cache_misses_preserve_incomplete_pairs_without_replacement(tmp_path, monkeypatch):
    engine = MockEngine("E05", True)

    def miss(ids):
        engine.fixtures.queries += len(ids)
        return 0

    monkeypatch.setattr(engine.fixtures, "_record_cache", miss)
    rc, _, manifest, _ = invoke_cloud(tmp_path, monkeypatch, "E05", config_path=formal_plan("E05"),
                                     cache=True, engine=engine)
    assert rc == 0 and len(engine.requests) == 40 and manifest["aggregate"]["valid"] == 40
    assert manifest["cache_assessment"] == "INCONCLUSIVE"
    assert manifest["formal_analysis"]["complete_valid_cache_pairs"] == 0
    assert manifest["formal_analysis"]["incomplete_cache_pairs"] == 20


def test_formal_interruption_accounts_for_all_planned_samples(tmp_path, monkeypatch):
    rc, output, manifest, engine = invoke_cloud(tmp_path, monkeypatch, "E02", config_path=formal_plan("E02"),
                                               interrupt=True)
    assert rc == 1 and len(engine.requests) == 1
    assert (manifest["aggregate"]["planned"], manifest["aggregate"]["valid"],
            manifest["aggregate"]["incomplete"]) == (90, 0, 90)
    assert len(manifest["formal_analysis"]["conditions"]) == 3
    assert json.loads((output / "raw.jsonl").read_text())["content_text"] == "partial result"


@pytest.mark.parametrize("matched", [True, False])
def test_compare_session_and_relative_denominators(tmp_path, capsys, matched):
    from inferencelab.cli import main

    a, b = (tmp_path / name for name in ("vllm", "sglang"))
    runtime = {"gpu": "NVIDIA A40", "model_revision": "rev", "tokenizer_revision": "rev", "dtype": "bfloat16",
               "max_model_len": 4096, "max_num_seqs": 1, "kv_capacity_tokens": 9360, "prefix_caching": False}
    for path, latency in ((a, 2), (b, 1)):
        path.mkdir()
        manifest = {"engine": path.name, "experiment_id": "E03", "data_origin": "real",
                    "workload": {"measured": 1}, "runtime": runtime,
                    "matched_workloads": {"reference_session": "same-test-pod", "manifest_sha256": "a" * 64}}
        if not matched:
            del manifest["matched_workloads"]
        (path / "manifest.json").write_text(json.dumps(manifest))
        (path / "raw.jsonl").write_text(json.dumps({
            "phase": "measured", "error_class": "OK", "t0_ns": 0, "t_end_ns": latency * 1000000,
            "workload_id": "aligned", "usage": {"prompt_tokens": 256, "completion_tokens": 16},
            "metrics": {"ttfc_ms": .5, "e2e_ms": latency}, "tags": {
                "condition": "default", "client_concurrency": 1, "prompt_token_ids_sha256": "b" * 64,
            },
        }))
    assert main(["compare", str(a), str(b)]) == 0
    result = json.loads(capsys.readouterr().out)
    condition = result["conditions"][0]
    if not matched:
        assert result["comparison"] == "historical-or-unattested-unmatched"
        assert not condition["matched"] and "difference" not in condition
        return
    assert condition["matched"] and condition["e2e_ms_paired_delta"]["p50"] == -1
    assert condition["difference"]["output_tps"]["relative_to_vllm"] == 1


class StatsAndMetricsTests(unittest.TestCase):
    def test_ollama_prefill_uses_uncached_tokens(self):
        result = RequestResult.from_spec(make_spec())
        result.usage = Usage(20, 5, 15)
        result.engine_reported = {"ollama": {"prompt_eval_count": 20, "prompt_eval_duration": 100_000_000,
                                             "eval_count": 5, "eval_duration": 200_000_000}}
        metrics = request_metrics(result)
        self.assertEqual(metrics["engine_prefill_tps"], 50)
        self.assertEqual(metrics["engine_decode_tps"], 25)
        self.assertIsNone(request_metrics(replace(result, usage=Usage(20, 5)))["engine_prefill_tps"])
        self.assertIsNone(request_metrics(replace(result, usage=Usage(20, 5, 21)))["engine_prefill_tps"])

    def test_statistics_type_seven_and_missing(self):
        summary = summarize([30, 0, None, 20, 10])
        assert summary == dict(n=4, excluded_null=1, mean=15, p50=15, min=0, max=30,
                               p95=pytest.approx(28.5), p99=pytest.approx(29.7), warnings=["p95_low_n", "p99_low_n"])
        empty = summarize([None, None])
        assert empty["n"] == 0 and empty["excluded_null"] == 2 and "no_samples" in empty["warnings"]
        assert all(empty[key] is None for key in ("mean", "p50", "p95", "p99", "min", "max"))
        single = summarize([3.5])
        assert single["mean"] == single["p50"] == 3.5 and "single_sample" in single["warnings"]
        assert single["p95"] is single["p99"] is None
        for n, warning in [(20, "p95_low_n"), (100, "p99_low_n")]:
            assert warning not in summarize(range(n))["warnings"]

    def test_aggregate_counts_and_window(self):
        first = RequestResult.from_spec(make_spec())
        first.t0_ns, first.t_first_content_ns, first.t_end_ns = 0, 10_000_000, 1_000_000_000
        first.usage = Usage(completion_tokens=10)
        second = replace(first, t0_ns=2_000_000_000, t_end_ns=4_000_000_000,
                         t_first_content_ns=2_040_000_000, usage=Usage(completion_tokens=30))
        failed = replace(first, error_class=ErrorClass.HTTP_ERROR, t_end_ns=100_000_000_000)
        warmup = replace(failed, phase="warmup")
        data = aggregate_run([first, second, failed, warmup])
        self.assertEqual(data["latencies"]["ttfc_ms"]["p50"], 25)
        self.assertEqual(data["aggregate_output_tps"], 0.4)
        self.assertEqual(data["request_throughput_rps"], 0.02)
        self.assertEqual(data["errors"]["HTTP_ERROR"], 1)
        self.assertEqual(data["warmups"], 1)
        self.assertEqual(data["warmup_errors"]["HTTP_ERROR"], 1)
        self.assertIsNone(aggregate_run([first, replace(second, usage=None)])["aggregate_output_tps"])


class EngineMetricsTests(unittest.TestCase):
    def test_prometheus_types_and_escapes(self):
        text = (
            "# HELP m_total counter help\n"
            "# TYPE m_total counter\n"
            'm_total{label="before\\"after",path="a\\\\b",line="a\\nb",end="}"} 3.2e2 1000\n'
            'hist_bucket{le="+Inf"} +Inf\n'
            "gau NaN\n"
        )
        rows = snapshot(text)
        labels = frozenset({"label": 'before"after', "path": "a\\b", "line": "a\nb", "end": "}"}.items())
        self.assertEqual(rows[("m_total", labels)], 320)
        self.assertTrue(math.isinf(rows[("hist_bucket", frozenset({("le", "+Inf")}))]))
        self.assertTrue(math.isnan(rows[("gau", frozenset())]))
        with self.assertRaises(ValueError):
            snapshot('m{label="bad\\q"} 1\n')

    def test_delta_aliases_histogram_and_missing(self):
        before = snapshot("vllm:prefix_cache_hits_total 5\nvllm:prompt_tokens 20\nh_sum 2\nh_count 1\n")
        after = snapshot("vllm:prefix_cache_hits 8\nvllm:prompt_tokens_total 10\nh_sum 6\nh_count 3\n")
        result = delta(before, after, ["vllm:prefix_cache_hits", "vllm:prompt_tokens", "h", "missing"])
        self.assertEqual(result["vllm:prefix_cache_hits"], {"value": 3.0, "reason": None})
        self.assertEqual(result["vllm:prompt_tokens"], {"value": None, "reason": "counter_reset"})
        self.assertEqual(result["missing"], {"value": None, "reason": "missing_metric"})
        self.assertEqual(result["h"]["sum"]["value"], 4.0)
        self.assertEqual(result["h"]["count"]["value"], 2.0)

    def test_series_reset_cannot_be_hidden_by_growth(self):
        before = snapshot('m_total{a="x"} 12\nm_total{a="y"} 0\nvllm:num_requests_running 5\n')
        after = snapshot('m_total{a="x"} 10\nm_total{a="y"} 20\nvllm:num_requests_running 3\n')
        result = delta(before, after, ["m", "vllm:num_requests_running"])
        self.assertEqual(result["m"]["reason"], "counter_reset")
        self.assertEqual(result["vllm:num_requests_running"]["value"], -2.0)


class PrefixAndWorkloadTests(unittest.TestCase):
    def test_prefix_classification(self):
        self.assertEqual(common_prefix_len([1, 2, 3], [1, 2, 4, 5]), 2)
        self.assertEqual(common_prefix_len("abcd", "abdef"), 2)
        self.assertEqual(expected_hit_tokens(523, 16), 512)
        self.assertEqual(classify_cache(496, 1024, 512, 16), "HIT")
        self.assertEqual(classify_cache(32, 1024, 512, 16), "PARTIAL")
        self.assertEqual(classify_cache(0, 1024, 0, 16), "MISS")
        self.assertEqual(classify_cache(0, 0, 512, 16), "MISS")
        self.assertEqual(classify_cache(0, 1024, None, 16), "UNVERIFIED")
        self.assertEqual(classify_cache("counter_reset", 1024, 512, 16), "UNVERIFIED")

    def test_deterministic_calibration(self):
        tokenizer = lambda messages: sum(2 * len(message["content"].split()) for message in messages) + 4
        result = build_prompt_for_tokens(40, tokenizer, 0)
        self.assertEqual(result.target_tokens, 40)
        self.assertEqual(result.calibrated_tokens, 40)
        self.assertEqual(result.to_dict(), build_prompt_for_tokens(40, tokenizer, 0).to_dict())
        self.assertEqual(workload_id({"b": 2, "a": 1}), workload_id({"a": 1, "b": 2}))
        self.assertEqual(len(workload_id({})), 16)
        first = WorkloadGenerator(1).build_prompt_for_tokens(40, tokenizer, 0, key="K", cold=True)
        second = WorkloadGenerator(2).build_prompt_for_tokens(40, tokenizer, 0, key="K", cold=True)
        self.assertNotEqual(first.messages, second.messages)
        self.assertEqual(first.messages[0]["content"], WorkloadGenerator(1).nonce("K"))
        self.assertEqual(prefix_messages("fixed prefix", "suffix", nonce="XYZ")[0]["content"], "XYZ fixed prefix")
        with self.assertRaisesRegex(ConfigError, "could not calibrate"):
            build_prompt_for_tokens(200, lambda _: 12, 0)
