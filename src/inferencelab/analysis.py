import json
from collections import Counter, defaultdict
from itertools import combinations
from math import floor
from pathlib import Path
from statistics import mean, median

from .config import R35_MODEL, R35_REVISION
from .schema import ErrorClass


def summarize(values, *, formal=False):
    """Compute Hyndman–Fan type 7 percentiles using inclusive linear interpolation."""
    values = list(values)
    samples = sorted(value for value in values if value is not None)
    n = len(samples)
    excluded_null = len(values) - n
    warnings = ["no_samples"] if not n else ["single_sample"] if n == 1 else []
    percentiles = (("p25", .25), ("p50", .50), ("p75", .75)) if formal else (
        ("p50", .50), ("p95", .95), ("p99", .99))
    result = dict.fromkeys(("mean", "min", "max", *(name for name, _ in percentiles)))
    if n:
        result.update(mean=mean(samples), min=samples[0], max=samples[-1])
        for label, percentile in percentiles:
            if n == 1 and not formal and label != "p50":
                continue
            rank = (n - 1) * percentile
            lower = floor(rank)
            upper = min(lower + 1, n - 1)
            result[label] = samples[lower] + (samples[upper] - samples[lower]) * (rank - lower)
    if formal:
        result["iqr"] = result["p75"] - result["p25"] if n else None
    else:
        warnings.extend(label for limit, label in ((20, "p95_low_n"), (100, "p99_low_n")) if n < limit)
    result.update(n=n, excluded_null=excluded_null, warnings=warnings)
    return result


TPOT_ASSUMPTION = "Client content-arrival estimate; includes protocol and transport delays."
LATENCIES = ("first_event_ms", "ttfc_ms", "strict_ttft_ms", "e2e_ms", "tpot_ms")


def _elapsed(start, end):
    return None if start is None or end is None else end - start


def _divide(value, duration_ns):
    return None if duration_ns is None or duration_ns <= 0 else value * 1e9 / duration_ns


def request_metrics(result):
    unavailable = result.unavailable.copy()
    metrics = {}

    def record(name, value, reason):
        metrics[name] = value
        if value is None:
            unavailable.setdefault(name, reason)

    for name, end, reason in (
        ("first_event_ms", result.t_first_event_ns, "no_stream_event"),
        ("ttfc_ms", result.t_first_content_ns, "no_visible_content"),
        ("e2e_ms", result.t_end_ns, "request_not_sent"),
    ):
        duration = _elapsed(result.t0_ns, end)
        record(name, None if duration is None else duration / 1e6, reason)

    icl, single_token_chunks = [], []
    events = result.content_events
    counts = [count for _, _, count in events]
    deltas = [_elapsed(a, b) for a, b in zip([0] + counts, counts)]
    multi_token_chunks = sum(delta is not None and delta > 1 for delta in deltas)
    for i in range(1, len(events)):
        interval = (events[i][0] - events[i - 1][0]) / 1e6
        icl.append(interval)
        if deltas[i - 1] == deltas[i] == 1:
            single_token_chunks.append(interval)
    known_counts = [count for count in counts if count is not None]
    metrics["icl_ms"] = icl
    if not icl:
        unavailable.setdefault("icl_ms", "fewer_than_two_content_events")
    record("single_token_chunk_icl_ms", single_token_chunks or None,
           "no_per_chunk_token_counts" if not known_counts else "no_adjacent_single_token_chunks")
    record("strict_ttft_ms", None, "no_per_token_arrival_evidence")
    record("itl_ms", None, "no_per_token_arrival_evidence")
    formal = result.tags.get("sampling_policy") == "formal"
    metrics.update(icl_summary=summarize(icl, formal=formal), itl_summary=summarize([], formal=formal),
                   single_token_chunk_icl_summary=summarize(single_token_chunks, formal=formal),
                   multi_token_chunks=multi_token_chunks)

    tokens = result.usage.completion_tokens if result.usage else None
    content_ns = _elapsed(result.t_first_content_ns, result.t_last_content_ns)
    token_reason = ("no_engine_completion_tokens" if tokens is None else
                    "fewer_than_two_completion_tokens" if tokens < 2 else "no_content_boundaries")
    tpot, decode_rate = None, None
    if tokens is not None and tokens >= 2 and content_ns is not None:
        # Preserve the established Ollama estimate for historical result reproduction.
        usage_marker = "sglang_final_usage" if result.engine == "sglang" else "vllm_final_usage"
        if result.engine_reported.get("ollama") is not None or (
                content_ns > 0 and result.engine_reported.get(usage_marker) is True
                and counts and counts[0] == 1 and counts[-1] == tokens and known_counts == sorted(known_counts)
                and not any(event.kind == "reasoning" for event in result.events)):
            tpot = content_ns / (tokens - 1) / 1e6
            decode_rate = _divide(tokens - 1, content_ns)
        else:
            token_reason = "no_positive_content_duration" if content_ns <= 0 else "unverified_content_token_boundaries"
    record("tpot_ms", tpot, token_reason)
    metrics["tpot_assumption"] = TPOT_ASSUMPTION if tpot is not None else None
    record("output_rate_tps", None if tokens is None else _divide(tokens, _elapsed(result.t0_ns, result.t_end_ns)),
           "no_engine_completion_tokens" if tokens is None else "no_positive_e2e_duration")
    record("decode_rate_tps", decode_rate, "no_positive_content_duration" if content_ns == 0 else token_reason)
    ollama = result.engine_reported.get("ollama")
    if ollama is not None:
        for field in ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration"):
            value = ollama.get(field)
            record(f"{field}_ms", None if value is None else value / 1e6, "no_engine_duration")
        prompt_tokens = ollama.get("prompt_eval_count")
        cached_tokens = result.usage.cached_tokens if result.usage else None
        uncached = prompt_tokens - cached_tokens if (
            prompt_tokens is not None and cached_tokens is not None and 0 <= cached_tokens <= prompt_tokens
        ) else None
        record("engine_prefill_tps", None if uncached is None else _divide(uncached, ollama.get("prompt_eval_duration")),
               "no_verified_uncached_prompt_count_or_duration")
        completion_tokens = ollama.get("eval_count")
        record("engine_decode_tps", None if completion_tokens is None else _divide(completion_tokens, ollama.get("eval_duration")),
               "no_engine_count_or_duration")
    metrics["unavailable"] = unavailable
    return metrics


def _window(intervals):
    times = [(start, end) for start, end in intervals if start is not None and end is not None]
    if times:
        starts, ends = zip(*times)
        return max(ends) - min(starts)


INCOMPLETE = (ErrorClass.CANCELLED_GATE, ErrorClass.CANCELLED_USER, ErrorClass.GATE_REFUSED,
              ErrorClass.INCOMPLETE_STREAM)


def aggregate_run(results, *, planned=None):
    results = list(results)
    measured = [result for result in results if result.phase == "measured"]
    completed = [result for result in measured if result.error_class == ErrorClass.OK]
    metrics = [request_metrics(result) for result in completed]
    window = _window((r.t0_ns, r.t_end_ns) for r in measured)
    counts = [result.usage.completion_tokens if result.usage else None for result in completed]
    output = None if None in counts else _divide(sum(counts), window)
    throughput = _divide(len(completed), window)
    errors = Counter(result.error_class for result in measured)
    warmups = Counter(result.error_class for result in results if result.phase == "warmup")
    unavailable = {}
    if throughput is None:
        unavailable["request_throughput_rps"] = "no_positive_measured_window"
    if output is None:
        unavailable["aggregate_output_tps"] = ("missing_engine_completion_tokens" if None in counts
                                               else "no_positive_measured_window")
    summarized = (*LATENCIES, "output_rate_tps", "decode_rate_tps", "load_duration_ms",
                  "prompt_eval_duration_ms", "eval_duration_ms", "total_duration_ms",
                  "engine_prefill_tps", "engine_decode_tps")
    aggregate = {
        "measured": len(measured), "completed": len(completed), "warmups": sum(warmups.values()),
        "errors": {kind.value: errors[kind] for kind in ErrorClass},
        "warmup_errors": {kind.value: warmups[kind] for kind in ErrorClass},
        "latencies": {
            name: summarize((item.get(name) for item in metrics), formal=planned is not None) for name in summarized
        },
        "window_s": None if window is None else window / 1e9,
        "aggregate_output_tps": output, "request_throughput_rps": throughput,
        "unavailable": unavailable,
    }
    if planned is not None:
        cancellations = sum(errors[kind] for kind in INCOMPLETE)
        unrecorded = max(0, planned - len(measured))
        aggregate.update(
            planned=planned, attempted=sum(result.t0_ns is not None for result in measured),
            valid=len(completed), failed=len(measured) - len(completed) - cancellations,
            incomplete=cancellations + unrecorded, unrecorded=unrecorded,
            valid_warmups=warmups[ErrorClass.OK],
            actual_prompt_tokens=[result.usage.prompt_tokens for result in completed],
            actual_completion_tokens=counts,
        )
        aggregate["latencies"]["icl_request_median_ms"] = summarize(
            (item["icl_summary"]["p50"] for item in metrics), formal=True)
    return aggregate


def block_order(config, block):
    order = config.cloud_concurrencies
    return order[::-1] if block is not None and (config.seed + block - 1) % 2 else order


def _overlap(results):
    dispatched = [r for r in results if r.phase == "measured" and r.t0_ns is not None and r.t_end_ns is not None]
    overlaps = []
    for first, second in combinations(dispatched, 2):
        overlap = min(first.t_end_ns, second.t_end_ns) - max(first.t0_ns, second.t0_ns)
        if overlap > 0:
            overlaps.append({"request_ids": [first.request_id, second.request_id], "overlap_ms": overlap / 1e6})
    return overlaps


def _summaries(rows, names=("ttfc_ms", "e2e_ms")):
    rows = list(rows)
    return {name: summarize((row.get(name) for row in rows), formal=True) for name in names}


def latency_delta(reference, comparison):
    return {key: comparison[key] - reference[key] for key in ("ttfc_ms", "e2e_ms")}


def formal_analysis(config, groups, cache_pairs):
    rows, outputs, starts, blocks = [], defaultdict(dict), {}, defaultdict(dict)
    for (point, condition, block), (results, summary) in groups.items():
        valid = [r for r in results if r.phase == "measured" and r.error_class == ErrorClass.OK]
        details = {"condition": condition, **point.to_dict(), "sampling_block": block,
                   "planned_warmups": config.warmups, **summary}
        if config.experiment_id == "E04":
            details["overlap"] = _overlap(results)
            blocks[block][condition] = (valid, details)
        elif config.experiment_id == "E03":
            for result in valid:
                outputs[result.workload_id][point.output_tokens] = request_metrics(result)
        elif config.experiment_id == "E01":
            starts[condition] = [request_metrics(result) for result in valid]
        rows.append(details)

    outcome = {"conditions": rows, "quantile_convention": "Hyndman–Fan type 7"}
    if starts:
        first, steady = starts.get("first-request", []), starts.get("steady-state", [])
        delta = None
        if len(first) == 1 and len(steady) == config.measured - 1:
            delta = latency_delta(first[0], {k: median(row[k] for row in steady) for k in ("ttfc_ms", "e2e_ms")})
        outcome["engine_start_difference_steady_minus_first_ms"] = delta
    if config.experiment_id == "E03":
        budgets = sorted(point.output_tokens for point in config.points)
        paired = []
        for budget in budgets[1:]:
            differences = [latency_delta(observed[budgets[0]], observed[budget])
                           for observed in outputs.values() if budgets[0] in observed and budget in observed]
            paired.append({"reference_output_tokens": budgets[0], "comparison_output_tokens": budget,
                           "complete_pairs": len(differences), "planned_pairs": config.measured,
                           "difference_ms": _summaries(differences)})
        outcome["paired_output_differences"] = paired
    if blocks:
        comparisons = []
        rates = ("aggregate_output_tps", "request_throughput_rps")
        for block, conditions in sorted(blocks.items()):
            serial, low = conditions["client-concurrency-1"]
            concurrent, high = conditions["client-concurrency-2"]
            matched = (len(serial) == len(concurrent) == config.measured
                       and [r.workload_id for r in serial] == [r.workload_id for r in concurrent])
            throughput = None
            overlaps = high["overlap"]
            if matched and not low["overlap"] and _paired_overlap(
                    [o["request_ids"] for o in overlaps], config.measured):
                throughput = {name: high[name] - low[name] for name in rates}
            comparisons.append({"block": block, "condition_order": block_order(config, block),
                                "matched": matched, "throughput_difference_2_minus_1": throughput})
        outcome["concurrency_paired_blocks"] = comparisons
        deltas = [row["throughput_difference_2_minus_1"] for row in comparisons]
        outcome["concurrency_difference_summary"] = _summaries(filter(None, deltas), rates)
    if config.experiment_id == "E05":
        outcome["cache_pairs"] = cache_pairs
        planned = config.planned_measured() // 2
        valid = [pair for pair in cache_pairs if pair["valid"]]
        outcome.update(planned_cache_pairs=planned, complete_valid_cache_pairs=len(valid),
                       incomplete_cache_pairs=planned - len(valid))
        outcome["cache_paired_differences"] = {
            str(prefix): _summaries(p["warm_minus_cold_ms"] for p in valid if p["prefix_tokens"] == prefix)
            for prefix in sorted({point.prefix_tokens for point in config.points})
        }
    return outcome


def engine_start_summary(manifests, planned=5):
    differences = [run.get("formal_analysis", {}).get("engine_start_difference_steady_minus_first_ms")
                   for run in manifests]
    valid = [difference for difference in differences if difference is not None]
    durations = [run.get("lifecycle_phases", {}).get("durations_ms", {}) for run in manifests]
    timing = _summaries(durations, ("engine_start_to_ready_ms", "engine_reported_model_load_ms"))
    return {"planned_starts": planned, "recorded_starts": len(manifests), "valid_paired_starts": len(valid),
            "incomplete_starts": planned - len(valid),
            "engine_timing": timing,
            "steady_minus_first_ms": _summaries(valid)}


# Compare formal and validation artifacts without treating history as a paired run.


def _load(path):
    root = Path(path)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    with (root / "raw.jsonl").open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    return manifest, rows


def _valid(rows):
    return [r for r in rows if r["phase"] == "measured" and r["error_class"] == "OK"]


def _summary(rows):
    measured = [r for r in rows if r["phase"] == "measured"]
    valid = _valid(measured)
    incomplete = sum(r["error_class"] in INCOMPLETE for r in measured)
    values = _summaries(r["metrics"] for r in valid)
    values.update(planned=None, recorded=len(measured), valid=len(valid),
                  failed=len(measured) - len(valid) - incomplete, incomplete=incomplete,
                  warmups=len(rows) - len(measured),
                  actual_prompt_tokens=[r["usage"]["prompt_tokens"] for r in valid],
                  actual_completion_tokens=[r["usage"]["completion_tokens"] for r in valid])
    duration = (_window((r["t0_ns"], r["t_end_ns"]) for r in measured) or 0) / 1e9
    values.update(window_s=duration if duration > 0 else None,
                  output_tps=sum(values["actual_completion_tokens"]) / duration if duration > 0 else None,
                  request_throughput=len(valid) / duration if duration > 0 else None)
    return values


def _identity(row):
    return (row["workload_id"], row["tags"].get("prompt_token_ids_sha256"),
            row["usage"]["prompt_tokens"], row["usage"]["completion_tokens"])


def _paired_overlap(pairs, count):
    return len(pairs) == count // 2 and len({i for p in pairs for i in p}) == count


def _overlap_valid(rows, width):
    pairs = [(a["request_id"], b["request_id"]) for a, b in combinations(rows, 2)
             if min(a["t_end_ns"], b["t_end_ns"]) > max(a["t0_ns"], b["t0_ns"])]
    return not pairs if width == 1 else _paired_overlap(pairs, len(rows))


def _compare_cache(reference, candidate):
    source = reference.get("cache_workloads_sha256")
    keys = ("gpu", "model_revision", "tokenizer_revision", "dtype", "max_model_len",
            "max_num_seqs", "kv_capacity_tokens", "prefix_caching")
    runtime = reference.get("runtime", {})
    other = candidate.get("runtime", {})
    if (not source or source != candidate.get("cache_workloads_sha256")
            or reference["data_origin"] != candidate["data_origin"]
            or not all(runtime.get(k) is not None and runtime[k] == other.get(k) for k in keys)
            or runtime["prefix_caching"] is not True):
        raise ValueError("E05 requires the same qualified workload and runtime controls")
    groups = {}
    for length in (512, 1024):
        left, right = ({p["pair_id"]: p for p in run["cache_pairs"] if p["prefix_tokens"] == length and p["valid"]}
                       for run in (reference, candidate))
        paired = left.keys() & right.keys()
        rows = []
        for key in sorted(paired):
            if left[key]["suffix_order"] != right[key]["suffix_order"]:
                raise ValueError("E05 suffix order differs across engines")
            rows.append({name: right[key]["warm_minus_cold_ms"][name] - left[key]["warm_minus_cold_ms"][name]
                         for name in ("ttfc_ms", "e2e_ms")})
        groups[str(length)] = {"paired": len(rows), "planned": 10,
                               "vllm_valid": len(left), "sglang_valid": len(right),
                               "sglang_minus_vllm_warm_minus_cold_ms": _summaries(rows, ("ttfc_ms", "e2e_ms"))}
    return {"experiment": "E05", "workloads_sha256": source, "conditions": groups}


def compare_scaling(evidence):
    results = {}
    digests = set()
    for engine in ("vllm", "sglang"):
        baseline, larger = (_load(evidence / f"{engine}-e05{suffix}")[0] for suffix in ("", "-4b"))
        keys = ("gpu", "driver_version", "dtype", "max_model_len", "max_num_seqs", "kv_capacity_tokens", "prefix_caching")
        runtime, other = baseline["runtime"], larger["runtime"]
        if (any(run["engine"] != engine or run["experiment_id"] != "E05" or run["status"] != "complete"
                for run in (baseline, larger))
                or baseline["data_origin"] != larger["data_origin"]
                or baseline["git_head"] != larger["git_head"]
                or runtime["model"] != "Qwen/Qwen3-0.6B"
                or (other["model"], other["model_revision"], other["tokenizer_revision"]) !=
                   (R35_MODEL, R35_REVISION, R35_REVISION)
                or not all(runtime.get(k) is not None and runtime[k] == other.get(k) for k in keys)):
            raise ValueError(f"R3.5 runtime controls differ for {engine}")
        digests.update(run["cache_workloads_sha256"] for run in (baseline, larger))
        for length in (512, 1024):
            left, right = ({p["pair_id"]: p for p in run["cache_pairs"] if p["prefix_tokens"] == length and p["valid"]}
                           for run in (baseline, larger))
            if len(left) != 10 or left.keys() != right.keys():
                raise ValueError(f"R3.5 needs ten verified matched pairs for {engine} at {length}")
            effects = []
            for key in sorted(left):
                a, b = left[key], right[key]
                if a["suffix_order"] != b["suffix_order"]:
                    raise ValueError("R3.5 suffix order differs across models")
                effects.append({metric: a["warm_minus_cold_ms"][metric] - b["warm_minus_cold_ms"][metric]
                                for metric in ("ttfc_ms", "e2e_ms")})
            results.setdefault(engine, {})[str(length)] = {
                "paired": len(effects), "4b_minus_0_6b_cache_savings_ms": _summaries(effects, ("ttfc_ms", "e2e_ms"))}
    if len(digests) != 1 or not all(digests):
        raise ValueError("R3.5 requires the same qualified workload in all four arms")
    return {"experiment": "R3.5", "workloads_sha256": digests.pop(), "engines": results}


def compare(reference, candidate):
    ref, left = _load(reference)
    new, right = _load(candidate)
    if (ref["engine"], new["engine"]) != ("vllm", "sglang") or ref["experiment_id"] != new["experiment_id"]:
        raise ValueError("expected vLLM and SGLang artifacts for the same experiment")
    if ref["experiment_id"] == "E05":
        return _compare_cache(ref, new)
    a, b = ref.get("matched_workloads", {}), new.get("matched_workloads", {})
    same = (ref["data_origin"] == new["data_origin"] == "real"
            and a.get("reference_session") and a.get("reference_session") == b.get("reference_session")
            and a.get("manifest_sha256") and a.get("manifest_sha256") == b.get("manifest_sha256"))
    if same:
        runtime1, runtime2 = (m.get("runtime", {}) for m in (ref, new))
        same = all(runtime1.get(k) is not None and runtime1[k] == runtime2.get(k)
                   for k in ("gpu", "model_revision", "tokenizer_revision", "dtype", "max_model_len",
                             "max_num_seqs", "kv_capacity_tokens", "prefix_caching"))
    out = {"experiment": ref["experiment_id"], "sampling": [ref.get("sampling_policy"), new.get("sampling_policy")],
           "comparison": "same-pod-reference" if same else "historical-or-unattested-unmatched", "conditions": []}
    groups = []
    for rows in (left, right):
        grouped = defaultdict(list)
        for row in rows:
            tags = row["tags"]
            block = (tags.get("sampling_block") or 1) if same and ref["experiment_id"] == "E04" else None
            condition = (tags["condition"], tags.get("target_tokens"), tags.get("target_output_tokens"))
            grouped[condition, block].append(row)
        groups.append(grouped)
    for key in sorted(groups[0].keys() & groups[1].keys()):
        first, second = (group[key] for group in groups)
        s1, s2 = _summary(first), _summary(second)
        exp = ref["experiment_id"]
        # A formal E04 artifact carries all blocks. Its matched control covers block 1 only.
        for summary, manifest in ((s1, ref), (s2, new)):
            planned = manifest["workload"]["measured"]
            if exp == "E01":
                planned = 1 if key[0][0] == "first-request" else planned - 1
            if exp == "E04" and key[1] is None:
                planned *= manifest["workload"].get("blocks", 1)
            summary["planned"] = planned
            summary["unrecorded"] = max(0, planned - summary["recorded"])
            summary["incomplete"] += summary["unrecorded"]
        row = {"condition": key[0], "block": key[1], "vllm": s1, "sglang": s2, "matched": False}
        if same and s1["planned"] == s2["planned"] == s1["valid"] == s2["valid"] > 0:
            va, vb = _valid(first), _valid(second)
            identities = [_identity(r) for r in va]
            width = va[0]["tags"]["client_concurrency"]
            if all(item[1] for item in identities) and identities == [_identity(r) for r in vb] and (
                    exp != "E04" or all(_overlap_valid(rows, width) for rows in (va, vb))):
                row["matched"] = True
                for name in ("ttfc_ms", "e2e_ms"):
                    row[name + "_paired_delta"] = summarize(
                        (right["metrics"][name] - left["metrics"][name] for left, right in zip(va, vb)), formal=True)
                row["difference"] = {
                    metric: {"absolute": b - a, "relative_to_vllm": (b - a) / a if a > 0 else None}
                    for metric, a, b in (("output_tps", s1["output_tps"], s2["output_tps"]),
                                         ("ttfc_ms_median", s1["ttfc_ms"]["p50"], s2["ttfc_ms"]["p50"]),
                                         ("e2e_ms_median", s1["e2e_ms"]["p50"], s2["e2e_ms"]["p50"]))
                    if a is not None and b is not None
                }
        out["conditions"].append(row)
    out["unpaired_conditions"] = [sorted(str(key) for key in group.keys() - groups[1 - i].keys())
                                  for i, group in enumerate(groups)]
    return out
