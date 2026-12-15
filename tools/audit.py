"""Read-only audit of S4 Ollama evidence. Emits summaries, never prompts or raw frames."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime
from math import isclose
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inferencelab.analysis import summarize


def jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def reconcile(actual, expected, label, tolerance=1e-9):
    if not isclose(actual, expected, rel_tol=0, abs_tol=tolerance):
        raise ValueError(f"Evidence mismatch: {label}")


def audit_experiment(folder, published):
    raw = jsonl(folder / "raw.jsonl")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest["data_origin"] != "real" or manifest["status"] != "complete":
        raise ValueError("Expected a complete real run")
    with (folder / "requests-analysis.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_id = {row["request_id"]: row for row in rows}
    if len(rows) != len(raw) or len(by_id) != len(raw):
        raise ValueError("Request row count or uniqueness mismatch")
    groups = defaultdict(list)
    measured = []
    failures = Counter()
    for record in raw:
        row = by_id.pop(record["request_id"])
        if row["error_class"] != record["error_class"] or row["phase"] != record["phase"]:
            raise ValueError("Request classification mismatch")
        if record["phase"] == "measured":
            measured.append(record)
        if record["error_class"] != "OK":
            failures[record["error_class"]] += 1
            continue
        events = record["events"]
        end = json.loads(next(event["raw"] for event in reversed(events) if event["kind"] == "finish"))
        first_content = next(event["t_ns"] for event in events if event["kind"] == "content")
        first_event = events[0]["t_ns"]
        for label, stamp in (("first_event", first_event), ("first_content", first_content)):
            if record[f"t_{label}_ns"] != stamp:
                raise ValueError(f"{label} boundary mismatch")
        if not record["t0_ns"] <= first_event <= first_content <= record["t_end_ns"]:
            raise ValueError("Request boundaries out of order")
        prompt, output = end["prompt_eval_count"], end["eval_count"]
        cached = end.get("prompt_eval_cached_count")
        usage = record["usage"]
        if (end.get("done") is not True or record["finish_reason"] != end["done_reason"]
                or (prompt, output, cached) != (usage["prompt_tokens"], usage["completion_tokens"], usage["cached_tokens"])):
            raise ValueError("Terminal frame differs from normalized result")
        if any(end[key] != value for key, value in record["engine_reported"]["ollama"].items()):
            raise ValueError("Engine duration or count mismatch")
        values = {
            "actual_input_tokens": prompt, "completion_tokens": output,
            "first_event_ms": (first_event - record["t0_ns"]) / 1e6,
            "ttfc_ms": (first_content - record["t0_ns"]) / 1e6,
            "e2e_ms": (record["t_end_ns"] - record["t0_ns"]) / 1e6,
            **{f"{key}_ms": end[key] / 1e6 for key in
               ("load_duration", "prompt_eval_duration", "eval_duration", "total_duration")},
            "engine_decode_tps": output * 1e9 / end["eval_duration"],
        }
        if cached is not None:
            if not 0 <= cached <= prompt:
                raise ValueError("Invalid cached token count")
            reconcile(float(row["cached_tokens"]), cached, "cached tokens")
            values["engine_prefill_tps"] = (prompt - cached) * 1e9 / end["prompt_eval_duration"]
        for key, value in values.items():
            reconcile(float(row[key]), value, key)
        if record["phase"] == "measured":
            key = {"E02": "target_tokens", "E03": "target_output_tokens"}.get(folder.name, "condition")
            groups[row[key]].append(values)
    completed = sum(map(len, groups.values()))
    aggregate = manifest["aggregate"]
    if (len(measured), completed, len(raw) - len(measured)) != (
        aggregate["measured"], aggregate["completed"], aggregate["warmups"]
    ):
        raise ValueError("Manifest count mismatch")
    conditions = {row["condition"]: row for row in published}
    if groups.keys() != conditions.keys():
        raise ValueError("Published condition set differs")
    classifications = defaultdict(Counter)
    for record in measured:
        field = {"E02": "target_tokens", "E03": "target_output_tokens"}.get(folder.name, "condition")
        classifications[str(record["tags"][field])][record["error_class"]] += 1
    for key, group in groups.items():
        row = conditions[key]
        counts = classifications[key]
        cancelled = sum(count for kind, count in counts.items() if kind.startswith("CANCELLED"))
        if (sum(counts.values()), len(group), cancelled, sum(counts.values()) - len(group) - cancelled) != (
            int(row["samples"]), int(row["completed"]), int(row["cancelled"]), int(row["errors"])
        ):
            raise ValueError("Published sample count differs")
        metrics = {"ttfc": "ttfc_ms", "e2e": "e2e_ms", "load": "load_duration_ms",
                   "prefill": "prompt_eval_duration_ms", "decode": "eval_duration_ms"}
        for label, field in metrics.items():
            summary = summarize(item[field] for item in group)
            for stat in (("mean", "p50", "p95", "p99") if label in ("ttfc", "e2e") else ("p50",)):
                reconcile(float(row[f"{label}_{stat}_ms"]), round(summary[stat], 4), label, 0)
        for label, field in (("actual_input_p50_tokens", "actual_input_tokens"),
                             ("output_p50_tokens", "completion_tokens"),
                             ("output_min_tokens", "completion_tokens"),
                             ("output_max_tokens", "completion_tokens"),
                             ("prefill_p50_tps", "engine_prefill_tps"),
                             ("decode_p50_tps", "engine_decode_tps")):
            stat = next(s for s in ("p50", "min", "max") if f"_{s}_" in label)
            computed = summarize(item.get(field) for item in group)[stat]
            reconcile(float(row[label]), round(computed, 4), label, 0)
    window = (max(r["t_end_ns"] for r in measured) - min(r["t0_ns"] for r in measured)) / 1e9
    tokens = sum(v["completion_tokens"] for g in groups.values() for v in g)
    reconcile(window, aggregate["window_s"], "wall window")
    reconcile(tokens / window, aggregate["aggregate_output_tps"], "output throughput")
    reconcile(completed / window, aggregate["request_throughput_rps"], "request throughput")
    return {"completed": completed, "warmups": len(raw) - len(measured), "non_ok": failures,
            "wall_s": window, "tokens": tokens, "output_tps": tokens / window, "requests_s": completed / window}


def resources(run):
    monitor = run / "monitor"
    samples = {name: [r for r in jsonl(monitor / f"{name}.jsonl") if r["ok"]]
               for name in ("ram", "gpu", "paging", "docker")}
    events = jsonl(monitor / "events.jsonl")
    timeline = {}
    for event in events:
        instant = datetime.fromisoformat(event["utc"])
        preceding = [r for r in samples["ram"] if datetime.fromisoformat(r["utc"]) <= instant]
        timeline[event["event"]] = [event["utc"], preceding[-1]["value"]["available_mib"] if preceding else None]
    return {
        "first_ram_mib": samples["ram"][0]["value"]["available_mib"],
        "min_ram_mib": min(r["value"]["available_mib"] for r in samples["ram"]),
        "final_ram_mib": samples["ram"][-1]["value"]["available_mib"],
        "first_below_1gib": next((r["utc"] for r in samples["ram"] if r["value"]["available_mib"] < 1024), None),
        "vram_peak_mib": max(r["value"]["used_mib"] for r in samples["gpu"]),
        "gpu_utilization_peak_pct": max(r["value"]["utilization"] for r in samples["gpu"]),
        "pages_per_s_peak": max(r["value"]["pages_per_sec"] for r in samples["paging"]),
        "pages_output_per_s_peak": max(r["value"]["pages_output_per_sec"] for r in samples["paging"]),
        "container_mem_usage": [samples["docker"][i]["value"]["stats"]["MemUsage"] for i in (0, -1)],
        "timeline": timeline,
    }


def acceptance(run):
    folder = run / "results/acceptance"
    validation = json.loads((folder / "validation.json").read_text(encoding="utf-8"))
    if (validation["version"] != "0.40.21" or validation["model"] != "qwen3.5:0.8b-q8_0"
            or validation["model_digest"] != "7c00f78aed0fd757e9ba2f2720896768fd22da24b7fb6fe17096bb1e85bb2d25"
            or validation["size_bytes"] <= 0 or validation["size_bytes"] != validation["size_vram_bytes"]
            or validation["context_tokens"] != 4096 or ["25", "25"] not in validation["offload_layers"]
            or validation["cancelled_active_stream"] is not True):
        raise ValueError("S4 runtime acceptance evidence does not match Baseline 07")
    rows = jsonl(folder / "raw.jsonl")
    counts = Counter(row["error_class"] for row in rows)
    if counts != {"OK": 3, "CANCELLED_USER": 1}:
        raise ValueError("S4 acceptance counts differ")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_run", type=Path)
    parser.add_argument("short_run", type=Path)
    parser.add_argument("aggregate", type=Path)
    args = parser.parse_args()
    with args.aggregate.open(encoding="utf-8", newline="") as stream:
        published = list(csv.DictReader(stream))
    report = {}
    for experiment in ("E01", "E02", "E03", "E04"):
        run = args.input_run if experiment == "E02" else args.short_run
        report[experiment] = audit_experiment(run / "results" / experiment,
                                              [row for row in published if row["experiment"] == experiment])
    report["resources"] = {"input": resources(args.input_run), "short": resources(args.short_run)}
    report["acceptance_excluded"] = [acceptance(run) for run in (args.input_run, args.short_run)]
    interrupted = args.input_run / "results/E03"
    report["first_e03"] = {"request_inputs": len(jsonl(interrupted / "request-inputs.jsonl")),
                           "result_rows": len(jsonl(interrupted / "raw.jsonl"))}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
