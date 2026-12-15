import csv
import json
import stat
from datetime import UTC, datetime
from pathlib import Path

from .schema import ConfigError


# Rows identify the request and monitor, then record counts, cache evidence, and client-side metrics.
# Missing scalar values are empty cells. Reasons are semicolon-separated metric=reason pairs.
REQUEST_COLUMNS = (
    "run_id", "request_id", "experiment_id", "workload_id", "engine", "model", "phase",
    "monitor_run_id", "request_index", "condition", "cache_condition", "cache_classification",
    "prefix_tokens", "shared_text_prefix_chars", "shared_token_prefix", "expected_hit_tokens",
    "prefix_cache_hits_delta", "prefix_cache_queries_delta", "cold_prefix_verified",
    "target_tokens", "calibrated_tokens", "actual_input_tokens", "input_token_deviation",
    "target_output_tokens", "completion_tokens", "output_token_deviation", "cached_tokens",
    "usage_source", "error_class", "error_detail", "http_status", "finish_reason",
    "first_event_ms", "ttfc_ms", "e2e_ms", "tpot_ms", "output_rate_tps", "decode_rate_tps",
    "load_duration_ms", "prompt_eval_duration_ms", "eval_duration_ms", "total_duration_ms",
    "engine_prefill_tps", "engine_decode_tps", "context_headroom_tokens", "truncation_evidence",
    "icl_p50_ms", "icl_p95_ms", "icl_p99_ms", "itl_p50_ms", "itl_p95_ms", "itl_p99_ms",
    "multi_token_chunks", "unavailable_reasons",
    "sample_kind", "client_concurrency", "prefix_caching", "strict_ttft_ms", "single_token_chunk_icl_p50_ms",
    "sampling_block", "cache_pair_id",
)

MANIFEST_FIELDS = (
    "schema", "run_id", "experiment_id", "config_sha256", "data_origin", "engine", "model",
    "model_revision", "image_digest", "git_head", "host_notes", "started_utc", "ended_utc",
    "status", "abort_reason", "monitor_dir", "monitor_run_id",
)

AGGREGATE_COLUMNS = (
    "experiment_id", "condition", "input_tokens", "output_tokens", "prefix_tokens", "measured",
    "completed", "warmups", "window_s", "aggregate_output_tps", "request_throughput_rps",
    "ttfc_mean_ms", "ttfc_p50_ms", "ttfc_p95_ms", "ttfc_p99_ms", "tpot_p50_ms",
    "e2e_mean_ms", "e2e_p50_ms", "e2e_p95_ms", "e2e_p99_ms",
    "errors", "warmup_errors", "latencies", "unavailable_reasons",
    "sampling_block", "planned", "attempted", "valid", "failed", "incomplete",
    "ttfc_iqr_ms", "e2e_iqr_ms",
)

_ARTIFACTS = ("manifest.json", "raw.jsonl", "requests.csv", "aggregate.csv",
              "engine_metrics.jsonl", "lifecycle.jsonl")


def utc_now():
    return datetime.now(UTC).isoformat()


def _checkout_roots():
    source_root = Path(__file__).resolve().parents[2]
    candidates = (source_root, Path.cwd(), *Path.cwd().parents)
    return {path.resolve() for path in candidates
            if (path / ".git").exists() or (path == source_root and (path / "pyproject.toml").is_file())}


def _check_path(path):
    path = Path(path).absolute()
    for candidate in (path, *path.parents):
        try:
            details = candidate.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(details.st_mode) or getattr(details, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ConfigError(f"run directory cannot traverse a symlink or junction: {candidate}")
    resolved = path.resolve()
    if any(resolved.is_relative_to(root) for root in _checkout_roots()):
        raise ConfigError("run directory must be outside the repository")
    return resolved


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _reasons(reasons):
    def escape(text):
        return str(text).replace("%", "%25").replace(";", "%3B").replace("=", "%3D")

    return ";".join(f"{escape(metric)}={escape(reason)}" for metric, reason in sorted(reasons.items()))


class RunDirectory:
    def __init__(self, path):
        self.path = _check_path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        _check_path(self.path)
        for name in _ARTIFACTS:
            try:
                (self.path / name).lstat()
            except FileNotFoundError:
                continue
            raise ConfigError(f"run directory already contains {name}")
        for name in _ARTIFACTS:
            with (self.path / name).open("x", encoding="utf-8", newline="") as file:
                if name == "requests.csv":
                    csv.writer(file).writerow(REQUEST_COLUMNS)
                elif name == "aggregate.csv":
                    csv.writer(file).writerow(AGGREGATE_COLUMNS)

    def _append_json(self, name, value):
        with (self.path / name).open("a", encoding="utf-8") as file:
            file.write(_json(value) + "\n")

    def _append_csv(self, name, columns, row):
        with (self.path / name).open("a", encoding="utf-8", newline="") as file:
            csv.DictWriter(file, columns).writerow({column: row.get(column) for column in columns})

    def write_manifest(self, manifest):
        if manifest["data_origin"] == "synthetic-fixture" and "SYNTHETIC" not in self.path.name:
            raise ConfigError("synthetic run directory names must contain SYNTHETIC")
        record = {key: manifest[key] for key in MANIFEST_FIELDS}
        record.update({key: value for key, value in manifest.items() if key not in record})
        pending = self.path / "manifest.pending.json"
        with pending.open("x", encoding="utf-8") as stream:
            stream.write(_json(record) + "\n")
        pending.replace(self.path / "manifest.json")

    def write_request(self, result, metrics=None):
        if metrics is None:
            from .analysis import request_metrics

            metrics = request_metrics(result)
        data = result.to_dict()
        data["metrics"] = metrics
        data["unavailable"] = metrics["unavailable"]
        self._append_json("raw.jsonl", data)
        row = {**data, **result.tags, **metrics, "unavailable_reasons": _reasons(metrics["unavailable"])}
        if result.usage is not None:
            row.update(actual_input_tokens=result.usage.prompt_tokens,
                       completion_tokens=result.usage.completion_tokens, cached_tokens=result.usage.cached_tokens,
                       usage_source=result.usage.source)
        for interval in ("icl", "itl"):
            for percentile in ("p50", "p95", "p99"):
                row[f"{interval}_{percentile}_ms"] = metrics[f"{interval}_summary"].get(percentile)
        row["single_token_chunk_icl_p50_ms"] = metrics.get("single_token_chunk_icl_summary", {}).get("p50")
        self._append_csv("requests.csv", REQUEST_COLUMNS, row)

    def write_aggregate(self, group, aggregate):
        row = {**group, **aggregate, "unavailable_reasons": _reasons(aggregate["unavailable"])}
        for key in ("errors", "warmup_errors", "latencies"):
            row[key] = _json(aggregate[key])
        for metric, percentiles in (
            ("ttfc", ("mean", "p50", "p95", "p99", "iqr")),
            ("e2e", ("mean", "p50", "p95", "p99", "iqr")), ("tpot", ("p50",)),
        ):
            for percentile in percentiles:
                row[f"{metric}_{percentile}_ms"] = aggregate["latencies"][f"{metric}_ms"].get(percentile)
        self._append_csv("aggregate.csv", AGGREGATE_COLUMNS, row)

    def write_engine_metrics(self, record):
        self._append_json("engine_metrics.jsonl", record)

    def write_lifecycle(self, record):
        self._append_json("lifecycle.jsonl", record)
