import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from .schema import DependencyUnavailable
from .storage import _check_path


def _read(run):
    path = Path(run)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    def rows(name):
        with (path / name).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    return manifest, rows("requests.csv"), rows("aggregate.csv")


def _title(manifest, name):
    prefix = "SYNTHETIC FIXTURE — " if manifest["data_origin"] == "synthetic-fixture" else ""
    return f"{prefix}{manifest['experiment_id']} {name}"


def text_summary(run):
    manifest, requests, aggregate = _read(run)
    lines = [
        "# " + _title(manifest, "benchmark summary"), "",
        f"Run `{manifest['run_id']}` · {manifest['engine']} · {manifest['model']} · {manifest['status']}", "",
    ]
    for key, label in (("abort_reason", "Aborted because"), ("sampling_policy", "Sampling policy ·"),
                       ("cache_assessment", "Cache assessment ·")):
        if manifest.get(key):
            lines.extend([f"{label} {manifest[key]}", ""])
    lines.extend([
        "| Condition | Input target | Output target | Warmups | OK / measured | TTFC p50 (ms) | Client TPOT estimate p50 (ms) | E2E p50 (ms) | Output tokens/s | Requests/s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in aggregate:
        condition = row["condition"]
        if row.get("sampling_block"):
            condition += f" · block {row['sampling_block']}"
        fields = [condition, row["input_tokens"], row["output_tokens"], row["warmups"],
                  row["completed"] + " / " + row["measured"], row["ttfc_p50_ms"],
                  row["tpot_p50_ms"], row["e2e_p50_ms"], row.get("aggregate_output_tps"),
                  row.get("request_throughput_rps")]
        lines.append("| " + " | ".join(field or "—" for field in fields) + " |")
    phases = manifest.get("lifecycle_phases")
    if phases is not None:
        lines.extend(["", "| Lifecycle phase | Duration (ms) |", "| --- | ---: |"])
        for label, duration in phases["durations_ms"].items():
            display = str(duration) if duration is not None else phases["unavailable"][label]
            lines.append(f"| {label} | {display} |")
    cache = Counter(row["cache_classification"] for row in requests
                    if row["phase"] == "measured" and row["cache_classification"])
    if cache:
        lines.extend(["", "Cache classifications · " + ", ".join(f"{key} {cache[key]}" for key in sorted(cache))])
    return "\n".join(lines) + "\n"


def _xy(rows, x, y):
    pairs = [(float(row[x]), float(row[y])) for row in rows if row[x] and row[y]]
    return tuple(zip(*pairs)) if pairs else ([], [])


def generate_figures(run):
    try:
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
    except ImportError as exc:
        raise DependencyUnavailable("matplotlib is required to generate benchmark figures") from exc

    path = _check_path(run)
    manifest, requests, _ = _read(path)
    rows = [row for row in requests if row["phase"] == "measured" and row["error_class"] == "OK"]
    experiment = manifest["experiment_id"]
    figure = Figure(figsize=(9, 5), layout="constrained")
    FigureCanvasAgg(figure)
    if experiment == "E01":
        ax = figure.subplots()
        phases = manifest.get("lifecycle_phases", {}).get("durations_ms", {})
        observed = {name.removesuffix("_ms").replace("_", " "): value
                    for name, value in phases.items() if value is not None}
        ollama = manifest["engine"] == "ollama"
        conditions = ("cold", "warm") if ollama else ("first-request", "steady-state")
        metrics = {"ttfc_ms": "TTFC", "e2e_ms": "E2E"}
        if ollama:
            metrics = {"load_duration_ms": "model load", **metrics}
        for condition in conditions:
            for time_column, label in metrics.items():
                times = [float(row[time_column]) for row in rows if row["condition"] == condition and row[time_column]]
                if times:
                    observed[f"{condition} {label}"] = median(times)
        bars = ax.barh(list(observed), list(observed.values()))
        if ollama and observed:
            ax.bar_label(bars, fmt="%.2f", padding=4)
            ax.set_xlim(0, max(observed.values()) * 1.14)
        ax.set_xlabel("Duration (ms)")
        title = "Cold and warm request medians" if ollama else "Startup and inference phases"
    elif experiment in ("E02", "E03"):
        inputs = experiment == "E02"
        x = "actual_input_tokens" if inputs else "completion_tokens"
        metrics = [("ttfc", "TTFC")] if inputs else [("tpot", "Client TPOT estimate"), ("e2e", "E2E")]
        axes = figure.subplots(1, len(metrics), sharex=True, squeeze=False)[0]
        for ax, (name, label) in zip(axes, metrics):
            ax.scatter(*_xy(rows, x, f"{name}_ms"), alpha=0.6)
            ax.set(xlabel="Actual input tokens" if inputs else "Actual output tokens", ylabel=f"{label} (ms)")
        title = "TTFC vs. input length" if inputs else "Latency vs. output length"
    elif experiment == "E04":
        over_time, distribution = figure.subplots(1, 2)
        cloud = manifest.get("execution_mode") == "cloud-disposable"
        groups = defaultdict(list)
        for row in rows:
            groups[row["condition"] if cloud else ""].append(row)
        for condition, group in groups.items():
            for metric in ("e2e", "ttfc"):
                indexes, values = _xy(group, "request_index", f"{metric}_ms")
                over_time.plot(indexes, values, marker=".", label=f"{condition} {metric.upper()}".strip())
            _, e2e = _xy(group, "request_index", "e2e_ms")
            distribution.hist(e2e, bins="auto", alpha=0.6, label=condition or None)
        over_time.set(xlabel="Request index", ylabel="Latency (ms)")
        if groups:
            over_time.legend()
        if cloud and groups:
            distribution.legend()
        distribution.set(xlabel="E2E latency (ms)", ylabel="Requests")
        title = "Latency by client concurrency" if cloud else "Sequential latency and distribution"
    elif experiment == "E05":
        verified, unverified = figure.subplots(1, 2, sharey=True)
        classes = defaultdict(list)
        for row in rows:
            classes[row["cache_classification"]].append(row)
        for classification in ("HIT", "MISS"):
            verified.scatter(*_xy(classes[classification], "prefix_tokens", "ttfc_ms"),
                             alpha=0.6, label=classification)
        verified.legend()
        unverified.scatter(*_xy(classes["UNVERIFIED"], "prefix_tokens", "ttfc_ms"), alpha=0.6)
        verified.set(title="Engine-verified", xlabel="Target prefix tokens", ylabel="TTFC (ms)")
        unverified.set(title="UNVERIFIED", xlabel="Target prefix tokens")
        title = "TTFC by cache classification"
    else:
        raise ValueError(f"unsupported report experiment {experiment}")
    figure.suptitle(_title(manifest, title))
    output = _check_path(path / f"{experiment}_report.png")
    with output.open("wb") as stream:
        figure.savefig(stream, format="png", dpi=140)
    return [output]
