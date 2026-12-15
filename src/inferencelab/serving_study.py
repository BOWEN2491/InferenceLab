"""Measure the C3 CPU pool and validate a calibrated simulation on held-out arrivals."""

import argparse
import asyncio
import json
import platform
import socket
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import asdict
from importlib.metadata import version
from math import ceil, isclose
from pathlib import Path
from statistics import mean
from time import perf_counter

from .serving import Settings
from .serving_bench import distribution, loopback, open_loop, private_output
from .serving_mock import MockProfile
from .serving_pool import WorkerSpec, pool_app
from .serving_sim import calibrate, simulate


def workload(name, role, *phases, repetition=0, warmup_rate=8):
    windows, offsets = [], []
    for phase, duration, rate in (("warmup", 1, warmup_rate), *phases):
        start = windows[-1]["end_s"] if windows else 0
        windows.append({"name": phase, "start_s": start, "end_s": start + duration, "rate": rate})
        offsets.extend(start + index / rate for index in range(ceil(duration * rate))
                       if index / rate < duration)
    return {"name": name, "role": role, "repetition": repetition, "windows": windows, "offsets_s": offsets}


def plans(repetitions):
    yield workload("calibration", "calibration", ("steady", 8, 8))
    for repetition in range(1, repetitions + 1):
        for rate in (12, 20, 26, 34, 48):
            yield workload(f"steady-{rate}", "holdout", ("steady", 5, rate), repetition=repetition)
        yield workload("overload-recovery", "holdout", ("overload", 5, 52), ("recovery", 4, 12),
                       repetition=repetition)


def _normalize(row, origin):
    return {key: value - origin if key.endswith("_at") and value is not None else value
            for key, value in row.items()}


async def measure(repetitions):
    settings, profile = Settings(), MockProfile()
    limits = {"capacity": {"worker-1": 1, "worker-2": 1}, "queue_limit": 8,
              "queue_timeout": 0.30, "launch_slack": 0.20, "probe_interval": 0.10}
    traces, states, workers, runs = [], [], [], []
    with ExitStack() as sockets:
        for name in limits["capacity"]:
            listener = sockets.enter_context(socket.socket())
            listener.bind(("127.0.0.1", 0))
            workers.append(WorkerSpec(name, listener.getsockname()[1], profile=profile))
    app = pool_app(workers, settings, queue_limit=limits["queue_limit"], queue_timeout=limits["queue_timeout"],
                   probe_interval=limits["probe_interval"], trace=traces.append, observe_state=states.append)
    gateway = app.state.gateway
    async with loopback(app) as url:
        for plan in plans(repetitions):
            async with asyncio.timeout(8):
                while gateway.core.counts != (sum(limits["capacity"].values()), 0, 0) or gateway.relays:
                    await asyncio.sleep(0.01)
            traces.clear()
            states.clear()
            cancellations = gateway.core.cancellations
            origin = perf_counter() + 0.10
            states.append({"changed_at": origin, "queue_depth": 0, "active": 0, "isolated": 0})
            arrivals = await open_loop(url, plan["offsets_s"], limits["launch_slack"], settings, start=origin)
            async with asyncio.timeout(settings.total + settings.cancel):
                while gateway.relays or gateway.core.queue:
                    await asyncio.sleep(0.01)
            # Leave the planned window intact even if its last arrival finishes early.
            await asyncio.sleep(max(0, origin + plan["windows"][-1]["end_s"] - perf_counter()))
            runs.append({"plan": plan, "requests": [_normalize(row, origin) for row in arrivals],
                         "gateway_traces": [_normalize(row, origin) for row in traces],
                         "state_changes": [_normalize(state, origin) for state in states],
                         "cancellations": gateway.core.cancellations - cancellations})
        isolation_peak = gateway.core.peak_isolated
    slo = propose_slo(runs[0])
    for run in runs:
        run["summary"] = summarize(run, slo)
    return {
        "source": "synthetic-fixture", "evidence": "measured CPU HTTP loopback",
        "strict_ttft": "unavailable on the fixed-text fixture",
        "platform": platform.platform(), "python": platform.python_version(),
        "dependencies": {name: version(name) for name in ("httpx", "starlette", "uvicorn")},
        "settings": asdict(settings), "mock_profile": asdict(profile), "limits": limits,
        "peak_isolated": isolation_peak, "slo_proposal": slo, "saturation": saturation(runs), "runs": runs,
    }


def checked_rows(run):
    offsets = run["plan"]["offsets_s"]
    rows = sorted(run["requests"], key=lambda row: row["arrival"])
    if len(rows) != len(offsets) or any(
            row["arrival"] != i or not isclose(row["planned_at"], offset, abs_tol=1e-7)
            for i, (row, offset) in enumerate(zip(rows, offsets, strict=True))):
        raise ValueError("request rows do not reconcile with the predeclared arrival sequence")
    traces = {trace["request_id"]: trace for trace in run["gateway_traces"]}
    if len(traces) != len(run["gateway_traces"]):
        raise ValueError("duplicate gateway request terminal")
    return rows, traces


def _in_window(row, window):
    return window["start_s"] - 1e-7 <= row["planned_at"] < window["end_s"] - 1e-7


def _met(row, slo):
    return (row["result"] == "success"
            and row["first_content_at"] - row["planned_at"] <= slo["ttfc_ms"] / 1000
            and row["ended_at"] - row["planned_at"] <= slo["e2e_ms"] / 1000)


def propose_slo(run):
    if run["plan"]["role"] != "calibration":
        raise ValueError("SLO proposal requires calibration data")
    rows, _ = checked_rows(run)
    calibration = [row for row in rows if _in_window(row, run["plan"]["windows"][1])]
    if not calibration or any(row["result"] != "success" for row in calibration):
        return None
    proposals = {"basis": "calibration success p95 rounded upward to 10 ms; exploratory, pending Owner approval"}
    for name, key in (("ttfc", "first_content_at"), ("e2e", "ended_at")):
        p95 = distribution(row[key] - row["planned_at"] for row in calibration)["p95_ms"]
        proposals[f"{name}_ms"] = ceil(p95 / 10) * 10
    return proposals


def _outcome(row, trace):
    if row["status"] in (429, 503):
        return "queue_full" if row["status"] == 429 else "unavailable"
    if row["status"] == 504:
        return "queue_deadline" if trace.get("queue_entered_at") is not None and trace.get(
            "dispatched_at") is None else "timeout"
    return row["result"]


def _window_peaks(states, start, end):
    before = next((state for state in reversed(states) if state["changed_at"] <= start), None)
    window = [state for state in states if start < state["changed_at"] < end]
    if before is not None:
        window.append(before)
    return {f"peak_{key}": max((state[field] for state in window), default=None)
            for key, field in (("queue", "queue_depth"), ("active", "active"), ("isolated", "isolated"))}


def summarize(run, slo):
    rows, traces = checked_rows(run)
    windows = {}
    for window in run["plan"]["windows"]:
        start, end = window["start_s"], window["end_s"]
        entries = [row for row in rows if _in_window(row, window)]
        matched = [(row, traces.get(row["request_id"], {})) for row in entries]
        successes = [row for row in entries if row["result"] == "success"]
        met = [row for row in successes if _met(row, slo)] if slo else None
        outcomes = Counter(_outcome(row, trace) for row, trace in matched)
        sent = sum(row["sent_at"] is not None for row in entries)
        completed = sum(row["ended_at"] < end for row in successes)
        windows[window["name"]] = {
            **window, "planned": len(entries), "launched": sum(row["launched_at"] is not None for row in entries),
            "sent": sent, "unsent": len(entries) - sent, "outcomes": dict(outcomes),
            "success_rate": len(successes) / len(entries), "successful_rps_in_window": completed / (end - start),
            "met": len(met) if met is not None else None,
            "slo_rate": len(met) / len(entries) if met is not None else None,
            "slo_goodput_rps_in_window": sum(row["ended_at"] < end for row in met) / (end - start)
            if met is not None else None,
            "slo_met_after_window": sum(row["ended_at"] >= end for row in met) if met is not None else None,
            "ttfc": distribution(row["first_content_at"] - row["planned_at"] for row in successes),
            "e2e": distribution(row["ended_at"] - row["planned_at"] for row in successes),
            "launch_skew": distribution(row["launched_at"] - row["planned_at"]
                                        for row in entries if row["launched_at"] is not None),
            "send_skew": distribution(row["sent_at"] - row["planned_at"]
                                      for row in entries if row["sent_at"] is not None),
            "queue_wait": distribution(trace["queue_wait_s"] for _, trace in matched if "queue_wait_s" in trace),
            **_window_peaks(run.get("state_changes", ()), start, end),
        }
    if sum(window["planned"] for window in windows.values()) != len(rows):
        raise ValueError("planned arrival outside its workload windows")
    end = run["plan"]["windows"][-1]["end_s"]
    drain = [row for row in rows if row["ended_at"] is not None and row["ended_at"] >= end]
    result = {"windows": windows, "drain": {
        "terminals": len(drain), "outcomes": dict(Counter(_outcome(row, traces.get(row["request_id"], {}))
                                                        for row in drain)),
        "last_terminal_ms": 1000 * max((row["ended_at"] - end for row in drain), default=0),
    }}
    if "recovery" in windows:
        switch = windows["recovery"]["start_s"]
        burst = [row for row in rows if _in_window(row, windows["overload"])]
        burst_queue = [traces.get(row["request_id"], {}).get("queue_left_at", switch) for row in burst]
        recovery_met = [row["ended_at"] for row in rows if _in_window(row, windows["recovery"])
                        and slo and _met(row, slo)]
        result["overload_recovery"] = {
            "overload_queue_clear_ms": 1000 * max(0, max(burst_queue) - switch),
            "overload_terminal_clear_ms": 1000 * max(0, max(row["ended_at"] or switch for row in burst) - switch),
            "first_recovery_slo_met_ms": 1000 * (min(recovery_met) - switch) if recovery_met else None,
        }
    return result


def saturation(runs):
    by_rate = defaultdict(list)
    for run in runs:
        if run["plan"]["role"] == "holdout" and "steady" in run["summary"]["windows"]:
            window = run["summary"]["windows"]["steady"]
            by_rate[window["rate"]].append(window)
    classifications = {}
    for rate, windows in sorted(by_rate.items()):
        if any(w["unsent"] or any(w["outcomes"].get(key) for key in ("error", "unavailable", "timeout"))
               for w in windows):
            state = "inconclusive"
        elif all(w["success_rate"] == 1 for w in windows):
            state = "lossless"
        elif all(w["outcomes"].get("queue_full") or w["outcomes"].get("queue_deadline") for w in windows):
            state = "overloaded"
        else:
            state = "mixed"
        classifications[rate] = state
    low = max((rate for rate, state in classifications.items() if state == "lossless"), default=None)
    high = min((rate for rate, state in classifications.items() if state == "overloaded"), default=None)
    return {"steady_rates": classifications, "observed_bracket_rps": [low, high]
            if low is not None and high is not None and low < high else None}


def _metrics(window):
    return {
        "success_rate": window["success_rate"], "slo_rate": window["slo_rate"],
        "ttfc_p95_ms": window["ttfc"]["p95_ms"], "e2e_p95_ms": window["e2e"]["p95_ms"],
        "successful_rps_in_window": window["successful_rps_in_window"],
        "slo_goodput_rps_in_window": window["slo_goodput_rps_in_window"],
        "queue_wait_p95_ms": window["queue_wait"]["p95_ms"],
        "queue_full_rate": window["outcomes"].get("queue_full", 0) / window["planned"],
        "queue_deadline_rate": window["outcomes"].get("queue_deadline", 0) / window["planned"],
    }


def _matched_fixture(window):
    return not (window["unsent"] or any(window["outcomes"].get(key) for key in
                                       ("error", "unavailable", "timeout")))


def predict(measured, seed):
    if measured.get("evidence") != "measured CPU HTTP loopback":
        raise ValueError("simulation validation requires the measured CPU artifact")
    calibration, = [run for run in measured["runs"] if run["plan"]["role"] == "calibration"]
    checked_rows(calibration)
    profile = calibrate(calibration)
    slo = measured["slo_proposal"]
    runs, errors, sensitivity = [], [], []
    for i, actual in enumerate(run for run in measured["runs"] if run["plan"]["role"] == "holdout"):
        checked_rows(actual)
        plan = actual["plan"]
        predicted = simulate(plan, profile, measured["settings"], measured["limits"], seed + i)
        predicted["summary"] = summarize(predicted, slo)
        runs.append(predicted)
        for phase, actual_window in actual["summary"]["windows"].items():
            if phase == "warmup":
                continue
            labels = {"scenario": plan["name"], "repetition": plan["repetition"], "phase": phase}
            if not _matched_fixture(actual_window):
                sensitivity.append(labels)
                continue
            prediction = _metrics(predicted["summary"]["windows"][phase])
            observations = _metrics(actual_window)
            deltas = {key: prediction[key] - value for key, value in observations.items()
                      if prediction[key] is not None and value is not None}
            errors.append({**labels, "actual": observations, "predicted": prediction, "signed_error": deltas})
        if ("overload_recovery" in actual["summary"] and
                all(_matched_fixture(actual["summary"]["windows"][phase]) for phase in ("overload", "recovery"))):
            observations = actual["summary"]["overload_recovery"]
            prediction = predicted["summary"]["overload_recovery"]
            errors.append({"scenario": plan["name"], "repetition": plan["repetition"], "phase": "recovery_timing",
                           "actual": observations, "predicted": prediction,
                           "signed_error": {key: prediction[key] - value for key, value in observations.items()
                                            if prediction[key] is not None and value is not None}})
    absolute, groups = defaultdict(list), defaultdict(list)
    for error in errors:
        for key, delta in error["signed_error"].items():
            absolute[key].append(abs(delta))
        if error["phase"] == "steady":
            for key, value in error["actual"].items():
                if value is not None:
                    groups[error["scenario"], key].append(value)
    spreads = defaultdict(list)
    for (_, key), values in groups.items():
        if len(values) > 1:
            spreads[key].append(max(values) - min(values))
    return {
        "source": "synthetic-fixture", "evidence": "discrete-event simulation; no HTTP execution",
        "calibration": {"workload": calibration["plan"]["name"], "successful_samples": len(profile)},
        "seed": seed, "slo_proposal": slo, "saturation": saturation(runs), "runs": runs, "errors": errors,
        "sensitivity_only_windows": sensitivity,
        "absolute_error": {key: {"n": len(values), "mean": mean(values), "max": max(values)}
                           for key, values in absolute.items()},
        "prediction_error_proposal": {
            "basis": "maximum measured between-repeat span at equal-rate steady holdouts; "
                     "candidate absolute tolerance for an independent repeat, pending Owner approval",
            "thresholds": {key: max(values) or None for key, values in spreads.items()},
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    measurement = commands.add_parser("measure")
    measurement.add_argument("--repetitions", type=int, default=3, choices=range(1, 6))
    simulation = commands.add_parser("simulate")
    simulation.add_argument("--measured", type=Path, required=True)
    simulation.add_argument("--seed", type=int, default=303)
    for command in (measurement, simulation):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        path = private_output(args.out)
        if path.exists():
            raise ValueError("output already exists")
        result = (asyncio.run(measure(args.repetitions)) if args.command == "measure"
                  else predict(json.loads(args.measured.read_text(encoding="utf-8")), args.seed))
        with path.open("x", encoding="utf-8") as output:
            json.dump(result, output, indent=2, allow_nan=False)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({key: result[key] for key in ("evidence", "saturation", "slo_proposal")}, indent=2))


if __name__ == "__main__":
    main()
