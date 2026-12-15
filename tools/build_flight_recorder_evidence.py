"""Project private archives onto the public Flight Recorder schema using field allowlists.

The transformation preserves original outcomes and evidence coverage. Paths, raw
identifiers, prompts, responses and GPU candidate/lease guesses never cross the boundary.
"""

import argparse
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re

VERSION = "flight-recorder-evidence/1"
CAPACITY = ("slots", "active", "quarantined", "eligible_free", "ineligible_free")
OUTCOME = ("client_outcome", "http_status", "execution_termination", "measurement_validity", "ttfc_s", "e2e_s")
EVENTS = {"snapshot", "heartbeat", "route_committed", "lease_dispatched", "first_content", "queue_entered",
          "lease_quarantined", "queue_left", "request_completed", "worker_draining", "generation_exited",
          "generation_replaced", "lease_stopped_and_released", "replacement_allowed", "worker_qualified",
          "worker_health", "reservation_released"}


def read(path):
    return json.loads(path.read_bytes())


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def payload(data):
    return (json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n").encode()


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def select(obj, keys):
    return {key: obj[key] for key in keys if key in obj}


def label(value):
    if value is None:
        return None
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", value):
        raise ValueError("archive contains a field outside the public enum syntax")
    return value


def alias(value):
    return None if value is None else sha256((VERSION + str(value)).encode()).hexdigest()[:24]


def ledger(source):
    return dict(revision=source["revision"], capacity=select(source["capacity"], CAPACITY),
                queue=[alias(key) for key in source["queue"]],
                workers=[select(row, CAPACITY) | dict(worker=alias(row["worker"]),
                         generation=alias(row["generation"]), state=label(row["state"])) for row in source["workers"]],
                leases=[dict(request=alias(row["request"]), worker=alias(row["worker"]),
                             generation=alias(row["generation"]), slot=row["slot"], state=label(row["state"]))
                        for row in source["leases"]])


def terminal(source):
    row = select(source, OUTCOME)
    for key in ("client_outcome", "execution_termination", "measurement_validity"):
        if key in row:
            row[key] = label(row[key])
    return row


def cpu_recording(path):
    raw = records(path)
    origin = raw[0]["data"]["published_at"]
    epoch = alias(raw[0]["data"]["epoch"]) + "00000000"
    events = []
    for event in raw:
        source = event["data"]
        kind = event["event"]
        if kind not in EVENTS or source["epoch"] != raw[0]["data"]["epoch"]:
            raise ValueError("unexpected event kind or epoch in CPU recording")
        row = terminal(source) | dict(epoch=epoch, sequence=source["sequence"],
                                      published_at=round(source["published_at"] - origin, 6))
        for key in ("request", "worker"):
            if key in source:
                row[key] = alias(source[key])
        for key in ("affected_requests", "released_leases"):
            if key in source:
                row[key] = [alias(item) for item in source[key]]
        if "status" in source:
            row["status"] = {key: label(source["status"][key]) for key in ("activity", "freshness")}
        if "recent" in source:
            row["recent"] = [terminal(item) | {"request": alias(item["request"])} for item in source["recent"]]
        if "ledger" in source:
            row["ledger"] = ledger(source["ledger"])
        if "decision" in source:
            route = source["decision"]
            row["decision"] = dict(policy=label(route["policy"]), slot=route["slot"],
                                   selected_worker=alias(route["selected_worker"]), generation=alias(route["generation"]),
                                   candidates=[dict(worker=alias(item["worker"]), score=item["score"])
                                               for item in route["candidates"]])
        if "delivered_at" in source:
            row["delivered_at"] = round(source["delivered_at"] - origin, 6)
        if "resync_reason" in source:
            row["resync_reason"] = label(source["resync_reason"])
        events.append(dict(event=kind, cursor=epoch + ":" + str(row["sequence"]), data=row))
    if events[0]["event"] != "snapshot" or any(b["data"]["sequence"] != a["data"]["sequence"] + 1
                                             for a, b in zip(events, events[1:])):
        raise ValueError("CPU recording is not a complete suffix")
    return events


def relative(row, prefix, origin):
    value = row.get(prefix)
    return round(value - origin, 6) if isinstance(value, (int, float)) else None


def per_request(run, rows, *, c4=False, traces=()):
    worker_by_id = {row["request_id"]: row for row in traces}
    origin = min((row.get("started_at", row.get("planned_at")) for row in rows
                  if row.get("started_at", row.get("planned_at")) is not None), default=0)
    result = []
    for index, row in enumerate(rows):
        trace = worker_by_id.get(row.get("request_id"), {})
        if c4:
            start = relative(row, "started_at", origin)
            first = start + row["ttfc"] if start is not None and row.get("ttfc") is not None else None
            result.append(dict(ref=f"{run}-{index + 1:03}", at=start, first=first,
                               terminal=relative(row, "ended_at", origin), outcome=label(row.get("client_outcome")),
                               execution=label(row.get("execution")), validity=label(row.get("validity")),
                               warmup=row.get("warmup"), status=row.get("status"), cached_tokens=None,
                               worker=None, generation=None, dispatch=None, queue=None))
        else:
            at = relative(row, "planned_at", origin)
            result.append(dict(ref=f"{run}-{index + 1:03}", at=at,
                               first=relative(row, "first_content_at", origin),
                               terminal=relative(row, "ended_at", origin), outcome=label(row.get("result")),
                               execution=label(row.get("execution")), validity=label(row.get("validity")),
                               warmup=bool(row["_warmup"]), status=row.get("status"),
                               cached_tokens=trace.get("cached_tokens"), worker=alias(trace.get("worker_id")),
                               generation=alias(trace.get("worker_generation")),
                               dispatch=relative(trace, "dispatched_at", origin),
                               queue=trace.get("queue_wait_s")))
    return dict(id=run, requests=result, duration=max((max(row["terminal"] or 0, row["at"] or 0)
                                                      for row in result), default=0))


def gpu_runs(root, phase):
    folder = root / "artifacts/verified/evidence"
    if phase == "c4":
        return [per_request(path.parent.name, records(path), c4=True)
                for path in sorted(folder.glob("c4-*/requests.jsonl"))]
    runs = []
    for path in sorted((folder / phase).glob("block-*-arm-*.json")):
        data = read(path)
        warmup_end = data["plan"]["windows"][0]["end_s"]
        rows = [row | {"_warmup": row["planned_at"] < warmup_end} for row in data["requests"]]
        runs.append(per_request(path.stem, rows, traces=data["gateway_traces"]) | {"policy": label(data["policy"])})
    return runs


def descriptor(archive_id, path, count, coverage):
    return dict(archive_id=archive_id, archive_sha256=digest(path), rows=count, coverage=coverage)


def bundle(args):
    recording_path = args.readiness / "demo-scripted/events.jsonl"
    recording = cpu_recording(recording_path)
    c3 = read(args.c3 / "measured-cpu-verified.json")
    c3_series = [dict(id=label(run["plan"]["name"]), repetition=run["plan"]["repetition"], points=[
        dict(at=point["changed_at"], queue=point["queue_depth"], active=point["active"],
             quarantined=point["isolated"]) for point in run["state_changes"]]) for run in c3["runs"]]
    c3_sim_path = args.c3 / "simulation-verified.json"
    sim = read(c3_sim_path)
    c3_sim = dict(bracket=sim["saturation"].get("observed_bracket_rps"),
                  errors=len(sim["errors"]), trials=len(sim["runs"]), retained="Summary only")
    closeout = read(args.closeout)
    tcp = [dict(nodelay=bool(run["tcp_nodelay"][0]), reused_samples=len(run["rows"]) - 1,
                upstream_to_client_median_ms=run["reused_ms"][3]) for run in read(args.tcp)]
    studies = {}
    provenance = {
        "recorded": descriptor("c7-scripted-cpu-recording", recording_path, len(recording),
                               "Event-complete within captured interval; scripted CPU Mock fault"),
        "c3": descriptor("c3-cpu-measured-verified", args.c3 / "measured-cpu-verified.json",
                         sum(len(run["points"]) for run in c3_series), "Aggregate state only"),
        "simulation": descriptor("c3-simulation-verified", c3_sim_path, len(sim["runs"]), "Summary only"),
        "c7": descriptor("c7-formal-closeout", args.readiness / "formal/manifest.json",
                         closeout["unique_valid_runs"], "Windows CPU Mock matched blocks"),
        "tcp": descriptor("c5-offline-linux-tcp-reproduction", args.tcp, len(tcp),
                          "Controlled upstream-to-client reuse summary"),
    }
    for phase in ("c4", "c5", "c6"):
        root = getattr(args, phase)
        runs = gpu_runs(root, phase)
        studies[phase] = runs
        provenance[phase] = descriptor(phase + "-verified-archive", root / "artifacts/evidence.tar.gz",
                                       sum(len(run["requests"]) for run in runs), "Captured request spans only")
    c7 = select(closeout, ("counts", "classifications", "unique_valid_runs", "latency_pairs", "paired", "telemetry",
                           "code_sha256", "manifest_sha256", "comparison_count", "wake_lateness_p99_ms"))
    return dict(schema=1, transformation=VERSION, recording=recording, gpu=studies, c3=c3_series,
                simulation=c3_sim, c7=c7, tcp=tcp, provenance=provenance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("readiness", "c3", "c4", "c5", "c6", "tcp", "closeout", "out", "golden"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    original = [args.readiness, args.c3, args.c4, args.c5, args.c6]
    for output in (args.out, args.golden):
        if output.resolve() == args.tcp.resolve() or any(output.resolve().is_relative_to(root.resolve()) for root in original):
            parser.error("output must be outside original archives")
    result = bundle(args)
    for path, value in ((args.out, result),
                        (args.golden, {"events": result["recording"], "source": "recorded-cpu-mock"})):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload(value))
        print(path.name, digest(path))
    print("Projected GPU request rows:", {name: sum(len(run["requests"]) for run in rows)
                                         for name, rows in result["gpu"].items()})
    print("CPU event coverage:", dict(Counter(row["event"] for row in result["recording"])))


if __name__ == "__main__":
    main()
