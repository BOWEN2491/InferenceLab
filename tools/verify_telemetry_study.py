"""Read-only closeout of C7 archives using the exact frozen analysis implementation."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path
from random import Random
from statistics import median


def canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False, indent=2) + "\n").encode("ascii")


def digest(value):
    return sha256(value).hexdigest()


def require(condition, label):
    if not condition:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_bytes())


def offsets(run):
    rng = Random(run["seed"])
    return [(i + rng.uniform(-0.12, 0.12)) / run["rate"] if i else 0.0 for i in range(run["count"])]


def verify(root, source):
    manifest_bytes = (root / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    manifest_hash = digest(manifest_bytes)
    frozen = manifest["code"]["files"]
    require(all(digest((source / file).read_bytes()) == sha for file, sha in frozen.items()), "frozen files changed")
    require(digest(canonical(frozen)) == manifest["code"]["sha256"], "frozen aggregate hash")
    loader = spec_from_file_location("frozen_analysis", source / "serving_telemetry_analysis.py")
    analysis = module_from_spec(loader)
    loader.loader.exec_module(analysis)
    idx = read(root / "RAW_EVIDENCE_INDEX.json")
    for group, directory in (("formal", root), ("readiness", root.parent)):
        for row in idx[group]:
            path = (directory / row["path"]).resolve()
            require(path.is_relative_to(directory.resolve()), "index path outside supplied evidence root")
            payload = path.read_bytes()
            require(len(payload) == row["size_bytes"] and digest(payload) == row["sha256"], row["path"])
    report = read(root / "EXPERIMENT_SUMMARY.json")
    by_run = {row["id"]: row for row in report["per_run"]}
    counts, classifications = Counter(), Counter()
    schedule = defaultdict(set)
    scraped = defaultdict(list)
    lateness, misses, records = [], [], []
    res = root / "reconciliation.json"
    persisted = read(res)
    minimum_checkpoint = float("inf")
    for run in manifest["runs"]:
        identity = run["id"]
        record_path = root / "checkpoints" / f"{identity}.json"
        minimum_checkpoint = min(minimum_checkpoint, record_path.stat().st_mtime)
        checkpoint = read(record_path)
        records.append(checkpoint)
        require(all(checkpoint[k] == value for k, value in run.items()), identity)
        require(checkpoint["manifest_sha256"] == manifest_hash, identity)
        require(digest((root / checkpoint["artifact"]).read_bytes()) == checkpoint["artifact_sha256"], identity)
        raw = read(root / checkpoint["artifact"])
        expected = offsets(run)
        schedule[(run["load"], run["block"])].add(digest(canonical(expected)))
        if "schedule_offsets_sha256" in by_run[identity]:
            # Older receipts use compact JSON for the offset-array fingerprint.
            observed_hash = by_run[identity]["schedule_offsets_sha256"]
            variants = (canonical(expected), json.dumps(expected, separators=(",", ":")).encode(),
                        json.dumps(expected).encode())
            require(observed_hash in {digest(value) for value in variants}, f"schedule receipt for {identity}")
        for ordinal, row in enumerate(raw["measured"]):
            require(row["arrival"] == ordinal
                    and math.isclose(row["planned_at"] - raw["origin"], expected[ordinal], abs_tol=1e-7),
                    f"actual schedule for {identity}")
            late = None if "woke_at" not in row else 1000 * (row["woke_at"] - row["planned_at"])
            if late is not None:
                lateness.append(late)
            if row["result"] == "missed":
                misses.append(dict(id=identity, load=run["load"], arm=run["arm"], block=run["block"],
                                   scheduled_index=ordinal, wake_lateness_ms=late))
        summary = analysis.reconcile(raw["measured"], raw["origin"], run["count"] / run["rate"])
        require(all(checkpoint["summary"][k] == v for k, v in summary.items()), f"raw summary for {identity}")
        require(max(raw["rss_bytes"]) / 1024**2 == checkpoint["summary"]["rss_peak_mib"], f"RSS for {identity}")
        if run["arm"] == "C":
            scraped[run["load"]].append(raw)
        warm = raw["warmup"]
        require(len(warm) == run["warmup_count"] and all(row["result"] == "success" for row in warm), identity)
        counts.update({k: summary[k] for k in ("scheduled", "sent", "terminal", "successful")})
        counts.update(warmup_scheduled=len(warm), warmup_successful=len(warm))
        classifications.update(summary["classifications"])
    require(len(records) == 48 and len(schedule) == 12 and all(len(v) == 1 for v in schedule.values()), "block design")
    require(records == persisted["runs"] and dict(counts) == report["counts"] == persisted["counts"], "conservation")
    require({k: v for k, v in classifications.items() if k != "success"}
            == report["request_failure_classifications"], "classification conservation")
    recalculated = analysis.analyze(records, manifest["seed"])
    require(recalculated == persisted["analysis"] == report["paired_analysis"], "paired analysis differs")
    for load, arms in scraped.items():
        samples = [sample for arm in arms for sample in arm["retention"]]
        observed = report["telemetry"][load]
        require(round(2048 * max(row["entries"] for row in samples)) == observed["peak_ring_entries"]
                and round(4 * 1024**2 * max(row["bytes"] for row in samples)) == observed["peak_ring_bytes"]
                and len(samples) == observed["scrapes"]
                and sum(len(arm["event_latency_ms"]) for arm in arms) == observed["events"],
                f"raw retention and delivery for {load}")
    canonical_reconciliation = canonical(persisted | {"analysis": recalculated})
    comparisons = [item for cell in recalculated.values() for metric in cell["metrics"].values()
                   for item in metric["contrasts"].values()]
    timing = report["timing"]
    launched = datetime.fromisoformat(timing["launch_utc"].replace("Z", "+00:00")).timestamp()
    reconciled = datetime.fromisoformat(timing["reconciliation_utc"].replace("Z", "+00:00")).timestamp()
    watchdog = read(root / "watchdog.json")
    manifests_before = (root / "manifest.json").stat().st_mtime <= launched <= minimum_checkpoint <= reconciled + 2
    require(watchdog["manifest_sha256"] == manifest_hash == report["manifest_sha256"], "watchdog manifest")
    require(manifests_before, "manifest and first checkpoint timestamps")
    require(reconciled <= watchdog["deadline_unix"], "run completed beyond deadline")
    require(not report["source_repairs"] and all(row["attempt"] == 1 for row in records), "repairs or retries")
    require(len(list(root.glob("watchdog-*.log"))) == 1, "unexpected number of watchdog launches")
    require(report["cleanup"]["verified"] and not report["cleanup"]["listening_formal_addresses"]
            and not report["cleanup"]["live_study_processes"] and not report["cleanup"]["paid_resources_created"],
            "cleanup receipt")
    require(digest((root.parent / "calibration-final/reconciliation.json").read_bytes())
            == manifest["calibration"]["calibration_sha256"], "calibration provenance")
    require(digest((root.parent / "pilot/reconciliation.json").read_bytes()) == manifest["pilot_sha256"],
            "pilot provenance")
    drift = {}
    for load in recalculated:
        cells = [row for row in records if row["load"] == load]
        delta = [cells[i + 3]["summary"]["e2e_p95_ms"] - cells[i]["summary"]["e2e_p95_ms"]
                 for i in range(0, len(cells), 4)]
        ordered_by_arm = [[row for row in cells if row["arm"] == arm] for arm in analysis.ARMS]
        first_last = {rows[0]["arm"]: rows[-1]["summary"]["e2e_p95_ms"] - rows[0]["summary"]["e2e_p95_ms"]
                      for rows in ordered_by_arm}
        drift[load] = dict(last_minus_first_e2e_p95_ms=delta, median_ms=median(delta),
                           block6_minus_block1_by_arm_e2e_p95_ms=first_last,
                           estimate="descriptive, mixes randomized arms and within-block position")
    machine = manifest["environment"]
    return dict(source="synthetic-fixture", manifest_sha256=manifest_hash, code_sha256=manifest["code"]["sha256"],
                indexed_files={key: len(idx[key]) for key in ("formal", "readiness")},
                counts=dict(counts), classifications=dict(classifications), unique_valid_runs=len(records),
                latency_pairs=counts["successful"], missed=misses, wake_lateness_count=len(lateness),
                wake_lateness_p99_ms=analysis.nearest(lateness, 99), wake_lateness_max_ms=max(lateness),
                comparison_count=len(comparisons), intervention_comparisons=sum(
                    item["clears_null_envelope"] is not None for item in comparisons),
                comparisons_clearing_null=sum(item["clears_null_envelope"] is True for item in comparisons),
                equivalence_margin=None, drift=drift,
                environment={"os": machine["os"], "python": machine["python"], "logical_cpus": machine["logical_cpus"],
                             "machine": machine["machine"], "dependencies": machine["dependencies"]},
                calibration=manifest["calibration"], elapsed_seconds=timing["elapsed_seconds"],
                sampled_working_set="4 Hz aggregate Windows serving job working set; independent of private commit",
                recorded_guards=watchdog["preflight"], deadline_seconds=manifest["deadline_seconds"],
                criteria_precedes_measurement=True, full_quiet_machine_trace="not recorded",
                cleanup_verified=True, summary_byte_reproduction="original report generator not archived",
                summary_sha256=digest((root / "EXPERIMENT_SUMMARY.json").read_bytes()),
                reconciliation_bytes_exact=canonical_reconciliation == res.read_bytes(),
                paired=recalculated, telemetry=report["telemetry"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal", type=Path, required=True)
    parser.add_argument("--frozen-source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.formal.resolve().parent):
        parser.error("write verification output outside the original evidence archive")
    receipt = verify(args.formal, args.frozen_source)
    with args.out.open("xb") as writer:
        writer.write(canonical(receipt))
    print(f"{receipt['unique_valid_runs']} runs; {receipt['latency_pairs']} latency pairs; "
          f"{receipt['comparison_count']} paired rows; wake lateness p99 {receipt['wake_lateness_p99_ms']:.3f} ms")


if __name__ == "__main__":
    main()
