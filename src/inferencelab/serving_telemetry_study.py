"""Freeze, execute and reconcile independent CPU Mock telemetry overhead runs.

Responsibilities: workload identity, isolation, watchdog deadlines, checkpoints and analysis.
Authority: frozen manifest and atomically committed run records. Non-responsibilities: modifying
source during a study, changing serving policy, or making claims about GPU operation.
Invariants: a checkpoint belongs to one manifest and one code/environment fingerprint.
"""

import argparse
import asyncio
import hashlib
import json
import os
import platform
import re
import socket
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter, sleep, time
from uuid import uuid4

from .serving import worker_client
from .serving_bench import loopback, open_loop, private_output
from .serving_cpu_demo import LAUNCH_SLACK, SETTINGS, configuration, demo_app, events, wait_for
from .serving_study_guard import MIB, OwnedJob, exclusive, host_cpu_counters, native_python, preflight
from .serving_telemetry import METRICS, SNAPSHOT, STREAM
from .serving_telemetry_analysis import ARMS, analyze, nearest, reconcile

MODULE = "inferencelab.serving_telemetry_study"
DEMO = "inferencelab.serving_cpu_demo"
CODE = ("__init__", "engines", "schema", "serving", "serving_bench", "serving_core", "serving_mock",
        "serving_pool", "serving_cpu_demo", "serving_telemetry", "serving_metrics",
        "serving_telemetry_analysis", "serving_telemetry_study", "serving_study_guard")
DEPENDENCIES = ("anyio", "certifi", "click", "h11", "httpcore", "httpx", "idna", "starlette", "uvicorn")
LIMITS = dict(min_cpu_count=4, min_available_mib=768, min_disk_mib=1024,
              host_cpu_max_fraction=0.85, host_cpu_grace_samples=5,
              watchdog_poll_s=1, job_commit_mib=768, job_processes=12,
              serving_commit_mib=384, serving_processes=5, attempts_per_run=2)
INTERRUPTED = 75
RETENTION = re.compile(r'inferencelab_telemetry_retention_ratio\{limit="(entries|bytes)"\} ([0-9.eE+-]+)')


def canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False, indent=2) + "\n").encode("ascii")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def atomic(path, value):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    with temporary.open("xb") as writer:
        writer.write(canonical(value))
        writer.flush()
        os.fsync(writer.fileno())
    for attempt in range(6):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            # A Windows reader can briefly hold a handle without delete sharing.
            if attempt == 5:
                raise
            sleep(0.05)


def fingerprint():
    root = Path(__file__).resolve().parent
    files = {name + ".py": sha((root / (name + ".py")).read_bytes()) for name in CODE}
    return dict(sha256=sha(canonical(files)), files=files)


def environment():
    return dict(python=sys.version, interpreter=str(Path(sys.executable).resolve()), os=platform.platform(),
                machine=platform.machine(), host=socket.gethostname(), logical_cpus=os.cpu_count(),
                dependencies={name: version(name) for name in DEPENDENCIES})


def note(root, event, reason, *, affected=(), action="inspect the recorded attempt", change=None):
    entry = dict(timestamp=datetime.now(timezone.utc).isoformat(), event=event, failure_and_root_cause=reason,
                 modified_files=[], actual_diff="none", before_code=fingerprint()["sha256"],
                 after_code=fingerprint()["sha256"], change_rationale="operational recovery",
                 measurement_impact="no source change", validation_performed="checkpoint and artifact hashes on recovery",
                 affected_runs=list(affected), resume_or_rerun=action)
    if change is not None:
        entry.update(change)
    with (root / "AUTONOMOUS_RUN_LOG.md").open("a", encoding="utf-8", newline="\n") as writer:
        writer.write(f"\n## {entry['timestamp']} {event}\n\n")
        for key, value in entry.items():
            if key not in ("timestamp", "event"):
                writer.write(f"- **{key.replace('_', ' ')}** {value}\n")
        writer.flush()
        os.fsync(writer.fileno())


def design(kind, rates, seed):
    rng = Random(seed)
    if kind == "calibration":
        combinations = [(f"rate-{rate:g}", repeat, rate) for rate in rates for repeat in (1, 2)]
        rng.shuffle(combinations)
        for load, block, rate in combinations:
            yield dict(id=f"{load}-{block:02}-A", load=load, block=block, arm="A",
                       rate=rate, count=120, seed=rng.getrandbits(32), warmup_count=16)
        return
    for level, rate in zip(("L1", "L2"), rates, strict=True):
        for block in range(1, (6 if kind == "formal" else 1) + 1):
            workload_seed = rng.getrandbits(32)
            order = list(ARMS)
            rng.shuffle(order)
            for arm in order:
                yield dict(id=f"{level}-{block:02}-{arm}", load=level, block=block, arm=arm, rate=rate,
                           count=1200 if kind == "formal" else 36, seed=workload_seed, warmup_count=20)


def saturation(calibration):
    report = read(calibration)
    if report["kind"] != "calibration" or report["reconciled"] is not True:
        raise ValueError("load selection requires reconciled calibration evidence")
    grouped = {}
    for row in report["runs"]:
        summary = row["summary"]
        if summary["sent"] != summary["scheduled"]:
            raise ValueError("calibration with missed sends cannot establish serving saturation")
        load_loss = sum(summary["classifications"].get(kind, 0)
                        for kind in ("rejected_429", "gateway_timeout"))
        if summary["successful"] + load_loss != summary["scheduled"]:
            raise ValueError("non-load errors prevent saturation calibration")
        grouped.setdefault(row["rate"], []).append(load_loss)
    tested = sorted(grouped)
    gaps = [(low, high) for low, high in zip(tested, tested[1:])
            if len(grouped[low]) == len(grouped[high]) == 2 and not any(grouped[low]) and all(grouped[high])]
    if len(gaps) != 1:
        raise ValueError(f"calibration did not find a unique adjacent lossless/overloaded bracket: {grouped}")
    low, high = gaps[0]
    estimated = (low + high) / 2
    return dict(bracket_rps=[low, high], estimate_rps=estimated,
                selected_rps=[round(0.50 * estimated, 2), round(0.875 * estimated, 2)],
                c3_observed_bracket_rps=[20, 26], calibration_sha256=sha(calibration.read_bytes()))


def freeze(root, args):
    if args.kind == "calibration":
        rates = args.rates or [16, 20, 23, 26, 30]
        calibration = None
    else:
        if args.calibration is None:
            raise ValueError("pilot and formal loads require a reconciled calibration report")
        calibration = saturation(args.calibration)
        rates = calibration["selected_rps"]
    if len(set(rates)) != len(rates) or not all(5 <= rate <= 60 for rate in rates):
        raise ValueError("invalid study rates")
    runs = list(design(args.kind, rates, args.seed))
    nominal = sum(run["count"] / run["rate"] + run["warmup_count"] / 8 for run in runs)
    if args.kind == "formal":
        if args.pilot is None:
            raise ValueError("formal freezing requires the reconciled four-arm pilot")
        pilot = read(args.pilot)
        if (pilot["kind"] != "pilot" or not pilot["reconciled"] or
                {(run["load"], run["arm"]) for run in pilot["runs"]} !=
                {(load, arm) for load in ("L1", "L2") for arm in ARMS}):
            raise ValueError("pilot coverage is incomplete")
        if pilot["code_sha256"] != fingerprint()["sha256"] or pilot["environment"] != environment():
            raise ValueError("pilot must use the formal code and environment")
        if any(run["rate"] != rates[int(run["load"][1]) - 1] for run in pilot["runs"]):
            raise ValueError("formal rates must match the pilot")
        if any(run["summary"]["successful"] != run["summary"]["scheduled"] for run in pilot["runs"]):
            raise ValueError("pilot did not support the chosen loads without request losses")
        if any(run["arm"] == "C" and (run["summary"]["event_delivery"]["n"] == 0
                                     or run["summary"]["scrapes"] == 0) for run in pilot["runs"]):
            raise ValueError("instrumented pilot path lacks event or scrape observations")
        setup = [max(0, run["wall_seconds"] - run["count"] / run["rate"] - run["warmup_count"] / 8)
                 for run in pilot["runs"]]
        expected = [round((nominal + len(runs) * median(setup)) / 60, 1),
                    round((nominal + len(runs) * (max(setup) + 3)) / 60, 1)]
        overall = min(10800, ceil_to_second(expected[-1] * 60 * 1.5 + 180))
        pilot_hash = sha(args.pilot.read_bytes())
    else:
        expected, pilot_hash = None, None
        overall = ceil_to_second(nominal * 2 + 35 * len(runs) + 120)
    for run in runs:
        run["timeout_s"] = ceil_to_second(run["count"] / run["rate"] + run["warmup_count"] / 8 + 25)
    manifest = dict(schema=1, kind=args.kind, source="synthetic-fixture", runs=runs, seed=args.seed,
                    planned_scheduled=sum(run["count"] for run in runs),
                    warmup_scheduled=sum(run["warmup_count"] for run in runs), calibration=calibration,
                    pilot_sha256=pilot_hash, environment=environment(), code=fingerprint(), serving=configuration(),
                    limits=LIMITS, deadline_seconds=overall, estimated_minutes=expected,
                    workload="open loop, per-cell seed, 12% within-slot uniform jitter; 8 rps warmup and drain",
                    arm_protocol={"A": "off", "A-prime": "independent off null", "B": "on no observer clients",
                                  "C": "on, continuous headless SSE and 1 Hz metrics"},
                    timing="TTFC and E2E from planned arrival to client first content or verified terminal; "
                           "successful requests only. Throughput counts successes before the schedule window ends. "
                           "Serving job CPU is per sent request, RSS is peak sampled aggregate working set (4 Hz). "
                           "Event latency uses same-host perf_counter publication to SSE decode.",
                    percentiles="nearest rank ceil(p*N), ms; empty samples are null",
                    analysis="per load across complete matched blocks, median of paired differences, 10,000 "
                             "seeded percentile-bootstrap resamples (95%) over blocks; relative pairs use right arm "
                             "denominator, omitting zero. A-prime minus A is the null; a contrast clears only if "
                             "the entire absolute interval falls outside the largest absolute observed null.",
                    recovery="at most two attempts per run including abandoned attempts; skip only verified "
                             "checkpoints. Fingerprint or environment change requires a new directory and rerunning "
                             "all matched blocks; retain the old directory.",
                    stop="deadline, host guard, ownership failure, unresolved arm failure, manifest change, "
                         "or completion. User stop can resume within the original deadline.")
    root.mkdir(parents=True, exist_ok=False)
    atomic(root / "manifest.json", manifest)
    (root / "AUTONOMOUS_RUN_LOG.md").write_text("# C7 autonomous run log\n", encoding="utf-8")
    return manifest


def ceil_to_second(seconds):
    return int(seconds) + 1


def offsets(run):
    rng = Random(run["seed"])
    return [(index + rng.uniform(-0.12, 0.12)) / run["rate"] if index else 0.0
            for index in range(run["count"])]


async def monitor_stream(url, observed, ready, window):
    async with worker_client(url) as client:
        async with client.stream("GET", STREAM) as response:
            response.raise_for_status()
            position = None
            epoch = None
            async for kind, cursor, data in events(response):
                if position is None:
                    if kind != "snapshot":
                        raise RuntimeError("initial SSE event was not a snapshot")
                    epoch = data["epoch"]
                    ready.set()
                elif data["epoch"] != epoch or data["sequence"] != position + 1 or kind == "snapshot":
                    raise RuntimeError("fast SSE stream lost continuity")
                position = data["sequence"]
                if cursor != f"{epoch}:{position}":
                    raise RuntimeError("SSE cursor does not match its event")
                published = data["published_at"]
                if window[0] <= published < window[1]:
                    observed.append(max(0, (perf_counter() - published) * 1000))
    raise RuntimeError("fast SSE stream closed prematurely")


async def scrape(url, samples, ready, window):
    async with worker_client(url) as client:
        target = perf_counter()
        while target < window[1]:
            await asyncio.sleep(max(0, target - perf_counter()))
            response = await client.get(METRICS, timeout=2)
            response.raise_for_status()
            values = dict((limit, float(value)) for limit, value in RETENTION.findall(response.text))
            if set(values) != {"entries", "bytes"}:
                raise RuntimeError("missing telemetry retention metrics")
            ready.set()
            if window[0] <= target < window[1]:
                samples.append(values)
            target += 1


async def sample_rss(job, samples, stop):
    while not stop.is_set():
        samples.append(job.rss())
        await asyncio.sleep(0.25)


async def ready_address(path, process, timeout):
    async with asyncio.timeout(timeout):
        while not path.exists():
            if process.poll() is not None:
                raise RuntimeError(f"demo exited before readiness: {process.returncode}")
            await asyncio.sleep(0.025)
    return path.read_text(encoding="ascii")


async def wait_process(process, seconds):
    async with asyncio.timeout(seconds):
        while process.poll() is None:
            await asyncio.sleep(0.025)
    return process.returncode


async def run_arm(directory, run, limits, *, inject_timeout=False):
    ready, stop = directory / "ready.address", directory / "stop.signal"
    start = perf_counter()
    process = None
    with OwnedJob(process_limit=limits["serving_processes"], commit_mib=limits["serving_commit_mib"]) as job:
        try:
            args = [DEMO, "serve", "--ready-file", str(ready), "--stop-file", str(stop)]
            if run["arm"] in ("B", "C"):
                args.append("--telemetry")
            process = job.start(args, directory / "demo.log")
            url = await ready_address(ready, process, 12)
            if inject_timeout:
                async with asyncio.timeout(0.15):
                    await asyncio.Event().wait()
            latency, retention, rss = [], [], []
            sampling_stop, stream_ready, scrape_ready = asyncio.Event(), asyncio.Event(), asyncio.Event()
            window = [float("inf"), float("inf")]
            stream_task = (asyncio.create_task(monitor_stream(url, latency, stream_ready, window))
                           if run["arm"] == "C" else None)
            scraper = (asyncio.create_task(scrape(url, retention, scrape_ready, window))
                       if stream_task else None)
            sampler = None
            try:
                if stream_task:
                    async with asyncio.timeout(4):
                        await asyncio.gather(stream_ready.wait(), scrape_ready.wait())
                warm = await open_loop(url, [i / 8 for i in range(run["warmup_count"])], LAUNCH_SLACK, SETTINGS)
                if any(row["result"] != "success" for row in warm):
                    raise RuntimeError("warmup did not reconcile")
                await asyncio.sleep(0.2)
                async with worker_client(url) as client:
                    response = await client.get("/ready", timeout=2)
                    response.raise_for_status()
                    if response.json()["queue"] or response.json()["leases"]:
                        raise RuntimeError("warmup did not drain")
                duration = run["count"] / run["rate"]
                origin = perf_counter() + 0.10
                window[:] = [origin, origin + duration]
                cpu_before, _ = job.cpu_and_active()
                sampler = asyncio.create_task(sample_rss(job, rss, sampling_stop))
                rows = await open_loop(url, offsets(run), LAUNCH_SLACK, SETTINGS, start=origin)
                await asyncio.sleep(max(0, window[1] - perf_counter()))
                if scraper:
                    await scraper
                cpu_after, _ = job.cpu_and_active()
                rss.append(job.rss())
                if stream_task and stream_task.done():
                    await stream_task
                received = latency.copy()
            finally:
                sampling_stop.set()
                for task in (sampler, scraper, stream_task):
                    if task is not None:
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                if sampler is not None and not sampler.cancelled() and sampler.exception() is not None:
                    raise sampler.exception()
            summary = reconcile(rows, origin, duration)
            summary.update(warmup_scheduled=len(warm), warmup_successful=sum(row["result"] == "success" for row in warm),
                           cpu_ms_per_sent=(cpu_after - cpu_before) * 1000 / summary["sent"] if summary["sent"] else None,
                           rss_peak_mib=max(rss) / MIB, scrapes=len(retention),
                           event_delivery={"n": len(received), **{f"p{p}_ms": nearest(received, p) for p in (50, 95, 99)}},
                           retention_peak={key: max((sample[key] for sample in retention), default=None)
                                           for key in ("entries", "bytes")})
            async with worker_client(url) as client:
                response = await client.get("/ready", timeout=2)
                response.raise_for_status()
                if response.json()["queue"] or response.json()["leases"]:
                    raise RuntimeError("measured requests did not drain")
                if run["arm"] == "C":
                    snapshot = await client.get(SNAPSHOT, timeout=2)
                    snapshot.raise_for_status()
                    summary["retained_recent"] = len(snapshot.json()["recent"])
            stop.touch(exist_ok=False)
            if await wait_process(process, 7) != 0 or job.cpu_and_active()[1]:
                raise RuntimeError("demo did not shut down with all owned workers reaped")
            atomic(directory / "raw.json", dict(warmup=warm, measured=rows, origin=origin,
                                                 event_latency_ms=received, retention=retention, rss_bytes=rss))
            return summary, perf_counter() - start
        finally:
            job.close()
            if process is not None:
                await wait_process(process, 5)


def validated(root):
    manifest_path = root / "manifest.json"
    payload = manifest_path.read_bytes()
    manifest = json.loads(payload)
    if manifest["schema"] != 1 or manifest["code"] != fingerprint() or manifest["environment"] != environment():
        raise RuntimeError("frozen code/environment identity no longer matches")
    if (manifest["serving"] != configuration() or manifest["limits"] != LIMITS
            or not 0 < manifest["deadline_seconds"] <= 10800
            or any(run["timeout_s"] != ceil_to_second(run["count"] / run["rate"] + run["warmup_count"] / 8 + 25)
                   for run in manifest["runs"])):
        raise RuntimeError("manifest serving configuration or resource limits are invalid")
    if manifest["kind"] != "calibration":
        desired = list(design(manifest["kind"], manifest["calibration"]["selected_rps"], manifest["seed"]))
        if [{key: value for key, value in run.items() if key != "timeout_s"} for run in manifest["runs"]] != desired:
            raise RuntimeError("manifest arm order or workload does not match frozen design")
    return manifest, sha(payload)


def checkpoints(root, manifest, digest):
    expected = {run["id"]: run for run in manifest["runs"]}
    records = {}
    for path in (root / "checkpoints").glob("*.json"):
        record = read(path)
        run = expected.get(path.stem)
        if run is None or any(record.get(key) != value for key, value in run.items()):
            raise RuntimeError(f"unexpected checkpoint identity: {path.name}")
        artifact = root / record["artifact"]
        if (not artifact.resolve().is_relative_to((root / "attempts" / run["id"]).resolve()) or
                record["manifest_sha256"] != digest or sha(artifact.read_bytes()) != record["artifact_sha256"]):
            raise RuntimeError(f"checkpoint fingerprint mismatch: {path.name}")
        summary = record["summary"]
        if (summary["scheduled"] != run["count"] or sum(summary["classifications"].values()) != run["count"]
                or summary["warmup_scheduled"] != run["warmup_count"]
                or summary["warmup_successful"] != run["warmup_count"]
                or not 0 <= summary["successful"] <= summary["sent"] <= summary["scheduled"]
                or not summary["successful"] <= summary["terminal"] <= summary["scheduled"]):
            raise RuntimeError(f"unreconciled checkpoint: {path.name}")
        records[run["id"]] = record
    return records


def execute(root, args):
    manifest, digest = validated(root)
    records = checkpoints(root, manifest, digest)
    state = read(root / "watchdog.json")
    if state["manifest_sha256"] != digest:
        raise RuntimeError("watchdog and manifest disagree")
    completed_this_call = 0
    for run in manifest["runs"]:
        identity = run["id"]
        if identity in records:
            continue
        attempts = root / "attempts" / identity
        attempts.mkdir(parents=True, exist_ok=True)
        previous = sorted(path for path in attempts.iterdir() if path.is_dir())
        max_attempts = manifest["limits"]["attempts_per_run"]
        if previous:
            note(root, "Incomplete arm found", "Previous attempt has no verified checkpoint",
                 affected=[identity], action="rerun this entire arm as a clean process")
        for index in range(len(previous), max_attempts):
            if time() + run["timeout_s"] > state["deadline_unix"]:
                raise TimeoutError("overall deadline leaves no complete arm window")
            directory = attempts / f"{index + 1:02}-{uuid4().hex}"
            directory.mkdir()
            inject = args.inject_timeout and not previous and index == 0 and not records

            async def timed():
                async with asyncio.timeout(run["timeout_s"]):
                    return await run_arm(directory, run, manifest["limits"], inject_timeout=inject)

            arm_state = root / "active-arm.json"
            atomic(arm_state, dict(identity=identity, deadline_unix=time() + run["timeout_s"] + 6))
            try:
                summary, elapsed = asyncio.run(timed())
            except (TimeoutError, OSError, RuntimeError) as exc:
                reason = ("Injected: readiness succeeded then the owned arm exceeded the test deadline"
                          if inject and isinstance(exc, TimeoutError) else
                          f"{type(exc).__name__}: {exc}; inspect arm demo.log for process-side evidence")
                atomic(directory / "failure.json", dict(reason=reason, demo_shutdown="owned job closed"))
                note(root, "Arm attempt failed", reason, affected=[identity],
                     action="rerun this entire arm" if index + 1 < max_attempts else "stop: retry budget exhausted")
                if index + 1 >= max_attempts:
                    raise
                continue
            finally:
                atomic(arm_state, dict(identity=None))
            if fingerprint() != manifest["code"] or sha((root / "manifest.json").read_bytes()) != digest:
                raise RuntimeError("code or manifest changed during the measured arm")
            artifact = directory / "raw.json"
            record = dict(run, summary=summary, wall_seconds=elapsed, attempt=index + 1, manifest_sha256=digest,
                          artifact=str(artifact.relative_to(root)), artifact_sha256=sha(artifact.read_bytes()))
            atomic(root / "checkpoints" / (identity + ".json"), record)
            records[identity] = record
            print(f"{identity}: {summary['successful']}/{summary['scheduled']} in {elapsed:.2f}s", flush=True)
            completed_this_call += 1
            if args.interrupt_after == completed_this_call:
                note(root, "Simulated interruption", "Pilot stopped after an atomic checkpoint",
                     affected=[identity], action="resume and verify existing checkpoint before skipping")
                return INTERRUPTED
            break
        else:
            raise RuntimeError(f"no complete checkpoint for {identity}, retry budget exhausted")
    records = checkpoints(root, manifest, digest)
    ordered = [records[run["id"]] for run in manifest["runs"]]
    total = Counter()
    for record in ordered:
        total.update({key: record["summary"][key] for key in ("scheduled", "sent", "terminal", "successful",
                                                              "warmup_scheduled", "warmup_successful")})
    if total["scheduled"] != manifest["planned_scheduled"]:
        raise RuntimeError("study scheduled population does not reconcile")
    atomic(root / "reconciliation.json", dict(kind=manifest["kind"], reconciled=True, counts=dict(total),
                                              runs=ordered, code_sha256=manifest["code"]["sha256"],
                                              manifest_sha256=digest, environment=manifest["environment"],
                                              analysis=analyze(ordered, manifest["seed"])
                                              if manifest["kind"] != "calibration" else None))
    return 0


def watchdog(root, args):
    with exclusive():
        manifest, digest = validated(root)
        if (manifest["kind"] == "formal") != args.formal:
            raise ValueError("a formal manifest requires the explicit --formal flag")
        if (args.inject_timeout or args.interrupt_after is not None) and manifest["kind"] != "pilot":
            raise ValueError("fault injection is restricted to the pilot")
        limits = manifest["limits"]
        host = preflight(root, limits)
        prior_cpu = host_cpu_counters()
        sleep(0.5)
        now_cpu = host_cpu_counters()
        if busy_fraction(prior_cpu, now_cpu) > limits["host_cpu_max_fraction"]:
            raise RuntimeError("host CPU is too busy for preflight")
        state_path = root / "watchdog.json"
        if args.resume is not state_path.exists():
            raise ValueError("use run for a new study and resume for an existing watchdog state")
        if args.resume:
            state = read(state_path)
            if state["manifest_sha256"] != digest or time() >= state["deadline_unix"]:
                raise RuntimeError("resume manifest mismatch or original deadline expired")
            verified = checkpoints(root, manifest, digest)
            note(root, "Resume", f"{len(verified)} existing checkpoints verified",
                 action="skip verified checkpoints and continue in frozen order")
        else:
            state = dict(manifest_sha256=digest, deadline_unix=time() + manifest["deadline_seconds"], preflight=host)
            atomic(state_path, state)
        (root / "checkpoints").mkdir(exist_ok=True)
        atomic(root / "active-arm.json", dict(identity=None))
        overall_monotonic = perf_counter() + max(0, state["deadline_unix"] - time())
        log = root / f"watchdog-{uuid4().hex}.log"
        failure = None
        process = None
        with OwnedJob(process_limit=limits["job_processes"], commit_mib=limits["job_commit_mib"]) as job:
            try:
                arguments = [MODULE, "_execute", str(root)]
                if args.inject_timeout:
                    arguments.append("--inject-timeout")
                if args.interrupt_after:
                    arguments += ["--interrupt-after", str(args.interrupt_after)]
                process = job.start(arguments, log)
                active_busy = 0
                while process.poll() is None:
                    if time() >= state["deadline_unix"] or perf_counter() >= overall_monotonic:
                        raise TimeoutError("independent watchdog overall deadline expired")
                    active = read(root / "active-arm.json")
                    if active["identity"] and time() >= active["deadline_unix"]:
                        raise TimeoutError(f"independent watchdog per-run deadline expired: {active['identity']}")
                    stop_request = root / "stop.request"
                    if stop_request.exists():
                        stop_request.replace(root / f"stop-{uuid4().hex}.accepted")
                        raise InterruptedError("operator requested a stop")
                    preflight(root, limits)
                    if sha((root / "manifest.json").read_bytes()) != digest:
                        raise RuntimeError("independent watchdog detected a manifest change")
                    prior_cpu, now_cpu = now_cpu, host_cpu_counters()
                    active_busy = (active_busy + 1 if busy_fraction(prior_cpu, now_cpu) >
                                   limits["host_cpu_max_fraction"] else 0)
                    if active_busy >= limits["host_cpu_grace_samples"]:
                        raise RuntimeError("independent watchdog host CPU guard tripped")
                    sleep(limits["watchdog_poll_s"])
            except (Exception, KeyboardInterrupt) as exc:
                failure = f"{type(exc).__name__}: {exc}"
            finally:
                unexpected_live = process is not None and job.cpu_and_active()[1]
                job.close()
                if process is not None:
                    process.wait(timeout=5)
        if failure or unexpected_live:
            note(root, "Watchdog stop", failure or "live descendants after runner exit",
                 action="owned process tree closed; verify checkpoints before resume")
            raise RuntimeError(failure or "owned process tree had live descendants after runner exit")
        if process.returncode not in (0, INTERRUPTED):
            note(root, "Runner stopped", f"Exit {process.returncode} in {log.name}", action="inspect failed arm attempts")
        print(log, flush=True)
        return process.returncode


def busy_fraction(previous, current):
    elapsed = current[1] - previous[1]
    return 1 - (current[0] - previous[0]) / elapsed if elapsed > 0 else 0.0


async def slow_consumer_check():
    """Hold one real HTTP response at the ASGI write boundary while serving normal traffic."""
    app = demo_app(enabled=True, limits={"queue": 16, "subscribers": 2, "write_timeout": 1.5})
    telemetry = app.state.telemetry
    blocked = asyncio.Event()

    async def slow_transport(scope, receive, send):
        if scope["type"] == "http" and scope["path"] == STREAM and (b"x-c7-test-slow", b"1") in scope["headers"]:
            async def held(message):
                if message["type"] == "http.response.body":
                    blocked.set()
                    await asyncio.Event().wait()
                await send(message)

            await app(scope, receive, held)
        else:
            await app(scope, receive, send)

    async with loopback(slow_transport) as url:
        gateway = app.state.gateway
        await wait_for(lambda: gateway.core.counts == (2, 0, 0), 8)
        async with worker_client(url) as client:
            slow = asyncio.create_task(client.get(STREAM, headers={"x-c7-test-slow": "1"}, timeout=3))
            ready, latency = asyncio.Event(), []
            fast = asyncio.create_task(monitor_stream(url, latency, ready, [perf_counter(), float("inf")]))
            try:
                async with asyncio.timeout(8):
                    await asyncio.gather(blocked.wait(), ready.wait())
                    origin = perf_counter() + 0.08
                    rows = await open_loop(url, [index / 20 for index in range(20)], LAUNCH_SLACK, SETTINGS,
                                           start=origin)
                    during = any(item.closed for item in telemetry.subscribers)
                    await asyncio.gather(slow, return_exceptions=True)
                    await wait_for(lambda: len(telemetry.subscribers) == 1, 4)
                    if fast.done():
                        await fast
                    status = reconcile(rows, origin, 1)
                    if (not during or telemetry.metrics.dropped["subscriber_overflow"] != 1
                            or status["successful"] != len(rows) or not latency):
                        raise RuntimeError("slow consumer isolation check failed")
                    return dict(source="synthetic-fixture", transport="loopback HTTP, targeted ASGI send stall",
                                successful=status["successful"], scheduled=status["scheduled"],
                                fast_deliveries=len(latency), overflow=1, retained_bytes=telemetry.retained_bytes,
                                byte_limit=telemetry.byte_limit, code_sha256=fingerprint()["sha256"])
            finally:
                for task in (fast, slow):
                    task.cancel()
                await asyncio.gather(fast, slow, return_exceptions=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freezer = commands.add_parser("freeze")
    freezer.add_argument("root", type=Path)
    freezer.add_argument("--kind", choices=("calibration", "pilot", "formal"), required=True)
    freezer.add_argument("--rates", type=float, nargs="+")
    freezer.add_argument("--calibration", type=Path)
    freezer.add_argument("--pilot", type=Path)
    freezer.add_argument("--seed", type=int, default=71213)
    slow = commands.add_parser("slow-check")
    slow.add_argument("root", type=Path)
    for name in ("run", "resume", "_watchdog", "_execute"):
        command = commands.add_parser(name)
        command.add_argument("root", type=Path)
        command.add_argument("--formal", action="store_true")
        command.add_argument("--inject-timeout", action="store_true")
        command.add_argument("--interrupt-after", type=int)
        command.add_argument("--resuming", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = private_output(args.root)
    if args.command == "freeze":
        manifest = freeze(root, args)
        print(json.dumps({key: manifest[key] for key in ("kind", "planned_scheduled", "estimated_minutes")}))
        return 0
    if args.command == "slow-check":
        with exclusive():
            preflight(root, LIMITS)
            result = asyncio.run(slow_consumer_check())
            atomic(root / "slow-consumer.json", result)
            print(json.dumps(result))
        return 0
    if args.command == "_watchdog":
        args.resume = args.resuming
        return watchdog(root, args)
    if args.command == "_execute":
        return execute(root, args)
    command = ["-m", MODULE, "_watchdog", str(root)]
    if args.command == "resume":
        command.append("--resuming")
    if args.formal:
        command.append("--formal")
    if args.inject_timeout:
        command.append("--inject-timeout")
    if args.interrupt_after:
        command += ["--interrupt-after", str(args.interrupt_after)]
    child = native_python(command, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    try:
        return child.wait()
    except KeyboardInterrupt:
        (root / "stop.request").touch()
        try:
            child.wait(timeout=8)
        except subprocess.TimeoutExpired:
            child.terminate()
            child.wait(timeout=5)
        return INTERRUPTED


if __name__ == "__main__":
    sys.exit(main())
