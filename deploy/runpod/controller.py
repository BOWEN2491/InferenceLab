import argparse
import io
import base64
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time
import uuid

import httpx

BASE = "https://api.runpod.io/v2"
GPU = "NVIDIA A40"
TEMPLATE = "runpod-torch-v280"
IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


class NoGo(Exception):
    pass


def utc():
    return datetime.now(timezone.utc)


def stamp(value):
    return value.isoformat(timespec="seconds").replace("+00:00", "Z")


def record(path, value):
    tmp = path.with_suffix("." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def stage(name, **details):
    record(ROOT / "stage.json", {"stage": name, "utc": stamp(utc()), **details})


def call(client, method, path, **kwargs):
    return client.request(method, BASE + path, **kwargs)


def get(client, path, **kwargs):
    r = call(client, "GET", path, **kwargs)
    if r.status_code != 200:
        raise NoGo(f"GET {path.rsplit('/', 1)[-1]} returned HTTP {r.status_code}")
    return r.json()


def inventory(client, path, key):
    items = []
    cursor = None
    for _ in range(10):
        data = get(client, path, params={"cursor": cursor} if cursor else {})
        items.extend(data[key])
        page = data["pagination"]
        if page["hasNextPage"] is False:
            return items
        previous, cursor = cursor, page["nextCursor"]
        if not cursor or previous == cursor:
            break
    raise NoGo("Incomplete provider inventory")


def storage_count(client):
    return sum(len(inventory(client, path, key)) for path, key in (
        ("/network-volumes", "networkVolumes"), ("/global-volumes", "globalVolumes"),
        ("/external-volumes", "externalVolumes")))


def rate(client):
    return Decimal(str(get(client, "/account/limits")["spendRate"]["current"]))


def pod_path(pod_id):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{1,100}", pod_id):
        raise NoGo("Invalid RunPod ID")
    return "/pods/" + pod_id


def owned(client, pod):
    response = call(client, "GET", pod_path(pod["id"]))
    if response.status_code == 404:
        return None
    if response.status_code != 200:
        raise NoGo(f"Exact Pod lookup returned HTTP {response.status_code}")
    row = response.json()
    if row["id"] != pod["id"] or row["name"] != pod["name"]:
        raise NoGo("Exact Pod identity differs")
    return row


def reconcile(client, pod):
    rows = inventory(client, "/pods", "pods")
    residue = storage_count(client)
    spend = rate(client)
    current = owned(client, pod)
    clear = not any(r["id"] == pod["id"] and r["status"] != "TERMINATED" for r in rows)
    terminal = (current is not None and current["status"] == "TERMINATED") or (current is None and STOP_ACK.is_file())
    plan = {"pod_id": pod["id"], "termination_verified": clear and terminal,
            "persistent_storage_count": residue, "spend_rate_usd_h": str(spend), "billing_status": "PENDING"}
    try:
        start = json.loads((ROOT / "create-attempt.json").read_bytes())["start_utc"]
        billing = get(client, "/billing/pods", params={"podId": pod["id"], "bucketSize": "hour",
                                                       "startTime": start, "endTime": stamp(utc())})
        charges = billing["records"]
        if charges:
            if any(x.get("podId") != pod["id"] for x in charges):
                raise NoGo("Unmatched billing records")
            total = sum(Decimal(str(x["totalAmount"])) for x in charges)
            if total != Decimal(str(billing["metadata"]["totals"]["totalAmount"])):
                raise NoGo("Provider billing record totals do not reconcile")
            plan.update(billing_status="POSTED", provider_usage_usd=str(total))
    except (NoGo, KeyError, TypeError, httpx.HTTPError):
        pass
    record(ROOT / "reconciliation.json", plan)
    return plan


def terminate(client, pod):
    row = owned(client, pod)
    if row is not None and row["status"] != "TERMINATED":
        r = call(client, "DELETE", pod_path(pod["id"]))
        if r.status_code != 204:
            if r.status_code == 404 and STOP_ACK.exists():
                return
            raise NoGo(f"Exact Pod DELETE returned HTTP {r.status_code}")
        record(STOP_ACK, {"pod_id": pod["id"], "delete_http": 204, "utc": stamp(utc())})
    elif row is not None and not STOP_ACK.exists():
        record(STOP_ACK, {"pod_id": pod["id"], "provider_status": "TERMINATED", "utc": stamp(utc())})


def pod_exec(client, pod, argv, budget=15):
    return call(client, "POST", pod_path(pod["id"])+"/exec", json={"command": argv, "timeoutSeconds": budget},
                timeout=budget + 8)


def stdout(response):
    if response.status_code != 200:
        raise NoGo(f"Pod Exec returned HTTP {response.status_code}")
    result = response.json()
    if result["exitCode"] != 0 or result["timedOut"] or result["truncated"]:
        raise NoGo("Pod Exec did not complete successfully")
    return result["stdout"]


def configure(directory, digest):
    # One process owns one session. Importing the module never reads a plan or credential.
    global ROOT, EVIDENCE, CREATE_ACK, STOP_ACK, ATTEMPT, PREARM, RESULT, APPROVAL, ADMISSION
    global PLAN_PATH, PLAN_SHA, PLAN, RUN_ID, WORKDIR
    ROOT = Path(directory).resolve()
    if ROOT.is_relative_to(REPO):
        raise NoGo("Use a private directory outside the repository")
    EVIDENCE = ROOT / "artifacts"
    CREATE_ACK = ROOT / "pod.json"
    STOP_ACK = ROOT / "termination.json"
    ATTEMPT = ROOT / "create-attempt.json"
    PREARM = ROOT / "watcher-ready.json"
    RESULT = ROOT / "evidence-verified.json"
    APPROVAL = ROOT / "owner-approved.json"
    ADMISSION = ROOT / "admission.jsonl"
    PLAN_PATH = ROOT / "launch-plan.json"
    PLAN_SHA = digest
    PLAN = read(PLAN_PATH)
    RUN_ID = PLAN["run_id"]
    WORKDIR = "/workspace/" + RUN_ID


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


MISSING = object()
TRANSITIONAL = {"PROVISIONING", "STARTING"}
STATES = TRANSITIONAL | {"RUNNING", "EXITED", "ERROR", "TERMINATED"}


def typed_number(value):
    if type(value) not in (int, float):
        return None
    n = Decimal(str(value))
    return n if n.is_finite() and n >= 0 else None


def as_time(value):
    if type(value) is not str:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.utcoffset() is not None else None


def summarize_observed(value, known=()):
    if value is MISSING or value is None:
        return None
    if type(value) is str:
        return value if value in known else "<unexpected string>"
    if type(value) is dict:
        return {"member_count":len(value)}
    if type(value) is list:
        return {"item_count":len(value)}
    if type(value) in (int, float, bool):
        if type(value) is float and typed_number(value) is None:
            return "<invalid number>"
        return value
    return "<unsupported type>"


class Admission:
    def __init__(self, source):
        self.source = source
        self.rows = []

    def check(self, field, expected, value, ok, *, observed=MISSING, known=(), note=None):
        kind = "missing" if value is MISSING else "null" if value is None else type(value).__name__
        row = dict(source=self.source, field=field, expected=expected,
                 observed=summarize_observed(value, known) if observed is MISSING else observed,
                 observed_type=kind, presence=kind if kind in ("missing", "null") else "present", passed=bool(ok))
        if note:
            row["note"] = note
        self.rows.append(row)

    def body(self, response, status):
        self.check("http", status, response.status_code, response.status_code == status)
        if response.status_code == status:
            try:
                row = response.json()
            except ValueError:
                row = None
            self.check("body", "JSON object", row, type(row) is dict)
            if type(row) is dict:
                return row
        self.save()
        self.require()

    def save(self):
        with ADMISSION.open("a", encoding="utf-8") as output:
            output.write(json.dumps({"utc":stamp(utc()), "predicates":self.rows}, allow_nan=False)+"\n")

    def require(self):
        failed = [x["field"] for x in self.rows if not x["passed"]]
        if failed:
            raise NoGo(f"{self.source} admission failed: "+", ".join(failed))


def create_identity(response):
    checks = Admission("POST /v2/pods")
    row = checks.body(response, 201)
    pod_id = row.get("id", MISSING)
    checks.check("id", "valid exact Pod ID", pod_id,
                 type(pod_id) is str and re.fullmatch(r"[a-z0-9][a-z0-9_-]{1,100}", pod_id) is not None)
    name = row.get("name", MISSING)
    checks.check("name", RUN_ID, name, name == RUN_ID, known=(RUN_ID,))
    checks.save()
    checks.require()
    return row


def args_override(value):
    if type(value) is not str:
        return None
    if value == "":
        return False
    try:
        command = json.loads(value)
    except ValueError:
        return True
    return not (type(command) is dict and all(k in ("entrypoint", "cmd") and type(v) is list and not v
                                               for k, v in command.items()))


def readback_admission(response, pod, max_rate, disk_ceiling):
    checks = Admission("GET /v2/pods/{id}")
    row = checks.body(response, 200)

    def equal(field, value, expected):
        checks.check(field, expected, value, type(value) is type(expected) and value == expected,
                     known=(expected,) if type(expected) is str else ())
    def member(data, key):
        return data.get(key, MISSING) if type(data) is dict else MISSING
    equal("id", member(row, "id"), pod["id"])
    equal("name", member(row, "name"), pod["name"])
    status = member(row, "status")
    state_ok = type(status) is str and status in TRANSITIONAL | {"RUNNING"}
    checks.check("status", ["PROVISIONING", "STARTING", "RUNNING"], status, state_ok, known=STATES)
    if not state_ok or any(not p["passed"] for p in checks.rows):
        checks.save()
        checks.require()
    equal("cloud", member(row, "cloud"), "SECURE")
    template = member(row, "template")
    checks.check("template", {"approved_template_id":TEMPLATE, "one_time_template_link":None}, template,
                 template is None or (type(template) is str and template == TEMPLATE), known=(TEMPLATE,),
                 note="CreatePodRequest resolves templateId at creation; GET template can remain null")
    equal("image", member(row, "image"), IMAGE)
    gpu = member(row, "gpu")
    checks.check("gpu", "GPU object", gpu, type(gpu) is dict)
    equal("gpu.id", member(gpu, "id"), GPU)
    count = member(gpu, "count")
    expected_count = gpu_count()
    checks.check("gpu.count", expected_count, count,
                 (count is MISSING and expected_count == 1) or (type(count) is int and count == expected_count),
                 note="Documented default is 1 when omitted; nvidia-smi must independently observe one A40"
                      if count is MISSING and expected_count == 1 else None)
    equal("disk", member(row, "disk"), 80)
    mounts = member(row, "mounts")
    checks.check("mounts", "no attachments", mounts, type(mounts) is dict,
                 observed={"member_count":len(mounts)} if type(mounts) is dict else None)
    if type(mounts) is dict:
        checks.check("mounts.keys", "only documented mount fields", mounts,
                     set(mounts) <= {"persistent", "network", "global", "external"})
        checks.check("mounts.persistent", "absent", member(mounts, "persistent"), "persistent" not in mounts)
        for key in ("network", "global", "external"):
            value = member(mounts, key)
            checks.check("mounts."+key, "absent or empty array", value,
                         value is MISSING or (type(value) is list and not value))
    ports = member(row, "ports")
    checks.check("ports", [], ports, type(ports) is list and not ports,
                 observed=ports if type(ports) is list and not ports else summarize_observed(ports))
    args = member(row, "args")
    override = args_override(args)
    checks.check("args", {"override_present":False}, args, override is False, observed={"override_present":override})
    for key in ("entrypoint", "cmd"):
        value = member(row, key)
        no_override = value is MISSING or (type(value) is list and not value)
        checks.check(key, {"override_present":False}, value, no_override,
                     observed={"override_present":False if no_override else bool(value) if type(value) is list else None})
    restarts = member(row, "restarts")
    checks.check("restarts", "restart settings object", restarts, type(restarts) is dict)
    equal("restarts.policy", member(restarts, "policy"), "NEVER")
    equal("restarts.terminateOnExit", member(restarts, "terminateOnExit"), True)
    cost = member(row, "cost")
    price = typed_number(cost)
    checks.check("cost", {"max_compute_usd_h":str(max_rate-disk_ceiling)}, cost,
                 price is not None and price+disk_ceiling <= max_rate)
    stop = member(row, "stopAt")
    actual_stop = as_time(stop)
    checks.check("stopAt", pod["stop_at_utc"], stop,
                 actual_stop is not None and actual_stop == as_time(pod["stop_at_utc"]) and actual_stop > utc(),
                 observed=stamp(actual_stop) if actual_stop is not None else summarize_observed(stop))
    checks.save()
    # A provisioning response can be incomplete while the resource is settling.
    # Material mismatches and all invalid RUNNING readbacks stop immediately.
    failures = [x for x in checks.rows if not x["passed"]]
    if status in TRANSITIONAL and all(x["presence"] in ("missing", "null") for x in failures):
        return None
    checks.require()
    return price if status == "RUNNING" else None


def wait_admission(client, pod, deadline, max_rate, disk_ceiling):
    def remaining():
        return (deadline-utc()).total_seconds()
    while (left := remaining()) > 0:
        response = call(client, "GET", pod_path(pod["id"]), timeout=min(8, left))
        price = readback_admission(response, pod, max_rate, disk_ceiling)
        if price is not None and (left := remaining()) > 1:
            response = call(client, "POST", pod_path(pod["id"])+"/exec", json={
                "command":["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                "timeoutSeconds":min(6, max(1, int(left)))}, timeout=min(8, left))
            checks = Admission("Pod Exec GPU probe")
            status = response.status_code
            if status == 200:
                result = checks.body(response, 200)
                for key, expected in (("exitCode", 0), ("timedOut", False), ("truncated", False)):
                    value = result.get(key, MISSING)
                    checks.check(key, expected, value, type(value) is type(expected) and value == expected)
                output = result.get("stdout", MISSING)
                gpu_names = output.splitlines() if type(output) is str else None
                checks.check("visible_gpus", [GPU] * gpu_count(), output, gpu_names == [GPU] * gpu_count(),
                             observed=[name if name == GPU else "<unexpected GPU>" for name in gpu_names]
                                      if gpu_names is not None else None)
                checks.save()
                checks.require()
                if remaining() > 0:
                    return price
                break
            checks.check("http", 200, status, False)
            checks.save()
            if status not in (409, 503, 504):
                checks.require()
        if remaining() > 0:
            time.sleep(min(4, remaining()))
    checks = Admission("startup deadline")
    checks.check("deadline", stamp(deadline), stamp(utc()), False, observed=stamp(utc()))
    checks.save()
    checks.require()


def unique_match(client, attempt):
    candidates = [p for p in inventory(client, "/pods", "pods") if p["name"] == RUN_ID]
    if len(candidates) > 1:
        raise NoGo("Ambiguous Pod matches; owner emergency action required")
    if not candidates:
        return None
    row = candidates[0]
    pod_path(row["id"])
    # The run name is unique and inventory was empty before the sole create.
    # For lost responses also require an exact GET and a creation time within this attempt.
    exact = owned(client, {"id":row["id"], "name":RUN_ID})
    if exact is None:
        return None
    created = as_time(exact.get("createdAt"))
    if created is None or not (as_time(attempt["start_utc"])-timedelta(seconds=3) <= created <= utc()+timedelta(seconds=3)):
        raise NoGo("Matching Pod name has no creation-time evidence for this attempt")
    return exact


def bind(row, attempt):
    pod = {"id": row["id"], "name": RUN_ID, "account_id": attempt["account_id"],
           "work_cutoff_utc": attempt["work_cutoff_utc"], "terminate_utc": attempt["terminate_utc"],
           "stop_at_utc": attempt["payload"]["stopAt"]}
    pod_path(pod["id"])
    record(CREATE_ACK, pod)
    return pod


def wait_watcher(path, seconds, field, expected):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if path.exists() and read(path).get(field) == expected:
            return
        if (ROOT / "watcher-error.json").exists():
            raise NoGo("Independent cleanup watcher failed")
        time.sleep(.2)
    raise NoGo("Independent cleanup watcher did not acknowledge ownership")


def gpu_count():
    return 2 if PLAN["phases"] in ("c5", "c6") else 1


def budget():
    return Decimal("1.50") if gpu_count() == 2 else Decimal("1")


def validate_plan():
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{5,63}", RUN_ID) or not re.fullmatch(r"[a-f0-9]{40}", PLAN["checkpoint"]):
        raise NoGo("Invalid run name or checkpoint")
    fixed = dict(name=RUN_ID, cloud="SECURE", templateId=TEMPLATE, image=IMAGE, disk=80, mounts={}, ports=[],
                 gpu=dict(id=GPU, count=gpu_count(), minCudaVersion="12.9"), startJupyter=False, startSsh=False,
                 restarts=dict(policy="NEVER", terminateOnExit=True))
    if json.dumps(PLAN["payload_fixed"], sort_keys=True) != json.dumps(fixed, sort_keys=True):
        raise NoGo("Unapproved create payload")
    if not (0 < PLAN["controls"]["max_combined_usd_h"] <= (1.50 if gpu_count() == 2 else .75)
            and 0 < PLAN["transfer"]["evidence_archive_max_bytes"] <= 8388608):
        raise NoGo("Invalid safety limits")
    if gpu_count() == 2 and (PLAN["controls"].get("hard_budget_usd") != 1.50 or
                            PLAN["controls"].get("max_lifecycle_minutes") != 60):
        raise NoGo("The two-GPU profile requires the sealed $1.50 budget and 60-minute lifecycle")
    expiry = as_time(PLAN["approval_expires_utc"])
    if not expiry or expiry.utcoffset() != timedelta(0) or utc() >= expiry:
        raise NoGo("Approval window expired or invalid")
    profiles = {("vllm", "formal"), ("vllm", "control"), ("vllm", "c4"), ("vllm", "c5"), ("vllm", "c6"),
                ("vllm,sglang", "control,pilot"),
                ("vllm,sglang", "control,pilot,formal"), ("vllm,sglang", "cache"), ("vllm,sglang", "scale")}
    if (PLAN["engines"], PLAN["phases"]) not in profiles:
        raise NoGo("Unsupported workflow or missing control and pilot gates")


def acceptance_hash(pod_hash):
    path = ROOT / "offline-acceptance.json"
    try:
        raw = path.read_bytes()
        evidence = json.loads(raw)
        cases = evidence["cases"]
        results = {row["case"]: [row["exit"], row["engines_started"], row["archive_hash_verified"]]
                   for row in cases}
        expected = {
            "complete": [0, 4, True], "already_exited": [0, 4, True], "escalate": [0, 4, True],
            "shutdown_failure": [1, 1, True], "memory_refused": [1, 1, True], "nonzero": [23, 3, True],
            "archive_failure": [1, 4, False], "archive_failure_nonzero": [23, 3, False],
        }
        if PLAN["phases"] == "c4":
            expected.update(c4_sweep=[0, 8, True], c4_skip_sweep=[0, 7, True], c4_refused_vram=[1, 0, True])
        if PLAN["phases"] == "c5":
            expected.update(c5_complete=[0, 0, True], c5_failure=[23, 0, True])
        if PLAN["phases"] == "c6":
            expected.update(c6_complete=[0, 0, True], c6_failure=[23, 0, True])
        if (evidence["pilot_sha256"] == pod_hash and evidence["bash_syntax"] == "PASS"
                and len(cases) == len(expected)
                and json.dumps(results, sort_keys=True) == json.dumps(expected, sort_keys=True)):
            return hashlib.sha256(raw).hexdigest()
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        pass
    raise NoGo("Missing, stale or failed offline acceptance")


def seal():
    validate_plan()
    if any(p.exists() for p in (ATTEMPT, CREATE_ACK, APPROVAL, PREARM, STOP_ACK, RESULT)):
        raise NoGo("Use a fresh run directory")
    pod = (HERE / "pod.sh").read_bytes().replace(b"\r\n", b"\n")
    pod_hash = hashlib.sha256(pod).hexdigest()
    PLAN["offline_acceptance_sha256"] = acceptance_hash(pod_hash)
    configs = PLAN["source"]["configs"]
    required = set()
    if "control" in PLAN["phases"]:
        required.add("experiments/plans/E04_vllm_same_pod.toml")
    for phase in PLAN["phases"].split(","):
        if phase in ("cache", "scale"):
            required.update(("experiments/plans/E05_cloud_formal.toml", "experiments/plans/E05_sglang_formal.toml"))
            if phase == "scale":
                required.update(("experiments/plans/E05_cloud_4b_formal.toml", "experiments/plans/E05_sglang_4b_formal.toml"))
        elif phase not in ("control", "c4", "c5", "c6"):
            engine = "cloud" if PLAN["engines"] == "vllm" else "sglang"
            required.update(f"experiments/plans/E0{i}_{engine}_{phase}.toml" for i in range(1, 5))
    if (not required.issubset(configs) or
            (PLAN["phases"] in ("cache", "scale", "c4", "c5", "c6") and set(configs) != required)
            or not all(re.fullmatch(r"experiments/plans/E0[1-5]_\w+\.toml", c) for c in configs)):
        raise NoGo("Invalid or incomplete plan config list")
    archive = subprocess.check_output(["git", "archive", "--format=tar", PLAN["checkpoint"],
                                       "src/inferencelab", *configs], cwd=REPO)
    source = PLAN["source"]
    with tarfile.open(fileobj=io.BytesIO(archive)) as original, tarfile.open(ROOT / "source.tar.gz", "x:gz",
            pax_headers={"comment": PLAN["checkpoint"]}) as target:
        if original.pax_headers.get("comment") != PLAN["checkpoint"]:
            raise NoGo("Archive checkpoint mismatch")
        for item in original:
            if item.isfile():
                target.addfile(item, original.extractfile(item))
        source["shipped_configs_sha256"] = {
            Path(c).name: hashlib.sha256(original.extractfile(c).read()).hexdigest() for c in configs}
        if "control" in PLAN["phases"]:
            history = ROOT / "historical-workloads.json"
            if not history.is_file() or history.is_symlink():
                raise NoGo("Missing reviewed workload input")
            source["historical_workloads_sha256"] = sha(history)
            target.add(history, "workloads/historical-workloads.json", recursive=False)
        if PLAN["phases"] in ("cache", "scale", "c6"):
            workloads = ROOT / "e05-workloads.json"
            if not workloads.is_file() or workloads.is_symlink():
                raise NoGo("Missing qualified E05 workload input")
            source["e05_workloads_sha256"] = sha(workloads)
            target.add(workloads, "workloads/e05-workloads.json", recursive=False)
    for key, name in (("source", "source.tar.gz"), ("workload", "pod.sh"), ("recipe", "sglang-cu129.txt")):
        path = ROOT / name
        if key != "source":
            with path.open("xb") as out:
                out.write(pod if key == "workload" else (HERE / name).read_bytes().replace(b"\r\n", b"\n"))
        PLAN.setdefault(key, {}).update(file=name, bytes=path.stat().st_size, sha256=sha(path))
    if PLAN["workload"]["sha256"] != pod_hash:
        raise NoGo("Pod changed during sealing")
    PLAN["controller_sha256"] = sha(Path(__file__))
    PLAN["launcher_sha256"] = sha(HERE / "launch.ps1")
    record(PLAN_PATH, PLAN)
    # A plan cannot contain its own digest. Bind its final bytes in the external receipt.
    digest = sha(PLAN_PATH)
    record(ROOT / "prepared-inputs.json", {
        "plan_sha256": digest, "run_id": RUN_ID, "launcher_sha256": PLAN["launcher_sha256"],
    })
    print(digest)


def verify(*, require_approval=True):
    if not PLAN_SHA or sha(PLAN_PATH) != PLAN_SHA or PLAN != read(PLAN_PATH):
        raise NoGo("Plan hash mismatch")
    validate_plan()
    if PLAN["controller_sha256"] != sha(Path(__file__)):
        raise NoGo("Controller hash mismatch")
    for key, name in (("source", "source.tar.gz"), ("workload", "pod.sh"), ("recipe", "sglang-cu129.txt")):
        if PLAN[key]["file"] != name or sha(ROOT / name) != PLAN[key]["sha256"]:
            raise NoGo("Sealed artifact mismatch")
    if PLAN.get("offline_acceptance_sha256") != acceptance_hash(PLAN["workload"]["sha256"]):
        raise NoGo("Offline acceptance hash mismatch")
    approval = {"run_id": RUN_ID, "plan_sha256": PLAN_SHA, "pods_write": True, "auto_recharge": False}
    if require_approval and (not APPROVAL.is_file() or
                            json.dumps(read(APPROVAL), sort_keys=True) != json.dumps(approval, sort_keys=True)):
        raise NoGo("Missing or invalid Owner approval")


def preflight(client, *, require_approval=True):
    verify(require_approval=require_approval)
    account = get(client, "/account")["id"]
    balance = get(client, "/billing/balance")
    gpu = get(client, "/catalog/gpus/NVIDIA%20A40", params={"include":"AVAILABILITY", "product":"POD",
                                                           "cloud":"SECURE", "count":gpu_count(), "minCudaVersion":"12.9"})
    template = get(client, "/catalog/templates/" + TEMPLATE)
    unit_quote = typed_number(gpu["price"]["secure"])
    if unit_quote is None or unit_quote <= 0:
        raise NoGo("Live Secure Cloud unit price missing or invalid")
    quote = unit_quote * gpu_count()
    # Use the 28-day conversion as a ceiling for the published monthly container disk rate.
    centers = get(client, "/catalog/datacenters")["dataCenters"]
    disk_prices = [typed_number(center["podDiskPrice"]["containerDiskPerGbMonth"]) for center in centers]
    if not disk_prices or any(price is None for price in disk_prices):
        raise NoGo("Live container disk rate could not be verified")
    disk_ceiling = max(disk_prices) * PLAN["payload_fixed"]["disk"] / (28 * 24)
    max_rate = Decimal(str(PLAN["controls"]["max_combined_usd_h"]))
    if gpu_count() == 2:
        availability = gpu.get("availability")
        pods = len(inventory(client, "/pods", "pods"))
        queued = len(inventory(client, "/queued-pods", "queuedPods"))
        volumes = storage_count(client)
        spend = rate(client)
        prepaid = balance["billingMode"] == "PREPAID" and Decimal(str(balance["balanceAmount"])) >= budget()
        template_ok = (template["image"] == IMAGE and template.get("serverless") is False and
                       (template.get("args") is None or args_override(template["args"]) is False) and
                       not any(template.get(key) for key in ("entrypoint", "cmd")))
        inventory_ok = pods == queued == volumes == 0 and spend == 0
        checks = {"two_gpu_availability": gpu["id"] == GPU and availability in ("HIGH", "MEDIUM", "LOW"),
                  "rate_within_ceiling": quote + disk_ceiling <= max_rate, "prepaid_gate": prepaid,
                  "template_gate": template_ok, "empty_inventory": inventory_ok}
        result = {"status": "PASS" if all(checks.values()) else "NO_GO", "checked_at_utc": stamp(utc()),
                  "run_id": RUN_ID, "plan_sha256": PLAN_SHA, "gpu_count": gpu_count(),
                  "gpu_availability": availability, "gpu_unit_usd_h": str(unit_quote),
                  "gpu_usd_h": str(quote), "disk_ceiling_usd_h": str(disk_ceiling),
                  "combined_ceiling_usd_h": str(quote + disk_ceiling), "rate_cap_usd_h": str(max_rate),
                  "live_pods": pods, "queued_pods": queued, "persistent_volumes": volumes,
                  "spend_rate_usd_h": str(spend), "prepaid_required_usd": str(budget()), "checks": checks}
        if not require_approval:
            record(ROOT / "preflight.json", result)
            print(json.dumps(result, indent=2))
        if not all(checks.values()):
            raise NoGo("Two-GPU live preflight failed: " + ", ".join(key for key, passed in checks.items() if not passed))
        return account, quote, max_rate, disk_ceiling
    if (gpu["id"] != GPU or gpu["availability"] not in ("HIGH", "MEDIUM", "LOW") or quote + disk_ceiling > max_rate
        or balance["billingMode"] != "PREPAID" or Decimal(str(balance["balanceAmount"])) < budget()
        or template["image"] != IMAGE or template.get("serverless") is not False
        or (template.get("args") is not None and args_override(template["args"]) is not False)
        or any(template.get(k) for k in ("entrypoint", "cmd"))
        or inventory(client, "/pods", "pods") or inventory(client, "/queued-pods", "queuedPods")
        or storage_count(client) or rate(client) != 0):
        raise NoGo("Live GPU price, inventory, template or prepaid account no longer matches planned safety limits")
    return account, quote, max_rate, disk_ceiling


def quote_preflight(client):
    _, quote, max_rate, disk_ceiling = preflight(client, require_approval=False)
    if gpu_count() == 2:
        return
    result = {"checked_at_utc": stamp(utc()), "run_id": RUN_ID, "plan_sha256": PLAN_SHA,
              "status": "PASS", "gpu_count": gpu_count(), "gpu_usd_h": str(quote),
              "disk_ceiling_usd_h": str(disk_ceiling),
              "combined_ceiling_usd_h": str(quote + disk_ceiling), "rate_cap_usd_h": str(max_rate),
              "inventory": "no pods, queued pods or volumes", "spend_rate_usd_h": "0",
              "prepaid_usd_at_least": str(budget()), "auto_recharge": "Owner confirmation required"}
    record(ROOT / "preflight.json", result)
    print(json.dumps(result, indent=2))


def execout(client, pod, argv, budget=10):
    return stdout(pod_exec(client, pod, argv, budget=budget))


def execsh(client, pod, script, *argv, budget=10):
    return execout(client, pod, ["bash", "-o", "pipefail", "-c", script, "pod", *argv], budget)


def bootstrap(client, pod):
    execout(client, pod, ["mkdir", "-m", "700", "--", WORKDIR])
    for key in ("source", "workload", "recipe"):
        info = PLAN[key]
        data = (ROOT / info["file"]).read_bytes()
        chunks = [base64.b64encode(data[i:i+2304]).decode() for i in range(0, len(data), 2304)]
        target = WORKDIR+"/"+info["file"]
        for i in range(0, len(chunks), 16):
            execsh(client, pod, 'p="$1"; shift; printf "%s" "$@" | base64 --decode >> "$p"',
                   target, *chunks[i:i+16])
        observed = execout(client, pod, ["sha256sum", target]).split()[0]
        if observed != info["sha256"]:
            raise NoGo("Pod transfer digest mismatch")
    execsh(client, pod, 'set -eu; mkdir -- "$1/source"; tar -xzf "$1/source.tar.gz" -C "$1/source"; command -v tmux >/dev/null',
           WORKDIR)
    # tmux runs the prepared script in an independent session. No control-plane credential is in argv or env.
    execout(client, pod, ["tmux", "new-session", "-d", "-s", "inferencelab", "bash", WORKDIR+"/pod.sh",
                        WORKDIR, PLAN["checkpoint"], pod["work_cutoff_utc"], RUN_ID, PLAN["engines"], PLAN["phases"]])


def export_pilot(client, pod, archive, digest, partial=False):
    name = "partial-evidence.tar.gz" if partial else "evidence.tar.gz"
    size = int(execout(client, pod, ["stat", "-c", "%s", archive]).strip())
    if not (0 < size <= PLAN["transfer"]["evidence_archive_max_bytes"] and re.fullmatch(r"[a-f0-9]{64}", digest)):
        raise NoGo("Artifact size or SHA outside approved transfer bounds")
    EVIDENCE.mkdir(exist_ok=True)
    bundle = EVIDENCE/name
    with bundle.open("xb") as f:
        for i in range((size+399999) // 400000):
            if utc() >= datetime.fromisoformat(pod["terminate_utc"]) - timedelta(seconds=20):
                raise NoGo("Artifact retrieval exceeded cleanup reserve")
            data = execsh(client, pod, 'dd if="$1" bs=400000 count=1 skip="$2" status=none | base64 -w0',
                        archive, str(i), budget=8)
            f.write(base64.b64decode(data, validate=True))
    if bundle.stat().st_size != size or sha(bundle) != digest:
        raise NoGo("Returned archive size or SHA mismatch")
    target = EVIDENCE/("partial" if partial else "verified")
    target.mkdir()
    with tarfile.open(bundle) as fh:
        fh.extractall(target, filter="data")
    record(RESULT, {"sha256":digest, "bytes":size, "partial":partial, "path":str(target)})


def ready_bundle(client, pod):
    return execsh(client, pod, 'f="$1/bundle.ready"; if test -f "$f"; then cat "$f"; fi', WORKDIR).strip()


def monitor_pilot(client, pod):
    end = datetime.fromisoformat(pod["work_cutoff_utc"])
    for limit, interval in ((end, 15), (end + timedelta(seconds=50), 4)):
        if limit != end:
            execout(client, pod, ["touch", WORKDIR + "/STOP"])
        while utc() < limit:
            ready = ready_bundle(client, pod)
            if ready:
                stage("EXPORTING")
                return export_pilot(client, pod, WORKDIR + "/evidence.tar.gz", ready.split()[0])
            time.sleep(min(interval, max(.1, (limit - utc()).total_seconds())))
    stage("EXPORTING_PARTIAL")
    # Stage each file into a private snapshot so active logs cannot invalidate the archive.
    digest = execsh(client, pod, 'set -eu; cd "$1"; mkdir partial-snapshot; cp -a evidence partial-snapshot/; tar -czf partial.tar.gz -C partial-snapshot evidence; sha256sum partial.tar.gz', WORKDIR, budget=15).split()[0]
    export_pilot(client, pod, WORKDIR+"/partial.tar.gz", digest, partial=True)


def run(client):
    if ATTEMPT.exists() or CREATE_ACK.exists():
        raise NoGo("One authorized create slot is already spent")
    stage("PREFLIGHT")
    account, quote, max_rate, disk_ceiling = preflight(client)
    wait_watcher(PREARM, 10, "account_id", account)
    verify()
    begin = utc()
    if begin >= datetime.fromisoformat(PLAN["approval_expires_utc"]):
        raise NoGo("Approval window expired")
    payload = PLAN["payload_fixed"] | {"stopAt":stamp(begin+timedelta(minutes=58))}
    attempt = {"account_id":account, "start_utc":stamp(begin), "payload":payload,
             "work_cutoff_utc":stamp(begin+timedelta(minutes=47)),
             "terminate_utc":stamp(begin+timedelta(minutes=56))}
    # Exclusive persistent marker is set before the only create request.
    with ATTEMPT.open("x", encoding="utf-8") as fh:
        json.dump(attempt, fh)
    stage("CREATING")
    pod = None
    try:
        response = call(client, "POST", "/pods", json=payload, timeout=18)
        row = create_identity(response)
        pod = bind(row, attempt)
        wait_watcher(ROOT/"watcher-armed.json", 15, "pod_id", pod["id"])
        stage("POD_STARTING", created_utc=attempt["start_utc"], catalog_compute_usd_h=str(quote))
        cost = wait_admission(client, pod, begin+timedelta(minutes=7), max_rate, disk_ceiling)
        stage("ADMITTED", reported_compute_usd_h=str(cost))
        stage("TRANSFERRING")
        bootstrap(client, pod)
        stage("PILOT_RUNNING")
        monitor_pilot(client, pod)
    finally:
        if pod is None:
            deadline = time.monotonic()+35
            while time.monotonic() < deadline:
                row = unique_match(client, attempt)
                if row is not None:
                    pod = bind(row, attempt)
                    break
                time.sleep(3)
        if pod is not None:
            try:
                stage("TERMINATING")
                terminate(client, pod)
            finally:
                reconcile(client, pod)
    if RESULT.exists():
        stage("EVIDENCE_EXPORTED_AND_CLEANUP_ATTEMPTED")
    else:
        raise NoGo("No verified pilot export")


def watch(client):
    verify()
    account = get(client, "/account")["id"]
    record(PREARM, {"account_id":account, "utc":stamp(utc())})
    expiry = datetime.fromisoformat(PLAN["approval_expires_utc"])
    while not ATTEMPT.exists() and utc() < expiry:
        time.sleep(1)
    if not ATTEMPT.exists():
        return
    for _ in range(10):
        try:
            attempt = read(ATTEMPT)
            break
        except ValueError:
            time.sleep(.2)
    else:
        raise NoGo("Unreadable create attempt record")
    if account != attempt["account_id"]:
        raise NoGo("Watcher authenticated account differs")
    cutoff = datetime.fromisoformat(attempt["terminate_utc"])
    while utc() < cutoff and not CREATE_ACK.exists():
        time.sleep(1)
    if CREATE_ACK.exists():
        pod = read(CREATE_ACK)
    else:
        found = unique_match(client, attempt)
        if found is None:
            record(ROOT/"watcher-result.json", {"no_matching_pod":True, "utc":stamp(utc())})
            return
        pod = bind(found, attempt)
    if pod["name"] != RUN_ID or pod["account_id"] != account:
        raise NoGo("Watcher Pod acknowledgement did not match session")
    record(ROOT/"watcher-armed.json", {"pod_id":pod["id"], "terminate_utc":stamp(cutoff)})
    # Check for the main actor's 204 acknowledgement, otherwise independently enforce termination.
    while utc() < cutoff and not STOP_ACK.exists():
        time.sleep(min(3, max(.1, (cutoff-utc()).total_seconds())))
    if not STOP_ACK.exists():
        last = None
        until = cutoff+timedelta(minutes=3)
        while utc() < until:
            try:
                terminate(client, pod)
                last = None
                break
            except (NoGo, httpx.HTTPError) as exc:
                last = exc
                time.sleep(2)
        if last:
            reconcile(client, pod)
            raise last
    state = reconcile(client, pod)
    record(ROOT/"watcher-result.json", state)


def recheck(client):
    pod = read(CREATE_ACK)
    if get(client, "/account")["id"] != pod["account_id"]:
        raise NoGo("Reconciliation account differs")
    for i in range(5):
        state = reconcile(client, pod)
        if state["termination_verified"] and state["persistent_storage_count"] == 0 and state["spend_rate_usd_h"] == "0" and state["billing_status"] == "POSTED":
            break
        if i != 4:
            time.sleep(14)
    print(json.dumps({k:v for k, v in state.items() if k != "pod_id"}))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("seal", "preflight", "run", "watch", "recheck"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--plan-sha256")
    args = parser.parse_args(argv)
    try:
        configure(args.run_dir, args.plan_sha256)
        if args.mode == "seal":
            seal()
            return 0
        key = os.environ.get("RUNPOD_API_KEY", "")
        if not key or any(c.isspace() for c in key):
            raise NoGo("Missing secure RunPod credential")
        with httpx.Client(headers={"Authorization": "Bearer " + key}, timeout=10,
                          trust_env=False, follow_redirects=False) as client:
            {"preflight": quote_preflight, "run": run, "watch": watch, "recheck": recheck}[args.mode](client)
        return 0
    except Exception as exc:
        reason = str(exc) if isinstance(exc, NoGo) else type(exc).__name__
        print(reason, file=sys.stderr)
        if args.mode in ("watch", "run") and args.run_dir.resolve() == ROOT and not ROOT.is_relative_to(REPO):
            if args.mode == "watch":
                record(ROOT / "watcher-error.json", {"reason": reason})
            else:
                stage("NO_GO", reason=reason)
        return 1


if __name__ == "__main__":
    sys.exit(main())
