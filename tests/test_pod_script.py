import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest
from packaging.requirements import Requirement
from packaging.utils import parse_wheel_filename

script = Path(__file__).resolve().parents[1] / "deploy/runpod/pod.sh"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_distinct_lifecycle_functions():
    source = script.read_text(encoding="utf-8")
    for name in ("stop_engine", "finish"):
        assert len(re.findall(r"^" + name + r"\(\) \{\n.*?^\}$", source, re.M | re.S)) == 1
    assert "trap finish EXIT" in source


def test_cuda_tile_recipe_uses_only_the_verified_nvidia_wheel():
    recipe = script.with_name("sglang-cu129.txt").read_text(encoding="utf-8").splitlines()
    wheel, = (line.removeprefix("cuda-tile @ ") for line in recipe if line.startswith("cuda-tile"))
    source = urlsplit(wheel)
    assert (source.scheme, source.netloc, source.path) == (
        "https", "pypi.nvidia.com", "/cuda-tile/cuda_tile-1.6.0rc5-cp312-cp312-manylinux2014_x86_64.whl",
    )
    assert source.fragment == "sha256=b74c20348210d2182cd998a0ecb60c518989a79b28592d72eb8294b38ddb93d7"
    assert [line for line in recipe if "pypi.nvidia.com" in line] == [f"cuda-tile @ {wheel}"]


def test_sglang_recipe_locks_the_cuda12_graph():
    lines = script.with_name("sglang-cu129.txt").read_text(encoding="utf-8").splitlines()
    names = [line.removeprefix("# lock ").split("==", 1) for line in lines if line.startswith("# lock ")]
    locked = dict(names)
    assert len(locked) == len(names) == 200
    assert locked["nvidia-cudnn-frontend"] == "1.28.0"
    assert locked["torch"] == "2.13.0+cu129"
    assert locked["cuda-python"] == locked["cuda-bindings"] == "12.9.7"
    assert locked["nvidia-cutlass-dsl-libs-cu12"] == "4.6.2"
    assert not any("-cu13" in name for name in locked)


fixture_code = r"""#!/usr/bin/python3
import json, os, shutil, signal, subprocess, sys, time
from pathlib import Path
exe = Path(sys.argv[0]).name
args = sys.argv[1:]
cwd = Path.cwd()
mode = os.environ["CASE"]
states = cwd/"pids.txt"
def pids():
    return [int(i) for i in states.read_text().splitlines()] if states.exists() else []
def live(pid):
    stat = Path("/proc", str(pid), "stat")
    try: return stat.read_text().split(") ")[-1][0] != "Z"
    except FileNotFoundError: return False
def engine():
    children = cwd/"children.txt"
    child_pids = [int(i) for i in children.read_text().splitlines()] if children.exists() else []
    assert not any(live(p) for p in pids()+child_pids), "Previous engine group still live at switch"
    kid = subprocess.Popen(["/usr/bin/sleep", "120"])
    with children.open("a") as f:f.write(str(kid.pid)+"\n")
    if mode != "escalate":
        signal.signal(signal.SIGTERM, lambda *_:sys.exit(0))
    else:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    print("Starting to load model", flush=True)
    print("Model loading took 1 GiB and 0.1 seconds", flush=True)
    print("GPU KV cache size: 9,360 tokens", flush=True)
    with states.open("a") as f:f.write(str(os.getpid())+"\n")
    while True: time.sleep(1)
if exe == "ninja":
    assert args == ["--version"]
    print("1.12.0" if mode == "wrong_ninja_version" else "1.13.2.git.kitware.jobserver-pipe-1")
elif exe == "vllm":
    if args[0] == "serve" and "--help=all" not in args:
        if mode.startswith("c4_"):
            assert args[1] == "Qwen/Qwen3-4B"
            for flag in ("--revision", "--tokenizer-revision"):
                assert args[args.index(flag)+1] == "1cfa9a7208912126459214e8b04321603b3df60c"
            assert args[args.index("--kv-cache-memory-bytes")+1] == "1380188160"
            assert args[args.index("--block-size")+1] == "16"
            assert "--enforce-eager" in args and "--no-enable-prefix-caching" in args
            assert "--kv-transfer-config" not in args and os.environ["VLLM_SERVER_DEV_MODE"] == "0"
            with Path("evidence/c4-seqs.txt").open("a") as f:
                print(args[args.index("--max-num-seqs")+1], file=f)
        engine()
    if "--help=all" in args:
        print("--host --port --revision --tokenizer-revision --dtype --max-model-len --max-num-seqs --enforce-eager --no-enable-prefix-caching --kv-cache-memory-bytes")
elif exe == "curl":
    if "--output" in args:
        assert args[-1] == "http://127.0.0.1:8000/v1/chat/completions"
        assert sum(live(pid) for pid in pids()) == 1
        body = json.loads(args[args.index("--data")+1])
        assert body["ignore_eos"] and body["max_tokens"] == 8
        expected_model = "Qwen/Qwen3-4B" if "-4b.json" in args[args.index("--output")+1] else "Qwen/Qwen3-0.6B"
        assert body["model"] == expected_model
        if mode == "smoke_http_failure": sys.exit(22)
        Path(args[args.index("--output")+1]).write_text(json.dumps({
            "choices": [{"message": {"content": "" if mode == "smoke_bad_response" else "Hello"}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 8, "total_tokens": 17},
        }))
        sys.exit(0)
    names = list(Path("evidence").glob("*.server.log"))
    sys.exit(0 if len(pids()) == len(names) and pids() and live(pids()[-1]) else 22)
elif exe == "sleep":
    time.sleep(0.025)
elif exe == "df":
    refused = False
    if mode == "scale_disk_refused" and "--output=avail" in args:
        gates = cwd/"disk-gates"
        with gates.open("a") as f: f.write("gate\n")
        refused = len(gates.read_text().splitlines()) == 3
    print("Available\n" + ("30000000000" if refused else "75000000000"))
elif exe == "nvidia-smi":
    if any(a.startswith("--query-gpu=memory.free") for a in args):
        with (cwd/"gpu-gate.txt").open("a") as f:f.write("observed\n")
        reads = len((cwd/"gpu-gate.txt").read_text().splitlines())
        print("23000" if mode == "c4_refused_vram" else "38000" if mode == "memory_refused" else
              "23000" if mode == "scale_vram_refused" and reads == 4 else "45200")
    else: print("NVIDIA A40, 595.112.07, 46068 MiB, 45200 MiB")
elif exe == "ps":
    actual = subprocess.check_output(["/usr/bin/ps", *args], text=True)
    print(actual, end="")
    if mode == "shutdown_failure" and pids():
        print(pids()[0], pids()[0], "D")
elif exe == "tar":
    if mode.startswith("archive_failure"): sys.exit(19)
    os.execv("/usr/bin/tar", ["tar", *args])
elif exe in ("python", "python3"):
    if args[:2] == ["-m", "venv"]:
        dest = Path(args[2])/"bin"; dest.mkdir(parents=True)
        for name in ("python", "vllm"):
            (dest/name).symlink_to(Path(os.environ["MOCK_BIN"])/"fixture")
            # Preserve the invoked command name on the symlink.
    elif args[:2] == ["-m", "sglang.launch_server"]:
        venv_bin = Path(sys.argv[0]).parent
        assert Path(os.environ["PATH"].split(":")[0]) == venv_bin
        assert shutil.which("ninja") == str(venv_bin/"ninja")
        engine()
    elif args[:2] == ["-m", "pip"] and Path(sys.argv[0]).parent.parent.name == ".venv-sglang":
        if "install" in args:
            assert args[args.index("-c")+1] == "evidence/sglang-constraints.txt"
            assert args[args.index("--index-url")+1] == "https://pypi.org/simple"
            assert "--extra-index-url" not in args
            with Path("evidence/sglang-pip-inputs.jsonl").open("a") as output:
                print(json.dumps(args), file=output)
        if "--dry-run" in args:
            if mode == "resolver_failure":
                print("simulated dependency resolution failure")
                sys.exit(21)
            versions = dict(line.split("==", 1) for line in Path("evidence/sglang-constraints.txt").read_text().splitlines())
            if mode == "cuda13_dependency": versions["nvidia-cutlass-dsl-libs-cu13"] = "4.6.2"
            if mode == "unlocked_dependency": versions["cuda-tile"] = "1.6.0"
            Path("evidence/sglang-resolver.json").write_text(json.dumps({
                "install": [{"metadata": {"name": name, "version": version}} for name, version in versions.items()],
            }))
        elif "install" in args and "-r" in args:
            if mode == "install_failure":
                print("simulated binary install failure")
                sys.exit(22)
            if mode != "missing_ninja":
                Path(sys.argv[0]).with_name("ninja").symlink_to(Path(os.environ["MOCK_BIN"])/"fixture")
        elif "check" in args and mode == "pip_check_failure":
            print("simulated broken declared dependency")
            sys.exit(24)
    elif args[:3] == ["-B", "-m", "inferencelab.serving_c4"]:
        assert sum(live(pid) for pid in pids()) == 1
        assert os.environ["VLLM_SERVER_DEV_MODE"] == "0"
        assert Path(args[args.index("--stop-file")+1]).name == "STOP"
        with Path("evidence/c4-commands.jsonl").open("a") as f:
            print(json.dumps(args[3:]), file=f)
    elif args[:3] == ["-B", "-m", "inferencelab.serving_c5_run"]:
        assert os.environ["VLLM_SERVER_DEV_MODE"] == "0"
        phase = "c6" if mode.startswith("c6_") else "c5"
        expected = ["--vllm", str(cwd/".venv/bin/vllm"), "--deadline", "4070908800",
                    "--stop-file", str(cwd/"STOP"), "--out", str(cwd/"evidence"/phase)]
        if phase == "c6":
            manifest = cwd/"source/workloads/e05-workloads.json"
            assert manifest.is_file()
            expected += ["--cache-workloads", str(manifest)]
        assert args[3:] == expected
        Path(f"evidence/{phase}-fixture-command.txt").write_text(f"{phase.upper()} supervisor entered")
        if mode.endswith("_failure"):
            sys.exit(23)
    elif args[:4] == ["-B", "-m", "inferencelab", "compare"]:
        if args[-1].startswith("evidence/sglang-e05"):
            print('{"conditions":{"512":{"paired":10},"1024":{"paired":10}}}')
        else:
            print('{"conditions":[{"matched":true},{"matched":true}]}')
    elif args[:4] == ["-B", "-m", "inferencelab", "compare-scaling"]:
        assert Path("evidence/e05-acceptance.txt").is_file()
        assert Path("evidence/e05-acceptance-4b.txt").is_file()
        print('{"experiment":"R3.5"}')
    elif args[:3] == ["-B", "-m", "inferencelab"]:
        target = Path(args[args.index("--out")+1])
        if "--cache-workloads" in args:
            with Path("evidence/e05-cli-arguments.jsonl").open("a") as trace:
                print(json.dumps(args[3:]), file=trace)
        if "--matched-workloads" in args or "--attest-workloads" in args:
            assert args[args.index("--comparison-session")+1] == "offline-fixture"
        if "--attest-cache-workloads" in args:
            assert Path(args[args.index("--cache-workloads")+1]).is_file()
            if mode == "e05_bad_attestation":
                print("E05 token attestation failed")
                sys.exit(2)
            target.write_text("{}")
        elif "--attest-workloads" in args:
            target.write_text("{}")
        else:
            label = target.name
            if mode in ("nonzero", "archive_failure_nonzero") and label == "sglang-pilot-E02": sys.exit(23)
            if mode == "already_exited" and label == "vllm-control":
                pid = pids()[-1]
                os.kill(pid, signal.SIGTERM)
                for _ in range(100):
                    if not live(pid):break
                    time.sleep(.01)
                assert not live(pid)
            if label == "vllm-control":
                assert Path("evidence/sglang-jit-after-smoke.txt").is_file(), "Measured before smoke"
                n, w = 12, 4
            elif label.startswith(("vllm-e05", "sglang-e05")):
                suffix = "-4b" if label.endswith("-4b") else ""
                assert Path(f"evidence/sglang-e05-token-attestation{suffix}.json").is_file()
                assert Path(args[args.index("--cache-workloads")+1]).is_file()
                variant = "_4b" if suffix else ""
                engine = "sglang" if label.startswith("sglang") else "cloud"
                assert Path(args[args.index("--config")+1]).name == f"E05_{engine}{variant}_formal.toml"
                n, w = 40, 6
            elif label.startswith("sglang-pilot-"):
                n, w = {"E01":(2, 0), "E02":(3, 3), "E03":(3, 3), "E04":(12, 4)}[label[-3:]]
            else:
                experiment = label.removeprefix("sglang-formal-").split("-")[0]
                n, w = {"E01":(6, 0), "E02":(90, 9), "E03":(90, 9), "E04":(60, 20)}[experiment]
            target.mkdir()
            (target/"manifest.json").write_text(json.dumps({"status":"complete", "aggregate":{"measured":n, "completed":n, "warmups":w, "warmup_errors":{"OK":w}}}))
            rows = []
            for i in range(n):
                block, offset = divmod(i, 12)
                width = 1 + offset // 6
                t = (offset // width) * 100
                tags = {"sampling_block":block+1, "client_concurrency":width}
                rows.append(json.dumps({"phase":"measured", "request_id":str(i), "tags":tags,
                                        "t0_ns":t, "t_end_ns":t+50}))
            (target/"raw.jsonl").write_text("\n".join(rows))
    elif args == ["-B", "-"] or (args and args[0] == "-"):
        data = sys.stdin.read()
        if "snapshot_download" in data:
            name = "models--"+os.environ["MODEL_NAME"].replace("/", "--")
            dest = Path(os.environ["HF_HOME"])/"hub"/name/"snapshots"/os.environ["MODEL_REVISION"]
            dest.mkdir(parents=True)
            for name in ("config.json", "tokenizer.json"):
                (dest/name).write_text("{}")
        elif "from sglang.kernels.jit.utils.compile.toolchain" in data:
            if mode == "missing_nvcc":
                print("Missing JIT tool: nvcc")
                sys.exit(1)
        elif "import torch" in data or "importlib.metadata" in data:print("{}")
        elif "codeload.github.com" in data: pass
        else: sys.argv = args; exec(compile(data, "<pilot heredoc>", "exec"), {"__name__":"__main__"})
"""


SHUTDOWN = (
    ("complete", 0, 4, True), ("already_exited", 0, 4, True),
    ("escalate", 0, 4, True), ("shutdown_failure", 1, 1, True),
    ("memory_refused", 1, 1, True), ("nonzero", 23, 3, True),
    ("archive_failure", 1, 4, False), ("archive_failure_nonzero", 23, 3, False))

C4 = (("c4_sweep", 0, 8, True), ("c4_skip_sweep", 0, 7, True), ("c4_refused_vram", 1, 0, True))
C5 = (("c5_complete", 0, 0, True), ("c5_failure", 23, 0, True))
C6 = (("c6_complete", 0, 0, True), ("c6_failure", 23, 0, True))


@pytest.fixture(scope="module")
def accepted():
    cases = {}
    sha = digest(script)
    yield cases
    output = os.getenv("INFERENCELAB_POD_ACCEPTANCE")
    expected = {case for case, *_ in SHUTDOWN}
    if os.getenv("INFERENCELAB_C4_ACCEPTANCE"):
        expected.update(case for case, *_ in C4)
    if os.getenv("INFERENCELAB_C5_ACCEPTANCE"):
        expected.update(case for case, *_ in C5)
    if os.getenv("INFERENCELAB_C6_ACCEPTANCE"):
        expected.update(case for case, *_ in C6)
    if output and set(cases) == expected and sha == digest(script):
        record = dict(pilot_sha256=sha, bash_syntax="PASS", shellcheck=False, cases=list(cases.values()))
        Path(output).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


@pytest.mark.parametrize("case,code,engines,archived", SHUTDOWN)
def test_pod_shutdown(tmp_path, case, code, engines, archived, accepted):
    run_pod(tmp_path, case, code, engines, archived)
    accepted[case] = dict(case=case, exit=code, engines_started=engines, archive_hash_verified=archived)


@pytest.mark.parametrize("case,code,engines,archived", C4)
def test_c4_profile(tmp_path, case, code, engines, archived, accepted):
    run_pod(tmp_path, case, code, engines, archived, "vllm", "c4")
    evidence = tmp_path / "evidence"
    if engines:
        calls = [json.loads(line) for line in (evidence / "c4-commands.jsonl").read_text().splitlines()]
        assert [args[0] for args in calls] == [
            "direct-probe", "direct-probe", "direct-probe", "measure",
            "gateway-probe", "gateway-probe", "gateway-probe",
        ] + (["sweep"] if case == "c4_sweep" else [])
        assert [args[2] for args in calls if "--probe" in args] == ["early", "mid", "race", "mid", "deadline", "race"]
        assert (evidence / "c4-seqs.txt").read_text().split() == ["2"] * 7 + (["8"] if engines == 8 else [])
        assert len(list(evidence.glob("c4-*.exit-verified.txt"))) == engines
    else:
        assert not (evidence / "c4-commands.jsonl").exists()
    assert (evidence / "c4-sweep.status").exists() == (case == "c4_skip_sweep")
    accepted[case] = dict(case=case, exit=code, engines_started=engines, archive_hash_verified=archived)


@pytest.mark.parametrize("case,code,engines,archived", C5)
def test_c5_profile(tmp_path, case, code, engines, archived, accepted):
    run_pod(tmp_path, case, code, engines, archived, "vllm", "c5")
    with tarfile.open(tmp_path / "evidence.tar.gz") as bundle:
        assert bundle.extractfile("evidence/c5-fixture-command.txt").read() == b"C5 supervisor entered"
    accepted[case] = dict(case=case, exit=code, engines_started=engines, archive_hash_verified=archived)


@pytest.mark.parametrize("case,code,engines,archived", C6)
def test_c6_profile(tmp_path, case, code, engines, archived, accepted):
    run_pod(tmp_path, case, code, engines, archived, "vllm", "c6")
    with tarfile.open(tmp_path / "evidence.tar.gz") as bundle:
        assert bundle.extractfile("evidence/c6-fixture-command.txt").read() == b"C6 supervisor entered"
    accepted[case] = dict(case=case, exit=code, engines_started=engines, archive_hash_verified=archived)


def test_sglang_effective_installer_inputs(tmp_path):
    run_pod(tmp_path, "complete", 0, 4, True)
    evidence = tmp_path / "evidence"
    calls = [json.loads(line) for line in (evidence / "sglang-pip-inputs.jsonl").read_text().splitlines()]
    assert len(calls) == 3
    assert sum("--dry-run" in args for args in calls) == 1
    assert sum("-r" in args for args in calls) == 2
    recipe = (evidence / "sglang-cu129-requirements.txt").read_text().splitlines()
    lock = (evidence / "sglang-constraints.txt").read_text().splitlines()
    pins = {}
    for line in lock + [line for line in recipe if line and not line.startswith("#")]:
        requirement = Requirement(line)
        name = re.sub(r"[-_.]+", "-", requirement.name.lower())
        specifier, = requirement.specifier or [None]
        if requirement.url:
            filename = unquote(urlsplit(requirement.url).path.rsplit("/", 1)[-1])
            wheel_name, version, _, _ = parse_wheel_filename(filename)
            assert wheel_name == name
        else:
            assert specifier.operator == "=="
            version = specifier.version
        pins.setdefault(name, set()).add(str(version))
    assert len(lock) == len(pins) == 200
    assert all(len(versions) == 1 for versions in pins.values())
    assert pins["ninja"] == {"1.13.2"}
    build_args = calls[0][calls[0].index("-c") + 2:]
    assert build_args == ["setuptools>=61", "setuptools-scm>=8", "setuptools-rust>=1.11", "wheel", recipe[6]]
    tagdir = tmp_path / "sglang-0bcd822377da7b5718e674eaf9c870d349424dd1/python"
    for args in calls[1:]:
        assert args[args.index("-r") + 1:] == ["evidence/sglang-cu129-requirements.txt", str(tagdir)]
    assert ".venv-sglang/bin/ninja 1.13.2." in (evidence / "sglang-jit-toolchain.txt").read_text()


@pytest.mark.parametrize("case,code,diagnostic,file", [
    ("resolver_failure", 21, "simulated dependency resolution failure", "sglang-build.log"),
    ("cuda13_dependency", 1, "CUDA 13 dependency rejected", "workload.log"),
    ("unlocked_dependency", 1, "Unexpected dependency or version: cuda-tile==1.6.0", "workload.log"),
    ("install_failure", 22, "simulated binary install failure", "sglang-build.log"),
    ("pip_check_failure", 24, "simulated broken declared dependency", "sglang-pip-check.txt"),
])
def test_dependency_failure_exports_evidence_before_any_engine(tmp_path, case, code, diagnostic, file):
    run_pod(tmp_path, case, code, 0, True)
    evidence = tmp_path / "evidence"
    assert not (evidence / "vllm-control").exists()
    assert not (evidence / "sglang-dependencies-accepted-utc.txt").exists()
    with tarfile.open(tmp_path / "evidence.tar.gz") as bundled:
        assert diagnostic in bundled.extractfile(f"evidence/{file}").read().decode()


@pytest.mark.parametrize("case,code,engines,filename,diagnostic", [
    ("missing_ninja", 1, 0, "sglang-jit-toolchain.txt", "Missing JIT tool: ninja"),
    ("wrong_ninja_version", 1, 0, "sglang-jit-toolchain.txt", "Expected Ninja 1.13.2"),
    ("missing_nvcc", 1, 0, "sglang-jit-toolchain.txt", "Missing JIT tool: nvcc"),
    ("smoke_http_failure", 22, 1, "jit-smoke.server.log", "Starting to load model"),
    ("smoke_bad_response", 1, 1, "workload.log", "SGLang generation smoke rejected response"),
])
def test_smoke_failure_stops_before_control(tmp_path, case, code, engines, filename, diagnostic):
    run_pod(tmp_path, case, code, engines, True)
    assert not (tmp_path / "evidence/vllm-control").exists()
    with tarfile.open(tmp_path / "evidence.tar.gz") as archive:
        assert diagnostic in archive.extractfile("evidence/" + filename).read().decode()


@pytest.mark.parametrize("profile,starts", [("vllm", 6), ("vllm,sglang", 10)])
def test_formal(tmp_path, profile, starts):
    phases = "formal" if profile == "vllm" else "control,pilot,formal"
    run_pod(tmp_path, "formal", 0, starts, True, profile, phases)
    evidence = tmp_path / "evidence"
    if profile == "vllm":
        labels = [f"E01-engine-{i}" for i in range(1, 6)] + ["E02-engine-5", "E03-engine-5", "E04-concurrency"]
    else:
        labels = [f"sglang-formal-E01-{i}" for i in range(1, 6)] + [f"sglang-formal-E0{i}" for i in (2, 3, 4)]
        assert (evidence / "formal-engine-start-summary.json").is_file()
    assert all((evidence / label / "manifest.json").is_file() for label in labels)


@pytest.mark.parametrize("case,code,starts", [("e05", 0, 3), ("e05_bad_attestation", 2, 1)])
def test_e05_profile_attests_before_measurement(tmp_path, monkeypatch, case, code, starts):
    run_pod(tmp_path, case, code, starts, True, "vllm,sglang", "cache")
    evidence = tmp_path / "evidence"
    assert (evidence / "e05-acceptance.txt").is_file() == (code == 0)
    assert not list(evidence.glob("*pilot*"))
    assert not (evidence / "vllm-control").exists()
    assert "--disable-radix-cache" not in (evidence / "jit-smoke.command.txt").read_text()
    if code == 0:
        assert "--enable-prefix-caching" in (evidence / "vllm-e05.command.txt").read_text()
        assert "--disable-radix-cache" not in (evidence / "sglang-e05.command.txt").read_text()
        check_e05_cli(tmp_path, monkeypatch)
    else:
        assert not (evidence / "vllm-e05").exists()


@pytest.mark.parametrize("case,code,starts", [
    ("scale", 0, 6), ("scale_disk_refused", 1, 0), ("scale_vram_refused", 1, 3)])
def test_r35_profile(tmp_path, monkeypatch, case, code, starts):
    run_pod(tmp_path, case, code, starts, True, "vllm,sglang", "scale")
    evidence = tmp_path / "evidence"
    assert (evidence / "r35-acceptance.txt").exists() == (code == 0)
    if code == 0:
        baseline = (evidence / "vllm-e05.command.txt").read_text()
        larger = (evidence / "vllm-e05-4b.command.txt").read_text()
        assert "--kv-cache-memory-bytes 1073741824" in baseline
        assert "Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c" in larger
        assert "--kv-cache-memory-bytes 1380188160" in larger
        assert "models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c" in (
            evidence / "sglang-e05-4b.command.txt").read_text()
        assert len(list(evidence.glob("sglang-jit-smoke*.json"))) == 2
        assert (evidence / "r35-4b-free-mib.txt").is_file()
        check_e05_cli(tmp_path, monkeypatch, ("", "-4b"))
    elif case == "scale_disk_refused":
        assert "at least 30 GiB free" in (evidence / "workload.log").read_text()
    else:
        assert "4B admission requires 24 GiB free VRAM" in (evidence / "workload.log").read_text()


def check_e05_cli(work, monkeypatch, suffixes=("",)):
    from inferencelab import cli

    class OfflineBoundary(Exception):
        pass

    def stop_before_transport(*args, **kwargs):
        raise OfflineBoundary

    monkeypatch.setattr(cli, "HttpxTransport", stop_before_transport)
    evidence = work / "evidence"
    invocations = [json.loads(line) for line in (evidence / "e05-cli-arguments.jsonl").read_text().splitlines()]
    assert [Path(args[args.index("--out")+1]).name for args in invocations] == [
        label for suffix in suffixes for label in (f"sglang-e05-token-attestation{suffix}.json",
                                                   f"vllm-e05{suffix}", f"sglang-e05{suffix}")]
    assert ["--attest-cache-workloads" in args for args in invocations] == [True, False, False]*len(suffixes)
    revision = "c1899de289a04d12100db370d81485cdf75e47ca"
    runtime = dict(template_id="runpod-torch-v280", image="runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404",
                   gpu="NVIDIA A40", driver_version="595.112.13", gpu_vram_mib=46068, python_version="3.12.3",
                   torch_version="2.13.0+cu129", cuda_version="12.9", model="Qwen/Qwen3-0.6B",
                   model_revision=revision, tokenizer_revision=revision, dtype="bfloat16", max_model_len=4096,
                   max_num_seqs=1, kv_capacity_tokens=9360, thinking=False, prefix_caching=True)
    for args in invocations:
        config = Path(args[args.index("--config")+1])
        config.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(script.parents[2] / "experiments/plans" / config.name, config)
        if config.name.startswith("E05_sglang"):
            engine = dict(sglang_version="0.5.19", sglang_kernel_version="0.4.6.post1+cu129",
                          kv_cache_dtype="bfloat16", cuda_graph_disabled=True, health_generation_disabled=True)
        else:
            engine = dict(vllm_version="0.32.0+cu129", kv_cache_memory_bytes=1073741824,
                          enforce_eager=True, block_size=16)
        actual = runtime | engine
        if "_4b_" in config.name:
            revision_4b = "1cfa9a7208912126459214e8b04321603b3df60c"
            actual.update(model="Qwen/Qwen3-4B", model_revision=revision_4b, tokenizer_revision=revision_4b)
            if config.name.startswith("E05_cloud"):
                actual["kv_cache_memory_bytes"] = 1380188160
        runtime_path = Path(args[args.index("--runtime")+1])
        runtime_path.write_text(json.dumps(actual))
        with pytest.raises(OfflineBoundary):
            cli.main(args)
        if "_4b_" in config.name:
            wrong = actual | ({"kv_cache_memory_bytes":1073741824} if config.name.startswith("E05_cloud")
                              else {"tokenizer_revision":revision})
            runtime_path.write_text(json.dumps(wrong))
            assert cli.main(args) == 2
            runtime_path.write_text(json.dumps(actual))
    assert cli.main([*invocations[0], "--comparison-session", "offline-fixture"]) == 2


def run_pod(work, case, code, engines, archived, *profile):
    if sys.platform != "linux" or not shutil.which("bash") or not Path("/proc/self/stat").exists():
        pytest.skip("BLOCKED: requires Linux bash")
    sha = digest(script)
    subprocess.run(["bash", "-n", str(script)], check=True)
    shutil.copyfile(script.with_name("sglang-cu129.txt"), work / "sglang-cu129.txt")
    mocks = work / "mock"
    mocks.mkdir()
    fixture = mocks / "fixture"
    fixture.write_text(fixture_code)
    fixture.chmod(0o700)
    for tool in ("python3", "curl", "sleep", "df", "nvidia-smi", "ps", "tar"):
        (mocks/tool).symlink_to(fixture)
    source = work / "source/workloads"
    source.mkdir(parents=True)
    (source/"historical-workloads.json").write_text("{}")
    if profile in (("vllm,sglang", "cache"), ("vllm,sglang", "scale"), ("vllm", "c6")):
        (source/"e05-workloads.json").write_text("{}")
    for name in ("pids.txt", "children.txt"):
        (work / name).touch()
    env = {"PATH":str(mocks)+":/usr/bin:/bin", "CASE":case, "MOCK_BIN":str(mocks)}
    deadline = "2099-01-01T00:00:00Z"
    if case == "c4_skip_sweep":
        from datetime import datetime, timedelta, timezone
        deadline = (datetime.now(timezone.utc) + timedelta(minutes=6)).isoformat()
    args = ["bash", str(script), str(work), "a" * 40, deadline, "offline-fixture"]
    if profile:
        shutil.copytree(script.parents[2] / "src/inferencelab", work / "source/src/inferencelab")
    proc = subprocess.run(args + list(profile), env=env, capture_output=True, text=True, timeout=50)
    e = work/"evidence"
    log = (e/"workload.log").read_text()
    assert proc.returncode == code, (case, proc.returncode, log, proc.stderr)
    assert not any(x in log for x in ("unbound variable", "command not found", "Traceback")), (case, log)
    pids = [int(x) for x in (work/"pids.txt").read_text().split()]
    assert len(pids) == engines, (case, pids, log)
    children = [int(x) for x in (work/"children.txt").read_text().split()]
    assert len(children) == engines
    for pid in pids+children:
        proc_file = Path(f"/proc/{pid}/stat")
        assert not proc_file.exists() or proc_file.read_text().split(") ")[-1].startswith("Z"), (case, pid)
    assert (work/"bundle.ready").exists() == archived
    assert (e/"ended-utc.txt").is_file()
    if archived:
        archive = work/"evidence.tar.gz"
        assert (work/"bundle.ready").read_text().split()[0] == digest(archive)
        assert (e/"workload-exit.txt").read_text().strip() == str(code)
        with tarfile.open(archive) as bundled:
            assert bundled.extractfile("evidence/workload-exit.txt").read().strip() == str(code).encode()
            control = "E01-engine-1" if profile == ("vllm", "formal") else "vllm-control"
            manifest = f"evidence/{control}/manifest.json"
            if (work / manifest).is_file():
                assert bundled.extractfile(manifest).read() == (work / manifest).read_bytes()
    if case in ("complete", "already_exited", "escalate"):
        assert (e/"pilot-acceptance.txt").is_file()
        assert all((e/f"sglang-jit-{part}.txt").is_file() for part in ("before", "after-smoke", "after-pilot"))
        assert len((work/"gpu-gate.txt").read_text().splitlines()) == 3
    if case == "shutdown_failure":
        assert "remained live after KILL" in log and "shutdown could not be verified" in log
    if case == "escalate":
        assert log.count("escalating to KILL") == 4
    if case == "memory_refused":
        assert "GPU memory did not return to baseline" in log
        assert len((work/"gpu-gate.txt").read_text().splitlines()) == 25
    if case.startswith("archive_failure"):
        assert (e/"workload-exit.txt").read_text().strip() == str(code)
        assert "raw evidence retained for partial export" in log
        assert (e/"vllm-control/manifest.json").is_file()
    assert digest(script) == sha
