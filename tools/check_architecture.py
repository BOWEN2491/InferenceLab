"""Read-only architecture, history and candidate-publication checks.

Explicit paths are release candidates. The privacy checks report file and category only.
Human publication approval stays outside this tool.
"""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import re
from struct import unpack_from
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/inferencelab"
MAP = ROOT / "docs/architecture.md"
PROTECTION = ROOT / "docs/architecture-protection.json"
PUBLIC = ROOT / "docs/public-export-allowlist.json"
CORE_PATTERNS = ("src/inferencelab/*.py", "frontend/src/*", "frontend/vite.config.ts",
                 "scripts/**/*.ps1", "tools/*.py", "deploy/runpod/*.py", "deploy/runpod/*.sh", "deploy/runpod/*.ps1")
REQUIRED_MODULE_DOCS = ("frontend/src/*", "frontend/vite.config.ts", "tools/check_architecture.py",
                        "tools/*flight_recorder*.py", "tools/verify_telemetry_study.py",
                        "src/inferencelab/flight_recorder_server.py")
AMBIGUOUS = {"utils", "manager", "helper", "handler", "server", "runner", "main", "Common"}
EXCEPTIONS = {"src/inferencelab/runner.py", "frontend/src/main.tsx", "scripts/lib/Common.ps1"}
FORBIDDEN_RUNTIME_MODULES = {"serving_c4", "serving_c5", "serving_c5_run", "serving_c6", "serving_vllm"}
HEAVY = {"torch", "torchvision", "vllm", "sglang", "transformers", "runpod", "deploy"}
PRIVATE_NAMES = {"AGENTS.internal.md", "AUTONOMOUS_RUN_LOG.md", "PROGRESS.md", "HANDOFF.md",
                 "LEARNING_NOTES.md", "PROJECT_PLAN.md", "DECISIONS.md"}
PUBLIC_REGEX = {
    "private absolute path": re.compile(
        r"(?i)(?:[a-z]:[\\/]+(?:users|codes|documents and settings)[\\/]+|/(?:home|users)/[\w.-]+/|"
        r"%userprofile%[\\/]|~[/]codex-runs/)"),
    "credential-shaped value": re.compile(r"(?i)(?:\bAKIA[0-9A-Z]{16}\b|\bgh[pousr]_[A-Za-z0-9]{30,}\b|"
                                         r"\bsk-(?:proj-)?[A-Za-z0-9_-]{28,}\b|-----BEGIN [A-Z ]*PRIVATE KEY-----)"),
    "private email": re.compile(r"(?i)\b[\w.+-]+@(?!example\.(?:com|test|org)\b)[\w.-]+\.(?:com|edu|net|org)\b"),
}
MAP_ROW = re.compile(r"^\|\s*\x60([^\x60]+)\x60\s*\|", re.MULTILINE)
SYMBOL = re.compile(r"\x60([\w./-]+\.(?:py|ts|tsx))::(\w+)\x60")


def collect(patterns):
    return {p.relative_to(ROOT).as_posix(): p for pattern in patterns for p in ROOT.glob(pattern) if p.is_file()}


def python_symbols(path):
    return {node.name for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path)))
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))}


def import_closure(roots):
    local = {path.stem: path for path in PACKAGE.glob("*.py")}
    seen, external = set(), set()
    pending = list(roots)
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        for node in ast.walk(ast.parse(local[name].read_bytes(), filename=str(local[name]))):
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    siblings = [node.module.split(".")[0]] if node.module else [alias.name for alias in node.names]
                    pending.extend(sibling for sibling in siblings if sibling in local)
                elif node.module:
                    if node.module.startswith("inferencelab."):
                        pending.append(node.module.split(".")[1])
                    external.add(node.module.split(".")[0])
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.split(".")
                    if len(parts) > 1 and parts[0] == "inferencelab":
                        pending.append(parts[1])
                    external.add(parts[0])
    return seen, external


def privacy_findings(source):
    return [name for name, pattern in PUBLIC_REGEX.items() if pattern.search(source)]


def path_allowed(path):
    parts = Path(path).parts
    return (bool(parts) and not Path(path).is_absolute() and "\\" not in path and ".." not in parts
            and not set(parts) & PRIVATE_NAMES
            and not any(part in (".git", ".venv", "node_modules", "dist", "runs") or part.startswith(".env")
                        for part in parts)
            and Path(path).suffix not in (".map", ".jsonl", ".log", ".pem", ".key", ".whl", ".gz"))


def screenshot_is_clean(path):
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return False
    offset = 8
    while offset + 12 <= len(data):
        size, kind = unpack_from(">I4s", data, offset)
        offset += 12 + size
        if kind in (b"iTXt", b"tEXt", b"zTXt", b"eXIf"):
            return False
        if kind == b"IEND":
            return offset == len(data)
    return False


def public_check():
    manifest = json.loads(PUBLIC.read_bytes())
    failures = []
    included = manifest["include"]
    if not manifest["default_deny"] or len(included) != len(set(included)):
        failures.append("public allowlist must be default deny with unique explicit file paths")
    for name in included:
        path = ROOT / name
        if not path_allowed(name) or not path.is_file() or not path.resolve().is_relative_to(ROOT):
            failures.append(f"public candidate unavailable or disallowed: {name}")
            continue
        if path.suffix == ".png":
            if not screenshot_is_clean(path):
                failures.append(f"public screenshot has metadata or invalid PNG: {name}")
            continue
        source = path.read_text(encoding="utf-8")
        failures.extend(f"public candidate {name}: {kind}" for kind in privacy_findings(source))
        if name.endswith("package-lock.json"):
            mirrors = {urlsplit(item["resolved"]).hostname for item in json.loads(source)["packages"].values()
                       if "resolved" in item} - {"registry.npmjs.org"}
            if mirrors:
                failures.append("npm lock contains a non-public package origin")
    for canary, kind in (
        ("C:" + "\\Users\\canary\\hidden.txt", "private absolute path"),
        ("ghp_" + "F" * 32, "credential-shaped value"),
        ("synthetic@" + "private-canary.edu", "private email"),
    ):
        if kind not in privacy_findings(canary):
            failures.append(f"privacy canary failed: {kind}")
    return failures, len(included)


def check():
    failures = []
    document = MAP.read_text(encoding="utf-8")
    entries = MAP_ROW.findall(document)
    core = collect(CORE_PATTERNS)
    failures.extend(f"missing repository-map entry: {path}" for path in sorted(core.keys() - set(entries)))
    failures.extend(f"stale repository-map entry: {path}" for path in sorted(set(entries) - core.keys()))
    if len(entries) != len(set(entries)):
        failures.append("duplicate mapped module")
    for name, symbol in SYMBOL.findall(document):
        path = ROOT / name
        exists = path.is_file() and (symbol in python_symbols(path) if path.suffix == ".py" else
                                     re.search(r"\b(?:function|class|const|type|interface)\s+" + re.escape(symbol)
                                               + r"\b", path.read_text(encoding="utf-8")))
        if not exists:
            failures.append(f"unresolved architecture reference: {name}::{symbol}")
    for name, path in collect(REQUIRED_MODULE_DOCS).items():
        if path.suffix == ".py":
            documented = ast.get_docstring(ast.parse(path.read_bytes()), clean=False)
        else:
            documented = path.read_text(encoding="utf-8").lstrip().startswith(("/*", "//"))
        if not documented:
            failures.append(f"missing module documentation: {name}")
    for name, path in core.items():
        if path.stem in AMBIGUOUS and (name not in EXCEPTIONS or path.name not in document):
            failures.append(f"ambiguous module without documented context: {name}")
    runtime, external = import_closure(("serving_cpu_demo", "serving_telemetry", "flight_recorder_server"))
    if runtime & FORBIDDEN_RUNTIME_MODULES or external & HEAVY:
        failures.append("CPU/telemetry import boundary crossed")
    if import_closure(("serving_core",))[1] & {"httpx", "starlette", "uvicorn"}:
        failures.append("Control Core depends on HTTP transport")
    docker_patterns = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    docker_python = {Path(line).stem for line in docker_patterns
                     if line.startswith("!src/inferencelab/") and line.endswith(".py")}
    if not docker_patterns or docker_patterns[0] != "**" or docker_python != runtime | {"__init__"}:
        failures.append("Docker context does not match the CPU import closure")
    protected = json.loads(PROTECTION.read_bytes())["normalized_lf_sha256"]
    for name, expected in protected.items():
        path = ROOT / name
        if not path.is_file() or sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            failures.append(f"protected-file hash mismatch: {name}")
    public, total = public_check()
    failures.extend(public)
    return failures, dict(modules=len(entries), protected=len(protected), candidates=total, cpu_closure=len(runtime))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", required=True)
    parser.parse_args()
    failures, counts = check()
    if failures:
        for failure in failures:
            print(failure)
        return 1
    print("Architecture, protection and public candidate checks passed", counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
