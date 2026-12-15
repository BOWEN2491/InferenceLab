"""Baseline 04 experiments over the engine-neutral client and the Ollama monitor."""

import argparse
import hashlib
import json
import re
import subprocess
import time
from collections import defaultdict
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import Timer
from uuid import uuid4

from .analysis import aggregate_run
from .engines import OllamaAdapter
from .gate import OllamaGate
from .http import CancelToken, HttpxTransport, InferenceClient
from .report import generate_figures, text_summary
from .schema import ErrorClass, GateRefused, RequestSpec, Timeouts
from .storage import RunDirectory, _check_path, utc_now


MODEL = "qwen3.5:0.8b-q8_0"
MODEL_DIGEST = "7c00f78aed0fd757e9ba2f2720896768fd22da24b7fb6fe17096bb1e85bb2d25"
IMAGE_DIGEST = "sha256:8079c3b9ed3c128e1eb2f5f59157f5ad895b7050eb8a9fcd4c06f496b282c3fd"
TIMEOUTS = Timeouts(5, 60, 30, 120)
CONTEXT = 4096
REPEAT_PROMPT = "Write a numbered list of the planets and then ten facts about the night sky."
LONG_PROMPT = "Print a numbered list of 300 distinct short facts about nature, one line per item."
GPU_FAILURE = re.compile(r"CUDA error|CUDA.*failed|\bout of (?:gpu |device |system )?memory\b|CPU fallback", re.I)


class OllamaBenchmark:
    def __init__(self, client, out, monitor_run, git_head, deadline):
        self.client = client
        self.out = out
        self.monitor_run = monitor_run
        self.git_head = git_head
        self.deadline = deadline
        self.seen_cached_counts = False
        self.index = 0

    def api(self, path, body=None):
        response = self.client.fetch_text(path, body, TIMEOUTS, MODEL, self.run_id, self.name)
        return json.loads(response)

    def residency(self, resident):
        models = self.api("/api/ps")["models"]
        if not resident and models == []:
            return
        if resident and len(models) == 1:
            model = models[0]
            if (model["name"] == MODEL and model["digest"].removeprefix("sha256:") == MODEL_DIGEST
                    and type(model["size"]) is int and model["size"] > 0
                    and model["size_vram"] == model["size"] and model["context_length"] == CONTEXT):
                return model
        raise RuntimeError(f"Unexpected Ollama residency; expected {'fully GPU resident' if resident else 'empty'}")

    def unload(self):
        result = self.api("/api/generate", {"model": MODEL, "prompt": "", "keep_alive": 0, "stream": False})
        if result.get("done") is not True:
            raise RuntimeError("Ollama did not acknowledge unload")
        self.residency(False)

    @contextmanager
    def experiment(self, name):
        self.name = name
        self.run_id = uuid4().hex
        directory = RunDirectory(self.out / name)
        groups = defaultdict(list)
        self.groups = groups
        self.directory = directory
        self.index = 0
        started = utc_now()
        metadata = {
            "schema": "inferencelab.run/v1", "run_id": self.run_id, "experiment_id": name,
            "config_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "data_origin": "real", "engine": "ollama", "model": MODEL,
            "model_revision": f"sha256:{MODEL_DIGEST}", "image_digest": IMAGE_DIGEST,
            "git_head": self.git_head, "host_notes": "Windows WSL2 Docker Desktop, RTX 4060 Laptop",
            "started_utc": started, "ended_utc": None, "status": "running", "abort_reason": None,
            "monitor_dir": str(self.client.gate.monitor_dir), "monitor_run_id": self.monitor_run,
            "aggregate": aggregate_run([]), "context_tokens": CONTEXT, "thinking": False,
            "concurrency": 1, "keep_alive": "5m", "temperature": 0, "seed": 42,
        }
        directory.write_manifest(metadata)
        reason = None
        try:
            yield
        except BaseException as exc:
            reason = str(exc) or type(exc).__name__
            raise
        finally:
            for (condition, input_goal, budget), results in groups.items():
                directory.write_aggregate({"experiment_id": name, "condition": condition,
                                           "input_tokens": input_goal, "output_tokens": budget},
                                          aggregate_run(results))
            directory.write_manifest(metadata | {
                "ended_utc": utc_now(),
                "status": "aborted" if reason else "complete", "abort_reason": reason,
                "aggregate": aggregate_run(result for results in groups.values() for result in results),
            })
            print(f"{name} {'aborted' if reason else 'complete'}", flush=True)

    def request(self, prompt, budget, *, condition, goal=None, phase="measured", stream=True,
                cold=False, cancel=None):
        if datetime.now(UTC) >= self.deadline:
            raise RuntimeError("run deadline reached")
        self.index += 1
        request_id = f"{self.run_id}-{self.index:04d}"
        spec = RequestSpec(
            self.run_id, request_id, self.name, hashlib.sha256(prompt.encode()).hexdigest(),
            "ollama", MODEL, [{"role": "user", "content": prompt}], stream, budget, None, False,
            0, 42, TIMEOUTS, phase, tags={"condition": condition, "request_index": self.index,
                                        "target_tokens": goal, "target_output_tokens": budget,
                                        "monitor_run_id": self.monitor_run},
        )
        with (self.directory.path / "request-inputs.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps({"request_id": request_id, "body": self.client.adapter.build_body(spec)}) + "\n")
        result = self.client.run(spec, cancel, require_model_load=cold)
        if result.usage and result.usage.prompt_tokens is not None:
            count = result.usage.prompt_tokens
            result.tags["context_headroom_tokens"] = CONTEXT - count - budget
            result.tags["truncation_evidence"] = "no_direct_input_truncation_flag"
            if goal is not None:
                result.tags["input_token_deviation"] = count - goal
            if result.usage.completion_tokens is not None:
                result.tags["output_token_deviation"] = result.usage.completion_tokens - budget
            self.seen_cached_counts |= result.usage.cached_tokens is not None
        self.directory.write_request(result)
        self.groups[condition, goal, budget].append(result)
        if cancel is not None and result.error_class == ErrorClass.CANCELLED_USER:
            return result
        if result.error_class in (ErrorClass.GATE_REFUSED, ErrorClass.CANCELLED_GATE):
            raise GateRefused(result.error_detail or "Ollama monitor rejected generation")
        if result.error_class != ErrorClass.OK:
            raise RuntimeError(f"{self.name} {condition}: {result.error_class}: {result.error_detail}")
        fields = result.engine_reported.get("ollama", {})
        if (not result.content_text or not result.usage or not result.usage.prompt_tokens
                or not result.usage.completion_tokens or any(value is None for value in fields.values())
                or len(fields) != 6 or any(event.kind == "reasoning" for event in result.events)):
            raise RuntimeError(f"{self.name} {condition}: missing generation or duration evidence, or thinking output")
        if result.tags["context_headroom_tokens"] < 0:
            raise RuntimeError(f"{self.name} {condition}: output budget exceeds context headroom")
        return result

    def docker_evidence(self, arguments, name):
        output = subprocess.check_output(
            ["docker", "--context", "desktop-linux", *arguments], timeout=15,
            text=True, encoding="utf-8", errors="replace", stderr=subprocess.STDOUT,
        )
        (self.directory.path / name).write_text(output, encoding="utf-8")
        return output

    def validate_runtime(self):
        with self.experiment("acceptance"):
            self.client.gate.check_presend()
            if self.api("/api/version")["version"] != "0.40.21":
                raise RuntimeError("Ollama version mismatch")
            matches = [model for model in self.api("/api/tags")["models"] if model["name"] == MODEL]
            if len(matches) != 1 or matches[0]["digest"].removeprefix("sha256:") != MODEL_DIGEST:
                raise RuntimeError("Ollama model digest mismatch")
            self.residency(False)
            first_utc = utc_now()
            self.request("In one sentence, explain why the sky appears blue.", 32,
                         condition="nonstream", stream=False, cold=True)
            gpu_model = self.residency(True)
            ps = self.docker_evidence(["exec", "inferencelab-ollama", "ollama", "ps"], "ollama-ps.txt")
            logs = self.docker_evidence(["logs", "--timestamps", "--since", first_utc, "inferencelab-ollama"], "ollama-load.log")
            offloads = re.findall(r"offloaded\s+(\d+)/(\d+)\s+layers\s+to\s+(?:GPU|CUDA)", logs, re.I)
            if ("100% GPU" not in ps or not any(a == b and int(a) > 0 for a, b in offloads)
                    or not re.search("cuda", logs, re.I) or GPU_FAILURE.search(logs)):
                raise RuntimeError("Ollama CLI or CUDA layer offload evidence unavailable")
            self.request(REPEAT_PROMPT, 40, condition="stream")
            token = CancelToken()
            timer = Timer(0.8, token.cancel)
            timer.start()
            try:
                cancelled = self.request(LONG_PROMPT, 512, condition="cancel-test", cancel=token)
            finally:
                timer.cancel()
            if cancelled.error_class != ErrorClass.CANCELLED_USER or cancelled.t_first_event_ns is None:
                raise RuntimeError("Cancellation did not interrupt an active NDJSON response")
            if (self.client.gate.monitor_dir / "active-client.json").exists():
                raise RuntimeError("Cancellation did not clear the active request registration")
            self.request("Name a color.", 16, condition="post-cancel")
            evidence = {"version": "0.40.21", "model": MODEL, "model_digest": MODEL_DIGEST,
                        "size_bytes": gpu_model["size"], "size_vram_bytes": gpu_model["size_vram"],
                        "context_tokens": gpu_model["context_length"], "offload_layers": offloads,
                        "cancelled_active_stream": True}
            (self.directory.path / "validation.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")

    @staticmethod
    def scaled_prompt(filler, nonce):
        return (f"Audit record {nonce:06d}." + " apple" * filler +
                "\nNow write eight short facts about the moon in complete sentences.")

    def input_scaling(self):
        with self.experiment("E02"):
            self.residency(True)
            for goal in (128, 512, 1024, 2048, 3500):
                filler = goal - 30
                tolerance = max(6, round(goal * 0.015))
                for _ in range(3):
                    prompt = self.scaled_prompt(filler, goal * 100 + self.index)
                    result = self.request(prompt, 4, condition="calibration", goal=goal, phase="warmup")
                    difference = goal - result.usage.prompt_tokens
                    if abs(difference) <= tolerance:
                        break
                    filler = max(0, min(3600, filler + difference))
                else:
                    print(f"E02 {goal}: skipped after calibration missed tolerance", flush=True)
                    continue
                for index in range(20):
                    prompt = self.scaled_prompt(filler, goal * 100 + 50 + index)
                    result = self.request(prompt, 32, condition="warm-early-nonce", goal=goal)
                    if abs(result.usage.prompt_tokens - goal) > tolerance:
                        print(f"E02 {goal}: stopped extending after a request left the calibrated range", flush=True)
                        break

    def output_scaling(self):
        with self.experiment("E03"):
            self.residency(True)
            prompt = "Reference:" + " apple" * 218 + "\n" + LONG_PROMPT
            for budget in (16, 64, 256, 1024):
                for index in range(17):
                    self.request(prompt, budget, condition="warm-identical",
                                 phase="warmup" if index < 2 else "measured")
                self.residency(True)

    def stability(self):
        with self.experiment("E04"):
            self.residency(True)
            for index in range(105):
                self.request(REPEAT_PROMPT, 128, condition="warm-identical",
                             phase="warmup" if index < 5 else "measured")

    def cold_warm(self):
        with self.experiment("E01"):
            for cycle in range(5):
                self.residency(True)
                self.unload()
                for attempt in range(25):
                    try:
                        self.client.gate.check_model_load()
                        break
                    except GateRefused:
                        self.client.gate.check_running()
                        if attempt == 24:
                            raise
                        time.sleep(1)
                prompt = f"Cycle {cycle}. {REPEAT_PROMPT}"
                self.request(prompt, 64, condition="cold", cold=True)
                self.residency(True)
                for _ in range(10):
                    self.request(prompt, 64, condition="warm")

    def prefix_status(self):
        prefix = {
            "data_origin": "real", "measured_requests": 0, "status": "INCONCLUSIVE",
            "cache_count_field_observed": self.seen_cached_counts,
            "reason": "Controlled tokenization was unavailable in the pinned runtime.",
        }
        (self.out / "E05-status.json").write_text(json.dumps(prefix, indent=2), encoding="utf-8")

    def run(self, experiments):
        self.validate_runtime()
        run_experiment = {"E01": self.cold_warm, "E02": self.input_scaling, "E03": self.output_scaling,
                          "E04": self.stability, "E05": self.prefix_status}
        for name in experiments:
            if name == "E05":
                self.prefix_status()
                continue
            started = utc_now()
            run_experiment[name]()
            logs = self.docker_evidence(["logs", "--timestamps", "--since", started, "inferencelab-ollama"], "ollama.log")
            if GPU_FAILURE.search(logs):
                raise RuntimeError("Ollama service reported a GPU failure during the benchmark")
            self.residency(True)
        self.unload()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--monitor-dir", type=Path)
    parser.add_argument("--monitor-run-id")
    parser.add_argument("--git-head")
    parser.add_argument("--deadline", type=datetime.fromisoformat, default=datetime.max.replace(tzinfo=UTC))
    parser.add_argument("--experiments", default="E01,E04,E03,E05,E02")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args(argv)
    out = _check_path(args.out)
    if args.report_only:
        for name in ("E01", "E02", "E03", "E04"):
            folder = out / name
            path = folder / "manifest.json"
            if not path.is_file() or not path.stat().st_size:
                continue
            manifest = json.loads(path.read_text(encoding="utf-8"))
            (folder / "summary.md").write_text(text_summary(folder), encoding="utf-8")
            if manifest["aggregate"]["completed"]:
                generate_figures(folder)
        return
    if not args.monitor_dir or not args.monitor_run_id:
        parser.error("the Ollama monitor directory and run ID are required")
    if args.deadline.tzinfo is None:
        parser.error("the run deadline must include a timezone")
    experiments = args.experiments.split(",")
    if not experiments or set(experiments) - {"E01", "E02", "E03", "E04", "E05"} or len(set(experiments)) != len(experiments):
        parser.error("use a comma-separated list of distinct E01–E05 experiment IDs")
    gate = OllamaGate(_check_path(args.monitor_dir), args.monitor_run_id)
    out.mkdir(parents=True, exist_ok=False)
    with HttpxTransport("http://127.0.0.1:11434") as transport:
        suite = OllamaBenchmark(InferenceClient(OllamaAdapter(), transport, gate), out,
                               args.monitor_run_id, args.git_head, args.deadline)
        suite.run(experiments)


if __name__ == "__main__":
    main()
