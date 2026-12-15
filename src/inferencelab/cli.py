import argparse
import json
import re
import signal
import sys
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from .analysis import compare, compare_scaling
from .config import R35_KV_BYTES, R35_MODEL, R35_REVISION, load_config
from .engines import OllamaAdapter, OpenAICompatAdapter, SGLangAdapter, parse_tokenize
from .fixtures import FixtureTransport, fixture_lifecycle
from .gate import CloudGate, NullGate
from .http import HttpxTransport, InferenceClient
from .report import generate_figures, text_summary
from .runner import ExperimentRunner, MonitorCorrelation
from .schema import ConfigError, DependencyUnavailable, ProtocolError
from .storage import RunDirectory, _check_path
from .workload import CacheWorkloads, MatchedWorkloads, attest_workloads


def _parser():
    parser = argparse.ArgumentParser(prog="python -m inferencelab")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate-config").add_argument("toml", type=Path)
    comparison = commands.add_parser("compare")
    comparison.add_argument("vllm", type=Path)
    comparison.add_argument("sglang", type=Path)
    commands.add_parser("compare-scaling").add_argument("evidence", type=Path)
    cloud = commands.add_parser("run-cloud")
    cloud.add_argument("--base-url", default="http://127.0.0.1:8000")
    cloud.add_argument("--deadline", required=True)
    cloud.add_argument("--stop-file", type=Path, required=True)
    cloud.add_argument("--runtime", type=Path, required=True)
    cloud.add_argument("--lifecycle", type=Path)
    cloud.add_argument("--lifecycle-run-id")
    matching = cloud.add_mutually_exclusive_group()
    matching.add_argument("--matched-workloads", type=Path)
    matching.add_argument("--attest-workloads", type=Path)
    matching.add_argument("--cache-workloads", type=Path)
    cloud.add_argument("--attest-cache-workloads", action="store_true")
    cloud.add_argument("--comparison-session")
    for command in (cloud, commands.add_parser("run-fixture")):
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--git-head")
    commands.add_parser("report").add_argument("--run", type=Path, required=True)
    return parser


def _run_fixture(args, config, adapter):
    if "SYNTHETIC" not in args.out.name:
        raise ConfigError("--out directory name must contain SYNTHETIC for a fixture run")
    transport = FixtureTransport(block_size=config.block_size)
    client = InferenceClient(adapter, transport, NullGate(), transport.clock)
    monitor_id = uuid4().hex
    correlation = MonitorCorrelation(monitor_run_id=monitor_id, git_head=args.git_head,
                                     host_notes="Synthetic in-process transport and simulated clock")

    def metrics():
        cache = f'vllm:cache_config_info{{enable_prefix_caching="True",block_size="{config.block_size}"}} 1'
        return transport.metrics_text() + "\n" + cache if config.experiment_id == "E05" else transport.metrics_text()

    return ExperimentRunner(
        config, client, metrics, RunDirectory(args.out), correlation,
        tokenizer=transport.tokenize, data_origin="synthetic-fixture",
        lifecycle_events=fixture_lifecycle(monitor_id), parallel_clients=(client, client),
        cloud_runtime={"prefix_caching": config.experiment_id == "E05",
                       "block_size": config.block_size, "max_model_len": 4096},
    ).run()


def _cloud_runtime(path, config):
    expected = {
        "template_id": "runpod-torch-v280", "image": "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404",
        "gpu": "NVIDIA A40", "python_version": "3.12.3", "torch_version": "2.13.0+cu129",
        "cuda_version": "12.9", "vllm_version": "0.32.0+cu129", "model": "Qwen/Qwen3-0.6B",
        "model_revision": "c1899de289a04d12100db370d81485cdf75e47ca",
        "tokenizer_revision": "c1899de289a04d12100db370d81485cdf75e47ca",
        "dtype": "bfloat16", "max_model_len": 4096, "max_num_seqs": max(config.cloud_concurrencies),
        "kv_cache_memory_bytes": 1073741824, "enforce_eager": True, "thinking": False,
    }
    if config.model == R35_MODEL:
        if config.experiment_id != "E05" or config.sampling_policy != "formal":
            raise ConfigError("Qwen3-4B requires the R3.5 formal cache profile")
        expected.update(model=R35_MODEL, model_revision=R35_REVISION, tokenizer_revision=R35_REVISION,
                        kv_cache_memory_bytes=R35_KV_BYTES, kv_capacity_tokens=9360)
    if config.engine == "sglang":
        for key in ("vllm_version", "enforce_eager", "kv_cache_memory_bytes"):
            del expected[key]
        expected.update(sglang_version="0.5.19", sglang_kernel_version="0.4.6.post1+cu129",
                        kv_capacity_tokens=9360, kv_cache_dtype="bfloat16",
                        cuda_graph_disabled=True, health_generation_disabled=True)
    runtime = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(runtime, dict):
        raise ConfigError("cloud runtime evidence must be a JSON object")
    for key, value in expected.items():
        if type(runtime.get(key)) is not type(value) or runtime[key] != value:
            raise ConfigError(f"cloud runtime {key} differs from the approved R1 pilot configuration")
    driver = runtime.get("driver_version")
    vram = runtime.get("gpu_vram_mib")
    if not isinstance(driver, str) or not re.fullmatch(r"[0-9]+(?:\.[0-9]+){1,2}", driver):
        raise ConfigError("cloud runtime requires the observed NVIDIA driver version")
    if config.engine == "sglang" and tuple(map(int, driver.split("."))) < (575, 51, 3):
        raise ConfigError("SGLang CUDA 12.9 lane requires driver 575.51.03 or later")
    if type(vram) is not int or vram < 44 * 1024:
        raise ConfigError("cloud runtime requires the observed A40 VRAM in MiB")
    cache = runtime.get("prefix_caching")
    if type(cache) is not bool or (cache and config.experiment_id != "E05"):
        raise ConfigError("only the E05 treatment can enable prefix caching")
    if config.experiment_id == "E05" and config.engine == "vllm":
        block = runtime.get("block_size")
        if type(block) is not int or block != config.block_size:
            raise ConfigError("E05 requires the observed engine block size matching the pilot config")
        expected["block_size"] = block
    if (config.model, config.hf_id, config.model_revision) != (
            expected["model"], expected["model"], expected["model_revision"]):
        raise ConfigError("cloud pilot model and revision must match R1")
    if any(point.input_tokens + config.token_tolerance + point.output_tokens > expected["max_model_len"]
           for point in config.points):
        raise ConfigError("cloud pilot target plus tolerance and output exceeds the 4096-token context")
    capacity = runtime.get("kv_capacity_tokens")
    if capacity is not None and (type(capacity) is not int or capacity < 1):
        raise ConfigError("invalid observed KV token capacity")
    if capacity is not None:
        expected["kv_capacity_tokens"] = capacity
    return expected | {"driver_version": driver, "gpu_vram_mib": vram, "prefix_caching": cache}


def _sglang_readiness(fetch, runtime):
    fetch("/health")
    models = json.loads(fetch("/v1/models"))
    if not isinstance(models, dict) or not any(isinstance(model, dict) and model.get("id") == runtime["model"]
                                              for model in models.get("data", [])):
        raise ConfigError("SGLang readiness did not list the pinned served model")
    info = json.loads(fetch("/server_info"))
    if not isinstance(info, dict):
        raise ConfigError("missing SGLang server configuration readback")
    expected = {"version": runtime["sglang_version"], "disable_radix_cache": not runtime["prefix_caching"],
                "cuda_graph_backend_decode": "disabled", "cuda_graph_backend_prefill": "disabled",
                "skip_server_warmup": True,
                "context_length": runtime["max_model_len"], "max_running_requests": runtime["max_num_seqs"],
                "max_total_num_tokens": runtime["kv_capacity_tokens"], "dtype": "bfloat16",
                "attention_backend": "triton", "sampling_backend": "pytorch"}
    if runtime["prefix_caching"]:
        expected.update(enable_cache_report=True, enable_hierarchical_cache=False)
        page_size = info.get("page_size")
        if type(page_size) is not int or page_size < 1 or 512 % page_size:
            raise ConfigError("SGLang cache page size must divide both E05 prefixes")
    for name, value in expected.items():
        if type(info.get(name)) is not type(value) or info[name] != value:
            raise ConfigError(f"SGLang server readback does not verify {name}")
    if info.get("kv_cache_dtype") not in ("auto", "bf16", "bfloat16"):
        raise ConfigError("SGLang readback does not verify model-dtype KV cache")
    return {name: info[name] for name in (*expected, "kv_cache_dtype")} | {
        name: info.get(name) for name in ("max_prefill_tokens", "chunked_prefill_size", "schedule_policy", "page_size")}


def _run_cloud(args, config, adapter):
    if sys.platform != "linux":
        raise ConfigError("run-cloud requires Linux")
    if config.cloud_concurrencies is None or not config.stream:
        raise ConfigError("run-cloud requires a streaming cloud pilot config")
    if args.base_url != "http://127.0.0.1:8000":
        raise ConfigError("run-cloud requires the R1 loopback endpoint http://127.0.0.1:8000")
    if not re.fullmatch(r"[0-9a-f]{40}", args.git_head or ""):
        raise ConfigError("run-cloud requires --git-head with a full source commit")
    if not args.attest_workloads and config.lifecycle_driven != bool(args.lifecycle and args.lifecycle_run_id):
        raise ConfigError("cloud E01 requires --lifecycle and --lifecycle-run-id")
    if not config.lifecycle_driven and (args.lifecycle or args.lifecycle_run_id):
        raise ConfigError("cloud lifecycle evidence is used only by E01")
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|\+00:00)",
                        args.deadline):
        raise ConfigError("--deadline must be an explicit UTC RFC3339 timestamp")
    if not args.stop_file.is_absolute():
        raise ConfigError("--stop-file must be absolute")
    gate = CloudGate(datetime.fromisoformat(args.deadline), _check_path(args.stop_file))
    runtime = _cloud_runtime(args.runtime, config)
    if config.engine == "sglang" and not (args.matched_workloads or args.cache_workloads):
        raise ConfigError("SGLang requires a same-session matched workload manifest")
    if args.attest_cache_workloads and not args.cache_workloads:
        raise ConfigError("E05 attestation requires a cache workload manifest")
    if config.model == R35_MODEL and not args.cache_workloads:
        raise ConfigError("Qwen3-4B requires the qualified shared E05 workload manifest")
    if args.cache_workloads and (config.experiment_id != "E05" or config.sampling_policy != "formal"
                                 or not runtime["prefix_caching"] or runtime.get("kv_capacity_tokens") != 9360):
        raise ConfigError("E05 shared workloads require the formal cache-on configuration and 9360 KV tokens")
    if args.comparison_session and not (args.attest_workloads or args.matched_workloads):
        raise ConfigError("comparison session requires a workload manifest")
    if (args.attest_workloads or args.matched_workloads) and (config.experiment_id == "E05" or not config.force_output_tokens):
        raise ConfigError("matched replay supports only fixed-length E01–E04")
    if args.matched_workloads and config.engine == "vllm" and runtime.get("kv_capacity_tokens") != 9360:
        raise ConfigError("vLLM matched replay requires observed 9360-token KV capacity")
    correlation = MonitorCorrelation(monitor_run_id=args.lifecycle_run_id, lifecycle_path=args.lifecycle,
                                     git_head=args.git_head, run_id=uuid4().hex)

    with ExitStack() as stack:
        def open_client():
            transport = stack.enter_context(HttpxTransport(args.base_url, before_send=gate.check_presend))
            return InferenceClient(adapter, transport, gate)

        client = open_client()
        worker_clients = (tuple(open_client() for _ in range(max(config.cloud_concurrencies)))
                          if config.experiment_id == "E04" else ())

        def fetch(path, body=None):
            return client.fetch_text(path, body, config.timeouts, config.model,
                                     correlation.run_id, config.experiment_id)

        def tokenize(messages):
            path, body = adapter.tokenize_body(config.model, messages)
            return parse_tokenize(fetch(path, body))[0]

        if config.engine == "sglang":
            runtime["server_readback"] = _sglang_readiness(fetch, runtime)
        cache_workloads = None
        if args.cache_workloads:
            cache_workloads = CacheWorkloads(_check_path(args.cache_workloads), config)
            cache_workloads.verify(tokenize)
            if args.attest_cache_workloads:
                with _check_path(args.out).open("x", encoding="utf-8") as target:
                    json.dump(dict(engine=config.engine, manifest_sha256=cache_workloads.sha256,
                                   pairs=len(cache_workloads.pairs), server_readback=runtime.get("server_readback")), target)
                return None
        if args.attest_workloads:
            attest_workloads(_check_path(args.attest_workloads), _check_path(args.out), config,
                             args.comparison_session, tokenize)
            return None
        matched = (MatchedWorkloads(_check_path(args.matched_workloads), config, args.comparison_session)
                   if args.matched_workloads else None)
        # SIGTERM sets a flag. Let the watchdog close any active read and the runner flush its artifacts.
        prior_handler = signal.signal(signal.SIGTERM, lambda *_: gate.interrupted.set())
        stack.callback(signal.signal, signal.SIGTERM, prior_handler)
        return ExperimentRunner(
            config, client, lambda: fetch("/metrics"), RunDirectory(args.out), correlation,
            tokenizer=tokenize, cloud_runtime=runtime, parallel_clients=worker_clients, matched_workloads=matched,
            cache_workloads=cache_workloads,
            data_origin="synthetic-fixture" if client.transport.is_mock else "real",
        ).run()


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        if args.command == "compare":
            print(json.dumps(compare(args.vllm, args.sglang), indent=2))
            return 0
        if args.command == "compare-scaling":
            print(json.dumps(compare_scaling(_check_path(args.evidence)), indent=2))
            return 0
        if args.command == "report":
            path = _check_path(args.run)
            summary = text_summary(path)
            _check_path(path / "summary.md").write_text(summary, encoding="utf-8")
            print(summary, end="")
            try:
                generate_figures(path)
            except DependencyUnavailable as exc:
                print(f"BLOCKED: {exc}", file=sys.stderr)
            return 0
        config = load_config(args.toml if args.command == "validate-config" else args.config)
        if args.command == "validate-config":
            print(f"{config.experiment_id} valid ({config.config_sha256})")
            return 0
        adapter = {"ollama": OllamaAdapter, "sglang": SGLangAdapter}.get(config.engine, OpenAICompatAdapter)()
        if args.command == "run-fixture":
            manifest = _run_fixture(args, config, adapter)
        else:
            manifest = _run_cloud(args, config, adapter)
            if manifest is None:
                print(f"{config.engine} workload token IDs attested")
                return 0
        print(f"{manifest['experiment_id']} {manifest['data_origin']} {manifest['status']} {manifest['run_id']}")
        if manifest["status"] == "aborted":
            print(manifest["abort_reason"], file=sys.stderr)
            return 1
        return 0
    except (ConfigError, DependencyUnavailable, ProtocolError, OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
