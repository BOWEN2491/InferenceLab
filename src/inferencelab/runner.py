import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import sleep
from uuid import uuid4

from . import engine_metrics
from .analysis import aggregate_run, block_order, formal_analysis, latency_delta, request_metrics
from .http import RequestFailure, record_failure
from .schema import ConfigError, ErrorClass, GateRefused, ProtocolError, RequestResult, RequestSpec
from .storage import utc_now
from .workload import (
    CalibratedPrompt, WorkloadGenerator, classify_cache, common_prefix_len, expected_hit_tokens,
    token_fingerprint, workload_id,
)


_GATE_ERRORS = {ErrorClass.GATE_REFUSED, ErrorClass.CANCELLED_GATE}
_CANCELLED = _GATE_ERRORS | {ErrorClass.CANCELLED_USER}
_REQUEST_ERRORS = (ConfigError, ProtocolError, GateRefused, RequestFailure)
_PREFIX_HITS = "vllm:prefix_cache_hits"
_PREFIX_QUERIES = "vllm:prefix_cache_queries"


@dataclass(frozen=True)
class MonitorCorrelation:
    monitor_run_id: str | None = None
    lifecycle_path: Path | None = None
    git_head: str | None = None
    host_notes: str | None = None
    run_id: str | None = None


def lifecycle_phases(events):
    times = {}
    for event in events:
        name, time = event.get("event"), event.get("mono_ms")
        if isinstance(name, str) and type(time) in (float, int) and math.isfinite(time):
            times.setdefault(name, time)
    durations, unavailable = {}, {}
    boundaries = [
        ("engine_start_to_ready_ms", "ENGINE_START", "READY"),
        ("engine_start_to_weights_loaded_ms", "ENGINE_START", "LOG_WEIGHTS_LOADED"),
        ("model_load_observed_ms", "LOG_MODEL_LOAD_START", "LOG_WEIGHTS_LOADED"),
        ("weights_loaded_to_ready_ms", "LOG_WEIGHTS_LOADED", "READY"),
    ]
    shutdown = sorted((time, name) for name, time in times.items() if name.startswith("SHUTDOWN_"))
    ends = (shutdown[0][1], shutdown[-1][1]) if len(shutdown) >= 2 else ("SHUTDOWN_SENT", "SHUTDOWN_COMPLETE")
    boundaries.append(("shutdown_ms", *ends))
    for name, start, end in boundaries:
        missing = [event for event in (start, end) if event not in times]
        durations[name] = None
        if missing:
            unavailable[name] = "missing_lifecycle_events:" + ",".join(missing)
        elif times[end] < times[start]:
            unavailable[name] = "lifecycle_events_out_of_order"
        else:
            durations[name] = times[end] - times[start]
    load_duration = next((event["duration_ms"] for event in events
                          if event.get("event") == "LOG_WEIGHTS_LOADED"
                          and type(event.get("duration_ms")) in (int, float)
                          and math.isfinite(event["duration_ms"]) and event["duration_ms"] >= 0), None)
    durations["engine_reported_model_load_ms"] = load_duration
    if load_duration is None:
        unavailable["engine_reported_model_load_ms"] = "no_engine_reported_loading_duration"
    return {"durations_ms": durations, "unavailable": unavailable}


def _snapshot_rows(samples):
    if samples is None:
        return None
    return [
        {"name": name, "labels": dict(sorted(labels)),
         "value": value if math.isfinite(value) else ("NaN" if math.isnan(value) else "+Inf" if value > 0 else "-Inf")}
        for (name, labels), value in samples.items()
    ]


class ExperimentRunner:
    def __init__(self, config, client, metrics_source, run_dir, monitor_correlation, *,
                 tokenizer, data_origin, lifecycle_events=None,
                 cloud_runtime, parallel_clients=(), matched_workloads=None, cache_workloads=None):
        if data_origin not in ("real", "synthetic-fixture"):
            raise ConfigError("unknown data_origin")
        if data_origin == "synthetic-fixture" and "SYNTHETIC" not in run_dir.path.name:
            raise ConfigError("synthetic run directory names must contain SYNTHETIC")
        self.config = config
        self.client = client
        self.metrics_source = metrics_source
        self.run_dir = run_dir
        self.monitor = monitor_correlation
        self.tokenizer = tokenizer
        self.data_origin = data_origin
        self.lifecycle_events = lifecycle_events
        self.cloud_runtime = cloud_runtime
        self.parallel_clients = parallel_clients
        self.matched_workloads = matched_workloads
        self.cache_workloads = cache_workloads
        self.workloads = WorkloadGenerator(config.seed)
        self.run_id = self.monitor.run_id or uuid4().hex
        self._index = 0
        self._consecutive_errors = 0
        self._groups = {}
        self._cache_config_verified = False
        self._cache_pairs = []

    def _token_ids(self, messages):
        ids = self.tokenizer(messages)
        if not isinstance(ids, list) or any(type(token) is not int or token < 0 for token in ids):
            raise ProtocolError("workload tokenizer must return a list of nonnegative token ids")
        return ids


    def _prom_snapshot(self):
        if self.metrics_source is None:
            return None, "no_metrics_source"
        try:
            return engine_metrics.snapshot(self.metrics_source()), None
        except (ValueError, OSError, RequestFailure) as exc:
            if isinstance(exc, RequestFailure) and exc.error_class in _GATE_ERRORS:
                raise
            return None, f"metrics_snapshot_failed: {exc}"

    def _load_lifecycle(self):
        events = self.lifecycle_events
        if events is None:
            path = self.monitor.lifecycle_path
            if path is None:
                raise ConfigError("E01 requires a matching lifecycle file")
            with path.open(encoding="utf-8-sig") as source:
                events = [json.loads(line) for line in source if line.strip()]
        selected = []
        for event in events:
            if not isinstance(event, dict):
                raise ConfigError("invalid lifecycle record")
            if event.get("run_id") == self.monitor.monitor_run_id:
                self.run_dir.write_lifecycle(event)
                selected.append(event)
        return selected

    def _prepare_request(self, point, phase, condition, *, concurrency=1,
                         workload_index=None, block=None, prepared=None, evidence=None, cache_salt=None):
        self._index += 1
        index = self._index
        request_id = f"{self.run_id}-{index:05d}"
        experiment = self.config.experiment_id
        if experiment in ("E01", "E03"):
            key = [experiment, point.input_tokens]
            if experiment == "E03":
                key.extend((phase, workload_index))
        else:
            key = [experiment, point.to_dict(), index if workload_index is None else [phase, workload_index]]
            if block is not None:
                key.append(block)
        tags = {
            "monitor_run_id": self.monitor.monitor_run_id, "request_index": index,
            "condition": condition, "prefix_tokens": point.prefix_tokens,
            "target_tokens": point.input_tokens, "target_output_tokens": point.output_tokens,
            "sample_kind": self.config.sampling_policy if phase == "measured" else "warmup",
            "sampling_policy": self.config.sampling_policy, "client_concurrency": concurrency,
            "prefix_caching": self.cloud_runtime["prefix_caching"],
        }
        if block is not None:
            tags["sampling_block"] = block
        tags.update(evidence or {})
        identity = {"seed": self.config.seed, "key": key}
        try:
            self.client.gate.check_presend()
            if isinstance(prepared, Exception):
                raise prepared
            if self.matched_workloads is not None:
                prompt, matched_id, fingerprint = self.matched_workloads.prompt(
                    self.config.experiment_id, point, phase, block, concurrency, workload_index, self._token_ids)
                tags["prompt_token_ids_sha256"] = fingerprint
            elif prepared is None:
                prompt = self.workloads.build_prompt_for_tokens(
                    point.input_tokens, lambda messages: len(self._token_ids(messages)), self.config.token_tolerance,
                    key=key, cold=point.cache_condition == "cold",
                )
            else:
                prompt = prepared
            tags.update(target_tokens=prompt.target_tokens, calibrated_tokens=prompt.calibrated_tokens)
            headroom = self.cloud_runtime["max_model_len"] - prompt.calibrated_tokens - point.output_tokens
            tags["context_headroom_tokens"] = headroom
            if headroom < 0:
                raise ConfigError("actual tokenized prompt plus output budget exceeds engine context")
            extra = {"continuous_usage_stats": self.config.continuous_usage_stats}
            if cache_salt is not None:
                extra["cache_salt"] = cache_salt
            spec = RequestSpec(
                self.run_id, request_id, self.config.experiment_id,
                matched_id if self.matched_workloads is not None else
                workload_id(identity | {"messages": prompt.messages}),
                self.config.engine, self.config.model, prompt.messages, self.config.stream, point.output_tokens,
                point.output_tokens if self.config.force_output_tokens else None,
                self.config.force_output_tokens, self.config.temperature, self.config.seed,
                self.config.timeouts, phase, point.cache_condition, tags,
                extra,
            )
            return spec, RequestResult.from_spec(spec)
        except _REQUEST_ERRORS as exc:
            draft = RequestResult(self.run_id, request_id, experiment, workload_id(identity),
                                  self.config.engine, self.config.model, phase, point.cache_condition, tags)
            record_failure(draft, exc)
            return None, draft

    def _run_request(self, point, phase, condition, **options):
        spec, result = self._prepare_request(point, phase, condition, **options)
        before = after = None
        before_reason = after_reason = None
        qualified = self.cache_workloads is not None
        take_metrics = qualified or (phase == "measured" and self.config.engine in ("vllm", "fixture"))
        post_refusal = changes = None
        try:
            if spec is not None:
                if take_metrics:
                    before, before_reason = self._prom_snapshot()
                result = self.client.run(spec)
        except _REQUEST_ERRORS as exc:
            record_failure(result, exc)

        if take_metrics:
            if result.error_class not in _CANCELLED and result.t0_ns is not None:
                try:
                    if qualified:
                        after, after_reason = self._qualified_cache_snapshot(before, result)
                    else:
                        after, after_reason = self._prom_snapshot()
                except (GateRefused, RequestFailure) as exc:
                    post_refusal = after_reason = str(exc)
                    result.gate_evidence["post_inference_refusal"] = after_reason
                except KeyboardInterrupt:
                    self.client.gate.interrupted.set()
                    after_reason = post_refusal = "cloud run interrupted after inference"
            if after_reason is None and after is None:
                after_reason = "request_not_sent_or_gate_cancelled"
            changes = engine_metrics.delta(before or {}, after or {}, engine_metrics.NAMES)
            record = {
                "run_id": self.run_id, "request_id": result.request_id, "monitor_run_id": self.monitor.monitor_run_id,
                "before": _snapshot_rows(before), "after": _snapshot_rows(after), "delta": changes,
                "before_unavailable": before_reason, "after_unavailable": after_reason,
            }
            self.run_dir.write_engine_metrics(record)

        self._write_result(point, condition, result, changes)
        self._check_result(result)
        if post_refusal is not None:
            raise GateRefused(post_refusal)
        return result

    def _write_result(self, point, condition, result, changes=None):
        self._verify_token_counts(result)
        if point.cache_condition and changes is not None and self.cache_workloads is None:
            self._cache_evidence(result, changes)
        self.run_dir.write_request(result)
        self._groups.setdefault((point, condition, result.tags.get("sampling_block")), []).append(result)

    def _qualified_cache_snapshot(self, before, result):
        tags = result.tags
        for attempt in range(11):
            after, reason = self._prom_snapshot()
            counts = engine_metrics.cache_request_counts(
                before or {}, after or {}, self.config.engine, tags.get("cache_metric_bootstrap", False))
            valid = (before is not None and after is not None and result.usage is not None
                     and engine_metrics.cache_request_matches(self.config.engine, result.usage.cached_tokens,
                                                               tags["target_tokens"], tags["expected_hit_tokens"], counts))
            if valid or attempt == 10:
                tags.update(observed_cached_tokens=counts[0], observed_cache_query_tokens=counts[1],
                            observed_completed_requests=counts[2], cache_hit_verified=valid)
                return after, reason
            sleep(.1)

    def _check_result(self, result):
        if result.error_class in _CANCELLED:
            raise GateRefused(f"{result.error_class}: {result.error_detail}")
        self._consecutive_errors = 0 if result.error_class == ErrorClass.OK else self._consecutive_errors + 1
        if self._consecutive_errors >= self.config.abort_after_errors:
            raise ConfigError(f"{self._consecutive_errors} consecutive request errors")

    def _cache_evidence(self, result, changes):
        hits_sample, queries_sample = (changes.get(name, {}) for name in (_PREFIX_HITS, _PREFIX_QUERIES))
        hits, queries = hits_sample.get("value"), queries_sample.get("value")
        expected = result.tags.get("expected_hit_tokens")
        paired = "cache_pair_id" in result.tags
        classification = "UNVERIFIED"
        if not paired:
            if result.cache_condition == "cold":
                expected = result.tags["expected_hit_tokens"] = 0
            if result.error_class == ErrorClass.OK and queries != 0:
                classification = classify_cache(hits, queries, expected, self.config.block_size)
        elif result.error_class == ErrorClass.OK and self._cache_config_verified:
            if not self.cloud_runtime["prefix_caching"]:
                if hits == queries == 0:
                    classification = "DISABLED_CONTROL"
            elif result.usage is not None and queries == result.usage.prompt_tokens and hits is not None:
                if result.cache_condition == "cold" and 0 <= hits <= expected:
                    classification = "MISS"
                elif result.cache_condition == "warm" and hits == expected:
                    classification = "HIT"
        result.tags.update(cache_classification=classification, prefix_cache_hits_delta=hits,
                           prefix_cache_queries_delta=queries, block_size_assumption=self.config.block_size)
        if result.cache_condition == "cold":
            result.tags["cold_prefix_verified"] = (classification == "MISS" if paired else
                                                   None if classification == "UNVERIFIED" else hits == 0)
        if classification == "UNVERIFIED":
            result.unavailable["cache_classification"] = (
                hits_sample.get("reason") or queries_sample.get("reason") or "insufficient_cache_evidence"
            )

    def _verify_token_counts(self, result):
        for target, deviation, field in (
            ("target_tokens", "input_token_deviation", "prompt_tokens"),
            ("target_output_tokens", "output_token_deviation", "completion_tokens"),
        ):
            count = getattr(result.usage, field) if result.usage is not None else None
            if count is None:
                result.unavailable[deviation] = f"no_engine_{field}"
            else:
                result.tags[deviation] = count - result.tags[target]
        if result.error_class == ErrorClass.OK:
            usage = result.usage
            if (result.http_status != 200 or result.engine_reported.get(f"{result.engine}_final_usage") is not True
                    or usage is None or usage.prompt_tokens != result.tags["calibrated_tokens"]
                    or usage.completion_tokens is None
                    or not 0 < usage.completion_tokens <= result.tags["target_output_tokens"]
                    or (self.config.force_output_tokens and
                        usage.completion_tokens != result.tags["target_output_tokens"])
                    or ((self.config.sampling_policy == "formal" or self.matched_workloads is not None)
                        and result.finish_reason != "length")
                    or result.finish_reason not in ("stop", "length") or not result.content_text):
                result.error_class = ErrorClass.PROTOCOL_ERROR
                result.error_detail = "response lacks valid content, finish reason or matching actual token usage"

    def _concurrent_point(self, point, width, *, block=None):
        condition = f"client-concurrency-{width}"
        self._consecutive_errors = 0
        with ThreadPoolExecutor(max_workers=width) as executor:
            for phase, count in (("warmup", self.config.warmups), ("measured", self.config.measured)):
                prepared = []
                for index in range(count):
                    spec, draft = self._prepare_request(point, phase, condition, concurrency=width,
                                                        workload_index=index, block=block)
                    if spec is None:
                        self._write_result(point, condition, draft)
                        self._check_result(draft)
                        raise ConfigError("E04 cannot dispatch an incompletely calibrated workload")
                    prepared.append(spec)
                for offset in range(0, count, width):
                    self.client.gate.check_presend()
                    batch = prepared[offset:offset + width]
                    if hasattr(self.client.transport, "begin_batch"):
                        self.client.transport.begin_batch(len(batch))
                    jobs = []
                    interrupted = False
                    try:
                        for client, spec in zip(self.parallel_clients, batch):
                            jobs.append(executor.submit(client.run, spec))
                        results = [job.result() for job in jobs]
                    except KeyboardInterrupt:
                        self.client.gate.interrupted.set()
                        interrupted = True
                        results = [job.result() for job in jobs]
                    for result in results:
                        self._write_result(point, condition, result)
                    if interrupted:
                        raise KeyboardInterrupt
                    for result in results:
                        self._check_result(result)

    def _check_cloud_cache_config(self):
        if self.config.engine == "sglang":
            readback = self.cloud_runtime["server_readback"]
            self.run_dir.write_engine_metrics({"run_id": self.run_id, "cache_config": readback})
            return
        samples, reason = self._prom_snapshot()
        configs = [dict(labels) for (name, labels), value in (samples or {}).items()
                   if name == "vllm:cache_config_info" and value == 1]
        expected = (str(self.cloud_runtime["prefix_caching"]), str(self.cloud_runtime["block_size"]))
        values = [(labels.get("enable_prefix_caching"), labels.get("block_size")) for labels in configs]
        if any(None not in pair and pair != expected for pair in values):
            raise ConfigError("engine cache settings disagree with the declared E05 arm")
        self._cache_config_verified = bool(values) and all(pair == expected for pair in values)
        self.run_dir.write_engine_metrics({"run_id": self.run_id, "cache_config": configs,
                                           "unavailable": None if self._cache_config_verified
                                           else reason or "missing_cache_config_info"})
        if self.config.sampling_policy == "formal" and not self._cache_config_verified:
            raise ConfigError("formal E05 requires observed cache configuration and block size before dispatch")

    def _qualified_cache_sweep(self):
        points = {(p.prefix_tokens, p.cache_condition): p for p in self.config.points}

        def request(pair, side, phase, salt, hit, *, bootstrap=False):
            length = pair["prefix_tokens"]
            condition = "cold" if side == 0 else "warm"
            prompt = pair["prompts"][side]
            salt_digest = workload_id(salt)
            return self._run_request(
                points[length, condition], phase, condition, cache_salt=salt,
                prepared=CalibratedPrompt(prompt["messages"], length+64, length+64),
                evidence=dict(cache_pair_id=pair["pair_id"], prompt_token_ids_sha256=prompt["sha256"],
                              suffix_order=pair["suffix_order"], cache_salt_id=salt_digest,
                              cache_metric_bootstrap=bootstrap, expected_hit_tokens=hit))

        for slot in (0, 10):
            pair = self.cache_workloads.pairs[slot]
            salt = pair["salt"] + "-probe"
            for side, namespace, hit in ((0, salt, 0), (1, salt, pair["prefix_tokens"]), (1, salt+"-isolated", 0)):
                probe = request(pair, side, "warmup", namespace, hit, bootstrap=slot == 0 and namespace == salt)
                if probe.error_class != ErrorClass.OK or not probe.tags.get("cache_hit_verified"):
                    raise ConfigError(f"E05 cache qualification failed at {pair['prefix_tokens']} tokens, expected {hit} hits")

        for pair in self.cache_workloads.pairs:
            length = pair["prefix_tokens"]
            report = dict(pair_id=pair["pair_id"], prefix_tokens=length,
                          suffix_order=pair["suffix_order"], valid=False)
            self._cache_pairs.append(report)
            cold = request(pair, 0, "measured", pair["salt"], 0)
            report.update(cold_request_id=cold.request_id, cold_observed_hits=cold.tags.get("observed_cached_tokens"))
            if cold.error_class != ErrorClass.OK or not cold.tags.get("cache_hit_verified"):
                report["reason"] = "E05 cold request or miss verification failed"
                continue
            warm = request(pair, 1, "measured", pair["salt"], length)
            report.update(warm_request_id=warm.request_id, warm_observed_hits=warm.tags.get("observed_cached_tokens"))
            if warm.error_class != ErrorClass.OK or not warm.tags.get("cache_hit_verified"):
                report["reason"] = "E05 warm request or hit verification failed"
                continue
            report.update(valid=True, warm_minus_cold_ms=latency_delta(request_metrics(cold), request_metrics(warm)))

    def _paired_cache_sweep(self):
        previous = []
        points = {(p.prefix_tokens, p.cache_condition): p for p in self.config.points}
        for length in sorted({p.prefix_tokens for p in self.config.points}):
            cold, warm = points[length, "cold"], points[length, "warm"]
            for index in range(self.config.measured):
                key = (length, index)
                observations = {}
                pair = {"pair_id": workload_id([self.config.seed, key]), "prefix_tokens": length,
                        "valid": False, "candidate_counts": observations}
                self._cache_pairs.append(pair)
                common = {"cache_pair_id": pair["pair_id"], "calibration_candidates": observations}

                def prefix_tokenizer(messages):
                    observations["prefix"] = observations.get("prefix", 0) + 1
                    return self._token_ids(messages)

                try:
                    prefix = self.workloads.calibrate_prefix(length, prefix_tokenizer, 0, key=key)
                    (cold_prompt, cold_ids), (warm_prompt, warm_ids) = self.workloads.cache_pair(
                        prefix, cold.suffix_tokens, self._token_ids, key=key, attempts=observations)
                    shared = common_prefix_len(cold_ids, warm_ids)
                    prior = max((common_prefix_len(ids, candidate) for ids in previous
                                 for candidate in (cold_ids, warm_ids)), default=0)
                    if prior >= length:
                        raise ConfigError("E05 intended prefix is not distinct from earlier pairs")
                except _REQUEST_ERRORS as exc:
                    pair["reason"] = str(exc)
                    self._run_request(cold, "measured", "cold", prepared=exc, evidence=common)
                    continue
                block = self.config.block_size
                common.update(calibrated_prefix_tokens=length, shared_token_prefix=shared,
                              shared_prefix_sha256=token_fingerprint(cold_ids[:shared]), distinct_suffix_tokens=True)
                pair.update(shared_token_prefix=shared, aligned_warm_tokens=expected_hit_tokens(shared, block),
                            allowed_prior_tokens=expected_hit_tokens(prior, block), prompt_tokens=len(cold_ids),
                            shared_prefix_sha256=common["shared_prefix_sha256"],
                            cold_prompt_sha256=token_fingerprint(cold_ids), warm_prompt_sha256=token_fingerprint(warm_ids),
                            cold_suffix_sha256=token_fingerprint(cold_ids[length:]),
                            warm_suffix_sha256=token_fingerprint(warm_ids[length:]))
                evidence = common | {"expected_hit_tokens": pair["allowed_prior_tokens"]}
                first = self._run_request(cold, "measured", "cold", prepared=cold_prompt, evidence=evidence)
                if first.t0_ns is not None:
                    previous.append(cold_ids)
                if first.error_class != ErrorClass.OK:
                    pair["reason"] = "cold request failed"
                    continue
                evidence = common | {"expected_hit_tokens": pair["aligned_warm_tokens"]}
                second = self._run_request(warm, "measured", "warm", prepared=warm_prompt, evidence=evidence)
                if second.t0_ns is not None:
                    previous.append(warm_ids)
                expected = ("MISS", "HIT") if self.cloud_runtime["prefix_caching"] else ("DISABLED_CONTROL",) * 2
                observed = tuple(result.tags.get("cache_classification") for result in (first, second))
                pair.update(cold_request_id=first.request_id, warm_request_id=second.request_id,
                            cold_evidence=observed[0], warm_evidence=observed[1], valid=observed == expected)
                pair["counter_deltas"] = {
                    result.cache_condition: {kind: result.tags.get(f"prefix_cache_{kind}_delta")
                                             for kind in ("hits", "queries")}
                    for result in (first, second)
                }
                if pair["valid"]:
                    pair["warm_minus_cold_ms"] = latency_delta(request_metrics(first), request_metrics(second))
                else:
                    pair["reason"] = "cache counter evidence or warm request incomplete"

    def _concurrencies(self):
        blocks = range(1, self.config.blocks + 1) if self.config.sampling_policy == "formal" else (None,)
        for block in blocks:
            for width in block_order(self.config, block):
                yield block, width

    def _sweep(self):
        if self.config.experiment_id == "E05":
            return self._qualified_cache_sweep() if self.cache_workloads is not None else self._paired_cache_sweep()
        for point in self.config.points:
            if self.config.experiment_id == "E04":
                for block, width in self._concurrencies():
                    self._concurrent_point(point, width, block=block)
                continue
            condition = point.cache_condition or "default"
            paired_output = self.matched_workloads is not None or self.config.experiment_id == "E03"
            for phase, count in (("warmup", self.config.warmups), ("measured", self.config.measured)):
                for index in range(count):
                    if self.config.lifecycle_driven:
                        condition = "first-request" if index == 0 else "steady-state"
                    self._run_request(point, phase, condition, workload_index=index if paired_output else None)

    def _manifest(self):
        workload = self.config.to_dict()
        manifest = {
            "schema": "inferencelab.run/v1", "run_id": self.run_id, "data_origin": self.data_origin,
            **{k: workload[k] for k in ("experiment_id", "config_sha256", "engine", "model",
                                       "model_revision", "image_digest")},
            "git_head": self.monitor.git_head, "host_notes": self.monitor.host_notes,
            "started_utc": utc_now(), "ended_utc": None, "status": "running", "abort_reason": None,
            "monitor_dir": None, "monitor_run_id": self.monitor.monitor_run_id,
            "execution_mode": self.client.gate.mode, "sampling_policy": self.config.sampling_policy,
            "runtime": self.cloud_runtime,
            "workload": workload, "deadline_utc": self.client.gate.deadline_utc,
            "stop_file": str(self.client.gate.stop_file), "metric_definition": "client-arrival-v2",
        }
        if self.matched_workloads is not None:
            manifest["matched_workloads"] = self.matched_workloads.evidence
        if self.cache_workloads is not None:
            manifest["cache_workloads_sha256"] = self.cache_workloads.sha256
        if self.config.sampling_policy == "formal":
            manifest["generation"] = {
                **{k: workload[k] for k in ("stream", "temperature", "seed")},
                "chat_template_kwargs": {"enable_thinking": self.config.thinking},
                "stream_options": {"include_usage": True,
                                   "continuous_usage_stats": self.config.continuous_usage_stats},
                "conditions": [
                    {"max_tokens": limit, "min_tokens": limit, "ignore_eos": True}
                    for limit in sorted({point.output_tokens for point in self.config.points})
                ],
            }
        return manifest

    def run(self):
        reason = phases = None
        manifest = self._manifest()
        self.run_dir.write_manifest(manifest)
        try:
            if self.config.experiment_id == "E05":
                self._check_cloud_cache_config()
            if self.config.lifecycle_driven:
                phases = lifecycle_phases(self._load_lifecycle())
                if phases["durations_ms"]["engine_start_to_ready_ms"] is None:
                    raise ConfigError("cloud E01 requires ordered ENGINE_START and READY timestamps")
            self._sweep()
        except KeyboardInterrupt:
            reason = "interrupted by user"
        except Exception as exc:
            reason = str(exc) or type(exc).__name__
        finally:
            self._finalize(manifest, phases, reason)
        return manifest

    def _finalize(self, manifest, phases, reason):
        formal = self.config.sampling_policy == "formal"
        if formal:
            for point in self.config.points:
                if self.config.experiment_id == "E04":
                    for block, width in self._concurrencies():
                        self._groups.setdefault((point, f"client-concurrency-{width}", block), [])
                else:
                    conditions = ("first-request", "steady-state") if self.config.lifecycle_driven else (
                        point.cache_condition or "default",)
                    for condition in conditions:
                        self._groups.setdefault((point, condition, None), [])
        summaries = {}
        planned = {"first-request": 1, "steady-state": self.config.measured - 1}
        for (point, condition, block), results in self._groups.items():
            summary = aggregate_run(results, planned=planned.get(condition, self.config.measured) if formal else None)
            summaries[(point, condition, block)] = (results, summary)
            self.run_dir.write_aggregate(
                {"experiment_id": self.config.experiment_id, "condition": condition,
                 "sampling_block": block, **point.to_dict()}, summary,
            )
        manifest.update(ended_utc=utc_now(), status="aborted" if reason else "complete",
                        abort_reason=reason,
                        aggregate=aggregate_run(
                            (result for group in self._groups.values() for result in group),
                            planned=self.config.planned_measured() if formal else None))
        if phases is not None:
            manifest["lifecycle_phases"] = phases
        if self.config.experiment_id == "E05":
            verified = sum(pair["valid"] for pair in self._cache_pairs) == self.config.planned_measured() // 2
            assessment = "REUSE_VERIFIED" if self.cloud_runtime["prefix_caching"] else "DISABLED_CONTROL"
            manifest.update(cache_assessment=assessment if verified and not reason else "INCONCLUSIVE",
                            cache_pairs=self._cache_pairs)
        if formal:
            manifest["formal_analysis"] = formal_analysis(self.config, summaries, self._cache_pairs)
        self.run_dir.write_manifest(manifest)
