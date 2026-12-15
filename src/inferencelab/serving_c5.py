"""Matched two-replica routing experiment on the pinned C4 SSE protocol."""

import asyncio
import hashlib
import json
from collections import Counter
from contextlib import AsyncExitStack, asynccontextmanager
from math import ceil
from random import Random
from statistics import median
from time import perf_counter
from uuid import uuid4

import httpx

from .engines import decode_object, tokenize_request
from .schema import ProtocolError
from .serving import CHAT, CONTENT_TYPE, Frames, Settings, media_type, worker_client
from .serving_bench import loopback
from .serving_core import Control, POLICIES
from .serving_study import _normalize, propose_slo, summarize, workload
from .serving_vllm import MODEL, VllmStream, engine_body, VllmGateway
from .workload import WorkloadGenerator


SETTINGS = Settings(model=MODEL, total=40, connect=3, first_content=25, stall=12, write=3)
VERSION = "0.32.0+cu129"
LAUNCH_SLACK = 0.10


class ReplicaGateway(VllmGateway):
    def __init__(self, replicas, policy, prompt_counts, weights, trace, observe_state=None):
        super().__init__(None, SETTINGS, None, 2, trace)
        self.replicas = replicas
        self.core = Control({name: 2 for name in replicas}, model=MODEL, version=VERSION,
                            queue_limit=8, queue_timeout=0.5, policy=policy)
        self.prompt_counts = prompt_counts
        self.weights = weights
        self.observe_state = observe_state

    @asynccontextmanager
    async def lifespan(self, app):
        async with AsyncExitStack() as stack:
            for name, replica in self.replicas.items():
                self.clients[name] = await stack.enter_async_context(worker_client(replica.url))
                await self.qualify(name)
            try:
                yield
            finally:
                await asyncio.gather(*self.cancels)

    async def qualify(self, name):
        client = self.clients[name]
        replica = self.replicas[name]
        proof = replica.require_ready()
        async with asyncio.timeout(self.settings.connect):
            (await client.get("/health")).raise_for_status()
            models = (await client.get("/v1/models")).raise_for_status().json()["data"]
            version = (await client.get("/version")).raise_for_status().json()["version"]
        # The supervisor independently checks the exact installed wheel version.
        if [model["id"] for model in models] != [MODEL] or version not in (VERSION, VERSION.split("+")[0]):
            raise ProtocolError("replica model or version mismatch")
        if replica is not self.replicas[name] or replica.require_ready() != proof:
            raise RuntimeError("replica identity changed during admission")
        if not self.apply(self.core.qualify, replica.generation, uuid4().hex,
                          worker_id=name, model=MODEL, version=VERSION):
            raise RuntimeError("replica generation cannot be admitted")

    async def respond(self, body, request, reply, timing):
        if self.core.policy == "token-aware":
            parsed = decode_object(body)
            key = prompt_key(parsed["messages"])
            # The benchmark uses freshly attested prompt counts. For unknown input,
            # use a bounded byte proxy. Keep all budget charged until completion proof.
            count = self.prompt_counts.get(key)
            if count is None:
                count = len(key.encode("utf-8"))
            prefill, decode = self.weights
            request.estimated_work = prefill * count + decode * parsed["max_tokens"]
        await super().respond(body, request, reply, timing)

    def app(self):
        from starlette.applications import Starlette
        from starlette.routing import Route
        return Starlette(routes=[Route(CHAT, self, methods=["POST"])], lifespan=self.lifespan)


def prompt_key(messages):
    return json.dumps(messages, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


async def attest(clients, seed, n):
    generator = WorkloadGenerator(seed)
    prompts = []
    for index in range(n):
        words = 245
        for _ in range(12):
            messages = [{"role": "user", "content": generator._words(words, ("c5", index))}]
            path, payload = tokenize_request(MODEL, messages)
            tokens = [(await client.post(path, json=payload, timeout=10)).raise_for_status().json()["tokens"]
                      for client in clients]
            if (not tokens[0] or any(type(token) is not int for token in tokens[0]) or tokens[0] != tokens[1]):
                raise ProtocolError("replica tokenizer attestations disagree")
            count = len(tokens[0])
            if abs(count - 256) <= 4:
                digest = hashlib.sha256(json.dumps(tokens[0]).encode()).hexdigest()
                prompts.append((messages, count, digest))
                break
            words = max(1, words + 256 - count)
        else:
            raise RuntimeError("could not qualify a 256-token prompt")
    return prompts


async def arrival(client, prompt, budget, index, planned, *, direct=False, disconnect=False,
                  cache_salt=None, cache_detail=False):
    messages, count, digest = prompt
    row = dict(arrival=index, planned_at=planned, launched_at=None, sent_at=None, first_content_at=None,
               ended_at=None, status=None, request_id=uuid4().hex if direct else None, result="missed",
               execution="unknown", validity="invalid", usage=None, prompt_sha256=digest, budget=budget)
    await asyncio.sleep(max(0, planned - perf_counter()))
    if perf_counter() - planned > LAUNCH_SLACK:
        return row
    row.update(launched_at=perf_counter(), result="error")
    body = {"model": MODEL, "messages": messages, "stream": True, "max_tokens": budget}
    if cache_salt is not None and not direct:
        raise ValueError("only direct qualification supplies a client-side cache salt")
    outbound = engine_body(body) if direct else body
    if cache_salt is not None:
        outbound["cache_salt"] = cache_salt

    async def trace(event, _):
        if event == "http11.send_request_body.complete":
            row["sent_at"] = perf_counter()

    try:
        async with asyncio.timeout(SETTINGS.total + SETTINGS.write):
            async with client.stream("POST", CHAT, json=outbound,
                                     headers={"x-request-id": row["request_id"] or "",
                                              "accept-encoding": "identity"},
                                     extensions={"trace": trace}) as response:
                row["status"] = response.status_code
                if not direct:
                    row["request_id"] = response.headers.get("x-request-id")
                if response.status_code != 200 or media_type(response.headers) != CONTENT_TYPE:
                    return row
                stream = VllmStream(f"chatcmpl-{row['request_id']}", budget, cache_detail=cache_detail)
                frames = Frames(SETTINGS.max_frame)
                async for chunk in response.aiter_raw():
                    for frame in frames.feed(chunk):
                        if stream.accept(frame) is not None and row["first_content_at"] is None:
                            row["first_content_at"] = perf_counter()
                            if disconnect:
                                row.update(result="disconnected", validity="diagnostic")
                                return row
                if stream.done and not frames.buffer:
                    row.update(execution="completed", usage=stream.counts)
                    if stream.counts["prompt_tokens"] == count:
                        row.update(result="success", validity="valid")
    except (TimeoutError, httpx.HTTPError, ProtocolError, UnicodeError):
        pass
    finally:
        row["ended_at"] = perf_counter()
    return row


def holdout_plans(capacity, seed):
    rng = Random(seed)
    policies = list(POLICIES)
    rng.shuffle(policies)
    for scenario, phases in (
        ("homogeneous", (("low", 8, .50), ("steady", 12, .85))),
        ("decode-imbalance", (("steady", 12, .85),)),
        ("overload-recovery", (("near_capacity", 8, 1.10), ("overload", 10, 1.30), ("recovery", 10, .50))),
    ):
        for block in range(3):
            plan = workload(scenario, "holdout", *((name, duration, capacity * fraction)
                            for name, duration, fraction in phases), repetition=block, warmup_rate=.5 * capacity)
            # Cluster the long requests in arrival order. Same stream for all arms.
            plan["budgets"] = [128 if scenario != "homogeneous" and (i + block) % 15 < 3 else 32
                               for i in range(len(plan["offsets_s"]))]
            plan["prompt_slots"] = [rng.randrange(6) for _ in plan["budgets"]]
            ordered = policies[block:] + policies[:block]
            null = list(ordered)
            null.insert(rng.randrange(4), "least-occupancy")
            yield plan, null


async def run_period(replicas, policy, plan, prompts, counts, weights, slo, *,
                     gateway_factory=ReplicaGateway, cache_detail=False):
    traces, states = [], []

    def observe(state):
        states.append(state | {"replicas": {name: gateway.core.worker_counts(name) for name in replicas}})

    gateway = gateway_factory(replicas, policy, counts, weights, traces.append, observe)
    async with loopback(gateway.app()) as url, worker_client(url) as client:
        origin = perf_counter() + 0.10
        rows = await asyncio.gather(*(arrival(client, prompts[slot], budget, i, origin + offset,
                                              cache_detail=cache_detail)
                                      for i, (offset, slot, budget) in enumerate(zip(
                                          plan["offsets_s"], plan["prompt_slots"], plan["budgets"], strict=True))))
        async with asyncio.timeout(5):
            while gateway.relays or gateway.core.queue:
                await asyncio.sleep(.01)
        await asyncio.sleep(max(0, origin + plan["windows"][-1]["end_s"] - perf_counter()))
        residue = gateway.core.counts
    by_id = {row["request_id"]: row for row in traces}
    for row in rows:
        trace = by_id.get(row["request_id"], {})
        if trace.get("execution_completed_at") is not None:
            row["execution"] = "completed"
        elif trace.get("dispatched_at") is not None:
            row["execution"] = "unknown"
        elif trace:
            row["execution"] = "not-dispatched"
        row["validity"] = ("invalid" if row["result"] == "missed" or not trace or
                           (row["result"] == "success" and row["execution"] != "completed") or
                           (row["result"] != "success" and (row["status"] not in (429, 504) or
                                                           trace.get("dispatched_at") is not None)) else "valid")
    record = dict(plan=plan, policy=policy, requests=[_normalize(row, origin) for row in rows],
                  gateway_traces=[_normalize(row, origin) for row in traces],
                  state_changes=[_normalize(row, origin) for row in states], residue=residue)
    record["summary"] = summarize(record, slo)
    for window in record["summary"]["windows"].values():
        matched = [row for row in record["requests"] if window["start_s"] <= row["planned_at"] < window["end_s"]]
        window["output_tokens_s"] = sum(row["usage"]["completion_tokens"] for row in matched
                                        if row["result"] == "success" and row["ended_at"] < window["end_s"]
                                        ) / (window["end_s"] - window["start_s"])
        for metric, ts in (("ttfc", "first_content_at"), ("e2e", "ended_at")):
            delays = sorted(row[ts] - row["planned_at"] for row in matched if row["result"] == "success")
            window[metric]["p99_ms"] = 1000 * delays[ceil(.99 * len(delays)) - 1] if delays else None
        window["replica_dispatches"] = dict(Counter(by_id[row["request_id"]]["worker_id"] for row in matched
                                                   if by_id.get(row["request_id"], {}).get("worker_id")))
        window["replica_planned_output_tokens"] = dict(
            (name, sum(row["budget"] for row in matched
                       if by_id.get(row["request_id"], {}).get("worker_id") == name)) for name in replicas)
        window["success_by_budget"] = {budget: dict(planned=sum(row["budget"] == budget for row in matched),
                                                   succeeded=sum(row["budget"] == budget and row["result"] == "success"
                                                                 for row in matched)) for budget in (32, 128)}
        changes = [row for row in record["state_changes"] if row["changed_at"] < window["end_s"]]
        prior = [row for row in changes if row["changed_at"] < window["start_s"]]
        changes = prior[-1:] + [row for row in changes if row["changed_at"] >= window["start_s"]]
        window["replica_peaks"] = {name: {"active": max((row["replicas"][name][1] for row in changes), default=0),
                                         "isolated": max((row["replicas"][name][2] for row in changes), default=0)}
                                   for name in replicas}
    record["valid"] = residue == (4, 0, 0) and all(row["validity"] == "valid" for row in rows)
    return record


async def calibrate(replicas, clients, prompts, counts):
    samples = []
    for name, client in zip(replicas, clients, strict=True):
        for budget in (32, 128):
            for i in range(4):
                samples.append(await arrival(client, prompts[i], budget, len(samples), perf_counter(),
                                             direct=True))
                samples[-1]["worker_id"] = name
    if any(row["result"] != "success" for row in samples):
        raise RuntimeError("direct qualification failed")
    prompt_by_digest = {p[2]: p[1] for p in prompts}
    weights = (max(1, round(1e6 * median((r["first_content_at"] - r["launched_at"]) /
                                         prompt_by_digest[r["prompt_sha256"]] for r in samples))),
               max(1, round(1e6 * median((r["ended_at"] - r["first_content_at"]) /
                                         (r["budget"] - 1) for r in samples))))

    async def direct_capacity(client):
        rows = []
        for batch in range(8):
            budget = 128 if batch in (2, 6) else 32
            rows.extend(await asyncio.gather(*(arrival(client, prompts[i], budget, batch * 2 + i,
                                                       perf_counter(), direct=True) for i in range(2))))
        return rows

    start = perf_counter()
    groups = await asyncio.gather(*(direct_capacity(client) for client in clients))
    elapsed = perf_counter() - start
    if any(row["result"] != "success" for group in groups for row in group):
        raise RuntimeError("direct capacity calibration failed")
    capacity = sum(map(len, groups)) / elapsed
    plan = workload("calibration", "calibration", ("steady", 18, min(2, .5 * capacity)), warmup_rate=.5 * capacity)
    plan.update(budgets=[32] * len(plan["offsets_s"]), prompt_slots=[0] * len(plan["offsets_s"]))
    low = await run_period(replicas, "least-occupancy", plan, prompts, counts, weights, None)
    slo = propose_slo(low)
    if not low["valid"] or not slo:
        raise RuntimeError("invalid gateway SLO calibration")
    return dict(samples=samples, aggregate=groups, elapsed=elapsed, capacity=capacity, weights=weights,
                slo=slo, low=low)


def compare(arms, extra_metrics=()):
    baseline = [arm for arm in arms if arm["policy"] == "least-occupancy"]
    if len(baseline) != 2 or not all(arm["valid"] for arm in arms):
        return {"valid": False}
    results = {}
    for window in baseline[0]["summary"]["windows"]:
        if window == "warmup":
            continue
        names = ("slo_goodput_rps_in_window", "successful_rps_in_window", "ttfc_p95_ms", "e2e_p95_ms",
                 *extra_metrics)
        values = []
        for arm in arms:
            w = arm["summary"]["windows"][window]
            values.append((w[names[0]], w[names[1]], w["ttfc"].get("p95_ms"), w["e2e"].get("p95_ms"),
                           *(w[name] for name in extra_metrics)))
        a, b = [values[i] for i, arm in enumerate(arms) if arm["policy"] == "least-occupancy"]
        results[window] = {name: {"null_delta": b[i] - a[i],
                                  "policy_minus_baseline": {arm["policy"]: v[i] - (a[i] + b[i]) / 2
                                                            if v[i] is not None else None
                                                            for arm, v in zip(arms, values, strict=True)
                                                            if arm["policy"] != "least-occupancy"}}
                           for i, name in enumerate(names) if a[i] is not None and b[i] is not None}
    return {"valid": True, "windows": results}


def null_envelopes(blocks, policies=("round-robin", "token-aware")):
    """Report signals only when all three block contrasts clear the observed nulls."""
    summary = {}
    for window in blocks[0]["windows"]:
        metrics = {}
        for metric in blocks[0]["windows"][window]:
            rows = [block["windows"].get(window, {}).get(metric) for block in blocks]
            if any(row is None for row in rows):
                continue
            bound = max(abs(row["null_delta"]) for row in rows)
            metrics[metric] = {"max_abs_null": bound, "policies": {}}
            for policy in policies:
                values = [row["policy_minus_baseline"][policy] for row in rows]
                direction = ("positive" if all(v is not None and v > bound for v in values) else
                             "negative" if all(v is not None and v < -bound for v in values) else "inconclusive")
                metrics[metric]["policies"][policy] = {"block_deltas": values, "direction": direction}
        summary[window] = metrics
    return summary
