"""Compare cache-on Least Occupancy with affinity limited by replica load."""

import asyncio
import hashlib
from contextlib import AsyncExitStack
from random import Random
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

from .engines import decode_object, tokenize_request
from .serving import CHAT, worker_client
from .serving_bench import distribution
from .serving_c5 import (VERSION, ReplicaGateway, arrival, compare, null_envelopes,
                         prompt_key, run_period)
from .serving_core import Control
from .serving_study import propose_slo, workload
from .serving_vllm import MODEL, REVISION, VllmStream, engine_body
from .workload import CacheWorkloads, token_fingerprint

BASELINE = "least-occupancy"
AFFINITY = "prefix-affinity"
HINT_SECONDS = 15
OUTPUT = 32
PAIR_SEED = 42
METRICS = ("prefix_hit_rate", "queue_p95_ms")


def scope_salt(domain, prefix):
    return hashlib.sha256(f"{domain}/{MODEL}/{REVISION}/{prefix}".encode()).hexdigest()


class AffinityControl(Control):
    def __init__(self, replicas, policy, salts):
        super().__init__({name: 2 for name in replicas}, model=MODEL, version=VERSION,
                         queue_limit=8, queue_timeout=.5)
        if policy not in (BASELINE, AFFINITY):
            raise ValueError("unknown cache policy")
        self.affinity_enabled = policy == AFFINITY
        self.salts = frozenset(salts)
        self.hints = {}

    def remember(self, ticket, salt, now):
        # The caller has validated a complete, attributed stream. This records a hint only.
        if salt in self.salts and self._lease(ticket) is not None:
            self.hints[salt] = (ticket.worker_id, ticket.generation, ticket.session, now + HINT_SECONDS)

    def _choose(self, request, candidates, now):
        fallback = super()._choose(request, candidates, now)
        hint = self.hints.get(request.affinity_key) if self.affinity_enabled else None
        if hint is None:
            return fallback
        name, generation, session, expires = hint
        if now >= expires:
            return fallback
        for choice in candidates:
            if choice[3] == name and choice[0] == fallback[0]:
                worker = self.workers[name]
                if (worker.generation, worker.session) == (generation, session) and not self.isolated(name):
                    request.affinity_selected = True
                    return choice
        return fallback


class CacheGateway(ReplicaGateway):
    def __init__(self, replicas, policy, prompts, domain, trace, observe_state=None):
        super().__init__(replicas, BASELINE, {}, (), trace, observe_state)
        self.known = {prompt_key(prompt[0]): (scope_salt(domain, prefix), prompt[1])
                      for prompt, prefix in prompts}
        self.core = AffinityControl(replicas, policy, (salt for salt, _ in self.known.values()))

    def known_prompt(self, body):
        return self.known.get(prompt_key(body["messages"]), (None, None))

    async def respond(self, body, request, reply, timing):
        request.affinity_key, _ = self.known_prompt(decode_object(body))
        await super().respond(body, request, reply, timing)

    async def relay(self, body, request, reply, timing):
        timing["affinity_selected"] = request.affinity_selected
        await super().relay(body, request, reply, timing)

    def upstream_request(self, client, body, ticket, timeout):
        body = decode_object(body)
        salt, _ = self.known_prompt(body)
        payload = engine_body(body) | {"cache_salt": salt or uuid4().hex}
        return client.build_request("POST", CHAT, json=payload, timeout=timeout,
                                    headers={"x-request-id": ticket.request_id, "accept-encoding": "identity"})

    def stream_for(self, ticket, body):
        body = decode_object(body)
        stream = VllmStream(f"chatcmpl-{ticket.request_id}", body["max_tokens"], cache_detail=True)
        stream.affinity_key, stream.expected_prompt_tokens = self.known_prompt(body)
        return stream

    def complete_execution(self, ticket, timing, stream):
        counts = stream.counts
        timing["cached_tokens"] = counts["cached_tokens"]
        if (counts["cached_tokens"] is not None and counts["prompt_tokens"] == stream.expected_prompt_tokens):
            self.core.remember(ticket, stream.affinity_key, asyncio.get_running_loop().time())
        super().complete_execution(ticket, timing, stream)


async def attest_pairs(path, clients):
    manifest = CacheWorkloads(path, SimpleNamespace(model=MODEL, model_revision=REVISION, seed=PAIR_SEED))
    prompts = []
    # Use the larger qualified prefix only. Keep the Phase B exact rendered-token check.
    pairs = [pair for pair in manifest.pairs if pair["prefix_tokens"] == 1024]
    for client in clients:
        tokens = {}
        for pair in pairs:
            for prompt in pair["prompts"]:
                route, payload = tokenize_request(MODEL, prompt["messages"])
                ids = (await client.post(route, json=payload, timeout=10)).raise_for_status().json()["tokens"]
                if not isinstance(ids, list) or any(type(token) is not int or token < 0 for token in ids):
                    raise RuntimeError("invalid replica tokenizer reply")
                tokens[prompt_key(prompt["messages"])] = ids
        manifest.verify(lambda messages: tokens[prompt_key(messages)], pairs=pairs)
        if not prompts:
            for pair in pairs:
                group = []
                for prompt in pair["prompts"]:
                    ids = tokens[prompt_key(prompt["messages"])]
                    prefix = token_fingerprint(ids[:pair["prefix_tokens"]])
                    group.append(((prompt["messages"], len(ids), prompt["sha256"]), prefix))
                prompts.append(group)
    if len({pair[0][1] for pair in prompts}) != len(prompts):
        raise RuntimeError("prefix family overlap across calibration and holdout")
    return manifest.sha256, prompts


def holdouts(pairs, capacity, seed=6207):
    rng = Random(seed)
    for scenario, families in (("uniform", pairs[2:6]), ("hot-skew", pairs[6:10])):
        affinity_position = list(range(3))
        rng.shuffle(affinity_position)
        for block, position in enumerate(affinity_position):
            plan = workload(scenario, "holdout", ("steady", 16, .85 * capacity), repetition=block,
                            warmup_rate=.45 * capacity)
            plan["budgets"] = [OUTPUT] * len(plan["offsets_s"])
            plan["prompt_slots"] = []
            visits = [0] * len(families)
            for _ in plan["budgets"]:
                group = rng.choices(range(len(families)), weights=(8, 1, 1, 1) if scenario == "hot-skew" else None)[0]
                plan["prompt_slots"].append(2 * group + visits[group] % 2)
                visits[group] += 1
            order = [BASELINE] * 3
            order[position] = AFFINITY
            yield plan, order, [prompt for pair in families for prompt in pair]


async def cache_period(replicas, policy, plan, prompts, slo):
    domain = uuid4().hex

    def factory(replicas, policy, _counts, _weights, trace, observe):
        return CacheGateway(replicas, policy, prompts, domain, trace, observe)

    record = await run_period(replicas, policy, plan, [prompt for prompt, _ in prompts], {}, (), slo,
                              gateway_factory=factory, cache_detail=True)
    record["cache_domain"] = domain
    traces = {row["request_id"]: row for row in record["gateway_traces"]}
    for window in record["summary"]["windows"].values():
        arrivals = [row for row in record["requests"]
                    if window["start_s"] <= row["planned_at"] < window["end_s"]]
        successes = [row for row in arrivals if row["result"] == "success"]
        observed = []
        for row in successes:
            cached = traces.get(row["request_id"], {}).get("cached_tokens")
            if cached is None or cached != row["usage"]["cached_tokens"] or cached % 16:
                record["valid"] = False
                row["cache_evidence"] = "unverified"
                continue
            row["cache_evidence"] = "verified"
            observed.append((row, cached))
        affinity_hits = [cached for row, cached in observed if traces[row["request_id"]]["affinity_selected"]]
        window.update(
            verified_usage=len(observed), cache_hit_requests=sum(value > 0 for _, value in observed),
            cached_tokens=sum(value for _, value in observed),
            prefix_hit_rate=sum(value >= 1024 for _, value in observed) / len(arrivals) if arrivals else None,
            affinity_successes=len(affinity_hits), affinity_successes_without_prefix=sum(v < 1024 for v in affinity_hits),
            queue_p95_ms=distribution(traces.get(row["request_id"], {}).get("queue_wait_s", 0)
                                      for row in arrivals)["p95_ms"],
        )
    return record


async def qualify_cache(clients, pairs):
    rows = []
    for name, client in clients.items():
        (first, prefix), (second, _) = pairs[0]
        salt = scope_salt(uuid4().hex, prefix)
        for prompt, key, expected in ((first, salt, 0), (second, salt, 1024), (second, uuid4().hex, 0)):
            row = await arrival(client, prompt, 8, len(rows), perf_counter(), direct=True, cache_salt=key,
                                cache_detail=True)
            rows.append(row | {"worker": name, "expected_cached_tokens": expected})
            if row["result"] != "success" or row["usage"]["cached_tokens"] != expected:
                raise RuntimeError("cache-on replica failed attributable cold/warm/isolated qualification")
    return rows


async def cold_capacity(clients, calibration):
    async def series(client):
        rows = []
        for _ in range(4):
            rows.extend(await asyncio.gather(*(arrival(client, prompt, OUTPUT, i, perf_counter(), direct=True,
                                                       cache_salt=uuid4().hex, cache_detail=True)
                                               for i, (prompt, _) in enumerate(calibration))))
        return rows

    start = perf_counter()
    groups = await asyncio.gather(*(series(client) for client in clients.values()))
    elapsed = perf_counter() - start
    if any(row["result"] != "success" or row["usage"]["cached_tokens"] != 0 for rows in groups for row in rows):
        raise RuntimeError("invalid cold calibration")
    return sum(map(len, groups)) / elapsed, groups


async def measure_cache(supervisor):
    replicas = supervisor.replicas
    for replica in replicas.values():
        replica.require_ready()
    async with AsyncExitStack() as stack:
        clients = {name: await stack.enter_async_context(worker_client(replica.url))
                   for name, replica in replicas.items()}
        manifest_hash, pairs = await attest_pairs(supervisor.args.cache_workloads, clients.values())
        supervisor.save("cache-qualification", {"manifest_sha256": manifest_hash, "replica_requests":
                                                await qualify_cache(clients, pairs)})
        capacity, direct = await cold_capacity(clients, pairs[1])
    calibration = workload("calibration", "calibration", ("steady", 12, .45 * capacity), warmup_rate=.45 * capacity)
    calibration["budgets"] = [OUTPUT] * len(calibration["offsets_s"])
    calibration["prompt_slots"] = [i % 2 for i in range(len(calibration["budgets"]))]
    low = await cache_period(replicas, BASELINE, calibration, pairs[1], None)
    slo = propose_slo(low)
    supervisor.save("calibration", {"capacity_rps": capacity, "low": low, "direct": direct, "provisional_slo": slo})
    if not low["valid"] or slo is None:
        raise RuntimeError("invalid gateway calibration")
    schedule = list(holdouts(pairs, capacity))
    supervisor.save("schedule", [{"plan": plan, "order": order, "prompts": [p[2] for p, _ in prompts]}
                                 for plan, order, prompts in schedule])
    blocks = {}
    for i, (plan, order, prompts) in enumerate(schedule):
        arms = []
        for j, policy in enumerate(order):
            supervisor.check(plan["windows"][-1]["end_s"] + 50)
            arm = await cache_period(replicas, policy, plan, prompts, slo)
            supervisor.save(f"block-{i}-arm-{j}", arm)
            if not arm["valid"]:
                raise RuntimeError("invalid cache holdout arm")
            arms.append(arm)
        block = compare(arms, METRICS)
        supervisor.save(f"block-{i}-comparison", block)
        blocks.setdefault(plan["name"], []).append(block)
    result = {scenario: null_envelopes(rows, (AFFINITY,)) for scenario, rows in blocks.items()}
    skew = result["hot-skew"]["steady"]
    direction = lambda metric: skew.get(metric, {}).get("policies", {}).get(AFFINITY, {}).get("direction")
    gain = (direction("prefix_hit_rate") == "positive" and direction("ttfc_p95_ms") == "negative" and
            direction("queue_p95_ms") != "positive" and direction("slo_goodput_rps_in_window") != "negative" and
            direction("e2e_p95_ms") != "positive")
    supervisor.save("comparisons", {"scenarios": result, "hot_skew_benefit_supported": gain})
    return len(schedule)
