import asyncio
import json
from collections import Counter
from contextlib import AsyncExitStack
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from inferencelab import serving_c6 as c6
from inferencelab.serving import CHAT, DONE, sse
from inferencelab.serving_bench import loopback
from inferencelab.serving_c5_run import Replica
from inferencelab.serving_core import Outcome
from inferencelab.serving_vllm import MODEL
from inferencelab.workload import token_fingerprint, workload_id


def test_affinity_respects_live_generation_load_and_expiry():
    def control():
        core = c6.AffinityControl(("a", "b"), c6.AFFINITY, {"scope"})
        for name in core.workers:
            assert core.qualify(f"{name}-old", name, worker_id=name)
        return core

    def reserve(core, key=None, now=0):
        req = core.open(str(core.revision), now, 2)
        req.affinity_key = key
        assert core.admit(req, now) is None
        assert req.ticket
        return req

    def hint(core):
        r = reserve(core)
        t = core.dispatch(r, 0)
        core.remember(t, "scope", 0)
        core.stopped(t)
        assert t.worker_id == "a"
        return t

    core = control()
    old = hint(core)
    tied = reserve(core, "scope", 1)
    assert tied.ticket.worker_id == "a" and tied.affinity_selected
    loaded = reserve(core, "scope", 1)
    assert loaded.ticket.worker_id == "b" and not loaded.affinity_selected
    assert core.dispatch(tied, 1)
    assert core.end(tied, 1, Outcome.DISCONNECTED)
    core.stopped(core.dispatch(loaded, 1))
    fallback = reserve(core, "scope", 1)
    assert fallback.ticket.worker_id == "b" and core.worker_counts("a")[2] == 1
    core.exited("a", old.generation)
    assert core.qualify("a-new", "a-session", worker_id="a")
    assert not core.stopped(old)
    assert not reserve(core, "scope", 1).affinity_selected
    for key, when in (("scope", c6.HINT_SECONDS), ("other-domain", 1), (None, 1)):
        core = control()
        hint(core)
        fallback = reserve(core, key, when)
        assert fallback.ticket.worker_id == "b" and not fallback.affinity_selected


def test_queued_request_rechecks_hint_after_expiry():
    core = c6.AffinityControl(("a", "b"), c6.AFFINITY, {"scope"})
    assert core.qualify("first", "a", worker_id="a")
    assert core.qualify("second", "b", worker_id="b")
    leases = []
    for i in range(4):
        request = core.open(f"occupy-{i}", 0, 40)
        assert core.admit(request, 0) is None
        leases.append(core.dispatch(request, 0))
    assert [lease.worker_id for lease in leases] == ["a", "b", "a", "b"]
    core.remember(leases[1], "scope", 0)
    queued = core.open("queued", 14.9, 2)
    queued.affinity_key = "scope"
    assert core.admit(queued, 14.9) is None and queued.ticket is None
    assert core.stopped(leases[0]) and core.stopped(leases[1])
    assert core.promote(queued, 15.1) is None
    assert queued.ticket.worker_id == "a" and not queued.affinity_selected


def render(messages):
    length, index = map(int, messages[0]["content"].split())
    suffix = int(messages[1]["content"])
    return [100 + length + index] * length + [10 + suffix] * 64


def write_manifest(path):
    pairs = []
    for length in (512, 1024):
        for i in range(10):
            prompts = []
            for j in range(2):
                messages = [{"role": "system", "content": f"{length} {i}"}, {"role": "user", "content": str(j)}]
                prompts.append({"messages": messages, "sha256": token_fingerprint(render(messages))})
            pairs.append({"pair_id": workload_id([42, length, i]), "prefix_tokens": length,
                          "salt": f"{len(pairs):048x}", "suffix_order": "AB" if i % 2 == 0 else "BA",
                          "prompts": prompts})
    path.write_text(json.dumps({"seed": 42, "model_revision": "c1899de289a04d12100db370d81485cdf75e47ca",
                                "pairs": pairs}))


def engine(log, *, omit_usage=False, foreign_id=False, evict=False):
    cached = set()

    async def chat(request):
        body = await request.json()
        assert body["stream_options"]["include_usage"] and body["ignore_eos"]
        ids = render(body["messages"])
        cache_key = (ids[0], body["cache_salt"])
        hits = 1024 if cache_key in cached and not evict else 0
        cached.add(cache_key)
        log.append(hits)
        identity = request.headers["x-request-id"] if not foreign_id else "wrong"
        common = {"id": "chatcmpl-" + identity, "model": MODEL}
        budget = body["max_tokens"]
        usage = {"prompt_tokens": len(ids), "completion_tokens": budget, "total_tokens": len(ids) + budget}
        if not omit_usage:
            usage["prompt_tokens_details"] = {"cached_tokens": hits}

        async def frames():
            yield sse(common | {"choices": [{"index": 0, "delta": {"content": "fixture"},
                                             "finish_reason": "length"}]})
            yield sse(common | {"choices": [], "usage": usage})
            yield DONE

        return StreamingResponse(frames(), media_type="text/event-stream")

    async def tokenize(request):
        return JSONResponse({"tokens": render((await request.json())["messages"])})

    async def health(_):
        return JSONResponse({})

    async def models(_):
        return JSONResponse({"data": [{"id": MODEL}]})

    async def version(_):
        return JSONResponse({"version": c6.VERSION})

    return Starlette(routes=[Route(CHAT, chat, methods=["POST"]), Route("/tokenize", tokenize, methods=["POST"]),
                             Route("/health", health), Route("/v1/models", models), Route("/version", version)])


def test_matched_c6_study_with_attributable_hits(tmp_path, monkeypatch):
    path = tmp_path / "e05-workloads.json"
    write_manifest(path)
    settings = Replica("gpu", 8000, cache_enabled=True).command("/vllm")
    assert "--enable-prefix-caching" in settings and "--enable-prompt-tokens-details" in settings
    assert "--no-enable-prefix-caching" not in settings
    real_workload = c6.workload

    def brief(name, role, *phases, **kwargs):
        windows = [(phase, .3, 16) for phase, *_ in phases]
        return real_workload(name, role, *windows, repetition=kwargs.get("repetition", 0), warmup_rate=1)

    monkeypatch.setattr(c6, "workload", brief)

    async def exercise():
        logs = [[], []]
        async with AsyncExitStack() as stack:
            replicas = {}
            for i, log in enumerate(logs):
                url = await stack.enter_async_context(loopback(engine(log)))
                replicas[str(i)] = SimpleNamespace(url=url, generation=str(i), require_ready=lambda: True)
            results = {}
            supervisor = SimpleNamespace(replicas=replicas, args=SimpleNamespace(cache_workloads=path),
                                         check=lambda _: None, save=results.__setitem__)
            assert await c6.measure_cache(supervisor) == 6
        assert [r["usage"]["cached_tokens"] for r in results["cache-qualification"]["replica_requests"]] == [
            0, 1024, 0, 0, 1024, 0]
        assert Counter(arm for block in results["schedule"] for arm in block["order"]) == {
            c6.AFFINITY: 6, c6.BASELINE: 12}
        blocks = {}
        for key, arm in results.items():
            if "-arm-" in key:
                assert arm["valid"] and arm["residue"] == (4, 0, 0)
                assert arm["summary"]["windows"]["steady"]["verified_usage"] == 5
                blocks.setdefault(key.split("-arm-")[0], []).append(arm)
        for arms in blocks.values():
            assert len({arm["cache_domain"] for arm in arms}) == 3
            assert all(arm["plan"] == arms[0]["plan"] for arm in arms)
            assert len({tuple(r["prompt_sha256"] for r in arm["requests"]) for arm in arms}) == 1
        assert set(results["comparisons"]["scenarios"]) == {"uniform", "hot-skew"}

    asyncio.run(exercise())


@pytest.mark.parametrize("foreign", [False, True])
def test_missing_or_unattributed_usage_is_never_cache_evidence(foreign):
    async def exercise():
        messages = [{"role": "system", "content": "1024 0"}, {"role": "user", "content": "0"}]
        prompt = (messages, 1088, token_fingerprint(render(messages)))
        async with AsyncExitStack() as stack:
            url = await stack.enter_async_context(loopback(engine([], omit_usage=True, foreign_id=foreign)))
            replicas = {name: SimpleNamespace(url=url, generation=name, require_ready=lambda: True)
                        for name in ("a", "b")}
            plan = c6.workload("fixture", "holdout", ("steady", .1, 10), warmup_rate=1)
            plan["prompt_slots"] = [0, 0]
            plan["budgets"] = [32, 32]
            result = await c6.cache_period(replicas, c6.AFFINITY, plan, [(prompt, "prefix")], None)
        assert not result["valid"]
        assert result["summary"]["windows"]["steady"]["verified_usage"] == 0
        assert result["residue"][2] == (2 if foreign else 0)

    asyncio.run(exercise())


def test_selected_hint_can_still_observe_an_engine_miss():
    async def exercise():
        prompts = []
        for i in range(2):
            messages = [{"role": "system", "content": "1024 0"}, {"role": "user", "content": str(i)}]
            prompts.append(((messages, 1088, token_fingerprint(render(messages))), "prefix"))
        async with AsyncExitStack() as stack:
            replicas = {}
            for name in ("a", "b"):
                url = await stack.enter_async_context(loopback(engine([], evict=True)))
                replicas[name] = SimpleNamespace(url=url, generation=name, require_ready=lambda: True)
            plan = c6.workload("fixture", "holdout", ("steady", .2, 10), warmup_rate=1)
            plan.update(prompt_slots=[0, 1, 0], budgets=[32, 32, 32])
            result = await c6.cache_period(replicas, c6.AFFINITY, plan, prompts, None)
        observed = result["summary"]["windows"]["steady"]
        assert result["valid"] and observed["verified_usage"] == 2
        assert observed["affinity_successes_without_prefix"] == observed["affinity_successes"] == 2
        assert observed["prefix_hit_rate"] == 0

    asyncio.run(exercise())
