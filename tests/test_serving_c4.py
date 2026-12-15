import asyncio
import json
from argparse import Namespace
from time import time

import pytest

pytest.importorskip("starlette")
pytest.importorskip("uvicorn")

from starlette.applications import Starlette
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from inferencelab.serving import CHAT, DONE, Settings, sse, worker_client
from inferencelab.serving_bench import loopback
from inferencelab.serving_c4 import Study, design
from inferencelab.serving_vllm import MODEL, vllm_gateway


def fixture(fault=None):
    async def chat(request):
        body = await request.json()
        assert body["stream_options"] == {"include_usage": True}
        assert body["ignore_eos"] and body["min_tokens"] == body["max_tokens"]
        identity = "chatcmpl-" + request.headers["x-request-id"]
        common = {"id": "foreign" if fault == "wrong-id" else identity, "model": MODEL}
        usage = {"prompt_tokens": 256, "completion_tokens": body["max_tokens"],
                 "total_tokens": 256 + body["max_tokens"]}

        async def frames():
            yield sse(common | {"choices": [{"index": 0, "delta": {"role": "assistant"}}]})
            if fault == "early-error":
                yield sse({"error": {"message": "fixture"}})
                yield DONE
                return
            yield sse(common | {"choices": [{"index": 0, "delta": {"content": "fixture"},
                                             "finish_reason": "length" if fault != "hang" else None}]})
            if fault == "hang":
                await asyncio.sleep(5)
            if fault == "late-error":
                yield sse({"error": {"message": "fixture"}})
            else:
                yield sse(common | {"choices": [], "usage": usage})
            yield DONE
            if fault == "duplicate":
                yield DONE

        return StreamingResponse(frames(), media_type="text/event-stream")

    async def health(request):
        return JSONResponse({})

    async def models(request):
        return JSONResponse({"data": [{"id": MODEL}]})

    async def tokenize(request):
        count = len((await request.json())["messages"][0]["content"].split()) + 11
        return JSONResponse({"tokens": list(range(count))})

    return Starlette(routes=[Route(CHAT, chat, methods=["POST"]), Route("/health", health),
                             Route("/v1/models", models), Route("/tokenize", tokenize, methods=["POST"])])


@pytest.mark.parametrize(("fault", "status", "done"), [
    (None, 200, True), ("wrong-id", 502, False), ("early-error", 502, False),
    ("late-error", 200, False), ("duplicate", 200, False), ("hang", 200, False),
])
def test_real_adapter_lease_and_commit(fault, status, done):
    async def exercise():
        async with loopback(fixture(fault)) as engine:
            traces = []
            app = vllm_gateway(engine, Settings(model=MODEL, stall=0.1), "fixture", 1, traces.append)
            async with loopback(app) as url, worker_client(url) as client:
                body = {"model": MODEL, "messages": [{"role": "user", "content": "test"}],
                        "max_tokens": 32, "stream": True}
                result = await client.post(CHAT, json=body)
                assert result.status_code == status
                assert result.content.count(DONE) == int(done)
                if fault:
                    canary = await client.post(CHAT, json=body)
                    assert canary.status_code == 503
                assert app.state.gateway.core.counts == ((1, 0, 0) if done else (0, 0, 1))

    asyncio.run(exercise())


def test_c4_real_http_matched_blocks_and_null(tmp_path):
    async def exercise():
        async with loopback(fixture()) as engine:
            args = Namespace(engine=engine, deadline=int(time())+60, stop_file=tmp_path/"STOP",
                             out=tmp_path/"measure", mode="measure", generation="fixture", probe=None)
            await Study(args).run()
        result = json.loads((args.out/"comparison.json").read_text())
        assert result["planned"] == result["recorded"] == 160
        assert len(result["pairs"]) == 80 and sum(pair["kind"] == "null" for pair in result["pairs"]) == 16
        assert all("ttfc_ms" in pair for pair in result["pairs"])
        assert len(design()) == 40

    asyncio.run(exercise())


def test_c4_probe_and_sweep_use_real_http(tmp_path):
    async def exercise():
        common = dict(deadline=int(time())+60, stop_file=tmp_path/"STOP", generation="fixture")
        async with loopback(fixture()) as engine:
            await Study(Namespace(**common, engine=engine, out=tmp_path/"sweep", mode="sweep", probe=None)).run()
            rows = [json.loads(line) for line in (tmp_path/"sweep/requests.jsonl").read_text().splitlines()]
            assert [row["concurrency"] for row in rows if row.get("type") == "period_summary"] == [1, 2, 4, 8]
            assert sum(row.get("validity") == "valid" for row in rows) == 72
        async with loopback(fixture("hang")) as engine:
            await Study(Namespace(**common, engine=engine, out=tmp_path/"probe", mode="gateway-probe", probe="mid")).run()
        assert json.loads((tmp_path/"probe/capacity.json").read_text())["execution"] == "quarantined"

    asyncio.run(exercise())
