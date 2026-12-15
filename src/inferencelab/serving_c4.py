"""Bounded same-Pod C4 experiment. The RunPod supervisor owns engine lifetime."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from random import Random
from statistics import median, quantiles
from time import perf_counter, time
from uuid import uuid4

import httpx

from .engines import tokenize_request
from .schema import ProtocolError
from .serving import CHAT, CONTENT_TYPE, Frames, Settings, media_type, worker_client
from .serving_bench import loopback
from .serving_vllm import MODEL, VllmStream, engine_body, vllm_gateway
from .workload import WorkloadGenerator


def design():
    rng = Random(42)
    result = []
    for concurrency in (1, 2):
        orders = ["ABBA", "ABBA", "BAAB", "BAAB"]
        rng.shuffle(orders)
        for block, order in enumerate(["ABBA", *orders]):
            for period, arm in enumerate(order):
                result.append({"concurrency": concurrency, "block": block, "period": period,
                               "arm": arm, "path": "gateway" if block and arm == "B" else "direct",
                               "count": 4, "warmup": 2})
    return result


def differences(rows):
    """Compare by workload slot within adjacent periods and retain each null difference."""
    groups = {}
    for row in rows:
        if not row["warmup"]:
            key = row["concurrency"], row["block"], row["period"] // 2, row["slot"]
            groups.setdefault(key, {})[row["arm"]] = row
    comparisons = []
    for key, pair in groups.items():
        a, b = (pair.get(arm) for arm in "AB")
        entry = {"key": key, "kind": "null" if key[1] == 0 else "overhead"}
        if a and b and a["validity"] == b["validity"] == "valid" and a["usage"] == b["usage"] and (
                a["prompt_sha256"] == b["prompt_sha256"]):
            entry.update(ttfc_ms=1000 * (b["ttfc"] - a["ttfc"]), e2e_ms=1000 * (b["e2e"] - a["e2e"]))
        comparisons.append(entry)
    summary = []
    for concurrency in (1, 2):
        for metric in ("ttfc_ms", "e2e_ms"):
            controls = [abs(row[metric]) for row in comparisons if row["key"][0] == concurrency
                        and row["kind"] == "null" and metric in row]
            blocks = []
            for block in range(1, 5):
                values = [row[metric] for row in comparisons if row["key"][:2] == (concurrency, block)
                          and metric in row]
                quartiles = quantiles(values, n=4, method="inclusive") if len(values) > 1 else None
                blocks.append({"n": len(values), "median": median(values) if values else None,
                               "iqr": quartiles[2] - quartiles[0] if quartiles else None,
                               "range": [min(values), max(values)] if values else None})
            bound = max(controls) if len(controls) == 8 else None
            medians = [block["median"] for block in blocks if block["n"] == 8]
            clear = bound is not None and len(medians) == 4 and (
                all(value > bound for value in medians) or all(value < -bound for value in medians))
            summary.append({"concurrency": concurrency, "metric": metric, "null_abs_max": bound,
                            "blocks": blocks, "interpretation": "outside_observed_null" if clear else "inconclusive"})
    return {"pairs": comparisons, "summary": summary}


class Study:
    def __init__(self, args):
        self.args = args
        self.settings = Settings(model=MODEL, total=40, connect=3, first_content=25, stall=12, write=3)
        self.traces = []
        self.args.out.mkdir()

    def remaining(self):
        if self.args.stop_file.exists() or int(time()) >= self.args.deadline:
            raise TimeoutError("workload cutoff reached")
        return self.args.deadline - time()

    def save(self, name, value):
        with (self.args.out / f"{name}.json").open("x", encoding="utf-8") as output:
            json.dump(value, output, indent=2, allow_nan=False)

    def append(self, row):
        with (self.args.out / "requests.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(row, allow_nan=False) + "\n")

    async def workloads(self, client):
        generator = WorkloadGenerator(42)
        # Candidate construction reuses the Phase B seeded vocabulary and calibration.
        # Offline generation is unnecessary here. Attest each prompt with the live pinned tokenizer.
        prompts = []
        for index in range(6):
            count = 245
            for _ in range(12):
                messages = [{"role": "user", "content": generator._words(count, ("c4", index))}]
                path, body = tokenize_request(MODEL, messages)
                reply = await client.post(path, json=body, timeout=min(10, self.remaining()))
                ids = reply.raise_for_status().json()["tokens"]
                if not isinstance(ids, list) or any(type(token) is not int for token in ids):
                    raise ProtocolError("unverified token IDs")
                if abs(len(ids) - 256) <= 4:
                    prompts.append((messages, len(ids), hashlib.sha256(json.dumps(ids).encode()).hexdigest()))
                    break
                count = max(1, count + 256 - len(ids))
            else:
                raise ProtocolError("could not calibrate prompt")
        self.save("workloads", [{"slot": index, "prompt_tokens": count, "prompt_sha256": digest}
                                for index, (_, count, digest) in enumerate(prompts)])
        return prompts

    async def request(self, client, prompt, tags, *, direct, budget=32, probe=None):
        messages, count, digest = prompt
        request_id = uuid4().hex
        row = {**tags, "prompt_sha256": digest, "request_id": request_id if direct else None,
               "client_outcome": "failure", "execution": "unknown", "validity": "invalid",
               "status": None, "usage": None, "ttfc": None, "e2e": None, "sent": False}
        body = {"model": MODEL, "messages": messages, "stream": True, "max_tokens": budget}
        start = row["started_at"] = perf_counter()
        sent = asyncio.Event()

        async def transport_trace(event, _):
            if event == "http11.send_request_headers.complete":
                row["sent"] = True
                sent.set()

        async def read():
            async with client.stream("POST", CHAT, json=engine_body(body) if direct else body,
                                     headers={"x-request-id": request_id, "accept-encoding": "identity"},
                                     extensions={"trace": transport_trace}) as response:
                row["status"] = response.status_code
                if response.status_code == 504:
                    row["client_outcome"] = "timeout"
                if not direct:
                    row["request_id"] = response.headers.get("x-request-id")
                if response.status_code != 200 or media_type(response.headers) != CONTENT_TYPE:
                    return
                stream = VllmStream("chatcmpl-" + str(row["request_id"]), budget)
                frames = Frames(self.settings.max_frame)
                async for chunk in response.aiter_raw():
                    for frame in frames.feed(chunk):
                        if stream.accept(frame) is not None and row["ttfc"] is None:
                            row["ttfc"] = perf_counter() - start
                            if probe == "mid":
                                row["client_outcome"] = "disconnected"
                                return
                        if probe == "race" and stream.finish is not None and not stream.done:
                            row["client_outcome"] = "disconnected"
                            return
                if stream.done and not frames.buffer:
                    row.update(client_outcome="success", execution="completed", usage=stream.counts)
                    if stream.counts["prompt_tokens"] == count:
                        row["validity"] = "valid"

        try:
            async with asyncio.timeout(min(42, self.remaining())):
                if probe == "early":
                    relay = asyncio.create_task(read())
                    send = asyncio.create_task(sent.wait())
                    try:
                        await asyncio.wait((relay, send), return_when=asyncio.FIRST_COMPLETED)
                        if not relay.done():
                            await asyncio.sleep(0.04)
                        if relay.done():
                            await relay
                        else:
                            row["client_outcome"] = "disconnected"
                    finally:
                        for task in (relay, send):
                            if not task.done():
                                task.cancel()
                        await asyncio.gather(relay, send, return_exceptions=True)
                else:
                    await read()
        except TimeoutError:
            row["client_outcome"] = "timeout"
        except (httpx.HTTPError, ProtocolError, UnicodeError):
            pass
        row["ended_at"] = perf_counter()
        row["e2e"] = row["ended_at"] - start
        if probe:
            row["probe"] = probe
            row["validity"] = "diagnostic"
        self.append(row)
        return row

    async def period(self, client, prompts, spec):
        rows = []
        for warmup, count in ((True, spec["warmup"]), (False, spec["count"])):
            for offset in range(0, count, spec["concurrency"]):
                self.remaining()
                batch = await asyncio.gather(*(self.request(
                    client, prompts[4 + slot % 2 if warmup else slot % 4],
                    {**spec, "warmup": warmup, "slot": slot}, direct=spec["path"] == "direct")
                    for slot in range(offset, min(count, offset + spec["concurrency"]))))
                rows.extend(batch)
        measured = [row for row in rows if not row["warmup"]]
        elapsed = max(row["ended_at"] for row in measured) - min(row["started_at"] for row in measured)
        valid = [row for row in measured if row["validity"] == "valid"]
        self.append({"type": "period_summary", **spec, "window_s": elapsed,
                     "valid": len(valid), "sent": sum(row["sent"] for row in measured),
                     "successful_rps": len(valid) / elapsed,
                     "output_tokens_s": sum(row["usage"]["completion_tokens"] for row in valid) / elapsed})
        return rows

    async def run(self):
        args = self.args
        async with worker_client(args.engine) as direct:
            prompts = await self.workloads(direct)
            if args.mode == "direct-probe":
                smoke = await self.request(direct, prompts[0], {"qualification": True}, direct=True, budget=8)
                if smoke["validity"] != "valid":
                    raise RuntimeError("direct SSE and usage qualification failed")
                await self.request(direct, prompts[0], {}, direct=True, probe=args.probe)
                return
            if args.mode == "sweep":
                plan = [{"concurrency": n, "count": 16, "warmup": 2, "path": "direct"} for n in (1, 2, 4, 8)]
                self.save("plan", plan)
                for phase in plan:
                    rows = await self.period(direct, prompts, phase)
                    if any(row["validity"] != "valid" for row in rows):
                        break
                return
            settings = self.settings
            if args.probe == "deadline":
                from dataclasses import replace
                settings = replace(settings, total=0.5)
            app = vllm_gateway(args.engine, settings, args.generation, 1 if args.probe else 2, self.traces.append)
            try:
                async with loopback(app) as url, worker_client(url) as proxy:
                    if args.mode == "gateway-probe":
                        await self.request(proxy, prompts[0], {}, direct=False, probe=args.probe)
                        async with asyncio.timeout(min(5, self.remaining())):
                            while not self.traces:
                                await asyncio.sleep(0.01)
                        core = app.state.gateway.core
                        counts = core.counts
                        if not self.traces[0].get("execution_completed_at") and self.traces[0]["dispatched_at"] is not None:
                            if counts != (0, 0, 1):
                                raise RuntimeError("unconfirmed execution escaped quarantine")
                            canary = await self.request(proxy, prompts[1], {"canary": True}, direct=False)
                            if canary["status"] != 503:
                                raise RuntimeError("canary reached quarantined worker")
                        trace = self.traces[0]
                        self.save("capacity", {"available_active_isolated": counts,
                                              "client_outcome": trace["outcome"],
                                              "execution": "completed" if trace.get("execution_completed_at") else
                                              ("quarantined" if counts[2] else "unknown")})
                    else:
                        plan = design()
                        self.save("plan", plan)
                        rows = []
                        for period in plan:
                            client = direct if period["path"] == "direct" else proxy
                            rows.extend(await self.period(client, prompts, period))
                            if app.state.gateway.core.counts[2]:
                                break
                        self.save("comparison", differences(rows) | {"planned": 160, "recorded": sum(
                            not row["warmup"] for row in rows)})
                        if sum(not row["warmup"] and row["validity"] == "valid" for row in rows) != 160:
                            raise RuntimeError("incomplete matched comparison")
            finally:
                self.save("gateway-traces", self.traces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("measure", "direct-probe", "gateway-probe", "sweep"))
    parser.add_argument("--probe", choices=("early", "mid", "race", "deadline"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--generation", required=True)
    parser.add_argument("--engine", default="http://127.0.0.1:8000")
    parser.add_argument("--deadline", type=int, required=True)
    parser.add_argument("--stop-file", type=Path, required=True)
    args = parser.parse_args()
    if (args.mode.endswith("-probe") != bool(args.probe) or
            args.mode == "direct-probe" and args.probe == "deadline"):
        parser.error("invalid mode and probe pairing")
    asyncio.run(Study(args).run())


if __name__ == "__main__":
    main()
