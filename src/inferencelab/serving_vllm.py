"""C4 vLLM protocol for the pinned text-only, forced-length experiment."""

import asyncio
from contextlib import asynccontextmanager
from uuid import uuid4

from starlette.applications import Starlette
from starlette.routing import Route

from .engines import _chat, decode_object
from .schema import ProtocolError
from .serving import CHAT, Gateway, Stream, sse, worker_client
from .serving_core import Control

MODEL = "Qwen/Qwen3-4B"
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"


def engine_body(body):
    budget = body["max_tokens"]
    return _chat(MODEL, body["messages"]) | {
        "stream": True, "temperature": 0, "seed": 42, "max_tokens": budget,
        "min_tokens": budget, "ignore_eos": True, "stream_options": {"include_usage": True},
    }


class VllmStream(Stream):
    def __init__(self, expected_id, budget, *, cache_detail=False):
        super().__init__()
        self.expected_id = expected_id
        self.budget = budget
        self.counts = None
        self.cache_detail = cache_detail

    def accept(self, frame):
        if self.done:
            raise ProtocolError("frame after upstream DONE")
        lines = [line.rstrip("\r") for line in frame.decode("utf-8").split("\n")
                 if line.rstrip("\r") and not line.startswith(":")]
        if not lines:
            return None
        if len(lines) != 1 or not lines[0].startswith("data:"):
            raise ProtocolError("invalid vLLM SSE frame")
        value = lines[0][5:].strip()
        if value == "[DONE]":
            return super().accept(frame)
        data = decode_object(value)
        if "error" in data or data.get("id") != self.expected_id or data.get("model") != MODEL:
            raise ProtocolError("unattributed or failed vLLM stream")
        choices = data.get("choices")
        if choices == []:
            result = super().accept(frame)
            if data["usage"]["completion_tokens"] != self.budget:
                raise ProtocolError("unexpected completion token count")
            self.counts = {key: data["usage"][key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
            if self.cache_detail:
                cached = (data["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
                self.counts["cached_tokens"] = cached if type(cached) is int and (
                    0 <= cached <= self.counts["prompt_tokens"]) else None
            return result
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise ProtocolError("invalid vLLM choice")
        choice = choices[0]
        delta = choice.get("delta")
        if (choice.get("index") != 0 or not isinstance(delta, dict) or
                set(delta) - {"content", "role"} or self.finish is not None or data.get("usage") is not None):
            raise ProtocolError("unexpected vLLM choice fields")
        common = {"id": self.expected_id, "model": MODEL, "object": "chat.completion.chunk"}
        content = delta.get("content")
        output = None
        if content is not None:
            if not isinstance(content, str):
                raise ProtocolError("invalid text content")
            if content:
                output = super().accept(sse(common | {"choices": [{"index": 0, "delta": {"content": content}}]}))
        finish = choice.get("finish_reason")
        if finish is not None:
            if finish != "length":
                raise ProtocolError("unexpected vLLM finish reason")
            super().accept(sse(common | {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}))
        return output


class VllmGateway(Gateway):
    release_on_done = False

    def __init__(self, url, settings, generation, slots, trace):
        super().__init__(url, settings, trace)
        self.generation = generation
        self.slots = slots

    @asynccontextmanager
    async def lifespan(self, app):
        # The Pod supervisor owns one engine process group per invocation.
        async with worker_client(self.url) as client:
            self.clients["default"] = client
            async with asyncio.timeout(self.settings.connect):
                (await client.get("/health")).raise_for_status()
                models = (await client.get("/v1/models")).raise_for_status().json()["data"]
            if [model["id"] for model in models] != [MODEL]:
                raise ProtocolError("unexpected vLLM model identity")
            self.core = Control({"default": self.slots}, model=MODEL)
            self.core.qualify(self.generation, uuid4().hex)
            try:
                yield
            finally:
                await asyncio.gather(*self.cancels)

    def upstream_request(self, client, body, ticket, timeout):
        return client.build_request("POST", CHAT, json=engine_body(decode_object(body)), timeout=timeout,
                                    headers={"x-request-id": ticket.request_id, "accept-encoding": "identity"})

    def matches(self, headers, ticket):
        # Native vLLM does not speak the mock lease protocol. Check the SSE ID instead.
        return True

    def stream_for(self, ticket, body):
        return VllmStream(f"chatcmpl-{ticket.request_id}", decode_object(body)["max_tokens"])

    async def cancel(self, ticket):
        # Closing the upstream stream requests cancellation. Only a validated complete
        # stream settles this generation. The supervisor verifies exit before restart.
        return None


def vllm_gateway(url, settings, generation, slots, trace):
    gateway = VllmGateway(url, settings, generation, slots, trace)
    app = Starlette(routes=[Route(CHAT, gateway, methods=["POST"])], lifespan=gateway.lifespan)
    app.state.gateway = gateway
    return app
