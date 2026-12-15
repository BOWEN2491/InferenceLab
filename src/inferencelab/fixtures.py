"""Socket-free synthetic engine fixtures. Timing and counters are simulated."""

import hashlib
import json
from dataclasses import dataclass
from itertools import takewhile
from threading import Barrier

from .http import FakeClock


@dataclass(frozen=True)
class FixtureOptions:
    header_s: float = 0.002
    line_s: float = 0.001
    chunk_tokens: int = 4
    role_only: bool = True
    reasoning: bool = False
    missing_usage: bool = False
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    terminal: bool = True
    error: str | None = None
    http_status: int = 200
    cache_behavior: str = "normal"  # normal, miss, reset, missing


class FixtureTransport:
    is_mock = True

    def __init__(self, clock=None, *, block_size=16, options=None):
        self.clock = clock if clock is not None else FakeClock()
        self.options = options if options is not None else FixtureOptions()
        self.block_size = block_size
        self.hits = self.queries = self.prompt = self.generated = 0
        if self.options.cache_behavior == "reset":
            self.hits = block_size
        self._cache = set()
        self.batch = None

    @staticmethod
    def tokenize(messages):
        ids = [1]
        for message in messages:
            ids.append({"system": 2, "user": 3, "assistant": 4}.get(message["role"], 5))
            ids.extend(10 + int.from_bytes(hashlib.sha256(word.encode("utf-8")).digest()[:4], "big")
                       for word in message["content"].split())
            ids.append(6)
        return ids + [4]

    def _record_cache(self, ids):
        size = self.block_size
        state = hashlib.sha256()
        keys = []
        for end in range(size, len(ids) + 1, size):
            for token in ids[end - size:end]:
                state.update(token.to_bytes(8, "little"))
            keys.append(state.digest())
        hits = size * sum(1 for _ in takewhile(self._cache.__contains__, keys))
        self._cache.update(keys)
        self.queries += len(ids)
        if self.options.cache_behavior == "reset":
            self.hits = 0
        elif self.options.cache_behavior != "miss":
            self.hits += hits
        return hits if self.options.cache_behavior == "normal" else 0

    def metrics_text(self):
        lines = [
            "# TYPE vllm:prefix_cache_queries counter",
            f"vllm:prefix_cache_queries_total {self.queries}",
            f"vllm:prompt_tokens_total {self.prompt}",
            f"vllm:generation_tokens_total {self.generated}",
            "vllm:num_requests_running 0",
        ]
        if self.options.cache_behavior != "missing":
            lines.append(f"vllm:prefix_cache_hits_total {self.hits}")
        return "\n".join(lines)

    def begin_batch(self, size):
        # Wait for every synthetic t0 before advancing the shared clock.
        self.batch = Barrier(size, timeout=2) if size > 1 else None

    def request(self, path, body, timeouts):
        return _FixtureSource(self, path, body)


class _FixtureSource:
    def __init__(self, engine, path, body):
        self.engine = engine
        self.options = engine.options
        self.body = body
        self.ollama = path == "/api/chat"
        self.closed = False

    def open(self):
        if self.engine.batch:
            self.engine.batch.wait()
        self.engine.clock.advance(self.options.header_s)
        if not 200 <= self.options.http_status < 300 or self.options.error:
            return self.options.http_status
        ids = self.engine.tokenize(self.body["messages"])
        output_limit = self.body["options"]["num_predict"] if self.ollama else self.body["max_tokens"]
        self.count = output_limit if self.options.completion_tokens is None else self.options.completion_tokens
        self.input_count = len(ids) if self.options.prompt_tokens is None else self.options.prompt_tokens
        self.cached = self.engine._record_cache(ids)
        self.engine.prompt += self.input_count
        self.engine.generated += self.count
        return self.options.http_status

    def _usage(self, count):
        if self.options.missing_usage:
            return None
        return {"prompt_tokens": self.input_count, "completion_tokens": count,
                "prompt_tokens_details": {"cached_tokens": self.cached}}

    def _ollama_final(self):
        result = {"done": True, "done_reason": "length",
                  "total_duration": 2_000_000 + self.count * 1_000_000, "load_duration": 50_000,
                  "prompt_eval_duration": self.input_count * 1000, "eval_duration": self.count * 1_000_000}
        if not self.options.missing_usage:
            result.update(prompt_eval_count=self.input_count, eval_count=self.count)
        return result

    def _frame(self, data):
        if self.ollama:
            return json.dumps(data)
        return "data: " + (data if isinstance(data, str) else json.dumps(data))

    def _lines(self):
        if self.options.error:
            yield self._frame({"error": self.options.error})
            return
        if self.options.role_only:
            role = {"role": "assistant", "content": ""}
            if self.ollama:
                yield self._frame({"message": role, "done": False})
            else:
                yield ": synthetic fixture"
                yield self._frame({"choices": [{"delta": role}]})
                yield ""
        if self.options.reasoning:
            yield self._frame({"message": {"thinking": "synthetic thought"}} if self.ollama else
                              {"choices": [{"delta": {"reasoning_content": "synthetic thought"}}]})
        size = max(1, self.options.chunk_tokens)
        for start in range(0, self.count, size):
            end = min(start + size, self.count)
            content = " fixture" * (end - start)
            if self.ollama:
                yield self._frame({"message": {"content": content}, "done": False})
            else:
                chunk = {"choices": [{"delta": {"content": content}}]}
                if self.body["stream_options"]["continuous_usage_stats"] and not self.options.missing_usage:
                    chunk["usage"] = self._usage(end)
                yield self._frame(chunk)
        if self.options.terminal:
            if self.ollama:
                yield self._frame(self._ollama_final())
            else:
                yield self._frame({"choices": [{"delta": {}, "finish_reason": "length"}]})
                if not self.options.missing_usage:
                    yield self._frame({"choices": [], "usage": self._usage(self.count)})
                yield self._frame("[DONE]")
                yield ""

    def iter_lines(self):
        for line in self._lines():
            if self.closed:
                return
            self.engine.clock.advance(self.options.line_s)
            yield line

    def read(self):
        self.engine.clock.advance(self.options.line_s)
        if self.options.error:
            data = {"error": self.options.error}
        else:
            message = {"content": " fixture" * self.count}
            if self.ollama:
                data = self._ollama_final() | {"message": message}
            else:
                data = {"choices": [{"message": message, "finish_reason": "length"}], "usage": self._usage(self.count)}
        return json.dumps(data).encode("utf-8")

    def close(self):
        self.closed = True


def fixture_lifecycle(run_id):
    return [
        {"run_id": run_id, "event": event, "utc": "2000-01-01T00:00:00Z", "mono_ms": ms}
        for ms, event in enumerate(("ENGINE_START", "LOG_MODEL_LOAD_START", "LOG_WEIGHTS_LOADED", "READY"), 1)
    ]
