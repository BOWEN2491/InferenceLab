import json
from dataclasses import dataclass, field

from .schema import ProtocolError, Usage


@dataclass(frozen=True)
class ParsedEvent:
    kind: str
    content: str | None = None
    usage: Usage | None = None
    finish_reason: str | None = None
    error_detail: str | None = None
    engine_reported: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ParsedFinal:
    content: str = ""
    usage: Usage | None = None
    finish_reason: str | None = None
    error_detail: str | None = None
    engine_reported: dict = field(default_factory=dict)


def object_field(value, name):
    if not isinstance(value, dict):
        raise ProtocolError(f"{name} must be an object")
    return value


def decode_object(body: str | bytes) -> dict:
    try:
        value = json.loads(body)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ProtocolError(f"malformed JSON: {exc}") from exc
    return object_field(value, "response")


def text_field(value, name) -> str | None:
    if value is not None and not isinstance(value, str):
        raise ProtocolError(f"{name} must be text or null")
    return value


def token_count(value, name) -> int | None:
    if value is not None and (type(value) is not int or value < 0):
        raise ProtocolError(f"{name} must be a nonnegative integer or null")
    return value


def _counts(data, names):
    return {name: token_count(data.get(name), name) for name in names}


def _chat(model, messages):
    return {"model": model, "messages": messages, "chat_template_kwargs": {"enable_thinking": False}}


def tokenize_request(model, messages):
    return "/tokenize", _chat(model, messages) | {"add_generation_prompt": True}


def _final(frame, content=""):
    counts = _counts(frame, ("prompt_eval_count", "eval_count", "prompt_eval_cached_count"))
    usage = Usage(*counts.values(), source="ollama_final_counts")
    reason = text_field(frame.get("done_reason"), "done_reason")
    report = _counts(frame, ("total_duration", "load_duration", "prompt_eval_count", "prompt_eval_duration",
                             "eval_count", "eval_duration"))
    return ParsedFinal(content, usage, reason, engine_reported={"ollama": report})


class OllamaAdapter:
    name = "ollama"
    framing = "ndjson"

    def path(self, spec):
        return "/api/chat"

    def build_body(self, spec):
        return {
            "model": spec.model, "messages": spec.messages, "stream": spec.stream, "think": False,
            "keep_alive": "5m",
            "options": {
                "num_ctx": 4096, "num_predict": spec.max_tokens,
                "temperature": spec.temperature, "seed": spec.seed,
            },
        }

    def parse_line(self, line):
        if not line.strip():
            return []
        frame = decode_object(line)
        if "error" in frame:
            return [ParsedEvent("error", error_detail=str(frame["error"]))]
        if "done" in frame and type(frame["done"]) is not bool:
            raise ProtocolError("done must be a boolean")
        message = object_field(frame.get("message", {}), "message")
        content = text_field(message.get("content"), "message.content")
        thinking = text_field(message.get("thinking"), "message.thinking")
        events = [ParsedEvent(kind, text) for kind, text in (("reasoning", thinking), ("content", content)) if text]
        if frame.get("done") is True:
            final = _final(frame)
            events.append(ParsedEvent("finish", usage=final.usage, finish_reason=final.finish_reason,
                                      engine_reported=final.engine_reported))
        return events or [ParsedEvent("other")]

    def parse_nonstream(self, body):
        frame = decode_object(body)
        if "error" in frame:
            return ParsedFinal(error_detail=str(frame["error"]))
        if frame.get("done") is not True:
            raise ProtocolError("Ollama non-stream response must have done=true")
        content = text_field(object_field(frame.get("message", {}), "message").get("content"),
                             "message.content")
        return _final(frame, content or "")

    def is_terminal(self, event):
        return event.kind == "finish"


def _choice(data: dict, *, required=False) -> dict:
    choices = data.get("choices", [])
    if not isinstance(choices, list) or (required and not choices):
        raise ProtocolError("choices must be a list with a choice for non-stream responses")
    return object_field(choices[0], "choice") if choices else {}


def _usage(data: dict, engine="vllm") -> Usage | None:
    usage = data.get("usage")
    if usage is None:
        return None
    usage = object_field(usage, "usage")
    details = usage.get("prompt_tokens_details")
    details = {} if details is None else object_field(details, "prompt_tokens_details")
    counts = _counts(usage, ("prompt_tokens", "completion_tokens"))
    return Usage(**counts, cached_tokens=token_count(details.get("cached_tokens"), "cached_tokens"),
                 source=f"{engine}_usage")


class OpenAICompatAdapter:
    name = "vllm"
    framing = "sse"

    def path(self, spec):
        return "/v1/chat/completions"

    tokenize_body = staticmethod(tokenize_request)

    def build_body(self, spec):
        body = _chat(spec.model, spec.messages)
        body.update(stream=spec.stream, max_tokens=spec.max_tokens, temperature=spec.temperature, seed=spec.seed)
        if spec.stream:
            body["stream_options"] = {
                "include_usage": True,
                "continuous_usage_stats": spec.extra.get("continuous_usage_stats", True),
            }
        if spec.min_tokens is not None:
            body["min_tokens"] = spec.min_tokens
        if spec.ignore_eos:
            body["ignore_eos"] = True
        if "cache_salt" in spec.extra:
            body["cache_salt"] = spec.extra["cache_salt"]
        return body

    def parse_line(self, line):
        if not line:
            return []
        if line.startswith(":"):
            return [ParsedEvent("comment")]
        field, separator, value = line.partition(":")
        if not separator or field != "data":
            return [ParsedEvent("other")]
        value = value.removeprefix(" ")
        if value.strip() == "[DONE]":
            return [ParsedEvent("done")]
        data = decode_object(value)
        if "error" in data:
            return [ParsedEvent("error", error_detail=str(data["error"]))]
        choice = _choice(data)
        delta = object_field(choice.get("delta", {}), "delta")
        usage = _usage(data, self.name)
        content = text_field(delta.get("content"), "delta.content")
        reasoning = (text_field(delta.get("reasoning_content"), "delta.reasoning_content")
                     or text_field(delta.get("reasoning"), "delta.reasoning"))
        role = text_field(delta.get("role"), "delta.role")
        reason = text_field(choice.get("finish_reason"), "finish_reason")
        events = [ParsedEvent(kind, text) for kind, text in (("role", role), ("reasoning", reasoning)) if text]
        if content:
            events.append(ParsedEvent("content", content, usage))
        if usage is not None:
            final_usage = (usage.prompt_tokens is not None and usage.completion_tokens is not None
                           and (not data.get("choices") or reason is not None))
            events.append(ParsedEvent("usage", usage=usage,
                                      engine_reported={f"{self.name}_final_usage": True} if final_usage else {}))
        if reason is not None:
            events.append(ParsedEvent("finish", finish_reason=reason))
        return events or [ParsedEvent("other")]

    def parse_nonstream(self, body):
        data = decode_object(body)
        if "error" in data:
            return ParsedFinal(error_detail=str(data["error"]))
        choice = _choice(data, required=True)
        message = object_field(choice.get("message"), "message")
        return ParsedFinal(text_field(message.get("content"), "message.content") or "",
                           _usage(data, self.name), text_field(choice.get("finish_reason"), "finish_reason"))

    def is_terminal(self, event):
        return event.kind == "done"


class SGLangAdapter(OpenAICompatAdapter):
    name = "sglang"

    def tokenize_body(self, model, messages):
        # v0.5.19 tokenizes through the same chat rendering path as generation.
        # Its /tokenize protocol does not expose vLLM's add_generation_prompt.
        return "/v1/tokenize", _chat(model, messages)


def parse_tokenize(body):
    data = decode_object(body)
    tokens = data.get("tokens")
    count = data.get("count", len(tokens) if isinstance(tokens, list) else None)
    if (not isinstance(tokens, list) or any(type(token) is not int or token < 0 for token in tokens)
        or type(count) is not int or count != len(tokens)):
        raise ProtocolError("invalid /tokenize token ids or count")
    return tokens, count
