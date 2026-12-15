from dataclasses import asdict, dataclass, field
from enum import StrEnum
from math import isfinite


class ConfigError(ValueError):
    """Invalid request or experiment configuration."""


class ProtocolError(ValueError):
    """Invalid engine response."""


class DependencyUnavailable(RuntimeError):
    """An optional runtime dependency is unavailable."""


class GateRefused(RuntimeError):
    """The monitor did not grant permission to continue."""


def validate_temperature(value):
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ConfigError("temperature must be finite and nonnegative")


class Record:
    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class Timeouts(Record):
    connect_s: float
    first_byte_s: float
    stall_s: float
    total_s: float

    def __post_init__(self):
        self.validate()

    def validate(self):
        for name, value in self.to_dict().items():
            if type(value) not in (float, int) or not isfinite(value) or value <= 0:
                raise ConfigError(f"{name} must be finite and positive")
        if max(self.stall_s, self.first_byte_s) > self.total_s:
            raise ConfigError("stall_s and first_byte_s must be <= total_s")


@dataclass(frozen=True)
class RequestSpec(Record):
    run_id: str
    request_id: str
    experiment_id: str
    workload_id: str
    engine: str
    model: str
    messages: list[dict[str, str]]
    stream: bool
    max_tokens: int
    min_tokens: int | None
    ignore_eos: bool
    temperature: float
    seed: int | None
    timeouts: Timeouts
    phase: str
    cache_condition: str | None = None
    tags: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)

    def validate(self):
        for name in ("run_id", "request_id", "experiment_id", "workload_id", "model"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(f"{name} must be a non-empty string")
        if self.engine not in ("vllm", "sglang", "ollama", "fixture"):
            raise ConfigError("unknown engine")
        if self.phase not in ("warmup", "measured"):
            raise ConfigError("invalid request phase")
        if not isinstance(self.messages, list) or not self.messages:
            raise ConfigError("messages must be a non-empty list")
        for message in self.messages:
            if (not isinstance(message, dict)
                or not isinstance(message.get("role"), str) or not message["role"].strip()
                or not isinstance(message.get("content"), str)):
                raise ConfigError("messages require a role and text content")
        if type(self.stream) is not bool or type(self.ignore_eos) is not bool:
            raise ConfigError("stream and ignore_eos must be booleans")
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ConfigError("max_tokens must be a positive integer")
        if self.min_tokens is not None and (
            type(self.min_tokens) is not int or not 0 <= self.min_tokens <= self.max_tokens
        ):
            raise ConfigError("min_tokens must be between zero and max_tokens")
        if self.engine == "ollama" and (self.ignore_eos or self.min_tokens is not None):
            raise ConfigError("Ollama does not support ignore_eos or min_tokens")
        validate_temperature(self.temperature)
        if self.seed is not None and type(self.seed) is not int:
            raise ConfigError("seed must be an integer or null")
        if not isinstance(self.timeouts, Timeouts):
            raise ConfigError("timeouts must be Timeouts")
        self.timeouts.validate()
        if self.cache_condition is not None and not isinstance(self.cache_condition, str):
            raise ConfigError("cache_condition must be a string or null")
        if not isinstance(self.tags, dict) or not isinstance(self.extra, dict):
            raise ConfigError("tags and extra must be dictionaries")
        if type(self.extra.get("continuous_usage_stats", True)) is not bool:
            raise ConfigError("continuous_usage_stats must be a boolean")


ERROR_NAMES = (
    "OK", "HTTP_ERROR", "CONNECT_ERROR", "TIMEOUT_CONNECT", "TIMEOUT_FIRST_BYTE", "TIMEOUT_STALL",
    "TIMEOUT_TOTAL", "CANCELLED_GATE", "CANCELLED_USER", "GATE_REFUSED", "PROTOCOL_ERROR",
    "STREAM_SERVER_ERROR", "INCOMPLETE_STREAM", "CONFIG_ERROR",
)
ErrorClass = StrEnum("ErrorClass", {name: name for name in ERROR_NAMES})


@dataclass(frozen=True)
class Usage(Record):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    source: str = "engine_reported"


@dataclass(frozen=True)
class StreamEvent(Record):
    seq: int
    t_ns: int
    kind: str
    raw: str
    content: str | None = None
    usage: Usage | None = None
    finish_reason: str | None = None


@dataclass
class RequestResult:
    run_id: str
    request_id: str
    experiment_id: str
    workload_id: str
    engine: str
    model: str
    phase: str
    cache_condition: str | None = None
    tags: dict = field(default_factory=dict)
    error_class: ErrorClass = ErrorClass.OK
    error_detail: str | None = None
    http_status: int | None = None
    t0_ns: int | None = None
    t_headers_ns: int | None = None
    t_first_event_ns: int | None = None
    t_first_content_ns: int | None = None
    t_last_content_ns: int | None = None
    t_end_ns: int | None = None
    content_text: str = ""
    content_events: list[tuple[int, int, int | None]] = field(default_factory=list)
    usage: Usage | None = None
    finish_reason: str | None = None
    events: list[StreamEvent] = field(default_factory=list)
    engine_reported: dict = field(default_factory=dict)
    unavailable: dict[str, str] = field(default_factory=dict)
    gate_evidence: dict = field(default_factory=dict)

    @classmethod
    def from_spec(cls, spec):
        return cls(spec.run_id, spec.request_id, spec.experiment_id, spec.workload_id,
                   spec.engine, spec.model, spec.phase, spec.cache_condition, spec.tags.copy() if isinstance(spec.tags, dict) else {})

    def to_dict(self):
        data = asdict(self)
        data["error_class"] = self.error_class.value
        return data
