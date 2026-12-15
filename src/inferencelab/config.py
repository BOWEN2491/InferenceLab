import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path

from .schema import ConfigError, Record, Timeouts, validate_temperature

R35_MODEL = "Qwen/Qwen3-4B"
R35_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
R35_KV_BYTES = 9360 * 2 * 36 * 8 * 128 * 2


@dataclass(frozen=True)
class SweepPoint(Record):
    input_tokens: int
    output_tokens: int
    cache_condition: str | None = None
    prefix_tokens: int | None = None
    suffix_tokens: int | None = None


@dataclass(frozen=True)
class ExperimentConfig(Record):
    experiment_id: str
    engine: str
    model: str
    hf_id: str
    model_revision: str
    image_digest: str
    temperature: float
    seed: int
    concurrency: int
    stream: bool
    thinking: bool
    timeouts: Timeouts
    abort_after_errors: int
    warmups: int
    measured: int
    force_output_tokens: bool
    continuous_usage_stats: bool
    token_tolerance: int
    points: tuple[SweepPoint, ...]
    block_size: int
    lifecycle_driven: bool
    pilot_restarts: int | None
    target_restarts: int | None
    target_measured: int | None
    minimum_long_output_measured: int | None
    research_question: str
    independent_variables: tuple[str, ...]
    dependent_variables: tuple[str, ...]
    control_variables: tuple[str, ...]
    limitations: tuple[str, ...]
    config_sha256: str
    cloud_concurrencies: tuple[int, ...] | None = None
    sampling_policy: str = "pilot"
    blocks: int = 1

    def planned_measured(self):
        return len(self.points) * self.measured * self.blocks * len(self.cloud_concurrencies or (1,))


def _field(table, name, kind, default=None):
    value = table.get(name, default)
    if type(value) is not kind or (kind is str and not value.strip()):
        required = "non-empty str" if kind is str else kind.__name__
        raise ConfigError(f"{name} must be a {required}")
    return value


def _integer(table, name, minimum, default=None):
    value = _field(table, name, int, default)
    if value < minimum:
        raise ConfigError(f"{name} must be >= {minimum}")
    return value


def _list(table, name, kind):
    values = _field(table, name, list)
    if not values or any(type(value) is not kind for value in values):
        raise ConfigError(f"{name} must be a non-empty list of {kind.__name__}")
    if kind is int and any(value < 1 for value in values):
        raise ConfigError(f"{name} values must be positive")
    if kind is str and any(not value.strip() for value in values):
        raise ConfigError(f"{name} values must be non-empty")
    if len(set(values)) != len(values):
        raise ConfigError(f"{name} values must be unique")
    return tuple(values)


def load_config(path):
    try:
        raw = Path(path).read_bytes()
        data = tomllib.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise ConfigError(f"could not load experiment config: {exc}") from exc

    experiment_id = _field(data, "experiment_id", str)
    if experiment_id not in ("E01", "E02", "E03", "E04", "E05"):
        raise ConfigError("unknown experiment_id")
    engine = _field(data, "engine", str)
    if engine not in ("vllm", "sglang", "ollama", "fixture"):
        raise ConfigError("unknown engine")
    concurrency = data.get("concurrency")
    if type(concurrency) is not int or concurrency != 1:
        raise ConfigError("concurrency must be 1; E06/E07 require separate authorization")
    cloud = _field(data, "cloud", dict, {})
    cloud_concurrencies = _list(cloud, "client_concurrencies", int) if "client_concurrencies" in cloud else None
    sampling = _field(cloud, "sampling_policy", str, "pilot")
    blocks = _integer(cloud, "blocks", 1, 1)
    if "cloud" in data:
        if (engine not in ("vllm", "sglang")
                or set(cloud) - {"client_concurrencies", "sampling_policy", "blocks"}
                or sampling not in ("pilot", "formal")
                or blocks != (5 if experiment_id == "E04" and sampling == "formal" else 1)
                or cloud_concurrencies != ((1, 2) if experiment_id == "E04" else (1,))):
            raise ConfigError("invalid cloud sampling policy, client concurrencies or block count")
    if engine == "sglang" and (cloud_concurrencies is None or (experiment_id == "E05" and sampling != "formal")):
        raise ConfigError("SGLang requires a cloud config and formal sampling for E05")
    if _field(data, "thinking", bool, False):
        raise ConfigError("thinking must be disabled")
    force_output = _field(data, "force_output_tokens", bool, False)
    if engine == "sglang" and not force_output:
        raise ConfigError("SGLang matched workloads require fixed output lengths")
    if force_output and engine == "ollama":
        raise ConfigError("Ollama cannot force output tokens")
    temperature = data.get("temperature")
    validate_temperature(temperature)
    try:
        timeouts = Timeouts(**_field(data, "timeouts", dict))
    except TypeError as exc:
        raise ConfigError(f"invalid timeouts: {exc}") from exc
    lifecycle = _field(data, "lifecycle_driven", bool, experiment_id == "E01")
    if lifecycle != (experiment_id == "E01"):
        raise ConfigError("lifecycle_driven is required for E01 and only supported for E01")
    warmups = _integer(data, "warmups", 0)
    measured = _integer(data, "measured", 1)
    if lifecycle and warmups:
        raise ConfigError("E01 must capture the first inference as a measured request")
    if _integer(data, "abort_after_errors", 1, 3) != 3:
        raise ConfigError("abort_after_errors must be 3")
    block_size = _integer(data, "block_size", 1, 16)
    pilot = _integer(data, "pilot_restarts", 1) if lifecycle else None
    target = _integer(data, "target_restarts", pilot) if lifecycle else None
    target_measured = (_integer(data, "target_measured", measured) if "target_measured" in data else None)
    min_long = (_integer(data, "minimum_long_output_measured", 1)
                if "minimum_long_output_measured" in data else None)
    if min_long is not None and min_long > measured:
        raise ConfigError("minimum_long_output_measured must be <= measured")

    if experiment_id == "E05":
        if engine == "ollama":
            raise ConfigError("E05 requires a prefix-cache metrics and tokenization source")
        if warmups:
            raise ConfigError("E05 uses a single explicit warm-prefix priming request per warm point")
        prefixes = _list(data, "prefix_tokens", int)
        suffix = _integer(data, "suffix_tokens", 1)
        output = _integer(data, "output_tokens", 1)
        conditions = _list(data, "cache_conditions", str)
        if set(conditions) != {"cold", "warm"}:
            raise ConfigError("E05 cache_conditions must contain cold and warm")
        points = tuple(SweepPoint(prefix + suffix, output, condition, prefix, suffix)
                       for prefix in prefixes for condition in conditions)
    elif experiment_id == "E02":
        output = _integer(data, "output_tokens", 1)
        points = tuple(SweepPoint(tokens, output, "cold") for tokens in _list(data, "input_tokens", int))
    elif experiment_id == "E03":
        inputs = _integer(data, "input_tokens", 1)
        points = tuple(SweepPoint(inputs, tokens) for tokens in _list(data, "output_tokens", int))
    else:
        points = (SweepPoint(_integer(data, "input_tokens", 1), _integer(data, "output_tokens", 1)),)

    if sampling == "formal":
        expected = {
            "E01": (0, 6, 256, 32), "E02": (3, 30, [128, 512, 2048], 32),
            "E03": (3, 30, 256, [16, 64, 128]), "E04": (2, 6, 256, 32),
            "E05": (0, 10, (512, 1024), 32),
        }
        cache = experiment_id == "E05"
        lengths = prefixes if cache else data["input_tokens"]
        if (not force_output or temperature != 0 or (lifecycle and target != 5)
                or (warmups, measured, lengths, data["output_tokens"]) != expected[experiment_id]
                or (cache and (suffix != 64 or block_size != 16))
                or data.get("token_tolerance", 4) != (0 if cache else 4)):
            raise ConfigError("formal plan differs from the approved matrix")
    fields = {key: _field(data, key, str) for key in ("model", "hf_id", "model_revision", "image_digest")}
    fields.update(seed=_field(data, "seed", int), stream=_field(data, "stream", bool),
                  continuous_usage_stats=_field(data, "continuous_usage_stats", bool, True),
                  token_tolerance=_integer(data, "token_tolerance", 0, 4),
                  research_question=_field(data, "research_question", str))
    for key in ("independent_variables", "dependent_variables", "control_variables", "limitations"):
        fields[key] = _list(data, key, str)
    return ExperimentConfig(
        experiment_id=experiment_id, engine=engine, temperature=temperature, concurrency=concurrency,
        thinking=False, timeouts=timeouts, abort_after_errors=3, warmups=warmups, measured=measured,
        force_output_tokens=force_output, points=points, block_size=block_size, lifecycle_driven=lifecycle,
        pilot_restarts=pilot, target_restarts=target, target_measured=target_measured,
        minimum_long_output_measured=min_long, config_sha256=hashlib.sha256(raw).hexdigest(),
        cloud_concurrencies=cloud_concurrencies, sampling_policy=sampling, blocks=blocks, **fields,
    )
