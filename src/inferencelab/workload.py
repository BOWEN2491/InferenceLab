import hashlib
import json
import random
import re
from secrets import token_hex
from dataclasses import dataclass
from itertools import takewhile
from pathlib import Path

from .config import R35_MODEL, R35_REVISION

from .schema import ConfigError


def common_prefix_len(ids_a, ids_b):
    return sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(ids_a, ids_b)))


def expected_hit_tokens(shared_token_prefix, block_size):
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    if type(shared_token_prefix) is not int or shared_token_prefix < 0:
        raise ValueError("shared_token_prefix must be a nonnegative integer")
    return shared_token_prefix // block_size * block_size


def classify_cache(delta_hits, delta_queries, expected_hit_tokens, block_size):
    evidence = (delta_hits, delta_queries, expected_hit_tokens, block_size)
    if any(value is None or value == "counter_reset" for value in evidence):
        return "UNVERIFIED"
    if delta_hits < 0 or delta_queries < 0 or delta_hits > delta_queries:
        return "UNVERIFIED"
    if delta_hits == 0:
        return "MISS"
    if expected_hit_tokens > 0 and delta_hits >= expected_hit_tokens - block_size:
        return "HIT"
    return "PARTIAL"


_WORDS = (
    "amber", "arch", "bamboo", "basin", "birch", "brook", "cairn", "canal", "cedar",
    "chalk", "clay", "cliff", "cloud", "cobalt", "copper", "coral", "cove", "creek",
    "dawn", "dune", "elm", "fern", "field", "finch", "fjord", "flint", "forest",
    "frost", "gale", "garden", "glade", "granite", "grove", "harbor", "hazel",
    "heath", "heron", "hill", "hollow", "indigo", "iris", "island", "ivy",
    "jade", "juniper", "lake", "larch", "laurel", "lily", "linen", "maple",
    "marsh", "meadow", "mica", "mist", "moss", "oak", "oasis", "ocean",
    "olive", "onyx", "opal", "orchard", "pearl", "pine", "plain", "pond",
    "quartz", "reed", "ridge", "river", "robin", "rose", "sage", "sand",
    "shore", "slate", "snow", "spruce", "stone", "stream", "summit", "swift",
    "tide", "vale", "violet", "willow", "wind", "wren",
)


def workload_id(generation_spec):
    canonical = json.dumps(generation_spec, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class CalibratedPrompt:
    messages: list[dict[str, str]]
    target_tokens: int
    calibrated_tokens: int

    def to_dict(self):
        return {"messages": self.messages, "target_tokens": self.target_tokens,
                "calibrated_tokens": self.calibrated_tokens}


class _CalibrationUnreachable(ConfigError):
    pass


def _calibrate(target, tokenizer, tolerance, build_messages):
    if type(target) is not int or target < 1 or type(tolerance) is not int or tolerance < 0:
        raise ConfigError("target and tolerance must be positive and nonnegative integers, respectively")
    words = target
    word_limit = max(1024, target * 8)
    tried = set()
    low, high = -1, None
    for _ in range(32):
        messages = build_messages(words)
        count = tokenizer(messages)
        if type(count) is not int or count < 0:
            raise ConfigError("tokenizer must return a nonnegative integer")
        if abs(count - target) <= tolerance:
            return CalibratedPrompt(messages, target, count)
        tried.add(words)
        if count < target:
            low = max(low, words)
        else:
            high = words if high is None else min(high, words)
        if high is None:
            words = min(word_limit, words + max(1, min(words + 1, target - count)))
        elif low == -1:
            words = max(0, words - max(1, count - target))
        else:
            words = (low + high) // 2
        if words in tried:
            break
    raise _CalibrationUnreachable(f"could not calibrate to {target} ± {tolerance} tokens")


class WorkloadGenerator:
    def __init__(self, seed):
        self.seed = seed

    def _words(self, length, key):
        rng = random.Random(workload_id({"seed": self.seed, "key": key}))
        return " ".join(rng.choices(_WORDS, k=length))

    def nonce(self, key):
        return workload_id({"seed": self.seed, "nonce": key})

    def build_prompt_for_tokens(self, target, tokenizer, tolerance, *, key="", cold=False):
        def build(count):
            text = self._words(count, key)
            if cold:
                return prefix_messages(self.nonce(key), text)
            return [{"role": "user", "content": text}]

        return _calibrate(target, tokenizer, tolerance, build)

    def calibrate_prefix(self, target, tokenizer, tolerance, *, key=None):
        def build(count):
            generation_key = ("prefix", target) if key is None else ("prefix", target, key)
            return prefix_messages(self._words(count, generation_key), "")

        def shared(messages):
            system = messages[0]["content"]
            return common_prefix_len(tokenizer(prefix_messages(system, "apple")),
                                     tokenizer(prefix_messages(system, "zebra")))

        return _calibrate(target, shared, tolerance, build)

    def calibrate_suffix(self, target, tokenizer, tolerance, *, system, shared_tokens, key):
        def build(count):
            return prefix_messages(system, self._words(count, ("suffix", key)))

        return _calibrate(target + shared_tokens, tokenizer, tolerance, build)

    def cache_pair(self, prefix, suffix_tokens, tokenizer, *, key, attempts, exact=False):
        """Search deterministic alternate suffixes with the fully rendered chat tokenizer."""
        system = prefix.messages[0]["content"]
        shared = prefix.calibrated_tokens
        expected = shared + suffix_tokens
        cold_ids = None
        pair = []
        for condition in ("cold", "warm"):
            attempts[condition] = 0
            for variant in range(4):
                observed = {}

                def count(messages):
                    ids = tokenizer(messages)
                    attempts[condition] += 1
                    observed[messages[1]["content"]] = ids
                    return len(ids)

                try:
                    prompt = self.calibrate_suffix(suffix_tokens, count, 0, system=system,
                                                   shared_tokens=shared, key=(key, condition, variant))
                except _CalibrationUnreachable:
                    continue
                ids = observed[prompt.messages[1]["content"]]
                if cold_ids is not None and (ids == cold_ids or ids[:shared] != cold_ids[:shared]):
                    continue
                if exact and cold_ids is not None and common_prefix_len(ids, cold_ids) != shared:
                    continue
                pair.append((prompt, ids))
                cold_ids = ids
                break
            else:
                raise ConfigError(f"E05 {condition} could not find a controlled {expected}-token prompt "
                                  f"after {attempts[condition]} rendered candidates")
        return pair


def qualify_cache_workloads(config, tokenize):
    generator = WorkloadGenerator(config.seed)
    pairs = []
    for length in (512, 1024):
        for index in range(10):
            for variant in range(12):
                key = (length, index, variant)
                attempts = {}
                try:
                    prefix = generator.calibrate_prefix(length, tokenize, 0, key=key)
                    pair = generator.cache_pair(prefix, 64, tokenize, key=key, attempts=attempts, exact=True)
                except (_CalibrationUnreachable, ConfigError) as exc:
                    failure = str(exc)
                    continue
                if index % 2:
                    pair.reverse()
                pairs.append(dict(pair_id=workload_id([config.seed, length, index]), prefix_tokens=length,
                                  salt=token_hex(24), suffix_order="BA" if index % 2 else "AB",
                                  calibration_variant=variant, candidate_counts=attempts,
                                  prompts=[dict(messages=p.messages, sha256=token_fingerprint(ids))
                                           for p, ids in pair]))
                break
            else:
                raise ConfigError(f"E05 exact qualification exhausted at prefix {length}, pair {index+1}: {failure}")
    return dict(model_revision=config.model_revision, seed=config.seed, pairs=pairs)


class CacheWorkloads:
    def __init__(self, path, config):
        raw = Path(path).read_bytes()
        data = json.loads(raw)
        revision = config.model_revision
        if (config.model, revision) == (R35_MODEL, R35_REVISION):
            # Both pinned snapshots use the same tokenizer assets. Verify every ID on the running server.
            revision = "c1899de289a04d12100db370d81485cdf75e47ca"
        if not isinstance(data, dict) or (data.get("model_revision"), data.get("seed")) != (revision, config.seed):
            raise ConfigError("E05 manifest model or seed mismatch")
        self.pairs = data.get("pairs")
        if not isinstance(self.pairs, list) or len(self.pairs) != 20:
            raise ConfigError("E05 manifest requires 20 pairs")
        salts, fingerprints = set(), set()
        for slot, pair in enumerate(self.pairs):
            length, index = (512 if slot < 10 else 1024), slot % 10
            if (not isinstance(pair, dict) or pair.get("prefix_tokens") != length
                    or pair.get("pair_id") != workload_id([config.seed, length, index])
                    or pair.get("suffix_order") != ("BA" if index % 2 else "AB")
                    or not isinstance(pair.get("salt"), str) or not re.fullmatch("[0-9a-f]{48}", pair["salt"])
                    or pair["salt"] in salts):
                raise ConfigError(f"Invalid E05 pair identity at slot {slot+1}")
            salts.add(pair["salt"])
            prompts = pair.get("prompts")
            if not isinstance(prompts, list) or len(prompts) != 2:
                raise ConfigError("Each E05 pair requires two prompts")
            for prompt in prompts:
                if (not isinstance(prompt, dict) or not isinstance(prompt.get("sha256"), str)
                        or not re.fullmatch("[0-9a-f]{64}", prompt["sha256"]) or prompt["sha256"] in fingerprints
                        or not isinstance(prompt.get("messages"), list) or len(prompt["messages"]) != 2
                        or any(not isinstance(msg, dict) or set(msg) != {"content", "role"}
                               or msg["role"] != role or not isinstance(msg["content"], str)
                               for msg, role in zip(prompt["messages"], ("system", "user")))):
                    raise ConfigError("Invalid E05 prompt record")
                fingerprints.add(prompt["sha256"])
        self.sha256 = hashlib.sha256(raw).hexdigest()

    def verify(self, tokenize, *, pairs=None):
        for pair in self.pairs if pairs is None else pairs:
            length = pair["prefix_tokens"]
            ids = [tokenize(p["messages"]) for p in pair["prompts"]]
            if (any(len(row) != length + 64 or token_fingerprint(row) != p["sha256"]
                    for row, p in zip(ids, pair["prompts"])) or common_prefix_len(*ids) != length):
                raise ConfigError(f"E05 token attestation failed for pair {pair['pair_id']}")


def prefix_messages(system, suffix, *, nonce=None):
    if nonce is not None:
        system = f"{nonce} {system}"
    return [{"role": "system", "content": system}, {"role": "user", "content": suffix}]


def build_prompt_for_tokens(target, tokenizer, tolerance):
    return WorkloadGenerator(0).build_prompt_for_tokens(target, tokenizer, tolerance)


# Replay reviewed prompts and require a same-session vLLM token-ID reference.


def token_fingerprint(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def _session_id(session):
    if not isinstance(session, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{5,63}", session):
        raise ConfigError("matched replay requires an explicit session ID")


def _load(path, config):
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    if (not isinstance(data, dict) or data.get("tokenizer_revision") != config.model_revision
            or data.get("seed") != config.seed or data.get("temperature") != config.temperature
            or not isinstance(data.get("rows"), dict) or not data["rows"]
            or not re.fullmatch(r"[0-9a-f]{40}", str(data.get("source_commit")))
            or not re.fullmatch(r"[0-9a-f]{64}", str(data.get("source_archive_sha256")))):
        raise ConfigError("matched workload does not match the configured tokenizer or generation settings")
    for row in data["rows"].values():
        if (not isinstance(row, dict) or type(row.get("prompt_tokens")) is not int or row["prompt_tokens"] < 1
                or not re.fullmatch(r"[0-9a-f]{16}", str(row.get("workload_id")))
                or not isinstance(row.get("messages"), list) or not row["messages"]
                or any(not isinstance(message, dict) or set(message) != {"role", "content"}
                       or message["role"] not in ("user", "system") or not isinstance(message["content"], str)
                       for message in row["messages"])):
            raise ConfigError("matched workload contains an invalid prompt record")
    return data, hashlib.sha256(raw).hexdigest()


def attest_workloads(path, output, config, session, tokenize):
    _session_id(session)
    if config.engine != "vllm":
        raise ConfigError("only the pinned vLLM reference can attest matched workloads")
    data, original_hash = _load(path, config)
    references = {}
    for slot, row in data["rows"].items():
        identity = json.dumps(row["messages"], sort_keys=True, separators=(",", ":"))
        if identity not in references:
            ids = tokenize(row["messages"])
            references[identity] = (len(ids), token_fingerprint(ids))
        count, fingerprint = references[identity]
        if count != row["prompt_tokens"]:
            raise ConfigError(f"vLLM reference prompt count differs from historical observation at {slot}")
        row["token_ids_sha256"] = fingerprint
    data.update(reference_engine="vllm", reference_session=session, recovered_manifest_sha256=original_hash)
    with Path(output).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, sort_keys=True, separators=(",", ":"))
        stream.write("\n")


class MatchedWorkloads:
    def __init__(self, path, config, session):
        _session_id(session)
        data, digest = _load(path, config)
        if (data.get("reference_engine") != "vllm" or data.get("reference_session") != session
                or not re.fullmatch(r"[0-9a-f]{64}", str(data.get("recovered_manifest_sha256")))):
            raise ConfigError("matched workload requires a vLLM token-ID reference from this session")
        self.rows = data["rows"]
        self.evidence = {key: data[key] for key in ("source_commit", "source_archive_sha256",
                                                    "reference_engine", "reference_session", "recovered_manifest_sha256")}
        self.evidence.update(manifest_sha256=digest, match="same-pod-token-id-verified-on-dispatch")

    def prompt(self, experiment, point, phase, block, width, ordinal, tokenize):
        slot = ":".join(map(str, (experiment, point.input_tokens, point.output_tokens, phase,
                                  block or (1 if experiment == "E04" else 0), width, ordinal)))
        row = self.rows.get(slot)
        if row is None:
            raise ConfigError(f"matched workload slot is missing: {slot}")
        ids = tokenize(row["messages"])
        fingerprint = token_fingerprint(ids)
        if len(ids) != row["prompt_tokens"] or fingerprint != row.get("token_ids_sha256"):
            raise ConfigError(f"rendered prompt token IDs disagree with the vLLM reference at {slot}")
        return CalibratedPrompt(row["messages"], point.input_tokens, len(ids)), row["workload_id"], fingerprint
