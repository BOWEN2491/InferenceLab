
import math
import re


NAMES = (
    "vllm:prefix_cache_queries", "vllm:prefix_cache_hits", "vllm:prompt_tokens_cached",
    "vllm:prompt_tokens", "vllm:generation_tokens", "vllm:time_to_first_token_seconds",
    "vllm:inter_token_latency_seconds", "vllm:request_prefill_time_seconds",
    "vllm:request_decode_time_seconds", "vllm:num_requests_running", "vllm:kv_cache_usage_perc",
)

_GAUGES = {"vllm:num_requests_running", "vllm:kv_cache_usage_perc"}
_SAMPLE = re.compile(r'([a-zA-Z_:][a-zA-Z_0-9:]*)(?:\{((?:"(?:\\.|[^"\\])*"|[^"}])*)\})?\s+(\S+)(?:\s+[-+]?\d+)?')
_LABEL = re.compile(r'\s*([a-zA-Z_][a-zA-Z_0-9]*)\s*=\s*"((?:\\.|[^"\\])*)"\s*(,|$)')
_FLOAT = re.compile(r'(?:[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|[-+]?Inf|NaN)')


def _labels(text):
    text = (text or "").rstrip()
    escapes = {"n": "\n", '"': '"', "\\": "\\"}
    labels = {}
    pos = 0
    while pos < len(text):
        match = _LABEL.match(text, pos)
        if not match:
            raise ValueError("invalid Prometheus label")
        key, value, _ = match.groups()
        if key in labels:
            raise ValueError(f"duplicate Prometheus label {key}")
        try:
            labels[key] = re.sub(r'\\(.)', lambda item: escapes[item[1]], value)
        except KeyError as exc:
            raise ValueError(f"invalid Prometheus label escape: {exc.args[0]}") from exc
        pos = match.end()
    return frozenset(labels.items())


def snapshot(text):
    result = {}
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE.fullmatch(line)
        if not match or not _FLOAT.fullmatch(match[3]):
            raise ValueError(f"invalid Prometheus sample on line {number}")
        name, labels, value = match.groups()
        key = (name, _labels(labels))
        if key in result:
            raise ValueError(f"duplicate Prometheus series on line {number}")
        result[key] = float(value)
    return result


def _series(samples, name):
    return {labels: value for (metric, labels), value in samples.items() if metric == name}


def _change(before, after, *, gauge=False):
    if not before or not after:
        return {"value": None, "reason": "missing_metric"}
    if before.keys() != after.keys():
        return {"value": None, "reason": "series_changed"}
    if not all(math.isfinite(value) for value in (*before.values(), *after.values())):
        return {"value": None, "reason": "non_finite_sample"}
    changes = [after[labels] - value for labels, value in before.items()]
    if not gauge and min(changes) < 0:
        return {"value": None, "reason": "counter_reset"}
    return {"value": sum(changes), "reason": None}


def delta(before, after, names=NAMES):
    """Return per-metric changes and reasons, checking resets per label set."""
    changes = {}
    observed = {metric for samples in (before, after) for metric, _ in samples}
    for requested in names:
        name = requested.removesuffix("_total")
        if observed.intersection((name + "_sum", name + "_count", name + "_bucket")):
            changes[requested] = {
                suffix: _change(_series(before, f"{name}_{suffix}"), _series(after, f"{name}_{suffix}"))
                for suffix in ("sum", "count")
            }
        else:
            series = [_series(s, name + "_total") or _series(s, name) for s in (before, after)]
            changes[requested] = _change(*series, gauge=name in _GAUGES)
    return changes


def cache_request_counts(before, after, engine, bootstrap=False):
    if engine == "vllm":
        hits, queries = "vllm:prefix_cache_hits", "vllm:prefix_cache_queries"
        values = delta(before, after, (hits, queries))
        return values[hits]["value"], values[queries]["value"], None
    hits = "sglang:cached_tokens_total"
    queries = "sglang:prompt_tokens_total"
    requests = "sglang:num_requests_total"
    values = delta(before, after, (queries, requests))
    old, new = (_series(snapshot, hits) for snapshot in (before, after))
    if not new:
        cached = 0 if bootstrap and not old else None
    elif any(dict(labels).get("cache_source") not in ("device", "total") for labels in new | old):
        cached = None
    elif not old and bootstrap:
        cached = _change(dict.fromkeys(new, 0), new)["value"]
    else:
        cached = _change(old, new)["value"]
    total = values[queries]["value"]
    completed = values[requests]["value"]
    # SGLang creates these labeled series on its first completed streaming request.
    if bootstrap and total is None and not _series(before, queries):
        q = _series(after, queries)
        total = _change(dict.fromkeys(q, 0), q)["value"]
    if bootstrap and completed is None and not _series(before, requests):
        n = _series(after, requests)
        completed = _change(dict.fromkeys(n, 0), n)["value"]
    return cached, total, completed


def cache_request_matches(engine, cached_usage, prompt, expected, counts):
    hits, queried, completed = counts
    return (hits == expected and queried == prompt and (engine == "vllm" or completed == 1)
            and (cached_usage == expected or (expected == 0 and cached_usage is None)))
