"""Analyze independent matched blocks from the CPU telemetry overhead study.

Responsibilities: conservation, percentile summaries and paired block estimates.
Authority: validated arm records. Non-responsibilities: process control or GPU inference.
"""

from math import ceil
from random import Random
from statistics import median

ARMS = ("A", "A-prime", "B", "C")
CONTRASTS = (("B", "A"), ("C", "A"), ("C", "B"), ("A-prime", "A"))
PERCENTILES = (50, 95, 99)
COMMON = ("throughput_rps", "ttfc_p50_ms", "ttfc_p95_ms", "ttfc_p99_ms",
          "e2e_p50_ms", "e2e_p95_ms", "e2e_p99_ms", "cpu_ms_per_sent", "rss_peak_mib")


def nearest(values, percentile):
    if not values:
        return None
    return sorted(values)[max(0, ceil(percentile / 100 * len(values)) - 1)]


def reconcile(rows, origin, duration):
    classifications = {}
    sent = terminal = successful = within_window = 0
    ttfc, e2e = [], []
    for row in rows:
        if row["sent_at"] is not None:
            sent += 1
        if row["ended_at"] is not None:
            terminal += 1
        if row["result"] == "success":
            kind = "success"
            if row["sent_at"] is None or row["first_content_at"] is None or row["ended_at"] is None:
                raise ValueError("unreconciled success")
            successful += 1
            within_window += row["ended_at"] < origin + duration
            ttfc.append(1000 * (row["first_content_at"] - row["planned_at"]))
            e2e.append(1000 * (row["ended_at"] - row["planned_at"]))
        elif row["status"] == 504 or row.get("error") == "TimeoutError":
            kind = "gateway_timeout" if row["status"] == 504 else "client_timeout"
        elif row["result"] == "missed":
            kind = "missed_arrival"
        elif row["result"] == "rejected":
            kind = f"rejected_{row['status']}"
        elif row["status"] is not None and row["status"] >= 400:
            kind = f"http_{row['status']}"
        else:
            kind = "incomplete_stream" if row["status"] == 200 else "transport_or_protocol"
        classifications[kind] = classifications.get(kind, 0) + 1
    return dict(scheduled=len(rows), sent=sent, terminal=terminal, successful=successful,
                successful_in_window=within_window, throughput_rps=within_window / duration,
                classifications=classifications,
                **{f"{kind}_p{percentile}_ms": nearest(values, percentile)
                   for kind, values in (("ttfc", ttfc), ("e2e", e2e)) for percentile in PERCENTILES})


def paired(values, seed):
    if not values:
        return None
    result = dict(n=len(values), median=median(values), by_block=values, ci95=None)
    if len(values) >= 2:
        rng = Random(seed)
        resampled = [median(rng.choices(values, k=len(values))) for _ in range(10_000)]
        result["ci95"] = [nearest(resampled, 2.5), nearest(resampled, 97.5)]
    return result


def differences(blocks, left, right, metric):
    absolute, relative = [], []
    for arms in blocks:
        a, b = arms[left]["summary"][metric], arms[right]["summary"][metric]
        if a is not None and b is not None:
            absolute.append(a - b)
            if b != 0:
                relative.append(100 * (a - b) / b)
    return absolute, relative


def analyze(records, seed):
    loads = {}
    for record in records:
        loads.setdefault(record["load"], {}).setdefault(record["block"], {})[record["arm"]] = record
    result = {}
    for load, by_block in loads.items():
        blocks = [arms for _, arms in sorted(by_block.items()) if set(arms) == set(ARMS)]
        result[load] = dict(matched_blocks=len(blocks), metrics={})
        for metric in COMMON:
            null_abs, null_rel = differences(blocks, "A-prime", "A", metric)
            envelope = max(map(abs, null_abs), default=None)
            summaries = {}
            for left, right in CONTRASTS:
                absolute, relative = differences(blocks, left, right, metric)
                interval = paired(absolute, seed)
                ci = interval["ci95"] if interval else None
                summaries[f"{left}-{right}"] = dict(
                    absolute=interval, relative_percent=paired(relative, seed),
                    clears_null_envelope=(bool(ci and envelope is not None and
                                              (ci[0] > envelope or ci[1] < -envelope))
                                          if left != "A-prime" else None),
                )
            result[load]["metrics"][metric] = dict(
                empirical_null_abs_max=envelope, empirical_null_relative_percent_max=max(map(abs, null_rel), default=None),
                contrasts=summaries)
    return result
