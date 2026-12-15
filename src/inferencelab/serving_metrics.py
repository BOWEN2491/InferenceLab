"""Prometheus 0.0.4 projection of serving ledger and telemetry counters.

Responsibilities: fixed metric names, label values and histogram buckets.
Authority: the supplied Control projection and committed Gateway timings.
Non-responsibilities: health inference, scrape-driven counting and GPU metrics.
"""

from collections import Counter
from math import isfinite

OUTCOMES = ("success", "failure", "timeout", "disconnected", "rejected")
WORKER_STATES = ("unqualified", "ready", "unhealthy", "draining", "exited")
RESYNC_REASONS = ("epoch", "expired", "gap", "future", "invalid", "slow")
DROP_REASONS = ("retention", "oversize", "observer_fault", "subscriber_overflow")
BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4)
TIMINGS = ("queue_wait", "gateway_ttfc", "gateway_e2e")


class Histogram:
    def __init__(self):
        self.bins = [0] * (len(BUCKETS) + 1)
        self.total = 0.0

    def observe(self, seconds):
        if seconds is not None and isfinite(seconds) and seconds >= 0:
            index = next((i for i, limit in enumerate(BUCKETS) if seconds <= limit), len(BUCKETS))
            self.bins[index] += 1
            self.total += seconds

    def samples(self, name):
        count = 0
        for limit, occurrences in zip((*BUCKETS, "+Inf"), self.bins):
            count += occurrences
            yield f'{name}_bucket{{le="{limit}"}} {count}'
        yield f"{name}_count {count}"
        yield f"{name}_sum {self.total}"


class Metrics:
    def __init__(self):
        self.outcomes = Counter()
        self.replacements = 0
        self.resync = Counter()
        self.dropped = Counter()
        self.histograms = {kind: Histogram() for kind in TIMINGS}

    def render(self, ledger, *, entries, entry_limit, size, byte_limit):
        lines = []

        def family(name, kind, help_text, samples):
            name = "inferencelab_" + name
            lines.extend((f"# HELP {name} {help_text}", f"# TYPE {name} {kind}"))
            lines.extend(name + sample for sample in samples)

        def labeled(label, values, counts):
            return [f'{{{label}="{value}"}} {counts[value]}' for value in values]

        family("requests_total", "counter", "Gateway client outcomes.",
               labeled("outcome", OUTCOMES, self.outcomes))
        family("queue_depth", "gauge", "Requests in the authoritative FIFO queue.", [f" {len(ledger['queue'])}"])
        family("leases", "gauge", "Logical serving leases by state.",
               labeled("state", ("active", "quarantined"), ledger["capacity"]))
        family("free_slots", "gauge", "Logical free slots by dispatch eligibility.",
               [f'{{eligibility="{state}"}} {ledger["capacity"][state + "_free"]}'
                for state in ("eligible", "ineligible")])
        family("workers", "gauge", "Workers by committed ledger state.",
               labeled("state", WORKER_STATES, Counter(item["state"] for item in ledger["workers"])))
        family("generation_replacements_total", "counter", "Qualified replacement generations.",
               [f" {self.replacements}"])
        family("telemetry_retention_ratio", "gauge", "Utilization of each event retention limit.",
               [f'{{limit="entries"}} {entries / entry_limit}', f'{{limit="bytes"}} {size / byte_limit}'])
        family("telemetry_dropped_events_total", "counter", "Retention evictions and publication losses.",
               labeled("reason", DROP_REASONS, self.dropped))
        family("telemetry_resynchronizations_total", "counter", "Stream resynchronization paths.",
               labeled("reason", RESYNC_REASONS, self.resync))
        descriptions = {
            "queue_wait": "Clock time from FIFO entry to removal.",
            "gateway_ttfc": "Gateway entry to successful first content ASGI write.",
            "gateway_e2e": "Gateway entry to terminal handling.",
        }
        for kind, histogram in self.histograms.items():
            name = f"{kind}_seconds"
            family(name, "histogram", descriptions[kind],
                   (sample.removeprefix(name) for sample in histogram.samples(name)))
        return ("\n".join(lines) + "\n").encode("ascii")
