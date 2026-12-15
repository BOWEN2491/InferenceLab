# Prometheus-compatible metrics

`GET /metrics` uses 0.0.4 Prometheus text and the same-origin loopback rule. The CPU Demo emits these metrics when observation is enabled. The Flight Recorder polls the retention ratio while viewing the Bench live source. Formal C7 used its separately frozen 1 Hz scraper in arm C.

Names start with `inferencelab_`. `requests_total` counts Gateway outcomes once. `queue_depth`, `leases`, `free_slots` and `workers` are gauges projected from the current authoritative ledger. `generation_replacements_total` counts committed qualified replacements. `telemetry_retention_ratio` reports entry and byte bounds separately. `telemetry_dropped_events_total` and `telemetry_resynchronizations_total` expose bounded observation loss and recovery.

`queue_wait_seconds`, `gateway_ttfc_seconds` and `gateway_e2e_seconds` are cumulative-bucket histograms. Each series has a `+Inf` bucket, count and sum. Queue timing is committed FIFO residence. Gateway TTFC runs from gateway entry to successful first-content ASGI write; E2E runs from entry to terminal handling. The formal C7 client-side latencies use a different origin and denominator. [Measurement semantics](measurement-semantics.md)

Labels are restricted to fixed enums for phase-specific counters, state, eligibility, retention limit, recovery reason and histogram boundary. Read-only scrapes do not increment serving counters. Logical occupancy and free slots describe Gateway dispatch, so collection contains no GPU-utilization or KV-cache claim.
