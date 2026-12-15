# Measurement semantics

## Origins, outcomes and percentiles

| Phase | Timing origin and endpoint | Sample and analysis |
| --- | --- | --- |
| Phase B, E01–E05 | Benchmark client request clock to first visible content or verified terminal. Strict TTFT and token ITL require token-level evidence; a protocol event or decoded content chunk alone does not provide either. | Phase-specific workloads and eligibility. `src/inferencelab/analysis.py::summarize` uses Hyndman–Fan Type 7 inclusive interpolation. |
| C1 | HTTP request send starts the client clock. TTFC is first visible content and E2E is the completed client response. Launch and send skew are tracked separately. | CPU fixture transport baseline. The phase helper reports ordinary median and nearest-rank p95. |
| C3, C5, C6 | Client delays start at scheduled arrival, including launch and queue delay. In-window goodput counts eligible terminal completions inside the scheduled window. C5/C6 explicitly reconcile causal stop and validity separately. | C3 CPU, C5/C6 real model. Nearest-rank tails for successful planned arrivals. Preserve phase-specific warmup, holdout, overload and recovery windows. |
| C4 | Client start just before HTTP execution to first accepted content frame or terminal. Gateway-side relay captures upstream-to-client separately. | Paired direct/gateway periods and distinct concurrency exploration. The 224 successful measured rows include 160 paired rows and 64 concurrency rows. Warmup is separate. |
| C7 Gateway histograms | Gateway entry to first successful content ASGI write or terminal handling. FIFO wait comes from the ledger. | Live observation covers eligible timing fields, using fixed histogram buckets. It has a different denominator and origin from the formal C7 client latencies. |
| C7 formal study | Client planned arrival to successful first content and verified terminal; throughput counts successful requests terminal inside the planned window. | Windows-native CPU Mock. Use nearest rank `ceil(p*N)` for P50/P95/P99. Success latency pairs exclude missed or failed arrivals. A/A′/B/C are matched within each randomized block. |

In C7, `scheduled` includes all planned arrivals, `sent` requires the client’s HTTP request-header send trace, `terminal` requires a recorded client terminal, and `successful` requires validated complete response framing. A run can reconcile despite a missed schedule observation. `valid measurement` depends on usable timing and protocol evidence. These labels are independent from physical execution termination and lease release.

## Formal C7 design and interpretation

48 valid runs, two rates (12.25 and 21.44 requests/s), four arms and six repeated matched blocks per rate. One arm had one missed arrival. The underlying load calibration found a 23–26 req/s bracket, consistent with the earlier 20–26 req/s C3 bracket. The frozen rates are 50% and 87.5% of the calibration bracket midpoint, rounded to two decimals.

Use median paired differences within load. Bootstrap the six block differences with 10,000 seeded resamples and form 95% percentile intervals. Relative differences divide by the control arm for each block. The largest absolute `A′−A` block difference defines the null envelope. An intervention interval clears only when its full absolute interval falls outside that envelope. The 72 paired rows include 18 null summaries and 54 intervention contrasts. Two L1 peak-memory contrasts cleared. No equivalence margin was frozen.

CPU time is Windows accounting for the serving job, including gateway and workers, divided by sent requests. Peak RSS here is the maximum aggregate process working set sampled at 4 Hz over the serving job. The job’s private-commit guard is a separate control. SSE delivery was timed from publication to headless decode. Ring retention used 1 Hz scrapes. The L1 memory difference applies to the full configured observer modes and does not isolate one data structure.

Separate denominators apply to 4,315 real-model successes, C3’s 3,240 measured CPU Mock scheduled arrivals, and C7’s 57,600 planned arrivals with 57,599 successful client pairs. Warmup, Pilot and Calibration are separate populations. C5/C6 routing superiority remains inconclusive and physical GPU cancellation latency remains unknown. The C7 results only support the measured Windows CPU configuration.
