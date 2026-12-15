# v0.1.0 — Initial Research Preview

## Project overview

InferenceLab is an LLM serving and performance engineering lab combining asynchronous serving, a deterministic control plane, multi-replica routing research, reproducible measurement workflows, and a read-only observability workbench.

## Core engineering contributions

- Asynchronous LLM serving gateway with FIFO admission, bounded queueing, and lease-based capacity accounting.
- Cancellation quarantine and generation-aware worker recovery.
- Multi-replica routing research, including load and constrained cache-affinity policies.
- Bounded telemetry and resumable server-sent events consumed by the React and TypeScript Serving Flight Recorder.
- Controlled benchmarking, evidence verification, and release artifacts with explicit measurement scope.

## Verified release scope

The Windows native runtime uses two model-free CPU Mock workers. Verification covered dependency installation and production build in a clean environment, backend and frontend integration, bounded HTTP request processing, SSE and metrics, Chromium integration, graceful shutdown, worker cleanup, and release of the listening port.

## Historical research evidence

- The historical research phases recorded 4,315 successful real-model inference measurements. They include multi-replica GPU serving experiments.
- The separate Windows CPU Mock telemetry study had 48 valid runs and 57,599 successful requests out of 57,600 scheduled arrivals. Selected sampled peak working-set contrasts cleared the empirical null envelope. Delay, throughput, and CPU-time contrasts were inconclusive.
- A controlled TCP_NODELAY loopback reproduction isolated a first-content forwarding mechanism. Its results apply to the controlled loopback test.

## Known limitations

- Live local observation uses model-free CPU Mock workers. Historical GPU views replay recorded evidence.
- Docker image build and runtime, full Linux regression, and remote GitHub Actions execution remain unverified. Compose configuration was validated offline.
- C3 simulation accuracy remains unaccepted. C5/C6 routing or cache-affinity superiority remains inconclusive.
- The preview includes reviewed derivatives and synthetic fixtures. Original private research archives are out of scope for publication. Independent recomputation from the original C7 raw records requires the private archives.
- One historical C3 calibration test experienced an intermittent failure in clean-environment verification. Four isolated reruns and the subsequent serial full regression passed. The root cause was not established.

[Windows quick start](../README.md#quick-start-on-windows) · [Architecture](architecture.md) · [Measurement semantics](measurement-semantics.md) · [Third-party and evidence scope](third-party.md)
