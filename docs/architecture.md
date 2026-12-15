# InferenceLab architecture

InferenceLab combines an asynchronous inference gateway, a deterministic serving control plane and a measurement harness. The Serving Flight Recorder projects committed serving facts to a read-only browser workspace. The project runs with model-free CPU workers locally and uses separate, preserved workflows for GPU experiments.

## System and ownership

~~~mermaid
flowchart LR
    Client --> Gateway
    Gateway --> Core["Control ledger: FIFO / routing / leases"]
    Gateway --> Pool["Managed CPU Mock workers"]
    Pool --> Core
    Core --> Observe["Telemetry projection"]
    Gateway --> Observe
    Observe --> Bench["Flight Recorder"]
    Observe --> Metrics["Prometheus text"]
    Archive["Read-only experiment archives"] --> Projection["Allowlisted evidence projection"]
    Projection --> Bench
~~~

The **data plane** in `src/inferencelab/serving.py::Gateway` accepts streaming completions, validates envelopes, operates upstream HTTP and relays SSE. It owns HTTP outcomes and gateway timing. Raw inference bodies never enter the observation boundary.

The **control plane** in `src/inferencelab/serving_core.py::Control` is transport-independent. Admission reserves a lease immediately when an eligible slot exists and FIFO permits it. Queued requests can expire. A reservation becomes dispatched exactly once. Interrupted dispatched work enters isolation; evidence for the same ticket can settle it. After an old owned process exits, the old lease remains accounted until a replacement generation qualifies. Capacity counts separate eligible free, ineligible free, active and quarantined slots.

`src/inferencelab/serving_pool.py::PoolGateway` operates the CPU worker processes, probes identity and manages lifecycle. A probe only supplies qualification and health evidence. An exact stop acknowledgement or verified generation exit supplies termination evidence. The gateway hands first-content, timing and client terminal facts to observers; these remain independent of execution termination and measurement validity.

Round-robin, least-occupancy and token-aware scoring share Control’s reservation mechanism. The token-aware input estimate is calculated by the C5 gateway in experiment context. C6 adds constrained cache affinity within its separate design. The CPU Demo uses least-occupancy. The frontend displays the committed candidate list and policy scores. Selection or exclusion reasons absent from telemetry stay unknown. [Telemetry schema](telemetry-schema.md)

## Request lifecycle

1. The Gateway validates the request and records ingress as the origin for live timing.
2. Control admits eligible work immediately when FIFO and capacity permit. Otherwise it queues or rejects according to the configured bounds.
3. Routing ranks eligible candidates at admission. Control reserves a worker-generation slot before dispatch.
4. The Gateway forwards streamed content and records the first delivered content and client outcome. These facts can precede proof of worker termination.
5. A lease settles on completion or verified termination. Ambiguous interrupted work stays quarantined until the applicable proof and generation conditions are met.

## Observation and delivery

`src/inferencelab/serving_telemetry.py::Telemetry` samples ledger state synchronously after a committed event, serializes allowlisted observations and queues subscriber notifications without awaiting observers. The event ring bounds bytes, records and subscriber memory. Snapshots and cursors align under an epoch. The companion `src/inferencelab/serving_metrics.py::Metrics` renders a fixed-label projection of the ledger and committed timings. [Metrics contract](metrics.md)

`src/inferencelab/flight_recorder_server.py::flight_recorder_app` mounts a built frontend after the existing loopback routes. The native server binds to loopback. The Docker composition binds inside its dedicated service and publishes only loopback on the host. Container ingress maps only its configured IPv4 bridge gateway and container loopback to the app’s existing loopback contract. Production HTML, assets, evidence, SSE and metrics share one origin. The workload generator is an independent CLI. `deploy/runpod/controller.py::main` and the sealed Pod entrypoint belong to the historical cloud experiment path.

The browser’s `frontend/src/telemetry.ts::reduceEvent` applies the same deterministic transition to valid live and recorded CPU frames. Absolute ledger assertions replace prior observations. Duplicates are ignored. Gaps and epoch changes require a fresh snapshot. The browser labels stale delivery separately from healthy idle behavior. After a live snapshot, the inspector can fetch retained lifecycle history through the bounded replay interface. This backfill enriches the event timeline while the snapshot remains authoritative for current state. [Replay contract](telemetry-schema.md)

Recorded CPU plays the actual bounded capture. C3 measured state is an aggregate time series. GPU replay renders request rows and recorded timestamps. It has no invented route candidates, health changes or lease releases. C3 simulation exposes existing summaries.

## Repository map and responsibility review

Each row lists the module’s authority or principal responsibility, then its most relevant callers and dependencies. Protected modules are described here to preserve the measured or sealed bytes.

| File | Classification and disposition | Responsibility, callers and dependencies |
| --- | --- | --- |
| `src/inferencelab/__init__.py` | Protected · Keep | Package marker and version. Python package imports. |
| `src/inferencelab/__main__.py` | Historical · Keep | Launches benchmark CLI. Calls `cli.py`. |
| `src/inferencelab/cli.py` | Historical · Document | Config validation, fixture/run/report command dispatch. Calls config, runners and reports. |
| `src/inferencelab/config.py` | Historical · Keep | Validates benchmark TOML and experiment plans. Called by CLI, runner and workload code. |
| `src/inferencelab/schema.py` | Protected · Keep | Request, stream and usage types. Imported by benchmark and serving HTTP paths. |
| `src/inferencelab/http.py` | Historical · Document | Benchmark streaming HTTP transport and connection tracing. Used by engine clients. |
| `src/inferencelab/engines.py` | Protected · Keep | Protocol adapters and parsing, over schema. Called by serving and historical benchmark code. |
| `src/inferencelab/engine_metrics.py` | Historical · Keep | Reads engine metrics and cache evidence. No CPU telemetry publication. |
| `src/inferencelab/gate.py` | Historical · Keep | Ollama and cloud workload readiness, resource and stop gates. Used by benchmark runners. |
| `src/inferencelab/workload.py` | Historical · Keep | Deterministic workload generation, token identity and calibration. Used by Phase B, C5 and C6. |
| `src/inferencelab/fixtures.py` | Historical · Keep | Synthetic transport and benchmark fixture setup. Called by offline CLI. |
| `src/inferencelab/runner.py` | Historical · Document | Phase B experiment runner, workload windows and storage. Context is the benchmark CLI; separate from C7 study. |
| `src/inferencelab/storage.py` | Historical · Keep | Benchmark raw and manifest persistence outside the checkout. Used by runner and CLI. |
| `src/inferencelab/analysis.py` | Historical · Keep | Phase B timings, Type 7 summaries and comparison rules. Called by CLI and reporting. |
| `src/inferencelab/report.py` | Historical · Keep | Generates summaries and optional plots from historical benchmark records. |
| `src/inferencelab/ollama_benchmark.py` | Historical · Keep | Historical Ollama process and monitor integration. Used by the PowerShell launch workflow. |
| `src/inferencelab/serving.py` | Protected · Keep | Gateway, dialogue validation, streaming relay and timings. Calls Control and protocol adapter; used by Demo and experiment gateways. |
| `src/inferencelab/serving_core.py` | Protected · Keep | Owns admission, FIFO, route choice, leases and generation ledger. Called by Gateway, worker lifecycle and simulation. |
| `src/inferencelab/serving_pool.py` | Protected · Keep | Owns local worker process lifecycle and qualification. Builds on Gateway and MockProfile. |
| `src/inferencelab/serving_mock.py` | Protected · Keep | CPU execution and private identity, health and stop endpoints. Child of the pool. |
| `src/inferencelab/serving_bench.py` | Protected · Keep | C1 benchmark, kernel-bound Uvicorn fixtures and open-loop arrival driver. Reused by Demo and C7. |
| `src/inferencelab/serving_cpu_demo.py` | Protected · Keep | Native CPU app, fault staging, bounded load and recording. Composes pool and telemetry; consumed by Flight Recorder. |
| `src/inferencelab/serving_telemetry.py` | Protected · Keep | Owns observation ordering, retention, security gates and SSE publication. Reads authoritative state. |
| `src/inferencelab/serving_metrics.py` | Protected · Keep | Fixed-label counters, ledger gauges and histogram rendering. Used by telemetry. |
| `src/inferencelab/serving_study.py` | Historical · Keep | C3 steady/overload runs and held-out simulation comparisons. Uses pool, benchmark and simulated Control. |
| `src/inferencelab/serving_sim.py` | Historical · Keep | C3 simulated requests and service times against the real Control algorithm. |
| `src/inferencelab/serving_vllm.py` | Protected · Keep | C4 engine binding, generation proof and protocol adapter. Historical C4/C5/C6 only. |
| `src/inferencelab/serving_c4.py` | Protected · Keep | C4 frozen GPU gateway and controlled experiment commands. |
| `src/inferencelab/serving_c5.py` | Protected · Document | C5 routing study, ReplicaGateway, attested token weights and protocol. C6 inherits this setup. |
| `src/inferencelab/serving_c5_run.py` | Protected · Keep | C5 historical command and sealed artifact orchestration. |
| `src/inferencelab/serving_c6.py` | Protected · Keep | C6 cache-affinity policy, qualification and matched block experiment. |
| `src/inferencelab/serving_telemetry_study.py` | Protected · Keep | C7 manifest, randomized arms, checkpointing and workload orchestration. Windows native implementation. |
| `src/inferencelab/serving_study_guard.py` | Protected · Keep | Windows Job Object ownership, private commit guards, working-set and CPU accounting. |
| `src/inferencelab/serving_telemetry_analysis.py` | Protected · Keep | C7 arrival reconciliation, nearest-rank metrics and paired bootstrap analysis. |
| `src/inferencelab/flight_recorder_server.py` | Runtime · Keep | Static mounting and loopback composition. Imports CPU Demo and telemetry only. |
| `deploy/runpod/controller.py` | Protected · Document | Historical cloud authorization, snapshot seal, lifecycle and billing guards. |
| `deploy/runpod/pod.sh` | Protected · Keep | Cloud experiment entrypoint. The original GPU execution path stays sealed. |
| `deploy/runpod/launch.ps1` | Protected · Keep | Historical authorization wrapper for the cloud controller. |
| `scripts/launch/Invoke-OllamaBenchmark.ps1` | Historical · Keep | Historical Ollama local launch and sample collection workflow. |
| `scripts/lib/Common.ps1` | Historical · Document | Script-scoped path, process and evidence helpers for the PowerShell launch and monitor. Context supplies the exception. |
| `scripts/monitor/Invoke-OllamaMonitor.ps1` | Historical · Keep | Historical independent Ollama monitor. |
| `frontend/src/main.tsx` | Frontend · Keep | Workspace navigation, theme and evidence loading. |
| `frontend/src/telemetry.ts` | Frontend · Keep | Wire shape, cursor validation and deterministic projection. |
| `frontend/src/live-telemetry.ts` | Frontend · Keep | Same-origin SSE transport, retries and liveness. |
| `frontend/src/evidence-data.ts` | Frontend · Keep | Public derivative loading, types and coverage boundary. |
| `frontend/src/bench.tsx` | Frontend · Keep | Live and recorded Bench composition, linked selection. |
| `frontend/src/topology.tsx` | Frontend · Keep | Accessible SVG of admission, queue, router and recorded worker states. |
| `frontend/src/inspectors.tsx` | Frontend · Keep | Request/worker inspectors, outcomes and actual route record. |
| `frontend/src/historical-replay.tsx` | Frontend · Keep | Measured aggregates, request spans and time controls. No ledger reconciliation. |
| `frontend/src/plots.tsx` | Frontend · Keep | Stateless SVG for observed serving counters. |
| `frontend/src/evidence.tsx` | Frontend · Keep | Evidence ledger, paired intervals, null envelope and Recharts denominators. |
| `frontend/src/workstation.css` | Frontend · Keep | Theme and responsive layout. |
| `frontend/vite.config.ts` | Delivery · Keep | Production build and source-map policy. |
| `tools/audit.py` | Historical · Document | Historical S4 Ollama evidence audit and comparison. |
| `tools/check_architecture.py` | Delivery · Keep | Read-only architecture, protection and public candidate checks. |
| `tools/verify_telemetry_study.py` | Delivery · Keep | Recalculates and verifies frozen C7 evidence without running workloads. |
| `tools/build_flight_recorder_evidence.py` | Delivery · Keep | Allowlisted bundle and golden fixture projection from archived records. |

### Dependency direction and protected evidence

Runtime flows from the composition through Demo → Pool → Gateway and Control; observation reads those facts and can fail independently. The CPU runtime, Telemetry and frontend-serving path have no transitive imports from historical GPU orchestration or heavyweight inference libraries. The browser speaks the public telemetry schema and never writes operational state. The local architecture checker validates Python AST dependency closure; runtime import tests exercise both observer modes.

**ReplicaGateway stays in C5.** `src/inferencelab/serving_c5.py::ReplicaGateway` relies on pinned settings and model/version, freshly attested prompt counts, token weights and fallback byte estimates. `src/inferencelab/serving_c6.py::CacheGateway` inherits its qualified path. Both historical source trees are sealed and the active CPU import closure is already clean. A move would alter the sealed entry source without demonstrated full Linux execution and historical equivalence gains. The observed C7 version is identified by a full-source manifest, separate from the internal Git HEAD.

The generic names `runner.py`, `http.py`, `cli.py`, `analysis.py`, `storage.py`, `main.tsx` and `Common.ps1` are documented exceptions. Their enclosing package or tool, historical command references, and existing callers provide the scope.

## Experiment index and source reading order

| Read | Engineering question to answer |
| --- | --- |
| Benchmark plan → `src/inferencelab/workload.py::WorkloadGenerator` → `src/inferencelab/runner.py::ExperimentRunner` → `src/inferencelab/analysis.py::summarize` | Which preprocessing and denominator define a reproducible experiment? |
| `src/inferencelab/serving.py::Gateway` → `src/inferencelab/serving_core.py::Control` → Pool and Mock | What evidence allows a slot to be reserved, isolated and reused? |
| C3 study and simulation → C4 gateway → C5 and C6 | Which control responsibilities stayed stable while serving engines and research questions changed? |
| Telemetry → Metrics → `frontend/src/telemetry.ts::reduceEvent` → Bench | How can a read-only consumer reconnect without inventing state or accepting gaps? |
| C7 study and guard → `src/inferencelab/serving_telemetry_analysis.py::analyze` → Evidence | Why are six matched blocks the statistical unit even with thousands of requests? |

Phase B uses benchmark plans in `experiments/plans/` and distinguishes Ollama, vLLM and SGLang. C3 calibrates CPU queueing and tests a held-out simulation; accuracy remains unaccepted. C4 measures a pinned single GPU Gateway; C5 compares two independent replicas; C6 studies bounded cache affinity. C7 is a Windows-native CPU Mock measurement. [Measurement semantics](measurement-semantics.md)
