# InferenceLab — LLM Serving & Performance Engineering Lab

InferenceLab studies how an asynchronous LLM gateway schedules requests, accounts for capacity, routes work across replicas and recovers from worker failures. The **Serving Flight Recorder** exposes these mechanisms through a read-only browser workspace. The local demo runs model-free CPU Mock workers. The research collection includes real GPU inference measurements and historical GPU request spans.

| Engineering area | What to inspect |
| --- | --- |
| LLM serving architecture | Bounded FIFO admission, three studied routing policies, lease quarantine and generation-aware recovery. The historical GPU studies used two independent A40 replicas. |
| Performance engineering | Controlled Linux loopback reproduction of first-content forwarding with TCP_NODELAY, from about 41.7 ms to 0.033–0.039 ms. |
| Reliability and observability | Live read-only topology, request and worker inspectors, recorded recovery, resumable SSE and Prometheus-compatible metrics. |
| Measurement-driven research | 4,315 successful real-model measurements and a separate 48-run CPU Mock telemetry overhead study with 57,599 successful requests. |

![Live CPU Mock traffic in the Serving Flight Recorder](docs/images/flight-recorder-bench.png)

## Quick start on Windows

From the checkout root in PowerShell, use Python 3.12 with the Windows Python launcher (py -3.12), and Node.js 22.12 or later with npm. Setup downloads the pinned CPU serving dependencies and frontend lockfile dependencies from PyPI and npm. The demo needs no model downloads, GPU, Docker or cloud account.

~~~powershell
py -3.12 -m venv .venv
$labPython = (Resolve-Path '.venv/Scripts/python.exe').Path
& $labPython -m pip install -r deploy/cpu-serving/requirements-py312.txt
Push-Location frontend
npm ci
npm run build
Pop-Location
~~~

If you already built the frontend and prepared a Python 3.12 serving environment, set `$labPython` to that environment's executable and skip the setup above. Verify and start the lab from the repository root.

~~~powershell
& $labPython -c "import sys, uvicorn; print(sys.executable, uvicorn.__version__)"
$env:PYTHONPATH = (Resolve-Path src).Path
& $labPython -m inferencelab.flight_recorder_server --port 8765
~~~

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). In a separate terminal at the repository root, use the same Python executable for the bounded workload. The example uses the virtual environment from the setup block.

~~~powershell
$labPython = (Resolve-Path '.venv/Scripts/python.exe').Path
$env:PYTHONPATH = (Resolve-Path src).Path
& $labPython -m inferencelab.serving_cpu_demo load http://127.0.0.1:8765 --count 80 --rate 22
~~~

Press Ctrl+C in the server terminal to stop the local service. While it is running, [readiness](http://127.0.0.1:8765/ready) and [Prometheus metrics](http://127.0.0.1:8765/metrics) are available on the same loopback origin.

Choose **Recorded CPU Mock** in Bench to play or scrub a captured cancellation and recovery. Select a worker, request or event to link the topology and inspector. The **Evidence** tab gives coverage, denominators, provenance and the empirical null-control envelope. Observations and the external load generator use the same CPU service.

![C7 paired working-set intervals and empirical null envelope](docs/images/flight-recorder-evidence.png)

## Delivery and verification

The frontend uses React, TypeScript, Vite, SVG and Recharts. Starlette and Uvicorn serve the built frontend, Gateway, CPU worker pool, SSE and metrics on one origin. The browser sends only observation GETs. The experimental CPU and GPU commands have separate measurement and deployment contracts.

The CPU-only container is configured as one non-root service with a loopback-published port and a readiness check. Compose config was validated offline. Local image build and startup are pending.

~~~sh
docker compose config --quiet
docker compose up --build
# Optional load from inside the same service. The browser has no workload controls.
docker compose exec -T lab python -m inferencelab.serving_cpu_demo load http://127.0.0.1:8765 --count 40 --rate 15
docker compose down
~~~

The configured CPU GitHub Actions workflow includes Python 3.12, frontend checks, native browser integration and a container smoke test. Full Linux regression, Docker runtime and remote Actions execution are pending. For Windows checks after the quick start:

~~~powershell
& $labPython -m pip install -e ".[serving,test,report]"
& $labPython -m pip check
& $labPython -m pytest -q -rs
& $labPython tools/check_architecture.py --check
npm --prefix frontend run typecheck
npm --prefix frontend test
~~~

Windows reports platform skips for historical Linux process groups and Pod shell simulations. Local evidence in this delivery comes from the existing CPU runtime and the reviewed archive, with no repeat of the formal study.

## Research results and limits

- **Real model:** Phase B 1,227; C4 224; C5 1,766; C6 1,098. The C4 count includes the separately labeled concurrency measurements. CPU Mock samples and warmups are outside this total.
- **C7 CPU Mock:** 48 valid runs, 57,600 scheduled, 57,599 successful. In the lower-load Windows configuration, the observer-plus-subscriber-and-scraper arm increased sampled peak working set by about 2.20 MiB (+1.63%). Its 95% paired interval was 1.79–3.16 MiB, above the 1.21 MiB null-control envelope. The observer-only memory contrast also cleared. The delay, throughput and CPU-time contrasts remained inconclusive.
- **TCP_NODELAY:** The controlled CPU reproduction identifies a socket-level mechanism. The C4 and C5 GPU phase populations are not a matched causal comparison.
- **Coverage:** C3 simulation accuracy remains unaccepted, C5/C6 routing superiority remains inconclusive, and physical GPU cancellation latency remains unknown. The Windows CPU Mock findings are specific to the measured configuration.

The historical GPU views replay recorded request spans. They provide time and outcome evidence from the recorded workloads. The live topology shows the current CPU Mock service.

The local Ollama benchmark baseline used Ollama 0.40.21 and qwen3.5:0.8b-q8_0. The historical R3.2 work verified SGLang CUDA 12.9 on hardware and a vLLM E04 paired trial on the same Pod. Those archived benchmarks are separate from the native CPU lab.

## Repository guide

| Path | Purpose |
| --- | --- |
| src/inferencelab/ | Serving, telemetry, benchmark and historical experiment code |
| frontend/ | Flight Recorder and the reviewed evidence projection |
| tests/ and tools/ | Regression, contract checks, read-only evidence verification and architecture checks |
| experiments/ and deploy/ | Benchmark plans and separated execution configurations |
| docs/ | Source map, contracts, methods and evidence limits |

[Architecture and source reading order](docs/architecture.md) · [Telemetry schema](docs/telemetry-schema.md) · [Metrics](docs/metrics.md) · [Measurement semantics](docs/measurement-semantics.md) · [Release notes](docs/release-notes.md)

## License

Copyright 2026 Bowen Zheng. The original project source is licensed under the [Apache License 2.0](LICENSE). See [Third-party and evidence scope](docs/third-party.md) for separately attributed dependencies, screenshots, fixtures and research material.
