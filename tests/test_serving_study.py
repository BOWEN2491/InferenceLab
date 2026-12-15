import asyncio
from time import perf_counter

import pytest

pytest.importorskip("starlette")
pytest.importorskip("uvicorn")

from inferencelab.serving import Settings, gateway_app
from inferencelab.serving_bench import loopback, open_loop
from inferencelab.serving_mock import mock_app
from inferencelab.serving_sim import Service, calibrate, simulate
from inferencelab.serving_study import _normalize, checked_rows, propose_slo, saturation, summarize


def test_complete_arrival_denominator_and_window_drain():
    offsets = [0, 0.5, 0.75, 1, 1.25]
    plan = {"name": "accounting", "role": "holdout", "offsets_s": offsets, "windows": [
        {"name": "warmup", "start_s": 0.0, "end_s": 0.5, "rate": 2},
        {"name": "steady", "start_s": 0.5, "end_s": 1.5, "rate": 4},
    ]}
    rows = []
    for i, (result, status, first, end) in enumerate((
        ("success", 200, 0.04, 0.08), ("success", 200, 0.57, 0.63),
        ("rejected", 429, None, 0.76), ("missed", None, None, None),
        ("success", 200, 1.40, 1.51),
    )):
        sent = None if result == "missed" else offsets[i] + 0.01
        rows.append({"arrival": i, "planned_at": offsets[i], "request_id": str(i),
                     "launched_at": sent, "sent_at": sent, "result": result, "status": status,
                     "first_content_at": first, "ended_at": end})
    run = {"plan": plan, "requests": rows, "gateway_traces": [], "state_changes": [
        {"changed_at": 0.4, "queue_depth": 2, "active": 1, "isolated": 0},
        {"changed_at": 0.60, "queue_depth": 1, "active": 1, "isolated": 0},
        {"changed_at": 1.5, "queue_depth": 3, "active": 1, "isolated": 0},
    ]}
    summary = summarize(run, {"ttfc_ms": 180, "e2e_ms": 300})
    steady = summary["windows"]["steady"]
    assert steady["outcomes"] == {"success": 2, "queue_full": 1, "missed": 1}
    assert steady["planned"] == 4 and steady["sent"] == 3
    assert steady["slo_rate"] == 0.5 and steady["slo_goodput_rps_in_window"] == 1
    assert steady["slo_met_after_window"] == 1
    assert steady["peak_queue"] == 2
    assert steady["e2e"]["p95_ms"] == pytest.approx(260)
    assert summary["drain"]["terminals"] == 1
    assert saturation([run | {"summary": summary}])["steady_rates"] == {4: "inconclusive"}
    with pytest.raises(ValueError, match="reconcile"):
        checked_rows(run | {"requests": rows[:-1]})


def test_simulates_actual_core_fifo_expiry_recovery_and_replay():
    plan = {"name": "burst", "role": "holdout", "offsets_s": [0, 0.01, 0.02, 0.3], "windows": [
        {"name": "overload", "start_s": 0.0, "end_s": 0.10, "rate": 30},
        {"name": "recovery", "start_s": 0.10, "end_s": 0.50, "rate": 2.5},
    ]}
    samples = (Service(0, .025, .18, .19),)
    settings = {"model": "c1-mock", "total": 1}
    limits = {"capacity": {"worker": 1}, "queue_limit": 1, "queue_timeout": 0.13}
    result = simulate(plan, samples, settings, limits, 33)
    assert result == simulate(plan, samples, settings, limits, 33)
    assert [row["status"] for row in result["requests"]] == [200, 504, 429, 200]
    assert [trace["dispatched_at"] for trace in result["gateway_traces"]] == [0, None, None, .3]
    summary = summarize(result, {"ttfc_ms": 30, "e2e_ms": 200})
    assert summary["windows"]["overload"]["peak_queue"] == 1
    assert summary["windows"]["overload"]["peak_active"] == 1
    assert summary["overload_recovery"]["overload_queue_clear_ms"] == pytest.approx(40)
    assert summary["overload_recovery"]["overload_terminal_clear_ms"] == pytest.approx(90)
    assert summary["windows"]["recovery"]["slo_rate"] == 1
    with pytest.raises(ValueError, match="held-out"):
        simulate(plan | {"role": "calibration"}, samples, settings, limits, 33)


def test_real_http_trace_calibrates_joint_service_samples():
    async def exercise():
        settings = Settings()
        traces = []
        offsets = [0.05, 0.22, 0.39]
        async with loopback(mock_app(settings)) as worker:
            async with loopback(gateway_app(worker, settings, trace=traces.append)) as url:
                origin = perf_counter() + 0.10
                rows = await open_loop(url, offsets, .3, settings, start=origin)
        plan = {"name": "calibration", "role": "calibration", "offsets_s": offsets, "windows": [
            {"name": "warmup", "start_s": 0.0, "end_s": 0.1, "rate": 10},
            {"name": "steady", "start_s": 0.1, "end_s": 0.6, "rate": 4},
        ]}
        measured = {"plan": plan, "requests": [_normalize(row, origin) for row in rows],
                    "gateway_traces": [_normalize(trace, origin) for trace in traces]}
        samples = calibrate(measured)
        assert len(samples) == 2 and all(0 < sample.release <= sample.terminal for sample in samples)
        assert propose_slo(measured)["ttfc_ms"] > 0
        with pytest.raises(ValueError, match="calibration arrivals"):
            calibrate(measured | {"plan": plan | {"role": "holdout"}})

    asyncio.run(exercise())
