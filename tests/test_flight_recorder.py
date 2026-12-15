"""Integration checks for composition, the public projection and the protected CPU import boundary."""

import asyncio
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import httpx
from starlette.responses import JSONResponse

from inferencelab.flight_recorder_server import ContainerIngress, flight_recorder_app
from inferencelab.serving_core import Control
from inferencelab.serving_telemetry import Telemetry

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "frontend/tests/telemetry-golden.json"


def test_flight_recorder_import_closure():
    code = """
import sys
class Boundary:
    def find_spec(self, fullname, *args):
        if fullname.startswith(('inferencelab.serving_c4', 'inferencelab.serving_c5',
                               'inferencelab.serving_c6', 'inferencelab.serving_vllm',
                               'torch', 'vllm', 'sglang', 'deploy.runpod')):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Boundary())
from inferencelab.flight_recorder_server import flight_recorder_app
"""
    package_parent = Path(importlib.util.find_spec("inferencelab").origin).resolve().parents[1]
    subprocess.run([sys.executable, "-B", "-c", code], check=True,
                   env=os.environ | {"PYTHONPATH": str(package_parent)})


def test_static_mount_keeps_authoritative_routes(tmp_path):
    (tmp_path / "index.html").write_text("<title>Serving Flight Recorder</title>", encoding="utf-8")
    app = flight_recorder_app(tmp_path)

    async def exercise():
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 9090))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            assert "Serving Flight Recorder" in (await client.get("/")).text
            assert (await client.get("/api/v1/telemetry/snapshot")).json()["ledger"]["revision"] == 0
            assert (await client.get("/metrics")).headers["content-type"].startswith("text/plain")
            assert (await client.post("/api/v1/telemetry/snapshot")).status_code == 405
            assert (await client.post("/_pool/worker/drain")).status_code in (404, 405)

    asyncio.run(exercise())


def test_container_bridge_translation_is_explicit():
    async def source(scope, receive, send):
        await JSONResponse({"client": scope["client"][0]})(scope, receive, send)

    async def exercise():
        app = ContainerIngress(source, "172.21.0.1")
        for ip, host, result in (("172.21.0.1", "127.0.0.1", 200), ("127.0.0.1", "localhost", 200),
                                 ("172.21.0.2", "127.0.0.1", 403), ("172.21.0.1", "bad.example", 403)):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, client=(ip, 1234)), base_url=f"http://{host}:8765"
            ) as client:
                response = await client.get("/")
                assert response.status_code == result
                if result == 200:
                    assert response.json() == {"client": "127.0.0.1"}

    asyncio.run(exercise())


def test_golden_projection_shape_matches_python_publisher():
    rows = json.loads(GOLDEN.read_bytes())["events"]
    core = Control()
    telemetry = Telemetry(lambda: core)
    core.observer = telemetry
    assert core.qualify("generation", "session")
    request = core.open("request", 1, 3)
    core.admit(request, 1.01)
    live_route = list(telemetry.ring.values())[-1]
    projected_route = next(row["data"] for row in rows if row["event"] == "route_committed")
    payload = json.loads(live_route.split(b"\ndata: ", 1)[1])
    assert payload.keys() == projected_route.keys()
    assert payload["decision"].keys() == projected_route["decision"].keys()
    assert telemetry.snapshot().keys() == rows[0]["data"].keys()
    assert [row["data"]["sequence"] for row in rows] == list(range(rows[0]["data"]["sequence"],
                                                                  rows[-1]["data"]["sequence"] + 1))
    assert rows[0]["data"]["ledger"]["leases"] == []
    assert next(row for row in rows if row["event"] == "generation_replaced")["data"]["released_leases"]
