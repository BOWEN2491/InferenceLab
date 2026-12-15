import ctypes
import json
import os
import time
from contextlib import contextmanager, nullcontext
from ctypes import wintypes
from dataclasses import replace
from datetime import UTC, datetime
from math import isfinite
from pathlib import Path
from threading import Event, Lock

from .schema import ConfigError, GateRefused


STATUS_SCHEMA = "inferencelab.monitor.status/v2"
_FILETIME_EPOCH_TICKS = 504911232000000000


def process_start_ticks(pid: int) -> int:
    if os.name != "nt":
        raise OSError("monitor process identity requires Windows")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetProcessTimes.argtypes = (wintypes.HANDLE,) + (ctypes.POINTER(wintypes.FILETIME),) * 4
    kernel.GetProcessTimes.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.CloseHandle.restype = wintypes.BOOL
    handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        times = [wintypes.FILETIME() for _ in range(4)]
        if not kernel.GetProcessTimes(handle, *map(ctypes.byref, times)):
            raise ctypes.WinError(ctypes.get_last_error())
        creation, exit_time = times[:2]
        if exit_time.dwHighDateTime or exit_time.dwLowDateTime:
            raise OSError("process has exited")
        return (creation.dwHighDateTime << 32 | creation.dwLowDateTime) + _FILETIME_EPOCH_TICKS
    finally:
        kernel.CloseHandle(handle)


def _retry_read(read):
    for attempt in range(3):
        try:
            return read()
        except PermissionError:
            if attempt == 2:
                raise
            time.sleep(0.01)


class OllamaGate:
    """Use Baseline 04 readiness for each cold load and its runtime limits thereafter."""

    def __init__(self, monitor_dir, expected_run_id, max_age_s=2.0, clock_wall=time.time):
        if type(max_age_s) not in (int, float) or not isfinite(max_age_s) or not 0 < max_age_s <= 2:
            raise ConfigError("max_age_s must be in (0, 2]")
        self.monitor_dir = Path(monitor_dir)
        self.expected_run_id = expected_run_id
        self.max_age_s = max_age_s
        self.clock_wall = clock_wall
        self._last_seq = None
        self._lock = Lock()

    def check_running(self):
        with self._lock:
            # The monitor replaces status.json atomically; a concurrent replace can briefly
            # deny access on Windows. Retry only that I/O race; every content rule still applies.
            try:
                return _retry_read(self._read_status)
            except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
                raise GateRefused(f"could not verify monitor status: {exc}") from exc

    def _read_status(self):
        for marker in ("tripped", "release", "finish"):
            try:
                (self.monitor_dir / marker).lstat()
            except FileNotFoundError:
                continue
            raise GateRefused(f"monitor marker present: {marker}")

        status = json.loads((self.monitor_dir / "status.json").read_text(encoding="utf-8-sig"))
        if not isinstance(status, dict) or status.get("schema") != STATUS_SCHEMA:
            raise GateRefused("wrong monitor status schema")
        run_id = status.get("run_id")
        if (not isinstance(run_id, str) or len(run_id) != 32
            or any(character not in "0123456789abcdefABCDEF" for character in run_id)
            or run_id != self.expected_run_id):
            raise GateRefused("wrong monitor run_id")
        unix_ms = status.get("unix_ms")
        if type(unix_ms) is not int:
            raise GateRefused("invalid monitor unix_ms")
        age_ms = self.clock_wall() * 1000 - unix_ms
        if not -500 <= age_ms <= self.max_age_s * 1000:
            raise GateRefused(f"monitor timestamp outside permitted age: {age_ms:.1f} ms")
        seq = status.get("seq")
        if type(seq) is not int or seq < 0:
            raise GateRefused("invalid monitor seq")
        if self._last_seq is not None and seq < self._last_seq:
            raise GateRefused("monitor seq went backwards")
        self._last_seq = seq
        if (status.get("phase") != "INFERENCE" or status.get("inference_permit") is not True
            or status.get("tripped") is not False or status.get("faults") != []):
            raise GateRefused("monitor did not permit inference")
        pid = self._verify_process(status, "supervisor")
        if (status.get("profile") != "ollama" or status.get("permit") is not True
                or (self.monitor_dir / "stop-request").exists()):
            raise GateRefused("Ollama monitor did not permit inference")
        self._verify_process(status, "sampler")
        return {"monitor_run_id": run_id, "seq": seq, "phase": status["phase"],
                "age_ms": age_ms, "supervisor_pid": pid}

    @staticmethod
    def _verify_process(status, role):
        identity = status.get(role)
        if not isinstance(identity, dict):
            raise GateRefused(f"missing monitor {role}")
        pid, ticks = identity.get("pid"), identity.get("start_ticks")
        if (type(pid) is not int or not 0 < pid <= 0xFFFFFFFF
            or type(ticks) is not int or ticks <= 0):
            raise GateRefused(f"invalid monitor {role} identity")
        try:
            actual_ticks = process_start_ticks(pid)
        except OSError as exc:
            raise GateRefused(f"monitor {role} is unavailable: {exc}") from exc
        if abs(actual_ticks - ticks) > 10_000:
            raise GateRefused(f"monitor {role} creation time mismatch")
        return pid

    @contextmanager
    def register_active_client(self, request_id):
        path = self.monitor_dir / "active-client.json"
        identity = None
        data = None
        written = False
        try:
            try:
                pid = os.getpid()
                data = {
                    "pid": pid, "start_ticks": process_start_ticks(pid),
                    "run_id": self.expected_run_id, "request_id": request_id,
                    "registered_utc": datetime.now(UTC).isoformat(),
                }
                with path.open("x", encoding="utf-8") as stream:
                    identity = os.fstat(stream.fileno())
                    json.dump(data, stream)
                written = True
            except OSError as exc:
                raise GateRefused(f"could not register active client: {exc}") from exc
            yield
        finally:
            if identity is not None:
                try:
                    if os.path.samestat(identity, path.lstat()):
                        with path.open(encoding="utf-8") as stream:
                            same_file = (os.path.samestat(identity, os.fstat(stream.fileno())) and
                                         (not written or json.load(stream) == data))
                        if same_file and os.path.samestat(identity, path.lstat()):
                            path.unlink()
                except (FileNotFoundError, ValueError):
                    pass

    def _samples(self):
        samples = {}
        try:
            for name, max_age in (("ram", 3), ("gpu", 2.5), ("disk", 3), ("paging", 3), ("docker", 6)):
                path = self.monitor_dir / f"{name}.latest.json"
                sample = _retry_read(lambda: json.loads(path.read_text(encoding="utf-8-sig")))
                age = self.clock_wall() - datetime.fromisoformat(sample["utc"]).timestamp()
                if (not 0 <= age <= max_age or sample["run_id"] != self.expected_run_id
                        or sample["ok"] is not True or type(sample["consecutive"]) is not int
                        or sample["consecutive"] < 3):
                    raise GateRefused(f"Ollama {name} sample is stale, invalid or from another run")
                samples[name] = sample["value"]
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise GateRefused(f"could not verify latest Ollama probes: {exc}") from exc
        return samples

    def check_presend(self):
        self._samples()
        return self.check_running()

    def check_model_load(self):
        samples = self._samples()
        try:
            values = (samples["ram"]["available_mib"], samples["gpu"]["used_mib"],
                      samples["disk"]["c_free_bytes"])
            if (any(type(value) is not int or value < 0 for value in values)
                    or values[0] < 3072 or values[1] >= 500 or values[2] < 30_000_000_000):
                raise GateRefused(f"Ollama cold load failed RAM/VRAM/disk admission: {values}")
        except (KeyError, TypeError) as exc:
            raise GateRefused(f"Ollama cold load has malformed probes: {exc}") from exc
        return {**self.check_running(), "cold_load_ram_mib": values[0], "cold_load_vram_mib": values[1]}


class NullGate:
    """Gate for explicitly offline mock or fixture transports."""

    mode = "synthetic-fixture"
    deadline_utc = stop_file = None

    def check_presend(self):
        return {"mode": "synthetic-fixture"}

    check_running = check_presend

    def register_active_client(self, request_id):
        return nullcontext()


class CloudGate:
    """Bound local Linux dispatch independently of provider cleanup."""

    mode = "cloud-disposable"

    def __init__(self, deadline, stop_file, *, clock=time.monotonic, clock_wall=time.time):
        if (not isinstance(deadline, datetime) or deadline.tzinfo is None
                or deadline.utcoffset() != UTC.utcoffset(deadline)):
            raise ConfigError("cloud deadline must be an explicit UTC timestamp")
        self.deadline_utc = deadline.isoformat()
        self.stop_file = Path(stop_file)
        if not self.stop_file.is_absolute() or not self.stop_file.parent.is_dir():
            raise ConfigError("cloud stop file requires an absolute path with an existing parent")
        remaining = deadline.timestamp() - clock_wall()
        if not isfinite(remaining) or remaining <= 0:
            raise ConfigError("cloud deadline must be in the future")
        self.clock = clock
        self.cutoff = clock() + remaining
        self.interrupted = Event()

    def check_running(self):
        if self.interrupted.is_set():
            raise GateRefused("cloud run interrupted")
        if self.clock() >= self.cutoff:
            raise GateRefused("cloud experiment deadline reached")
        try:
            self.stop_file.lstat()
        except FileNotFoundError:
            if not self.stop_file.parent.is_dir():
                raise GateRefused("cloud stop file directory is unavailable") from None
            return {"mode": self.mode}
        except OSError as exc:
            raise GateRefused("cloud stop file could not be checked") from exc
        raise GateRefused("cloud stop file present")

    check_presend = check_running

    def bound_timeouts(self, timeouts):
        self.check_presend()
        remaining = self.cutoff - self.clock()
        if remaining <= 0:
            raise GateRefused("cloud experiment deadline reached")
        total = min(timeouts.total_s, remaining)
        return replace(timeouts, total_s=total, connect_s=min(timeouts.connect_s, total),
                       first_byte_s=min(timeouts.first_byte_s, total), stall_s=min(timeouts.stall_s, total))

    def register_active_client(self, request_id):
        return nullcontext()
