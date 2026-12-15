"""Windows process ownership, host resource checks and study exclusivity.

Responsibilities: own process trees via Job Objects, measure their CPU and RSS, and
hold a host-wide mutex. Non-responsibilities: workload scheduling and result recovery.
Authority: Windows accounting. Invariant: no termination against an inferred PID.
"""

import ctypes as c
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from ctypes import wintypes as w

SIZE = c.c_size_t
I64 = c.c_longlong
DWORD = w.DWORD
MIB = 1024**2


class BasicLimits(c.Structure):
    _fields_ = [("process_time", I64), ("job_time", I64), ("flags", DWORD),
                ("working_min", SIZE), ("working_max", SIZE), ("process_count", DWORD),
                ("affinity", SIZE), ("priority", DWORD), ("scheduling", DWORD)]


class ExtendedLimits(c.Structure):
    _fields_ = [("basic", BasicLimits), ("io", c.c_ulonglong * 6), ("process_commit", SIZE),
                ("job_commit", SIZE), ("peak_process_commit", SIZE), ("peak_job_commit", SIZE)]


class Accounting(c.Structure):
    _fields_ = [("user", I64), ("kernel", I64), ("period_user", I64), ("period_kernel", I64),
                ("faults", DWORD), ("total", DWORD), ("active", DWORD), ("terminated", DWORD)]


class Members(c.Structure):
    _fields_ = [("assigned", DWORD), ("listed", DWORD), ("pids", SIZE * 64)]


class Memory(c.Structure):
    _fields_ = [("length", DWORD), ("load", DWORD), ("physical", SIZE), ("available", SIZE),
                ("pagefile", SIZE), ("pagefree", SIZE), ("virtual", SIZE), ("virtualfree", SIZE),
                ("extended", SIZE)]


class ProcessMemory(c.Structure):
    _fields_ = [("length", DWORD), ("faults", DWORD), ("peak_rss", SIZE), ("rss", SIZE),
                ("quota", SIZE * 4), ("pagefile", SIZE), ("peak_pagefile", SIZE)]


def windows_api():
    if os.name != "nt" or c.sizeof(SIZE) != 8:
        raise RuntimeError("the study watchdog requires 64-bit Windows and nested Job Objects")
    dll = c.WinDLL("kernel32", use_last_error=True)
    functions = {
        "CreateJobObjectW": (w.HANDLE, (w.LPVOID, w.LPCWSTR)),
        "AssignProcessToJobObject": (w.BOOL, (w.HANDLE, w.HANDLE)),
        "SetInformationJobObject": (w.BOOL, (w.HANDLE, DWORD, w.LPVOID, DWORD)),
        "QueryInformationJobObject": (w.BOOL, (w.HANDLE, DWORD, w.LPVOID, DWORD, w.LPVOID)),
        "CreateMutexW": (w.HANDLE, (w.LPVOID, w.BOOL, w.LPCWSTR)),
        "ReleaseMutex": (w.BOOL, (w.HANDLE,)),
        "WaitForSingleObject": (DWORD, (w.HANDLE, DWORD)),
        "CloseHandle": (w.BOOL, (w.HANDLE,)),
        "OpenProcess": (w.HANDLE, (DWORD, w.BOOL, DWORD)),
        "IsProcessInJob": (w.BOOL, (w.HANDLE, w.HANDLE, c.POINTER(w.BOOL))),
        "K32GetProcessMemoryInfo": (w.BOOL, (w.HANDLE, w.LPVOID, DWORD)),
        "GlobalMemoryStatusEx": (w.BOOL, (w.LPVOID,)),
        "GetSystemTimes": (w.BOOL, (w.LPVOID, w.LPVOID, w.LPVOID)),
    }
    for name, (result, args) in functions.items():
        function = getattr(dll, name)
        function.restype = result
        function.argtypes = args
    return dll


def check(value):
    if not value:
        raise c.WinError(c.get_last_error())
    return value


@contextmanager
def exclusive():
    api = windows_api()
    handle = check(api.CreateMutexW(None, False, r"Global\InferenceLab.C7.TelemetryStudy"))
    try:
        if api.WaitForSingleObject(handle, 0) not in (0, 0x80):
            raise RuntimeError("another C7 experiment owns the host mutex")
        try:
            yield
        finally:
            check(api.ReleaseMutex(handle))
    finally:
        check(api.CloseHandle(handle))


def preflight(path, limits):
    api = windows_api()
    memory = Memory(length=c.sizeof(Memory))
    check(api.GlobalMemoryStatusEx(c.byref(memory)))
    cores = os.cpu_count() or 1
    disk = min(shutil.disk_usage(path).free, shutil.disk_usage(sys.executable).free)
    if (cores < limits["min_cpu_count"] or memory.available < limits["min_available_mib"] * MIB
            or disk < limits["min_disk_mib"] * MIB):
        raise RuntimeError(f"host resource guard tripped: cpu={cores}, ram={memory.available // MIB} MiB, "
                           f"free disk={disk // MIB} MiB")
    return dict(cpu_count=cores, ram_total_mib=memory.physical // MIB,
                ram_available_mib=memory.available // MIB, disk_free_mib=disk // MIB)


def host_cpu_counters():
    api = windows_api()
    idle, kernel, user = (c.c_ulonglong() for _ in range(3))
    check(api.GetSystemTimes(c.byref(idle), c.byref(kernel), c.byref(user)))
    return idle.value, kernel.value + user.value


def native_python(arguments, **kwargs):
    """Launch the actual interpreter and preserve the already selected venv."""
    return subprocess.Popen([sys._base_executable, *arguments],
                            env=os.environ | {"__PYVENV_LAUNCHER__": sys.executable}, **kwargs)


class OwnedJob:
    def __init__(self, *, process_limit, commit_mib):
        self.api = windows_api()
        self.handle = check(self.api.CreateJobObjectW(None, None))
        limits = ExtendedLimits()
        # Kill on last close, active process limit and aggregate private commit limit.
        limits.basic.flags = 0x2000 | 0x8 | 0x200
        limits.basic.process_count = process_limit
        limits.job_commit = commit_mib * MIB
        try:
            check(self.api.SetInformationJobObject(self.handle, 9, c.byref(limits), c.sizeof(limits)))
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self.handle:
            check(self.api.CloseHandle(self.handle))
            self.handle = None

    def start(self, arguments, output):
        """The bootstrap blocks on stdin until its process handle has joined the job."""
        bootstrap = ("import runpy,sys; gate=sys.stdin.buffer.read(1); "
                     "sys.exit(71) if gate != b'G' else None; "
                     "sys.argv=sys.argv[1:]; runpy.run_module(sys.argv[0],run_name='__main__',alter_sys=True)")
        with output.open("xb") as log:
            process = native_python(["-c", bootstrap, *arguments], stdin=subprocess.PIPE,
                                    stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            check(self.api.AssignProcessToJobObject(self.handle, int(process._handle)))
            with process.stdin as pipe:
                pipe.write(b"G")
            return process
        except BaseException:
            process.stdin.close()
            process.kill()
            process.wait(timeout=5)
            raise

    def _query(self, kind, result):
        check(self.api.QueryInformationJobObject(self.handle, kind, c.byref(result), c.sizeof(result), None))
        return result

    def cpu_and_active(self):
        account = self._query(1, Accounting())
        return (account.user + account.kernel) / 10_000_000, account.active

    def rss(self):
        members = self._query(3, Members())
        result = 0
        for pid in members.pids[:members.listed]:
            process = self.api.OpenProcess(0x1000, False, pid)
            if process:
                try:
                    present = w.BOOL()
                    check(self.api.IsProcessInJob(process, self.handle, c.byref(present)))
                    memory = ProcessMemory(length=c.sizeof(ProcessMemory))
                    if present and self.api.K32GetProcessMemoryInfo(process, c.byref(memory), c.sizeof(memory)):
                        result += memory.rss
                finally:
                    check(self.api.CloseHandle(process))
        return result
