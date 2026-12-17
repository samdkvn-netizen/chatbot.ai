"""Windows Process API & GPU/Ollama metrics helper for Berry performance audit.

Does not modify any product code or production data.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path


class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


class FILETIME(ctypes.Structure):
    _fields_ = [
        ("dwLowDateTime", wintypes.DWORD),
        ("dwHighDateTime", wintypes.DWORD),
    ]


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_psapi = ctypes.WinDLL("psapi", use_last_error=True)

_kernel32.GetCurrentProcess.restype = wintypes.HANDLE
_kernel32.GetCurrentProcess.argtypes = []
_kernel32.OpenProcess.restype = wintypes.HANDLE
_kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
_kernel32.CloseHandle.restype = wintypes.BOOL
_kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
_kernel32.GetProcessTimes.restype = wintypes.BOOL
_kernel32.GetProcessTimes.argtypes = [
    wintypes.HANDLE,
    ctypes.POINTER(FILETIME),
    ctypes.POINTER(FILETIME),
    ctypes.POINTER(FILETIME),
    ctypes.POINTER(FILETIME),
]
_kernel32.GlobalMemoryStatusEx.restype = wintypes.BOOL
_kernel32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MEMORYSTATUSEX)]
_kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
_kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
_psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
_psapi.GetProcessMemoryInfo.argtypes = [
    wintypes.HANDLE,
    ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX),
    wintypes.DWORD,
]


def _filetime_to_seconds(ft: FILETIME) -> float:
    val = (ft.dwHighDateTime << 32) | ft.dwLowDateTime
    return val / 10_000_000.0


def get_process_memory_mb(pid: int | None = None) -> dict[str, float]:
    """Return RSS (WorkingSet), Peak RSS, and PrivateBytes in MiB via Win32 API."""
    if pid is None or pid == os.getpid():
        handle = _kernel32.GetCurrentProcess()
        close_handle = False
    else:
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = _kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        close_handle = True
        if not handle:
            return {"rss_mb": 0.0, "peak_rss_mb": 0.0, "private_mb": 0.0}
    try:
        counters = PROCESS_MEMORY_COUNTERS_EX()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
        ok = _psapi.GetProcessMemoryInfo(
            handle, ctypes.byref(counters), ctypes.sizeof(counters)
        )
        if not ok:
            return {"rss_mb": 0.0, "peak_rss_mb": 0.0, "private_mb": 0.0}
        mb = 1024.0 * 1024.0
        return {
            "rss_mb": round(counters.WorkingSetSize / mb, 2),
            "peak_rss_mb": round(counters.PeakWorkingSetSize / mb, 2),
            "private_mb": round(counters.PrivateUsage / mb, 2),
        }
    finally:
        if close_handle:
            _kernel32.CloseHandle(handle)


def get_process_cpu_seconds(pid: int | None = None) -> tuple[float, float]:
    """Return (user_seconds, kernel_seconds) for the process via GetProcessTimes."""
    if pid is None or pid == os.getpid():
        handle = _kernel32.GetCurrentProcess()
        close_handle = False
    else:
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = _kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        close_handle = True
        if not handle:
            return (0.0, 0.0)
    try:
        creation, exit_t, kernel_t, user_t = FILETIME(), FILETIME(), FILETIME(), FILETIME()
        ok = _kernel32.GetProcessTimes(
            handle,
            ctypes.byref(creation),
            ctypes.byref(exit_t),
            ctypes.byref(kernel_t),
            ctypes.byref(user_t),
        )
        if not ok:
            return (0.0, 0.0)
        return (_filetime_to_seconds(user_t), _filetime_to_seconds(kernel_t))
    finally:
        if close_handle:
            _kernel32.CloseHandle(handle)


class CpuMeter:
    """Measure process CPU utilization (% of total system and % of 1 core)."""

    def __init__(self, pid: int | None = None) -> None:
        self._pid = pid
        self._ncpu = max(1, os.cpu_count() or 1)
        self._t0 = time.perf_counter()
        self._u0, self._k0 = get_process_cpu_seconds(pid)

    def sample(self) -> dict[str, float]:
        t1 = time.perf_counter()
        u1, k1 = get_process_cpu_seconds(self._pid)
        wall = max(1e-6, t1 - self._t0)
        du = max(0.0, u1 - self._u0)
        dk = max(0.0, k1 - self._k0)
        total_cpu = du + dk
        self._t0, self._u0, self._k0 = t1, u1, k1
        return {
            "wall_s": round(wall, 3),
            "cpu_s": round(total_cpu, 4),
            "user_s": round(du, 4),
            "kernel_s": round(dk, 4),
            "cpu_pct_1core": round((total_cpu / wall) * 100.0, 2),
            "cpu_pct_total": round((total_cpu / (wall * self._ncpu)) * 100.0, 2),
        }


def get_system_memory_mb() -> dict[str, float]:
    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    _kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    mb = 1024.0 * 1024.0
    return {
        "total_mb": round(st.ullTotalPhys / mb, 1),
        "avail_mb": round(st.ullAvailPhys / mb, 1),
        "load_pct": float(st.dwMemoryLoad),
    }


def get_os_thread_count(pid: int | None = None) -> int:
    """Count OS threads for process via CreateToolhelp32Snapshot."""
    target_pid = pid or os.getpid()
    TH32CS_SNAPTHREAD = 0x00000004

    class THREADENTRY32(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ThreadID", wintypes.DWORD),
            ("th32OwnerProcessID", wintypes.DWORD),
            ("tpBasePri", wintypes.LONG),
            ("tpDeltaPri", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
        ]

    _kernel32.Thread32First.restype = wintypes.BOOL
    _kernel32.Thread32First.argtypes = [wintypes.HANDLE, ctypes.POINTER(THREADENTRY32)]
    _kernel32.Thread32Next.restype = wintypes.BOOL
    _kernel32.Thread32Next.argtypes = [wintypes.HANDLE, ctypes.POINTER(THREADENTRY32)]

    snap = _kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0)
    if snap == wintypes.HANDLE(-1).value:
        return -1
    count = 0
    try:
        entry = THREADENTRY32()
        entry.dwSize = ctypes.sizeof(THREADENTRY32)
        if _kernel32.Thread32First(snap, ctypes.byref(entry)):
            while True:
                if entry.th32OwnerProcessID == target_pid:
                    count += 1
                if not _kernel32.Thread32Next(snap, ctypes.byref(entry)):
                    break
    finally:
        _kernel32.CloseHandle(snap)
    return count


def get_nvidia_vram() -> dict[str, object]:
    """Query nvidia-smi for GPU VRAM usage."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return {"ok": False}
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "ok": True,
            "gpu": parts[0],
            "vram_total_mib": int(parts[1]),
            "vram_used_mib": int(parts[2]),
            "vram_free_mib": int(parts[3]),
            "gpu_util_pct": int(parts[4]),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def get_ollama_ps() -> dict[str, object]:
    """Query local Ollama /api/ps endpoint (bypassing system proxy for localhost)."""
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open("http://127.0.0.1:11434/api/ps", timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = []
        for m in data.get("models", []):
            models.append(
                {
                    "name": m.get("name"),
                    "size_mb": round((m.get("size") or 0) / (1024 * 1024), 2),
                    "size_vram_mb": round((m.get("size_vram") or 0) / (1024 * 1024), 2),
                }
            )
        return {"ok": True, "models": models}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def create_isolated_data_dir(project_root: Path) -> Path:
    """Copy production data/ into a temporary isolated folder for read/write benchmarking.

    Production data/berry.db, data/chat_history.json, data/face_config.json are NEVER modified.
    """
    tmp_dir = Path(tempfile.mkdtemp(prefix="berry_perf_audit_"))
    src_data = project_root / "data"
    for fname in ("berry.db", "chat_history.json", "face_config.json", "lich_cua_toi.xlsx"):
        src = src_data / fname
        if src.is_file():
            shutil.copy2(src, tmp_dir / fname)
    (tmp_dir / "logs").mkdir(exist_ok=True)
    (tmp_dir / "voice").mkdir(exist_ok=True)
    return tmp_dir


def list_active_qtimers(root_obj) -> list[dict[str, object]]:
    """Inspect active QTimer children under a QObject (e.g., BerryWindow)."""
    from PySide6.QtCore import QTimer

    timers = []
    for t in root_obj.findChildren(QTimer):
        parent = t.parent()
        timers.append(
            {
                "active": bool(t.isActive()),
                "interval_ms": int(t.interval()),
                "single_shot": bool(t.isSingleShot()),
                "parent_class": type(parent).__name__ if parent is not None else "None",
                "object_name": t.objectName() or "",
            }
        )
    return timers


def list_python_threads() -> list[str]:
    return [f"{th.name}(daemon={th.daemon})" for th in threading.enumerate()]
