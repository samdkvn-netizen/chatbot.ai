"""Công cụ chẩn đoán và theo dõi Soak Test nhẹ cho Berry AI trên Windows 11.

Nguyên tắc:
- Chỉ chạy theo yêu cầu (CLI), KHÔNG chạy nền liên tục.
- Chỉ đọc (read-only): KHÔNG ghi database production, KHÔNG mở micro thu âm,
  KHÔNG nạp mô hình AI, KHÔNG thay đổi cấu hình hay ACL.
- Không yêu cầu thư viện bên ngoài (chỉ dùng Python 3.10 stdlib + tùy chọn
  ``nvidia-smi`` / ``pyaudio`` nếu có sẵn).

Ví dụ:
    # Ảnh chụp trạng thái hiện tại:
    python tools/berry_diagnostics.py --snapshot

    # Theo dõi soak test 30 phút (mỗi 30 giây 1 mẫu, xuất CSV):
    python tools/berry_diagnostics.py --soak --duration-min 30 --interval-sec 30 --out reports/soak_30m.csv
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import sqlite3
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import config  # noqa: E402



def get_system_memory_mb() -> dict:
    """Đọc RAM tổng và RAM khả dụng qua Windows GlobalMemoryStatusEx."""
    if os.name != "nt":
        return {"total_mb": None, "available_mb": None, "used_pct": None}
    try:
        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return {
                "total_mb": round(stat.ullTotalPhys / (1024 * 1024), 1),
                "available_mb": round(stat.ullAvailPhys / (1024 * 1024), 1),
                "used_pct": int(stat.dwMemoryLoad),
            }
    except Exception:
        pass
    return {"total_mb": None, "available_mb": None, "used_pct": None}


def get_gpu_vram() -> dict:
    """Đọc VRAM và GPU utilization qua ``nvidia-smi`` nếu có."""
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return {"available": False}
        line = res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            return {
                "available": True,
                "name": parts[0],
                "vram_used_mib": float(parts[1]),
                "vram_total_mib": float(parts[2]),
                "gpu_util_pct": float(parts[3]),
            }
    except Exception:
        pass
    return {"available": False}



def get_berry_processes() -> list[dict]:
    """Liệt kê tiến trình Python đang chạy ``berry_app.py`` trên Windows."""
    if os.name != "nt":
        return []
    ps_cmd = (
        "Get-CimInstance Win32_Process -Filter \"Name LIKE 'python%'\" | "
        "Where-Object { $_.CommandLine -match 'berry_app\\.py' } | "
        "Select-Object ProcessId, WorkingSetSize, ThreadCount, HandleCount, KernelModeTime, UserModeTime | "
        "ConvertTo-Json -Compress"
    )
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=4.0,
            check=False,
        )
        raw = (res.stdout or "").strip()
        if res.returncode != 0 or not raw:
            return []
        parsed = json.loads(raw)
        items = parsed if isinstance(parsed, list) else [parsed]
        out: list[dict] = []
        for it in items:
            if not isinstance(it, dict):
                continue
            ws = float(it.get("WorkingSetSize") or 0)
            out.append(
                {
                    "pid": int(it.get("ProcessId") or 0),
                    "rss_mb": round(ws / (1024 * 1024), 2),
                    "threads": int(it.get("ThreadCount") or 0),
                    "handles": int(it.get("HandleCount") or 0),
                    "cpu_time_s": round(
                        (
                            float(it.get("KernelModeTime") or 0)
                            + float(it.get("UserModeTime") or 0)
                        )
                        / 1e7,
                        2,
                    ),
                }
            )
        return out
    except Exception:
        return []



def check_ollama(base_url: str = "http://127.0.0.1:11434") -> dict:
    """Kiểm tra trạng thái Ollama local (read-only HTTP GET, timeout 2s)."""
    info = {
        "reachable": False,
        "default_model": config.MODEL,
        "default_model_present": False,
        "loaded_models": [],
    }
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        info["reachable"] = True
        names = [str(m.get("name") or "") for m in data.get("models", [])]
        info["default_model_present"] = any(
            n == config.MODEL or n.startswith(config.MODEL.split(":")[0])
            for n in names
        )
    except Exception:
        return info

    try:
        with urllib.request.urlopen(f"{base_url}/api/ps", timeout=2.0) as resp:
            ps = json.loads(resp.read().decode("utf-8", errors="replace"))
        info["loaded_models"] = [
            str(m.get("name") or "") for m in ps.get("models", [])
        ]
    except Exception:
        pass
    return info


def check_sqlite(db_path: Path | None = None) -> dict:
    """Kiểm tra SQLite ở chế độ CHỈ ĐỌC (mode=ro)."""
    path = Path(db_path) if db_path is not None else config.DB_PATH
    if not path.is_file():
        return {"exists": False, "path": str(path)}
    out: dict = {
        "exists": True,
        "path": str(path),
        "size_kb": round(path.stat().st_size / 1024.0, 1),
    }
    try:
        conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
        try:
            qc = conn.execute("PRAGMA quick_check").fetchone()
            out["quick_check"] = str(qc[0]) if qc else "unknown"
            jm = conn.execute("PRAGMA journal_mode").fetchone()
            out["journal_mode"] = str(jm[0]) if jm else "unknown"
            uv = conn.execute("PRAGMA user_version").fetchone()
            out["user_version"] = int(uv[0]) if uv else 0
            tables = {
                str(r[0])
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "memories" in tables:
                out["memories_active"] = int(
                    conn.execute("SELECT COUNT(*) FROM memories WHERE active=1").fetchone()[0]
                )
            if "events" in tables:
                out["events_count"] = int(
                    conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
                )
        finally:
            conn.close()
    except sqlite3.Error as exc:
        out["error"] = str(exc)
    return out


def check_audio_readiness() -> dict:
    """Kiểm tra sẵn sàng thiết bị âm thanh & model TTS/STT (không thu âm)."""
    vosk_dir = config.BASE / "models" / "stt"
    vosk_found = vosk_dir.is_dir() and any(vosk_dir.iterdir())
    out: dict = {
        "piper_model_exists": config.PIPER_MODEL.is_file(),
        "piper_config_exists": config.PIPER_CONFIG.is_file(),
        "vosk_model_exists": vosk_found,
        "pyaudio_available": False,
        "input_devices": 0,
        "output_devices": 0,
        "default_input": None,
        "default_output": None,
    }
    try:
        import pyaudio

        pa = pyaudio.PyAudio()
        try:
            out["pyaudio_available"] = True
            count = pa.get_device_count()
            in_cnt = 0
            out_cnt = 0
            for idx in range(count):
                info = pa.get_device_info_by_index(idx)
                if int(info.get("maxInputChannels") or 0) > 0:
                    in_cnt += 1
                if int(info.get("maxOutputChannels") or 0) > 0:
                    out_cnt += 1
            out["input_devices"] = in_cnt
            out["output_devices"] = out_cnt
            try:
                out["default_input"] = str(
                    pa.get_default_input_device_info().get("name") or ""
                )
            except Exception:
                pass
            try:
                out["default_output"] = str(
                    pa.get_default_output_device_info().get("name") or ""
                )
            except Exception:
                pass
        finally:
            pa.terminate()
    except Exception:
        pass
    return out


def check_log_errors(log_path: Path | None = None, *, tail_lines: int = 200) -> dict:
    """Đếm số dòng ERROR/CRITICAL trong phần cuối file log (không in nội dung nhạy cảm)."""
    path = Path(log_path) if log_path is not None else config.LOG_PATH
    if not path.is_file():
        return {"exists": False, "path": str(path), "error_lines": 0}
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        recent = lines[-tail_lines:]
        err_cnt = sum(
            1 for ln in recent if (" ERROR " in ln or " CRITICAL " in ln or "Traceback" in ln)
        )
        return {
            "exists": True,
            "path": str(path),
            "size_kb": round(path.stat().st_size / 1024.0, 1),
            "total_lines": len(lines),
            "error_lines_in_tail": err_cnt,
        }
    except OSError:
        return {"exists": True, "path": str(path), "error_lines_in_tail": -1}



def collect_snapshot(
    *,
    db_path: Path | None = None,
    log_path: Path | None = None,
    skip_audio: bool = False,
) -> dict:
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "system_memory": get_system_memory_mb(),
        "gpu": get_gpu_vram(),
        "berry_processes": get_berry_processes(),
        "ollama": check_ollama(),
        "sqlite": check_sqlite(db_path),
        "audio": {"skipped": True} if skip_audio else check_audio_readiness(),
        "logs": check_log_errors(log_path),
    }


def run_soak_monitor(
    *,
    duration_minutes: float = 30.0,
    interval_seconds: float = 30.0,
    out_csv: Path | None = None,
    max_samples: int | None = None,
    db_path: Path | None = None,
    log_path: Path | None = None,
) -> list[dict]:
    """Thu thập mẫu định kỳ không xâm lấn (mặc định mỗi 30 giây, tối thiểu 10 giây)."""
    interval = max(10.0, float(interval_seconds))
    deadline = time.monotonic() + max(0.0, float(duration_minutes) * 60.0)
    rows: list[dict] = []
    fieldnames = [
        "timestamp",
        "berry_process_count",
        "berry_rss_mb",
        "berry_threads",
        "berry_handles",
        "berry_cpu_time_s",
        "system_ram_avail_mb",
        "gpu_vram_used_mib",
        "gpu_util_pct",
        "ollama_reachable",
        "log_error_lines_tail",
    ]

    csv_file = None
    writer = None
    if out_csv is not None:
        out_path = Path(out_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        csv_file = out_path.open("w", encoding="utf-8", newline="")
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()

    try:
        while True:
            snap = collect_snapshot(db_path=db_path, log_path=log_path, skip_audio=True)
            procs = snap["berry_processes"]
            gpu = snap["gpu"]
            row = {
                "timestamp": snap["timestamp"],
                "berry_process_count": len(procs),
                "berry_rss_mb": round(sum(p["rss_mb"] for p in procs), 2),
                "berry_threads": sum(p["threads"] for p in procs),
                "berry_handles": sum(p["handles"] for p in procs),
                "berry_cpu_time_s": round(sum(p["cpu_time_s"] for p in procs), 2),
                "system_ram_avail_mb": snap["system_memory"].get("available_mb"),
                "gpu_vram_used_mib": gpu.get("vram_used_mib") if gpu.get("available") else None,
                "gpu_util_pct": gpu.get("gpu_util_pct") if gpu.get("available") else None,
                "ollama_reachable": int(bool(snap["ollama"].get("reachable"))),
                "log_error_lines_tail": snap["logs"].get("error_lines_in_tail", 0),
            }
            rows.append(row)
            if writer is not None:
                writer.writerow(row)
                csv_file.flush()
            if max_samples is not None and len(rows) >= max_samples:
                break
            now = time.monotonic()
            if now >= deadline:
                break
            time.sleep(min(interval, max(0.0, deadline - now)))
    except KeyboardInterrupt:
        pass
    finally:
        if csv_file is not None:
            csv_file.close()
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Berry AI Diagnostics & Soak Monitor")
    parser.add_argument("--snapshot", action="store_true", help="Chụp trạng thái hiện tại một lần")
    parser.add_argument("--json", action="store_true", help="Xuất định dạng JSON")
    parser.add_argument("--soak", action="store_true", help="Theo dõi soak test định kỳ")
    parser.add_argument("--duration-min", type=float, default=30.0, help="Thời lượng soak (phút)")
    parser.add_argument("--interval-sec", type=float, default=30.0, help="Chu kỳ lấy mẫu (>= 10 giây)")
    parser.add_argument("--out", type=str, default="", help="Đường dẫn file CSV xuất kết quả soak")
    args = parser.parse_args(argv)

    if args.soak:
        out_path = Path(args.out) if args.out else None
        rows = run_soak_monitor(
            duration_minutes=args.duration_min,
            interval_seconds=args.interval_sec,
            out_csv=out_path,
        )
        print(f"Soak monitor completed: {len(rows)} sample(s).")
        return 0

    snap = collect_snapshot()
    if args.json:
        print(json.dumps(snap, ensure_ascii=False, indent=2))
    else:
        print(f"=== Berry AI Diagnostics ({snap['timestamp']}) ===")
        print(f"Python       : {snap['python']} (CPU cores: {snap['cpu_count']})")
        mem = snap["system_memory"]
        print(f"System RAM   : {mem['available_mb']} MB free / {mem['total_mb']} MB total ({mem['used_pct']}% used)")
        gpu = snap["gpu"]
        if gpu.get("available"):
            print(f"GPU          : {gpu['name']} | VRAM {gpu['vram_used_mib']}/{gpu['vram_total_mib']} MiB | Util {gpu['gpu_util_pct']}%")
        else:
            print("GPU          : nvidia-smi unavailable")
        print(f"Berry Procs  : {len(snap['berry_processes'])} running")
        for p in snap["berry_processes"]:
            print(f"  PID={p['pid']} RSS={p['rss_mb']} MB Threads={p['threads']} Handles={p['handles']} CPU={p['cpu_time_s']}s")
        ol = snap["ollama"]
        print(f"Ollama       : reachable={ol['reachable']} model={ol['default_model']} present={ol['default_model_present']} loaded={ol['loaded_models']}")
        sq = snap["sqlite"]
        print(f"SQLite (ro)  : exists={sq.get('exists')} quick_check={sq.get('quick_check')} wal={sq.get('journal_mode')} ver={sq.get('user_version')} active_mem={sq.get('memories_active')}")
        au = snap["audio"]
        print(f"Audio/Voice  : in={au.get('input_devices')} out={au.get('output_devices')} piper={au.get('piper_model_exists')} vosk={au.get('vosk_model_exists')}")
        lg = snap["logs"]
        print(f"Logs         : exists={lg.get('exists')} size={lg.get('size_kb')} KB tail_errors={lg.get('error_lines_in_tail')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
