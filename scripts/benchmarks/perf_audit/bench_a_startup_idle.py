"""Benchmark A: Startup, 5-minute uninstrumented Idle, and Idle cProfile/tracemalloc.

Runs BerryWindow against an isolated temporary copy of data/ (BERRY_DATA_DIR) so
production SQLite, chat_history.json, and face_config.json are NEVER modified.
"""

from __future__ import annotations

import cProfile
import io
import json
import os
import pstats
import shutil
import sys
import threading
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import win_metrics

ISOLATED_DIR = win_metrics.create_isolated_data_dir(ROOT)
os.environ["BERRY_DATA_DIR"] = str(ISOLATED_DIR)


def _format_pstats(prof: cProfile.Profile, sort_by: str, limit: int = 20) -> list[dict]:
    ps = pstats.Stats(prof)
    ps.sort_stats(sort_by)
    rows = []
    for func in ps.fcn_list[:limit]:
        cc, nc, tt, ct, _callers = ps.stats[func]
        filename, lineno, funcname = func
        try:
            rel = str(Path(filename).resolve().relative_to(ROOT))
        except Exception:
            rel = filename
        rows.append(
            {
                "file": rel,
                "line": lineno,
                "func": funcname,
                "ncalls": nc,
                "prim_calls": cc,
                "tottime_ms": round(tt * 1000.0, 3),
                "cumtime_ms": round(ct * 1000.0, 3),
            }
        )
    return rows


def main() -> None:
    report: dict[str, object] = {
        "benchmark": "A_startup_and_idle",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "isolated_data_dir": str(ISOLATED_DIR),
        "vram_before": win_metrics.get_nvidia_vram(),
        "ollama_ps_before": win_metrics.get_ollama_ps(),
    }

    t_proc_start = time.perf_counter()
    mem_start = win_metrics.get_process_memory_mb()

    t0 = time.perf_counter()
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    t_qt_import = time.perf_counter() - t0

    t0 = time.perf_counter()
    import berry_app
    from core import config, tts

    t_berry_import = time.perf_counter() - t0
    mem_after_import = win_metrics.get_process_memory_mb()

    t0 = time.perf_counter()
    qt_app = QApplication.instance() or QApplication(["berry_perf_audit"])
    cfg = berry_app.load_json(config.CONFIG_PATH, {})
    hist = berry_app.load_json(config.HISTORY_PATH, [])
    window = berry_app.BerryWindow(cfg, hist)
    window._no_persist = True
    t_window_init = time.perf_counter() - t0

    t0 = time.perf_counter()
    window.show()
    qt_app.processEvents()
    t_first_show = time.perf_counter() - t0
    t_total_startup = time.perf_counter() - t_proc_start

    mem_after_startup = win_metrics.get_process_memory_mb()
    timers_startup = win_metrics.list_active_qtimers(window)
    threads_startup = {
        "python_count": threading.active_count(),
        "os_count": win_metrics.get_os_thread_count(),
        "python_names": win_metrics.list_python_threads(),
    }

    report["startup"] = {
        "qt_import_ms": round(t_qt_import * 1000.0, 2),
        "berry_import_ms": round(t_berry_import * 1000.0, 2),
        "window_init_ms": round(t_window_init * 1000.0, 2),
        "first_show_ms": round(t_first_show * 1000.0, 2),
        "total_startup_ms": round(t_total_startup * 1000.0, 2),
        "mem_start_mb": mem_start,
        "mem_after_import_mb": mem_after_import,
        "mem_after_startup_mb": mem_after_startup,
        "threads_startup": threads_startup,
        "qtimers_startup": timers_startup,
    }
    print(f"[Startup] total={t_total_startup*1000:.1f}ms, RSS={mem_after_startup['rss_mb']}MB, Private={mem_after_startup['private_mb']}MB", flush=True)

    cpu_meter = win_metrics.CpuMeter()
    startup_5s_done = {"done": False}
    QTimer.singleShot(5000, lambda: startup_5s_done.__setitem__("done", True))
    while not startup_5s_done["done"]:
        qt_app.processEvents()
        time.sleep(0.005)
    cpu_first_5s = cpu_meter.sample()
    mem_after_5s = win_metrics.get_process_memory_mb()
    report["after_5s_post_startup"] = {
        "cpu": cpu_first_5s,
        "mem_mb": mem_after_5s,
        "piper_loaded": tts.is_piper_loaded(),
        "python_threads": threading.active_count(),
        "os_threads": win_metrics.get_os_thread_count(),
        "python_thread_names": win_metrics.list_python_threads(),
    }
    print(f"[+5s] CPU(1core)={cpu_first_5s['cpu_pct_1core']}%, CPU(total)={cpu_first_5s['cpu_pct_total']}%, RSS={mem_after_5s['rss_mb']}MB, piper_loaded={tts.is_piper_loaded()}", flush=True)

    idle_duration_s = 300
    sample_interval_s = 15
    idle_samples: list[dict] = []

    idle_meter = win_metrics.CpuMeter()
    sample_meter = win_metrics.CpuMeter()
    t_idle_start = time.perf_counter()
    next_sample = t_idle_start + sample_interval_s

    print(f"[Idle] Starting {idle_duration_s}s uninstrumented idle measurement...", flush=True)
    while True:
        qt_app.processEvents()
        now = time.perf_counter()
        elapsed = now - t_idle_start
        if now >= next_sample or elapsed >= idle_duration_s:
            s_cpu = sample_meter.sample()
            s_mem = win_metrics.get_process_memory_mb()
            timers_now = win_metrics.list_active_qtimers(window)
            active_timers = [t for t in timers_now if t["active"]]
            sample = {
                "t_s": round(elapsed, 1),
                "rss_mb": s_mem["rss_mb"],
                "private_mb": s_mem["private_mb"],
                "peak_rss_mb": s_mem["peak_rss_mb"],
                "cpu_pct_1core": s_cpu["cpu_pct_1core"],
                "cpu_pct_total": s_cpu["cpu_pct_total"],
                "python_threads": threading.active_count(),
                "os_threads": win_metrics.get_os_thread_count(),
                "active_qtimers": len(active_timers),
                "total_qtimers": len(timers_now),
                "face_low_power": bool(getattr(window._face, "_low_power", False)),
                "proactive_state": str(getattr(window, "_proactive_state", "")),
                "speaking": bool(getattr(window, "_speaking", False)),
                "busy": bool(getattr(window, "_busy", False)),
            }
            idle_samples.append(sample)
            print(
                f"  [Idle t={sample['t_s']:5.1f}s] RSS={sample['rss_mb']}MB Priv={sample['private_mb']}MB "
                f"CPU1={sample['cpu_pct_1core']}% CPUtot={sample['cpu_pct_total']}% "
                f"Th(py/os)={sample['python_threads']}/{sample['os_threads']} "
                f"QTimers(act/tot)={sample['active_qtimers']}/{sample['total_qtimers']} "
                f"low_pwr={sample['face_low_power']} proact={sample['proactive_state']}",
                flush=True,
            )
            next_sample += sample_interval_s
        if elapsed >= idle_duration_s:
            break
        time.sleep(0.005)

    idle_total_cpu = idle_meter.sample()
    report["idle_5min"] = {
        "duration_s": round(time.perf_counter() - t_idle_start, 2),
        "overall_cpu": idle_total_cpu,
        "samples": idle_samples,
        "timers_end": win_metrics.list_active_qtimers(window),
        "threads_end": win_metrics.list_python_threads(),
        "vram_after_idle": win_metrics.get_nvidia_vram(),
        "ollama_ps_after_idle": win_metrics.get_ollama_ps(),
    }

    print("[Profile] Running 15s cProfile on active idle GUI loop...", flush=True)
    window._face.set_low_power(False)
    prof = cProfile.Profile()
    t_prof_start = time.perf_counter()
    prof.enable()
    while time.perf_counter() - t_prof_start < 15.0:
        qt_app.processEvents()
        time.sleep(0.002)
    prof.disable()
    prof_wall = time.perf_counter() - t_prof_start

    report["idle_cprofile_15s"] = {
        "wall_s": round(prof_wall, 3),
        "top20_tottime": _format_pstats(prof, "tottime", 20),
        "top20_cumtime": _format_pstats(prof, "cumtime", 20),
        "top20_ncalls": _format_pstats(prof, "calls", 20),
    }

    print("[Tracemalloc] Running 10s tracemalloc diff on active idle GUI loop...", flush=True)
    tracemalloc.start(10)
    snap1 = tracemalloc.take_snapshot()
    t_tm = time.perf_counter()
    while time.perf_counter() - t_tm < 10.0:
        qt_app.processEvents()
        time.sleep(0.002)
    snap2 = tracemalloc.take_snapshot()
    cur_traced, peak_traced = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    diffs = snap2.compare_to(snap1, "lineno")
    top_allocs = []
    for stat in diffs[:15]:
        top_allocs.append(
            {
                "location": str(stat.traceback[0]),
                "size_diff_kb": round(stat.size_diff / 1024.0, 2),
                "size_kb": round(stat.size / 1024.0, 2),
                "count_diff": stat.count_diff,
                "count": stat.count,
            }
        )
    report["idle_tracemalloc_10s"] = {
        "current_kb": round(cur_traced / 1024.0, 2),
        "peak_kb": round(peak_traced / 1024.0, 2),
        "top15_alloc_diffs": top_allocs,
    }

    try:
        window.close()
        qt_app.processEvents()
    except Exception:
        pass

    out_path = RESULTS_DIR / "bench_a_startup_idle.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Done] Saved to {out_path}", flush=True)

    try:
        shutil.rmtree(ISOLATED_DIR, ignore_errors=True)
    except Exception:
        pass


if __name__ == "__main__":
    main()
