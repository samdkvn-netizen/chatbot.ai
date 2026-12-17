"""Before/After FaceCanvas Benchmark for Phase 1 Optimization.

Measures identically before and after optimization:
1. CPU FaceCanvas when Idle (uninstrumented 15s active-idle + 70s idle progression)
2. paintEvent time (15s cProfile)
3. drawPath & drawRoundedRect call counts (15s cProfile)
4. FPS when Idle (active, after 15s idle, after 60s idle)
5. RAM when Idle (RSS MB & Private MB via Win32 API)
6. UI response time (wake from idle -> react_expression + repaint latency)
"""

from __future__ import annotations

import argparse
import cProfile
import json
import os
import pstats
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import win_metrics


def _extract_cprofile_metrics(prof: cProfile.Profile) -> dict:
    ps = pstats.Stats(prof)
    metrics = {
        "paintEvent_calls": 0,
        "paintEvent_cum_ms": 0.0,
        "paintEvent_tot_ms": 0.0,
        "draw_shapes_cum_ms": 0.0,
        "drawPath_calls": 0,
        "drawPath_tot_ms": 0.0,
        "drawRoundedRect_calls": 0,
        "drawRoundedRect_tot_ms": 0.0,
        "to_qpath_calls": 0,
        "to_qpath_cum_ms": 0.0,
        "lineTo_calls": 0,
        "enum_get_calls": 0,
        "build_calls": 0,
        "build_cum_ms": 0.0,
    }
    for func, stats in ps.stats.items():
        cc, nc, tt, ct, _ = stats
        filename, lineno, funcname = func
        if funcname == "paintEvent" and "screen_face.py" in filename:
            metrics["paintEvent_calls"] = nc
            metrics["paintEvent_tot_ms"] = round(tt * 1000.0, 3)
            metrics["paintEvent_cum_ms"] = round(ct * 1000.0, 3)
        elif funcname == "_draw_shapes" and "screen_face.py" in filename:
            metrics["draw_shapes_cum_ms"] = round(ct * 1000.0, 3)
        elif "drawPath" in funcname and "QPainter" in funcname:
            metrics["drawPath_calls"] = nc
            metrics["drawPath_tot_ms"] = round(tt * 1000.0, 3)
        elif "drawRoundedRect" in funcname and "QPainter" in funcname:
            metrics["drawRoundedRect_calls"] = nc
            metrics["drawRoundedRect_tot_ms"] = round(tt * 1000.0, 3)
        elif funcname == "to_qpath" and "screen_face.py" in filename:
            metrics["to_qpath_calls"] = nc
            metrics["to_qpath_cum_ms"] = round(ct * 1000.0, 3)
        elif "lineTo" in funcname and "QPainterPath" in funcname:
            metrics["lineTo_calls"] = nc
        elif funcname == "__get__" and "types.py" in filename:
            metrics["enum_get_calls"] = nc
        elif funcname == "build" and "screen_face.py" in filename:
            metrics["build_calls"] = nc
            metrics["build_cum_ms"] = round(ct * 1000.0, 3)
    if metrics["paintEvent_calls"] > 0:
        metrics["paintEvent_avg_ms"] = round(
            metrics["paintEvent_cum_ms"] / metrics["paintEvent_calls"], 3
        )
    else:
        metrics["paintEvent_avg_ms"] = 0.0
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True, choices=["before", "after"])
    args = parser.parse_args()

    from PySide6.QtWidgets import QApplication
    from face.screen_face import FaceCanvas

    qt_app = QApplication.instance() or QApplication(["face_bench"])
    canvas = FaceCanvas()
    canvas.set_idle_actions(False)
    canvas.show()
    qt_app.processEvents()

    t_w = time.perf_counter()
    while time.perf_counter() - t_w < 1.0:
        qt_app.processEvents()
        time.sleep(0.002)

    print(f"[{args.tag}] Phase 1: 15s cProfile in active rendering mode...", flush=True)
    if hasattr(canvas, "note_interaction"):
        canvas.note_interaction()
    canvas.set_low_power(False)
    prof = cProfile.Profile()
    t0 = time.perf_counter()
    prof.enable()
    while time.perf_counter() - t0 < 15.0:
        qt_app.processEvents()
        time.sleep(0.002)
    prof.disable()
    wall_prof = time.perf_counter() - t0
    cp_metrics = _extract_cprofile_metrics(prof)
    cp_metrics["wall_s"] = round(wall_prof, 3)
    cp_metrics["achieved_fps"] = round(cp_metrics["paintEvent_calls"] / wall_prof, 2)
    print(
        f"  cProfile 15s: frames={cp_metrics['paintEvent_calls']} ({cp_metrics['achieved_fps']} FPS) | "
        f"paintEvent={cp_metrics['paintEvent_cum_ms']}ms ({cp_metrics['paintEvent_avg_ms']}ms/f) | "
        f"drawPath={cp_metrics['drawPath_calls']} ({cp_metrics['drawPath_tot_ms']}ms) | "
        f"drawRoundedRect={cp_metrics['drawRoundedRect_calls']} ({cp_metrics['drawRoundedRect_tot_ms']}ms) | "
        f"lineTo={cp_metrics['lineTo_calls']} | enum={cp_metrics['enum_get_calls']}",
        flush=True,
    )

    print(f"[{args.tag}] Phase 2: 70s uninstrumented idle CPU/FPS/RAM progression...", flush=True)
    frame_counter = {"n": 0}
    orig_paint = canvas.paintEvent

    def counted_paint(ev):
        frame_counter["n"] += 1
        return orig_paint(ev)

    canvas.paintEvent = counted_paint
    if hasattr(canvas, "note_interaction"):
        canvas.note_interaction()

    stages = []
    stage_windows = [
        ("0_to_12s", 12.0),
        ("12_to_25s", 13.0),
        ("25_to_58s", 33.0),
        ("58_to_70s", 12.0),
    ]
    overall_idle_cpu = win_metrics.CpuMeter()
    for name, dur in stage_windows:
        frame_counter["n"] = 0
        c_meter = win_metrics.CpuMeter()
        ts = time.perf_counter()
        while time.perf_counter() - ts < dur:
            qt_app.processEvents()
            time.sleep(0.005)
        w = time.perf_counter() - ts
        cs = c_meter.sample()
        mem = win_metrics.get_process_memory_mb()
        fps_now = round(frame_counter["n"] / max(0.001, w), 2)
        stage_row = {
            "stage": name,
            "wall_s": round(w, 2),
            "frames": frame_counter["n"],
            "fps": fps_now,
            "timer_interval_ms": canvas._timer.interval(),
            "cpu_pct_1core": cs["cpu_pct_1core"],
            "cpu_pct_total": cs["cpu_pct_total"],
            "rss_mb": mem["rss_mb"],
            "private_mb": mem["private_mb"],
        }
        stages.append(stage_row)
        print(
            f"  [{name}] fps={fps_now} (interval={stage_row['timer_interval_ms']}ms) | "
            f"CPU1={stage_row['cpu_pct_1core']}% | RSS={stage_row['rss_mb']}MB",
            flush=True,
        )

    overall_idle = overall_idle_cpu.sample()
    mem_idle_end = win_metrics.get_process_memory_mb()

    print(f"[{args.tag}] Phase 3: UI response time (wake -> react_expression + repaint)...", flush=True)
    resp_ms = []
    exprs = ["vui", "ngac_nhien", "tim", "buon", "binh_thuong"]
    for i in range(20):
        t_r0 = time.perf_counter()
        canvas.react_expression(exprs[i % len(exprs)])
        canvas.repaint()
        qt_app.processEvents()
        t_r1 = time.perf_counter()
        resp_ms.append((t_r1 - t_r0) * 1000.0)
    ui_response = {
        "samples": len(resp_ms),
        "avg_ms": round(sum(resp_ms) / len(resp_ms), 3),
        "min_ms": round(min(resp_ms), 3),
        "max_ms": round(max(resp_ms), 3),
        "timer_interval_after_wake_ms": canvas._timer.interval(),
    }
    print(f"  UI response: avg={ui_response['avg_ms']}ms, max={ui_response['max_ms']}ms, interval_after_wake={ui_response['timer_interval_after_wake_ms']}ms", flush=True)

    canvas.stop()
    canvas.close()
    qt_app.processEvents()

    out = {
        "tag": args.tag,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cprofile_15s_active": cp_metrics,
        "idle_70s_overall_cpu": overall_idle,
        "idle_70s_stages": stages,
        "mem_idle_end_mb": mem_idle_end,
        "ui_response": ui_response,
    }
    out_path = RESULTS_DIR / f"bench_face_{args.tag}.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Done] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
