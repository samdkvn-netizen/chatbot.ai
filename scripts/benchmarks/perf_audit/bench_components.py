"""Component Micro-Benchmark & Profiling for Areas 6, 7, 8, 9, 10:
- Area 6: SQLite (core/db.py) & Memory (core/memory.py)
- Area 7: Attention Controller & Proactive (core/proactive.py, core/behavior.py, core/personality.py)
- Area 8: Camera Perception (core/camera_perception.py - offline frame pipeline benchmark)
- Area 9: Scheduler (core/scheduler.py ReminderWorker.check)
- Area 10: Chat History Worker (app/bootstrap.py _HistorySaveWorker, core/history_cleanup.py)
"""

from __future__ import annotations

import cProfile
import json
import os
import pstats
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import win_metrics

ISOLATED_DIR = win_metrics.create_isolated_data_dir(ROOT)
os.environ["BERRY_DATA_DIR"] = str(ISOLATED_DIR)


def _time_fn(fn, iters: int = 100) -> dict:
    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    times_ms.sort()
    return {
        "iters": iters,
        "avg_ms": round(sum(times_ms) / len(times_ms), 3),
        "p50_ms": round(times_ms[len(times_ms) // 2], 3),
        "p95_ms": round(times_ms[int(len(times_ms) * 0.95)], 3),
        "max_ms": round(times_ms[-1], 3),
        "total_ms": round(sum(times_ms), 2),
    }


def main() -> None:
    from core import behavior, camera_perception, config, db, history_cleanup, memory, personality, proactive, scheduler
    from app.bootstrap import save_json

    report: dict[str, object] = {
        "benchmark": "components_areas_6_to_10",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    print("=== AREA 6: SQLite & Memory ===", flush=True)
    memory.init_memory_db(config.DB_PATH)
    for i in range(50):
        memory.remember(
            f"Người dùng thích học chủ đề kỹ thuật số {i} và uống cà phê buổi sáng",
            kind="preference" if i % 2 == 0 else "fact",
            db_path=config.DB_PATH,
        )

    db_open_ro = _time_fn(lambda: db.managed_connection(config.DB_PATH, read_only=True).__enter__(), iters=1)
    def open_close_ro():
        with db.managed_connection(config.DB_PATH, read_only=True) as conn:
            conn.execute("SELECT 1").fetchone()

    def open_close_rw():
        with db.managed_connection(config.DB_PATH, read_only=False) as conn:
            conn.execute("SELECT 1").fetchone()

    def write_tx_noop():
        with db.write_transaction(config.DB_PATH) as conn:
            conn.execute(
                "UPDATE personality_state SET updated_at = ? WHERE id = 1",
                (datetime.now().isoformat(),),
            )

    def recall_db_uncached():
        memory._invalidate_recall_cache(config.DB_PATH)
        memory.recall_memories("cà phê buổi sáng kỹ thuật", limit=8, db_path=config.DB_PATH)

    def recall_db_cached():
        memory.recall_memories("cà phê buổi sáng kỹ thuật", limit=8, db_path=config.DB_PATH)

    sample_hist = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"Đây là tin nhắn mẫu số {i} về lập trình Python và tối ưu hiệu năng Berry."}
        for i in range(200)
    ]

    report["area6_sqlite_memory"] = {
        "managed_connection_ro": _time_fn(open_close_ro, 100),
        "managed_connection_rw": _time_fn(open_close_rw, 100),
        "write_transaction_full_sync": _time_fn(write_tx_noop, 50),
        "recall_memories_db_uncached_52rows": _time_fn(recall_db_uncached, 100),
        "recall_memories_db_cached": _time_fn(recall_db_cached, 200),
        "recall_ram_200msgs": _time_fn(lambda: memory.recall(sample_hist, "tối ưu hiệu năng Python", limit=3), 200),
    }
    print("  Area 6:", json.dumps(report["area6_sqlite_memory"], indent=2), flush=True)

    print("=== AREA 7: Proactive & Personality ===", flush=True)
    pers = personality.PersonalityEngine(persist=True, db_path=config.DB_PATH)
    pro = proactive.ProactiveEngine()
    beh = behavior.CompanionBehavior()

    report["area7_proactive_personality"] = {
        "personality_tick": _time_fn(lambda: pers.tick(1.0, 30.0), 200),
        "personality_observe_msg": _time_fn(lambda: pers.observe_user_message("Hôm nay mình học Python rất vui"), 50),
        "proactive_should_emit": _time_fn(lambda: pro.should_emit(time.monotonic(), 45.0), 500),
        "behavior_evaluate": _time_fn(lambda: beh.evaluate(listening=False, thinking=False, speaking=False, chat_open=False), 500),
    }
    print("  Area 7:", json.dumps(report["area7_proactive_personality"], indent=2), flush=True)

    print("=== AREA 8: Camera Perception (synthetic frame pipeline) ===", flush=True)
    cam_info: dict[str, object] = {"webcam_available": False}
    try:
        import cv2

        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        cam_info["webcam_available"] = bool(cap.isOpened())
        if cap.isOpened():
            cap.release()
        camera_perception._ensure_cv()
        cam = camera_perception.CameraPerception(fps=6.0, process_width=320)
        cam._face = camera_perception.FaceTracker()
        cam._expr = camera_perception.ExpressionEstimator()
        cam._gesture = camera_perception.GestureDetector()
        synth_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        cam_info["process_frame_640x480_to_320w"] = _time_fn(
            lambda: cam._process_frame(synth_frame, time.perf_counter()), 60
        )
        avg_ms = cam_info["process_frame_640x480_to_320w"]["avg_ms"]
        cam_info["est_cpu_pct_1core_at_6fps"] = round((avg_ms * 6.0 / 1000.0) * 100.0, 2)
    except Exception as exc:
        cam_info["error"] = str(exc)
    report["area8_camera_perception"] = cam_info
    print("  Area 8:", json.dumps(cam_info, indent=2), flush=True)

    print("=== AREA 9: Scheduler ===", flush=True)
    scheduler.init_db(config.DB_PATH)
    rem_worker = scheduler.ReminderWorker(interval_ms=15000, db_path=config.DB_PATH)
    report["area9_scheduler"] = {
        "reminder_check_0events": _time_fn(lambda: rem_worker.check(emit=lambda _m: None), 100),
        "today_events_query": _time_fn(lambda: scheduler.today_events(db_path=config.DB_PATH), 100),
    }
    print("  Area 9:", json.dumps(report["area9_scheduler"], indent=2), flush=True)

    print("=== AREA 10: Chat History Worker & Cleanup ===", flush=True)
    hist_path = ISOLATED_DIR / "bench_chat_history.json"
    hist_50 = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"Tin nhắn kiểm thử số {i} " + "a" * 120, "ts": datetime.now().isoformat()} for i in range(50)]
    hist_500 = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"Tin nhắn kiểm thử số {i} " + "a" * 120, "ts": datetime.now().isoformat()} for i in range(500)]

    report["area10_chat_history"] = {
        "save_json_50msgs": _time_fn(lambda: save_json(hist_path, hist_50), 30),
        "save_json_500msgs": _time_fn(lambda: save_json(hist_path, hist_500), 20),
        "snapshot_copy_500msgs_gui": _time_fn(lambda: [dict(x) for x in hist_500], 200),
        "purge_expired_history": _time_fn(lambda: history_cleanup.purge_expired_history(force=True), 10),
    }
    print("  Area 10:", json.dumps(report["area10_chat_history"], indent=2), flush=True)

    out_path = RESULTS_DIR / "bench_components.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Done] Saved to {out_path}", flush=True)

    try:
        shutil.rmtree(ISOLATED_DIR, ignore_errors=True)
    except Exception:
        pass


if __name__ == "__main__":
    main()
