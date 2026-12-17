"""Benchmark B: 20 Consecutive Real Chat Turns through BerryWindow + Ollama.

Uses isolated BERRY_DATA_DIR (copy of production data/) so production DB and
chat_history.json are NEVER modified. Keeps qwen3.5:2b-q4_K_M and think=False
untouched. Voice is disabled during this test to isolate chat/LLM/UI/Memory.
"""

from __future__ import annotations

import cProfile
import json
import os
import pstats
import shutil
import sqlite3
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
os.environ["BERRY_PROACTIVE_ENABLED"] = "0"

PROMPTS_20 = [
    "Chào Berry, hôm nay bạn khỏe không?",
    "Mình tên là Minh, mình thích uống cà phê sữa đá vào buổi sáng.",
    "Thời tiết hôm nay khá mát mẻ, mình định đi chạy bộ.",
    "Theo bạn nên chạy bộ buổi sáng hay buổi chiều tốt hơn?",
    "Mình đang học lập trình Python và tối ưu hiệu năng ứng dụng.",
    "Giải thích ngắn gọn giúp mình sự khác biệt giữa thread và process trong Python?",
    "Cảm ơn nhé! Bạn nhớ mình thích uống gì không?",
    "Hôm nay mình hơi mệt vì làm việc nhiều quá.",
    "Gợi ý cho mình 2 cách thư giãn nhanh trong 5 phút đi.",
    "Mình có thói quen đọc sách trước khi đi ngủ.",
    "Bạn thích thể loại sách nào nhất?",
    "Tóm tắt giúp mình nguyên tắc 80/20 trong quản lý thời gian.",
    "Mình cần nhớ mua bàn phím cơ vào cuối tuần này.",
    "Bạn có thể nhắc mình 3 bước để viết code sạch hơn không?",
    "Hôm qua mình vừa hoàn thành một dự án lớn, vui quá!",
    "Nếu gặp bug khó tìm nguyên nhân thì nên làm gì trước?",
    "Cho mình một câu động viên ngắn để tiếp tục làm việc nhé.",
    "So sánh ngắn gọn SQLite và PostgreSQL khi dùng cho ứng dụng desktop.",
    "Bạn còn nhớ tên mình và sở thích buổi sáng của mình không?",
    "Cảm ơn Berry nhiều nhé, mình chuẩn bị nghỉ ngơi đây!",
]


def _format_pstats(prof: cProfile.Profile, sort_by: str, limit: int = 20) -> list[dict]:
    ps = pstats.Stats(prof)
    ps.sort_stats(sort_by)
    rows = []
    for func in ps.fcn_list[:limit]:
        cc, nc, tt, ct, _ = ps.stats[func]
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
                "tottime_ms": round(tt * 1000.0, 3),
                "cumtime_ms": round(ct * 1000.0, 3),
            }
        )
    return rows


def _db_stats(db_path: Path) -> dict:
    conn = sqlite3.connect(str(db_path))
    try:
        mem_cnt = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        pers_cnt = conn.execute("SELECT COUNT(*) FROM personality_state").fetchone()[0]
        return {
            "db_size_bytes": db_path.stat().st_size if db_path.exists() else 0,
            "memories_rows": mem_cnt,
            "personality_rows": pers_cnt,
        }
    finally:
        conn.close()


def main() -> None:
    from PySide6.QtWidgets import QApplication
    import berry_app
    from core import config, llm as llm_module

    qt_app = QApplication.instance() or QApplication(["berry_perf_chat"])
    cfg = berry_app.load_json(config.CONFIG_PATH, {})
    cfg["voice_enabled"] = False
    cfg["proactive_enabled"] = False
    cfg["camera_enabled"] = False
    hist = berry_app.load_json(config.HISTORY_PATH, [])

    window = berry_app.BerryWindow(cfg, hist)
    window._no_persist = False
    window._voice_enabled = False
    window.show()
    window._chat_window.show()
    qt_app.processEvents()

    turn_metrics: dict[str, object] = {}
    orig_stream_ollama = llm_module._stream_ollama

    def wrapped_stream_ollama(*args, **kwargs):
        messages = args[0] if args else kwargs.get("messages", [])
        t0 = time.perf_counter()
        res = orig_stream_ollama(*args, **kwargs)
        t1 = time.perf_counter()
        turn_metrics["ollama_wall_s"] = t1 - t0
        turn_metrics["ollama_reported_s"] = res.get("duration", t1 - t0)
        turn_metrics["ttft_s"] = res.get("ttft", -1.0)
        turn_metrics["eval_count"] = res.get("eval_count", -1)
        turn_metrics["prompt_tokens_est"] = llm_module.total_message_tokens(messages)
        return res

    llm_module._stream_ollama = wrapped_stream_ollama

    orig_build_messages = llm_module.build_messages

    def wrapped_build_messages(*args, **kwargs):
        t0 = time.perf_counter()
        res = orig_build_messages(*args, **kwargs)
        turn_metrics["build_messages_ms"] = (time.perf_counter() - t0) * 1000.0
        return res

    llm_module.build_messages = wrapped_build_messages

    orig_on_reply = window._on_reply
    reply_done = {"done": False, "emotion": "", "reply": "", "on_reply_ms": 0.0}

    def wrapped_on_reply(emotion: str, reply: str):
        t0 = time.perf_counter()
        orig_on_reply(emotion, reply)
        reply_done["on_reply_ms"] = (time.perf_counter() - t0) * 1000.0
        reply_done["emotion"] = emotion
        reply_done["reply"] = reply
        reply_done["done"] = True

    window._on_reply = wrapped_on_reply

    mem_before = win_metrics.get_process_memory_mb()
    vram_before = win_metrics.get_nvidia_vram()
    ollama_ps_before = win_metrics.get_ollama_ps()
    db_before = _db_stats(config.DB_PATH)
    hist_before = len(window._history)

    total_cpu_meter = win_metrics.CpuMeter()
    turns_data: list[dict] = []

    print(f"[Chat 20] Starting 20 turns (model={config.MODEL}, stream={config.LLM_STREAM})...", flush=True)
    for idx, prompt in enumerate(PROMPTS_20, start=1):
        turn_metrics.clear()
        reply_done.update({"done": False, "emotion": "", "reply": "", "on_reply_ms": 0.0})

        turn_cpu = win_metrics.CpuMeter()
        t_submit = time.perf_counter()
        window._on_submit(prompt, from_voice=False)
        t_after_submit = time.perf_counter()

        deadline = t_submit + 180.0
        while not reply_done["done"] and time.perf_counter() < deadline:
            qt_app.processEvents()
            time.sleep(0.005)

        t_flush0 = time.perf_counter()
        window._flush_history_save(timeout_ms=5000)
        t_flush1 = time.perf_counter()

        t_end = time.perf_counter()
        c_sample = turn_cpu.sample()
        m_now = win_metrics.get_process_memory_mb()

        total_s = t_end - t_submit
        ollama_s = float(turn_metrics.get("ollama_wall_s", 0.0))
        internal_s = max(0.0, total_s - ollama_s)

        row = {
            "turn": idx,
            "prompt": prompt,
            "reply_chars": len(reply_done["reply"]),
            "emotion": reply_done["emotion"],
            "total_s": round(total_s, 3),
            "ollama_s": round(ollama_s, 3),
            "ttft_s": round(float(turn_metrics.get("ttft_s", -1.0)), 3),
            "eval_count": int(turn_metrics.get("eval_count", -1)),
            "prompt_tokens_est": int(turn_metrics.get("prompt_tokens_est", 0)),
            "internal_outside_ollama_ms": round(internal_s * 1000.0, 2),
            "submit_gui_ms": round((t_after_submit - t_submit) * 1000.0, 2),
            "build_messages_ms": round(float(turn_metrics.get("build_messages_ms", 0.0)), 2),
            "on_reply_gui_ms": round(float(reply_done["on_reply_ms"]), 2),
            "history_flush_ms": round((t_flush1 - t_flush0) * 1000.0, 2),
            "cpu_pct_1core": c_sample["cpu_pct_1core"],
            "rss_mb": m_now["rss_mb"],
            "private_mb": m_now["private_mb"],
            "history_len": len(window._history),
        }
        turns_data.append(row)
        print(
            f"  [Turn {idx:02d}/20] total={row['total_s']:.2f}s ollama={row['ollama_s']:.2f}s "
            f"ttft={row['ttft_s']:.2f}s tok={row['eval_count']} "
            f"internal={row['internal_outside_ollama_ms']:.1f}ms "
            f"(submit={row['submit_gui_ms']:.1f}ms build={row['build_messages_ms']:.1f}ms "
            f"on_reply={row['on_reply_gui_ms']:.1f}ms) RSS={row['rss_mb']}MB",
            flush=True,
        )

    total_cpu = total_cpu_meter.sample()
    mem_after = win_metrics.get_process_memory_mb()
    vram_after = win_metrics.get_nvidia_vram()
    ollama_ps_after = win_metrics.get_ollama_ps()
    db_after = _db_stats(config.DB_PATH)
    hist_file_size = config.HISTORY_PATH.stat().st_size if config.HISTORY_PATH.exists() else 0

    print("[Profile] Profiling internal chat pipeline (20x build_messages + set_history + history save)...", flush=True)
    prof = cProfile.Profile()
    prof.enable()
    for p in PROMPTS_20:
        llm_module.build_messages(window._history, p, num_predict=120, quiet=False)
        window._chat_window.set_history(window._history)
        window._save_history_async()
        window._flush_history_save(timeout_ms=5000)
    prof.disable()

    totals = [t["total_s"] for t in turns_data]
    ollamas = [t["ollama_s"] for t in turns_data if t["ollama_s"] > 0]
    ttfts = [t["ttft_s"] for t in turns_data if t["ttft_s"] >= 0]
    internals = [t["internal_outside_ollama_ms"] for t in turns_data]
    on_replies = [t["on_reply_gui_ms"] for t in turns_data]

    report = {
        "benchmark": "B_chat_20turns",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": config.MODEL,
        "stream": config.LLM_STREAM,
        "mem_before_mb": mem_before,
        "mem_after_mb": mem_after,
        "mem_delta_rss_mb": round(mem_after["rss_mb"] - mem_before["rss_mb"], 2),
        "mem_delta_private_mb": round(mem_after["private_mb"] - mem_before["private_mb"], 2),
        "vram_before": vram_before,
        "vram_after": vram_after,
        "ollama_ps_before": ollama_ps_before,
        "ollama_ps_after": ollama_ps_after,
        "overall_cpu": total_cpu,
        "db_before": db_before,
        "db_after": db_after,
        "history_entries_before": hist_before,
        "history_entries_after": len(window._history),
        "history_file_bytes_after": hist_file_size,
        "summary": {
            "avg_total_s": round(sum(totals) / len(totals), 3),
            "min_total_s": round(min(totals), 3),
            "max_total_s": round(max(totals), 3),
            "avg_ollama_s": round(sum(ollamas) / len(ollamas), 3) if ollamas else 0.0,
            "avg_ttft_s": round(sum(ttfts) / len(ttfts), 3) if ttfts else 0.0,
            "avg_internal_ms": round(sum(internals) / len(internals), 2),
            "avg_on_reply_gui_ms": round(sum(on_replies) / len(on_replies), 2),
            "max_on_reply_gui_ms": round(max(on_replies), 2),
        },
        "turns": turns_data,
        "internal_cprofile": {
            "top20_tottime": _format_pstats(prof, "tottime", 20),
            "top20_cumtime": _format_pstats(prof, "cumtime", 20),
            "top20_ncalls": _format_pstats(prof, "calls", 20),
        },
    }

    try:
        window.close()
        qt_app.processEvents()
    except Exception:
        pass

    out_path = RESULTS_DIR / "bench_b_chat_20turns.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Done] Saved to {out_path}", flush=True)

    try:
        shutil.rmtree(ISOLATED_DIR, ignore_errors=True)
    except Exception:
        pass


if __name__ == "__main__":
    main()
