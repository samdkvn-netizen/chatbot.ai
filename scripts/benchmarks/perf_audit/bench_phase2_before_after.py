"""Phase 2 Before/After Benchmark: ChatWindow, Prompt/LLM, and SQLite/Memory.

Measures all 8 required metrics identically before and after optimization using
an isolated temporary BERRY_DATA_DIR (never modifying production data/).
Keeps qwen3.5:2b-q4_K_M, think=False, num_ctx=4096 untouched.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import win_metrics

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


def _time_fn(fn, iters: int) -> dict:
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    return {
        "iters": iters,
        "avg_ms": round(sum(samples) / len(samples), 3),
        "p50_ms": round(samples[len(samples) // 2], 3),
        "p95_ms": round(samples[int(len(samples) * 0.95)], 3),
        "max_ms": round(samples[-1], 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True, choices=["before", "after"])
    args = parser.parse_args()

    isolated_dir = win_metrics.create_isolated_data_dir(ROOT)
    os.environ["BERRY_DATA_DIR"] = str(isolated_dir)
    os.environ["BERRY_PROACTIVE_ENABLED"] = "0"

    from PySide6.QtWidgets import QApplication
    import berry_app
    from core import config, db, llm as llm_module, memory, scheduler
    from face import chat_window as cw_mod

    qt_app = QApplication.instance() or QApplication(["phase2_bench"])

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
    mem_startup = win_metrics.get_process_memory_mb()
    print(f"[{args.tag}] Startup RAM: RSS={mem_startup['rss_mb']}MB Priv={mem_startup['private_mb']}MB", flush=True)

    widget_creations = {"n": 0}
    orig_row_init = cw_mod._MessageRowWidget.__init__

    def counted_row_init(self, *a, **kw):
        widget_creations["n"] += 1
        return orig_row_init(self, *a, **kw)

    cw_mod._MessageRowWidget.__init__ = counted_row_init

    cw = cw_mod.ChatWindow(parent=None)
    cw.show()
    qt_app.processEvents()
    bench_hist = [
        {
            "role": "user" if i % 2 == 0 else "assistant",
            "content": f"Tin nhắn tiếng Việt có dấu mẫu số {i}: hôm nay trời đẹp và rất mát mẻ.",
            "ts": datetime.now().isoformat(),
        }
        for i in range(40)
    ]
    cw.set_history(bench_hist)
    qt_app.processEvents()

    single_msg_times = []
    single_msg_widgets = []
    for k in range(20):
        widget_creations["n"] = 0
        bench_hist.append(
            {
                "role": "user" if k % 2 == 0 else "assistant",
                "content": f"Tin nhắn mới số {k} có tiếng Việt đầy đủ dấu để đo thời gian hiển thị.",
                "ts": datetime.now().isoformat(),
            }
        )
        t0 = time.perf_counter()
        cw.set_history(bench_hist)
        qt_app.processEvents()
        t1 = time.perf_counter()
        single_msg_times.append((t1 - t0) * 1000.0)
        single_msg_widgets.append(widget_creations["n"])

    cw_metrics = {
        "single_msg_avg_ms": round(sum(single_msg_times) / len(single_msg_times), 3),
        "single_msg_max_ms": round(max(single_msg_times), 3),
        "turns20_ui_total_ms": round(sum(single_msg_times), 2),
        "widgets_created_per_msg_avg": round(sum(single_msg_widgets) / len(single_msg_widgets), 2),
        "widgets_created_total_20msgs": sum(single_msg_widgets),
    }
    print(
        f"[{args.tag}] ChatWindow (>PAGE_STEP): 1-msg avg={cw_metrics['single_msg_avg_ms']}ms, "
        f"20-msg total={cw_metrics['turns20_ui_total_ms']}ms, "
        f"widgets/msg={cw_metrics['widgets_created_per_msg_avg']} (total={cw_metrics['widgets_created_total_20msgs']})",
        flush=True,
    )
    cw.close()
    cw_mod._MessageRowWidget.__init__ = orig_row_init

    memory.init_memory_db(config.DB_PATH)
    for i in range(40):
        memory.remember(
            f"Người dùng thích học chủ đề số {i} và uống cà phê sáng",
            kind="preference" if i % 2 == 0 else "task" if i % 5 == 0 else "fact",
            db_path=config.DB_PATH,
        )

    def _ro():
        with db.managed_connection(config.DB_PATH, read_only=True) as conn:
            conn.execute("SELECT 1").fetchone()

    def _rw():
        with db.managed_connection(config.DB_PATH, read_only=False) as conn:
            conn.execute("SELECT 1").fetchone()

    def _wtx():
        with db.write_transaction(config.DB_PATH) as conn:
            conn.execute(
                "UPDATE personality_state SET updated_at = ? WHERE id = 1",
                (datetime.now().isoformat(),),
            )

    sqlite_metrics = {
        "managed_connection_ro": _time_fn(_ro, 80),
        "managed_connection_rw": _time_fn(_rw, 80),
        "write_transaction": _time_fn(_wtx, 40),
        "list_active_tasks": _time_fn(lambda: memory.list_active_tasks(limit=10, db_path=config.DB_PATH), 80),
        "today_events": _time_fn(lambda: scheduler.today_events(db_path=config.DB_PATH), 80),
        "recall_memories_uncached": _time_fn(
            lambda: (
                memory._invalidate_recall_cache(config.DB_PATH),
                memory.recall_memories("cà phê sáng học chủ đề", limit=8, db_path=config.DB_PATH),
            ),
            60,
        ),
    }
    print(
        f"[{args.tag}] SQLite: ro={sqlite_metrics['managed_connection_ro']['avg_ms']}ms "
        f"rw={sqlite_metrics['managed_connection_rw']['avg_ms']}ms "
        f"wtx={sqlite_metrics['write_transaction']['avg_ms']}ms "
        f"tasks={sqlite_metrics['list_active_tasks']['avg_ms']}ms "
        f"sched={sqlite_metrics['today_events']['avg_ms']}ms",
        flush=True,
    )

    turn_metrics: dict[str, object] = {}
    orig_stream_ollama = llm_module._stream_ollama

    def wrapped_stream_ollama(*a, **kw):
        messages = a[0] if a else kw.get("messages", [])
        t0 = time.perf_counter()
        res = orig_stream_ollama(*a, **kw)
        t1 = time.perf_counter()
        turn_metrics["ollama_s"] = t1 - t0
        turn_metrics["ttft_s"] = res.get("ttft", -1.0)
        turn_metrics["eval_count"] = res.get("eval_count", -1)
        turn_metrics["prompt_tokens_est"] = llm_module.total_message_tokens(messages)
        turn_metrics["sys_tokens_est"] = llm_module.estimate_tokens(messages[0]["content"]) if messages else 0
        return res

    llm_module._stream_ollama = wrapped_stream_ollama

    orig_on_reply = window._on_reply
    reply_done = {"done": False, "on_reply_ms": 0.0, "reply": ""}

    def wrapped_on_reply(emotion: str, reply: str):
        t0 = time.perf_counter()
        orig_on_reply(emotion, reply)
        reply_done["on_reply_ms"] = (time.perf_counter() - t0) * 1000.0
        reply_done["reply"] = reply
        reply_done["done"] = True

    window._on_reply = wrapped_on_reply

    cw_mod._MessageRowWidget.__init__ = counted_row_init
    turns_out = []
    mem_before_chat = win_metrics.get_process_memory_mb()
    print(f"[{args.tag}] Starting 20 real chat turns (model={config.MODEL}, ctx={config.LLM_NUM_CTX})...", flush=True)

    for idx, prompt in enumerate(PROMPTS_20, start=1):
        turn_metrics.clear()
        reply_done.update({"done": False, "on_reply_ms": 0.0, "reply": ""})
        widget_creations["n"] = 0

        t0 = time.perf_counter()
        window._on_submit(prompt, from_voice=False)
        deadline = t0 + 180.0
        while not reply_done["done"] and time.perf_counter() < deadline:
            qt_app.processEvents()
            time.sleep(0.005)
        window._flush_history_save(timeout_ms=5000)
        total_s = time.perf_counter() - t0

        row = {
            "turn": idx,
            "total_s": round(total_s, 3),
            "ollama_s": round(float(turn_metrics.get("ollama_s", 0.0)), 3),
            "ttft_s": round(float(turn_metrics.get("ttft_s", -1.0)), 3),
            "eval_count": int(turn_metrics.get("eval_count", -1)),
            "prompt_tokens_est": int(turn_metrics.get("prompt_tokens_est", 0)),
            "sys_tokens_est": int(turn_metrics.get("sys_tokens_est", 0)),
            "on_reply_ms": round(float(reply_done["on_reply_ms"]), 2),
            "widgets_created": widget_creations["n"],
            "rss_mb": win_metrics.get_process_memory_mb()["rss_mb"],
        }
        turns_out.append(row)
        print(
            f"  [Turn {idx:02d}/20] total={row['total_s']:.2f}s ollama={row['ollama_s']:.2f}s "
            f"ttft={row['ttft_s']:.2f}s prompt_tok={row['prompt_tokens_est']} (sys={row['sys_tokens_est']}) "
            f"on_reply={row['on_reply_ms']}ms widgets={row['widgets_created']} RSS={row['rss_mb']}MB",
            flush=True,
        )

    cw_mod._MessageRowWidget.__init__ = orig_row_init
    mem_after_chat = win_metrics.get_process_memory_mb()

    totals = [t["total_s"] for t in turns_out]
    ollamas = [t["ollama_s"] for t in turns_out if t["ollama_s"] > 0]
    ttfts = [t["ttft_s"] for t in turns_out if t["ttft_s"] >= 0]
    ptoks = [t["prompt_tokens_est"] for t in turns_out if t["prompt_tokens_est"] > 0]
    stoks = [t["sys_tokens_est"] for t in turns_out if t["sys_tokens_est"] > 0]
    on_reps = [t["on_reply_ms"] for t in turns_out]
    w_created = [t["widgets_created"] for t in turns_out]

    report = {
        "tag": args.tag,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": config.MODEL,
        "num_ctx": config.LLM_NUM_CTX,
        "mem_startup_mb": mem_startup,
        "mem_before_chat_mb": mem_before_chat,
        "mem_after_chat_mb": mem_after_chat,
        "chat_window_sliding_bench": cw_metrics,
        "sqlite_bench": sqlite_metrics,
        "chat_20turns_summary": {
            "avg_total_s": round(sum(totals) / len(totals), 3),
            "avg_ollama_s": round(sum(ollamas) / len(ollamas), 3) if ollamas else 0.0,
            "avg_ttft_s": round(sum(ttfts) / len(ttfts), 3) if ttfts else 0.0,
            "avg_prompt_tokens_est": round(sum(ptoks) / len(ptoks), 1) if ptoks else 0.0,
            "max_prompt_tokens_est": max(ptoks) if ptoks else 0,
            "avg_sys_tokens_est": round(sum(stoks) / len(stoks), 1) if stoks else 0.0,
            "avg_on_reply_ms": round(sum(on_reps) / len(on_reps), 2),
            "max_on_reply_ms": round(max(on_reps), 2),
            "total_widgets_created_20turns": sum(w_created),
        },
        "turns": turns_out,
    }

    window.close()
    qt_app.processEvents()

    out_path = RESULTS_DIR / f"bench_phase2_{args.tag}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Done] Saved {out_path}", flush=True)

    shutil.rmtree(isolated_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
