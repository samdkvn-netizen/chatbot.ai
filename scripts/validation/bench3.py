"""Benchmark runner: 3 independent runs, warm-up vs steady-state split.

Methodology identical to the previous report's bench_stream.py:
  470x700, 12-message history, scrolled to bottom, 160 chunks,
  1 event-loop turn per chunk, ~3200 chars.
Warm-up = first 10 chunks. Steady = the remaining 150.
"""
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from face import chat_appearance

TMP = Path(tempfile.mkdtemp(prefix="berry_bench3_"))
chat_appearance.CONFIG_PATH = TMP / "cfg.json"

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

app = QApplication.instance() or QApplication(sys.argv)

from face.chat_window import ChatWindow

CHUNK = "một cụm bốn từ vậy "
LABEL = sys.argv[1] if len(sys.argv) > 1 else "run"
WARMUP = 10


def pump(n=1):
    for _ in range(n):
        app.processEvents()


def one_run():
    w = ChatWindow()
    w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    w.resize(470, 700)
    w.show()
    pump(40)
    w._view._bg._prep_timer.stop()
    w._view._bg._prepare_background()
    w.set_history([
        {"role": "user" if i % 2 == 0 else "assistant",
         "content": f"Tin nhắn số {i} với nội dung vừa phải để tạo chiều cao."}
        for i in range(12)
    ])
    pump(60)
    w._view.scroll_to_bottom()
    pump(60)
    w.begin_stream()
    pump(30)

    bar = w._view.verticalScrollBar()
    costs, followed = [], 0
    for i in range(160):
        t0 = time.perf_counter()
        w.append_stream(CHUNK)
        app.processEvents()
        costs.append((time.perf_counter() - t0) * 1000)
        if bar.maximum() - bar.value() <= 56:
            followed += 1

    bubble = w._view._stream_row._bubble
    res = {
        "chars": len(w._stream_text),
        "bubble_w": bubble.width(),
        "bubble_h": bubble.height(),
        "followed": followed,
        "scroll_end": [bar.value(), bar.maximum()],
    }
    w.shutdown()
    return costs, res


all_costs = []
for r in range(3):
    costs, res = one_run()
    all_costs.extend(costs)
    warm = costs[:WARMUP]
    steady = costs[WARMUP:]
    s = sorted(steady)
    print(f"run{r}: warm_mean={statistics.fmean(warm):5.2f} "
          f"steady_mean={statistics.fmean(steady):5.2f} "
          f"p50={s[len(s)//2]:5.2f} p95={s[int(len(s)*0.95)]:5.2f} "
          f"max={max(steady):6.2f} over={sum(1 for c in steady if c>16.7)}/{len(steady)} "
          f"follow={res['followed']}/160 bubble={res['bubble_w']}x{res['bubble_h']}")

warm = all_costs[:WARMUP]
steady = [c for i, c in enumerate(all_costs) if i % 160 >= WARMUP]
s = sorted(steady)
summary = {
    "label": LABEL,
    "runs": 3,
    "chunks_per_run": 160,
    "warmup_mean_ms": round(statistics.fmean(warm), 2),
    "steady_mean_ms": round(statistics.fmean(steady), 2),
    "steady_p50_ms": round(s[len(s) // 2], 2),
    "steady_p95_ms": round(s[int(len(s) * 0.95)], 2),
    "steady_max_ms": round(max(steady), 2),
    "steady_over_16_7": sum(1 for c in steady if c > 16.7),
    "steady_total": len(steady),
    "steady_over_pct": round(100 * sum(1 for c in steady if c > 16.7) / len(steady), 1),
}
print("\nSUMMARY:", json.dumps(summary, indent=2))
