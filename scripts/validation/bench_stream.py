"""BENCHMARK (identical for before AND after) - streaming + auto-scroll.

Methodology is fixed; do not alter between runs.
  - Window 470x700, fixed (not maximised).
  - 12-message history, scrolled to bottom.
  - ~3200 chars fed as chunks, 1 event-loop turn per chunk.
  - Per-chunk cost = append_stream + processEvents, in milliseconds.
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

TMP = Path(tempfile.mkdtemp(prefix="berry_bench_"))
chat_appearance.CONFIG_PATH = TMP / "cfg.json"

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

app = QApplication.instance() or QApplication(sys.argv)

from face.chat_window import ChatWindow

LABEL = sys.argv[1] if len(sys.argv) > 1 else "run"

CHUNK = "một cụm bốn từ vậy "
N_CHUNKS = 80          # 80 * 21 chars ≈ 1680; plus repeated -> ~3200 chars total
CHUNKS = 160


def pump(n=1):
    for _ in range(n):
        app.processEvents()


def new_window():
    w = ChatWindow()
    w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    w.resize(470, 700)
    w.show()
    pump(40)
    w._view._bg._prep_timer.stop()
    w._view._bg._prepare_background()
    hist = [
        {"role": "user" if i % 2 == 0 else "assistant",
         "content": f"Tin nhắn số {i} với nội dung vừa phải để tạo chiều cao."}
        for i in range(12)
    ]
    w.set_history(hist)
    pump(60)
    w._view.scroll_to_bottom()
    pump(60)
    return w


w = new_window()
w.begin_stream()
pump(30)

bar = w._view.verticalScrollBar()
start_val, start_max = bar.value(), bar.maximum()

costs = []
followed = 0
for i in range(CHUNKS):
    t0 = time.perf_counter()
    w.append_stream(CHUNK)
    app.processEvents()
    costs.append((time.perf_counter() - t0) * 1000)
    if bar.maximum() - bar.value() <= 56:
        followed += 1

costs.sort()
mean = statistics.fmean(costs)
p50 = costs[len(costs) // 2]
p95 = costs[int(len(costs) * 0.95)]
mx = max(costs)
over = sum(1 for c in costs if c > 16.7)

bubble = w._view._stream_row._bubble
result = {
    "label": LABEL,
    "chunks": CHUNKS,
    "chars": len(w._stream_text),
    "mean_ms": round(mean, 2),
    "p50_ms": round(p50, 2),
    "p95_ms": round(p95, 2),
    "max_ms": round(mx, 2),
    "over_16_7": over,
    "over_16_7_pct": round(100 * over / CHUNKS, 1),
    "followed_bottom": followed,
    "follow_pct": round(100 * followed / CHUNKS, 1),
    "scroll_start": [start_val, start_max],
    "scroll_end": [bar.value(), bar.maximum()],
    "bubble_w": bubble.width(),
    "bubble_h": bubble.height(),
}

print(json.dumps(result, ensure_ascii=False, indent=2))
(TMP / "bench.json").write_text(json.dumps(result), encoding="utf-8")
print("\nsaved:", TMP / "bench.json")
w.shutdown()
