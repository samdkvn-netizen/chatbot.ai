"""PART 3b - Long stream (3000-5000 chars) through the REAL Ollama path.

config.LLM_OUTPUT_CHAT is 120 tokens by design, so a normal chat reply is short.
To exercise the long-text path we call core.llm._stream_ollama directly (the same
function ask_model_stream uses) with a larger num_predict *argument*.
No config file, model, num_ctx or app setting is modified.
"""
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from face import chat_appearance

TMP = Path(tempfile.mkdtemp(prefix="berry_long_"))
chat_appearance.CONFIG_PATH = TMP / "cfg.json"

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

app = QApplication.instance() or QApplication(sys.argv)

from core import config, llm
from face.chat_window import ChatWindow


def pump(n=1):
    for _ in range(n):
        app.processEvents()


def make_window():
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
    return w


w = make_window()
bar = w._view.verticalScrollBar()
w.begin_stream()
pump(20)

messages = [
    {"role": "system", "content": "Bạn là Berry. Trả lời bằng tiếng Việt, chi tiết."},
    {"role": "user", "content": "Hãy viết một bài văn rất dài (khoảng 4000 ký tự) "
                                "kể về khu vườn mùa xuân. Viết thành nhiều đoạn."},
]

chunks = []
per_chunk = []
follow = [0, 0]


def on_content(text):
    chunks.append(text)
    t0 = time.perf_counter()
    w.append_stream(text)
    app.processEvents()
    per_chunk.append((time.perf_counter() - t0) * 1000)
    follow[1] += 1
    if bar.maximum() - bar.value() <= 56:
        follow[0] += 1


cancel = threading.Event()
t0 = time.perf_counter()
result = llm._stream_ollama(
    messages,
    temperature=0.7,
    num_predict=1500,          # argument only - config untouched
    on_content=on_content,
    cancel=cancel,
    filter_labels=False,
)
elapsed = time.perf_counter() - t0
pump(40)

reply = result.get("clean") or ""
print(f"chunks={len(chunks)}  chars={len(reply)}  elapsed={elapsed:.2f}s")
print(f"auto-scroll followed {follow[0]}/{follow[1]}")

# finish through the real window lifecycle
text = w.complete_stream()
w.set_history([
    {"role": "user", "content": messages[-1]["content"]},
    {"role": "assistant", "content": text},
])
pump(40)

rows = w._view._message_rows
last = rows[-1]
bubble = last._bubble
print(f"\nfinal: rows={len(rows)} last_len={len(last.plain_text())} "
      f"bubble={bubble.width()}x{bubble.height()}")
print(f"scroll: value={bar.value()} max={bar.maximum()} at_bottom={bar.value()==bar.maximum()}")
print(f"text preserved: {last.plain_text().strip() == text.strip()}")

# Unicode / content integrity
sample = text[:120].replace("\n", " ")
print(f"sample: {sample!r}")

if per_chunk:
    import statistics
    s = sorted(per_chunk)
    print(f"\nper-chunk UI cost: mean={statistics.fmean(per_chunk):.2f} ms "
          f"p95={s[int(len(s)*0.95)]:.2f} max={max(per_chunk):.2f} "
          f"over16.7={sum(1 for c in per_chunk if c>16.7)}/{len(per_chunk)}")

w.shutdown()
