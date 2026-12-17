"""PART 3 - Real Ollama streaming -> Qt pipeline verification.

Uses Berry's own config.MODEL and core.llm.ask_model_stream (no model/param changes).
history=[] so nothing is read from or written to SQLite.
Neutral prompts only (no remember/forget commands) -> no memory writes.
ChatWindow uses a TEMP config path.
"""
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from face import chat_appearance

TMP = Path(tempfile.mkdtemp(prefix="berry_ollama_"))
chat_appearance.CONFIG_PATH = TMP / "cfg.json"

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

app = QApplication.instance() or QApplication(sys.argv)

from core import config, llm
from face.chat_window import ChatWindow

print(f"OLLAMA_OK={llm.OLLAMA_OK}  MODEL={config.MODEL}  "
      f"num_ctx={config.LLM_NUM_CTX}")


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


def run_case(name, prompt, cancel_after=None):
    w = make_window()
    bar = w._view.verticalScrollBar()
    w.begin_stream()
    pump(20)

    chunks = []
    follow_ok = 0
    follow_total = 0
    errors = []

    def on_content(text):
        nonlocal follow_ok, follow_total
        chunks.append(text)
        # deliver on the GUI thread exactly like chat_mixin does
        w.append_stream(text)
        app.processEvents()
        follow_total += 1
        if bar.maximum() - bar.value() <= 56:
            follow_ok += 1

    cancel = threading.Event()

    if cancel_after is not None:
        def _do_cancel():
            time.sleep(cancel_after)
            cancel.set()
        threading.Thread(target=_do_cancel, daemon=True).start()

    t0 = time.perf_counter()
    try:
        emotion, reply = llm.ask_model_stream(
            prompt, [], quiet=False, on_content=on_content, cancel=cancel
        )
    except Exception as exc:  # noqa: BLE001
        errors.append(repr(exc))
        emotion, reply = "error", ""
    elapsed = time.perf_counter() - t0
    pump(40)

    if cancel_after is not None:
        w.cancel_stream()
        pump(20)
        completed = False
    else:
        text = w.complete_stream()
        w.set_history([
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": text},
        ])
        pump(30)
        completed = True

    bubble = w._view._message_rows[-1]._bubble if w._view._message_rows else None
    print(f"\n--- {name} ---")
    print(f"  chunks={len(chunks)}  chars={len(reply)}  elapsed={elapsed:.2f}s")
    print(f"  emotion={emotion}  errors={errors or 'none'}")
    print(f"  auto-scroll followed {follow_ok}/{follow_total} chunks")
    if completed:
        print(f"  completed; last row len={len(w._view._message_rows[-1].plain_text())}")
        print(f"  bubble={bubble.width()}x{bubble.height()}")
        print(f"  scroll end value={bar.value()} max={bar.maximum()} "
              f"at_bottom={bar.value() == bar.maximum()}")
    else:
        print(f"  cancelled; streaming={w.is_streaming} "
              f"stream_row={w._view._stream_row is not None}")
    w.shutdown()
    pump(10)
    return {
        "name": name, "chunks": len(chunks), "chars": len(reply),
        "follow": f"{follow_ok}/{follow_total}", "errors": errors,
        "emotion": emotion, "elapsed": round(elapsed, 2),
    }


results = []
results.append(run_case("short", "Chào Berry, bạn khỏe không?"))
results.append(run_case(
    "long_3000_5000",
    "Hãy viết một bài văn khoảng 4000 ký tự bằng tiếng Việt kể về một khu vườn "
    "mùa xuân, có nhiều chi tiết và nhiều đoạn. Đừng dùng danh sách.",
))
results.append(run_case("cancel_mid", "Hãy viết một câu chuyện rất dài về biển.",
                        cancel_after=2.5))

print("\n=== SUMMARY ===")
for r in results:
    print(r)
