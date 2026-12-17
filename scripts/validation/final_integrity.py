"""Final integrity: no content loss/reordering, Unicode + Markdown intact."""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from face import chat_appearance

TMP = Path(tempfile.mkdtemp(prefix="berry_int_"))
chat_appearance.CONFIG_PATH = TMP / "cfg.json"

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

app = QApplication.instance() or QApplication(sys.argv)

from face.chat_window import ChatWindow, _CodeBlockWidget

fails = []


def check(name, cond, extra=""):
    print(f"  {'OK  ' if cond else 'FAIL'} {name} {extra}")
    if not cond:
        fails.append(name)


def pump(n=1):
    for _ in range(n):
        app.processEvents()


w = ChatWindow()
w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
w.resize(470, 700)
w.show()
pump(40)
w._view._bg._prep_timer.stop()
w._view._bg._prepare_background()
w.set_history([{"role": "user", "content": "x"}])
pump(40)

print("=== chunk order + content preservation ===")
w.begin_stream()
pump(10)
chunks = ["Đoạn một. ", "Đoạn hai 🌸 ", "Đoạn ba ✨ ", "Đoạn bốn. "]
for c in chunks:
    w.append_stream(c)
    pump(3)
expected = "".join(chunks)
label = w._view._stream_row._stream_label
check("stream label text == concatenation", label.text() == expected, repr(label.text()))
check("_stream_text == concatenation", w._stream_text == expected)
check("no reordering",
      label.text().startswith("Đoạn một.") and label.text().rstrip().endswith("Đoạn bốn."))

print("\n=== complete_stream keeps everything ===")
full = w.complete_stream()
check("complete returns full text", full == expected)
w.set_history([{"role": "user", "content": "x"}, {"role": "assistant", "content": full}])
pump(30)
row = w._view._message_rows[-1]
check("rendered row == full text", row.plain_text() == expected.strip(), repr(row.plain_text()))

print("\n=== cancel_stream discards cleanly ===")
w.begin_stream()
pump(5)
for c in chunks[:2]:
    w.append_stream(c)
    pump(2)
w.cancel_stream()
pump(20)
check("no stream row after cancel", w._view._stream_row is None)
check("not streaming", not w.is_streaming)

print("\n=== Unicode / emoji / Vietnamese in long stream ===")
long_text = ("Xin chào 🌸 Đặng Thuỳ Dương — 日本語 — Ελληνικά — 한국어. " * 60)
w.begin_stream()
pump(5)
for i in range(0, len(long_text), 37):
    w.append_stream(long_text[i:i + 37])
    pump(1)
pump(20)
lab = w._view._stream_row._stream_label
check("long unicode text preserved", lab.text() == long_text,
      f"len {len(lab.text())} vs {len(long_text)}")
w.cancel_stream()
pump(10)

print("\n=== Markdown + code block after complete ===")
md = "## Tiêu đề\n\nĐây là **đậm** và *nghiêng*.\n\n```python\nprint('Berry')\n```\n"
w.set_history([{"role": "user", "content": "x"}, {"role": "assistant", "content": md}])
pump(30)
codes = w._view.findChildren(_CodeBlockWidget)
check("code block rendered", len(codes) == 1, str(len(codes)))
check("code content intact", codes[0]._editor.toPlainText() == "print('Berry')")
check("markdown row text intact", w._view._message_rows[-1].plain_text() == md.strip())

print("\n=== auto-scroll still works after all of the above ===")
bar = w._view.verticalScrollBar()
w._view.scroll_to_bottom()
pump(30)
w.begin_stream()
pump(10)
ok = 0
for _ in range(20):
    w.append_stream("thêm nội dung để kiểm tra cuộn. ")
    pump(2)
    if bar.maximum() - bar.value() <= 56:
        ok += 1
check("auto-scroll 20/20", ok == 20, f"{ok}/20")
w.cancel_stream()

print("\n=== widget count stability (no leak) ===")
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QWidget
import gc


def wcount():
    return len(w.findChildren(QWidget))


def cleanup():
    for _ in range(3):
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()
        gc.collect()


w.set_history([{"role": "user" if i % 2 == 0 else "assistant",
                "content": f"tin {i}"} for i in range(20)])
pump(30)
cleanup()
base = wcount()
counts = []
for i in range(5):
    w._sync_messages(force_rebuild=True)
    pump(20)
    cleanup()
    counts.append(wcount())
check("widget count stable across rebuilds", len(set(counts)) == 1, str(counts))

w.shutdown()
print("\nFAILURES:", fails or "none")
sys.exit(1 if fails else 0)
