"""Final visual proof: report's exact scenario (470px, history, stream 25 chunks)."""
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from face import chat_appearance

TMP = Path(tempfile.mkdtemp(prefix="berry_vis_"))
chat_appearance.CONFIG_PATH = TMP / "cfg.json"

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

app = QApplication.instance() or QApplication(sys.argv)

from face.chat_window import ChatWindow

OUT = Path(__file__).resolve().parent

w = ChatWindow()
w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
w.resize(470, 700)
w.show()
for _ in range(60):
    app.processEvents()
w._view._bg._prep_timer.stop()
w._view._bg._prepare_background()

w.set_history([
    {"role": "user" if i % 2 == 0 else "assistant",
     "content": f"Tin nhắn số {i} với nội dung vừa phải để tạo chiều cao."}
    for i in range(12)
])
for _ in range(60):
    app.processEvents()
w._view.scroll_to_bottom()
for _ in range(60):
    app.processEvents()

bar = w._view.verticalScrollBar()
print(f"start: value={bar.value()} max={bar.maximum()}")

w.begin_stream()
for _ in range(30):
    app.processEvents()

for i in range(25):
    w.append_stream("cụm từ trong câu trả lời dài của Berry. ")
    for _ in range(6):
        app.processEvents()
    time.sleep(0.002)

for _ in range(60):
    app.processEvents()
print(f"end  : value={bar.value()} max={bar.maximum()} "
      f"near_bottom={w._view.is_near_bottom()}")

w._view._bg._prep_timer.stop()
w._view._bg._prepare_background()
for _ in range(40):
    app.processEvents()
w.grab().save(str(OUT / "_fixed_scroll.png"))
print("saved _fixed_scroll.png")
w.shutdown()
