"""Chụp khung chat mở rộng với code block để kiểm tra trực quan."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from face import chat_appearance

chat_appearance.CONFIG_PATH = Path(__file__).resolve().parent / "_probe2.json"

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

app = QApplication.instance() or QApplication(sys.argv)

from face.chat_window import ChatWindow

OUT = Path(__file__).resolve().parent

MSG = "Đây là code mẫu:\n\n```python\nfor i in range(3):\n    print('Berry', i)\n```\n\nChúc bạn vui vẻ!"

w = ChatWindow()
w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
w._view._bg._prep_timer.stop()
w._view._bg._prepare_background()
w.setFixedSize(560, 700)
w.resize(560, 700)
w.show()

w.append_message("user", "Cho mình xin code mẫu nhé")
w.append_message("assistant", MSG)

for _ in range(80):
    app.processEvents()

w._view._bg._prep_timer.stop()
w._view._bg._prepare_background()
for _ in range(40):
    app.processEvents()

shot = w.grab()
print("window:", w.width(), "x", w.height(), "| shot:", shot.width(), "x", shot.height())
shot.save(str(OUT / "_shot_code.png"))
for r in w._view._message_rows:
    print(f"  {r.role:9s} bubble={r._bubble.width()}x{r._bubble.height()}")
w.shutdown()
