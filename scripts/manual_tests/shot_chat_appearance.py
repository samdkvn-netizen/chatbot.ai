"""Chụp ảnh giao diện chat để kiểm tra trực quan (offscreen)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt

app = QApplication.instance() or QApplication(sys.argv)

from face import chat_appearance
from face.chat_window import ChatWindow

OUT = Path(__file__).resolve().parent

# Chụp ảnh không được ghi đè cấu hình thật của người dùng
chat_appearance.CONFIG_PATH = Path(__file__).resolve().parent / "_shot_face_config.json"

CODE_REPLY = (
    "Đây là đoạn code mẫu:\n\n"
    "```python\n"
    "for i in range(3):\n"
    "    print(\"Berry\", i)\n"
    "```\n\n"
    "Chúc bạn làm việc vui vẻ!"
)

w = ChatWindow()
# Khoá kích thước để cửa sổ không bị Windows phóng to khi hiển thị
w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
w.setFixedSize(470, 700)
w.resize(470, 700)
w.show()
# thực hiện việc chuẩn bị nền ngay, không chờ timer 45ms
w._view._bg._prep_timer.stop()
w._view._bg._prepare_background()

w.append_message("user", "Chào Berry, hôm nay thế nào?")
w.append_message(
    "assistant",
    "Mình khỏe lắm! Hôm nay mình đã hoàn thành **bản báo cáo** và đang nghĩ đến bạn. "
    "Bạn muốn nghe mình kể thêm không?",
)
w.append_message("user", "Có, kể đi. Và cho mình xin code mẫu nhé.")
w.append_message("assistant", CODE_REPLY)

for _ in range(40):
    app.processEvents()

scenes = [
    ("_shot_sakura.png", "flower_sakura", 24, 100, 0),
    ("_shot_neon.png", "neon_purple", 40, 100, 0),
    ("_shot_bright.png", "nature_ocean", 10, 135, 0),
    ("_shot_static.png", "cute_clouds", 20, 100, 0),
]
for filename, bg, overlay, brightness, blur in scenes:
    effects = bg != "cute_clouds"
    w._apply_appearance_values({
        "background": bg,
        "mode": "fill",
        "blur": blur,
        "brightness": brightness,
        "overlay": overlay,
        "effects_flowers": effects,
        "effects_neon": effects,
    })
    w._view._bg._prep_timer.stop()
    w._view._bg._prepare_background()
    for _ in range(40):
        app.processEvents()
    ok = w.grab().save(str(OUT / filename))
    print(filename, "saved" if ok else "FAILED")

w.shutdown()
