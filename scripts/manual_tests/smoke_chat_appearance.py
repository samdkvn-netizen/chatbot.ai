"""Kiểm tra nhanh (offscreen) cho giao diện chat & hình nền - không đụng AI."""
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from PySide6.QtCore import QCoreApplication
from PySide6.QtGui import QImage, QColor
from PySide6.QtWidgets import QApplication

app = QApplication.instance() or QApplication(sys.argv)

from face.chat_appearance import (
    ChatAppearanceStore, DEFAULT_APPEARANCE, WALLPAPER_GROUPS, WALLPAPERS,
    normalize_appearance, render_wallpaper, resolve_wallpaper,
)
from face.chat_appearance_panel import ChatAppearancePanel
from face.chat_window import ChatWindow

failures = []


def check(name, cond, extra=""):
    if cond:
        print(f"  OK   {name}")
    else:
        failures.append(name)
        print(f"  FAIL {name} {extra}")


tmp = Path(tempfile.mkdtemp(prefix="berry_ui_")).resolve()
cfg = tmp / "face_config.json"
assets = tmp / "ui_backgrounds"
store = ChatAppearanceStore(config_path=cfg, assets_dir=assets)

print("\n[1] Thư viện hình nền")
keys = [w.key for _, items in WALLPAPER_GROUPS for w in items]
check("12 hình nền dựng sẵn", len(keys) == 12, str(len(keys)))
for k in keys:
    img = render_wallpaper(k, 640, 400)
    check(f"render {k}", not img.isNull() and img.width() == 640)

print("\n[2] Lưu & tải cài đặt")
values = normalize_appearance({**DEFAULT_APPEARANCE, "brightness": 115, "overlay": 45})
check("save", store.save(values))
loaded, notice = store.load()
check("lưu độ sáng", loaded["brightness"] == 115, str(loaded))
check("lưu lớp phủ", loaded["overlay"] == 45, str(loaded))
check("mặc định là fill", loaded["mode"] == "fill", loaded["mode"])
check("không có thông báo", notice == "", notice)

print("\n[3] Ảnh cá nhân từ máy")
src = tmp / "my_photo.png"
img = QImage(300, 200, QImage.Format.Format_RGB32)
img.fill(QColor("#FF8FB1"))
check("tạo ảnh gốc", img.save(str(src)))
key1 = store.import_image(src)
check("import ảnh", bool(key1) and key1.startswith("custom:"), str(key1))
key2 = store.import_image(src)
check("không trùng tên file", key1 != key2, f"{key1} vs {key2}")
check("ảnh gốc còn nguyên", src.is_file())
entries = store.custom_entries()
check("thư viện có 2 ảnh", len(entries) == 2, str(entries))
custom_img = resolve_wallpaper(key1, assets_dir=assets)
check("đọc được ảnh cá nhân", custom_img is not None and not custom_img.isNull())
check("chặn path traversal", resolve_wallpaper("custom:../evil.png") is None)

print("\n[4] Ảnh mất -> quay về mặc định")
missing = store._resolve_custom(key1)
missing.unlink()
loaded2, notice2 = store.load() if False else (None, None)
store.save({**DEFAULT_APPEARANCE, "background": key1})
loaded2, notice2 = store.load()
check("tự về nền mặc định", loaded2["background"] == "flower_sakura", loaded2["background"])
check("có thông báo nhẹ nhàng", bool(notice2), notice2)

print("\n[5] Xóa ảnh trong thư viện")
check("xóa ảnh", store.delete_custom(key2))
check("thư mục trống", store.custom_entries() == [])
check("ảnh gốc vẫn còn", src.is_file())

print("\n[6] ChatWindow + nền")
win = ChatWindow()
win.resize(430, 640)
win.show()
app.processEvents()
check("ChatWindow dựng được", win.isVisible())
check("giá trị nền hợp lệ sau khi nạp",
      win.appearance_values()["background"] in WALLPAPERS
      or win.appearance_values()["background"].startswith("custom:"),
      str(win.appearance_values()))
win._apply_appearance_values({**DEFAULT_APPEARANCE, "brightness": 130, "mode": "fit"})
app.processEvents()
check("đổi độ sáng/mode", win.appearance_values()["mode"] == "fit")

print("\n[7] Tin nhắn ngắn & dài + streaming")
win.append_message("user", "Chào Berry 💜")
win.append_message("assistant", "Xin chào! " * 80)
app.processEvents()
rows = win._view._message_rows
check("có 2 bong bóng", len(rows) == 2, str(len(rows)))
check("tin nhắn dài giữ nguyên nội dung",
      len(rows[-1].plain_text()) >= 795, str(len(rows[-1].plain_text())))
win.begin_stream()
for chunk in ("Đây ", "là ", "câu ", "trả ", "lời ", "streaming."):
    win.append_stream(chunk)
app.processEvents()
win.complete_stream()
app.processEvents()
check("streaming xong", "streaming" in win._view.toPlainText())

print("\n[8] Panel Chat Appearance")
panel = ChatAppearancePanel(store, win.appearance_values(), win._apply_appearance_values)
panel.show()
app.processEvents()
check("panel mở", panel.isVisible())
check("có thumbnail nhóm", len(panel._thumb_buttons) == 12, str(len(panel._thumb_buttons)))
panel._select_background("neon_purple")
app.processEvents()
check("chọn neon", win.appearance_values()["background"] == "neon_purple")
panel._blur.setValue(8)
panel._overlay.setValue(60)
app.processEvents()
check("blur/overlay áp dụng",
      win.appearance_values()["blur"] == 8 and win.appearance_values()["overlay"] == 60,
      str(win.appearance_values()))
panel._static.setChecked(True)
app.processEvents()
v = win.appearance_values()
check("nền tĩnh tắt hiệu ứng", not v["effects_flowers"] and not v["effects_neon"], str(v))
panel._static.setChecked(False)
app.processEvents()
v = win.appearance_values()
check("bật lại hiệu ứng", v["effects_flowers"] and v["effects_neon"], str(v))
check("stage ảnh xem trước", panel.stage_custom_image(src))
check("chưa áp dụng khi chưa xác nhận", win.appearance_values()["background"] == "neon_purple")
panel._confirm_pending_image()
app.processEvents()
check("xác nhận áp dụng ảnh", win.appearance_values()["background"].startswith("custom:"),
      str(win.appearance_values()["background"]))
panel._reset_default()
app.processEvents()
check("reset mặc định", win.appearance_values() == normalize_appearance(DEFAULT_APPEARANCE),
      str(win.appearance_values()))
panel.close()

print("\n[9] Đổi nền nhiều lần & đóng")
for k in list(WALLPAPERS)[:6]:
    win._apply_appearance_values({**DEFAULT_APPEARANCE, "background": k})
    app.processEvents()
check("đổi nền liên tục OK", win.appearance_values()["background"] in WALLPAPERS)
win.shutdown()
app.processEvents()
check("shutdown OK", not win.isVisible())

shutil.rmtree(tmp, ignore_errors=True)
print("\n===== KẾT QUẢ:", "TẤT CẢ PASS" if not failures else f"{len(failures)} FAIL: {failures}")
sys.exit(1 if failures else 0)
