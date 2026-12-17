"""Kiểm thử trải nghiệm Face-only Desktop Companion cho Berry AI.

Bao phủ:
1. Giao diện mặc định chỉ hiển thị khuôn mặt; rê chuột không tự mở HoverToolbar/ControlPanel.
2. Proximity-based gaze tracking theo hệ tọa độ Qt hiện tại (vào vùng gần -> nhìn theo mượt,
   rời vùng gần -> trả về tự nhiên, dời cửa sổ -> vùng lân cận dịch chuyển theo).
3. Nhấp chuột trái vào khuôn mặt mở hộp điều khiển riêng (Micro, Audio, Settings),
   kéo thả không mở nhầm, đóng hộp điều khiển không làm Berry thoát, chống mở trùng Settings.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if "BERRY_DATA_DIR" not in os.environ:
    # ``tempfile.mkdtemp`` luôn tạo thư mục, kể cả khi env đã có sẵn — chỉ tạo
    # khi thực sự cần để không rác thư mục tạm trong thư mục dự án.
    os.environ["BERRY_DATA_DIR"] = tempfile.mkdtemp(prefix="berry_face_only_env_")

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QEnterEvent, QMouseEvent
from PySide6.QtWidgets import QApplication

import berry_app
from core import config
from face.gaze_controller import GAZE_MAX_X, GAZE_MAX_Y
from face.screen_face import FaceCanvas


class TestFaceOnlyCompanion(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])
        cls._app.setQuitOnLastWindowClosed(False)

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="berry_face_only_")
        self._tmp_path = Path(self._tmp.name)
        self._orig_paths = {
            "DATA": config.DATA,
            "LOGS": config.LOGS,
            "VOICE": config.VOICE,
            "CONFIG_PATH": config.CONFIG_PATH,
            "HISTORY_PATH": config.HISTORY_PATH,
            "DB_PATH": config.DB_PATH,
        }
        config.DATA = self._tmp_path
        config.LOGS = self._tmp_path / "logs"
        config.VOICE = self._tmp_path / "voice"
        config.CONFIG_PATH = self._tmp_path / "face_config.json"
        config.HISTORY_PATH = self._tmp_path / "chat_history.json"
        config.DB_PATH = self._tmp_path / "berry.db"
        config.ensure_dirs()
        self._orig_prewarm = berry_app.prewarm_async
        berry_app.prewarm_async = lambda *a, **k: None
        self._windows: list[berry_app.BerryWindow] = []

    def tearDown(self) -> None:
        for w in self._windows:
            try:
                w.close()
                w.deleteLater()
            except Exception:
                pass
        self._app.processEvents()
        berry_app.prewarm_async = self._orig_prewarm
        for key, val in self._orig_paths.items():
            setattr(config, key, val)
        self._tmp.cleanup()

    def _make_window(self, cfg: dict | None = None) -> berry_app.BerryWindow:
        win = berry_app.BerryWindow(dict(cfg or {}), [])
        win._no_persist = True
        self._windows.append(win)
        return win

    def _click_face(self, win: berry_app.BerryWindow, dx: int = 0, dy: int = 0) -> None:
        local_start = QPointF(win._face.width() / 2.0, win._face.height() / 2.0)
        global_start = QPointF(win._face.mapToGlobal(local_start.toPoint()))
        local_end = QPointF(local_start.x() + dx, local_start.y() + dy)
        global_end = QPointF(global_start.x() + dx, global_start.y() + dy)

        press = QMouseEvent(
            QEvent.Type.MouseButtonPress,
            local_start,
            global_start,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        win._face.mousePressEvent(press)
        if dx or dy:
            move = QMouseEvent(
                QEvent.Type.MouseMove,
                local_end,
                global_end,
                Qt.MouseButton.NoButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
            win._face.mouseMoveEvent(move)
        release = QMouseEvent(
            QEvent.Type.MouseButtonRelease,
            local_end,
            global_end,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        win._face.mouseReleaseEvent(release)
        self._app.processEvents()

    def test_default_face_only_and_hover_does_not_open_controls(self) -> None:
        win = self._make_window({"voice_enabled": True, "mic_enabled": True})
        win.move(250, 220)
        win.show()
        self._app.processEvents()

        self.assertEqual(win.width(), FaceCanvas.W)
        self.assertEqual(win.height(), FaceCanvas.FACE_H)
        self.assertTrue(win._face.isVisible())
        self.assertFalse(win._toolbar.isVisible())
        self.assertFalse(win._control_panel.isVisible())
        self.assertFalse(win._chat_window.isVisible())
        self.assertFalse(win._input.isVisible())
        self.assertFalse(win._mic.isVisible())
        self.assertFalse(win._chat_btn.isVisible())

        win.enterEvent(QEnterEvent(QPointF(20, 20), QPointF(20, 20), QPointF(20, 20)))
        self._app.processEvents()
        self.assertFalse(win._toolbar.isVisible())
        self.assertFalse(win._control_panel.isVisible())

        win.leaveEvent(QEvent(QEvent.Type.Leave))
        self._app.processEvents()
        self.assertFalse(win._toolbar.isVisible())
        self.assertFalse(win._control_panel.isVisible())

    def test_proximity_gaze_tracks_near_and_returns_natural_when_far(self) -> None:
        win = self._make_window({"eye_tracking_enabled": True})
        win.move(300, 300)
        win.show()
        self._app.processEvents()

        canvas = win._face
        gc = canvas._gaze_controller
        gc.set_interaction_mode("IDLE")
        gc.look_at((0.0, 0.0), hold=1.0, fast=True)
        for _ in range(30):
            gc.update(1.0 / 30.0)

        face_rect = canvas._global_face_rect()
        enter_r, exit_r = canvas.proximity_radii()

        far_x = face_rect.right() + int(exit_r) + 250
        far_y = face_rect.center().y()
        self.assertFalse(canvas.is_global_point_near(far_x, far_y))
        canvas.track_global_point(far_x, far_y)
        self.assertFalse(canvas.is_cursor_in_proximity())
        self.assertFalse(gc.is_tracking_cursor())

        near_x = face_rect.right() + int(enter_r * 0.6)
        near_y = face_rect.center().y() - 40
        self.assertTrue(canvas.is_global_point_near(near_x, near_y))
        tx, ty = canvas.track_global_point(near_x, near_y)
        self.assertTrue(canvas.is_cursor_in_proximity())
        self.assertTrue(gc.is_tracking_cursor())
        self.assertGreater(tx, 0.0)
        self.assertLessEqual(abs(tx), GAZE_MAX_X)
        self.assertLessEqual(abs(ty), GAZE_MAX_Y)

        prev_x = gc.gaze[0]
        for _ in range(25):
            gc.update(1.0 / 30.0)
            step = abs(gc.gaze[0] - prev_x)
            self.assertLessEqual(step, 1.0)
            prev_x = gc.gaze[0]
        self.assertGreater(gc.gaze[0], 1.0)

        canvas.track_global_point(far_x, far_y)
        self.assertFalse(canvas.is_cursor_in_proximity())
        self.assertFalse(gc.is_tracking_cursor())
        self.assertEqual(gc._goal, (0.0, 0.0))
        for _ in range(45):
            gc.update(1.0 / 30.0)
        self.assertLess(abs(gc._current[0]), 0.6)
        self.assertLess(abs(gc._current[1]), 0.6)

        win.move(1400, 900)
        self._app.processEvents()
        self.assertFalse(canvas.is_global_point_near(near_x, near_y))
        new_rect = canvas._global_face_rect()
        self.assertTrue(canvas.is_global_point_near(new_rect.center().x(), new_rect.center().y()))

        self.assertEqual(len(canvas.findChildren(QTimer)), 1)

    def test_left_click_opens_separate_control_panel_and_syncs_real_actions(self) -> None:
        win = self._make_window({"voice_enabled": True, "mic_enabled": True, "quiet_mode": False})
        win.move(400, 300)
        win.show()
        self._app.processEvents()

        self._click_face(win, dx=20, dy=15)
        self.assertFalse(win._control_panel.isVisible())
        self.assertFalse(win._chat_window.isVisible())

        self._click_face(win, dx=0, dy=0)
        self.assertTrue(win._control_panel.isVisible())
        self.assertIsNone(win._control_panel.parent())
        self.assertFalse(win._chat_window.isVisible())
        self.assertEqual((win._face.width(), win._face.height()), (FaceCanvas.W, FaceCanvas.FACE_H))

        self.assertTrue(win._control_panel._mic_btn.isChecked())
        self.assertTrue(win._control_panel._audio_btn.isChecked())

        win._control_panel._mic_btn.click()
        self.assertFalse(win._mic_enabled)
        self.assertFalse(win._control_panel._mic_btn.isChecked())
        win._control_panel._mic_btn.click()
        self.assertTrue(win._mic_enabled)
        self.assertTrue(win._control_panel._mic_btn.isChecked())

        win._speaking = True
        with mock.patch.object(win._voice_engine, "stop") as mock_ve_stop, \
             mock.patch("app.voice_mixin.stop_speaking") as mock_stop:
            win._control_panel._audio_btn.click()
            mock_ve_stop.assert_called_once()
            mock_stop.assert_called_once()
        self.assertFalse(win._voice_enabled)
        self.assertFalse(win._control_panel._audio_btn.isChecked())
        self.assertFalse(win._chat_window._voice)

        created = []

        class _ReentrantSettingsDialog:
            def __init__(self, *a, **k) -> None:
                created.append(self)

            def exec(self) -> int:
                win._show_settings()
                return 0

            def raise_(self) -> None:
                pass

            def activateWindow(self) -> None:
                pass

        with mock.patch.object(berry_app, "SettingsDialog", _ReentrantSettingsDialog):
            win._control_panel._settings_btn.click()
        self.assertEqual(len(created), 1)

        win._control_panel.close()
        self._app.processEvents()
        self.assertFalse(win._control_panel.isVisible())
        self.assertTrue(win.isVisible())
        self.assertFalse(win._closing)


if __name__ == "__main__":
    unittest.main()
