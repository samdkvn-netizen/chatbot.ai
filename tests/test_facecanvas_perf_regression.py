"""Regression tests for FaceCanvas caching, neon border, adaptive FPS, and visual integrity."""

from __future__ import annotations

import os
import sys
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from face import screen_face


class TestFaceCanvasPerfRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([sys.argv[0]])

    def _new_canvas(self) -> screen_face.FaceCanvas:
        c = screen_face.FaceCanvas()
        c.set_idle_actions(False)
        c.show()
        self.app.processEvents()
        return c

    def test_1_all_expressions_render_and_cache_valid(self) -> None:
        """All expressions (21+ in EXPRESSIONS) must render cleanly without errors."""
        c = self._new_canvas()
        try:
            self.assertGreaterEqual(len(screen_face.EXPRESSIONS), 21)
            for name in screen_face.EXPRESSIONS:
                c.react_expression(name)
                c.repaint()
                self.app.processEvents()
                img = c.grab().toImage()
                self.assertFalse(img.isNull(), f"Null image for expression {name}")
                self.assertEqual(img.width(), c.width())
                self.assertEqual(img.height(), c.height())
                self.assertEqual(c.expression(), name)
        finally:
            c.stop()
            c.close()

    def test_2_blink_and_gaze_preserve_30fps(self) -> None:
        """Blink and eye movement must keep 30 FPS and stay smooth even during deep idle."""
        c = self._new_canvas()
        try:
            c._last_interaction_ts = time.monotonic() - 120.0
            c._color = c._target
            c._transition_p = 1.0
            c._gaze_controller._gaze = (0.0, 0.0)
            c._last_gaze_xy = (0.0, 0.0)

            self.assertTrue(c.trigger_blink("normal"))
            c._tick()
            self.assertEqual(c._timer.interval(), c._normal_interval)

            self.assertTrue(c.look("LOOK_LEFT", hold=1.0))
            for _ in range(5):
                c._tick()
            self.assertEqual(c._timer.interval(), c._normal_interval)
            gx, gy = c._gaze_controller.gaze
            self.assertLessEqual(abs(gx), screen_face.GAZE_MAX_X + 0.5)
            self.assertLessEqual(abs(gy), screen_face.GAZE_MAX_Y + 0.5)
        finally:
            c.stop()
            c.close()

    def test_3_resize_invalidates_caches_and_renders(self) -> None:
        """Resizing FaceCanvas must invalidate pixmap/path caches and update rects."""
        c = self._new_canvas()
        try:
            c.repaint()
            self.assertIsNotNone(c._bg_pixmap)
            self.assertIsNotNone(c._border_pixmap)
            self.assertEqual(c._bg_size, (c.W, c.FACE_H))

            old_bg = c._bg_pixmap
            old_border = c._border_pixmap

            c.setMinimumSize(100, 100)
            c.setMaximumSize(1000, 1000)
            c.resize(360, 240)
            self.app.processEvents()
            c.repaint()
            self.assertIsNotNone(c._bg_pixmap)
            self.assertIsNot(c._bg_pixmap, old_bg)
            self.assertIsNot(c._border_pixmap, old_border)
            self.assertEqual(c._bg_size, (360, 240))
            self.assertEqual(c._border_key[:2], (360, 240))
        finally:
            c.stop()
            c.close()

    def test_4_color_and_neon_border_update(self) -> None:
        """Changing expression color must update cached neon border pixmap and visual output."""
        c = self._new_canvas()
        try:
            c.react_expression("vui")
            c.repaint()
            key_vui = c._border_key
            img_vui = c.grab().toImage()

            c.react_expression("tim")
            c.repaint()
            key_tim = c._border_key
            img_tim = c.grab().toImage()

            self.assertNotEqual(key_vui, key_tim)
            self.assertNotEqual(img_vui, img_tim)
        finally:
            c.stop()
            c.close()

    def test_5_adaptive_idle_fps_transitions_and_speaking_guard(self) -> None:
        """Verify 30 FPS -> 15 FPS (>15s) -> 5 FPS (>60s) -> 30 FPS on interaction & speaking."""
        c = self._new_canvas()
        try:
            def _freeze_random_motion() -> None:
                # Kiểm soát bộ đếm chớp mắt và liếc mắt ngẫu nhiên trong phạm vi test
                # để không kích hoạt nhánh animating=True ngoài ý muốn khi kiểm tra FPS idle.
                c._blink_controller.stop()
                c._blink_controller._next_in = 10.0
                c._gaze_controller._ambient_next = 10.0
                c._gaze_controller._micro_timer = 10.0
                c._last_gaze_xy = (c._gaze_controller.gaze[0], c._gaze_controller.gaze[1])

            c.react_expression("binh_thuong")
            c._gaze_controller.set_focused(True)
            for _ in range(30):
                c._tick()
            _freeze_random_motion()

            c._last_interaction_ts = time.monotonic()
            c._tick()
            self.assertEqual(c._timer.interval(), c._normal_interval)

            _freeze_random_motion()
            c._last_interaction_ts = time.monotonic() - 20.0
            c._tick()
            self.assertEqual(c._timer.interval(), c._mid_interval)

            _freeze_random_motion()
            c._last_interaction_ts = time.monotonic() - 70.0
            c._tick()
            self.assertEqual(c._timer.interval(), c._low_interval)

            c.set_speaking(True)
            c._tick()
            self.assertEqual(c._timer.interval(), c._normal_interval)
            c.set_speaking(False)

            for _ in range(25):
                c._tick()
            _freeze_random_motion()
            c._last_interaction_ts = time.monotonic() - 70.0
            c._tick()
            self.assertEqual(c._timer.interval(), c._low_interval)

            c.note_interaction()
            self.assertEqual(c._timer.interval(), c._normal_interval)
        finally:
            c.stop()
            c.close()

    def test_6_single_timer_no_duplicates(self) -> None:
        """FaceCanvas must maintain strictly 1 QTimer across all state transitions."""
        c = self._new_canvas()
        try:
            for expr in ("vui", "buon", "ngac_nhien", "binh_thuong"):
                c.set_expression(expr)
                c.set_low_power(True)
                c.set_low_power(False)
                c.pause()
                c.resume()
                c.note_interaction()
                c._tick()
            timers = c.findChildren(QTimer)
            self.assertEqual(len(timers), 1, f"Expected 1 QTimer, found {len(timers)}")
        finally:
            c.stop()
            c.close()

    def test_7_deep_idle_skips_redundant_updates_and_wakes_on_blink_or_expression(self) -> None:
        """Đợt T2: ở deep idle không gọi update() thừa khi khung hình không đổi, nhưng vẽ ngay khi chớp mắt/đổi biểu cảm."""
        c = self._new_canvas()
        try:
            c.react_expression("binh_thuong")
            c._gaze_controller.set_focused(True)
            for _ in range(30):
                c._tick()
            c._blink_controller.stop()
            c._blink_controller._next_in = 100.0
            c._gaze_controller._ambient_next = 100.0
            c._gaze_controller._micro_timer = 100.0
            c._last_gaze_xy = (c._gaze_controller.gaze[0], c._gaze_controller.gaze[1])
            c._last_interaction_ts = time.monotonic() - 120.0
            # Chốt 1 tick deep idle + paint để cache frame_key tĩnh.
            c._tick()
            c.repaint()
            self.app.processEvents()
            self.assertTrue(c._deep_idle_static)
            self.assertEqual(c._timer.interval(), c._low_interval)

            updates = {"n": 0}
            orig_update = c.update

            def counted_update(*a, **k):
                updates["n"] += 1
                return orig_update(*a, **k)

            c.update = counted_update
            # Khóa gaze cố định tại vị trí hiện tại để kiểm tra trạng thái tĩnh hoàn toàn.
            fixed_gaze = c._gaze_controller.gaze
            orig_gc_update = c._gaze_controller.update
            c._gaze_controller.update = lambda _dt: None
            c._gaze_controller._gaze = fixed_gaze
            c._last_gaze_xy = fixed_gaze

            for _ in range(15):
                c._tick()
            self.assertEqual(updates["n"], 0, "Static deep idle must not call update() redundantly")

            # Khôi phục gaze và kích hoạt chớp mắt -> phải vẽ lại ngay và về 30 FPS.
            c._gaze_controller.update = orig_gc_update
            self.assertTrue(c.trigger_blink("normal"))
            c._tick()
            self.assertGreaterEqual(updates["n"], 1)
            self.assertEqual(c._timer.interval(), c._normal_interval)

            # Đổi biểu cảm -> phải gọi update() ngay.
            prev_u = updates["n"]
            c.react_expression("vui")
            self.assertGreater(updates["n"], prev_u)
            self.assertEqual(c._timer.interval(), c._normal_interval)
        finally:
            c.stop()
            c.close()


if __name__ == "__main__":
    unittest.main()
