"""Kiểm thử toàn diện cho Berry Expression & Personality Animation System."""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import unittest

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

import berry_app
from core import config, state
from face import screen_face


CANONICAL_12 = (
    "NEUTRAL",
    "HAPPY",
    "EXCITED",
    "CURIOUS",
    "THINKING",
    "SURPRISED",
    "SAD",
    "CARING",
    "PLAYFUL",
    "SLEEPY",
    "LISTENING",
    "SPEAKING",
)


class TestExpressionSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([sys.argv[0]])
        cls._orig_history = config.HISTORY_PATH
        cls._orig_config = config.CONFIG_PATH
        cls._tmp_dir = tempfile.TemporaryDirectory()
        config.HISTORY_PATH = Path(cls._tmp_dir.name) / "history.json"
        config.CONFIG_PATH = Path(cls._tmp_dir.name) / "config.json"

    @classmethod
    def tearDownClass(cls) -> None:
        config.HISTORY_PATH = cls._orig_history
        config.CONFIG_PATH = cls._orig_config
        cls._tmp_dir.cleanup()

    def _make_window(self) -> berry_app.BerryWindow:
        cfg = {
            "voice_enabled": False,
            "idle_actions": False,
            "auto_listen": False,
            "mic_enabled": True,
            "wake_word_enabled": False,
        }
        win = berry_app.BerryWindow(cfg, [])
        win._voice_enabled = False
        win._no_persist = True
        return win

    def test_all_12_canonical_expressions_supported(self) -> None:
        canvas = screen_face.FaceCanvas()
        try:
            for name in CANONICAL_12:
                canvas.set_expression(name)
                resolved = screen_face.resolve_expression(name)
                self.assertIn(resolved, screen_face.EXPRESSIONS)
                self.assertEqual(canvas.expression(), resolved)
                shapes = screen_face.build(resolved, t=0.5, k=1.0, speaking=(name == "SPEAKING"))
                self.assertTrue(len(shapes) >= 2, f"Expression {name} produced too few shapes")

            canvas.set_expression("UNKNOWN_INVALID_EMOTION")
            self.assertEqual(canvas.expression(), screen_face.DEFAULT)
        finally:
            canvas.stop()

    def test_mouth_shapes_and_talking_restoration(self) -> None:
        canvas = screen_face.FaceCanvas()
        try:
            for expr, expected_mouth in (
                ("binh_thuong", "NEUTRAL"),
                ("vui", "SMILE"),
                ("hao_hung", "BIG_SMILE"),
                ("buon", "SAD"),
                ("to_mo", "OPEN"),
                ("ngac_nhien", "SURPRISED"),
                ("tinh_nghich", "PLAYFUL"),
            ):
                canvas.set_expression(expr)
                self.assertEqual(canvas.mouth_shape(), expected_mouth)

            canvas.set_expression("vui")
            canvas.set_speaking(True)
            self.assertEqual(canvas.mouth_shape(), "TALKING")
            canvas.set_speaking(False)
            self.assertEqual(canvas.mouth_shape(), "SMILE")
        finally:
            canvas.stop()

    def test_natural_blink_pupil_bounds_and_smooth_transition(self) -> None:
        canvas = screen_face.FaceCanvas()
        try:
            self.assertTrue(canvas.trigger_blink("normal"))
            for _ in range(15):
                canvas._tick()
            self.assertTrue(0.08 <= canvas._blink_controller.open_left <= 1.0)
            self.assertTrue(0.08 <= canvas._blink_controller.open_right <= 1.0)

            for direction in screen_face.PUPIL_DIRECTIONS:
                self.assertTrue(canvas.look(direction, hold=0.5))
                for _ in range(20):
                    canvas._tick()
                gx, gy = canvas._gaze_controller.gaze
                self.assertLessEqual(abs(gx), screen_face.GAZE_MAX_X + 0.5)
                self.assertLessEqual(abs(gy), screen_face.GAZE_MAX_Y + 0.5)

            canvas.set_expression("binh_thuong")
            canvas._transition_p = 1.0
            canvas.set_expression("to_mo")
            self.assertEqual(canvas._transition_p, 0.0)
            for _ in range(int(screen_face.TRANSITION_SECONDS * screen_face.FPS) + 2):
                canvas._tick()
            self.assertEqual(canvas._transition_p, 1.0)
            self.assertTrue(canvas._timer.isActive())
        finally:
            canvas.stop()

    def test_expression_priority_and_voice_pipeline(self) -> None:
        win = self._make_window()
        try:
            win._toggle_mic_enabled()
            self.assertEqual(win._state_manager.state, state.InteractionState.DISABLED)
            self.assertEqual(win._face.expression(), "binh")
            win._set_emotion("vui", hold_seconds=5.0)
            self.assertEqual(win._face.expression(), "binh")

            win._toggle_mic_enabled()
            self.assertEqual(win._state_manager.state, state.InteractionState.IDLE)

            win._state_manager.request_state(state.InteractionState.LISTENING)
            win._face.set_expression("lang_nghe")
            win._set_emotion("vui", hold_seconds=5.0)
            self.assertEqual(win._face.expression(), "lang_nghe")

            win._on_mic_error("Micro mất kết nối")
            self.assertEqual(win._state_manager.state, state.InteractionState.ERROR)
            self.assertEqual(win._face.expression(), "lo_lang")
            win._set_emotion("vui", hold_seconds=5.0)
            self.assertEqual(win._face.expression(), "lo_lang")

            win._state_manager.force_state(state.InteractionState.IDLE)
            win._set_emotion("ngac_nhien", hold_seconds=10.0)
            self.assertEqual(win._face.expression(), "ngac_nhien")
            self.assertLessEqual(win._emotion_hold_until - time.perf_counter(), 3.2)
        finally:
            win.close()

    def test_ui_regression_preserved(self) -> None:
        win = self._make_window()
        try:
            self.assertEqual(win._face.width(), screen_face.FaceCanvas.W)
            self.assertEqual(win._face.height(), screen_face.FaceCanvas.FACE_H)
            self.assertTrue(bool(win.windowFlags() & Qt.WindowType.FramelessWindowHint))
            self.assertTrue(win.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground))
            self.assertFalse(win._chat_window.isVisible())
        finally:
            win.close()


if __name__ == "__main__":
    unittest.main()
