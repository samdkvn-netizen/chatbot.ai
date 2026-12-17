"""Kiểm thử tích hợp cho Berry Voice-First Interaction (offscreen Qt + local audio)."""

from __future__ import annotations

import os
import sys
import tempfile
import wave
from pathlib import Path
from unittest.mock import MagicMock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import unittest

import numpy as np
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

import berry_app
from core import config, state, wake_word
from core.llm import strip_emotion_labels


class TestVoiceCompanion(unittest.TestCase):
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

    def _make_window(self, history=None) -> berry_app.BerryWindow:
        cfg = {
            "voice_enabled": False,
            "idle_actions": False,
            "auto_listen": False,
            "mic_enabled": True,
            "wake_word_enabled": False,
        }
        win = berry_app.BerryWindow(cfg, history if history is not None else [])
        win._voice_enabled = False
        win._no_persist = True
        return win

    def test_chat_hidden_on_startup_and_toggles_on_request(self) -> None:
        history = [
            {"role": "user", "content": "Chào Berry"},
            {"role": "assistant", "content": "Chào bạn!"},
        ]
        win = self._make_window(history=history)
        try:
            self.assertFalse(win._chat_window.isVisible())
            self.assertFalse(win._input_visible)

            win._toggle_chat()

            self.assertTrue(win._chat_window.isVisible())
            html_out = win._chat_window._view.toPlainText()
            self.assertIn("Chào Berry", html_out)
            self.assertIn("Chào bạn!", html_out)

            win._chat_window.close()
            self.assertFalse(win._chat_window.isVisible())
            self.assertTrue(win._mic_enabled)
            self.assertEqual(win._state_manager.state, state.InteractionState.IDLE)
        finally:
            win.close()

    def test_drag_face_does_not_open_chat(self) -> None:
        win = self._make_window()
        try:
            press = QMouseEvent(
                QMouseEvent.Type.MouseButtonPress,
                QPointF(50, 50),
                QPointF(100, 100),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
            move = QMouseEvent(
                QMouseEvent.Type.MouseMove,
                QPointF(80, 80),
                QPointF(130, 130),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
            release = QMouseEvent(
                QMouseEvent.Type.MouseButtonRelease,
                QPointF(80, 80),
                QPointF(130, 130),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
            )
            win._face.mousePressEvent(press)
            win._face.mouseMoveEvent(move)
            win._face.mouseReleaseEvent(release)
            self.assertFalse(win._chat_window.isVisible())
        finally:
            win.close()

    def test_wake_word_phrase_matching_and_pcm(self) -> None:
        self.assertTrue(wake_word.match_wake_phrase("berry ơi"))
        self.assertTrue(wake_word.match_wake_phrase("bê ri ơi"))
        self.assertTrue(wake_word.match_wake_phrase("[unk] berry ơi"))
        self.assertFalse(wake_word.match_wake_phrase("[unk]"))
        self.assertFalse(wake_word.match_wake_phrase("ơi"))
        self.assertFalse(wake_word.match_wake_phrase("xin chào"))

        sample = ROOT / "models" / "wake" / "berry_oi_vivos_x_low.wav"
        if sample.is_file():
            with wave.open(str(sample), "rb") as wf:
                pcm = wf.readframes(wf.getnframes())
            self.assertTrue(wake_word.detect_in_pcm(pcm))

        silence = np.zeros(16000, dtype=np.int16).tobytes()
        self.assertFalse(wake_word.detect_in_pcm(silence))

    def test_state_machine_disabled_and_mic_toggle(self) -> None:
        sm = state.StateManager()
        self.assertEqual(sm.state, state.InteractionState.IDLE)
        self.assertTrue(sm.request_state(state.InteractionState.DISABLED))
        self.assertEqual(sm.state, state.InteractionState.DISABLED)
        self.assertTrue(sm.request_state(state.InteractionState.IDLE))

        win = self._make_window()
        try:
            win._toggle_mic_enabled()
            self.assertFalse(win._mic_enabled)
            self.assertEqual(win._state_manager.state, state.InteractionState.DISABLED)
            win._start_listen = MagicMock()
            win._on_wake_detected()
            win._start_listen.assert_not_called()

            win._toggle_mic_enabled()
            self.assertTrue(win._mic_enabled)
            self.assertEqual(win._state_manager.state, state.InteractionState.IDLE)
        finally:
            win.close()

    def test_echo_prevention_and_no_overlap(self) -> None:
        win = self._make_window()
        try:
            win._wake_worker = MagicMock()
            win._voice_engine = MagicMock()
            win._voice_enabled = True

            win._speak("[vui] Chào bạn nhé!", "vui")
            win._wake_worker.pause.assert_called()
            self.assertTrue(win._speaking)
            spoken_text = win._voice_engine.speak.call_args[0][0]
            self.assertNotIn("[vui]", spoken_text)
            self.assertEqual(spoken_text, "Chào bạn nhé!")

            win._start_listen = MagicMock()
            win._on_wake_detected()
            win._start_listen.assert_not_called()

            win._on_mic_error("Micro bị ngắt kết nối")
            self.assertEqual(win._state_manager.state, state.InteractionState.ERROR)
        finally:
            win.close()

    def test_no_speech_does_not_submit_to_llm(self) -> None:
        win = self._make_window()
        try:
            win._on_submit = MagicMock()
            win._listen_from_wake = True
            win._on_listen_no_speech("Mình không nghe thấy gì.")
            win._on_submit.assert_not_called()
        finally:
            win.close()


if __name__ == "__main__":
    unittest.main()
