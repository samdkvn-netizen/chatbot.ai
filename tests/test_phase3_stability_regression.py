"""Phase 3 Regression Tests: Piper TTS, Faster-Whisper/Vosk, Camera Perception, & Stability."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

import berry_app
from core import camera_perception, config, speech_model, tts
from core.voice_engine import VoiceEngine
from core.wake_word import WakeWordWorker


class _MockCap:
    def __init__(self, frame: np.ndarray) -> None:
        self._frame = frame
        self.released = False

    def isOpened(self) -> bool:
        return not self.released

    def set(self, prop, val) -> bool:
        return True

    def read(self):
        if self.released:
            return False, None
        return True, self._frame

    def release(self) -> None:
        self.released = True


class TestPhase3StabilityRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([sys.argv[0]])

    def test_1_piper_lazy_init_no_eager_prewarm_and_clean_unload(self) -> None:
        """WP1: Piper must default to lazy init (PIPER_PREWARM=False) and unload cleanly."""
        self.assertFalse(config.PIPER_PREWARM)
        tts.unload_piper_voice(force=True)
        self.assertFalse(tts.is_piper_loaded())

        with tempfile.TemporaryDirectory() as tmp:
            out_wav = Path(tmp) / "p3_test.wav"
            tts.synthesize_preview("Xin chào Berry.", emotion="vui", out_path=out_wav)
            self.assertTrue(out_wav.is_file())
            self.assertTrue(tts.is_piper_loaded())

        self.assertTrue(tts.unload_piper_voice(force=True))
        self.assertFalse(tts.is_piper_loaded())

        ve = VoiceEngine()
        ve.stop()
        ve.shutdown()

    def test_2_stt_preprocess_and_vosk_unload(self) -> None:
        """WP2: preprocess_pcm_for_stt stays accurate float32 and Vosk unloads cleanly."""
        t = np.linspace(0.0, 1.0, 16000, endpoint=False)
        pcm = (np.sin(2.0 * np.pi * 440.0 * t) * 8000.0).astype(np.int16).tobytes()
        audio = speech_model.preprocess_pcm_for_stt(pcm, sample_rate=16000)
        self.assertEqual(audio.dtype, np.float32)
        self.assertEqual(audio.size, 16000)
        self.assertLessEqual(float(np.max(np.abs(audio))), 1.0)
        self.assertGreater(float(np.max(np.abs(audio))), 0.5)

        if speech_model.vosk_available():
            _m = speech_model.get_model()
            self.assertIsNotNone(_m)
            self.assertTrue(speech_model.is_vosk_loaded())
            del _m
            self.assertTrue(speech_model.unload_vosk_model(force=True))
            self.assertFalse(speech_model.is_vosk_loaded())

        ww = WakeWordWorker()
        ww.stop()
        self.assertFalse(ww.isRunning())

    def test_3_camera_perception_start_stop_cleanup_and_gesture(self) -> None:
        """WP3: Camera start/stop releases capture, thread, and estimators; GestureDetector works on top 60%."""
        camera_perception._ensure_cv()
        dark_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        caps: list[_MockCap] = []

        for _ in range(3):
            cap = _MockCap(dark_frame)
            caps.append(cap)
            cam = camera_perception.CameraPerception(fps=6.0, process_width=320)
            cam._open_camera = lambda c=cap: c
            self.assertTrue(cam.start())
            deadline = time.monotonic() + 2.0
            while cam._cap is None and time.monotonic() < deadline:
                time.sleep(0.01)
            cam.stop()
            self.assertFalse(cam.running)
            self.assertTrue(cap.released)
            self.assertIsNone(cam._face)
            self.assertIsNone(cam._expr)
            self.assertIsNone(cam._gesture)

        cam_threads = [th for th in threading.enumerate() if th.name == "berry-camera" and th.is_alive()]
        self.assertEqual(cam_threads, [])

        gd = camera_perception.GestureDetector()
        g, cx = gd.detect(dark_frame, time.perf_counter())
        self.assertEqual(g, camera_perception.Gesture.NONE)
        self.assertIsNone(cx)

    def test_4_berry_window_restart_stability_no_leaked_timers_or_models(self) -> None:
        """WP4: Start -> idle -> close -> restart -> close must not leak timers, threads, or models."""
        old_hist = config.HISTORY_PATH
        old_cfg = config.CONFIG_PATH
        old_db = config.DB_PATH
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            config.HISTORY_PATH = tmp_p / "chat_history.json"
            config.CONFIG_PATH = tmp_p / "face_config.json"
            config.DB_PATH = tmp_p / "berry.db"
            try:
                for _cycle in range(2):
                    win = berry_app.BerryWindow(
                        {"voice_enabled": True, "idle_actions": False, "auto_listen": False},
                        [],
                    )
                    win._no_persist = True
                    win.show()
                    self.app.processEvents()
                    active_timers = [t for t in win.findChildren(QTimer) if t.isActive()]
                    self.assertLessEqual(len(active_timers), 4)
                    self.assertFalse(tts.is_piper_loaded())
                    win.close()
                    self.app.processEvents()
                    self.assertFalse(tts.is_piper_loaded())
                    self.assertFalse(speech_model.is_whisper_loaded())
                    self.assertFalse(speech_model.is_vosk_loaded())
            finally:
                config.HISTORY_PATH = old_hist
                config.CONFIG_PATH = old_cfg
                config.DB_PATH = old_db


if __name__ == "__main__":
    unittest.main()
