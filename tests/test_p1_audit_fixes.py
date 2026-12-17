"""Kiểm thử tập trung cho 5 lỗi P1 phát hiện trong báo cáo BERRY_FULL_PROJECT_AUDIT."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if "BERRY_DATA_DIR" not in os.environ:
    # ``tempfile.mkdtemp`` luôn tạo thư mục, kể cả khi env đã có sẵn — chỉ tạo
    # khi thực sự cần để không rác thư mục tạm trong thư mục dự án.
    os.environ["BERRY_DATA_DIR"] = tempfile.mkdtemp(prefix="berry_p1_audit_env_")

from PySide6.QtCore import QEvent, QPointF
from PySide6.QtGui import QEnterEvent
from PySide6.QtWidgets import QApplication

import berry_app
from app.bootstrap import PROCESSING_IDLE
from core import config, speaker_recognition, state, tts
from face.screen_face import DEFAULT


class _DummyWakeWorker:
    """Giả lập WakeWordWorker không mở micro thật."""

    created: list["_DummyWakeWorker"] = []

    def __init__(self, *, hands_free: bool = False, parent=None, device_index=None) -> None:
        self.hands_free = hands_free
        self.parent = parent
        self.device_index = device_index
        self.running = False
        self.paused = False
        self.resume_calls = 0
        self.stop_calls = 0
        self.detected = _DummySignal()
        self.speech_started = _DummySignal()
        self.barge_in_detected = _DummySignal()
        self.mic_error = _DummySignal()
        _DummyWakeWorker.created.append(self)

    def start(self) -> None:
        self.running = True

    def isRunning(self) -> bool:
        return self.running

    def set_hands_free(self, on: bool) -> None:
        self.hands_free = bool(on)

    def pause(self, wait_closed: bool = True) -> None:
        self.paused = True

    def resume(self) -> None:
        self.paused = False
        self.resume_calls += 1

    def stop(self) -> None:
        self.running = False
        self.paused = True
        self.stop_calls += 1


class _DummySignal:
    def connect(self, _slot) -> None:
        pass


class TestP1AuditFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="berry_p1_audit_")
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

    def test_p1_01_hover_toolbar_shows_and_triggers_settings_and_camera(self) -> None:
        win = self._make_window({"voice_enabled": True, "quiet_mode": False, "camera_enabled": False})
        win.move(200, 200)
        win.show()
        self._app.processEvents()

        self.assertFalse(win._toolbar.isVisible())
        self.assertFalse(win._control_panel.isVisible())
        enter_ev = QEnterEvent(QPointF(10, 10), QPointF(10, 10), QPointF(10, 10))
        win.enterEvent(enter_ev)
        self._app.processEvents()
        self.assertFalse(win._toolbar.isVisible())
        self.assertFalse(win._control_panel.isVisible())

        toolbar_ref = win._toolbar
        with mock.patch.object(berry_app, "SettingsDialog") as mock_dlg_cls:
            mock_dlg_cls.return_value.exec.return_value = 0
            win._toolbar._settings.click()
            mock_dlg_cls.assert_called_once()

        with mock.patch.object(win, "_start_camera", return_value=False) as mock_start_cam:
            win._toolbar._camera.click()
            mock_start_cam.assert_called_once()
        self.assertIs(win._toolbar, toolbar_ref)

        win._show_toolbar()
        self.assertTrue(win._toolbar.isVisible())
        win.close()
        self.assertFalse(win._toolbar.isVisible())
        self.assertFalse(win._control_panel.isVisible())
        self.assertFalse(win._toolbar_hide_timer.isActive())

    def test_p1_02_toolbar_voice_and_quiet_signals_sync_without_typeerror(self) -> None:
        win = self._make_window({"voice_enabled": False, "quiet_mode": True})
        self.assertFalse(win._toolbar._voice.isChecked())
        self.assertEqual(win._toolbar._voice.text(), "🔇")
        self.assertTrue(win._toolbar._quiet.isChecked())

        win._toolbar.voice_clicked.emit()
        self.assertTrue(win._voice_enabled)
        self.assertTrue(win._toolbar._voice.isChecked())
        self.assertTrue(win._chat_window._voice)

        win._speaking = True
        with mock.patch.object(win._voice_engine, "stop") as mock_ve_stop, \
             mock.patch("app.voice_mixin.stop_speaking") as mock_stop:
            win._toolbar.voice_clicked.emit()
            mock_ve_stop.assert_called_once()
            mock_stop.assert_called_once()
        self.assertFalse(win._voice_enabled)
        self.assertFalse(win._toolbar._voice.isChecked())
        self.assertFalse(win._chat_window._voice)

        win._toolbar.quiet_clicked.emit()
        self.assertFalse(win._quiet_mode)
        self.assertFalse(win._toolbar._quiet.isChecked())
        self.assertFalse(win._chat_window._quiet)

    def test_p1_03_emotion_and_processing_attributes_initialized_before_greeting(self) -> None:
        win = self._make_window({"mic_enabled": True})
        self.assertEqual(win._processing_state, PROCESSING_IDLE)
        self.assertEqual(win._current_emotion, DEFAULT)
        self.assertEqual(win._emotion_changed_at, 0.0)
        self.assertEqual(win._emotion_hold_until, 0.0)

        win._stop_active_audio()
        win._reset_expression(win._expr_seq)

        with mock.patch.object(speaker_recognition, "is_owner_enrolled", return_value=True):
            win._on_heard_with_speaker("xin chào", speaker_recognition.SPEAKER_OTHER, 0.45)
            win._on_heard_with_speaker("xin chào", speaker_recognition.SPEAKER_UNKNOWN, 0.70)

        win._state_manager.force_state(state.InteractionState.LISTENING)
        win._on_listen_finished()
        self.assertEqual(win._processing_state, PROCESSING_IDLE)

    def test_p1_04_hands_free_resumes_when_wake_word_disabled(self) -> None:
        _DummyWakeWorker.created.clear()
        win = self._make_window(
            {
                "mic_enabled": True,
                "wake_word_enabled": False,
                "hands_free": True,
                "always_on_listening": True,
            }
        )
        with mock.patch("app.voice_mixin.WakeWordWorker", _DummyWakeWorker), \
             mock.patch("app.voice_mixin.wake_available", return_value=True):
            win._start_wake_word()
            self.assertEqual(len(_DummyWakeWorker.created), 1)
            worker = win._wake_worker
            self.assertIsNotNone(worker)
            self.assertTrue(worker.running)
            self.assertFalse(worker.paused)

            win._pause_wake_word(wait_closed=False)
            self.assertTrue(worker.paused)
            win._resume_wake_word_later(delay_ms=100)
            self.assertTrue(win._wake_resume_timer.isActive())
            win._resume_wake_word_now()
            self.assertFalse(worker.paused)
            self.assertGreaterEqual(worker.resume_calls, 2)
            self.assertEqual(len(_DummyWakeWorker.created), 1)

            win._set_hands_free(False)
            self.assertEqual(worker.stop_calls, 1)
            self.assertIsNone(win._wake_worker)

    def test_p1_05_sapi_com_init_uninit_and_interrupt_on_background_thread(self) -> None:
        if os.name != "nt":
            self.skipTest("SAPI COM chỉ áp dụng trên Windows")

        com_events: list[tuple[str, int]] = []
        speak_calls: list[tuple[str, int, int]] = []
        started = threading.Event()

        class _FakeToken:
            Id = "VI_TOKEN_1"

            def GetDescription(self) -> str:
                return "Microsoft An - Vietnamese (Vietnam)"

        class _FakeSpVoice:
            def __init__(self) -> None:
                self.Voice = None
                self.Rate = 0
                self._polls = 0

            def GetVoices(self):
                return [_FakeToken()]

            def Speak(self, text: str, flags: int = 0) -> None:
                speak_calls.append((text, flags, threading.get_ident()))
                if text:
                    started.set()

            def WaitUntilDone(self, _ms: int) -> bool:
                self._polls += 1
                tts._STOP.wait(timeout=0.05)
                return self._polls > 20

        fake_pythoncom = types.ModuleType("pythoncom")
        fake_pythoncom.CoInitialize = lambda: com_events.append(("init", threading.get_ident()))
        fake_pythoncom.CoUninitialize = lambda: com_events.append(("uninit", threading.get_ident()))

        fake_win32com = types.ModuleType("win32com")
        fake_win32com_client = types.ModuleType("win32com.client")
        fake_win32com_client.Dispatch = lambda prog_id: _FakeSpVoice()
        fake_win32com.client = fake_win32com_client

        tts._STOP.clear()
        gen = tts.new_generation()
        result_holder: dict[str, object] = {}

        def _worker() -> None:
            result_holder["tid"] = threading.get_ident()
            result_holder["ok"] = tts._speak_sapi("Xin chào bạn", generation=gen)

        with mock.patch.dict(
            sys.modules,
            {
                "pythoncom": fake_pythoncom,
                "win32com": fake_win32com,
                "win32com.client": fake_win32com_client,
            },
        ):
            th = threading.Thread(target=_worker, name="test-sapi-bg")
            th.start()
            self.assertTrue(started.wait(timeout=2.0))
            tts.stop_speaking()
            th.join(timeout=2.0)

        self.assertFalse(th.is_alive())
        self.assertTrue(result_holder.get("ok"))
        bg_tid = result_holder["tid"]

        self.assertEqual(com_events, [("init", bg_tid), ("uninit", bg_tid)])
        self.assertGreaterEqual(len(speak_calls), 2)
        self.assertEqual(speak_calls[0], ("Xin chào bạn", tts._SAPI_SVSF_ASYNC, bg_tid))
        self.assertEqual(
            speak_calls[1],
            ("", tts._SAPI_SVSF_ASYNC | tts._SAPI_SVSF_PURGE, bg_tid),
        )


if __name__ == "__main__":
    unittest.main()
