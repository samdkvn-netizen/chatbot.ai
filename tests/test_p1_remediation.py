#!/usr/bin/env python3
"""Kiểm thử khắc phục P1: VOICE-01, SLEEP-01, EMO-01 và PERF-01."""

from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from logging.handlers import RotatingFileHandler
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

import berry_app
from core import config, llm, personality, speech_model, vad, wake_word


class VoiceShutdownTests(unittest.TestCase):
    """P1-Fix-1 (VOICE-01): BerryWindow.closeEvent dừng VoiceEngine sạch và an toàn."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([sys.argv[0]])

    def setUp(self) -> None:
        self._tmpdir = Path(tempfile.mkdtemp(prefix="berry_p1_voice_"))
        self._old_db = config.DB_PATH
        self._old_hist = config.HISTORY_PATH
        self._old_cfg = config.CONFIG_PATH
        config.DB_PATH = self._tmpdir / "berry.db"
        config.HISTORY_PATH = self._tmpdir / "chat_history.json"
        config.CONFIG_PATH = self._tmpdir / "face_config.json"

    def tearDown(self) -> None:
        config.DB_PATH = self._old_db
        config.HISTORY_PATH = self._old_hist
        config.CONFIG_PATH = self._old_cfg
        for p in self._tmpdir.glob("*"):
            try:
                p.unlink()
            except OSError:
                pass
        try:
            self._tmpdir.rmdir()
        except OSError:
            pass

    def _make_window(self) -> berry_app.BerryWindow:
        win = berry_app.BerryWindow(
            {
                "voice_enabled": True,
                "idle_actions": False,
                "auto_listen": False,
                "mic_enabled": False,
                "wake_word_enabled": False,
            },
            [],
        )
        win._no_persist = True
        return win

    def test_close_stops_active_voice_engine_thread(self) -> None:
        started = threading.Event()
        stop_called = threading.Event()

        def fake_speak(text, generation=None, emotion=None):
            stop_called.clear()
            started.set()
            stop_called.wait(timeout=2.0)
            return False

        def fake_stop():
            stop_called.set()

        win = self._make_window()
        with patch("core.voice_engine.tts.speak", side_effect=fake_speak), patch(
            "core.voice_engine.tts.stop_speaking", side_effect=fake_stop
        ):
            win._voice_engine.speak("Xin chào bạn đang thử đóng cửa sổ.")
            self.assertTrue(started.wait(timeout=1.5))
            voice_thread = win._voice_engine._thread
            self.assertIsNotNone(voice_thread)
            self.assertTrue(voice_thread.is_alive())

            win.close()

            self.assertTrue(stop_called.is_set())
            self.assertFalse(voice_thread.is_alive())
            self.assertFalse(win._voice_engine.is_playing())

    def test_close_when_voice_engine_idle(self) -> None:
        win = self._make_window()
        self.assertFalse(win._voice_engine.is_playing())
        win.close()
        self.assertFalse(win._voice_engine.is_playing())

    def test_close_when_voice_engine_none(self) -> None:
        win = self._make_window()
        win._voice_engine = None
        win.close()

    def test_close_multiple_times_is_safe(self) -> None:
        win = self._make_window()
        win.close()
        win.close()
        self.assertFalse(win._voice_engine.is_playing())


class _FakeRecognizer:
    def __init__(self, trigger_after: int | None = None) -> None:
        self._reads = 0
        self._trigger_after = trigger_after

    def AcceptWaveform(self, raw: bytes) -> bool:
        self._reads += 1
        return self._trigger_after is not None and self._reads >= self._trigger_after

    def Result(self) -> str:
        return json.dumps({"text": "berry ơi"})

    def PartialResult(self) -> str:
        return json.dumps({"partial": ""})

    def Reset(self) -> None:
        pass


class _FakePyAudioHarness:
    """Mô phỏng PyAudio để kiểm thử phục hồi micro và đảm bảo không trùng stream."""

    def __init__(self, open_outcomes: list[object], read_outcomes: list[object]) -> None:
        self._open_outcomes = list(open_outcomes)
        self._read_outcomes = list(read_outcomes)
        self.open_calls = 0
        self.active_streams = 0
        self.max_concurrent_streams = 0
        self.closed_streams = 0
        self.paInt16 = 8
        self._lock = threading.Lock()
        self.silent_frame = np.zeros(vad.FRAME_SAMPLES, dtype=np.int16).tobytes()
        t = np.arange(vad.FRAME_SAMPLES, dtype=np.float32) / float(speech_model.SAMPLE_RATE)
        tone = (np.sin(2 * np.pi * 220.0 * t) * 18000.0).astype(np.int16)
        self.voice_frame = tone.tobytes()

    def make_module(self):
        harness = self

        class _FakeStream:
            def __init__(self) -> None:
                self._closed = False
                with harness._lock:
                    harness.active_streams += 1
                    harness.max_concurrent_streams = max(
                        harness.max_concurrent_streams, harness.active_streams
                    )

            def read(self, n, exception_on_overflow=False):
                with harness._lock:
                    outcome = (
                        harness._read_outcomes.pop(0)
                        if harness._read_outcomes
                        else "silent"
                    )
                if isinstance(outcome, Exception):
                    raise outcome
                if outcome == "voice":
                    return harness.voice_frame
                time.sleep(0.002)
                return harness.silent_frame

            def stop_stream(self) -> None:
                pass

            def close(self) -> None:
                if not self._closed:
                    self._closed = True
                    with harness._lock:
                        harness.active_streams -= 1
                        harness.closed_streams += 1

        class _FakePyAudio:
            def open(self, **kwargs):
                with harness._lock:
                    harness.open_calls += 1
                    outcome = (
                        harness._open_outcomes.pop(0)
                        if harness._open_outcomes
                        else "ok"
                    )
                if isinstance(outcome, Exception):
                    raise outcome
                return _FakeStream()

            def terminate(self) -> None:
                pass

        mod = types.ModuleType("pyaudio")
        mod.PyAudio = _FakePyAudio
        mod.paInt16 = harness.paInt16
        return mod


class WakeWordRecoveryTests(unittest.TestCase):
    """P1-Fix-2 (SLEEP-01): WakeWordWorker tự phục hồi micro có kiểm soát (mô phỏng)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([sys.argv[0]])

    def test_default_retry_backoff_schedule(self) -> None:
        self.assertEqual(wake_word.MIC_RETRY_BACKOFFS, (2.0, 5.0, 10.0))

    def test_normal_mic_no_retries_and_single_stream(self) -> None:
        harness = _FakePyAudioHarness(open_outcomes=["ok"], read_outcomes=["silent"] * 20)
        statuses: list[str] = []
        errors: list[str] = []
        with patch.dict(sys.modules, {"pyaudio": harness.make_module()}), patch.object(
            speech_model, "is_available", return_value=True
        ), patch.object(
            speech_model, "new_recognizer", return_value=_FakeRecognizer()
        ):
            worker = wake_word.WakeWordWorker(retry_backoffs=(0.01, 0.02, 0.03))
            worker.status_changed.connect(statuses.append, Qt.ConnectionType.DirectConnection)
            worker.mic_error.connect(errors.append, Qt.ConnectionType.DirectConnection)
            worker.start()
            time.sleep(0.08)
            worker.stop()

        self.assertIn("listening", statuses)
        self.assertNotIn("recovering", statuses)
        self.assertEqual(errors, [])
        self.assertEqual(harness.max_concurrent_streams, 1)
        self.assertEqual(harness.active_streams, 0)

    def test_oserror_recovers_on_second_retry_and_resumes_wake_word(self) -> None:
        harness = _FakePyAudioHarness(
            open_outcomes=["ok", OSError("device lost"), "ok"],
            read_outcomes=[
                OSError("stream invalidated after resume"),
                *(["silent"] * 10),
                *(["voice"] * 12),
            ],
        )
        statuses: list[str] = []
        detected = threading.Event()
        errors: list[str] = []

        with patch.dict(sys.modules, {"pyaudio": harness.make_module()}), patch.object(
            speech_model, "is_available", return_value=True
        ), patch.object(
            speech_model, "new_recognizer", return_value=_FakeRecognizer(trigger_after=1)
        ), patch.object(
            vad, "is_human_voice_frame", side_effect=lambda arr, th, strict=False: (bool(np.any(arr)), -20.0 if np.any(arr) else -80.0)
        ):
            worker = wake_word.WakeWordWorker(retry_backoffs=(0.01, 0.02, 0.03))
            worker.status_changed.connect(statuses.append, Qt.ConnectionType.DirectConnection)
            worker.mic_error.connect(errors.append, Qt.ConnectionType.DirectConnection)
            worker.detected.connect(detected.set, Qt.ConnectionType.DirectConnection)
            worker.start()
            self.assertTrue(detected.wait(timeout=2.0), f"statuses={statuses} errors={errors}")
            worker.stop()

        self.assertEqual(errors, [])
        self.assertGreaterEqual(statuses.count("recovering"), 2)
        self.assertEqual(harness.open_calls, 3)
        self.assertEqual(harness.max_concurrent_streams, 1)
        self.assertEqual(harness.active_streams, 0)

    def test_all_retries_exhausted_stops_and_emits_error(self) -> None:
        harness = _FakePyAudioHarness(
            open_outcomes=[OSError("fail1"), OSError("fail2"), OSError("fail3"), OSError("fail4")],
            read_outcomes=[],
        )
        statuses: list[str] = []
        err_event = threading.Event()
        errors: list[str] = []

        with patch.dict(sys.modules, {"pyaudio": harness.make_module()}), patch.object(
            speech_model, "is_available", return_value=True
        ), patch.object(
            speech_model, "new_recognizer", return_value=_FakeRecognizer()
        ):
            worker = wake_word.WakeWordWorker(retry_backoffs=(0.01, 0.01, 0.01))
            worker.status_changed.connect(statuses.append, Qt.ConnectionType.DirectConnection)
            worker.mic_error.connect(lambda m: (errors.append(m), err_event.set()), Qt.ConnectionType.DirectConnection)
            worker.start()
            self.assertTrue(err_event.wait(timeout=2.0))
            time.sleep(0.05)
            calls_after_exhaust = harness.open_calls
            self.assertTrue(worker.is_paused())
            worker.stop()

        self.assertEqual(calls_after_exhaust, 4)
        self.assertEqual(statuses.count("recovering"), 3)
        self.assertEqual(len(errors), 1)
        self.assertEqual(harness.active_streams, 0)

    def test_user_disables_mic_during_retry_stays_paused(self) -> None:
        harness = _FakePyAudioHarness(
            open_outcomes=[OSError("temp lost"), "ok"],
            read_outcomes=[],
        )
        recovering = threading.Event()
        with patch.dict(sys.modules, {"pyaudio": harness.make_module()}), patch.object(
            speech_model, "is_available", return_value=True
        ), patch.object(
            speech_model, "new_recognizer", return_value=_FakeRecognizer()
        ):
            worker = wake_word.WakeWordWorker(retry_backoffs=(2.0, 5.0, 10.0))
            worker.status_changed.connect(
                lambda s: recovering.set() if s == "recovering" else None,
                Qt.ConnectionType.DirectConnection,
            )
            worker.start()
            self.assertTrue(recovering.wait(timeout=1.5))

            t0 = time.perf_counter()
            worker.pause(wait_closed=True)
            elapsed = time.perf_counter() - t0
            time.sleep(0.08)
            self.assertTrue(worker.is_paused())
            self.assertEqual(harness.open_calls, 1)
            worker.stop()

        self.assertLess(elapsed, 0.5)

    def test_user_closes_app_during_retry_stops_immediately(self) -> None:
        harness = _FakePyAudioHarness(
            open_outcomes=[OSError("temp lost")],
            read_outcomes=[],
        )
        recovering = threading.Event()
        with patch.dict(sys.modules, {"pyaudio": harness.make_module()}), patch.object(
            speech_model, "is_available", return_value=True
        ), patch.object(
            speech_model, "new_recognizer", return_value=_FakeRecognizer()
        ):
            worker = wake_word.WakeWordWorker(retry_backoffs=(5.0, 10.0))
            worker.status_changed.connect(
                lambda s: recovering.set() if s == "recovering" else None,
                Qt.ConnectionType.DirectConnection,
            )
            worker.start()
            self.assertTrue(recovering.wait(timeout=1.5))

            t0 = time.perf_counter()
            worker.stop()
            elapsed = time.perf_counter() - t0

        self.assertLess(elapsed, 1.0)
        self.assertFalse(worker.isRunning())
        self.assertEqual(harness.active_streams, 0)


class EmotionKeywordTests(unittest.TestCase):
    """P1-Fix-3 (EMO-01): Kiểm thử 34 câu (12 VI có dấu, 10 VI không dấu, 12 EN)."""

    DATASET: list[tuple[str, str, set[str | None], str]] = [
        ("vi_diac", "vui", {"vui", "hao_hung"}, "Hôm nay mình vui quá trời luôn!"),
        ("vi_diac", "hao_hung", {"hao_hung"}, "Mình vừa thi đậu đại học rồi, tuyệt vời quá!"),
        ("vi_diac", "buon", {"buon"}, "Hôm nay mình buồn và cô đơn quá."),
        ("vi_diac", "gian", {"gian"}, "Mình bực mình và tức giận quá đi mất!"),
        ("vi_diac", "gian2", {"gian"}, "Hôm nay gặp chuyện khó chịu quá, cáu thật sự."),
        ("vi_diac", "lo_lang", {"lo_lang"}, "Mình đang rất lo lắng và căng thẳng cho kỳ thi."),
        ("vi_diac", "ngac_nhien", {"ngac_nhien"}, "Trời ơi, thật sao? Bất ngờ quá!"),
        ("vi_diac", "buon_ngu", {"buon_ngu"}, "Khuya rồi mình buồn ngủ quá."),
        ("vi_diac", "trung_tinh", {None}, "Hôm nay là thứ năm, trời có mây."),
        ("vi_diac", "trung_tinh2", {None}, "Cửa hàng mở cửa lúc 8 giờ sáng."),
        ("vi_diac", "hoc_thuat", {None}, "Trong văn học, từ buồn là một tính từ chỉ trạng thái."),
        ("vi_diac", "trich_dan", {None}, "Anh ấy chỉ đọc to câu 'tôi rất buồn và tức giận' trong kịch bản."),

        ("vi_nodiac", "vui", {"vui", "hao_hung"}, "Hom nay minh vui va hanh phuc qua!"),
        ("vi_nodiac", "hao_hung", {"hao_hung"}, "Minh vua dat giai nhat, qua dinh luon!"),
        ("vi_nodiac", "buon", {"buon"}, "Hom nay minh buon va co don qua."),
        ("vi_nodiac", "gian", {"gian"}, "Minh buc minh va tuc gian qua di mat!"),
        ("vi_nodiac", "gian2", {"gian"}, "Cau qua, sao lai lam hong het viec vay!"),
        ("vi_nodiac", "lo_lang", {"lo_lang"}, "Minh dang rat lo lang va cang thang cho ky thi."),
        ("vi_nodiac", "ngac_nhien", {"ngac_nhien"}, "Troi oi, bat ngo qua khong the tin duoc!"),
        ("vi_nodiac", "trung_tinh", {None}, "Hom nay la thu nam."),
        ("vi_nodiac", "hoc_thuat", {None}, "Trong tam ly hoc, khai niem ve stress duoc nghien cuu rong rai."),
        ("vi_nodiac", "trich_dan", {None}, "Co ay nhac lai cau \"toi dang rat gian du\" trong bai doc."),

        ("en", "vui", {"vui", "hao_hung"}, "I am so happy and glad today!"),
        ("en", "hao_hung", {"hao_hung"}, "I am so excited, I passed the exam!"),
        ("en", "buon", {"buon"}, "I feel very sad and lonely today."),
        ("en", "gian", {"gian"}, "I am really angry and frustrated right now!"),
        ("en", "gian2", {"gian"}, "I am furious about what happened."),
        ("en", "lo_lang", {"lo_lang"}, "I am worried and anxious about the interview."),
        ("en", "ngac_nhien", {"ngac_nhien"}, "Wow, that is so surprising!"),
        ("en", "to_mo", {"to_mo"}, "I am really curious about how this works."),
        ("en", "buon_ngu", {"buon_ngu"}, "I am so tired and sleepy tonight."),
        ("en", "trung_tinh", {None}, "Today is Thursday and the meeting is at 3 PM."),
        ("en", "hoc_thuat", {None}, "In psychology, the definition of angry refers to an emotional state."),
        ("en", "trich_dan", {None}, 'He read the quote "I am sad and worried" from the book.'),
    ]

    def test_emotion_dataset_accuracy_and_valid_outputs(self) -> None:
        by_lang: dict[str, list[int]] = {}
        false_positives = 0
        false_negatives = 0
        wrong_label = 0

        for lang, cat, expected, text in self.DATASET:
            got = llm.detect_emotion_keywords(text)
            if got is not None:
                self.assertIn(got, personality.SUPPORTED_EMOTIONS)
            by_lang.setdefault(lang, [0, 0])
            by_lang[lang][1] += 1
            if got in expected:
                by_lang[lang][0] += 1
            else:
                if None in expected and got is not None:
                    false_positives += 1
                elif None not in expected and got is None:
                    false_negatives += 1
                else:
                    wrong_label += 1
                self.fail(f"[{lang}|{cat}] expected={expected}, got={got!r} for {text!r}")

        self.assertEqual(false_positives, 0)
        self.assertEqual(false_negatives, 0)
        self.assertEqual(wrong_label, 0)
        for lang, (ok, total) in by_lang.items():
            self.assertEqual(ok, total, f"Lang {lang}: {ok}/{total}")


class LogRotationTests(unittest.TestCase):
    """P1-Fix-4 (PERF-01): RotatingFileHandler xoay vòng đúng giới hạn và không nhân đôi handler."""

    def setUp(self) -> None:
        self._tmpdir = Path(tempfile.mkdtemp(prefix="berry_p1_log_"))
        self._log_file = self._tmpdir / "test_berry.log"
        self._created_handlers: list[logging.Handler] = []

    def tearDown(self) -> None:
        root = logging.getLogger()
        for h in self._created_handlers:
            try:
                root.removeHandler(h)
                h.close()
            except Exception:
                pass
        for p in self._tmpdir.glob("*"):
            try:
                p.unlink()
            except OSError:
                pass
        try:
            self._tmpdir.rmdir()
        except OSError:
            pass

    def test_default_constants(self) -> None:
        self.assertEqual(berry_app.LOG_MAX_BYTES, 2 * 1024 * 1024)
        self.assertEqual(berry_app.LOG_BACKUP_COUNT, 3)

    def test_rotation_backup_limit_and_no_duplicate_handlers(self) -> None:
        h1 = berry_app.configure_logging(self._log_file, max_bytes=1024, backup_count=3)
        self._created_handlers.append(h1)
        h2 = berry_app.configure_logging(self._log_file, max_bytes=1024, backup_count=3)

        self.assertIs(h1, h2)
        self.assertIsInstance(h1, RotatingFileHandler)

        root = logging.getLogger()
        matching = [
            h
            for h in root.handlers
            if isinstance(h, RotatingFileHandler)
            and Path(h.baseFilename).resolve() == self._log_file.resolve()
        ]
        self.assertEqual(len(matching), 1)

        test_log = logging.getLogger("berry.p1.rotation_test")
        for i in range(80):
            test_log.info("Dòng log kiểm thử xoay vòng số %03d: %s", i, "x" * 90)
        h1.flush()

        self.assertTrue(self._log_file.is_file())
        backups = sorted(self._tmpdir.glob("test_berry.log.*"))
        self.assertGreaterEqual(len(backups), 1)
        self.assertLessEqual(len(backups), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
