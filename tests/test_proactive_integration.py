"""Smoke test tích hợp cho vòng đời proactive trong BerryWindow.

Chạy offscreen, DB/config tạm, không phát TTS, không gọi LLM.
Mục tiêu: xác nhận timer, chuyển trạng thái, chống spam, pause và đóng app.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["BERRY_PROACTIVE_USE_LLM"] = "0"
from core import config as _cfg  # noqa: E402, F401

from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from core import config, proactive  # noqa: E402


class ProactiveIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([sys.argv[0]])
        cls.app.setQuitOnLastWindowClosed(False)
        cls._tmp = tempfile.TemporaryDirectory()
        cls._orig = {
            "DB_PATH": config.DB_PATH,
            "HISTORY_PATH": config.HISTORY_PATH,
            "CONFIG_PATH": config.CONFIG_PATH,
            "GREET_MARKER": config.GREET_MARKER,
        }
        base = Path(cls._tmp.name)
        config.DB_PATH = base / "berry_test.db"
        config.HISTORY_PATH = base / "history.json"
        config.CONFIG_PATH = base / "config.json"
        config.GREET_MARKER = base / "greet"

        import berry_app

        cls.berry_app = berry_app
        cls._orig_prewarm = berry_app.prewarm_async
        berry_app.prewarm_async = lambda *a, **k: None
        cls._orig_save_json = berry_app.save_json
        berry_app.save_json = lambda *a, **k: None

    @classmethod
    def tearDownClass(cls) -> None:
        cls.berry_app.prewarm_async = cls._orig_prewarm
        cls.berry_app.save_json = cls._orig_save_json
        for name, value in cls._orig.items():
            setattr(config, name, value)
        cls._tmp.cleanup()

    def setUp(self) -> None:
        config.PROACTIVE_USE_LLM = False
        self.window = self.berry_app.BerryWindow({}, [])
        self.window._no_persist = True
        self.window._voice_enabled = False
        self.window._quiet_mode = False
        self.spoken: list[str] = []

        def fake_speak(text: str, _expr: str) -> None:
            self.spoken.append(text)

        self.window._speak = fake_speak

    def tearDown(self) -> None:
        try:
            self.window.close()
        except Exception:
            pass
        self.app.processEvents()

    def _force_due(self) -> None:
        self.window._proactive._next_due = time.monotonic() - 1.0

    def _set_idle(self, seconds: float) -> None:
        self.window._companion._last_interaction = time.monotonic() - seconds

    def _allow_next_line(self) -> None:
        self.window._set_processing_state("IDLE")
        self.window._proactive_speech_active = False

    def test_one_timer_and_single_instance(self) -> None:
        timer = self.window._proactive_timer
        self.assertTrue(timer.isActive())
        self.assertEqual(timer.interval(), 1000)
        matches = [t for t in self.window.findChildren(QTimer) if t is timer]
        self.assertEqual(len(matches), 1)

    def test_curious_then_no_spam(self) -> None:
        self._set_idle(46.0)
        self._force_due()
        self.window._check_proactive()
        self.assertEqual(
            self.window._proactive_state, proactive.ProactiveState.CURIOUS
        )
        self.assertEqual(len(self.spoken), 1)
        entry = self.window._history[-1]
        self.assertEqual(entry["role"], "assistant")
        self.assertEqual(entry["content"], self.spoken[0])
        self.assertRegex(entry["timestamp"], r"^\d{4}-\d{2}-\d{2}T")
        self._allow_next_line()
        self.window._check_proactive()
        self.assertEqual(len(self.spoken), 1)

    def test_state_progression_and_wake(self) -> None:
        self._set_idle(121.0)
        self._force_due()
        self.window._check_proactive()
        self.assertEqual(
            self.window._proactive_state, proactive.ProactiveState.PLAYFUL
        )
        self.window._set_processing_state("IDLE")
        self.window._proactive_speech_active = False

        self._set_idle(481.0)
        self.window._check_proactive()
        self.assertEqual(
            self.window._proactive_state, proactive.ProactiveState.SLEEPY
        )

        self.window._note_user_activity()
        self.window._check_proactive()
        self.assertEqual(
            self.window._proactive_state, proactive.ProactiveState.ACTIVE
        )
        self.assertNotEqual(self.window._face.expression(), "buon_ngu")

    def test_pause_stops_speech_and_resume_restores(self) -> None:
        self.window._proactive.pause()
        self._set_idle(130.0)
        self._force_due()
        self.window._check_proactive()
        self.assertEqual(self.spoken, [])
        self.window._proactive.resume()
        self._force_due()
        self.window._check_proactive()
        self.assertEqual(len(self.spoken), 1)

    def test_quiet_mode_blocks_speech(self) -> None:
        self.window._quiet_mode = True
        self._set_idle(130.0)
        self._force_due()
        self.window._check_proactive()
        self.assertEqual(self.spoken, [])

    def test_close_stops_timer_without_error(self) -> None:
        self.window.close()
        self.app.processEvents()
        self.assertFalse(self.window._proactive_timer.isActive())
        self.window.close()


class ProactiveDialogueLLMTests(unittest.TestCase):
    """Kiểm tra đường LLM-first của _check_proactive (không gọi Ollama thật)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([sys.argv[0]])
        cls.app.setQuitOnLastWindowClosed(False)
        cls._tmp = tempfile.TemporaryDirectory()
        cls._orig = {
            "DB_PATH": config.DB_PATH,
            "HISTORY_PATH": config.HISTORY_PATH,
            "CONFIG_PATH": config.CONFIG_PATH,
            "GREET_MARKER": config.GREET_MARKER,
            "PROACTIVE_USE_LLM": config.PROACTIVE_USE_LLM,
            "PROACTIVE_LLM_PROBABILITY": config.PROACTIVE_LLM_PROBABILITY,
        }
        base = Path(cls._tmp.name)
        config.DB_PATH = base / "berry_test.db"
        config.HISTORY_PATH = base / "history.json"
        config.CONFIG_PATH = base / "config.json"
        config.GREET_MARKER = base / "greet"
        config.PROACTIVE_USE_LLM = True
        config.PROACTIVE_LLM_PROBABILITY = 1.0

        import berry_app

        cls.berry_app = berry_app
        cls._orig_prewarm = berry_app.prewarm_async
        berry_app.prewarm_async = lambda *a, **k: None
        cls._orig_save_json = berry_app.save_json
        berry_app.save_json = lambda *a, **k: None
        cls._orig_generate = berry_app.dialogue.generate_reply

    @classmethod
    def tearDownClass(cls) -> None:
        import berry_app

        berry_app.dialogue.generate_reply = cls._orig_generate
        cls.berry_app.prewarm_async = cls._orig_prewarm
        cls.berry_app.save_json = cls._orig_save_json
        for name, value in cls._orig.items():
            setattr(config, name, value)
        cls._tmp.cleanup()

    def setUp(self) -> None:
        config.PROACTIVE_USE_LLM = True
        config.PROACTIVE_LLM_PROBABILITY = 1.0
        self.window = self.berry_app.BerryWindow({}, [])
        self.window._no_persist = True
        self.window._voice_enabled = False
        self.window._quiet_mode = False
        self.spoken: list[str] = []

        def fake_speak(text: str, _expr: str) -> None:
            self.spoken.append(text)

        self.window._speak = fake_speak

    def tearDown(self) -> None:
        try:
            self.window.close()
        except Exception:
            pass
        self.app.processEvents()

    def _set_idle(self, seconds: float) -> None:
        self.window._companion._last_interaction = time.monotonic() - seconds

    def _force_due(self) -> None:
        self.window._proactive._next_due = time.monotonic() - 1.0

    def test_llm_reply_is_spoken(self) -> None:
        import berry_app
        from core.personality import CompanionReply

        def fake_gen(snapshot, **kw):
            return CompanionReply(
                reply="Học Python có vui không bạn nhỉ?",
                emotion="to_mo",
                action="nghieng_dau",
                intensity=0.6,
                topic="llm:curious",
            )

        berry_app.dialogue.generate_reply = fake_gen
        self._set_idle(60.0)
        self._force_due()
        self.window._check_proactive()
        for _ in range(50):
            self.app.processEvents()
            if self.spoken:
                break
            time.sleep(0.02)
        self.assertEqual(len(self.spoken), 1)
        self.assertEqual(self.spoken[0], "Học Python có vui không bạn nhỉ?")
        entry = self.window._history[-1]
        self.assertEqual(entry["role"], "assistant")
        self.assertEqual(entry["content"], "Học Python có vui không bạn nhỉ?")
        self.assertRegex(entry["timestamp"], r"^\d{4}-\d{2}-\d{2}T")

    def test_llm_none_falls_back_to_local_bank(self) -> None:
        import berry_app

        berry_app.dialogue.generate_reply = lambda snapshot, **kw: None
        self._set_idle(60.0)
        self._force_due()
        self.window._check_proactive()
        for _ in range(50):
            self.app.processEvents()
            if not self.window._proactive_dialogue_pending:
                break
            time.sleep(0.02)
        self.assertEqual(len(self.spoken), 1)
        self.window._set_processing_state("IDLE")
        self.window._proactive_speech_active = False
        self.window._check_proactive()
        self.assertEqual(len(self.spoken), 1)

    def test_user_activity_cancels_pending_dialogue(self) -> None:
        import berry_app

        def never_return(snapshot, **kw):
            import time as t

            t.sleep(2.0)
            return None

        berry_app.dialogue.generate_reply = never_return
        self._set_idle(60.0)
        self._force_due()
        self.window._check_proactive()
        for _ in range(30):
            self.app.processEvents()
            if self.window._proactive_dialogue_pending:
                break
            time.sleep(0.02)
        self.assertTrue(self.window._proactive_dialogue_pending)
        self.window._note_user_activity()
        self.assertFalse(self.window._proactive_dialogue_pending)

    def test_schedule_chat_requires_confirmation_before_saving(self) -> None:
        """P0-04: chat chỉ thêm lịch sau khi người dùng xác nhận."""
        import sqlite3
        from datetime import datetime

        labels = ["Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7", "Chủ nhật"]
        weekday = (datetime.now().weekday() + 1) % 7
        label = labels[weekday]
        title = "P0 Python"

        self.window._on_submit(
            f"Thêm lịch học {title} vào {label} lúc 8 giờ sáng."
        )
        self.assertTrue(self.window._schedule_commands.pending)
        self.assertIn("xác nhận", self.spoken[-1].lower())
        with sqlite3.connect(config.DB_PATH) as conn:
            before = conn.execute(
                "SELECT COUNT(*) FROM events WHERE title = ?", (title,)
            ).fetchone()[0]
        self.assertEqual(before, 0, "chưa xác nhận thì không được ghi lịch")

        self.window._on_submit("xác nhận")
        self.assertFalse(self.window._schedule_commands.pending)
        self.assertIn("đã thêm", self.spoken[-1].lower())
        with sqlite3.connect(config.DB_PATH) as conn:
            rows = conn.execute(
                "SELECT title, weekday, start_time FROM events WHERE title = ?",
                (title,),
            ).fetchall()
        self.assertEqual(rows, [(title, weekday, "08:00")])


if __name__ == "__main__":
    unittest.main(verbosity=2)
