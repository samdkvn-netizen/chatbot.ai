"""Kiểm thử toàn diện cho Berry AI – Companion Experience Upgrade.

Bao phủ đủ 15 kịch bản bắt buộc:
1. Eye tracking giới hạn góc nhìn.
2. Eye tracking không tạo timer trùng.
3. Idle chuyển trạng thái đúng thời gian.
4. Tương tác mới đánh thức nhân vật.
5. Return greeting không lặp.
6. Lip sync phản ứng với âm thanh.
7. Lip sync dừng khi TTS kết thúc.
8. Lip sync dừng khi TTS bị ngắt.
9. State machine không bị xung đột.
10. LISTENING không bị IDLE ghi đè.
11. THINKING không bị SLEEPING ghi đè.
12. Proactive tôn trọng quiet hours.
13. Proactive tôn trọng cooldown & max_per_hour.
14. Tắt proactive không còn tin nhắn tự động.
15. Đóng ứng dụng giải phóng worker và timer.
16. Settings dialog tương thích cấu hình cũ.

Dùng mock cho âm thanh (không phát loa/micro thật).
"""

from __future__ import annotations

import math
import os
import random
import struct
import sys
import tempfile
import threading
import time
import unittest
import wave
from datetime import datetime
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from core import behavior, config, lip_sync, proactive, state, tts  # noqa: E402
from core.voice_engine import VoiceEngine  # noqa: E402
from face.gaze_controller import (  # noqa: E402
    GAZE_MAX_X,
    GAZE_MAX_Y,
    GazeController,
)
from face.screen_face import FaceCanvas, m_talk  # noqa: E402
from face.settings_dialog import SettingsDialog  # noqa: E402


def _make_test_wav(path: Path, sample_rate: int = 16000) -> None:
    """Tạo file WAV 16-bit PCM gồm 0.2s im lặng + 0.4s sóng sin + 0.2s im lặng."""
    samples: list[int] = []
    samples.extend([0] * int(sample_rate * 0.2))
    for i in range(int(sample_rate * 0.4)):
        val = int(18000 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
        samples.append(val)
    samples.extend([0] * int(sample_rate * 0.2))

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))


class _Clock:
    def __init__(self, value: float = 0.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value


class CompanionUpgradeUnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([sys.argv[0]])
        cls.app.setQuitOnLastWindowClosed(False)

    def test_01_eye_tracking_clamps_gaze_bounds(self) -> None:
        gc = GazeController(rng=random.Random(1))
        tx, ty = gc.track_cursor(999.0, -999.0)
        self.assertLessEqual(abs(tx), GAZE_MAX_X)
        self.assertLessEqual(abs(ty), GAZE_MAX_Y)
        for _ in range(40):
            gc.update(1.0 / 30.0)
        gx, gy = gc.gaze
        self.assertLessEqual(abs(gx), GAZE_MAX_X)
        self.assertLessEqual(abs(gy), GAZE_MAX_Y)
        self.assertGreater(gx, 0.0)
        self.assertLess(gy, 0.0)

        gc.set_interaction_mode("THINKING")
        before = gc._goal
        gc.track_cursor(1.0, 1.0)
        self.assertEqual(gc._goal, before)

        gc.set_interaction_mode("SLEEPING")
        sleep_goal = gc._goal
        gc.track_cursor(1.0, -1.0)
        self.assertEqual(gc._goal, sleep_goal)

        gc.set_interaction_mode("SPEAKING")
        sx, sy = gc.track_cursor(1.0, 1.0)
        self.assertLessEqual(abs(sx), GAZE_MAX_X * 0.5)
        self.assertLessEqual(abs(sy), GAZE_MAX_Y * 0.5)

    def test_02_eye_tracking_no_duplicate_timers(self) -> None:
        canvas = FaceCanvas()
        try:
            timers_before = canvas.findChildren(QTimer)
            self.assertEqual(len(timers_before), 1)
            canvas.set_eye_tracking_enabled(False)
            canvas.set_eye_tracking_enabled(True)
            canvas.set_interaction_mode("IDLE")
            canvas.track_global_point(500, 300)
            timers_after = canvas.findChildren(QTimer)
            self.assertEqual(len(timers_after), 1)
        finally:
            canvas.stop()
            canvas.close()

    def test_03_idle_transitions_at_configured_thresholds(self) -> None:
        cb = behavior.CompanionBehavior()
        cb.configure(
            idle_behavior_enabled=True,
            idle_timeout=30.0,
            curious_timeout=60.0,
            sleepy_timeout=90.0,
            sleep_timeout=180.0,
        )
        t0 = 1000.0
        cb._last_interaction = t0

        self.assertEqual(cb.evaluate_idle_stage(now=t0 + 10.0), behavior.IdleStage.ACTIVE)
        self.assertEqual(cb.evaluate_idle_stage(now=t0 + 35.0), behavior.IdleStage.IDLE)
        self.assertEqual(cb.evaluate_idle_stage(now=t0 + 65.0), behavior.IdleStage.CURIOUS)
        self.assertEqual(cb.evaluate_idle_stage(now=t0 + 100.0), behavior.IdleStage.SLEEPY)
        self.assertEqual(cb.evaluate_idle_stage(now=t0 + 200.0), behavior.IdleStage.SLEEPING)

        cb.configure(idle_behavior_enabled=False)
        self.assertEqual(cb.evaluate_idle_stage(now=t0 + 500.0), behavior.IdleStage.ACTIVE)

    def test_04_new_interaction_wakes_up_character(self) -> None:
        cb = behavior.CompanionBehavior()
        cb.configure(
            idle_behavior_enabled=True,
            idle_timeout=30.0,
            curious_timeout=60.0,
            sleepy_timeout=90.0,
            sleep_timeout=180.0,
        )
        woke_events: list[bool] = []
        cb.woke_up.connect(lambda: woke_events.append(True))

        t0 = 1000.0
        cb._last_interaction = t0
        self.assertEqual(cb.evaluate_idle_stage(now=t0 + 200.0), behavior.IdleStage.SLEEPING)

        cb._last_interaction = t0 + 201.0
        self.assertEqual(cb.evaluate_idle_stage(now=t0 + 201.2), behavior.IdleStage.WAKING_UP)
        self.assertEqual(len(woke_events), 1)
        self.assertEqual(cb.evaluate_idle_stage(now=t0 + 205.0), behavior.IdleStage.ACTIVE)

    def test_05_return_greeting_does_not_repeat_within_cooldown(self) -> None:
        clock = _Clock(1000.0)
        engine = proactive.ProactiveEngine(
            settings=proactive.ProactiveSettings(
                playful_after=120.0,
                sleepy_after=300.0,
                wake_greeting_cooldown=180.0,
                enabled=True,
                return_greeting_enabled=True,
            ),
            rng=random.Random(2),
            clock=clock,
            persist=False,
        )
        first = engine.return_greeting(idle_seconds=200.0, now=1000.0)
        self.assertIsNotNone(first)
        second = engine.return_greeting(idle_seconds=200.0, now=1050.0)
        self.assertIsNone(second)
        third = engine.return_greeting(idle_seconds=200.0, now=1200.0)
        self.assertIsNotNone(third)
        engine.configure(return_greeting_enabled=False)
        self.assertIsNone(engine.return_greeting(idle_seconds=400.0, now=2000.0))

    def test_06_lip_sync_reacts_to_audio_amplitude(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wav_path = Path(td) / "sample.wav"
            _make_test_wav(wav_path)
            player = lip_sync.LipSyncEnvelopePlayer.from_wav(wav_path, frame_ms=33)
            self.assertTrue(player.has_data)
            self.assertGreater(player.duration, 0.7)

            silent_lvl = player.level_at(0.05)
            self.assertEqual(silent_lvl, 0.0)

            speech_lvl = 0.0
            for t in (0.25, 0.30, 0.35, 0.40):
                speech_lvl = max(speech_lvl, player.level_at(t))
            self.assertGreater(speech_lvl, 0.3)

            self.assertEqual(player.stop(), 0.0)

            closed_shapes = m_talk(0.0, mood="binh_thuong", mouth_open=0.0)
            open_shapes = m_talk(0.0, mood="binh_thuong", mouth_open=0.9)
            self.assertNotEqual(closed_shapes, open_shapes)

    def test_07_lip_sync_stops_when_tts_finishes(self) -> None:
        ve = VoiceEngine(lip_sync_enabled=True)
        levels: list[float] = []
        done = threading.Event()
        ve.mouth_level_changed.connect(levels.append)
        ve.finished.connect(lambda _ok: done.set())

        def fake_speak(_text, generation=None, emotion=None):
            tts._emit_lip_sync(0.75)
            time.sleep(0.03)
            tts._emit_lip_sync(0.45)
            time.sleep(0.02)
            tts._emit_lip_sync(0.0)
            return True

        with mock.patch.object(tts, "speak", side_effect=fake_speak):
            ve.speak("Xin chào")
            deadline = time.monotonic() + 2.0
            while not done.is_set() and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.01)
            self.assertTrue(done.is_set())
            self.app.processEvents()

        self.assertTrue(any(v > 0.5 for v in levels))
        self.assertEqual(levels[-1], 0.0)
        ve.stop()

    def test_08_lip_sync_stops_on_tts_interrupt(self) -> None:
        ve = VoiceEngine(lip_sync_enabled=True)
        levels: list[float] = []
        ve.mouth_level_changed.connect(levels.append)
        started = threading.Event()

        def slow_speak(_text, generation=None, emotion=None):
            started.set()
            for _ in range(30):
                if ve._cancel.is_set():
                    break
                tts._emit_lip_sync(0.8)
                time.sleep(0.02)
            return False

        with mock.patch.object(tts, "speak", side_effect=slow_speak), mock.patch.object(
            tts, "stop_speaking", wraps=tts.stop_speaking
        ):
            ve.speak("Câu dài đang đọc dở")
            self.assertTrue(started.wait(timeout=1.5))
            time.sleep(0.05)
            ve.stop()
            self.app.processEvents()

        self.assertEqual(levels[-1], 0.0)

    def test_09_state_machine_transitions_without_conflict(self) -> None:
        sm = state.StateManager()
        self.assertEqual(sm.state, state.InteractionState.IDLE)
        self.assertTrue(sm.request_state(state.InteractionState.LISTENING))
        self.assertTrue(sm.request_state(state.InteractionState.THINKING))
        self.assertTrue(sm.request_state(state.InteractionState.SPEAKING))
        self.assertTrue(sm.interrupt())
        self.assertEqual(sm.state, state.InteractionState.INTERRUPTED)
        self.assertTrue(sm.request_state(state.InteractionState.IDLE))
        self.assertTrue(sm.request_state(state.InteractionState.SLEEPING))
        self.assertTrue(sm.wake_up())
        self.assertEqual(sm.state, state.InteractionState.WAKING_UP)
        self.assertTrue(sm.request_state(state.InteractionState.IDLE))

        self.assertTrue(sm.force_state(state.InteractionState.ERROR))
        self.assertTrue(sm.recover_from_error())
        self.assertEqual(sm.state, state.InteractionState.IDLE)

    def test_10_listening_not_overridden_by_idle_or_sleeping(self) -> None:
        sm = state.StateManager()
        self.assertTrue(sm.request_state(state.InteractionState.LISTENING))
        self.assertFalse(
            sm.request_state(state.InteractionState.IDLE, respect_priority=True)
        )
        self.assertEqual(sm.state, state.InteractionState.LISTENING)
        self.assertFalse(sm.request_state(state.InteractionState.SLEEPING))
        self.assertFalse(sm.request_state(state.InteractionState.WAITING))
        self.assertEqual(sm.state, state.InteractionState.LISTENING)

    def test_11_thinking_not_overridden_by_sleeping(self) -> None:
        sm = state.StateManager()
        self.assertTrue(sm.request_state(state.InteractionState.THINKING))
        self.assertFalse(sm.request_state(state.InteractionState.SLEEPING))
        self.assertFalse(
            sm.request_state(state.InteractionState.SLEEPING, respect_priority=True)
        )
        self.assertEqual(sm.state, state.InteractionState.THINKING)

        cb = behavior.CompanionBehavior()
        cb._last_interaction = 0.0
        self.assertEqual(
            cb.evaluate_idle_stage(thinking=True, now=9999.0),
            behavior.IdleStage.ACTIVE,
        )

    def test_12_proactive_respects_quiet_hours(self) -> None:
        clock = _Clock(1000.0)
        engine = proactive.ProactiveEngine(
            settings=proactive.ProactiveSettings(
                curious_after=30.0,
                playful_after=60.0,
                min_gap=30.0,
                max_gap=40.0,
                quiet_hours_enabled=True,
                quiet_hours_start=23,
                quiet_hours_end=7,
            ),
            rng=random.Random(3),
            clock=clock,
            persist=False,
        )
        engine._next_due = 0.0
        night_dt = datetime(2026, 12, 10, 23, 30)
        early_dt = datetime(2026, 12, 11, 2, 15)
        day_dt = datetime(2026, 12, 10, 14, 0)

        self.assertTrue(engine.is_quiet_hours(night_dt))
        self.assertTrue(engine.is_quiet_hours(early_dt))
        self.assertFalse(engine.is_quiet_hours(day_dt))

        self.assertFalse(engine.should_emit(1000.0, idle_seconds=120.0, dt=night_dt))
        self.assertIsNone(engine.return_greeting(200.0, now=1000.0, dt=early_dt))
        self.assertTrue(engine.should_emit(1000.0, idle_seconds=120.0, dt=day_dt))

    def test_13_proactive_respects_cooldown_and_hourly_cap(self) -> None:
        clock = _Clock(1000.0)
        engine = proactive.ProactiveEngine(
            settings=proactive.ProactiveSettings(
                curious_after=30.0,
                playful_after=60.0,
                min_gap=90.0,
                max_gap=100.0,
                max_per_hour=2,
            ),
            rng=random.Random(4),
            clock=clock,
            persist=False,
        )
        engine._next_due = 0.0
        self.assertTrue(engine.should_emit(1000.0, idle_seconds=120.0))
        line1 = engine.pick_line(proactive.ProactiveState.PLAYFUL)
        engine.mark_emitted(line1, now=1000.0)

        engine._next_due = 0.0
        self.assertFalse(engine.should_emit(1050.0, idle_seconds=120.0))

        self.assertTrue(engine.should_emit(1100.0, idle_seconds=120.0))
        line2 = engine.pick_line(proactive.ProactiveState.PLAYFUL)
        engine.mark_emitted(line2, now=1100.0)

        engine._next_due = 0.0
        self.assertFalse(engine.should_emit(1300.0, idle_seconds=120.0))
        self.assertTrue(engine.should_emit(4700.0, idle_seconds=120.0))

    def test_14_disable_proactive_stops_all_automatic_messages(self) -> None:
        clock = _Clock(1000.0)
        engine = proactive.ProactiveEngine(
            settings=proactive.ProactiveSettings(
                curious_after=30.0,
                playful_after=60.0,
                min_gap=30.0,
                max_gap=40.0,
                enabled=False,
            ),
            rng=random.Random(5),
            clock=clock,
            persist=False,
        )
        engine._next_due = 0.0
        self.assertFalse(engine.should_emit(1000.0, idle_seconds=300.0))
        self.assertIsNone(engine.return_greeting(400.0, now=1000.0))
        self.assertIsNone(engine.task_completed_reply("Học Python"))
        self.assertIsNone(
            engine.upcoming_event_reply({"title": "Họp nhóm", "time": "15:00"})
        )

        engine.set_enabled(True)
        ev_reply = engine.upcoming_event_reply({"title": "Họp nhóm", "time": "15:00"})
        self.assertIsNotNone(ev_reply)
        self.assertIn("Họp nhóm", ev_reply.reply)
        self.assertIn("15:00", ev_reply.reply)

    def test_16_settings_dialog_backward_compatible(self) -> None:
        legacy = {
            "voice_enabled": False,
            "quiet_mode": True,
            "proactive_greeting": False,
            "resting_timeout": 240,
            "display_mode": "window",
        }
        dlg = SettingsDialog(legacy)
        try:
            vals = dlg.values()
            self.assertFalse(vals["voice_enabled"])
            self.assertTrue(vals["quiet_mode"])
            self.assertFalse(vals["return_greeting_enabled"])
            self.assertFalse(vals["proactive_greeting"])
            self.assertEqual(vals["sleep_timeout"], 240)
            self.assertEqual(vals["resting_timeout"], 240)
            self.assertEqual(vals["display_mode"], "window")
            self.assertTrue(vals["eye_tracking_enabled"])
            self.assertTrue(vals["idle_behavior_enabled"])
            self.assertTrue(vals["lip_sync_enabled"])
            self.assertTrue(vals["proactive_enabled"])
            self.assertEqual(vals["proactive_cooldown"], int(config.PROACTIVE_COOLDOWN_SECONDS))
            self.assertEqual(vals["quiet_hours_start"], 23)
            self.assertEqual(vals["quiet_hours_end"], 7)
        finally:
            dlg.close()


class CompanionWindowLifecycleTests(unittest.TestCase):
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
        config.DB_PATH = base / "berry_companion_test.db"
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

    def test_15_close_app_releases_workers_and_timers(self) -> None:
        win = self.berry_app.BerryWindow({}, [])
        win._no_persist = True
        win._voice_enabled = False
        self.app.processEvents()

        self.assertTrue(win._proactive_timer.isActive())
        self.assertTrue(win._face._timer.isActive())

        win.close()
        self.app.processEvents()

        self.assertFalse(win._proactive_timer.isActive())
        self.assertFalse(win._history_cleanup_timer.isActive())
        self.assertFalse(win._wake_resume_timer.isActive())
        self.assertFalse(win._face._timer.isActive())
        self.assertFalse(win._voice_engine.is_playing())

        win.close()
        self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
