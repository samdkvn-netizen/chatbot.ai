"""Test hồi quy Giai đoạn 3.4 - Giờ yên tĩnh (Quiet Hours, phương án 1A + 2B).

Kiểm tra:
1. Khung qua nửa đêm (22:30 -> 07:00): khớp 22:30, 23:59, 00:00, 06:59; không khớp 07:00, 22:29.
2. Khung trong ngày (12:00 -> 13:30): khớp 12:00, 13:29; không khớp 13:30, 11:59.
3. Khung suy biến (start == end), enabled=False, giờ rác -> trả False an toàn.
4. ProactiveEngine.is_quiet_hours() nhận cả int cũ lẫn "HH:MM" và chặn proactive emit/return greeting.
5. on_reminder() trong giờ yên tĩnh: 0 _speak(), 0 _show_reminder_toast(), vẫn giữ chat card + history + reminder_sent_log.
6. on_reminder() ngoài giờ yên tĩnh: _speak() và _show_reminder_toast() hoạt động bình thường trở lại.
7. _startup_greet() và _run_camera_greeting() im lặng trong giờ yên tĩnh.
8. _on_reply_done() (tự chat) trong giờ yên tĩnh: 0 _speak(), vẫn hiển thị/lưu văn bản; ngoài giờ yên tĩnh gọi _speak().

Toàn bộ test dùng thư mục tạm, không chạm ``data/`` thật.
"""

from __future__ import annotations

import os
import random
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.camera_mixin import CameraMixin  # noqa: E402
from app.chat_mixin import ChatMixin  # noqa: E402
from app.proactive_mixin import ProactiveMixin  # noqa: E402
from core import db, proactive, scheduler  # noqa: E402

BASE_DAY = datetime(2026, 12, 10)


class _DummyFace:
    def __init__(self) -> None:
        self.actions: list[str] = []

    def set_idle_actions(self, on: bool) -> None:
        pass

    def trigger_action(self, name: str) -> None:
        self.actions.append(name)


class _DummyChat:
    def __init__(self) -> None:
        self.notices: list[str] = []
        self.replies: list[str] = []
        self.is_streaming = False
        self.completed = 0

    def append_system_notice(self, text: str) -> None:
        self.notices.append(text)

    def isVisible(self) -> bool:
        return False

    def set_history(self, history) -> None:
        pass

    def set_thinking(self, on: bool) -> None:
        pass

    def complete_stream(self) -> None:
        self.completed += 1

    def set_busy(self, on: bool) -> None:
        pass

    def show_history(self) -> None:
        pass

    def set_status(self, text: str) -> None:
        pass

    def append_message(self, role: str, text: str) -> None:
        self.replies.append(text)


class _DummyApp(ProactiveMixin, CameraMixin, ChatMixin):
    """Harness tối giản kiểm thử Quiet Hours trên cả 3 mixin."""

    def __init__(self, db_path: Path, cfg: dict) -> None:
        self._db_path = db_path
        self._config = dict(cfg)
        self._voice_enabled = True
        self._idle_enabled = True
        self._busy = False
        self._listening = False
        self._speaking = False
        self._face = _DummyFace()
        self._chat_window = _DummyChat()
        self._history: list[dict] = []
        self._saved_history = 0
        self._spoken: list[tuple[str, str]] = []
        self._toasts: list[tuple[str, str]] = []
        self._emotions: list[str] = []
        self._camera_last_greet_ts = 0.0
        self._last_doc_excerpts: list = []
        self._last_applied_expr = "vui"
        self._last_user_text = "chào Berry"
        self._last_was_voice = False
        self._no_persist = True
        self._expr_seq = 0
        self._active_request_id = 1
        self._worker = None
        self._pending_reminder_delivery = None
        self._scheduler = scheduler.ReminderWorker(db_path=db_path)

    def _speak(self, text: str, base_expression: str) -> None:
        self._spoken.append((text, base_expression))

    def _show_reminder_toast(self, title: str, message: str) -> bool:
        self._toasts.append((title, message))
        return True

    def _set_processing_state(self, state_val) -> None:
        pass

    def _set_emotion(
        self,
        emotion: str,
        hold_seconds: float = 0.0,
        instant: bool = False,
        intensity: float = 0.6,
        priority: int = 0,
    ) -> None:
        self._emotions.append(emotion)

    def _queue_face_action(self, action: str) -> None:
        pass

    def _schedule_reset(self, seconds: float) -> None:
        pass

    def _save_history_async(self) -> None:
        self._saved_history += 1

    def _on_worker_finished(self, worker=None) -> None:
        pass

    def _maybe_start_listening_after_reply(self) -> None:
        pass

    def _release_reminder_items(self, items: list[dict]) -> None:
        for item in items:
            if item.get("event_id") is not None and item.get("trigger_date"):
                db.release_reminder(item["event_id"], item["trigger_date"], self._db_path)


class QuietHoursCoreTests(unittest.TestCase):
    def test_cross_midnight_window_boundaries(self) -> None:
        # 22:30 -> 07:00
        for h, m in ((22, 30), (23, 59), (0, 0), (6, 59)):
            with self.subTest(in_window=f"{h:02d}:{m:02d}"):
                self.assertTrue(
                    scheduler.is_quiet_hours(
                        BASE_DAY.replace(hour=h, minute=m),
                        start="22:30",
                        end="07:00",
                        enabled=True,
                    )
                )
        for h, m in ((7, 0), (12, 0), (22, 29)):
            with self.subTest(out_window=f"{h:02d}:{m:02d}"):
                self.assertFalse(
                    scheduler.is_quiet_hours(
                        BASE_DAY.replace(hour=h, minute=m),
                        start="22:30",
                        end="07:00",
                        enabled=True,
                    )
                )

    def test_same_day_window_boundaries(self) -> None:
        # 12:00 -> 13:30
        for h, m in ((12, 0), (12, 45), (13, 29)):
            with self.subTest(in_window=f"{h:02d}:{m:02d}"):
                self.assertTrue(
                    scheduler.is_quiet_hours(
                        BASE_DAY.replace(hour=h, minute=m),
                        start="12:00",
                        end="13:30",
                        enabled=True,
                    )
                )
        for h, m in ((11, 59), (13, 30), (23, 0)):
            with self.subTest(out_window=f"{h:02d}:{m:02d}"):
                self.assertFalse(
                    scheduler.is_quiet_hours(
                        BASE_DAY.replace(hour=h, minute=m),
                        start="12:00",
                        end="13:30",
                        enabled=True,
                    )
                )

    def test_disabled_degenerate_and_garbage_inputs_return_false(self) -> None:
        midnight = BASE_DAY.replace(hour=0, minute=15)
        self.assertFalse(
            scheduler.is_quiet_hours(midnight, start="22:30", end="07:00", enabled=False)
        )
        self.assertFalse(
            scheduler.is_quiet_hours(midnight, start="23:00", end="23:00", enabled=True)
        )
        self.assertFalse(
            scheduler.is_quiet_hours(midnight, start=23, end=23, enabled=True)
        )
        for bad in ("25:00", "12:99", "-1:00", -1, 24, 25, True, "abc", None):
            with self.subTest(bad_start=bad):
                self.assertIsNone(scheduler.normalize_quiet_hour(bad))
                self.assertFalse(
                    scheduler.is_quiet_hours(midnight, start=bad, end="07:00", enabled=True)
                )

    def test_aware_datetime_and_legacy_int_compatibility(self) -> None:
        local_dt = BASE_DAY.replace(hour=23, minute=30)
        aware_utc = local_dt.astimezone().astimezone(timezone.utc)
        self.assertTrue(
            scheduler.is_quiet_hours(aware_utc, start=23, end=7, enabled=True)
        )
        self.assertEqual(scheduler.normalize_quiet_hour(23), "23:00")
        self.assertEqual(scheduler.normalize_quiet_hour(7), "07:00")
        self.assertEqual(scheduler.normalize_quiet_hour("22:30"), "22:30")


class ProactiveQuietHoursTests(unittest.TestCase):
    def test_proactive_engine_supports_hhmm_and_int_and_blocks_emit(self) -> None:
        now_t = 1000.0
        engine = proactive.ProactiveEngine(
            settings=proactive.ProactiveSettings(
                curious_after=30.0,
                playful_after=60.0,
                min_gap=30.0,
                max_gap=40.0,
                quiet_hours_enabled=True,
                quiet_hours_start="22:30",
                quiet_hours_end="07:00",
            ),
            rng=random.Random(1),
            clock=lambda: now_t,
            persist=False,
        )
        engine._next_due = 0.0

        self.assertFalse(engine.is_quiet_hours(BASE_DAY.replace(hour=22, minute=29)))
        self.assertTrue(engine.is_quiet_hours(BASE_DAY.replace(hour=22, minute=30)))
        self.assertTrue(engine.is_quiet_hours(BASE_DAY.replace(hour=6, minute=59)))
        self.assertFalse(engine.is_quiet_hours(BASE_DAY.replace(hour=7, minute=0)))

        self.assertFalse(
            engine.should_emit(now_t, idle_seconds=120.0, dt=BASE_DAY.replace(hour=22, minute=45))
        )
        self.assertIsNone(
            engine.return_greeting(200.0, now=now_t, dt=BASE_DAY.replace(hour=2, minute=0))
        )
        self.assertTrue(
            engine.should_emit(now_t, idle_seconds=120.0, dt=BASE_DAY.replace(hour=9, minute=0))
        )

        # Kiểm tra tương thích ngược với configure() truyền int và chặn giờ rác.
        engine.configure(quiet_hours_start=23, quiet_hours_end=7)
        self.assertTrue(engine.is_quiet_hours(BASE_DAY.replace(hour=23, minute=0)))
        engine.configure(quiet_hours_start="25:00", quiet_hours_end="07:00")
        self.assertFalse(engine.is_quiet_hours(BASE_DAY.replace(hour=23, minute=0)))


class MixinQuietHoursBehaviorTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "quiet_hours.db"
        scheduler.init_db(self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_app(self, *, enabled: bool = True, start="22:30", end="07:00") -> _DummyApp:
        return _DummyApp(
            self.db_path,
            {
                "quiet_hours_enabled": enabled,
                "quiet_hours_start": start,
                "quiet_hours_end": end,
            },
        )

    def test_on_reminder_in_quiet_hours_mutes_tts_and_toast_but_keeps_card_history_and_log(self) -> None:
        event_id = scheduler.add_event("Uống thuốc", BASE_DAY.weekday(), "23:00", db_path=self.db_path)
        trigger_date = BASE_DAY.date().isoformat()
        self.assertTrue(db.claim_reminder(event_id, trigger_date, "pre", self.db_path))

        app = self._make_app(enabled=True, start="22:30", end="07:00")
        payload = {
            "event_id": event_id,
            "trigger_date": trigger_date,
            "kind": "reminder",
            "title": "Uống thuốc",
            "message": "Sắp đến giờ rồi! Bạn có lịch Uống thuốc lúc 23:00.",
            "items": [{"event_id": event_id, "trigger_date": trigger_date}],
        }
        with patch.object(scheduler, "now_local", return_value=BASE_DAY.replace(hour=22, minute=45)):
            delivered = app.on_reminder(payload)

        self.assertTrue(delivered)
        self.assertEqual(app._spoken, [])
        self.assertEqual(app._toasts, [])
        self.assertEqual(len(app._chat_window.notices), 1)
        self.assertEqual(len(app._history), 1)
        self.assertEqual(app._saved_history, 1)
        # Không làm mất trạng thái đã nhắc trong DB.
        self.assertTrue(db.reminder_was_sent(event_id, trigger_date, self.db_path))

    def test_on_reminder_outside_quiet_hours_speaks_and_shows_toast(self) -> None:
        app = self._make_app(enabled=True, start="22:30", end="07:00")
        payload = {
            "kind": "reminder",
            "title": "Họp sáng",
            "message": "Sắp đến giờ rồi! Bạn có lịch Họp sáng lúc 09:00.",
            "items": [],
        }
        with patch.object(scheduler, "now_local", return_value=BASE_DAY.replace(hour=8, minute=45)):
            delivered = app.on_reminder(payload)

        self.assertTrue(delivered)
        self.assertEqual(len(app._spoken), 1)
        self.assertEqual(len(app._toasts), 1)
        self.assertEqual(len(app._chat_window.notices), 1)

    def test_startup_and_camera_greetings_silent_in_quiet_hours(self) -> None:
        app = self._make_app(enabled=True, start="22:30", end="07:00")
        with patch.object(scheduler, "now_local", return_value=BASE_DAY.replace(hour=23, minute=15)):
            app.show_greeting(force=True)
            app._run_camera_greeting("wave")
        self.assertEqual(app._spoken, [])

    def test_chat_reply_in_quiet_hours_mutes_tts_but_keeps_text_and_restores_outside(self) -> None:
        app = self._make_app(enabled=True, start="22:30", end="07:00")
        with patch.object(scheduler, "now_local", return_value=BASE_DAY.replace(hour=23, minute=10)):
            app._on_reply("vui", "Chúc bạn ngủ ngon nhé.")
        self.assertEqual(app._spoken, [])
        self.assertEqual(len(app._history), 2)
        self.assertEqual(app._history[-1]["content"], "Chúc bạn ngủ ngon nhé.")

        with patch.object(scheduler, "now_local", return_value=BASE_DAY.replace(hour=9, minute=10)):
            app._on_reply("vui", "Chào buổi sáng!")
        self.assertEqual(len(app._spoken), 1)
        self.assertEqual(app._spoken[0][0], "Chào buổi sáng!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
