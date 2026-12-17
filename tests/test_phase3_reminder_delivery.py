"""Test hồi quy Giai đoạn 3.2 - bảo đảm không mất thông báo nhắc lịch.

Kiểm tra:
- Voice tắt vẫn có chat card + lịch sử + Windows Toast.
- Cả kênh hiển thị lẫn TTS thất bại -> hoàn tác ``reminder_sent_log`` và nhắc lại.
- Ngủ 6 giờ vẫn nhắc bù đơn lẻ trong cửa sổ 720 phút.
- Nhiều lịch lỡ trong ngày gộp thành 1 thông báo tổng kết, không lặp chu kỳ sau.
- Định dạng bản ghi lịch sử nhắc.

Toàn bộ test dùng SQLite trong thư mục tạm, không chạm ``data/`` thật.
Chạy: ``python -m unittest tests.test_phase3_reminder_delivery -v``.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app.proactive_mixin as proactive_mixin  # noqa: E402
from app.proactive_mixin import ProactiveMixin  # noqa: E402
from app.voice_mixin import VoiceMixin  # noqa: E402
from core import config, db, history_cleanup, scheduler  # noqa: E402

THURSDAY = datetime(2026, 12, 10)


class _FakeMessageIcon:
    Information = "information"


class _FakeTrayIcon:
    MessageIcon = _FakeMessageIcon
    available = True
    instances: list["_FakeTrayIcon"] = []

    def __init__(self, icon=None) -> None:
        self.icon = icon
        self.tooltip = ""
        self.visible = False
        self.messages: list[tuple] = []
        _FakeTrayIcon.instances.append(self)

    @classmethod
    def isSystemTrayAvailable(cls) -> bool:
        return cls.available

    def setToolTip(self, tooltip: str) -> None:
        self.tooltip = tooltip

    def show(self) -> None:
        self.visible = True

    def hide(self) -> None:
        self.visible = False

    def showMessage(self, title, message, icon=None, msecs=0) -> None:
        self.messages.append((title, message, icon, msecs))


class _FakeChat:
    def __init__(self) -> None:
        self.notices: list[str] = []
        self.history_updates = 0
        self.fail = False
        self.visible = False

    def append_system_notice(self, text: str) -> None:
        if self.fail:
            raise RuntimeError("chat card failure")
        self.notices.append(text)

    def isVisible(self) -> bool:
        return self.visible

    def set_history(self, history) -> None:
        self.history_updates += 1


class _FakeFace:
    def __init__(self) -> None:
        self.speaking: list[bool] = []
        self.idle_actions: list[bool] = []

    def set_speaking(self, value: bool) -> None:
        self.speaking.append(value)

    def set_idle_actions(self, value: bool) -> None:
        self.idle_actions.append(value)


class _FakeActivity:
    def __init__(self) -> None:
        self.calls: list = []

    def request_activity(self, value) -> None:
        self.calls.append(value)


class _ReminderWindow(ProactiveMixin, VoiceMixin):
    """Khung tối giản dùng mixin thật để kiểm tra on_reminder."""

    def __init__(self, worker: scheduler.ReminderWorker) -> None:
        self._scheduler = worker
        self._history: list[dict] = []
        self._chat_window = _FakeChat()
        self._voice_enabled = False
        self._idle_enabled = True
        self._face = _FakeFace()
        self._saved_history = 0
        self._processing_states: list[str] = []
        self._emotions: list[tuple] = []
        self._resets: list[float] = []
        self._spoken: list[tuple[str, str]] = []
        self.fail_speak = False
        self._tray_icon = None
        self._pending_reminder_delivery = None
        # Thuộc tính cho VoiceMixin._on_tts_finished
        self._activity_state = _FakeActivity()
        self._proactive_speech_active = False
        self._speaking = False
        self._pending_post_action = None
        self._last_was_voice = False
        self._auto_listen = False
        self._closing = False
        self._busy = False
        self._listening = False

    def _save_history_async(self) -> None:
        self._saved_history += 1

    def _set_processing_state(self, value: str) -> None:
        self._processing_states.append(value)

    def _set_emotion(self, emotion: str, hold_seconds: float = 0.0, **kwargs) -> None:
        self._emotions.append((emotion, hold_seconds))

    def _schedule_reset(self, seconds: float) -> None:
        self._resets.append(seconds)

    def _speak(self, text: str, base_expression: str) -> None:
        if self.fail_speak:
            raise RuntimeError("TTS failure")
        self._spoken.append((text, base_expression))
        self._speaking = bool(self._voice_enabled)

    def _resume_wake_word_later(self, *args, **kwargs) -> None:
        return None


class _ReminderTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "reminder_delivery.db"
        scheduler.init_db(self.db_path)
        _FakeTrayIcon.instances = []
        _FakeTrayIcon.available = True
        self._tray_patch = patch.object(
            proactive_mixin, "QSystemTrayIcon", _FakeTrayIcon
        )
        self._tray_patch.start()
        self.addCleanup(self._tray_patch.stop)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def add(self, title: str, start: str, remember: int = 15) -> int:
        return scheduler.add_event(
            title,
            THURSDAY.weekday(),
            start,
            remind_min=remember,
            db_path=self.db_path,
        )

    def worker(self) -> scheduler.ReminderWorker:
        return scheduler.ReminderWorker(db_path=self.db_path)

    def sent_rows(self) -> list[tuple]:
        with db.managed_connection(self.db_path) as conn:
            return conn.execute(
                "SELECT event_id, trigger_date, reminder_type "
                "FROM reminder_sent_log ORDER BY event_id"
            ).fetchall()


class VoiceOffDeliveryTests(_ReminderTestBase):
    def test_voice_off_still_shows_card_history_and_toast(self) -> None:
        event_id = self.add("Họp nhóm", "09:00")
        worker = self.worker()
        window = _ReminderWindow(worker)
        window._voice_enabled = False
        payloads: list[dict] = []

        def deliver(payload):
            payloads.append(payload)
            window.on_reminder(payload)

        worker.reminder_event.connect(deliver)
        worker.check(now=THURSDAY.replace(hour=8, minute=50))

        self.assertEqual(len(payloads), 1)
        message = payloads[0]["message"]
        # 1. Chat card luôn được đẩy.
        self.assertEqual(window._chat_window.notices, [message])
        # 2. Lịch sử hội thoại luôn được lưu.
        self.assertEqual(len(window._history), 1)
        self.assertEqual(window._history[0]["content"], message)
        self.assertEqual(window._saved_history, 1)
        # 3. Windows Toast được gọi qua tray icon.
        self.assertEqual(len(_FakeTrayIcon.instances), 1)
        tray = _FakeTrayIcon.instances[0]
        self.assertTrue(tray.visible)
        self.assertEqual(len(tray.messages), 1)
        self.assertEqual(tray.messages[0][1], message)
        # 4. Voice tắt -> không gọi TTS.
        self.assertEqual(window._spoken, [])
        # 5. Đã ghi nhận gửi thành công.
        self.assertTrue(
            db.reminder_was_sent(event_id, THURSDAY.date().isoformat(), self.db_path)
        )


class FailedDeliveryTests(_ReminderTestBase):
    def test_display_and_tts_failure_releases_and_retries_next_cycle(self) -> None:
        event_id = self.add("Lịch quan trọng", "07:30", remember=15)
        worker = self.worker()
        window = _ReminderWindow(worker)
        window._voice_enabled = True
        window._chat_window.fail = True
        window.fail_speak = True
        _FakeTrayIcon.available = False
        payloads: list[dict] = []

        def deliver(payload):
            payloads.append(payload)
            window.on_reminder(payload)

        worker.reminder_event.connect(deliver)
        when = THURSDAY.replace(hour=7, minute=35)
        worker.check(now=when)

        self.assertEqual(len(payloads), 1)
        # Cả card, toast và TTS đều lỗi -> phải hoàn tác reminder_sent_log.
        self.assertFalse(
            db.reminder_was_sent(event_id, THURSDAY.date().isoformat(), self.db_path)
        )
        self.assertEqual(self.sent_rows(), [])

        # Chu kỳ sau: các kênh hoạt động lại -> nhắc lại đúng 1 lần.
        window._chat_window.fail = False
        window.fail_speak = False
        _FakeTrayIcon.available = True
        worker.check(now=when + timedelta(minutes=1))

        self.assertEqual(len(payloads), 2)
        self.assertIn("Lịch quan trọng", payloads[1]["message"])
        self.assertEqual(
            window._chat_window.notices[-1],
            payloads[1]["message"],
        )
        self.assertEqual(len(_FakeTrayIcon.instances), 1)
        self.assertEqual(
            _FakeTrayIcon.instances[0].messages[-1][1],
            payloads[1]["message"],
        )
        self.assertTrue(
            db.reminder_was_sent(event_id, THURSDAY.date().isoformat(), self.db_path)
        )

    def test_async_tts_failure_with_display_failed_releases_reminder(self) -> None:
        event_id = self.add("Lịch TTS lỗi", "07:30", remember=15)
        worker = self.worker()
        window = _ReminderWindow(worker)
        window._voice_enabled = True
        window._chat_window.fail = True
        _FakeTrayIcon.available = False
        payloads: list[dict] = []

        worker.reminder_event.connect(lambda payload: (
            payloads.append(payload),
            window.on_reminder(payload),
        ))
        when = THURSDAY.replace(hour=7, minute=35)
        worker.check(now=when)

        self.assertEqual(len(payloads), 1)
        # _speak chấp nhận phát nền nên chưa hoàn tác vội.
        self.assertTrue(
            db.reminder_was_sent(event_id, THURSDAY.date().isoformat(), self.db_path)
        )
        self.assertIsNotNone(window._pending_reminder_delivery)

        # TTS báo thất bại sau đó trong khi hiển thị đã lỗi -> hoàn tác.
        window._on_tts_finished(False, None)
        self.assertIsNone(window._pending_reminder_delivery)
        self.assertFalse(
            db.reminder_was_sent(event_id, THURSDAY.date().isoformat(), self.db_path)
        )

        # Chu kỳ sau nhắc lại.
        window._chat_window.fail = False
        _FakeTrayIcon.available = True
        worker.check(now=when + timedelta(minutes=1))
        self.assertEqual(len(payloads), 2)


class CatchUpAndSummaryTests(_ReminderTestBase):
    def test_sleep_six_hours_still_catches_up_single_event(self) -> None:
        self.add("Toán rời rạc", "07:30", remember=15)
        worker = self.worker()
        if "BERRY_SCHEDULER_CATCHUP_MINUTES" not in os.environ:
            self.assertEqual(config.SCHEDULER_CATCHUP_MINUTES, 720)
            self.assertEqual(worker.catchup_minutes, 720)
        messages: list[str] = []
        worker.check(now=THURSDAY.replace(hour=13, minute=30), emit=messages.append)
        self.assertEqual(len(messages), 1)
        self.assertIn("Toán rời rạc", messages[0])
        self.assertIn("đã bắt đầu lúc 07:30", messages[0])

        messages.clear()
        worker.check(now=THURSDAY.replace(hour=13, minute=31), emit=messages.append)
        self.assertEqual(messages, [])

    def test_three_missed_events_grouped_once_and_not_repeated(self) -> None:
        ids = [
            self.add("Toán", "07:00", remember=15),
            self.add("Lý", "07:30", remember=15),
            self.add("Hóa", "08:00", remember=15),
        ]
        worker = self.worker()
        payloads: list[dict] = []
        worker.reminder_event.connect(payloads.append)
        when = THURSDAY.replace(hour=10, minute=0)
        worker.check(now=when)

        self.assertEqual(len(payloads), 1)
        payload = payloads[0]
        self.assertEqual(payload["kind"], "reminder_summary")
        self.assertEqual(payload["reminder_type"], "summary")
        self.assertEqual(len(payload["items"]), 3)
        self.assertIn("3 lịch", payload["message"])
        for title in ("Toán", "Lý", "Hóa"):
            self.assertIn(title, payload["message"])
        for event_id in ids:
            self.assertTrue(
                db.reminder_was_sent(
                    event_id, THURSDAY.date().isoformat(), self.db_path
                )
            )
        rows = self.sent_rows()
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row[2] == "summary" for row in rows))

        # Chu kỳ sau + khởi động lại worker không phát lại tổng kết.
        worker.check(now=when + timedelta(minutes=5))
        self.assertEqual(len(payloads), 1)
        restarted = self.worker()
        restarted.reminder_event.connect(payloads.append)
        restarted.check(now=when + timedelta(minutes=6))
        self.assertEqual(len(payloads), 1)


class ReminderHistoryFormatTests(_ReminderTestBase):
    def test_reminder_history_entry_format(self) -> None:
        worker = self.worker()
        window = _ReminderWindow(worker)
        payload = {
            "event_id": 1,
            "trigger_date": THURSDAY.date().isoformat(),
            "reminder_type": "pre",
            "kind": "reminder",
            "title": "Họp nhóm",
            "message": "Sắp đến giờ rồi! Bạn có lịch Họp nhóm lúc 09:00.",
            "items": [],
        }
        ok = window.on_reminder(payload)
        self.assertTrue(ok)
        self.assertEqual(len(window._history), 1)
        entry = window._history[0]
        self.assertEqual(
            set(entry),
            {"role", "content", "kind", history_cleanup.STAMP_KEY},
        )
        self.assertEqual(entry["role"], "assistant")
        self.assertEqual(entry["content"], payload["message"])
        self.assertEqual(entry["kind"], "reminder")
        stamp = entry[history_cleanup.STAMP_KEY]
        datetime.fromisoformat(stamp)
        self.assertEqual(window._saved_history, 1)

    def test_summary_history_entry_keeps_summary_kind(self) -> None:
        worker = self.worker()
        window = _ReminderWindow(worker)
        payload = {
            "event_id": None,
            "trigger_date": THURSDAY.date().isoformat(),
            "reminder_type": "summary",
            "kind": "reminder_summary",
            "title": "Bạn có 2 lịch đã lỡ",
            "message": "Hôm nay bạn đã bỏ lỡ 2 lịch: Toán lúc 07:00, Lý lúc 07:30.",
            "items": [
                {"event_id": 1, "trigger_date": THURSDAY.date().isoformat()},
                {"event_id": 2, "trigger_date": THURSDAY.date().isoformat()},
            ],
        }
        self.assertTrue(window.on_reminder(payload))
        entry = window._history[-1]
        self.assertEqual(entry["kind"], "reminder_summary")
        self.assertEqual(entry["role"], "assistant")
        self.assertEqual(entry["content"], payload["message"])
        self.assertIn(history_cleanup.STAMP_KEY, entry)
        self.assertEqual(window._saved_history, 1)


if __name__ == "__main__":
    unittest.main()
