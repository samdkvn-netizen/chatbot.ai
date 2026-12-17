"""Test hồi quy cho nhóm P0 Scheduler / Excel / Chat (SCHED-01..03, OPS-01).

Toàn bộ test dùng database và file Excel tạm, không chạm dữ liệu thật.
"""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import db, scheduler  # noqa: E402


THURSDAY = datetime(2026, 12, 10)


class SchedulerTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "scheduler_test.db"
        scheduler.init_db(self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def add(self, title: str, weekday: int, start: str, **kwargs):
        return scheduler.add_event(
            title, weekday, start, db_path=self.db_path, **kwargs
        )

    def event_count(self) -> int:
        with sqlite3.connect(self.db_path) as conn:
            return int(conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])


class ReminderSleepRecoveryTests(SchedulerTestBase):
    def _check(self, when: datetime, worker=None):
        worker = worker or scheduler.ReminderWorker(db_path=self.db_path)
        messages: list[str] = []
        worker.check(now=when, emit=messages.append)
        return messages

    def test_before_reminder_window_no_message(self) -> None:
        self.add("Toán", THURSDAY.weekday(), "07:30", remind_min=15)
        self.assertEqual(self._check(THURSDAY.replace(hour=7, minute=14)), [])

    def test_exact_reminder_time_fires_once(self) -> None:
        self.add("Toán", THURSDAY.weekday(), "07:30", remind_min=15)
        worker = scheduler.ReminderWorker(db_path=self.db_path)
        first = self._check(THURSDAY.replace(hour=7, minute=15), worker)
        second = self._check(THURSDAY.replace(hour=7, minute=16), worker)
        self.assertEqual(len(first), 1)
        self.assertIn("Sắp đến giờ", first[0])
        self.assertEqual(second, [])

    def test_wake_5_minutes_after_start_catches_up(self) -> None:
        self.add("Toán rời rạc", THURSDAY.weekday(), "07:30", remind_min=15)
        messages = self._check(THURSDAY.replace(hour=7, minute=35))
        self.assertEqual(len(messages), 1)
        self.assertIn("đã bắt đầu lúc 07:30", messages[0])

    def test_wake_25_minutes_after_start_catches_up(self) -> None:
        self.add("Toán rời rạc", THURSDAY.weekday(), "07:30", remind_min=15)
        self.assertEqual(len(self._check(THURSDAY.replace(hour=7, minute=55))), 1)

    def test_wake_at_60_minute_boundary_catches_up(self) -> None:
        self.add("Toán rời rạc", THURSDAY.weekday(), "07:30", remind_min=15)
        self.assertEqual(len(self._check(THURSDAY.replace(hour=8, minute=30))), 1)

    def test_wake_after_2_hours_catches_up_with_extended_window(self) -> None:
        self.add("Toán rời rạc", THURSDAY.weekday(), "07:30", remind_min=15)
        messages = self._check(THURSDAY.replace(hour=9, minute=30))
        self.assertEqual(len(messages), 1)
        self.assertIn("đã bắt đầu lúc 07:30", messages[0])

    def test_already_notified_does_not_catch_up(self) -> None:
        self.add("Toán rời rạc", THURSDAY.weekday(), "07:30", remind_min=15)
        pre = self._check(THURSDAY.replace(hour=7, minute=20))
        self.assertEqual(len(pre), 1)
        restart = scheduler.ReminderWorker(db_path=self.db_path)
        self.assertEqual(self._check(THURSDAY.replace(hour=7, minute=35), restart), [])

    def test_event_of_yesterday_not_reminded(self) -> None:
        yesterday = THURSDAY - timedelta(days=1)
        self.add("Hôm qua", yesterday.weekday(), "07:30", remind_min=15)
        self.assertEqual(self._check(THURSDAY.replace(hour=7, minute=35)), [])

    def test_two_events_same_day_grouped_summary(self) -> None:
        self.add("A", THURSDAY.weekday(), "07:00", remind_min=15)
        self.add("B", THURSDAY.weekday(), "07:10", remind_min=15)
        messages = self._check(THURSDAY.replace(hour=7, minute=35))
        self.assertEqual(len(messages), 1)
        self.assertIn("2 lịch", messages[0])
        self.assertIn("A", messages[0])
        self.assertIn("B", messages[0])

    def test_remind_zero_fires_at_start(self) -> None:
        self.add("Đúng giờ", THURSDAY.weekday(), "07:30", remind_min=0)
        messages = self._check(THURSDAY.replace(hour=7, minute=30))
        self.assertEqual(len(messages), 1)
        self.assertIn("đã bắt đầu", messages[0])


class ReminderPersistenceTests(SchedulerTestBase):
    def _check(self, when: datetime, worker):
        messages: list[str] = []
        worker.check(now=when, emit=messages.append)
        return messages

    def test_restart_in_pre_window_does_not_repeat(self) -> None:
        self.add("Toán", THURSDAY.weekday(), "07:30", remind_min=15)
        first = scheduler.ReminderWorker(db_path=self.db_path)
        self.assertEqual(len(self._check(THURSDAY.replace(hour=7, minute=20), first)), 1)
        second = scheduler.ReminderWorker(db_path=self.db_path)
        self.assertEqual(self._check(THURSDAY.replace(hour=7, minute=22), second), [])

    def test_concurrent_claim_is_atomic(self) -> None:
        event_id = self.add("Toán", THURSDAY.weekday(), "07:30")
        barrier = threading.Barrier(8)

        def attempt(_):
            barrier.wait()
            return db.claim_reminder(
                event_id, THURSDAY.date().isoformat(), "pre", self.db_path
            )

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(attempt, range(8)))
        self.assertEqual(sum(1 for result in results if result), 1)
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute("SELECT COUNT(*) FROM reminder_sent_log").fetchone()[0]
        self.assertEqual(int(rows), 1)

    def test_same_event_two_weeks_is_reminded_twice(self) -> None:
        self.add("Toán", THURSDAY.weekday(), "07:30", remind_min=15)
        worker = scheduler.ReminderWorker(db_path=self.db_path)
        day1 = THURSDAY.replace(hour=7, minute=20)
        day2 = day1 + timedelta(days=7)
        self.assertEqual(len(self._check(day1, worker)), 1)
        self.assertEqual(len(self._check(day2, worker)), 1)

    def test_missing_reminder_table_is_created_lazily(self) -> None:
        self.add("Toán", THURSDAY.weekday(), "07:30", remind_min=15)
        worker = scheduler.ReminderWorker(db_path=self.db_path)
        with db.write_transaction(self.db_path) as conn:
            conn.execute("DROP TABLE reminder_sent_log")
        messages = self._check(THURSDAY.replace(hour=7, minute=20), worker)
        self.assertEqual(len(messages), 1)
        with sqlite3.connect(self.db_path) as conn:
            table = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name='reminder_sent_log'"
            ).fetchone()
        self.assertIsNotNone(table)

    def test_init_is_idempotent_and_preserves_rows(self) -> None:
        scheduler.init_db(self.db_path)
        with db.write_transaction(self.db_path) as conn:
            conn.execute(
                "INSERT INTO reminder_sent_log "
                "(event_id, trigger_date, reminded_at, reminder_type) "
                "VALUES (1, '2026-12-10', '2026-12-10T07:20:00', 'pre')"
            )
        scheduler.init_db(self.db_path)
        self.assertTrue(
            db.reminder_was_sent(1, THURSDAY.date().isoformat(), self.db_path)
        )

    def test_migration_failure_rolls_back_partial_schema(self) -> None:
        broken_path = Path(self._tmp.name) / "broken.db"
        real_connect = db.connect

        class FailingConnection:
            def __init__(self, inner):
                self._inner = inner

            def execute(self, sql, *args):
                if "CREATE INDEX" in sql:
                    raise sqlite3.OperationalError("simulated migration failure")
                return self._inner.execute(sql, *args)

            def __getattr__(self, name):
                return getattr(self._inner, name)

        def fake_connect(path=None, **kwargs):
            return FailingConnection(real_connect(path, **kwargs))

        with mock.patch.object(db, "connect", fake_connect):
            with self.assertRaises(sqlite3.OperationalError):
                db.init_reminder_log(broken_path)

        with sqlite3.connect(broken_path) as conn:
            table = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name='reminder_sent_log'"
            ).fetchone()
        self.assertIsNone(table)

    def test_emit_failure_does_not_mark_sent_and_retries(self) -> None:
        event_id = self.add("Toán", THURSDAY.weekday(), "07:30", remind_min=15)
        worker = scheduler.ReminderWorker(db_path=self.db_path)
        when = THURSDAY.replace(hour=7, minute=20)

        def boom(_message: str) -> None:
            raise RuntimeError("TTS failure")

        with self.assertLogs("core.scheduler", level="ERROR"):
            worker.check(now=when, emit=boom)
        self.assertFalse(
            db.reminder_was_sent(event_id, when.date().isoformat(), self.db_path)
        )
        messages: list[str] = []
        worker.check(now=when, emit=messages.append)
        self.assertEqual(len(messages), 1)
        self.assertTrue(
            db.reminder_was_sent(event_id, when.date().isoformat(), self.db_path)
        )


class ExcelImportTests(SchedulerTestBase):
    HEADER = ("Môn", "Thứ", "Giờ", "Kết thúc", "Địa điểm", "Nhắc")

    def _make_xlsx(self, hoc_rows, lam_rows=None, name="lich.xlsx") -> Path:
        from openpyxl import Workbook

        path = Path(self._tmp.name) / name
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "Lich_hoc"
        sheet.append(self.HEADER)
        for row in hoc_rows:
            sheet.append(row)
        if lam_rows is not None:
            work = workbook.create_sheet("Lich_lam")
            work.append(self.HEADER)
            for row in lam_rows:
                work.append(row)
        workbook.save(path)
        return path

    def _load(self, path: Path):
        return scheduler.load_excel(path, self.db_path, return_stats=True)

    def _rows(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            return [
                dict(row)
                for row in conn.execute(
                    "SELECT id, title, weekday, start_time, source FROM events "
                    "ORDER BY id"
                )
            ]

    def test_exact_duplicate_rows_collapsed(self) -> None:
        path = self._make_xlsx(
            [
                ("Toán rời rạc", "Thứ 2", "07:30", None, None, 15),
                ("Toán rời rạc", "Thứ 2", "07:30", None, None, 15),
            ]
        )
        stats = self._load(path)
        self.assertEqual(stats.valid_rows, 1)
        self.assertEqual(stats.duplicate_rows, 1)
        self.assertEqual(stats.added, 1)
        self.assertEqual(self.event_count(), 1)

    def test_case_whitespace_and_time_format_insensitive(self) -> None:
        path = self._make_xlsx(
            [
                ("Toán rời rạc", "Thứ 2", "07:30", None, None, 15),
                ("  toán rời rạc  ", "thứ 2", "7:30", None, None, 15),
                ("TOÁN RỜI RẠC", "THỨ 2", "07:30:00", None, None, 15),
                ("Toán rời rạc", "Thứ 2", 0.3125, None, None, 15),
            ]
        )
        stats = self._load(path)
        self.assertEqual(stats.valid_rows, 1)
        self.assertEqual(stats.duplicate_rows, 3)
        self.assertEqual(self.event_count(), 1)
        self.assertEqual(self._rows()[0]["start_time"], "07:30")

    def test_excel_serial_time(self) -> None:
        path = self._make_xlsx(
            [("Hóa", "Thứ 4", 0.375, None, None, 15)]
        )
        stats = self._load(path)
        self.assertEqual(stats.added, 1)
        self.assertEqual(self._rows()[0]["start_time"], "09:00")

    def test_same_title_different_time_kept(self) -> None:
        path = self._make_xlsx(
            [
                ("Toán", "Thứ 2", "07:30", None, None, 15),
                ("Toán", "Thứ 2", "09:00", None, None, 15),
            ]
        )
        stats = self._load(path)
        self.assertEqual(stats.valid_rows, 2)
        self.assertEqual(stats.duplicate_rows, 0)
        self.assertEqual(self.event_count(), 2)

    def test_same_title_time_different_weekday_kept(self) -> None:
        path = self._make_xlsx(
            [
                ("Toán", "Thứ 2", "07:30", None, None, 15),
                ("Toán", "Thứ 3", "07:30", None, None, 15),
            ]
        )
        stats = self._load(path)
        self.assertEqual(stats.valid_rows, 2)
        self.assertEqual(self.event_count(), 2)

    def test_two_sheets_duplicate_collapsed(self) -> None:
        path = self._make_xlsx(
            [("Toán", "Thứ 2", "07:30", None, None, 15)],
            [("Toán", "Thứ 2", "07:30", None, None, 15)],
        )
        stats = self._load(path)
        self.assertEqual(stats.valid_rows, 1)
        self.assertEqual(stats.duplicate_rows, 1)
        self.assertEqual(self.event_count(), 1)

    def test_reimport_same_file_keeps_ids_and_no_duplicates(self) -> None:
        path = self._make_xlsx(
            [
                ("Toán", "Thứ 2", "07:30", None, None, 15),
                ("Lý", "Thứ 3", "09:00", None, None, 15),
            ]
        )
        first = self._load(path)
        ids_first = [row["id"] for row in self._rows()]
        second = self._load(path)
        ids_second = [row["id"] for row in self._rows()]
        self.assertEqual(first.added, 2)
        self.assertEqual(second.added, 0)
        self.assertEqual(second.unchanged, 2)
        self.assertEqual(ids_first, ids_second)
        self.assertEqual(self.event_count(), 2)

    def test_manual_events_preserved(self) -> None:
        self.add("Lịch tay", 0, "06:00", source="manual")
        path = self._make_xlsx([("Toán", "Thứ 2", "07:30", None, None, 15)])
        self._load(path)
        rows = self._rows()
        manual = [row for row in rows if row["source"] == "manual"]
        self.assertEqual(len(manual), 1)
        self.assertEqual(manual[0]["title"], "Lịch tay")
        self.assertEqual(self.event_count(), 2)

    def test_invalid_row_between_valid_rows(self) -> None:
        path = self._make_xlsx(
            [
                ("Toán", "Thứ 2", "07:30", None, None, 15),
                ("Sai thứ", "Thứ 9", "08:00", None, None, 15),
                ("Lý", "Thứ 3", "09:00", None, None, 15),
            ]
        )
        stats = self._load(path)
        self.assertTrue(stats.ok)
        self.assertEqual(stats.valid_rows, 2)
        self.assertEqual(stats.invalid_rows, 1)
        self.assertEqual(stats.added, 2)
        self.assertEqual(self.event_count(), 2)

    def test_removed_excel_rows_deleted_manual_kept(self) -> None:
        self.add("Lịch tay", 0, "06:00", source="manual")
        first = self._make_xlsx(
            [
                ("Toán", "Thứ 2", "07:30", None, None, 15),
                ("Lý", "Thứ 3", "09:00", None, None, 15),
            ],
            name="first.xlsx",
        )
        self._load(first)
        second = self._make_xlsx(
            [("Toán", "Thứ 2", "07:30", None, None, 15)],
            name="second.xlsx",
        )
        stats = self._load(second)
        self.assertEqual(stats.removed, 1)
        rows = self._rows()
        self.assertEqual(len([r for r in rows if r["source"] == "excel"]), 1)
        self.assertEqual(len([r for r in rows if r["source"] == "manual"]), 1)


class ScheduleChatHandlerTests(SchedulerTestBase):
    def setUp(self) -> None:
        super().setUp()
        self.handler = scheduler.ScheduleCommandHandler(self.db_path)
        self.now = datetime(2026, 12, 10, 9, 0)

    def _handle(self, text: str, now: datetime | None = None):
        return self.handler.handle(text, now=now or self.now)

    def _events(self):
        with sqlite3.connect(self.db_path) as conn:
            return conn.execute(
                "SELECT title, weekday, start_time, kind, source FROM events"
            ).fetchall()

    def test_valid_request_requires_confirmation(self) -> None:
        reply = self._handle("Thêm lịch học Python vào thứ 3 lúc 8 giờ sáng.")
        self.assertIsNotNone(reply)
        self.assertTrue(self.handler.pending)
        self.assertIn("xác nhận", reply["reply"].lower())
        self.assertEqual(self._events(), [])

    def test_confirm_saves_exactly_once(self) -> None:
        self._handle("Thêm lịch học Python vào thứ 3 lúc 8 giờ sáng.")
        reply = self._handle("xác nhận")
        self.assertIn("Đã thêm", reply["reply"])
        self.assertFalse(self.handler.pending)
        self.assertEqual(
            self._events(), [("Python", 1, "08:00", "hoc", "manual")]
        )
        self.assertIsNone(self._handle("xác nhận"))
        self.assertEqual(len(self._events()), 1)

    def test_reject_does_not_save(self) -> None:
        self._handle("Thêm lịch họp nhóm thứ 5 14:30")
        reply = self._handle("hủy")
        self.assertIn("đã hủy", reply["reply"])
        self.assertFalse(self.handler.pending)
        self.assertEqual(self._events(), [])

    def test_edit_time_before_confirm(self) -> None:
        self._handle("Thêm lịch học Toán thứ 2 lúc 7 giờ")
        reply = self._handle("đổi thành 9 giờ")
        self.assertIn("09:00", reply["reply"])
        self.assertEqual(self._events(), [])
        self._handle("xác nhận")
        self.assertEqual(self._events(), [("Toán", 0, "09:00", "hoc", "manual")])

    def test_missing_time_asks_then_fills(self) -> None:
        reply = self._handle("Thêm lịch học Python vào thứ 3")
        self.assertIn("giờ", reply["reply"].lower())
        self.assertTrue(self.handler.pending)
        self.assertEqual(self._events(), [])
        reply = self._handle("8 giờ")
        self.assertIn("08:00", reply["reply"])
        self._handle("xác nhận")
        self.assertEqual(len(self._events()), 1)

    def test_missing_weekday_asks(self) -> None:
        reply = self._handle("Thêm lịch học Python lúc 8 giờ")
        self.assertIn("thứ", reply["reply"].lower())
        self.assertEqual(self._events(), [])

    def test_invalid_weekday_is_rejected(self) -> None:
        reply = self._handle("Thêm lịch học Python vào thứ 9 lúc 8 giờ")
        self.assertIn("chưa hợp lệ", reply["reply"])
        self.assertEqual(self._events(), [])

    def test_invalid_time_is_rejected(self) -> None:
        reply = self._handle("Thêm lịch học Python vào thứ 3 lúc 25 giờ")
        self.assertIn("chưa hợp lệ", reply["reply"])
        self.assertEqual(self._events(), [])

    def test_duplicate_schedule_not_inserted(self) -> None:
        self.add("Python", 1, "08:00")
        self._handle("Thêm lịch học Python vào thứ 3 lúc 8 giờ sáng.")
        reply = self._handle("xác nhận")
        self.assertIn("đã có", reply["reply"])
        self.assertEqual(len(self._events()), 1)

    def test_confirmation_without_pending_is_ignored(self) -> None:
        self.assertIsNone(self._handle("xác nhận"))
        self.assertEqual(self._events(), [])

    def test_unrelated_message_does_not_confirm(self) -> None:
        self._handle("Thêm lịch học Python vào thứ 3 lúc 8 giờ sáng.")
        self.assertIsNone(self._handle("thời tiết hôm nay thế nào?"))
        self.assertTrue(self.handler.pending)
        self.assertEqual(self._events(), [])
        self._handle("xác nhận")
        self.assertEqual(len(self._events()), 1)

    def test_restart_discards_pending_confirmation(self) -> None:
        self._handle("Thêm lịch học Python vào thứ 3 lúc 8 giờ sáng.")
        restarted = scheduler.ScheduleCommandHandler(self.db_path)
        self.assertIsNone(restarted.handle("xác nhận", now=self.now))
        self.assertEqual(self._events(), [])

    def test_pending_expires(self) -> None:
        self._handle("Thêm lịch học Python vào thứ 3 lúc 8 giờ sáng.")
        later = self.now + scheduler.ScheduleCommandHandler.PENDING_TTL + timedelta(
            seconds=1
        )
        self.assertIsNone(self._handle("xác nhận", now=later))
        self.assertEqual(self._events(), [])

    def test_12h_period_converted_to_24h(self) -> None:
        reply = self._handle("Thêm lịch học Python vào thứ 3 lúc 8 giờ tối")
        self.assertIn("20:00", reply["reply"])
        self._handle("xác nhận")
        self.assertEqual(self._events(), [("Python", 1, "20:00", "hoc", "manual")])

    def test_statement_is_not_hijacked_as_add_request(self) -> None:
        self.assertIsNone(
            self._handle("Hôm qua tôi đã đặt lịch khám bệnh tháng trước")
        )
        self.assertEqual(self._events(), [])

    def test_missing_title_is_filled_from_next_message(self) -> None:
        reply = self._handle("Thêm lịch vào thứ 3 lúc 8 giờ")
        self.assertIn("tên sự kiện", reply["reply"].lower())
        reply = self._handle("Học Python")
        self.assertIn("xác nhận", reply["reply"].lower())
        self._handle("xác nhận")
        self.assertEqual(
            self._events(), [("Học Python", 1, "08:00", "", "manual")]
        )


class RequirementsTests(unittest.TestCase):
    def test_required_packages_are_declared(self) -> None:
        text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        declarations = {
            line.split("#", 1)[0].strip().split(">=")[0].split("<")[0].strip().lower()
            for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
        for package in (
            "cryptography",
            "pymupdf",
            "python-docx",
            "requests",
            "tqdm",
        ):
            self.assertIn(package, declarations)

    def test_required_imports_available(self) -> None:
        import importlib.util

        for module in ("cryptography", "fitz", "docx", "requests", "tqdm"):
            self.assertIsNotNone(
                importlib.util.find_spec(module),
                f"Thiếu dependency import: {module}",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
