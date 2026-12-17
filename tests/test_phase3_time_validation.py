"""Test hồi quy Giai đoạn 3.3 - chuẩn hóa thời gian & chặn dữ liệu giờ rác.

Kiểm tra:
- ``add_event`` từ chối giờ rác, ``end_time <= start_time``, ``remind_min`` ngoài ``0..1440``.
- ``add_event`` chấp nhận giờ biên hợp lệ (``00:00``, ``23:59``, ``7h30``, ``7g30``) và không có ``end_time``.
- ``load_excel`` loại bỏ dòng giờ rác / ``end_time <= start_time`` / ``remind_min`` sai,
  ghi nhận vào ``stats.warnings``, không tính ``valid_rows``, và vẫn kích hoạt chốt bảo vệ Đợt 3.1.
- ``ReminderWorker.check(now=...)`` và các hàm truy vấn lịch xử lý mượt cả ``naive`` lẫn ``aware`` datetime.
- ``claim_reminder`` ghi ``created_at`` và ``reminded_at`` cùng chuẩn giờ địa phương ISO.
- Đồng hồ nhảy tới / nhảy lùi không gây crash hay nhắc trùng.

Toàn bộ test dùng SQLite/Excel trong thư mục tạm, không chạm ``data/`` thật.
"""

from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
import unittest
from datetime import date, datetime, time as dt_time, timedelta, timezone
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import db, scheduler  # noqa: E402

THURSDAY = datetime(2026, 12, 10)


class _TimeValidationBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.db_path = self.tmp_path / "phase3_time_validation.db"
        scheduler.init_db(self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def add(self, title: str, weekday: int, start: str, **kwargs) -> int:
        return scheduler.add_event(
            title,
            weekday,
            start,
            db_path=self.db_path,
            **kwargs,
        )

    def make_xlsx(self, rows, name: str = "lich.xlsx", sheet: str = "Lich_hoc") -> Path:
        from openpyxl import Workbook

        wb = Workbook()
        ws = wb.active
        ws.title = sheet
        ws.append(("Tên", "Thứ", "Bắt đầu", "Kết thúc", "Phòng", "Nhắc trước"))
        for row in rows:
            ws.append(row)
        path = self.tmp_path / name
        wb.save(path)
        return path

    def load(self, path: Path) -> scheduler.ExcelImportStats:
        return scheduler.load_excel(path, self.db_path, return_stats=True)

    def all_events(self) -> list[dict]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            return [
                dict(row)
                for row in conn.execute(
                    "SELECT id, title, weekday, start_time, end_time, remind_min, source "
                    "FROM events ORDER BY id"
                ).fetchall()
            ]


class NormalizeAndAddEventValidationTests(_TimeValidationBase):
    def test_rejects_garbage_start_times(self) -> None:
        garbage = [
            "25:00",
            "2500",
            "12:60",
            "-01:00",
            "abc",
            "99:99",
            "24:00",
            "7h60",
            "24g00",
            "",
            "   ",
        ]
        for bad in garbage:
            with self.subTest(start_time=bad):
                with self.assertRaises(ValueError):
                    self.add(f"Lịch {bad}", 0, bad)
        self.assertEqual(self.all_events(), [])

    def test_rejects_invalid_end_time_and_end_lte_start(self) -> None:
        with self.assertRaises(ValueError):
            self.add("End rác", 0, "08:00", end_time="25:00")
        with self.assertRaises(ValueError):
            self.add("End số rác", 0, "08:00", end_time="2500")
        with self.assertRaises(ValueError):
            self.add("End chữ", 0, "08:00", end_time="abc")
        with self.assertRaises(ValueError):
            self.add("End nhỏ hơn start", 0, "10:00", end_time="09:00")
        with self.assertRaises(ValueError):
            self.add("End bằng start", 0, "10:00", end_time="10:00")
        self.assertEqual(self.all_events(), [])

    def test_rejects_remind_min_out_of_range_or_invalid(self) -> None:
        for bad_remind in (-1, -60, 1441, 9999, "abc", True):
            with self.subTest(remind_min=bad_remind):
                with self.assertRaises(ValueError):
                    self.add(f"Remind {bad_remind}", 0, "08:00", remind_min=bad_remind)
        self.assertEqual(self.all_events(), [])

    def test_accepts_valid_boundary_times_and_formats(self) -> None:
        self.add("Đầu ngày", 0, "00:00", end_time="00:30", remind_min=0)
        self.add("Cuối ngày", 0, "23:59", remind_min=1440)
        self.add("Format h", 1, "7h30", end_time="9h00")
        self.add("Format g", 1, "7g30", end_time="8g15")
        self.add("Không có end_time", 2, "7:30", end_time="")

        events = self.all_events()
        self.assertEqual(len(events), 5)
        self.assertEqual(events[0]["start_time"], "00:00")
        self.assertEqual(events[0]["end_time"], "00:30")
        self.assertEqual(events[0]["remind_min"], 0)
        self.assertEqual(events[1]["start_time"], "23:59")
        self.assertEqual(events[1]["end_time"], "")
        self.assertEqual(events[1]["remind_min"], 1440)
        self.assertEqual(events[2]["start_time"], "07:30")
        self.assertEqual(events[2]["end_time"], "09:00")
        self.assertEqual(events[3]["start_time"], "07:30")
        self.assertEqual(events[3]["end_time"], "08:15")
        self.assertEqual(events[4]["start_time"], "07:30")
        self.assertEqual(events[4]["end_time"], "")

    def test_normalize_time_returns_none_on_invalid(self) -> None:
        for bad in ("25:00", "2500", "99:99", "12:60", "-01:00", "abc", 2500, 1.5, None, True):
            with self.subTest(value=bad):
                self.assertIsNone(scheduler._normalize_time(bad))
        self.assertEqual(scheduler._normalize_time("7:30"), "07:30")
        self.assertEqual(scheduler._normalize_time("7h30"), "07:30")
        self.assertEqual(scheduler._normalize_time("7g30"), "07:30")
        self.assertEqual(scheduler._normalize_time("00:00"), "00:00")
        self.assertEqual(scheduler._normalize_time("23:59"), "23:59")


class ExcelTimeValidationTests(_TimeValidationBase):
    def test_excel_skips_garbage_time_and_invalid_end_time_with_warnings(self) -> None:
        path = self.make_xlsx(
            [
                ("Hợp lệ 1", "Thứ 2", "7g30", "9h00", "P101", 15),
                ("Giờ rác 25:00", "Thứ 2", "25:00", None, None, 15),
                ("Giờ rác 2500", "Thứ 2", "2500", None, None, 15),
                ("End nhỏ hơn start", "Thứ 3", "10:00", "09:00", None, 15),
                ("End bằng start", "Thứ 3", "10:00", "10:00", None, 15),
                ("End rác", "Thứ 3", "10:00", "99:99", None, 15),
                ("Remind âm", "Thứ 4", "08:00", "09:00", None, -5),
                ("Remind quá lớn", "Thứ 4", "08:00", "09:00", None, 1441),
                ("Hợp lệ 2", "Thứ 5", "00:00", None, None, 0),
            ]
        )
        stats = self.load(path)
        self.assertTrue(stats.ok)
        self.assertEqual(stats.valid_rows, 2)
        self.assertEqual(stats.invalid_rows, 7)
        self.assertEqual(len(stats.warnings), 7)
        self.assertEqual(len(stats.as_dict()["warnings"]), 7)
        events = self.all_events()
        self.assertEqual(len(events), 2)
        self.assertEqual([e["title"] for e in events], ["Hợp lệ 1", "Hợp lệ 2"])
        self.assertEqual(events[0]["start_time"], "07:30")
        self.assertEqual(events[0]["end_time"], "09:00")
        self.assertEqual(events[1]["start_time"], "00:00")
        self.assertEqual(events[1]["remind_min"], 0)

    def test_excel_all_garbage_rows_triggers_phase3_1_guard(self) -> None:
        good = self.make_xlsx(
            [("Toán", "Thứ 2", "07:30", "09:00", None, 15)],
            name="good.xlsx",
        )
        self.assertEqual(self.load(good).added, 1)

        all_bad = self.make_xlsx(
            [
                ("Giờ rác", "Thứ 2", "25:00", None, None, 15),
                ("Ngược giờ", "Thứ 3", "10:00", "09:00", None, 15),
            ],
            name="all_bad.xlsx",
        )
        stats = self.load(all_bad)
        self.assertFalse(stats.ok)
        self.assertEqual(stats.valid_rows, 0)
        self.assertEqual(stats.invalid_rows, 2)
        self.assertEqual(stats.removed, 0)
        self.assertEqual(len(stats.warnings), 2)
        events = self.all_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["title"], "Toán")


class AwareDatetimeAndLocalTimeTests(_TimeValidationBase):
    def test_now_local_and_coerce_local_naive(self) -> None:
        local = scheduler.now_local()
        self.assertIsNone(local.tzinfo)

        # Chuyển đổi từ UTC và +07:00 đều trả về naive local khớp nhau.
        base_local = THURSDAY.replace(hour=7, minute=20, second=0, microsecond=0)
        aware_local = base_local.astimezone()
        aware_utc = aware_local.astimezone(timezone.utc)
        aware_plus7 = aware_local.astimezone(timezone(timedelta(hours=7)))
        aware_minus5 = aware_local.astimezone(timezone(timedelta(hours=-5)))

        for dt in (base_local, aware_local, aware_utc, aware_plus7, aware_minus5):
            coerced = scheduler._coerce_local_naive(dt)
            self.assertIsNone(coerced.tzinfo)
            self.assertEqual(coerced, base_local)

    def test_worker_check_handles_naive_and_aware_datetimes(self) -> None:
        self.add("Toán", THURSDAY.weekday(), "07:30", remind_min=15)
        base_local = THURSDAY.replace(hour=7, minute=20)
        aware_utc = base_local.astimezone().astimezone(timezone.utc)
        aware_plus7 = base_local.astimezone().astimezone(timezone(timedelta(hours=7)))

        # UTC aware không ném TypeError và nhắc đúng 1 lần.
        worker = scheduler.ReminderWorker(db_path=self.db_path)
        messages: list[str] = []
        worker.check(now=aware_utc, emit=messages.append)
        self.assertEqual(len(messages), 1)
        self.assertIn("Toán", messages[0])

        # Gọi lại với +07:00 aware và naive -> không crash, không nhắc trùng.
        worker.check(now=aware_plus7, emit=messages.append)
        worker.check(now=base_local, emit=messages.append)
        self.assertEqual(len(messages), 1)

        # Kiểm tra datetime.now(timezone.utc) trực tiếp không bao giờ ném TypeError.
        worker.check(now=datetime.now(timezone.utc), emit=messages.append)

    def test_query_helpers_handle_aware_datetime(self) -> None:
        self.add("Họp sáng", THURSDAY.weekday(), "09:00", end_time="10:00")
        before_local = THURSDAY.replace(hour=8, minute=0)
        before_utc = before_local.astimezone().astimezone(timezone.utc)
        before_plus7 = before_local.astimezone().astimezone(timezone(timedelta(hours=7)))

        self.assertEqual(len(scheduler.today_events(now=before_utc, db_path=self.db_path)), 1)
        self.assertEqual(len(scheduler.today_events(now=before_plus7, db_path=self.db_path)), 1)

        nxt_utc = scheduler.next_event_today(now=before_utc, db_path=self.db_path)
        nxt_plus7 = scheduler.next_event_today(now=before_plus7, db_path=self.db_path)
        self.assertIsNotNone(nxt_utc)
        self.assertIsNotNone(nxt_plus7)
        self.assertEqual(nxt_utc["title"], "Họp sáng")
        self.assertEqual(nxt_plus7["title"], "Họp sáng")

        formatted = scheduler.format_schedule(now=before_utc, db_path=self.db_path)
        self.assertIn("Họp sáng", formatted)

        handler = scheduler.ScheduleCommandHandler(self.db_path)
        reply = handler.handle("Thêm lịch học Python thứ 3 lúc 8 giờ", now=before_utc)
        self.assertIsNotNone(reply)
        confirm = handler.handle("xác nhận", now=before_plus7 + timedelta(minutes=1))
        self.assertIsNotNone(confirm)
        self.assertIn("Đã thêm", confirm["reply"])


class ReminderTimestampConsistencyTests(_TimeValidationBase):
    def test_claim_reminder_uses_consistent_local_iso_for_created_and_reminded(self) -> None:
        event_id = self.add("Toán", THURSDAY.weekday(), "07:30")
        before = scheduler.now_local().replace(microsecond=0)
        ok = db.claim_reminder(
            event_id,
            THURSDAY.date().isoformat(),
            "pre",
            self.db_path,
        )
        after = scheduler.now_local().replace(microsecond=0)
        self.assertTrue(ok)

        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT reminded_at, created_at FROM reminder_sent_log "
                "WHERE event_id = ? AND trigger_date = ?",
                (event_id, THURSDAY.date().isoformat()),
            ).fetchone()

        self.assertIsNotNone(row)
        reminded_dt = datetime.fromisoformat(row["reminded_at"])
        created_dt = datetime.fromisoformat(row["created_at"])
        self.assertIsNone(reminded_dt.tzinfo)
        self.assertIsNone(created_dt.tzinfo)
        self.assertEqual(reminded_dt, created_dt)
        self.assertLessEqual(before, created_dt)
        self.assertLessEqual(created_dt, after + timedelta(seconds=1))

    def test_legacy_reminder_log_rows_remain_readable(self) -> None:
        with db.write_transaction(self.db_path) as conn:
            conn.execute(
                "INSERT INTO reminder_sent_log "
                "(event_id, trigger_date, reminded_at, reminder_type, created_at) "
                "VALUES (99, '2026-12-10', '2026-12-10T07:20:00', 'pre', '2026-12-10T00:20:00')"
            )
        self.assertTrue(db.reminder_was_sent(99, "2026-12-10", self.db_path))


class ClockJumpTests(_TimeValidationBase):
    def test_clock_jump_backward_and_forward_no_crash_no_duplicate(self) -> None:
        self.add("Toán", THURSDAY.weekday(), "07:30", remind_min=15)
        worker = scheduler.ReminderWorker(db_path=self.db_path)
        messages: list[str] = []

        # 1. Nhắc trước giờ lúc 07:20.
        worker.check(now=THURSDAY.replace(hour=7, minute=20), emit=messages.append)
        self.assertEqual(len(messages), 1)

        # 2. Đồng hồ nhảy lùi về 07:16 rồi 07:00 -> không crash, không nhắc trùng.
        worker.check(now=THURSDAY.replace(hour=7, minute=16), emit=messages.append)
        worker.check(now=THURSDAY.replace(hour=7, minute=0), emit=messages.append)
        self.assertEqual(len(messages), 1)

        # 3. Đồng hồ nhảy tới 08:30 (trong cửa sổ bù) -> không nhắc trùng.
        worker.check(now=THURSDAY.replace(hour=8, minute=30), emit=messages.append)
        self.assertEqual(len(messages), 1)

    def test_clock_jump_forward_catches_up_once_then_backward_does_not_repeat(self) -> None:
        self.add("Lý", THURSDAY.weekday(), "08:00", remind_min=15)
        worker = scheduler.ReminderWorker(db_path=self.db_path)
        messages: list[str] = []

        # Đồng hồ nhảy thẳng tới 09:00 -> nhắc bù đúng 1 lần.
        worker.check(now=THURSDAY.replace(hour=9, minute=0), emit=messages.append)
        self.assertEqual(len(messages), 1)

        # Đồng hồ nhảy lùi về 07:50 (cửa sổ pre) -> không nhắc lại.
        worker.check(now=THURSDAY.replace(hour=7, minute=50), emit=messages.append)
        self.assertEqual(len(messages), 1)


class UnifiedTimeAndDateValidationTests(_TimeValidationBase):
    def test_normalize_time_str_valid_vietnamese_periods_and_excel_types(self) -> None:
        valid_cases = [
            ("8:5", "08:05"),
            ("08:05", "08:05"),
            ("8h", "08:00"),
            ("8g30", "08:30"),
            ("8h30 tối", "20:30"),
            ("12h trưa", "12:00"),
            ("12h đêm", "00:00"),
            ("1h đêm", "01:00"),
            ("10h đêm", "22:00"),
            ("7h sáng", "07:00"),
            ("13h chiều", "13:00"),
            ("1h chiều", "13:00"),
            (dt_time(8, 5), "08:05"),
            (8.5 / 24.0, "08:30"),
        ]
        for raw, expected in valid_cases:
            with self.subTest(raw=raw):
                self.assertEqual(scheduler.normalize_time_str(raw), expected)

    def test_normalize_time_str_rejects_garbage_and_period_contradictions(self) -> None:
        invalid_cases = [
            "25:00",
            "24:00",
            "24:30",
            "99:00",
            "-1:00",
            "-8h30",
            "12:60",
            "12:99",
            "8h75",
            "15h sáng",
            "20h sáng",
            "18h trưa",
            "0h chiều",
            "25h tối",
            "13h pm",
            "0h am",
        ]
        for raw in invalid_cases:
            with self.subTest(raw=raw):
                self.assertIsNone(scheduler.normalize_time_str(raw))

    def test_normalize_date_str_and_claim_reminder_reject_invalid_dates(self) -> None:
        self.assertEqual(scheduler.normalize_date_str("2026-02-28"), "2026-02-28")
        self.assertEqual(scheduler.normalize_date_str("28/02/2026"), "2026-02-28")
        self.assertEqual(scheduler.normalize_date_str("28-02-2026"), "2026-02-28")
        self.assertEqual(scheduler.normalize_date_str(date(2026, 12, 10)), "2026-12-10")

        for bad_date in ("2026-02-30", "31/04/2026", "2026-13-01", "00/01/2026", "abc"):
            with self.subTest(bad_date=bad_date):
                self.assertIsNone(scheduler.normalize_date_str(bad_date))

        event_id = self.add("Họp", THURSDAY.weekday(), "09:00")
        for bad_trigger in ("2026-02-30", "31/04/2026", "2026-13-01", "not-a-date"):
            with self.subTest(trigger_date=bad_trigger):
                with self.assertRaises(ValueError):
                    db.claim_reminder(event_id, bad_trigger, "pre", self.db_path)

    def test_chat_command_normalizes_valid_times_and_periods(self) -> None:
        cases = [
            ("Thêm lịch họp thứ 2 lúc 8:5", "08:05"),
            ("Thêm lịch họp thứ 2 lúc 8h", "08:00"),
            ("Thêm lịch họp thứ 2 lúc 8g30", "08:30"),
            ("Thêm lịch họp thứ 2 lúc 8h30 tối", "20:30"),
            ("Thêm lịch họp thứ 2 lúc 12h trưa", "12:00"),
            ("Thêm lịch họp thứ 2 lúc 12h đêm", "00:00"),
            ("Thêm lịch họp thứ 2 lúc 7h sáng", "07:00"),
            ("Thêm lịch họp thứ 2 lúc 13h chiều", "13:00"),
        ]
        for prompt, expected_time in cases:
            with self.subTest(prompt=prompt):
                parsed = scheduler.parse_schedule_request(prompt)
                self.assertIsNotNone(parsed)
                self.assertFalse(parsed["time_invalid"])
                self.assertEqual(parsed["start_time"], expected_time)

    def test_chat_command_rejects_garbage_times_contradictions_and_invalid_dates(self) -> None:
        bad_time_prompts = [
            "Thêm lịch họp thứ 2 lúc 25:00",
            "Thêm lịch họp thứ 2 lúc 24:00",
            "Thêm lịch họp thứ 2 lúc 24:30",
            "Thêm lịch họp thứ 2 lúc 99:00",
            "Thêm lịch họp thứ 2 lúc -1:00",
            "Thêm lịch họp thứ 2 lúc 12:60",
            "Thêm lịch họp thứ 2 lúc 12:99",
            "Thêm lịch họp thứ 2 lúc 8h75",
            "Thêm lịch họp thứ 2 lúc 15h sáng",
            "Thêm lịch họp thứ 2 lúc 25h tối",
        ]
        for prompt in bad_time_prompts:
            with self.subTest(prompt=prompt):
                handler = scheduler.ScheduleCommandHandler(self.db_path)
                reply = handler.handle(prompt, now=THURSDAY)
                self.assertIsNotNone(reply)
                self.assertIn("chưa hợp lệ", reply["reply"].lower())
                handler.handle("xác nhận", now=THURSDAY)
                self.assertEqual(self.all_events(), [])

        bad_date_prompts = [
            "Thêm lịch họp ngày 2026-02-30 lúc 8:00",
            "Thêm lịch họp ngày 31/04/2026 lúc 8:00",
            "Thêm lịch họp ngày 2026-13-01 lúc 8:00",
        ]
        for prompt in bad_date_prompts:
            with self.subTest(prompt=prompt):
                handler = scheduler.ScheduleCommandHandler(self.db_path)
                reply = handler.handle(prompt, now=THURSDAY)
                self.assertIsNotNone(reply)
                self.assertIn("ngày", reply["reply"].lower())
                self.assertIn("không", reply["reply"].lower())
                handler.handle("xác nhận", now=THURSDAY)
                self.assertEqual(self.all_events(), [])

    def test_chat_command_accepts_valid_date_and_derives_weekday(self) -> None:
        handler = scheduler.ScheduleCommandHandler(self.db_path)
        # 2026-12-10 là Thứ 5 (weekday == 3).
        reply = handler.handle("Thêm lịch họp ngày 10/12/2026 lúc 8h30 tối", now=THURSDAY)
        self.assertIsNotNone(reply)
        self.assertIn("Thứ 5", reply["reply"])
        self.assertIn("20:30", reply["reply"])
        confirm = handler.handle("xác nhận", now=THURSDAY)
        self.assertIn("Đã thêm", confirm["reply"])
        events = self.all_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["weekday"], 3)
        self.assertEqual(events[0]["start_time"], "20:30")

    def test_excel_supports_vietnamese_period_and_rejects_contradiction(self) -> None:
        path = self.make_xlsx(
            [
                ("Tối hợp lệ", "Thứ 2", "8h30 tối", "10h tối", None, 15),
                ("Mâu thuẫn buổi", "Thứ 2", "15h sáng", None, None, 15),
                ("Giờ âm", "Thứ 2", "-1:00", None, None, 15),
            ]
        )
        stats = self.load(path)
        self.assertTrue(stats.ok)
        self.assertEqual(stats.valid_rows, 1)
        self.assertEqual(stats.invalid_rows, 2)
        events = self.all_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["start_time"], "20:30")
        self.assertEqual(events[0]["end_time"], "22:00")

    def test_legacy_garbage_rows_in_db_do_not_crash_queries_or_worker(self) -> None:
        # Chèn trực tiếp bản ghi giờ rác cũ vào SQLite (bỏ qua add_event).
        with db.write_transaction(self.db_path) as conn:
            conn.execute(
                "INSERT INTO events (title, kind, weekday, start_time, end_time, location, remind_min, source) "
                "VALUES ('Rác 25:00', '', ?, '25:00', '', '', 15, 'manual')",
                (THURSDAY.weekday(),),
            )
            conn.execute(
                "INSERT INTO events (title, kind, weekday, start_time, end_time, location, remind_min, source) "
                "VALUES ('Rác chữ', '', ?, 'abc', '', '', 15, 'manual')",
                (THURSDAY.weekday(),),
            )
        self.add("Hợp lệ", THURSDAY.weekday(), "09:00", remind_min=15)

        nxt = scheduler.next_event_today(now=THURSDAY.replace(hour=8, minute=0), db_path=self.db_path)
        self.assertIsNotNone(nxt)
        self.assertEqual(nxt["title"], "Hợp lệ")

        worker = scheduler.ReminderWorker(db_path=self.db_path)
        messages: list[str] = []
        worker.check(now=THURSDAY.replace(hour=8, minute=50), emit=messages.append)
        self.assertEqual(len(messages), 1)
        self.assertIn("Hợp lệ", messages[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
