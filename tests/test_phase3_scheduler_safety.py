"""Test hồi quy Giai đoạn 3.1 - an toàn dữ liệu Excel và chống trùng lịch.

Toàn bộ test dùng database/file Excel tạm, không chạm dữ liệu thật.
"""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import scheduler  # noqa: E402


class Phase3SafetyTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.db_path = self.tmp_path / "scheduler_safety.db"
        scheduler.init_db(self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # -- helpers ---------------------------------------------------------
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

        workbook = Workbook()
        ws = workbook.active
        ws.title = sheet
        ws.append(("Tên", "Thứ", "Bắt đầu", "Kết thúc", "Phòng", "Nhắc trước"))
        for row in rows:
            ws.append(row)
        path = self.tmp_path / name
        workbook.save(path)
        return path

    def load(self, path: Path) -> scheduler.ExcelImportStats:
        return scheduler.load_excel(path, self.db_path, return_stats=True)

    def rows(self) -> list[sqlite3.Row]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            return conn.execute(
                "SELECT id, title, weekday, start_time, source FROM events ORDER BY id"
            ).fetchall()


class ExcelGuardTests(Phase3SafetyTestBase):
    def test_renamed_sheet_does_not_delete_existing_excel_rows(self) -> None:
        first = self.make_xlsx(
            [
                ("Toán", "Thứ 2", "07:30", None, None, 15),
                ("Lý", "Thứ 3", "09:00", None, None, 15),
            ]
        )
        self.assertEqual(self.load(first).added, 2)

        renamed = self.make_xlsx(
            [("Toán", "Thứ 2", "07:30", None, None, 15)],
            name="renamed.xlsx",
            sheet="Sheet1",
        )
        stats = self.load(renamed)
        self.assertFalse(stats.ok)
        self.assertIn("giữ nguyên", stats.error)
        self.assertEqual(stats.removed, 0)
        self.assertEqual(len(self.rows()), 2)

    def test_file_with_only_invalid_rows_does_not_delete(self) -> None:
        first = self.make_xlsx([("Toán", "Thứ 2", "07:30", None, None, 15)])
        self.assertEqual(self.load(first).added, 1)

        bad = self.make_xlsx(
            [
                ("Sai thứ", "Thứ 9", "08:00", None, None, 15),
                ("", "Thứ 2", "09:00", None, None, 15),
            ],
            name="bad.xlsx",
        )
        stats = self.load(bad)
        self.assertFalse(stats.ok)
        self.assertEqual(stats.valid_rows, 0)
        self.assertEqual(stats.removed, 0)
        rows = self.rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["title"], "Toán")

    def test_empty_excel_sheet_does_not_delete(self) -> None:
        first = self.make_xlsx([("Toán", "Thứ 2", "07:30", None, None, 15)])
        self.assertEqual(self.load(first).added, 1)

        empty = self.make_xlsx([], name="empty.xlsx")
        stats = self.load(empty)
        self.assertFalse(stats.ok)
        self.assertEqual(stats.removed, 0)
        self.assertEqual(len(self.rows()), 1)

    def test_guard_is_reported_in_stats_dict(self) -> None:
        first = self.make_xlsx([("Toán", "Thứ 2", "07:30", None, None, 15)])
        self.load(first)
        stats = self.load(
            self.make_xlsx([], name="empty2.xlsx", sheet="Khong_dung_ten")
        )
        payload = stats.as_dict()
        self.assertIn("skipped_manual_duplicates", payload)
        self.assertFalse(payload["ok"])
        self.assertTrue(payload["error"])

    def test_valid_reimport_after_guard_still_syncs(self) -> None:
        first = self.make_xlsx([("Toán", "Thứ 2", "07:30", None, None, 15)])
        self.load(first)
        self.load(self.make_xlsx([], name="empty3.xlsx", sheet="Sheet1"))

        again = self.load(
            self.make_xlsx(
                [
                    ("Toán", "Thứ 2", "07:30", None, None, 15),
                    ("Lý", "Thứ 3", "09:00", None, None, 15),
                ],
                name="again.xlsx",
            )
        )
        self.assertTrue(again.ok)
        self.assertEqual(again.added, 1)
        self.assertEqual(again.unchanged, 1)
        self.assertEqual(len(self.rows()), 2)


class CrossSourceDuplicateTests(Phase3SafetyTestBase):
    def test_excel_row_matching_manual_is_skipped(self) -> None:
        self.add("Python", 1, "08:00", source="manual")
        stats = self.load(
            self.make_xlsx([("  python  ", "Thứ 3", "08:00", None, None, 15)])
        )
        self.assertTrue(stats.ok)
        self.assertEqual(stats.added, 0)
        self.assertEqual(stats.skipped_manual_duplicates, 1)
        rows = self.rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["source"], "manual")
        self.assertEqual(rows[0]["title"], "Python")

    def test_non_duplicate_excel_row_still_imported(self) -> None:
        self.add("Python", 1, "08:00", source="manual")
        stats = self.load(
            self.make_xlsx(
                [
                    ("Python", "Thứ 3", "08:00", None, None, 15),
                    ("Toán", "Thứ 2", "07:30", None, None, 15),
                ]
            )
        )
        self.assertEqual(stats.skipped_manual_duplicates, 1)
        self.assertEqual(stats.added, 1)
        self.assertEqual(len(self.rows()), 2)

    def test_legacy_excel_duplicate_of_manual_is_cleaned_up(self) -> None:
        self.add("Python", 1, "08:00", source="manual")
        # Mô phỏng DB cũ đã có bản ghi Excel trùng (trước khi có index).
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DROP INDEX IF EXISTS idx_events_unique_key")
            conn.execute(
                """INSERT INTO events
                   (title, kind, weekday, start_time, end_time, location,
                    remind_min, source)
                   VALUES ('Python', '', 1, '08:00', '', '', 15, 'excel')"""
            )
            conn.commit()
        self.assertEqual(len(self.rows()), 2)

        stats = self.load(
            self.make_xlsx([("Python", "Thứ 3", "08:00", None, None, 15)])
        )
        self.assertTrue(stats.ok)
        self.assertEqual(stats.skipped_manual_duplicates, 1)
        self.assertEqual(stats.removed, 1)
        rows = self.rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["source"], "manual")

        # Sau khi dọn bản ghi trùng, index phải tạo lại được.
        scheduler.init_db(self.db_path)
        with sqlite3.connect(self.db_path) as conn:
            index = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' "
                "AND name='idx_events_unique_key'"
            ).fetchone()
        self.assertIsNotNone(index)

    def test_legacy_null_source_row_is_protected(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DROP INDEX IF EXISTS idx_events_unique_key")
            conn.execute(
                """INSERT INTO events
                   (title, kind, weekday, start_time, end_time, location,
                    remind_min, source)
                   VALUES ('Python', '', 1, '08:00', '', '', 15, NULL)"""
            )
            conn.commit()

        stats = self.load(
            self.make_xlsx([("Python", "Thứ 3", "08:00", None, None, 15)])
        )
        self.assertTrue(stats.ok)
        self.assertEqual(stats.skipped_manual_duplicates, 1)
        self.assertEqual(len(self.rows()), 1)

    def test_legacy_duplicate_db_does_not_crash_init(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DROP INDEX IF EXISTS idx_events_unique_key")
            conn.execute(
                """INSERT INTO events
                   (title, kind, weekday, start_time, end_time, location,
                    remind_min, source)
                   VALUES ('A', '', 3, '07:00', '', '', 15, 'manual')"""
            )
            conn.execute(
                """INSERT INTO events
                   (title, kind, weekday, start_time, end_time, location,
                    remind_min, source)
                   VALUES ('A', '', 3, '07:00', '', '', 15, 'excel')"""
            )
            conn.commit()

        scheduler.init_db(self.db_path)  # Không được ném IntegrityError.
        self.assertEqual(len(self.rows()), 2)


class DuplicateWriteBlockTests(Phase3SafetyTestBase):
    def test_add_event_blocks_exact_duplicate(self) -> None:
        self.add("Toán", 0, "07:30")
        with self.assertRaises(ValueError):
            self.add("Toán", 0, "07:30")
        self.assertEqual(len(self.rows()), 1)

    def test_add_event_blocks_case_and_space_variant(self) -> None:
        self.add("Toán rời rạc", 0, "07:30")
        with self.assertRaises(ValueError):
            self.add("  toán   RỜI RẠC ", 0, "07:30")
        self.assertEqual(len(self.rows()), 1)

    def test_add_event_blocks_duplicate_across_source(self) -> None:
        self.add("Python", 1, "08:00", source="manual")
        with self.assertRaises(ValueError):
            self.add("Python", 1, "08:00", source="excel")
        self.assertEqual(len(self.rows()), 1)

    def test_different_time_or_weekday_still_allowed(self) -> None:
        self.add("Toán", 0, "07:30")
        self.add("Toán", 0, "09:00")
        self.add("Toán", 1, "07:30")
        self.assertEqual(len(self.rows()), 3)

    def test_db_index_blocks_direct_insert(self) -> None:
        self.add("Toán", 0, "07:30")
        with sqlite3.connect(self.db_path) as conn:
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    """INSERT INTO events
                       (title, kind, weekday, start_time, end_time, location,
                        remind_min, source)
                       VALUES ('Toán', '', 0, '07:30', '', '', 15, 'manual')"""
                )


class RegressionGuardTests(Phase3SafetyTestBase):
    def test_regular_sync_still_removes_stale_rows(self) -> None:
        first = self.make_xlsx(
            [
                ("Toán", "Thứ 2", "07:30", None, None, 15),
                ("Lý", "Thứ 3", "09:00", None, None, 15),
            ]
        )
        self.load(first)
        stats = self.load(
            self.make_xlsx(
                [("Toán", "Thứ 2", "07:30", None, None, 15)],
                name="second.xlsx",
            )
        )
        self.assertTrue(stats.ok)
        self.assertEqual(stats.removed, 1)
        self.assertEqual(len(self.rows()), 1)

    def test_manual_rows_never_removed_by_sync(self) -> None:
        self.add("Lịch tay", 0, "06:00", source="manual")
        self.load(self.make_xlsx([("Toán", "Thứ 2", "07:30", None, None, 15)]))
        stats = self.load(self.make_xlsx([], name="empty4.xlsx", sheet="Sheet1"))
        self.assertFalse(stats.ok)
        rows = self.rows()
        self.assertEqual(len(rows), 2)
        self.assertEqual(len([r for r in rows if r["source"] == "manual"]), 1)


if __name__ == "__main__":
    unittest.main()
