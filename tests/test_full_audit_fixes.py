#!/usr/bin/env python3
"""Kiểm thử hồi quy cho các lỗi phát hiện trong Full Project Audit (date boundary & ACL script)."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from core import db, scheduler


class SchedulerMidnightBoundaryTests(unittest.TestCase):
    """AUDIT-SCHED-01: Xử lý đúng ranh giới nửa đêm (23:55 -> 00:05 và 23:45 -> 00:10)."""

    def setUp(self) -> None:
        self._tmpdir = Path(tempfile.mkdtemp(prefix="berry_midnight_"))
        self._db = self._tmpdir / "sched.db"
        scheduler.init_db(self._db)

    def tearDown(self) -> None:
        for p in self._tmpdir.glob("*"):
            try:
                p.unlink()
            except OSError:
                pass
        try:
            self._tmpdir.rmdir()
        except OSError:
            pass

    def test_pre_reminder_crosses_midnight(self) -> None:
        ev_id = scheduler.add_event("Backup đêm", 1, "00:05", remind_min=15, db_path=self._db)
        emitted: list[str] = []
        w = scheduler.ReminderWorker(db_path=self._db)
        w.check(now=datetime(2026, 12, 7, 23, 55), emit=emitted.append)
        w.check(now=datetime(2026, 12, 8, 0, 2), emit=emitted.append)
        self.assertEqual(len(emitted), 1)
        self.assertIn("Sắp đến giờ", emitted[0])
        self.assertTrue(db.reminder_was_sent(ev_id, "2026-12-08", db_path=self._db))

    def test_catch_up_crosses_midnight(self) -> None:
        ev_id = scheduler.add_event("Uống thuốc tối", 0, "23:45", remind_min=10, db_path=self._db)
        emitted: list[str] = []
        w = scheduler.ReminderWorker(db_path=self._db)
        w.check(now=datetime(2026, 12, 8, 0, 10), emit=emitted.append)
        w.check(now=datetime(2026, 12, 8, 0, 15), emit=emitted.append)
        self.assertEqual(len(emitted), 1)
        self.assertIn("đã bắt đầu", emitted[0])
        self.assertTrue(db.reminder_was_sent(ev_id, "2026-12-07", db_path=self._db))


class AclScriptSafetyTests(unittest.TestCase):
    """AUDIT-ACL-01: Script ACL giữ user hiện tại + SYSTEM + Administrators và hỗ trợ backup/restore."""

    def test_acl_script_keeps_admins_and_supports_backup_restore(self) -> None:
        content = (ROOT / "tools" / "secure_data_acl.ps1").read_text(encoding="utf-8")
        self.assertIn("BUILTIN\\Administrators", content)
        self.assertIn("NT AUTHORITY\\SYSTEM", content)
        self.assertIn("/save", content)
        self.assertIn("RestoreBackup", content)
        self.assertIn("RestoreInherited", content)
        self.assertIn("GetPathRoot", content)


if __name__ == "__main__":
    unittest.main(verbosity=2)
