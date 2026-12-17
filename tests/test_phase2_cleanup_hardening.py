"""Hồi quy Đợt 2: retention ký ức, khóa ghi chat_history, parse timestamp, hộ chiếu.

Mọi test dùng DB/file trong thư mục tạm; không chạm ``data/`` thật.
Chạy: ``python -m unittest tests.test_phase2_cleanup_hardening -v``.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
import unittest
from datetime import datetime, timedelta
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from app import bootstrap
from app.proactive_mixin import ProactiveMixin
from core import config, db, history_cleanup, memory


class _TempDbCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = Path(tempfile.mkdtemp(prefix="berry_p2_cleanup_"))
        self.db_path = self._tmpdir / "berry.db"
        self._old_enabled = config.MEMORY_DB_ENABLED
        config.MEMORY_DB_ENABLED = True

    def tearDown(self) -> None:
        config.MEMORY_DB_ENABLED = self._old_enabled
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def _remember(self, content: str, *, kind: str, subject: str, pinned: bool = False) -> int:
        return memory.remember(
            content,
            kind=kind,
            subject=subject,
            source="explicit",
            pinned=pinned,
            db_path=self.db_path,
        )

    def _age(self, memory_id: int, days: int) -> None:
        stamp = (datetime.now() - timedelta(days=days)).isoformat(timespec="seconds")
        with db.write_transaction(self.db_path) as conn:
            conn.execute(
                "UPDATE memories SET updated_at = ? WHERE id = ?",
                (stamp, memory_id),
            )


class TestPruneExpiredMemories(_TempDbCase):
    """P2-1: chỉ ký ức tạm hết hạn bị vô hiệu hóa."""

    def test_prunes_only_expired_temporary(self) -> None:
        old_id = self._remember(
            "hôm nay mình thấy mệt", kind="temporary", subject="trang_thai_cu"
        )
        self._age(old_id, 120)
        recent_id = self._remember(
            "hôm nay mình vui", kind="temporary", subject="trang_thai_moi"
        )

        removed = memory.prune_old_memories(max_age_days=90, db_path=self.db_path)

        self.assertEqual(removed, 1)
        rows = memory.list_memories(db_path=self.db_path)
        self.assertEqual([row["id"] for row in rows], [recent_id])
        self.assertGreater(recent_id, 0)

    def test_keeps_pinned_temporary(self) -> None:
        pinned_id = self._remember(
            "hôm nay họp quan trọng",
            kind="temporary",
            subject="cuoc_hop",
            pinned=True,
        )
        self._age(pinned_id, 365)

        removed = memory.prune_old_memories(max_age_days=90, db_path=self.db_path)

        self.assertEqual(removed, 0)
        rows = memory.list_memories(db_path=self.db_path)
        self.assertEqual([row["id"] for row in rows], [pinned_id])
        self.assertEqual(int(rows[0]["pinned"]), 1)

    def test_keeps_stable_memory(self) -> None:
        stable_id = self._remember(
            "mình thích ăn phở", kind="preference", subject="so_thich:pho"
        )
        work_id = self._remember(
            "mình làm ở công ty FPT", kind="work", subject="cong_viec"
        )
        self._age(stable_id, 400)
        self._age(work_id, 400)

        removed = memory.prune_old_memories(max_age_days=90, db_path=self.db_path)

        self.assertEqual(removed, 0)
        active_ids = {row["id"] for row in memory.list_memories(db_path=self.db_path)}
        self.assertEqual(active_ids, {stable_id, work_id})

    def test_zero_retention_is_noop(self) -> None:
        old_id = self._remember(
            "hôm nay mình buồn", kind="temporary", subject="cam_xuc"
        )
        self._age(old_id, 1000)

        removed = memory.prune_old_memories(max_age_days=0, db_path=self.db_path)

        self.assertEqual(removed, 0)
        self.assertEqual(len(memory.list_memories(db_path=self.db_path)), 1)

    def test_background_cleanup_prunes_via_mixin(self) -> None:
        old_id = self._remember(
            "hôm nay mình mệt", kind="temporary", subject="trang_thai"
        )
        self._age(old_id, 200)

        class _Dummy(ProactiveMixin):
            def __init__(self) -> None:
                self.flushed = False

            def _flush_history_save(self, timeout_ms: int = 3000) -> None:
                self.flushed = True

        old_db = config.DB_PATH
        old_days = config.MEMORY_RETENTION_DAYS
        try:
            config.DB_PATH = self.db_path
            config.MEMORY_RETENTION_DAYS = 90
            dummy = _Dummy()
            dummy._prepare_background_cleanup()
        finally:
            config.DB_PATH = old_db
            config.MEMORY_RETENTION_DAYS = old_days

        self.assertTrue(dummy.flushed)
        self.assertEqual(memory.list_memories(db_path=self.db_path), [])


class TestHistoryJsonSharedLock(unittest.TestCase):
    """P2-2: purge JSON và save_json dùng chung một khóa ghi."""

    def setUp(self) -> None:
        self._tmpdir = Path(tempfile.mkdtemp(prefix="berry_p2_lock_"))
        self.history_path = self._tmpdir / "chat_history.json"
        self.config_path = self._tmpdir / "berry_config.json"
        self._old_history = config.HISTORY_PATH
        self._old_config = config.CONFIG_PATH
        config.HISTORY_PATH = self.history_path
        config.CONFIG_PATH = self.config_path

    def tearDown(self) -> None:
        config.HISTORY_PATH = self._old_history
        config.CONFIG_PATH = self._old_config
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def test_history_path_gets_shared_lock(self) -> None:
        self.assertIs(
            history_cleanup.json_history_lock(self.history_path),
            history_cleanup._JSON_WRITE_LOCK,
        )
        self.assertIsNot(
            history_cleanup.json_history_lock(self.config_path),
            history_cleanup._JSON_WRITE_LOCK,
        )

    def test_save_json_waits_for_history_lock(self) -> None:
        done = threading.Event()
        lock = history_cleanup._JSON_WRITE_LOCK

        def _write() -> None:
            bootstrap.save_json(self.history_path, [{"role": "user", "content": "mới"}])
            done.set()

        lock.acquire()
        try:
            worker = threading.Thread(target=_write, daemon=True)
            worker.start()
            self.assertFalse(done.wait(0.3), "save_json phải chờ khóa lịch sử")
        finally:
            lock.release()

        self.assertTrue(done.wait(3.0))
        self.assertIn("mới", self.history_path.read_text(encoding="utf-8"))

    def test_purge_json_waits_for_history_lock(self) -> None:
        old_stamp = (datetime.now() - timedelta(days=90)).isoformat(timespec="seconds")
        self.history_path.write_text(
            '[{"role": "user", "content": "cũ", "timestamp": "%s"}]' % old_stamp,
            encoding="utf-8",
        )
        result: list[int] = []
        done = threading.Event()
        lock = history_cleanup._JSON_WRITE_LOCK

        def _purge() -> None:
            result.append(history_cleanup._purge_json_history(self.history_path, 30))
            done.set()

        lock.acquire()
        try:
            worker = threading.Thread(target=_purge, daemon=True)
            worker.start()
            self.assertFalse(done.wait(0.3), "_purge_json_history phải chờ khóa")
        finally:
            lock.release()

        self.assertTrue(done.wait(3.0))
        self.assertEqual(result, [1])
        self.assertEqual(self.history_path.read_text(encoding="utf-8").strip(), "[]")

    def test_config_write_not_blocked_by_history_lock(self) -> None:
        done = threading.Event()
        lock = history_cleanup._JSON_WRITE_LOCK

        def _write_config() -> None:
            bootstrap.save_json(self.config_path, {"ok": True})
            done.set()

        lock.acquire()
        try:
            worker = threading.Thread(target=_write_config, daemon=True)
            worker.start()
            self.assertTrue(done.wait(1.5), "ghi config không được chờ khóa lịch sử")
        finally:
            lock.release()


class TestParseTimeHardening(unittest.TestCase):
    """P2-3: không hiểu nhầm YYYYMMDD thành epoch 1970."""

    def test_compact_date_string(self) -> None:
        self.assertEqual(
            history_cleanup._parse_time("20240101"), datetime(2024, 1, 1)
        )

    def test_compact_date_int(self) -> None:
        self.assertEqual(
            history_cleanup._parse_time(20240101), datetime(2024, 1, 1)
        )

    def test_compact_datetime_string(self) -> None:
        self.assertEqual(
            history_cleanup._parse_time("20240101123045"),
            datetime(2024, 1, 1, 12, 30, 45),
        )

    def test_epoch_seconds_still_works(self) -> None:
        self.assertEqual(
            history_cleanup._parse_time(1700000000),
            datetime.fromtimestamp(1700000000),
        )
        self.assertEqual(
            history_cleanup._parse_time("1700000000"),
            datetime.fromtimestamp(1700000000),
        )

    def test_epoch_milliseconds_supported(self) -> None:
        self.assertEqual(
            history_cleanup._parse_time("1712345678000"),
            datetime.fromtimestamp(1712345678),
        )

    def test_out_of_range_numbers_rejected(self) -> None:
        self.assertIsNone(history_cleanup._parse_time("99999999"))
        self.assertIsNone(history_cleanup._parse_time("0"))
        self.assertIsNone(history_cleanup._parse_time(123))

    def test_invalid_text_rejected(self) -> None:
        self.assertIsNone(history_cleanup._parse_time("not-a-date"))
        self.assertIsNone(history_cleanup._parse_time(""))

    def test_timezone_is_normalized_to_naive(self) -> None:
        parsed = history_cleanup._parse_time("2024-01-01T10:00:00+07:00")
        self.assertIsNotNone(parsed)
        self.assertIsNone(parsed.tzinfo)
        self.assertEqual(parsed.year, 2024)

    def test_purge_list_handles_compact_date(self) -> None:
        history = [
            {"role": "user", "content": "cũ", "timestamp": "20240101"},
            {"role": "assistant", "content": "không rõ tuổi"},
        ]
        kept, removed = history_cleanup.purge_history_list(
            history, now=datetime(2026, 1, 1), days=30
        )
        self.assertEqual(removed, 1)
        self.assertEqual([item["content"] for item in kept], ["không rõ tuổi"])


class TestPurgeUsesDbPath(unittest.TestCase):
    """P2-5: purge_expired_history phải dọn đúng DB được truyền vào."""

    def setUp(self) -> None:
        self._tmpdir = Path(tempfile.mkdtemp(prefix="berry_p2_dbp_"))
        self.db_target = self._tmpdir / "target.db"
        self.db_other = self._tmpdir / "other.db"
        self._old_db = config.DB_PATH
        old_stamp = (datetime.now() - timedelta(days=90)).isoformat(timespec="seconds")
        self._seed(self.db_target, old_stamp)
        self._seed(self.db_other, old_stamp)

    def tearDown(self) -> None:
        config.DB_PATH = self._old_db
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    @staticmethod
    def _seed(path: Path, created_at: str) -> None:
        with db.write_transaction(path) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS proactive_history ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL)"
            )
            conn.execute(
                "INSERT INTO proactive_history(created_at) VALUES (?)",
                (created_at,),
            )

    def _count(self, path: Path) -> int:
        with db.managed_connection(path) as conn:
            return int(
                conn.execute("SELECT COUNT(*) FROM proactive_history").fetchone()[0]
            )

    def test_purges_given_db_only(self) -> None:
        config.DB_PATH = self.db_other

        result = history_cleanup.purge_expired_history(
            days=30, force=True, purge_json=False, db_path=self.db_target
        )

        self.assertFalse(result.get("skipped"))
        self.assertEqual(result.get("db_removed"), 1)
        self.assertEqual(self._count(self.db_target), 0)
        self.assertEqual(self._count(self.db_other), 1)


class TestPassportPatternRefinement(unittest.TestCase):
    """Tinh chỉnh P1-2: hộ chiếu 1-2 chữ cái đầu + 7-9 số."""

    def test_blocks_one_letter_passport(self) -> None:
        self.assertTrue(
            memory.is_sensitive_content("hộ chiếu của mình là B1234567")
        )

    def test_blocks_two_letter_passport(self) -> None:
        self.assertTrue(
            memory.is_sensitive_content("hộ chiếu của mình là AB1234567")
        )

    def test_blocks_digits_only_passport(self) -> None:
        self.assertTrue(
            memory.is_sensitive_content("passport number: 123456789")
        )

    def test_does_not_block_order_code_without_keyword(self) -> None:
        self.assertFalse(
            memory.is_sensitive_content("mã đơn hàng của mình là AB1234567")
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
