"""Kiểm thử ổn định cho Qt teardown, SQLite concurrency, restore và cache invalidation.

Bao phủ:
- STAB-SQL-01: db.restore_db() in-place từ backup v2 tự động xóa cache _INIT_DONE/_RECALL_CACHE
  và tự migrate lại sang v3 khi đọc.
- STAB-SQL-02: Khởi tạo và đọc/ghi đa luồng đồng thời (8 threads) trên DB mới không lỗi lock/DDL.
- Multi-process / external DB replacement với schema cũ hơn tự phục hồi an toàn.
- Transaction rollback không làm hỏng dữ liệu hoặc để lại cache sai.
- STAB-QT-01: Đóng BerryWindow ngay trước processEvents() không kích hoạt _HistoryCleanupWorker
  sau khi đóng và không rò rỉ timer/thread.
"""

from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from core import config, db, memory  # noqa: E402


def _create_legacy_v2_db(path: Path, content: str) -> None:
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(
            """
            CREATE TABLE memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT DEFAULT 'fact',
                subject TEXT DEFAULT '',
                content TEXT NOT NULL,
                content_norm TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                source TEXT DEFAULT 'explicit',
                confidence REAL DEFAULT 1.0,
                active INTEGER DEFAULT 1,
                pinned INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        conn.execute(
            "INSERT INTO memories(kind, subject, content, content_norm, created_at, updated_at) "
            "VALUES ('preference', 'so_thich:tra', ?, ?, '2026-01-01T10:00:00', '2026-01-01T10:00:00')",
            (content, content.casefold()),
        )
        conn.execute("PRAGMA user_version = 2")
        conn.commit()
    finally:
        conn.close()


class SQLiteConcurrencyAndRestoreTests(unittest.TestCase):
    def test_multithread_concurrent_init_read_write(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "concurrent.db"
            errors: list[Exception] = []
            barrier = threading.Barrier(8)

            def worker(idx: int) -> None:
                try:
                    barrier.wait(timeout=5.0)
                    memory.init_memory_db(db_path)
                    mid = memory.remember(
                        f"Mình thích môn học số {idx}",
                        kind="preference",
                        subject=f"mon_hoc_{idx}",
                        db_path=db_path,
                    )
                    self.assertGreater(mid, 0)
                    _ = memory.list_memories(db_path=db_path)
                    _ = memory.recall_memories(f"mon hoc {idx}", db_path=db_path)
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=15.0)

            self.assertEqual(errors, [])
            rows = memory.list_memories(db_path=db_path)
            self.assertEqual(len(rows), 8)

    def test_restore_v2_backup_inplace_invalidates_init_and_recall_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "live.db"
            backup_v2 = Path(td) / "legacy_v2.db"
            _create_legacy_v2_db(backup_v2, "Mình thích trà sen cổ điển")

            memory.remember("Mình thích cà phê đen", kind="preference", db_path=db_path)
            warm = memory.recall_memories("cà phê", db_path=db_path)
            self.assertEqual(len(warm), 1)

            self.assertTrue(db.restore_db(backup_v2, db_path))

            rows = memory.list_memories(db_path=db_path)
            self.assertEqual(len(rows), 1)
            self.assertIn("trà sen", rows[0]["content"])
            self.assertEqual(rows[0]["tier"], "preference")
            recalled_old = memory.recall_memories("cà phê", db_path=db_path)
            self.assertEqual(recalled_old, [])

    def test_external_db_replacement_recovers_on_read(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "ext.db"
            memory.remember("Dự án Berry", kind="project", db_path=db_path)
            self.assertEqual(len(memory.list_memories(db_path=db_path)), 1)

            tmp_v2 = Path(td) / "ext_v2.db"
            _create_legacy_v2_db(tmp_v2, "Mình thích trà ô long")
            src = sqlite3.connect(str(tmp_v2))
            dst = sqlite3.connect(str(db_path))
            try:
                src.backup(dst)
                dst.commit()
            finally:
                dst.close()
                src.close()

            rows = memory.list_memories(db_path=db_path)
            self.assertEqual(len(rows), 1)
            self.assertIn("ô long", rows[0]["content"])

    def test_transaction_rollback_preserves_consistency(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "rollback.db"
            memory.remember("Mình ở Hà Nội", kind="location", db_path=db_path)
            with self.assertRaises(RuntimeError):
                with db.write_transaction(db_path) as conn:
                    conn.execute("UPDATE memories SET content = 'Bị hỏng' WHERE active = 1")
                    raise RuntimeError("Simulated crash before commit")
            rows = memory.list_memories(db_path=db_path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["content"], "Mình ở Hà Nội")


class QtTeardownStabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([sys.argv[0]])
        cls.app.setQuitOnLastWindowClosed(False)

    def test_immediate_close_does_not_spawn_history_cleanup_worker(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            orig = {
                "DB_PATH": config.DB_PATH,
                "HISTORY_PATH": config.HISTORY_PATH,
                "CONFIG_PATH": config.CONFIG_PATH,
                "GREET_MARKER": config.GREET_MARKER,
            }
            config.DB_PATH = base / "qt_close.db"
            config.HISTORY_PATH = base / "history.json"
            config.CONFIG_PATH = base / "config.json"
            config.GREET_MARKER = base / "greet"
            try:
                import berry_app

                orig_prewarm = berry_app.prewarm_async
                orig_save = berry_app.save_json
                berry_app.prewarm_async = lambda *a, **k: None
                berry_app.save_json = lambda *a, **k: None
                try:
                    win = berry_app.BerryWindow({}, [])
                    win._no_persist = True
                    win._voice_enabled = False
                    win.close()
                    self.app.processEvents()
                    self.assertIsNone(win._history_cleanup_worker)
                finally:
                    berry_app.prewarm_async = orig_prewarm
                    berry_app.save_json = orig_save
            finally:
                for k, v in orig.items():
                    setattr(config, k, v)

    def test_qthread_workers_do_not_shadow_finished_signal_or_crash_on_delete_later(self) -> None:
        """P7-CRASH-01: _HistoryCleanupWorker và _ProactiveDialogueWorker không che QThread.finished."""
        import time
        from unittest.mock import patch
        from PySide6.QtWidgets import QWidget
        from app import bootstrap

        self.assertNotIn("finished", bootstrap._HistoryCleanupWorker.__dict__)
        self.assertNotIn("finished", bootstrap._ProactiveDialogueWorker.__dict__)
        self.assertIn("result_ready", bootstrap._HistoryCleanupWorker.__dict__)
        self.assertIn("result_ready", bootstrap._ProactiveDialogueWorker.__dict__)

        owner = QWidget()
        try:
            with patch.object(
                bootstrap.history_cleanup,
                "purge_expired_history",
                return_value={"skipped": True, "reason": "test"},
            ):
                for _ in range(10):
                    w = bootstrap._HistoryCleanupWorker(owner)
                    got_result = []
                    got_finished = []
                    w.result_ready.connect(lambda res, g=got_result: g.append(res))
                    w.finished.connect(lambda g=got_finished: g.append(True))
                    w.finished.connect(w.deleteLater)
                    w.start()
                    deadline = time.monotonic() + 3.0
                    while not (got_result and got_finished) and time.monotonic() < deadline:
                        self.app.processEvents()
                        time.sleep(0.005)
                    self.app.processEvents()
                    self.assertEqual(len(got_result), 1)
                    self.assertEqual(len(got_finished), 1)
        finally:
            owner.close()
            owner.deleteLater()
            self.app.processEvents()

    def test_ollama_localhost_bypasses_proxy_and_preserves_cache_and_timeout(self) -> None:
        """P8-OLLAMA-01: localhost Ollama client dùng trust_env=False, giữ timeout và cache."""
        from unittest.mock import patch
        from core import dialogue, llm

        self.assertTrue(llm._is_local_ollama_host(""))
        self.assertTrue(llm._is_local_ollama_host("http://127.0.0.1:11434"))
        self.assertTrue(llm._is_local_ollama_host("http://localhost:11434"))
        self.assertFalse(llm._is_local_ollama_host("https://remote-ollama.example.com:11434"))

        calls: list[dict] = []

        class FakeOllamaMod:
            class Client:
                def __init__(self, **kwargs):
                    self.kwargs = kwargs
                    calls.append(kwargs)

        with patch.dict(os.environ, {"OLLAMA_HOST": "http://127.0.0.1:11434"}, clear=False):
            c = llm._create_ollama_client(FakeOllamaMod, 42.0)
            self.assertEqual(c.kwargs, {"timeout": 42.0, "trust_env": False})

        with patch.dict(os.environ, {"OLLAMA_HOST": "https://remote-ollama.example.com:11434"}, clear=False):
            c_remote = llm._create_ollama_client(FakeOllamaMod, 42.0)
            self.assertEqual(c_remote.kwargs, {"timeout": 42.0})

        if dialogue.OLLAMA_OK:
            dc1 = dialogue._get_dialogue_client(12.5)
            dc2 = dialogue._get_dialogue_client(12.5)
            self.assertIs(dc1, dc2)
            self.assertFalse(getattr(dc1._client, "_trust_env", True))

    def test_cancel_proactive_speech_does_not_block_gui_thread(self) -> None:
        """Đợt T2: _cancel_proactive_speech không chặn GUI thread 1,000ms khi worker đang bận."""
        import time
        from PySide6.QtCore import QThread
        from app.proactive_mixin import ProactiveMixin

        release = threading.Event()

        class _SlowWorker(QThread):
            def run(self) -> None:
                release.wait(2.0)

        class _Dummy(ProactiveMixin):
            def __init__(self) -> None:
                self._proactive_gen = 0
                self._proactive_dialogue_pending = True
                self._proactive_dialogue_worker = None
                self._proactive_speech_active = False
                self._retired_workers: list = []

            def _retire_worker(self, worker=None) -> None:
                w = worker or self._retired_workers[0] if self._retired_workers else None
                if w in self._retired_workers:
                    self._retired_workers.remove(w)

        w = _SlowWorker()
        dummy = _Dummy()
        dummy._proactive_dialogue_worker = w
        w.start()
        try:
            t0 = time.perf_counter()
            dummy._cancel_proactive_speech()
            elapsed = time.perf_counter() - t0
            self.assertLess(elapsed, 0.25, f"Expected non-blocking cancel, took {elapsed:.3f}s")
            self.assertIn(w, dummy._retired_workers)
            self.assertIsNone(dummy._proactive_dialogue_worker)
        finally:
            release.set()
            w.wait(2000)
            self.app.processEvents()

    def test_async_excel_load_starts_scheduler_and_reports_guard_warning(self) -> None:
        """Đợt T2: nạp Excel bất đồng bộ vẫn khởi động ReminderWorker và hiện cảnh báo khi stats.ok=False."""
        import time
        from unittest.mock import patch
        from core import scheduler

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            fake_xlsx = base / "lich.xlsx"
            fake_xlsx.write_bytes(b"placeholder")
            orig = {
                "DB_PATH": config.DB_PATH,
                "HISTORY_PATH": config.HISTORY_PATH,
                "CONFIG_PATH": config.CONFIG_PATH,
                "GREET_MARKER": config.GREET_MARKER,
                "EXCEL_PATH": config.EXCEL_PATH,
            }
            config.DB_PATH = base / "qt_excel.db"
            config.HISTORY_PATH = base / "history.json"
            config.CONFIG_PATH = base / "config.json"
            config.GREET_MARKER = base / "greet"
            config.EXCEL_PATH = fake_xlsx
            try:
                import berry_app

                self.assertNotIn("finished", berry_app._ExcelLoadWorker.__dict__)
                self.assertIn("result_ready", berry_app._ExcelLoadWorker.__dict__)

                guard_stats = scheduler.ExcelImportStats(
                    ok=False, error="Không tìm thấy dòng lịch hợp lệ"
                )
                with patch.object(berry_app, "prewarm_async", lambda *a, **k: None), \
                     patch.object(berry_app, "save_json", lambda *a, **k: None), \
                     patch.object(scheduler, "load_excel", return_value=guard_stats):
                    win = berry_app.BerryWindow({}, [])
                    win._no_persist = True
                    win._voice_enabled = False
                    notices: list[str] = []
                    orig_notice = win._chat_window.append_system_notice
                    win._chat_window.append_system_notice = lambda msg: (
                        notices.append(msg),
                        orig_notice(msg),
                    )
                    try:
                        deadline = time.monotonic() + 3.0
                        while (
                            (win._excel_load_worker is not None or not win._scheduler.isRunning())
                            and time.monotonic() < deadline
                        ):
                            self.app.processEvents()
                            time.sleep(0.01)
                        self.app.processEvents()
                        self.assertTrue(
                            win._scheduler.isRunning(),
                            "ReminderWorker must start after async Excel load completes",
                        )
                        cards_html = "".join(win._chat_window._cards_html)
                        self.assertIn("Lịch Excel chưa được cập nhật", cards_html)
                    finally:
                        win.close()
                        self.app.processEvents()
            finally:
                for k, v in orig.items():
                    setattr(config, k, v)

    def test_second_instance_wakes_existing_single_instance(self) -> None:
        """Instance thứ 2 gặp khóa single-instance phải đánh thức instance 1 hiện cửa sổ lên trước."""
        import socket
        from app import bootstrap

        # Tìm một cổng tạm trống để không đụng port 52731 thật.
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.bind(("127.0.0.1", 0))
        test_port = probe.getsockname()[1]
        probe.close()

        orig_port = config.LOCK_PORT
        orig_sock = bootstrap._lock_sock
        woke = threading.Event()
        try:
            config.LOCK_PORT = test_port
            bootstrap._lock_sock = None

            self.assertTrue(bootstrap.acquire_single_instance())
            bootstrap.start_instance_wakeup_listener(woke.set)

            # Instance thứ 2 không lấy được khóa nhưng phải đánh thức instance 1.
            self.assertFalse(bootstrap.acquire_single_instance())
            self.assertTrue(
                woke.wait(timeout=2.0),
                "Second instance must wake up existing instance instead of exiting silently",
            )
        finally:
            bootstrap.release_single_instance()
            config.LOCK_PORT = orig_port
            bootstrap._lock_sock = orig_sock


if __name__ == "__main__":
    unittest.main()
