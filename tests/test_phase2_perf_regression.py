"""Regression tests for Phase 2 optimizations: ChatWindow, Prompt/LLM, SQLite & Memory."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtWidgets import QApplication

from core import config, db, llm, memory, scheduler
from face import chat_window as cw_mod


class TestPhase2PerfRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([sys.argv[0]])

    def test_1_chat_window_sliding_window_incremental_no_duplicates_no_loss(self) -> None:
        """Adding messages past PAGE_STEP must create only 1 widget/msg, preserve order & Vietnamese."""
        created = {"n": 0}
        orig_init = cw_mod._MessageRowWidget.__init__

        def counted_init(self_row, *a, **kw):
            created["n"] += 1
            return orig_init(self_row, *a, **kw)

        cw_mod._MessageRowWidget.__init__ = counted_init
        cw = cw_mod.ChatWindow(parent=None)
        try:
            cw.show()
            self.app.processEvents()
            hist = [
                {
                    "role": "user" if i % 2 == 0 else "assistant",
                    "content": f"Tin nhắn tiếng Việt có dấu số {i}: cà phê sữa đá buổi sáng.",
                    "ts": datetime.now().isoformat(),
                }
                for i in range(40)
            ]
            cw.set_history(hist)
            self.app.processEvents()
            initial_rows = list(cw._view._message_rows)
            self.assertEqual(len(initial_rows), cw.PAGE_STEP)

            for k in range(5):
                created["n"] = 0
                new_text = f"Tin nhắn mới tiếng Việt #{k} rất dài " + ("nội dung chi tiết " * 12)
                hist.append(
                    {
                        "role": "user" if k % 2 == 0 else "assistant",
                        "content": new_text,
                        "ts": datetime.now().isoformat(),
                    }
                )
                cw.set_history(hist)
                self.app.processEvents()
                self.assertEqual(created["n"], 1, f"Expected 1 widget created, got {created['n']}")
                self.assertEqual(len(cw._view._message_rows), cw.PAGE_STEP)
                plain = cw._view.toPlainText()
                self.assertEqual(plain.count(f"Tin nhắn mới tiếng Việt #{k}"), 1)

            cw.begin_stream()
            cw.append_stream("Xin chào ")
            cw.append_stream("bạn Minh nhé!")
            self.assertIn("Xin chào bạn Minh nhé!", cw._view.toPlainText())
            cw.complete_stream()
        finally:
            cw_mod._MessageRowWidget.__init__ = orig_init
            cw.close()

    def test_2_prompt_budget_bounded_and_preserves_personality_and_memory(self) -> None:
        """Prompt must stay well below num_ctx=4096 even after 30 turns and keep personality + memory."""
        long_hist = []
        for i in range(30):
            long_hist.append(
                {"role": "user", "content": f"Lượt {i}: Mình đang kể về chuyến đi du lịch Đà Lạt rất vui và mát mẻ."}
            )
            long_hist.append(
                {"role": "assistant", "content": f"[vui] Nghe thích quá ở lượt {i}! Đà Lạt mùa này mát mẻ cực kỳ luôn."}
            )

        msgs = llm.build_messages(long_hist, "Hôm nay mình hơi mệt một chút.", num_predict=120)
        total_tok = llm.total_message_tokens(msgs)
        self.assertLess(total_tok, 2400, f"Prompt should stay compact, got {total_tok} tokens")
        self.assertLess(total_tok, config.LLM_NUM_CTX - 120 - config.LLM_TOKEN_SAFETY_MARGIN)
        self.assertTrue(msgs[0]["content"].startswith(llm.SYSTEM_PROMPT))
        self.assertEqual(config.MODEL, "qwen3.5:2b-q4_K_M")
        self.assertEqual(config.LLM_NUM_CTX, 4096)

    def test_3_sqlite_memory_cache_invalidation_and_integrity(self) -> None:
        """list_memories/list_active_tasks cache must invalidate immediately on write and preserve DB integrity."""
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test_phase2.db"
            scheduler.init_db(db_path)
            memory.init_memory_db(db_path)

            self.assertEqual(memory.list_active_tasks(db_path=db_path), [])

            res = memory.remember("Mua bàn phím cơ cuối tuần", kind="task", db_path=db_path)
            self.assertTrue(bool(res))
            tasks = memory.list_active_tasks(db_path=db_path)
            self.assertEqual(len(tasks), 1)
            self.assertIn("bàn phím cơ", tasks[0]["content"])

            ok_del = memory.delete_memory_by_id(tasks[0]["id"], force=True, db_path=db_path)
            self.assertTrue(ok_del)
            self.assertEqual(memory.list_active_tasks(db_path=db_path), [])

            evs = scheduler.today_events(db_path=db_path)
            self.assertIsInstance(evs, list)

            ok_int, errs = db.check_integrity(db_path)
            self.assertTrue(ok_int, f"Integrity check failed: {errs}")

    def test_4_history_save_worker_ordering_single_writer_and_close_flush(self) -> None:
        """_HistorySaveWorker must serialize writes (single writer), preserve order, and flush on stop."""
        import json
        import threading
        import time
        from app.bootstrap import _HistorySaveWorker, save_json

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "chat_history.json"
            active_writers = {"n": 0, "max_concurrent": 0}
            lock = threading.Lock()
            written_lengths: list[int] = []

            def monitored_writer(p: Path, data: object) -> None:
                with lock:
                    active_writers["n"] += 1
                    active_writers["max_concurrent"] = max(
                        active_writers["max_concurrent"], active_writers["n"]
                    )
                try:
                    time.sleep(0.01)
                    save_json(p, data)
                    with lock:
                        written_lengths.append(len(data))
                finally:
                    with lock:
                        active_writers["n"] -= 1

            worker = _HistorySaveWorker()
            hist: list[dict] = []
            for i in range(1, 16):
                hist.append({"role": "user", "content": f"Tin nhắn {i}"})
                worker.schedule(target, hist, writer=monitored_writer)

            worker.flush_and_stop(3000)

            self.assertEqual(active_writers["max_concurrent"], 1, "Must never run 2 writers concurrently")
            self.assertEqual(written_lengths, sorted(written_lengths))
            saved = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(len(saved), 15)
            self.assertEqual(saved[-1]["content"], "Tin nhắn 15")

    def test_5_sqlite_synchronous_full_and_memory_cache_multithread_consistency(self) -> None:
        """Verify WAL + synchronous=FULL, forget(subject=...) invalidation, and multithread cache safety."""
        import threading

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test_cache_mt.db"
            memory.init_memory_db(db_path)

            with db.managed_connection(db_path, read_only=False) as conn:
                jmode = str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
                sync_val = int(conn.execute("PRAGMA synchronous").fetchone()[0])
                self.assertEqual(jmode, "wal")
                self.assertEqual(sync_val, 2, "Expected PRAGMA synchronous = FULL (2)")

            mid = memory.remember("Tên mình là An", kind="identity_name", subject="name", db_path=db_path)
            self.assertTrue(mid > 0)
            self.assertEqual(len(memory.list_memories(db_path=db_path)), 1)
            self.assertTrue(len(memory.recall_memories("tên mình là gì", db_path=db_path)) >= 1)

            forgotten = memory.forget(subject="name", db_path=db_path)
            self.assertEqual(forgotten, 1)
            self.assertEqual(memory.list_memories(db_path=db_path), [])
            self.assertEqual(memory.recall_memories("tên mình là gì", db_path=db_path), [])

            mid2 = memory.remember("Mình thích trà xanh", kind="preference", db_path=db_path)
            self.assertEqual(memory.list_memories(db_path=db_path)[0]["content"], "Mình thích trà xanh")
            self.assertTrue(memory.update_memory(mid2, "Mình thích cà phê đen", db_path=db_path))
            self.assertEqual(memory.list_memories(db_path=db_path)[0]["content"], "Mình thích cà phê đen")

            stop_ev = threading.Event()
            errors: list[BaseException] = []
            err_lock = threading.Lock()

            def reader():
                try:
                    while not stop_ev.is_set():
                        memory.list_memories(db_path=db_path)
                        memory.recall_memories("cà phê chủ đề", db_path=db_path)
                except BaseException as exc:
                    with err_lock:
                        errors.append(exc)

            def writer(wid: int):
                try:
                    for i in range(12):
                        rid = memory.remember(
                            f"Ký ức luồng {wid} mục {i} về cà phê",
                            kind="fact",
                            db_path=db_path,
                        )
                        if i % 2 == 0 and rid > 0:
                            memory.delete_memory_by_id(rid, force=True, db_path=db_path)
                except BaseException as exc:
                    with err_lock:
                        errors.append(exc)

            readers = [threading.Thread(target=reader, daemon=True) for _ in range(3)]
            writers = [threading.Thread(target=writer, args=(w,), daemon=True) for w in range(2)]
            for t in readers + writers:
                t.start()
            for t in writers:
                t.join(timeout=15.0)
                self.assertFalse(t.is_alive())
            stop_ev.set()
            for t in readers:
                t.join(timeout=5.0)
                self.assertFalse(t.is_alive())

            self.assertEqual(errors, [])

            final_id = memory.remember("Ký ức chốt cuối cùng không được cũ", kind="task", db_path=db_path)
            self.assertTrue(final_id > 0)
            tasks_now = memory.list_active_tasks(db_path=db_path)
            self.assertTrue(any(t["id"] == final_id for t in tasks_now))

            ok_int, errs = db.check_integrity(db_path)
            self.assertTrue(ok_int, f"Integrity check failed after concurrent stress: {errs}")


if __name__ == "__main__":
    unittest.main()
