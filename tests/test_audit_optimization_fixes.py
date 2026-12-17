"""Kiểm thử hồi quy cho các lỗi và tối ưu trong Full Project Audit & Remediation.

Bao phủ:
- AUDIT-OPT-01: init_memory_db() không mở write_transaction lặp lại trên mỗi lần đọc,
  nhưng vẫn tự khởi tạo lại nếu file DB bị xóa và tạo mới cùng đường dẫn.
- AUDIT-MEM-01 / AUDIT-BUG-01: VoiceEngine.shutdown() giải phóng lip-sync callback
  tránh rò rỉ tham chiếu và không xóa nhầm callback của instance mới.
- AUDIT-AI-01: build_context_hints() duy trì ngữ cảnh nhiều lượt và tự reset khi
  history rỗng.
- AUDIT-UI-01 / AUDIT-UI-02: BerryWindow.close() đặt _closing=True sớm, dừng
  _stream_flush_timer và chặn singleShot/reset sau khi đóng.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from core import config, db, llm, memory, tts  # noqa: E402
from core.voice_engine import VoiceEngine  # noqa: E402


class AuditOptimizationFixesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([sys.argv[0]])
        cls.app.setQuitOnLastWindowClosed(False)

    def test_audit_opt_01_init_memory_db_skips_redundant_write_tx(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "opt_mem.db"
            memory.remember("Mình thích Python", kind="preference", db_path=db_path)

            with mock.patch.object(db, "write_transaction", wraps=db.write_transaction) as spy_tx:
                rows = memory.list_memories(db_path=db_path)
                self.assertEqual(len(rows), 1)
                recalled = memory.recall_memories("Python", db_path=db_path)
                self.assertEqual(len(recalled), 1)
                self.assertEqual(spy_tx.call_count, 0)

            db_path.unlink()
            new_id = memory.remember("Mình ở Hà Nội", kind="location", db_path=db_path)
            self.assertGreater(new_id, 0)

    def test_audit_mem_01_voice_engine_shutdown_releases_lip_sync_callback(self) -> None:
        ve1 = VoiceEngine()
        self.assertEqual(tts._LIP_SYNC_CALLBACK, ve1._on_audio_level)
        ve1.shutdown()
        self.assertIsNone(tts._LIP_SYNC_CALLBACK)

        ve2 = VoiceEngine()
        ve3 = VoiceEngine()
        self.assertEqual(tts._LIP_SYNC_CALLBACK, ve3._on_audio_level)
        ve2.shutdown()
        self.assertEqual(tts._LIP_SYNC_CALLBACK, ve3._on_audio_level)
        ve3.shutdown()
        self.assertIsNone(tts._LIP_SYNC_CALLBACK)

    def test_audit_ai_01_context_hints_preserves_multiturn_state(self) -> None:
        h1 = llm.build_context_hints([], "Giúp mình debug lỗi Python TypeError")
        self.assertIn("CODING", h1)
        history = [
            {"role": "user", "content": "Giúp mình debug lỗi Python TypeError"},
            {"role": "assistant", "content": "Bạn gửi traceback mình xem nhé."},
        ]
        h2 = llm.build_context_hints(history, "Nói cụ thể hơn về nó đi")
        self.assertIn("CODING", h2)
        h3 = llm.build_context_hints([], "Hôm nay trời mát")
        self.assertNotIn("CODING", h3)

    def test_audit_ui_01_02_close_guards_timers_and_callbacks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            orig = {
                "DB_PATH": config.DB_PATH,
                "HISTORY_PATH": config.HISTORY_PATH,
                "CONFIG_PATH": config.CONFIG_PATH,
                "GREET_MARKER": config.GREET_MARKER,
            }
            config.DB_PATH = base / "berry_close_test.db"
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
                    win._stream_flush_timer.start(500)
                    win.close()
                    self.app.processEvents()

                    self.assertTrue(getattr(win, "_closing", False))
                    self.assertFalse(win._stream_flush_timer.isActive())
                    self.assertIsNone(tts._LIP_SYNC_CALLBACK)
                    seq_before = win._expr_seq
                    win._schedule_reset(1.0)
                    self.assertEqual(win._expr_seq, seq_before)
                finally:
                    berry_app.prewarm_async = orig_prewarm
                    berry_app.save_json = orig_save
            finally:
                for k, v in orig.items():
                    setattr(config, k, v)


if __name__ == "__main__":
    unittest.main()
