"""Hồi quy Đợt 3: chống trùng tài liệu, hủy đọc không báo lỗi, ensure_dirs.

Mọi test dùng DB/file trong thư mục tạm; không chạm ``data/`` thật.
Chạy: ``python -m unittest tests.test_phase1_closeout -v``.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from app.document_mixin import DocumentMixin
from core import config, db, documents, state


class _DocCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = Path(tempfile.mkdtemp(prefix="berry_p1_closeout_"))
        self._old_db = config.DB_PATH
        config.DB_PATH = self._tmpdir / "berry.db"
        self.store = documents.DocumentStore()
        self.file = self._tmpdir / "note.txt"
        self.file.write_text("Nội dung tài liệu kiểm thử.", encoding="utf-8")

    def tearDown(self) -> None:
        config.DB_PATH = self._old_db
        documents.reset_document_db_cache()
        self.store._docs.clear()
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def _doc_count(self) -> int:
        with db.managed_connection(config.DB_PATH) as conn:
            return int(
                conn.execute(
                    "SELECT COUNT(*) FROM documents WHERE status != ?",
                    (documents.STATUS_DELETED,),
                ).fetchone()[0]
            )


class TestRegisterFileDedupe(_DocCase):
    """P2-4: đính kèm lại cùng file không tạo doc_id mới."""

    def test_same_file_returns_existing_record(self) -> None:
        first = self.store.register_file(self.file)
        second = self.store.register_file(self.file)

        self.assertEqual(first.doc_id, second.doc_id)
        self.assertEqual(len(self.store.list_documents()), 1)
        self.assertEqual(self._doc_count(), 1)

    def test_same_file_via_relative_and_absolute_path(self) -> None:
        first = self.store.register_file(self.file.resolve())
        old_cwd = os.getcwd()
        try:
            os.chdir(self._tmpdir)
            second = self.store.register_file("note.txt")
        finally:
            os.chdir(old_cwd)

        self.assertEqual(first.doc_id, second.doc_id)
        self.assertEqual(len(self.store.list_documents()), 1)

    def test_changed_size_reuses_record_and_resets_to_pending(self) -> None:
        rec = self.store.register_file(self.file)
        rec.status = documents.STATUS_READY
        documents._save_doc_meta(rec)

        self.file.write_text("Nội dung mới dài hơn nhiều để đổi kích thước.", encoding="utf-8")
        again = self.store.register_file(self.file)

        self.assertEqual(rec.doc_id, again.doc_id)
        self.assertEqual(again.status, documents.STATUS_PENDING)
        self.assertEqual(again.size_bytes, self.file.stat().st_size)
        self.assertEqual(self._doc_count(), 1)

    def test_failed_record_can_retry_without_duplicate(self) -> None:
        rec = self.store.register_file(self.file)
        rec.status = documents.STATUS_FAILED
        rec.error = "lỗi cũ"
        documents._save_doc_meta(rec)

        again = self.store.register_file(self.file)

        self.assertEqual(rec.doc_id, again.doc_id)
        self.assertEqual(again.status, documents.STATUS_PENDING)
        self.assertEqual(again.error, "")
        self.assertEqual(self._doc_count(), 1)


class TestDocumentCancelSignal(_DocCase):
    """P3-4: hủy đọc phát signal cancelled, không phát failed."""

    def _worker(self):
        rec = self.store.register_file(self.file)
        worker = documents.DocumentReadWorker(rec)
        events: list[tuple] = []
        worker.cancelled.connect(lambda doc_id, r: events.append(("cancelled", r.status)))
        worker.failed.connect(lambda doc_id, msg: events.append(("failed", msg)))
        worker.completed.connect(lambda doc_id, r: events.append(("completed", r.status)))
        return rec, worker, events

    def test_cancel_before_chunks_emits_cancelled(self) -> None:
        rec, worker, events = self._worker()
        worker.cancel()
        worker.run()

        self.assertEqual(events, [("cancelled", documents.STATUS_CANCELLED)])
        self.assertEqual(rec.status, documents.STATUS_CANCELLED)
        self.assertEqual(rec.error, "")

    def test_cancel_after_partial_keeps_partial_status(self) -> None:
        rec, worker, events = self._worker()
        worker.cancel()

        def _fake_ingest(rec, cancel_event=None, on_progress=None):
            rec.status = documents.STATUS_PARTIAL
            rec.partial = True
            rec.section_count = 2
            return False, "Đã hủy sau khi đọc 2 đoạn."

        with patch.object(documents, "ingest_document_to_db", side_effect=_fake_ingest):
            worker.run()

        self.assertEqual(events, [("cancelled", documents.STATUS_PARTIAL)])
        self.assertEqual(rec.status, documents.STATUS_PARTIAL)
        self.assertTrue(rec.partial)
        self.assertEqual(rec.error, "")

    def test_real_error_still_emits_failed(self) -> None:
        rec, worker, events = self._worker()
        self.file.unlink()

        worker.run()

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0][0], "failed")
        self.assertEqual(rec.status, documents.STATUS_FAILED)


class _FakeFace:
    def __init__(self) -> None:
        self.statuses: list[str] = []
        self.idle: list[bool] = []

    def set_status(self, value: str) -> None:
        self.statuses.append(value)

    def set_idle_actions(self, value: bool) -> None:
        self.idle.append(value)


class _FakeChat:
    def __init__(self) -> None:
        self.notices: list[str] = []
        self.cards: list = []
        self.bars: list = []
        self.progress: list[tuple[int, str]] = []

    def show_document_bar(self, rec) -> None:
        self.bars.append(rec)

    def append_document_card(self, rec) -> None:
        self.cards.append(rec)

    def set_document_progress(self, percent: int, message: str) -> None:
        self.progress.append((percent, message))

    def set_status(self, value: str) -> None:
        return None

    def append_system_notice(self, message: str) -> None:
        self.notices.append(message)


class _FakeActivity:
    def __init__(self) -> None:
        self.calls: list = []

    def request_activity(self, activity) -> None:
        self.calls.append(activity)


class _FakeWindow(DocumentMixin):
    def __init__(self, store) -> None:
        self._doc_worker = object()
        self._closing = False
        self._activity_state = _FakeActivity()
        self._face = _FakeFace()
        self._idle_enabled = True
        self._doc_store = store
        self._chat_window = _FakeChat()
        self.emotions: list[tuple] = []
        self.resets: list[float] = []
        self.next_started = 0

    def _set_emotion(self, emotion, **kwargs) -> None:
        self.emotions.append((emotion, kwargs))

    def _schedule_reset(self, seconds: float) -> None:
        self.resets.append(seconds)

    def _start_next_queued_document(self) -> None:
        self.next_started += 1


class TestCancelledUiHandler(_DocCase):
    """P3-4: handler UI khi hủy không đổi biểu cảm lỗi."""

    def test_cancelled_does_not_show_error_emotion(self) -> None:
        rec = self.store.register_file(self.file)
        rec.status = documents.STATUS_PARTIAL
        rec.partial = True
        rec.section_count = 3
        documents._save_doc_meta(rec)

        window = _FakeWindow(self.store)
        window._on_doc_cancelled(rec.doc_id, rec)

        self.assertIsNone(window._doc_worker)
        self.assertFalse(
            any(emotion == "lo_lang" for emotion, _ in window.emotions),
            "Hủy đọc không được đặt biểu cảm lo_lang",
        )
        self.assertEqual(window._activity_state.calls, [state.ActivityState.IDLE])
        self.assertTrue(any("Đã hủy đọc" in text for text in window._chat_window.notices))
        self.assertEqual(window._chat_window.cards, [rec])
        self.assertEqual(window.next_started, 1)


class _FakeCancelWorker:
    def __init__(self, running: bool = True) -> None:
        self.running = running
        self.cancel_calls = 0

    def isRunning(self) -> bool:  # noqa: N802 - Qt API
        return self.running

    def cancel(self) -> None:
        self.cancel_calls += 1


class TestCancelButton(_DocCase):
    """P3-4: nút hủy dừng worker, xóa hàng đợi, không báo lỗi."""

    def test_cancel_button_cancels_running_worker_and_clears_queue(self) -> None:
        rec = self.store.register_file(self.file)
        window = _FakeWindow(self.store)
        worker = _FakeCancelWorker(running=True)
        window._doc_worker = worker
        window._doc_queue = ["a", "b"]

        window._on_cancel_document()

        self.assertEqual(worker.cancel_calls, 1)
        self.assertEqual(window._doc_queue, [])
        self.assertEqual(window._chat_window.notices, [])
        self.assertEqual(window._chat_window.progress, [])
        self.assertIs(window._doc_store.get(rec.doc_id), rec)


class TestEnsureDirsDeferred(unittest.TestCase):
    """P3-3: ``ensure_dirs`` chỉ chạy trong ``main``, không chạy lúc import."""

    @staticmethod
    def _module_tree():
        import ast

        root = Path(__file__).resolve().parent.parent
        source = (root / "berry_app.py").read_text(encoding="utf-8")
        return ast, ast.parse(source)

    def test_import_does_not_call_ensure_dirs(self) -> None:
        ast, tree = self._module_tree()
        module_level: list[int] = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "ensure_dirs"
                ):
                    module_level.append(sub.lineno)

        self.assertEqual(
            module_level,
            [],
            "Không được gọi config.ensure_dirs() ở cấp module (gây lỗi khi import trong test)",
        )

    def test_main_still_creates_directories(self) -> None:
        ast, tree = self._module_tree()
        main_fn = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "main"
        )
        calls = [
            sub.lineno
            for sub in ast.walk(main_fn)
            if isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr == "ensure_dirs"
        ]
        self.assertEqual(len(calls), 1, "main() phải tạo thư mục dữ liệu khi chạy thật")


if __name__ == "__main__":
    unittest.main(verbosity=2)
