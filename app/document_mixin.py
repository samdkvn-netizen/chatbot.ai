"""Quản lý đính kèm, đọc nền, tóm tắt và hỏi đáp tài liệu."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

from PySide6.QtWidgets import QFileDialog

from core import config, documents, history_cleanup, scheduler, state
from face.screen_face import PRIORITY_CONVERSATION, PRIORITY_INSTANT

log = logging.getLogger("berry_app.document")


class DocumentMixin:
    """Mixin điều phối tài liệu cho BerryWindow."""

    def _on_attach_document(self) -> None:
        """Mở hộp thoại chọn file PDF/DOCX/TXT và hiển thị thẻ chờ xác nhận đọc."""
        file_path, _ = QFileDialog.getOpenFileName(
            self._chat_window,
            "Chọn tài liệu gửi cho Berry",
            "",
            "Tài liệu hỗ trợ (*.pdf *.docx *.txt);;Tất cả file (*.*)",
        )
        if not file_path:
            return
        self._note_user_activity()
        path = Path(file_path)
        if path.suffix.lower() not in documents.SUPPORTED_EXTENSIONS:
            self._chat_window.append_system_notice(
                f"Định dạng {path.suffix or 'không xác định'} chưa được hỗ trợ. Berry hỗ trợ PDF, DOCX, TXT nhé."
            )
            return
        if not path.is_file():
            self._chat_window.append_system_notice("Không tìm thấy file tài liệu trên máy.")
            return
        rec = self._doc_store.register_file(path)
        self._chat_window.show_document_bar(rec)
        self._chat_window.append_system_notice(
            f"Đã đính kèm {rec.name} ({rec.fmt}, {rec.size_label}). Nhấn '📖 Đọc tài liệu' để Berry đọc nhé."
        )
        try:
            self._face.react_expression("to_mo", priority=PRIORITY_INSTANT, hold_seconds=3.0)
            self._face.look("LOOK_FORWARD", hold=1.5)
        except Exception:
            log.debug("Không cập nhật được biểu cảm sau khi đính kèm", exc_info=True)

    def _on_read_document(self, doc_id: str) -> None:
        """Chạy DocumentReadWorker ở luồng nền, hỗ trợ hàng đợi và chống đọc trùng."""
        if getattr(self, "_closing", False):
            return
        rec = self._doc_store.get(doc_id)
        if rec is None:
            return
        if self._doc_worker is not None and self._doc_worker.isRunning():
            if self._doc_worker.doc_id == doc_id or doc_id in self._doc_queue:
                self._chat_window.append_system_notice(
                    f"Tài liệu {rec.name} đang nằm trong hàng đợi xử lý rồi nhé."
                )
                return
            self._doc_queue.append(doc_id)
            self._chat_window.append_system_notice(
                f"Đã thêm {rec.name} vào hàng đợi (vị trí #{len(self._doc_queue)}). Berry sẽ đọc ngay sau tài liệu hiện tại."
            )
            return
        self._doc_store.set_active(doc_id)
        rec.status = documents.STATUS_PROCESSING
        self._chat_window.show_document_bar(rec)
        self._chat_window.set_document_progress(5, f"Đang đọc {rec.name}…")
        try:
            self._activity_state.request_activity(state.ActivityState.READING)
        except Exception:
            log.debug("Không đặt được activity READING", exc_info=True)
        try:
            self._face.set_idle_actions(False)
            self._face.set_expression("dang_nghi", priority=PRIORITY_CONVERSATION, hold_seconds=15.0)
            self._face.set_status("đang đọc tài liệu…")
        except Exception:
            log.debug("Không cập nhật được giao diện khi bắt đầu đọc", exc_info=True)

        worker = documents.DocumentReadWorker(rec, parent=self)
        worker.progress.connect(self._on_doc_progress)
        worker.completed.connect(self._on_doc_completed)
        worker.failed.connect(self._on_doc_failed)
        worker.cancelled.connect(self._on_doc_cancelled)
        self._doc_worker = worker
        worker.start()

    def _start_next_queued_document(self) -> None:
        if getattr(self, "_closing", False) or not self._doc_queue:
            return
        next_id = self._doc_queue.pop(0)
        self._on_read_document(next_id)

    def _on_doc_progress(self, doc_id: str, percent: int, message: str) -> None:
        if getattr(self, "_closing", False):
            return
        self._chat_window.set_document_progress(percent, message)

    def _on_doc_completed(self, doc_id: str, rec) -> None:
        self._doc_worker = None
        if getattr(self, "_closing", False):
            return
        try:
            self._activity_state.request_activity(state.ActivityState.IDLE)
        except Exception:
            log.debug("Không đưa được activity về IDLE", exc_info=True)
        self._face.set_status("")
        self._face.set_idle_actions(self._idle_enabled)
        self._set_emotion("vui", hold_seconds=5.0, instant=True, intensity=0.72, priority=PRIORITY_CONVERSATION)
        self._chat_window.show_document_bar(rec)
        self._chat_window.set_status("")

        count = len(rec.summary.key_points) if rec.summary else 0
        scope_note = f" ({rec.processed_scope})" if rec.processed_scope else ""
        if rec.partial:
            intro = (
                f"Mình mới đọc được một phần tài liệu {rec.name}{scope_note} "
                f"và trích xuất được {count} nội dung chính. Bạn xem chi tiết bên dưới nhé."
            )
        else:
            intro = (
                f"Bạn ơi, mình đã đọc xong tài liệu {rec.name}{scope_note} rồi nhé! "
                f"Mình tìm thấy {count} nội dung quan trọng. Bạn có thể xem bản tóm tắt bên dưới hoặc hỏi mình chi tiết."
            )
        self._history.append(
            {
                "role": "assistant",
                "content": intro,
                history_cleanup.STAMP_KEY: datetime.now().isoformat(timespec="seconds"),
            }
        )
        if hasattr(self, "_save_history_async"):
            self._save_history_async()
        else:
            self._save_json(config.HISTORY_PATH, self._history)
        self._chat_window.set_history(self._history)
        self._chat_window.append_document_card(rec)
        self._schedule_reset(7)
        self._start_next_queued_document()

    def _on_doc_cancelled(self, doc_id: str, rec) -> None:
        """Người dùng hủy đọc: không đổi biểu cảm lỗi, không báo failed."""
        self._doc_worker = None
        if getattr(self, "_closing", False):
            return
        try:
            self._activity_state.request_activity(state.ActivityState.IDLE)
        except Exception:
            log.debug("Không đưa được activity về IDLE sau khi hủy đọc", exc_info=True)
        self._face.set_status("")
        self._face.set_idle_actions(self._idle_enabled)
        try:
            self._set_emotion(
                "binh_thuong",
                hold_seconds=2.0,
                priority=PRIORITY_CONVERSATION,
            )
        except Exception:
            log.debug("Không đặt lại được biểu cảm sau khi hủy đọc", exc_info=True)
        if rec is not None and self._doc_store.get(doc_id) is not None:
            self._chat_window.show_document_bar(rec)
            if rec.is_queryable:
                self._chat_window.append_document_card(rec)
        self._chat_window.set_document_progress(0, "")
        self._chat_window.set_status("")
        if rec is not None and rec.partial and rec.section_count > 0:
            self._chat_window.append_system_notice(
                f"Đã hủy đọc {rec.name}. Berry giữ lại "
                f"{rec.section_count} đoạn đã đọc để bạn hỏi tiếp."
            )
        else:
            self._chat_window.append_system_notice(
                f"Đã hủy đọc {rec.name if rec is not None else 'tài liệu'}."
            )
        self._schedule_reset(4)
        self._start_next_queued_document()

    def _on_doc_failed(self, doc_id: str, message: str) -> None:
        self._doc_worker = None
        if getattr(self, "_closing", False):
            return
        try:
            self._activity_state.request_activity(state.ActivityState.IDLE)
        except Exception:
            log.debug("Không đưa được activity về IDLE", exc_info=True)
        self._face.set_status("")
        self._face.set_idle_actions(self._idle_enabled)
        self._set_emotion("lo_lang", hold_seconds=4.0, priority=PRIORITY_CONVERSATION)
        rec = self._doc_store.get(doc_id)
        if rec is not None:
            self._chat_window.show_document_bar(rec)
            if rec.is_queryable:
                self._chat_window.append_document_card(rec)
        self._chat_window.set_status("")
        self._chat_window.append_system_notice(message or documents.UNREADABLE_REPLY)
        self._schedule_reset(6)
        self._start_next_queued_document()

    def _on_cancel_document(self) -> None:
        self._doc_queue.clear()
        if self._doc_worker is not None and self._doc_worker.isRunning():
            self._doc_worker.cancel()
        self._face.set_status("")
        self._chat_window.set_status("")

    def _on_view_document(self, doc_id: str) -> None:
        rec = self._doc_store.get(doc_id)
        if rec is None:
            self._chat_window.append_system_notice("Không tìm thấy tài liệu này.")
            return
        chunks = self._doc_store.preview_chunks(doc_id, limit=4)
        if not chunks:
            self._chat_window.append_system_notice("Chưa có nội dung trích xuất cho tài liệu này.")
            return
        preview = "\n\n".join(f"[{ch.source}]\n{ch.text[:320]}" for ch in chunks)
        self._chat_window.append_system_notice(
            f"Xem nhanh {rec.name} ({rec.section_count} đoạn đã lưu trong SQLite):\n{preview}"
        )

    def _on_summary_document(self, doc_id: str) -> None:
        rec = self._doc_store.get(doc_id)
        if rec is None or not rec.is_queryable:
            self._chat_window.append_system_notice("Tài liệu chưa được đọc xong để xem tóm tắt.")
            return
        self._chat_window.append_document_card(rec)

    def _on_ask_document(self, doc_id: str) -> None:
        rec = self._doc_store.get(doc_id)
        if rec is None:
            return
        self._doc_store.set_active(doc_id)
        self._focused_doc_id = doc_id
        self._chat_window.set_status(f"Đang hỏi về tài liệu: {rec.name}")
        self._chat_window.focus_input()

    def _on_delete_document(self, doc_id: str) -> None:
        rec = self._doc_store.get(doc_id)
        name = rec.name if rec else doc_id
        if doc_id in self._doc_queue:
            self._doc_queue.remove(doc_id)
        self._doc_store.mark_deleted(doc_id, purge_db=True)
        if self._focused_doc_id == doc_id:
            self._focused_doc_id = None
        self._chat_window.hide_document_bar()
        self._chat_window.append_system_notice(
            f"Đã gỡ {name} và xóa dữ liệu trích xuất khỏi Berry (file gốc trên máy vẫn được giữ nguyên)."
        )

    def _on_quick_action(self, action: str) -> None:
        self._note_user_activity()
        if action == "schedule":
            upcoming = scheduler.next_event_today()
            if upcoming:
                self._chat_window.append_system_notice(
                    f"📅 Lịch sắp tới hôm nay: {upcoming['title']} lúc {upcoming['start_time']}."
                )
            else:
                self._chat_window.append_system_notice("📅 Hôm nay chưa có lịch nhắc nào sắp tới.")
        elif action == "documents":
            docs = self._doc_store.list_documents()
            if not docs:
                self._on_attach_document()
                return
            self._chat_window.append_document_list_card(docs)
        elif action == "tasks":
            tasks: list[str] = []
            for d in self._doc_store.ready_documents():
                if d.summary and d.summary.tasks_deadlines:
                    tasks.extend(f"[{d.name}] {t}" for t in d.summary.tasks_deadlines[:3])
            if tasks:
                self._chat_window.append_system_notice("✅ Công việc/thời hạn từ tài liệu:\n" + "\n".join(tasks))
            else:
                self._chat_window.append_system_notice("✅ Chưa có công việc/thời hạn nào được trích xuất từ tài liệu.")
        else:
            self._chat_window.focus_input()

