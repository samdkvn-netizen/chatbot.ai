"""Điều phối hội thoại AI, streaming token và phản biện."""

from __future__ import annotations

import logging
from datetime import datetime

from PySide6.QtCore import QTimer

from app.bootstrap import (
    PROCESSING_IDLE,
    PROCESSING_RESPONDING,
    PROCESSING_THINKING,
)
from core import (
    config,
    documents,
    history_cleanup,
    personality,
    proactive,
    state,
    untrusted,
)
from core.llm import (
    ChatWorker,
    is_error_reply,
    strip_emotion_labels,
    trim_history,
)
from core.tts import stop_speaking
from face.screen_face import DEFAULT, PRIORITY_CONVERSATION, PRIORITY_INSTANT

log = logging.getLogger("berry_app.chat")


class ChatMixin:
    """Mixin điều phối gửi/nhận tin nhắn và streaming Ollama cho BerryWindow."""

    def _on_submit(self, text: str | None = None, from_voice: bool = False):
        if self._busy:
            return
        if text is None:
            text = self._input.text()
        text = untrusted.limit_user_input(text)
        if not text:
            return

        self._pending_post_action = None
        self._note_user_activity()
        try:
            if not self._listening and not self._speaking:
                self._face.react_expression("lang_nghe", priority=PRIORITY_INSTANT)
                self._face.look("LOOK_FORWARD", hold=1.5)
        except Exception:
            log.debug("Phản xạ lúc gửi tin lỗi", exc_info=True)

        try:
            self._personality.note_interaction()
            self._personality.observe_user_message(text)
        except Exception:
            log.debug("Quan sát hội thoại cho personality lỗi", exc_info=True)

        try:
            command = proactive.detect_pause_command(text)
            if command == "pause" and not self._proactive.paused:
                self._proactive.pause()
                self._proactive_paused = True
                self._config["proactive_paused"] = True
                if not self._no_persist:
                    self._save_json(config.CONFIG_PATH, self._config)
                log.info("Người dùng tạm dừng trò chuyện chủ động")
            elif command == "resume" and self._proactive.paused:
                self._proactive.resume()
                self._proactive_paused = False
                self._config["proactive_paused"] = False
                if not self._no_persist:
                    self._save_json(config.CONFIG_PATH, self._config)
                log.info("Người dùng bật lại trò chuyện chủ động")
        except Exception:
            log.debug("Xử lý lệnh proactive lỗi", exc_info=True)
        self._cancel_active_stream()
        self._supersede_worker()
        if self._chat_window.is_streaming:
            self._chat_window.cancel_stream()

        if self._speaking:
            stop_speaking()
            self._speaking = False
            self._face.set_speaking(False)

        self._pause_wake_word(wait_closed=False)

        self._last_was_voice = from_voice
        self._last_user_text = text
        self._input.clear()
        if self._input_visible:
            self._hide_input()
        self._chat_window.set_thinking(True)

        try:
            schedule_reply = self._schedule_commands.handle(text)
        except Exception:
            log.exception("Lỗi xử lý lệnh thêm lịch")
            schedule_reply = None
        if schedule_reply is not None:
            self._last_doc_excerpts = []
            self._chat_window.set_thinking(False)
            self._on_reply(schedule_reply["emotion"], schedule_reply["reply"])
            return

        extra_system: str | None = None
        self._last_doc_excerpts = []
        if self._focused_doc_id or self._doc_store.is_document_question(text):
            doc_prompt, direct_reply, excerpts = self._doc_store.retrieve_grounded_prompt(
                text, doc_id=self._focused_doc_id
            )
            self._focused_doc_id = None
            if direct_reply:
                self._chat_window.set_thinking(False)
                self._on_reply("to_mo", direct_reply)
                return
            extra_system = doc_prompt
            self._last_doc_excerpts = excerpts

        self._set_processing_state(PROCESSING_THINKING)

        self._worker = ChatWorker(
            text,
            self._history,
            quiet=getattr(self, "_quiet_mode", False),
            extra_system=extra_system,
        )
        self._start_stream_ui(self._worker)
        self._worker.failed.connect(self._on_chat_failed)
        self._worker.start()
        try:
            self._state_manager.request_state(state.InteractionState.THINKING)
        except Exception:
            log.debug("Không chuyển được InteractionState sang THINKING", exc_info=True)
        try:
            self._activity_state.request_activity(state.ActivityState.THINKING)
        except Exception:
            log.debug("Không chuyển được ActivityState sang THINKING", exc_info=True)

    def _start_stream_ui(self, worker: ChatWorker) -> None:
        """Mở bong bóng streaming và nối signal của worker (an toàn Qt)."""
        self._stream_request = worker
        self._worker = worker
        self._stream_emo = None
        self._stream_ui_started = False
        self._stream_pending = []
        self._stream_pending_chars = 0
        self._stream_flush_timer.stop()
        worker.chunk.connect(self._on_stream_chunk)
        worker.emotion_ready.connect(self._on_stream_emotion)
        worker.stream_finished.connect(self._on_stream_finished)
        if worker.stream:
            self._chat_window.set_status("Berry đang trả lời…")

    def _on_stream_chunk(self, text: str) -> None:
        worker = self.sender()
        if worker is not None and worker is not self._stream_request:
            return
        if not text:
            return
        self._stream_pending.append(text)
        self._stream_pending_chars += len(text)
        if not self._stream_ui_started or self._stream_pending_chars >= config.LLM_STREAM_BATCH_CHARS:
            self._flush_stream_chunks()
        elif not self._stream_flush_timer.isActive():
            self._stream_flush_timer.start()

    def _ensure_stream_ui(self) -> None:
        """Mở bong bóng live ở token đầu và chuyển THINKING -> RESPONDING.

        Phải chạy ở GUI thread (từ slot nhận token), không đụng widget từ
        worker. Tránh trạng thái "đang nghĩ…" treo trong khi chữ đã hiện.
        """
        if self._stream_ui_started:
            return
        self._stream_ui_started = True
        self._chat_window.begin_stream()
        self._chat_window.set_status("")
        if self._processing_state == PROCESSING_THINKING:
            self._set_processing_state(PROCESSING_RESPONDING)
            self._face.set_idle_actions(self._idle_enabled)

    def _flush_stream_chunks(self) -> None:
        self._stream_flush_timer.stop()
        if not self._stream_pending:
            return
        text = "".join(self._stream_pending)
        self._stream_pending.clear()
        self._stream_pending_chars = 0
        if not text:
            return
        self._ensure_stream_ui()
        self._chat_window.append_stream(text)

    def _on_stream_emotion(self, request_id: str, emotion: str) -> None:
        worker = self._stream_request
        if worker is not None and worker.request_id != request_id:
            return
        self._stream_emo = emotion
        self._set_emotion(emotion, hold_seconds=6.0, instant=True)

    def _on_stream_finished(self, request_id: str, emotion: str, reply: str) -> None:
        worker = self._stream_request
        if worker is not None and worker.request_id != request_id:
            return
        self._stream_flush_timer.stop()
        self._stream_pending = []
        self._stream_pending_chars = 0
        if not reply:
            if self._chat_window.is_streaming:
                self._chat_window.cancel_stream()
            self._chat_window.set_status("")
            self._set_processing_state(PROCESSING_IDLE)
            return
        if self._chat_window.is_streaming:
            self._chat_window.complete_stream()
        self._chat_window.set_status("")
        self._on_reply(emotion, reply)
        self._stream_ui_started = False

    def _retire_worker(self, worker: ChatWorker | None = None) -> None:
        """Giữ worker cũ sống tới khi QThread kết thúc rồi mới giải phóng."""
        if worker is None:
            worker = self.sender()
        if worker in self._retired_workers:
            self._retired_workers.remove(worker)

    def _supersede_worker(self) -> None:
        """Đưa worker hiện tại vào danh sách chờ kết thúc trước khi thay mới.

        Hủy rồi chờ rất ngắn (20ms) để không chặn GUI thread; nếu QThread vẫn
        chạy thì giữ tham chiếu trong ``_retired_workers`` tới khi ``finished``
        bắn (tránh Qt abort "QThread destroyed while running").
        """
        old = self._stream_request
        if old is None:
            return
        try:
            if old.isRunning():
                old.cancel()
                old.wait(20)
        except Exception:
            log.debug("Không hủy/chờ được worker stream cũ", exc_info=True)
        if old.isRunning():
            if old not in self._retired_workers:
                self._retired_workers.append(old)
            try:
                old.finished.connect(self._retire_worker)
            except Exception:
                log.debug("Không nối được finished cho worker đã nghỉ", exc_info=True)

    def _cancel_active_stream(self) -> None:
        worker = self._stream_request
        if worker is not None and worker.isRunning():
            worker.cancel()
        self._stream_flush_timer.stop()
        self._stream_pending = []
        self._stream_pending_chars = 0
        self._stream_ui_started = False

    def _on_reply(self, emotion: str, reply: str):
        self._proactive_speech_active = False
        self._set_processing_state(PROCESSING_RESPONDING)
        try:
            base_intensity = self._personality.expressiveness()
        except Exception:
            log.debug("Không đọc được personality expressiveness", exc_info=True)
            base_intensity = 0.6
        reb_mode, _ = personality.select_rebuttal_mode(
            self._last_user_text,
            self._history,
            quiet=getattr(self, "_quiet_mode", False),
        )
        reb_prof = personality.rebuttal_profile(reb_mode) if reb_mode and not is_error_reply(reply) else None
        if reb_prof is not None:
            resolved_emotion = reb_prof["expression"]
            intensity = float(reb_prof["intensity"])
            action = reb_prof["action"]
            followup_expr = reb_prof["followup"]
        else:
            try:
                resolved_emotion, intensity, action, followup_expr = (
                    personality.infer_dialogue_emotion(
                        self._last_user_text, reply, emotion, base_intensity
                    )
                )
            except Exception:
                log.debug("Không suy được cảm xúc hội thoại; dùng cảm xúc gốc", exc_info=True)
                resolved_emotion = emotion
                intensity = base_intensity
                action = None
                followup_expr = None
        hold = 3.0 + 4.0 * intensity
        self._set_emotion(
            resolved_emotion,
            hold_seconds=hold,
            instant=True,
            intensity=intensity,
            priority=PRIORITY_CONVERSATION,
        )
        self._face.set_idle_actions(self._idle_enabled)

        try:
            if not action:
                action = personality.action_for_emotion(resolved_emotion, intensity)
            if action:
                self._queue_face_action(action)
        except Exception:
            log.debug("Không áp được action cho cảm xúc", exc_info=True)

        if followup_expr:
            turn_seq = self._expr_seq

            def _apply_followup(expr=followup_expr, seq=turn_seq, inten=intensity):
                if getattr(self, "_closing", False) or seq != self._expr_seq or self._busy or self._listening:
                    return
                self._set_emotion(
                    expr,
                    hold_seconds=max(2.5, 2.0 + 2.0 * inten),
                    instant=False,
                    intensity=inten,
                    priority=PRIORITY_CONVERSATION,
                )

            QTimer.singleShot(1400, self, _apply_followup)

        reply = strip_emotion_labels(reply)
        if self._last_doc_excerpts:
            reply = documents.verify_grounded_reply(reply, self._last_doc_excerpts)
            self._last_doc_excerpts = []

        was_streaming = self._chat_window.is_streaming
        if was_streaming:
            self._chat_window.complete_stream()

        in_quiet_fn = getattr(self, "_in_quiet_hours", None)
        if not (callable(in_quiet_fn) and in_quiet_fn()):
            self._speak(reply, self._last_applied_expr or DEFAULT)

        if not is_error_reply(reply):
            now_iso = datetime.now().isoformat(timespec="seconds")
            self._history.append(
                {
                    "role": "user",
                    "content": self._last_user_text,
                    history_cleanup.STAMP_KEY: now_iso,
                }
            )
            self._history.append(
                {"role": "assistant", "content": reply, history_cleanup.STAMP_KEY: now_iso}
            )
            trimmed = trim_history(self._history, 100)
            if len(trimmed) != len(self._history):
                self._history[:] = trimmed
            if hasattr(self, "_save_history_async"):
                self._save_history_async()
            else:
                self._save_json(config.HISTORY_PATH, self._history)
            self._chat_window.set_history(self._history)
            self._chat_window.show_history()
        else:
            log.info("Bỏ qua lưu lịch sử cho câu lỗi hệ thống: %s", reply[:80])
            if was_streaming:
                self._chat_window.render_transient(reply)
        self._chat_window.set_status("")

        self._schedule_reset(9)

    def _on_chat_failed(self, message: str):
        self._proactive_speech_active = False
        self._stream_flush_timer.stop()
        self._stream_pending = []
        self._stream_pending_chars = 0
        if self._chat_window.is_streaming:
            self._chat_window.cancel_stream()
        self._set_processing_state(PROCESSING_RESPONDING)
        self._set_emotion("lo_lang", hold_seconds=5.0)
        self._face.set_idle_actions(self._idle_enabled)
        self._face.set_status("")
        self._chat_window.set_status("Mình gặp lỗi khi suy nghĩ. Bạn thử lại nhé.")
        log.error("Chat lỗi: %s", message)
        self._schedule_reset(7)

