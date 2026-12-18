"""Ứng dụng chính Berry — màn hình khuôn mặt neon tích hợp AI.

Khởi chạy:
    python berry_app.py              # mở bình thường
    python berry_app.py --startup    # chế độ tự khởi động (delay nhẹ, chào 1 lần/ngày)
    python berry_app.py --no-voice   # tắt giọng nói
    python berry_app.py --selftest   # tự kiểm tra rồi thoát

Kiến trúc điều phối (Phase 2):
- ``app/bootstrap.py``: logging, JSON config, single-instance lock, worker nền.
- ``app/camera_mixin.py``: camera quan sát cục bộ.
- ``app/chat_mixin.py``: hội thoại AI và streaming Ollama.
- ``app/document_mixin.py``: đọc, tóm tắt và hỏi đáp tài liệu.
- ``app/proactive_mixin.py``: hành vi chủ động, idle/return và companion settings.
- ``app/voice_mixin.py``: TTS, STT, Wake Word, Barge-in và Speaker Recognition.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
from pathlib import Path

PROJECT_DIR = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent
)
if not getattr(sys, "frozen", False) and str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from PySide6.QtCore import QPoint, QRect, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QLineEdit,
    QMenu,
    QPushButton,
    QWidget,
)

from app.bootstrap import (
    EMOTION_MAP,
    EMOTION_TO_STATE,
    LOG_BACKUP_COUNT,
    LOG_MAX_BYTES,
    PROCESSING_IDLE,
    _HistorySaveWorker,
    acquire_single_instance,
    configure_logging,
    load_json,
    release_single_instance,
    save_json,
    start_instance_wakeup_listener,
    stop_thread,
)
from app.camera_mixin import CameraMixin
from app.chat_mixin import ChatMixin
from app.document_mixin import DocumentMixin
from app.proactive_mixin import ProactiveMixin
from app.voice_mixin import VoiceMixin
from core import (
    behavior,
    config,
    dialogue,
    documents,
    llm as llm_module,
    memory,
    personality,
    proactive,
    scheduler,
    speaker_recognition,
    state,
)
from core.camera_perception import CameraPerception
from core.console import setup_console
from core.llm import ChatWorker
from core.performance_engine import PerformanceEngine
from core.stt import ListenWorker
from core.tts import TTSWorker, available_engines, prewarm_async, stop_speaking
from core.voice_engine import VoiceEngine
from core.wake_word import WakeWordWorker
from face.chat_window import ChatWindow
from face.control_panel import BerryControlPanel
from face.hover_toolbar import HoverToolbar
from face.screen_face import (
    DEFAULT,
    EXPRESSIONS,
    EYE_STYLES,
    KEYS,
    ORDER,
    PRIORITY_AMBIENT,
    PRIORITY_CONVERSATION,
    FaceCanvas,
)
from face.settings_dialog import SettingsDialog

configure_logging()
log = logging.getLogger(__name__)


class _ExcelLoadWorker(QThread):
    """Nạp lịch Excel ở luồng nền để không chặn hiển thị cửa sổ lúc khởi động.

    Dùng ``result_ready`` (không che ``QThread.finished``) để ``deleteLater`` an toàn.
    """

    result_ready = Signal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)

    def run(self) -> None:  # noqa: D401 - Qt API
        try:
            stats = scheduler.load_excel(return_stats=True)
        except Exception as exc:
            log.exception("Nạp lịch Excel nền thất bại")
            stats = scheduler.ExcelImportStats(ok=False, error=str(exc))
        self.result_ready.emit(stats)


class BerryWindow(
    CameraMixin,
    ChatMixin,
    DocumentMixin,
    ProactiveMixin,
    VoiceMixin,
    QWidget,
):
    """Khung chứa khuôn mặt neon, ô nhập ẩn và thanh công cụ."""

    W = FaceCanvas.W
    FACE_H = FaceCanvas.FACE_H
    INPUT_H = 38
    INPUT_GAP = 8

    def _save_json(self, path: Path, obj) -> None:
        """Ủy quyền cho ``berry_app.save_json`` để tương thích monkeypatch trong test."""
        save_json(path, obj)

    def _save_history_async(self) -> None:
        """Ghi ``chat_history.json`` bất đồng bộ, tuần tự và gộp ghi liên tiếp.

        Ở chế độ test/selftest (``_no_persist``), chờ worker ghi xong trước khi
        trả về để trạng thái trên đĩa nhất quán ngay; chế độ chạy thật vẫn
        bất đồng bộ hoàn toàn.
        """
        saver = getattr(self, "_history_saver", None)
        if saver is not None:
            saver.schedule(config.HISTORY_PATH, self._history, self._save_json)
            if getattr(self, "_no_persist", False):
                saver.flush(1000)
        else:
            self._save_json(config.HISTORY_PATH, self._history)

    def _flush_history_save(self, timeout_ms: int = 3000) -> bool:
        """Chờ hoàn tất lượt ghi lịch sử đang chạy (nếu có)."""
        saver = getattr(self, "_history_saver", None)
        if saver is None:
            return True
        return saver.flush(timeout_ms)

    def __init__(self, config_data: dict, history: list):
        super().__init__()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._config = config_data
        self._history = history
        self._busy = False
        self._listening = False
        self._speaking = False
        self._worker: ChatWorker | None = None
        self._stream_request: ChatWorker | None = None
        self._stream_emo: str | None = None
        self._stream_ui_started = False
        self._retired_workers: list[ChatWorker] = []
        self._stream_pending: list[str] = []
        self._stream_pending_chars = 0
        self._stream_flush_timer = QTimer(self)
        self._stream_flush_timer.setSingleShot(True)
        self._stream_flush_timer.setInterval(
            max(16, int(config.LLM_STREAM_BATCH_MS))
        )
        self._stream_flush_timer.timeout.connect(self._flush_stream_chunks)
        self._tts_worker: TTSWorker | None = None
        self._listen_worker: ListenWorker | None = None
        self._last_user_text = ""
        self._last_was_voice = False
        self._last_typing_ts = 0.0
        self._typing_grace_seconds = 6.0
        self._tts_base_expr = DEFAULT
        self._expr_seq = 0
        self._last_applied_expr = None
        self._processing_state = PROCESSING_IDLE
        self._current_emotion = DEFAULT
        self._emotion_changed_at = 0.0
        self._emotion_hold_until = 0.0
        self._emotion_priority = PRIORITY_AMBIENT

        self._state_manager = state.StateManager(
            parent=self, state=state.InteractionState.IDLE
        )
        self._activity_state = state.ActivityStateManager(
            parent=self, activity=state.ActivityState.IDLE
        )
        self._companion = behavior.CompanionBehavior(parent=self)
        self._companion.configure(
            active_seconds=config.ACTIVE_SECONDS,
            resting_seconds=config.RESTING_SECONDS,
            proactive=config.PROACTIVE_ENABLED_DEFAULT,
        )
        self._companion.mode_changed.connect(self._on_behavior_mode_changed)
        self._companion.idle_stage_changed.connect(self._on_idle_stage_changed)
        self._last_return_probe_ts = 0.0
        self._quiet_mode = bool(self._config.get("quiet_mode", False))
        if self._quiet_mode:
            self._companion.set_quiet(True)

        self._personality = personality.PersonalityEngine(
            persist=config.PERSONALITY_PERSIST
        )
        self._proactive = proactive.ProactiveEngine()
        self._idle_pout = proactive.IdlePoutController()
        self._pending_hide_after_pout = False
        self._pending_listen_after_scold = False
        self._pending_pout_nudge2_fallback = None
        self._global_hotkey_filter = None
        self._global_hotkey_id: int | None = None
        self._proactive_paused = bool(self._config.get("proactive_paused", False))
        if self._proactive_paused:
            self._proactive.pause()
        self._proactive_state = proactive.ProactiveState.ACTIVE
        self._proactive_speech_active = False
        self._proactive_dialogue_pending = False
        self._proactive_dialogue_worker = None
        self._history_cleanup_worker = None
        self._history_saver = _HistorySaveWorker(self)
        self._pending_post_action: str | None = None
        self._last_proactive_tick = time.monotonic()
        try:
            llm_module.set_personality_provider(self._personality.style_hint)
        except Exception:
            log.debug("Không gắn được personality provider", exc_info=True)

        self._camera: CameraPerception | None = None
        self._camera_on = bool(self._config.get("camera_enabled", False))
        self._person_present: bool | None = None
        self._camera_last_greet_ts = float("-inf")
        self._camera_last_wave_ts = float("-inf")
        self._camera_left_ts = 0.0

        self._performance_engine = PerformanceEngine(parent=self)
        self._voice_engine = VoiceEngine(parent=self)
        self._voice_engine.started.connect(self._on_tts_started)
        self._voice_engine.finished.connect(lambda ok: self._on_tts_finished(ok, None))
        self._state_manager.state_changed.connect(self._on_interaction_state_changed)

        self._voice_enabled = bool(self._config.get("voice_enabled", True))
        self._always_on = bool(
            self._config.get("always_on_listening", config.ALWAYS_ON_LISTENING)
        )
        self._mic_enabled = bool(
            self._config.get("mic_enabled", self._always_on or config.MIC_AUTO_START)
        )
        self._hands_free = bool(
            self._config.get("hands_free", self._always_on)
        )
        self._allow_other_reply = bool(
            self._config.get("allow_other_reply", config.SPEAKER_ALLOW_OTHER_REPLY)
        )
        self._enroll_worker: speaker_recognition.SpeakerEnrollWorker | None = None
        self._stt_test_worker = None
        self._ptt_active = False
        self._last_listen_emo = ""
        self._last_listen_emo_ts = 0.0
        self._wake_enabled = bool(
            self._config.get("wake_word_enabled", config.WAKE_WORD_ENABLED)
        )
        self._auto_listen = bool(self._config.get("auto_listen", False))
        self._idle_enabled = bool(self._config.get("idle_actions", True))
        self._voice_override = False
        self._no_persist = False
        self._wake_worker: WakeWordWorker | None = None
        self._listen_from_wake = False
        self._wake_resume_timer = QTimer(self)
        self._wake_resume_timer.setSingleShot(True)
        self._wake_resume_timer.timeout.connect(self._resume_wake_word_now)

        self._anchor = QPoint(0, 0)
        self._input_visible = False

        self._doc_store = documents.DocumentStore()
        self._doc_worker: documents.DocumentReadWorker | None = None
        self._doc_queue: list[str] = []
        self._focused_doc_id: str | None = None
        self._last_doc_excerpts: list[documents.DocumentChunk] = []
        self._settings_dialog: SettingsDialog | None = None
        self._closing = False

        self._chat_window = ChatWindow(parent=None)
        self._chat_window.set_history(self._history)
        self._chat_window.set_voice(self._voice_enabled)
        self._chat_window.set_quiet(self._quiet_mode)
        self._chat_window.submitted.connect(
            lambda txt: self._on_submit(txt, from_voice=False)
        )
        self._chat_window.mic_requested.connect(self._start_listen)
        self._chat_window.hands_free_toggled.connect(self._set_hands_free)
        self._chat_window.mic_enabled_toggled.connect(self._toggle_mic_enabled)
        self._chat_window.stt_test_requested.connect(self._start_stt_test)
        self._chat_window.enroll_owner_requested.connect(self._start_owner_enrollment)
        self._chat_window.set_mic_state(self._mic_enabled, self._hands_free)
        self._chat_window.set_owner_enrolled(speaker_recognition.is_owner_enrolled())
        self._chat_window.stop_requested.connect(self._stop_active_audio)
        self._chat_window.voice_toggled.connect(self._set_voice_enabled)
        self._chat_window.quiet_toggled.connect(self._set_quiet_mode)
        self._chat_window.closed.connect(self._on_chat_closed)
        self._chat_window.typing.connect(self._on_chat_typing)
        self._chat_window.attach_requested.connect(self._on_attach_document)
        self._chat_window.doc_read_requested.connect(self._on_read_document)
        self._chat_window.doc_view_requested.connect(self._on_view_document)
        self._chat_window.doc_summary_requested.connect(self._on_summary_document)
        self._chat_window.doc_ask_requested.connect(self._on_ask_document)
        self._chat_window.doc_cancel_requested.connect(self._on_cancel_document)
        self._chat_window.doc_delete_requested.connect(self._on_delete_document)
        self._chat_window.quick_action.connect(self._on_quick_action)
        self._config["chat_appearance"] = self._chat_window.appearance_values()
        self._chat_window.appearance_changed.connect(self._on_chat_appearance_changed)

        self._face = FaceCanvas(self)
        self._face.set_idle_actions(self._idle_enabled)
        self._face.control_requested.connect(self._toggle_control_panel)
        self._face.menu_requested.connect(self._show_menu)
        self._voice_engine.mouth_level_changed.connect(self._face.set_mouth_open)
        self.installEventFilter(self)
        self._face.installEventFilter(self)
        self._chat_window.installEventFilter(self)
        self._apply_companion_settings()
        if self._quiet_mode:
            self._on_behavior_mode_changed(self._companion.mode_value)

        self._toolbar = HoverToolbar(parent=self)
        self._toolbar_hide_timer = QTimer(self)
        self._toolbar_hide_timer.setSingleShot(True)
        self._toolbar_hide_timer.setInterval(
            max(120, int(config.TOOLBAR_HIDE_DELAY_MS))
        )
        self._toolbar_hide_timer.timeout.connect(self._hide_toolbar_if_idle)
        self._toolbar.chat_clicked.connect(self._toggle_chat)
        self._toolbar.mic_clicked.connect(self._start_listen)
        self._toolbar.voice_clicked.connect(self._toggle_voice_enabled)
        self._toolbar.quiet_clicked.connect(self._toggle_quiet)
        self._toolbar.camera_clicked.connect(self._toggle_camera)
        self._toolbar.settings_clicked.connect(self._show_settings)
        self._toolbar.hover_entered.connect(self._on_toolbar_hover_entered)
        self._toolbar.hover_left.connect(self._schedule_toolbar_hide)
        self._toolbar.set_voice(self._voice_enabled)
        self._toolbar.set_quiet(self._quiet_mode)
        self._toolbar.set_camera(self._camera_on)
        self._toolbar.hide()

        self._control_panel = BerryControlPanel(parent=None)
        self._control_panel.mic_toggled.connect(self._toggle_mic_enabled)
        self._control_panel.audio_toggled.connect(self._toggle_voice_enabled)
        self._control_panel.settings_clicked.connect(self._show_settings)
        self._control_panel.chat_clicked.connect(self._toggle_chat)
        self._control_panel.quiet_toggled.connect(self._toggle_quiet)
        self._control_panel.camera_toggled.connect(self._toggle_camera)
        self._sync_control_panel()
        self._control_panel.hide()

        self._build_ui()
        self._build_shortcuts()

        scheduler.init_db()
        self._schedule_commands = scheduler.ScheduleCommandHandler()
        memory.init_memory_db()
        self._scheduler = scheduler.ReminderWorker()
        self._scheduler.reminder_event.connect(self.on_reminder)
        self._excel_load_worker: _ExcelLoadWorker | None = None
        if Path(config.EXCEL_PATH).is_file():
            self._start_excel_load_async()
        else:
            self._scheduler.start()

        if self._voice_enabled:
            QTimer.singleShot(
                2_000,
                self,
                lambda: None if getattr(self, "_closing", False) else prewarm_async(),
            )

        self._proactive_timer = QTimer(self)
        self._proactive_timer.setInterval(1_000)
        self._proactive_timer.timeout.connect(self._check_proactive)
        self._proactive_timer.start()

        self._history_cleanup_timer = QTimer(self)
        self._history_cleanup_timer.setInterval(
            max(10, int(config.CHAT_HISTORY_PURGE_INTERVAL_MIN)) * 60_000
        )
        self._history_cleanup_timer.timeout.connect(self._purge_history_async)
        self._history_cleanup_timer.start()
        QTimer.singleShot(0, self, self._purge_history_async)

        self._relayout()

        if self._camera_on:
            self._start_camera()

        self._ensure_ollama_async()

    def _ensure_ollama_async(self) -> None:
        """Mồi ngầm Ollama cục bộ trên luồng daemon để không chặn khởi động UI."""
        def _run() -> None:
            if getattr(self, "_closing", False):
                return
            try:
                llm_module.ensure_ollama_running(wait=False)
            except Exception:
                log.debug("Mồi ngầm Ollama gặp lỗi không nghiêm trọng", exc_info=True)

        try:
            threading.Thread(
                target=_run,
                name="berry-ollama-autostart",
                daemon=True,
            ).start()
        except Exception:
            log.debug("Không tạo được luồng mồi ngầm Ollama", exc_info=True)

    def _start_excel_load_async(self) -> None:
        if getattr(self, "_closing", False):
            return
        worker = _ExcelLoadWorker(self)
        worker.result_ready.connect(self._on_excel_loaded)
        worker.finished.connect(lambda w=worker: self._clear_excel_worker(w))
        worker.finished.connect(worker.deleteLater)
        self._excel_load_worker = worker
        worker.start()

    def _clear_excel_worker(self, worker) -> None:
        if getattr(self, "_excel_load_worker", None) is worker:
            self._excel_load_worker = None

    def _on_excel_loaded(self, excel_stats) -> None:
        if getattr(self, "_closing", False):
            return
        try:
            if excel_stats is not None and not excel_stats.ok and excel_stats.error:
                log.warning("Nạp lịch Excel không hoàn tất: %s", excel_stats.error)
                self._chat_window.append_system_notice(
                    f"⚠️ Lịch Excel chưa được cập nhật: {excel_stats.error}"
                )
        finally:
            if not getattr(self, "_closing", False) and not self._scheduler.isRunning():
                self._scheduler.start()

    def _build_ui(self) -> None:
        self._input = QLineEdit(self)
        self._input.setPlaceholderText("Nhắn cho Berry… (Enter để gửi, Esc để ẩn)")
        self._input.setStyleSheet(
            """
            QLineEdit {
                background: rgba(25, 20, 35, 240);
                color: #c8e8ff;
                border: 2px solid #50dcff;
                border-radius: 14px;
                padding: 6px 12px;
                font-size: 13px;
                selection-background-color: #ff78dc;
            }
            QLineEdit:focus {
                border: 2px solid #ff78dc;
                background: rgba(35, 30, 50, 250);
            }
            QLineEdit:disabled {
                color: #6f7f8f;
                border-color: #3a4a5a;
            }
            """
        )
        self._input.returnPressed.connect(self._on_submit)
        self._input.hide()

        self._mic = QPushButton("🎤", self)
        self._mic.setFixedSize(38, 38)
        self._mic.setCursor(Qt.CursorShape.PointingHandCursor)
        self._mic.setToolTip("Nói với Berry (Ctrl+M)")
        self._mic.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._mic.setStyleSheet(
            """
            QPushButton {
                background: rgba(80, 220, 255, 0.16);
                border: 2px solid #50dcff;
                border-radius: 19px;
                color: #d8f4ff;
                font-size: 15px;
            }
            QPushButton:hover {
                background: rgba(255, 120, 220, 0.24);
                border-color: #ff78dc;
            }
            QPushButton:disabled {
                border-color: #4a5a6a;
                color: #7a8a9a;
                background: rgba(40, 50, 60, 0.4);
            }
            """
        )
        self._mic.clicked.connect(self._start_listen)
        self._mic.hide()

        self._chat_btn = QPushButton("💬", self)
        self._chat_btn.setFixedSize(38, 38)
        self._chat_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._chat_btn.setToolTip("Nhắn tin (Ctrl+Space)")
        self._chat_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._chat_btn.setStyleSheet(
            """
            QPushButton {
                background: rgba(255, 120, 220, 0.14);
                border: 2px solid #ff78dc;
                border-radius: 19px;
                color: #ffe0f4;
                font-size: 15px;
            }
            QPushButton:hover {
                background: rgba(80, 220, 255, 0.24);
                border-color: #50dcff;
            }
            """
        )
        self._chat_btn.clicked.connect(self._toggle_chat)
        self._chat_btn.hide()

    def _build_shortcuts(self) -> None:
        self._mic_shortcut = QShortcut(QKeySequence("Ctrl+M"), self)
        self._mic_shortcut.activated.connect(self._start_listen)
        self._mic_toggle_shortcut = QShortcut(QKeySequence("Ctrl+Shift+M"), self)
        self._mic_toggle_shortcut.activated.connect(self._toggle_mic_enabled)
        self._hf_shortcut = QShortcut(QKeySequence("Ctrl+Shift+H"), self)
        self._hf_shortcut.activated.connect(self._toggle_hands_free)
        self._chat_shortcut = QShortcut(QKeySequence("Ctrl+Space"), self)
        self._chat_shortcut.activated.connect(self._toggle_chat)
        self._esc_shortcut = QShortcut(QKeySequence("Esc"), self)
        self._esc_shortcut.activated.connect(self._on_escape)

    def _on_escape(self) -> None:
        if getattr(self, "_control_panel", None) is not None and self._control_panel.isVisible():
            self._control_panel.hide()
        elif self._chat_window.isVisible():
            self._chat_window.hide()
        elif self._input_visible:
            self._hide_input()
        else:
            self.close()
            QApplication.quit()

    def update_anchor(self) -> None:
        """Ghi nhớ vị trí khuôn mặt."""
        self._anchor = self.pos()
        if getattr(self, "_toolbar", None) is not None and self._toolbar.isVisible():
            self._toolbar.show_near(self.geometry())

    def _show_toolbar(self) -> None:
        """Hiện thanh công cụ nổi gần khuôn mặt khi người dùng rê chuột."""
        if getattr(self, "_closing", False) or not self.isVisible():
            return
        self._toolbar_hide_timer.stop()
        self._toolbar.show_near(self.geometry())

    def _on_toolbar_hover_entered(self) -> None:
        self._toolbar_hide_timer.stop()

    def _schedule_toolbar_hide(self) -> None:
        if getattr(self, "_closing", False):
            return
        self._toolbar_hide_timer.start()

    def _hide_toolbar_if_idle(self) -> None:
        if getattr(self, "_closing", False):
            self._toolbar.hide()
            return
        if not self.underMouse() and not self._toolbar.underMouse():
            self._toolbar.hide()

    def _sync_control_panel(self) -> None:
        """Đồng bộ trạng thái nút trên hộp điều khiển với trạng thái thực tế."""
        panel = getattr(self, "_control_panel", None)
        if panel is None:
            return
        panel.set_mic_enabled(self._mic_enabled)
        panel.set_listening(self._listening)
        panel.set_audio_enabled(self._voice_enabled)
        panel.set_quiet_mode(self._quiet_mode)
        panel.set_camera_enabled(self._camera_on)

    def _toggle_control_panel(self) -> None:
        """Nhấp chuột trái vào nhân vật: mở/đóng hộp điều khiển riêng."""
        if getattr(self, "_closing", False) or not self.isVisible():
            return
        if self._control_panel.isVisible():
            self._control_panel.hide()
        else:
            self._show_control_panel()

    def _show_control_panel(self) -> None:
        if getattr(self, "_closing", False) or not self.isVisible():
            return
        self._sync_control_panel()
        self._control_panel.show_beside(self.geometry())

    def _toggle_voice_enabled(self) -> None:
        """Đảo trạng thái giọng nói thông qua luồng quản lý voice chuẩn."""
        self._set_voice_enabled(not self._voice_enabled)

    def moveEvent(self, event) -> None:
        super().moveEvent(event)
        if getattr(self, "_toolbar", None) is not None and self._toolbar.isVisible():
            self._toolbar.show_near(self.geometry())

    def _relayout(self) -> None:
        extra = (self.INPUT_GAP + self.INPUT_H + self.INPUT_GAP) if self._input_visible else 0
        total_h = self.FACE_H + extra

        screen = QGuiApplication.screenAt(self._anchor)
        if screen is None:
            screen = self.screen() or QGuiApplication.primaryScreen()
        geo = screen.availableGeometry() if screen else QRect(0, 0, 1920, 1080)

        top = max(geo.top(), min(self._anchor.y(), geo.bottom() - total_h + 1))
        left = max(geo.left(), min(self._anchor.x(), geo.right() - self.W + 1))

        self.setGeometry(left, top, self.W, total_h)
        self._face.move(0, 0)
        self._mic.hide()
        self._chat_btn.hide()

        if self._input_visible:
            self._input.setGeometry(
                12, self.FACE_H + self.INPUT_GAP, self.W - 24, self.INPUT_H
            )
            self._input.show()
        else:
            self._input.hide()

    def _toggle_chat(self) -> None:
        if self._chat_window.isVisible():
            self._chat_window.hide()
        else:
            self._show_chat()

    def _show_chat(self) -> None:
        self._note_user_activity(greet_on_return=True)
        self._chat_window.set_history(self._history)
        self._chat_window.show_history()
        self._chat_window.show()
        self._chat_window.raise_()
        self._chat_window.activateWindow()
        self._chat_window.focus_input()

    def _on_chat_closed(self) -> None:
        pass

    def _on_chat_typing(self) -> None:
        """Người dùng đang gõ: coi như đang tương tác, không chen ngang.

        Không phát sinh LLM/TTS. Chỉ cập nhật mốc thời gian, hủy câu chủ động
        đang chờ/phát và đẩy lùi lần chủ động kế tiếp.
        """
        self._last_typing_ts = time.monotonic()
        self._cancel_proactive_speech()
        try:
            self._companion.note_interaction()
            self._proactive.note_activity()
        except Exception:
            log.debug("Cập nhật mốc gõ phím lỗi", exc_info=True)

    def _hide_input(self) -> None:
        if self._chat_window.isVisible():
            self._chat_window.hide()
        self._input_visible = False
        self._input.hide()
        self._relayout()
        self.setFocus()

    def _set_processing_state(self, proc_state: str) -> None:
        """Chuyển trạng thái thông qua Unified State Manager.

        StateManager là nguồn sự thật duy nhất cho trạng thái tương tác.
        Các cờ _busy, _speaking, _listening sẽ được đồng bộ từ state manager.
        """
        self._processing_state = proc_state
        if proc_state == "THINKING":
            self._state_manager.request_state(state.InteractionState.THINKING)
            self._busy = True
            self._speaking = False
            self._face.set_idle_actions(False)
            self._face.set_expression("dang_nghi")
            self._face.set_status("đang nghĩ…")
        elif proc_state == "RESPONDING":
            self._state_manager.request_state(state.InteractionState.SPEAKING)
            self._busy = False
            self._speaking = True
            self._face.set_idle_actions(False)
            self._face.set_status("")
        else:
            target = (
                state.InteractionState.IDLE
                if self._mic_enabled
                else state.InteractionState.DISABLED
            )
            self._state_manager.request_state(target)
            self._busy = False
            self._speaking = False
            if not self._mic_enabled:
                self._face.set_idle_actions(False)
                self._face.set_expression("binh")
            elif self._state_manager.state == state.InteractionState.ERROR:
                self._face.set_idle_actions(False)
                self._face.set_expression("lo_lang")
            else:
                self._face.set_idle_actions(self._idle_enabled)
                if time.perf_counter() >= self._emotion_hold_until:
                    self._face.set_expression(
                        "binh_thuong", priority=PRIORITY_AMBIENT
                    )
            self._face.set_status("")

    def _set_emotion(
        self,
        emotion: str,
        hold_seconds: float = 0.0,
        *,
        instant: bool = False,
        intensity: float | None = None,
        priority: int = PRIORITY_CONVERSATION,
    ) -> None:
        """Áp cảm xúc lên khuôn mặt với cơ chế ưu tiên, cường độ nhiều cấp và chống nhấp nháy.

        Ưu tiên: DISABLED / ERROR > LISTENING > THINKING > emotion hội thoại > TTS > tức thời > idle.
        """
        cur_state = self._state_manager.state
        if cur_state in (
            state.InteractionState.DISABLED,
            state.InteractionState.ERROR,
            state.InteractionState.LISTENING,
        ):
            return
        if cur_state == state.InteractionState.THINKING and self._busy:
            return
        now = time.perf_counter()
        if intensity is not None:
            mapped = personality.expression_for_emotion(emotion, intensity)
        else:
            mapped = EMOTION_MAP.get(emotion, DEFAULT)
        if mapped not in EXPRESSIONS:
            mapped = EMOTION_MAP.get(emotion, DEFAULT)
        if mapped not in EXPRESSIONS:
            mapped = DEFAULT
        if mapped == "ngac_nhien" and hold_seconds > 3.0:
            hold_seconds = 3.0
        cur_prio = getattr(self, "_emotion_priority", PRIORITY_AMBIENT)
        if now >= self._emotion_hold_until:
            cur_prio = PRIORITY_AMBIENT
            self._emotion_priority = PRIORITY_AMBIENT
        if now < self._emotion_hold_until and priority < cur_prio:
            return
        if (
            mapped == self._last_applied_expr
            and priority <= cur_prio
            and (now - self._emotion_changed_at) < 0.4
        ):
            return
        if (
            not instant
            and priority < PRIORITY_CONVERSATION
            and (now - self._emotion_changed_at) < 0.35
        ):
            return
        self._current_emotion = emotion if emotion in EMOTION_MAP else "binh_thuong"
        self._last_applied_expr = mapped
        self._emotion_changed_at = now
        self._emotion_priority = priority
        if hold_seconds > 0:
            self._emotion_hold_until = now + hold_seconds
        if instant:
            self._face.react_expression(
                mapped,
                intensity=intensity,
                priority=priority,
                hold_seconds=hold_seconds,
            )
        else:
            self._face.set_expression(
                mapped,
                intensity=intensity,
                priority=priority,
                hold_seconds=hold_seconds,
            )
        try:
            state_emotion = EMOTION_TO_STATE.get(
                self._current_emotion, "NEUTRAL"
            )
            self._activity_state.set_emotion_state(state_emotion)
        except Exception:
            log.debug("Không đặt được emotion state cho activity", exc_info=True)

    def _queue_face_action(self, action: str | None) -> None:
        """Phát animation an toàn: ngay nếu không nói, sau khi nói nếu có TTS.

        ``FaceCanvas.set_speaking(True)`` tự hủy hành động đang chạy, nên nếu
        kích hoạt trước khi nói thì hành động sẽ không thấy. Vì vậy khi có TTS,
        hành động được giữ lại và phát ngay sau khi nói xong.
        """
        if not action:
            return
        try:
            if self._voice_enabled:
                self._pending_post_action = action
            else:
                self._face.trigger_action(action)
        except Exception:
            log.debug("Không xếp được animation", exc_info=True)

    def _show_menu(self, pos: QPoint) -> None:
        menu = QMenu(self)

        a_input = menu.addAction(
            "Ẩn khung chat (Ctrl+Space)"
            if self._chat_window.isVisible()
            else "Mở khung chat… (Ctrl+Space)"
        )
        a_listen = menu.addAction("Nghe (Ctrl+M)")
        a_mic_toggle = menu.addAction(
            "Tắt micro (Ctrl+Shift+M)"
            if self._mic_enabled
            else "Bật micro (Ctrl+Shift+M)"
        )
        menu.addSeparator()

        expression_menu = menu.addMenu("Biểu cảm")
        current = self._face.expression()
        expression_actions = {}
        for index, name in enumerate(ORDER, 1):
            action = expression_menu.addAction(
                f"[{KEYS[index - 1]}] {EXPRESSIONS[name][0]}"
            )
            action.setCheckable(True)
            action.setChecked(name == current)
            expression_actions[action] = name

        eye_menu = menu.addMenu("Kiểu mắt")
        eye_actions = {}
        for key, label in EYE_STYLES.items():
            action = eye_menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(key == self._face.eye_style())
            eye_actions[action] = key

        a_action = menu.addAction("Làm thử hành động ngẫu nhiên")
        a_idle = menu.addAction("Hành động ngẫu nhiên")
        a_idle.setCheckable(True)
        a_idle.setChecked(self._idle_enabled)

        menu.addSeparator()
        a_voice = menu.addAction(
            "Tắt giọng nói" if self._voice_enabled else "Bật giọng nói"
        )
        a_auto = menu.addAction("Luôn lắng nghe / Always-On (Ctrl+Shift+H)")
        a_auto.setCheckable(True)
        a_auto.setChecked(self._hands_free)
        a_enroll = menu.addAction("Đăng ký / Cập nhật giọng chủ nhân…")
        a_del_vp = menu.addAction("Xóa hồ sơ giọng chủ nhân")
        a_other = menu.addAction("Cho phép phản hồi người khác (OTHER)")
        a_other.setCheckable(True)
        a_other.setChecked(self._allow_other_reply)
        a_comm_settings = menu.addAction("Giao tiếp & Xưng hô…")
        a_clear = menu.addAction("Xóa lịch sử chat")
        menu.addSeparator()
        a_quit = menu.addAction("Thoát")

        chosen = menu.exec(pos)
        if chosen is None:
            return
        if chosen == a_input:
            self._toggle_chat()
        elif chosen == a_listen:
            self._start_listen()
        elif chosen == a_mic_toggle:
            self._toggle_mic_enabled()
        elif chosen in expression_actions:
            self._face.set_expression(expression_actions[chosen])
        elif chosen in eye_actions:
            self._face.set_eye_style(eye_actions[chosen])
        elif chosen == a_action:
            self._face.trigger_action()
        elif chosen == a_idle:
            self._idle_enabled = not self._idle_enabled
            self._config["idle_actions"] = self._idle_enabled
            save_json(config.CONFIG_PATH, self._config)
            self._face.set_idle_actions(
                self._idle_enabled and not self._busy and not self._speaking
            )
        elif chosen == a_voice:
            self._set_voice_enabled(not self._voice_enabled)
        elif chosen == a_auto:
            self._toggle_hands_free()
        elif chosen == a_enroll:
            self._start_owner_enrollment()
        elif chosen == a_del_vp:
            self._delete_owner_voiceprint()
        elif chosen == a_other:
            self._allow_other_reply = not self._allow_other_reply
            self._config["allow_other_reply"] = self._allow_other_reply
            save_json(config.CONFIG_PATH, self._config)
        elif chosen == a_comm_settings:
            self._show_settings(initial_tab=3)
        elif chosen == a_clear:
            self._history.clear()
            self._save_history_async()
        elif chosen == a_quit:
            self.close()
            QApplication.quit()

    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key.Key_F2 and not event.isAutoRepeat():
            self._ptt_active = True
            self._start_listen(push_to_talk=True)
            return
        if key == Qt.Key.Key_Escape:
            self._on_escape()
            return

        if self._input_visible:
            super().keyPressEvent(event)
            return

        if key == Qt.Key.Key_Space:
            self._face.set_speaking(not self._face.is_speaking())
            return
        if key == Qt.Key.Key_S:
            names = list(EYE_STYLES)
            index = (names.index(self._face.eye_style()) + 1) % len(names)
            self._face.set_eye_style(names[index])
            return
        if key == Qt.Key.Key_G:
            self._face.trigger_action()
            return
        if key == Qt.Key.Key_H:
            self._idle_enabled = not self._idle_enabled
            self._config["idle_actions"] = self._idle_enabled
            save_json(config.CONFIG_PATH, self._config)
            self._face.set_idle_actions(self._idle_enabled)
            return

        text = event.text().upper()
        if text:
            index = KEYS.find(text)
            if 0 <= index < len(ORDER):
                self._face.set_expression(ORDER[index])
                return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key.Key_F2 and not event.isAutoRepeat() and self._ptt_active:
            self._ptt_active = False
            if self._listen_worker is not None:
                self._listen_worker.release_push_to_talk()
            return
        super().keyReleaseEvent(event)

    def closeEvent(self, event):
        self._closing = True
        try:
            self._toolbar_hide_timer.stop()
            self._toolbar.hide()
        except Exception:
            log.debug("Ẩn toolbar khi thoát lỗi", exc_info=True)
        try:
            if getattr(self, "_control_panel", None) is not None:
                self._control_panel.shutdown()
                self._control_panel.deleteLater()
        except Exception:
            log.debug("Đóng control panel khi thoát lỗi", exc_info=True)
        try:
            self._stream_flush_timer.stop()
        except Exception:
            log.debug("Dừng stream_flush_timer khi thoát lỗi", exc_info=True)
        if not self._no_persist:
            self.update_anchor()
            self._config["x"] = self._anchor.x()
            self._config["y"] = self._anchor.y()
            if not self._voice_override:
                self._config["voice_enabled"] = self._voice_enabled
            self._config["auto_listen"] = self._auto_listen
            self._config["idle_actions"] = self._idle_enabled
            try:
                save_json(config.CONFIG_PATH, self._config)
            except Exception:
                log.exception("Lưu config thất bại khi thoát")
            try:
                self._save_history_async()
            except Exception:
                log.exception("Lên lịch lưu history thất bại khi thoát")
        try:
            saver = getattr(self, "_history_saver", None)
            if saver is not None:
                saver.flush_and_stop(3000)
        except Exception:
            log.exception("Xả worker lưu history thất bại khi thoát")

        stop_speaking()
        self._face.stop()

        try:
            self._proactive_timer.stop()
        except Exception:
            log.debug("Dừng proactive_timer khi thoát lỗi", exc_info=True)
        try:
            self._proactive_dialogue_pending = False
            stop_thread(self._proactive_dialogue_worker, 2000)
            self._proactive_dialogue_worker = None
        except Exception:
            log.debug("Dừng proactive dialogue worker khi thoát lỗi", exc_info=True)
        try:
            self._history_cleanup_timer.stop()
            stop_thread(self._history_cleanup_worker, 2000)
            self._history_cleanup_worker = None
        except Exception:
            log.debug("Dừng history cleanup worker khi thoát lỗi", exc_info=True)
        try:
            if not self._no_persist:
                self._personality.save(force=True)
        except Exception:
            log.debug("Lưu personality khi thoát lỗi", exc_info=True)

        try:
            stop_thread(getattr(self, "_excel_load_worker", None), 2000)
            self._excel_load_worker = None
        except Exception:
            log.debug("Dừng worker nạp Excel khi thoát lỗi", exc_info=True)

        try:
            self._scheduler.stop()
        except Exception:
            log.debug("Dừng scheduler khi thoát lỗi", exc_info=True)
        stop_thread(self._scheduler, 3000)
        try:
            if not self._scheduler.isRunning():
                self._scheduler.deleteLater()
        except Exception:
            log.debug("Giải phóng scheduler khi thoát lỗi", exc_info=True)

        self._cancel_active_stream()
        stop_thread(self._worker, 5000)
        for old in list(self._retired_workers):
            stop_thread(old, 3000)
        self._retired_workers.clear()

        self._doc_queue.clear()
        try:
            if self._doc_worker is not None:
                self._doc_worker.cancel()
                stop_thread(self._doc_worker, 2000)
                self._doc_worker = None
        except Exception:
            log.debug("Dừng worker đọc tài liệu khi thoát lỗi", exc_info=True)

        try:
            if self._enroll_worker is not None:
                self._enroll_worker.stop()
                self._enroll_worker = None
            if self._stt_test_worker is not None:
                self._stt_test_worker.stop()
                self._stt_test_worker = None
            try:
                from core import speech_model, tts as tts_mod

                tts_mod.cancel_idle_unload()
                speech_model.cancel_idle_unload()
            except Exception:
                log.debug("Hủy idle-unload TTS/STT khi thoát lỗi", exc_info=True)
        except Exception:
            log.debug("Dừng worker enrollment/STT test khi thoát lỗi", exc_info=True)

        try:
            self._wake_resume_timer.stop()
            if self._wake_worker is not None:
                self._wake_worker.stop()
        except Exception:
            log.debug("Dừng wake_worker khi thoát lỗi", exc_info=True)
        try:
            if self._listen_worker is not None:
                self._listen_worker.stop()
        except Exception:
            log.debug("Dừng listen_worker khi thoát lỗi", exc_info=True)

        try:
            self._chat_window.removeEventFilter(self)
            self._chat_window.shutdown()
            self._chat_window.deleteLater()
        except Exception:
            log.debug("Đóng cửa sổ chat khi thoát lỗi", exc_info=True)
        try:
            self._unregister_global_hotkey()
        except Exception:
            log.debug("Hủy global hotkey khi thoát lỗi", exc_info=True)
        try:
            tray = getattr(self, "_tray_icon", None)
            if tray is not None:
                tray.hide()
                self._tray_icon = None
        except Exception:
            log.debug("Ẩn tray icon khi thoát lỗi", exc_info=True)

        try:
            ve = getattr(self, "_voice_engine", None)
            if ve is not None:
                ve.shutdown()
        except Exception:
            log.debug("Dừng VoiceEngine khi thoát lỗi", exc_info=True)
        try:
            if self._tts_worker is not None:
                self._tts_worker.stop()
                self._tts_worker.wait(3000)
        except Exception:
            log.debug("Dừng TTS worker khi thoát lỗi", exc_info=True)

        try:
            self._stop_camera()
        except Exception:
            log.exception("Đóng camera khi thoát lỗi")

        try:
            from core import speech_model, tts as tts_mod

            tts_mod.unload_piper_voice(force=True)
            tts_mod._cleanup_stale_piper_temp_files(max_age_seconds=0.0)
            speech_model.unload_whisper_model(force=True)
            speech_model.unload_vosk_model(force=True)
        except Exception:
            log.debug("Giải phóng tài nguyên TTS/STT khi thoát lỗi", exc_info=True)

        super().closeEvent(event)

    def _register_global_hotkey(self, app_obj=None) -> bool:
        """Đăng ký phím tắt toàn cục Windows (mặc định Ctrl+Alt+B) để gọi Berry khi đang ẩn."""
        if os.name != "nt" or self._global_hotkey_filter is not None:
            return False
        hotkey_str = (self._idle_pout.settings.hotkey or "").strip()
        if not hotkey_str:
            return False
        try:
            import ctypes
            from ctypes import wintypes
            from PySide6.QtCore import QAbstractNativeEventFilter

            mods = 0
            vk = 0
            for part in hotkey_str.split("+"):
                token = part.strip().upper()
                if token in ("CTRL", "CONTROL"):
                    mods |= 0x0002  # MOD_CONTROL
                elif token == "ALT":
                    mods |= 0x0001  # MOD_ALT
                elif token == "SHIFT":
                    mods |= 0x0004  # MOD_SHIFT
                elif token in ("WIN", "META"):
                    mods |= 0x0008  # MOD_WIN
                elif len(token) == 1 and token.isalnum():
                    vk = ord(token)
            if not vk or not mods:
                return False

            hotkey_id = 0xB311
            registered = False
            try:
                if not ctypes.windll.user32.RegisterHotKey(None, hotkey_id, mods | 0x4000, vk):
                    return False
                registered = True

                class _WinHotkeyFilter(QAbstractNativeEventFilter):
                    def __init__(self, target_win, hid: int) -> None:
                        super().__init__()
                        self._win = target_win
                        self._hid = hid

                    def nativeEventFilter(self, event_type, message):
                        try:
                            if event_type in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
                                msg = wintypes.MSG.from_address(int(message))
                                if msg.message == 0x0312 and int(msg.wParam) == self._hid:  # WM_HOTKEY
                                    QTimer.singleShot(
                                        0,
                                        self._win,
                                        lambda: self._win.wake_from_hidden(source="hotkey"),
                                    )
                                    return True, 0
                        except Exception:
                            pass
                        return False, 0

                qt_app = app_obj or QApplication.instance()
                if qt_app is None:
                    ctypes.windll.user32.UnregisterHotKey(None, hotkey_id)
                    registered = False
                    return False
                flt = _WinHotkeyFilter(self, hotkey_id)
                qt_app.installNativeEventFilter(flt)
                self._global_hotkey_filter = flt
                self._global_hotkey_id = hotkey_id
                log.info("Đã đăng ký global hotkey đánh thức Berry: %s", hotkey_str)
                return True
            except Exception:
                if registered:
                    try:
                        ctypes.windll.user32.UnregisterHotKey(None, hotkey_id)
                    except Exception:
                        pass
                raise
        except Exception:
            log.debug("Không đăng ký được global hotkey %s", hotkey_str, exc_info=True)
            return False

    def _unregister_global_hotkey(self) -> None:
        flt = getattr(self, "_global_hotkey_filter", None)
        hid = getattr(self, "_global_hotkey_id", None)
        self._global_hotkey_filter = None
        self._global_hotkey_id = None
        if flt is not None:
            try:
                qt_app = QApplication.instance()
                if qt_app is not None:
                    qt_app.removeNativeEventFilter(flt)
            except Exception:
                pass
        if hid is not None and os.name == "nt":
            try:
                import ctypes

                ctypes.windll.user32.UnregisterHotKey(None, int(hid))
            except Exception:
                pass

    def hideEvent(self, event) -> None:
        try:
            self._toolbar_hide_timer.stop()
            self._toolbar.hide()
            if getattr(self, "_control_panel", None) is not None:
                self._control_panel.hide()
            self._face.pause()
            pt = getattr(self, "_proactive_timer", None)
            if pt is not None and pt.isActive():
                pt.stop()
                self._proactive_timer_paused_by_hide = True
        except Exception:
            log.debug("Tạm dừng giao diện khi ẩn cửa sổ lỗi", exc_info=True)
        super().hideEvent(event)

    def showEvent(self, event) -> None:
        try:
            self._face.resume()
            if getattr(self, "_proactive_timer_paused_by_hide", False) and not getattr(self, "_closing", False):
                self._proactive_timer_paused_by_hide = False
                self._last_proactive_tick = time.monotonic()
                pt = getattr(self, "_proactive_timer", None)
                if pt is not None and not pt.isActive():
                    pt.start()
            if self._companion.idle_stage in (
                behavior.IdleStage.SLEEPY,
                behavior.IdleStage.SLEEPING,
            ):
                self._note_user_activity(greet_on_return=True)
        except Exception:
            log.debug("Khôi phục giao diện khi hiện cửa sổ lỗi", exc_info=True)
        super().showEvent(event)

    def _toggle_quiet(self) -> None:
        """Bật/tắt chế độ yên lặng."""
        self._set_quiet_mode(not getattr(self, "_quiet_mode", False))

    def _on_chat_appearance_changed(self, values: dict) -> None:
        """Đồng bộ hình nền vào ``_config`` để các lần lưu cấu hình khác giữ nguyên."""
        if isinstance(values, dict):
            self._config["chat_appearance"] = dict(values)

    def _apply_communication_ui(self, comm: config.CommunicationSettings) -> None:
        """Cập nhật tức thì tên nhân vật lên tiêu đề cửa sổ, khung chat và khay hệ thống."""
        cname = comm.char_name
        try:
            self.setWindowTitle(cname)
        except Exception:
            pass
        chat_win = getattr(self, "_chat_window", None)
        if chat_win is not None and hasattr(chat_win, "set_character_name"):
            try:
                chat_win.set_character_name(cname)
            except Exception:
                pass
        tray = getattr(self, "_tray_icon", None)
        if tray is not None:
            try:
                if getattr(self, "_idle_pout", None) is not None and self._idle_pout.is_hidden:
                    tray.setToolTip(f"{cname} đang dỗi (nhấp hoặc gọi 'Berry' để gọi lại)")
                else:
                    tray.setToolTip(cname)
            except Exception:
                pass
        act_show = getattr(self, "_tray_act_show", None)
        if act_show is not None:
            try:
                act_show.setText(f"Hiện {cname}")
            except Exception:
                pass

    def _show_settings(self, initial_tab: int = 0) -> None:
        """Hiện dialog cài đặt (chống mở nhiều cửa sổ trùng lặp)."""
        if self._settings_dialog is not None:
            try:
                if hasattr(self._settings_dialog, "_tabs") and 0 <= int(initial_tab) < self._settings_dialog._tabs.count():
                    self._settings_dialog._tabs.setCurrentIndex(int(initial_tab))
                self._settings_dialog.raise_()
                self._settings_dialog.activateWindow()
                return
            except RuntimeError:
                self._settings_dialog = None

        values = dict(self._config)
        values.update(load_json(config.CONFIG_PATH, {}))
        dialog = SettingsDialog(values, parent=self, initial_tab=initial_tab)
        self._settings_dialog = dialog
        try:
            accepted = dialog.exec() == QDialog.Accepted
            new_values = dialog.values() if accepted else None
        finally:
            self._settings_dialog = None

        if accepted and new_values is not None:
            reset_chat = bool(new_values.pop("reset_chat_after_save", False))
            self._config.update(new_values)
            if not self._no_persist:
                save_json(config.CONFIG_PATH, self._config)
            if reset_chat:
                self._history.clear()
                self._chat_window.set_history(self._history)
                if not self._no_persist:
                    self._save_history_async()
            if not self._voice_override:
                self._voice_enabled = bool(self._config.get("voice_enabled", True))
            self._quiet_mode = bool(self._config.get("quiet_mode", False))
            self._toolbar.set_voice(self._voice_enabled)
            self._toolbar.set_quiet(self._quiet_mode)
            self._chat_window.set_voice(self._voice_enabled)
            self._chat_window.set_quiet(self._quiet_mode)
            try:
                self._companion.set_quiet(self._quiet_mode)
            except Exception:
                log.debug("Không cập nhật được quiet mode cho companion", exc_info=True)
            self._idle_enabled = self._config.get("idle_actions", True)
            self._face.set_idle_actions(self._idle_enabled)
            self._apply_companion_settings()
            want_camera = bool(self._config.get("camera_enabled", False))
            if want_camera and not self._camera_on:
                ok = self._start_camera()
                self._toolbar.set_camera(ok)
            elif not want_camera and self._camera_on:
                self._stop_camera()
                self._toolbar.set_camera(False)
            self._sync_control_panel()


def main(argv: list[str] | None = None) -> int:
    setup_console()
    # Tạo thư mục dữ liệu tại thời điểm chạy app, không phải lúc import module.
    # Nhờ vậy test/CLI import berry_app không cần quyền ghi vào data/.
    config.ensure_dirs()
    parser = argparse.ArgumentParser(description="Berry - trợ lý ảo khuôn mặt neon")
    parser.add_argument("--startup", action="store_true", help="chế độ tự khởi động")
    parser.add_argument("--no-voice", action="store_true", help="tắt giọng nói")
    parser.add_argument("--selftest", action="store_true", help="tự kiểm tra rồi thoát")
    args, qt_args = parser.parse_known_args(argv)

    if not args.selftest and not acquire_single_instance():
        log.info("Berry đang chạy ở một tiến trình khác.")
        return 0

    app = None
    window = None
    try:
        app = QApplication([sys.argv[0], *qt_args])
        app.setQuitOnLastWindowClosed(True)

        config_data = load_json(config.CONFIG_PATH, {})
        history = load_json(config.HISTORY_PATH, [])

        window = BerryWindow(config_data, history)
        window._voice_override = args.no_voice
        window._no_persist = args.selftest
        if args.no_voice:
            window._voice_enabled = False
            window._toolbar.set_voice(False)
            window._chat_window.set_voice(False)
            window._control_panel.set_audio_enabled(False)

        anchor = None
        if "x" in config_data and "y" in config_data:
            target = QRect(
                config_data["x"],
                config_data["y"],
                FaceCanvas.W,
                FaceCanvas.FACE_H,
            )
            for screen in QGuiApplication.screens():
                if screen.availableGeometry().intersects(target):
                    anchor = QPoint(config_data["x"], config_data["y"])
                    break
        if anchor is None:
            screen = QGuiApplication.primaryScreen().availableGeometry()
            anchor = QPoint(
                screen.right() - FaceCanvas.W - 24,
                screen.bottom() - FaceCanvas.FACE_H - 24,
            )
        window._anchor = anchor
        window._relayout()

        window.show()
        log.info(
            "Berry app started. voice=%s idle=%s engines=%s",
            window._voice_enabled,
            window._idle_enabled,
            ",".join(available_engines()) or "none",
        )

        if args.selftest:
            def finish_selftest() -> None:
                window.close()
                app.quit()

            QTimer.singleShot(300, lambda: window.show_greeting(force=True))
            QTimer.singleShot(1200, lambda: window._face.set_expression("vui"))
            QTimer.singleShot(1700, lambda: window._face.set_expression("tim"))
            QTimer.singleShot(2200, lambda: window._face.set_expression("ngac_nhien"))
            QTimer.singleShot(2700, finish_selftest)
        else:
            def _wake_window() -> None:
                def _bring_to_front() -> None:
                    if getattr(window, "_closing", False):
                        return
                    window.wake_from_hidden(source="instance")

                QTimer.singleShot(0, window, _bring_to_front)

            start_instance_wakeup_listener(_wake_window)
            window._register_global_hotkey(app)
            delay = 5000 if args.startup else 2000
            QTimer.singleShot(delay, window.show_greeting)
            if not args.no_voice:
                QTimer.singleShot(400, window.start_voice_companion)

        code = app.exec()
        if args.selftest:
            print("SELFTEST_OK")
        return code
    except Exception:
        log.exception("Fatal error in main")
        return 1
    finally:
        if window is not None and not getattr(window, "_closing", False):
            try:
                window.close()
                if app is not None:
                    app.processEvents()
            except Exception:
                log.debug("Dọn cửa sổ và luồng nền khi thoát sớm lỗi", exc_info=True)
        if not args.selftest:
            release_single_instance()


if __name__ == "__main__":
    sys.exit(main())
