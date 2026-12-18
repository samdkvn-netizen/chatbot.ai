"""Điều phối chủ động (proactive), hành vi idle/return, dọn lịch sử và sự kiện cửa sổ."""

from __future__ import annotations

import logging
import time
from datetime import datetime

from PySide6.QtCore import QEvent, QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QMenu, QStyle, QSystemTrayIcon

from app.bootstrap import (
    PROCESSING_IDLE,
    PROCESSING_RESPONDING,
    _HistoryCleanupWorker,
    _ProactiveDialogueWorker,
)
from core import (
    behavior,
    config,
    db,
    dialogue,
    history_cleanup,
    memory,
    personality,
    proactive,
    scheduler,
    state,
)
from core.llm import trim_history
from core.tts import stop_speaking
from face.screen_face import (
    DEFAULT,
    PRIORITY_IDLE_STATE,
    PRIORITY_INSTANT,
)

log = logging.getLogger("berry_app.proactive")


class ProactiveMixin:
    """Mixin điều phối hành vi chủ động, return detection và companion settings."""

    def _in_quiet_hours(self, now: datetime | None = None) -> bool:
        """True nếu thời điểm hiện tại nằm trong Giờ yên tĩnh đã cấu hình."""
        cfg = getattr(self, "_config", None)
        if isinstance(cfg, dict) and "quiet_hours_enabled" in cfg:
            return scheduler.is_quiet_hours(
                now,
                start=cfg.get("quiet_hours_start", 23),
                end=cfg.get("quiet_hours_end", 7),
                enabled=bool(cfg.get("quiet_hours_enabled", False)),
            )
        engine = getattr(self, "_proactive", None)
        if engine is not None and hasattr(engine, "is_quiet_hours"):
            try:
                return bool(engine.is_quiet_hours(now))
            except Exception:
                log.debug("Không kiểm tra được giờ yên tĩnh từ proactive engine", exc_info=True)
        return False

    def show_greeting(self, force: bool = False) -> None:
        if self._in_quiet_hours():
            return
        now_ts = time.time()
        if not force:
            try:
                last = float(config.GREET_MARKER.read_text(encoding="utf-8"))
            except Exception:
                last = 0.0
            if now_ts - last < config.GREET_COOLDOWN:
                return
        if not self._no_persist:
            try:
                config.GREET_MARKER.parent.mkdir(parents=True, exist_ok=True)
                config.GREET_MARKER.write_text(str(now_ts), encoding="utf-8")
            except Exception:
                log.exception("Không ghi được mốc chào")
        try:
            self._companion.note_greeting()
        except Exception:
            log.debug("Không ghi nhận được lời chào", exc_info=True)

        comm = config.get_communication_settings()
        hour = datetime.now().hour
        if 5 <= hour < 11:
            text = config.format_comm_text(
                "Chào buổi sáng {user_call}! Hôm nay {user} muốn làm gì?", comm
            )
        elif 11 <= hour < 14:
            text = config.format_comm_text(
                "Chào buổi trưa {user_call}! {User} ăn gì chưa?", comm
            )
        elif 14 <= hour < 18:
            text = config.format_comm_text(
                "Chào buổi chiều {user_call}! {Bot} ở đây nè.", comm
            )
        elif 18 <= hour < 23:
            text = config.format_comm_text(
                "Chào buổi tối {user_call}! Hôm nay của {user} thế nào?", comm
            )
        else:
            text = config.format_comm_text(
                "Khuya rồi đó {user_call}, {user} chưa ngủ à?", comm
            )

        upcoming = scheduler.next_event_today()
        if upcoming:
            text += config.format_comm_text(
                f" {{User}} có lịch {upcoming['title']} lúc {upcoming['start_time']}.",
                comm,
            )

        self._last_was_voice = False
        self._set_processing_state(PROCESSING_RESPONDING)
        self._set_emotion("vui", hold_seconds=5.0, instant=True)
        self._face.set_idle_actions(self._idle_enabled)
        self._face.trigger_action("nhun_nhay")
        self._speak(text, "vui")
        self._schedule_reset(9)

    def _ensure_tray_icon(self):
        """Tạo tray icon dùng cho Windows Toast và đánh thức Berry khi đang ẩn."""
        tray = getattr(self, "_tray_icon", None)
        if tray is not None:
            return tray
        try:
            if not QSystemTrayIcon.isSystemTrayAvailable():
                return None
            icon = self.windowIcon() if hasattr(self, "windowIcon") else QIcon()
            if icon is None or icon.isNull():
                style = self.style() if hasattr(self, "style") else None
                if style is not None:
                    icon = style.standardIcon(
                        QStyle.StandardPixmap.SP_MessageBoxInformation
                    )
            comm = config.get_communication_settings()
            tray = QSystemTrayIcon(icon)
            tray.setToolTip(comm.char_name)
            try:
                menu = QMenu()
                act_show = menu.addAction(f"Hiện {comm.char_name}")
                act_show.triggered.connect(lambda: self.wake_from_hidden(source="tray"))
                act_chat = menu.addAction("Mở chat")
                act_chat.triggered.connect(self._wake_and_open_chat)
                if hasattr(self, "_show_settings"):
                    act_comm = menu.addAction("Giao tiếp & Xưng hô…")
                    act_comm.triggered.connect(lambda: self._show_settings(initial_tab=3))
                menu.addSeparator()
                act_quit = menu.addAction("Thoát")
                act_quit.triggered.connect(self.close)
                tray.setContextMenu(menu)
                self._tray_menu = menu
                self._tray_act_show = act_show
            except Exception:
                log.debug("Không tạo được menu khay hệ thống", exc_info=True)
            try:
                tray.activated.connect(self._on_tray_activated)
            except Exception:
                log.debug("Không nối được tín hiệu tray.activated", exc_info=True)
            tray.show()
            self._tray_icon = tray
            return tray
        except Exception:
            log.debug("Không tạo được tray icon cho thông báo Windows", exc_info=True)
            return None

    def _on_tray_activated(self, reason) -> None:
        try:
            reasons = (
                QSystemTrayIcon.ActivationReason.Trigger,
                QSystemTrayIcon.ActivationReason.DoubleClick,
            )
            if reason in reasons:
                self.wake_from_hidden(source="tray")
        except Exception:
            log.debug("Xử lý click tray icon lỗi", exc_info=True)

    def _wake_and_open_chat(self) -> None:
        self.wake_from_hidden(source="tray")
        if hasattr(self, "_open_chat_window"):
            try:
                self._open_chat_window()
            except Exception:
                log.debug("Mở cửa sổ chat từ tray lỗi", exc_info=True)

    def _get_idle_pout(self) -> proactive.IdlePoutController:
        ctrl = getattr(self, "_idle_pout", None)
        if ctrl is None:
            ctrl = proactive.IdlePoutController()
            self._idle_pout = ctrl
        return ctrl

    def _is_fullscreen_app_active(self) -> bool:
        try:
            return bool(proactive.is_foreground_fullscreen())
        except Exception:
            return False

    def _schedule_complete_hide_to_tray(self, delay_ms: int) -> None:
        seq = getattr(self, "_pout_hide_seq", 0) + 1
        self._pout_hide_seq = seq
        QTimer.singleShot(
            max(100, int(delay_ms)),
            self,
            lambda s=seq: self._complete_hide_to_tray(seq=s),
        )

    def _complete_hide_to_tray(self, *, seq: int | None = None) -> bool:
        """Hoàn tất ẩn cửa sổ khuôn mặt xuống khay hệ thống sau pha dỗi."""
        if getattr(self, "_closing", False):
            return False
        if seq is not None and seq != getattr(self, "_pout_hide_seq", seq):
            return False
        if not getattr(self, "_pending_hide_after_pout", False):
            return False
        ctrl = self._get_idle_pout()
        if ctrl.state != proactive.IdlePoutState.HIDING:
            self._pending_hide_after_pout = False
            return False
        self._pending_hide_after_pout = False
        ctrl.mark_hidden()
        try:
            self._state_manager.request_state(
                state.InteractionState.HIDDEN, respect_priority=True
            )
        except Exception:
            log.debug("Không đặt được InteractionState.HIDDEN", exc_info=True)
        try:
            self._face.set_low_power(True)
        except Exception:
            log.debug("Không bật được low_power khi ẩn", exc_info=True)
        tray = self._ensure_tray_icon()
        if tray is not None:
            try:
                cname = config.get_communication_settings().char_name
                tray.setToolTip(f"{cname} đang dỗi (nhấp hoặc gọi 'Berry' để gọi lại)")
            except Exception:
                pass
        for sub_attr in ("_toolbar", "_control_panel"):
            sub = getattr(self, sub_attr, None)
            if sub is not None:
                try:
                    sub.hide()
                except Exception:
                    pass
        try:
            self.hide()
        except Exception:
            log.debug("Không ẩn được cửa sổ chính xuống khay", exc_info=True)
        if ctrl.settings.keep_wake_word and hasattr(self, "_resume_wake_word_later"):
            try:
                self._resume_wake_word_later(250)
            except Exception:
                log.debug("Không tiếp tục wake-word khi ẩn", exc_info=True)
        log.info("IdlePout: Berry đã ẩn xuống khay hệ thống (nudges=%d)", ctrl.snapshot.nudges_sent)
        return True

    def wake_from_hidden(
        self,
        source: str = "tray",
        *,
        start_listen: bool = False,
    ) -> bool:
        """Handler đánh thức đa kênh thống nhất (wake_word / tray / hotkey / instance)."""
        if getattr(self, "_closing", False):
            return False
        self._pending_hide_after_pout = False
        self._pout_hide_seq = getattr(self, "_pout_hide_seq", 0) + 1
        ctrl = self._get_idle_pout()
        was_pout_hidden = ctrl.is_hidden
        was_hidden = (
            was_pout_hidden
            or self._state_manager.state == state.InteractionState.HIDDEN
            or (hasattr(self, "isVisible") and not self.isVisible())
        )
        scold_line = ctrl.wake(source=source) if was_pout_hidden else None

        try:
            self._face.set_low_power(False)
        except Exception:
            pass
        try:
            self.showNormal()
            self.raise_()
            self.activateWindow()
        except Exception:
            log.debug("Không đưa cửa sổ Berry lên trước được", exc_info=True)

        tray = getattr(self, "_tray_icon", None)
        if tray is not None:
            try:
                tray.setToolTip(config.get_communication_settings().char_name)
            except Exception:
                pass

        try:
            if self._state_manager.state == state.InteractionState.HIDDEN:
                self._state_manager.request_state(
                    state.InteractionState.WAKING_UP, respect_priority=False
                )
                self._state_manager.request_state(
                    state.InteractionState.IDLE, respect_priority=False
                )
        except Exception:
            log.debug("Không thoát được trạng thái HIDDEN", exc_info=True)

        try:
            self._companion.note_interaction()
            self._proactive.note_activity()
        except Exception:
            pass

        if scold_line is not None:
            hold = float(ctrl.settings.scold_hold_sec)
            in_quiet = self._in_quiet_hours() or bool(getattr(self, "_quiet_mode", False))
            voice_on = bool(getattr(self, "_voice_enabled", False)) and not in_quiet
            try:
                self._set_emotion("gian_doi", hold_seconds=hold, instant=True)
                self._face.trigger_action("cai_yeu")
            except Exception:
                log.debug("Không đặt được biểu cảm dỗi khi thức dậy", exc_info=True)

            if voice_on:
                if start_listen:
                    self._pending_listen_after_scold = True
                self._emit_proactive(scold_line)
            else:
                self._pending_listen_after_scold = False
                chat_win = getattr(self, "_chat_window", None)
                if chat_win is not None and hasattr(chat_win, "set_status"):
                    try:
                        chat_win.set_status(scold_line.reply)
                    except Exception:
                        pass
                if start_listen and hasattr(self, "_start_listen"):
                    QTimer.singleShot(
                        350,
                        self,
                        lambda: None
                        if getattr(self, "_closing", False)
                        else self._start_listen(),
                    )

            scold_seq = getattr(self, "_pout_scold_seq", 0) + 1
            self._pout_scold_seq = scold_seq

            def _end_scold(s: int = scold_seq) -> None:
                if getattr(self, "_closing", False):
                    return
                if s != getattr(self, "_pout_scold_seq", s):
                    return
                ctrl.finish_scold()
                if not self._busy and not self._listening and not self._speaking:
                    try:
                        self._face.set_expression(DEFAULT)
                    except Exception:
                        pass

            QTimer.singleShot(int(hold * 1000), self, _end_scold)
            log.info("IdlePout: thức dậy qua [%s] -> %s", source, scold_line.reply[:80])
        elif start_listen and hasattr(self, "_start_listen"):
            self._start_listen()
        return was_hidden

    def _show_reminder_toast(self, title: str, message: str) -> bool:
        """Hiển thị Windows Toast qua QSystemTrayIcon nếu tray khả dụng."""
        tray = self._ensure_tray_icon()
        if tray is None:
            return False
        try:
            cname = config.get_communication_settings().char_name
            toast_title = title or f"{cname} — Nhắc lịch"
            icon_enum = getattr(QSystemTrayIcon, "MessageIcon", None)
            if icon_enum is not None:
                tray.showMessage(
                    toast_title,
                    message,
                    icon_enum.Information,
                    8000,
                )
            else:
                tray.showMessage(toast_title, message)
            return True
        except Exception:
            log.exception("Không hiển thị được Windows Toast nhắc lịch")
            return False

    def _release_reminder_items(self, items: list[dict]) -> None:
        """Hoàn tác trạng thái đã nhắc để chu kỳ sau phát lại."""
        if not items:
            return
        worker = getattr(self, "_scheduler", None)
        release = getattr(worker, "_release_items", None)
        if callable(release):
            try:
                release(items)
                return
            except Exception:
                log.exception("Không hoàn tác được nhắc lịch qua scheduler")
        for item in items:
            event_id = item.get("event_id")
            trigger_date = item.get("trigger_date")
            if event_id is None or not trigger_date:
                continue
            try:
                db.release_reminder(event_id, trigger_date)
            except Exception:
                log.exception(
                    "Không hoàn tác được nhắc lịch %s ngày %s",
                    event_id,
                    trigger_date,
                )

    def on_reminder(self, payload) -> bool:
        """Giao một thông báo nhắc lịch qua nhiều kênh.

        - Luôn đẩy chat card + lưu lịch sử hội thoại.
        - Gọi Windows Toast qua tray icon nếu khả dụng.
        - Chỉ phát TTS khi giọng nói đang bật.
        - Nếu cả kênh hiển thị (card/toast) lẫn TTS đều thất bại, hoàn tác
          ``reminder_sent_log`` để chu kỳ quét sau nhắc lại.
        """
        if isinstance(payload, str):
            payload = {
                "message": payload,
                "kind": "reminder",
                "title": "",
                "items": [],
            }
        if not isinstance(payload, dict):
            log.warning("Bỏ qua payload nhắc lịch không hợp lệ: %r", type(payload))
            return False
        message = str(payload.get("message") or "").strip()
        if not message:
            return False
        kind = str(payload.get("kind") or "reminder")
        title = str(payload.get("title") or "Nhắc lịch")
        items = [item for item in (payload.get("items") or []) if isinstance(item, dict)]
        voice_enabled = bool(getattr(self, "_voice_enabled", False))
        in_quiet = self._in_quiet_hours()
        allow_audio = voice_enabled and not in_quiet

        try:
            if allow_audio:
                self._set_processing_state(PROCESSING_RESPONDING)
            self._set_emotion("nhac_nho", hold_seconds=6.0)
            self._face.set_idle_actions(self._idle_enabled)
        except Exception:
            log.debug("Không cập nhật được trạng thái giao diện nhắc lịch", exc_info=True)

        # Kênh hiển thị chính: chat card.
        card_ok = False
        chat_window = getattr(self, "_chat_window", None)
        if chat_window is not None and hasattr(chat_window, "append_system_notice"):
            try:
                chat_window.append_system_notice(message)
                card_ok = True
            except Exception:
                log.exception("Không đẩy được chat card nhắc lịch")

        # Lưu vết lịch sử hội thoại.
        history_ok = False
        history = getattr(self, "_history", None)
        if isinstance(history, list):
            try:
                history.append(
                    {
                        "role": "assistant",
                        "content": message,
                        "kind": kind,
                        history_cleanup.STAMP_KEY: datetime.now().isoformat(
                            timespec="seconds"
                        ),
                    }
                )
                trimmed = trim_history(history, 100)
                if len(trimmed) != len(history):
                    history[:] = trimmed
                if hasattr(self, "_save_history_async"):
                    self._save_history_async()
                elif hasattr(self, "_save_json"):
                    self._save_json(config.HISTORY_PATH, history)
                history_ok = True
                if chat_window is not None and hasattr(chat_window, "set_history"):
                    try:
                        visible = (
                            bool(chat_window.isVisible())
                            if hasattr(chat_window, "isVisible")
                            else False
                        )
                        if visible:
                            chat_window.set_history(history)
                    except Exception:
                        log.debug("Không cập nhật được khung chat", exc_info=True)
            except Exception:
                log.exception("Không lưu được lịch sử nhắc lịch")

        # Kênh dự phòng: Windows Toast (bỏ qua trong Giờ yên tĩnh để chặn âm hệ thống).
        toast_ok = False
        if not in_quiet:
            try:
                toast_ok = bool(self._show_reminder_toast(title, message))
            except Exception:
                log.exception("Không gọi được Windows Toast nhắc lịch")

        # TTS chỉ khi giọng nói bật và ngoài Giờ yên tĩnh.
        tts_started = False
        if allow_audio:
            try:
                self._speak(message, "nhac_nho")
                tts_started = True
            except Exception:
                log.exception("Không phát được TTS nhắc lịch")
        try:
            self._schedule_reset(10)
        except Exception:
            log.debug("Không hẹn được reset biểu cảm sau nhắc lịch", exc_info=True)

        display_ok = card_ok or toast_ok
        if not display_ok and not tts_started:
            log.warning(
                "Không kênh nào phát được nhắc lịch; hoàn tác để nhắc lại: %s",
                message[:80],
            )
            self._release_reminder_items(items)
            return False
        if not display_ok and tts_started:
            # TTS chạy nền; nếu phát thất bại, _on_tts_finished sẽ hoàn tác.
            self._pending_reminder_delivery = {
                "items": items,
                "payload": payload,
                "history_ok": history_ok,
            }
        else:
            self._pending_reminder_delivery = None
        log.info(
            "Nhắc lịch [%s]: card=%s history=%s toast=%s tts=%s",
            kind,
            card_ok,
            history_ok,
            toast_ok,
            tts_started,
        )
        return True

    def _is_user_busy_for_proactive(self) -> bool:
        """True nếu người dùng hoặc Berry đang bận (nhập chữ, mic, STT, TTS, đăng ký giọng, đọc tài liệu)."""
        if self._busy or self._listening or self._speaking:
            return True
        for attr in ("_worker", "_listen_worker", "_tts_worker", "_enroll_worker", "_stt_test_worker", "_doc_worker"):
            worker = getattr(self, attr, None)
            try:
                if worker is not None and worker.isRunning():
                    return True
            except RuntimeError:
                log.debug("Không kiểm tra được trạng thái worker cũ", exc_info=True)
        if time.monotonic() - getattr(self, "_last_typing_ts", 0.0) < getattr(
            self, "_typing_grace_seconds", 6.0
        ):
            return True
        try:
            if self._chat_window.isVisible() and self._chat_window.has_draft():
                return True
        except Exception:
            log.debug("Không đọc được trạng thái cửa sổ chat", exc_info=True)
        return False

    def _check_proactive(self) -> None:
        """Nhịp 1 giây: hồi tính cách, tính trạng thái và thỉnh thoảng chủ động.

        Không gọi LLM, không random quá mức: mọi quyết định nằm trong
        ``ProactiveEngine`` (Python thuần), còn giao diện chỉ nhận một câu
        thoại đã chuẩn hoá.
        """
        now_mono = time.monotonic()
        dt = now_mono - getattr(self, "_last_proactive_tick", now_mono)
        self._last_proactive_tick = now_mono
        try:
            idle = self._companion.seconds_since_interaction()
        except Exception:
            idle = 0.0

        try:
            self._personality.tick(dt, idle)
        except Exception:
            log.debug("Personality tick lỗi", exc_info=True)

        if self._is_user_busy_for_proactive():
            return
        if self._state_manager.state in (
            state.InteractionState.ERROR,
            state.InteractionState.HIDDEN,
        ):
            return

        quiet = bool(getattr(self, "_quiet_mode", False))
        try:
            self._companion.evaluate(
                listening=self._listening,
                thinking=self._busy,
                speaking=self._speaking,
                chat_open=self._chat_window.isVisible() or self._input_visible,
            )
            idle = self._companion.seconds_since_interaction()
        except Exception:
            return

        pout_ctrl = self._get_idle_pout()
        if pout_ctrl.settings.enabled:
            in_quiet = quiet or self._in_quiet_hours() or self._proactive.paused
            fullscreen = self._is_fullscreen_app_active()
            pout_state, pout_line = pout_ctrl.evaluate(
                idle,
                busy=False,
                quiet=in_quiet,
                fullscreen=fullscreen,
                now_mono=now_mono,
            )
            if pout_line is not None:
                if pout_state == proactive.IdlePoutState.NUDGE_2 and pout_ctrl.settings.use_llm_nudge2:
                    has_ctx = bool(self._last_user_text) or len(self._history) >= 2
                    if has_ctx and self._start_proactive_dialogue(
                        proactive.ProactiveState.PLAYFUL, idle
                    ):
                        self._pending_pout_nudge2_fallback = pout_line
                        return
                if pout_state == proactive.IdlePoutState.HIDING:
                    self._pending_hide_after_pout = True
                    voice_on = bool(getattr(self, "_voice_enabled", False)) and not in_quiet
                    if voice_on:
                        self._emit_proactive(pout_line)
                        self._schedule_complete_hide_to_tray(8000)
                    else:
                        try:
                            self._set_emotion("gian_doi", hold_seconds=2.5, instant=True)
                            self._face.trigger_action("cai_yeu")
                        except Exception:
                            pass
                        self._schedule_complete_hide_to_tray(1800)
                    return
                # NUDGE_1 hoặc NUDGE_2 (dùng kho mẫu)
                if bool(getattr(self, "_voice_enabled", False)) and not in_quiet:
                    self._emit_proactive(pout_line)
                else:
                    try:
                        self._set_emotion(pout_line.emotion, hold_seconds=3.5, instant=True)
                        if pout_line.action:
                            self._queue_face_action(pout_line.action)
                        if hasattr(self, "_chat_window") and self._chat_window is not None:
                            self._chat_window.set_status(pout_line.reply)
                    except Exception:
                        pass
                return
            if pout_ctrl.is_pouting_flow:
                return

        p_state = self._proactive.state_for_ui(idle)
        if p_state != self._proactive_state:
            previous = self._proactive_state
            self._proactive_state = p_state
            self._on_proactive_state_changed(previous, p_state, quiet=quiet)

        if quiet or self._proactive.paused:
            return
        if p_state in (
            proactive.ProactiveState.ACTIVE,
            proactive.ProactiveState.WAITING,
        ):
            return
        if idle < config.PROACTIVE_CURIOUS_AFTER:
            return
        if not self._proactive.should_emit(now_mono, idle):
            return
        if (
            getattr(self, "_proactive_dialogue_pending", False)
            or (
                self._proactive_dialogue_worker is not None
                and self._proactive_dialogue_worker.isRunning()
            )
        ):
            return
        try:
            if not self._speaking:
                self._set_emotion(
                    {
                        proactive.ProactiveState.CURIOUS: "to_mo",
                        proactive.ProactiveState.PLAYFUL: "tinh_nghich",
                        proactive.ProactiveState.SLEEPY: "buon_ngu",
                    }.get(p_state, "binh_thuong"),
                    hold_seconds=0.0,
                    instant=True,
                )
        except Exception:
            log.debug("Phản xạ trước khi sinh câu chủ động lỗi", exc_info=True)
        if self._start_proactive_dialogue(p_state, idle):
            return
        try:
            has_recent_topic = bool(self._last_user_text) or len(self._history) >= 2
            line = self._proactive.pick_line(
                p_state,
                has_recent_topic=has_recent_topic,
                mood_label=self._personality.mood_label(),
                idle_seconds=idle,
                recent_history=self._history[-6:],
            )
        except Exception:
            log.debug("Chọn câu chủ động lỗi", exc_info=True)
            return
        if self._emit_proactive(line):
            self._proactive.mark_emitted(line, now_mono, p_state)

    def _purge_history_async(self) -> None:
        """Dọn lịch sử trò chuyện quá hạn trong QThread (không chặn UI).

        Module ``history_cleanup`` tự chống chạy chồng và tự giãn khoảng cách,
        nên gọi từ timer định kỳ hay lúc khởi động đều an toàn. Sau khi dọn,
        nạp lại lịch sử trong RAM từ đĩa nếu file đã bị gọt bớt.
        """
        if getattr(self, "_closing", False):
            return
        if (
            config.CHAT_HISTORY_RETENTION_DAYS <= 0
            and int(getattr(config, "MEMORY_RETENTION_DAYS", 0) or 0) <= 0
        ):
            return
        if self._history_cleanup_worker is not None and self._history_cleanup_worker.isRunning():
            return
        # Dọn proactive_history (SQLite) ở luồng nền sau khi flush _HistorySaveWorker;
        # phần chat_history.json được lọc trực tiếp trên self._history rồi ghi qua
        # _HistorySaveWorker để duy nhất 1 luồng ghi JSON -> không bao giờ mất tin mới.
        # Ký ức tạm hết hạn cũng được dọn trong cùng luồng nền này.
        worker = _HistoryCleanupWorker(
            self,
            flush_fn=self._prepare_background_cleanup,
            purge_json=False,
        )
        worker.result_ready.connect(self._on_history_cleanup_done)
        worker.finished.connect(lambda w=worker: self._clear_history_cleanup_worker(w))
        worker.finished.connect(worker.deleteLater)
        self._history_cleanup_worker = worker
        worker.start()

    def _clear_history_cleanup_worker(self, worker) -> None:
        if self._history_cleanup_worker is worker:
            self._history_cleanup_worker = None

    def _prepare_background_cleanup(self) -> None:
        """Chạy trong QThread của cleanup: flush JSON rồi dọn ký ức tạm hết hạn.

        Nhờ chạy trong luồng nền, cả thao tác ghi file lẫn SQLite đều không
        chặn GUI. ``prune_old_memories`` chỉ vô hiệu hóa mềm ký ức tạm thời
        quá hạn, giữ nguyên ký ức đã ghim và ký ức ổn định.
        """
        if hasattr(self, "_flush_history_save"):
            try:
                self._flush_history_save(3000)
            except Exception:
                log.debug("Flush lịch sử trước khi dọn lỗi", exc_info=True)
        self._prune_expired_memories()

    def _prune_expired_memories(self) -> int:
        """Vô hiệu hóa ký ức tạm thời quá ``MEMORY_RETENTION_DAYS`` ngày."""
        days = int(getattr(config, "MEMORY_RETENTION_DAYS", 0) or 0)
        if days <= 0:
            return 0
        try:
            removed = memory.prune_old_memories(max_age_days=days)
        except Exception:
            log.debug("Dọn ký ức tạm thời lỗi", exc_info=True)
            return 0
        if removed > 0:
            log.info("Dọn ký ức tạm thời quá %d ngày: %d dòng", days, removed)
        return removed

    def _on_history_cleanup_done(self, result) -> None:
        if getattr(self, "_closing", False):
            return
        if not isinstance(result, dict) or result.get("skipped"):
            return
        try:
            days = int(result.get("days") or history_cleanup.retention_days())
            kept, removed = history_cleanup.purge_history_list(
                self._history, days=days
            )
            if removed <= 0:
                return
            kept = trim_history(kept, 100)
            self._history[:] = kept
            if hasattr(self, "_save_history_async"):
                self._save_history_async()
            else:
                self._save_json(config.HISTORY_PATH, self._history)
            try:
                self._chat_window.set_history(self._history)
            except Exception:
                log.debug("Không cập nhật được cửa sổ chat", exc_info=True)
        except Exception:
            log.debug("Cập nhật lịch sử sau dọn dẹp lỗi", exc_info=True)

    def _start_proactive_dialogue(
        self,
        p_state: proactive.ProactiveState,
        idle: float,
    ) -> bool:
        """Chạy LLM trong QThread riêng để sinh câu chủ động có ngữ cảnh.

        Trả False ngay nếu LLM bị tắt qua config hoặc xác suất bỏ qua được
        chọn, để caller dùng fallback cục bộ. Chỉ một request chạy tại một
        thời điểm; nếu người dùng tương tác trong lúc chờ thì kết quả bị bỏ.
        """
        if getattr(self, "_closing", False):
            return False
        if self._busy or (self._worker is not None and self._worker.isRunning()):
            return False
        if not config.PROACTIVE_USE_LLM or not dialogue.OLLAMA_OK:
            return False
        if (
            self._proactive_dialogue_worker is not None
            and self._proactive_dialogue_worker.isRunning()
        ):
            return False
        now_mono = time.monotonic()
        last_llm_ts = getattr(self, "_last_proactive_llm_ts", float("-inf"))
        if (now_mono - last_llm_ts) < float(config.PROACTIVE_LLM_MIN_INTERVAL):
            return False
        import random as _random

        if _random.random() > float(config.PROACTIVE_LLM_PROBABILITY):
            return False
        self._last_proactive_llm_ts = now_mono
        try:
            has_recent_topic = bool(self._last_user_text) or len(self._history) >= 2
            topic_group, attention_style, attempt_num = (
                self._proactive.select_next_topic_and_style(
                    has_recent_topic=has_recent_topic
                )
            )
            snapshot = dialogue.build_context(
                list(self._history),
                state=p_state.value,
                idle_seconds=idle,
                personality_engine=self._personality,
                memory_retriever=self._proactive_memory_retriever,
                hour=datetime.now().hour,
                topic_group=topic_group,
                attention_style=attention_style,
                attempt_number=attempt_num,
            )
        except Exception:
            log.debug("build_context lỗi", exc_info=True)
            return False
        self._proactive_dialogue_pending = True
        gen = getattr(self, "_proactive_gen", 0) + 1
        self._proactive_gen = gen
        worker = _ProactiveDialogueWorker(
            self,
            snapshot,
            recent_texts=list(self._proactive._recent_texts),
        )
        worker.result_ready.connect(lambda r, g=gen: self._on_proactive_dialogue_done(r, gen=g))
        worker.finished.connect(lambda w=worker: self._clear_proactive_dialogue_worker(w))
        worker.finished.connect(worker.deleteLater)
        self._proactive_dialogue_worker = worker
        worker.start()
        return True

    def _clear_proactive_dialogue_worker(self, worker) -> None:
        if self._proactive_dialogue_worker is worker:
            self._proactive_dialogue_worker = None

    def _proactive_memory_retriever(self, query: str, limit: int):
        """Kết nối Context Builder sang kho ký ức SQLite hiện có."""
        try:
            rows = memory.recall_memories(query, limit=limit)
        except Exception:
            log.debug("recall_memories lỗi", exc_info=True)
            return []
        facts = []
        for row in rows or []:
            if isinstance(row, str):
                facts.append(row)
            elif isinstance(row, dict):
                facts.append(str(row.get("content") or ""))
            else:
                facts.append(str(getattr(row, "content", row)))
        return [f for f in facts if f]

    def _on_proactive_dialogue_done(self, reply, *, gen: int | None = None) -> None:
        if gen is not None and gen != getattr(self, "_proactive_gen", gen):
            return
        self._proactive_dialogue_pending = False
        if getattr(self, "_closing", False):
            return
        try:
            idle = self._companion.seconds_since_interaction()
        except Exception:
            return
        pending_nudge2 = getattr(self, "_pending_pout_nudge2_fallback", None)
        self._pending_pout_nudge2_fallback = None
        if reply is None:
            if pending_nudge2 is not None:
                self._emit_proactive(pending_nudge2)
                return
            self._emit_local_proactive_fallback(idle)
            return
        if idle < config.PROACTIVE_CURIOUS_AFTER:
            return
        if self._is_user_busy_for_proactive():
            return
        if self._quiet_mode or self._proactive.paused:
            return
        if not self._emit_proactive(reply):
            return
        if pending_nudge2 is not None:
            try:
                self._get_idle_pout().record_custom_nudge(reply.reply)
            except Exception:
                pass
        p_state = self._proactive.state_for_ui(idle)
        self._proactive.mark_emitted(reply, time.monotonic(), p_state)

    def _emit_local_proactive_fallback(self, idle: float) -> None:
        """Phát câu cục bộ khi LLM không trả câu dùng được."""
        if idle < config.PROACTIVE_CURIOUS_AFTER:
            return
        if self._is_user_busy_for_proactive():
            return
        if getattr(self, "_quiet_mode", False) or self._proactive.paused:
            return
        p_state = self._proactive.state_for_ui(idle)
        if p_state in (
            proactive.ProactiveState.ACTIVE,
            proactive.ProactiveState.WAITING,
        ):
            return
        try:
            has_recent_topic = bool(self._last_user_text) or len(self._history) >= 2
            line = self._proactive.pick_line(
                p_state,
                has_recent_topic=has_recent_topic,
                mood_label=self._personality.mood_label(),
                idle_seconds=idle,
                recent_history=self._history[-6:],
            )
        except Exception:
            log.debug("Fallback chủ động lỗi", exc_info=True)
            return
        if self._emit_proactive(line):
            self._proactive.mark_emitted(line, time.monotonic(), p_state)

    def _on_proactive_state_changed(
        self,
        previous: proactive.ProactiveState,
        current: proactive.ProactiveState,
        *,
        quiet: bool = False,
    ) -> None:
        """Phản ứng hình thể nhẹ khi đổi trạng thái; không nói, không gọi LLM.

        Biểu cảm nền bám theo trạng thái (tò mò / tinh nghịch / buồn ngủ) để
        khuôn mặt và lời thoại chủ động cùng một tâm trạng.
        """
        if self._busy or self._listening:
            return
        if quiet:
            return
        try:
            if current == proactive.ProactiveState.ACTIVE:
                self._face.set_low_power(False)
                if not self._speaking:
                    self._face.set_expression(DEFAULT)
                log.info(
                    "Proactive state: %s -> %s",
                    getattr(previous, "value", previous),
                    getattr(current, "value", current),
                )
                return
            if self._speaking:
                return
            if current == proactive.ProactiveState.CURIOUS:
                self._face.set_low_power(False)
                self._face.look("LOOK_FORWARD", hold=2.5)
                self._face.react_expression("to_mo", priority=PRIORITY_IDLE_STATE)
                self._face.trigger_action("nghieng_to_mo")
            elif current == proactive.ProactiveState.PLAYFUL:
                self._face.set_low_power(False)
                self._face.look("LOOK_FORWARD", hold=2.0)
                self._face.react_expression("tinh_nghich", priority=PRIORITY_IDLE_STATE)
                self._face.trigger_action("nhay_mat")
            elif current == proactive.ProactiveState.SLEEPY:
                self._face.react_expression("buon_ngu", priority=PRIORITY_IDLE_STATE)
                self._face.trigger_action("ngap")
                self._face.set_low_power(True)
            elif current == proactive.ProactiveState.WAITING:
                self._face.set_low_power(False)
                if not self._speaking and self._face.expression() != "binh_thuong":
                    self._face.set_expression(DEFAULT, priority=PRIORITY_IDLE_STATE)
            log.info(
                "Proactive state: %s -> %s",
                getattr(previous, "value", previous),
                getattr(current, "value", current),
            )
        except Exception:
            log.debug("Phản ứng chuyển trạng thái lỗi", exc_info=True)

    def _emit_proactive(self, line: personality.CompanionReply) -> bool:
        """Phát một câu chủ động cục bộ (TTS nếu bật) và đồng bộ animation."""
        if not isinstance(line, personality.CompanionReply) or not line.reply:
            return False
        if self._is_user_busy_for_proactive():
            return False
        if getattr(self, "_quiet_mode", False) or self._proactive.paused:
            return False
        self._proactive_speech_active = True
        self._last_was_voice = False
        try:
            self._set_processing_state(PROCESSING_RESPONDING)
            self._face.set_low_power(False)
            hold = max(4.0, 2.0 + 3.0 * line.intensity)
            self._set_emotion(line.emotion, hold_seconds=hold)
            if line.action:
                self._queue_face_action(line.action)
            self._speak(line.reply, line.emotion)
            self._history.append(
                {
                    "role": "assistant",
                    "content": line.reply,
                    "kind": "proactive",
                    history_cleanup.STAMP_KEY: datetime.now().isoformat(
                        timespec="seconds"
                    ),
                }
            )
            trimmed = trim_history(self._history, 100)
            if len(trimmed) != len(self._history):
                self._history[:] = trimmed
            if hasattr(self, "_save_history_async"):
                self._save_history_async()
            else:
                self._save_json(config.HISTORY_PATH, self._history)
            if self._chat_window.isVisible():
                self._chat_window.set_history(self._history)
            self._schedule_reset(7)
            log.info(
                "Proactive [%s]: %s",
                line.topic or "general",
                line.reply[:220],
            )
            return True
        except Exception:
            self._proactive_speech_active = False
            log.exception("Không phát được câu chủ động")
            return False

    def _cancel_proactive_speech(self) -> None:
        """Dừng ngay câu chủ động đang phát HOẶC đang chờ LLM."""
        self._proactive_gen = getattr(self, "_proactive_gen", 0) + 1
        if getattr(self, "_proactive_dialogue_pending", False):
            self._proactive_dialogue_pending = False
            worker = self._proactive_dialogue_worker
            if worker is not None:
                try:
                    if worker.isRunning():
                        worker.quit()
                        worker.wait(20)
                    if worker.isRunning():
                        if worker not in self._retired_workers:
                            self._retired_workers.append(worker)
                        try:
                            worker.finished.connect(self._retire_worker)
                        except Exception:
                            log.debug("Không nối được finished cho proactive worker đã nghỉ", exc_info=True)
                except RuntimeError:
                    log.debug("Worker proactive đã bị hủy trước khi retire", exc_info=True)
            self._proactive_dialogue_worker = None
        if not getattr(self, "_proactive_speech_active", False):
            return
        self._proactive_speech_active = False
        try:
            if self._speaking:
                self._voice_engine.stop()
                stop_speaking()
                self._speaking = False
                self._face.set_speaking(False)
            self._set_processing_state(PROCESSING_IDLE)
            self._resume_wake_word_later(200)
        except Exception:
            log.debug("Hủy câu chủ động lỗi", exc_info=True)

    def _note_user_activity(self, *, greet_on_return: bool = False) -> None:
        """Ghi nhận tương tác và cập nhật Activity NGAY để FPS khôi phục tức thì.

        note_interaction() chỉ cập nhật mốc thời gian; evaluate() mới tính lại
        mode và phát mode_changed nếu từ RESTING -> ACTIVE. Nhờ đó không phải
        chờ nhịp timer.
        """
        try:
            idle_before = self._companion.seconds_since_interaction()
        except Exception:
            idle_before = 0.0
        self._cancel_proactive_speech()
        self._pending_hide_after_pout = False
        self._pending_listen_after_scold = False
        self._pout_hide_seq = getattr(self, "_pout_hide_seq", 0) + 1
        try:
            self._get_idle_pout().note_activity()
        except Exception:
            pass
        try:
            self._companion.note_interaction()
            self._companion.evaluate(
                listening=self._listening,
                thinking=self._busy,
                speaking=self._speaking,
                chat_open=self._chat_window.isVisible() or self._input_visible,
            )
            self._proactive.note_activity()
            if self._state_manager.state in (
                state.InteractionState.SLEEPING,
                state.InteractionState.RESTING,
            ):
                self._state_manager.wake_up()
            prev_p_state = self._proactive_state
            if prev_p_state in (
                proactive.ProactiveState.CURIOUS,
                proactive.ProactiveState.PLAYFUL,
                proactive.ProactiveState.SLEEPY,
            ):
                self._proactive_state = proactive.ProactiveState.WAKE_UP
                log.info(
                    "Proactive state: %s -> %s -> ACTIVE",
                    proactive.canonical_stage(prev_p_state),
                    proactive.ProactiveState.WAKE_UP.value,
                )
            if self._proactive_state != proactive.ProactiveState.ACTIVE:
                self._proactive_state = proactive.ProactiveState.ACTIVE
            self._face.set_low_power(False)
            self._last_typing_ts = 0.0
            expr_now = self._face.expression()
            if not self._listening and not self._speaking:
                self._face.look("LOOK_FORWARD", hold=1.5)
                if idle_before >= config.PROACTIVE_SLEEPY_AFTER:
                    self._face.react_expression(
                        "vui", intensity=0.72, priority=PRIORITY_INSTANT, hold_seconds=2.5
                    )
                    self._face.trigger_action("wake_up")
                elif idle_before >= config.PROACTIVE_PLAYFUL_AFTER:
                    self._face.react_expression(
                        "tinh_nghich", intensity=0.65, priority=PRIORITY_INSTANT, hold_seconds=2.0
                    )
                elif idle_before >= config.PROACTIVE_CURIOUS_AFTER:
                    self._face.react_expression(
                        "to_mo", intensity=0.60, priority=PRIORITY_INSTANT, hold_seconds=2.0
                    )
                elif expr_now == "buon_ngu":
                    self._face.react_expression("vui", intensity=0.55, priority=PRIORITY_INSTANT, hold_seconds=1.5)
        except Exception:
            log.exception("Cập nhật activity thất bại")

        if greet_on_return:
            self._maybe_return_greeting(idle_before)

    def _maybe_return_greeting(self, idle_before: float) -> None:
        """Chào mừng khi người dùng quay lại sau thời gian dài (có cooldown)."""
        if (
            getattr(self, "_quiet_mode", False)
            or self._proactive.paused
            or not self._proactive.enabled
            or not self._proactive.settings.return_greeting_enabled
        ):
            return
        if idle_before < self._proactive.settings.playful_after:
            return
        if self._busy or self._speaking or self._listening:
            return
        try:
            line = self._proactive.return_greeting(
                idle_before, time.monotonic()
            )
        except Exception:
            log.debug("Tạo lời chào quay lại lỗi", exc_info=True)
            return
        if line is not None:
            QTimer.singleShot(
                120,
                self,
                lambda: None if getattr(self, "_closing", False) else self._emit_proactive(line),
            )

    def _on_interaction_state_changed(self, new_state: str, _old_state: str) -> None:
        """Đồng bộ ánh mắt, lip sync và low-power theo trạng thái chính."""
        face = getattr(self, "_face", None)
        if face is None:
            return
        try:
            face.set_interaction_mode(new_state)
            if new_state == state.InteractionState.INTERRUPTED.value:
                face.set_mouth_open(0.0)
                face.set_speaking(False)
            elif new_state == state.InteractionState.SLEEPING.value:
                face.set_low_power(True)
            elif new_state in (
                state.InteractionState.WAKING_UP.value,
                state.InteractionState.LISTENING.value,
                state.InteractionState.THINKING.value,
                state.InteractionState.SPEAKING.value,
            ):
                face.set_low_power(False)
        except Exception:
            log.debug("Đồng bộ giao diện theo StateManager lỗi", exc_info=True)

    def _on_idle_stage_changed(self, stage_value: str) -> None:
        """Áp hành vi Idle & Daily Life (không ghi đè khi nghe/nghĩ/nói)."""
        face = getattr(self, "_face", None)
        if face is None:
            return
        try:
            if self._busy or self._speaking or self._listening:
                return
            if stage_value == behavior.IdleStage.SLEEPING.value:
                if self._state_manager.request_state(
                    state.InteractionState.SLEEPING, respect_priority=True
                ):
                    face.set_low_power(True)
                    if not getattr(self, "_quiet_mode", False):
                        face.set_expression(
                            "ngu", priority=PRIORITY_IDLE_STATE
                        )
            elif stage_value == behavior.IdleStage.SLEEPY.value:
                if not getattr(self, "_quiet_mode", False):
                    face.set_expression(
                        "buon_ngu", priority=PRIORITY_IDLE_STATE
                    )
            elif stage_value == behavior.IdleStage.WAKING_UP.value:
                self._state_manager.wake_up()
                face.set_low_power(False)
                face.look("LOOK_FORWARD", hold=1.5)
            elif stage_value == behavior.IdleStage.ACTIVE.value:
                if self._state_manager.state in (
                    state.InteractionState.WAKING_UP,
                    state.InteractionState.SLEEPING,
                    state.InteractionState.RESTING,
                ):
                    self._state_manager.request_state(state.InteractionState.IDLE)
                face.set_low_power(False)
        except Exception:
            log.debug("Áp idle stage thất bại", exc_info=True)

    def _apply_companion_settings(self) -> None:
        """Áp dụng cấu hình Companion (eye tracking, idle, lip sync, proactive)."""
        cfg = self._config
        eye_on = bool(cfg.get("eye_tracking_enabled", True))
        idle_on = bool(cfg.get("idle_behavior_enabled", True))
        lip_on = bool(cfg.get("lip_sync_enabled", True))
        proactive_on = bool(
            cfg.get("proactive_enabled", config.PROACTIVE_ENABLED_DEFAULT)
        )
        return_greet_on = bool(
            cfg.get(
                "return_greeting_enabled",
                cfg.get("proactive_greeting", True),
            )
        )
        idle_timeout = float(cfg.get("idle_timeout", behavior.CompanionBehavior.IDLE_TIMEOUT_SECONDS))
        sleep_timeout = float(
            cfg.get(
                "sleep_timeout",
                cfg.get("resting_timeout", behavior.CompanionBehavior.SLEEP_TIMEOUT_SECONDS),
            )
        )
        proactive_level = str(
            cfg.get("proactive_level", config.PROACTIVE_ATTENTION_LEVEL)
        ).strip().upper()
        if proactive_level not in proactive.ATTENTION_LEVELS:
            proactive_level = "HIGH"
        raw_cd = cfg.get("proactive_cooldown")
        if raw_cd is None or (proactive_level == "HIGH" and int(raw_cd) == 90):
            proactive_cd = float(config.PROACTIVE_MIN_GAP)
        else:
            proactive_cd = max(10.0, float(raw_cd))
        qh_enabled = bool(cfg.get("quiet_hours_enabled", False))
        qh_start = cfg.get("quiet_hours_start", 23)
        qh_end = cfg.get("quiet_hours_end", 7)

        if getattr(self, "_face", None) is not None:
            self._face.set_eye_tracking_enabled(eye_on)
            self._face.set_lip_sync_enabled(lip_on)
        if getattr(self, "_voice_engine", None) is not None:
            self._voice_engine.set_lip_sync_enabled(lip_on)
        self._companion.configure(
            idle_behavior_enabled=idle_on,
            idle_timeout=idle_timeout,
            sleep_timeout=sleep_timeout,
            resting_seconds=max(sleep_timeout, 60.0),
            proactive=proactive_on and proactive_level != "OFF",
        )
        self._proactive.configure(
            enabled=proactive_on,
            return_greeting_enabled=return_greet_on,
            min_gap=proactive_cd,
            max_gap=max(proactive_cd + 10.0, proactive_cd * 1.8),
            quiet_hours_enabled=qh_enabled,
            quiet_hours_start=qh_start,
            quiet_hours_end=qh_end,
            frequency_level=proactive_level,
        )
        pout_ctrl = self._get_idle_pout()
        pout_ctrl.configure(
            enabled=bool(cfg.get("idle_pout_enabled", config.IDLE_POUT_ENABLED)),
            nudge_1_sec=float(cfg.get("idle_pout_nudge_1_sec", config.IDLE_POUT_NUDGE_1_SEC)),
            nudge_2_sec=float(cfg.get("idle_pout_nudge_2_sec", config.IDLE_POUT_NUDGE_2_SEC)),
            hide_sec=float(cfg.get("idle_pout_hide_sec", config.IDLE_POUT_HIDE_SEC)),
            scold_hold_sec=float(cfg.get("idle_pout_scold_hold_sec", config.IDLE_POUT_SCOLD_HOLD_SEC)),
            use_llm_nudge2=bool(cfg.get("idle_pout_use_llm_nudge2", config.IDLE_POUT_USE_LLM_NUDGE2)),
            keep_wake_word=bool(cfg.get("idle_pout_keep_wake_word", config.IDLE_POUT_KEEP_WAKE_WORD)),
            hotkey=str(cfg.get("idle_pout_hotkey", config.IDLE_POUT_HOTKEY) or ""),
        )

        if "memory_enabled" in cfg:
            config.MEMORY_DB_ENABLED = bool(cfg["memory_enabled"])
        if "memory_retention_days" in cfg:
            try:
                config.MEMORY_RETENTION_DAYS = max(0, int(cfg["memory_retention_days"]))
            except (TypeError, ValueError):
                log.debug(
                    "Giá trị memory_retention_days không hợp lệ: %r",
                    cfg.get("memory_retention_days"),
                    exc_info=True,
                )
        if "context_intelligence_enabled" in cfg:
            config.CONTEXT_INTELLIGENCE_ENABLED = bool(cfg["context_intelligence_enabled"])
        if "emotional_response_enabled" in cfg:
            config.EMOTIONAL_RESPONSE_ENABLED = bool(cfg["emotional_response_enabled"])
        comm = config.set_communication_settings(cfg)
        if hasattr(self, "_apply_communication_ui"):
            try:
                self._apply_communication_ui(comm)
            except Exception:
                log.debug("Không đồng bộ được tên nhân vật lên UI", exc_info=True)
        traits_cfg = cfg.get("personality_traits")
        if isinstance(traits_cfg, dict) and getattr(self, "_personality", None) is not None:
            self._personality.configure_traits(
                traits_cfg, persist_now=not getattr(self, "_no_persist", False)
            )

    def eventFilter(self, watched, event) -> bool:
        """Nhận biết người dùng quay lại trong phạm vi cửa sổ Berry (không global hook)."""
        etype = event.type()
        if etype in (
            QEvent.Type.MouseButtonPress,
            QEvent.Type.KeyPress,
            QEvent.Type.WindowActivate,
        ):
            now = time.monotonic()
            if (now - self._last_return_probe_ts) >= 0.4:
                self._last_return_probe_ts = now
                was_resting = self._companion.idle_stage in (
                    behavior.IdleStage.SLEEPY,
                    behavior.IdleStage.SLEEPING,
                )
                self._note_user_activity(greet_on_return=was_resting)
        elif etype == QEvent.Type.MouseMove:
            now = time.monotonic()
            if (now - self._last_return_probe_ts) >= 0.5:
                stage = self._companion.idle_stage
                if stage in (
                    behavior.IdleStage.IDLE,
                    behavior.IdleStage.CURIOUS,
                    behavior.IdleStage.SLEEPY,
                    behavior.IdleStage.SLEEPING,
                ):
                    self._last_return_probe_ts = now
                    was_sleeping = stage in (
                        behavior.IdleStage.SLEEPY,
                        behavior.IdleStage.SLEEPING,
                    )
                    self._note_user_activity(greet_on_return=was_sleeping)
        return super().eventFilter(watched, event)

    def _on_behavior_mode_changed(self, mode_value: str) -> None:
        """Áp FPS (low power) và biểu cảm nghỉ ngay khi Activity đổi.

        Kết nối với CompanionBehavior.mode_changed để FPS khôi phục NGAY khi
        người dùng tương tác trở lại (ACTIVE), không chờ nhịp 60s. Chỉ đổi
        ``setInterval`` của timer sẵn có - không tạo timer mới.
        """
        face = getattr(self, "_face", None)
        if face is None:
            return
        try:
            resting = mode_value == behavior.BehaviorMode.RESTING.value
            face.set_low_power(resting)
            if (
                resting
                and not self._busy
                and not self._speaking
                and not self._listening
                and not getattr(self, "_quiet_mode", False)
                and face.expression() != "buon_ngu"
            ):
                face.set_expression("buon_ngu")
            elif not resting and face.expression() == "buon_ngu":
                face.set_expression(DEFAULT)
        except Exception:
            log.exception("Áp behavior mode thất bại")

