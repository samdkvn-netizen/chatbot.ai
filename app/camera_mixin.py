"""Quản lý camera quan sát cục bộ (tắt mặc định, không lưu ảnh)."""

from __future__ import annotations

import logging
import time

from PySide6.QtCore import QTimer

from app.bootstrap import PROCESSING_RESPONDING
from core import config
from core.camera_perception import CameraPerception

log = logging.getLogger("berry_app.camera")


class CameraMixin:
    """Mixin điều phối CameraPerception cho BerryWindow."""

    def _start_camera(self) -> bool:
        """Bật webcam và bắt đầu theo dõi. Trả về True nếu đã chạy.

        Phải do người dùng chủ động kích hoạt (config hoặc toolbar).
        """
        if not CameraPerception.available():
            self._camera_on = False
            return False
        if self._camera is not None and self._camera.running:
            return True
        self._camera = CameraPerception(
            on_event=self._on_camera_event,
            fps=config.CAMERA_FPS,
            process_width=config.CAMERA_PROCESS_WIDTH,
            camera_index=config.CAMERA_INDEX,
        )
        ok = self._camera.start()
        self._camera_on = bool(ok)
        if ok:
            self._face.set_status("camera: đang quan sát")
            log.info("Camera perception đã bật (fps=%.1f).", config.CAMERA_FPS)
        else:
            self._camera = None
            self._face.set_status("")
        return ok

    def _stop_camera(self) -> None:
        """Tắt webcam và giải phóng thiết bị."""
        cam = self._camera
        self._camera = None
        self._camera_on = False
        self._person_present = None
        if cam is not None:
            try:
                cam.stop()
            except Exception:
                log.exception("Dừng camera lỗi")
        try:
            self._face.set_status("")
        except Exception:
            log.debug("Không xóa được trạng thái mặt khi dừng camera", exc_info=True)

    def _toggle_camera(self) -> None:
        if self._camera_on or (self._camera is not None and self._camera.running):
            self._stop_camera()
            self._toolbar.set_camera(False)
            if getattr(self, "_control_panel", None) is not None:
                self._control_panel.set_camera_enabled(False)
            self._config["camera_enabled"] = False
            self._save_json(config.CONFIG_PATH, self._config)
        else:
            ok = self._start_camera()
            self._toolbar.set_camera(ok)
            if getattr(self, "_control_panel", None) is not None:
                self._control_panel.set_camera_enabled(ok)
            self._config["camera_enabled"] = ok
            if not self._no_persist:
                self._save_json(config.CONFIG_PATH, self._config)

    def _on_camera_event(self, event: dict) -> None:
        """Coordinator: nhận sự kiện camera và quyết định có phản ứng không.

        Chạy trong thread camera -> chuyển an toàn về GUI thread.
        Không gọi Qwen; chỉ cập nhật trạng thái và tối đa chào ngắn.
        """
        if not isinstance(event, dict):
            return
        if getattr(self, "_closing", False):
            return
        now = time.time()
        etype = event.get("type")
        if etype == "error":
            msg = str(event.get("message") or "Camera gặp lỗi.")
            QTimer.singleShot(
                0,
                self,
                lambda: None if getattr(self, "_closing", False) else self._on_camera_error(msg),
            )
            return

        present = bool(event.get("person_present"))
        gesture = event.get("gesture") or "none"
        looking = bool(event.get("looking_toward_screen"))

        def apply() -> None:
            if getattr(self, "_closing", False):
                return
            self._apply_camera_state(present, looking, gesture, now)

        QTimer.singleShot(0, self, apply)

    def _apply_camera_state(self, present: bool, looking: bool, gesture: str, now: float) -> None:
        """Cập nhật trạng thái hiện diện + phản ứng có kiểm soát (GUI thread)."""
        prev = self._person_present
        self._person_present = present

        if present and prev is not True:
            self._note_user_activity()
            if (
                not self._quiet_mode
                and not self._busy
                and not self._speaking
                and not self._listening
                and now - self._camera_last_greet_ts >= config.CAMERA_PRESENCE_GREET_COOLDOWN
            ):
                self._run_camera_greeting("present")
        if not present and prev is True:
            self._camera_left_ts = now

        if (
            gesture == "wave"
            and present
            and now - self._camera_last_wave_ts >= config.CAMERA_WAVE_COOLDOWN
            and not self._quiet_mode
            and not self._busy
            and not self._speaking
            and not self._listening
        ):
            self._camera_last_wave_ts = now
            self._run_camera_greeting("wave")

    def _run_camera_greeting(self, reason: str) -> None:
        """Chào ngắn khi phát hiện người/vẫy tay. Không gọi Qwen.

        Tôn trọng cooldown và các trạng thái bận để không nói liên tục.
        """
        in_quiet_fn = getattr(self, "_in_quiet_hours", None)
        if callable(in_quiet_fn) and in_quiet_fn():
            return
        now = time.time()
        if reason == "present":
            if now - self._camera_last_greet_ts < config.CAMERA_PRESENCE_GREET_COOLDOWN:
                return
            self._camera_last_greet_ts = now
            text = "Ơ bạn tới rồi à, mình ở đây nè."
            emotion = "vui"
        else:
            self._camera_last_greet_ts = now
            text = "Mình thấy bạn vẫy tay nè, chào bạn!"
            emotion = "vui"
        self._set_processing_state(PROCESSING_RESPONDING)
        self._set_emotion(emotion, hold_seconds=4.0)
        self._speak(text, "vui")
        self._schedule_reset(6)

    def _on_camera_error(self, message: str) -> None:
        log.warning("Camera lỗi: %s", message)
        self._camera_on = False
        try:
            self._toolbar.set_camera(False)
            if getattr(self, "_control_panel", None) is not None:
                self._control_panel.set_camera_enabled(False)
        except Exception:
            log.debug("Không cập nhật được nút camera sau lỗi", exc_info=True)
        if not self._busy:
            self._schedule_reset(5)

