"""Voice Engine: unified interface over existing TTS implementation."""

from __future__ import annotations

import logging
import threading
from typing import Optional

from PySide6.QtCore import QObject, Signal

from . import tts

log = logging.getLogger(__name__)


class VoiceEngine(QObject):
    started = Signal()
    finished = Signal(bool)
    status_changed = Signal(str)
    mouth_level_changed = Signal(float)

    def __init__(self, parent=None, *, lip_sync_enabled: bool = True):
        super().__init__(parent)
        self._playing = False
        self._lip_sync_enabled = bool(lip_sync_enabled)
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._thread: Optional[threading.Thread] = None
        tts.set_lip_sync_callback(self._on_audio_level)

    def _safe_emit(self, sig, *args) -> None:
        try:
            sig.emit(*args)
        except RuntimeError:
            pass

    def set_lip_sync_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._lip_sync_enabled = bool(enabled)
        if not enabled:
            self._safe_emit(self.mouth_level_changed, 0.0)

    def lip_sync_enabled(self) -> bool:
        with self._lock:
            return self._lip_sync_enabled

    def _on_audio_level(self, level: float) -> None:
        with self._lock:
            enabled = self._lip_sync_enabled
            playing = self._playing
        if not enabled or not playing or self._cancel.is_set():
            if level <= 0.0:
                self._safe_emit(self.mouth_level_changed, 0.0)
            return
        self._safe_emit(self.mouth_level_changed, max(0.0, min(1.0, float(level))))

    def speak(self, text: str, emotion: Optional[str] = None, generation: Optional[int] = None) -> None:
        if not text:
            self.finished.emit(False)
            return
        self.stop()
        self._cancel.clear()
        with self._lock:
            self._playing = True
        self.started.emit()
        self.status_changed.emit("speaking")
        self._thread = threading.Thread(
            target=self._run, args=(text, emotion, generation), daemon=True, name="berry-voice"
        )
        self._thread.start()

    def _run(self, text, emotion, generation):
        ok = False
        try:
            if self._cancel.is_set():
                return
            ok = tts.speak(text, generation=generation, emotion=emotion)
        except Exception as exc:
            log.exception("VoiceEngine speak failed: %s", exc)
            ok = False
        finally:
            with self._lock:
                self._playing = False
            self._safe_emit(self.mouth_level_changed, 0.0)
            if self._cancel.is_set():
                self._safe_emit(self.finished, False)
            else:
                self._safe_emit(self.finished, ok)
            self._safe_emit(self.status_changed, "idle")

    def stop(self) -> None:
        self._cancel.set()
        tts.stop_speaking()
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=3.0)
        with self._lock:
            self._playing = False
        self._safe_emit(self.mouth_level_changed, 0.0)
        self._safe_emit(self.status_changed, "idle")

    def shutdown(self) -> None:
        """Dừng phát và giải phóng callback lip sync khi đóng ứng dụng."""
        tts.clear_lip_sync_callback(self._on_audio_level)
        self.stop()

    def cancel(self) -> None:
        self.stop()

    def pause(self) -> bool:
        log.info("pause not supported by current audio backend")
        return False

    def resume(self) -> bool:
        log.info("resume not supported by current audio backend")
        return False

    def is_playing(self) -> bool:
        with self._lock:
            return self._playing

    def get_status(self) -> str:
        with self._lock:
            return "playing" if self._playing else "idle"

    @staticmethod
    def available_engines():
        return tts.available_engines()
