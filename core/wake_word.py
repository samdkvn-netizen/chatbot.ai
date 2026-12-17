"""Bộ lắng nghe nền cục bộ: Wake Word ("Berry ơi"), Hands-free VAD và Barge-in.

Hoạt động hoàn toàn offline trên CPU:
1. Wake Word mode (``hands_free=False``): chỉ kích hoạt khi nghe thấy "Berry ơi"
   qua Vosk grammar giới hạn kết hợp VAD lọc nhiễu.
2. Hands-free mode (``hands_free=True``): tự phát hiện khi người dùng bắt đầu nói
   (bằng VAD lọc tiếng quạt/phím) và gửi kèm pre-roll PCM để không mất âm đầu câu.
3. Barge-in mode (``set_barge_in_mode(True)`` khi Berry đang phát TTS): chỉ kích hoạt
   ngắt lời khi phát hiện giọng người rõ ràng và bền vững (>= 330ms, vượt ngưỡng
   năng lượng + ZCR + dải tần giọng nói), hạn chế ngắt nhầm do tiếng ồn.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque

import numpy as np
from PySide6.QtCore import QThread, Signal

from . import config, speaker_recognition, speech_model, vad
from .text_utils import fold_compact

log = logging.getLogger(__name__)

WAKE_PHRASES: tuple[str, ...] = (
    "berry ơi",
    "be ri ơi",
    "bê ri ơi",
    "bơ ri ơi",
    "ba ri ơi",
    "be rì ơi",
    "bê rì ơi",
    "berry",
    "bê ri",
    "be ri",
)

WAKE_GRAMMAR: str = json.dumps([*WAKE_PHRASES, "[unk]"], ensure_ascii=False)
_WAKE_FOLDED = frozenset(fold_compact(p) for p in WAKE_PHRASES)
_NAME_TOKENS = frozenset({"berry", "beri", "be", "bo", "ba"})
_DIRECT_NAME_TOKENS = frozenset({"berry", "beri"})
_RI_TOKENS = frozenset({"ri"})


def _folded_tokens(text: str | None) -> list[str]:
    folded = fold_compact(text)
    return [tok for tok in folded.split() if tok and tok.strip("[]") != "unk"]


def match_wake_phrase(text: str) -> bool:
    """So khớp cụm gọi "Berry ơi" không phân biệt dấu/hoa thường.

    Chấp nhận các biến thể Vosk thường trả về ("be rì ơi", "bơ berry ơi") và
    trường hợp Vosk nuốt mất "ơi" nhưng còn tên + "ri" ("bê ri"). Hàm này chỉ
    kiểm tra *văn bản*; worker/``detect_in_pcm`` còn bắt buộc cụm nói ngắn
    (không quá ``WAKE_MAX_VOICED_SECONDS``) để loại câu dài bị nhận nhầm.
    """
    tokens = _folded_tokens(text)
    if not tokens:
        return False
    if " ".join(tokens) in _WAKE_FOLDED:
        return True

    for idx, tok in enumerate(tokens):
        if tok != "oi":
            continue
        window = tokens[max(0, idx - 2) : idx]
        names = [t for t in window if t in _NAME_TOKENS]
        fillers = [t for t in window if t not in _NAME_TOKENS]
        if names and all(t in _RI_TOKENS for t in fillers):
            return True

    for idx, tok in enumerate(tokens):
        if tok not in _NAME_TOKENS:
            continue
        tail = tokens[idx + 1 :]
        if tail and all(t in _RI_TOKENS for t in tail):
            return True

    if "oi" in tokens and any(t in _RI_TOKENS for t in tokens):
        if all(t in _RI_TOKENS or t == "oi" for t in tokens):
            return True
    if len(tokens) == 1 and tokens[0] in _DIRECT_NAME_TOKENS:
        return True
    return False


def voiced_seconds(pcm: bytes, sample_rate: int = speech_model.SAMPLE_RATE) -> float:
    """Ước lượng thời lượng giọng nói thực tế (bỏ khoảng lặng) trong PCM 16-bit."""
    if not pcm:
        return 0.0
    samples = np.frombuffer(pcm, dtype=np.int16)
    if samples.size < vad.FRAME_SAMPLES:
        return 0.0
    n_frames = samples.size // vad.FRAME_SAMPLES
    frames = samples[: n_frames * vad.FRAME_SAMPLES].reshape(
        n_frames, vad.FRAME_SAMPLES
    )
    levels = [vad.dbfs(fr) for fr in frames]
    peak = max(levels) if levels else -80.0
    threshold = max(peak - 24.0, config.VAD_MIN_THRESHOLD_DB)
    voiced = 0
    for fr in frames:
        hit, _ = vad.is_human_voice_frame(fr, threshold, strict=False)
        if hit:
            voiced += 1
    return voiced * vad.FRAME_MS / 1000.0


def _wake_duration_ok(seconds: float) -> bool:
    return (
        config.WAKE_MIN_VOICED_SECONDS
        <= seconds
        <= config.WAKE_MAX_VOICED_SECONDS
    )


def detect_in_pcm(pcm: bytes, sample_rate: int = speech_model.SAMPLE_RATE) -> bool:
    """Kiểm tra offline một đoạn PCM 16-bit mono có chứa 'Berry ơi' hay không.

    Chỉ chấp nhận kết quả *đã chốt* của Vosk (partial bị grammar ép và thường
    hallucinate "be ri ơi" với mọi câu tiếng Việt) và yêu cầu đoạn nói ngắn,
    đúng độ dài một câu gọi. Trả ``False`` nếu không đủ điều kiện.
    """
    if not pcm or not speech_model.is_available():
        return False
    if not _wake_duration_ok(voiced_seconds(pcm, sample_rate)):
        return False
    try:
        rec = speech_model.new_recognizer(grammar=WAKE_GRAMMAR, sample_rate=sample_rate)
        step = 3200
        for start in range(0, len(pcm), step):
            chunk = pcm[start : start + step]
            if rec.AcceptWaveform(chunk):
                res = json.loads(rec.Result()).get("text", "")
                if match_wake_phrase(res):
                    return True
        final = json.loads(rec.FinalResult()).get("text", "")
        return match_wake_phrase(final)
    except Exception as exc:
        log.warning("Wake detect_in_pcm error: %s", exc)
        return False


def is_available() -> bool:
    """Kiểm tra có đủ Vosk model và PyAudio để chạy lắng nghe local."""
    if not speech_model.is_available():
        return False
    try:
        import pyaudio  # noqa: F401
        return True
    except ImportError:
        return False


MIC_RETRY_BACKOFFS: tuple[float, ...] = (2.0, 5.0, 10.0)


class WakeWordWorker(QThread):
    """Luồng nền lắng nghe Wake Word, Hands-free speech onset và Barge-in."""

    detected = Signal()
    speech_started = Signal(bytes)
    barge_in_detected = Signal(bytes)
    mic_error = Signal(str)
    status_changed = Signal(str)

    def __init__(
        self,
        device_index: int | None = None,
        *,
        hands_free: bool = False,
        retry_backoffs: tuple[float, ...] = MIC_RETRY_BACKOFFS,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._device_index = device_index
        self._hands_free = bool(hands_free)
        self._retry_backoffs = tuple(max(0.0, float(d)) for d in retry_backoffs)
        self._barge_in_mode = False
        self._stop = threading.Event()
        self._paused = threading.Event()
        self._stream_closed = threading.Event()
        self._stream_closed.set()
        self._state_cond = threading.Condition()
        self._last_trigger = 0.0
        self._cooldown = 1.4

    def set_hands_free(self, on: bool) -> None:
        self._hands_free = bool(on)

    def set_barge_in_mode(self, on: bool) -> None:
        """Bật/tắt chế độ theo dõi ngắt lời nghiêm ngặt trong lúc Berry đang nói."""
        with self._state_cond:
            self._barge_in_mode = bool(on)
            if on and not self._stop.is_set():
                self._paused.clear()
                self._state_cond.notify_all()

    def pause(self, wait_closed: bool = True, timeout: float = 1.5) -> None:
        """Tạm dừng và đóng luồng micro để nhường cho ListenWorker hoặc tắt mic."""
        with self._state_cond:
            self._barge_in_mode = False
            self._paused.set()
            self._state_cond.notify_all()
        if wait_closed and self.isRunning():
            self._stream_closed.wait(timeout=timeout)

    def resume(self) -> None:
        """Khôi phục lắng nghe nền sau khi STT/TTS hoàn tất."""
        with self._state_cond:
            if self._stop.is_set():
                return
            self._barge_in_mode = False
            self._paused.clear()
            self._state_cond.notify_all()

    def is_paused(self) -> bool:
        return self._paused.is_set()

    def stop(self) -> None:
        """Dừng hẳn worker khi tắt micro hoặc thoát ứng dụng."""
        with self._state_cond:
            self._barge_in_mode = False
            self._stop.set()
            self._paused.set()
            self._state_cond.notify_all()
        self.quit()
        if self.isRunning():
            self.wait(3000)

    def _wait_retry_backoff(self, delay_sec: float) -> bool:
        """Chờ backoff đồng bộ bằng Condition, không bao giờ mất wakeup khi stop/pause.

        Trả về ``True`` nếu nên tiếp tục retry, ``False`` nếu đã bị dừng/tạm dừng.
        """
        deadline = time.monotonic() + max(0.0, float(delay_sec))
        with self._state_cond:
            while not self._stop.is_set() and not self._paused.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                self._state_cond.wait(timeout=remaining)
            return not self._stop.is_set() and not self._paused.is_set()

    def run(self) -> None:  # noqa: D401 - Qt API
        if not speech_model.is_available():
            self.mic_error.emit("Chưa có mô hình nhận diện offline (Vosk) cho lắng nghe nền.")
            self.status_changed.emit("error")
            return
        try:
            import pyaudio
        except ImportError:
            self.mic_error.emit("Chưa cài PyAudio để nghe micro.")
            self.status_changed.emit("error")
            return

        try:
            rec = speech_model.new_recognizer(
                grammar=WAKE_GRAMMAR, sample_rate=speech_model.SAMPLE_RATE
            )
        except Exception as exc:
            log.exception("Không khởi tạo được recognizer wake word")
            self.mic_error.emit(f"Lỗi khởi tạo wake word: {exc}")
            self.status_changed.emit("error")
            return

        pre_roll_len = max(6, int(getattr(config, "VAD_PRE_ROLL_SECONDS", 0.45) * 1000 / vad.FRAME_MS))
        barge_ms_target = max(180, int(getattr(config, "BARGE_IN_DURATION_MS", 330)))
        barge_min_db = float(getattr(config, "BARGE_IN_MIN_DB", -26.0))
        retry_attempt = 0

        while not self._stop.is_set():
            if self._paused.is_set():
                retry_attempt = 0
                self.status_changed.emit("paused")
                self._stream_closed.set()
                with self._state_cond:
                    if self._paused.is_set() and not self._stop.is_set():
                        self._state_cond.wait(timeout=0.2)
                continue

            if self._stop.is_set() or self._paused.is_set():
                continue

            pa = pyaudio.PyAudio()
            stream = None
            open_failed = False
            try:
                stream = vad.open_input_stream(
                    pa,
                    pyaudio,
                    rate=speech_model.SAMPLE_RATE,
                    frames_per_buffer=vad.FRAME_SAMPLES,
                    device_index=self._device_index,
                )
                self._stream_closed.clear()
                self.status_changed.emit("listening")
            except Exception as exc:
                open_failed = True
                log.warning("WakeWord không mở được micro: %s", exc)
                self._stream_closed.set()
                try:
                    pa.terminate()
                except Exception:
                    pass
                if self._stop.is_set() or self._paused.is_set():
                    retry_attempt = 0
                    continue
                if retry_attempt < len(self._retry_backoffs):
                    delay = self._retry_backoffs[retry_attempt]
                    retry_attempt += 1
                    log.info(
                        "WakeWord thử mở lại micro lần %d/%d sau %.1fs",
                        retry_attempt,
                        len(self._retry_backoffs),
                        delay,
                    )
                    self.status_changed.emit("recovering")
                    if not self._wait_retry_backoff(delay):
                        retry_attempt = 0
                    continue
                retry_attempt = 0
                self.mic_error.emit("Không mở được micro. Hãy kiểm tra thiết bị âm thanh.")
                self.status_changed.emit("error")
                self._paused.set()
                continue

            if open_failed:
                continue

            stream_failed = False
            try:
                noise_levels: list[float] = []
                for _ in range(10):
                    if self._stop.is_set() or self._paused.is_set():
                        break
                    raw = stream.read(vad.FRAME_SAMPLES, exception_on_overflow=False)
                    noise_levels.append(vad.dbfs(np.frombuffer(raw, dtype=np.int16)))
                    retry_attempt = 0

                noise_floor = float(np.percentile(noise_levels, 25)) if noise_levels else -55.0
                threshold = max(noise_floor + 10.0, config.VAD_MIN_THRESHOLD_DB)

                pre_roll: deque[bytes] = deque(maxlen=pre_roll_len)
                active = False
                hangover = 0
                onset_ms = 0
                barge_ms = 0
                wake_voiced_ms = 0
                rec.Reset()

                while not self._stop.is_set() and not self._paused.is_set():
                    raw = stream.read(vad.FRAME_SAMPLES, exception_on_overflow=False)
                    arr = np.frombuffer(raw, dtype=np.int16)
                    pre_roll.append(raw)

                    if self._barge_in_mode:
                        barge_thresh = max(noise_floor + 14.0, barge_min_db)
                        voiced_strict, _ = vad.is_human_voice_frame(
                            arr, barge_thresh, strict=True
                        )
                        if voiced_strict:
                            barge_ms += vad.FRAME_MS
                            if barge_ms >= barge_ms_target:
                                now = time.monotonic()
                                if now - self._last_trigger >= 0.8:
                                    pcm_buf = b"".join(pre_roll)
                                    if speaker_recognition.is_owner_enrolled():
                                        spk, _ = speaker_recognition.verify_pcm(
                                            pcm_buf,
                                            min_voiced_frames=10,
                                            barge_in=True,
                                        )
                                        if spk != speaker_recognition.SPEAKER_OWNER:
                                            barge_ms = 0
                                            continue
                                    self._last_trigger = now
                                    self._barge_in_mode = False
                                    self._paused.set()
                                    self.barge_in_detected.emit(pcm_buf)
                                    break
                        else:
                            barge_ms = max(0, barge_ms - vad.FRAME_MS)
                        continue

                    voiced, level = vad.is_human_voice_frame(arr, threshold, strict=False)
                    if not voiced and level < threshold - 4.0:
                        noise_floor = noise_floor * 0.96 + level * 0.04
                        threshold = max(noise_floor + 10.0, config.VAD_MIN_THRESHOLD_DB)

                    if self._hands_free:
                        if voiced:
                            onset_ms += vad.FRAME_MS
                            if onset_ms >= 120:
                                now = time.monotonic()
                                if now - self._last_trigger >= self._cooldown:
                                    self._last_trigger = now
                                    pcm_buf = b"".join(pre_roll)
                                    self._paused.set()
                                    self.speech_started.emit(pcm_buf)
                                    break
                        else:
                            onset_ms = 0
                        continue

                    if voiced:
                        if not active:
                            active = True
                            wake_voiced_ms = 0
                            for prev in pre_roll:
                                rec.AcceptWaveform(prev)
                        hangover = 15
                        wake_voiced_ms += vad.FRAME_MS
                        chunk_triggered = self._feed_recognizer(rec, raw, final_only=True)
                    elif active:
                        hangover -= 1
                        chunk_triggered = self._feed_recognizer(rec, raw, final_only=True)
                        if hangover <= 0:
                            final = json.loads(rec.FinalResult()).get("text", "")
                            voiced_s = wake_voiced_ms / 1000.0
                            if match_wake_phrase(final) and _wake_duration_ok(voiced_s):
                                chunk_triggered = True
                            active = False
                            rec.Reset()
                    else:
                        chunk_triggered = False

                    if chunk_triggered:
                        if not self._hands_free and not _wake_duration_ok(
                            wake_voiced_ms / 1000.0
                        ):
                            chunk_triggered = False
                    if chunk_triggered:
                        now = time.monotonic()
                        if now - self._last_trigger >= self._cooldown:
                            self._last_trigger = now
                            self._paused.set()
                            rec.Reset()
                            self.detected.emit()
                            break
            except Exception as exc:
                if not self._stop.is_set() and not self._paused.is_set():
                    stream_failed = True
                    log.warning("WakeWord lỗi đọc micro: %s", exc)
            finally:
                try:
                    if stream is not None:
                        stream.stop_stream()
                        stream.close()
                except Exception:
                    pass
                try:
                    pa.terminate()
                except Exception:
                    pass
                self._stream_closed.set()

            if stream_failed and not self._stop.is_set() and not self._paused.is_set():
                if retry_attempt < len(self._retry_backoffs):
                    delay = self._retry_backoffs[retry_attempt]
                    retry_attempt += 1
                    log.info(
                        "WakeWord tự khôi phục micro lần %d/%d sau %.1fs",
                        retry_attempt,
                        len(self._retry_backoffs),
                        delay,
                    )
                    self.status_changed.emit("recovering")
                    if not self._wait_retry_backoff(delay):
                        retry_attempt = 0
                else:
                    retry_attempt = 0
                    self.mic_error.emit("Micro bị ngắt kết nối hoặc gặp sự cố.")
                    self.status_changed.emit("error")
                    self._paused.set()

        self.status_changed.emit("stopped")

    @staticmethod
    def _feed_recognizer(rec, raw: bytes, final_only: bool = True) -> bool:
        if rec.AcceptWaveform(raw):
            res = json.loads(rec.Result()).get("text", "")
            return match_wake_phrase(res)
        if final_only:
            return False
        partial = json.loads(rec.PartialResult()).get("partial", "")
        return match_wake_phrase(partial)
