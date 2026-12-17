"""Nhận dạng giọng nói tiếng Việt 100% offline (VAD + Vosk + Turn Detection).

- Không gọi API nhận dạng giọng nói bên ngoài; xử lý hoàn toàn cục bộ trên CPU.
- Hỗ trợ Turn Detection: phân biệt ngập ngừng giữa câu ("Berry giúp mình tìm hiểu về...",
  "À, khoan đã...", "Đợi một chút...") với kết thúc lượt nói.
- Chống trùng transcript và lọc âm thanh nhiễu/không rõ ràng.
- Emotional Listening: ước lượng sắc thái biểu cảm lắng nghe dựa trên nội dung văn bản
  (không suy đoán cảm xúc từ âm lượng/cao độ giọng nói).
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass

from PySide6.QtCore import QThread, Signal

from . import config, speaker_recognition, speech_model, vad
from .text_utils import fold_stripped as _fold

log = logging.getLogger(__name__)

_INCOMPLETE_ENDINGS = (
    "a", "um", "o", "thi", "la", "va", "nhung", "cua", "ve", "cho", "de",
    "neu", "khi", "ma", "voi", "nhu", "cai", "nay", "tuan nay", "cuoi tuan nay",
    "hom nay", "ngay mai", "dang dinh", "dinh", "muon", "khoan", "khoan da",
    "doi chut", "doi mot chut", "de minh nghi", "minh dang nghi", "de xem",
    "xem nao", "berry oi", "nay berry", "giup minh", "tim hieu ve",
    "y minh la", "khong phai", "hay la", "hoac", "vi", "boi vi", "nen",
    "tuy nhien", "ngoai ra", "sau do", "tiep theo",
)

_DEDUP_LOCK = threading.Lock()
_LAST_TEXT = ""
_LAST_TS = 0.0
_DEDUP_WINDOW_SECONDS = 2.5


def is_incomplete_utterance(text: str) -> bool:
    """Kiểm tra câu nói hiện tại có dấu hiệu đang ngập ngừng / dở dang không."""
    folded = _fold(text)
    folded = re.sub(r"[\s.,!?;:…\-–—\"'“”‘’()]+$", "", folded).strip()
    if not folded:
        return True
    words = folded.split()
    if len(words) <= 2 and folded in _INCOMPLETE_ENDINGS:
        return True
    for ending in _INCOMPLETE_ENDINGS:
        if folded == ending or folded.endswith(" " + ending):
            return True
    return False


class _WhisperTurnProbe:
    """Bộ thăm dò không chặn (non-blocking) cho Adaptive Turn Detection khi dùng Faster-Whisper."""

    _MAX_TAIL_BYTES = int(3.5 * speech_model.SAMPLE_RATE * 2)

    def __init__(self, stop_event: threading.Event, on_partial=None) -> None:
        self._stop = stop_event
        self._on_partial = on_partial
        self._lock = threading.Lock()
        self._gen = 0
        self._pending = False
        self._thread: threading.Thread | None = None
        self._last_gen = -1
        self._last_text = ""
        self._last_full_cover = False

    def invalidate(self) -> None:
        """Gọi khi người dùng nói tiếp để hủy hiệu lực kết quả thăm dò cũ."""
        with self._lock:
            self._gen += 1
            self._last_gen = -1
            self._last_text = ""
            self._last_full_cover = False

    def is_pending(self) -> bool:
        with self._lock:
            return self._pending

    def start_probe(self, pcm: bytes) -> None:
        """Chạy Faster-Whisper trên đoạn cuối <= 3.5s ở thread nền, không chặn vòng đọc PyAudio."""
        if not pcm or self._stop.is_set():
            return
        with self._lock:
            if self._pending:
                return
            self._gen += 1
            gen = self._gen
            self._pending = True
        full_cover = len(pcm) <= self._MAX_TAIL_BYTES
        tail = pcm if full_cover else pcm[-self._MAX_TAIL_BYTES :]

        def _run() -> None:
            text = ""
            try:
                if not self._stop.is_set():
                    text = (speech_model.transcribe_pcm_whisper(tail) or "").strip()
            except Exception:
                text = ""
            emit_text = ""
            with self._lock:
                self._pending = False
                if gen == self._gen and not self._stop.is_set():
                    self._last_gen = gen
                    self._last_text = text
                    self._last_full_cover = full_cover
                    emit_text = text
            if emit_text and self._on_partial is not None:
                try:
                    self._on_partial(emit_text)
                except Exception:
                    pass

        th = threading.Thread(target=_run, daemon=True, name="berry-turn-probe")
        with self._lock:
            self._thread = th
        th.start()

    def is_incomplete(self, _pcm: bytes) -> bool:
        with self._lock:
            if self._last_gen != self._gen:
                return False
            text = self._last_text
        if not text:
            return False
        return is_incomplete_utterance(text)

    def reusable_full_text(self) -> str:
        """Trả về transcript đã thăm dò nếu bao phủ toàn bộ câu và người dùng không nói thêm."""
        with self._lock:
            if self._last_gen == self._gen and self._last_full_cover and self._last_text:
                return self._last_text
            return ""

    def wait_idle(self, timeout: float = 3.0) -> None:
        with self._lock:
            th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=timeout)


def analyze_listening_emotion(text: str) -> str | None:
    """Phân tích sắc thái lắng nghe CHỈ từ nội dung văn bản (không từ âm lượng/pitch).

    Trả về một trong: ``LISTENING_HAPPY``, ``LISTENING_SAD``, ``LISTENING_CURIOUS``,
    ``LISTENING_SURPRISED`` hoặc ``None`` (giữ trạng thái lắng nghe trung tính).
    """
    folded = _fold(text)
    if len(folded) < 4:
        return None
    if any(k in folded for k in ("met qua", "buon", "chan", "ap luc", "te qua", "khoc", "dau")):
        return "LISTENING_SAD"
    if any(k in folded for k in ("vui qua", "tuyet voi", "diem cao", "thanh cong", "hanh phuc", "thich qua")):
        return "LISTENING_HAPPY"
    if any(k in folded for k in ("troi oi", "that a", "bat ngo", "khong ngo", "o hay")):
        return "LISTENING_SURPRISED"
    if any(k in folded for k in ("tai sao", "la gi", "tim hieu", "giai thich", "nhu the nao", "hoi cai nay")):
        return "LISTENING_CURIOUS"
    return None


def _is_duplicate_transcript(text: str) -> bool:
    global _LAST_TEXT, _LAST_TS
    norm = _fold(text)
    now = time.monotonic()
    with _DEDUP_LOCK:
        if norm and norm == _LAST_TEXT and (now - _LAST_TS) < _DEDUP_WINDOW_SECONDS:
            return True
        _LAST_TEXT = norm
        _LAST_TS = now
    return False


class ListenWorker(QThread):
    """Nghe một lượt nói qua VAD lọc nhiễu + Turn Detection và chuyển văn bản offline."""

    heard = Signal(str)
    heard_with_speaker = Signal(str, str, float)
    speaker_identified = Signal(str, float)
    partial_heard = Signal(str)
    no_speech = Signal(str)
    mic_error = Signal(str)
    failed = Signal(str)
    started_listening = Signal()
    stopped = Signal()

    def __init__(
        self,
        language: str | None = None,
        timeout: float | None = None,
        phrase_limit: float | None = None,
        silence_seconds: float | None = None,
        device_index: int | None = None,
        pre_roll_pcm: bytes = b"",
        push_to_talk: bool = False,
    ) -> None:
        super().__init__()
        self._language = language or config.STT_LANGUAGE
        self._timeout = config.VAD_INITIAL_TIMEOUT if timeout is None else timeout
        self._phrase_limit = (
            config.VAD_MAX_SECONDS if phrase_limit is None else phrase_limit
        )
        self._silence_seconds = (
            config.VAD_SILENCE_SECONDS if silence_seconds is None else silence_seconds
        )
        self._device_index = device_index
        self._pre_roll_pcm = pre_roll_pcm
        self._stop = threading.Event()
        self._ptt_release = threading.Event() if push_to_talk else None

    def release_push_to_talk(self) -> None:
        """Gọi khi người dùng thả phím Push-to-talk để chốt lượt nói ngay."""
        if self._ptt_release is not None:
            self._ptt_release.set()

    def stop(self) -> None:
        """Dừng worker an toàn."""
        self._stop.set()
        if self._ptt_release is not None:
            self._ptt_release.set()
        self.quit()
        self.wait(3000)
        if self.isRunning():
            log.warning("ListenWorker still running after stop request")

    def run(self) -> None:  # noqa: D401 - Qt API
        if not speech_model.is_available():
            msg = "Chưa có mô hình nhận dạng tiếng Việt offline (faster-whisper cục bộ hoặc Vosk)."
            self.mic_error.emit(msg)
            self.failed.emit(msg)
            return

        use_whisper = speech_model.use_whisper_for_stt()
        recognizer = None
        if not use_whisper:
            try:
                recognizer = speech_model.new_recognizer(sample_rate=speech_model.SAMPLE_RATE)
            except Exception as exc:
                log.exception("Không khởi tạo được Vosk recognizer")
                msg = f"Lỗi khởi tạo nhận dạng giọng nói offline: {exc}"
                self.mic_error.emit(msg)
                self.failed.emit(msg)
                return

        committed_parts: list[str] = []
        last_partial = {"v": ""}
        last_emit_ts = {"t": 0.0}

        def on_chunk(raw: bytes) -> None:
            if recognizer is None:
                return
            try:
                if recognizer.AcceptWaveform(raw):
                    txt = json.loads(recognizer.Result()).get("text", "").strip()
                    if txt:
                        committed_parts.append(txt)
                        full = " ".join(committed_parts).strip()
                        last_partial["v"] = full
                        self.partial_heard.emit(full)
                        last_emit_ts["t"] = time.monotonic()
                else:
                    now = time.monotonic()
                    if now - last_emit_ts["t"] >= 0.35:
                        part = json.loads(recognizer.PartialResult()).get("partial", "").strip()
                        combined = " ".join([*committed_parts, part]).strip() if part else " ".join(committed_parts).strip()
                        if combined and combined != last_partial["v"]:
                            last_partial["v"] = combined
                            self.partial_heard.emit(combined)
                            last_emit_ts["t"] = now
            except Exception:
                pass

        def is_incomplete_fn(_pcm: bytes) -> bool:
            if recognizer is None:
                return False
            current = last_partial["v"]
            if not current:
                try:
                    part = json.loads(recognizer.PartialResult()).get("partial", "").strip()
                    current = " ".join([*committed_parts, part]).strip()
                except Exception:
                    current = ""
            return is_incomplete_utterance(current)

        if recognizer is not None and self._pre_roll_pcm:
            step = vad.FRAME_BYTES
            for start in range(0, len(self._pre_roll_pcm), step):
                on_chunk(self._pre_roll_pcm[start : start + step])

        whisper_probe = (
            _WhisperTurnProbe(self._stop, on_partial=self.partial_heard.emit)
            if use_whisper
            else None
        )

        try:
            self.started_listening.emit()
            result = vad.record_utterance(
                stop_event=self._stop,
                initial_timeout=self._timeout,
                max_seconds=self._phrase_limit,
                silence_seconds=self._silence_seconds,
                device_index=self._device_index,
                pre_roll_pcm=self._pre_roll_pcm,
                is_incomplete_fn=(
                    whisper_probe.is_incomplete
                    if whisper_probe is not None
                    else (is_incomplete_fn if recognizer is not None else None)
                ),
                on_chunk=on_chunk if recognizer is not None else None,
                hold_to_talk_event=self._ptt_release,
                on_silence_probe=whisper_probe.start_probe if whisper_probe is not None else None,
                probe_pending_fn=whisper_probe.is_pending if whisper_probe is not None else None,
                on_voice_resumed=whisper_probe.invalidate if whisper_probe is not None else None,
            )
        except vad.AudioCaptureError as exc:
            if whisper_probe is not None:
                whisper_probe.invalidate()
                whisper_probe.wait_idle(timeout=2.0)
            log.warning("Lỗi micro trong VAD: %s", exc)
            if not self._stop.is_set():
                msg = str(exc) or "Mình không mở được micro của bạn."
                self.mic_error.emit(msg)
                self.failed.emit(msg)
            return
        except Exception as exc:
            if whisper_probe is not None:
                whisper_probe.invalidate()
                whisper_probe.wait_idle(timeout=2.0)
            log.exception("Lỗi thu âm VAD")
            if not self._stop.is_set():
                msg = f"Lỗi micro: {exc}"
                self.mic_error.emit(msg)
                self.failed.emit(msg)
            return

        if whisper_probe is not None:
            whisper_probe.wait_idle(timeout=3.0)

        if self._stop.is_set() or result.reason == "stopped":
            self.stopped.emit()
            return

        if result.reason in ("timeout", "too_short", "no_signal", "silent_input") or not result.pcm:
            if result.reason == "no_signal" or result.all_zero:
                msg = "Micro không có tín hiệu (dữ liệu toàn số 0). Kiểm tra mute hoặc quyền micro Windows."
            elif result.reason == "silent_input":
                msg = (
                    "Micro chỉ trả về tín hiệu im lặng/dither. "
                    "Hãy chọn micro khác hoặc kiểm tra micro đang bị mute."
                )
            else:
                msg = "Mình không nghe thấy giọng nói. Bạn thử nói rõ hơn nhé."
            self.no_speech.emit(msg)
            self.failed.emit(msg)
            return

        speaker_label, speaker_score = speaker_recognition.verify_pcm(result.pcm)
        self.speaker_identified.emit(speaker_label, speaker_score)

        if use_whisper:
            reused = whisper_probe.reusable_full_text() if whisper_probe is not None else ""
            text = reused if reused else (speech_model.transcribe_pcm(result.pcm) or "").strip()
        else:
            try:
                tail = json.loads(recognizer.FinalResult()).get("text", "").strip() if recognizer is not None else ""
                if tail:
                    committed_parts.append(tail)
            except Exception:
                pass
            text = " ".join(committed_parts).strip()
            if not text:
                text = (speech_model.transcribe_pcm(result.pcm) or "").strip()

        if self._stop.is_set():
            self.stopped.emit()
            return

        if len(text) < 2:
            msg = "Mình chưa nghe rõ. Bạn nói lại nhé."
            self.no_speech.emit(msg)
            self.failed.emit(msg)
            return
        if _is_duplicate_transcript(text):
            log.debug("Bỏ qua transcript trùng lặp (len=%d)", len(text or ""))
            self.stopped.emit()
            return

        self.heard_with_speaker.emit(text, speaker_label, speaker_score)
        self.heard.emit(text)


STT_TEST_TARGET = "Chào Berry"
_EDGE_PUNCT_RE = re.compile(r"^[\s.,!?;:\"'“”‘’()\-–—]+|[\s.,!?;:\"'“”‘’()\-–—]+$")


@dataclass(frozen=True)
class STTTrialResult:
    """Kết quả trung thực của 1 lần kiểm tra nghe + STT."""

    trial: int
    passed: bool
    speech_detected: bool
    transcript: str
    reason: str
    rms_db: float = -120.0
    peak_db: float = -120.0
    clipped: bool = False
    duration: float = 0.0


def _normalize_for_exact_check(text: str) -> str:
    """Chỉ chuẩn hóa khoảng trắng và dấu câu đầu/cuối; KHÔNG bỏ dấu tiếng Việt, KHÔNG sửa từ."""
    cleaned = _EDGE_PUNCT_RE.sub("", (text or "").strip())
    return " ".join(cleaned.lower().split())


def evaluate_stt_trial(
    transcript: str,
    target: str = STT_TEST_TARGET,
    *,
    speech_detected: bool = True,
) -> tuple[bool, str]:
    """Đánh giá trung thực transcript thực tế so với câu chuẩn (mặc định 'Chào Berry').

    Không bao giờ sửa transcript thành 'Chào Berry'. Trả về ``(đúng_hay_sai, lý_do)``.
    """
    if not speech_detected:
        return False, "Không phát hiện giọng nói"

    raw = (transcript or "").strip()
    if not raw:
        return False, "STT không trả về văn bản"

    norm_actual = _normalize_for_exact_check(raw)
    norm_target = _normalize_for_exact_check(target)
    if norm_actual == norm_target:
        return True, "Đúng chính xác"

    folded_actual = _fold(norm_actual)
    folded_target = _fold(norm_target)
    if folded_actual == folded_target:
        return False, "Nhận sai dấu tiếng Việt"

    actual_tokens = set(folded_actual.split())
    target_tokens = folded_target.split()
    missing = [tok for tok in target_tokens if tok not in actual_tokens]
    if len(missing) == 1:
        if missing[0] == "chao":
            return False, "Mất từ 'Chào'"
        if missing[0] == "berry":
            return False, "Mất từ 'Berry'"
        return False, f"Mất từ '{missing[0]}'"
    if len(missing) > 1:
        return False, "Nhận thành câu khác"
    return False, "Nhận sai hoặc dư từ"


class STTTestWorker(QThread):
    """Kiểm tra Micro + VAD + STT 3 lần liên tiếp với câu 'Chào Berry' trên luồng nền."""

    status_update = Signal(str)
    trial_completed = Signal(int, bool, str, str)
    summary_ready = Signal(int, int, str)
    failed = Signal(str)

    def __init__(
        self,
        *,
        device_index: int | None = None,
        trials: int = 3,
        target_phrase: str = STT_TEST_TARGET,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._device_index = device_index
        self._trials = max(1, min(5, int(trials)))
        self._target = str(target_phrase or STT_TEST_TARGET).strip()
        self._stop = threading.Event()
        self._results: list[STTTrialResult] = []

    @property
    def results(self) -> list[STTTrialResult]:
        return list(self._results)

    def stop(self) -> None:
        self._stop.set()
        self.quit()
        if self.isRunning():
            self.wait(3000)

    def run(self) -> None:  # noqa: D401 - Qt API
        self._results.clear()
        if not speech_model.is_available():
            self.failed.emit(
                "Kiểm tra nghe thất bại: Chưa có mô hình STT tiếng Việt offline (faster-whisper cục bộ hoặc Vosk)."
            )
            return

        engine_name = speech_model.active_stt_engine()
        self.status_update.emit("Đang mở microphone để kiểm tra…")
        probe = vad.probe_input_device(self._device_index)
        if not probe.ok:
            self.failed.emit(f"Kiểm tra nghe thất bại: {probe.message}")
            return
        if probe.device_index is not None:
            self._device_index = probe.device_index

        self.status_update.emit(
            f"Microphone đang hoạt động ({probe.name}, {probe.sample_rate} Hz, {probe.channels} kênh) — "
            f"Engine STT: {engine_name}."
        )

        for idx in range(1, self._trials + 1):
            if self._stop.is_set():
                self.failed.emit("Đã dừng kiểm tra nghe.")
                return

            def _on_open(rate: int, _ch: int, _i: int = idx) -> None:
                self.status_update.emit(
                    f"Lần {_i}/{self._trials} — Đang thu âm ({rate} Hz)… Hãy nói: “{self._target}”"
                )

            def _on_speech(_i: int = idx) -> None:
                self.status_update.emit(
                    f"Lần {_i}/{self._trials} — Đã phát hiện giọng nói…"
                )

            try:
                res = vad.record_utterance(
                    stop_event=self._stop,
                    initial_timeout=8.0,
                    max_seconds=6.0,
                    silence_seconds=0.9,
                    device_index=self._device_index,
                    on_stream_opened=_on_open,
                    on_speech_start=_on_speech,
                )
            except vad.AudioCaptureError as exc:
                self.failed.emit(f"Kiểm tra nghe thất bại (lỗi micro): {exc}")
                return

            if self._stop.is_set() or res.reason == "stopped":
                self.failed.emit("Đã dừng kiểm tra nghe.")
                return

            if res.reason != "ok" or not res.pcm:
                if res.reason == "no_signal" or res.all_zero:
                    reason = "Micro trả về toàn số 0 (không có tín hiệu âm thanh)"
                elif res.reason == "silent_input":
                    reason = (
                        "Micro chỉ trả về tín hiệu im lặng/dither — kiểm tra thiết bị hoặc quyền micro"
                    )
                elif res.reason == "too_short":
                    reason = f"Âm thanh quá ngắn ({res.duration:.2f}s)"
                else:
                    reason = f"Không phát hiện giọng nói (đỉnh {res.peak_db:.0f} dBFS)"
                trial_res = STTTrialResult(
                    trial=idx,
                    passed=False,
                    speech_detected=False,
                    transcript="",
                    reason=reason,
                    rms_db=res.rms_db,
                    peak_db=res.peak_db,
                    duration=res.duration,
                )
                self._results.append(trial_res)
                self.trial_completed.emit(idx, False, "", reason)
                continue

            stats = vad.audio_stats(res.pcm)
            self.status_update.emit(
                f"Lần {idx}/{self._trials} — Đang chuyển giọng nói thành văn bản ({engine_name})…"
            )
            transcript = (speech_model.transcribe_pcm(res.pcm) or "").strip()
            del res

            passed, eval_reason = evaluate_stt_trial(
                transcript,
                self._target,
                speech_detected=True,
            )
            if stats["clipped"] and not passed:
                eval_reason = f"{eval_reason} (tín hiệu bị clipping)"
            trial_res = STTTrialResult(
                trial=idx,
                passed=passed,
                speech_detected=True,
                transcript=transcript,
                reason=eval_reason,
                rms_db=float(stats["rms_db"]),
                peak_db=float(stats["peak_db"]),
                clipped=bool(stats["clipped"]),
                duration=float(stats["duration"]),
            )
            self._results.append(trial_res)
            self.trial_completed.emit(idx, passed, transcript, eval_reason)

        passed_count = sum(1 for r in self._results if r.passed)
        lines = [
            f"📋 Kết quả kiểm tra nghe 3 lần câu “{self._target}” ({engine_name}):",
        ]
        for r in self._results:
            verdict = "Đúng" if r.passed else "Sai"
            shown_txt = f"“{r.transcript}”" if r.transcript else "(trống)"
            lines.append(
                f"- Lần {r.trial}: {verdict} — Transcript: {shown_txt} | {r.reason} "
                f"(RMS {r.rms_db:.0f} dBFS, đỉnh {r.peak_db:.0f} dBFS)"
            )
        lines.append(f"Tổng số lần nhận đúng: {passed_count}/{self._trials}.")
        if passed_count == 0:
            lines.append(
                "Kết luận: Cả 3 lần đều không đạt — hệ thống nghe chưa đạt yêu cầu."
            )
        elif passed_count == self._trials:
            lines.append(
                "Kết luận: Đạt 3/3 lần. Bạn có thể tiến hành đăng ký giọng nói chủ nhân (nhiều câu khác nhau)."
            )
        else:
            lines.append(
                "Kết luận: Nhận dạng chưa ổn định hoàn toàn. Hãy kiểm tra vị trí micro hoặc tiếng ồn nền."
            )
        self.summary_ready.emit(passed_count, self._trials, "\n".join(lines))


def is_available() -> bool:
    """Kiểm tra có đủ PyAudio + mô hình Vosk offline hay không."""
    try:
        import pyaudio  # noqa: F401
    except ImportError:
        return False
    return speech_model.is_available()
