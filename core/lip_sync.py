"""Lip Sync 2.0 — Phân tích biên độ âm thanh TTS nhẹ để đồng bộ chuyển động miệng.

Thiết kế:
- Chạy hoàn toàn trên luồng âm thanh nền (không chạy trên UI thread, không dùng GPU/AI).
- Đọc trực tiếp file WAV mà Piper vừa tổng hợp trước khi phát (1 lần duy nhất cho mỗi
  đoạn), chuẩn hóa thích ứng theo RMS để hoạt động ổn định với cả giọng nhỏ lẫn giọng to.
- Làm mượt dạng exponential với attack nhanh / release dịu, noise gate, phát hiện khoảng
  nghỉ và hạ độ mở mềm ở cuối câu (SPEECH_ENDING).
- Tự động dừng và khép miệng ngay lập tức khi kết thúc hoặc người dùng ngắt lời.
"""

from __future__ import annotations

import logging
import math
import struct
import wave
from pathlib import Path

log = logging.getLogger(__name__)

DEFAULT_FRAME_MS = 20
DEFAULT_SILENCE_THRESHOLD = 0.022
DEFAULT_GAIN = 2.6
MIN_TALK_OPEN = 0.12
MAX_TALK_OPEN = 0.96

STATE_IDLE = "IDLE"
STATE_TALKING_SOFT = "TALKING_SOFT"
STATE_TALKING_NORMAL = "TALKING_NORMAL"
STATE_TALKING_EMPHASIS = "TALKING_EMPHASIS"
STATE_SPEECH_ENDING = "SPEECH_ENDING"


def classify_mouth_state(level: float, *, ending: bool = False) -> str:
    """Phân loại trạng thái chuyển động miệng theo độ mở hiện tại (0..1)."""
    val = max(0.0, min(1.0, float(level)))
    if val <= 0.035:
        return STATE_IDLE
    if ending:
        return STATE_SPEECH_ENDING
    if val < 0.35:
        return STATE_TALKING_SOFT
    if val < 0.72:
        return STATE_TALKING_NORMAL
    return STATE_TALKING_EMPHASIS


def rms_from_pcm(pcm_bytes: bytes, sample_width: int = 2) -> float:
    """Tính biên độ RMS chuẩn hóa (0.0 .. 1.0) từ buffer PCM thô."""
    if not pcm_bytes:
        return 0.0
    if sample_width == 2:
        count = len(pcm_bytes) // 2
        if count <= 0:
            return 0.0
        try:
            import numpy as np

            arr = np.frombuffer(pcm_bytes[: count * 2], dtype=np.int16).astype(np.float32)
            return min(1.0, float(math.sqrt(float(np.mean(arr * arr)))) / 32768.0)
        except Exception:
            samples = struct.unpack(f"<{count}h", pcm_bytes[: count * 2])
            mean_sq = sum(s * s for s in samples) / count
            return min(1.0, math.sqrt(mean_sq) / 32768.0)
    if sample_width == 1:
        count = len(pcm_bytes)
        if count <= 0:
            return 0.0
        mean_sq = sum((b - 128) ** 2 for b in pcm_bytes) / count
        return min(1.0, math.sqrt(mean_sq) / 128.0)
    return 0.0


def amplitude_to_mouth_open(
    rms: float,
    *,
    silence_threshold: float = DEFAULT_SILENCE_THRESHOLD,
    gain: float = DEFAULT_GAIN,
    reference_peak: float | None = None,
) -> float:
    """Chuyển biên độ RMS (0..1) thành mức mở miệng (0..1) có noise gate & chuẩn hóa."""
    val = max(0.0, min(1.0, float(rms)))
    thr = max(0.0, min(0.5, float(silence_threshold)))
    if val <= thr:
        return 0.0

    if reference_peak is not None and reference_peak > thr + 1e-4:
        denom = max(0.08, float(reference_peak) - thr)
        norm = min(1.0, (val - thr) / denom)
        shaped = norm ** 0.75
        return max(MIN_TALK_OPEN, min(MAX_TALK_OPEN, MIN_TALK_OPEN + shaped * (MAX_TALK_OPEN - MIN_TALK_OPEN)))

    norm = (val - thr) / max(1e-6, 1.0 - thr)
    shaped = (norm ** 0.72) * max(0.5, float(gain))
    return max(0.0, min(MAX_TALK_OPEN, shaped))


def _compute_frame_rms_fast(raw: bytes, sample_width: int, step_bytes: int) -> list[float]:
    """Tính nhanh danh sách RMS theo từng khung (ưu tiên NumPy, fallback Python chuẩn)."""
    if not raw or step_bytes <= 0:
        return []
    if sample_width == 2:
        try:
            import numpy as np

            n_samples = len(raw) // 2
            step_samples = max(1, step_bytes // 2)
            arr = np.frombuffer(raw[: n_samples * 2], dtype=np.int16).astype(np.float32) / 32768.0
            full = (n_samples // step_samples) * step_samples
            out: list[float] = []
            if full > 0:
                blocks = arr[:full].reshape(-1, step_samples)
                rms_vals = np.sqrt(np.mean(blocks * blocks, axis=1))
                out.extend(float(v) for v in rms_vals)
            if full < n_samples:
                tail = arr[full:]
                out.append(float(np.sqrt(np.mean(tail * tail))))
            return out
        except Exception:
            pass

    out = []
    for pos in range(0, len(raw), step_bytes):
        out.append(rms_from_pcm(raw[pos : pos + step_bytes], sample_width=sample_width))
    return out


def _prefilter_envelope(values: list[float]) -> list[float]:
    """Lọc nhẹ 3 điểm [0.2, 0.6, 0.2] để loại gai biên độ đơn lẻ, vẫn giữ rõ khoảng lặng."""
    n = len(values)
    if n < 3:
        return values
    filtered = [values[0]]
    for i in range(1, n - 1):
        cur = values[i]
        if cur <= 0.0 and values[i - 1] <= 0.0 and values[i + 1] <= 0.0:
            filtered.append(0.0)
        else:
            filtered.append(0.2 * values[i - 1] + 0.6 * cur + 0.2 * values[i + 1])
    filtered.append(values[-1])
    return filtered


def extract_wav_envelope(
    wav_path: Path | str,
    *,
    frame_ms: int = DEFAULT_FRAME_MS,
    silence_threshold: float = DEFAULT_SILENCE_THRESHOLD,
    gain: float = DEFAULT_GAIN,
) -> tuple[list[float], float]:
    """Trích xuất đường bao mức mở miệng (0..1) chuẩn hóa thích ứng theo khung từ WAV.

    Đọc file WAV đúng một lần, tính RMS theo khung ``frame_ms``, áp dụng noise gate
    và chuẩn hóa theo phân vị 95 để giọng to mở rộng (emphasis), giọng nhỏ mở nhẹ
    và khoảng lặng khép miệng tự nhiên.
    """
    try:
        with wave.open(str(wav_path), "rb") as wf:
            n_channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            if sample_rate <= 0 or n_frames <= 0 or sample_width not in (1, 2):
                return ([], 0.0)
            duration = n_frames / float(sample_rate)
            step_frames = max(1, int(sample_rate * max(10, int(frame_ms)) / 1000.0))
            step_bytes = step_frames * max(1, n_channels) * sample_width
            raw = wf.readframes(n_frames)

        rms_list = _compute_frame_rms_fast(raw, sample_width, step_bytes)
        if not rms_list:
            return ([], duration)

        sorted_rms = sorted(rms_list)
        n = len(sorted_rms)
        p10 = sorted_rms[max(0, int(n * 0.10))]
        p95 = sorted_rms[min(n - 1, int(n * 0.95))]
        adaptive_gate = max(float(silence_threshold), min(0.08, p10 * 1.4))
        ref_peak = p95 if p95 > adaptive_gate * 1.6 else None

        envelope = [
            amplitude_to_mouth_open(
                rms,
                silence_threshold=adaptive_gate,
                gain=gain,
                reference_peak=ref_peak,
            )
            for rms in rms_list
        ]
        envelope = _prefilter_envelope(envelope)
        return (envelope, duration)
    except Exception:
        log.debug("Không trích xuất được lip-sync envelope từ WAV", exc_info=True)
        return ([], 0.0)


class LipSyncSmoother:
    """Làm mượt chuyển động miệng (attack nhanh, release dịu, noise gate, trạng thái)."""

    def __init__(
        self,
        *,
        attack: float = 0.56,
        release: float = 0.26,
        silence_floor: float = 0.035,
        silence_hold_frames: int = 2,
    ) -> None:
        self._attack = max(0.05, min(1.0, float(attack)))
        self._release = max(0.05, min(1.0, float(release)))
        self._silence_floor = max(0.0, min(0.2, float(silence_floor)))
        self._silence_hold_frames = max(0, int(silence_hold_frames))
        self._value = 0.0
        self._silent_streak = 0
        self._state = STATE_IDLE

    @property
    def value(self) -> float:
        return self._value

    @property
    def state(self) -> str:
        return self._state

    def step(self, target: float, *, dt: float | None = None, ending: bool = False) -> float:
        t = max(0.0, min(MAX_TALK_OPEN, float(target)))
        if t <= self._silence_floor:
            self._silent_streak += 1
            effective_target = (
                self._value * 0.65
                if (not ending and self._silent_streak <= self._silence_hold_frames and self._value > self._silence_floor)
                else 0.0
            )
        else:
            self._silent_streak = 0
            effective_target = t

        if dt is not None and dt > 0.0:
            tau = 0.042 if effective_target >= self._value else 0.088
            alpha = 1.0 - math.exp(-float(dt) / tau)
        else:
            alpha = self._attack if effective_target >= self._value else self._release

        self._value = self._value + (effective_target - self._value) * alpha
        if self._value < self._silence_floor and effective_target <= self._silence_floor:
            self._value = 0.0

        is_releasing_to_idle = ending or (
            effective_target <= self._silence_floor and self._value > self._silence_floor
        )
        self._state = classify_mouth_state(self._value, ending=is_releasing_to_idle)
        return self._value

    def reset(self) -> float:
        self._value = 0.0
        self._silent_streak = 0
        self._state = STATE_IDLE
        return 0.0


class LipSyncEnvelopePlayer:
    """Đọc mức mở miệng nội suy tuyến tính theo thời gian phát thực tế của chunk WAV."""

    def __init__(
        self,
        envelope: list[float],
        *,
        frame_ms: int = DEFAULT_FRAME_MS,
        duration: float = 0.0,
        smoother: LipSyncSmoother | None = None,
    ) -> None:
        self._envelope = list(envelope)
        self._frame_sec = max(0.01, float(frame_ms) / 1000.0)
        self._duration = max(0.0, float(duration))
        self._smoother = smoother or LipSyncSmoother()
        self._last_elapsed: float | None = None

    @classmethod
    def from_wav(
        cls,
        wav_path: Path | str,
        *,
        frame_ms: int = DEFAULT_FRAME_MS,
        silence_threshold: float = DEFAULT_SILENCE_THRESHOLD,
        gain: float = DEFAULT_GAIN,
    ) -> "LipSyncEnvelopePlayer":
        env, dur = extract_wav_envelope(
            wav_path,
            frame_ms=frame_ms,
            silence_threshold=silence_threshold,
            gain=gain,
        )
        return cls(env, frame_ms=frame_ms, duration=dur)

    @property
    def has_data(self) -> bool:
        return bool(self._envelope)

    @property
    def duration(self) -> float:
        return self._duration

    @property
    def state(self) -> str:
        return self._smoother.state

    def level_at(self, elapsed_seconds: float) -> float:
        """Trả mức mở miệng đã nội suy và làm mượt (0..1) tại ``elapsed_seconds``."""
        dt = None
        if self._last_elapsed is not None and elapsed_seconds >= self._last_elapsed:
            step_dt = elapsed_seconds - self._last_elapsed
            if 0.001 <= step_dt <= 0.25:
                dt = step_dt
        self._last_elapsed = elapsed_seconds

        if not self._envelope or elapsed_seconds < 0.0:
            return self._smoother.step(0.0, dt=dt, ending=True)

        pos = elapsed_seconds / self._frame_sec
        idx = int(pos)
        if idx >= len(self._envelope):
            return self._smoother.step(0.0, dt=dt, ending=True)

        frac = pos - idx
        v0 = self._envelope[idx]
        v1 = self._envelope[idx + 1] if (idx + 1) < len(self._envelope) else 0.0
        target = v0 + (v1 - v0) * frac

        ending = False
        if self._duration > 0.15:
            remaining = self._duration - elapsed_seconds
            if remaining <= 0.09:
                ending = True
                taper = max(0.0, remaining / 0.09)
                target *= taper

        return self._smoother.step(target, dt=dt, ending=ending)

    def stop(self) -> float:
        """Đóng miệng ngay lập tức khi kết thúc hoặc bị ngắt lời."""
        self._last_elapsed = None
        return self._smoother.reset()
