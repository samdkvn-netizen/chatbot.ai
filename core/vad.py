"""VAD cục bộ (CPU-only) có lọc tiếng ồn môi trường và Turn Detection thích ứng.

Đặc điểm:
- Phân biệt giọng người với tiếng gõ phím/quạt/nhiễu nền bằng kết hợp:
  1. Năng lượng RMS (dBFS) vượt sàn nhiễu thích ứng.
  2. Tỷ lệ cắt không (Zero-Crossing Rate - ZCR) nằm trong dải giọng nói người.
  3. Tỷ lệ năng lượng dải tần giọng nói (200 Hz - 3400 Hz) qua FFT nhẹ.
- Pre-roll 0.45s giữ trọn âm đầu câu và tail giữ trọn âm cuối câu.
- Turn Detection thích ứng: phân biệt khoảng ngừng ngập ngừng giữa câu với kết
  thúc lượt nói (hỗ trợ callback ``is_incomplete_fn`` kiểm tra câu dở dang).
- Không gửi âm thanh ra ngoài, không gọi LLM, không lưu file âm thanh thô.
"""

from __future__ import annotations

import logging
import math
import threading
from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import config
from .speech_model import SAMPLE_RATE

log = logging.getLogger(__name__)

FRAME_MS = 30
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000
FRAME_BYTES = FRAME_SAMPLES * 2

_FFT_FREQS = np.fft.rfftfreq(FRAME_SAMPLES, d=1.0 / SAMPLE_RATE)
_VOICE_BAND_MASK = (_FFT_FREQS >= 120.0) & (_FFT_FREQS <= 3400.0)


def resample_pcm_16k(pcm: bytes, src_rate: int) -> bytes:
    """Chuyển đổi PCM 16-bit mono từ ``src_rate`` về ``SAMPLE_RATE`` (16 kHz)."""
    if not pcm or src_rate == SAMPLE_RATE or src_rate <= 0:
        return pcm
    samples = np.frombuffer(pcm, dtype=np.int16)
    if samples.size < 2:
        return pcm
    n_out = max(1, int(round(samples.size * float(SAMPLE_RATE) / float(src_rate))))
    x_old = np.linspace(0.0, 1.0, samples.size, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
    resampled = np.interp(x_new, x_old, samples.astype(np.float32))
    return np.clip(np.rint(resampled), -32768, 32767).astype(np.int16).tobytes()


class AudioCaptureError(RuntimeError):
    """Không mở/đọc được micro."""


@dataclass
class CaptureResult:
    pcm: bytes
    duration: float
    reason: str
    sample_rate: int = SAMPLE_RATE
    channels: int = 1
    rms_db: float = -120.0
    peak_db: float = -120.0
    voiced_frames: int = 0
    all_zero: bool = False
    max_abs: int = 0


@dataclass
class MicrophoneProbe:
    """Kết quả kiểm tra nhanh micro trước khi đăng ký giọng / bật lắng nghe."""

    ok: bool
    reason: str
    message: str
    device_index: int | None = None
    name: str = ""
    native_rate: int = 0
    sample_rate: int = 0
    channels: int = 1
    peak_db: float = -120.0
    median_db: float = -120.0
    max_abs: int = 0
    all_zero: bool = False


def _rms(frame: np.ndarray) -> float:
    if frame.size == 0:
        return 0.0
    norm = frame.astype(np.float32) / 32768.0
    return float(np.sqrt(np.mean(norm * norm)))


def dbfs(frame: np.ndarray) -> float:
    """Mức RMS theo dBFS (im lặng ~ -75, nói bình thường ~ -25..-12)."""
    rms = _rms(frame)
    return 20.0 * math.log10(max(rms, 1e-9))


def audio_stats(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> dict[str, float | bool]:
    """Đo thông số chất lượng tín hiệu PCM 16-bit mono: RMS, peak, clipping, duration."""
    if not pcm:
        return {
            "duration": 0.0,
            "rms_db": -120.0,
            "peak_db": -120.0,
            "clipped_ratio": 0.0,
            "clipped": False,
            "all_zero": True,
        }
    samples = np.frombuffer(pcm, dtype=np.int16)
    if samples.size == 0:
        return {
            "duration": 0.0,
            "rms_db": -120.0,
            "peak_db": -120.0,
            "clipped_ratio": 0.0,
            "clipped": False,
            "all_zero": True,
        }
    abs_s = np.abs(samples.astype(np.int32))
    max_abs = int(np.max(abs_s))
    clipped_ratio = float(np.mean(abs_s >= 32700))
    peak_db = 20.0 * math.log10(max(max_abs / 32768.0, 1e-9))
    return {
        "duration": float(samples.size) / float(max(1, sample_rate)),
        "rms_db": dbfs(samples),
        "peak_db": peak_db,
        "clipped_ratio": clipped_ratio,
        "clipped": clipped_ratio >= 0.01,
        "all_zero": max_abs == 0,
    }


def zero_crossing_rate(frame: np.ndarray) -> float:
    """Tỷ lệ cắt qua 0 của khung âm thanh (giọng người thường ~ 0.02..0.28)."""
    if frame.size < 2:
        return 0.0
    f = frame.astype(np.float32)
    crossings = np.sum((f[:-1] >= 0) != (f[1:] >= 0))
    return float(crossings) / float(frame.size - 1)


def voice_band_ratio(frame: np.ndarray) -> float:
    """Tỷ lệ năng lượng trong dải tần giọng nói 250-3400 Hz (lọc quạt/ầm/tạch)."""
    if frame.size != FRAME_SAMPLES:
        return 0.5
    spec = np.abs(np.fft.rfft(frame.astype(np.float32))) ** 2
    total = float(np.sum(spec)) + 1e-9
    voice = float(np.sum(spec[_VOICE_BAND_MASK]))
    return voice / total


def is_human_voice_frame(
    frame: np.ndarray,
    threshold_db: float,
    *,
    strict: bool = False,
) -> tuple[bool, float]:
    """Kiểm tra một khung 30ms có phải giọng người (không phải tiếng quạt/phím)."""
    level = dbfs(frame)
    if level < threshold_db:
        return False, level
    zcr = zero_crossing_rate(frame)
    max_zcr = 0.30 if strict else 0.36
    min_zcr = 0.015 if strict else 0.008
    if not (min_zcr <= zcr <= max_zcr):
        return False, level
    v_ratio = voice_band_ratio(frame)
    min_ratio = 0.52 if strict else 0.34
    return (v_ratio >= min_ratio), level


def trim_silence(
    samples: np.ndarray,
    frame: int = 160,
    threshold_db: float = -38.0,
) -> np.ndarray:
    """Cắt khoảng lặng đầu/cuối bằng năng lượng."""
    if samples.size == 0:
        return samples
    n = samples.size // frame
    if n <= 0:
        return samples
    frames = samples[: n * frame].reshape(n, frame)
    norm = frames.astype(np.float32) / 32768.0
    levels = 20.0 * np.log10(np.maximum(np.sqrt(np.mean(norm ** 2, axis=1)), 1e-9))
    peak = float(np.max(levels))
    idx = np.where(levels > peak + threshold_db)[0]
    if idx.size == 0:
        return samples
    start = max(0, int(idx[0]) * frame - frame * 2)
    end = min(samples.size, (int(idx[-1]) + 1) * frame + frame * 2)
    return samples[start:end]


def resolve_input_device_index(pa, device_index: int | None) -> int | None:
    """Xác thực ``input_device_index`` trước khi gọi PortAudio ``pa.open()``.

    Trả về ``None`` (thiết bị mặc định) nếu ``device_index`` là ``None``, âm,
    vượt biên ``get_device_count()``, không có kênh đầu vào, hoặc thiết bị đã
    bị rút / lỗi truy vấn — tránh PortAudio C thoát bất thường trên Windows.
    """
    if device_index is None:
        return None
    if isinstance(device_index, bool) or not isinstance(device_index, int):
        log.warning("Chỉ số thiết bị micro không phải số nguyên (%r); dùng thiết bị mặc định.", device_index)
        return None
    if device_index < 0:
        log.warning("Chỉ số thiết bị micro âm (%d); dùng thiết bị mặc định.", device_index)
        return None
    try:
        count = int(pa.get_device_count())
    except Exception as exc:
        log.warning("Không truy vấn được danh sách thiết bị âm thanh (%s); dùng thiết bị mặc định.", exc)
        return None
    if count <= 0 or device_index >= count:
        log.warning(
            "Chỉ số thiết bị micro %d vượt biên (tổng thiết bị=%d); dùng thiết bị mặc định.",
            device_index,
            count,
        )
        return None
    try:
        info = pa.get_device_info_by_index(device_index)
        max_in = int(info.get("maxInputChannels", 0)) if isinstance(info, dict) else 0
    except Exception as exc:
        log.warning(
            "Không đọc được thông tin thiết bị micro #%d (%s); dùng thiết bị mặc định.",
            device_index,
            exc,
        )
        return None
    if max_in <= 0:
        log.warning(
            "Thiết bị #%d không có kênh đầu vào (maxInputChannels=%d); dùng thiết bị mặc định.",
            device_index,
            max_in,
        )
        return None
    return device_index


def open_input_stream(
    pa,
    pyaudio_mod,
    *,
    rate: int = SAMPLE_RATE,
    frames_per_buffer: int = FRAME_SAMPLES,
    device_index: int | None = None,
):
    """Mở input stream an toàn có kiểm tra biên và fallback về thiết bị mặc định."""
    resolved = resolve_input_device_index(pa, device_index)
    try:
        return pa.open(
            format=pyaudio_mod.paInt16,
            channels=1,
            rate=rate,
            input=True,
            frames_per_buffer=frames_per_buffer,
            input_device_index=resolved,
        )
    except Exception as exc:
        if resolved is None:
            raise
        log.warning(
            "Không mở được thiết bị micro #%d (%s); thử fallback thiết bị mặc định.",
            resolved,
            exc,
        )
        return pa.open(
            format=pyaudio_mod.paInt16,
            channels=1,
            rate=rate,
            input=True,
            frames_per_buffer=frames_per_buffer,
            input_device_index=None,
        )


_AUTO_DEVICE_LOCK = threading.Lock()
_AUTO_DEVICE_CACHE: tuple[int | None, int] | None = None


def _measure_device(
    pa,
    pyaudio_mod,
    device_index: int | None,
    *,
    seconds: float,
) -> dict | None:
    """Mở thử một thiết bị và đo mức tín hiệu thực tế (không ghi file)."""
    stream = None
    native_rate = 0
    try:
        info = (
            pa.get_device_info_by_index(device_index)
            if device_index is not None
            else pa.get_default_input_device_info()
        )
        native_rate = int((info or {}).get("defaultSampleRate") or 0)
    except Exception:
        pass
    frames = max(5, int(max(0.2, seconds) * 1000 / FRAME_MS))
    for rate in (SAMPLE_RATE, native_rate):
        if not rate or rate <= 0:
            continue
        fpb = max(FRAME_SAMPLES, int(round(int(rate) * FRAME_MS / 1000.0)))
        try:
            stream = open_input_stream(
                pa,
                pyaudio_mod,
                rate=int(rate),
                frames_per_buffer=fpb,
                device_index=device_index,
            )
        except Exception:
            stream = None
            continue
        try:
            for _ in range(max(3, int(0.25 * 1000 / FRAME_MS))):
                stream.read(fpb, exception_on_overflow=False)
            levels: list[float] = []
            max_abs = 0
            for _ in range(frames):
                raw = stream.read(fpb, exception_on_overflow=False)
                arr = np.frombuffer(raw, dtype=np.int16)
                if arr.size:
                    max_abs = max(max_abs, int(np.max(np.abs(arr.astype(np.int32)))))
                levels.append(dbfs(arr))
            return {
                "device_index": device_index,
                "sample_rate": int(rate),
                "native_rate": native_rate,
                "max_abs": max_abs,
                "peak_db": max(levels) if levels else -120.0,
                "median_db": float(np.median(levels)) if levels else -120.0,
            }
        except Exception:
            return None
        finally:
            try:
                if stream is not None:
                    stream.stop_stream()
                    stream.close()
            except Exception:
                pass
            stream = None
    return None


def _device_candidates(
    pa,
    preferred: int | None,
    *,
    max_candidates: int,
) -> list[int]:
    """Danh sách thiết bị đầu vào theo thứ tự ưu tiên (mặc định, mic, còn lại)."""
    try:
        count = int(pa.get_device_count())
    except Exception:
        count = 0
    default_idx: int | None = None
    try:
        default_idx = int(pa.get_default_input_device_info().get("index"))
    except Exception:
        default_idx = None

    mic_like: list[int] = []
    others: list[int] = []
    for i in range(max(0, count)):
        try:
            info = pa.get_device_info_by_index(i) or {}
        except Exception:
            continue
        if int(info.get("maxInputChannels", 0) or 0) <= 0:
            continue
        name = str(info.get("name") or "").lower()
        if any(k in name for k in ("micro", "mic", "headset", "array")):
            mic_like.append(i)
        else:
            others.append(i)

    order: list[int] = []
    for idx in ([preferred] if preferred is not None else []) + [default_idx]:
        if idx is not None and idx not in order:
            order.append(idx)
    for idx in mic_like + others:
        if idx not in order:
            order.append(idx)
    return order[: max(1, int(max_candidates))]


def select_input_device(
    pa,
    pyaudio_mod,
    device_index: int | None = None,
    *,
    seconds: float = 0.28,
    max_candidates: int = 6,
) -> tuple[int | None, dict | None]:
    """Chọn thiết bị micro đầu tiên thực sự trả về tín hiệu (không chỉ dither).

    Windows hay có thiết bị "mặc định" mở được nhưng chỉ trả về -1/0/1 (micro
    bị mute hoặc driver ảo). Hàm này thử lần lượt thiết bị mặc định, các thiết bị
    tên giống micro rồi thiết bị khác, dừng ở thiết bị đầu tiên có biên độ > 2.
    Nếu không có thiết bị nào có tín hiệu, trả về thiết bị mặc định kèm số đo để
    báo lỗi rõ ràng.
    """
    preferred = resolve_input_device_index(pa, device_index)
    candidates = _device_candidates(pa, preferred, max_candidates=max_candidates)
    fallback: tuple[int | None, dict | None] = (preferred, None)
    for idx in candidates:
        stats = _measure_device(pa, pyaudio_mod, idx, seconds=seconds)
        if stats is None:
            continue
        if fallback[1] is None:
            fallback = (idx, stats)
        if int(stats.get("max_abs", 0)) > 2:
            if idx != preferred:
                log.info(
                    "Tự chọn micro #%s (biên độ %d, đỉnh %.0f dBFS) thay cho thiết bị mặc định.",
                    idx,
                    int(stats.get("max_abs", 0)),
                    float(stats.get("peak_db", -120.0)),
                )
            return idx, stats
    return fallback


def auto_input_device_index(
    *,
    pyaudio_mod=None,
    seconds: float = 0.25,
    max_candidates: int = 6,
) -> int | None:
    """Trả về chỉ số micro hoạt động (cache theo số thiết bị); ``None`` = mặc định."""
    global _AUTO_DEVICE_CACHE
    if pyaudio_mod is None:
        try:
            import pyaudio as pyaudio_mod  # type: ignore[no-redef]
        except ImportError:
            return None
    try:
        pa = pyaudio_mod.PyAudio()
    except Exception:
        return None
    try:
        try:
            count = int(pa.get_device_count())
        except Exception:
            count = -1
        with _AUTO_DEVICE_LOCK:
            if _AUTO_DEVICE_CACHE is not None and _AUTO_DEVICE_CACHE[1] == count:
                return _AUTO_DEVICE_CACHE[0]
        selected, _stats = select_input_device(
            pa,
            pyaudio_mod,
            None,
            seconds=seconds,
            max_candidates=max_candidates,
        )
        with _AUTO_DEVICE_LOCK:
            _AUTO_DEVICE_CACHE = (selected, count)
        return selected
    finally:
        try:
            pa.terminate()
        except Exception:
            pass


def probe_input_device(
    device_index: int | None = None,
    *,
    seconds: float = 0.4,
    pyaudio_mod=None,
) -> MicrophoneProbe:
    """Mở micro trong thời gian ngắn để kiểm tra thiết bị và mức tín hiệu.

    Không thu âm lâu, không ghi file, không gửi dữ liệu ra ngoài. Dùng trước
    khi đăng ký giọng để phát hiện sớm: không có thiết bị, không mở được,
    hoặc thiết bị mở nhưng trả về toàn số 0 (bị mute / chặn quyền micro).
    """
    if pyaudio_mod is None:
        try:
            import pyaudio as pyaudio_mod  # type: ignore[no-redef]
        except ImportError:
            return MicrophoneProbe(
                ok=False,
                reason="open_error",
                message="Chưa cài PyAudio nên không mở được micro.",
            )

    try:
        pa = pyaudio_mod.PyAudio()
    except Exception as exc:  # noqa: BLE001
        return MicrophoneProbe(
            ok=False,
            reason="open_error",
            message=f"Không khởi tạo được PortAudio: {exc}",
        )

    stream = None
    try:
        resolved = resolve_input_device_index(pa, device_index)
        auto_stats: dict | None = None
        if resolved is None:
            # Chỉ tự chọn khi người dùng không chỉ định thiết bị. Nếu thiết bị
            # mặc định chỉ trả về dither, chuyển sang thiết bị đầu tiên có tín hiệu.
            resolved, auto_stats = select_input_device(
                pa,
                pyaudio_mod,
                None,
                seconds=min(max(0.2, seconds), 0.3),
            )
        info: dict = {}
        try:
            if resolved is not None:
                info = dict(pa.get_device_info_by_index(resolved) or {})
            else:
                info = dict(pa.get_default_input_device_info() or {})
        except Exception:
            info = {}
        name = str(info.get("name") or "")
        native_rate = int(info.get("defaultSampleRate") or 0)
        if not name:
            return MicrophoneProbe(
                ok=False,
                reason="no_input",
                message="Không tìm thấy thiết bị micro đầu vào nào.",
                device_index=resolved,
            )

        frames = max(6, int(seconds * 1000 / FRAME_MS))
        warmup_frames = max(4, int(0.35 * 1000 / FRAME_MS))
        last_error: Exception | None = None
        used_rate = 0
        used_fpb = FRAME_SAMPLES
        for rate in (SAMPLE_RATE, native_rate):
            if not rate or rate <= 0:
                continue
            fpb = max(FRAME_SAMPLES, int(round(int(rate) * FRAME_MS / 1000.0)))
            try:
                stream = open_input_stream(
                    pa,
                    pyaudio_mod,
                    rate=int(rate),
                    frames_per_buffer=fpb,
                    device_index=resolved,
                )
                used_rate = int(rate)
                used_fpb = fpb
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                stream = None
        if stream is None:
            return MicrophoneProbe(
                ok=False,
                reason="open_error",
                message=(
                    f"Không mở được micro '{name}': {last_error}. "
                    "Hãy kiểm tra thiết bị hoặc chọn micro khác trong Windows."
                ),
                device_index=resolved,
                name=name,
                native_rate=native_rate,
            )

        for _ in range(warmup_frames):
            stream.read(used_fpb, exception_on_overflow=False)

        levels: list[float] = []
        max_abs = 0
        for _ in range(frames):
            raw = stream.read(used_fpb, exception_on_overflow=False)
            arr = np.frombuffer(raw, dtype=np.int16)
            if arr.size:
                frame_max = int(np.max(np.abs(arr.astype(np.int32))))
                if frame_max > max_abs:
                    max_abs = frame_max
            levels.append(dbfs(arr))
        peak_db = max(levels) if levels else -120.0
        median_db = float(np.median(levels)) if levels else -120.0
        all_zero = max_abs == 0

        if all_zero:
            return MicrophoneProbe(
                ok=False,
                reason="no_signal",
                message=(
                    f"Micro '{name}' mở được nhưng dữ liệu toàn số 0 (không có tín hiệu). "
                    "Hãy kiểm tra micro đang bị mute, công tắc tắt micro trên máy, "
                    "hoặc quyền micro của Windows cho ứng dụng này."
                ),
                device_index=resolved,
                name=name,
                native_rate=native_rate,
                sample_rate=used_rate,
                channels=1,
                peak_db=peak_db,
                median_db=median_db,
                max_abs=max_abs,
                all_zero=True,
            )
        if peak_db < -55.0:
            return MicrophoneProbe(
                ok=True,
                reason="quiet",
                message=(
                    f"Micro '{name}' đã mở ({used_rate} Hz, nền yên tĩnh {peak_db:.0f} dBFS). "
                    "Sẵn sàng thu âm — hãy nói rõ khi thấy câu mẫu."
                ),
                device_index=resolved,
                name=name,
                native_rate=native_rate,
                sample_rate=used_rate,
                channels=1,
                peak_db=peak_db,
                median_db=median_db,
                max_abs=max_abs,
                all_zero=False,
            )
        return MicrophoneProbe(
            ok=True,
            reason="ok",
            message=f"Micro '{name}' sẵn sàng ({used_rate} Hz, tín hiệu {peak_db:.0f} dBFS).",
            device_index=resolved,
            name=name,
            native_rate=native_rate,
            sample_rate=used_rate,
            channels=1,
            peak_db=peak_db,
            median_db=median_db,
            max_abs=max_abs,
            all_zero=False,
        )
    except Exception as exc:  # noqa: BLE001
        return MicrophoneProbe(
            ok=False,
            reason="open_error",
            message=f"Không kiểm tra được micro: {exc}",
        )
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


def _capture_from_reader(
    read_frame_fn: Callable[[], bytes | None],
    *,
    capture_rate: int = SAMPLE_RATE,
    stop_event: threading.Event | None = None,
    initial_timeout: float | None = None,
    max_seconds: float | None = None,
    silence_seconds: float | None = None,
    hesitation_silence_seconds: float | None = None,
    pre_roll_pcm: bytes = b"",
    is_incomplete_fn: Callable[[bytes], bool] | None = None,
    on_chunk: Callable[[bytes], None] | None = None,
    on_speech_start: Callable[[], None] | None = None,
    hold_to_talk_event: threading.Event | None = None,
    on_silence_probe: Callable[[bytes], None] | None = None,
    probe_pending_fn: Callable[[], bool] | None = None,
    on_voice_resumed: Callable[[], None] | None = None,
    abort_on_silent: bool = True,
) -> CaptureResult:
    """Lõi vòng lặp VAD + Adaptive Turn Detection đọc từng khung 30ms từ ``read_frame_fn``."""
    initial_timeout = (
        config.VAD_INITIAL_TIMEOUT if initial_timeout is None else initial_timeout
    )
    max_seconds = config.VAD_MAX_SECONDS if max_seconds is None else max_seconds
    silence_seconds = (
        config.VAD_SILENCE_SECONDS if silence_seconds is None else silence_seconds
    )
    hesitation_silence_seconds = (
        config.VAD_HESITATION_SILENCE_SECONDS
        if hesitation_silence_seconds is None
        else hesitation_silence_seconds
    )
    pre_roll_sec = getattr(config, "VAD_PRE_ROLL_SECONDS", 0.45)
    stop_event = stop_event or threading.Event()

    pre_roll_frames = max(4, int(pre_roll_sec * 1000 / FRAME_MS))
    pre_roll: deque[bytes] = deque(maxlen=pre_roll_frames)

    noise_levels: list[float] = []
    max_abs_seen = 0
    peak_db_seen = -120.0
    calibrate_frames = max(6, int(0.24 * 1000 / FRAME_MS))
    for _ in range(calibrate_frames):
        if stop_event.is_set():
            return CaptureResult(b"", 0.0, "stopped", sample_rate=capture_rate)
        raw = read_frame_fn()
        if raw is None:
            break
        arr = np.frombuffer(raw, dtype=np.int16)
        if arr.size:
            fm = max(-int(arr.min()), int(arr.max()))
            if fm > max_abs_seen:
                max_abs_seen = fm
        lv = dbfs(arr)
        if lv > peak_db_seen:
            peak_db_seen = lv
        noise_levels.append(lv)
        pre_roll.append(raw)
    raw_floor = float(np.percentile(noise_levels, 25)) if noise_levels else -55.0
    noise_floor = min(raw_floor, -38.0)
    threshold = max(noise_floor + 10.0, config.VAD_MIN_THRESHOLD_DB)

    # Dither 1 LSB (-1/0/1) là dấu hiệu micro bị mute hoặc driver ảo, không phải
    # phòng yên tĩnh (phòng thật luôn có nền nhiễu > 2 LSB). Dừng sớm để tầng trên
    # thử thiết bị khác thay vì chờ hết initial_timeout một cách vô ích.
    if abort_on_silent and 0 < max_abs_seen <= 2 and noise_levels:
        return CaptureResult(
            b"",
            calibrate_frames * FRAME_MS / 1000.0,
            "silent_input",
            sample_rate=capture_rate,
            peak_db=peak_db_seen,
            voiced_frames=0,
            all_zero=False,
            max_abs=max_abs_seen,
        )

    speech_frames: list[bytes] = []
    if pre_roll_pcm:
        speech_frames.append(pre_roll_pcm)
        speaking = True
    else:
        speaking = False

    voiced_ms = 0.0
    voiced_count = 0
    silence_ms = 0.0
    elapsed = 0.0
    start_after = 0.0
    probed_silence = False
    checked_incomplete = False
    active_silence_limit_ms = silence_seconds * 1000.0
    probe_grace_limit_ms = min(hesitation_silence_seconds, silence_seconds + 0.6) * 1000.0

    while True:
        if stop_event.is_set():
            return CaptureResult(
                b"",
                elapsed,
                "stopped",
                sample_rate=capture_rate,
                peak_db=peak_db_seen,
                voiced_frames=voiced_count,
                all_zero=(max_abs_seen == 0),
            )
        raw = read_frame_fn()
        if raw is None:
            break
        elapsed += FRAME_MS / 1000.0
        arr = np.frombuffer(raw, dtype=np.int16)
        if arr.size:
            fm = max(-int(arr.min()), int(arr.max()))
            if fm > max_abs_seen:
                max_abs_seen = fm
        voiced, level = is_human_voice_frame(arr, threshold, strict=False)
        if level > peak_db_seen:
            peak_db_seen = level

        if hold_to_talk_event is not None:
            speech_frames.append(raw)
            if voiced:
                voiced_count += 1
            if on_chunk:
                on_chunk(raw)
            if hold_to_talk_event.is_set() or elapsed >= max_seconds:
                break
            continue

        if not speaking:
            pre_roll.append(raw)
            if not voiced and level < threshold - 4.0:
                noise_floor = min(noise_floor * 0.96 + level * 0.04, -38.0)
                threshold = max(noise_floor + 10.0, config.VAD_MIN_THRESHOLD_DB)
            if voiced:
                voiced_ms += FRAME_MS
                if voiced_ms >= 90:
                    speaking = True
                    voiced_count += 3
                    start_after = elapsed
                    speech_frames.extend(pre_roll)
                    if on_speech_start is not None:
                        try:
                            on_speech_start()
                        except Exception:
                            pass
                    if on_chunk:
                        for pr in pre_roll:
                            on_chunk(pr)
                    silence_ms = 0.0
                    probed_silence = False
                    checked_incomplete = False
                    active_silence_limit_ms = silence_seconds * 1000.0
            else:
                voiced_ms = 0.0
            if not speaking and elapsed >= initial_timeout:
                reason = "no_signal" if max_abs_seen == 0 else "timeout"
                return CaptureResult(
                    b"",
                    elapsed,
                    reason,
                    sample_rate=capture_rate,
                    peak_db=peak_db_seen,
                    voiced_frames=voiced_count,
                    all_zero=(max_abs_seen == 0),
                    max_abs=max_abs_seen,
                )
        else:
            speech_frames.append(raw)
            if on_chunk:
                on_chunk(raw)
            if voiced:
                if silence_ms >= 240.0 and on_voice_resumed is not None:
                    try:
                        on_voice_resumed()
                    except Exception:
                        pass
                voiced_count += 1
                silence_ms = 0.0
                probed_silence = False
                checked_incomplete = False
                active_silence_limit_ms = silence_seconds * 1000.0
            else:
                silence_ms += FRAME_MS
                if (
                    not probed_silence
                    and on_silence_probe is not None
                    and silence_ms >= 300.0
                ):
                    probed_silence = True
                    try:
                        on_silence_probe(b"".join(speech_frames))
                    except Exception:
                        pass
                probe_busy = False
                if probe_pending_fn is not None:
                    try:
                        probe_busy = bool(probe_pending_fn())
                    except Exception:
                        probe_busy = False
                if (
                    not checked_incomplete
                    and is_incomplete_fn is not None
                    and silence_ms >= 750.0
                    and not probe_busy
                ):
                    checked_incomplete = True
                    try:
                        if is_incomplete_fn(b"".join(speech_frames)):
                            active_silence_limit_ms = max(
                                active_silence_limit_ms,
                                hesitation_silence_seconds * 1000.0,
                            )
                    except Exception:
                        pass
                effective_limit_ms = (
                    max(active_silence_limit_ms, probe_grace_limit_ms)
                    if probe_busy and not checked_incomplete
                    else active_silence_limit_ms
                )
                if silence_ms >= effective_limit_ms:
                    break
            if elapsed - start_after >= max_seconds:
                break

    if not speech_frames:
        reason = "no_signal" if max_abs_seen == 0 else "timeout"
        return CaptureResult(
            b"",
            elapsed,
            reason,
            sample_rate=capture_rate,
            peak_db=peak_db_seen,
            voiced_frames=voiced_count,
            all_zero=(max_abs_seen == 0),
            max_abs=max_abs_seen,
        )
    pcm = b"".join(speech_frames)
    duration = len(pcm) / (SAMPLE_RATE * 2)
    all_samples = np.frombuffer(pcm, dtype=np.int16)
    rms_db = dbfs(all_samples) if all_samples.size else -120.0
    if duration < config.VAD_MIN_SPEECH_SECONDS:
        return CaptureResult(
            b"",
            duration,
            "too_short",
            sample_rate=capture_rate,
            rms_db=rms_db,
            peak_db=peak_db_seen,
            voiced_frames=voiced_count,
            all_zero=(max_abs_seen == 0),
        )
    return CaptureResult(
        pcm,
        duration,
        "ok",
        sample_rate=capture_rate,
        rms_db=rms_db,
        peak_db=peak_db_seen,
        voiced_frames=voiced_count,
        all_zero=(max_abs_seen == 0),
    )


def record_utterance_from_frames(
    frames: list[bytes],
    *,
    frame_delay_s: float = 0.0,
    stop_event: threading.Event | None = None,
    initial_timeout: float | None = None,
    max_seconds: float | None = None,
    silence_seconds: float | None = None,
    hesitation_silence_seconds: float | None = None,
    pre_roll_pcm: bytes = b"",
    is_incomplete_fn: Callable[[bytes], bool] | None = None,
    on_chunk: Callable[[bytes], None] | None = None,
    on_speech_start: Callable[[], None] | None = None,
    hold_to_talk_event: threading.Event | None = None,
    on_silence_probe: Callable[[bytes], None] | None = None,
    probe_pending_fn: Callable[[], bool] | None = None,
    on_voice_resumed: Callable[[], None] | None = None,
) -> CaptureResult:
    """Chạy đúng lõi VAD + Adaptive Turn Detection trên danh sách khung PCM 16 kHz (30ms/khung)."""
    import time as _time

    it = iter(frames)

    def _next_frame() -> bytes | None:
        if frame_delay_s > 0.0:
            _time.sleep(frame_delay_s)
        return next(it, None)

    return _capture_from_reader(
        _next_frame,
        capture_rate=SAMPLE_RATE,
        stop_event=stop_event,
        initial_timeout=initial_timeout,
        max_seconds=max_seconds,
        silence_seconds=silence_seconds,
        hesitation_silence_seconds=hesitation_silence_seconds,
        pre_roll_pcm=pre_roll_pcm,
        is_incomplete_fn=is_incomplete_fn,
        on_chunk=on_chunk,
        on_speech_start=on_speech_start,
        hold_to_talk_event=hold_to_talk_event,
        on_silence_probe=on_silence_probe,
        probe_pending_fn=probe_pending_fn,
        on_voice_resumed=on_voice_resumed,
    )


def record_utterance(
    stop_event: threading.Event | None = None,
    *,
    initial_timeout: float | None = None,
    max_seconds: float | None = None,
    silence_seconds: float | None = None,
    hesitation_silence_seconds: float | None = None,
    device_index: int | None = None,
    pre_roll_pcm: bytes = b"",
    is_incomplete_fn: Callable[[bytes], bool] | None = None,
    on_chunk: Callable[[bytes], None] | None = None,
    on_stream_opened: Callable[[int, int], None] | None = None,
    on_speech_start: Callable[[], None] | None = None,
    hold_to_talk_event: threading.Event | None = None,
    on_silence_probe: Callable[[bytes], None] | None = None,
    probe_pending_fn: Callable[[], bool] | None = None,
    on_voice_resumed: Callable[[], None] | None = None,
) -> CaptureResult:
    """Thu một lượt nói với VAD lọc nhiễu và Turn Detection thích ứng.

    - ``pre_roll_pcm``: âm thanh đệm trước khi kích hoạt (tránh mất âm đầu câu).
    - ``is_incomplete_fn(pcm)``: nếu trả về True khi người dùng vừa ngừng nói,
      hệ thống kéo dài thời gian chờ lên ``hesitation_silence_seconds`` để chờ
      người dùng nói nốt câu.
    - ``on_stream_opened(sample_rate, channels)``: callback ngay khi mở micro thành công.
    - ``on_speech_start()``: callback ngay khi VAD phát hiện bắt đầu có giọng nói.
    - ``hold_to_talk_event``: nếu được truyền (chế độ Push-to-talk nhấn giữ),
      sẽ tiếp tục thu cho tới khi event này được set (người dùng thả phím).
    """
    stop_event = stop_event or threading.Event()

    try:
        import pyaudio
    except ImportError as exc:  # pragma: no cover
        raise AudioCaptureError("Chưa cài PyAudio") from exc

    pa = pyaudio.PyAudio()
    stream = None
    explicit_device = (
        isinstance(device_index, int) and not isinstance(device_index, bool) and device_index >= 0
    )
    preferred = resolve_input_device_index(pa, device_index)
    auto_tried = False
    try:
        while True:
            capture_rate = SAMPLE_RATE
            capture_fpb = FRAME_SAMPLES
            native_rate = 0
            try:
                info = (
                    pa.get_device_info_by_index(preferred)
                    if preferred is not None
                    else pa.get_default_input_device_info()
                )
                native_rate = int((info or {}).get("defaultSampleRate") or 0)
            except Exception:
                native_rate = 0

            last_exc: Exception | None = None
            stream = None
            for rate in (SAMPLE_RATE, native_rate):
                if not rate or rate <= 0:
                    continue
                fpb = (
                    FRAME_SAMPLES
                    if int(rate) == SAMPLE_RATE
                    else max(FRAME_SAMPLES, int(round(int(rate) * FRAME_MS / 1000.0)))
                )
                try:
                    stream = open_input_stream(
                        pa,
                        pyaudio,
                        rate=int(rate),
                        frames_per_buffer=fpb,
                        device_index=preferred,
                    )
                    capture_rate = int(rate)
                    capture_fpb = fpb
                    break
                except Exception as exc:
                    last_exc = exc
                    stream = None
            if stream is None:
                raise AudioCaptureError(f"Không mở được micro: {last_exc}") from last_exc

            if on_stream_opened is not None:
                try:
                    on_stream_opened(capture_rate, 1)
                except Exception:
                    pass

            current_stream = stream
            current_rate = capture_rate
            current_fpb = capture_fpb

            def _read_16k_frame() -> bytes:
                try:
                    raw_chunk = current_stream.read(current_fpb, exception_on_overflow=False)
                except Exception as exc:
                    raise AudioCaptureError(f"Micro bị ngắt: {exc}") from exc
                if current_rate != SAMPLE_RATE:
                    raw_chunk = resample_pcm_16k(raw_chunk, current_rate)
                return raw_chunk

            result = _capture_from_reader(
                _read_16k_frame,
                capture_rate=current_rate,
                stop_event=stop_event,
                initial_timeout=initial_timeout,
                max_seconds=max_seconds,
                silence_seconds=silence_seconds,
                hesitation_silence_seconds=hesitation_silence_seconds,
                pre_roll_pcm=pre_roll_pcm,
                is_incomplete_fn=is_incomplete_fn,
                on_chunk=on_chunk,
                on_speech_start=on_speech_start,
                hold_to_talk_event=hold_to_talk_event,
                on_silence_probe=on_silence_probe,
                probe_pending_fn=probe_pending_fn,
                on_voice_resumed=on_voice_resumed,
            )

            # Thiết bị mặc định chỉ trả về dither: thử tự chọn micro khác có tín hiệu
            # thật rồi thu lại một lần (chỉ khi người dùng không chỉ định thiết bị).
            if (
                not explicit_device
                and not auto_tried
                and not stop_event.is_set()
                and result.reason in ("silent_input", "no_signal")
                and 0 <= result.max_abs <= 2
            ):
                auto_tried = True
                try:
                    current_stream.stop_stream()
                    current_stream.close()
                except Exception:
                    pass
                stream = None
                selected = auto_input_device_index(pyaudio_mod=pyaudio)
                if selected is not None and selected != preferred:
                    log.info(
                        "Micro #%s chỉ trả về dither; chuyển sang micro #%s.",
                        preferred,
                        selected,
                    )
                    preferred = selected
                    continue
            return result
    finally:
        try:
            if stream is not None:
                stream.stop_stream()
                stream.close()
        finally:
            pa.terminate()
