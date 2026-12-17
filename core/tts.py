"""Bộ máy phát giọng nói của Berry.

Berry Signature Voice ưu tiên hoàn toàn offline:

    1. Piper     - engine chính, model vi_VN-csa-voice-piper-v3-medium (models/tts).
    2. pyttsx3   - chỉ dùng khi máy có giọng tiếng Việt.
    3. SAPI      - chỉ dùng khi máy có giọng tiếng Việt.
    4. edge-tts  - chỉ bật khi BERRY_TTS_ALLOW_ONLINE=1 (mặc định tắt).

Tham số cảm xúc được lấy từ :mod:`core.voice_profile`; Piper chỉ nhận các
tham số nó thực sự hỗ trợ (length_scale, noise_scale, noise_w_scale, volume).
Mọi engine đều chạy trong QThread (TTSWorker) để giao diện không bị đơ.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
import ctypes
import gc
import json
import logging
import os
import re
import threading
import time
import wave
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from . import config
from .voice_profile import VoiceProfile, load_profile

log = logging.getLogger(__name__)

_PROFILE: VoiceProfile = load_profile(config.VOICE_PROFILE_PATH)
_PROFILE_LOCK = threading.Lock()


def voice_profile() -> VoiceProfile:
    """Hồ sơ giọng đang dùng (chỉ đọc)."""
    return _PROFILE


def reload_voice_profile() -> VoiceProfile:
    """Nạp lại hồ sơ từ ``data/voice_profile.json`` nếu có."""
    global _PROFILE
    with _PROFILE_LOCK:
        _PROFILE = load_profile(config.VOICE_PROFILE_PATH)
    return _PROFILE

_IS_WINDOWS = os.name == "nt"

_STOP = threading.Event()
_MCI_ALIAS = "berry_tts"

_LIP_SYNC_LOCK = threading.Lock()
_LIP_SYNC_CALLBACK = None


def set_lip_sync_callback(callback) -> None:
    """Đăng ký callback nhận mức mở miệng (0.0..1.0) trên luồng phát âm thanh."""
    global _LIP_SYNC_CALLBACK
    with _LIP_SYNC_LOCK:
        _LIP_SYNC_CALLBACK = callback


def clear_lip_sync_callback(callback) -> None:
    """Gỡ callback lip sync nếu vẫn đang trỏ tới ``callback`` (tránh rò rỉ tham chiếu)."""
    global _LIP_SYNC_CALLBACK
    with _LIP_SYNC_LOCK:
        if _LIP_SYNC_CALLBACK == callback:
            _LIP_SYNC_CALLBACK = None


def _emit_lip_sync(level: float) -> None:
    with _LIP_SYNC_LOCK:
        cb = _LIP_SYNC_CALLBACK
    if cb is None:
        return
    try:
        cb(max(0.0, min(1.0, float(level))))
    except Exception:
        pass

_GEN = 0
_GEN_LOCK = threading.Lock()


def new_generation() -> int:
    global _GEN
    with _GEN_LOCK:
        _GEN += 1
        return _GEN


def _is_current(generation: int | None) -> bool:
    if generation is None:
        return True
    with _GEN_LOCK:
        return generation == _GEN


def _mci(command: str) -> str:
    """Gửi lệnh MCI tới Windows (dùng để phát MP3 không cần thư viện ngoài)."""
    if not _IS_WINDOWS:
        raise OSError("MCI chỉ có trên Windows")
    buf = ctypes.create_unicode_buffer(512)
    rc = ctypes.windll.winmm.mciSendStringW(command, buf, 512, None)
    if rc != 0:
        err = ctypes.create_unicode_buffer(512)
        ctypes.windll.winmm.mciGetErrorStringW(rc, err, 512)
        raise OSError(f"MCI {rc}: {err.value}")
    return buf.value


def stop_speaking() -> None:
    """Dừng ngay câu đang đọc (gọi được từ luồng khác)."""
    _STOP.set()
    new_generation()
    _emit_lip_sync(0.0)
    if not _IS_WINDOWS:
        return
    try:
        _mci(f"stop {_MCI_ALIAS}")
    except OSError:
        pass
    try:
        _mci(f"close {_MCI_ALIAS}")
    except OSError:
        pass


_EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF\uFE0F\u200D]"
)
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MD_HEADING_BULLET_RE = re.compile(r"(?m)^\s*(?:#{1,6}\s+|[-*•]\s+)")
_MD_BOLD_ITALIC_RE = re.compile(r"(\*\*|__|~~|`+)")
_MARK_RE = re.compile(r"[*_`#>~|]+")
_TTS_EMOTION_TAG_RE = re.compile(
    r"\[(?:binh_thuong|vui|hao_hung|buon|buồn|ngac_nhien|lo_lang|dang_nghi|buon_ngu|"
    r"quan_tam|tinh_nghich|ngai_ngung|lam_nung|nho_nho|vui_mung|gian|dong_cam|to_mo|"
    r"hoai_nghi|tu_tin|xoay|nhac_nho)\]",
    re.IGNORECASE,
)
_TTS_STAGE_PAREN_RE = re.compile(r"\(([^()\r\n]{2,80})\)")
_TTS_STAGE_CUES = (
    "cuoi", "cười", "tho dai", "thở dài", "nhan nhe tay", "nhấn nhẹ tay",
    "nhay mat", "nháy mắt", "nghieng dau", "nghiêng đầu", "gat dau", "gật đầu",
    "lac dau", "lắc đầu", "lam nung", "làm nũng", "vay tay", "vẫy tay",
    "le luoi", "lè lưỡi", "ngap", "ngáp", "nhun vai", "nhún vai",
)
_TTS_LEADING_STRAY_RE = re.compile(r"^[\s,.;:…\-–—]+")


def clean_text(text: str) -> str:
    """Làm sạch văn bản dành riêng cho Piper TTS: gỡ emotion label, stage direction, Markdown, URL, emoji.

    Giữ nguyên tiếng Việt có dấu, số thập phân (3.14), dấu hỏi (?) và nội dung ngoặc thực tế.
    """
    if not text:
        return ""
    out = _TTS_EMOTION_TAG_RE.sub(" ", str(text))

    def _drop_stage(m: re.Match) -> str:
        inner = m.group(1).strip().casefold()
        if any(cue in inner for cue in _TTS_STAGE_CUES):
            return " "
        return m.group(0)

    out = _TTS_STAGE_PAREN_RE.sub(_drop_stage, out)
    out = _URL_RE.sub(" ", out)
    out = _MD_HEADING_BULLET_RE.sub("", out)
    out = _MD_BOLD_ITALIC_RE.sub("", out)
    out = _MARK_RE.sub(" ", out)
    out = _EMOJI_RE.sub(" ", out)
    out = re.sub(r"\s+([,.;:!?])", r"\1", out)
    out = re.sub(r"\s+", " ", out).strip()
    if out and not re.match(r"^\.\d", out):
        out = _TTS_LEADING_STRAY_RE.sub("", out).strip()
    return out


def _chunks(text: str, limit: int = 280) -> list[str]:
    """Chia câu dài thành đoạn nhỏ để vừa đọc vừa kiểm tra lệnh dừng."""
    parts = re.split(r"(?<=[.!?;:])\s+", text)
    result: list[str] = []
    current = ""
    for part in parts:
        if not part:
            continue
        if len(current) + len(part) + 1 <= limit:
            current = f"{current} {part}".strip()
        else:
            if current:
                result.append(current)
            while len(part) > limit:
                result.append(part[:limit])
                part = part[limit:]
            current = part
    if current:
        result.append(current)
    return result or [text]


_EDGE_FAILS = 0
_EDGE_RETRY_AT = 0.0
_EDGE_LOCK = threading.Lock()


def _edge_params(emotion: str | None) -> tuple[str, str]:
    """Tính ``(rate, volume)`` cho edge-tts theo cảm xúc hiện có.

    edge-tts không hỗ trợ pitch/emphasis, chỉ có rate & volume dạng phần trăm.
    Ta dịch nhãn cảm xúc (qua hồ sơ giọng) sang độ lệch nhỏ so với cấu hình
    gốc, để giọng online cũng phân biệt được vui/ngái ngùng/buồn ngủ...
    """
    canonical = _PROFILE.canonical_emotion(emotion)
    base_rate = str(config.TTS_RATE or "+0%")
    match = re.search(r"[-+]?\d+", base_rate)
    try:
        base_value = int(match.group()) if match else 0
    except (TypeError, ValueError):
        base_value = 0
    delta = int(config.EDGE_EMOTION_RATE.get(canonical, 0))
    rate = f"{base_value + delta:+d}%"
    vol_delta = int(config.EDGE_EMOTION_VOLUME.get(canonical, 0))
    volume = f"{vol_delta:+d}%" if vol_delta else "+0%"
    return rate, volume


def _speak_edge(
    text: str, generation: int | None = None, emotion: str | None = None
) -> bool:
    global _EDGE_FAILS, _EDGE_RETRY_AT
    now = time.monotonic()
    with _EDGE_LOCK:
        if _EDGE_FAILS >= 2:
            if now < _EDGE_RETRY_AT:
                return False
            _EDGE_FAILS = 0
    if _STOP.is_set() or not _is_current(generation):
        return True
    try:
        import edge_tts
    except ImportError:
        return False

    config.ensure_dirs()
    out = config.VOICE / f"_edge_{os.getpid()}_{threading.get_ident()}.mp3"

    async def generate() -> None:
        rate, volume = _edge_params(emotion)
        communicate = edge_tts.Communicate(
            text, config.TTS_VOICE, rate=rate, volume=volume
        )
        await communicate.save(str(out))

    try:
        asyncio.run(asyncio.wait_for(generate(), timeout=8.0))
    except Exception as exc:
        out.unlink(missing_ok=True)
        if _STOP.is_set() or not _is_current(generation):
            return True
        with _EDGE_LOCK:
            _EDGE_FAILS += 1
            if _EDGE_FAILS >= 2:
                _EDGE_RETRY_AT = time.monotonic() + 120.0
        log.warning("edge-tts lỗi (%s), chuyển engine khác.", exc)
        return False

    try:
        if _STOP.is_set() or not _is_current(generation):
            return True
        ok = _play_mp3(out, generation)
        if ok:
            with _EDGE_LOCK:
                _EDGE_FAILS = 0
                _EDGE_RETRY_AT = 0.0
        return ok
    finally:
        out.unlink(missing_ok=True)


_ALLOWED_AUDIO_SUFFIXES = frozenset({".wav", ".mp3"})


def _validate_mci_path(path: Path) -> str | None:
    """Xác thực đường dẫn âm thanh trước khi ghép vào lệnh MCI.

    Từ chối dấu ngoặc kép ``"``, ký tự điều khiển và định dạng không hợp lệ.
    """
    try:
        resolved = Path(path).resolve()
    except OSError:
        return None
    if resolved.suffix.lower() not in _ALLOWED_AUDIO_SUFFIXES:
        return None
    if not resolved.is_file():
        return None
    raw = str(resolved)
    if '"' in raw or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        return None
    return raw


def _play_file(path: Path, mci_type: str, generation: int | None = None) -> bool:
    """Phát file qua MCI và tự dừng khi có tín hiệu _STOP.

    Không dùng ``play ... wait`` vì lệnh stop từ luồng khác không cắt được
    lệnh wait (khiến luồng TTS treo tới hết file). Ta tự kiểm tra trạng thái
    mỗi 50 ms để dừng ngay khi người dùng đổi câu.
    """
    if not _IS_WINDOWS:
        return False
    safe_path = _validate_mci_path(path)
    if not safe_path:
        log.warning("Từ chối phát file âm thanh có đường dẫn/định dạng không hợp lệ.")
        return False
    if _STOP.is_set() or not _is_current(generation):
        return True
    try:
        _mci(f"close {_MCI_ALIAS}")
    except OSError:
        pass
    lip_player = None
    with _LIP_SYNC_LOCK:
        has_lip_cb = _LIP_SYNC_CALLBACK is not None
    if has_lip_cb and mci_type == "waveaudio":
        try:
            from .lip_sync import LipSyncEnvelopePlayer

            lip_player = LipSyncEnvelopePlayer.from_wav(safe_path)
            if not lip_player.has_data:
                lip_player = None
        except Exception:
            lip_player = None
    poll_sleep = 0.02 if lip_player is not None else 0.05
    try:
        _mci(f'open "{safe_path}" type {mci_type} alias {_MCI_ALIAS}')
        if lip_player is not None:
            try:
                _mci(f"set {_MCI_ALIAS} time format milliseconds")
            except OSError:
                pass
        _mci(f"play {_MCI_ALIAS}")
        play_start = time.monotonic()
        while not _STOP.is_set() and _is_current(generation):
            try:
                mode = _mci(f"status {_MCI_ALIAS} mode").strip().lower()
            except OSError:
                break
            if mode != "playing":
                break
            if lip_player is not None:
                elapsed = time.monotonic() - play_start
                try:
                    pos_raw = _mci(f"status {_MCI_ALIAS} position").strip()
                    if pos_raw.isdigit():
                        elapsed = int(pos_raw) / 1000.0
                except OSError:
                    pass
                _emit_lip_sync(lip_player.level_at(elapsed))
            if _STOP.wait(poll_sleep):
                break
        return True
    except OSError as exc:
        log.warning("Không phát được %s: %s", path.suffix, exc)
        return False
    finally:
        if lip_player is not None:
            lip_player.stop()
        _emit_lip_sync(0.0)
        try:
            _mci(f"stop {_MCI_ALIAS}")
        except OSError:
            pass
        try:
            _mci(f"close {_MCI_ALIAS}")
        except OSError:
            pass


def _play_mp3(path: Path, generation: int | None = None) -> bool:
    return _play_file(path, "mpegvideo", generation)


def _play_wav(path: Path, generation: int | None = None) -> bool:
    return _play_file(path, "waveaudio", generation)


_PIPER_LOCK = threading.Lock()
_PIPER_LOAD_LOCK = threading.Lock()
_PIPER_VOICE = None
_PIPER_MODEL_PATH: str | None = None
_PREWARM_STARTED = False


def _cleanup_stale_piper_temp_files(max_age_seconds: float = 300.0) -> None:
    """Dọn các file tạm ``_piper_*.wav`` mồ côi do tiến trình cũ tắt đột ngột."""
    try:
        now = time.time()
        if not config.VOICE.is_dir():
            return
        for path in config.VOICE.glob("_piper_*.wav"):
            try:
                if (now - path.stat().st_mtime) >= max_age_seconds:
                    path.unlink(missing_ok=True)
            except OSError:
                pass
    except Exception:
        pass


_PIPER_IN_USE = 0
_PIPER_LAST_USED = 0.0
_PIPER_UNLOAD_TIMER: threading.Timer | None = None


def _cancel_piper_unload_timer_locked() -> None:
    global _PIPER_UNLOAD_TIMER
    timer = _PIPER_UNLOAD_TIMER
    _PIPER_UNLOAD_TIMER = None
    if timer is not None:
        timer.cancel()


def _schedule_piper_unload_locked() -> None:
    global _PIPER_UNLOAD_TIMER
    _cancel_piper_unload_timer_locked()
    timeout = float(getattr(config, "TTS_IDLE_UNLOAD_SECONDS", 600.0))
    if timeout <= 0.0 or _PIPER_VOICE is None or _PIPER_IN_USE > 0:
        return
    timer = threading.Timer(timeout, _on_piper_idle_timeout)
    timer.daemon = True
    timer.name = "berry-piper-unload"
    _PIPER_UNLOAD_TIMER = timer
    timer.start()


def _on_piper_idle_timeout() -> None:
    unload_piper_voice(force=False)


def cancel_idle_unload() -> None:
    """Hủy timer tự giải phóng Piper (gọi khi đóng ứng dụng)."""
    with _PIPER_LOAD_LOCK:
        _cancel_piper_unload_timer_locked()


def is_piper_loaded() -> bool:
    with _PIPER_LOAD_LOCK:
        return _PIPER_VOICE is not None


def unload_piper_voice(*, force: bool = False) -> bool:
    """Giải phóng model Piper ONNX khi nhàn rỗi lâu; không bao giờ unload khi đang phát/tổng hợp."""
    global _PIPER_VOICE, _PIPER_MODEL_PATH, _PREWARM_STARTED
    with _PIPER_LOAD_LOCK:
        if _PIPER_VOICE is None:
            _cancel_piper_unload_timer_locked()
            return False
        if _PIPER_IN_USE > 0:
            return False
        timeout = float(getattr(config, "TTS_IDLE_UNLOAD_SECONDS", 600.0))
        if not force and timeout > 0.0:
            elapsed = time.monotonic() - _PIPER_LAST_USED
            if elapsed < timeout - 0.5:
                _schedule_piper_unload_locked()
                return False
        _cancel_piper_unload_timer_locked()
        _PIPER_VOICE = None
        _PIPER_MODEL_PATH = None
        _PREWARM_STARTED = False
    gc.collect()
    log.info("Đã giải phóng model Piper TTS sau thời gian nhàn rỗi.")
    return True


def _load_piper_voice_with_threads(model_path: str, config_path: str):
    """Nạp PiperVoice với SessionOptions giới hạn số luồng CPU riêng (không đổi biến toàn hệ thống)."""
    import onnxruntime
    from piper import PiperConfig, PiperVoice

    cpu_threads = max(1, min(8, int(getattr(config, "PIPER_CPU_THREADS", 4))))
    opts = onnxruntime.SessionOptions()
    opts.intra_op_num_threads = cpu_threads
    opts.inter_op_num_threads = 1
    with open(config_path, "r", encoding="utf-8") as cfg_file:
        piper_cfg = PiperConfig.from_dict(json.load(cfg_file))
    session = onnxruntime.InferenceSession(
        model_path,
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    return PiperVoice(config=piper_cfg, session=session)


def _get_piper_voice():
    """Nạp Piper một lần và dùng lại; tự nạp lại nếu đổi model hoặc đã unload."""
    global _PIPER_VOICE, _PIPER_MODEL_PATH, _PIPER_LAST_USED
    model_path = str(config.PIPER_MODEL)
    with _PIPER_LOAD_LOCK:
        _cancel_piper_unload_timer_locked()
        if _PIPER_VOICE is None or _PIPER_MODEL_PATH != model_path:
            _cleanup_stale_piper_temp_files()
            log.info(
                "Đang nạp Piper model %s (cpu_threads=%d)",
                config.PIPER_MODEL.name,
                int(getattr(config, "PIPER_CPU_THREADS", 4)),
            )
            try:
                _PIPER_VOICE = _load_piper_voice_with_threads(
                    model_path, str(config.PIPER_CONFIG)
                )
            except Exception:
                from piper import PiperVoice

                _PIPER_VOICE = PiperVoice.load(
                    model_path,
                    config_path=str(config.PIPER_CONFIG),
                    use_cuda=False,
                )
            _PIPER_MODEL_PATH = model_path
            log.info("Đã nạp Piper model %s", config.PIPER_MODEL.name)
        _PIPER_LAST_USED = time.monotonic()
        if _PIPER_IN_USE == 0:
            _schedule_piper_unload_locked()
        return _PIPER_VOICE


@contextmanager
def _acquire_piper_voice():
    """Mượn model Piper an toàn giữa các luồng: khóa chống unload khi đang tổng hợp/phát."""
    global _PIPER_IN_USE, _PIPER_LAST_USED
    with _PIPER_LOAD_LOCK:
        _cancel_piper_unload_timer_locked()
        _PIPER_IN_USE += 1
    try:
        voice = _get_piper_voice()
        yield voice
    finally:
        with _PIPER_LOAD_LOCK:
            _PIPER_IN_USE = max(0, _PIPER_IN_USE - 1)
            _PIPER_LAST_USED = time.monotonic()
            if _PIPER_IN_USE == 0:
                _schedule_piper_unload_locked()


def _synthesis_config(emotion: str | None):
    """Chuyển cảm xúc Berry thành tham số Piper (giữ chung speaker_id)."""
    from piper import SynthesisConfig

    params = _PROFILE.synth_params(emotion)
    factor = float(getattr(config, "PIPER_LENGTH_SCALE_FACTOR", 0.80))
    min_ls = float(getattr(config, "PIPER_MIN_LENGTH_SCALE", 0.78))
    length_scale = round(max(min_ls, params.length_scale * factor), 4)
    pause_ms = int(params.pause_ms)
    if pause_ms > 220:
        pause_ms = min(pause_ms, int(getattr(config, "PIPER_MAX_CHUNK_PAUSE_MS", 160)))
    return (
        SynthesisConfig(
            speaker_id=params.speaker_id,
            length_scale=length_scale,
            noise_scale=params.noise_scale,
            noise_w_scale=params.noise_w_scale,
            normalize_audio=True,
            volume=params.volume,
        ),
        pause_ms,
        params.pitch_shift_semitones,
    )


def _wsola_time_stretch(samples, sample_rate: int, ratio: float):
    """Giãn/nén thời lượng giọng nói bằng WSOLA (giữ cao độ, hạn chế méo tiếng)."""
    import numpy as np

    n = len(samples)
    win_len = max(256, int(round(sample_rate * 0.024)) & ~1)
    if n <= win_len * 2:
        return samples
    hop_out = win_len // 2
    tolerance = max(16, int(round(sample_rate * 0.004)))
    win = np.hanning(win_len).astype(np.float32)

    stretched_len = max(win_len, int(round(n * ratio)))
    out = np.zeros(stretched_len + win_len, dtype=np.float32)
    norm = np.zeros(stretched_len + win_len, dtype=np.float32)

    out[:win_len] += samples[:win_len] * win
    norm[:win_len] += win
    prev_in = 0
    out_pos = hop_out

    while out_pos + win_len <= len(out):
        expected_in = int(round(out_pos / ratio))
        if expected_in + win_len > n:
            break

        ref_start = prev_in + hop_out
        if ref_start + hop_out <= n:
            ref = samples[ref_start : ref_start + hop_out]
            s_min = max(0, expected_in - tolerance)
            s_max = min(n - win_len, expected_in + tolerance)
            if s_max > s_min:
                region = samples[s_min : s_max + hop_out]
                corr = np.correlate(region, ref, mode="valid")
                best_in = s_min + int(np.argmax(corr))
            else:
                best_in = max(0, min(n - win_len, expected_in))
        else:
            best_in = max(0, min(n - win_len, expected_in))

        out[out_pos : out_pos + win_len] += samples[best_in : best_in + win_len] * win
        norm[out_pos : out_pos + win_len] += win
        prev_in = best_in
        out_pos += hop_out

    mask = norm > 1e-6
    out[mask] /= norm[mask]
    return out[:stretched_len]


def _resample_to_length(samples, target_len: int):
    """Lấy mẫu lại về đúng độ dài gốc bằng nội suy lập phương Catmull-Rom (thuần NumPy, <2ms)."""
    import numpy as np

    src_len = len(samples)
    if src_len == target_len or src_len < 4 or target_len < 2:
        return samples[:target_len]
    pos = np.linspace(0.0, float(src_len - 1), num=target_len, dtype=np.float64)
    idx = np.floor(pos).astype(np.int64)
    frac = (pos - idx).astype(np.float32)

    i0 = np.clip(idx - 1, 0, src_len - 1)
    i1 = np.clip(idx, 0, src_len - 1)
    i2 = np.clip(idx + 1, 0, src_len - 1)
    i3 = np.clip(idx + 2, 0, src_len - 1)

    y0 = samples[i0]
    y1 = samples[i1]
    y2 = samples[i2]
    y3 = samples[i3]

    f2 = frac * frac
    f3 = f2 * frac
    out = 0.5 * (
        (2.0 * y1)
        + (-y0 + y2) * frac
        + (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) * f2
        + (-y0 + 3.0 * y1 - 3.0 * y2 + y3) * f3
    )
    return out.astype(np.float32, copy=False)


def _pitch_shift_pcm_int16(samples, sample_rate: int, semitones: float):
    """Tăng/giảm pitch trên mảng PCM int16 (1D mono), giữ nguyên thời lượng & âm lượng."""
    import numpy as np

    if abs(semitones) < 0.05 or len(samples) < 1024:
        return samples
    ratio = float(2.0 ** (semitones / 12.0))
    x = samples.astype(np.float32) / 32768.0
    rms_in = float(np.sqrt(np.mean(x * x)))

    stretched = _wsola_time_stretch(x, sample_rate, ratio)
    shifted = _resample_to_length(stretched, len(x))

    rms_out = float(np.sqrt(np.mean(shifted * shifted)))
    if rms_in > 1e-6 and rms_out > 1e-6:
        gain = max(0.75, min(1.30, rms_in / rms_out))
        shifted = shifted * gain
    peak = float(np.max(np.abs(shifted))) if len(shifted) else 0.0
    if peak > 0.98:
        shifted = shifted * (0.98 / peak)

    return np.clip(np.round(shifted * 32767.0), -32768, 32767).astype(np.int16)


def _apply_pitch_shift_wav(wav_path: Path, semitones: float) -> bool:
    """Hậu xử lý tăng/giảm Pitch trực tiếp trên file WAV Piper (fallback an toàn nếu lỗi)."""
    if abs(float(semitones or 0.0)) < 0.05:
        return False
    try:
        import numpy as np

        with wave.open(str(wav_path), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
        if sampwidth != 2 or n_frames < 1024 or sample_rate <= 0:
            return False

        pcm = np.frombuffer(raw, dtype=np.int16)
        if n_channels == 1:
            processed = _pitch_shift_pcm_int16(pcm, sample_rate, float(semitones))
        else:
            reshaped = pcm.reshape(-1, n_channels)
            channels = [
                _pitch_shift_pcm_int16(reshaped[:, ch], sample_rate, float(semitones))
                for ch in range(n_channels)
            ]
            processed = np.stack(channels, axis=1).reshape(-1)

        if processed.size == 0:
            return False
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(n_channels)
            wf.setsampwidth(sampwidth)
            wf.setframerate(sample_rate)
            wf.writeframes(processed.tobytes())
        return True
    except Exception as exc:
        log.warning("Hậu xử lý Pitch lỗi (%s), phát giọng Piper gốc.", exc)
        return False


def prewarm() -> bool:
    """Nạp sẵn model Piper (chạy đồng bộ). Trả về True nếu sẵn sàng."""
    if not (config.PIPER_MODEL.is_file() and config.PIPER_CONFIG.is_file()):
        return False
    try:
        _get_piper_voice()
        return True
    except Exception as exc:  # noqa: BLE001 - prewarm không được làm sập app
        log.warning("Prewarm Piper lỗi: %s", exc)
        return False


def prewarm_async() -> None:
    """Nạp model trong luồng nền để câu đầu tiên không phải chờ."""
    global _PREWARM_STARTED
    if not config.PIPER_PREWARM:
        return
    with _PIPER_LOAD_LOCK:
        if _PREWARM_STARTED:
            return
        _PREWARM_STARTED = True
    threading.Thread(
        target=prewarm, name="berry-tts-prewarm", daemon=True
    ).start()


def _speak_piper(
    text: str, generation: int | None = None, emotion: str | None = None
) -> bool:
    if not (config.PIPER_MODEL.is_file() and config.PIPER_CONFIG.is_file()):
        return False

    config.ensure_dirs()
    played_any = False
    try:
        syn_config, pause_ms, pitch_semitones = _synthesis_config(emotion)
        deadline = time.monotonic() + config.PIPER_SYNTH_TIMEOUT
        chunks = _chunks(text, config.PIPER_CHUNK_LIMIT)
        for index, chunk in enumerate(chunks):
            if _STOP.is_set() or not _is_current(generation):
                return True
            if time.monotonic() > deadline:
                log.warning(
                    "Piper vượt %.1fs, bỏ %d/%d chunk còn lại.",
                    config.PIPER_SYNTH_TIMEOUT,
                    len(chunks) - index,
                    len(chunks),
                )
                return played_any
            wav_path = config.VOICE / (
                f"_piper_{os.getpid()}_{threading.get_ident()}_{index}.wav"
            )
            try:
                with _PIPER_LOCK, _acquire_piper_voice() as voice:
                    with wave.open(str(wav_path), "wb") as wav_file:
                        voice.synthesize_wav(
                            chunk, wav_file, syn_config=syn_config
                        )
                if _STOP.is_set() or not _is_current(generation):
                    return True
                if abs(pitch_semitones) >= 0.05:
                    _apply_pitch_shift_wav(wav_path, pitch_semitones)
                if _STOP.is_set() or not _is_current(generation):
                    return True
                if not _play_wav(wav_path, generation):
                    return played_any
                played_any = True
                if index + 1 < len(chunks) and pause_ms > 0:
                    _STOP.wait(timeout=pause_ms / 1000.0)
            finally:
                wav_path.unlink(missing_ok=True)
        return True
    except Exception as exc:
        log.warning("Piper lỗi: %s", exc)
        return played_any


def synthesize_preview(
    text: str, emotion: str | None = "binh_thuong", out_path: Path | str | None = None
) -> Path:
    """Tổng hợp WAV bằng Piper nhưng **không phát âm thanh**.

    Dùng cho kiểm thử/benchmark. Raise nếu model không có hoặc tổng hợp lỗi.
    """
    text = clean_text(text)
    if not text:
        raise ValueError("text rỗng")
    if not (config.PIPER_MODEL.is_file() and config.PIPER_CONFIG.is_file()):
        raise FileNotFoundError("Chưa có model Piper trong models/tts")
    config.ensure_dirs()
    if out_path is None:
        out_path = config.VOICE / f"_preview_{int(time.time() * 1000)}.wav"
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    syn_config, _, pitch_semitones = _synthesis_config(emotion)
    with _PIPER_LOCK, _acquire_piper_voice() as voice:
        with wave.open(str(out), "wb") as wav_file:
            voice.synthesize_wav(text, wav_file, syn_config=syn_config)
    if abs(pitch_semitones) >= 0.05:
        _apply_pitch_shift_wav(out, pitch_semitones)
    return out


_SAPI_SVSF_ASYNC = 1
_SAPI_SVSF_PURGE = 2
_SAPI_POLL_MS = 50


@contextmanager
def _com_apartment():
    """Khởi tạo COM trên đúng thread đang gọi SAPI và luôn giải phóng trong finally."""
    if not _IS_WINDOWS:
        yield
        return
    uninit = None
    try:
        import pythoncom

        pythoncom.CoInitialize()
        uninit = pythoncom.CoUninitialize
    except ImportError:
        try:
            hr = ctypes.windll.ole32.CoInitialize(None)
            if hr in (0, 1):
                uninit = ctypes.windll.ole32.CoUninitialize
        except Exception:
            log.debug("Không khởi tạo được COM qua ole32", exc_info=True)
    except Exception:
        log.debug("Bỏ qua CoInitialize trên thread hiện tại", exc_info=True)
    try:
        yield
    finally:
        if uninit is not None:
            try:
                uninit()
            except Exception:
                log.debug("CoUninitialize lỗi", exc_info=True)


def _find_vietnamese_sapi_token(voice):
    for token in voice.GetVoices():
        description = str(token.GetDescription() or "").lower()
        if "vietnam" in description or "vi-vn" in description:
            return token
    return None


def _vietnamese_sapi_voice() -> str | None:
    if not _IS_WINDOWS:
        return None
    try:
        import win32com.client

        with _com_apartment():
            voice = win32com.client.Dispatch("SAPI.SpVoice")
            token = _find_vietnamese_sapi_token(voice)
            return token.Id if token is not None else None
    except Exception:
        return None


def _speak_sapi(
    text: str, generation: int | None = None, emotion: str | None = None
) -> bool:
    if not _IS_WINDOWS:
        return False
    if _STOP.is_set() or not _is_current(generation):
        return True
    try:
        import win32com.client
    except ImportError:
        return False
    try:
        with _com_apartment():
            voice = win32com.client.Dispatch("SAPI.SpVoice")
            token = _find_vietnamese_sapi_token(voice)
            if token is None:
                return False
            voice.Voice = token
            voice.Rate = 0
            if _STOP.is_set() or not _is_current(generation):
                return True
            try:
                voice.Speak(text, _SAPI_SVSF_ASYNC)
                while not _STOP.is_set() and _is_current(generation):
                    if voice.WaitUntilDone(_SAPI_POLL_MS):
                        break
                if _STOP.is_set() or not _is_current(generation):
                    try:
                        voice.Speak("", _SAPI_SVSF_ASYNC | _SAPI_SVSF_PURGE)
                    except Exception:
                        log.debug("Không thể xóa hàng đợi SAPI khi dừng", exc_info=True)
            except TypeError:
                voice.Speak(text)
        return True
    except Exception as exc:
        log.warning("SAPI lỗi: %s", exc)
        return False


def _speak_pyttsx3(
    text: str, generation: int | None = None, emotion: str | None = None
) -> bool:
    if not _is_current(generation):
        return True
    try:
        import pyttsx3
    except ImportError:
        return False
    try:
        engine = pyttsx3.init()
        vietnamese = None
        for voice in engine.getProperty("voices"):
            label = f"{voice.name} {voice.id}".lower()
            if "vietnam" in label or "vi_vn" in label or "vi-vn" in label:
                vietnamese = voice.id
                break
        if not vietnamese:
            return False
        engine.setProperty("voice", vietnamese)
        engine.setProperty("rate", 165)
        engine.say(text)
        engine.runAndWait()
        return True
    except Exception as exc:
        log.warning("pyttsx3 lỗi: %s", exc)
        return False


def available_engines() -> list[str]:
    """Tên các engine có khả năng chạy trên máy này (để hiển thị/kiểm tra)."""
    engines: list[str] = []
    if config.PIPER_MODEL.is_file():
        try:
            import piper  # noqa: F401

            engines.append("piper")
        except ImportError:
            pass
    try:
        import pyttsx3  # noqa: F401

        engines.append("pyttsx3")
    except ImportError:
        pass
    if _IS_WINDOWS:
        engines.append("sapi")
    if config.TTS_ALLOW_ONLINE:
        try:
            import edge_tts  # noqa: F401

            engines.append("edge-tts")
        except ImportError:
            pass
    return engines


def speak(
    text: str, generation: int | None = None, emotion: str | None = None
) -> bool:
    """Đọc một đoạn text. Trả về True nếu đã phát được.

    ``emotion`` là nhãn cảm xúc hiện có của Berry (``vui``, ``lo_lang``...).
    Nhãn thiếu/không hợp lệ được hồ sơ giọng quy về ``binh_thuong``.
    """
    if not _is_current(generation):
        return True
    _STOP.clear()
    text = clean_text(text)
    if not text:
        return False

    engines = [_speak_piper, _speak_pyttsx3, _speak_sapi]
    if config.TTS_ALLOW_ONLINE:
        engines.append(_speak_edge)

    for engine in engines:
        if _STOP.is_set() or not _is_current(generation):
            return True
        try:
            if engine(text, generation, emotion):
                if _is_current(generation):
                    log.info(
                        "TTS engine=%s emotion=%s",
                        engine.__name__,
                        _PROFILE.canonical_emotion(emotion),
                    )
                return True
        except Exception:
            log.exception("TTS engine %s thất bại", engine.__name__)
    log.warning("Không engine TTS nào phát được.")
    return False


class TTSWorker(QThread):
    """Đọc text trong luồng nền."""

    started_speaking = Signal()
    finished_speaking = Signal(bool)

    def __init__(self, text: str, emotion: str | None = None) -> None:
        super().__init__()
        self._text = text
        self._emotion = emotion
        self._generation = new_generation()

    def run(self) -> None:  # noqa: D401 - Qt API
        self.started_speaking.emit()
        try:
            ok = speak(self._text, self._generation, self._emotion)
        except Exception:
            log.exception("TTSWorker lỗi")
            ok = False
        finally:
            if _is_current(self._generation):
                self.finished_speaking.emit(ok)
