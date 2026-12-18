"""Truy cập mô hình nhận dạng giọng nói offline (faster-whisper cục bộ + Vosk tiếng Việt).

Hoàn toàn offline trên CPU, không gửi âm thanh ra ngoài và không tự tải model từ Internet:

- STT chính (ưu tiên khi có sẵn cache cục bộ): ``faster-whisper`` (CTranslate2 int8,
  ``local_files_only=True``, ``language="vi"``, ``beam_size=5``).
- STT dự phòng & Wake Word streaming: ``vendor/vosk`` + ``models/stt/vosk-model-small-vn-0.4``.

Nếu thiếu mô hình cục bộ, các API trả về ``False``/chuỗi rỗng và tầng gọi hiển thị
thông báo rõ ràng.
"""

from __future__ import annotations

import contextlib
import gc
import json
import logging
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np

from . import config
from .text_utils import fold_stripped as _fold_text

log = logging.getLogger(__name__)

VENDOR_DIR = config.resolve_resource_path("vendor")
MODEL_DIR = config.resolve_resource_path("models", "stt", "vosk-model-small-vn-0.4")
SAMPLE_RATE = 16000

_MODEL = None
_MODEL_LOCK = threading.Lock()
_VOSK_IN_USE = 0
_VOSK_LAST_USED = 0.0

_WHISPER_MODEL = None
_WHISPER_LOCK = threading.RLock()
_WHISPER_CHECKED = False
_WHISPER_AVAILABLE = False
_WHISPER_IN_USE = 0
_WHISPER_LAST_USED = 0.0
_WHISPER_UNLOAD_TIMER: threading.Timer | None = None


def ensure_vendor_path() -> None:
    """Cho phép nạp ``vosk`` đã đặt trong ``vendor/`` của dự án (chế độ dev/portable)."""
    if config.is_frozen() and not VENDOR_DIR.is_dir():
        return
    path = str(VENDOR_DIR)
    if VENDOR_DIR.is_dir() and path not in sys.path:
        sys.path.insert(0, path)


def model_present() -> bool:
    return (MODEL_DIR / "am" / "final.mdl").is_file()


def _whisper_cache_present(model_name: str | None = None) -> bool:
    """Kiểm tra model faster-whisper đã có sẵn cục bộ (không tải từ Internet)."""
    name = (model_name or getattr(config, "STT_WHISPER_MODEL", "base")).strip()
    local_dir = Path(name)
    if local_dir.is_dir() and (local_dir / "model.bin").is_file():
        return True
    hf_hub = Path.home() / ".cache" / "huggingface" / "hub" / f"models--Systran--faster-whisper-{name}"
    if hf_hub.is_dir() and any(hf_hub.rglob("model.bin")):
        return True
    local_models_dir = config.resolve_resource_path(
        "models", "stt", f"faster-whisper-{name}"
    )
    if local_models_dir.is_dir() and (local_models_dir / "model.bin").is_file():
        return True
    return False


def _whisper_available_locked() -> bool:
    """Kiểm tra ``faster-whisper`` nội bộ (yêu cầu caller đang giữ ``_WHISPER_LOCK``)."""
    global _WHISPER_CHECKED, _WHISPER_AVAILABLE
    if _WHISPER_CHECKED:
        return _WHISPER_AVAILABLE
    try:
        import faster_whisper  # noqa: F401

        _WHISPER_AVAILABLE = _whisper_cache_present()
    except Exception:
        log.debug("faster-whisper không khả dụng hoặc thiếu model cục bộ", exc_info=True)
        _WHISPER_AVAILABLE = False
    _WHISPER_CHECKED = True
    return _WHISPER_AVAILABLE


def whisper_available() -> bool:
    """Kiểm tra ``faster-whisper`` đã cài đặt và có sẵn model cục bộ hay không."""
    if _WHISPER_CHECKED:
        return _WHISPER_AVAILABLE
    with _WHISPER_LOCK:
        return _whisper_available_locked()


def use_whisper_for_stt() -> bool:
    """Xác định có dùng ``faster-whisper`` cho STT câu nói hay không (không chạy song song 2 model)."""
    engine = str(getattr(config, "STT_ENGINE", "auto")).strip().lower()
    if engine == "vosk":
        return False
    if engine == "faster-whisper":
        return whisper_available()
    return whisper_available()


def vosk_available() -> bool:
    """Kiểm tra có đủ thư viện và model Vosk cục bộ hay không."""
    if not model_present():
        return False
    ensure_vendor_path()
    try:
        import vosk  # noqa: F401
    except Exception:
        log.debug("Vosk không khả dụng (thiếu gói hoặc model cục bộ)", exc_info=True)
        return False
    return True


def is_available() -> bool:
    """Có thể dùng nhận dạng offline hay không (faster-whisper cục bộ hoặc Vosk)."""
    return use_whisper_for_stt() or vosk_available()


def active_stt_engine() -> str:
    """Tên engine STT offline đang hoạt động để hiển thị minh bạch cho người dùng."""
    if use_whisper_for_stt():
        model_name = getattr(config, "STT_WHISPER_MODEL", "base")
        return f"faster-whisper ({model_name}, int8, vi, offline)"
    if vosk_available():
        return "vosk (vosk-model-small-vn-0.4, offline)"
    return "unavailable"


def _cancel_whisper_unload_timer_locked() -> None:
    global _WHISPER_UNLOAD_TIMER
    timer = _WHISPER_UNLOAD_TIMER
    _WHISPER_UNLOAD_TIMER = None
    if timer is not None:
        timer.cancel()


def _schedule_whisper_unload_locked() -> None:
    global _WHISPER_UNLOAD_TIMER
    _cancel_whisper_unload_timer_locked()
    timeout = float(getattr(config, "STT_IDLE_UNLOAD_SECONDS", 600.0))
    if timeout <= 0.0 or _WHISPER_MODEL is None or _WHISPER_IN_USE > 0:
        return
    timer = threading.Timer(timeout, _on_whisper_idle_timeout)
    timer.daemon = True
    timer.name = "berry-whisper-unload"
    _WHISPER_UNLOAD_TIMER = timer
    timer.start()


def _on_whisper_idle_timeout() -> None:
    unload_whisper_model(force=False)


def cancel_idle_unload() -> None:
    """Hủy timer tự giải phóng Faster-Whisper (gọi khi đóng ứng dụng)."""
    with _WHISPER_LOCK:
        _cancel_whisper_unload_timer_locked()


def is_whisper_loaded() -> bool:
    with _WHISPER_LOCK:
        return _WHISPER_MODEL is not None


def unload_whisper_model(*, force: bool = False) -> bool:
    """Giải phóng Faster-Whisper khi nhàn rỗi lâu; không bao giờ unload khi STT đang xử lý."""
    global _WHISPER_MODEL
    with _WHISPER_LOCK:
        if _WHISPER_MODEL is None:
            _cancel_whisper_unload_timer_locked()
            return False
        if _WHISPER_IN_USE > 0:
            return False
        timeout = float(getattr(config, "STT_IDLE_UNLOAD_SECONDS", 600.0))
        if not force and timeout > 0.0:
            elapsed = time.monotonic() - _WHISPER_LAST_USED
            if elapsed < timeout - 0.5:
                _schedule_whisper_unload_locked()
                return False
        _cancel_whisper_unload_timer_locked()
        _WHISPER_MODEL = None
    gc.collect()
    log.info("Đã giải phóng model Faster-Whisper STT sau thời gian nhàn rỗi.")
    return True


def get_whisper_model():
    """Nạp và cache mô hình ``faster-whisper`` cục bộ (CPU int8, local_files_only=True)."""
    global _WHISPER_MODEL, _WHISPER_LAST_USED
    with _WHISPER_LOCK:
        _cancel_whisper_unload_timer_locked()
        if _WHISPER_MODEL is None:
            if not _whisper_available_locked():
                raise RuntimeError("Chưa có mô hình faster-whisper cục bộ (offline)")
            from faster_whisper import WhisperModel

            model_name = getattr(config, "STT_WHISPER_MODEL", "base")
            cpu_threads = max(1, min(8, int(getattr(config, "STT_WHISPER_CPU_THREADS", 2))))
            local_models_dir = config.BASE / "models" / "stt" / f"faster-whisper-{model_name}"
            target = str(local_models_dir) if (local_models_dir / "model.bin").is_file() else model_name
            _WHISPER_MODEL = WhisperModel(
                target,
                device="cpu",
                compute_type="int8",
                cpu_threads=cpu_threads,
                local_files_only=True,
            )
            log.info(
                "Đã nạp mô hình faster-whisper offline: %s (cpu/int8, cpu_threads=%d)",
                target,
                cpu_threads,
            )
        _WHISPER_LAST_USED = time.monotonic()
        if _WHISPER_IN_USE == 0:
            _schedule_whisper_unload_locked()
        return _WHISPER_MODEL


@contextlib.contextmanager
def _acquire_whisper_model():
    """Mượn model Faster-Whisper an toàn giữa các luồng: khóa chống unload khi đang phiên âm."""
    global _WHISPER_IN_USE, _WHISPER_LAST_USED
    with _WHISPER_LOCK:
        _cancel_whisper_unload_timer_locked()
        _WHISPER_IN_USE += 1
    try:
        model = get_whisper_model()
        yield model
    finally:
        with _WHISPER_LOCK:
            _WHISPER_IN_USE = max(0, _WHISPER_IN_USE - 1)
            _WHISPER_LAST_USED = time.monotonic()
            if _WHISPER_IN_USE == 0:
                _schedule_whisper_unload_locked()


def is_vosk_loaded() -> bool:
    """True nếu mô hình Vosk đang được giữ trong RAM."""
    with _MODEL_LOCK:
        return _MODEL is not None


def unload_vosk_model(*, force: bool = False) -> bool:
    """Giải phóng mô hình Vosk khỏi RAM khi không còn sử dụng (an toàn đa luồng)."""
    global _MODEL
    with _MODEL_LOCK:
        if _MODEL is None:
            return False
        if _VOSK_IN_USE > 0:
            return False
        if not force:
            timeout = float(getattr(config, "STT_IDLE_UNLOAD_SECONDS", 600.0))
            if timeout > 0.0 and (time.monotonic() - _VOSK_LAST_USED) < timeout - 0.5:
                return False
        _MODEL = None
    gc.collect()
    log.info("Đã giải phóng model Vosk STT/WakeWord khỏi RAM.")
    return True


def get_model():
    """Nạp và cache mô hình Vosk (an toàn giữa các luồng)."""
    global _MODEL, _VOSK_LAST_USED
    if _MODEL is not None:
        _VOSK_LAST_USED = time.monotonic()
        return _MODEL
    with _MODEL_LOCK:
        if _MODEL is not None:
            _VOSK_LAST_USED = time.monotonic()
            return _MODEL
        if not vosk_available():
            raise RuntimeError("Chưa có mô hình nhận dạng tiếng Việt offline (Vosk)")
        ensure_vendor_path()
        import vosk

        try:
            vosk.SetLogLevel(-1)
        except Exception:
            log.debug("Không đặt được Vosk log level", exc_info=True)
        _MODEL = vosk.Model(str(MODEL_DIR))
        _VOSK_LAST_USED = time.monotonic()
        log.info("Đã nạp mô hình Vosk: %s", MODEL_DIR)
        return _MODEL


def new_recognizer(grammar: str | None = None, sample_rate: int = SAMPLE_RATE):
    """Tạo ``KaldiRecognizer`` mới; ``grammar`` là JSON list nếu cần giới hạn."""
    ensure_vendor_path()
    import vosk

    model = get_model()
    if grammar:
        return vosk.KaldiRecognizer(model, sample_rate, grammar)
    return vosk.KaldiRecognizer(model, sample_rate)


def preprocess_pcm_for_stt(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Tiền xử lý PCM 16-bit mono -> float32 [-1, 1] tối ưu cho STT tiếng Việt.

    - Với câu dài (> 2.0s), cắt khoảng lặng dư hai đầu nhưng giữ lề rộng (~150 ms)
      để không cắt mất phụ âm đầu yếu (như âm 'B' trong 'Berry').
    - Khử DC offset và chuẩn hóa độ lớn an toàn khi micro nhỏ (không vượt 12x).
    """
    if not pcm:
        return np.zeros(0, dtype=np.float32)
    samples = np.frombuffer(pcm, dtype=np.int16)
    if samples.size == 0:
        return np.zeros(0, dtype=np.float32)

    duration = samples.size / float(max(1, sample_rate))
    frame_len = max(1, sample_rate * 30 // 1000)
    n_frames = samples.size // frame_len
    if duration > 2.0 and n_frames >= 12:
        frames = samples[: n_frames * frame_len].reshape(n_frames, frame_len).astype(np.float32) / 32768.0
        rms_per_frame = np.sqrt(np.mean(frames * frames, axis=1))
        peak_rms = float(np.max(rms_per_frame))
        if peak_rms > 1e-4:
            active = np.where(rms_per_frame >= peak_rms * 0.05)[0]
            if active.size > 0:
                start = max(0, (int(active[0]) - 5) * frame_len)
                end = min(samples.size, (int(active[-1]) + 6) * frame_len)
                samples = samples[start:end]

    audio = samples.astype(np.float32)
    audio *= 1.0 / 32768.0
    audio -= float(np.mean(audio))

    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if 1e-3 < peak < 0.70:
        gain = min(0.85 / peak, 12.0)
        audio *= gain
        np.clip(audio, -1.0, 1.0, out=audio)

    return audio


_KNOWN_SILENCE_HALLUCINATIONS: tuple[str, ...] = (
    "cam on cac ban da xem",
    "hay dang ky kenh",
    "subtitles by",
    "amara.org",
    "thanks for watching",
    "thank you for watching",
)
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _has_human_speech_pcm(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> bool:
    """Cổng kiểm tra nhanh giọng nói người (RMS + VAD phổ/ZCR) trước khi gọi Whisper."""
    if not pcm or sample_rate <= 0:
        return False
    samples = np.frombuffer(pcm, dtype=np.int16)
    if samples.size < int(0.2 * sample_rate):
        return False
    max_abs = int(np.max(np.abs(samples.astype(np.int32))))
    if max_abs < 80:
        return False

    from . import vad

    if sample_rate != SAMPLE_RATE:
        pcm = vad.resample_pcm_16k(pcm, sample_rate)
        samples = np.frombuffer(pcm, dtype=np.int16)

    frame_len = vad.FRAME_SAMPLES
    n_frames = samples.size // frame_len
    if n_frames < 4:
        return False

    frames = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
    levels = [vad.dbfs(fr) for fr in frames]
    raw_floor = float(np.percentile(levels, 25))
    noise_floor = min(raw_floor, -44.0)
    threshold = max(noise_floor + 6.0, -46.0)

    voiced_total = 0
    consec = 0
    max_consec = 0
    for fr in frames:
        hit, _ = vad.is_human_voice_frame(fr, threshold, strict=False)
        if hit:
            voiced_total += 1
            consec += 1
            if consec > max_consec:
                max_consec = consec
        else:
            consec = 0

    return voiced_total >= 4 and max_consec >= 3


def _is_prompt_echo(seg_text: str, initial_prompt: str | None) -> bool:
    """Phát hiện segment lặp nguyên văn hoặc ghép lại từ các cụm/từ trong initial_prompt."""
    if not seg_text or not initial_prompt:
        return False
    seg_words = _WORD_RE.findall(_fold_text(seg_text))
    if not seg_words:
        return False
    prompt_words = _WORD_RE.findall(_fold_text(initial_prompt))
    if not prompt_words:
        return False
    prompt_vocab = set(prompt_words)
    return "berry" in seg_words and set(seg_words) <= prompt_vocab


def _is_hallucinated_text(text: str) -> bool:
    """Phát hiện vòng lặp từ/cụm từ hoặc mẫu hallucination im lặng quen thuộc của Whisper."""
    norm = _fold_text(text)
    if not norm:
        return True
    if any(phrase in norm for phrase in _KNOWN_SILENCE_HALLUCINATIONS):
        return True
    words = _WORD_RE.findall(norm)
    if not words:
        return True
    run = 1
    for idx in range(1, len(words)):
        if words[idx] == words[idx - 1]:
            run += 1
            if run >= 4:
                return True
        else:
            run = 1
    for n in (2, 3):
        if len(words) < n * 3:
            continue
        i = 0
        while i <= len(words) - n * 3:
            gram = words[i : i + n]
            repeats = 1
            j = i + n
            while j + n <= len(words) and words[j : j + n] == gram:
                repeats += 1
                j += n
            if repeats >= 3:
                return True
            i += 1
    return False


def _filter_whisper_segments(segments, initial_prompt: str | None) -> str:
    """Lọc segment Faster-Whisper bằng nhiều tín hiệu kết hợp (metadata + prompt-echo + repetition)."""
    kept: list[str] = []
    for seg in segments:
        seg_text = (getattr(seg, "text", "") or "").strip()
        if not seg_text:
            continue
        nsp = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
        alp = float(getattr(seg, "avg_logprob", 0.0) or 0.0)
        cr = float(getattr(seg, "compression_ratio", 0.0) or 0.0)

        if cr >= 2.2:
            log.debug("Bỏ segment Whisper do compression_ratio=%.2f", cr)
            continue
        if nsp >= 0.78:
            log.debug("Bỏ segment Whisper do no_speech_prob=%.3f", nsp)
            continue
        if nsp >= 0.65 and alp < -0.75:
            log.debug("Bỏ segment Whisper do nsp=%.3f + alp=%.3f", nsp, alp)
            continue
        if alp < -1.45 and nsp >= 0.45:
            log.debug("Bỏ segment Whisper do alp=%.3f + nsp=%.3f", alp, nsp)
            continue
        if _is_prompt_echo(seg_text, initial_prompt):
            seg_word_count = len(_WORD_RE.findall(_fold_text(seg_text)))
            if nsp >= 0.20 or alp < -0.68 or seg_word_count >= 5:
                log.debug(
                    "Bỏ segment Whisper lặp initial_prompt (nsp=%.3f, alp=%.3f, words=%d)",
                    nsp,
                    alp,
                    seg_word_count,
                )
                continue
        if _is_hallucinated_text(seg_text):
            log.debug("Bỏ segment Whisper do mẫu lặp/hallucination")
            continue
        kept.append(seg_text)

    joined = " ".join(kept).strip()
    if not joined or _is_hallucinated_text(joined):
        return ""
    return joined


def transcribe_pcm_whisper(
    pcm: bytes,
    sample_rate: int = SAMPLE_RATE,
    *,
    language: str = "vi",
    initial_prompt: str | None = None,
) -> str:
    """Chuyển PCM 16-bit mono thành văn bản tiếng Việt bằng ``faster-whisper`` cục bộ.

    Trả về đúng transcript thực tế của engine, không tự sửa/giả lập văn bản.
    """
    if not pcm:
        return ""
    try:
        if not _has_human_speech_pcm(pcm, sample_rate=sample_rate):
            return ""
        audio = preprocess_pcm_for_stt(pcm, sample_rate=sample_rate)
        if audio.size < int(0.2 * sample_rate):
            return ""
        lang = (language or "vi").split("-")[0].strip().lower() or "vi"
        prompt = (
            getattr(config, "STT_WHISPER_INITIAL_PROMPT", "Chào Berry. Xin chào Berry. Berry ơi.")
            if initial_prompt is None
            else initial_prompt
        )
        beam_size = int(getattr(config, "STT_WHISPER_BEAM_SIZE", 5))
        audio_sec = audio.size / float(max(1, sample_rate))
        max_new_tokens = max(32, min(224, int(audio_sec * 18)))
        with _acquire_whisper_model() as model:
            segments, _info = model.transcribe(
                audio,
                language=lang,
                beam_size=beam_size,
                temperature=0.0,
                max_new_tokens=max_new_tokens,
                vad_filter=False,
                condition_on_previous_text=False,
                initial_prompt=prompt or None,
            )
            text = _filter_whisper_segments(segments, prompt or None)
        return text
    except Exception as exc:
        log.warning("faster-whisper transcribe lỗi: %s", exc)
        return ""


def transcribe_pcm(
    pcm: bytes,
    sample_rate: int = SAMPLE_RATE,
    grammar: str | None = None,
) -> str:
    """Chuyển PCM 16-bit mono thành văn bản (100% offline)."""
    if not pcm:
        return ""
    if grammar is None and use_whisper_for_stt():
        return transcribe_pcm_whisper(pcm, sample_rate=sample_rate)
    try:
        recognizer = new_recognizer(grammar=grammar, sample_rate=sample_rate)
        parts: list[str] = []
        step = 4000
        for start in range(0, len(pcm), step):
            chunk = pcm[start : start + step]
            if recognizer.AcceptWaveform(chunk):
                text = json.loads(recognizer.Result()).get("text", "")
                if text:
                    parts.append(text)
        tail = json.loads(recognizer.FinalResult()).get("text", "")
        if tail:
            parts.append(tail)
        return " ".join(parts).strip()
    except Exception as exc:
        log.warning("Vosk transcribe lỗi: %s", exc)
        return ""
