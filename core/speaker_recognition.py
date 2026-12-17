"""Nhận diện / Xác minh giọng nói chủ nhân cục bộ (CPU-only, không gửi ra ngoài).

Tách biệt hoàn toàn với Speech Recognition (STT):
- Trích xuất đặc trưng âm học giọng nói (MFCC 13 bậc + delta + phân bố cao độ F0
  + trọng tâm phổ) chỉ trên các khung có giọng người (lọc qua ``core.vad``).
- Phân loại người nói thành ``OWNER`` / ``OTHER`` / ``UNKNOWN`` theo ngưỡng tin cậy.
- Lưu hồ sơ giọng nói chủ nhân dưới dạng nhị phân mã hóa cục bộ (KHÔNG lưu văn bản
  thuần, KHÔNG lưu âm thanh thô lâu dài).
- Hỗ trợ đăng ký lần đầu (nhiều mẫu), cập nhật lại và xóa hồ sơ bất kỳ lúc nào.
"""

from __future__ import annotations

import base64
import ctypes
import ctypes.wintypes
import hashlib
import io
import logging
import os
import platform
import shutil
import stat
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from PySide6.QtCore import QThread, Signal

from . import config, speaker_ubm, vad
from .speech_model import SAMPLE_RATE

log = logging.getLogger(__name__)

SPEAKER_OWNER = "OWNER"
SPEAKER_OTHER = "OTHER"
SPEAKER_UNKNOWN = "UNKNOWN"

_N_FFT = 512
_N_MELS = 26
_N_MFCC = 19
_MIN_VOICED_FRAMES = 14


def _mel_filterbank(sample_rate: int = SAMPLE_RATE, n_fft: int = _N_FFT, n_mels: int = _N_MELS) -> np.ndarray:
    low_mel = 2595.0 * np.log10(1.0 + 80.0 / 700.0)
    high_mel = 2595.0 * np.log10(1.0 + (sample_rate / 2.0) / 700.0)
    mel_pts = np.linspace(low_mel, high_mel, n_mels + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    bins = np.floor((n_fft + 1) * hz_pts / sample_rate).astype(int)
    fbank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fbank[m - 1, left:center] = (np.arange(left, center) - left) / float(center - left)
        if right > center:
            fbank[m - 1, center:right] = (right - np.arange(center, right)) / float(right - center)
    return fbank


def _dct_ortho_matrix(n_mels: int = _N_MELS, n_mfcc: int = _N_MFCC + 1) -> np.ndarray:
    """Ma trận DCT-II trực chuẩn (tương đương scipy.fftpack.dct(..., type=2, norm='ortho')[:n_mfcc]).

    Tính từ c0..c19 rồi bỏ c0 ở bước trích xuất đặc trưng để loại bỏ độ nhạy âm lượng.
    Loại bỏ phụ thuộc nạp scipy.fftpack (~1.07s và ~35 MB RAM lúc khởi động)
    trong khi cho kết quả toán học khớp hoàn toàn (< 1e-6) và chạy nhanh hơn.
    """
    n = np.arange(n_mels, dtype=np.float64)
    k = np.arange(n_mfcc, dtype=np.float64)[:, None]
    mat = np.cos(np.pi / n_mels * (n[None, :] + 0.5) * k)
    mat[0, :] *= np.sqrt(1.0 / n_mels)
    mat[1:, :] *= np.sqrt(2.0 / n_mels)
    return mat.astype(np.float32)


_FBANK: np.ndarray | None = None
_WINDOW: np.ndarray | None = None
_DCT_MAT: np.ndarray | None = None
_DSP_LOCK = threading.Lock()


def _ensure_dsp_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    global _FBANK, _WINDOW, _DCT_MAT
    if _FBANK is not None and _WINDOW is not None and _DCT_MAT is not None:
        return _FBANK, _WINDOW, _DCT_MAT
    with _DSP_LOCK:
        if _FBANK is None:
            _FBANK = _mel_filterbank()
        if _WINDOW is None:
            _WINDOW = np.hamming(vad.FRAME_SAMPLES).astype(np.float32)
        if _DCT_MAT is None:
            _DCT_MAT = _dct_ortho_matrix()
        return _FBANK, _WINDOW, _DCT_MAT


def _estimate_f0(frame: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
    """Ước lượng tần số cơ bản F0 (Hz) bằng tự tương quan trong dải 75..420 Hz."""
    f = frame.astype(np.float32)
    f = f - np.mean(f)
    energy = float(np.dot(f, f))
    if energy < 1e-6:
        return 0.0
    corr = np.correlate(f, f, mode="full")[len(f) - 1 :]
    min_lag = max(1, int(sample_rate / 420.0))
    max_lag = min(len(corr) - 1, int(sample_rate / 75.0))
    if max_lag <= min_lag:
        return 0.0
    seg = corr[min_lag:max_lag]
    peak_idx = int(np.argmax(seg))
    if seg[peak_idx] < 0.25 * energy:
        return 0.0
    return float(sample_rate) / float(min_lag + peak_idx)


def _select_voiced_frames(
    frames: np.ndarray,
    levels: list[float],
    thresh: float,
    min_band: float,
    max_zcr: float,
) -> list[np.ndarray]:
    """Chọn các khung vượt ngưỡng năng lượng + lọc nhiễu quạt/phím."""
    selected: list[np.ndarray] = []
    for fr, level in zip(frames, levels):
        if level < thresh:
            continue
        if not (0.008 <= vad.zero_crossing_rate(fr) <= max_zcr):
            continue
        if vad.voice_band_ratio(fr) < min_band:
            continue
        selected.append(fr)
    return selected


def _collect_voice_features(
    voiced_frames: list[np.ndarray],
) -> tuple[list[np.ndarray], list[float], list[float]]:
    """Thu MFCC (c1..c19, bỏ c0) / F0 / trọng tâm phổ sau khi chuẩn hóa RMS câu."""
    if not voiced_frames:
        return [], [], []
    voiced_arr = np.vstack(voiced_frames).astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(voiced_arr * voiced_arr)))
    if not np.isfinite(rms) or rms < 1e-6:
        return [], [], []
    voiced_arr = voiced_arr * (0.1 / rms)

    mfcc_list: list[np.ndarray] = []
    f0_list: list[float] = []
    centroid_list: list[float] = []
    freqs = np.fft.rfftfreq(_N_FFT, d=1.0 / SAMPLE_RATE)
    fbank, window, dct_mat = _ensure_dsp_tables()
    for fr_f in voiced_arr:
        norm = fr_f * window
        pre = np.append(norm[0], norm[1:] - 0.97 * norm[:-1])
        spec = np.abs(np.fft.rfft(pre, n=_N_FFT)) ** 2
        mel_e = np.dot(fbank, spec) + 1e-9
        log_mel = np.log(mel_e).astype(np.float32)
        mfcc = (dct_mat @ log_mel)[1 : _N_MFCC + 1]
        mfcc_list.append(mfcc.astype(np.float32))

        f0 = _estimate_f0(norm)
        if f0 > 0.0:
            f0_list.append(f0)
        mag = np.sqrt(spec)
        centroid_list.append(float(np.sum(freqs * mag) / (np.sum(mag) + 1e-9)))
    return mfcc_list, f0_list, centroid_list


def extract_voiceprint(pcm: bytes) -> tuple[np.ndarray | None, int]:
    """Trích xuất vector đặc trưng giọng nói từ PCM 16-bit mono 16 kHz.

    Trả về ``(embedding_vector_or_None, voiced_frame_count)``.

    Chọn khung theo 2 lượt: lượt chuẩn giống VAD; nếu không đủ khung (micro nhỏ,
    giọng trầm, thiết bị cân bằng tần số khác), lượt dự phòng nới ngưỡng năng
    lượng/dải tần nhưng vẫn loại tiếng quạt và tiếng gõ phím.
    """
    if not pcm or len(pcm) < vad.FRAME_BYTES * 6:
        return None, 0
    samples = np.frombuffer(pcm, dtype=np.int16)
    n_frames = len(samples) // vad.FRAME_SAMPLES
    if n_frames < 6:
        return None, 0

    frames = samples[: n_frames * vad.FRAME_SAMPLES].reshape(n_frames, vad.FRAME_SAMPLES)
    levels = [vad.dbfs(fr) for fr in frames]
    peak_db = max(levels) if levels else -80.0
    if peak_db <= -85.0:
        return None, 0

    thresh = max(peak_db - 24.0, config.VAD_MIN_THRESHOLD_DB)
    voiced_frames = _select_voiced_frames(frames, levels, thresh, 0.28, 0.40)
    if len(voiced_frames) < _MIN_VOICED_FRAMES:
        relaxed = max(peak_db - 28.0, min(config.VAD_MIN_THRESHOLD_DB - 4.0, -52.0))
        voiced_frames = _select_voiced_frames(frames, levels, relaxed, 0.22, 0.42)

    voiced_count = len(voiced_frames)
    if voiced_count < _MIN_VOICED_FRAMES:
        return None, voiced_count

    mfcc_list, f0_list, centroid_list = _collect_voice_features(voiced_frames)
    if len(mfcc_list) < _MIN_VOICED_FRAMES:
        return None, len(mfcc_list)

    mat = np.vstack(mfcc_list)
    mean_mfcc = np.mean(mat, axis=0)
    std_mfcc = np.std(mat, axis=0)
    deltas = np.diff(mat, axis=0)
    std_delta = np.std(deltas, axis=0) if len(deltas) else np.zeros(_N_MFCC, dtype=np.float32)

    f0_med = (float(np.median(f0_list)) - 180.0) / 100.0 if f0_list else 0.0
    f0_iqr = (
        float(np.percentile(f0_list, 75) - np.percentile(f0_list, 25)) / 80.0
        if len(f0_list) >= 4
        else 0.2
    )
    cent_mean = (float(np.mean(centroid_list)) - 1500.0) / 1000.0 if centroid_list else 0.0

    vec = np.concatenate(
        [
            mean_mfcc,
            std_mfcc * 0.5,
            std_delta * 0.5,
            np.array([f0_med * 3.0, f0_iqr * 1.5, cent_mean * 2.0], dtype=np.float32),
        ]
    ).astype(np.float32)
    if not np.all(np.isfinite(vec)):
        return None, voiced_count
    norm_val = float(np.linalg.norm(vec))
    if norm_val < 1e-8 or not np.isfinite(norm_val):
        return None, voiced_count
    return vec / norm_val, voiced_count


@dataclass
class VoiceSampleQuality:
    """Đánh giá một mẫu thu trước khi đưa vào hồ sơ giọng nói."""

    ok: bool
    reason: str
    message: str
    duration: float = 0.0
    rms_db: float = -120.0
    peak_db: float = -120.0
    voiced_frames: int = 0
    embedding: np.ndarray | None = None


def analyze_sample(pcm: bytes) -> VoiceSampleQuality:
    """Kiểm tra chất lượng mẫu giọng: có tín hiệu, đủ dài, đủ to, đủ khung hữu thanh."""
    if not pcm:
        return VoiceSampleQuality(False, "too_short", "Không thu được âm thanh nào.")
    samples = np.frombuffer(pcm, dtype=np.int16)
    duration = len(samples) / float(SAMPLE_RATE)
    rms_db = vad.dbfs(samples) if samples.size else -120.0
    max_abs = int(np.max(np.abs(samples.astype(np.int32)))) if samples.size else 0
    if max_abs == 0:
        return VoiceSampleQuality(
            False,
            "silent_input",
            "Dữ liệu âm thanh toàn số 0 (micro bị mute hoặc không có tín hiệu).",
            duration=duration,
            rms_db=rms_db,
            peak_db=-120.0,
        )
    if duration < max(0.3, config.VAD_MIN_SPEECH_SECONDS):
        return VoiceSampleQuality(
            False,
            "too_short",
            f"Mẫu quá ngắn ({duration:.1f}s). Hãy nói một câu đầy đủ hơn.",
            duration=duration,
            rms_db=rms_db,
        )
    n_frames = len(samples) // vad.FRAME_SAMPLES
    levels = [
        vad.dbfs(samples[i * vad.FRAME_SAMPLES : (i + 1) * vad.FRAME_SAMPLES])
        for i in range(n_frames)
    ]
    peak_db = max(levels) if levels else -120.0
    if peak_db < -55.0:
        return VoiceSampleQuality(
            False,
            "too_quiet",
            f"Âm thanh quá nhỏ (đỉnh {peak_db:.0f} dBFS, RMS {rms_db:.0f} dBFS). Hãy nói to hơn hoặc đưa micro gần hơn.",
            duration=duration,
            rms_db=rms_db,
            peak_db=peak_db,
        )
    embedding, voiced = extract_voiceprint(pcm)
    if embedding is None or not np.all(np.isfinite(embedding)) or float(np.linalg.norm(embedding)) < 1e-8:
        if voiced < _MIN_VOICED_FRAMES:
            return VoiceSampleQuality(
                False,
                "not_enough_voice",
                (
                    f"Chỉ nhận được {voiced} khung giọng nói (cần tối thiểu "
                    f"{_MIN_VOICED_FRAMES}). Hãy nói rõ và liền mạch hơn."
                ),
                duration=duration,
                rms_db=rms_db,
                peak_db=peak_db,
                voiced_frames=voiced,
            )
        return VoiceSampleQuality(
            False,
            "low_quality",
            "Không tạo được vector giọng nói hợp lệ. Hãy thử lại ở nơi ít tiếng ồn.",
            duration=duration,
            rms_db=rms_db,
            peak_db=peak_db,
            voiced_frames=voiced,
        )
    return VoiceSampleQuality(
        True,
        "ok",
        "Đã thu nhận mẫu giọng nói.",
        duration=duration,
        rms_db=rms_db,
        peak_db=peak_db,
        voiced_frames=voiced,
        embedding=embedding,
    )


_HDR_AESGCM_V2 = b"BVP2"
_HDR_DPAPI_V2 = b"BDP2"
_HDR_KEY_DPAPI = b"BKDP"
_HDR_LEGACY_FERNET = b"BFN1"
_HDR_LEGACY_XOR = b"BXR1"
_HDR_LEGACY_NPZ = b"PK\x03\x04"

_AESGCM_NONCE_LEN = 12
_DEK_LEN = 32
_AESGCM_AAD = b"BVP2|berry_owner_voiceprint"
_DPAPI_ENTROPY = b"berry-ai-voiceprint-dpapi-v2"
_CRYPTPROTECT_UI_FORBIDDEN = 0x01


class VoiceprintCryptoError(Exception):
    """Lỗi mã hóa/giải mã hoặc thiếu khóa hồ sơ giọng nói."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", ctypes.wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def _dpapi_protect(data: bytes, entropy: bytes = _DPAPI_ENTROPY) -> bytes:
    """Bảo vệ dữ liệu gắn với tài khoản Windows hiện tại qua Windows DPAPI."""
    if os.name != "nt":
        raise VoiceprintCryptoError(
            "crypto_unavailable",
            "Windows DPAPI chỉ khả dụng trên hệ điều hành Windows.",
        )
    try:
        import win32crypt  # type: ignore[import-not-found]

        return bytes(
            win32crypt.CryptProtectData(
                data,
                "BerryAI Voiceprint Key",
                entropy,
                None,
                None,
                _CRYPTPROTECT_UI_FORBIDDEN,
            )
        )
    except ImportError:
        pass
    except Exception as exc:
        raise VoiceprintCryptoError("dpapi_protect_failed", f"DPAPI protect lỗi: {exc}") from exc

    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    in_buf = ctypes.create_string_buffer(data, len(data))
    ent_buf = ctypes.create_string_buffer(entropy, len(entropy))
    in_blob = _DATA_BLOB(len(data), in_buf)
    ent_blob = _DATA_BLOB(len(entropy), ent_buf)
    out_blob = _DATA_BLOB()
    ok = crypt32.CryptProtectData(
        ctypes.byref(in_blob),
        "BerryAI Voiceprint Key",
        ctypes.byref(ent_blob),
        None,
        None,
        _CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise VoiceprintCryptoError(
            "dpapi_protect_failed",
            f"CryptProtectData thất bại (err={ctypes.GetLastError()})",
        )
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def _dpapi_unprotect(blob: bytes, entropy: bytes = _DPAPI_ENTROPY) -> bytes:
    """Giải mã dữ liệu đã bảo vệ bởi Windows DPAPI của tài khoản hiện tại."""
    if os.name != "nt":
        raise VoiceprintCryptoError(
            "crypto_unavailable",
            "Windows DPAPI chỉ khả dụng trên hệ điều hành Windows.",
        )
    try:
        import win32crypt  # type: ignore[import-not-found]

        _, plaintext = win32crypt.CryptUnprotectData(
            blob,
            entropy,
            None,
            None,
            _CRYPTPROTECT_UI_FORBIDDEN,
        )
        return bytes(plaintext)
    except ImportError:
        pass
    except Exception as exc:
        raise VoiceprintCryptoError("key_decrypt_failed", f"DPAPI unprotect lỗi: {exc}") from exc

    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    in_buf = ctypes.create_string_buffer(blob, len(blob))
    ent_buf = ctypes.create_string_buffer(entropy, len(entropy))
    in_blob = _DATA_BLOB(len(blob), in_buf)
    ent_blob = _DATA_BLOB(len(entropy), ent_buf)
    out_blob = _DATA_BLOB()
    ok = crypt32.CryptUnprotectData(
        ctypes.byref(in_blob),
        None,
        ctypes.byref(ent_blob),
        None,
        None,
        _CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise VoiceprintCryptoError(
            "key_decrypt_failed",
            f"CryptUnprotectData thất bại (err={ctypes.GetLastError()})",
        )
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_bytes(data)
        try:
            os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)
        except OSError:
            pass
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _key_path_for(voiceprint_path: Path) -> Path:
    return voiceprint_path.with_suffix(".key")


def _load_or_create_dek(key_path: Path, *, create: bool) -> bytes:
    """Nạp DEK 32-byte từ file khóa bọc DPAPI, hoặc tạo mới ngẫu nhiên khi lưu."""
    if key_path.is_file():
        blob = key_path.read_bytes()
        if len(blob) <= len(_HDR_KEY_DPAPI) or not blob.startswith(_HDR_KEY_DPAPI):
            raise VoiceprintCryptoError("key_decrypt_failed", "Định dạng file khóa không hợp lệ.")
        dek = _dpapi_unprotect(blob[len(_HDR_KEY_DPAPI) :])
        if len(dek) != _DEK_LEN:
            raise VoiceprintCryptoError("key_decrypt_failed", "Độ dài khóa giải mã không hợp lệ.")
        return dek

    if not create:
        raise VoiceprintCryptoError("missing_key", "Không tìm thấy file khóa bảo vệ voiceprint.")

    dek = os.urandom(_DEK_LEN)
    protected = _dpapi_protect(dek)
    _atomic_write_bytes(key_path, _HDR_KEY_DPAPI + protected)
    return dek


def _legacy_machine_fernet_key() -> bytes:
    """Chỉ dùng để ĐỌC/CHUYỂN ĐỔI dữ liệu cũ (BFN1/BXR1). Không dùng để mã hóa mới."""
    try:
        user = os.getlogin() if hasattr(os, "getlogin") else "user"
    except OSError:
        user = os.environ.get("USERNAME", "user")
    seed = f"berry-owner-vp|{platform.node()}|{user}|{config.BASE}"
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    return base64.urlsafe_b64encode(digest)


def _encrypt_bytes(raw: bytes, *, key_path: Path | None = None) -> bytes:
    """Mã hóa voiceprint bằng AES-256-GCM với DEK ngẫu nhiên được bọc bởi Windows DPAPI.

    Tuyệt đối không dùng XOR hay khóa cố định.
    """
    kp = key_path or _key_path_for(Path(config.OWNER_VOICEPRINT_PATH))
    dek = _load_or_create_dek(kp, create=True)
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        nonce = os.urandom(_AESGCM_NONCE_LEN)
        ct = AESGCM(dek).encrypt(nonce, raw, _AESGCM_AAD)
        return _HDR_AESGCM_V2 + nonce + ct
    except ImportError:
        protected = _dpapi_protect(raw, entropy=dek)
        return _HDR_DPAPI_V2 + protected


def _decrypt_bytes_with_format(
    blob: bytes,
    *,
    key_path: Path | None = None,
) -> tuple[bytes, str]:
    """Giải mã voiceprint và trả về ``(raw_npz_bytes, format_tag)``.

    Ném ``VoiceprintCryptoError`` với mã lỗi rõ ràng khi thiếu khóa hoặc dữ liệu hỏng.
    """
    if not blob or len(blob) < 4:
        raise VoiceprintCryptoError("corrupted_data", "Dữ liệu voiceprint quá ngắn hoặc rỗng.")

    header = blob[:4]
    payload = blob[4:]
    kp = key_path or _key_path_for(Path(config.OWNER_VOICEPRINT_PATH))

    if header == _HDR_AESGCM_V2:
        if len(payload) <= _AESGCM_NONCE_LEN + 16:
            raise VoiceprintCryptoError("corrupted_data", "Dữ liệu mã hóa BVP2 bị cắt cụt.")
        dek = _load_or_create_dek(kp, create=False)
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM

            nonce = payload[:_AESGCM_NONCE_LEN]
            ct = payload[_AESGCM_NONCE_LEN:]
            raw = AESGCM(dek).decrypt(nonce, ct, _AESGCM_AAD)
            return raw, "BVP2"
        except ImportError as exc:
            raise VoiceprintCryptoError(
                "crypto_unavailable",
                "Thiếu thư viện cryptography để giải mã BVP2.",
            ) from exc
        except Exception as exc:
            raise VoiceprintCryptoError(
                "corrupted_data",
                "Xác thực hoặc giải mã AES-GCM thất bại (dữ liệu bị hỏng hoặc sai khóa).",
            ) from exc

    if header == _HDR_DPAPI_V2:
        if not payload:
            raise VoiceprintCryptoError("corrupted_data", "Dữ liệu mã hóa BDP2 rỗng.")
        dek = _load_or_create_dek(kp, create=False)
        try:
            raw = _dpapi_unprotect(payload, entropy=dek)
            return raw, "BDP2"
        except VoiceprintCryptoError:
            raise VoiceprintCryptoError(
                "corrupted_data",
                "Giải mã DPAPI thất bại (dữ liệu bị hỏng hoặc khác tài khoản Windows).",
            )

    if header == _HDR_LEGACY_FERNET:
        try:
            from cryptography.fernet import Fernet

            raw = Fernet(_legacy_machine_fernet_key()).decrypt(payload)
            return raw, "BFN1"
        except Exception as exc:
            raise VoiceprintCryptoError(
                "corrupted_data",
                "Không giải mã được hồ sơ giọng nói định dạng cũ BFN1.",
            ) from exc

    if header == _HDR_LEGACY_XOR:
        key = hashlib.sha256(_legacy_machine_fernet_key()).digest()
        raw = bytes(b ^ key[i % len(key)] for i, b in enumerate(payload))
        return raw, "BXR1"

    if header == _HDR_LEGACY_NPZ:
        return blob, "RAW_NPZ"

    raise VoiceprintCryptoError("invalid_format", "Định dạng file hồ sơ giọng nói không hợp lệ.")


def _decrypt_bytes(blob: bytes, *, key_path: Path | None = None) -> bytes | None:
    try:
        raw, _ = _decrypt_bytes_with_format(blob, key_path=key_path)
        return raw
    except VoiceprintCryptoError as exc:
        log.warning("Không giải mã được hồ sơ giọng nói chủ nhân (%s)", exc.code)
        return None


@dataclass
class _ProfileData:
    """Dữ liệu hồ sơ giọng đọc từ file: hỗ trợ cả cosine cũ lẫn GMM-UBM mới."""

    centroid: np.ndarray | None
    samples: list[np.ndarray]
    ubm_means: np.ndarray | None = None
    ubm_weights: np.ndarray | None = None
    ubm_version: int = 0
    feature_version: int = 0
    enroll_count: int = 0

    @property
    def has_ubm(self) -> bool:
        return self.ubm_means is not None and self.ubm_weights is not None

    def to_model(self) -> "speaker_ubm.AdaptedSpeakerModel | None":
        if not self.has_ubm:
            return None
        assert self.ubm_means is not None and self.ubm_weights is not None
        return speaker_ubm.AdaptedSpeakerModel(
            means=self.ubm_means,
            weights=self.ubm_weights,
            ubm_version=int(self.ubm_version),
            feature_version=int(self.feature_version),
            enroll_count=int(self.enroll_count),
        )


def _parse_profile(raw: bytes) -> _ProfileData:
    """Đọc và xác thực buffer .npz hồ sơ giọng (cosine cũ và/hoặc UBM mới)."""
    buf = io.BytesIO(raw)
    with np.load(buf, allow_pickle=False) as data:
        keys = set(data.files)
        centroid: np.ndarray | None = None
        samples: list[np.ndarray] = []
        ubm_means: np.ndarray | None = None
        ubm_weights: np.ndarray | None = None
        ubm_version = 0
        feature_version = 0
        enroll_count = 0

        if "centroid" in keys or "samples" in keys:
            if "centroid" not in keys or "samples" not in keys:
                raise VoiceprintCryptoError(
                    "corrupted_data", "Thiếu trường centroid/samples trong voiceprint."
                )
            centroid = np.asarray(data["centroid"], dtype=np.float32)
            mat = np.asarray(data["samples"], dtype=np.float32)
            if centroid.ndim != 1 or centroid.size == 0 or not np.all(np.isfinite(centroid)):
                raise VoiceprintCryptoError("corrupted_data", "Vector centroid voiceprint không hợp lệ.")
            if float(np.linalg.norm(centroid)) < 1e-8:
                raise VoiceprintCryptoError("corrupted_data", "Norm centroid voiceprint bằng 0.")
            if (
                mat.ndim != 2
                or mat.shape[0] == 0
                or mat.shape[1] != centroid.shape[0]
                or not np.all(np.isfinite(mat))
            ):
                raise VoiceprintCryptoError("corrupted_data", "Ma trận mẫu voiceprint không hợp lệ.")
            samples = [row.copy() for row in mat]

        if "ubm_means" in keys or "ubm_weights" in keys:
            if "ubm_means" not in keys or "ubm_weights" not in keys:
                raise VoiceprintCryptoError(
                    "corrupted_data", "Thiếu trường ubm_means/ubm_weights trong hồ sơ UBM."
                )
            ubm_means = np.asarray(data["ubm_means"], dtype=np.float32)
            ubm_weights = np.asarray(data["ubm_weights"], dtype=np.float32)
            dim = speaker_ubm.FEATURE_DIM
            if (
                ubm_means.ndim != 2
                or ubm_means.shape[0] == 0
                or ubm_means.shape[1] != dim
                or not np.all(np.isfinite(ubm_means))
            ):
                raise VoiceprintCryptoError("corrupted_data", "Ma trận mean UBM không hợp lệ.")
            if (
                ubm_weights.shape != (ubm_means.shape[0],)
                or not np.all(np.isfinite(ubm_weights))
                or np.any(ubm_weights < 0)
                or float(np.sum(ubm_weights)) <= 0
            ):
                raise VoiceprintCryptoError("corrupted_data", "Trọng số UBM không hợp lệ.")
            ubm_weights = (ubm_weights / float(np.sum(ubm_weights))).astype(np.float32)
            try:
                ubm_version = int(np.asarray(data["ubm_version"]).reshape(()))
                feature_version = int(np.asarray(data["feature_version"]).reshape(()))
            except (KeyError, TypeError, ValueError) as exc:
                raise VoiceprintCryptoError(
                    "corrupted_data", "Thiếu phiên bản UBM trong hồ sơ giọng."
                ) from exc
            if "enroll_count" in keys:
                try:
                    enroll_count = int(np.asarray(data["enroll_count"]).reshape(()))
                except (TypeError, ValueError):
                    enroll_count = 0

        if centroid is None and ubm_means is None:
            raise VoiceprintCryptoError(
                "corrupted_data", "Hồ sơ giọng không chứa vector cosine hay mô hình UBM."
            )
        return _ProfileData(
            centroid=centroid,
            samples=samples,
            ubm_means=ubm_means,
            ubm_weights=ubm_weights,
            ubm_version=ubm_version,
            feature_version=feature_version,
            enroll_count=max(0, enroll_count),
        )


def _serialize_profile(data: _ProfileData) -> bytes:
    """Đóng gói hồ sơ giọng thành buffer .npz (không pickle)."""
    arrays: dict[str, np.ndarray] = {}
    if data.centroid is not None and data.samples:
        arrays["centroid"] = np.asarray(data.centroid, dtype=np.float32)
        arrays["samples"] = np.vstack(data.samples).astype(np.float32)
    if data.has_ubm:
        assert data.ubm_means is not None and data.ubm_weights is not None
        arrays["ubm_means"] = np.asarray(data.ubm_means, dtype=np.float32)
        arrays["ubm_weights"] = np.asarray(data.ubm_weights, dtype=np.float32)
        arrays["ubm_version"] = np.int32(data.ubm_version)
        arrays["feature_version"] = np.int32(data.feature_version)
    arrays["enroll_count"] = np.int32(max(0, int(data.enroll_count)))
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def _parse_voiceprint_npz(raw: bytes) -> tuple[np.ndarray, list[np.ndarray]]:
    """Đọc hồ sơ cosine cũ; ném lỗi nếu hồ sơ chỉ chứa mô hình UBM."""
    data = _parse_profile(raw)
    if data.centroid is None:
        raise VoiceprintCryptoError("corrupted_data", "Hồ sơ giọng không có vector centroid.")
    return data.centroid, data.samples


def _serialize_voiceprint_npz(centroid: np.ndarray, samples: list[np.ndarray]) -> bytes:
    return _serialize_profile(_ProfileData(centroid=centroid, samples=samples))


class SpeakerProfileManager:
    """Quản lý hồ sơ giọng chủ nhân cục bộ và xác minh người nói."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = Path(path or config.OWNER_VOICEPRINT_PATH)
        self._key_path = _key_path_for(self._path)
        self._lock = threading.Lock()
        self._centroid: np.ndarray | None = None
        self._samples: list[np.ndarray] = []
        self._ubm_model: "speaker_ubm.AdaptedSpeakerModel | None" = None
        self._enroll_count = 0
        self._last_error: str | None = None
        self._last_verify_reason: str = ""
        self._format: str | None = None
        self._load()

    @property
    def is_enrolled(self) -> bool:
        with self._lock:
            return self._centroid is not None or self._ubm_model is not None

    @property
    def profile_engine(self) -> str:
        """``ubm`` nếu hồ sơ dùng mô hình GMM-UBM, ``cosine`` nếu là hồ sơ cũ."""
        with self._lock:
            return "ubm" if self._ubm_model is not None else "cosine"

    @property
    def sample_count(self) -> int:
        with self._lock:
            return len(self._samples) if self._samples else self._enroll_count

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    @property
    def last_verify_reason(self) -> str:
        """Lý do kỹ thuật của lần ``verify_pcm`` gần nhất (rỗng nếu không có)."""
        with self._lock:
            return self._last_verify_reason

    @property
    def storage_format(self) -> str | None:
        with self._lock:
            return self._format

    @property
    def key_path(self) -> Path:
        return self._key_path

    def _migrate_legacy_profile(
        self,
        centroid: np.ndarray,
        samples: list[np.ndarray],
        old_format: str,
    ) -> bool:
        """Chuyển đổi an toàn hồ sơ cũ (BFN1/BXR1/RAW_NPZ) sang chuẩn mã hóa V2.

        Quy trình:
        1. Sao lưu file cũ trước khi chạm vào dữ liệu gốc.
        2. Mã hóa bằng DEK ngẫu nhiên bọc DPAPI -> ghi file tạm.
        3. Giải mã ngược file tạm và đối chiếu vector để xác nhận hợp lệ.
        4. Chỉ ``os.replace`` khi xác nhận 100% hợp lệ.
        """
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = self._path.with_name(f"{self._path.name}.legacy.{stamp}.bak")
        tmp_path = self._path.with_suffix(self._path.suffix + ".migrate.tmp")
        try:
            shutil.copy2(self._path, backup_path)
            raw_npz = _serialize_voiceprint_npz(centroid, samples)
            encrypted = _encrypt_bytes(raw_npz, key_path=self._key_path)
            tmp_path.write_bytes(encrypted)

            verify_raw, verify_fmt = _decrypt_bytes_with_format(
                tmp_path.read_bytes(), key_path=self._key_path
            )
            v_centroid, v_samples = _parse_voiceprint_npz(verify_raw)
            if (
                verify_fmt not in ("BVP2", "BDP2")
                or len(v_samples) != len(samples)
                or not np.allclose(v_centroid, centroid, atol=1e-6)
            ):
                raise VoiceprintCryptoError(
                    "migration_verify_failed",
                    "Xác minh dữ liệu sau khi mã hóa lại không khớp.",
                )

            try:
                os.chmod(tmp_path, stat.S_IRUSR | stat.S_IWUSR)
            except OSError:
                pass
            os.replace(tmp_path, self._path)
            with self._lock:
                self._format = verify_fmt
            log.info(
                "Đã chuyển đổi hồ sơ giọng nói từ %s sang %s (đã sao lưu tại %s)",
                old_format,
                verify_fmt,
                backup_path.name,
            )
            return True
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            log.warning(
                "Không thể chuyển đổi hồ sơ giọng nói cũ (%s); giữ nguyên file gốc",
                old_format,
            )
            return False

    def _load(self) -> None:
        if not self._path.is_file():
            with self._lock:
                self._last_error = None
                self._format = None
            return
        try:
            blob = self._path.read_bytes()
            raw, fmt = _decrypt_bytes_with_format(blob, key_path=self._key_path)
            parsed = _parse_profile(raw)
            model = parsed.to_model()
            with self._lock:
                self._centroid = parsed.centroid
                self._samples = parsed.samples
                self._ubm_model = model
                self._enroll_count = int(parsed.enroll_count or len(parsed.samples))
                self._last_error = None
                self._format = fmt
            if fmt in ("BFN1", "BXR1", "RAW_NPZ") and parsed.centroid is not None:
                self._migrate_legacy_profile(parsed.centroid, parsed.samples, fmt)
        except VoiceprintCryptoError as exc:
            with self._lock:
                self._centroid = None
                self._samples.clear()
                self._ubm_model = None
                self._enroll_count = 0
                self._last_error = exc.code
                self._format = None
            log.warning(
                "Không nạp được hồ sơ giọng chủ nhân từ %s (mã lỗi: %s)",
                self._path,
                exc.code,
            )
        except Exception:
            with self._lock:
                self._centroid = None
                self._samples.clear()
                self._ubm_model = None
                self._enroll_count = 0
                self._last_error = "corrupted_data"
                self._format = None
            log.warning("Không nạp được hồ sơ giọng chủ nhân từ %s (dữ liệu hỏng)", self._path)

    def save_samples(self, embeddings: list[np.ndarray]) -> bool:
        """Lưu hồ sơ từ nhiều mẫu, xác minh giải mã lại trước khi coi là thành công."""
        if not embeddings or len(embeddings) < 3:
            with self._lock:
                self._last_error = "not_enough_samples"
            log.warning("Cần tối thiểu 3 mẫu giọng để tạo hồ sơ (nhận %d)", len(embeddings))
            return False
        try:
            mat = np.vstack(embeddings).astype(np.float32)
        except ValueError:
            with self._lock:
                self._last_error = "invalid_samples"
            return False
        if mat.ndim != 2 or not np.all(np.isfinite(mat)):
            with self._lock:
                self._last_error = "invalid_samples"
            return False
        dims = {row.size for row in mat}
        if len(dims) != 1:
            with self._lock:
                self._last_error = "invalid_samples"
            return False
        row_norms = np.linalg.norm(mat, axis=1, keepdims=True)
        if np.any(row_norms < 1e-8) or not np.all(np.isfinite(row_norms)):
            with self._lock:
                self._last_error = "invalid_samples"
            return False
        mat = (mat / row_norms).astype(np.float32)

        centroid = np.mean(mat, axis=0)
        norm = float(np.linalg.norm(centroid))
        if norm < 1e-8 or not np.isfinite(norm):
            with self._lock:
                self._last_error = "invalid_samples"
            return False
        centroid = (centroid / norm).astype(np.float32)
        samples = [row.copy() for row in mat]
        raw_npz = _serialize_profile(
            _ProfileData(
                centroid=centroid,
                samples=samples,
                enroll_count=len(samples),
            )
        )
        try:
            encrypted = _encrypt_bytes(raw_npz, key_path=self._key_path)
            _atomic_write_bytes(self._path, encrypted)
            fmt = encrypted[:4].decode("ascii", errors="ignore")
            verify_raw, verify_fmt = _decrypt_bytes_with_format(
                self._path.read_bytes(), key_path=self._key_path
            )
            v_centroid, v_samples = _parse_voiceprint_npz(verify_raw)
            if (
                verify_fmt not in ("BVP2", "BDP2")
                or len(v_samples) != len(samples)
                or v_centroid.shape != centroid.shape
                or not np.allclose(v_centroid, centroid, atol=1e-6)
            ):
                raise VoiceprintCryptoError(
                    "save_verify_failed", "Hồ sơ vừa ghi không đọc lại được chính xác."
                )
        except VoiceprintCryptoError as exc:
            with self._lock:
                self._last_error = exc.code
            log.warning("Không thể mã hóa/lưu hồ sơ giọng nói chủ nhân (mã lỗi: %s)", exc.code)
            return False
        except OSError:
            with self._lock:
                self._last_error = "io_error"
            log.warning("Không ghi được file hồ sơ giọng chủ nhân tại %s", self._path)
            return False
        with self._lock:
            self._centroid = centroid
            self._samples = samples
            self._ubm_model = None
            self._enroll_count = len(samples)
            self._last_error = None
            self._format = fmt
        return True

    def save_frames(
        self,
        utterance_frames: list[np.ndarray],
        *,
        legacy_embeddings: list[np.ndarray] | None = None,
        relevance: float = 16.0,
    ) -> bool:
        """Tạo hồ sơ GMM-UBM từ các ma trận khung MFCC của nhiều câu nói.

        Mỗi phần tử là ``(n_frames, 40)`` do ``speaker_ubm.extract_speaker_frames``
        trả về. Hồ sơ lưu mô hình đã MAP-adapt từ UBM (không lưu âm thanh thô).
        ``legacy_embeddings`` (tùy chọn) được lưu kèm để tương thích ngược với
        đường cosine khi thiếu file UBM.
        """
        if not utterance_frames or len(utterance_frames) < 3:
            with self._lock:
                self._last_error = "not_enough_samples"
            log.warning(
                "Cần tối thiểu 3 mẫu giọng để tạo hồ sơ UBM (nhận %d)",
                len(utterance_frames or []),
            )
            return False

        mats: list[np.ndarray] = []
        for mat in utterance_frames:
            arr = np.asarray(mat, dtype=np.float32)
            if (
                arr.ndim != 2
                or arr.shape[0] < speaker_ubm.MIN_VOICED_FRAMES
                or arr.shape[1] != speaker_ubm.FEATURE_DIM
                or not np.all(np.isfinite(arr))
            ):
                with self._lock:
                    self._last_error = "invalid_samples"
                return False
            mats.append(arr)

        ubm = speaker_ubm.load_ubm()
        if ubm is None:
            with self._lock:
                self._last_error = speaker_ubm.ubm_error() or "ubm_missing"
            log.warning("Không tạo được hồ sơ UBM: chưa có mô hình nền hợp lệ.")
            return False

        try:
            model = speaker_ubm.adapt_ubm(
                ubm,
                np.vstack(mats),
                relevance=relevance,
                enroll_count=len(mats),
            )
        except ValueError as exc:
            with self._lock:
                self._last_error = "invalid_samples"
            log.warning("Không thích nghi được UBM cho chủ nhân: %s", exc)
            return False

        centroid: np.ndarray | None = None
        samples: list[np.ndarray] = []
        if legacy_embeddings and len(legacy_embeddings) == len(mats):
            try:
                legacy_mat = np.vstack(
                    [np.asarray(e, dtype=np.float32) for e in legacy_embeddings]
                )
            except ValueError:
                legacy_mat = None
            if (
                legacy_mat is not None
                and legacy_mat.ndim == 2
                and np.all(np.isfinite(legacy_mat))
                and len({row.size for row in legacy_mat}) == 1
            ):
                norms = np.linalg.norm(legacy_mat, axis=1, keepdims=True)
                if np.all(norms >= 1e-8) and np.all(np.isfinite(norms)):
                    legacy_mat = (legacy_mat / norms).astype(np.float32)
                    c = np.mean(legacy_mat, axis=0)
                    c_norm = float(np.linalg.norm(c))
                    if c_norm >= 1e-8 and np.isfinite(c_norm):
                        centroid = (c / c_norm).astype(np.float32)
                        samples = [row.copy() for row in legacy_mat]

        profile = _ProfileData(
            centroid=centroid,
            samples=samples,
            ubm_means=model.means,
            ubm_weights=model.weights,
            ubm_version=model.ubm_version,
            feature_version=model.feature_version,
            enroll_count=len(mats),
        )
        raw_npz = _serialize_profile(profile)
        try:
            encrypted = _encrypt_bytes(raw_npz, key_path=self._key_path)
            _atomic_write_bytes(self._path, encrypted)
            fmt = encrypted[:4].decode("ascii", errors="ignore")
            verify_raw, verify_fmt = _decrypt_bytes_with_format(
                self._path.read_bytes(), key_path=self._key_path
            )
            parsed = _parse_profile(verify_raw)
            if (
                verify_fmt not in ("BVP2", "BDP2")
                or not parsed.has_ubm
                or parsed.enroll_count != len(mats)
                or parsed.ubm_version != model.ubm_version
                or parsed.feature_version != model.feature_version
                or not np.allclose(parsed.ubm_means, model.means, atol=1e-5)
                or not np.allclose(parsed.ubm_weights, model.weights, atol=1e-5)
            ):
                raise VoiceprintCryptoError(
                    "save_verify_failed", "Hồ sơ UBM vừa ghi không đọc lại được chính xác."
                )
            if centroid is not None and (
                parsed.centroid is None or not np.allclose(parsed.centroid, centroid, atol=1e-6)
            ):
                raise VoiceprintCryptoError(
                    "save_verify_failed", "Vector cosine đi kèm hồ sơ UBM không khớp."
                )
        except VoiceprintCryptoError as exc:
            with self._lock:
                self._last_error = exc.code
            log.warning("Không thể mã hóa/lưu hồ sơ giọng UBM (mã lỗi: %s)", exc.code)
            return False
        except OSError:
            with self._lock:
                self._last_error = "io_error"
            log.warning("Không ghi được file hồ sơ giọng chủ nhân tại %s", self._path)
            return False

        with self._lock:
            self._centroid = centroid
            self._samples = samples
            self._ubm_model = model
            self._enroll_count = len(mats)
            self._last_error = None
            self._format = fmt
        log.info(
            "Đã lưu hồ sơ giọng UBM (%d mẫu, %d thành phần).",
            len(mats),
            model.means.shape[0],
        )
        return True

    def reload(self) -> bool:
        """Đọc lại hồ sơ từ đĩa (dùng sau khi ghi để xác nhận)."""
        with self._lock:
            self._centroid = None
            self._samples.clear()
            self._ubm_model = None
            self._enroll_count = 0
            self._last_error = None
            self._format = None
        self._load()
        return self.is_enrolled

    def profile_info(self) -> dict:
        """Thông tin tóm tắt hồ sơ giọng nói (không chứa vector/âm thanh)."""
        with self._lock:
            if self._ubm_model is not None:
                dim = int(self._ubm_model.means.shape[1])
            elif self._centroid is not None:
                dim = int(self._centroid.size)
            else:
                dim = 0
            return {
                "enrolled": self._centroid is not None or self._ubm_model is not None,
                "samples": len(self._samples) if self._samples else self._enroll_count,
                "dim": dim,
                "engine": "ubm" if self._ubm_model is not None else "cosine",
                "ubm_components": (
                    0 if self._ubm_model is None else int(self._ubm_model.means.shape[0])
                ),
                "format": self._format,
                "error": self._last_error,
                "path": str(self._path),
            }

    def delete_profile(self) -> bool:
        """Xóa hoàn toàn hồ sơ giọng chủ nhân và khóa bảo vệ khỏi bộ nhớ và đĩa."""
        with self._lock:
            self._centroid = None
            self._samples.clear()
            self._ubm_model = None
            self._enroll_count = 0
            self._last_error = None
            self._last_verify_reason = ""
            self._format = None
        ok = True
        for target in (self._path, self._key_path):
            try:
                target.unlink(missing_ok=True)
            except Exception:
                ok = False
                log.warning("Không xóa được file %s", target)
        return ok

    def _score_ubm_frames(
        self,
        frames: np.ndarray,
        *,
        owner_threshold: float | None = None,
        other_threshold: float | None = None,
        barge_in: bool = False,
    ) -> tuple[str, float] | None:
        """Chấm điểm LLR với mô hình UBM; ``None`` nếu không dùng được UBM."""
        with self._lock:
            model = self._ubm_model
        if model is None:
            return None
        ubm = speaker_ubm.load_ubm()
        if ubm is None:
            with self._lock:
                self._last_verify_reason = speaker_ubm.ubm_error() or "ubm_missing"
            return None
        try:
            score = speaker_ubm.score_model(ubm, model, frames)
        except ValueError:
            with self._lock:
                self._last_verify_reason = "model_mismatch"
            log.warning(
                "Hồ sơ giọng không khớp phiên bản UBM hiện tại; cần đăng ký lại giọng."
            )
            return None
        if not np.isfinite(score):
            with self._lock:
                self._last_verify_reason = "invalid_score"
            return None
        th_owner = (
            config.SPEAKER_UBM_OWNER_THRESHOLD if owner_threshold is None else float(owner_threshold)
        )
        if barge_in:
            th_owner = max(th_owner, float(config.SPEAKER_UBM_BARGE_THRESHOLD))
        th_other = (
            config.SPEAKER_UBM_OTHER_THRESHOLD
            if other_threshold is None
            else float(other_threshold)
        )
        with self._lock:
            self._last_verify_reason = "ok"
        if score >= th_owner:
            return SPEAKER_OWNER, round(float(score), 4)
        if score <= th_other:
            return SPEAKER_OTHER, round(float(score), 4)
        return SPEAKER_UNKNOWN, round(float(score), 4)

    def verify_embedding(
        self,
        emb: np.ndarray,
        *,
        owner_threshold: float | None = None,
        other_threshold: float | None = None,
    ) -> tuple[str, float]:
        """So sánh một vector embedding đã trích xuất với hồ sơ chủ nhân."""
        with self._lock:
            self._last_verify_reason = ""
            centroid = self._centroid
            samples = list(self._samples)
        if centroid is None:
            return SPEAKER_UNKNOWN, 0.0
        emb = np.asarray(emb, dtype=np.float32)
        if emb.ndim != 1 or emb.size == 0 or not np.all(np.isfinite(emb)):
            return SPEAKER_UNKNOWN, 0.0
        emb_norm = float(np.linalg.norm(emb))
        if emb_norm < 1e-8 or not np.isfinite(emb_norm):
            return SPEAKER_UNKNOWN, 0.0
        emb = emb / emb_norm
        if emb.shape != centroid.shape:
            with self._lock:
                self._last_error = "dimension_mismatch"
            return SPEAKER_UNKNOWN, 0.0

        c_sim = float(np.dot(emb, centroid))
        best_sample_sim = max((float(np.dot(emb, s)) for s in samples), default=c_sim)
        score = 0.65 * c_sim + 0.35 * best_sample_sim

        z_score = 0.0
        if len(samples) >= 3:
            pair_sims = [
                float(np.dot(samples[i], samples[j]))
                for i in range(len(samples))
                for j in range(i + 1, len(samples))
            ]
            mu = float(np.mean(pair_sims))
            sd_eff = max(float(np.std(pair_sims)), 0.02)
            z_score = (best_sample_sim - mu) / sd_eff

        th_owner = (
            config.SPEAKER_OWNER_THRESHOLD if owner_threshold is None else owner_threshold
        )
        th_other = (
            config.SPEAKER_OTHER_THRESHOLD if other_threshold is None else other_threshold
        )
        if score >= th_owner and z_score >= getattr(config, "SPEAKER_OWNER_Z_MIN", -2.0):
            return SPEAKER_OWNER, round(score, 4)
        if score < th_other:
            return SPEAKER_OTHER, round(score, 4)
        return SPEAKER_UNKNOWN, round(score, 4)

    def verify_pcm(
        self,
        pcm: bytes,
        *,
        owner_threshold: float | None = None,
        other_threshold: float | None = None,
        min_voiced_frames: int | None = None,
        barge_in: bool = False,
    ) -> tuple[str, float]:
        """So sánh đoạn PCM mới với hồ sơ chủ nhân -> ``(OWNER|OTHER|UNKNOWN, score)``.

        Hồ sơ mới dùng GMM-UBM (điểm LLR trung bình mỗi khung); hồ sơ cũ dùng
        cosine. ``min_voiced_frames`` cho phép hạ ngưỡng với đoạn ngắn (barge-in)
        nhưng mặc định vẫn yêu cầu ~420 ms giọng nói thực tế để tránh đoán bừa.
        """
        with self._lock:
            enrolled = self._centroid is not None or self._ubm_model is not None
            has_ubm = self._ubm_model is not None
            self._last_verify_reason = ""
        if not enrolled:
            return SPEAKER_UNKNOWN, 0.0

        required = _MIN_VOICED_FRAMES if min_voiced_frames is None else max(4, int(min_voiced_frames))
        if has_ubm:
            ubm_required = (
                speaker_ubm.MIN_VOICED_FRAMES
                if min_voiced_frames is None
                else max(4, int(min_voiced_frames))
            )
            frames_res = speaker_ubm.extract_speaker_frames(
                pcm, min_voiced_frames=ubm_required
            )
            if frames_res.frames is None:
                with self._lock:
                    self._last_verify_reason = frames_res.reason
                log.debug(
                    "Không chấm điểm được giọng (%s): %s",
                    frames_res.reason,
                    frames_res.detail,
                )
                return SPEAKER_UNKNOWN, 0.0
            scored = self._score_ubm_frames(
                frames_res.frames,
                owner_threshold=owner_threshold,
                other_threshold=other_threshold,
                barge_in=barge_in,
            )
            if scored is not None:
                return scored
            # UBM thiếu/hỏng: rơi về đường cosine nếu hồ sơ còn vector cũ.

        with self._lock:
            legacy_available = self._centroid is not None
        if not legacy_available:
            return SPEAKER_UNKNOWN, 0.0
        emb, voiced_count = extract_voiceprint(pcm)
        if emb is None or voiced_count < required:
            with self._lock:
                if not self._last_verify_reason:
                    self._last_verify_reason = (
                        "no_speech" if voiced_count == 0 else "low_quality"
                    )
            return SPEAKER_UNKNOWN, 0.0
        if barge_in and owner_threshold is None:
            owner_threshold = config.SPEAKER_BARGE_IN_THRESHOLD
        result = self.verify_embedding(
            emb,
            owner_threshold=owner_threshold,
            other_threshold=other_threshold,
        )
        with self._lock:
            if not self._last_verify_reason:
                self._last_verify_reason = "ok"
        return result

    def verify_frames(
        self,
        frames: np.ndarray,
        *,
        owner_threshold: float | None = None,
        other_threshold: float | None = None,
        barge_in: bool = False,
    ) -> tuple[str, float]:
        """Chấm điểm trực tiếp ma trận khung MFCC (dùng cho tự kiểm tra đăng ký)."""
        with self._lock:
            self._last_verify_reason = ""
        scored = self._score_ubm_frames(
            frames,
            owner_threshold=owner_threshold,
            other_threshold=other_threshold,
            barge_in=barge_in,
        )
        return scored if scored is not None else (SPEAKER_UNKNOWN, 0.0)


_DEFAULT_MANAGER: SpeakerProfileManager | None = None


def get_manager() -> SpeakerProfileManager:
    global _DEFAULT_MANAGER
    if _DEFAULT_MANAGER is None:
        _DEFAULT_MANAGER = SpeakerProfileManager()
    return _DEFAULT_MANAGER


def verify_pcm(pcm: bytes, **kwargs) -> tuple[str, float]:
    return get_manager().verify_pcm(pcm, **kwargs)


def is_owner_enrolled() -> bool:
    return get_manager().is_enrolled


def delete_owner_profile() -> bool:
    return get_manager().delete_profile()


ENROLL_PROMPTS: tuple[str, ...] = (
    "Xin chào Berry, hôm nay mình muốn trò chuyện cùng bạn.",
    "Berry ơi, giúp mình kiểm tra lịch trình và công việc hôm nay nhé.",
    "Cảm ơn Berry nhiều, giọng của mình đây nhé.",
    "Mình đang chuẩn bị đi làm và muốn nghe tin tức buổi sáng.",
    "Thời tiết hôm nay thế nào, có mưa không bạn?",
    "Một hai ba bốn năm, mình đang đọc mẫu giọng để Berry nhận ra mình.",
    "Khi nào rảnh, mình muốn cùng bạn xem lại những bức ảnh cũ.",
    "Giọng mình hơi nhỏ, bạn nghe rõ không?",
)


class SpeakerEnrollWorker(QThread):
    """Thu nhiều mẫu giọng nói tự nhiên của chủ nhân, tạo hồ sơ mã hóa cục bộ.

    Không lưu PCM thô: mỗi mẫu được trích đặc trưng ngay rồi bỏ khỏi bộ nhớ.
    Chỉ mẫu đạt chất lượng mới được dùng; mẫu lỗi được thu lại đúng mẫu đó.
    """

    step_prompt = Signal(int, str)
    progress = Signal(int, int, str)
    completed = Signal(bool, str)

    def __init__(
        self,
        device_index: int | None = None,
        *,
        sample_total: int | None = None,
        max_attempts: int | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._device_index = device_index
        total = getattr(config, "ENROLL_SAMPLE_COUNT", 6) if sample_total is None else sample_total
        attempts = (
            getattr(config, "ENROLL_MAX_ATTEMPTS", 3) if max_attempts is None else max_attempts
        )
        self._total = max(3, min(10, int(total)))
        self._max_attempts = max(1, min(5, int(attempts)))
        self._stop = threading.Event()

    @property
    def sample_total(self) -> int:
        return self._total

    def stop(self) -> None:
        self._stop.set()
        self.quit()
        if self.isRunning():
            self.wait(3000)

    def _message_for(self, res) -> str:
        if res.reason == "no_signal" or getattr(res, "all_zero", False):
            return (
                "Không phát hiện tín hiệu âm thanh (dữ liệu toàn số 0). "
                "Hãy kiểm tra micro đang bị mute hoặc quyền micro của Windows."
            )
        if res.reason == "silent_input":
            peak = getattr(res, "peak_db", -120.0)
            return (
                "Micro chỉ trả về tín hiệu im lặng/dither "
                f"(đỉnh {peak:.0f} dBFS, biên độ tối đa {getattr(res, 'max_abs', 0)}). "
                "Có thể đang dùng sai thiết bị hoặc micro bị mute. "
                "Hãy chọn micro khác trong Windows (hoặc đặt BERRY_MIC_DEVICE) rồi thử lại."
            )
        if res.reason == "timeout":
            peak = getattr(res, "peak_db", -120.0)
            if peak > -70.0:
                return (
                    "Không phát hiện giọng nói — micro chỉ thu được tín hiệu rất nhỏ "
                    f"(đỉnh {peak:.0f} dBFS). Có thể đang dùng sai thiết bị hoặc micro bị mute. "
                    "Hãy nói to, rõ ngay sau khi thấy câu mẫu."
                )
            return (
                "Không phát hiện giọng nói (mức đỉnh "
                f"{peak:.0f} dBFS). Hãy nói to và rõ ngay sau khi thấy câu mẫu."
            )
        if res.reason == "too_short":
            return (
                f"Mẫu âm thanh không đạt chất lượng: quá ngắn ({res.duration:.1f}s). "
                "Hãy đọc trọn câu liền mạch."
            )
        if res.reason == "stopped":
            return "Đã dừng thu mẫu."
        return "Mẫu âm thanh không đạt chất lượng. Hãy thử lại."

    def run(self) -> None:  # noqa: D401 - Qt API
        self.progress.emit(0, self._total, "Đang mở microphone…")
        probe = vad.probe_input_device(self._device_index)
        if not probe.ok:
            self.completed.emit(False, f"Đăng ký thất bại: {probe.message}")
            return
        if probe.device_index is not None:
            self._device_index = probe.device_index
        log.info(
            "Enroll probe: device=%s name=%r rate=%s native=%s peak=%.1f dBFS median=%.1f dBFS max_abs=%d all_zero=%s",
            probe.device_index,
            probe.name,
            probe.sample_rate,
            probe.native_rate,
            probe.peak_db,
            probe.median_db,
            probe.max_abs,
            probe.all_zero,
        )
        self.progress.emit(0, self._total, probe.message)

        embeddings: list[np.ndarray] = []
        frame_sets: list[np.ndarray] = []
        for idx in range(1, self._total + 1):
            if self._stop.is_set():
                self.completed.emit(False, "Đã hủy đăng ký giọng chủ nhân.")
                return
            sentence = ENROLL_PROMPTS[(idx - 1) % len(ENROLL_PROMPTS)]
            prompt = f"Mẫu {idx}/{self._total} — Hãy đọc: “{sentence}”"
            self.step_prompt.emit(idx, prompt)
            collected = False
            last_fail_reason = "không thu được mẫu giọng nói hợp lệ"
            for attempt in range(1, self._max_attempts + 1):
                if self._stop.is_set():
                    self.completed.emit(False, "Đã hủy đăng ký giọng chủ nhân.")
                    return
                attempt_suffix = "" if attempt == 1 else f" (lần {attempt}/{self._max_attempts})"
                self.progress.emit(
                    idx - 1,
                    self._total,
                    f"Đang mở microphone cho mẫu {idx}/{self._total}{attempt_suffix}…",
                )

                def _on_opened(rate: int, _ch: int, _i: int = idx, _suf: str = attempt_suffix) -> None:
                    self.progress.emit(
                        _i - 1,
                        self._total,
                        f"Đang thu âm mẫu {_i}/{self._total}{_suf} ({rate} Hz)… Hãy đọc câu mẫu.",
                    )

                def _on_speech(_i: int = idx) -> None:
                    self.progress.emit(
                        _i - 1,
                        self._total,
                        f"Đã phát hiện giọng nói (mẫu {_i}/{self._total})…",
                    )

                try:
                    res = vad.record_utterance(
                        stop_event=self._stop,
                        initial_timeout=10.0,
                        max_seconds=12.0,
                        silence_seconds=1.0,
                        device_index=self._device_index,
                        on_stream_opened=_on_opened,
                        on_speech_start=_on_speech,
                    )
                except vad.AudioCaptureError as exc:
                    self.completed.emit(False, f"Đăng ký thất bại: Lỗi micro ({exc}).")
                    return
                if self._stop.is_set() or res.reason == "stopped":
                    self.completed.emit(False, "Đã hủy đăng ký giọng chủ nhân.")
                    return
                if res.reason != "ok" or not res.pcm:
                    last_fail_reason = self._message_for(res)
                    self.progress.emit(
                        idx - 1,
                        self._total,
                        f"{last_fail_reason} Thử lại mẫu {idx}/{self._total}…",
                    )
                    continue

                quality = analyze_sample(res.pcm)
                if not quality.ok or quality.embedding is None:
                    last_fail_reason = f"Mẫu âm thanh không đạt chất lượng: {quality.message}"
                    self.progress.emit(
                        idx - 1,
                        self._total,
                        f"{last_fail_reason} Thử lại mẫu {idx}/{self._total}…",
                    )
                    continue

                frames_res = speaker_ubm.extract_speaker_frames(res.pcm)
                del res
                if frames_res.frames is None:
                    last_fail_reason = (
                        "Mẫu âm thanh không đạt chất lượng: " + frames_res.detail
                    )
                    self.progress.emit(
                        idx - 1,
                        self._total,
                        f"{last_fail_reason} Thử lại mẫu {idx}/{self._total}…",
                    )
                    continue

                embeddings.append(quality.embedding)
                frame_sets.append(frames_res.frames)
                collected = True
                self.progress.emit(
                    idx,
                    self._total,
                    f"Đã thu nhận mẫu {idx}/{self._total} "
                    f"({quality.duration:.1f}s, {frames_res.voiced_frames} khung giọng, "
                    f"RMS {quality.rms_db:.0f} dBFS).",
                )
                break
            if not collected:
                self.completed.emit(
                    False,
                    f"Đăng ký thất bại ở mẫu {idx}/{self._total} sau {self._max_attempts} lần thử: "
                    f"{last_fail_reason}",
                )
                return

        self.progress.emit(self._total, self._total, "Đang tạo hồ sơ giọng nói (GMM-UBM)…")
        manager = get_manager()
        ok = manager.save_frames(frame_sets, legacy_embeddings=embeddings)
        if not ok:
            error = manager.last_error or "unknown"
            if error in ("ubm_missing", "ubm_invalid"):
                self.completed.emit(
                    False,
                    "Đăng ký thất bại: Thiếu mô hình nền nhận diện giọng nói "
                    f"(mã lỗi: {error}). Hãy chạy scripts/train_speaker_ubm.py để tạo "
                    "models/speaker/vi_speaker_ubm.npz.",
                )
                return
            self.completed.emit(
                False,
                "Đăng ký thất bại: Không thể lưu hồ sơ giọng nói chủ nhân "
                f"(mã lỗi: {error}). Hãy kiểm tra quyền ghi thư mục data/voice.",
            )
            return
        if not manager.reload() or manager.sample_count != len(frame_sets):
            self.completed.emit(
                False,
                "Đăng ký thất bại: Hồ sơ vừa lưu không đọc lại được. Hãy thử đăng ký lại.",
            )
            return
        matched = sum(1 for frames in frame_sets if manager.verify_frames(frames)[0] == SPEAKER_OWNER)
        if matched < max(1, len(frame_sets) // 2):
            self.completed.emit(
                False,
                "Đăng ký thất bại: Hồ sơ giọng nói tạo ra không tự nhận diện ổn định "
                f"({matched}/{len(frame_sets)} mẫu khớp). Hãy thử lại ở nơi ít tiếng ồn.",
            )
            return
        self.completed.emit(
            True,
            f"Lưu hồ sơ thành công với {len(frame_sets)} mẫu "
            f"(GMM-UBM, đã xác minh {matched}/{len(frame_sets)} mẫu khớp). "
            "Từ giờ Berry sẽ nhận diện và ưu tiên giọng của bạn (OWNER).",
        )

