"""Mô hình nền (UBM) nhẹ cho nhận diện giọng nói, chạy hoàn toàn offline.

Thiết kế:
- Trích xuất MFCC 20 bậc (bỏ c0) + delta trên các khung có giọng người, chuẩn
  hoá trung bình/phương sai theo từng câu (CMVN) để giảm ảnh hưởng micro/phòng.
- UBM là GMM đường chéo nhỏ (32 thành phần, 40 chiều) học từ kho giọng có sẵn
  trong dự án. Khi đăng ký, chỉ MAP-adapt phần mean/weight của UBM; hồ sơ lưu
  lại rất nhỏ (vài KB), không lưu âm thanh thô.
- Khi xác minh, tính trung bình log-likelihood ratio (LLR) giữa mô hình chủ nhân
  và UBM. LLR > 0 nghĩa là đoạn nói giống chủ nhân hơn mô hình nền.

Không phụ thuộc scipy/sklearn lúc chạy; chỉ cần numpy.
"""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config, vad
from .speech_model import SAMPLE_RATE

log = logging.getLogger(__name__)

FEATURE_VERSION = 1
UBM_VERSION = 1

N_FFT = 512
N_MELS = 26
N_MFCC = 20
N_DELTA = 1
FEATURE_DIM = N_MFCC * (1 + N_DELTA)  # 40

MIN_TOTAL_FRAMES = 8
MIN_VOICED_FRAMES = 20  # ~600 ms giọng hữu thanh
MIN_VOICED_SECONDS = MIN_VOICED_FRAMES * vad.FRAME_MS / 1000.0

UBM_PATH = config.resolve_resource_path("models", "speaker", "vi_speaker_ubm.npz")

_FBANK: np.ndarray | None = None
_WINDOW: np.ndarray | None = None
_DCT: np.ndarray | None = None
_DSP_LOCK = threading.Lock()

ALLOWED_REASONS = {
    "ok",
    "too_short",
    "silent_input",
    "too_quiet",
    "no_speech",
    "low_quality",
}


@dataclass
class FrameResult:
    """Kết quả trích xuất đặc trưng khung cho một đoạn PCM."""

    frames: np.ndarray | None
    reason: str = "ok"
    total_frames: int = 0
    voiced_frames: int = 0
    duration: float = 0.0
    rms_dbfs: float = -120.0
    peak_dbfs: float = -120.0
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.frames is not None

    @property
    def voiced_seconds(self) -> float:
        return self.voiced_frames * vad.FRAME_MS / 1000.0


def _mel_filterbank(sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    low_mel = 2595.0 * math.log10(1.0 + 80.0 / 700.0)
    high_mel = 2595.0 * math.log10(1.0 + (sample_rate / 2.0) / 700.0)
    mel_pts = np.linspace(low_mel, high_mel, N_MELS + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    bins = np.floor((N_FFT + 1) * hz_pts / sample_rate).astype(int)
    fbank = np.zeros((N_MELS, N_FFT // 2 + 1), dtype=np.float32)
    for m in range(1, N_MELS + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fbank[m - 1, left:center] = (np.arange(left, center) - left) / float(center - left)
        if right > center:
            fbank[m - 1, center:right] = (right - np.arange(center, right)) / float(right - center)
    return fbank


def _dct_matrix(n_mfcc: int = N_MFCC + 1) -> np.ndarray:
    n = np.arange(N_MELS, dtype=np.float64)
    k = np.arange(n_mfcc, dtype=np.float64)[:, None]
    mat = np.cos(np.pi / N_MELS * (n[None, :] + 0.5) * k)
    mat[0, :] *= np.sqrt(1.0 / N_MELS)
    mat[1:, :] *= np.sqrt(2.0 / N_MELS)
    return mat.astype(np.float32)


def _ensure_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    global _FBANK, _WINDOW, _DCT
    if _FBANK is not None and _WINDOW is not None and _DCT is not None:
        return _FBANK, _WINDOW, _DCT
    with _DSP_LOCK:
        if _FBANK is None:
            _FBANK = _mel_filterbank()
        if _WINDOW is None:
            _WINDOW = np.hamming(vad.FRAME_SAMPLES).astype(np.float32)
        if _DCT is None:
            _DCT = _dct_matrix()
        return _FBANK, _WINDOW, _DCT


def extract_speaker_frames(
    pcm: bytes,
    *,
    min_voiced_frames: int | None = None,
) -> FrameResult:
    """Trích xuất ma trận khung đặc trưng giọng nói từ PCM 16-bit mono 16 kHz.

    ``min_voiced_frames`` cho phép hạ ngưỡng cho đoạn ngắn (barge-in); mặc định
    giữ ngưỡng đăng ký để tránh tạo mô hình từ quá ít dữ liệu.
    """
    required = (
        MIN_VOICED_FRAMES if min_voiced_frames is None else max(4, int(min_voiced_frames))
    )
    if not pcm:
        return FrameResult(None, "too_short", detail="Không có dữ liệu PCM.")

    samples = np.frombuffer(pcm, dtype=np.int16)
    n_frames = int(samples.size // vad.FRAME_SAMPLES)
    duration = samples.size / float(SAMPLE_RATE)
    if n_frames < MIN_TOTAL_FRAMES:
        return FrameResult(
            None,
            "too_short",
            total_frames=n_frames,
            duration=duration,
            detail=f"Chỉ có {duration:.2f}s âm thanh.",
        )

    frames = samples[: n_frames * vad.FRAME_SAMPLES].reshape(n_frames, vad.FRAME_SAMPLES)
    levels = np.asarray([vad.dbfs(fr) for fr in frames], dtype=np.float32)
    peak_db = float(np.max(levels))
    rms_db = float(
        20.0
        * math.log10(
            max(float(np.sqrt(np.mean((samples.astype(np.float32) / 32768.0) ** 2))), 1e-9)
        )
    )
    max_abs = int(np.max(np.abs(samples.astype(np.int32))))

    base = FrameResult(
        None,
        total_frames=n_frames,
        duration=duration,
        rms_dbfs=rms_db,
        peak_dbfs=peak_db,
    )

    # Tín hiệu toàn số 0 / chỉ có dither 1 LSB: micro bị tắt, sai thiết bị hoặc
    # quyền micro bị chặn. Không thể tạo embedding hữu ích.
    if max_abs <= 2 and rms_db <= -80.0:
        base.reason = "silent_input"
        base.detail = "Tín hiệu micro gần như im lặng hoàn toàn (chỉ có số 0/dither)."
        return base
    if peak_db < -55.0:
        base.reason = "too_quiet"
        base.detail = f"Âm thanh quá nhỏ (đỉnh {peak_db:.1f} dBFS)."
        return base

    # Lọc khung có giọng người. Ngưỡng tương đối theo đỉnh câu giúp bám theo
    # độ lớn thực tế của micro, không phụ thuộc gain tuyệt đối.
    thresh = max(peak_db - 25.0, config.VAD_MIN_THRESHOLD_DB)
    fbank, window, dct = _ensure_tables()
    feats: list[np.ndarray] = []
    for idx, fr in enumerate(frames):
        if levels[idx] < thresh:
            continue
        voiced, _ = vad.is_human_voice_frame(fr, thresh, strict=False)
        if not voiced:
            continue
        norm = (fr.astype(np.float32) / 32768.0) * window
        pre = np.append(norm[0], norm[1:] - 0.97 * norm[:-1])
        spec = np.abs(np.fft.rfft(pre, n=N_FFT)) ** 2
        log_mel = np.log(np.dot(fbank, spec) + 1e-9).astype(np.float32)
        feats.append((dct @ log_mel)[1 : N_MFCC + 1])

    voiced_frames = len(feats)
    base.voiced_frames = voiced_frames
    if voiced_frames < required:
        if voiced_frames == 0:
            base.reason = "no_speech"
            base.detail = "Không có khung nào được xác định là giọng người."
        else:
            base.reason = "low_quality"
            base.detail = (
                f"Chỉ có {voiced_frames} khung hữu thanh "
                f"(~{voiced_frames * vad.FRAME_MS / 1000.0:.2f}s), cần tối thiểu "
                f"{required} khung (~{required * vad.FRAME_MS / 1000.0:.2f}s)."
            )
        return base

    mat = np.vstack(feats).astype(np.float32)
    # CMVN theo câu: giảm lệch kênh/micro và mức nhiễu nền cố định.
    mean = np.mean(mat, axis=0)
    std = np.std(mat, axis=0)
    mat = (mat - mean) / np.maximum(std, 1e-3)
    delta = np.diff(mat, axis=0, prepend=mat[:1])
    out = np.hstack([mat, delta]).astype(np.float32)
    if out.shape[1] != FEATURE_DIM or not np.all(np.isfinite(out)):
        base.reason = "low_quality"
        base.detail = "Vector đặc trưng không hợp lệ."
        return base
    base.frames = out
    base.reason = "ok"
    return base


@dataclass(frozen=True)
class SpeakerUBM:
    means: np.ndarray
    covariances: np.ndarray
    weights: np.ndarray
    version: int = UBM_VERSION
    feature_version: int = FEATURE_VERSION
    sample_rate: int = SAMPLE_RATE

    @property
    def n_components(self) -> int:
        return int(self.means.shape[0])

    @property
    def dim(self) -> int:
        return int(self.means.shape[1])


@dataclass(frozen=True)
class AdaptedSpeakerModel:
    means: np.ndarray
    weights: np.ndarray
    ubm_version: int = UBM_VERSION
    feature_version: int = FEATURE_VERSION
    enroll_count: int = 0
    extra: dict = field(default_factory=dict)


_UBM: SpeakerUBM | None = None
_UBM_ERROR: str | None = None
_UBM_LOCK = threading.Lock()


def load_ubm(path: Path | None = None, *, force: bool = False) -> SpeakerUBM | None:
    """Nạp UBM một lần (thread-safe). Trả về ``None`` nếu thiếu/hỏng."""
    global _UBM, _UBM_ERROR
    if _UBM is not None and not force:
        return _UBM
    with _UBM_LOCK:
        if _UBM is not None and not force:
            return _UBM
        p = Path(path or UBM_PATH)
        if not p.is_file():
            _UBM = None
            _UBM_ERROR = "ubm_missing"
            log.warning("Không tìm thấy UBM nhận diện giọng nói tại %s", p)
            return None
        try:
            with np.load(p, allow_pickle=False) as data:
                means = np.asarray(data["means"], dtype=np.float32)
                covs = np.asarray(data["covariances"], dtype=np.float32)
                weights = np.asarray(data["weights"], dtype=np.float32)
                version = int(np.asarray(data.get("ubm_version", UBM_VERSION)).reshape(()))
                feat_ver = int(
                    np.asarray(data.get("feature_version", FEATURE_VERSION)).reshape(())
                )
                rate = int(np.asarray(data.get("sample_rate", SAMPLE_RATE)).reshape(()))
            if means.ndim != 2 or covs.shape != means.shape or weights.shape != (means.shape[0],):
                raise ValueError("shape UBM không hợp lệ")
            if means.shape[1] != FEATURE_DIM:
                raise ValueError(f"UBM cần {FEATURE_DIM} chiều, nhận {means.shape[1]}")
            if not (
                np.all(np.isfinite(means))
                and np.all(np.isfinite(covs))
                and np.all(np.isfinite(weights))
            ):
                raise ValueError("UBM chứa giá trị không hữu hạn")
            if np.any(covs <= 0) or np.any(weights < 0) or float(np.sum(weights)) <= 0:
                raise ValueError("phương sai/trọng số UBM không hợp lệ")
            weights = weights / float(np.sum(weights))
            _UBM = SpeakerUBM(
                means=means,
                covariances=covs,
                weights=weights,
                version=version,
                feature_version=feat_ver,
                sample_rate=rate,
            )
            _UBM_ERROR = None
            log.info(
                "Đã nạp UBM nhận diện giọng nói: %d thành phần × %d chiều",
                _UBM.n_components,
                _UBM.dim,
            )
            return _UBM
        except Exception as exc:  # noqa: BLE001
            _UBM = None
            _UBM_ERROR = "ubm_invalid"
            log.warning("Không nạp được UBM nhận diện giọng nói (%s): %s", p, exc)
            return None


def ubm_error() -> str | None:
    return _UBM_ERROR


def _log_gaussian(frame_mat: np.ndarray, means: np.ndarray, covs: np.ndarray) -> np.ndarray:
    """Log mật độ Gauss đường chéo cho từng khung × thành phần (ổn định số học)."""
    n, dim = frame_mat.shape
    k = means.shape[0]
    out = np.empty((n, k), dtype=np.float32)
    const = np.sum(np.log(2.0 * np.pi * covs), axis=1).astype(np.float32)
    inv_cov = (1.0 / covs).astype(np.float32)
    for j in range(k):
        diff = frame_mat - means[j]
        out[:, j] = -0.5 * (const[j] + np.sum(diff * diff * inv_cov[j], axis=1))
    return out


def _logsumexp_rows(mat: np.ndarray, weights: np.ndarray) -> np.ndarray:
    weighted = mat + np.log(np.maximum(weights, 1e-12))[None, :]
    m = np.max(weighted, axis=1, keepdims=True)
    return m[:, 0] + np.log(np.sum(np.exp(weighted - m), axis=1))


def adapt_ubm(
    ubm: SpeakerUBM,
    frames: np.ndarray,
    *,
    relevance: float = 16.0,
    ubm_version: int | None = None,
    enroll_count: int = 0,
) -> AdaptedSpeakerModel:
    """MAP-adapt mean/weight của UBM theo các khung giọng của chủ nhân."""
    if frames.ndim != 2 or frames.shape[1] != ubm.dim or frames.shape[0] < MIN_VOICED_FRAMES:
        raise ValueError("Số khung/chiều đặc trưng không đủ để tạo hồ sơ giọng.")
    logp = _log_gaussian(frames, ubm.means, ubm.covariances)
    logp += np.log(np.maximum(ubm.weights, 1e-12))[None, :]
    m = np.max(logp, axis=1, keepdims=True)
    post = np.exp(logp - m)
    post /= np.sum(post, axis=1, keepdims=True) + 1e-12

    nk = np.sum(post, axis=0)
    ek = (post.T @ frames) / np.maximum(nk[:, None], 1e-9)
    alpha = (nk / (nk + max(1.0, relevance)))[:, None]
    means = (alpha * ek + (1.0 - alpha) * ubm.means).astype(np.float32)
    weights = (nk / max(1.0, float(np.sum(nk)))).astype(np.float32)
    if not (np.all(np.isfinite(means)) and np.all(np.isfinite(weights))):
        raise ValueError("Mô hình giọng sau thích nghi chứa giá trị không hữu hạn.")
    return AdaptedSpeakerModel(
        means=means,
        weights=weights,
        ubm_version=int(ubm_version if ubm_version is not None else ubm.version),
        feature_version=ubm.feature_version,
        enroll_count=int(enroll_count),
    )


def score_model(ubm: SpeakerUBM, model: AdaptedSpeakerModel, frames: np.ndarray) -> float:
    """Trả về LLR trung bình mỗi khung: mô hình chủ nhân vs UBM."""
    if frames.ndim != 2 or frames.shape[1] != ubm.dim or frames.shape[0] == 0:
        raise ValueError("Khung đặc trưng không hợp lệ để chấm điểm.")
    if (
        model.means.shape != ubm.means.shape
        or model.weights.shape != ubm.weights.shape
        or model.ubm_version != ubm.version
        or model.feature_version != ubm.feature_version
    ):
        raise ValueError("Mô hình giọng không khớp phiên bản UBM.")
    ll_owner = _logsumexp_rows(
        _log_gaussian(frames, model.means, ubm.covariances), model.weights
    )
    ll_ubm = _logsumexp_rows(
        _log_gaussian(frames, ubm.means, ubm.covariances), ubm.weights
    )
    return float(np.mean(ll_owner - ll_ubm))
