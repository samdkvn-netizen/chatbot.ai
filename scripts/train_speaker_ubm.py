#!/usr/bin/env python3
"""Huấn luyện UBM nhận diện giọng nói (offline, chỉ numpy khi chạy).

Đọc kho giọng có sẵn trong ``data/voice/comparison`` (loại trừ giọng chủ nhân),
trích đặc trưng MFCC+delta bằng ``core.speaker_ubm`` rồi huấn luyện GMM đường
chéo nhỏ bằng k-means khởi tạo + EM. Kết quả lưu tại
``models/speaker/vi_speaker_ubm.npz`` (~vài trăm KB).

Chạy một lần khi cần tái tạo mô hình:

    python scripts/train_speaker_ubm.py

Script chỉ dùng để huấn luyện; lúc chạy ứng dụng chỉ cần numpy.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import speaker_ubm, vad  # noqa: E402

# Thư mục chứa giọng nền (không phải chủ nhân). ``vivos_scan`` có 65 giọng
# Piper khác nhau; speaker 000 trùng giọng chủ nhân nên bị loại.
BACKGROUND_DIRS = (
    ROOT / "data" / "voice" / "comparison" / "vivos_scan",
)
EXCLUDE_PATTERNS = ("scan_speaker_000",)
MAX_FRAMES_PER_FILE = 600


def read_wav_pcm_16k(path: Path) -> bytes | None:
    try:
        with wave.open(str(path), "rb") as wf:
            rate = wf.getframerate()
            channels = wf.getnchannels()
            width = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
    except (wave.Error, OSError) as exc:
        print(f"  bỏ qua {path.name}: {exc}")
        return None
    if width != 2:
        print(f"  bỏ qua {path.name}: mẫu {width * 8}-bit không hỗ trợ")
        return None
    arr = np.frombuffer(raw, dtype=np.int16)
    if channels > 1:
        arr = arr.reshape(-1, channels).mean(axis=1).astype(np.int16)
    pcm = arr.tobytes()
    if rate != speaker_ubm.SAMPLE_RATE:
        pcm = vad.resample_pcm_16k(pcm, rate)
    return pcm


def collect_frames() -> tuple[np.ndarray, list[dict]]:
    all_frames: list[np.ndarray] = []
    meta: list[dict] = []
    for folder in BACKGROUND_DIRS:
        if not folder.is_dir():
            print(f"Bỏ qua thư mục không tồn tại: {folder}")
            continue
        print(f"Đọc {folder} …")
        for wav in sorted(folder.glob("*.wav")):
            if any(pat in wav.stem for pat in EXCLUDE_PATTERNS):
                continue
            pcm = read_wav_pcm_16k(wav)
            if not pcm:
                continue
            res = speaker_ubm.extract_speaker_frames(pcm)
            if not res.ok:
                print(f"  bỏ qua {wav.name}: {res.reason} ({res.detail})")
                continue
            frames = res.frames
            if frames.shape[0] > MAX_FRAMES_PER_FILE:
                idx = np.linspace(0, frames.shape[0] - 1, MAX_FRAMES_PER_FILE).astype(int)
                frames = frames[idx]
            all_frames.append(frames)
            meta.append(
                {
                    "file": wav.name,
                    "seconds": round(res.duration, 2),
                    "voiced_frames": res.voiced_frames,
                    "used_frames": int(frames.shape[0]),
                }
            )
    if not all_frames:
        raise SystemExit("Không thu được khung đặc trưng nào từ kho giọng nền.")
    return np.vstack(all_frames).astype(np.float32), meta


def _kmeans(frames: np.ndarray, k: int, *, iters: int = 20, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = frames.shape[0]
    idx = rng.choice(n, size=k, replace=False)
    centers = frames[idx].copy()
    for _ in range(iters):
        d = (
            np.sum(frames * frames, axis=1)[:, None]
            - 2.0 * frames @ centers.T
            + np.sum(centers * centers, axis=1)[None, :]
        )
        labels = np.argmin(d, axis=1)
        new_centers = centers.copy()
        for j in range(k):
            mask = labels == j
            if np.any(mask):
                new_centers[j] = frames[mask].mean(axis=0)
            else:
                new_centers[j] = frames[rng.integers(0, n)]
        shift = float(np.max(np.abs(new_centers - centers)))
        centers = new_centers
        if shift < 1e-4:
            break
    return centers


def train_gmm(
    frames: np.ndarray,
    k: int,
    *,
    iters: int = 12,
    seed: int = 0,
    var_floor_ratio: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, dim = frames.shape
    k = max(1, min(k, n // 10))
    print(f"k-means khởi tạo {k} thành phần trên {n} khung × {dim} chiều …")
    means = _kmeans(frames, k, seed=seed)
    global_var = np.var(frames, axis=0).astype(np.float32)
    var = np.tile(global_var, (k, 1))
    weights = np.full(k, 1.0 / k, dtype=np.float32)

    prev_ll = -np.inf
    for it in range(iters):
        # E-step: log trách nhiệm
        logp = speaker_ubm._log_gaussian(frames, means, var)
        logp += np.log(np.maximum(weights, 1e-12))[None, :]
        m = np.max(logp, axis=1, keepdims=True)
        log_norm = m[:, 0] + np.log(np.sum(np.exp(logp - m), axis=1))
        post = np.exp(logp - log_norm[:, None])
        ll = float(np.mean(log_norm))

        # M-step: cập nhật trọng số / mean / phương sai
        nk = np.sum(post, axis=0) + 1e-9
        weights = (nk / n).astype(np.float32)
        means = (post.T @ frames / nk[:, None]).astype(np.float32)
        diff2 = (frames[:, None, :] - means[None, :, :]) ** 2
        var = (
            np.einsum("nk,nkd->kd", post, diff2) / nk[:, None]
        ).astype(np.float32)
        floor = np.maximum(global_var * var_floor_ratio, 1e-3)
        var = np.maximum(var, floor[None, :]).astype(np.float32)

        print(f"  EM {it + 1}/{iters}: log-likelihood trung bình = {ll:.4f}")
        if np.isfinite(prev_ll) and abs(ll - prev_ll) < 1e-4:
            print("  hội tụ sớm.")
            break
        prev_ll = ll

    weights = weights / float(np.sum(weights))
    return means, var, weights


def main() -> int:
    parser = argparse.ArgumentParser(description="Huấn luyện UBM nhận diện giọng nói")
    parser.add_argument("--components", type=int, default=32, help="Số thành phần GMM (mặc định 32)")
    parser.add_argument("--iters", type=int, default=12, help="Số vòng EM")
    parser.add_argument("--out", type=Path, default=speaker_ubm.UBM_PATH)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    started = time.time()
    frames, meta = collect_frames()
    print(f"Tổng {frames.shape[0]} khung từ {len(meta)} tệp giọng nền.")
    means, var, weights = train_gmm(frames, args.components, iters=args.iters, seed=args.seed)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        means=means,
        covariances=var,
        weights=weights,
        ubm_version=np.int32(speaker_ubm.UBM_VERSION),
        feature_version=np.int32(speaker_ubm.FEATURE_VERSION),
        sample_rate=np.int32(speaker_ubm.SAMPLE_RATE),
    )
    size_kb = out.stat().st_size / 1024.0
    print(f"Đã lưu {out} ({size_kb:.1f} KB, {means.shape[0]} thành phần).")

    ubm = speaker_ubm.load_ubm(out, force=True)
    if ubm is None:
        print(f"LỖI: không nạp lại được UBM ({speaker_ubm.ubm_error()})")
        return 1
    print(
        f"Kiểm tra nạp UBM: {ubm.n_components} thành phần × {ubm.dim} chiều, "
        f"version={ubm.version}, feature_version={ubm.feature_version}."
    )

    report = out.with_suffix(".json")
    report.write_text(
        json.dumps(
            {
                "seconds": round(time.time() - started, 1),
                "components": int(means.shape[0]),
                "dim": int(means.shape[1]),
                "frames": int(frames.shape[0]),
                "files": meta,
                "background_dirs": [str(p.relative_to(ROOT)) for p in BACKGROUND_DIRS],
                "excluded": list(EXCLUDE_PATTERNS),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Báo cáo huấn luyện: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
