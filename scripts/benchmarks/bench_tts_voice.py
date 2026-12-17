

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import re
import subprocess
import sys
import time
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

TEST_SENTENCES = [
    "Chào bạn! Berry ở đây nè. Hôm nay bạn thế nào rồi? "
    "Mình có thể trò chuyện với bạn một chút không?",
    "Mình vừa kiểm tra lịch hôm nay rồi. Bạn có một buổi học lúc bảy giờ ba mươi nhé. "
    "Đừng quên chuẩn bị trước khi đi.",
    "Không sao đâu. Bạn cứ từ từ giải quyết nhé. Nếu cần, mình vẫn ở đây để nghe bạn kể.",
]

SHORT_SCAN_SENTENCE = "Xin chào, mình là Berry. Hôm nay bạn thế nào rồi?"


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def working_set_bytes() -> int | None:
    if os.name != "nt":
        return None
    try:
        out = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                f"(Get-Process -Id {os.getpid()}).WorkingSet64",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode == 0 and out.stdout.strip():
            return int(out.stdout.strip())
    except Exception:
        pass
    try:
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            handle, ctypes.byref(counters), counters.cb
        )
        if ok:
            return int(counters.WorkingSetSize)
    except Exception:
        pass
    return None


def gpu_mem_mib() -> int | None:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode != 0:
            return None
        first = out.stdout.strip().splitlines()[0].strip()
        return int(float(first))
    except Exception:
        return None


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wav:
        sr = wav.getframerate()
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        raw = wav.readframes(wav.getnframes())
    if width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported sample width: {width}")
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, sr


def estimate_f0(x: np.ndarray, sr: int) -> tuple[float | None, float | None, float]:
    """Autocorrelation F0 estimate over voiced 40 ms frames."""
    frame = max(1, int(0.04 * sr))
    hop = max(1, int(0.01 * sr))
    f0s: list[float] = []
    total = 0
    min_lag = max(1, int(sr / 400))
    max_lag = max(min_lag + 1, int(sr / 70))
    for start in range(0, max(0, len(x) - frame), hop):
        seg = x[start : start + frame]
        total += 1
        seg = seg - seg.mean()
        rms = float(np.sqrt(np.mean(seg * seg)))
        if rms < 0.008:
            continue
        n = len(seg)
        spec = np.fft.rfft(seg, n=2 * n)
        ac = np.fft.irfft(spec * np.conj(spec))[:n]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        if max_lag >= len(ac):
            continue
        region = ac[min_lag:max_lag]
        lag = min_lag + int(np.argmax(region))
        if ac[lag] >= 0.30:
            f0s.append(sr / lag)
    if not f0s:
        return None, None, 0.0
    arr = np.asarray(f0s, dtype=np.float64)
    return float(np.median(arr)), float(np.std(arr)), len(f0s) / max(1, total)


def spectral_centroid(x: np.ndarray, sr: int) -> float | None:
    if len(x) == 0:
        return None
    mag = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    denom = float(mag.sum())
    if denom <= 0:
        return None
    return float((mag * freqs).sum() / denom)


def audio_metrics(x: np.ndarray, sr: int) -> dict[str, Any]:
    duration = len(x) / sr if sr else 0.0
    rms = float(np.sqrt(np.mean(x * x))) if len(x) else 0.0
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    frame = max(1, int(0.02 * sr))
    frames = [x[i : i + frame] for i in range(0, max(0, len(x) - frame), frame)]
    frame_rms = np.asarray(
        [float(np.sqrt(np.mean(f * f))) for f in frames] or [0.0]
    )
    threshold = max(0.004, float(frame_rms.max()) * 0.06)
    silence = float((frame_rms < threshold).mean())
    f0_med, f0_std, voiced = estimate_f0(x, sr)
    return {
        "duration_s": round(duration, 3),
        "rms_dbfs": round(20 * math.log10(rms + 1e-9), 2),
        "peak_dbfs": round(20 * math.log10(peak + 1e-9), 2),
        "clipping_ratio": round(float((np.abs(x) >= 0.999).mean()), 6),
        "silence_ratio": round(silence, 4),
        "centroid_hz": round(spectral_centroid(x, sr) or 0.0, 1),
        "f0_median_hz": round(f0_med, 1) if f0_med else None,
        "f0_std_hz": round(f0_std, 1) if f0_std else None,
        "voiced_ratio": round(voiced, 4),
    }


def load_voice(model: Path, config: Path | None):
    from piper import PiperVoice  # pyright: ignore[reportMissingImports]

    return PiperVoice.load(
        str(model), config_path=str(config) if config else None, use_cuda=False
    )


def synth(
    voice,
    text: str,
    out_path: Path,
    speaker_id: int | None,
    length_scale: float | None,
    noise_scale: float | None,
    noise_w_scale: float | None,
    volume: float,
) -> dict[str, Any]:
    from piper import SynthesisConfig  # pyright: ignore[reportMissingImports]

    syn = SynthesisConfig(
        speaker_id=speaker_id,
        length_scale=length_scale,
        noise_scale=noise_scale,
        noise_w_scale=noise_w_scale,
        normalize_audio=True,
        volume=volume,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with wave.open(str(out_path), "wb") as wav_file:
        voice.synthesize_wav(text, wav_file, syn_config=syn)
    synth_s = time.perf_counter() - t0
    data, sr = read_wav(out_path)
    metrics = audio_metrics(data, sr)
    metrics["synth_s"] = round(synth_s, 3)
    metrics["rtf"] = (
        round(synth_s / metrics["duration_s"], 4)
        if metrics["duration_s"]
        else None
    )
    metrics["sample_rate"] = sr
    metrics["bytes"] = out_path.stat().st_size
    metrics["text"] = text
    return metrics


def speaker_ids(model: Path, config: Path | None) -> list[int]:
    if config and config.is_file():
        meta = json.loads(config.read_text(encoding="utf-8"))
        mapping = meta.get("speaker_id_map") or {}
        if mapping:
            return sorted({int(v) for v in mapping.values()})
        n = int(meta.get("num_speakers") or 1)
        return list(range(n))
    return [0]


def run_scan(args, voice) -> dict[str, Any]:
    ids = speaker_ids(args.model, args.config)
    rows = []
    t0 = time.perf_counter()
    for sid in ids:
        out = args.out_dir / f"scan_speaker_{sid:03d}.wav"
        try:
            row = synth(
                voice,
                SHORT_SCAN_SENTENCE,
                out,
                sid,
                args.length_scale,
                args.noise_scale,
                args.noise_w_scale,
                args.volume,
            )
            row["speaker_id"] = sid
            rows.append(row)
            print(
                f"speaker {sid:03d}  f0={row['f0_median_hz']}  "
                f"centroid={row['centroid_hz']}  dur={row['duration_s']}s  "
                f"synth={row['synth_s']}s"
            )
        except Exception as exc:
            print(f"speaker {sid:03d} FAILED: {exc}")
    return {
        "mode": "scan",
        "model": str(args.model),
        "config": str(args.config) if args.config else None,
        "speakers": rows,
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }


def run_full(args, voice, load_s: float, ram_before: int | None, vram_before: int | None) -> dict[str, Any]:
    results = []
    wall0 = time.perf_counter()
    cpu0 = time.process_time()
    for index, text in enumerate(TEST_SENTENCES, 1):
        out = args.out_dir / f"sentence_{index}.wav"
        row = synth(
            voice,
            text,
            out,
            args.speaker_id,
            args.length_scale,
            args.noise_scale,
            args.noise_w_scale,
            args.volume,
        )
        row["sentence"] = index
        results.append(row)
        print(
            f"sentence {index}: dur={row['duration_s']}s synth={row['synth_s']}s "
            f"rtf={row['rtf']} f0={row['f0_median_hz']} centroid={row['centroid_hz']}"
        )
    wall = time.perf_counter() - wall0
    cpu = time.process_time() - cpu0
    ram_after = working_set_bytes()
    vram_after = gpu_mem_mib()
    durations = [r["duration_s"] for r in results]
    synth_times = [r["synth_s"] for r in results]
    f0s = [r["f0_median_hz"] for r in results if r["f0_median_hz"]]
    return {
        "mode": "full",
        "model": str(args.model),
        "config": str(args.config) if args.config else None,
        "model_bytes": args.model.stat().st_size,
        "speaker_id": args.speaker_id,
        "load_s": round(load_s, 3),
        "sentences": results,
        "summary": {
            "total_audio_s": round(sum(durations), 3),
            "total_synth_s": round(sum(synth_times), 3),
            "mean_rtf": round(
                float(np.mean([r["rtf"] for r in results if r["rtf"]])), 4
            ),
            "mean_f0_hz": round(float(np.mean(f0s)), 1) if f0s else None,
            "mean_centroid_hz": round(
                float(np.mean([r["centroid_hz"] for r in results])), 1
            ),
            "wall_s": round(wall, 3),
            "cpu_s": round(cpu, 3),
            "cpu_percent_of_one_core": round(cpu / wall * 100, 1) if wall else None,
            "ram_before_mib": round(ram_before / 1048576, 1) if ram_before else None,
            "ram_after_mib": round(ram_after / 1048576, 1) if ram_after else None,
            "ram_delta_mib": (
                round((ram_after - ram_before) / 1048576, 1)
                if ram_before and ram_after
                else None
            ),
            "vram_before_mib": vram_before,
            "vram_after_mib": vram_after,
            "vram_delta_mib": (
                vram_after - vram_before
                if vram_before is not None and vram_after is not None
                else None
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark a Piper voice for Berry")
    parser.add_argument("--model", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--speaker-id", type=int, default=None)
    parser.add_argument("--scan-speakers", action="store_true")
    parser.add_argument("--length-scale", type=float, default=None)
    parser.add_argument("--noise-scale", type=float, default=None)
    parser.add_argument("--noise-w-scale", type=float, default=None)
    parser.add_argument("--volume", type=float, default=1.0)
    args = parser.parse_args()
    args.model = Path(args.model)
    args.config = Path(args.config) if args.config else None
    if args.config is None:
        candidate = Path(str(args.model) + ".json")
        if candidate.is_file():
            args.config = candidate
    args.out_dir = Path(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ram_before = working_set_bytes()
    vram_before = gpu_mem_mib()
    t0 = time.perf_counter()
    voice = load_voice(args.model, args.config)
    load_s = time.perf_counter() - t0
    ram_loaded = working_set_bytes()
    print(
        f"loaded {args.model.name} in {load_s:.3f}s  "
        f"ram={ram_loaded/1048576:.1f}MiB  vram={vram_before}MiB"
    )

    if args.scan_speakers:
        result = run_scan(args, voice)
        result["load_s"] = round(load_s, 3)
        result["ram_before_mib"] = round(ram_before / 1048576, 1) if ram_before else None
        result["ram_after_load_mib"] = round(ram_loaded / 1048576, 1) if ram_loaded else None
    else:
        result = run_full(args, voice, load_s, ram_before, vram_before)

    json_out = Path(args.json_out) if args.json_out else args.out_dir / "benchmark.json"
    json_out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"wrote {json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
