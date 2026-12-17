"""Benchmark C: Piper TTS, Faster-Whisper STT, Vosk, VAD, and Speaker Recognition.

Measures:
- Model load time, RAM before/after load, CPU during synthesis/transcription,
  synthesis/transcription duration, RTF, resource unload (RAM after unload + gc).
- cProfile breakdown of Piper TTS (ONNX vs WSOLA pitch shift vs LipSync)
  and Faster-Whisper STT + VAD + Speaker Recognition.
"""

from __future__ import annotations

import cProfile
import gc
import json
import os
import pstats
import shutil
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import win_metrics

ISOLATED_DIR = win_metrics.create_isolated_data_dir(ROOT)
os.environ["BERRY_DATA_DIR"] = str(ISOLATED_DIR)

TEST_SENTENCES = [
    ("short", "Chào bạn, mình là Berry nè!"),
    ("medium", "Hôm nay thời tiết khá mát mẻ, bạn nhớ uống đủ nước và nghỉ ngơi nhé."),
    (
        "long",
        "Mình đã kiểm tra lịch hôm nay cho bạn rồi. Buổi chiều có một buổi họp quan trọng lúc ba giờ, "
        "nên bạn tranh thủ hoàn thành công việc trước đó để khỏi bị vội nhé.",
    ),
]


def _format_pstats(prof: cProfile.Profile, sort_by: str, limit: int = 15) -> list[dict]:
    ps = pstats.Stats(prof)
    ps.sort_stats(sort_by)
    rows = []
    for func in ps.fcn_list[:limit]:
        cc, nc, tt, ct, _ = ps.stats[func]
        filename, lineno, funcname = func
        try:
            rel = str(Path(filename).resolve().relative_to(ROOT))
        except Exception:
            rel = filename
        rows.append(
            {
                "file": rel,
                "line": lineno,
                "func": funcname,
                "ncalls": nc,
                "tottime_ms": round(tt * 1000.0, 3),
                "cumtime_ms": round(ct * 1000.0, 3),
            }
        )
    return rows


def _resample_wav_to_16k_pcm(wav_path: Path) -> tuple[bytes, float]:
    """Read WAV and resample to 16kHz mono int16 PCM for STT testing."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        n = wf.getnframes()
        raw = wf.readframes(n)
    pcm = np.frombuffer(raw, dtype=np.int16)
    if ch > 1:
        pcm = pcm.reshape(-1, ch)[:, 0]
    dur_s = len(pcm) / float(sr)
    if sr != 16000:
        x_old = np.linspace(0.0, 1.0, len(pcm), endpoint=False)
        new_len = int(round(dur_s * 16000))
        x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
        pcm = np.interp(x_new, x_old, pcm.astype(np.float32)).astype(np.int16)
    return pcm.tobytes(), dur_s


def main() -> None:
    from core import config, lip_sync, speech_model, tts, vad

    report: dict[str, object] = {
        "benchmark": "C_tts_and_stt",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "vram_before": win_metrics.get_nvidia_vram(),
    }

    print("=== 1. PIPER TTS BENCHMARK ===", flush=True)
    gc.collect()
    mem_before_piper = win_metrics.get_process_memory_mb()
    cpu_load = win_metrics.CpuMeter()
    t0 = time.perf_counter()
    voice = tts._get_piper_voice()
    t_piper_load = time.perf_counter() - t0
    cpu_load_s = cpu_load.sample()
    mem_after_piper_load = win_metrics.get_process_memory_mb()
    print(
        f"  Piper load: {t_piper_load*1000:.1f}ms | RSS {mem_before_piper['rss_mb']} -> {mem_after_piper_load['rss_mb']} MB "
        f"(+{mem_after_piper_load['rss_mb'] - mem_before_piper['rss_mb']:.2f} MB)",
        flush=True,
    )

    syn_cfg, pause_ms, pitch_semi = tts._synthesis_config("vui")
    tts_runs = []
    generated_wavs: list[tuple[str, str, Path]] = []

    prof_tts = cProfile.Profile()
    for label, text in TEST_SENTENCES:
        wav_path = ISOLATED_DIR / "voice" / f"bench_{label}.wav"
        cpu_m = win_metrics.CpuMeter()

        t_onnx0 = time.perf_counter()
        if label == "medium":
            prof_tts.enable()
        with wave.open(str(wav_path), "wb") as wf:
            voice.synthesize_wav(text, wf, syn_config=syn_cfg)
        t_onnx1 = time.perf_counter()

        t_pitch0 = time.perf_counter()
        pitch_applied = tts._apply_pitch_shift_wav(wav_path, pitch_semi)
        t_pitch1 = time.perf_counter()

        t_lip0 = time.perf_counter()
        lp = lip_sync.LipSyncEnvelopePlayer.from_wav(wav_path)
        t_lip1 = time.perf_counter()
        if label == "medium":
            prof_tts.disable()

        c_stat = cpu_m.sample()
        with wave.open(str(wav_path), "rb") as wf:
            audio_dur = wf.getnframes() / float(wf.getframerate())

        total_ms = (t_lip1 - t_onnx0) * 1000.0
        row = {
            "label": label,
            "chars": len(text),
            "audio_duration_s": round(audio_dur, 3),
            "onnx_synth_ms": round((t_onnx1 - t_onnx0) * 1000.0, 2),
            "wsola_pitch_shift_ms": round((t_pitch1 - t_pitch0) * 1000.0, 2),
            "pitch_semitones": pitch_semi,
            "pitch_applied": pitch_applied,
            "lipsync_env_ms": round((t_lip1 - t_lip0) * 1000.0, 2),
            "total_synth_ms": round(total_ms, 2),
            "rtf": round((total_ms / 1000.0) / max(0.01, audio_dur), 3),
            "cpu_pct_1core": c_stat["cpu_pct_1core"],
            "cpu_pct_total": c_stat["cpu_pct_total"],
            "rss_mb": win_metrics.get_process_memory_mb()["rss_mb"],
        }
        tts_runs.append(row)
        generated_wavs.append((label, text, wav_path))
        print(
            f"  [TTS {label}] audio={audio_dur:.2f}s | onnx={row['onnx_synth_ms']}ms | "
            f"wsola={row['wsola_pitch_shift_ms']}ms | lipsync={row['lipsync_env_ms']}ms | "
            f"total={row['total_synth_ms']}ms | RTF={row['rtf']} | CPU1={row['cpu_pct_1core']}%",
            flush=True,
        )

    mem_before_piper_unload = win_metrics.get_process_memory_mb()
    del voice
    unloaded = tts.unload_piper_voice(force=True)
    gc.collect()
    mem_after_piper_unload = win_metrics.get_process_memory_mb()
    print(
        f"  Piper unload={unloaded} | RSS {mem_before_piper_unload['rss_mb']} -> {mem_after_piper_unload['rss_mb']} MB "
        f"(freed {mem_before_piper_unload['rss_mb'] - mem_after_piper_unload['rss_mb']:.2f} MB)",
        flush=True,
    )

    report["piper_tts"] = {
        "model": str(config.PIPER_MODEL.name),
        "cpu_threads": config.PIPER_CPU_THREADS,
        "load_ms": round(t_piper_load * 1000.0, 2),
        "load_cpu": cpu_load_s,
        "mem_before_load_mb": mem_before_piper,
        "mem_after_load_mb": mem_after_piper_load,
        "mem_load_delta_rss_mb": round(mem_after_piper_load["rss_mb"] - mem_before_piper["rss_mb"], 2),
        "mem_before_unload_mb": mem_before_piper_unload,
        "mem_after_unload_mb": mem_after_piper_unload,
        "mem_freed_rss_mb": round(mem_before_piper_unload["rss_mb"] - mem_after_piper_unload["rss_mb"], 2),
        "unloaded": unloaded,
        "runs": tts_runs,
        "cprofile_medium_top15": _format_pstats(prof_tts, "tottime", 15),
    }

    print("\n=== 2. FASTER-WHISPER STT BENCHMARK ===", flush=True)
    _avail = speech_model.whisper_available()
    print(f"  whisper_available() = {_avail}", flush=True)
    gc.collect()
    mem_before_whisper = win_metrics.get_process_memory_mb()
    cpu_wload = win_metrics.CpuMeter()
    t0 = time.perf_counter()
    w_model = speech_model.get_whisper_model()
    t_whisper_load = time.perf_counter() - t0
    cpu_wload_s = cpu_wload.sample()
    mem_after_whisper_load = win_metrics.get_process_memory_mb()
    print(
        f"  Whisper load: {t_whisper_load*1000:.1f}ms | RSS {mem_before_whisper['rss_mb']} -> {mem_after_whisper_load['rss_mb']} MB "
        f"(+{mem_after_whisper_load['rss_mb'] - mem_before_whisper['rss_mb']:.2f} MB)",
        flush=True,
    )

    stt_runs = []
    wake_wav = ROOT / "models" / "wake" / "berry_oi_vais1000.wav"
    stt_inputs = []
    if wake_wav.exists():
        stt_inputs.append(("wake_sample", "Berry ơi", wake_wav))
    stt_inputs.extend(generated_wavs)

    prof_stt = cProfile.Profile()
    for label, ref_text, wav_path in stt_inputs:
        pcm_16k, audio_dur = _resample_wav_to_16k_pcm(wav_path)
        cpu_m = win_metrics.CpuMeter()
        t_pre0 = time.perf_counter()
        audio_f32 = speech_model.preprocess_pcm_for_stt(pcm_16k, 16000)
        t_pre1 = time.perf_counter()

        if label == "medium":
            prof_stt.enable()
        t_tr0 = time.perf_counter()
        transcript = speech_model.transcribe_pcm_whisper(pcm_16k, 16000)
        t_tr1 = time.perf_counter()
        if label == "medium":
            prof_stt.disable()

        c_stat = cpu_m.sample()
        tr_ms = (t_tr1 - t_tr0) * 1000.0
        row = {
            "label": label,
            "audio_duration_s": round(audio_dur, 3),
            "preprocess_ms": round((t_pre1 - t_pre0) * 1000.0, 2),
            "transcribe_ms": round(tr_ms, 2),
            "rtf": round((tr_ms / 1000.0) / max(0.01, audio_dur), 3),
            "transcript": transcript,
            "cpu_pct_1core": c_stat["cpu_pct_1core"],
            "cpu_pct_total": c_stat["cpu_pct_total"],
            "rss_mb": win_metrics.get_process_memory_mb()["rss_mb"],
        }
        stt_runs.append(row)
        print(
            f"  [STT {label}] audio={audio_dur:.2f}s | pre={row['preprocess_ms']}ms | "
            f"transcribe={row['transcribe_ms']}ms | RTF={row['rtf']} | CPU1={row['cpu_pct_1core']}% | "
            f"text='{transcript[:50]}'",
            flush=True,
        )

    mem_before_whisper_unload = win_metrics.get_process_memory_mb()
    del w_model
    w_unloaded = speech_model.unload_whisper_model(force=True)
    gc.collect()
    mem_after_whisper_unload = win_metrics.get_process_memory_mb()
    print(
        f"  Whisper unload={w_unloaded} | RSS {mem_before_whisper_unload['rss_mb']} -> {mem_after_whisper_unload['rss_mb']} MB "
        f"(freed {mem_before_whisper_unload['rss_mb'] - mem_after_whisper_unload['rss_mb']:.2f} MB)",
        flush=True,
    )

    report["faster_whisper_stt"] = {
        "model": config.STT_WHISPER_MODEL,
        "cpu_threads": config.STT_WHISPER_CPU_THREADS,
        "beam_size": config.STT_WHISPER_BEAM_SIZE,
        "load_ms": round(t_whisper_load * 1000.0, 2),
        "load_cpu": cpu_wload_s,
        "mem_before_load_mb": mem_before_whisper,
        "mem_after_load_mb": mem_after_whisper_load,
        "mem_load_delta_rss_mb": round(mem_after_whisper_load["rss_mb"] - mem_before_whisper["rss_mb"], 2),
        "mem_before_unload_mb": mem_before_whisper_unload,
        "mem_after_unload_mb": mem_after_whisper_unload,
        "mem_freed_rss_mb": round(mem_before_whisper_unload["rss_mb"] - mem_after_whisper_unload["rss_mb"], 2),
        "unloaded": w_unloaded,
        "runs": stt_runs,
        "cprofile_medium_top15": _format_pstats(prof_stt, "tottime", 15),
    }

    print("\n=== 3. VAD FRAME PROCESSING BENCHMARK ===", flush=True)
    pcm_med, dur_med = _resample_wav_to_16k_pcm(generated_wavs[1][2])
    samples_med = np.frombuffer(pcm_med, dtype=np.int16)
    frame_samples = vad.FRAME_SAMPLES
    frames = [samples_med[i : i + frame_samples] for i in range(0, len(samples_med) - frame_samples + 1, frame_samples)]
    t_v0 = time.perf_counter()
    for _ in range(20):
        for fr in frames:
            vad.is_human_voice_frame(fr, threshold_db=-48.0)
    t_v1 = time.perf_counter()
    total_frames = len(frames) * 20
    report["vad_processing"] = {
        "frame_samples": frame_samples,
        "frames_tested": total_frames,
        "total_ms": round((t_v1 - t_v0) * 1000.0, 3),
        "us_per_frame": round(((t_v1 - t_v0) * 1e6) / max(1, total_frames), 2),
        "est_cpu_pct_1core_realtime": round((((t_v1 - t_v0) / max(1, total_frames)) / 0.030) * 100.0, 2),
    }
    print(
        f"  VAD is_human_voice_frame: {total_frames} frames in {(t_v1-t_v0)*1000:.2f}ms "
        f"({report['vad_processing']['us_per_frame']} us/frame, ~{report['vad_processing']['est_cpu_pct_1core_realtime']}% of 1 core realtime)",
        flush=True,
    )

    print("\n=== 4. VOSK MODEL LOAD (WAKE WORD) ===", flush=True)
    if speech_model.vosk_available():
        gc.collect()
        mem_bv = win_metrics.get_process_memory_mb()
        t0 = time.perf_counter()
        _v = speech_model.get_model()
        t_vload = time.perf_counter() - t0
        mem_av = win_metrics.get_process_memory_mb()
        report["vosk_wake"] = {
            "load_ms": round(t_vload * 1000.0, 2),
            "mem_before_mb": mem_bv,
            "mem_after_mb": mem_av,
            "mem_delta_rss_mb": round(mem_av["rss_mb"] - mem_bv["rss_mb"], 2),
            "has_unload_api": hasattr(speech_model, "unload_vosk_model"),
        }
        print(
            f"  Vosk load: {t_vload*1000:.1f}ms | RSS +{report['vosk_wake']['mem_delta_rss_mb']} MB | "
            f"has_unload_api={report['vosk_wake']['has_unload_api']}",
            flush=True,
        )

    report["vram_after"] = win_metrics.get_nvidia_vram()

    out_path = RESULTS_DIR / "bench_c_tts_stt.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Done] Saved to {out_path}", flush=True)

    try:
        shutil.rmtree(ISOLATED_DIR, ignore_errors=True)
    except Exception:
        pass


if __name__ == "__main__":
    main()
