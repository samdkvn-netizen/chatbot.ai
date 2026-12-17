"""Phase 3 Before/After Benchmark: Piper TTS, Faster-Whisper/Vosk, Camera, & Stability.

Measures all 14 required metrics identically before and after Phase 3 optimization,
separating Berry process RAM/CPU from Ollama process RAM and system VRAM.
Uses isolated BERRY_DATA_DIR (never touches production data/).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import threading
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


def _get_ollama_ram_mb() -> float:
    """Query Ollama processes' total WorkingSet (RAM) via PowerShell/tasklist."""
    try:
        out = subprocess.check_output(
            ["tasklist", "/FI", "IMAGENAME eq ollama*", "/FO", "CSV", "/NH"],
            text=True,
            timeout=5,
        )
        total_kb = 0
        for line in out.splitlines():
            line = line.strip()
            if not line or "INFO:" in line:
                continue
            parts = [p.strip('"') for p in line.split('","')]
            if len(parts) >= 5:
                mem_str = parts[4].replace(",", "").replace(" K", "").replace(" KB", "").strip()
                if mem_str.isdigit():
                    total_kb += int(mem_str)
        return round(total_kb / 1024.0, 2)
    except Exception:
        return 0.0


class _FakeVideoCapture:
    """Deterministic mock VideoCapture for camera start/stop/frame lifecycle benchmark
    when no physical webcam is attached."""

    def __init__(self, frame: np.ndarray) -> None:
        self._frame = frame
        self._open = True

    def isOpened(self) -> bool:
        return self._open

    def set(self, prop, val) -> bool:
        return True

    def read(self):
        if not self._open:
            return False, None
        return True, self._frame

    def release(self) -> None:
        self._open = False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True, choices=["before", "after"])
    args = parser.parse_args()

    isolated_dir = win_metrics.create_isolated_data_dir(ROOT)
    os.environ["BERRY_DATA_DIR"] = str(isolated_dir)
    os.environ["BERRY_PROACTIVE_ENABLED"] = "0"

    from PySide6.QtWidgets import QApplication
    import berry_app
    from core import camera_perception, config, speech_model, tts
    from core.voice_engine import VoiceEngine

    qt_app = QApplication.instance() or QApplication(["phase3_bench"])
    ollama_ram_mb = _get_ollama_ram_mb()
    vram_start = win_metrics.get_nvidia_vram()
    ollama_ps = win_metrics.get_ollama_ps()

    cfg = berry_app.load_json(config.CONFIG_PATH, {})
    cfg["voice_enabled"] = True
    cfg["proactive_enabled"] = False
    cfg["camera_enabled"] = False
    hist = berry_app.load_json(config.HISTORY_PATH, [])

    window = berry_app.BerryWindow(cfg, hist)
    window._no_persist = True
    window.show()
    qt_app.processEvents()

    mem_startup = win_metrics.get_process_memory_mb()
    timers_startup = win_metrics.list_active_qtimers(window)
    active_timers_startup = sum(1 for t in timers_startup if t["active"])
    threads_startup_py = threading.active_count()
    threads_startup_os = win_metrics.get_os_thread_count()
    print(
        f"[{args.tag}] Startup: Berry RSS={mem_startup['rss_mb']}MB | Ollama RAM={ollama_ram_mb}MB | "
        f"VRAM={vram_start.get('vram_used_mib')}MiB | Th(py/os)={threads_startup_py}/{threads_startup_os} | "
        f"ActiveQTimers={active_timers_startup}",
        flush=True,
    )

    idle_cpu_meter = win_metrics.CpuMeter()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 10.0:
        qt_app.processEvents()
        time.sleep(0.005)
    idle_cpu = idle_cpu_meter.sample()
    mem_idle = win_metrics.get_process_memory_mb()
    piper_loaded_idle = tts.is_piper_loaded()
    print(
        f"[{args.tag}] Idle 10s: Berry RSS={mem_idle['rss_mb']}MB | CPU1={idle_cpu['cpu_pct_1core']}% "
        f"(sys={idle_cpu['cpu_pct_total']}%) | piper_loaded={piper_loaded_idle}",
        flush=True,
    )

    tts_sentences = [
        "Chào bạn, mình là Berry nè!",
        "Hôm nay thời tiết rất đẹp, bạn nhớ uống nước nhé.",
        "Mình đang kiểm tra tốc độ tổng hợp giọng nói cục bộ.",
        "Mọi thứ chạy hoàn toàn offline trên CPU.",
        "Cảm ơn bạn đã trò chuyện cùng Berry hôm nay!",
    ]
    tts_cpu_meter = win_metrics.CpuMeter()
    tts_times_ms = []
    sample_wav_for_stt: Path | None = None
    for i, s in enumerate(tts_sentences):
        out_wav = isolated_dir / "voice" / f"p3_tts_{i}.wav"
        ts0 = time.perf_counter()
        tts.synthesize_preview(s, emotion="vui", out_path=out_wav)
        tts_times_ms.append((time.perf_counter() - ts0) * 1000.0)
        if i == 1:
            sample_wav_for_stt = out_wav
        else:
            out_wav.unlink(missing_ok=True)
    tts_cpu = tts_cpu_meter.sample()
    mem_after_5_tts = win_metrics.get_process_memory_mb()

    ve = VoiceEngine()
    t_stop_tts0 = time.perf_counter()
    ve.stop()
    tts_stop_ms = (time.perf_counter() - t_stop_tts0) * 1000.0
    ve.shutdown()

    stale_wavs = list(config.VOICE.glob("_piper_*.wav"))

    tts.unload_piper_voice(force=True)
    gc.collect()
    mem_after_tts_unload = win_metrics.get_process_memory_mb()
    print(
        f"[{args.tag}] 5x TTS: avg={sum(tts_times_ms)/len(tts_times_ms):.1f}ms | CPU1={tts_cpu['cpu_pct_1core']}% | "
        f"RSS={mem_after_5_tts['rss_mb']}MB -> unload={mem_after_tts_unload['rss_mb']}MB | stop={tts_stop_ms:.2f}ms",
        flush=True,
    )

    assert sample_wav_for_stt is not None and sample_wav_for_stt.is_file()
    with wave.open(str(sample_wav_for_stt), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16)
    if sr != 16000:
        dur = len(pcm) / float(sr)
        pcm = np.interp(
            np.linspace(0.0, 1.0, int(round(dur * 16000)), endpoint=False),
            np.linspace(0.0, 1.0, len(pcm), endpoint=False),
            pcm.astype(np.float32),
        ).astype(np.int16)
    pcm_bytes = pcm.tobytes()
    sample_wav_for_stt.unlink(missing_ok=True)

    stt_cpu_meter = win_metrics.CpuMeter()
    stt_times_ms = []
    for _ in range(5):
        ts0 = time.perf_counter()
        _txt = speech_model.transcribe_pcm_whisper(pcm_bytes, sample_rate=16000)
        stt_times_ms.append((time.perf_counter() - ts0) * 1000.0)
    stt_cpu = stt_cpu_meter.sample()
    mem_after_5_stt = win_metrics.get_process_memory_mb()

    from core.wake_word import WakeWordWorker

    ww = WakeWordWorker()
    t_stop_stt0 = time.perf_counter()
    ww.stop()
    stt_stop_ms = (time.perf_counter() - t_stop_stt0) * 1000.0

    speech_model.unload_whisper_model(force=True)
    vosk_unload_ok = False
    if speech_model.vosk_available():
        _vm = speech_model.get_model()
        del _vm
        if hasattr(speech_model, "unload_vosk_model"):
            vosk_unload_ok = bool(speech_model.unload_vosk_model(force=True))
    gc.collect()
    mem_after_stt_unload = win_metrics.get_process_memory_mb()
    print(
        f"[{args.tag}] 5x STT: avg={sum(stt_times_ms)/len(stt_times_ms):.1f}ms | CPU1={stt_cpu['cpu_pct_1core']}% | "
        f"RSS={mem_after_5_stt['rss_mb']}MB -> unload={mem_after_stt_unload['rss_mb']}MB | "
        f"vosk_unloaded={vosk_unload_ok} | stop={stt_stop_ms:.2f}ms",
        flush=True,
    )

    camera_perception._ensure_cv()
    synth_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    cam_stop_times_ms = []
    cam_frame_times_ms = []
    for _ in range(5):
        cam = camera_perception.CameraPerception(fps=6.0, process_width=320)
        cam._open_camera = lambda f=synth_frame: _FakeVideoCapture(f)
        cam.start()
        time.sleep(0.25)
        t_c0 = time.perf_counter()
        cam.stop()
        cam_stop_times_ms.append((time.perf_counter() - t_c0) * 1000.0)

    cam_perf = camera_perception.CameraPerception(fps=6.0, process_width=320)
    cam_perf._face = camera_perception.FaceTracker()
    cam_perf._expr = camera_perception.ExpressionEstimator()
    cam_perf._gesture = camera_perception.GestureDetector()
    for _ in range(30):
        tf0 = time.perf_counter()
        cam_perf._process_frame(synth_frame, time.perf_counter())
        cam_frame_times_ms.append((time.perf_counter() - tf0) * 1000.0)
    del cam_perf
    gc.collect()
    mem_after_5_cam = win_metrics.get_process_memory_mb()
    print(
        f"[{args.tag}] 5x Camera (mock cap): stop_avg={sum(cam_stop_times_ms)/len(cam_stop_times_ms):.2f}ms | "
        f"frame_avg={sum(cam_frame_times_ms)/len(cam_frame_times_ms):.2f}ms | RSS={mem_after_5_cam['rss_mb']}MB",
        flush=True,
    )

    timers_end = win_metrics.list_active_qtimers(window)
    active_timers_end = sum(1 for t in timers_end if t["active"])
    threads_end_py = threading.active_count()
    threads_end_os = win_metrics.get_os_thread_count()
    vram_end = win_metrics.get_nvidia_vram()

    t_close0 = time.perf_counter()
    window.close()
    qt_app.processEvents()
    close_ms = (time.perf_counter() - t_close0) * 1000.0
    threads_after_close_py = threading.active_count()

    report = {
        "tag": args.tag,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "camera_physical_available": False,
        "ollama_ram_mb": ollama_ram_mb,
        "ollama_ps": ollama_ps,
        "vram_start": vram_start,
        "vram_end": vram_end,
        "berry_mem_startup_mb": mem_startup,
        "berry_mem_idle_10s_mb": mem_idle,
        "piper_loaded_during_idle": piper_loaded_idle,
        "berry_cpu_idle_10s": idle_cpu,
        "tts_5x": {
            "avg_ms": round(sum(tts_times_ms) / len(tts_times_ms), 2),
            "cpu": tts_cpu,
            "mem_after_5x_mb": mem_after_5_tts,
            "mem_after_unload_mb": mem_after_tts_unload,
            "stop_ms": round(tts_stop_ms, 3),
            "stale_wav_count": len(stale_wavs),
        },
        "stt_5x": {
            "avg_ms": round(sum(stt_times_ms) / len(stt_times_ms), 2),
            "cpu": stt_cpu,
            "mem_after_5x_mb": mem_after_5_stt,
            "mem_after_unload_mb": mem_after_stt_unload,
            "vosk_unloaded": vosk_unload_ok,
            "stop_ms": round(stt_stop_ms, 3),
        },
        "camera_5x_mock": {
            "stop_avg_ms": round(sum(cam_stop_times_ms) / len(cam_stop_times_ms), 2),
            "frame_avg_ms": round(sum(cam_frame_times_ms) / len(cam_frame_times_ms), 2),
            "mem_after_5x_mb": mem_after_5_cam,
        },
        "threads_and_timers": {
            "startup_py_threads": threads_startup_py,
            "startup_os_threads": threads_startup_os,
            "end_py_threads": threads_end_py,
            "end_os_threads": threads_end_os,
            "after_close_py_threads": threads_after_close_py,
            "active_qtimers_startup": active_timers_startup,
            "active_qtimers_end": active_timers_end,
            "close_ms": round(close_ms, 2),
        },
    }

    out_path = RESULTS_DIR / f"bench_phase3_{args.tag}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Done] Saved {out_path}", flush=True)
    shutil.rmtree(isolated_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
