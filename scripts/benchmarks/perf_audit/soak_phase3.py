"""Phase 3 Long-Running Soak Test for Berry AI.

Default configuration supports full 30-60 minute soak (--idle1-s 300 --idle2-s 300 --cycles 3),
and can also be parameterized for shorter validation runs (reporting exact actual duration).

Tracks periodically:
- Berry RAM RSS & Private Bytes (distinguishing active vs allocator-retained vs growing)
- Berry CPU (% 1-core & % total)
- Python threads & OS threads
- Active QTimers
- Piper / Whisper / Vosk / Camera states
- Stale _piper_*.wav count
- Ollama /api/ps & system VRAM
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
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

SOAK_PROMPTS = [
    "Chào Berry, hôm nay thế nào rồi?",
    "Mình thích uống trà đào cam sả vào buổi chiều.",
    "Gợi ý nhanh 1 mẹo tập trung làm việc đi.",
    "Bạn còn nhớ mình thích uống gì không?",
]

SOAK_TTS = [
    "Chào bạn, mình luôn sẵn sàng trò chuyện nè!",
    "Hôm nay trời mát mẻ, bạn nhớ nghỉ ngơi chút nhé.",
    "Cảm ơn bạn đã chia sẻ với Berry nha!",
]


class _MockCap:
    def __init__(self, frame: np.ndarray) -> None:
        self._frame = frame
        self._open = True

    def isOpened(self) -> bool:
        return self._open

    def set(self, prop, val) -> bool:
        return True

    def read(self):
        return (True, self._frame) if self._open else (False, None)

    def release(self) -> None:
        self._open = False


def _snapshot(label: str, window, cpu_sample: dict | None, t0: float) -> dict:
    from core import config, speech_model, tts

    mem = win_metrics.get_process_memory_mb()
    timers = win_metrics.list_active_qtimers(window) if window is not None else []
    active_timers = sum(1 for t in timers if t["active"])
    stale_wavs = len(list(config.VOICE.glob("_piper_*.wav"))) if config.VOICE.is_dir() else 0
    return {
        "t_s": round(time.perf_counter() - t0, 1),
        "stage": label,
        "berry_rss_mb": mem["rss_mb"],
        "berry_private_mb": mem["private_mb"],
        "berry_peak_rss_mb": mem["peak_rss_mb"],
        "cpu_pct_1core": cpu_sample["cpu_pct_1core"] if cpu_sample else None,
        "cpu_pct_total": cpu_sample["cpu_pct_total"] if cpu_sample else None,
        "py_threads": threading.active_count(),
        "os_threads": win_metrics.get_os_thread_count(),
        "active_qtimers": active_timers,
        "piper_loaded": tts.is_piper_loaded(),
        "whisper_loaded": speech_model.is_whisper_loaded(),
        "vosk_loaded": speech_model.is_vosk_loaded(),
        "camera_running": bool(getattr(window, "_camera", None) and window._camera.running) if window else False,
        "stale_wav_files": stale_wavs,
        "vram": win_metrics.get_nvidia_vram(),
        "ollama_ps": win_metrics.get_ollama_ps(),
    }


def _idle_wait(qt_app, seconds: float, label: str, window, timeline: list, t0: float, sample_every: float = 30.0) -> None:
    meter = win_metrics.CpuMeter()
    start = time.perf_counter()
    next_s = start + sample_every
    while True:
        qt_app.processEvents()
        now = time.perf_counter()
        if now >= next_s or (now - start) >= seconds:
            cs = meter.sample()
            snap = _snapshot(label, window, cs, t0)
            timeline.append(snap)
            print(
                f"  [t={snap['t_s']:6.1f}s | {label}] RSS={snap['berry_rss_mb']}MB Priv={snap['berry_private_mb']}MB "
                f"CPU1={snap['cpu_pct_1core']}% Th(py/os)={snap['py_threads']}/{snap['os_threads']} "
                f"QTimers={snap['active_qtimers']} Piper={snap['piper_loaded']} Whisper={snap['whisper_loaded']} "
                f"Vosk={snap['vosk_loaded']} WAVs={snap['stale_wav_files']}",
                flush=True,
            )
            next_s += sample_every
        if (now - start) >= seconds:
            break
        time.sleep(0.005)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cycles", type=int, default=2, help="Number of full active+idle cycles")
    parser.add_argument("--idle1-s", type=float, default=60.0, help="Initial idle seconds (default 60s; use 300s for 30m soak)")
    parser.add_argument("--idle2-s", type=float, default=90.0, help="Post-cycle idle seconds (default 90s; use 300-600s for 30-60m soak)")
    parser.add_argument("--sample-s", type=float, default=30.0, help="Sampling interval during idle")
    args = parser.parse_args()

    isolated_dir = win_metrics.create_isolated_data_dir(ROOT)
    os.environ["BERRY_DATA_DIR"] = str(isolated_dir)
    os.environ["BERRY_PROACTIVE_ENABLED"] = "0"

    from PySide6.QtWidgets import QApplication
    import berry_app
    from core import camera_perception, config, speech_model, tts

    qt_app = QApplication.instance() or QApplication(["berry_soak"])
    t0 = time.perf_counter()
    timeline: list[dict] = []

    cfg = berry_app.load_json(config.CONFIG_PATH, {})
    cfg["voice_enabled"] = False
    cfg["proactive_enabled"] = False
    cfg["camera_enabled"] = False
    hist = berry_app.load_json(config.HISTORY_PATH, [])

    window = berry_app.BerryWindow(cfg, hist)
    window._no_persist = False
    window._voice_enabled = False
    window.show()
    window._chat_window.show()
    qt_app.processEvents()

    orig_on_reply = window._on_reply
    reply_flag = {"done": False}

    def wrapped_reply(emo, rep):
        orig_on_reply(emo, rep)
        reply_flag["done"] = True

    window._on_reply = wrapped_reply

    snap_start = _snapshot("startup", window, None, t0)
    timeline.append(snap_start)
    print(f"[Soak] Started | RSS={snap_start['berry_rss_mb']}MB | cycles={args.cycles} idle1={args.idle1_s}s idle2={args.idle2_s}s", flush=True)

    _idle_wait(qt_app, args.idle1_s, "idle_initial", window, timeline, t0, args.sample_s)

    camera_perception._ensure_cv()
    synth_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cycle_summaries: list[dict] = []

    for cycle in range(1, args.cycles + 1):
        print(f"\n=== SOAK CYCLE {cycle}/{args.cycles} ===", flush=True)

        c_meter = win_metrics.CpuMeter()
        for p in SOAK_PROMPTS:
            reply_flag["done"] = False
            window._on_submit(p, from_voice=False)
            dl = time.perf_counter() + 120.0
            while not reply_flag["done"] and time.perf_counter() < dl:
                qt_app.processEvents()
                time.sleep(0.005)
            window._flush_history_save(timeout_ms=3000)
        snap_chat = _snapshot(f"c{cycle}_after_chat", window, c_meter.sample(), t0)
        timeline.append(snap_chat)
        print(f"  [c{cycle} chat] RSS={snap_chat['berry_rss_mb']}MB CPU1={snap_chat['cpu_pct_1core']}%", flush=True)

        c_meter = win_metrics.CpuMeter()
        stt_wav: Path | None = None
        for i, txt in enumerate(SOAK_TTS):
            wpath = isolated_dir / "voice" / f"soak_c{cycle}_{i}.wav"
            tts.synthesize_preview(txt, emotion="vui", out_path=wpath)
            if i == 0:
                stt_wav = wpath
            else:
                wpath.unlink(missing_ok=True)
        snap_tts = _snapshot(f"c{cycle}_after_tts", window, c_meter.sample(), t0)
        timeline.append(snap_tts)
        print(f"  [c{cycle} tts] RSS={snap_tts['berry_rss_mb']}MB CPU1={snap_tts['cpu_pct_1core']}% Piper={snap_tts['piper_loaded']}", flush=True)

        assert stt_wav is not None
        with wave.open(str(stt_wav), "rb") as wf:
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
        stt_wav.unlink(missing_ok=True)

        c_meter = win_metrics.CpuMeter()
        for _ in range(3):
            speech_model.transcribe_pcm_whisper(pcm_bytes, sample_rate=16000)
        if speech_model.vosk_available():
            _ = speech_model.get_model()
        snap_stt = _snapshot(f"c{cycle}_after_stt", window, c_meter.sample(), t0)
        timeline.append(snap_stt)
        print(f"  [c{cycle} stt] RSS={snap_stt['berry_rss_mb']}MB CPU1={snap_stt['cpu_pct_1core']}% Whisper={snap_stt['whisper_loaded']} Vosk={snap_stt['vosk_loaded']}", flush=True)

        c_meter = win_metrics.CpuMeter()
        for _ in range(3):
            cam = camera_perception.CameraPerception(fps=6.0, process_width=320)
            cam._open_camera = lambda f=synth_frame: _MockCap(f)
            cam.start()
            dl = time.monotonic() + 2.0
            while cam._cap is None and time.monotonic() < dl:
                time.sleep(0.01)
            time.sleep(0.05)
            cam.stop()
        snap_cam = _snapshot(f"c{cycle}_after_camera", window, c_meter.sample(), t0)
        timeline.append(snap_cam)
        print(f"  [c{cycle} cam] RSS={snap_cam['berry_rss_mb']}MB CPU1={snap_cam['cpu_pct_1core']}%", flush=True)

        tts.unload_piper_voice(force=True)
        speech_model.unload_whisper_model(force=True)
        speech_model.unload_vosk_model(force=True)
        gc.collect()
        snap_unloaded = _snapshot(f"c{cycle}_after_unload", window, None, t0)
        timeline.append(snap_unloaded)
        print(f"  [c{cycle} unloaded] RSS={snap_unloaded['berry_rss_mb']}MB Priv={snap_unloaded['berry_private_mb']}MB", flush=True)

        _idle_wait(qt_app, args.idle2_s, f"c{cycle}_idle_post", window, timeline, t0, args.sample_s)
        snap_post = timeline[-1]

        cycle_summaries.append(
            {
                "cycle": cycle,
                "rss_after_chat_mb": snap_chat["berry_rss_mb"],
                "rss_after_tts_mb": snap_tts["berry_rss_mb"],
                "rss_after_stt_mb": snap_stt["berry_rss_mb"],
                "rss_after_camera_mb": snap_cam["berry_rss_mb"],
                "rss_after_unload_mb": snap_unloaded["berry_rss_mb"],
                "rss_end_idle_mb": snap_post["berry_rss_mb"],
                "private_end_idle_mb": snap_post["berry_private_mb"],
                "py_threads_end": snap_post["py_threads"],
                "os_threads_end": snap_post["os_threads"],
                "active_qtimers_end": snap_post["active_qtimers"],
            }
        )

    t_close0 = time.perf_counter()
    window.close()
    qt_app.processEvents()
    close_ms = (time.perf_counter() - t_close0) * 1000.0
    gc.collect()

    total_wall_s = round(time.perf_counter() - t0, 1)
    remaining_threads = win_metrics.list_python_threads()
    stale_wavs_final = len(list(config.VOICE.glob("_piper_*.wav"))) if config.VOICE.is_dir() else 0

    report = {
        "benchmark": "soak_phase3",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "actual_duration_s": total_wall_s,
        "actual_duration_min": round(total_wall_s / 60.0, 2),
        "camera_physical_available": False,
        "config": {
            "cycles": args.cycles,
            "idle1_s": args.idle1_s,
            "idle2_s": args.idle2_s,
            "sample_s": args.sample_s,
            "model": config.MODEL,
            "num_ctx": config.LLM_NUM_CTX,
        },
        "cycle_summaries": cycle_summaries,
        "shutdown": {
            "close_ms": round(close_ms, 2),
            "remaining_py_threads": remaining_threads,
            "remaining_py_thread_count": len(remaining_threads),
            "remaining_os_thread_count": win_metrics.get_os_thread_count(),
            "piper_loaded": tts.is_piper_loaded(),
            "whisper_loaded": speech_model.is_whisper_loaded(),
            "vosk_loaded": speech_model.is_vosk_loaded(),
            "stale_wav_files": stale_wavs_final,
        },
        "timeline": timeline,
    }

    out_path = RESULTS_DIR / "soak_phase3_result.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"\n[Soak Done] duration={total_wall_s}s ({report['actual_duration_min']} min) | "
        f"close={close_ms:.1f}ms | remaining_threads={remaining_threads} | stale_wavs={stale_wavs_final}",
        flush=True,
    )
    shutil.rmtree(isolated_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
