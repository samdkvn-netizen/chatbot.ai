"""Environment, hardware, model, and DB read-only baseline check for Berry."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import win_metrics


def main() -> None:
    print("=== SYSTEM & HARDWARE ===")
    print("Python:", sys.version.replace("\n", " "))
    print("Logical CPUs:", os.cpu_count())
    print("System RAM:", win_metrics.get_system_memory_mb())
    print("GPU/VRAM:", win_metrics.get_nvidia_vram())
    print("Ollama /api/ps:", win_metrics.get_ollama_ps())

    print("\n=== PACKAGES ===")
    for mod in (
        "PySide6",
        "ollama",
        "piper",
        "onnxruntime",
        "faster_whisper",
        "cv2",
        "numpy",
        "sounddevice",
        "pyaudio",
        "openpyxl",
        "scipy",
    ):
        try:
            m = __import__(mod)
            print(f"  {mod}: OK ({getattr(m, '__version__', '?')})")
        except Exception as exc:
            print(f"  {mod}: MISSING ({exc})")

    print("\n=== MODELS & STT/TTS ===")
    from core import config, speech_model

    print("  MODEL:", config.MODEL)
    print("  LLM_NUM_CTX:", config.LLM_NUM_CTX)
    print("  LLM_STREAM:", config.LLM_STREAM)
    print("  PIPER_MODEL:", config.PIPER_MODEL, "exists=", config.PIPER_MODEL.exists())
    print("  PIPER_CPU_THREADS:", config.PIPER_CPU_THREADS)
    print("  STT active engine:", speech_model.active_stt_engine())
    print("  Whisper available:", speech_model.whisper_available())
    print("  Vosk available:", speech_model.vosk_available())

    print("\n=== DEVICES (MIC / CAMERA) ===")
    try:
        import sounddevice as sd

        devs = sd.query_devices()
        inputs = [d for d in devs if d.get("max_input_channels", 0) > 0]
        print(f"  sounddevice input devices: {len(inputs)}")
        for d in inputs[:5]:
            print(f"    - {d['name']} (ch={d['max_input_channels']}, sr={d['default_samplerate']})")
    except Exception as exc:
        print(f"  sounddevice check failed: {exc}")

    try:
        import cv2

        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        opened = cap.isOpened()
        if opened:
            ok, frame = cap.read()
            shape = frame.shape if (ok and frame is not None) else None
            print(f"  camera index 0: OPENED (read_ok={ok}, shape={shape})")
            cap.release()
        else:
            print("  camera index 0: NOT AVAILABLE")
    except Exception as exc:
        print(f"  camera check failed: {exc}")

    print("\n=== PRODUCTION DATA (READ-ONLY) ===")
    db_uri = f"file:{(ROOT / 'data' / 'berry.db').as_posix()}?mode=ro"
    conn = sqlite3.connect(db_uri, uri=True)
    tables = [
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    ]
    print("  DB tables:", tables)
    for t in tables:
        cnt = conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
        print(f"    - {t}: {cnt} rows")
    conn.close()

    hist_path = ROOT / "data" / "chat_history.json"
    hist = json.loads(hist_path.read_text(encoding="utf-8"))
    print(f"  chat_history.json: {len(hist)} entries ({hist_path.stat().st_size} bytes)")
    cfg_path = ROOT / "data" / "face_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    print(f"  face_config.json: {cfg}")


if __name__ == "__main__":
    main()
