"""Kiểm thử Berry Signature Voice (Phase 6).

Chạy từ thư mục gốc dự án:

    python test_signature_voice.py
    python test_signature_voice.py --play      # phát thật để nghe
    python test_signature_voice.py --out-dir data/voice/comparison/signature

Mặc định script **không phát âm thanh**: nó tổng hợp WAV và thay hàm phát
bằng bản giả để kiểm tra dừng/fallback mà không làm ồn máy.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
BENCH_DIR = ROOT / "scripts" / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from bench_tts_voice import audio_metrics, gpu_mem_mib, read_wav, working_set_bytes
from core import config
from core import tts
from core.voice_profile import DEFAULT_PROFILE, from_dict, load_profile

SIX_EMOTIONS = ["binh_thuong", "vui", "dong_cam", "lo_lang", "nhac_nho", "buon_ngu"]
SAMPLE_SENTENCE = (
    "Chào bạn, mình là Berry. Hôm nay bạn thế nào rồi? "
    "Mình luôn ở đây để trò chuyện cùng bạn."
)
LONG_TEXT = (
    "Hôm nay mình đã kiểm tra lịch giúp bạn rồi. "
    "Bạn có một buổi học vào lúc bảy giờ ba mươi phút, "
    "sau đó là một cuộc hẹn nhỏ với người bạn thân. "
    "Bạn nhớ chuẩn bị trước một chút để không bị vội nhé. "
    "Nếu cần mình nhắc lại, bạn chỉ cần nói với mình một tiếng thôi. "
    "Mình sẽ luôn ở đây và không làm bạn phải chờ lâu đâu."
)


class Results:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, name: str, ok: bool, detail: str = "") -> None:
        self.rows.append({"test": name, "pass": bool(ok), "detail": detail})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))

    @property
    def passed(self) -> bool:
        return all(row["pass"] for row in self.rows)


def profile_tests(results: Results) -> None:
    p = tts.voice_profile()
    canonical = {e: p.canonical_emotion(e) for e in SIX_EMOTIONS}
    results.add(
        "6 cảm xúc giữ nguyên nhãn",
        all(canonical[e] == e for e in SIX_EMOTIONS),
        json.dumps(canonical, ensure_ascii=False),
    )
    results.add(
        "Nhãn legacy ánh xạ đúng",
        p.canonical_emotion("quan_tam") == "dong_cam"
        and p.canonical_emotion("buon") == "dong_cam"
        and p.canonical_emotion("met_moi") == "buon_ngu"
        and p.canonical_emotion("tinh_nghich") == "vui",
    )
    results.add(
        "Nhãn thiếu/lạ -> bình thường",
        p.canonical_emotion(None) == "binh_thuong"
        and p.canonical_emotion("khong_ton_tai") == "binh_thuong",
    )
    params = {e: p.synth_params(e) for e in SIX_EMOTIONS}
    bounds_ok = all(
        0.80 <= v.length_scale <= 1.40
        and 0.30 <= v.noise_scale <= 0.90
        and 0.20 <= v.noise_w_scale <= 0.80
        and 0.70 <= v.volume <= 1.00
        for v in params.values()
    )
    results.add("Tham số nằm trong biên an toàn", bounds_ok)
    results.add(
        "Không có pitch giả lập",
        "pitch" not in {f for f in p.synth_params("vui").__dataclass_fields__},
    )
    custom = from_dict(
        {
            "emotions": {"vui": {"speed": 0.1, "volume": 5.0}},
            "aliases": {"hanh_phuc": "vui"},
        }
    )
    custom_params = custom.synth_params("hanh_phuc")
    results.add(
        "JSON profile: alias + kẹp biên",
        custom.canonical_emotion("hanh_phuc") == "vui"
        and custom_params.length_scale == 1.40
        and custom_params.volume == 1.0,
        f"ls={custom_params.length_scale}, vol={custom_params.volume}",
    )
    results.add(
        "JSON profile: file thiếu -> mặc định",
        load_profile("__khong_ton_tai__.json") is DEFAULT_PROFILE,
    )


def cold_prewarm_test(results: Results) -> dict:
    tts._PIPER_VOICE = None
    tts._PIPER_MODEL_PATH = None
    ram0 = working_set_bytes()
    vram0 = gpu_mem_mib()
    t0 = time.perf_counter()
    ok = tts.prewarm()
    load_s = time.perf_counter() - t0
    ram1 = working_set_bytes()
    vram1 = gpu_mem_mib()
    results.add(
        "Nạp model nguội (prewarm)",
        ok and load_s < 15,
        f"{load_s:.3f}s, RAM +{(ram1 - ram0) / 1048576 if ram0 and ram1 else 0:.1f} MiB",
    )

    tts._PIPER_VOICE = None
    tts._PIPER_MODEL_PATH = None
    original = tts._play_wav
    marks: dict[str, float] = {}
    tts._play_wav = lambda path, generation=None: marks.setdefault(
        "t", time.perf_counter()
    ) is not None
    t0 = time.perf_counter()
    ok_cold = tts.speak("Xin chào, mình là Berry.", None, "binh_thuong")
    cold_first_s = marks.get("t", time.perf_counter()) - t0
    tts._play_wav = original
    results.add(
        "Cold start đến first-audio",
        ok_cold and cold_first_s < 15,
        f"{cold_first_s:.3f}s (gồm nạp model)",
    )

    tts._PIPER_VOICE = None
    tts._PIPER_MODEL_PATH = None
    tts._PREWARM_STARTED = False
    t0 = time.perf_counter()
    tts.prewarm_async()
    return_s = time.perf_counter() - t0
    deadline = time.perf_counter() + 15
    while tts._PIPER_VOICE is None and time.perf_counter() < deadline:
        time.sleep(0.05)
    ready = tts._PIPER_VOICE is not None
    results.add(
        "prewarm_async không chặn luồng gọi",
        return_s < 0.2 and ready,
        f"trả về {return_s * 1000:.1f} ms, sẵn sàng={ready}",
    )
    return {
        "cold_load_s": round(load_s, 3),
        "cold_first_audio_s": round(cold_first_s, 3),
        "cold_ram_delta_mib": round((ram1 - ram0) / 1048576, 1) if ram0 and ram1 else None,
        "vram_before_mib": vram0,
        "vram_after_mib": vram1,
        "prewarm_async_return_ms": round(return_s * 1000, 1),
    }


def first_audio_test(results: Results) -> dict:
    """Thời gian từ lúc gọi speak đến khi chunk đầu sẵn sàng phát."""
    original = tts._play_wav
    marks: dict[str, float] = {}
    tts._play_wav = lambda path, generation=None: marks.setdefault(
        "t", time.perf_counter()
    ) is not None
    try:
        t0 = time.perf_counter()
        ok = tts.speak("Xin chào, mình là Berry.", None, "binh_thuong")
        latency = marks.get("t", time.perf_counter()) - t0
    finally:
        tts._play_wav = original
    results.add(
        "First-audio khi model đã prewarm",
        ok and latency < 2.0,
        f"{latency * 1000:.0f} ms",
    )
    return {"first_audio_ms": round(latency * 1000, 1)}


def emotion_samples(results: Results, out_dir: Path) -> dict:
    metrics: dict[str, dict] = {}
    durations: dict[str, float] = {}
    reps = 3
    for emotion in SIX_EMOTIONS:
        out = out_dir / f"emotion_{emotion}.wav"
        run_durations: list[float] = []
        run_synth: list[float] = []
        first_metrics: dict | None = None
        for rep in range(reps):
            target = out if rep == 0 else out_dir / f"_rep_{emotion}_{rep}.wav"
            t0 = time.perf_counter()
            tts.synthesize_preview(SAMPLE_SENTENCE, emotion, target)
            synth_s = time.perf_counter() - t0
            data, sr = read_wav(target)
            m = audio_metrics(data, sr)
            run_durations.append(m["duration_s"])
            run_synth.append(synth_s)
            if rep == 0:
                first_metrics = m
                m["bytes"] = target.stat().st_size
            else:
                target.unlink(missing_ok=True)
        assert first_metrics is not None
        mean_duration = float(np.mean(run_durations))
        first_metrics["duration_runs_s"] = [round(d, 3) for d in run_durations]
        first_metrics["duration_s"] = round(mean_duration, 3)
        first_metrics["synth_s"] = round(float(np.mean(run_synth)), 3)
        metrics[emotion] = first_metrics
        durations[emotion] = mean_duration
        results.add(
            f"Tổng hợp cảm xúc {emotion}",
            first_metrics["clipping_ratio"] < 0.001 and mean_duration > 1.0,
            f"{mean_duration:.3f}s, f0={first_metrics['f0_median_hz']}Hz, "
            f"RMS={first_metrics['rms_dbfs']}dBFS, synth={np.mean(run_synth):.2f}s",
        )
    results.add(
        "Buồn ngủ chậm hơn vui rõ rệt",
        durations["buon_ngu"] > durations["vui"] * 1.08,
        f"{durations['buon_ngu']:.3f}s > {durations['vui']:.3f}s",
    )
    results.add(
        "Đồng cảm chậm hơn bình thường",
        durations["dong_cam"] > durations["binh_thuong"] * 1.03,
        f"{durations['dong_cam']:.3f}s > {durations['binh_thuong']:.3f}s",
    )
    results.add(
        "Vui nhanh hơn bình thường",
        durations["vui"] < durations["binh_thuong"] * 0.97,
        f"{durations['vui']:.3f}s < {durations['binh_thuong']:.3f}s",
    )
    return metrics


def chunk_test(results: Results) -> None:
    chunks = tts._chunks(LONG_TEXT, config.PIPER_CHUNK_LIMIT)
    results.add(
        "Câu dài được chia nhỏ đúng giới hạn",
        len(chunks) >= 2 and all(len(c) <= config.PIPER_CHUNK_LIMIT for c in chunks),
        f"{len(chunks)} chunk, max={max(len(c) for c in chunks)}",
    )
    original = tts._play_wav
    tts._play_wav = fake_play_factory(0.05)
    try:
        ok = tts.speak(LONG_TEXT, None, "nhac_nho")
        results.add("Đọc được câu dài nhiều chunk", ok is True)
    finally:
        tts._play_wav = original


def fake_play_factory(seconds: float = 3.0):
    def fake_play(path: Path, generation: int | None = None) -> bool:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if tts._STOP.is_set() or not tts._is_current(generation):
                return True
            time.sleep(0.02)
        return True

    return fake_play


def stop_test(results: Results) -> dict:
    original = tts._play_wav
    tts._play_wav = fake_play_factory(5.0)
    outcome: dict = {}
    try:
        tts.speak("Khởi động giọng nói.", None, "binh_thuong")

        def run() -> None:
            t0 = time.perf_counter()
            ok = tts.speak(LONG_TEXT, None, "binh_thuong")
            outcome["elapsed_s"] = round(time.perf_counter() - t0, 3)
            outcome["ok"] = ok

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        time.sleep(0.6)
        t0 = time.perf_counter()
        tts.stop_speaking()
        worker.join(timeout=5)
        stop_s = time.perf_counter() - t0
        results.add(
            "Dừng giữa chừng nhanh",
            not worker.is_alive() and stop_s < 2.0,
            f"dừng sau {stop_s:.3f}s, luồng còn chạy={worker.is_alive()}",
        )
        outcome["stop_s"] = round(stop_s, 3)
    finally:
        tts._play_wav = original
        tts.stop_speaking()
    return outcome


def sequential_test(results: Results) -> dict:
    original = tts._play_wav
    tts._play_wav = fake_play_factory(0.05)
    before = set(config.VOICE.glob("_piper_*.wav"))
    times: list[float] = []
    try:
        for i in range(3):
            t0 = time.perf_counter()
            ok = tts.speak(SAMPLE_SENTENCE, None, SIX_EMOTIONS[i])
            times.append(round(time.perf_counter() - t0, 3))
            if not ok:
                results.add("Nhiều request liên tiếp", False, f"request {i + 1} thất bại")
                break
        else:
            results.add("Nhiều request liên tiếp", True, f"3 request: {times}s")
    finally:
        tts._play_wav = original
    time.sleep(0.1)
    after = set(config.VOICE.glob("_piper_*.wav"))
    leaked = sorted(p.name for p in after - before)
    results.add("Không rò file WAV tạm", not leaked, ", ".join(leaked[:5]))
    return {"sequential_s": times}


def fallback_test(results: Results) -> None:
    original_model = config.PIPER_MODEL
    original_config = config.PIPER_CONFIG
    original_pyttsx3 = tts._speak_pyttsx3
    original_sapi = tts._speak_sapi
    try:
        config.PIPER_MODEL = Path("__missing_model__.onnx")
        config.PIPER_CONFIG = Path("__missing_model__.onnx.json")
        tts._speak_pyttsx3 = lambda *a, **k: False
        tts._speak_sapi = lambda *a, **k: False
        logging.disable(logging.CRITICAL)
        try:
            ok = tts.speak("Xin chào, đây là kiểm tra fallback.", None, "vui")
        finally:
            logging.disable(logging.NOTSET)
        results.add("Fallback không treo, trả False an toàn", ok is False)
    finally:
        config.PIPER_MODEL = original_model
        config.PIPER_CONFIG = original_config
        tts._speak_pyttsx3 = original_pyttsx3
        tts._speak_sapi = original_sapi


def ui_responsive_test(results: Results) -> dict:
    """TTS phải chạy ở luồng nền, không chặn vòng lặp Qt."""
    from PySide6.QtCore import QCoreApplication, QEventLoop, QTimer

    from core.tts import TTSWorker

    app = QCoreApplication.instance() or QCoreApplication([])  # noqa: F841
    original = tts._play_wav
    tts._play_wav = fake_play_factory(1.2)
    ticks = {"count": 0}
    timer = QTimer()
    timer.setInterval(50)
    timer.timeout.connect(lambda: ticks.__setitem__("count", ticks["count"] + 1))
    timer.start()
    worker = TTSWorker(SAMPLE_SENTENCE, "vui")
    loop = QEventLoop()
    worker.finished_speaking.connect(lambda _ok: QTimer.singleShot(200, loop.quit))
    QTimer.singleShot(6000, loop.quit)
    t0 = time.perf_counter()
    worker.start()
    loop.exec()
    elapsed = time.perf_counter() - t0
    timer.stop()
    worker.wait(3000)
    tts._play_wav = original
    ok = ticks["count"] >= 15 and not worker.isRunning()
    results.add(
        "UI không bị treo khi TTS chạy",
        ok,
        f"{ticks['count']} tick 50ms trong {elapsed:.2f}s",
    )
    return {"ticks": ticks["count"], "elapsed_s": round(elapsed, 3)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Kiểm thử Berry Signature Voice")
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "data" / "voice" / "comparison" / "signature"),
    )
    parser.add_argument("--play", action="store_true", help="phát thật các mẫu")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config.ensure_dirs()

    results = Results()
    print("=== Berry Signature Voice — kiểm thử ===")
    profile_tests(results)
    prewarm = cold_prewarm_test(results)
    first_audio = first_audio_test(results)
    metrics = emotion_samples(results, out_dir)
    chunk_test(results)
    stop_metrics = stop_test(results)
    seq_metrics = sequential_test(results)
    fallback_test(results)
    ui_metrics = ui_responsive_test(results)

    ram = working_set_bytes()
    vram = gpu_mem_mib()
    results.add(
        "Tài nguyên trong giới hạn",
        bool(ram) and ram / 1048576 < 700 and (vram is None or vram < 4000),
        f"RAM={ram / 1048576:.1f} MiB, VRAM={vram} MiB",
    )
    if args.play:
        for emotion in SIX_EMOTIONS:
            tts.speak("Đây là giọng Berry khi " + emotion.replace("_", " ") + ".", None, emotion)
            time.sleep(0.2)

    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "profile": {
            "identity": tts.voice_profile().identity.__dict__,
            "synth_params": {
                e: tts.voice_profile().synth_params(e).__dict__ for e in SIX_EMOTIONS
            },
        },
        "prewarm": prewarm,
        "first_audio": first_audio,
        "emotions": metrics,
        "stop": stop_metrics,
        "sequential": seq_metrics,
        "ui": ui_metrics,
        "resources": {"ram_mib": round(ram / 1048576, 1) if ram else None, "vram_mib": vram},
        "tests": results.rows,
        "status": "PASS" if results.passed else "FAIL",
    }
    out_json = out_dir / "test_results.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nKết quả: {payload['status']} — {sum(r['pass'] for r in results.rows)}/{len(results.rows)}")
    print(f"JSON: {out_json}")
    return 0 if results.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
