# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
import time
import wave
import winsound

from pathlib import Path

from piper import PiperVoice

try:
    from piper import SynthesisConfig
except ImportError:
    from piper.config import SynthesisConfig

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass



BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "tts"
    / "vi_VN-vais1000-medium.onnx"
)

CONFIG_PATH = Path(str(MODEL_PATH) + ".json")

OUTPUT_DIR = BASE_DIR / "data" / "voice"

OUTPUT_PATH = OUTPUT_DIR / "berry_response.wav"



BERRY_VOICE_CONFIG = SynthesisConfig(
    length_scale=1.15,
    noise_scale=0.667,
    noise_w_scale=0.8,
    volume=1.0,
    normalize_audio=True,
)



def load_voice() -> PiperVoice:
    """
    Kiểm tra và tải mô hình Piper TTS.
    Mô hình chỉ được tải một lần khi chương trình khởi động.
    """

    print("\n[BERRY] Đang kiểm tra tài nguyên TTS...")

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy mô hình TTS:\n{MODEL_PATH}"
        )

    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy file cấu hình:\n{CONFIG_PATH}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[BERRY] Đang tải mô hình giọng nói...")

    started = time.perf_counter()

    voice = PiperVoice.load(str(MODEL_PATH))

    elapsed = time.perf_counter() - started

    print("[BERRY] Đã tải mô hình thành công.")
    print(f"[BERRY] Thời gian tải: {elapsed:.2f} giây")

    print("[BERRY] Cấu hình giọng nói:")
    print(f"        Length scale: {BERRY_VOICE_CONFIG.length_scale}")
    print(f"        Noise scale: {BERRY_VOICE_CONFIG.noise_scale}")
    print(f"        Noise W scale: {BERRY_VOICE_CONFIG.noise_w_scale}")

    return voice



def synthesize(voice: PiperVoice, text: str) -> bool:
    """
    Chuyển văn bản thành file WAV.
    Trả về True nếu tổng hợp thành công.
    """

    text = text.strip()

    if not text:
        print("[BERRY] Bạn chưa nhập nội dung.")
        return False

    started = time.perf_counter()

    try:

        if OUTPUT_PATH.exists():
            OUTPUT_PATH.unlink()

        print("\n[BERRY] Đang tổng hợp giọng nói...")

        with wave.open(str(OUTPUT_PATH), "wb") as wav_file:

            voice.synthesize_wav(
                text,
                wav_file,
                syn_config=BERRY_VOICE_CONFIG,
            )

        elapsed = time.perf_counter() - started

        with wave.open(str(OUTPUT_PATH), "rb") as wav_file:

            sample_rate = wav_file.getframerate()
            frames = wav_file.getnframes()
            channels = wav_file.getnchannels()

            audio_duration = frames / sample_rate

        print("[BERRY] Tổng hợp thành công.")

        print(f"[BERRY] File: {OUTPUT_PATH}")
        print(f"[BERRY] Thời gian tổng hợp: {elapsed:.2f} giây")
        print(f"[BERRY] Thời lượng âm thanh: {audio_duration:.2f} giây")
        print(f"[BERRY] Sample rate: {sample_rate} Hz")
        print(f"[BERRY] Channels: {channels}")

        if audio_duration > 0:
            rtf = elapsed / audio_duration

            print(f"[BERRY] Real-time factor: {rtf:.3f}")

        return True

    except Exception as exc:

        print(
            f"[LỖI TTS] {type(exc).__name__}: {exc}"
        )

        try:
            if OUTPUT_PATH.exists():
                OUTPUT_PATH.unlink()
        except OSError:
            pass

        return False



def play_audio() -> bool:
    """
    Phát file WAV bằng Windows Winsound.
    """

    if not OUTPUT_PATH.is_file():
        print("[BERRY] Không tìm thấy file âm thanh.")
        return False

    try:

        print("\n[BERRY] Đang phát giọng nói...")

        started = time.perf_counter()

        winsound.PlaySound(
            str(OUTPUT_PATH),
            winsound.SND_FILENAME | winsound.SND_NODEFAULT,
        )

        elapsed = time.perf_counter() - started

        print("[BERRY] Đã phát xong.")
        print(f"[BERRY] Thời gian phát: {elapsed:.2f} giây")

        return True

    except Exception as exc:

        print(
            f"[LỖI PHÁT ÂM THANH] {type(exc).__name__}: {exc}"
        )

        return False



def display_header() -> None:

    print("=" * 60)
    print("             BERRY AI - GENTLE VOICE TEST")
    print("=" * 60)

    print("Engine       : Piper TTS")
    print("Language     : Vietnamese")
    print("Voice Model  : vi_VN-vais1000-medium")
    print("Voice Style  : Gentle / Slow")
    print("=" * 60)



def main() -> None:

    display_header()

    try:

        voice = load_voice()

    except Exception as exc:

        print(
            f"\n[KHÔNG THỂ KHỞI ĐỘNG] "
            f"{type(exc).__name__}: {exc}"
        )

        return

    print("\n[BERRY] Mô hình đã sẵn sàng.")

    print("\nCâu mẫu:")
    print(
        "Chào bạn! Berry ở đây nè. "
        "Hôm nay bạn muốn mình giúp gì nào?"
    )

    print("\nHướng dẫn:")
    print("- Nhập tiếng Việt để Berry đọc.")
    print("- Nhập exit để thoát.")
    print("- Nhấn Ctrl+C để dừng chương trình.")

    while True:

        try:

            text = input("\nBạn: ").strip()

        except (EOFError, KeyboardInterrupt):

            print("\n[BERRY] Đã nhận yêu cầu thoát.")
            break

        if text.lower() == "exit":

            print("[BERRY] Tạm biệt!")
            break

        if not text:
            print("[BERRY] Bạn chưa nhập nội dung.")
            continue

        success = synthesize(voice, text)

        if success:
            play_audio()



if __name__ == "__main__":
    main()