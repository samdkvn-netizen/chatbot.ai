from __future__ import annotations

import sys
import time
import wave
import winsound
from pathlib import Path

from piper import PiperVoice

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

OUTPUT_DIR = BASE_DIR / "data" / "voice"
OUTPUT_PATH = OUTPUT_DIR / "berry_response.wav"


def load_voice() -> PiperVoice:
    """Tải mô hình Piper một lần khi khởi động."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            "Không tìm thấy file mô hình Piper:\n"
            f"{MODEL_PATH}\n\n"
            "Hãy tải mô hình vào thư mục models\\tts."
        )

    config_path = Path(str(MODEL_PATH) + ".json")
    if not config_path.is_file():
        raise FileNotFoundError(
            "Không tìm thấy file cấu hình giọng nói:\n"
            f"{config_path}\n"
            "File .onnx và .onnx.json phải nằm cùng thư mục."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[BERRY] Đang tải mô hình giọng nói...")
    voice = PiperVoice.load(str(MODEL_PATH))
    print("[BERRY] Đã tải mô hình.")
    return voice


def synthesize(voice: PiperVoice, text: str) -> bool:
    """Chuyển văn bản thành file WAV."""
    text = text.strip()
    if not text:
        print("[BERRY] Bạn chưa nhập nội dung.")
        return False

    started = time.perf_counter()
    try:
        with wave.open(str(OUTPUT_PATH), "wb") as wav_file:
            voice.synthesize_wav(text, wav_file)

        elapsed = time.perf_counter() - started
        print(f"[BERRY] Đã tạo âm thanh: {OUTPUT_PATH}")
        print(f"[BERRY] Thời gian tổng hợp: {elapsed:.2f} giây")
        return True
    except Exception as exc:
        print(f"[LỖI TTS] {type(exc).__name__}: {exc}")
        return False


def play_audio() -> None:
    """Phát file WAV; hàm này chạy đồng bộ trên Windows."""
    try:
        print("[BERRY] Đang nói...")
        winsound.PlaySound(str(OUTPUT_PATH), winsound.SND_FILENAME)
        print("[BERRY] Đã nói xong.")
    except Exception as exc:
        print(f"[LỖI PHÁT ÂM THANH] {type(exc).__name__}: {exc}")


def main() -> None:
    print("=" * 52)
    print("             BERRY AI - PIPER TTS")
    print("=" * 52)

    try:
        voice = load_voice()
    except Exception as exc:
        print(f"[KHÔNG THỂ KHỞI ĐỘNG] {type(exc).__name__}: {exc}")
        return

    print("\nNhập câu tiếng Việt để Berry đọc.")
    print("Nhập exit để thoát.")

    while True:
        try:
            text = input("\nBạn: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[BERRY] Đã nhận yêu cầu thoát.")
            break

        if text.lower() == "exit":
            print("[BERRY] Tạm biệt!")
            break

        if synthesize(voice, text):
            play_audio()


if __name__ == "__main__":
    main()
