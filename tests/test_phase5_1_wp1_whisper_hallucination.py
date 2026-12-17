"""Phase 5.1 WP1: Regression & Verification Tests for Faster-Whisper Hallucination Repair."""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import config, speech_model, tts, vad  # noqa: E402
from core.text_utils import fold_stripped as _fold  # noqa: E402


@dataclass
class _FakeSeg:
    text: str
    no_speech_prob: float = 0.05
    avg_logprob: float = -0.45
    compression_ratio: float = 0.8


def _wav_to_pcm_16k(wav_path: Path) -> bytes:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16)
    if nch > 1:
        samples = samples.reshape(-1, nch).mean(axis=1).astype(np.int16)
    return vad.resample_pcm_16k(samples.tobytes(), sr)


def _add_noise(pcm: bytes, snr_db: float) -> bytes:
    rng = np.random.default_rng(42)
    sig = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    sig_pow = float(np.mean(sig * sig)) + 1e-6
    noise_pow = sig_pow / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_pow), size=sig.shape).astype(np.float32)
    return np.clip(np.rint(sig + noise), -32768, 32767).astype(np.int16).tobytes()


def _scale_pcm(pcm: bytes, factor: float) -> bytes:
    sig = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) * factor
    return np.clip(np.rint(sig), -32768, 32767).astype(np.int16).tobytes()


def _make_impulsive_knocks(sr: int = 16000, dur: float = 1.5) -> bytes:
    rng = np.random.default_rng(99)
    n = int(sr * dur)
    sig = rng.normal(0.0, 25.0, size=n).astype(np.float32)
    for pos in (int(0.3 * sr), int(0.7 * sr), int(1.1 * sr)):
        t = np.arange(240, dtype=np.float32)
        click = np.sin(2.0 * np.pi * 1800.0 * t / sr) * np.exp(-t / 40.0) * 14000.0
        sig[pos : pos + 240] += click
    return np.clip(np.rint(sig), -32768, 32767).astype(np.int16).tobytes()


class TestWhisperHallucinationUnit(unittest.TestCase):
    """Unit tests for multi-signal metadata filtering, prompt-echo guard, and repetition guard."""

    def test_multi_signal_filter_preserves_valid_short_utterances(self) -> None:
        prompt = "Chào Berry. Xin chào Berry. Berry ơi."
        self.assertEqual(
            speech_model._filter_whisper_segments(
                [_FakeSeg("Chào Berry.", no_speech_prob=0.04, avg_logprob=-0.51, compression_ratio=0.60)],
                prompt,
            ),
            "Chào Berry.",
        )
        self.assertEqual(
            speech_model._filter_whisper_segments(
                [_FakeSeg("Có.", no_speech_prob=0.316, avg_logprob=-1.022, compression_ratio=0.33)],
                prompt,
            ),
            "Có.",
        )
        self.assertEqual(
            speech_model._filter_whisper_segments(
                [_FakeSeg("Không.", no_speech_prob=0.332, avg_logprob=-0.758, compression_ratio=0.43)],
                prompt,
            ),
            "Không.",
        )
        self.assertEqual(
            speech_model._filter_whisper_segments(
                [_FakeSeg("Đúng rồi.", no_speech_prob=0.225, avg_logprob=-0.256, compression_ratio=0.59)],
                prompt,
            ),
            "Đúng rồi.",
        )
        self.assertEqual(
            speech_model._filter_whisper_segments(
                [_FakeSeg("Ừ.", no_speech_prob=0.40, avg_logprob=-0.80, compression_ratio=0.35)],
                prompt,
            ),
            "Ừ.",
        )
        self.assertFalse(speech_model._is_prompt_echo("Chào.", prompt))
        self.assertFalse(speech_model._is_prompt_echo("Ơi.", prompt))
        self.assertTrue(speech_model._is_prompt_echo("Xin chào Berry ơi. Chào Berry.", prompt))

    def test_multi_signal_filter_rejects_hallucinations(self) -> None:
        prompt = "Chào Berry. Xin chào Berry. Berry ơi."
        self.assertEqual(
            speech_model._filter_whisper_segments(
                [_FakeSeg("Xin chào Berry.", no_speech_prob=0.672, avg_logprob=-0.783, compression_ratio=0.67)],
                prompt,
            ),
            "",
        )
        self.assertEqual(
            speech_model._filter_whisper_segments(
                [_FakeSeg("Chào Berry. Xin chào Berry.", no_speech_prob=0.42, avg_logprob=-0.684, compression_ratio=1.04)],
                prompt,
            ),
            "",
        )
        self.assertEqual(
            speech_model._filter_whisper_segments(
                [_FakeSeg("Chào Berry, mấy mấy mấy mấy mấy", no_speech_prob=0.229, avg_logprob=-0.799, compression_ratio=2.21)],
                prompt,
            ),
            "",
        )
        self.assertEqual(
            speech_model._filter_whisper_segments(
                [_FakeSeg("Cảm ơn các bạn đã xem video này.", no_speech_prob=0.20, avg_logprob=-0.40, compression_ratio=0.80)],
                prompt,
            ),
            "",
        )


@unittest.skipUnless(
    speech_model.whisper_available() and config.PIPER_MODEL.is_file(),
    "Requires local faster-whisper base and Piper model",
)
class TestWhisperHallucinationRealAudio(unittest.TestCase):
    """End-to-end tests on real Faster-Whisper base int8 across all 10 required audio conditions."""

    @classmethod
    def setUpClass(cls) -> None:
        speech_model.get_whisper_model()

    def test_all_10_required_audio_scenarios(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)

            def synth(name: str, text: str) -> bytes:
                w = tmp_p / f"{name}.wav"
                tts.synthesize_preview(text, emotion="binh_thuong", out_path=w)
                return _wav_to_pcm_16k(w)

            # 1. Complete silence -> empty, fast (<0.1s)
            t0 = time.perf_counter()
            out1 = speech_model.transcribe_pcm_whisper(b"\x00\x00" * int(1.5 * 16000))
            dt1 = time.perf_counter() - t0
            self.assertEqual(out1, "")
            self.assertLess(dt1, 0.2)

            # 2. Pure -45 dBFS noise -> empty, fast (<0.1s), no greeting hallucination
            rng = np.random.default_rng(7)
            noise_m45 = np.clip(np.rint(rng.normal(0.0, 180.0, size=int(1.5 * 16000))), -32768, 32767).astype(np.int16).tobytes()
            t0 = time.perf_counter()
            out2 = speech_model.transcribe_pcm_whisper(noise_m45)
            dt2 = time.perf_counter() - t0
            self.assertEqual(out2, "")
            self.assertLess(dt2, 0.2)

            # 3. SNR 12 dB noisy speech -> must NOT hallucinate greeting loop or stall 10s
            snr12 = _add_noise(synth("s3", "Hôm nay mình muốn nghe một câu chuyện vui"), 12.0)
            t0 = time.perf_counter()
            out3 = speech_model.transcribe_pcm_whisper(snr12)
            dt3 = time.perf_counter() - t0
            self.assertNotIn("xin chao berry", _fold(out3))
            self.assertLess(dt3, 4.0)

            # 4. Short "Chào Berry" -> must be preserved!
            out4 = speech_model.transcribe_pcm_whisper(synth("s4", "Chào Berry"))
            self.assertIn("berry", _fold(out4))

            # 5. Short "Có" & "Đúng rồi" -> must NOT be falsely rejected!
            t0 = time.perf_counter()
            out5_co = speech_model.transcribe_pcm_whisper(synth("s5_co", "Có"))
            dt5_co = time.perf_counter() - t0
            self.assertTrue(len(out5_co) >= 1, "Short utterance 'Có' must not be rejected")
            self.assertLess(dt5_co, 3.0)
            out5_dr = speech_model.transcribe_pcm_whisper(synth("s5_dr", "Đúng rồi"))
            self.assertIn("dung roi", _fold(out5_dr))

            # 6. Long Vietnamese sentence
            out6 = speech_model.transcribe_pcm_whisper(
                synth("s6", "Hôm nay mình đi làm từ sáng sớm rồi họp liên tục ba tiếng đồng hồ nên hơi mệt")
            )
            self.assertGreater(len(out6), 20)

            # 7. Utterance with 1.0s mid-sentence pause
            out7 = speech_model.transcribe_pcm_whisper(
                synth("s7a", "Mình đang định cuối tuần này")
                + (b"\x00\x00" * 16000)
                + synth("s7b", "đi Đà Lạt nghỉ ngơi")
            )
            self.assertGreater(len(out7), 10)

            # 8. Vietnamese + English code-switching
            out8 = speech_model.transcribe_pcm_whisper(
                synth("s8", "Mình đang debug code Python với API bị lỗi timeout")
            )
            self.assertGreater(len(out8), 10)

            # 9. Quiet voice (-35 dBFS) -> must NOT be falsely rejected!
            quiet = _scale_pcm(synth("s9", "Chào Berry hôm nay bạn khỏe không"), 0.06)
            out9 = speech_model.transcribe_pcm_whisper(quiet)
            self.assertIn("berry", _fold(out9))

            # 10. Non-voice impulsive knocks/clicks -> empty, fast (<0.2s), no 12.78s stall!
            t0 = time.perf_counter()
            out10 = speech_model.transcribe_pcm_whisper(_make_impulsive_knocks())
            dt10 = time.perf_counter() - t0
            self.assertEqual(out10, "")
            self.assertLess(dt10, 0.2)


if __name__ == "__main__":
    unittest.main()
