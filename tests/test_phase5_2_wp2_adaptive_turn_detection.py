"""Phase 5.2 WP2: Adaptive Turn Detection Verification (10 Real-PCM & BerryWindow Scenarios)."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtWidgets import QApplication  # noqa: E402

import berry_app  # noqa: E402
from core import config, speech_model, stt, tts, vad  # noqa: E402
from core.text_utils import fold_stripped as _fold  # noqa: E402


def _wav_to_pcm_16k(wav_path: Path) -> bytes:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16)
    if nch > 1:
        samples = samples.reshape(-1, nch).mean(axis=1).astype(np.int16)
    return vad.resample_pcm_16k(samples.tobytes(), sr)


def _pcm_to_frames(pcm: bytes) -> list[bytes]:
    fb = vad.FRAME_BYTES
    n = len(pcm) // fb
    return [pcm[i * fb : (i + 1) * fb] for i in range(n)]


def _silence_pcm(seconds: float) -> bytes:
    n_frames = int(round(seconds * 1000.0 / vad.FRAME_MS))
    return b"\x00\x00" * (n_frames * vad.FRAME_SAMPLES)


def _run_adaptive_turn(pcm: bytes, *, frame_delay_s: float = 0.03) -> tuple[vad.CaptureResult, str, list[str]]:
    """Run exact production VAD + _WhisperTurnProbe + Whisper pipeline on real 16kHz PCM frames."""
    stop_ev = threading.Event()
    partials: list[str] = []
    probe = stt._WhisperTurnProbe(stop_ev, on_partial=partials.append)
    frames = _pcm_to_frames(_silence_pcm(0.30) + pcm)
    res = vad.record_utterance_from_frames(
        frames,
        frame_delay_s=frame_delay_s,
        stop_event=stop_ev,
        silence_seconds=config.VAD_SILENCE_SECONDS,
        hesitation_silence_seconds=config.VAD_HESITATION_SILENCE_SECONDS,
        is_incomplete_fn=probe.is_incomplete,
        on_silence_probe=probe.start_probe,
        probe_pending_fn=probe.is_pending,
        on_voice_resumed=probe.invalidate,
    )
    probe.wait_idle(timeout=4.0)
    reused = probe.reusable_full_text()
    text = reused if reused else (speech_model.transcribe_pcm_whisper(res.pcm) if res.pcm else "")
    return res, text, partials


class TestWP2IncompleteUtteranceUnit(unittest.TestCase):
    """Unit checks for Vietnamese incomplete-utterance detection including trailing punctuation."""

    def test_incomplete_and_complete_phrases(self) -> None:
        self.assertTrue(stt.is_incomplete_utterance("Mình đang định cuối tuần này."))
        self.assertTrue(stt.is_incomplete_utterance("À khoan đã..."))
        self.assertTrue(stt.is_incomplete_utterance("Berry giúp mình tìm hiểu về"))
        self.assertTrue(stt.is_incomplete_utterance("Để mình nghĩ"))
        self.assertTrue(stt.is_incomplete_utterance("Mình muốn đi nhưng"))
        self.assertFalse(stt.is_incomplete_utterance("Chào Berry."))
        self.assertFalse(stt.is_incomplete_utterance("Đúng rồi."))
        self.assertFalse(stt.is_incomplete_utterance("Hôm nay thời tiết đẹp quá."))


@unittest.skipUnless(
    speech_model.whisper_available() and config.PIPER_MODEL.is_file(),
    "Requires local faster-whisper base and Piper model",
)
class TestWP2AdaptiveTurnRealPCM(unittest.TestCase):
    """Real-PCM + Real-Faster-Whisper verification of Scenarios 1–8."""

    @classmethod
    def setUpClass(cls) -> None:
        speech_model.get_whisper_model()
        cls._voice = tts._get_piper_voice()

    def _synth(self, tmp_p: Path, name: str, text: str) -> bytes:
        w = tmp_p / f"{name}.wav"
        with wave.open(str(w), "wb") as wf:
            self._voice.synthesize_wav(text, wf)
        return _wav_to_pcm_16k(w)

    def test_scenarios_1_to_8_real_pcm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            p_short = self._synth(p, "s1", "Chào Berry")
            p_long = self._synth(p, "s2", "Hôm nay mình đi làm từ sáng sớm rồi họp liên tục ba tiếng đồng hồ nên hơi mệt")
            p_part1 = self._synth(p, "s3a", "Mình đang định cuối tuần này")
            p_part2 = self._synth(p, "s3b", "đi Đà Lạt nghỉ ngơi")
            p_hes1 = self._synth(p, "s5a", "À khoan đã")
            p_hes2 = self._synth(p, "s5b", "Chào Berry hôm nay bạn khỏe không")
            p_done = self._synth(p, "s7", "Đúng rồi")
            p_two2 = self._synth(p, "s8b", "Hôm nay bạn khỏe không")

            # 1. Short utterance then stop -> stops promptly (< 2.3s trailing silence), keeps "Chào Berry"
            res1, txt1, _ = _run_adaptive_turn(p_short + _silence_pcm(3.2))
            self.assertEqual(res1.reason, "ok")
            self.assertIn("berry", _fold(txt1))
            self.assertLess(res1.duration, (len(p_short) / 32000.0) + 2.4)

            # 2. Long continuous utterance
            res2, txt2, _ = _run_adaptive_turn(p_long + _silence_pcm(3.2))
            self.assertEqual(res2.reason, "ok")
            self.assertGreater(len(txt2), 20)

            # 3. Long utterance with 1.0s pause then continue -> captures BOTH parts!
            pcm3 = p_part1 + _silence_pcm(1.0) + p_part2 + _silence_pcm(3.2)
            res3, txt3, _ = _run_adaptive_turn(pcm3)
            self.assertEqual(res3.reason, "ok")
            self.assertGreaterEqual(res3.duration, (len(p_part1) + len(p_part2)) / 32000.0 + 0.9)
            self.assertGreater(len(txt3), 15)

            # 4. Incomplete utterance with 2.0s thinking pause then continue -> extended to 2.6s, captures BOTH parts!
            pcm4 = p_part1 + _silence_pcm(2.0) + p_part2 + _silence_pcm(3.2)
            res4, txt4, _ = _run_adaptive_turn(pcm4)
            self.assertEqual(res4.reason, "ok")
            self.assertGreaterEqual(res4.duration, (len(p_part1) + len(p_part2)) / 32000.0 + 1.8)
            self.assertGreater(len(txt4), 15)

            # 5. Mid-sentence hesitation ("À khoan đã" + 1.8s pause + continuation)
            pcm5 = p_hes1 + _silence_pcm(1.8) + p_hes2 + _silence_pcm(3.2)
            res5, txt5, _ = _run_adaptive_turn(pcm5)
            self.assertEqual(res5.reason, "ok")
            self.assertIn("berry", _fold(txt5))

            # 6. Stop mid-sentence and do NOT continue -> bounded exit (~2.6s), never hangs!
            pcm6 = p_part1 + _silence_pcm(4.0)
            res6, txt6, _ = _run_adaptive_turn(pcm6)
            self.assertEqual(res6.reason, "ok")
            self.assertLess(res6.duration, (len(p_part1) / 32000.0) + 3.4)
            self.assertTrue(len(txt6) > 0)

            # 7. Finish speaking then long silence -> terminates cleanly, does not hang
            pcm7 = p_done + _silence_pcm(4.0)
            res7, txt7, _ = _run_adaptive_turn(pcm7)
            self.assertEqual(res7.reason, "ok")
            self.assertLess(res7.duration, (len(p_done) / 32000.0) + 2.4)
            self.assertTrue(len(txt7) > 0)

            # 8. Two consecutive sentences with 0.5s gap -> captured together, no duplicate
            pcm8 = p_short + _silence_pcm(0.5) + p_two2 + _silence_pcm(3.2)
            res8, txt8, _ = _run_adaptive_turn(pcm8)
            self.assertEqual(res8.reason, "ok")
            self.assertIn("berry", _fold(txt8))
            self.assertGreaterEqual(res8.duration, (len(p_short) + len(p_two2)) / 32000.0 + 0.4)


class TestWP2ConversationSafetyScenarios9And10(unittest.TestCase):
    """Real BerryWindow verification of Scenarios 9 (speaking while busy) & 10 (speaking during TTS)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([sys.argv[0]])

    def test_scenarios_9_and_10_safety(self) -> None:
        old_hist, old_cfg, old_db = config.HISTORY_PATH, config.CONFIG_PATH, config.DB_PATH
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            config.HISTORY_PATH = tp / "chat_history.json"
            config.CONFIG_PATH = tp / "face_config.json"
            config.DB_PATH = tp / "berry.db"
            win = berry_app.BerryWindow(
                {"voice_enabled": False, "idle_actions": False, "auto_listen": False, "mic_enabled": True},
                [],
            )
            win._no_persist = True
            try:
                # 9. User speaks while Berry is processing LLM (_busy=True) -> no duplicate ListenWorker or ChatWorker
                win._busy = True
                win._hands_free = True
                win._on_hands_free_speech(b"\x01\x00" * 1600)
                self.assertFalse(win._listening)
                self.assertIsNone(win._listen_worker)
                win._start_listen()
                self.assertFalse(win._listening)
                win._busy = False

                # 10. User speaks while Berry is playing TTS (_speaking=True) -> stops TTS cleanly before listening
                tts_stopped = {"called": False}
                orig_stop = win._voice_engine.stop
                win._voice_engine.stop = lambda: tts_stopped.__setitem__("called", True) or orig_stop()
                started_listen = {"called": False}
                win._start_listen = lambda **kw: started_listen.__setitem__("called", True)
                win._speaking = True
                win._on_barge_in(b"\x01\x00" * 1600)
                self.assertTrue(tts_stopped["called"])
                self.assertFalse(win._speaking)
                self.assertTrue(started_listen["called"])
            finally:
                win.close()
                self.app.processEvents()
                config.HISTORY_PATH, config.CONFIG_PATH, config.DB_PATH = old_hist, old_cfg, old_db


if __name__ == "__main__":
    unittest.main()
