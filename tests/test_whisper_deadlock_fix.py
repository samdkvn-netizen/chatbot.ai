"""Timeout-guarded tests for Faster-Whisper deadlock fix in core/speech_model.py."""

from __future__ import annotations

import threading
import time
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np

from core import speech_model

ROOT = Path(__file__).resolve().parents[1]


def _run_with_timeout(fn, timeout_s: float = 15.0):
    """Run fn in a daemon thread with strict timeout (never waits infinitely)."""
    result = {"value": None, "error": None, "done": False}

    def target():
        try:
            result["value"] = fn()
        except BaseException as exc:
            result["error"] = exc
        finally:
            result["done"] = True

    th = threading.Thread(target=target, daemon=True)
    th.start()
    th.join(timeout=timeout_s)
    if not result["done"]:
        raise TimeoutError(f"Operation timed out after {timeout_s}s (possible deadlock)")
    if result["error"] is not None:
        raise result["error"]
    return result["value"]


class TestWhisperDeadlockFix(unittest.TestCase):
    def setUp(self) -> None:
        speech_model.unload_whisper_model(force=True)
        with speech_model._WHISPER_LOCK:
            speech_model._WHISPER_CHECKED = False
            speech_model._WHISPER_AVAILABLE = False

    def tearDown(self) -> None:
        speech_model.unload_whisper_model(force=True)

    def test_1_whisper_available_no_hang(self) -> None:
        avail = _run_with_timeout(speech_model.whisper_available, timeout_s=10.0)
        self.assertIsInstance(avail, bool)
        self.assertTrue(speech_model._WHISPER_CHECKED)

    def test_2_get_whisper_model_cold_before_available_no_deadlock(self) -> None:
        """Exact regression test for the _WHISPER_LOCK nested deadlock."""
        class FakeWhisperModel:
            def __init__(self, *args, **kwargs):
                self.args = args
                self.kwargs = kwargs

        fake_mod = mock.MagicMock()
        fake_mod.WhisperModel = FakeWhisperModel

        with mock.patch.dict("sys.modules", {"faster_whisper": fake_mod}), mock.patch.object(
            speech_model, "_whisper_cache_present", return_value=True
        ):
            self.assertFalse(speech_model._WHISPER_CHECKED)
            model = _run_with_timeout(speech_model.get_whisper_model, timeout_s=20.0)
            self.assertIsInstance(model, FakeWhisperModel)
            self.assertTrue(speech_model.is_whisper_loaded())
            self.assertTrue(speech_model._WHISPER_CHECKED)

    def test_3_concurrent_get_whisper_model_single_instance(self) -> None:
        """Multiple threads calling get_whisper_model concurrently must construct only 1 instance."""
        created_count = {"n": 0}
        count_lock = threading.Lock()

        class FakeWhisperModel:
            def __init__(self, *args, **kwargs):
                time.sleep(0.05)
                with count_lock:
                    created_count["n"] += 1

        fake_mod = mock.MagicMock()
        fake_mod.WhisperModel = FakeWhisperModel

        with mock.patch.dict("sys.modules", {"faster_whisper": fake_mod}), mock.patch.object(
            speech_model, "_whisper_cache_present", return_value=True
        ):
            barrier = threading.Barrier(6)
            results: list[object] = []
            errors: list[BaseException] = []
            res_lock = threading.Lock()

            def worker():
                try:
                    barrier.wait(timeout=5.0)
                    m = speech_model.get_whisper_model()
                    with res_lock:
                        results.append(m)
                except BaseException as exc:
                    with res_lock:
                        errors.append(exc)

            threads = [threading.Thread(target=worker, daemon=True) for _ in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)
                self.assertFalse(t.is_alive(), "Concurrent thread hung (deadlock)")

            self.assertEqual(errors, [])
            self.assertEqual(len(results), 6)
            self.assertEqual(created_count["n"], 1, "WhisperModel must be loaded exactly once")
            self.assertEqual(len({id(m) for m in results}), 1)

    def test_4_transcribe_pcm_whisper_cold_no_deadlock(self) -> None:
        """Calling transcribe_pcm_whisper from cold state must not deadlock."""
        wake_wav = ROOT / "models" / "wake" / "berry_oi_vais1000.wav"
        if wake_wav.is_file():
            with wave.open(str(wake_wav), "rb") as wf:
                sr = wf.getframerate()
                raw = wf.readframes(wf.getnframes())
            pcm = np.frombuffer(raw, dtype=np.int16)
            if sr != 16000:
                dur = len(pcm) / float(sr)
                x_old = np.linspace(0.0, 1.0, len(pcm), endpoint=False)
                x_new = np.linspace(0.0, 1.0, int(round(dur * 16000)), endpoint=False)
                pcm = np.interp(x_new, x_old, pcm.astype(np.float32)).astype(np.int16)
            pcm_bytes = pcm.tobytes()
        else:
            pcm_bytes = (np.zeros(8000, dtype=np.int16)).tobytes()

        self.assertFalse(speech_model._WHISPER_CHECKED)
        text = _run_with_timeout(
            lambda: speech_model.transcribe_pcm_whisper(pcm_bytes, sample_rate=16000),
            timeout_s=25.0,
        )
        self.assertIsInstance(text, str)

    def test_5_unload_while_in_use_is_safe(self) -> None:
        """unload_whisper_model(force=True) while another thread holds _acquire_whisper_model must not unload or error."""
        class FakeWhisperModel:
            def __init__(self, *args, **kwargs):
                pass

        fake_mod = mock.MagicMock()
        fake_mod.WhisperModel = FakeWhisperModel

        entered = threading.Event()
        release = threading.Event()
        errors: list[BaseException] = []

        with mock.patch.dict("sys.modules", {"faster_whisper": fake_mod}), mock.patch.object(
            speech_model, "_whisper_cache_present", return_value=True
        ):
            def holder():
                try:
                    with speech_model._acquire_whisper_model() as m:
                        self.assertIsInstance(m, FakeWhisperModel)
                        entered.set()
                        release.wait(timeout=5.0)
                except BaseException as exc:
                    errors.append(exc)

            th = threading.Thread(target=holder, daemon=True)
            th.start()
            self.assertTrue(entered.wait(timeout=15.0), "Holder thread did not acquire model in time")

            unloaded_during_use = _run_with_timeout(
                lambda: speech_model.unload_whisper_model(force=True), timeout_s=5.0
            )
            self.assertFalse(unloaded_during_use)
            self.assertTrue(speech_model.is_whisper_loaded())

            release.set()
            th.join(timeout=5.0)
            self.assertFalse(th.is_alive())
            self.assertEqual(errors, [])

            unloaded_after = _run_with_timeout(
                lambda: speech_model.unload_whisper_model(force=True), timeout_s=5.0
            )
            self.assertTrue(unloaded_after)
            self.assertFalse(speech_model.is_whisper_loaded())


if __name__ == "__main__":
    unittest.main()
