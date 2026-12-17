#!/usr/bin/env python3
"""Kiểm thử hồi quy P3: P3-BUG-01 (lost-wakeup race) & P3-AUDIO-01 (invalid device index)."""

from __future__ import annotations

import os
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from core import speech_model, vad, wake_word


class _DummyRecognizer:
    def AcceptWaveform(self, raw: bytes) -> bool:
        return False

    def Result(self) -> str:
        return '{"text": ""}'

    def PartialResult(self) -> str:
        return '{"partial": ""}'

    def Reset(self) -> None:
        pass


class _MockPyAudioEnv:
    """Mô phỏng PyAudio có kiểm đếm stream đồng thời và kiểm tra chỉ số thiết bị."""

    def __init__(
        self,
        *,
        devices: list[dict] | None = None,
        device_count_error: Exception | None = None,
        device_info_error: Exception | None = None,
        open_outcomes: list[object] | None = None,
        read_outcomes: list[object] | None = None,
    ) -> None:
        self.devices = (
            list(devices)
            if devices is not None
            else [{"name": "Mock Mic", "maxInputChannels": 1}]
        )
        self.device_count_error = device_count_error
        self.device_info_error = device_info_error
        self.open_outcomes = list(open_outcomes) if open_outcomes is not None else ["ok"]
        self.read_outcomes = list(read_outcomes) if read_outcomes is not None else []
        self.seen_open_indices: list[int | None] = []
        self.open_calls = 0
        self.active_streams = 0
        self.max_concurrent_streams = 0
        self.paInt16 = 8
        self._lock = threading.Lock()
        self._silent = np.zeros(vad.FRAME_SAMPLES, dtype=np.int16).tobytes()

    def make_module(self):
        env = self

        class _Stream:
            def __init__(self) -> None:
                self._closed = False
                with env._lock:
                    env.active_streams += 1
                    env.max_concurrent_streams = max(
                        env.max_concurrent_streams, env.active_streams
                    )

            def read(self, n, exception_on_overflow=False):
                with env._lock:
                    out = env.read_outcomes.pop(0) if env.read_outcomes else "silent"
                if isinstance(out, Exception):
                    raise out
                time.sleep(0.001)
                return env._silent

            def stop_stream(self) -> None:
                pass

            def close(self) -> None:
                if not self._closed:
                    self._closed = True
                    with env._lock:
                        env.active_streams -= 1

        class _PA:
            def get_device_count(self) -> int:
                if env.device_count_error is not None:
                    raise env.device_count_error
                return len(env.devices)

            def get_device_info_by_index(self, idx: int) -> dict:
                if env.device_info_error is not None:
                    raise env.device_info_error
                if idx < 0 or idx >= len(env.devices):
                    raise OSError(f"Invalid device index {idx}")
                return env.devices[idx]

            def open(self, **kwargs):
                idx = kwargs.get("input_device_index")
                with env._lock:
                    env.open_calls += 1
                    env.seen_open_indices.append(idx)
                    out = env.open_outcomes.pop(0) if env.open_outcomes else "ok"
                if isinstance(out, Exception):
                    raise out
                return _Stream()

            def terminate(self) -> None:
                pass

        mod = types.ModuleType("pyaudio")
        mod.PyAudio = _PA
        mod.paInt16 = env.paInt16
        return mod


class WakeWordRaceConditionTests(unittest.TestCase):
    """P3-BUG-01: Kiểm thử đồng bộ hóa Condition, không bao giờ mất wakeup."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([sys.argv[0]])

    def test_1_stop_before_backoff_returns_immediately(self) -> None:
        worker = wake_word.WakeWordWorker(retry_backoffs=(5.0, 10.0))
        worker.stop()
        t0 = time.perf_counter()
        cont = worker._wait_retry_backoff(5.0)
        elapsed = time.perf_counter() - t0
        self.assertFalse(cont)
        self.assertLess(elapsed, 0.05)

    def test_2_stop_immediately_on_recovering_100_iterations(self) -> None:
        """Chạy lặp 100 lần kịch bản gây lỗi lost-wakeup ở P2: phải PASS 100/100 và < 0.5s."""
        max_elapsed = 0.0
        for iteration in range(100):
            env = _MockPyAudioEnv(open_outcomes=[OSError("mic lost")])
            rec_ev = threading.Event()
            with patch.dict(sys.modules, {"pyaudio": env.make_module()}), patch.object(
                speech_model, "is_available", return_value=True
            ), patch.object(
                speech_model, "new_recognizer", return_value=_DummyRecognizer()
            ):
                worker = wake_word.WakeWordWorker(retry_backoffs=(5.0, 10.0))
                worker.status_changed.connect(
                    lambda s, ev=rec_ev: ev.set() if s == "recovering" else None,
                    Qt.ConnectionType.DirectConnection,
                )
                worker.start()
                self.assertTrue(rec_ev.wait(timeout=1.5), f"iter={iteration}")
                t0 = time.perf_counter()
                worker.stop()
                elapsed = time.perf_counter() - t0
                max_elapsed = max(max_elapsed, elapsed)
                self.assertLess(
                    elapsed,
                    0.5,
                    f"Lost wakeup at iter={iteration}: elapsed={elapsed:.3f}s",
                )
                self.assertFalse(worker.isRunning())
                self.assertEqual(env.active_streams, 0)
                self.assertLessEqual(env.max_concurrent_streams, 1)
        self.assertLess(max_elapsed, 0.5)

    def test_3_stop_during_backoff(self) -> None:
        env = _MockPyAudioEnv(open_outcomes=[OSError("mic lost")])
        rec_ev = threading.Event()
        with patch.dict(sys.modules, {"pyaudio": env.make_module()}), patch.object(
            speech_model, "is_available", return_value=True
        ), patch.object(
            speech_model, "new_recognizer", return_value=_DummyRecognizer()
        ):
            worker = wake_word.WakeWordWorker(retry_backoffs=(5.0, 10.0))
            worker.status_changed.connect(
                lambda s: rec_ev.set() if s == "recovering" else None,
                Qt.ConnectionType.DirectConnection,
            )
            worker.start()
            self.assertTrue(rec_ev.wait(timeout=1.5))
            time.sleep(0.05)
            t0 = time.perf_counter()
            worker.stop()
            elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.5)
        self.assertFalse(worker.isRunning())

    def test_4_and_5_pause_on_recovering_then_resume(self) -> None:
        env = _MockPyAudioEnv(open_outcomes=[OSError("temp lost"), "ok"])
        rec_ev = threading.Event()
        listened_ev = threading.Event()
        with patch.dict(sys.modules, {"pyaudio": env.make_module()}), patch.object(
            speech_model, "is_available", return_value=True
        ), patch.object(
            speech_model, "new_recognizer", return_value=_DummyRecognizer()
        ):
            worker = wake_word.WakeWordWorker(retry_backoffs=(5.0, 10.0))
            worker.status_changed.connect(
                lambda s: (
                    rec_ev.set()
                    if s == "recovering"
                    else (listened_ev.set() if s == "listening" else None)
                ),
                Qt.ConnectionType.DirectConnection,
            )
            worker.start()
            self.assertTrue(rec_ev.wait(timeout=1.5))
            t0 = time.perf_counter()
            worker.pause(wait_closed=True)
            self.assertLess(time.perf_counter() - t0, 0.5)
            time.sleep(0.05)
            self.assertEqual(env.open_calls, 1)

            worker.resume()
            self.assertTrue(listened_ev.wait(timeout=1.5))
            worker.stop()
        self.assertEqual(env.active_streams, 0)
        self.assertEqual(env.max_concurrent_streams, 1)

    def test_6_stop_concurrent_with_resume(self) -> None:
        env = _MockPyAudioEnv(open_outcomes=[OSError("lost")])
        rec_ev = threading.Event()
        with patch.dict(sys.modules, {"pyaudio": env.make_module()}), patch.object(
            speech_model, "is_available", return_value=True
        ), patch.object(
            speech_model, "new_recognizer", return_value=_DummyRecognizer()
        ):
            worker = wake_word.WakeWordWorker(retry_backoffs=(5.0, 10.0))
            worker.status_changed.connect(
                lambda s: rec_ev.set() if s == "recovering" else None,
                Qt.ConnectionType.DirectConnection,
            )
            worker.start()
            self.assertTrue(rec_ev.wait(timeout=1.5))
            t_res = threading.Thread(target=worker.resume)
            t0 = time.perf_counter()
            t_res.start()
            worker.stop()
            t_res.join(timeout=1.0)
            elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.5)
        self.assertFalse(worker.isRunning())

    def test_7_and_8_and_9_stop_repeated_and_no_mic_open_after_stop(self) -> None:
        env = _MockPyAudioEnv(open_outcomes=["ok"])
        with patch.dict(sys.modules, {"pyaudio": env.make_module()}), patch.object(
            speech_model, "is_available", return_value=True
        ), patch.object(
            speech_model, "new_recognizer", return_value=_DummyRecognizer()
        ):
            worker = wake_word.WakeWordWorker(retry_backoffs=(2.0, 5.0))
            worker.stop()
            worker.stop()
            worker.start()
            self.assertTrue(worker.wait(1000))
        self.assertEqual(env.open_calls, 0)
        self.assertEqual(env.active_streams, 0)


class AudioDeviceIndexTests(unittest.TestCase):
    """P3-AUDIO-01: Xác thực input_device_index an toàn và fallback mặc định (simulation)."""

    def test_1_none_uses_default_device(self) -> None:
        env = _MockPyAudioEnv()
        mod = env.make_module()
        pa = mod.PyAudio()
        self.assertIsNone(vad.resolve_input_device_index(pa, None))
        st = vad.open_input_stream(pa, mod, device_index=None)
        st.close()
        self.assertEqual(env.seen_open_indices, [None])
        self.assertEqual(env.active_streams, 0)

    def test_2_valid_index_zero_is_preserved(self) -> None:
        env = _MockPyAudioEnv(devices=[{"name": "Mic 0", "maxInputChannels": 1}])
        mod = env.make_module()
        pa = mod.PyAudio()
        self.assertEqual(vad.resolve_input_device_index(pa, 0), 0)
        st = vad.open_input_stream(pa, mod, device_index=0)
        st.close()
        self.assertEqual(env.seen_open_indices, [0])

    def test_3_negative_index_falls_back_to_default(self) -> None:
        env = _MockPyAudioEnv()
        mod = env.make_module()
        pa = mod.PyAudio()
        self.assertIsNone(vad.resolve_input_device_index(pa, -1))
        st = vad.open_input_stream(pa, mod, device_index=-1)
        st.close()
        self.assertEqual(env.seen_open_indices, [None])

    def test_4_index_equal_device_count_falls_back(self) -> None:
        env = _MockPyAudioEnv(devices=[{"name": "Mic 0", "maxInputChannels": 1}])
        mod = env.make_module()
        pa = mod.PyAudio()
        self.assertIsNone(vad.resolve_input_device_index(pa, 1))
        st = vad.open_input_stream(pa, mod, device_index=1)
        st.close()
        self.assertEqual(env.seen_open_indices, [None])

    def test_5_index_greater_than_device_count_never_passed_to_portaudio(self) -> None:
        env = _MockPyAudioEnv(devices=[{"name": "Mic 0", "maxInputChannels": 1}])
        mod = env.make_module()
        pa = mod.PyAudio()
        self.assertIsNone(vad.resolve_input_device_index(pa, 9999))
        st = vad.open_input_stream(pa, mod, device_index=9999)
        st.close()
        self.assertNotIn(9999, env.seen_open_indices)
        self.assertEqual(env.seen_open_indices, [None])

    def test_6_unplugged_device_during_open_falls_back_to_default(self) -> None:
        env = _MockPyAudioEnv(
            devices=[{"name": "USB Mic", "maxInputChannels": 1}],
            open_outcomes=[OSError("USB device unplugged"), "ok"],
        )
        mod = env.make_module()
        pa = mod.PyAudio()
        st = vad.open_input_stream(pa, mod, device_index=0)
        st.close()
        self.assertEqual(env.seen_open_indices, [0, None])
        self.assertEqual(env.active_streams, 0)

    def test_7_device_query_error_falls_back_to_default(self) -> None:
        env = _MockPyAudioEnv(device_count_error=OSError("PortAudio query failed"))
        mod = env.make_module()
        pa = mod.PyAudio()
        self.assertIsNone(vad.resolve_input_device_index(pa, 0))
        st = vad.open_input_stream(pa, mod, device_index=0)
        st.close()
        self.assertEqual(env.seen_open_indices, [None])

    def test_8_output_only_device_falls_back_to_default(self) -> None:
        env = _MockPyAudioEnv(devices=[{"name": "Speaker Only", "maxInputChannels": 0}])
        mod = env.make_module()
        pa = mod.PyAudio()
        self.assertIsNone(vad.resolve_input_device_index(pa, 0))
        st = vad.open_input_stream(pa, mod, device_index=0)
        st.close()
        self.assertEqual(env.seen_open_indices, [None])

    def test_9_and_10_record_utterance_invalid_device_and_all_fail_no_leak(self) -> None:
        env_ok = _MockPyAudioEnv(devices=[{"name": "Mic 0", "maxInputChannels": 1}])
        stop_ev = threading.Event()
        stop_ev.set()
        with patch.dict(sys.modules, {"pyaudio": env_ok.make_module()}):
            res = vad.record_utterance(stop_event=stop_ev, device_index=9999)
        self.assertEqual(res.reason, "stopped")
        self.assertEqual(env_ok.seen_open_indices, [None])
        self.assertEqual(env_ok.active_streams, 0)

        env_fail = _MockPyAudioEnv(
            devices=[{"name": "Mic 0", "maxInputChannels": 1}],
            open_outcomes=[OSError("fail specific"), OSError("fail default")],
        )
        with patch.dict(sys.modules, {"pyaudio": env_fail.make_module()}):
            with self.assertRaises(vad.AudioCaptureError):
                vad.record_utterance(device_index=0)
        self.assertEqual(env_fail.active_streams, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
