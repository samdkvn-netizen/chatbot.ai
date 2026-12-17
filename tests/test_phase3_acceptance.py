"""Phase 3 Final Acceptance Tests: Piper Deadlock/Concurrency & Camera ROI."""

from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from core import camera_perception, tts


def _skin_bgr_patch(h: int, w: int, y0_frac: float, y1_frac: float, x0_frac: float, x1_frac: float) -> np.ndarray:
    """Create a dark BGR frame with a synthetic YCrCb skin-colored rectangle."""
    camera_perception._ensure_cv()
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    y0, y1 = int(h * y0_frac), int(h * y1_frac)
    x0, x1 = int(w * x0_frac), int(w * x1_frac)
    frame[y0:y1, x0:x1] = (130, 165, 220)
    return frame


class TestPiperDeadlockAndConcurrency(unittest.TestCase):
    def setUp(self) -> None:
        tts.unload_piper_voice(force=True)

    def tearDown(self) -> None:
        tts.unload_piper_voice(force=True)

    def test_1_piper_unload_blocked_while_in_use_and_no_deadlock(self) -> None:
        """_acquire_piper_voice must block unload_piper_voice(force=True) without deadlock."""
        entered = threading.Event()
        release = threading.Event()
        errors: list[BaseException] = []

        def holder():
            try:
                with tts._PIPER_LOCK, tts._acquire_piper_voice() as v:
                    self.assertIsNotNone(v)
                    entered.set()
                    release.wait(timeout=5.0)
            except BaseException as exc:
                errors.append(exc)

        th = threading.Thread(target=holder, daemon=True)
        th.start()
        self.assertTrue(entered.wait(timeout=15.0), "Piper acquire hung (possible deadlock)")

        unload_res = {"val": None, "done": False}

        def try_unload():
            unload_res["val"] = tts.unload_piper_voice(force=True)
            unload_res["done"] = True

        u_th = threading.Thread(target=try_unload, daemon=True)
        u_th.start()
        u_th.join(timeout=5.0)
        self.assertTrue(unload_res["done"], "unload_piper_voice hung while synthesis held _PIPER_LOCK")
        self.assertFalse(unload_res["val"], "Model must NOT be unloaded while in use")
        self.assertTrue(tts.is_piper_loaded())

        release.set()
        th.join(timeout=5.0)
        self.assertFalse(th.is_alive())
        self.assertEqual(errors, [])

        self.assertTrue(tts.unload_piper_voice(force=True))
        self.assertFalse(tts.is_piper_loaded())

    def test_2_piper_concurrent_preview_prewarm_unload_no_deadlock_single_load(self) -> None:
        """Concurrent synthesize_preview, prewarm, and unload must not deadlock or reload unnecessarily."""
        load_calls = {"n": 0}
        orig_loader = tts._load_piper_voice_with_threads

        def counting_loader(*a, **kw):
            load_calls["n"] += 1
            return orig_loader(*a, **kw)

        errors: list[BaseException] = []
        err_lock = threading.Lock()

        with mock.patch.object(tts, "_load_piper_voice_with_threads", side_effect=counting_loader):
            with tempfile.TemporaryDirectory() as tmp:
                tmp_p = Path(tmp)

                def synth_worker(idx: int):
                    try:
                        for j in range(2):
                            out = tmp_p / f"w{idx}_{j}.wav"
                            tts.synthesize_preview("Chào bạn nhé.", emotion="vui", out_path=out)
                            self.assertTrue(out.is_file())
                    except BaseException as exc:
                        with err_lock:
                            errors.append(exc)

                def prewarm_worker():
                    try:
                        for _ in range(3):
                            tts.prewarm()
                    except BaseException as exc:
                        with err_lock:
                            errors.append(exc)

                def unload_worker():
                    try:
                        for _ in range(5):
                            tts.unload_piper_voice(force=False)
                            time.sleep(0.02)
                    except BaseException as exc:
                        with err_lock:
                            errors.append(exc)

                threads = [
                    threading.Thread(target=synth_worker, args=(0,), daemon=True),
                    threading.Thread(target=synth_worker, args=(1,), daemon=True),
                    threading.Thread(target=prewarm_worker, daemon=True),
                    threading.Thread(target=unload_worker, daemon=True),
                ]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=25.0)
                    self.assertFalse(t.is_alive(), "Concurrent Piper thread deadlocked/hung")

                self.assertEqual(errors, [])
                self.assertEqual(load_calls["n"], 1, f"Piper should load once, loaded {load_calls['n']} times")


class TestCameraROIAcceptance(unittest.TestCase):
    def test_1_middle_region_hand_and_wave_detected(self) -> None:
        """Hand in middle region (y=25%..55%) must be detected and trigger WAVE on horizontal reversals."""
        gd = camera_perception.GestureDetector(wave_min_reversals=3, window_s=2.0)
        xs = [(0.15, 0.35), (0.55, 0.75), (0.15, 0.35), (0.55, 0.75), (0.15, 0.35)]
        gestures = []
        t = 10.0
        for x0, x1 in xs:
            frame = _skin_bgr_patch(240, 320, 0.25, 0.55, x0, x1)
            g, cx = gd.detect(frame, t)
            gestures.append(g)
            self.assertIsNotNone(cx)
            t += 0.2
        self.assertIn(camera_perception.Gesture.HAND_PRESENT, gestures)
        self.assertIn(camera_perception.Gesture.WAVE, gestures)

    def test_2_lower_region_rejected_by_60pct_roi(self) -> None:
        """Lower 40% (desk/keyboard zone, y=65%..95%) is intentionally excluded from wave trigger."""
        gd = camera_perception.GestureDetector()
        frame = _skin_bgr_patch(240, 320, 0.65, 0.95, 0.30, 0.70)
        g, cx = gd.detect(frame, 1.0)
        self.assertEqual(g, camera_perception.Gesture.NONE)
        self.assertIsNone(cx)

    def test_3_near_edges_detected(self) -> None:
        """Hands near left and right frame edges in top 60% must still be detected."""
        gd_left = camera_perception.GestureDetector()
        f_left = _skin_bgr_patch(240, 320, 0.15, 0.45, 0.01, 0.20)
        g_l, cx_l = gd_left.detect(f_left, 1.0)
        self.assertEqual(g_l, camera_perception.Gesture.HAND_PRESENT)
        self.assertIsNotNone(cx_l)
        self.assertLess(cx_l, 0.25)

        gd_right = camera_perception.GestureDetector()
        f_right = _skin_bgr_patch(240, 320, 0.15, 0.45, 0.80, 0.99)
        g_r, cx_r = gd_right.detect(f_right, 1.0)
        self.assertEqual(g_r, camera_perception.Gesture.HAND_PRESENT)
        self.assertIsNotNone(cx_r)
        self.assertGreater(cx_r, 0.75)

    def test_4_varied_frame_sizes(self) -> None:
        """GestureDetector must work consistently across varied frame resolutions."""
        for h, w in ((120, 160), (240, 320), (480, 640), (720, 1280)):
            gd = camera_perception.GestureDetector()
            frame = _skin_bgr_patch(h, w, 0.20, 0.50, 0.35, 0.65)
            g, cx = gd.detect(frame, 1.0)
            self.assertEqual(g, camera_perception.Gesture.HAND_PRESENT, f"Failed at {w}x{h}")
            self.assertAlmostEqual(cx, 0.5, delta=0.05)

    def test_5_invalid_frames_do_not_crash(self) -> None:
        """Invalid, empty, tiny, grayscale, or 4-channel frames must safely return (NONE, None)."""
        gd = camera_perception.GestureDetector()
        invalid_inputs = [
            None,
            np.zeros((0, 0, 3), dtype=np.uint8),
            np.zeros((1, 1, 3), dtype=np.uint8),
            np.zeros((240, 320), dtype=np.uint8),
            np.zeros((240, 320, 4), dtype=np.uint8),
        ]
        for bad in invalid_inputs:
            g, cx = gd.detect(bad, 1.0)
            self.assertEqual(g, camera_perception.Gesture.NONE)
            self.assertIsNone(cx)


if __name__ == "__main__":
    unittest.main()
