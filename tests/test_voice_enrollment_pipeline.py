"""Kiểm thử end-to-end luồng Voice Enrollment & Speaker Recognition (offline)."""

from __future__ import annotations

import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np
from PySide6.QtWidgets import QApplication

from core import config, speaker_recognition, speaker_ubm, speech_model, stt, vad


def _ensure_qt_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _load_wav_16k_pcm(path: Path, *, gain: float = 1.0) -> bytes:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    pcm = np.clip(arr * gain, -32768, 32767).astype(np.int16).tobytes()
    if sr != 16000:
        pcm = vad.resample_pcm_16k(pcm, sr)
    return pcm


def _make_voice_pcm(f0: float, *, seconds: float = 1.2, seed: int = 1, gain: float = 1.0) -> bytes:
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * 16000), dtype=np.float32) / 16000.0
    sig = (
        0.45 * np.sin(2.0 * np.pi * f0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
        + 0.12 * np.sin(2.0 * np.pi * 3.0 * f0 * t)
    )
    sig += rng.normal(0.0, 0.015, size=t.shape).astype(np.float32)
    return np.clip(sig * 18000.0 * gain, -32768, 32767).astype(np.int16).tobytes()


class _FakeStream:
    def __init__(self, frames: list[bytes]) -> None:
        self._frames = list(frames)
        self._idx = 0

    def read(self, _n: int, exception_on_overflow: bool = False) -> bytes:
        if self._idx < len(self._frames):
            out = self._frames[self._idx]
            self._idx += 1
            return out
        return self._frames[-1]

    def stop_stream(self) -> None:
        pass

    def close(self) -> None:
        pass


class _FakePyAudioMod:
    paInt16 = 8

    def __init__(self, frames: list[bytes], *, native_rate: int = 44100) -> None:
        self._frames = frames
        self._native_rate = native_rate

    def PyAudio(self):  # noqa: N802
        outer = self

        class _PA:
            def get_device_count(self) -> int:
                return 1

            def get_default_input_device_info(self) -> dict:
                return {
                    "index": 0,
                    "name": "Fake Digital Mic",
                    "maxInputChannels": 1,
                    "defaultSampleRate": float(outer._native_rate),
                }

            def get_device_info_by_index(self, _idx: int) -> dict:
                return self.get_default_input_device_info()

            def open(self, **_kwargs):
                return _FakeStream(outer._frames)

            def terminate(self) -> None:
                pass

        return _PA()


class TestVoiceEnrollmentPipeline(unittest.TestCase):
    def test_probe_accepts_quiet_digital_mic_and_rejects_all_zero(self) -> None:
        quiet_frame = (np.ones(vad.FRAME_SAMPLES, dtype=np.int16)).tobytes()
        probe_quiet = vad.probe_input_device(
            seconds=0.3,
            pyaudio_mod=_FakePyAudioMod([quiet_frame]),
        )
        self.assertTrue(probe_quiet.ok)
        self.assertEqual(probe_quiet.reason, "quiet")
        self.assertFalse(probe_quiet.all_zero)
        self.assertGreaterEqual(probe_quiet.max_abs, 1)

        zero_frame = np.zeros(vad.FRAME_SAMPLES, dtype=np.int16).tobytes()
        probe_zero = vad.probe_input_device(
            seconds=0.3,
            pyaudio_mod=_FakePyAudioMod([zero_frame]),
        )
        self.assertFalse(probe_zero.ok)
        self.assertEqual(probe_zero.reason, "no_signal")
        self.assertTrue(probe_zero.all_zero)

    def test_resample_pcm_16k_preserves_duration(self) -> None:
        src_rate = 48000
        t = np.arange(src_rate, dtype=np.float32) / float(src_rate)
        raw_48k = np.clip(np.sin(2.0 * np.pi * 220.0 * t) * 16000.0, -32768, 32767).astype(np.int16).tobytes()
        pcm_16k = vad.resample_pcm_16k(raw_48k, src_rate)
        self.assertEqual(len(pcm_16k), 16000 * 2)

    def test_embedding_gain_invariance_save_load_and_matching(self) -> None:
        sig_dir = config.BASE / "data" / "voice" / "comparison" / "signature"
        vivos_dir = config.BASE / "data" / "voice" / "comparison" / "vivos_scan"
        if sig_dir.is_dir() and len(list(sig_dir.glob("*.wav"))) >= 5:
            sig_files = sorted(sig_dir.glob("*.wav"))
            enroll_pcms = [_load_wav_16k_pcm(p) for p in sig_files[:4]]
            heldout_pcm = _load_wav_16k_pcm(sig_files[4])
            heldout_quiet_pcm = _load_wav_16k_pcm(sig_files[4], gain=0.12)
            other_pcm = _load_wav_16k_pcm(sorted(vivos_dir.glob("*.wav"))[2])
        else:
            enroll_pcms = [_make_voice_pcm(145.0 + i, seed=10 + i) for i in range(4)]
            heldout_pcm = _make_voice_pcm(146.0, seed=20)
            heldout_quiet_pcm = _make_voice_pcm(146.0, seed=21, gain=0.12)
            other_pcm = _make_voice_pcm(320.0, seed=99)

        embeddings: list[np.ndarray] = []
        for pcm in enroll_pcms:
            q = speaker_recognition.analyze_sample(pcm)
            self.assertTrue(q.ok, q.message)
            self.assertIsNotNone(q.embedding)
            assert q.embedding is not None
            self.assertTrue(np.all(np.isfinite(q.embedding)))
            self.assertAlmostEqual(float(np.linalg.norm(q.embedding)), 1.0, places=4)
            embeddings.append(q.embedding)

        with tempfile.TemporaryDirectory(prefix="berry_enroll_test_") as td:
            vp_path = Path(td) / "owner_voiceprint.bin"
            mgr = speaker_recognition.SpeakerProfileManager(vp_path)
            self.assertTrue(mgr.save_samples(embeddings))
            self.assertTrue(mgr.reload())
            self.assertEqual(mgr.sample_count, len(embeddings))

            mgr2 = speaker_recognition.SpeakerProfileManager(vp_path)
            self.assertTrue(mgr2.is_enrolled)
            self.assertEqual(mgr2.sample_count, len(embeddings))

            lbl_same, sc_same = mgr2.verify_pcm(heldout_pcm)
            self.assertEqual(lbl_same, speaker_recognition.SPEAKER_OWNER, f"score={sc_same}")
            lbl_quiet, sc_quiet = mgr2.verify_pcm(heldout_quiet_pcm)
            self.assertEqual(lbl_quiet, speaker_recognition.SPEAKER_OWNER, f"score={sc_quiet}")

            lbl_other, sc_other = mgr2.verify_pcm(other_pcm)
            self.assertNotEqual(lbl_other, speaker_recognition.SPEAKER_OWNER, f"score={sc_other}")

            zeros_pcm = np.zeros(16000, dtype=np.int16).tobytes()
            short_pcm = _make_voice_pcm(145.0, seconds=0.1)
            rng = np.random.default_rng(7)
            noise_pcm = rng.integers(-5000, 5000, size=16000, dtype=np.int16).tobytes()
            for bad_pcm in (zeros_pcm, short_pcm, noise_pcm):
                lbl_bad, _ = mgr2.verify_pcm(bad_pcm)
                self.assertEqual(lbl_bad, speaker_recognition.SPEAKER_UNKNOWN)

    def test_ubm_profile_roundtrip_and_quality_gate(self) -> None:
        base = config.BASE / "data" / "voice" / "comparison"
        if not speaker_ubm.UBM_PATH.is_file() or not (base / "vivos_s000").is_dir():
            self.skipTest("Thiếu UBM hoặc kho giọng vivos_s000")
        frames = []
        for i in (1, 2, 3):
            pcm = _load_wav_16k_pcm(base / "vivos_s000" / f"sentence_{i}.wav")
            fr = speaker_ubm.extract_speaker_frames(pcm)
            self.assertIsNotNone(fr.frames, fr.detail)
            assert fr.frames is not None
            frames.append(fr.frames)

        with tempfile.TemporaryDirectory(prefix="berry_ubm_test_") as td:
            vp_path = Path(td) / "owner_voiceprint.bin"
            mgr = speaker_recognition.SpeakerProfileManager(vp_path)
            self.assertTrue(mgr.save_frames(frames), mgr.last_error)
            info = mgr.profile_info()
            self.assertEqual(info["engine"], "ubm")
            self.assertEqual(info["dim"], speaker_ubm.FEATURE_DIM)
            self.assertEqual(info["samples"], 3)

            reloaded = speaker_recognition.SpeakerProfileManager(vp_path)
            self.assertTrue(reloaded.is_enrolled)
            self.assertEqual(reloaded.profile_engine, "ubm")
            self.assertEqual(reloaded.sample_count, 3)

            def _verify(path: Path) -> tuple[str, float]:
                return reloaded.verify_pcm(_load_wav_16k_pcm(path))

            owner_label, owner_score = _verify(base / "vivos_scan" / "scan_speaker_000.wav")
            self.assertEqual(owner_label, speaker_recognition.SPEAKER_OWNER, owner_score)
            for sid in (1, 3):
                label, score = _verify(base / "vivos_scan" / f"scan_speaker_{sid:03d}.wav")
                self.assertNotEqual(
                    label, speaker_recognition.SPEAKER_OWNER, f"spk{sid} score={score}"
                )
            far_label, far_score = _verify(base / "vivos_scan" / "scan_speaker_007.wav")
            self.assertEqual(far_label, speaker_recognition.SPEAKER_OTHER, far_score)

            zeros = np.zeros(16000, dtype=np.int16).tobytes()
            short = _load_wav_16k_pcm(base / "vivos_s000" / "sentence_1.wav")[: 16000]
            rng = np.random.default_rng(7)
            noise = rng.integers(-5000, 5000, size=16000, dtype=np.int16).tobytes()
            for bad_pcm in (zeros, short, noise):
                label, _ = reloaded.verify_pcm(bad_pcm)
                self.assertEqual(label, speaker_recognition.SPEAKER_UNKNOWN)

        not_enough = speaker_recognition.SpeakerProfileManager(
            Path(tempfile.gettempdir()) / "berry_not_enough.bin"
        )
        try:
            self.assertFalse(not_enough.save_frames(frames[:2]))
            self.assertEqual(not_enough.last_error, "not_enough_samples")
        finally:
            not_enough.delete_profile()

    def test_vad_detects_dither_and_all_zero_separately(self) -> None:
        dither_frames = [np.ones(vad.FRAME_SAMPLES, dtype=np.int16).tobytes()] * 10
        res_dither = vad.record_utterance_from_frames(dither_frames, initial_timeout=2.0)
        self.assertEqual(res_dither.reason, "silent_input")
        self.assertFalse(res_dither.all_zero)
        self.assertLessEqual(res_dither.max_abs, 2)

        zero_frames = [np.zeros(vad.FRAME_SAMPLES, dtype=np.int16).tobytes()] * 20
        res_zero = vad.record_utterance_from_frames(zero_frames, initial_timeout=0.3)
        self.assertEqual(res_zero.reason, "no_signal")
        self.assertTrue(res_zero.all_zero)

    def test_auto_select_skips_dither_default_device(self) -> None:
        dither = np.ones(vad.FRAME_SAMPLES, dtype=np.int16).tobytes()
        speech = _make_voice_pcm(165.0, seconds=vad.FRAME_MS / 1000.0, seed=3)
        speech_frame = (
            np.frombuffer(speech, dtype=np.int16)[: vad.FRAME_SAMPLES].tobytes()
        )

        class _TwoDeviceMod:
            paInt16 = 8

            def PyAudio(self):  # noqa: N802
                class _PA:
                    def get_device_count(self) -> int:
                        return 2

                    def get_default_input_device_info(self) -> dict:
                        return {
                            "index": 0,
                            "name": "Default Virtual Mic",
                            "maxInputChannels": 1,
                            "defaultSampleRate": 16000.0,
                        }

                    def get_device_info_by_index(self, idx: int) -> dict:
                        if idx == 0:
                            return self.get_default_input_device_info()
                        return {
                            "index": 1,
                            "name": "USB Microphone",
                            "maxInputChannels": 1,
                            "defaultSampleRate": 48000.0,
                        }

                    def open(self, **kwargs):
                        idx = kwargs.get("input_device_index")
                        frame = speech_frame if idx == 1 else dither
                        return _FakeStream([frame])

                    def terminate(self) -> None:
                        pass

                return _PA()

        mod = _TwoDeviceMod()
        pa = mod.PyAudio()
        selected, stats = vad.select_input_device(pa, mod, seconds=0.2)
        self.assertEqual(selected, 1)
        self.assertIsNotNone(stats)
        assert stats is not None
        self.assertGreater(stats["max_abs"], 2)

    def test_enroll_worker_emits_clear_states_and_verifies_profile(self) -> None:
        _ensure_qt_app()
        pcms = [_make_voice_pcm(150.0 + i, seed=30 + i) for i in range(3)]
        call_idx = {"n": 0}

        def _fake_record(**kwargs):
            on_open = kwargs.get("on_stream_opened")
            on_speech = kwargs.get("on_speech_start")
            if on_open:
                on_open(16000, 1)
            if on_speech:
                on_speech()
            pcm = pcms[call_idx["n"]]
            call_idx["n"] += 1
            return vad.CaptureResult(
                pcm=pcm,
                duration=1.2,
                reason="ok",
                sample_rate=16000,
                rms_db=-18.0,
                peak_db=-10.0,
                voiced_frames=36,
                all_zero=False,
            )

        with tempfile.TemporaryDirectory(prefix="berry_worker_test_") as td:
            vp_path = Path(td) / "owner_voiceprint.bin"
            mgr = speaker_recognition.SpeakerProfileManager(vp_path)
            progress_msgs: list[str] = []
            completed_res: list[tuple[bool, str]] = []

            with (
                mock.patch.object(
                    vad,
                    "probe_input_device",
                    return_value=vad.MicrophoneProbe(True, "ok", "Micro sẵn sàng (16000 Hz).", sample_rate=16000),
                ),
                mock.patch.object(vad, "record_utterance", side_effect=_fake_record),
                mock.patch.object(speaker_recognition, "get_manager", return_value=mgr),
            ):
                worker = speaker_recognition.SpeakerEnrollWorker(sample_total=3, max_attempts=2)
                worker.progress.connect(lambda _c, _t, m: progress_msgs.append(m))
                worker.completed.connect(lambda ok, m: completed_res.append((ok, m)))
                worker.run()

            self.assertEqual(len(completed_res), 1)
            self.assertTrue(completed_res[0][0], completed_res[0][1])
            self.assertIn("Lưu hồ sơ thành công", completed_res[0][1])
            joined = "\n".join(progress_msgs)
            self.assertIn("Đang mở microphone", joined)
            self.assertIn("Đang thu âm", joined)
            self.assertIn("Đã phát hiện giọng nói", joined)
            self.assertIn("Đang tạo hồ sơ", joined)
            self.assertTrue(mgr.is_enrolled)
            self.assertEqual(mgr.profile_engine, "ubm")
            self.assertEqual(mgr.sample_count, 3)

    def test_evaluate_stt_trial_is_honest_and_strict_on_vietnamese(self) -> None:
        self.assertEqual(stt.evaluate_stt_trial("Chào Berry."), (True, "Đúng chính xác"))
        self.assertEqual(stt.evaluate_stt_trial("chào berry!"), (True, "Đúng chính xác"))
        self.assertEqual(stt.evaluate_stt_trial("Chao Berry"), (False, "Nhận sai dấu tiếng Việt"))
        self.assertEqual(stt.evaluate_stt_trial("Chảo Berry"), (False, "Nhận sai dấu tiếng Việt"))
        self.assertEqual(stt.evaluate_stt_trial("Berry"), (False, "Mất từ 'Chào'"))
        self.assertEqual(stt.evaluate_stt_trial("Chào"), (False, "Mất từ 'Berry'"))
        self.assertEqual(stt.evaluate_stt_trial("bài viết"), (False, "Nhận thành câu khác"))
        self.assertEqual(
            stt.evaluate_stt_trial("", speech_detected=False),
            (False, "Không phát hiện giọng nói"),
        )

    def test_stt_test_worker_3_trials_honest_reporting_and_statuses(self) -> None:
        _ensure_qt_app()
        sample_pcm = _make_voice_pcm(160.0, seconds=0.9, seed=55)
        fake_transcripts = iter(["Chào Berry.", "Chảo Berry", ""])
        trial_idx = {"n": 0}

        def _fake_record(**kwargs):
            trial_idx["n"] += 1
            on_open = kwargs.get("on_stream_opened")
            on_speech = kwargs.get("on_speech_start")
            if on_open:
                on_open(16000, 1)
            if trial_idx["n"] == 3:
                return vad.CaptureResult(b"", 8.0, "timeout", peak_db=-65.0, all_zero=False)
            if on_speech:
                on_speech()
            return vad.CaptureResult(sample_pcm, 0.9, "ok", rms_db=-18.0, peak_db=-10.0, voiced_frames=24)

        statuses: list[str] = []
        trials: list[tuple[int, bool, str, str]] = []
        summaries: list[tuple[int, int, str]] = []

        with (
            mock.patch.object(speech_model, "is_available", return_value=True),
            mock.patch.object(speech_model, "active_stt_engine", return_value="faster-whisper (base, int8, vi, offline)"),
            mock.patch.object(
                vad,
                "probe_input_device",
                return_value=vad.MicrophoneProbe(True, "ok", "ok", name="Test Mic", sample_rate=16000, channels=1),
            ),
            mock.patch.object(vad, "record_utterance", side_effect=_fake_record),
            mock.patch.object(speech_model, "transcribe_pcm", side_effect=lambda _pcm: next(fake_transcripts)),
        ):
            worker = stt.STTTestWorker(trials=3, target_phrase="Chào Berry")
            worker.status_update.connect(statuses.append)
            worker.trial_completed.connect(lambda i, ok, txt, r: trials.append((i, ok, txt, r)))
            worker.summary_ready.connect(lambda p, t, s: summaries.append((p, t, s)))
            worker.run()

        self.assertEqual(len(trials), 3)
        self.assertEqual(trials[0][:3], (1, True, "Chào Berry."))
        self.assertEqual(trials[1][:3], (2, False, "Chảo Berry"))
        self.assertEqual(trials[2][:3], (3, False, ""))
        self.assertEqual(len(summaries), 1)
        self.assertEqual(summaries[0][:2], (1, 3))
        joined_status = "\n".join(statuses)
        self.assertIn("Microphone đang hoạt động", joined_status)
        self.assertIn("Đang thu âm", joined_status)
        self.assertIn("Đã phát hiện giọng nói", joined_status)
        self.assertIn("Đang chuyển giọng nói thành văn bản", joined_status)

    def test_stt_test_worker_all_failed_never_claims_pass(self) -> None:
        _ensure_qt_app()
        sample_pcm = _make_voice_pcm(160.0, seconds=0.9, seed=77)
        summaries: list[tuple[int, int, str]] = []

        with (
            mock.patch.object(speech_model, "is_available", return_value=True),
            mock.patch.object(speech_model, "active_stt_engine", return_value="faster-whisper (base, int8, vi, offline)"),
            mock.patch.object(
                vad,
                "probe_input_device",
                return_value=vad.MicrophoneProbe(True, "ok", "ok", name="Test Mic", sample_rate=16000, channels=1),
            ),
            mock.patch.object(
                vad,
                "record_utterance",
                return_value=vad.CaptureResult(sample_pcm, 0.9, "ok", rms_db=-18.0, peak_db=-10.0, voiced_frames=24),
            ),
            mock.patch.object(speech_model, "transcribe_pcm", return_value="bài viết"),
        ):
            worker = stt.STTTestWorker(trials=3, target_phrase="Chào Berry")
            worker.summary_ready.connect(lambda p, t, s: summaries.append((p, t, s)))
            worker.run()

        self.assertEqual(len(summaries), 1)
        self.assertEqual(summaries[0][:2], (0, 3))
        self.assertIn("chưa đạt yêu cầu", summaries[0][2])
        self.assertIn("bài viết", summaries[0][2])


if __name__ == "__main__":
    unittest.main(verbosity=2)
