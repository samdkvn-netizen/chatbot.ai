"""Unit tests cho cơ chế gọi 2 nhịp -> dỗi tự ẩn xuống khay -> đánh thức trách móc."""

from __future__ import annotations

import os
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from app.proactive_mixin import ProactiveMixin
from core import proactive, state, wake_word
from core.proactive import IdlePoutController, IdlePoutSettings, IdlePoutState


def _ensure_qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class _DummyFace:
    def __init__(self) -> None:
        self.low_power_calls: list[bool] = []
        self.expressions: list[str] = []
        self.actions: list[str] = []
        self.idle_actions: list[bool] = []
        self._expr = "binh_thuong"

    def set_low_power(self, on: bool) -> None:
        self.low_power_calls.append(bool(on))

    def set_expression(self, name: str, **_kwargs) -> None:
        self._expr = name
        self.expressions.append(name)

    def expression(self) -> str:
        return self._expr

    def trigger_action(self, name: str) -> None:
        self.actions.append(name)

    def set_idle_actions(self, on: bool) -> None:
        self.idle_actions.append(bool(on))

    def look(self, *_args, **_kwargs) -> None:
        pass

    def react_expression(self, name: str, **_kwargs) -> None:
        self.set_expression(name)


class _DummyChatWindow:
    def __init__(self) -> None:
        self.visible = False
        self.draft = False
        self.statuses: list[str] = []
        self.notices: list[str] = []
        self.history_updates: list[list] = []

    def isVisible(self) -> bool:
        return self.visible

    def has_draft(self) -> bool:
        return self.draft

    def set_status(self, text: str) -> None:
        self.statuses.append(text)

    def append_system_notice(self, text: str) -> None:
        self.notices.append(text)

    def set_history(self, hist: list) -> None:
        self.history_updates.append(list(hist))


class _DummyTray:
    def __init__(self) -> None:
        self.tooltips: list[str] = []
        self.messages: list[tuple[str, str]] = []

    def setToolTip(self, tip: str) -> None:
        self.tooltips.append(tip)

    def showMessage(self, title: str, msg: str, *_args) -> None:
        self.messages.append((title, msg))


class _Harness(ProactiveMixin):
    """Stub nhẹ mô phỏng BerryApp để test luồng IdlePout + ProactiveMixin không cần UI thật."""

    def __init__(self, *, voice_enabled: bool = True, fullscreen: bool = False) -> None:
        self._closing = False
        self._busy = False
        self._listening = False
        self._speaking = False
        self._quiet_mode = False
        self._voice_enabled = voice_enabled
        self._mic_enabled = True
        self._idle_enabled = True
        self._input_visible = False
        self._last_user_text = ""
        self._history: list[dict] = []
        self._config: dict = {"quiet_hours_enabled": False}
        self._fullscreen_flag = fullscreen
        self._visible = True
        self._shown_normal = 0
        self._hidden_count = 0
        self._started_listen = 0
        self._resumed_wake = 0
        self._spoken: list[tuple[str, str]] = []
        self._emotions: list[tuple[str, float]] = []
        self._queued_actions: list[str] = []

        self._state_manager = state.StateManager()
        self._face = _DummyFace()
        self._chat_window = _DummyChatWindow()
        self._tray_icon = _DummyTray()
        self._toolbar = SimpleNamespace(hide=MagicMock())
        self._control_panel = SimpleNamespace(hide=MagicMock())

        self._proactive = proactive.ProactiveEngine(persist=False)
        self._proactive_state = proactive.ProactiveState.ACTIVE
        self._proactive_speech_active = False
        self._proactive_dialogue_pending = False
        self._proactive_dialogue_worker = None
        self._idle_pout = IdlePoutController(
            IdlePoutSettings(
                enabled=True,
                nudge_1_sec=20.0,
                nudge_2_sec=40.0,
                hide_sec=60.0,
                scold_hold_sec=4.0,
                use_llm_nudge2=False,
                keep_wake_word=True,
            ),
            rng=random.Random(7),
        )
        self._pending_hide_after_pout = False
        self._pending_listen_after_scold = False
        self._pending_pout_nudge2_fallback = None

        self._idle_seconds = 0.0
        self._companion = SimpleNamespace(
            seconds_since_interaction=lambda: self._idle_seconds,
            note_interaction=lambda: setattr(self, "_idle_seconds", 0.0),
            evaluate=lambda **_kw: None,
        )
        self._personality = SimpleNamespace(
            tick=lambda *_a: None,
            mood_label=lambda: "vui",
        )

    def isVisible(self) -> bool:
        return self._visible

    def hide(self) -> None:
        self._visible = False
        self._hidden_count += 1

    def showNormal(self) -> None:
        self._visible = True
        self._shown_normal += 1

    def raise_(self) -> None:
        pass

    def activateWindow(self) -> None:
        pass

    def _is_fullscreen_app_active(self) -> bool:
        return self._fullscreen_flag

    def _ensure_tray_icon(self):
        return self._tray_icon

    def _set_processing_state(self, _st) -> None:
        pass

    def _set_emotion(self, emo: str, hold_seconds: float = 0.0, **_kw) -> None:
        self._emotions.append((emo, hold_seconds))
        self._face.set_expression(emo)

    def _queue_face_action(self, action: str) -> None:
        self._queued_actions.append(action)

    def _speak(self, text: str, emotion: str = "binh_thuong") -> None:
        if self._voice_enabled:
            self._spoken.append((text, emotion))

    def _schedule_reset(self, _sec: float) -> None:
        pass

    def _save_history_async(self) -> None:
        pass

    def _resume_wake_word_later(self, _delay_ms: int | None = None) -> None:
        self._resumed_wake += 1

    def _start_listen(self) -> None:
        self._started_listen += 1


class TestIdlePoutControllerPure(unittest.TestCase):
    """Kiểm thử máy trạng thái thuần Python IdlePoutController."""

    def test_full_cycle_20_40_60_and_contextual_scold(self) -> None:
        ctrl = IdlePoutController(
            IdlePoutSettings(enabled=True, nudge_1_sec=20.0, nudge_2_sec=40.0, hide_sec=60.0),
            rng=random.Random(1),
        )
        self.assertEqual(ctrl.state, IdlePoutState.ACTIVE)

        st, line = ctrl.evaluate(19.0)
        self.assertEqual(st, IdlePoutState.ACTIVE)
        self.assertIsNone(line)

        st, line1 = ctrl.evaluate(20.0)
        self.assertEqual(st, IdlePoutState.NUDGE_1)
        self.assertIsNotNone(line1)
        self.assertEqual(ctrl.snapshot.nudges_sent, 1)
        self.assertEqual(ctrl.snapshot.last_nudge_text, line1.reply)

        st, line2 = ctrl.evaluate(40.0)
        self.assertEqual(st, IdlePoutState.NUDGE_2)
        self.assertIsNotNone(line2)
        self.assertEqual(ctrl.snapshot.nudges_sent, 2)
        self.assertEqual(ctrl.snapshot.last_nudge_text, line2.reply)

        st, hide_line = ctrl.evaluate(60.0)
        self.assertEqual(st, IdlePoutState.HIDING)
        self.assertIsNotNone(hide_line)
        self.assertEqual(hide_line.emotion, "gian_doi")

        ctrl.mark_hidden(now_mono=100.0)
        self.assertEqual(ctrl.state, IdlePoutState.HIDDEN)
        self.assertTrue(ctrl.is_hidden)

        scold = ctrl.wake(now_mono=140.0, source="wake_word")
        self.assertEqual(ctrl.state, IdlePoutState.WAKING_SCOLD)
        self.assertIsNotNone(scold)
        self.assertEqual(scold.emotion, "gian_doi")
        self.assertEqual(scold.action, "cai_yeu")
        self.assertTrue(
            "2" in scold.reply or ctrl.snapshot.last_nudge_text[:12] in scold.reply,
            f"Câu trách móc phải có ngữ cảnh lần gọi hoặc câu cuối: {scold.reply!r}",
        )

        ctrl.finish_scold()
        self.assertEqual(ctrl.state, IdlePoutState.ACTIVE)
        self.assertEqual(ctrl.snapshot.nudges_sent, 0)

    def test_cancel_on_activity_at_nudge1_nudge2_and_hiding(self) -> None:
        ctrl = IdlePoutController(
            IdlePoutSettings(enabled=True, nudge_1_sec=20.0, nudge_2_sec=40.0, hide_sec=60.0),
            rng=random.Random(2),
        )
        ctrl.evaluate(25.0)
        self.assertEqual(ctrl.state, IdlePoutState.NUDGE_1)
        self.assertTrue(ctrl.note_activity())
        self.assertEqual(ctrl.state, IdlePoutState.ACTIVE)

        ctrl.evaluate(25.0)
        ctrl.evaluate(45.0)
        ctrl.evaluate(65.0)
        self.assertEqual(ctrl.state, IdlePoutState.HIDING)
        self.assertTrue(ctrl.note_activity())
        self.assertEqual(ctrl.state, IdlePoutState.ACTIVE)

    def test_non_repeating_lines_across_cycles(self) -> None:
        ctrl = IdlePoutController(
            IdlePoutSettings(enabled=True, nudge_1_sec=20.0, nudge_2_sec=40.0, hide_sec=60.0),
            rng=random.Random(3),
        )
        scolds = []
        for _ in range(3):
            ctrl.evaluate(20.0)
            ctrl.evaluate(40.0)
            ctrl.evaluate(60.0)
            ctrl.mark_hidden()
            scold = ctrl.wake(source="tray")
            self.assertIsNotNone(scold)
            scolds.append(scold.reply)
            ctrl.finish_scold()
        self.assertEqual(len(set(scolds)), 3, f"Không nên lặp lại câu trách móc liên tiếp: {scolds}")

    def test_disabled_and_custom_multiminute_thresholds(self) -> None:
        ctrl = IdlePoutController(
            IdlePoutSettings(enabled=False, nudge_1_sec=20.0, nudge_2_sec=40.0, hide_sec=60.0)
        )
        st, line = ctrl.evaluate(999.0)
        self.assertEqual(st, IdlePoutState.ACTIVE)
        self.assertIsNone(line)

        ctrl.configure(enabled=True, nudge_1_sec=120.0, nudge_2_sec=240.0, hide_sec=360.0)
        self.assertEqual(ctrl.evaluate(60.0), (IdlePoutState.ACTIVE, None))
        self.assertEqual(ctrl.evaluate(120.0)[0], IdlePoutState.NUDGE_1)
        self.assertEqual(ctrl.evaluate(240.0)[0], IdlePoutState.NUDGE_2)
        self.assertEqual(ctrl.evaluate(360.0)[0], IdlePoutState.HIDING)

    def test_edge_cases_busy_quiet_fullscreen_freeze_progression(self) -> None:
        ctrl = IdlePoutController(
            IdlePoutSettings(enabled=True, nudge_1_sec=20.0, nudge_2_sec=40.0, hide_sec=60.0)
        )
        self.assertEqual(ctrl.evaluate(25.0, busy=True), (IdlePoutState.ACTIVE, None))
        self.assertEqual(ctrl.evaluate(25.0, quiet=True), (IdlePoutState.ACTIVE, None))
        self.assertEqual(ctrl.evaluate(25.0, fullscreen=True), (IdlePoutState.ACTIVE, None))


class TestIdlePoutMixinIntegration(unittest.TestCase):
    """Kiểm thử tích hợp ProactiveMixin: ẩn/hiện, Voice off, Giờ yên tĩnh, nhắc lịch, đa kênh."""

    @classmethod
    def setUpClass(cls) -> None:
        _ensure_qapp()

    def test_hide_and_wake_all_channels(self) -> None:
        for src in ("wake_word", "tray", "hotkey", "instance"):
            with self.subTest(source=src):
                h = _Harness(voice_enabled=True)
                with patch("app.proactive_mixin.QTimer.singleShot"):
                    h._idle_seconds = 20.0
                    h._check_proactive()
                    self.assertEqual(h._idle_pout.state, IdlePoutState.NUDGE_1)

                    h._idle_seconds = 40.0
                    h._check_proactive()
                    self.assertEqual(h._idle_pout.state, IdlePoutState.NUDGE_2)

                    h._idle_seconds = 60.0
                    h._check_proactive()
                    self.assertEqual(h._idle_pout.state, IdlePoutState.HIDING)
                    self.assertTrue(h._pending_hide_after_pout)

                    self.assertTrue(h._complete_hide_to_tray())
                    self.assertEqual(h._idle_pout.state, IdlePoutState.HIDDEN)
                    self.assertEqual(h._state_manager.state, state.InteractionState.HIDDEN)
                    self.assertFalse(h.isVisible())
                    self.assertIn(True, h._face.low_power_calls)
                    self.assertGreaterEqual(h._resumed_wake, 1)

                    was_hidden = h.wake_from_hidden(
                        source=src, start_listen=(src == "wake_word")
                    )
                    self.assertTrue(was_hidden)
                    self.assertTrue(h.isVisible())
                    self.assertEqual(h._state_manager.state, state.InteractionState.IDLE)
                    self.assertEqual(h._idle_pout.state, IdlePoutState.WAKING_SCOLD)
                    self.assertEqual(h._face.low_power_calls[-1], False)
                    self.assertEqual(h._emotions[-1][0], "gian_doi")
                    if src == "wake_word":
                        self.assertTrue(h._pending_listen_after_scold)

    def test_voice_off_skips_tts_but_still_hides_and_wakes(self) -> None:
        h = _Harness(voice_enabled=False)
        with patch("app.proactive_mixin.QTimer.singleShot"):
            h._idle_seconds = 20.0
            h._check_proactive()
            h._idle_seconds = 40.0
            h._check_proactive()
            h._idle_seconds = 60.0
            h._check_proactive()
            self.assertEqual(len(h._spoken), 0)
            self.assertTrue(h._complete_hide_to_tray())
            self.assertFalse(h.isVisible())

            h.wake_from_hidden(source="tray")
            self.assertTrue(h.isVisible())
            self.assertEqual(len(h._spoken), 0)
            self.assertTrue(len(h._chat_window.statuses) >= 1)

    def test_draft_typing_quiet_hours_and_fullscreen_block_pout(self) -> None:
        h = _Harness()
        h._chat_window.visible = True
        h._chat_window.draft = True
        h._idle_seconds = 65.0
        h._check_proactive()
        self.assertEqual(h._idle_pout.state, IdlePoutState.ACTIVE)

        h._chat_window.draft = False
        h._config = {"quiet_hours_enabled": True, "quiet_hours_start": 0, "quiet_hours_end": 23}
        with patch.object(h, "_in_quiet_hours", return_value=True):
            h._check_proactive()
            self.assertEqual(h._idle_pout.state, IdlePoutState.ACTIVE)

        h._fullscreen_flag = True
        with patch.object(h, "_in_quiet_hours", return_value=False):
            h._check_proactive()
            self.assertEqual(h._idle_pout.state, IdlePoutState.ACTIVE)

    def test_reminder_while_hidden_still_delivers_toast_and_history(self) -> None:
        h = _Harness(voice_enabled=True)
        with patch("app.proactive_mixin.QTimer.singleShot"):
            h._idle_seconds = 20.0
            h._check_proactive()
            h._idle_seconds = 40.0
            h._check_proactive()
            h._idle_seconds = 60.0
            h._check_proactive()
            h._complete_hide_to_tray()
            self.assertEqual(h._state_manager.state, state.InteractionState.HIDDEN)

            ok = h.on_reminder(
                {"title": "Nhắc họp", "message": "15 phút nữa họp nhóm", "kind": "reminder", "items": []}
            )
            self.assertTrue(ok)
            self.assertEqual(len(h._tray_icon.messages), 1)
            self.assertEqual(len(h._chat_window.notices), 1)
            self.assertTrue(any("15 phút nữa họp nhóm" in item["content"] for item in h._history))

    def test_short_wake_word_berry_matches_without_false_positives(self) -> None:
        self.assertTrue(wake_word.match_wake_phrase("berry"))
        self.assertTrue(wake_word.match_wake_phrase("bê ri"))
        self.assertTrue(wake_word.match_wake_phrase("berry ơi"))
        self.assertFalse(wake_word.match_wake_phrase("[unk]"))
        self.assertFalse(wake_word.match_wake_phrase("ơi"))
        self.assertFalse(wake_word.match_wake_phrase("xin chào"))

    def test_global_hotkey_register_and_unregister_win32_mock(self) -> None:
        import berry_app

        stub = SimpleNamespace(
            _idle_pout=IdlePoutController(IdlePoutSettings(hotkey="Ctrl+Alt+B")),
            _global_hotkey_filter=None,
            _global_hotkey_id=None,
            wake_from_hidden=MagicMock(),
        )
        fake_user32 = MagicMock()
        fake_user32.RegisterHotKey.return_value = 1
        fake_user32.UnregisterHotKey.return_value = 1
        fake_app = MagicMock()

        with patch.object(berry_app.os, "name", "nt"), patch(
            "ctypes.windll", SimpleNamespace(user32=fake_user32), create=True
        ), patch.object(berry_app.QApplication, "instance", return_value=fake_app):
            ok = berry_app.BerryWindow._register_global_hotkey(stub, fake_app)
            self.assertTrue(ok)
            self.assertIsNotNone(stub._global_hotkey_filter)
            self.assertEqual(stub._global_hotkey_id, 0xB311)
            fake_user32.RegisterHotKey.assert_called_once()
            fake_app.installNativeEventFilter.assert_called_once_with(
                stub._global_hotkey_filter
            )

            berry_app.BerryWindow._unregister_global_hotkey(stub)
            self.assertIsNone(stub._global_hotkey_filter)
            self.assertIsNone(stub._global_hotkey_id)
            fake_app.removeNativeEventFilter.assert_called_once()
            fake_user32.UnregisterHotKey.assert_called_once_with(None, 0xB311)

        # Trên non-Windows phải trả False an toàn, không lỗi NameError
        with patch.object(berry_app.os, "name", "posix"):
            self.assertFalse(
                berry_app.BerryWindow._register_global_hotkey(stub, fake_app)
            )


if __name__ == "__main__":
    unittest.main()
