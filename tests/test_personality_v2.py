"""Kiểm thử Berry Personality 2.0: nhịp idle 10s/15s/15-25s, ngữ cảnh, biểu cảm và tranh luận."""

from __future__ import annotations

import random
import unittest

from core import config, personality, proactive
from face.screen_face import ACTIONS


class _Clock:
    def __init__(self, start: float = 0.0) -> None:
        self.value = start

    def __call__(self) -> float:
        return self.value


class TestPersonalityV2(unittest.TestCase):
    def test_idle_cadence_10s_15s_15_to_25s(self) -> None:
        clock = _Clock(100.0)
        engine = proactive.ProactiveEngine(
            settings=proactive.ProactiveSettings(),
            rng=random.Random(7),
            clock=clock,
            persist=False,
        )
        self.assertEqual(engine.state_for_ui(2.0), proactive.ProactiveState.ACTIVE)
        self.assertEqual(engine.state_for_ui(5.0), proactive.ProactiveState.WAITING)
        self.assertEqual(proactive.canonical_stage(engine.state_for_ui(5.0)), "IDLE_WAITING")
        self.assertFalse(engine.should_emit(105.0, idle_seconds=5.0))

        self.assertEqual(engine.state_for_ui(10.0), proactive.ProactiveState.CURIOUS)
        self.assertEqual(proactive.canonical_stage(proactive.ProactiveState.CURIOUS), "IDLE_CURIOUS")
        # Lần chủ động đầu tiên dùng độ trễ ngẫu nhiên trong [10s, 15s] (HIGH).
        first_due = engine._next_due
        self.assertGreaterEqual(first_due - 100.0, 10.0)
        self.assertLessEqual(first_due - 100.0, 15.0)
        clock.value = first_due
        self.assertTrue(engine.should_emit(first_due, idle_seconds=first_due - 100.0))

        first = engine.pick_line(proactive.ProactiveState.CURIOUS)
        engine.mark_emitted(first, first_due, proactive.ProactiveState.CURIOUS)

        self.assertFalse(engine.should_emit(first_due + 5.0, idle_seconds=15.0))
        second_due = max(engine._next_due, first_due + 15.0)
        self.assertTrue(engine.should_emit(second_due, idle_seconds=second_due - 100.0))
        second = engine.pick_line(proactive.ProactiveState.CURIOUS)
        self.assertNotEqual(second.reply, first.reply)
        engine.mark_emitted(second, second_due, proactive.ProactiveState.CURIOUS)

        delta_next = engine._next_due - second_due
        self.assertGreaterEqual(delta_next, 15.0)
        self.assertLessEqual(delta_next, 25.0)

        self.assertEqual(engine.state_for_ui(50.0), proactive.ProactiveState.PLAYFUL)
        self.assertEqual(proactive.canonical_stage(proactive.ProactiveState.PLAYFUL), "IDLE_PLAYFUL")
        self.assertEqual(engine.state_for_ui(300.0), proactive.ProactiveState.SLEEPY)
        self.assertEqual(proactive.canonical_stage(proactive.ProactiveState.SLEEPY), "IDLE_SLEEPY")

        engine.note_activity(200.0)
        self.assertEqual(engine._idle_emit_count, 0)
        self.assertFalse(engine.should_emit(205.0, idle_seconds=5.0))
        after_reset_due = engine._next_due
        self.assertGreaterEqual(after_reset_due - 200.0, 10.0)
        self.assertLessEqual(after_reset_due - 200.0, 15.0)
        self.assertTrue(engine.should_emit(after_reset_due, idle_seconds=after_reset_due - 200.0))

    def test_contextual_followup_and_topic_switch(self) -> None:
        clock = _Clock(0.0)
        engine = proactive.ProactiveEngine(
            settings=proactive.ProactiveSettings(),
            rng=random.Random(11),
            clock=clock,
            persist=False,
        )
        history = [
            {"role": "user", "content": "Mình đang sửa bug Python trong PySide6"},
            {"role": "assistant", "content": "Bạn gửi lỗi để Berry xem nhé!"},
        ]
        line1 = engine.pick_line(
            proactive.ProactiveState.CURIOUS,
            has_recent_topic=True,
            recent_history=history,
        )
        self.assertEqual(line1.topic, "context_coding")
        engine.mark_emitted(line1, 10.0, proactive.ProactiveState.CURIOUS)

        line2 = engine.pick_line(
            proactive.ProactiveState.CURIOUS,
            has_recent_topic=True,
            recent_history=history,
        )
        self.assertNotEqual(line2.reply, line1.reply)
        self.assertNotEqual(line2.topic, "context_coding")

    def test_all_ten_required_emotions_supported(self) -> None:
        required = (
            "HAPPY",
            "CURIOUS",
            "ANGRY",
            "PLAYFUL",
            "SURPRISED",
            "SHY",
            "SLEEPY",
            "THINKING",
            "PROUD",
            "SAD",
        )
        for name in required:
            emo = personality.normalize_emotion(name)
            self.assertIn(emo, personality.SUPPORTED_EMOTIONS, name)
            action = personality.action_for_emotion(emo, 0.7)
            self.assertIn(action, ACTIONS, f"{name} -> {emo} -> {action}")

    def test_debate_and_factual_rebuttal(self) -> None:
        mode, fact = personality.select_rebuttal_mode("Python luôn nhanh hơn C++")
        self.assertEqual(mode, "correction")
        self.assertIsNotNone(fact)
        self.assertIn("C++", fact)
        hint = personality.rebuttal_prompt_hint(mode, fact)
        self.assertIn("[PHẢN BIỆN - BẮT LỖI]", hint)
        self.assertIn("lập luận đúng", hint)

        mode2, _ = personality.select_rebuttal_mode("Cách này luôn tốt hơn mọi cách khác")
        self.assertEqual(mode2, "intellectual")
        hint2 = personality.rebuttal_prompt_hint(mode2)
        self.assertIn("tiêu chí", hint2)

        mode3, _ = personality.select_rebuttal_mode("Hôm nay trời mát quá")
        self.assertIsNone(mode3)

    def test_config_defaults_match_personality_v2(self) -> None:
        self.assertEqual(config.PROACTIVE_CURIOUS_AFTER, 10.0)
        self.assertEqual(config.PROACTIVE_MIN_GAP, 15.0)
        self.assertEqual(config.PROACTIVE_MAX_GAP, 25.0)
        self.assertEqual(config.PROACTIVE_LLM_PROBABILITY, 0.35)
        self.assertGreaterEqual(config.PROACTIVE_LLM_MIN_INTERVAL, 45.0)


if __name__ == "__main__":
    unittest.main()
