"""Kiểm thử nâng cấp giao tiếp tự nhiên và Attention System của Berry."""

from __future__ import annotations

import random
import unittest

from core import config, dialogue, llm, proactive
from core.personality import CompanionReply


class TestAttentionSystemAndTopics(unittest.TestCase):
    def test_model_config_matches_handover(self) -> None:
        self.assertEqual(config.MODEL, "qwen3.5:2b-q4_K_M")

    def test_attention_high_cadence_streak_quiet_and_return_reset(self) -> None:
        now = {"t": 100.0}
        settings = proactive.ProactiveSettings(
            curious_after=10.0,
            playful_after=45.0,
            sleepy_after=300.0,
            min_gap=15.0,
            max_gap=25.0,
            frequency_level="HIGH",
            streak_limit=6,
            quiet_rest_seconds=150.0,
        )
        engine = proactive.ProactiveEngine(
            settings=settings,
            rng=random.Random(42),
            clock=lambda: now["t"],
            persist=False,
        )

        self.assertEqual(
            engine.attention_state(2.0, now["t"]),
            proactive.AttentionState.ACTIVE_CONVERSATION,
        )
        self.assertEqual(
            engine.attention_state(5.0, now["t"]),
            proactive.AttentionState.WAITING_FOR_ATTENTION,
        )
        self.assertFalse(engine.should_emit(now["t"] + 5.0, idle_seconds=5.0))

        now["t"] += 15.0
        self.assertEqual(
            engine.attention_state(15.0, now["t"]),
            proactive.AttentionState.SEEKING_ATTENTION,
        )
        self.assertTrue(engine.should_emit(now["t"], idle_seconds=15.0))

        seen_texts: list[str] = []
        gaps: list[float] = []
        idle = 15.0
        for step in range(6):
            line = engine.pick_line(
                engine.state_for(idle),
                has_recent_topic=True,
                idle_seconds=idle,
            )
            self.assertNotIn(line.reply, seen_texts)
            seen_texts.append(line.reply)
            prev_t = now["t"]
            engine.mark_emitted(line, now=now["t"], state=engine.state_for(idle))
            gap = engine._next_due - prev_t
            gaps.append(gap)
            if step < 5:
                self.assertFalse(engine.should_emit(now["t"] + gap - 1.0, idle_seconds=idle + gap - 1.0))
                now["t"] = engine._next_due + 0.1
                idle += gap + 0.1
                self.assertTrue(engine.should_emit(now["t"], idle_seconds=idle))

        self.assertGreaterEqual(gaps[-1], 120.0)
        self.assertEqual(
            engine.attention_state(idle + 5.0, now["t"] + 5.0),
            proactive.AttentionState.QUIET,
        )
        self.assertFalse(engine.should_emit(now["t"] + 5.0, idle_seconds=idle + 5.0))

        now["t"] += 10.0
        engine.note_activity(now["t"])
        self.assertEqual(
            engine.attention_state(0.0, now["t"]),
            proactive.AttentionState.ACTIVE_CONVERSATION,
        )
        self.assertEqual(engine._idle_emit_count, 0)

    def test_proactive_disabled_and_pause_command(self) -> None:
        now = {"t": 100.0}
        engine = proactive.ProactiveEngine(
            settings=proactive.ProactiveSettings(frequency_level="OFF", enabled=False),
            clock=lambda: now["t"],
            persist=False,
        )
        self.assertFalse(engine.should_emit(now["t"] + 60.0, idle_seconds=60.0))
        self.assertEqual(proactive.detect_pause_command("thôi đừng làm phiền nữa"), "pause")
        self.assertEqual(proactive.detect_pause_command("mình không muốn nói chuyện"), "pause")
        self.assertEqual(proactive.detect_pause_command("tiếp tục chủ động đi"), "resume")

    def test_line_bank_consistent_pronouns_no_guilt_no_work_assumption(self) -> None:
        forbidden_phrases = (
            "bỏ rơi",
            "đau lòng",
            "cô đơn quá",
            "nhìn bạn tập trung",
            "bạn cứ làm việc",
            "quên mất berry",
            "kể berry nghe",
            "berry vừa nghĩ",
        )
        for item in proactive._LINE_BANK:
            text_low = item["reply"].lower()
            for bad in forbidden_phrases:
                self.assertNotIn(bad, text_low, f"Câu không đạt chuẩn: {item['reply']}")

    def test_topic_and_style_selector_avoids_immediate_repeats(self) -> None:
        engine = proactive.ProactiveEngine(rng=random.Random(7), persist=False)
        topics = []
        styles = []
        for _ in range(5):
            t, s, _ = engine.select_next_topic_and_style(has_recent_topic=True)
            topics.append(t)
            styles.append(s)
            engine.mark_emitted(CompanionReply(reply=f"Câu thử {t} {s}", topic=t))
        self.assertGreaterEqual(len(set(topics)), 4)
        self.assertGreaterEqual(len(set(styles)), 3)

    def test_short_reply_adds_conversation_continuation_hint(self) -> None:
        history = [
            {"role": "user", "content": "Hôm nay trời mưa mát ghê"},
            {"role": "assistant", "content": "Nghe dễ chịu thật, trời mưa ngồi nghe nhạc chill lắm."},
        ]
        hints = llm.build_context_hints(history, "ừ")
        # Sau RC-4: dùng gợi ý [NGỮ CẢNH] bám mạch thay vì [DUY TRÌ HỘI THOẠI] tự mở chủ đề mới.
        self.assertIn("[NGỮ CẢNH]", hints)
        self.assertIn("không chào lại từ đầu", hints)
        self.assertNotIn("[DUY TRÌ HỘI THOẠI]", hints)

    def test_dialogue_prompt_includes_topic_and_attention_style(self) -> None:
        snap = dialogue.build_context(
            [],
            state="PLAYFUL",
            idle_seconds=22.0,
            topic_group="entertainment",
            attention_style="mini_story",
            attempt_number=2,
        )
        msgs = dialogue.build_messages(snap)
        self.assertEqual(len(msgs), 2)
        self.assertIn("[CHỦ ĐỀ GỢI Ý]", msgs[1]["content"])
        self.assertIn("[KIỂU BẮT CHUYỆN]", msgs[1]["content"])
        self.assertIn("#2", msgs[1]["content"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
