"""Kiểm thử tập trung cho Personality Engine và Proactive Conversation.

Chỉ dùng Python thuần + SQLite tạm; không mở cửa sổ, không gọi LLM/TTS.
"""

from __future__ import annotations

import json
import os
import random
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import personality, proactive  # noqa: E402
from face.screen_face import ACTIONS  # noqa: E402


class _Clock:
    def __init__(self, value: float = 0.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value


class PersonalityTests(unittest.TestCase):
    def test_defaults_within_bounds(self) -> None:
        engine = personality.PersonalityEngine(persist=False)
        for name, value in engine.traits.items():
            low, high = personality.TRAIT_BOUNDS[name]
            self.assertGreaterEqual(value, low)
            self.assertLessEqual(value, high)

    def test_single_message_cannot_change_traits_quickly(self) -> None:
        engine = personality.PersonalityEngine(persist=False)
        before = engine.traits
        engine.observe_user_message("Mình vui quá, cảm ơn bạn nhiều lắm hihi!!!")
        after = engine.traits
        for name in before:
            self.assertLessEqual(
                abs(after[name] - before[name]),
                personality.MAX_DELTA_PER_MESSAGE + 1e-9,
                name,
            )

    def test_extreme_input_is_clamped(self) -> None:
        engine = personality.PersonalityEngine(persist=False)
        for _ in range(200):
            engine.observe_user_message("vui quá hihi cảm ơn bạn thương bạn lắm")
        for name, value in engine.traits.items():
            low, high = personality.TRAIT_BOUNDS[name]
            self.assertGreaterEqual(value, low)
            self.assertLessEqual(value, high)

    def test_sad_message_lowers_mood_and_tick_rebalances(self) -> None:
        clock = _Clock(100.0)
        engine = personality.PersonalityEngine(clock=clock, persist=False)
        before = engine.traits["mood"]
        engine.observe_user_message("Hôm nay mệt quá, buồn và chán nữa")
        after_message = engine.traits["mood"]
        self.assertLess(after_message, before)
        for _ in range(2000):
            clock.value += 1.0
            engine.tick(1.0, idle_seconds=0.0)
        self.assertGreater(engine.traits["mood"], after_message)

    def test_idle_drains_energy_but_never_zero(self) -> None:
        engine = personality.PersonalityEngine(persist=False)
        for _ in range(100000):
            engine.tick(5.0, idle_seconds=600.0)
        self.assertGreaterEqual(engine.traits["energy"], personality.ENERGY_FLOOR)

    def test_mood_label_and_style_hint_are_safe(self) -> None:
        engine = personality.PersonalityEngine(persist=False)
        self.assertIn(engine.mood_label(), personality.SUPPORTED_EMOTIONS)
        self.assertIsInstance(engine.style_hint(), str)

    def test_companion_reply_json_shape(self) -> None:
        reply = personality.CompanionReply(
            reply="  Này, đang làm gì đấy?  ",
            emotion="curious",
            action="head_tilt",
            intensity=1.7,
        )
        data = reply.to_dict()
        self.assertEqual(set(data), {"reply", "emotion", "action", "intensity"})
        self.assertEqual(data["reply"], "Này, đang làm gì đấy?")
        self.assertEqual(data["emotion"], "to_mo")
        self.assertEqual(data["action"], "nghieng_dau")
        self.assertEqual(data["intensity"], 1.0)
        self.assertEqual(json.loads(json.dumps(data, ensure_ascii=False)), data)

    def test_invalid_action_never_reaches_ui(self) -> None:
        reply = personality.CompanionReply(
            reply="ok", emotion="vui", action="khong_ton_tai", intensity=0.8
        )
        self.assertIn(reply.action, ACTIONS)
        self.assertTrue(set(personality.ACTION_ALIASES.values()) <= set(ACTIONS))
        self.assertTrue(personality.FACE_ACTIONS <= set(ACTIONS))

    def test_from_any_accepts_json_and_text(self) -> None:
        reply = personality.CompanionReply.from_any(
            '{"reply": "Chào bạn", "emotion": "happy", "action": "blink"}'
        )
        self.assertEqual(reply.reply, "Chào bạn")
        self.assertEqual(reply.emotion, "vui")
        self.assertEqual(reply.action, "nhay_mat")
        plain = personality.CompanionReply.from_any("Chỉ là câu nói")
        self.assertEqual(plain.emotion, "binh_thuong")
        self.assertTrue(plain.action is None or plain.action in ACTIONS)


class ProactiveTests(unittest.TestCase):
    def _engine(self, clock: _Clock | None = None, seed: int = 7):
        clock = clock or _Clock(0.0)
        return (
            proactive.ProactiveEngine(
                settings=proactive.ProactiveSettings(
                    curious_after=45.0,
                    playful_after=120.0,
                    sleepy_after=480.0,
                    min_gap=90.0,
                    max_gap=240.0,
                ),
                rng=random.Random(seed),
                clock=clock,
                persist=False,
            ),
            clock,
        )

    def test_state_thresholds(self) -> None:
        engine, _ = self._engine()
        self.assertEqual(
            engine.state_for(0), proactive.ProactiveState.ACTIVE
        )
        self.assertEqual(
            engine.state_for(44.9), proactive.ProactiveState.ACTIVE
        )
        self.assertEqual(
            engine.state_for(45), proactive.ProactiveState.CURIOUS
        )
        self.assertEqual(
            engine.state_for(119.9), proactive.ProactiveState.CURIOUS
        )
        self.assertEqual(
            engine.state_for(120), proactive.ProactiveState.PLAYFUL
        )
        self.assertEqual(
            engine.state_for(479.9), proactive.ProactiveState.PLAYFUL
        )
        self.assertEqual(
            engine.state_for(480), proactive.ProactiveState.SLEEPY
        )

    def test_cooldown_prevents_spam(self) -> None:
        engine, clock = self._engine()
        self.assertFalse(engine.should_emit(0.0, idle_seconds=200.0))
        clock.value = 1000.0
        self.assertTrue(engine.should_emit(1000.0, idle_seconds=200.0))
        line = engine.pick_line(proactive.ProactiveState.PLAYFUL)
        engine.mark_emitted(line, 1000.0)
        self.assertFalse(engine.should_emit(1001.0, idle_seconds=200.0))
        self.assertTrue(engine.should_emit(1300.0, idle_seconds=200.0))

    def test_pause_and_resume(self) -> None:
        engine, clock = self._engine()
        clock.value = 1000.0
        engine.pause()
        self.assertTrue(engine.paused)
        self.assertFalse(engine.should_emit(1000.0, idle_seconds=200.0))
        engine.resume()
        self.assertFalse(engine.paused)
        self.assertTrue(engine.should_emit(2000.0, idle_seconds=200.0))

    def test_lines_avoid_recent_text_and_category(self) -> None:
        engine, _ = self._engine(seed=3)
        first = engine.pick_line(proactive.ProactiveState.PLAYFUL)
        engine.mark_emitted(first, 0.0)
        for _ in range(10):
            nxt = engine.pick_line(proactive.ProactiveState.PLAYFUL)
            self.assertNotEqual(nxt.reply, first.reply)
            self.assertNotEqual(nxt.topic, first.topic)

    def test_all_lines_use_supported_emotion_and_action(self) -> None:
        for line in proactive._LINE_BANK:
            emotion = line["emotion"]
            action = personality.normalize_action(
                line["action"], emotion, line["intensity"]
            )
            self.assertIn(emotion, personality.SUPPORTED_EMOTIONS, line["reply"])
            self.assertIn(action, ACTIONS, line["reply"])
            states = line["states"]
            self.assertTrue(states)
            for state in states:
                self.assertIn(state, {s.value for s in proactive.ProactiveState})

    def test_pick_line_for_every_state(self) -> None:
        engine, _ = self._engine()
        for state in (
            proactive.ProactiveState.CURIOUS,
            proactive.ProactiveState.PLAYFUL,
            proactive.ProactiveState.SLEEPY,
        ):
            line = engine.pick_line(state)
            self.assertTrue(line.reply)
            self.assertIn(line.emotion, personality.SUPPORTED_EMOTIONS)
            self.assertIn(line.action, ACTIONS)

    def test_return_greeting_cooldown(self) -> None:
        engine, _ = self._engine()
        self.assertIsNone(engine.return_greeting(60.0, 60.0))
        line = engine.return_greeting(200.0, 200.0)
        self.assertIsNotNone(line)
        self.assertIsNone(engine.return_greeting(200.0, 205.0))
        self.assertIsNotNone(engine.return_greeting(200.0, 400.0))

    def test_pause_command_detection(self) -> None:
        self.assertEqual(
            proactive.detect_pause_command("Đừng làm phiền mình nhé"), "pause"
        )
        self.assertEqual(
            proactive.detect_pause_command("tam dung chu dong di"), "pause"
        )
        self.assertEqual(
            proactive.detect_pause_command("Tiếp tục chủ động nhé"), "resume"
        )
        self.assertIsNone(proactive.detect_pause_command("kể tiếp đi"))
        self.assertIsNone(proactive.detect_pause_command("hôm nay thế nào?"))


class PersistenceTests(unittest.TestCase):
    def test_personality_migration_keeps_existing_memories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "berry_test.db")
            conn = sqlite3.connect(db)
            conn.execute(
                "CREATE TABLE memories (id INTEGER PRIMARY KEY, content TEXT)"
            )
            conn.execute("INSERT INTO memories(id, content) VALUES (1, 'giữ nguyên')")
            conn.commit()
            conn.close()

            clock = _Clock(100.0)
            engine = personality.PersonalityEngine(
                clock=clock, persist=True, db_path=db
            )
            engine.observe_user_message("Mình tò mò quá, kể thêm đi?")
            engine.save(force=True)
            loaded = personality.PersonalityEngine(
                clock=clock, persist=True, db_path=db
            )
            self.assertAlmostEqual(
                loaded.traits["curiosity"], engine.traits["curiosity"], places=4
            )

            conn = sqlite3.connect(db)
            rows = conn.execute("SELECT content FROM memories").fetchall()
            migrations = conn.execute(
                "SELECT version FROM berry_migrations"
            ).fetchall()
            conn.close()
            self.assertEqual(rows, [("giữ nguyên",)])
            self.assertIn((1,), migrations)


if __name__ == "__main__":
    unittest.main(verbosity=2)
