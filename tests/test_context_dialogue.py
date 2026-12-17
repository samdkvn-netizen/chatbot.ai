"""Kiểm thử Context-Aware Proactive Dialogue (core/dialogue.py).

Chỉ dùng Python thuần + client giả; không mở cửa sổ, không gọi Ollama thật.
"""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import dialogue, personality, proactive  # noqa: E402
from face.screen_face import ACTIONS  # noqa: E402


class _FakePersonality:
    """Stub PersonalityEngine với trait cố định."""

    traits = {
        "curiosity": 0.9,
        "playfulness": 0.7,
        "sociability": 0.7,
        "affection": 0.6,
        "energy": 0.8,
        "mood": 0.7,
    }

    def mood_label(self):
        return "to_mo"

    def style_hint(self):
        return "[PHONG CÁCH HIỆN TẠI] hỏi thêm một câu tò mò, cụ thể."


class _FakeMemoryRetriever:
    """Stub Memory Retriever trả ký ức cứng."""

    def __init__(self, facts):
        self.facts = list(facts)
        self.calls = []

    def __call__(self, query, limit=3):
        self.calls.append((query, limit))
        return self.facts[:limit]


class _BrokenRetriever:
    def __call__(self, query, limit=3):
        raise RuntimeError("SQLite test error")


class ContextBuilderTests(unittest.TestCase):
    def test_build_context_from_history(self):
        history = [
            {"role": "user", "content": "Mình đang học Python, gặp lỗi khó quá"},
            {"role": "assistant", "content": "[vui] Python hay đấy!"},
        ]
        snap = dialogue.build_context(
            history,
            state="CURIOUS",
            idle_seconds=90.0,
            personality_engine=_FakePersonality(),
            memory_retriever=None,
        )
        self.assertEqual(snap.state, "CURIOUS")
        self.assertEqual(snap.last_user_text, "Mình đang học Python, gặp lỗi khó quá")
        self.assertEqual(snap.mood_label, "to_mo")
        self.assertIn("hỏi thêm một câu tò mò", snap.style_hint)
        self.assertEqual(snap.memory_facts, ())
        self.assertEqual(snap.traits["curiosity"], 0.9)

    def test_memory_retriever_called_with_last_user_text(self):
        retriever = _FakeMemoryRetriever(["Mình thích cà phê sữa đá", "Học Python"])
        history = [
            {"role": "user", "content": "Học Python khó quá"},
            {"role": "assistant", "content": "[vui] Ủa sao?"},
        ]
        snap = dialogue.build_context(
            history,
            state="CURIOUS",
            idle_seconds=60.0,
            memory_retriever=retriever,
        )
        self.assertEqual(retriever.calls, [("Học Python khó quá", 3)])
        self.assertEqual(snap.memory_facts, ("Mình thích cà phê sữa đá", "Học Python"))

    def test_no_memory_when_no_user_text(self):
        retriever = _FakeMemoryRetriever(["anything"])
        snap = dialogue.build_context(
            [],
            state="SLEEPY",
            idle_seconds=600.0,
            memory_retriever=retriever,
        )
        self.assertEqual(retriever.calls, [])
        self.assertEqual(snap.memory_facts, ())

    def test_broken_memory_does_not_crash(self):
        history = [{"role": "user", "content": "xin chào"}]
        snap = dialogue.build_context(
            history, state="CURIOUS", idle_seconds=50.0,
            memory_retriever=_BrokenRetriever(),
        )
        self.assertEqual(snap.memory_facts, ())
        self.assertEqual(snap.last_user_text, "xin chào")

    def test_ignores_overlong_and_bad_messages(self):
        history = [
            {"role": "user", "content": None},
            "not-a-dict",
            {"role": "user", "content": "x" * 1000},
            {"role": "system", "content": "meta"},
        ]
        snap = dialogue.build_context(history, state="CURIOUS", idle_seconds=50.0)
        self.assertEqual(snap.last_user_text, "")

    def test_memory_capped_at_three(self):
        retriever = _FakeMemoryRetriever([f"fact {i}" for i in range(10)])
        history = [{"role": "user", "content": "gì đó"}]
        snap = dialogue.build_context(
            history, state="CURIOUS", idle_seconds=50.0, memory_retriever=retriever
        )
        self.assertEqual(len(snap.memory_facts), 3)


class PromptTests(unittest.TestCase):
    def _snapshot(self, **kw):
        return dialogue.ContextSnapshot(
            state=kw.get("state", "CURIOUS"),
            idle_seconds=kw.get("idle", 90.0),
            last_user_text=kw.get("last_user", "Học Python"),
            memory_facts=kw.get("facts", ("Mình thích cà phê",)),
        )

    def test_messages_shape(self):
        msgs = dialogue.build_messages(self._snapshot())
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[1]["role"], "user")
        self.assertIn("Học Python", msgs[1]["content"])
        self.assertIn("cà phê", msgs[1]["content"])
        self.assertIn("CURIOUS", msgs[1]["content"])

    def test_no_user_text_history_block_fallback(self):
        msgs = dialogue.build_messages(self._snapshot(last_user="", facts=()))
        self.assertIn("(không có hội thoại gần đây)", msgs[1]["content"])
        self.assertIn("(không có ký ức liên quan)", msgs[1]["content"])


class ValidatorTests(unittest.TestCase):
    def test_accepts_valid_line(self):
        text = "Học Python thế nào rồi, có gập lỗi nữa không?"
        out = dialogue.validate_line(text, recent_texts=[])
        self.assertEqual(out, text)

    def test_strips_label_and_quotes(self):
        out = dialogue.validate_line('[to_mo] "Ê, dạo này thế nào?"', recent_texts=[])
        self.assertEqual(out, 'Ê, dạo này thế nào?')

    def test_rejects_multiple_questions(self):
        self.assertIsNone(
            dialogue.validate_line("Bạn học gì? Thích không? Có vui không?", recent_texts=[])
        )

    def test_rejects_guilt(self):
        self.assertIsNone(
            dialogue.validate_line("Bạn bỏ mình cả ngày, mình cô đơn quá.", recent_texts=[])
        )

    def test_rejects_no_diacritics(self):
        self.assertIsNone(dialogue.validate_line("Khong co dau tieng Viet.", recent_texts=[]))

    def test_rejects_mechanical_opener(self):
        self.assertIsNone(
            dialogue.validate_line("Bạn vừa nói học Python. Thế nào rồi?", recent_texts=[])
        )

    def test_rejects_recent_repeat(self):
        self.assertIsNone(
            dialogue.validate_line(
                "Học Python thế nào rồi?",
                recent_texts=["Học Python thế nào rồi?"],
            )
        )

    def test_rejects_close_word_overlap(self):
        self.assertIsNone(
            dialogue.validate_line(
                "Học Python thế nào rồi, gập lỗi chưa?",
                recent_texts=["Học Python thế nào rồi, gập lỗi chưa?"],
            )
        )

    def test_rejects_too_short_and_none(self):
        self.assertIsNone(dialogue.validate_line("ngắn", recent_texts=[]))
        self.assertIsNone(dialogue.validate_line(None, recent_texts=[]))
        self.assertIsNone(dialogue.validate_line("   ", recent_texts=[]))

    def test_truncates_long_line_at_sentence(self):
        text = "Mình vừa nghĩ một chuyện rất hay mà bạn có thể sẽ thích đấy, nghe không? " + "x" * 200
        out = dialogue.validate_line(text, recent_texts=[])
        self.assertIsNotNone(out)
        self.assertLessEqual(len(out), 220)


class GenerateReplyTests(unittest.TestCase):
    class _FakeClient:
        def __init__(self, content, fail=False):
            self._content = content
            self._fail = fail
            self.calls = []

        def chat(self, model, messages, options=None, keep_alive=None, **kwargs):
            self.calls.append(
                {
                    "model": model,
                    "messages": messages,
                    "options": options,
                    "keep_alive": keep_alive,
                    "kwargs": kwargs,
                }
            )
            if self._fail:
                raise RuntimeError("LLM timeout test")
            import types

            return types.SimpleNamespace(
                message=types.SimpleNamespace(content=self._content)
            )

    def _snapshot(self):
        return dialogue.ContextSnapshot(
            state="CURIOUS", idle_seconds=90.0, last_user_text="Học Python"
        )

    def test_valid_reply_returns_companion(self):
        client = self._FakeClient("Học Python có vui không bạn nhỉ?")
        reply = dialogue.generate_reply(
            self._snapshot(), model="qwen3.5:2b-q4_K_M", client=client, recent_texts=[]
        )
        self.assertIsNotNone(reply)
        self.assertEqual(reply.reply, "Học Python có vui không bạn nhỉ?")
        self.assertEqual(reply.emotion, "to_mo")
        self.assertIn(reply.action, ACTIONS)
        self.assertIn(reply.intensity, (0.5, 0.6, 0.72))
        self.assertEqual(client.calls[0]["model"], "qwen3.5:2b-q4_K_M")
        self.assertEqual(client.calls[0]["options"]["num_predict"], dialogue.DEFAULT_NUM_PREDICT)

    def test_invalid_content_returns_none(self):
        client = self._FakeClient("No diacritics here.")
        self.assertIsNone(
            dialogue.generate_reply(self._snapshot(), model="m", client=client)
        )

    def test_llm_failure_returns_none(self):
        client = self._FakeClient("", fail=True)
        self.assertIsNone(
            dialogue.generate_reply(self._snapshot(), model="m", client=client)
        )

    def test_guilt_content_rejected(self):
        client = self._FakeClient("Bạn bỏ mình lâu vậy, mình cô đơn quá đi.")
        self.assertIsNone(
            dialogue.generate_reply(self._snapshot(), model="m", client=client)
        )

    def test_recent_repeat_rejected(self):
        client = self._FakeClient("Học Python có vui không bạn nhỉ?")
        self.assertIsNone(
            dialogue.generate_reply(
                self._snapshot(),
                model="m",
                client=client,
                recent_texts=["Học Python có vui không bạn nhỉ?"],
            )
        )


class ProactiveGateTests(unittest.TestCase):
    """Engine cũ vẫn điều phối; dialogue chỉ là nguồn câu mới."""

    def test_state_still_governs(self):
        eng = proactive.ProactiveEngine(persist=False)
        self.assertEqual(eng.state_for(0), proactive.ProactiveState.ACTIVE)
        self.assertEqual(eng.state_for(200), proactive.ProactiveState.PLAYFUL)

    def test_pause_still_blocks(self):
        eng = proactive.ProactiveEngine(persist=False)
        eng.pause()
        self.assertFalse(eng.should_emit(9999.0, idle_seconds=500.0))


class EmotionMappingTests(unittest.TestCase):
    def test_state_emotions_valid(self):
        self.assertEqual(dialogue._EMOTION_BY_STATE["CURIOUS"], "to_mo")
        self.assertEqual(dialogue._EMOTION_BY_STATE["PLAYFUL"], "tinh_nghich")
        self.assertEqual(dialogue._EMOTION_BY_STATE["SLEEPY"], "buon_ngu")
        for e in dialogue._EMOTION_BY_STATE.values():
            self.assertIn(e, personality.SUPPORTED_EMOTIONS)

    def test_reply_action_none_maps_to_emotion_fallback(self):
        fallback = personality.action_for_emotion("to_mo", 0.6)
        self.assertIn(fallback, ACTIONS)
        reply = personality.CompanionReply(
            reply="ok test", emotion="to_mo", action=None, intensity=0.6
        )
        self.assertIn(reply.action, ACTIONS)


if __name__ == "__main__":
    unittest.main(verbosity=2)
