"""Phase 5.3 WP3.3: Response Length, Truncation Detection, Safe Completion, Greeting & Streaming Tests (25 Scenarios)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import config, llm, tts  # noqa: E402


class TestWP33ResponseLengthAndTruncationControl(unittest.TestCase):
    """Verify all 20 mandatory WP3.3 scenarios + 5 edge cases."""

    def test_1_to_10_length_plans_and_constraints(self) -> None:
        # 1. "Ừ." -> minimal_ack cap <= 64, max 1 sentence
        _, cap1, ms1 = llm._response_length_plan("Ừ.")
        self.assertLessEqual(cap1, 64)
        self.assertEqual(ms1, 1)
        out1 = llm._enforce_intent_constraints("Ừ, mình hiểu rồi. Hôm nay bạn định làm gì thêm không?", "Ừ.")
        self.assertEqual(out1, "Ừ, mình hiểu rồi.")

        # 2. "Đúng rồi." -> minimal_ack cap <= 64, max 1 sentence
        _, cap2, ms2 = llm._response_length_plan("Đúng rồi.")
        self.assertLessEqual(cap2, 64)
        self.assertEqual(ms2, 1)

        # 3. "Python là gì?" -> factual_question, concise explain cap
        hint3, cap3, _ = llm._response_length_plan("Python là gì?")
        self.assertEqual(cap3, config.LLM_OUTPUT_EXPLAIN)
        self.assertIn("2-5 câu", hint3)

        # 4. "Thủ đô Nhật Bản là gì?" -> factual_question
        _, cap4, _ = llm._response_length_plan("Thủ đô Nhật Bản là gì?")
        self.assertEqual(cap4, config.LLM_OUTPUT_EXPLAIN)

        # 5. "Giải thích thuật toán Dijkstra" -> factual_question
        _, cap5, _ = llm._response_length_plan("Giải thích thuật toán Dijkstra")
        self.assertEqual(cap5, config.LLM_OUTPUT_EXPLAIN)

        # 6. "Giải thích chi tiết thuật toán Dijkstra" -> detailed technical cap (360)
        _, cap6, _ = llm._response_length_plan("Giải thích chi tiết thuật toán Dijkstra")
        self.assertEqual(cap6, config.LLM_OUTPUT_TECHNICAL)

        # 7. "Trả lời đúng một câu." -> brief_1_sentence (max 1)
        _, cap7, ms7 = llm._response_length_plan("Trả lời đúng một câu: Thủ đô của Nhật Bản là gì?")
        self.assertEqual(ms7, 1)
        self.assertLessEqual(cap7, 96)
        out7 = llm._enforce_intent_constraints("Thủ đô của Nhật Bản là Tokyo. Bạn thích đi du lịch không?", "Trả lời đúng một câu: Thủ đô của Nhật Bản là gì?")
        self.assertEqual(out7, "Thủ đô của Nhật Bản là Tokyo.")

        # 8. "Trả lời không quá 3 câu." -> max_sentences = 3
        hint8, _, ms8 = llm._response_length_plan("Trả lời không quá 3 câu về cà phê.")
        self.assertEqual(ms8, 3)
        self.assertIn("không quá 3 câu", hint8)
        out8 = llm._enforce_intent_constraints("Câu 1. Câu 2. Câu 3. Câu 4 thừa.", "Trả lời không quá 3 câu về cà phê.")
        self.assertEqual(out8, "Câu 1. Câu 2. Câu 3.")

        # 9. "Chỉ muốn tâm sự, không cần lời khuyên." -> vent_no_advice cap = LLM_OUTPUT_CHAT
        hint9, cap9, _ = llm._response_length_plan("Chỉ muốn tâm sự, không cần lời khuyên.")
        self.assertEqual(cap9, config.LLM_OUTPUT_CHAT)
        self.assertIn("1-3 câu", hint9)

        # 10. "Mình muốn tranh luận với bạn." -> debate_request cap >= 200
        hint10, cap10, _ = llm._response_length_plan("Mình muốn tranh luận với bạn.")
        self.assertGreaterEqual(cap10, 200)
        self.assertIn("luận điểm", hint10)

    def test_11_and_12_greeting_control(self) -> None:
        # 11. First turn or user actively greeting -> KEEP Berry's greeting
        g1 = llm._strip_mid_conversation_greeting("Chào bạn! Rất vui được gặp bạn.", "Chào Berry!", [])
        self.assertTrue(g1.startswith("Chào bạn!"))
        g1b = llm._strip_mid_conversation_greeting(
            "Chào bạn! Tối nay bạn khỏe không?",
            "Chào buổi tối Berry!",
            [{"role": "user", "content": "hi"}],
        )
        self.assertTrue(g1b.startswith("Chào bạn!"))

        # 12. Mid-conversation when user did NOT greet -> strip redundant leading greeting
        hist = [
            {"role": "user", "content": "Chào Berry"},
            {"role": "assistant", "content": "Chào bạn!"},
        ]
        g2 = llm._strip_mid_conversation_greeting(
            "Chào bạn! RAM là bộ nhớ tạm còn SSD là ổ lưu trữ lâu dài.",
            "RAM khác SSD chỗ nào?",
            hist,
        )
        self.assertEqual(g2, "RAM là bộ nhớ tạm còn SSD là ổ lưu trữ lâu dài.")
        hint12, _, _ = llm._response_length_plan("RAM khác SSD chỗ nào?", history=hist)
        self.assertIn("không chào lại", hint12.lower())

    def test_13_to_20_truncation_detection_safe_completion_and_parser(self) -> None:
        # 13. Model stops naturally (done_reason='stop') -> preserved verbatim even without trailing '.'
        r13 = llm.detect_truncation_reason("Tokyo", {"done": True, "done_reason": "stop", "eval_count": 3})
        self.assertEqual(r13, "natural_stop")
        self.assertEqual(llm.safe_complete_reply("Tokyo", r13), "Tokyo")

        # 14. Model hits num_predict (done_reason='length') mid-sentence -> trims dangling tail cleanly!
        dangling = "RAM lưu dữ liệu tạm thời khi máy chạy. Khi tắt nguồn điện dữ liệu trên RAM sẽ mất nhưng ổ cứng vẫn"
        r14 = llm.detect_truncation_reason(dangling, {"done": True, "done_reason": "length", "eval_count": 120})
        self.assertEqual(r14, "length_limit")
        self.assertEqual(llm.safe_complete_reply(dangling, r14), "RAM lưu dữ liệu tạm thời khi máy chạy.")

        # 14b. Model hits num_predict with NO complete sentence at all -> safe fallback (never invents content!)
        r14b = llm.safe_complete_reply("Đây là một đoạn đang viết dở chưa hề có dấu kết thúc", "length_limit")
        self.assertEqual(r14b, llm.TRUNCATED_FALLBACK)

        # 15. Stream interrupted (done=False or stream_interrupted=True)
        r15 = llm.detect_truncation_reason("Câu hoàn chỉnh. Đang nói dở thì", {"done": False}, stream_interrupted=True)
        self.assertEqual(r15, "stream_interrupted")
        self.assertEqual(llm.safe_complete_reply("Câu hoàn chỉnh. Đang nói dở thì", r15), "Câu hoàn chỉnh.")
        self.assertEqual(llm.safe_complete_reply("Đang nói dở chưa xong", r15), llm.STREAM_INTERRUPTED)

        # 16. Empty Ollama output -> EMPTY_REPLY
        r16 = llm.detect_truncation_reason("", {"done": True, "done_reason": "stop"})
        self.assertEqual(r16, "empty")
        self.assertEqual(llm.safe_complete_reply("", r16), llm.EMPTY_REPLY)

        # 17. Parser with emotion label -> clean text & valid emotion
        emo17, clean17 = llm.parse_response("[vui] Hôm nay trời đẹp quá!")
        self.assertEqual(emo17, "vui")
        self.assertEqual(clean17, "Hôm nay trời đẹp quá!")

        # 18. Parser + TTS with Markdown -> preserves meaning, TTS strips Markdown cleanly
        emo18, clean18 = llm.parse_response("[dang_nghi] **RAM** nhanh hơn **SSD** rất nhiều.")
        self.assertEqual(emo18, "dang_nghi")
        self.assertIn("RAM", clean18)
        tts18 = tts.clean_text(clean18)
        self.assertNotIn("**", tts18)
        self.assertIn("RAM", tts18)

        # 19. Long complete reply -> preserved 100% when natural_stop
        long_complete = " ".join([f"Câu số {i} giải thích chi tiết về thuật toán." for i in range(1, 9)])
        self.assertEqual(llm.safe_complete_reply(long_complete, "natural_stop"), long_complete)

        # 20. Short complete reply (without period) -> preserved 100% when natural_stop or unknown
        self.assertEqual(llm.safe_complete_reply("Được nhé", "natural_stop"), "Được nhé")
        self.assertEqual(llm.safe_complete_reply("Được nhé", "unknown"), "Được nhé")

    def test_edge_cases_abbreviations_decimals_vietnamese_questions_and_streaming(self) -> None:
        # Edge 1: Abbreviations must NOT split sentences
        s_abbr = llm._split_sentences_safe("Mình sống ở TP. Hồ Chí Minh cùng TS. Nguyễn Văn A. Hôm nay trời mát.")
        self.assertEqual(len(s_abbr), 2)
        self.assertIn("TP. Hồ Chí Minh cùng TS. Nguyễn Văn A.", s_abbr[0])

        # Edge 2: Decimals must NOT split sentences
        s_dec = llm._split_sentences_safe("Số Pi xấp xỉ 3.14 và nhiệt độ là 36.5 độ C. Rất dễ nhớ.")
        self.assertEqual(len(s_dec), 2)
        self.assertIn("3.14", s_dec[0])
        self.assertIn("36.5", s_dec[0])

        # Edge 3: Vietnamese diacritics preserved untouched
        vn = "Phở bò tái nạm ở Hà Nội rất thơm ngon!"
        self.assertEqual(llm.safe_complete_reply(vn, "natural_stop"), vn)

        # Edge 4: Questions NOT turned into statements when no_question is NOT active
        q_reply = "Bạn thích ăn phở hay bún bò?"
        self.assertEqual(llm._enforce_intent_constraints(q_reply, "Tối nay ăn gì nhỉ?"), q_reply)

        # Edge 5: Streaming consistency via mocked _stream_ollama with done_reason='length'
        fake_stream_res = {
            "raw": "[dang_nghi] Chào bạn! Câu đầu hoàn chỉnh. Câu thứ hai đang bị cắt giữa",
            "clean": "Chào bạn! Câu đầu hoàn chỉnh. Câu thứ hai đang bị cắt giữa",
            "emotion": "dang_nghi",
            "eval_count": 120,
            "prompt_eval_count": 900,
            "done": True,
            "done_reason": "length",
            "meta": {"done": True, "done_reason": "length", "eval_count": 120},
            "ttft": 0.1,
            "duration": 0.5,
            "cancelled": False,
            "stream_closed": True,
        }
        hist = [{"role": "user", "content": "Chào"}, {"role": "assistant", "content": "Chào bạn!"}]
        with mock.patch.object(llm, "_stream_ollama", return_value=fake_stream_res):
            emo, final_txt = llm.ask_model_stream("Giải thích về RAM", hist)
        self.assertEqual(final_txt, "Câu đầu hoàn chỉnh.")
        self.assertIn(emo, llm.VALID_EMOTIONS)


if __name__ == "__main__":
    unittest.main()
