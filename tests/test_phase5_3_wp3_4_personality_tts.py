"""Phase 5.3 WP3.4: Personality Consistency, Minimal Ack, Text Cleanup & TTS Tests (25+ Scenarios)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import llm, personality, tts, voice_engine  # noqa: E402


class TestWP34PersonalityAndTTSCleanup(unittest.TestCase):
    """Verify all 25 mandatory WP3.4 scenarios + GUI/TTS consistency & cancel safety."""

    def test_group_a_6_pronoun_consistency_scenarios(self) -> None:
        # 1. Berry self-reference "mình"
        out1 = llm._normalize_pronoun_drift("Chào bạn, tôi (Berry) rất vui!", "Chào Berry", [])
        self.assertIn("mình", out1)
        self.assertNotIn("tôi (Berry)", out1)

        # 2. Berry addresses user "bạn"
        out2 = llm._normalize_pronoun_drift("Cậu có khỏe không? Mình hỏi cho cậu đấy.", "Khỏe không?", [])
        self.assertIn("Bạn có khỏe không?", out2)
        self.assertIn("cho bạn", out2)

        # 3. Multi-turn conversation preserves "mình - bạn" hint
        hist = [
            {"role": "user", "content": "Hôm nay mình hơi mệt."},
            {"role": "assistant", "content": "Mình hiểu, bạn nghỉ ngơi chút nhé."},
        ]
        hint3, _, _ = llm._response_length_plan("Ừ, tối nay mình ngủ sớm.", history=hist)
        self.assertIn("mình - bạn", hint3)

        # 4. Quoted text containing "anh/chị" MUST NOT be modified!
        q4 = 'Người dùng vừa nói: "Chào anh/chị nhé!" và cười.'
        out4 = llm._normalize_pronoun_drift(q4, "Nãy khách nói câu đó", [])
        self.assertEqual(out4, q4)

        # 5. Third-person character ("cậu ấy", "anh ấy") MUST NOT be modified!
        q5 = "Mình thấy câu chuyện về cậu ấy và anh ấy rất thú vị."
        out5 = llm._normalize_pronoun_drift(q5, "Kể tiếp đi", [])
        self.assertEqual(out5, q5)

        # 6. User explicitly requests custom pronoun -> honor request, DO NOT override!
        q6 = "Chào anh, em rất vui được nói chuyện với anh!"
        out6 = llm._normalize_pronoun_drift(q6, "Gọi mình là anh và xưng em đi Berry.", [])
        self.assertEqual(out6, q6)
        self.assertTrue(llm._has_custom_pronoun_request("Gọi mình là anh đi", []))

    def test_group_b_6_minimal_acknowledgment_scenarios(self) -> None:
        acks = ["Ừ.", "À.", "Đúng rồi.", "Biết rồi.", "Không.", "Cảm ơn."]
        for ack in acks:
            intent = personality.detect_dialogue_intent(ack)
            self.assertEqual(intent.primary, "minimal_ack", f"{ack!r} must be minimal_ack")
            fixed = llm._fix_minimal_ack_reply("Chào mừng!", ack, [])
            self.assertNotIn("Chào mừng", fixed)
            self.assertNotIn("Chào bạn", fixed)
            self.assertTrue(len(fixed) <= 60)

        # Valid contextual reply is preserved untouched
        self.assertEqual(llm._fix_minimal_ack_reply("Được nhé, mình ghi nhận.", "Ừ.", []), "Được nhé, mình ghi nhận.")

    def test_group_c_9_text_cleanup_scenarios(self) -> None:
        # 13. ",.Xin chào bạn"
        self.assertEqual(llm.strip_emotion_labels(",.Xin chào bạn"), "Xin chào bạn")
        # 14. ".Mình hiểu rồi"
        self.assertEqual(llm.strip_emotion_labels(".Mình hiểu rồi"), "Mình hiểu rồi")
        # 15. "...Mình đang nghe"
        self.assertEqual(llm.strip_emotion_labels("...Mình đang nghe"), "Mình đang nghe")
        # 16. "[vui] Xin chào bạn"
        self.assertEqual(llm.strip_emotion_labels("[vui] Xin chào bạn"), "Xin chào bạn")
        # 17. "(cười) Mình hiểu rồi" & "(nhấn nhẹ tay)"
        self.assertEqual(llm.strip_emotion_labels("(cười) Mình hiểu rồi"), "Mình hiểu rồi")
        self.assertEqual(llm.strip_emotion_labels("Mình nghe đây (nhấn nhẹ tay)."), "Mình nghe đây.")
        # 18. "**Python** là ngôn ngữ lập trình" (GUI keeps readable Markdown; TTS strips it cleanly)
        gui18 = llm.strip_emotion_labels("[dang_nghi] **Python** là ngôn ngữ lập trình.")
        self.assertIn("Python", gui18)
        tts18 = tts.clean_text(gui18)
        self.assertEqual(tts18, "Python là ngôn ngữ lập trình.")
        # 19. Decimal 3.14 preserved in BOTH GUI and TTS
        self.assertIn("3.14", llm.strip_emotion_labels("Số Pi là 3.14."))
        self.assertIn("3.14", tts.clean_text("Số Pi là 3.14."))
        # 20. URL and code preserved in GUI; URL removed in TTS without crashing
        gui20 = llm.strip_emotion_labels("Xem tại https://python.org và chạy `print(1)`.")
        self.assertIn("https://python.org", gui20)
        self.assertIn("print(1)", gui20)
        tts20 = tts.clean_text(gui20)
        self.assertNotIn("https://", tts20)
        # 21. Question mark preserved in BOTH GUI and TTS
        self.assertTrue(llm.strip_emotion_labels("[to_mo] Bạn khỏe không?").endswith("?"))
        self.assertTrue(tts.clean_text("Bạn khỏe không?").endswith("?"))

    def test_group_d_4_tts_cleanup_and_safety(self) -> None:
        # 22. Emotion labels never read by TTS
        self.assertEqual(tts.clean_text("[vui] [quan_tam] Chào bạn nhé!"), "Chào bạn nhé!")
        # 23. Stage directions never read by TTS, while factual parens ARE preserved!
        self.assertEqual(tts.clean_text("(thở dài) Hôm nay mệt quá (nhấn nhẹ tay)."), "Hôm nay mệt quá.")
        self.assertEqual(tts.clean_text("RAM (Random Access Memory) rất nhanh."), "RAM (Random Access Memory) rất nhanh.")
        # 24. Markdown headings/bullets/bold/italic cleaned properly
        md = "### Tiêu đề\n- **RAM** là bộ nhớ *tạm*."
        cleaned_md = tts.clean_text(md)
        self.assertNotIn("#", cleaned_md)
        self.assertNotIn("*", cleaned_md)
        self.assertIn("Tiêu đề", cleaned_md)
        self.assertIn("RAM là bộ nhớ tạm.", cleaned_md)
        # 25. Vietnamese diacritics preserved 100%
        vn = "Tiếng Việt có dấu như phở bò tái nạm ở Hà Nội rất đậm đà!"
        self.assertEqual(tts.clean_text(vn), vn)

        # TTS cancel safety still works cleanly
        ve = voice_engine.VoiceEngine(lip_sync_enabled=True)
        ve.stop()
        self.assertFalse(ve.is_playing())
        ve.shutdown()


if __name__ == "__main__":
    unittest.main()
