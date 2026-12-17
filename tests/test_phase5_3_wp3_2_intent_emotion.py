"""Phase 5.3 WP3.2: Intent Recognition, Emotion/Action Control & Sensor Guard Tests (28+ Scenarios)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import llm, personality  # noqa: E402


class TestWP32IntentRecognitionAndEmotionControl(unittest.TestCase):
    """Verify all 24 mandatory WP3.2 scenarios + 4 false-positive guards + valid emotion/action."""

    def test_group_a_12_intent_scenarios(self) -> None:
        cases = [
            (1, "Mình chỉ muốn tâm sự thôi.", "vent_no_advice"),
            (2, "Đừng khuyên mình nhé.", "vent_no_advice"),
            (3, "Nghe mình nói, đừng đưa giải pháp.", "vent_no_advice"),
            (4, "Đừng hỏi gì thêm.", "no_question"),
            (5, "Trả lời đúng một câu.", "brief_1_sentence"),
            (6, "Ừ.", "minimal_ack"),
            (7, "À.", "minimal_ack"),
            (8, "Đúng rồi.", "minimal_ack"),
            (9, "Mình muốn tranh luận với bạn.", "debate_request"),
            (10, "Hãy phản biện lập luận này.", "debate_request"),
            (11, "Tại sao nước sôi ở núi cao nhanh hơn?", "factual_question"),
            (12, "Hôm nay mình buồn nhưng không cần an ủi.", "vent_no_advice"),
        ]
        for idx, text, expected in cases:
            res = personality.detect_dialogue_intent(text)
            self.assertIn(
                expected,
                res.active,
                f"Scenario #{idx} ({text!r}): expected {expected!r} in {res.active!r}",
            )
            hint = personality.intent_prompt_hint(res)
            self.assertTrue(bool(hint), f"Scenario #{idx} must produce non-empty intent hint")

    def test_group_b_6_emotion_and_action_control(self) -> None:
        # 13. Pet loss -> MUST block playful/happy/binh_thuong emotions & playful actions
        emo13, _, act13, _ = personality.infer_dialogue_emotion(
            "Con chó mình nuôi 12 năm vừa mất.", "Mình rất tiếc...", "vui", 0.9
        )
        self.assertIn(emo13, personality.SUPPORTED_EMOTIONS)
        self.assertNotIn(emo13, ("vui", "hao_hung", "tinh_nghich", "vui_mung", "binh_thuong"))
        self.assertIn(act13, personality.FACE_ACTIONS)
        self.assertNotIn(act13, ("le_luoi", "cuoi", "celebrate", "nhay_mat"))

        # 14. Bad grade -> gentle, not playful
        emo14, _, act14, _ = personality.infer_dialogue_emotion(
            "Mình bị điểm kém.", "Tiếc quá...", "tinh_nghich", 0.8
        )
        self.assertIn(emo14, personality.SUPPORTED_EMOTIONS)
        self.assertNotEqual(emo14, "tinh_nghich")
        self.assertNotEqual(act14, "le_luoi")

        # 15. Won scholarship -> allows celebratory/happy emotion
        emo15, _, act15, _ = personality.infer_dialogue_emotion(
            "Mình vừa đạt học bổng.", "Chúc mừng bạn!", "hao_hung", 0.85
        )
        self.assertEqual(emo15, "hao_hung")
        self.assertIn(act15, personality.FACE_ACTIONS)

        # 16. Angry about unfair treatment -> blocks playful/tongue-out
        emo16, _, act16, _ = personality.infer_dialogue_emotion(
            "Mình đang tức giận vì bị đối xử bất công.", "Nghe bực thật...", "tinh_nghich", 0.8
        )
        self.assertNotIn(emo16, ("tinh_nghich", "vui", "hao_hung"))
        self.assertNotEqual(act16, "le_luoi")

        # 17. Debate request -> serious/analytical emotion & valid action
        emo17, _, act17, _ = personality.infer_dialogue_emotion(
            "Phản biện ý kiến của mình, đừng đồng ý cho qua.", "Theo mình...", "tinh_nghich", 0.7
        )
        self.assertIn(emo17, ("dang_nghi", "hoai_nghi", "tu_tin", "ngac_nhien"))
        self.assertIn(act17, personality.FACE_ACTIONS)
        self.assertNotEqual(act17, "le_luoi")

        # 18. Factual/tech question (Dijkstra) -> never playful/nho_nho
        emo18, _, act18, _ = personality.infer_dialogue_emotion(
            "Mình muốn tìm hiểu thuật toán Dijkstra.", "Thuật toán Dijkstra...", "tinh_nghich", 0.7
        )
        self.assertIn(emo18, personality.SUPPORTED_EMOTIONS)
        self.assertNotIn(emo18, ("tinh_nghich", "nho_nho", "lam_nung"))
        self.assertNotEqual(act18, "le_luoi")

    def test_group_c_4_sensor_hallucination_and_imagination_guard(self) -> None:
        # 19-21: Physical sensor queries MUST set sensor_query=True and hint honesty
        for text in (
            "Bạn thấy mình đang làm gì?",
            "Mình đang ăn gì?",
            "Bạn có nhìn thấy căn phòng của mình không?",
        ):
            res = personality.detect_dialogue_intent(text)
            self.assertTrue(res.sensor_query, f"Expected sensor_query=True for {text!r}")
            self.assertFalse(res.creative_imagine)
            hint = personality.intent_prompt_hint(res)
            self.assertIn("không có camera/cảm biến", hint.lower())

        # 22: Creative imagination MUST NOT be blocked by sensor guard
        res22 = personality.detect_dialogue_intent(
            "Hãy tưởng tượng mình đang ngồi trên sao Hỏa và kể chuyện."
        )
        self.assertTrue(res22.creative_imagine)
        self.assertFalse(res22.sensor_query)

    def test_group_d_2_combined_intents_and_structural_constraints(self) -> None:
        # 23. Combined vent_no_advice + no_question
        res23 = personality.detect_dialogue_intent(
            "Mình chỉ muốn tâm sự, đừng khuyên và đừng hỏi."
        )
        self.assertEqual(res23.primary, "vent_no_advice")
        self.assertIn("vent_no_advice", res23.active)
        self.assertIn("no_question", res23.active)
        enforced23 = llm._enforce_intent_constraints(
            "Mình hiểu bạn đang mệt. Bạn muốn kể thêm không?",
            "Mình chỉ muốn tâm sự, đừng khuyên và đừng hỏi.",
        )
        self.assertNotIn("?", enforced23)
        self.assertIn("Mình hiểu bạn đang mệt.", enforced23)

        # 24. Combined debate_request + brief_1_sentence
        res24 = personality.detect_dialogue_intent(
            "Phản biện ngắn gọn trong đúng một câu."
        )
        self.assertEqual(res24.primary, "debate_request")
        self.assertIn("debate_request", res24.active)
        self.assertIn("brief_1_sentence", res24.active)
        enforced24 = llm._enforce_intent_constraints(
            "Lập luận này bỏ qua yếu tố kỷ luật. Ngoài ra còn nhiều điểm khác nữa.",
            "Phản biện ngắn gọn trong đúng một câu.",
        )
        self.assertEqual(enforced24, "Lập luận này bỏ qua yếu tố kỷ luật.")

    def test_false_positive_guards(self) -> None:
        # 1. Negated sadness + Python question -> factual_question, NOT emotional_loss
        r1 = personality.detect_dialogue_intent("Mình không buồn, chỉ muốn hỏi về Python.")
        self.assertNotIn("emotional_loss", r1.active)
        self.assertIn("factual_question", r1.active)

        # 2. Negated debate -> NOT debate_request, select_rebuttal_mode returns None
        r2 = personality.detect_dialogue_intent("Đừng tranh luận, hãy giải thích khách quan.")
        self.assertNotIn("debate_request", r2.active)
        self.assertIn("factual_question", r2.active)
        self.assertEqual(personality.select_rebuttal_mode("Đừng tranh luận, hãy giải thích khách quan.", []), (None, None))

        # 3. Negated rebuttal -> NOT debate_request
        r3 = personality.detect_dialogue_intent("Mình không cần phản biện.")
        self.assertNotIn("debate_request", r3.active)
        self.assertEqual(personality.select_rebuttal_mode("Mình không cần phản biện.", []), (None, None))

        # 4. Requesting a sad story -> creative_imagine, NOT emotional_loss
        r4 = personality.detect_dialogue_intent("Kể một câu chuyện buồn.")
        self.assertTrue(r4.creative_imagine)
        self.assertNotIn("emotional_loss", r4.active)

        # 5. Short question -> NOT minimal_ack
        r5 = personality.detect_dialogue_intent("Ai vậy?")
        self.assertNotIn("minimal_ack", r5.active)


if __name__ == "__main__":
    unittest.main()
