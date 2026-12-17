"""Kiểm thử 14 tình huống Natural Language & Conversation Context Engine của Berry."""

from __future__ import annotations

import unittest

from core import context_intelligence as ci
from core import llm, memory


class TestNaturalLanguageContext14Scenarios(unittest.TestCase):
    def test_01_multiturn_same_topic_elliptical_bluetooth(self) -> None:
        history = [
            {"role": "user", "content": "Hôm nay mình vừa mua một chiếc tai nghe mới."},
            {"role": "assistant", "content": "Tai nghe mới à? Bạn mua loại nào thế?"},
        ]
        prag = ci.analyze_pragmatics("Loại Bluetooth.", history)
        self.assertTrue(prag.is_elliptical)
        self.assertIn("tai nghe", prag.referent_hint.lower())
        hints = llm.build_context_hints(history, "Loại Bluetooth.")
        self.assertIn("[THAM CHIẾU]", hints)

    def test_02_short_sentence_continuation(self) -> None:
        history = [
            {"role": "user", "content": "Hôm nay mình đi ăn bún đậu ngon cực."},
            {"role": "assistant", "content": "Nghe hấp dẫn ghê, ăn kèm mắm tôm là hết sảy."},
        ]
        hints = llm.build_context_hints(history, "Thế à?")
        self.assertIn("[NGỮ CẢNH]", hints)
        prag = ci.analyze_pragmatics("Thế à?", history)
        self.assertTrue(prag.is_minimal_signal)

    def test_03_referential_pronouns(self) -> None:
        history = [
            {"role": "user", "content": "Mình mới xem bộ phim hoạt hình hay lắm."},
            {"role": "assistant", "content": "Bộ nào mà làm bạn khen thế?"},
        ]
        for utterance in ("Nó hay ở phần nhạc.", "Còn cái kia thì sao?", "Vậy còn bạn?"):
            hints = llm.build_context_hints(history, utterance)
            self.assertIn("nối tiếp lượt trước", hints, f"Thiếu nối tiếp cho: {utterance}")

    def test_04_sudden_topic_switch(self) -> None:
        history = [
            {"role": "user", "content": "Mình mới mua tai nghe Bluetooth mới."},
            {"role": "assistant", "content": "Nghe thích nhỉ, âm thanh ổn không?"},
        ]
        hints = llm.build_context_hints(history, "Tối nay đi ăn lẩu Thái hay nướng đây?")
        self.assertIn("đổi chủ đề", hints)

    def test_05_long_story_context_preserved(self) -> None:
        story = (
            "Sáng nay mình dậy sớm đi dạo quanh hồ, trời hơi se lạnh mà gió mát cực kỳ. "
            "Lúc đi ngang qua quán cà phê cũ tự nhiên gặp lại một người bạn cấp ba lâu lắm "
            "không gặp, hai đứa ngồi kể chuyện cũ gần hai tiếng luôn."
        )
        msgs = llm.build_messages([], story)
        self.assertEqual(msgs[-1]["role"], "user")
        self.assertIn("quán cà phê cũ", msgs[-1]["content"])

    def test_06_joke_detection(self) -> None:
        prag = ci.analyze_pragmatics("Chắc mình thành người ngoài hành tinh mất rồi.")
        self.assertTrue(prag.is_joke)
        self.assertIn("[ĐÙA VUI]", prag.prompt_hint)

    def test_07_sarcasm_detection(self) -> None:
        prag = ci.analyze_pragmatics("Tuyệt vời ghê... đúng lúc ra khỏi nhà thì trời đổ mưa to.")
        self.assertTrue(prag.is_sarcasm)
        self.assertIn("[HÀM Ý]", prag.prompt_hint)

    def test_08_disagreement_detection(self) -> None:
        prag = ci.analyze_pragmatics("Mình không đồng ý đâu, làm vội dễ sai lắm.")
        self.assertTrue(prag.is_disagreement)
        self.assertIn("[QUAN ĐIỂM]", prag.prompt_hint)

    def test_09_user_correction(self) -> None:
        history = [
            {"role": "user", "content": "Mình đang tìm tai nghe mới."},
            {"role": "assistant", "content": "Bạn thích tai nghe nhét tai nhỏ gọn đúng không?"},
        ]
        prag = ci.analyze_pragmatics("Không phải ý mình, ý mình là loại chụp tai cơ.", history)
        self.assertTrue(prag.is_correction)
        self.assertIn("[ĐÍNH CHÍNH]", prag.prompt_hint)

    def test_10_memory_provenance_confirmed_vs_inferred(self) -> None:
        formatted = memory.format_memories(
            [
                {"kind": "preference", "content": "Thích uống trà đào", "source": "explicit", "tier": "long_term"},
                {"kind": "fact", "content": "Đang quan tâm phim hoạt hình", "source": "inferred", "tier": "short_term"},
            ]
        )
        self.assertIn("đã xác nhận", formatted)
        self.assertIn("suy luận", formatted)

    def test_11_knowledge_question_intent(self) -> None:
        intent, num_predict = llm.classify_intent("Giải thích tại sao bầu trời lại có màu xanh?")
        self.assertEqual(intent, "explain")
        self.assertGreaterEqual(num_predict, 200)

    def test_12_negative_emotion_signal(self) -> None:
        emo = ci.analyze_communication_emotion("Hôm nay buồn quá, chán nản và mệt mỏi thật sự.")
        self.assertEqual(emo.signal, ci.CommunicationSignal.SAD)
        self.assertEqual(emo.expression, "quan_tam")

    def test_13_single_word_or_emoji(self) -> None:
        prag_emoji = ci.analyze_pragmatics("😂", [{"role": "assistant", "content": "Chuyện vịt qua đường vui ghê."}])
        self.assertTrue(prag_emoji.is_minimal_signal)
        self.assertIn("[PHẢN ỨNG NGẮN]", prag_emoji.prompt_hint)

        prag_word = ci.analyze_pragmatics("haizz", [])
        self.assertTrue(prag_word.is_minimal_signal)

    def test_14_ambiguous_reference_and_indirect_remark(self) -> None:
        prag_amb = ci.analyze_pragmatics("Cái kia dùng ổn không?", [])
        self.assertTrue(prag_amb.is_ambiguous_reference)
        self.assertIn("[THAM CHIẾU MƠ HỒ]", prag_amb.prompt_hint)

        prag_ind = ci.analyze_pragmatics("Hôm nay nóng thật đấy.", [])
        self.assertTrue(prag_ind.is_indirect)
        self.assertIn("[CÂU GIÁN TIẾP]", prag_ind.prompt_hint)

    def test_output_cleaner_unwraps_quotes_and_anti_cliche_hint(self) -> None:
        emo, text = llm.parse_response('[vui] "Nghe cũng hay đấy, mình thích kiểu đó!"')
        self.assertEqual(emo, "vui")
        self.assertEqual(text, "Nghe cũng hay đấy, mình thích kiểu đó!")

        hist = [
            {"role": "user", "content": "Hôm nay vui quá"},
            {"role": "assistant", "content": "Ồ, nghe cũng thích ghê! Bạn đi đâu thế?"},
            {"role": "user", "content": "Đi ăn kem"},
            {"role": "assistant", "content": "Mình hiểu cảm giác đó, kem vị gì vậy?"},
        ]
        rep = llm.anti_repetition_hint(hist)
        self.assertIn("Ồ", rep)
        self.assertIn("Mình hiểu", rep)

    def test_casual_context_avoids_false_sleepy_serious_and_topic_shift(self) -> None:
        """Giai đoạn 2: không ép sai buon_ngu/SERIOUS và không báo đổi chủ đề giả khi nối mạch."""
        from core import tone as tone_mod

        # (a) "uống giờ này có bị mất ngủ không?" không được gán nhầm buon_ngu.
        self.assertNotEqual(
            llm.detect_emotion_keywords("Bạn nghĩ uống giờ này có bị mất ngủ không?"),
            "buon_ngu",
        )

        # (b) Chia sẻ đi chơi cuối tuần không được ép sang SERIOUS / task_mode.
        tp = tone_mod.select_tone(
            "À mà cuối tuần này mình định đi Đà Lạt chơi 2 ngày.", []
        )
        self.assertNotEqual(tp.name, tone_mod.SERIOUS)
        self.assertFalse(tp.task_mode)

        # (c) Lượt hỏi nối mạch sau "pha ly trà sữa" không bị chèn cảnh báo đổi chủ đề.
        hist = [
            {"role": "user", "content": "Mình vừa đi làm về, hơi mệt nhưng đang pha ly trà sữa tự thưởng."},
            {"role": "assistant", "content": "Nghe dễ chịu ghê, uống chậm thôi cho đỡ mệt."},
        ]
        hints = llm.build_context_hints(hist, "Bạn nghĩ uống giờ này có bị mất ngủ không?")
        self.assertNotIn("đổi chủ đề", hints.casefold())
        self.assertIn("nối tiếp", hints.casefold())


if __name__ == "__main__":
    unittest.main(verbosity=2)
