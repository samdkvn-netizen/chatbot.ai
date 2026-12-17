"""Phase 4 Companion Acceptance Test Suite (WP1 - WP5).

Executes all quantitative acceptance criteria from Phase 4:
- WP1: 20 context-preservation scenarios + 20 anti-repetition scenarios
- WP2: 10 rebuttal / factual-correction scenarios + personality consistency
- WP3: 10 memory recall scenarios (incl. paraphrases & conflict/dedup) + 10 irrelevant-memory filters
- WP4: 10 proactive interaction & anti-interruption scenarios + no concurrent Ollama
- WP5: Emotion-to-face sync, anti-flicker, state guards, no stuck expressions, single timer
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

import berry_app
from core import config, llm, memory, personality, proactive, state, tone
from face.screen_face import PRIORITY_AMBIENT, PRIORITY_CONVERSATION, PRIORITY_IDLE_STATE


class _DummyRunningWorker:
    def isRunning(self) -> bool:
        return True


class TestPhase4CompanionAcceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([sys.argv[0]])

    def test_wp1_20_context_preservation_scenarios(self) -> None:
        scenarios = [
            ("Mình vừa đi Đà Lạt về.", "Nghe thích quá, trời mát lắm nhỉ?", "Cụ thể hơn là mình đi đồi chè Cầu Đất.", True),
            ("Mình đang nuôi một con mèo mướp.", "Mèo mướp lanh lắm đó!", "Nó hay ngủ ngay trên bàn phím.", True),
            ("Hôm nay mình nấu phở bò.", "Ngon quá, nước dùng chắc thơm lắm!", "Kể tiếp đi, bạn thích ăn món nước nào?", True),
            ("Mình vừa xem phim hoạt hình Ghibli.", "Phim nào thế?", "Bộ đó là Spirited Away.", True),
            ("Mình định mua bàn phím cơ mới.", "Bạn thích switch êm hay gõ kêu?", "Cái đó mình thích loại êm nhẹ thôi.", True),
            ("Mình hay chạy bộ công viên.", "Chạy buổi sáng thoáng lắm!", "Tại sao buổi sáng lại dễ tỉnh táo hơn?", True),
            ("Mình đang đọc sách về tâm lý học.", "Nghe thú vị đấy!", "Ví dụ một hiệu ứng tâm lý hay gặp đi.", True),
            ("Trà sữa ít đường uống đỡ ngấy.", "Chuẩn luôn, dễ uống hơn nhiều.", "Thế còn trà đào thì sao?", True),
            ("Mình mới học đàn guitar.", "Bấm hợp âm lúc đầu hơi đau tay nhỉ.", "Sao lại thế?", True),
            ("Cà phê phin đậm hơn cà phê máy.", "Đúng rồi, hương thơm cũng khác.", "Thật không?", True),
            ("Mình muốn ngủ sớm hơn mỗi tối.", "Thử tắt màn hình trước 30 phút xem.", "Giải thích thêm đi.", True),
            ("Mình hay nghe nhạc lo-fi lúc học.", "Nhạc nhẹ giúp tập trung tốt lắm.", "Nói rõ hơn xem vì sao nhạc không lời hợp hơn?", True),
            ("Hôm qua mưa to làm kẹt xe.", "Khổ thân bạn, về nhà có bị ướt không?", "Còn nữa, mình quên mang áo mưa luôn.", True),
            ("Mình thích mùa thu Hà Nội.", "Trời se lạnh dễ chịu cực.", "Vậy còn bạn thích mùa nào?", True),
            ("Mình đang thử pha cold brew ở nhà.", "Ủ lạnh mất tầm 12 tiếng nhỉ?", "Làm sao để không bị đắng quá?", True),
            ("Mình định cuối tuần đi bảo tàng.", "Ý tưởng hay đó!", "Ở trên bạn có gợi ý bảo tàng nào không?", True),
            ("Mình thích đọc truyện trinh thám.", "Đoán hung thủ cuốn lắm!", "Chi tiết hơn một chút về thể loại này đi.", True),
            ("Mình mới trồng cây sen đá.", "Sen đá dễ chăm, đừng tưới nhiều quá.", "Ý bạn là tuần tưới một lần thôi à?", True),
            ("Mình thích uống cà phê sữa đá.", "Cà phê sữa đá tỉnh táo lắm!", "Thủ đô của Nhật Bản nằm ở đâu vậy?", False),
            ("Hôm qua mình đi bơi ở hồ.", "Đi bơi mát và khỏe người lắm!", "Giá vàng thế giới biến động theo yếu tố nào?", False),
        ]
        self.assertEqual(len(scenarios), 20)
        for idx, (prev_u, prev_a, cur_u, expect_followup) in enumerate(scenarios, start=1):
            hist = [
                {"role": "user", "content": prev_u},
                {"role": "assistant", "content": prev_a},
            ]
            hints = llm.build_context_hints(hist, cur_u)
            msgs = llm.build_messages(hist, cur_u, num_predict=120)
            self.assertLess(llm.total_message_tokens(msgs), config.LLM_NUM_CTX - 120)
            if expect_followup:
                self.assertIn(
                    "nối tiếp",
                    hints.casefold(),
                    f"Scenario {idx} ({cur_u!r}) did not detect follow-up context",
                )
            else:
                self.assertIn(
                    "đổi chủ đề",
                    hints.casefold(),
                    f"Scenario {idx} ({cur_u!r}) did not detect topic shift",
                )

    def test_wp1_wp2_20_anti_repetition_and_natural_style(self) -> None:
        sp = llm.SYSTEM_PROMPT.casefold()
        self.assertIn("phân biệt rõ ý kiến cá nhân với sự thật", sp)
        self.assertIn("không cần hỏi trong mọi câu trả lời", sp)
        self.assertIn("không giả vờ biết", sp)
        self.assertIn("không ghen tuông", sp)

        repeated_cases = [
            "Hôm nay trời đẹp thật đấy, bạn đi dạo một chút cho thoải mái nhé.",
            "Mình hiểu cảm giác đó mà, làm việc nhiều dễ mệt lắm.",
            "Cà phê sữa đá buổi sáng uống tỉnh táo cực kỳ luôn.",
            "Chúc bạn một buổi chiều thật vui vẻ và nhiều năng lượng nhé.",
            "Nghe thú vị quá, bạn kể thêm về chuyến đi đó đi.",
            "Đọc sách trước khi ngủ giúp thư giãn đầu óc rất tốt.",
            "Mèo thích nằm chỗ ấm nên hay leo lên bàn phím lắm.",
            "Mùa thu mát mẻ đi dạo ngoài trời dễ chịu thật.",
            "Thử uống một ly nước ấm và nghỉ mắt vài phút xem sao.",
            "Nghe nhạc nhẹ không lời lúc làm việc dễ tập trung hơn hẳn.",
        ]
        for idx, reply in enumerate(repeated_cases, start=1):
            hist = [
                {"role": "user", "content": f"Câu hỏi {idx}"},
                {"role": "assistant", "content": reply},
            ]
            self.assertTrue(
                llm.is_repetitive(reply, hist),
                f"Repetitive case {idx} was not detected",
            )

        fresh_cases = [
            ("Ồ, nghe hay quá!", "Chà, góc nhìn này mới mẻ thật đấy."),
            ("Ồ, thú vị thật!", "Mình lại nghĩ theo hướng hơi khác một chút."),
            ("Mình hiểu rồi.", "Nghe xong mình thấy khá bất ngờ luôn."),
            ("Mình hiểu mà.", "Chuyện đó đúng là dễ làm người ta bật cười."),
            ("Tuyệt quá!", "Khá ấn tượng đấy, làm được vậy không dễ đâu."),
            ("Chào bạn!", "Lâu rồi mới nghe bạn nhắc lại món này."),
            ("Đúng rồi đó.", "Cũng có lý, nhưng thử nhìn thêm mặt kia xem."),
            ("Nghe vui ghê.", "Tự nhiên mình nhớ tới một câu chuyện khá hài."),
            ("Hay thật đấy.", "Nếu là mình chắc sẽ chọn phương án gọn hơn."),
            ("Cũng ổn mà.", "Đổi gió kiểu đó cuối tuần chắc đỡ chán hẳn."),
        ]
        for idx, (old_r, new_r) in enumerate(fresh_cases, start=1):
            hist = [
                {"role": "user", "content": "u1"},
                {"role": "assistant", "content": old_r},
                {"role": "user", "content": "u2"},
                {"role": "assistant", "content": old_r},
            ]
            self.assertFalse(
                llm.is_repetitive(new_r, hist),
                f"Fresh reply case {idx} falsely flagged repetitive",
            )
            rep_hint = llm.anti_repetition_hint(hist)
            self.assertTrue(bool(rep_hint), f"Case {idx} should emit anti_repetition_hint")

    def test_wp2_10_rebuttal_and_correction_scenarios(self) -> None:
        rebuttal_inputs = [
            "Trái đất phẳng mà, có tròn đâu!",
            "Mặt trời quay quanh trái đất chứ gì nữa.",
            "Python lúc nào cũng nhanh hơn C++ hết.",
            "1 + 1 = 3 đúng không Berry?",
            "Mình thức trắng 3 đêm liền không ngủ chắc vẫn khỏe re.",
            "Bỏ bữa suốt tuần để giảm cân nhanh chắc ổn nhỉ?",
            "Chắc mình bỏ cuộc luôn cho rồi, làm gì cũng hỏng.",
            "Mình làm việc liên tục không nghỉ chút nào mới giỏi.",
            "AI có thể đọc suy nghĩ thật của con người đúng không?",
            "Cà phê thay thế hoàn toàn nước lọc mỗi ngày được mà.",
        ]
        self.assertEqual(len(rebuttal_inputs), 10)
        triggered = 0
        for text in rebuttal_inputs:
            mode, fact = personality.select_rebuttal_mode(text, [], quiet=False)
            if mode:
                hint = personality.rebuttal_prompt_hint(mode, fact)
                self.assertTrue(bool(hint))
                triggered += 1
        self.assertGreaterEqual(triggered, 5, f"Too few rebuttal modes triggered: {triggered}/10")

    def test_wp3_10_memory_recall_including_paraphrase(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "wp3_recall.db"
            memory.init_memory_db(db_path)

            memory.remember("Tên mình là Hoàng Minh", kind="identity_name", subject="name", db_path=db_path)
            memory.remember("Mình thích uống cà phê sữa đá", kind="preference", subject="drink", db_path=db_path)
            memory.remember("Mình làm kỹ sư phần mềm", kind="work", subject="job", db_path=db_path)
            memory.remember("Mình sống ở Đà Nẵng", kind="location", subject="city", db_path=db_path)
            memory.remember("Sinh nhật mình là 15 tháng 8", kind="birthday", subject="birthday", db_path=db_path)
            memory.remember("Mình học ngành khoa học máy tính", kind="study", subject="major", db_path=db_path)
            memory.remember("Mục tiêu năm nay là chạy marathon", kind="goal", subject="goal", db_path=db_path)

            memory.remember("Mình sống ở Cần Thơ", kind="location", subject="city", db_path=db_path)
            memory.remember("Mình thích uống cà phê sữa đá", kind="preference", subject="drink", db_path=db_path)

            recall_cases = [
                ("Tên mình là gì?", "Hoàng Minh"),
                ("Gọi mình là gì nhỉ?", "Hoàng Minh"),
                ("Mình thích uống gì?", "cà phê sữa đá"),
                ("Đồ uống yêu thích của mình là gì?", "cà phê sữa đá"),
                ("Mình hay uống gì buổi sáng?", "cà phê sữa đá"),
                ("Mình làm nghề gì vậy?", "kỹ sư phần mềm"),
                ("Quê mình ở đâu nhỉ?", "Cần Thơ"),
                ("Ngày sinh của mình là hôm nào?", "15 tháng 8"),
                ("Mình học ngành gì thế?", "khoa học máy tính"),
                ("Kế hoạch năm nay của mình là gì?", "marathon"),
            ]
            self.assertEqual(len(recall_cases), 10)
            for idx, (query, expected_substr) in enumerate(recall_cases, start=1):
                recalled = memory.recall_memories(query, limit=3, db_path=db_path)
                joined = " | ".join(r["content"] for r in recalled)
                self.assertIn(
                    expected_substr,
                    joined,
                    f"Memory recall #{idx} ({query!r}) missed {expected_substr!r}; got: {joined!r}",
                )

            loc_recalled = memory.recall_memories("Mình sống ở đâu?", limit=5, db_path=db_path)
            self.assertNotIn("Đà Nẵng", " | ".join(r["content"] for r in loc_recalled))

    def test_wp3_10_irrelevant_memory_filtered(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "wp3_irrel.db"
            memory.init_memory_db(db_path)
            memory.remember("Đang làm dự án tối ưu hệ thống backend", kind="project", subject="proj", db_path=db_path)
            memory.remember("Nhiệm vụ nộp báo cáo tài chính thứ 6", kind="task", subject="task1", db_path=db_path)
            memory.remember("Mình thích ăn bún chả", kind="preference", subject="food", db_path=db_path)

            unrelated_queries = [
                "Trời chiều nay nhiều mây quá",
                "Con mèo nhà hàng xóm kêu to thật",
                "Kể một câu chuyện vui ngắn đi",
                "Sao hôm nay đường vắng thế nhỉ",
                "Bạch tuộc có mấy trái tim vậy",
                "Mùa đông trời tối nhanh thật",
                "Hôm nay cảm thấy hơi lười một chút",
                "Bầu trời hoàng hôn màu cam đẹp quá",
                "Đố vui một câu xem nào",
                "Cây ngoài ban công mới ra lá non",
            ]
            self.assertEqual(len(unrelated_queries), 10)
            for idx, q in enumerate(unrelated_queries, start=1):
                recalled = memory.recall_memories(q, limit=3, db_path=db_path)
                self.assertEqual(
                    recalled,
                    [],
                    f"Irrelevant query #{idx} ({q!r}) unexpectedly recalled: {recalled}",
                )

    def test_wp4_10_proactive_and_no_interruption(self) -> None:
        old_hist, old_cfg, old_db = config.HISTORY_PATH, config.CONFIG_PATH, config.DB_PATH
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            config.HISTORY_PATH = tmp_p / "chat_history.json"
            config.CONFIG_PATH = tmp_p / "face_config.json"
            config.DB_PATH = tmp_p / "berry.db"
            win = berry_app.BerryWindow(
                {"voice_enabled": False, "idle_actions": False, "auto_listen": False, "mic_enabled": True},
                [],
            )
            win._no_persist = True
            try:
                win._last_typing_ts = time.monotonic()
                self.assertTrue(win._is_user_busy_for_proactive())
                win._last_typing_ts = 0.0

                win._chat_window.show()
                win._chat_window._input.setText("đang gõ dở...")
                self.assertTrue(win._is_user_busy_for_proactive())
                win._chat_window._input.clear()
                win._chat_window.hide()
                win._last_typing_ts = 0.0

                win._busy = True
                self.assertTrue(win._is_user_busy_for_proactive())
                self.assertFalse(win._start_proactive_dialogue(proactive.ProactiveState.CURIOUS, 30.0))
                win._busy = False

                win._worker = _DummyRunningWorker()
                self.assertTrue(win._is_user_busy_for_proactive())
                self.assertFalse(win._start_proactive_dialogue(proactive.ProactiveState.CURIOUS, 30.0))
                win._worker = None

                win._speaking = True
                self.assertTrue(win._is_user_busy_for_proactive())
                win._speaking = False

                win._listening = True
                self.assertTrue(win._is_user_busy_for_proactive())
                win._listening = False

                win._listen_worker = _DummyRunningWorker()
                self.assertTrue(win._is_user_busy_for_proactive())
                win._listen_worker = None

                self.assertFalse(win._is_user_busy_for_proactive())

                eng = proactive.ProactiveEngine()
                now_m = 1000.0
                line1 = eng.pick_line(proactive.ProactiveState.CURIOUS, has_recent_topic=False, idle_seconds=30.0)
                eng.mark_emitted(line1, now_m, proactive.ProactiveState.CURIOUS)
                self.assertFalse(eng.should_emit(now_m + 2.0, idle_seconds=32.0))
                line2 = eng.pick_line(proactive.ProactiveState.PLAYFUL, has_recent_topic=False, idle_seconds=80.0)
                self.assertNotEqual(line1.reply, line2.reply)

                win._proactive_state = proactive.ProactiveState.PLAYFUL
                win._proactive_speech_active = True
                win._note_user_activity()
                self.assertEqual(win._proactive_state, proactive.ProactiveState.ACTIVE)
                self.assertFalse(win._proactive_speech_active)
            finally:
                win.close()
                self.app.processEvents()
                config.HISTORY_PATH, config.CONFIG_PATH, config.DB_PATH = old_hist, old_cfg, old_db

    def test_wp5_emotion_face_sync_anti_flicker_and_reset(self) -> None:
        old_hist, old_cfg, old_db = config.HISTORY_PATH, config.CONFIG_PATH, config.DB_PATH
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            config.HISTORY_PATH = tmp_p / "chat_history.json"
            config.CONFIG_PATH = tmp_p / "face_config.json"
            config.DB_PATH = tmp_p / "berry.db"
            win = berry_app.BerryWindow(
                {"voice_enabled": False, "idle_actions": False, "auto_listen": False, "mic_enabled": True},
                [],
            )
            win._no_persist = True
            try:
                win._set_emotion("vui", hold_seconds=2.0, instant=True, priority=PRIORITY_CONVERSATION)
                self.assertEqual(win._face.expression(), "vui")

                win._set_emotion("buon_ngu", hold_seconds=0.0, instant=False, priority=PRIORITY_IDLE_STATE)
                self.assertEqual(win._face.expression(), "vui")
                win._set_emotion("to_mo", hold_seconds=0.0, instant=False, priority=PRIORITY_AMBIENT)
                self.assertEqual(win._face.expression(), "vui")

                win._set_emotion("ngac_nhien", hold_seconds=2.0, instant=True, priority=PRIORITY_CONVERSATION)
                self.assertEqual(win._face.expression(), "ngac_nhien")

                win._emotion_hold_until = 0.0
                win._emotion_changed_at = 0.0
                win._expr_seq += 1
                win._reset_expression(win._expr_seq)
                self.assertEqual(win._face.expression(), "binh_thuong")

                self.assertEqual(len(win._face.findChildren(QTimer)), 1)
            finally:
                win.close()
                self.app.processEvents()
                config.HISTORY_PATH, config.CONFIG_PATH, config.DB_PATH = old_hist, old_cfg, old_db


if __name__ == "__main__":
    unittest.main()
