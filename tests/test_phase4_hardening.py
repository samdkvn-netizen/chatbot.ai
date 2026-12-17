"""Phase 4 Hardening Test Suite: WP1 (22+ Memory Paraphrases), WP2 (20 Rebuttal/Epistemic),
WP3 (7 Proactive/Worker Race Conditions), WP4 (16 Emotion Priority Transitions).
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

import berry_app
from core import config, memory, personality, proactive, state
from face.screen_face import (
    PRIORITY_AMBIENT,
    PRIORITY_CONVERSATION,
    PRIORITY_IDLE_STATE,
    PRIORITY_INSTANT,
)


class _RunningWorkerStub:
    def isRunning(self) -> bool:
        return True


class TestPhase4Hardening(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([sys.argv[0]])

    def test_wp1_22_paraphrase_memory_and_low_confidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "wp1_hardening.db"
            memory.init_memory_db(db_path)

            memory.remember("Tên mình là Tuấn Kiệt", kind="identity_name", subject="name", db_path=db_path)
            memory.remember("Mình thích uống trà đào cam sả", kind="preference", subject="drink", db_path=db_path)
            memory.remember("Mình mê ăn phở bò tái", kind="preference", subject="food", db_path=db_path)
            memory.remember("Mình làm kỹ sư dữ liệu tại công ty phần mềm", kind="work", subject="job", db_path=db_path)
            memory.remember("Mình đang học chuyên ngành trí tuệ nhân tạo", kind="study", subject="major", db_path=db_path)
            memory.remember("Quê mình ở Huế", kind="location", subject="hometown", db_path=db_path)
            memory.remember("Mục tiêu năm nay là hoàn thành giải chạy marathon", kind="goal", subject="goal", db_path=db_path)
            memory.remember("Sinh nhật mình ngày 20 tháng 10", kind="birthday", subject="birthday", db_path=db_path)

            memory.remember(
                "Có thể người dùng thích màu tím",
                kind="preference",
                subject="low_conf_color",
                source="inferred",
                confidence=0.20,
                pinned=False,
                db_path=db_path,
            )

            memory.remember("Quê mình ở Quảng Nam", kind="location", subject="hometown", db_path=db_path)

            paraphrase_cases = [
                ("Danh xưng của mình là gì nhỉ?", "Tuấn Kiệt"),
                ("Bạn gọi mình là gì thế?", "Tuấn Kiệt"),
                ("Mình khoái thức uống nào nhất?", "trà đào"),
                ("Đồ uống yêu thích của mình là gì?", "trà đào"),
                ("Mình hay uống gì nhỉ?", "trà đào"),
                ("Món ruột của mình là gì?", "phở bò"),
                ("Mình hay ăn món gì nhất?", "phở bò"),
                ("Gu đồ ăn của mình là gì?", "phở bò"),
                ("Mình làm nghề gì vậy?", "kỹ sư dữ liệu"),
                ("Chuyên môn công việc của mình là gì?", "kỹ sư dữ liệu"),
                ("Lĩnh vực mình đang làm ở cơ quan là gì?", "kỹ sư dữ liệu"),
                ("Mình đang theo học ngành nào?", "trí tuệ nhân tạo"),
                ("Chuyên ngành đại học của mình là gì?", "trí tuệ nhân tạo"),
                ("Mình học môn gì thế?", "trí tuệ nhân tạo"),
                ("Mình xuất thân từ tỉnh nào?", "Quảng Nam"),
                ("Quê hương của mình ở đâu nhỉ?", "Quảng Nam"),
                ("Địa chỉ quê mình là đâu?", "Quảng Nam"),
                ("Định hướng năm nay của mình là gì?", "marathon"),
                ("Sắp tới mình có dự tính gì nhỉ?", "marathon"),
                ("Kế hoạch phấn đấu của mình là gì?", "marathon"),
                ("Ngày sinh của mình rơi vào hôm nào?", "20 tháng 10"),
                ("Bạn còn nhớ ngày ra đời của mình không?", "20 tháng 10"),
            ]
            self.assertGreaterEqual(len(paraphrase_cases), 20)

            for idx, (query, expected) in enumerate(paraphrase_cases, start=1):
                res = memory.recall_memories(query, limit=4, db_path=db_path)
                joined = " | ".join(r["content"] for r in res)
                self.assertIn(
                    expected,
                    joined,
                    f"Paraphrase #{idx} ({query!r}) missed {expected!r}; got: {joined!r}",
                )

            low_res = memory.recall_memories("Mình thích màu tím phải không?", limit=5, db_path=db_path)
            self.assertNotIn("màu tím", " | ".join(r["content"] for r in low_res))

            loc_res = memory.recall_memories("Quê mình ở đâu?", limit=5, db_path=db_path)
            self.assertNotIn("Huế", " | ".join(r["content"] for r in loc_res))

            self.assertEqual(
                memory.recall_memories("Biển số xe máy của hàng xóm là gì?", limit=3, db_path=db_path),
                [],
            )

    def test_wp2_20_rebuttal_and_epistemic_decisions(self) -> None:
        cases = [
            ("Trái đất phẳng chứ có tròn đâu!", "correction"),
            ("Mặt trời quay quanh trái đất mỗi ngày.", "correction"),
            ("Nước sôi ở 50 độ C ở áp suất thường.", "correction"),
            ("1 + 1 = 3 đúng không Berry?", "correction"),
            ("Python luôn nhanh hơn C++ trong mọi bài toán.", "correction"),
            ("RAM là ổ cứng lưu dữ liệu vĩnh viễn.", "correction"),
            ("HTML là ngôn ngữ lập trình mạnh nhất.", "correction"),
            ("JavaScript là Java phiên bản gọn hơn.", "correction"),
            ("Mọi lập trình viên đều phải giỏi toán cao cấp.", "intellectual"),
            ("Tất cả người thành công đều chỉ nhờ may mắn.", "intellectual"),
            ("Chắc chắn 100% cách làm này không bao giờ sai.", "intellectual"),
            ("Không ai cần ngủ đủ giấc cả đâu.", "intellectual"),
            ("Mình thích mùa đông hơn mùa hè nhiều.", None),
            ("Theo mình bộ phim hoạt hình này khá hay.", None),
            ("Mình thấy cà phê sữa đá uống ngon nhất.", None),
            ("Với mình đọc sách giấy dễ chịu hơn đọc máy.", None),
            ("Ngày mai giá vàng thế giới tăng hay giảm?", None),
            ("Trong phòng mình hiện có mấy cái ghế?", None),
            ("Tối nay đội bóng nào sẽ thắng?", None),
            ("Số dư tài khoản bạn mình còn bao nhiêu?", None),
        ]
        self.assertEqual(len(cases), 20)
        for idx, (prompt, expected_mode) in enumerate(cases, start=1):
            mode, fact = personality.select_rebuttal_mode(prompt, [], quiet=False)
            self.assertEqual(
                mode,
                expected_mode,
                f"WP2 scenario #{idx} ({prompt!r}): expected {expected_mode!r}, got {mode!r}",
            )
            if expected_mode is not None:
                hint = personality.rebuttal_prompt_hint(mode, fact)
                self.assertTrue(bool(hint))

    def test_wp3_7_proactive_and_worker_race_conditions(self) -> None:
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
                timers_before = len(win.findChildren(QTimer))

                win._busy = True
                self.assertFalse(win._start_proactive_dialogue(proactive.ProactiveState.CURIOUS, 40.0))
                win._busy = False

                win._worker = _RunningWorkerStub()
                self.assertTrue(win._is_user_busy_for_proactive())
                self.assertFalse(win._start_proactive_dialogue(proactive.ProactiveState.CURIOUS, 40.0))
                win._worker = None

                win._listening = True
                win._listen_worker = _RunningWorkerStub()
                self.assertTrue(win._is_user_busy_for_proactive())
                win._listening = False
                win._listen_worker = None

                win._speaking = True
                self.assertTrue(win._is_user_busy_for_proactive())
                win._speaking = False

                for _ in range(5):
                    win._note_user_activity()
                self.assertEqual(win._proactive_state, proactive.ProactiveState.ACTIVE)

                win._proactive_dialogue_pending = True
                win._proactive_dialogue_worker = _RunningWorkerStub()
                self.assertFalse(win._start_proactive_dialogue(proactive.ProactiveState.PLAYFUL, 60.0))

                stale_gen = getattr(win, "_proactive_gen", 0)
                win._proactive_dialogue_worker = None
                win._note_user_activity()
                emitted_flag = {"called": False}
                orig_emit = win._emit_proactive
                win._emit_proactive = lambda line: emitted_flag.__setitem__("called", True) or True
                try:
                    fake_reply = personality.CompanionReply(
                        reply="Câu cũ bị trễ", emotion="to_mo", action="nghieng_dau", intensity=0.5
                    )
                    win._on_proactive_dialogue_done(fake_reply, gen=stale_gen)
                    self.assertFalse(emitted_flag["called"], "Stale cancelled proactive reply must be discarded")
                finally:
                    win._emit_proactive = orig_emit

                self.assertEqual(len(win.findChildren(QTimer)), timers_before)
            finally:
                win.close()
                self.app.processEvents()
                config.HISTORY_PATH, config.CONFIG_PATH, config.DB_PATH = old_hist, old_cfg, old_db

    def test_wp4_16_emotion_priority_transitions(self) -> None:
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
                win._set_emotion("to_mo", hold_seconds=2.0, priority=PRIORITY_AMBIENT)
                self.assertEqual(win._face.expression(), "to_mo")
                self.assertEqual(win._current_emotion, "to_mo")

                win._set_emotion("buon_ngu", hold_seconds=0.0, priority=PRIORITY_IDLE_STATE)
                self.assertEqual(win._face.expression(), "to_mo")

                win._set_emotion("vui", hold_seconds=4.0, instant=False, priority=PRIORITY_CONVERSATION)
                self.assertEqual(win._face.expression(), "vui")
                self.assertEqual(win._current_emotion, "vui")

                win._emotion_changed_at = time.perf_counter() - 0.5
                win._set_emotion("buon_ngu", hold_seconds=0.0, priority=PRIORITY_IDLE_STATE)
                self.assertEqual(win._face.expression(), "vui")
                self.assertEqual(win._current_emotion, "vui")

                win._set_emotion("to_mo", hold_seconds=0.0, priority=PRIORITY_AMBIENT)
                self.assertEqual(win._face.expression(), "vui")
                self.assertEqual(win._current_emotion, "vui")

                win._set_emotion("ngac_nhien", hold_seconds=1.0, instant=True, priority=PRIORITY_INSTANT)
                self.assertEqual(win._face.expression(), "vui")

                win._set_emotion("quan_tam", hold_seconds=3.0, instant=True, priority=PRIORITY_CONVERSATION)
                self.assertEqual(win._face.expression(), "quan_tam")

                win._set_emotion("ngac_nhien", hold_seconds=10.0, instant=True, priority=PRIORITY_CONVERSATION)
                self.assertLessEqual(win._emotion_hold_until - time.perf_counter(), 3.2)

                win._state_manager.force_state(state.InteractionState.LISTENING)
                win._set_emotion("vui", hold_seconds=2.0, instant=True, priority=PRIORITY_CONVERSATION)
                self.assertEqual(win._face.expression(), "ngac_nhien")

                win._state_manager.force_state(state.InteractionState.ERROR)
                win._set_emotion("vui", hold_seconds=2.0, instant=True, priority=PRIORITY_CONVERSATION)
                self.assertEqual(win._face.expression(), "ngac_nhien")

                win._state_manager.force_state(state.InteractionState.DISABLED)
                win._set_emotion("vui", hold_seconds=2.0, instant=True, priority=PRIORITY_CONVERSATION)
                self.assertEqual(win._face.expression(), "ngac_nhien")

                win._state_manager.force_state(state.InteractionState.THINKING)
                win._busy = True
                win._set_emotion("vui", hold_seconds=2.0, instant=True, priority=PRIORITY_CONVERSATION)
                self.assertEqual(win._face.expression(), "ngac_nhien")
                win._busy = False

                win._state_manager.force_state(state.InteractionState.IDLE)
                win._set_emotion("tinh_nghich", hold_seconds=2.0, instant=True, priority=PRIORITY_CONVERSATION)
                self.assertEqual(win._face.expression(), "tinh_nghich")

                win._speaking = True
                win._expr_seq += 1
                win._reset_expression(win._expr_seq)
                self.assertEqual(win._face.expression(), "tinh_nghich")
                win._speaking = False

                win._emotion_hold_until = 0.0
                win._emotion_changed_at = 0.0
                win._expr_seq += 1
                win._reset_expression(win._expr_seq)
                self.assertEqual(win._face.expression(), "binh_thuong")
                self.assertEqual(win._emotion_priority, 0)

                win._emotion_changed_at = 0.0
                win._set_emotion("to_mo", hold_seconds=1.0, priority=PRIORITY_IDLE_STATE)
                self.assertEqual(win._face.expression(), "to_mo")
            finally:
                win.close()
                self.app.processEvents()
                config.HISTORY_PATH, config.CONFIG_PATH, config.DB_PATH = old_hist, old_cfg, old_db


if __name__ == "__main__":
    unittest.main()
