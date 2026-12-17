"""Unit tests cho tính năng Cài đặt Giao tiếp & Xưng hô (V1)."""

from __future__ import annotations

import json
import os
import random
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from app.bootstrap import load_json, save_json
from core import config, dialogue, llm, proactive
from face.settings_dialog import SettingsDialog


def _ensure_qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class TestCommunicationSettingsCore(unittest.TestCase):
    """Kiểm thử dataclass, sanitize, preset, định dạng & render prompt."""

    def tearDown(self) -> None:
        # Luôn trả về mặc định sau mỗi test để không ảnh hưởng test khác.
        config.set_communication_settings(config.CommunicationSettings())

    def test_defaults_and_backward_compat_old_face_config(self) -> None:
        old_cfg = {
            "voice_enabled": True,
            "quiet_mode": False,
            "x": 100,
            "y": 200,
        }
        comm = config.CommunicationSettings.from_dict(old_cfg)
        self.assertEqual(comm.char_name, "Berry")
        self.assertEqual(comm.user_name, "")
        self.assertEqual(comm.preset, "friendly")
        self.assertEqual(comm.bot_pronoun, "mình")
        self.assertEqual(comm.user_pronoun, "bạn")
        self.assertTrue(comm.is_default_pronouns())
        self.assertTrue(comm.is_fully_default())

    def test_sanitize_strips_tags_control_chars_limits_length_and_fallbacks(self) -> None:
        dirty = {
            "communication": {
                "char_name": "  [Mimi]\n<script>   ",
                "user_name": "An\t\r\n[admin]<>",
                "bot_pronoun": "   \n[]<>  ",
                "user_pronoun": "   anh   siêu   dài   vượt   mười   sáu   ký   tự   ",
                "preset": "custom",
            }
        }
        comm = config.CommunicationSettings.from_dict(dirty)
        self.assertNotIn("[", comm.char_name)
        self.assertNotIn("]", comm.char_name)
        self.assertNotIn("<", comm.char_name)
        self.assertNotIn(">", comm.char_name)
        self.assertNotIn("\n", comm.char_name)
        self.assertLessEqual(len(comm.char_name), config.COMM_NAME_MAX_LEN)
        self.assertNotIn("[", comm.user_name)
        self.assertNotIn("\n", comm.user_name)
        # bot_pronoun rỗng sau lọc -> fallback mặc định "mình"
        self.assertEqual(comm.bot_pronoun, "mình")
        self.assertLessEqual(len(comm.user_pronoun), config.COMM_PRONOUN_MAX_LEN)

        # Tất cả rỗng -> fallback mặc định
        empty_comm = config.CommunicationSettings.from_dict(
            {"char_name": "   ", "bot_pronoun": "", "user_pronoun": "<>"}
        )
        self.assertEqual(empty_comm.char_name, "Berry")
        self.assertEqual(empty_comm.bot_pronoun, "mình")
        self.assertEqual(empty_comm.user_pronoun, "bạn")

    def test_preset_custom_and_capitalization(self) -> None:
        comm = config.CommunicationSettings.from_dict(
            {
                "char_name": "Mimi",
                "user_name": "An",
                "preset": "polite_male",
            }
        )
        self.assertEqual(comm.bot_pronoun, "em")
        self.assertEqual(comm.user_pronoun, "anh")
        self.assertEqual(comm.preset, "polite_male")
        self.assertEqual(comm.user_address(capitalize=False), "anh An")
        self.assertEqual(comm.user_address(capitalize=True), "Anh An")

        rendered = config.format_comm_text(
            "{Bot} ở đây nè, {User_call} ăn gì chưa?", comm
        )
        self.assertEqual(rendered, "Em ở đây nè, Anh An ăn gì chưa?")

        bestie = config.CommunicationSettings.from_dict(
            {"char_name": "Mimi", "preset": "bestie"}
        )
        self.assertEqual((bestie.bot_pronoun, bestie.user_pronoun), ("tớ", "cậu"))

    def test_system_prompt_and_few_shot_use_new_pronouns_and_keep_emotion_rule(self) -> None:
        for preset, expected_bot, expected_user in (
            ("polite_male", "em", "anh"),
            ("bestie", "tớ", "cậu"),
        ):
            with self.subTest(preset=preset):
                comm = config.CommunicationSettings.from_dict(
                    {"char_name": "Mimi", "user_name": "An", "preset": preset}
                )
                prompt = llm.build_system_prompt(comm)
                self.assertIn("Bạn là Mimi", prompt)
                self.assertIn(f'xưng "{expected_bot}", gọi "{expected_user}"', prompt)
                self.assertIn("NHÃN CẢM XÚC:", prompt)
                self.assertIn("[binh_thuong]", prompt)
                # Khối Few-Shot không lộ thẻ cảm xúc [...] và không lẫn cứng "mình"/"bạn"
                few_shot = prompt.split("VÍ DỤ HỘI THOẠI TỰ NHIÊN", 1)[1]
                self.assertNotIn("[hao_hung]", few_shot)
                self.assertNotIn("[quan_tam]", few_shot)
                self.assertNotIn("[to_mo]", few_shot)
                self.assertNotIn("mình", few_shot.lower())
                self.assertNotIn("bạn", few_shot.lower())
                self.assertIn(f"{expected_user} An", few_shot)
                self.assertIn(f"với {expected_bot} tiếp", few_shot)

                # _normalize_pronoun_drift không được phá ngược em/anh hay tớ/cậu về mình/bạn
                config.set_communication_settings(comm)
                sample_reply = f"Chào {expected_user} An, {expected_bot} sẵn sàng rồi nè!"
                self.assertEqual(
                    llm._normalize_pronoun_drift(sample_reply, "chào"),
                    sample_reply,
                )

    def test_proactive_dialogue_and_idle_pout_use_custom_comm_settings(self) -> None:
        comm = config.CommunicationSettings.from_dict(
            {"char_name": "Mimi", "user_name": "An", "preset": "polite_male"}
        )
        config.set_communication_settings(comm)

        # 1. Prompt gọi LLM proactive
        proactive_sys = dialogue.build_proactive_system(comm)
        self.assertIn("Bạn là Mimi", proactive_sys)
        self.assertIn('xưng "em", gọi người dùng là "anh"', proactive_sys)
        self.assertIn("anh An", proactive_sys)

        # 2. Câu chủ động mẫu từ ProactiveEngine
        eng = proactive.ProactiveEngine(persist=False)
        line = eng.pick_line(proactive.ProactiveState.CURIOUS)
        self.assertIsNotNone(line)
        self.assertNotIn("Berry", line.reply)

        # 3. Luồng IdlePoutController (gọi 2 nhịp -> ẩn -> trách móc)
        ctrl = proactive.IdlePoutController(
            proactive.IdlePoutSettings(
                enabled=True, nudge_1_sec=20.0, nudge_2_sec=40.0, hide_sec=60.0
            ),
            rng=random.Random(5),
        )
        _, n1 = ctrl.evaluate(20.0)
        _, n2 = ctrl.evaluate(40.0)
        _, h = ctrl.evaluate(60.0)
        ctrl.mark_hidden()
        scold = ctrl.wake(source="tray")
        for item in (n1, n2, h, scold):
            self.assertIsNotNone(item)
            self.assertNotIn("Berry", item.reply)
            self.assertNotIn("mình", item.reply.lower())
            self.assertNotIn("bạn", item.reply.lower())

    def test_persist_to_temp_config_and_settings_dialog_ui(self) -> None:
        _ensure_qapp()
        with tempfile.TemporaryDirectory(prefix="berry_comm_cfg_") as td:
            cfg_path = Path(td) / "face_config.json"
            dlg = SettingsDialog({}, initial_tab=3)
            try:
                self.assertEqual(dlg._tabs.currentIndex(), 3)
                dlg._comm_char_name.setText("Mimi")
                dlg._comm_user_name.setText("An")
                idx = dlg._comm_preset.findData("polite_male")
                self.assertGreaterEqual(idx, 0)
                dlg._comm_preset.setCurrentIndex(idx)
                self.assertEqual(dlg._comm_bot_pronoun.text(), "em")
                self.assertEqual(dlg._comm_user_pronoun.text(), "anh")
                self.assertIn("Mimi", dlg._comm_preview.text())
                self.assertIn("anh An", dlg._comm_preview.text())

                # Sửa tay đại từ -> tự chuyển preset về custom
                dlg._comm_bot_pronoun.setText("nhóc")
                dlg._on_comm_pronoun_edited()
                self.assertEqual(dlg._comm_preset.currentData(), "custom")

                # Khôi phục mặc định
                dlg._reset_communication_defaults()
                self.assertEqual(dlg._comm_char_name.text(), "Berry")
                self.assertEqual(dlg._comm_preset.currentData(), "friendly")

                # Đặt lại Mimi / An / em - anh và lưu ra file tạm
                dlg._comm_char_name.setText("Mimi")
                dlg._comm_user_name.setText("An")
                dlg._comm_preset.setCurrentIndex(idx)
                vals = dlg.values()
                self.assertFalse(vals["reset_chat_after_save"])
                save_json(cfg_path, vals)
            finally:
                dlg.close()

            reloaded = load_json(cfg_path, {})
            comm_loaded = config.CommunicationSettings.from_dict(reloaded)
            self.assertEqual(comm_loaded.char_name, "Mimi")
            self.assertEqual(comm_loaded.user_name, "An")
            self.assertEqual(comm_loaded.bot_pronoun, "em")
            self.assertEqual(comm_loaded.user_pronoun, "anh")
            self.assertEqual(comm_loaded.preset, "polite_male")


if __name__ == "__main__":
    unittest.main()
