#!/usr/bin/env python3
"""Test chống rò rỉ nhãn cảm xúc nội bộ ra UI, TTS, lịch sử và context.

Chạy:
    python -m unittest tests.test_emotion_labels -v
"""

import json
import os
import sys
import tempfile
import unicodedata
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from core import config, llm
from core.llm import (
    build_messages,
    choose_emotion,
    normalize_emotion_label,
    parse_response,
    strip_emotion_labels,
)


class TestParseResponse(unittest.TestCase):
    """Bảng kiểm thử bắt buộc + các biến thể nhãn thực tế."""

    REQUIRED = [
        ("[vui] Xin chào!", "vui", "Xin chào!"),
        ("[buồn] Hôm nay mình hơi mệt.", "buon", "Hôm nay mình hơi mệt."),
        ("[muôn_thuong] Mình nhớ bạn.", "quan_tam", "Mình nhớ bạn."),
        ("[Muốn tâm] Hôm nay thật đẹp.", "binh_thuong", "Hôm nay thật đẹp."),
        (
            "Xin chào bạn, hôm nay vui quá!",
            "binh_thuong",
            "Xin chào bạn, hôm nay vui quá!",
        ),
        (
            "Mình muốn tâm sự với bạn.",
            "binh_thuong",
            "Mình muốn tâm sự với bạn.",
        ),
        ("Nội dung không có nhãn.", "binh_thuong", "Nội dung không có nhãn."),
    ]

    def test_required_table(self):
        for raw, expected_emotion, expected_text in self.REQUIRED:
            with self.subTest(raw=raw):
                emotion, text = parse_response(raw)
                self.assertEqual(emotion, expected_emotion)
                self.assertEqual(text, expected_text)

    def test_case_insensitive(self):
        for raw in ("[VUI] Tuyệt!", "[Vui] Tuyệt!", "[  vUi  ] Tuyệt!"):
            with self.subTest(raw=raw):
                self.assertEqual(parse_response(raw), ("vui", "Tuyệt!"))

    def test_diacritic_variants(self):
        cases = [
            ("[bình_thường] Ổn.", "binh_thuong"),
            ("[buồn] Mình tiếc quá.", "buon"),
            ("[ngạc_nhiên] Thật sao?", "ngac_nhien"),
            ("[lo_lắng] Bạn cẩn thận nhé.", "lo_lang"),
            ("[đang_nghĩ] Để mình xem.", "dang_nghi"),
            ("[buồn_ngủ] Khuya rồi.", "buon_ngu"),
            ("[quan_tâm] Bạn nghỉ ngơi nhé.", "quan_tam"),
            ("[tinh_nghịch] Haha, lừa được bạn rồi!", "tinh_nghich"),
            ("[quan tâm] Bạn nghỉ ngơi nhé.", "quan_tam"),
        ]
        for raw, expected_emotion in cases:
            with self.subTest(raw=raw):
                emotion, text = parse_response(raw)
                self.assertEqual(emotion, expected_emotion)
                self.assertNotIn("[", text)

    def test_legacy_labels_still_recognized(self):
        cases = [
            ("[đồng_cảm] Mình hiểu mà.", "dong_cam"),
            ("[nhắc_nhở] Nhớ uống nước nhé.", "nhac_nho"),
            ("[tò_mò] Sao lại thế?", "to_mo"),
            ("[ngại_ngùng] Hì hì.", "ngai_ngung"),
        ]
        for raw, expected_emotion in cases:
            with self.subTest(raw=raw):
                self.assertEqual(parse_response(raw)[0], expected_emotion)

    def test_nfd_input(self):
        raw = unicodedata.normalize("NFD", "[buồn] Hôm nay mình hơi mệt.")
        self.assertEqual(
            parse_response(raw), ("buon", "Hôm nay mình hơi mệt.")
        )
        raw = unicodedata.normalize("NFD", "[Muốn tâm] Hôm nay thật đẹp.")
        self.assertEqual(
            parse_response(raw), ("binh_thuong", "Hôm nay thật đẹp.")
        )

    def test_invalid_labels_are_stripped(self):
        cases = [
            ("[xyz_la] Nội dung bình thường.", "Nội dung bình thường."),
            ("[Muốn ăn] Mình hơi đói.", "Mình hơi đói."),
            ("[Muộn] Thôi muộn rồi.", "Thôi muộn rồi."),
            ("[không rõ!] Nội dung.", "Nội dung."),
        ]
        for raw, expected_text in cases:
            with self.subTest(raw=raw):
                emotion, text = parse_response(raw)
                self.assertEqual(emotion, "binh_thuong")
                self.assertEqual(text, expected_text)

    def test_multiple_labels(self):
        cases = [
            ("[vui][buon] Chào bạn", "vui", "Chào bạn"),
            ("[vui] Chào [buon] bạn!", "vui", "Chào bạn!"),
            ("[buon]\n[vui] Chào bạn.", "buon", "Chào bạn."),
            ("Chào bạn [vui] nhé", "vui", "Chào bạn nhé"),
        ]
        for raw, expected_emotion, expected_text in cases:
            with self.subTest(raw=raw):
                self.assertEqual(
                    parse_response(raw), (expected_emotion, expected_text)
                )

    def test_punctuation_and_newlines_preserved(self):
        raw = "[vui]\nChào bạn!\nHôm nay vui quá."
        self.assertEqual(
            parse_response(raw), ("vui", "Chào bạn!\nHôm nay vui quá.")
        )

    def test_label_separator_is_removed(self):
        for raw in ("[vui]: Chào bạn!", "[vui] - Chào bạn!", "[vui], Chào bạn!"):
            with self.subTest(raw=raw):
                self.assertEqual(parse_response(raw), ("vui", "Chào bạn!"))

    def test_normal_vietnamese_is_not_deleted(self):
        cases = [
            "Xin chào bạn, hôm nay vui quá!",
            "Mình muốn tâm sự với bạn.",
            "Mình thích [ảnh] này.",
            "Ghi chú [quan trọng] cho ngày mai.",
            "Mình cảm thấy buồn ngủ quá.",
        ]
        for raw in cases:
            with self.subTest(raw=raw):
                self.assertEqual(parse_response(raw)[1], raw)
        self.assertEqual(
            parse_response("[vui] Hôm nay vui quá!")[1], "Hôm nay vui quá!"
        )

    def test_normalize_emotion_label(self):
        self.assertEqual(normalize_emotion_label("  Bình Thường "), "binh_thuong")
        self.assertEqual(normalize_emotion_label("Muôn_Thương"), "muon_thuong")
        self.assertEqual(normalize_emotion_label("ĐANG NGHĨ"), "dang_nghi")
        self.assertEqual(normalize_emotion_label("quan tam"), "quan_tam")

    def test_strip_emotion_labels_helper(self):
        self.assertEqual(
            strip_emotion_labels("[vui] Chào bạn!"), "Chào bạn!"
        )
        self.assertEqual(strip_emotion_labels("Chào bạn!"), "Chào bạn!")
        self.assertEqual(strip_emotion_labels(""), "")

    def test_leaked_vietnamese_label_headers_stripped(self):
        cases = [
            (
                "🎉 Nhãn cảm xúc: Mừng rỡ khi bạn quay lại! Bé chào Berry nhé! Hihi!",
                "vui_mung",
                "Chào bạn nhé! Hihi!",
            ),
            (
                "MỘT nhãn cảm xúc: Mừng rỡ khi bạn quay lại! Ơ, bạn quay lại rồi à!",
                "vui_mung",
                "Ơ, bạn quay lại rồi à!",
            ),
            (
                "Nhãn cảm xúc: [to_mo] Thật à? Rồi chuyện đó diễn ra thế nào?",
                "to_mo",
                "Thật à? Rồi chuyện đó diễn ra thế nào?",
            ),
        ]
        for raw, expected_emo, expected_text in cases:
            with self.subTest(raw=raw):
                emo, text = parse_response(raw)
                self.assertEqual(emo, expected_emo)
                self.assertEqual(text, expected_text)

    def test_json_envelope_and_malformed_json_fallback(self):
        valid_json = '{"reply": "Ơ, bạn quay lại rồi à! Hôm nay thế nào?", "emotion": "happy", "action": "wave", "intensity": 0.7}'
        self.assertEqual(
            parse_response(valid_json),
            ("vui", "Ơ, bạn quay lại rồi à! Hôm nay thế nào?"),
        )
        fenced = '```json\n{"reply": "Thật à?", "emotion": "curious"}\n```'
        self.assertEqual(parse_response(fenced), ("to_mo", "Thật à?"))
        malformed = '{"reply": "Chỗ này có vẻ đang gặp vấn đề.", "emotion": "thinking"'
        self.assertEqual(
            parse_response(malformed),
            ("dang_nghi", "Chỗ này có vẻ đang gặp vấn đề."),
        )
        nested = '{"reply": "[vui] Chào bạn!", "emotion": "happy"}'
        self.assertEqual(parse_response(nested), ("vui", "Chào bạn!"))

    def test_stage_directions_stripped_but_normal_parens_kept(self):
        self.assertEqual(
            parse_response("Chào bạn! (Thỉnh thoảng cũng làm nũng một chút)")[1],
            "Chào bạn!",
        )
        self.assertEqual(
            parse_response("(nghiêng đầu) Thật à?")[1],
            "Thật à?",
        )
        normal = "Ở áp suất tiêu chuẩn (1 atm), nước sôi ở 100°C."
        self.assertEqual(parse_response(normal)[1], normal)

    def test_role_confusion_greeting_fixed_without_hurting_intro(self):
        self.assertEqual(parse_response("Bé chào Berry nhé!")[1], "Chào bạn nhé!")
        self.assertEqual(parse_response("Mình là Berry.")[1], "Mình là Berry.")


class TestEmotionStatePreserved(unittest.TestCase):
    """Nhãn hợp lệ vẫn đi tới choose_emotion/EmotionState như trước."""

    def test_parse_keeps_emotion_for_each_valid_label(self):
        for label in sorted(llm.VALID_EMOTIONS):
            with self.subTest(label=label):
                self.assertEqual(parse_response(f"[{label}] Nội dung.")[0], label)

    def test_task_example_label_is_recognized(self):
        emotion, text = parse_response("[vui] Chào bạn! Hôm nay bạn thế nào?")
        self.assertEqual(emotion, "vui")
        self.assertEqual(text, "Chào bạn! Hôm nay bạn thế nào?")

    def test_choose_emotion_still_works(self):
        cases = [
            ("Hôm nay thế nào?", "vui", "Chúc mừng bạn nhé!", "vui"),
            ("Hôm nay thế nào?", "buon", "Mình rất tiếc vì chuyện đó.", "buon"),
            ("Hôm nay thế nào?", "quan_tam", "Bạn nghỉ ngơi nhé.", "quan_tam"),
            ("Hôm nay thế nào?", "binh_thuong", "Mình chưa có thông tin đó.", "binh_thuong"),
        ]
        for user_text, label, reply, expected in cases:
            with self.subTest(label=label):
                clean_emotion, clean = parse_response(f"[{label}] {reply}")
                self.assertEqual(clean, reply)
                self.assertEqual(
                    choose_emotion(user_text, clean_emotion, clean), expected
                )


class TestAskModelPipeline(unittest.TestCase):
    """Kiểm tra đầu ra cuối cùng của ask_model (đường LLM -> UI/TTS)."""

    def _ask(self, raw_response, user_text="Hôm nay thế nào?", history=None):
        with patch.object(llm, "OLLAMA_OK", True), patch.object(
            llm, "_call_ollama", return_value=raw_response
        ):
            return llm.ask_model(user_text, history or [])

    def test_ask_model_strips_diacritic_label(self):
        emotion, reply = self._ask("[muôn_thuong] Mình nhớ bạn nhiều.")
        self.assertEqual(reply, "Mình nhớ bạn nhiều.")
        self.assertNotIn("[", reply)

    def test_ask_model_strips_garbage_label(self):
        _, reply = self._ask("[Muốn tâm] Hôm nay thật đẹp.")
        self.assertEqual(reply, "Hôm nay thật đẹp.")

    def test_ask_model_keeps_emotion(self):
        emotion, reply = self._ask("[vui] Chúc mừng bạn nhé!")
        self.assertEqual(reply, "Chúc mừng bạn nhé!")
        self.assertEqual(emotion, "vui")

    def test_ask_model_cjk_guard_still_works(self):
        emotion, reply = self._ask("[vui] Hello 世界")
        self.assertEqual(emotion, "lo_lang")


class TestContextAndHistory(unittest.TestCase):
    """Lịch sử cũ bị nhiễm nhãn không được quay lại prompt."""

    def test_build_messages_cleans_history(self):
        history = [
            {"role": "user", "content": "Chào Berry"},
            {"role": "assistant", "content": "[muôn_thuong] Mình chào bạn!"},
            {"role": "user", "content": "Hôm nay thế nào?"},
            {"role": "assistant", "content": "[vui] Mình ổn, cảm ơn bạn!"},
        ]
        messages = build_messages(history, "Kể mình nghe đi")
        non_system = [m for m in messages if m["role"] != "system"]
        self.assertEqual(len(non_system), 5)
        for message in non_system:
            self.assertNotIn("muôn_thuong", message["content"])
            self.assertNotIn("[vui]", message["content"])
            self.assertNotIn("[buon]", message["content"])

    def test_build_messages_cleans_recalled_memory(self):
        history = [
            {"role": "assistant", "content": "[muôn_thuong] Mình nhớ bạn rất nhiều"},
            {"role": "user", "content": "Chuyện cũ"},
        ]
        for _ in range(20):
            history.append({"role": "user", "content": "Chuyện thường ngày"})
            history.append({"role": "assistant", "content": "Mình nghe đây."})
        messages = build_messages(history, "Mình nhớ bạn")
        system = messages[0]["content"]
        self.assertIn("[KÝ ỨC LIÊN QUAN]", system)
        self.assertNotIn("muôn_thuong", system)
        self.assertNotIn("[muôn_thuong]", system)


class TestUiAndTtsPath(unittest.TestCase):
    """Kiểm tra nội dung thực tế tới UI (ChatWindow), TTS và file lịch sử."""

    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([sys.argv[0]])

    def setUp(self):
        from berry_app import BerryWindow

        self._tmpdir = Path(tempfile.mkdtemp(prefix="berry_emotion_test_"))
        self._old_history_path = config.HISTORY_PATH
        config.HISTORY_PATH = self._tmpdir / "chat_history.json"
        self.win = BerryWindow(
            {"voice_enabled": False, "idle_actions": False, "auto_listen": False},
            [],
        )
        self.win._voice_enabled = True
        self.win._auto_listen = False
        self.win._idle_enabled = False
        self.win._no_persist = True
        self.spoken = []
        self.win._voice_engine.speak = (
            lambda text, emotion=None, generation=None: self.spoken.append(text)
        )

    def tearDown(self):
        try:
            self.win._scheduler.stop()
        except Exception:
            pass
        try:
            self.win.close()
        except Exception:
            pass
        config.HISTORY_PATH = self._old_history_path
        for path in self._tmpdir.glob("*"):
            try:
                path.unlink()
            except Exception:
                pass
        try:
            self._tmpdir.rmdir()
        except Exception:
            pass

    def test_on_reply_cleans_ui_tts_and_history(self):
        self.win._last_user_text = "Xin chào"
        self.win._on_reply("vui", "[vui] Chào bạn! Hôm nay bạn thế nào?")

        expected = "Chào bạn! Hôm nay bạn thế nào?"
        self.assertEqual(self.win._history[-1]["content"], expected)
        self.assertEqual(self.spoken[-1], expected)
        self.assertEqual(self.win._current_emotion, "vui")
        self.assertEqual(self.win._history[-1]["content"], expected)
        saved = json.loads(config.HISTORY_PATH.read_text(encoding="utf-8"))
        self.assertEqual(saved[-1]["content"], expected)
        self.assertNotIn("vui]", json.dumps(saved, ensure_ascii=False))

    def test_speak_sanitizes_independently(self):
        self.win._speak("[Muốn tâm] Hôm nay thật đẹp.", "vui")
        self.assertEqual(self.spoken[-1], "Hôm nay thật đẹp.")

    def test_clean_reply_is_unchanged(self):
        self.win._last_user_text = "Xin chào"
        reply = "Mình thích [ảnh] này, bạn xem nhé."
        self.win._on_reply("vui", reply)
        self.assertEqual(self.win._history[-1]["content"], reply)
        self.assertEqual(self.spoken[-1], reply)
        self.assertEqual(self.win._history[-1]["content"], reply)


if __name__ == "__main__":
    unittest.main(verbosity=2)
