#!/usr/bin/env python3
"""Test cho nâng cấp hội thoại, token budget, memory dài hạn và tính cách.

Chạy:
    python -m unittest tests.test_conversation_intelligence -v
"""

import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from core import config, llm, memory


class TempDbTestCase(unittest.TestCase):
    """Mỗi test dùng một berry.db tạm, không đụng dữ liệu thật."""

    def setUp(self):
        self._tmpdir = Path(tempfile.mkdtemp(prefix="berry_ci_test_"))
        self._old_db = config.DB_PATH
        self._old_memory_enabled = config.MEMORY_DB_ENABLED
        config.DB_PATH = self._tmpdir / "berry.db"
        config.MEMORY_DB_ENABLED = True
        from core import scheduler

        scheduler.init_db()

    def tearDown(self):
        config.DB_PATH = self._old_db
        config.MEMORY_DB_ENABLED = self._old_memory_enabled
        for path in self._tmpdir.glob("*"):
            try:
                path.unlink()
            except Exception:
                pass
        try:
            self._tmpdir.rmdir()
        except Exception:
            pass


class TestTokenBudget(TempDbTestCase):
    def test_estimate_tokens_is_conservative(self):
        text = "Đây là một câu tiếng Việt có dấu để kiểm tra ước lượng token. " * 4
        self.assertGreaterEqual(llm.estimate_tokens(text), 80)

    def test_system_and_current_user_always_kept(self):
        history = []
        for i in range(30):
            history.append({"role": "user", "content": f"Câu hỏi cũ {i} " + "x" * 400})
            history.append({"role": "assistant", "content": f"Trả lời cũ {i} " + "y" * 400})
        user_text = "Câu hỏi hiện tại cần được giữ nguyên."
        messages = llm.build_messages(history, user_text)
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("Berry", messages[0]["content"])
        self.assertEqual(messages[-1], {"role": "user", "content": user_text})
        self.assertLess(len(messages), len(history) + 2)

    def test_history_starts_with_user(self):
        history = [
            {"role": "assistant", "content": "Mồ côi"},
            {"role": "user", "content": "Hỏi"},
            {"role": "assistant", "content": "Đáp"},
        ]
        messages = llm.build_messages(history, "Tiếp")
        non_system = [m for m in messages if m["role"] != "system"]
        self.assertEqual(non_system[0]["role"], "user")

    def test_trim_history_does_not_split_pair(self):
        history = [
            {"role": "user", "content": "u0"},
            {"role": "assistant", "content": "a0"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
        ]
        trimmed = llm.trim_history(history, 3)
        self.assertEqual(trimmed[0]["role"], "user")
        self.assertLessEqual(len(trimmed), 3)
        for index, turn in enumerate(trimmed):
            if turn["role"] == "assistant":
                self.assertGreater(index, 0)
                self.assertEqual(trimmed[index - 1]["role"], "user")

    def test_sec01_system_prompt_never_truncated_under_extreme_overflow(self):
        memory.remember("Tên mình là Minh, thích lập trình Python", kind="identity_name")
        history = []
        for i in range(40):
            history.append({"role": "user", "content": f"Tin cũ {i} " + "a" * 1500})
            history.append({"role": "assistant", "content": f"Đáp cũ {i} " + "b" * 1500})
        original_snapshot = [dict(h) for h in history]
        huge_doc = "[NGUỒN TÀI LIỆU]\n" + ("Nội dung tài liệu rất dài. " * 1000)
        huge_user = "Mình tên gì và hỏi thêm: " + ("câu hỏi dài " * 2000)

        messages = llm.build_messages(history, huge_user, extra_system=huge_doc)
        _, num_predict = llm.classify_intent(llm._sanitize_user_text(huge_user))
        budget = max(
            512,
            config.LLM_NUM_CTX - int(num_predict) - config.LLM_TOKEN_SAFETY_MARGIN,
        )

        self.assertEqual(messages[0]["role"], "system")
        self.assertTrue(messages[0]["content"].startswith(llm.SYSTEM_PROMPT))
        self.assertLessEqual(llm.total_message_tokens(messages), budget)
        self.assertLess(llm.total_message_tokens(messages), config.LLM_NUM_CTX)
        self.assertEqual(history, original_snapshot)

    def test_sec01_history_message_count_capped(self):
        history = []
        for i in range(30):
            history.append({"role": "user", "content": f"u{i}"})
            history.append({"role": "assistant", "content": f"a{i}"})
        messages = llm.build_messages(history, "Tin hiện tại")
        history_msgs = messages[1:-1]
        self.assertLessEqual(len(history_msgs), config.LLM_MAX_HISTORY_MESSAGES)
        self.assertEqual(history_msgs[-1]["content"], "a29")

    def test_sec01_priority_preserves_system_recent_and_memory_over_doc(self):
        memory.remember("Tên mình là Minh", kind="identity_name")
        history = []
        for i in range(10):
            history.append({"role": "user", "content": f"Lượt {i}: nội dung " + "x" * 200})
            history.append({"role": "assistant", "content": f"Trả lời {i}: " + "y" * 200})
        huge_doc = "[NGUỒN TÀI LIỆU]\n" + ("Đoạn văn tài liệu dài. " * 600)
        messages = llm.build_messages(
            history, "Tên mình là gì nhỉ?", extra_system=huge_doc
        )
        _, num_predict = llm.classify_intent("Tên mình là gì nhỉ?")
        budget = max(
            512,
            config.LLM_NUM_CTX - int(num_predict) - config.LLM_TOKEN_SAFETY_MARGIN,
        )
        self.assertTrue(messages[0]["content"].startswith(llm.SYSTEM_PROMPT))
        self.assertIn("[KÝ ỨC ĐÃ NHỚ]", messages[0]["content"])
        self.assertIn("Minh", messages[0]["content"])
        history_joined = "\n".join(m["content"] for m in messages[1:-1])
        self.assertIn("Lượt 9", history_joined)
        self.assertLessEqual(llm.total_message_tokens(messages), budget)

    def test_sec01_document_cannot_monopolize_context(self):
        huge_doc = "[NGUỒN TÀI LIỆU]\n" + ("Thông tin báo cáo chi tiết. " * 800)
        messages = llm.build_messages([], "Tóm tắt tài liệu", extra_system=huge_doc)
        _, num_predict = llm.classify_intent("Tóm tắt tài liệu")
        budget = max(
            512,
            config.LLM_NUM_CTX - int(num_predict) - config.LLM_TOKEN_SAFETY_MARGIN,
        )
        self.assertTrue(messages[0]["content"].startswith(llm.SYSTEM_PROMPT))
        self.assertLessEqual(llm.total_message_tokens(messages), budget)
        self.assertLess(len(messages[0]["content"]), len(llm.SYSTEM_PROMPT) + len(huge_doc))

    def test_sec01_memory_storage_and_format_bounded(self):
        huge_fact = "Mình thích " + ("cà phê sữa đá " * 400)
        mem_id = memory.remember(huge_fact, kind="preference")
        self.assertGreater(mem_id, 0)
        stored = memory.list_memories(active_only=True)
        self.assertEqual(len(stored), 1)
        self.assertLessEqual(len(stored[0]["content"]), memory.MAX_MEMORY_ITEM_CHARS)
        formatted = memory.format_memories(stored, max_chars=120)
        self.assertLessEqual(len(formatted), 120)
        self.assertTrue(formatted)

    def test_sec01_invalid_and_empty_inputs_handled_safely(self):
        for bad_hist, bad_user in (
            (None, None),
            ("not-a-list", "   "),
            ([None, 123, {"role": "user", "content": None}], ""),
        ):
            msgs = llm.build_messages(bad_hist, bad_user)
            self.assertEqual(msgs[0]["role"], "system")
            self.assertTrue(msgs[0]["content"].startswith(llm.SYSTEM_PROMPT))
            self.assertEqual(msgs[-1]["role"], "user")
        with patch.object(llm, "OLLAMA_OK", True), patch.object(
            llm, "_call_ollama"
        ) as fake:
            emo, reply = llm.ask_model("   ", [])
        fake.assert_not_called()
        self.assertEqual(emo, "binh_thuong")
        self.assertTrue(reply)

    def test_sec01_proactive_dialogue_protects_system_prompt(self):
        from core import dialogue

        snap = dialogue.ContextSnapshot(
            state="CURIOUS",
            idle_seconds=90.0,
            style_hint="s" * 2000,
            last_user_text="u" * 20000,
            memory_facts=("m" * 5000, "n" * 5000),
        )
        msgs = dialogue.build_messages(snap)
        self.assertEqual(msgs[0]["content"], dialogue._PROACTIVE_SYSTEM)
        self.assertLess(llm.total_message_tokens(msgs), config.LLM_NUM_CTX)


class TestCleanHistory(TempDbTestCase):
    def test_error_reply_detected(self):
        self.assertTrue(llm.is_error_reply("Mình chưa kết nối được Ollama."))
        self.assertTrue(llm.is_error_reply("Mình bị lẫn chữ, bạn nói lại giúp mình nhé."))
        self.assertFalse(llm.is_error_reply("Hôm nay trời đẹp quá."))

    def test_whole_reply_bracket_block_is_unwrapped(self):
        _, text = llm.parse_response(
            "[Muốn nói gì nữa thì cứ nhắn cho mình biết nhé!] 🌸"
        )
        self.assertEqual(text, "Muốn nói gì nữa thì cứ nhắn cho mình biết nhé! 🌸")

    def test_sentence_bracket_then_more_text_is_unwrapped(self):
        raw = (
            "[Muốn nói gì thì cứ nhắn cho mình nghe nhé!] "
            "Mình đang đọc một cuốn sách."
        )
        _, text = llm.parse_response(raw)
        self.assertTrue(text.startswith("Muốn nói gì thì cứ nhắn"))
        self.assertIn("Mình đang đọc một cuốn sách.", text)
        self.assertNotIn("[", text)

    def test_bracketed_word_mid_sentence_is_preserved(self):
        for raw in ("Mình thích [ảnh] này", "Ghi chú [quan trọng] cho ngày mai"):
            with self.subTest(raw=raw):
                self.assertEqual(llm.parse_response(raw)[1], raw)

    def test_error_turns_removed_from_context(self):
        history = [
            {"role": "user", "content": "Chào"},
            {"role": "assistant", "content": "Mình chưa kết nối được Ollama."},
            {"role": "user", "content": "Hôm nay thế nào?"},
            {"role": "assistant", "content": "[vui] Mình ổn!"},
        ]
        messages = llm.build_messages(history, "Kể mình nghe đi")
        joined = "\n".join(
            m["content"] for m in messages if m["role"] != "system"
        )
        self.assertNotIn("chưa kết nối được Ollama", joined)
        self.assertNotIn("[vui]", joined)


class TestContextualFollowup(TempDbTestCase):
    def test_pronoun_followup_gets_hint(self):
        history = [
            {"role": "user", "content": "Tôi có một chiếc laptop RTX 3050."},
            {"role": "assistant", "content": "Cấu hình tốt đó."},
        ]
        hint = llm.build_context_hints(history, "Nó có chạy model 7B được không?")
        self.assertIn("nối tiếp", hint)
        self.assertIn("laptop", hint)

    def test_topic_shift_gets_hint(self):
        history = [
            {"role": "user", "content": "Tôi đang học Python."},
            {"role": "assistant", "content": "Hay đó."},
        ]
        hint = llm.build_context_hints(history, "Giá vàng hôm nay bao nhiêu?")
        self.assertIn("đổi chủ đề", hint)

    def test_returning_to_old_topic_gets_hint(self):
        history = [
            {"role": "user", "content": "Mình đang học Python và numpy."},
            {"role": "assistant", "content": "Ừ."},
            {"role": "user", "content": "Nói về thời tiết đi."},
            {"role": "assistant", "content": "Hôm nay mát."},
        ]
        hint = llm.build_context_hints(history, "Python và numpy khác gì nhau?")
        self.assertIn("quay lại chủ đề", hint)


class TestAntiRepetition(TempDbTestCase):
    def test_exact_repetition_detected(self):
        history = [
            {"role": "assistant", "content": "[vui] Chào bạn! Hôm nay thế nào?"},
        ]
        self.assertTrue(
            llm.is_repetitive("Chào bạn! Hôm nay thế nào?", history)
        )

    def test_new_content_not_flagged(self):
        history = [
            {"role": "assistant", "content": "Chào bạn! Hôm nay thế nào?"},
        ]
        self.assertFalse(
            llm.is_repetitive(
                "Python là ngôn ngữ lập trình phổ biến và dễ học.", history
            )
        )

    def test_hint_lists_recent_openings(self):
        history = [
            {"role": "assistant", "content": "Chào bạn nhé"},
            {"role": "assistant", "content": "Mình nghe đây"},
        ]
        hint = llm.anti_repetition_hint(history)
        self.assertIn("TRÁNH LẶP", hint)
        self.assertIn("chao ban nhe", hint)


class TestIntentAndOutputLength(TempDbTestCase):
    def test_chat_intent(self):
        intent, limit = llm.classify_intent("Chào bạn")
        self.assertEqual(intent, "chat")
        self.assertEqual(limit, config.LLM_OUTPUT_CHAT)

    def test_creative_intent(self):
        intent, limit = llm.classify_intent("Kể cho mình một câu chuyện cười")
        self.assertEqual(intent, "creative")
        self.assertEqual(limit, config.LLM_OUTPUT_CREATIVE)

    def test_technical_intent(self):
        intent, limit = llm.classify_intent("Giải thích thuật toán đệ quy")
        self.assertEqual(intent, "technical")
        self.assertEqual(limit, config.LLM_OUTPUT_TECHNICAL)

    def test_num_predict_is_not_hardcoded_150(self):
        self.assertNotEqual(config.LLM_OUTPUT_CREATIVE, 150)
        self.assertGreater(config.LLM_OUTPUT_CREATIVE, 150)


class TestMemoryStore(TempDbTestCase):
    def test_migration_creates_table_and_version(self):
        memory.init_memory_db()
        conn = sqlite3.connect(str(config.DB_PATH))
        try:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            version = conn.execute("PRAGMA user_version").fetchone()[0]
        finally:
            conn.close()
        self.assertIn("memories", tables)
        self.assertGreaterEqual(version, 1)

    def test_remember_and_recall(self):
        memory.remember("Tên mình là Nam", kind="identity_name")
        results = memory.recall_memories("Tên mình là gì?", limit=3)
        self.assertTrue(any("Nam" in item["content"] for item in results))

    def test_preference_kind_recall_handles_synonyms(self):
        memory.remember("Mình ghét cà phê", kind="preference")
        results = memory.recall_memories("Mình thích gì nhỉ?", limit=3)
        self.assertTrue(any("cà phê" in item["content"] for item in results))

    def test_identity_kind_recall_for_remember_question(self):
        memory.remember("Tên mình là Nam", kind="identity_name")
        results = memory.recall_memories("Bạn còn nhớ tên mình không?", limit=3)
        self.assertTrue(any("Nam" in item["content"] for item in results))

    def test_kind_hint_does_not_overmatch_ai(self):
        memory.remember("Tên mình là Nam", kind="identity_name")
        results = memory.recall_memories("Mai mình đi đâu nhỉ?", limit=3)
        self.assertFalse(any("Nam" in item["content"] for item in results))

    def test_contradiction_supersedes_without_deleting(self):
        memory.remember("Mình đang học C++", kind="study")
        memory.remember("Mình đang học Python", kind="study")
        active = memory.list_memories(active_only=True)
        self.assertEqual(len(active), 1)
        self.assertIn("Python", active[0]["content"])
        all_rows = memory.list_memories(active_only=False)
        self.assertEqual(len(all_rows), 2)

    def test_forget_by_target(self):
        memory.remember("Sinh nhật mình là 12/3", kind="birthday")
        removed = memory.forget("sinh nhật")
        self.assertEqual(removed, 1)
        self.assertEqual(memory.recall_memories("sinh nhật", limit=3), [])

    def test_forget_unclear_does_not_delete(self):
        memory.remember("Tên mình là Nam", kind="identity_name")
        removed = memory.forget("một chuyện không tồn tại")
        self.assertEqual(removed, 0)
        self.assertEqual(len(memory.list_memories(active_only=True)), 1)

    def test_forget_without_target_is_noop(self):
        memory.remember("Tên mình là Nam", kind="identity_name")
        self.assertEqual(memory.forget(None), 0)
        self.assertEqual(len(memory.list_memories(active_only=True)), 1)

    def test_forget_short_preference_matches(self):
        memory.remember("Mình thích cà phê sữa", kind="preference")
        self.assertEqual(memory.forget("cà phê"), 1)
        self.assertEqual(memory.list_memories(active_only=True), [])

    def test_forget_partial_tokens_does_not_delete(self):
        memory.remember("Mình thích cà phê sữa", kind="preference")
        self.assertEqual(memory.forget("sữa chua"), 0)
        self.assertEqual(len(memory.list_memories(active_only=True)), 1)

    def test_forget_with_thong_tin_phrase(self):
        command = memory.detect_memory_command(
            "Quên thông tin về sinh nhật của mình đi"
        )
        self.assertIsNotNone(command)
        self.assertEqual(command["action"], "forget")


class TestMemoryIntent(TempDbTestCase):
    def test_detect_remember_with_diacritics(self):
        command = memory.detect_memory_command(
            "Nhớ giúp mình: sinh nhật mình 12/3"
        )
        self.assertIsNotNone(command)
        self.assertEqual(command["action"], "remember")
        self.assertTrue(command["explicit"])
        self.assertEqual(command["kind"], "birthday")
        self.assertIn("12/3", command["content"])

    def test_detect_remember_without_diacritics(self):
        command = memory.detect_memory_command(
            "Nho giup minh: sinh nhat minh 12/3"
        )
        self.assertIsNotNone(command)
        self.assertEqual(command["action"], "remember")
        self.assertEqual(command["kind"], "birthday")

    def test_detect_forget(self):
        command = memory.detect_memory_command("Hãy quên sinh nhật của mình đi")
        self.assertIsNotNone(command)
        self.assertEqual(command["action"], "forget")
        self.assertIn("sinh nhật", command["target"])

    def test_emotional_nho_is_not_a_command(self):
        self.assertIsNone(memory.detect_memory_command("Nhớ bạn quá"))

    def test_auto_preference_is_stored(self):
        command = memory.maybe_remember("Mình thích cà phê sữa")
        self.assertIsNotNone(command)
        self.assertEqual(command["kind"], "preference")
        self.assertTrue(memory.recall_memories("cà phê", limit=3))

    def test_temporary_emotion_not_auto_stored(self):
        self.assertIsNone(memory.maybe_remember("Hôm nay mình buồn quá"))
        self.assertEqual(memory.list_memories(active_only=True), [])

    def test_ask_model_remember_command_skips_llm(self):
        with patch.object(llm, "OLLAMA_OK", True), patch.object(
            llm, "_call_ollama"
        ) as fake:
            emotion, reply = llm.ask_model(
                "Nhớ giúp mình: sinh nhật mình 12/3", []
            )
        fake.assert_not_called()
        self.assertIn("12/3", reply)
        self.assertEqual(emotion, "vui")
        self.assertTrue(memory.recall_memories("sinh nhật", limit=3))

    def test_explicit_remember_stores_even_without_auto_pattern(self):
        with patch.object(llm, "OLLAMA_OK", True), patch.object(
            llm, "_call_ollama"
        ) as fake:
            _, reply = llm.ask_model("Nhớ giúp mình: thích cà phê", [])
        fake.assert_not_called()
        self.assertIn("đã nhớ", reply)
        self.assertTrue(memory.recall_memories("cà phê", limit=3))

    def test_remember_command_works_when_ollama_offline(self):
        with patch.object(llm, "OLLAMA_OK", False):
            _, reply = llm.ask_model(
                "Nhớ giúp mình: sinh nhật mình 12/3", []
            )
        self.assertIn("12/3", reply)
        self.assertTrue(memory.recall_memories("sinh nhật", limit=3))

    def test_ask_model_forget_command_skips_llm(self):
        memory.remember("Sinh nhật mình là 12/3", kind="birthday")
        with patch.object(llm, "OLLAMA_OK", True), patch.object(
            llm, "_call_ollama"
        ) as fake:
            _, reply = llm.ask_model("Quên sinh nhật của mình đi", [])
        fake.assert_not_called()
        self.assertIn("đã quên", reply)
        self.assertEqual(memory.recall_memories("sinh nhật", limit=3), [])

    def test_build_messages_includes_memory_block(self):
        memory.remember("Mình thích cà phê sữa", kind="preference")
        messages = llm.build_messages([], "Mình thích gì nhỉ?")
        system = messages[0]["content"]
        self.assertIn("[KÝ ỨC ĐÃ NHỚ]", system)
        self.assertIn("cà phê", system)


class TestHistoryPersistence(unittest.TestCase):
    """P0.2: câu lỗi không được ghi vào lịch sử; câu sạch được ghi."""

    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([sys.argv[0]])

    def setUp(self):
        from berry_app import BerryWindow

        self._tmpdir = Path(tempfile.mkdtemp(prefix="berry_ci_ui_"))
        self._old_history_path = config.HISTORY_PATH
        self._old_db = config.DB_PATH
        config.HISTORY_PATH = self._tmpdir / "chat_history.json"
        config.DB_PATH = self._tmpdir / "berry.db"
        self.win = BerryWindow(
            {"voice_enabled": False, "idle_actions": False, "auto_listen": False},
            [],
        )
        self.win._no_persist = True
        self.win._voice_engine.speak = lambda *args, **kwargs: None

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
        config.DB_PATH = self._old_db
        for path in self._tmpdir.glob("*"):
            try:
                path.unlink()
            except Exception:
                pass
        try:
            self._tmpdir.rmdir()
        except Exception:
            pass

    def test_error_reply_not_saved_to_history(self):
        self.win._last_user_text = "Chào Berry"
        self.win._on_reply("lo_lang", "Mình chưa kết nối được Ollama.")
        self.assertEqual(self.win._history, [])
        self.assertFalse(config.HISTORY_PATH.exists())

    def test_clean_reply_saved_cleaned(self):
        self.win._last_user_text = "Chào Berry"
        self.win._on_reply("vui", "[vui] Chào bạn!")
        self.assertEqual(self.win._history[-1]["content"], "Chào bạn!")
        self.assertTrue(self.win._flush_history_save(3000))
        saved = json.loads(config.HISTORY_PATH.read_text(encoding="utf-8"))
        self.assertEqual(saved[-1]["content"], "Chào bạn!")
        self.assertNotIn("[vui]", json.dumps(saved, ensure_ascii=False))


class TestPersonalitySystem(TempDbTestCase):
    """Section 18: tính cách năng động, tò mò, hào hứng và biết điều tiết."""

    def test_system_prompt_encodes_core_personality(self):
        prompt = llm.SYSTEM_PROMPT
        for trait in (
            "năng động",
            "hướng ngoại",
            "hoạt ngôn",
            "tò mò",
            "câu hỏi tiếp nối",
            "hào hứng",
            "không phải chatbot hỏi gì đáp nấy",
        ):
            with self.subTest(trait=trait):
                self.assertIn(trait, prompt)

    def test_system_prompt_has_behavior_limits(self):
        prompt = llm.SYSTEM_PROMPT.casefold()
        for limit in (
            "không hỏi liên tục",
            "không cố kéo dài",
            "không hỏi lại thông tin",
            "không ghen tuông",
            "gây áp lực",
            "không giả vờ biết",
            "không viết chỉ dẫn sân khấu",
            "không cần hỏi trong mọi câu trả lời",
        ):
            with self.subTest(limit=limit):
                self.assertIn(limit, prompt)

    def test_prompt_and_parser_support_excited_and_curious(self):
        self.assertIn("hao_hung", llm.VALID_EMOTIONS)
        self.assertIn("to_mo", llm.VALID_EMOTIONS)
        self.assertIn("[hao_hung]", llm.SYSTEM_PROMPT)
        self.assertIn("[to_mo]", llm.SYSTEM_PROMPT)
        emotion, text = llm.parse_response("[hao_hung] Tuyệt quá!")
        self.assertEqual(emotion, "hao_hung")
        self.assertEqual(text, "Tuyệt quá!")

    def test_achievement_triggers_excited(self):
        self.assertEqual(
            llm.detect_emotion_keywords("Mình vừa được điểm cao!"),
            "hao_hung",
        )
        self.assertEqual(
            llm.detect_emotion_keywords("Minh vua duoc diem cao!"),
            "hao_hung",
        )
        self.assertEqual(
            llm.choose_emotion(
                "Mình vừa được điểm cao!", "binh_thuong", "Chúc mừng bạn!"
            ),
            "hao_hung",
        )

    def test_curious_user_gets_curious_emotion(self):
        self.assertEqual(
            llm.detect_emotion_keywords("Mình tò mò quá"), "to_mo"
        )
        self.assertEqual(
            llm.choose_emotion(
                "Mình tò mò quá", "binh_thuong", "Để mình kể nhé."
            ),
            "to_mo",
        )

    def test_sadness_gets_gentle_personality_hint(self):
        hint = llm.build_personality_hint([], "Hôm nay mình buồn quá")
        self.assertIn("buồn", hint)
        self.assertIn("lắng nghe", hint)
        self.assertIn("dịu dàng", hint)

    def test_achievement_gets_excited_personality_hint(self):
        hint = llm.build_personality_hint([], "Mình vừa hoàn thành dự án!")
        self.assertIn("thành tựu", hint)
        self.assertIn("hào hứng", hint)
        self.assertIn("trải nghiệm", hint)

    def test_quiet_mode_hint_is_concise_and_not_pushy(self):
        hint = llm.build_personality_hint([], "Chào", quiet=True)
        self.assertIn("yên lặng", hint)
        self.assertIn("gọn", hint)
        self.assertIn("không đặt câu hỏi thêm", hint)

    def test_short_reply_gets_gentle_opening_hint(self):
        history = [
            {"role": "user", "content": "Mình đang học Python."},
            {"role": "assistant", "content": "Hay đó, bạn học phần nào?"},
        ]
        hint = llm.build_personality_hint(history, "ừ")
        self.assertIn("trả lời ngắn", hint)
        self.assertIn("gợi mở", hint)

    def test_neutral_long_question_gets_no_personality_noise(self):
        self.assertEqual(
            llm.build_personality_hint([], "Giá vàng hôm nay bao nhiêu?"),
            "",
        )

    def test_build_messages_includes_quiet_hint(self):
        messages = llm.build_messages([], "Chào", quiet=True)
        self.assertIn("yên lặng", messages[0]["content"])

    def test_ask_model_passes_quiet_to_prompt(self):
        with patch.object(llm, "OLLAMA_OK", True), patch.object(
            llm, "build_messages", wraps=llm.build_messages
        ) as build, patch.object(
            llm, "_call_ollama", return_value="[vui] Chào bạn!"
        ):
            llm.ask_model("Chào bạn", [], quiet=True)
        self.assertTrue(build.call_args.kwargs.get("quiet"))

    def test_emotion_state_map_matches_personality_spec(self):
        from berry_app import EMOTION_MAP, EMOTION_TO_STATE
        from core import state

        self.assertEqual(state.EmotionState.EXCITED.value, "EXCITED")
        self.assertEqual(state.EmotionState.THINKING.value, "THINKING")
        self.assertIn(EMOTION_MAP["hao_hung"], ("hao_hung", "sao"))
        self.assertEqual(EMOTION_TO_STATE["hao_hung"], "EXCITED")
        self.assertEqual(EMOTION_TO_STATE["to_mo"], "CURIOUS")
        self.assertEqual(EMOTION_TO_STATE["dang_nghi"], "THINKING")

    def test_t1_personality_hint_returns_intent_and_rebuttal_without_name_error(self):
        """Đợt T1: sửa lỗi NameError len_hint để intent_prompt_hint & rebuttal_prompt_hint hoạt động."""
        loss_hint = llm.build_personality_hint([], "Mình vừa mất chú chó nuôi 5 năm")
        self.assertIn("[Ý ĐỊNH]", loss_hint)
        self.assertIn("mất mát", loss_hint)

        debate_hint = llm.build_personality_hint([], "Mình muốn tranh luận với bạn về AI")
        self.assertIn("[Ý ĐỊNH]", debate_hint)
        self.assertIn("phản biện", debate_hint)

        reb_hint = llm.build_personality_hint([], "Python luôn nhanh hơn C++ đúng không?")
        self.assertIn("[PHẢN BIỆN", reb_hint)

        msgs = llm.build_messages([], "Python luôn nhanh hơn C++ đúng không?", include_schedule=False)
        sys_msg = msgs[0]["content"]
        self.assertIn("[PHẢN BIỆN", sys_msg)
        self.assertNotIn("[GIỌNG ĐIỆU]", sys_msg)

    def test_t1_first_stream_chunk_flushes_immediately_without_timer_delay(self):
        """Đợt T1: token sạch đầu tiên phải flush ngay lên UI không chờ timer batch."""
        from app.chat_mixin import ChatMixin

        class _FakeTimer:
            def __init__(self):
                self.active = False
                self.starts = 0

            def isActive(self):
                return self.active

            def start(self):
                self.active = True
                self.starts += 1

            def stop(self):
                self.active = False

        class _FakeChatWin:
            def __init__(self):
                self.began = 0
                self.chunks = []

            def begin_stream(self):
                self.began += 1

            def set_status(self, _):
                pass

            def append_stream(self, text):
                self.chunks.append(text)

        class _FakeFace:
            def set_idle_actions(self, _):
                pass

        class _Dummy(ChatMixin):
            def __init__(self):
                self._stream_request = None
                self._stream_ui_started = False
                self._stream_pending = []
                self._stream_pending_chars = 0
                self._stream_flush_timer = _FakeTimer()
                self._chat_window = _FakeChatWin()
                self._processing_state = "thinking"
                self._idle_enabled = False
                self._face = _FakeFace()

            def sender(self):
                return None

            def _set_processing_state(self, st):
                self._processing_state = st

        dummy = _Dummy()
        dummy._on_stream_chunk("Chào")
        self.assertTrue(dummy._stream_ui_started)
        self.assertEqual(dummy._chat_window.began, 1)
        self.assertEqual(dummy._chat_window.chunks, ["Chào"])
        self.assertEqual(dummy._stream_flush_timer.starts, 0)

        # Chunk nhỏ tiếp theo vẫn batch qua timer thay vì vẽ từng ký tự.
        dummy._on_stream_chunk(" bạn")
        self.assertEqual(dummy._chat_window.chunks, ["Chào"])
        self.assertEqual(dummy._stream_flush_timer.starts, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
