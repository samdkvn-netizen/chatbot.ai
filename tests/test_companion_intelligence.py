"""Kiểm thử toàn diện cho Berry AI – Companion Intelligence Upgrade.

Bao phủ:
- Memory creation (5 tầng + chặn dữ liệu nhạy cảm).
- Memory retrieval (truy xuất ngữ cảnh + tìm kiếm + cache invalidation).
- Memory update.
- Memory conflict detection & resolution.
- Memory deletion & clear_all_memories(confirm=True).
- Personality consistency across sessions & 6 configurable traits.
- Context classification & low-confidence fallback to GENERAL_CHAT.
- Topic continuation & topic switching.
- Emotional intelligence & NEUTRAL fallback (trích dẫn/học thuật/mơ hồ).
- Proactive intelligence (dữ liệu thật, cooldown, quiet hours, chống trùng).
- Database migration (v1/v2 -> v3 an toàn, không mất dữ liệu cũ).
- Backward compatibility (SettingsDialog + Memory Management tab).
"""

from __future__ import annotations

import os
import random
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from core import context_intelligence as ci  # noqa: E402
from core import memory, personality, proactive  # noqa: E402
from face.screen_face import EXPRESSIONS  # noqa: E402
from face.settings_dialog import SettingsDialog  # noqa: E402


class _Clock:
    def __init__(self, value: float = 0.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value


class MemoryIntelligenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "mem_intel.db"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_memory_creation_tiers_and_sensitive_guard(self) -> None:
        id_pref = memory.remember("Mình thích uống trà đào", kind="preference", db_path=self.db_path)
        id_task = memory.remember("Hoàn thành báo cáo tuần", kind="task", db_path=self.db_path)
        id_ep = memory.remember("Ngày mai họp nhóm lúc 9h", kind="event", db_path=self.db_path)
        id_lt = memory.remember("Dự án mình đang làm là Berry AI", kind="project", db_path=self.db_path)
        id_st = memory.remember("Hôm nay hơi mệt", kind="temporary", db_path=self.db_path)

        self.assertGreater(id_pref, 0)
        self.assertGreater(id_task, 0)
        self.assertGreater(id_ep, 0)
        self.assertGreater(id_lt, 0)
        self.assertGreater(id_st, 0)

        by_id = {r["id"]: r for r in memory.list_memories(db_path=self.db_path)}
        self.assertEqual(by_id[id_pref]["tier"], memory.MemoryTier.PREFERENCE.value)
        self.assertEqual(by_id[id_task]["tier"], memory.MemoryTier.TASK.value)
        self.assertEqual(by_id[id_ep]["tier"], memory.MemoryTier.EPISODIC.value)
        self.assertEqual(by_id[id_lt]["tier"], memory.MemoryTier.LONG_TERM.value)
        self.assertEqual(by_id[id_st]["tier"], memory.MemoryTier.SHORT_TERM.value)

        self.assertEqual(memory.remember("Mật khẩu của mình là secret123456", db_path=self.db_path), 0)
        self.assertEqual(memory.remember("API key sk-1234567890abcdefghijklmnop", db_path=self.db_path), 0)
        self.assertEqual(memory.remember("Số thẻ 4111-1111-1111-1111", db_path=self.db_path), 0)

    def test_memory_retrieval_search_and_cache_invalidation(self) -> None:
        memory.remember("Mình đang làm dự án Berry AI", kind="project", db_path=self.db_path)
        recalled = memory.recall_memories("dự án Berry", limit=3, db_path=self.db_path)
        self.assertEqual(len(recalled), 1)
        self.assertIn("Berry AI", recalled[0]["content"])

        memory.remember("Mình thích ngôn ngữ Python", kind="preference", db_path=self.db_path)
        recalled2 = memory.recall_memories("thich Python", limit=3, db_path=self.db_path)
        self.assertTrue(any("Python" in r["content"] for r in recalled2))

        found = memory.search_memories("du an berry", db_path=self.db_path)
        self.assertEqual(len(found), 1)

    def test_memory_update_and_conflict(self) -> None:
        id1 = memory.remember("Mình ở Hà Nội", kind="location", subject="noi_o", db_path=self.db_path)
        conflicts = memory.detect_conflicts(
            "Mình ở Đà Nẵng", kind="location", subject="noi_o", db_path=self.db_path
        )
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0]["id"], id1)

        id2 = memory.remember("Mình ở Đà Nẵng", kind="location", subject="noi_o", db_path=self.db_path)
        self.assertNotEqual(id1, id2)
        active = memory.list_memories(active_only=True, db_path=self.db_path)
        self.assertEqual([r["id"] for r in active], [id2])

        self.assertTrue(
            memory.update_memory(id2, "Mình đang sống ở TP.HCM", confidence=0.95, db_path=self.db_path)
        )
        updated = memory.list_memories(active_only=True, db_path=self.db_path)[0]
        self.assertIn("TP.HCM", updated["content"])
        self.assertAlmostEqual(updated["confidence"], 0.95, places=2)

    def test_memory_deletion_and_clear_confirmation(self) -> None:
        id_pin = memory.remember("Tên mình là Khiêm", kind="identity_name", pinned=True, db_path=self.db_path)
        id_norm = memory.remember("Cần sửa bug scheduler", kind="task", db_path=self.db_path)

        self.assertEqual(memory.clear_all_memories(confirm=False, db_path=self.db_path), 0)
        self.assertEqual(len(memory.list_memories(db_path=self.db_path)), 2)

        self.assertTrue(memory.delete_memory_by_id(id_norm, db_path=self.db_path))
        self.assertFalse(memory.delete_memory_by_id(id_pin, force=False, db_path=self.db_path))

        memory.remember("Mình thích cà phê sữa", kind="preference", db_path=self.db_path)
        cleared = memory.clear_all_memories(confirm=True, include_pinned=False, db_path=self.db_path)
        self.assertEqual(cleared, 1)
        remaining = memory.list_memories(db_path=self.db_path)
        self.assertEqual([r["id"] for r in remaining], [id_pin])

    def test_database_migration_from_v2_preserves_data_and_backfills_tier(self) -> None:
        conn = sqlite3.connect(str(self.db_path))
        try:
            conn.execute(
                """
                CREATE TABLE memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT DEFAULT 'fact',
                    subject TEXT DEFAULT '',
                    content TEXT NOT NULL,
                    content_norm TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    source TEXT DEFAULT 'explicit',
                    confidence REAL DEFAULT 1.0,
                    active INTEGER DEFAULT 1,
                    pinned INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                "INSERT INTO memories(kind, subject, content, content_norm, created_at, updated_at) "
                "VALUES ('preference', 'so_thich:tra', 'Mình thích trà xanh', 'mình thích trà xanh', '2026-01-01T10:00:00', '2026-01-01T10:00:00')"
            )
            conn.execute(
                "INSERT INTO memories(kind, subject, content, content_norm, created_at, updated_at) "
                "VALUES ('task', 'task:bao_cao', 'Viết báo cáo cuối tuần', 'viết báo cáo cuối tuần', '2026-01-02T10:00:00', '2026-01-02T10:00:00')"
            )
            conn.execute("PRAGMA user_version = 2")
            conn.commit()
        finally:
            conn.close()

        memory.init_memory_db(self.db_path)

        rows = memory.list_memories(db_path=self.db_path)
        self.assertEqual(len(rows), 2)
        tiers = {r["kind"]: r["tier"] for r in rows}
        self.assertEqual(tiers["preference"], "preference")
        self.assertEqual(tiers["task"], "task")

        conn = sqlite3.connect(str(self.db_path))
        try:
            ver = conn.execute("PRAGMA user_version").fetchone()[0]
            self.assertEqual(ver, memory.MEMORY_VERSION)
        finally:
            conn.close()


class PersonalityIntelligenceTests(unittest.TestCase):
    def test_personality_consistency_across_sessions_and_style_hint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "pers.db"
            eng1 = personality.PersonalityEngine(persist=True, db_path=db_path)
            eng1.configure_traits(
                {
                    "curiosity": 0.82,
                    "playfulness": 0.50,
                    "calm": 0.78,
                    "caring": 0.80,
                    "analytical": 0.85,
                    "assertive": 0.76,
                }
            )
            hint = eng1.style_hint()
            self.assertIn("phân tích logic", hint)
            self.assertIn("phản biện", hint)
            self.assertIn("điềm tĩnh", hint)

            eng2 = personality.PersonalityEngine(persist=True, db_path=db_path)
            self.assertAlmostEqual(eng2.traits["analytical"], 0.85, places=2)
            self.assertAlmostEqual(eng2.traits["assertive"], 0.76, places=2)
            self.assertAlmostEqual(eng2.traits["calm"], 0.78, places=2)


class ContextAndEmotionIntelligenceTests(unittest.TestCase):
    def test_context_classification_and_fallback(self) -> None:
        engine = ci.ContextIntelligence()

        r_code = engine.analyze("Giúp mình debug lỗi TypeError trong Python function này")
        self.assertEqual(r_code.context, ci.ConversationContext.CODING)
        self.assertEqual(r_code.suggested_length, "detailed")

        r_learn = engine.analyze("Giải thích giúp mình khái niệm đệ quy là gì kèm ví dụ")
        self.assertEqual(r_learn.context, ci.ConversationContext.LEARNING)

        r_work = engine.analyze("Lập kế hoạch sprint và báo cáo tiến độ dự án cho buổi họp")
        self.assertEqual(r_work.context, ci.ConversationContext.WORK)

        r_task = engine.analyze(
            "Tiếp tục làm việc báo cáo tuần hôm qua nhé",
            active_tasks=[{"id": 1, "content": "Hoàn thành báo cáo tuần"}],
        )
        self.assertEqual(r_task.context, ci.ConversationContext.TASK_CONTINUATION)
        self.assertIn("báo cáo tuần", r_task.active_task_hint)

        engine.reset()
        r_amb = engine.analyze("Hôm nay trời mát")
        self.assertEqual(r_amb.context, ci.ConversationContext.GENERAL_CHAT)

        r_vague = engine.analyze("Sửa giúp mình cái này đi")
        self.assertTrue(r_vague.needs_clarification)

    def test_topic_continuation_and_topic_switch(self) -> None:
        engine = ci.ContextIntelligence()
        r1 = engine.analyze("Cách tối ưu truy vấn SQLite trong Python")
        self.assertEqual(r1.context, ci.ConversationContext.CODING)

        r2 = engine.analyze("Nói cụ thể hơn về nó đi")
        self.assertTrue(r2.is_followup)
        self.assertFalse(r2.topic_changed)
        self.assertEqual(r2.context, ci.ConversationContext.CODING)

        r3 = engine.analyze("Chào Berry hôm nay ăn cơm chưa")
        self.assertTrue(r3.topic_changed)
        self.assertEqual(r3.context, ci.ConversationContext.CASUAL_IDLE)

    def test_emotion_intelligence_and_neutral_fallback(self) -> None:
        e_happy = ci.analyze_communication_emotion("Mình vui quá, hôm nay làm xong rồi!")
        self.assertEqual(e_happy.signal, ci.CommunicationSignal.HAPPY)
        self.assertIn(e_happy.expression, EXPRESSIONS)

        e_frust = ci.analyze_communication_emotion("Bực mình quá, lỗi mãi không chạy nổi")
        self.assertEqual(e_frust.signal, ci.CommunicationSignal.FRUSTRATED)
        self.assertIn(e_frust.expression, EXPRESSIONS)

        e_angry = ci.analyze_communication_emotion("Mình tức giận thật sự, quá đáng lắm rồi")
        self.assertEqual(e_angry.signal, ci.CommunicationSignal.ANGRY)
        self.assertIn(e_angry.expression, EXPRESSIONS)

        e_acad = ci.analyze_communication_emotion("Định nghĩa cảm xúc buồn trong tâm lý học là gì?")
        self.assertEqual(e_acad.signal, ci.CommunicationSignal.NEUTRAL)

        e_quote = ci.analyze_communication_emotion('Bạn ấy vừa nhắn "mình tức giận lắm"')
        self.assertEqual(e_quote.signal, ci.CommunicationSignal.NEUTRAL)

        e_plain = ci.analyze_communication_emotion("Mở file cấu hình giúp mình")
        self.assertEqual(e_plain.signal, ci.CommunicationSignal.NEUTRAL)


class ProactiveIntelligenceTests(unittest.TestCase):
    def test_real_data_proactive_cooldown_quiet_hours_and_dedup(self) -> None:
        clock = _Clock(1000.0)
        eng = proactive.ProactiveEngine(
            settings=proactive.ProactiveSettings(
                curious_after=30.0,
                playful_after=60.0,
                min_gap=90.0,
                max_gap=100.0,
                quiet_hours_enabled=True,
                quiet_hours_start=23,
                quiet_hours_end=7,
            ),
            rng=random.Random(1),
            clock=clock,
            persist=False,
        )
        eng._next_due = 0.0
        day_dt = datetime(2026, 12, 10, 15, 0)
        night_dt = datetime(2026, 12, 10, 23, 30)
        tasks = [{"id": 11, "content": "Viết test cho Berry"}]

        self.assertIsNone(
            eng.pick_real_data_proactive(tasks=tasks, now=1000.0, idle_seconds=120.0, dt=night_dt)
        )

        r1 = eng.pick_real_data_proactive(tasks=tasks, now=1000.0, idle_seconds=120.0, dt=day_dt)
        self.assertIsNotNone(r1)
        self.assertIn("Viết test cho Berry", r1.reply)
        eng.mark_emitted(r1, now=1000.0)

        eng._next_due = 0.0
        self.assertIsNone(
            eng.pick_real_data_proactive(tasks=tasks, now=1030.0, idle_seconds=120.0, dt=day_dt)
        )

        self.assertIsNone(
            eng.pick_real_data_proactive(tasks=tasks, now=1200.0, idle_seconds=120.0, dt=day_dt)
        )


class SettingsAndMemoryManagementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([sys.argv[0]])
        cls.app.setQuitOnLastWindowClosed(False)

    def test_settings_dialog_intelligence_and_memory_tab(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "ui_mem.db"
            memory.remember("Mình thích học Python", kind="preference", db_path=db_path)

            dlg = SettingsDialog({"voice_enabled": True, "resting_timeout": 200}, db_path=db_path)
            try:
                vals = dlg.values()
                self.assertTrue(vals["memory_enabled"])
                self.assertEqual(vals["memory_retention_days"], 90)
                self.assertTrue(vals["context_intelligence_enabled"])
                self.assertTrue(vals["emotional_response_enabled"])
                self.assertEqual(
                    set(vals["personality_traits"]),
                    set(personality.CONFIGURABLE_TRAITS),
                )
                self.assertEqual(dlg._mem_list.count(), 1)
                dlg._mem_list.setCurrentRow(0)
                dlg._delete_selected_memory()
                self.assertEqual(dlg._mem_list.count(), 0)
            finally:
                dlg.close()


if __name__ == "__main__":
    unittest.main()
