"""Phase 5.3 WP3.1: Memory Retrieval & Context Isolation Verification (12 Scenarios + Cache Safety)."""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import config, llm, memory  # noqa: E402


class TestWP31MemoryIsolation(unittest.TestCase):
    """Verify all 12 required WP3.1 scenarios + cache isolation on isolated temp SQLite DB."""

    def test_12_memory_isolation_and_relevance_scenarios(self) -> None:
        old_db = config.DB_PATH
        with tempfile.TemporaryDirectory(prefix="berry_wp31_") as tmp:
            db_path = Path(tmp) / "wp31.db"
            config.DB_PATH = db_path
            try:
                memory.init_memory_db(db_path)

                # 1. Remember iced milk coffee preference (explicit command + storage)
                cmd = memory.detect_memory_command(
                    "Từ nay mình đổi gu rồi, mình không uống trà sữa nữa mà chuyển sang thích uống cà phê sữa đá nhé, nhớ giúp mình."
                )
                self.assertIsNotNone(cmd)
                self.assertEqual(cmd.get("action"), "remember")
                memory.remember(
                    cmd.get("content", ""),
                    kind="preference",
                    subject="drink",
                    db_path=db_path,
                )

                # 2. Ask about hometown (unrelated to coffee) -> MUST NOT return coffee memory!
                res_2 = memory.recall_memories(
                    "À mà thật ra cả đời mình chưa từng sống ở miền Nam, mình lớn lên ở Hải Phòng cơ.",
                    db_path=db_path,
                )
                self.assertEqual(res_2, [], f"Coffee memory leaked into hometown turn: {res_2}")

                # 3. Request funny story -> MUST NOT inject coffee memory into prompt!
                story_q = "Kể cho mình nghe một câu chuyện ngắn vui vui khoảng 3-4 câu đi."
                self.assertTrue(memory.should_skip_memory_recall(story_q))
                self.assertEqual(memory.recall_memories(story_q, db_path=db_path), [])
                msgs_3 = llm.build_messages([], story_q, include_schedule=False)
                joined_3 = "\n".join(m.get("content", "") for m in msgs_3)
                self.assertNotIn("cà phê sữa đá", joined_3)

                # 4. Ask science knowledge -> MUST NOT inject coffee memory!
                sci_q = "Vì sao khi đun nước trên núi cao thì nước sôi ở nhiệt độ thấp hơn 100 độ C?"
                self.assertTrue(memory.should_skip_memory_recall(sci_q))
                msgs_4 = llm.build_messages([], sci_q, include_schedule=False)
                self.assertNotIn("cà phê sữa đá", "\n".join(m.get("content", "") for m in msgs_4))

                # 5. Ask about coffee preference -> MUST recall coffee memory!
                res_5 = memory.recall_memories("Mình thích uống cà phê gì nhỉ?", db_path=db_path)
                self.assertTrue(any("cà phê sữa đá" in r["content"] for r in res_5))

                # 6. Update preference from coffee to tea -> new preference replaces old on same subject!
                memory.remember(
                    "Mình chuyển sang thích uống trà đào cam sả",
                    kind="preference",
                    subject="drink",
                    db_path=db_path,
                )
                res_6 = memory.recall_memories("Mình thích uống đồ uống gì?", db_path=db_path)
                joined_6 = " | ".join(r["content"] for r in res_6)
                self.assertIn("trà đào cam sả", joined_6)
                self.assertNotIn("cà phê sữa đá", joined_6)

                # 7. Explicitly request NOT to use old memory -> MUST return empty & skip injection!
                no_mem_q = "Đừng dùng ký ức cũ, gợi ý giúp mình một loại đồ uống mát cho mùa hè."
                self.assertTrue(memory.should_skip_memory_recall(no_mem_q))
                self.assertEqual(memory.recall_memories(no_mem_q, db_path=db_path), [])
                msgs_7 = llm.build_messages([], no_mem_q, include_schedule=False)
                self.assertNotIn("trà đào cam sả", "\n".join(m.get("content", "") for m in msgs_7))

                # 8. Continue saved topic -> recalls relevant saved memory!
                memory.remember(
                    "Mục tiêu năm nay là hoàn thành giải chạy marathon",
                    kind="goal",
                    subject="goal",
                    db_path=db_path,
                )
                res_8 = memory.recall_memories("Chuyện luyện tập marathon của mình sao rồi?", db_path=db_path)
                self.assertTrue(any("marathon" in r["content"] for r in res_8))

                # 9. Abrupt topic switch -> skips old memory injection!
                switch_q = "Thôi bỏ chuyện chạy bộ đi, tối nay ăn gì bây giờ?"
                self.assertTrue(memory.should_skip_memory_recall(switch_q))
                msgs_9 = llm.build_messages([], switch_q, include_schedule=False)
                self.assertNotIn("marathon", "\n".join(m.get("content", "") for m in msgs_9))

                # 10. Two conflicting memories on same subject -> latest wins, old deactivated!
                memory.remember("Quê mình ở Cần Thơ", kind="location", subject="hometown", db_path=db_path)
                memory.remember("Quê mình ở Hải Phòng", kind="location", subject="hometown", db_path=db_path)
                res_10 = memory.recall_memories("Quê mình ở đâu nhỉ?", db_path=db_path)
                joined_10 = " | ".join(r["content"] for r in res_10)
                self.assertIn("Hải Phòng", joined_10)
                self.assertNotIn("Cần Thơ", joined_10)

                # 11. Query containing only generic words ("nghe", "nhé", "thử", "hôm nay", "mình", "bạn") -> empty!
                res_11 = memory.recall_memories(
                    "Hôm nay mình muốn bạn nghe thử chuyện này nhé",
                    db_path=db_path,
                )
                self.assertEqual(res_11, [], f"Generic words falsely triggered recall: {res_11}")

                # 12. Paraphrased query truly related to saved memory -> MUST still recall!
                res_12 = memory.recall_memories("Mình khoái thức uống nào nhất?", db_path=db_path)
                self.assertTrue(any("trà đào cam sả" in r["content"] for r in res_12))
                res_12b = memory.recall_memories("Mình xuất thân từ tỉnh nào?", db_path=db_path)
                self.assertTrue(any("Hải Phòng" in r["content"] for r in res_12b))

                # Cache safety check: rapid alternating unrelated vs related queries never cross-contaminate
                t0 = time.perf_counter()
                for _ in range(20):
                    self.assertEqual(memory.recall_memories(story_q, db_path=db_path), [])
                    hit = memory.recall_memories("Mình khoái thức uống nào nhất?", db_path=db_path)
                    self.assertTrue(any("trà đào cam sả" in r["content"] for r in hit))
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.assertLess(elapsed_ms, 500.0)
            finally:
                config.DB_PATH = old_db


if __name__ == "__main__":
    unittest.main()
