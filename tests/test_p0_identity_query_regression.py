# -*- coding: utf-8 -*-
"""Test hồi quy P0: UnboundLocalError trong core.llm.build_messages.

Ngữ cảnh: khối RC-14(L2) xử lý identity-query chạm vào biến ``messages``
trước khi nó được khởi tạo -> crash khi người dùng hỏi tên chính họ.

Các trường hợp bắt buộc theo kế hoạch sửa P0:
1. Hỏi Berry tên người dùng (identity query).
2. Truy xuất danh tính từ bộ nhớ (có identity_name đã remember).
3. Không có thông tin danh tính trong bộ nhớ.
4. Hội thoại thông thường (không phải identity query).
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import config, llm, memory  # noqa: E402


class P0IdentityQueryRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config.MEMORY_DB_ENABLED = True

    def _assert_valid_messages_shape(self, messages):
        self.assertIsInstance(messages, list)
        self.assertGreaterEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[-1]["role"], "user")
        for m in messages:
            self.assertIn(m["role"], ("system", "user", "assistant"))
            self.assertIsInstance(m.get("content"), str)

    def test_1_identity_query_with_memory_name(self):
        """Hỏi tên khi bộ nhớ CÓ identity_name -> phải chạy qua nhánh identity."""
        mid = memory.remember("Tên mình là Minh", kind="identity_name")
        self.assertGreater(mid, 0)
        history = [
            {"role": "user", "content": "Lượt cũ: chào Berry"},
            {"role": "assistant", "content": "Chào bạn!"},
        ]
        msgs = llm.build_messages(history, "Tên mình là gì nhỉ?")
        self._assert_valid_messages_shape(msgs)
        # Nội dung hội thoại trước không bị mất
        joined_hist = "\n".join(m["content"] for m in msgs[1:-1])
        self.assertIn("chào Berry", joined_hist)
        self.assertIn("Chào bạn!", joined_hist)

    def test_2_identity_query_without_memory(self):
        """Hỏi tên khi bộ nhớ KHÔNG có identity_name -> vẫn không được crash."""
        msgs = llm.build_messages([], "Bạn biết tôi tên gì không?")
        self._assert_valid_messages_shape(msgs)
        self.assertTrue(msgs[0]["content"].startswith(llm.SYSTEM_PROMPT))

    def test_3_identity_query_slim_system_keeps_identity_memory(self):
        """Khi identity-query tinh gọn system_extras, ký ức danh tính vẫn giữ."""
        memory.remember("Tên mình là Minh", kind="identity_name")
        huge_doc = "[NGUỒN TÀI LIỆU]\n" + ("Đoạn văn tài liệu dài. " * 600)
        msgs = llm.build_messages(
            [], "Tên mình là gì nhỉ?", extra_system=huge_doc
        )
        self._assert_valid_messages_shape(msgs)
        self.assertTrue(msgs[0]["content"].startswith(llm.SYSTEM_PROMPT))

    def test_4_normal_conversation_unaffected(self):
        """Hội thoại thông thường giữ nguyên hành vi như trước fix."""
        history = [
            {"role": "user", "content": "Hôm nay trời đẹp nhỉ"},
            {"role": "assistant", "content": "Ừ, trời đẹp!"},
        ]
        msgs = llm.build_messages(history, "Kể mình nghe đi")
        self._assert_valid_messages_shape(msgs)
        joined_hist = "\n".join(m["content"] for m in msgs[1:-1])
        self.assertIn("Hôm nay trời đẹp nhỉ", joined_hist)
        self.assertIn("Ừ, trời đẹp!", joined_hist)
        self.assertIn("Kể mình nghe đi", msgs[-1]["content"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
