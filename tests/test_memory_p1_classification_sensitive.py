"""Hồi quy cho Đợt 1 (P1-1 phân loại ký ức, P1-2 lọc dữ liệu nhạy cảm).

Chỉ kiểm tra hàm thuần của ``core.memory`` và một ca tích hợp DB tạm.
Không chạm DB/logs thật: mọi thao tác DB dùng ``db_path`` trỏ thư mục tạm.
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from core import memory


class TestSensitiveContentFilter(unittest.TestCase):
    """P1-2: phải chặn giấy tờ/tài khoản/mật khẩu câu dài nhưng không chặn nhầm."""

    def test_blocks_cccd_12_digits(self) -> None:
        self.assertTrue(
            memory.is_sensitive_content("số CCCD của mình là 001204012345")
        )

    def test_blocks_cmnd_9_digits(self) -> None:
        self.assertTrue(memory.is_sensitive_content("CMND của mình 123456789"))

    def test_blocks_passport(self) -> None:
        self.assertTrue(
            memory.is_sensitive_content("hộ chiếu của mình là B1234567")
        )

    def test_blocks_bank_account(self) -> None:
        self.assertTrue(
            memory.is_sensitive_content(
                "số tài khoản ngân hàng của mình là 1234567890123"
            )
        )

    def test_blocks_long_indirect_password(self) -> None:
        self.assertTrue(
            memory.is_sensitive_content(
                "mật khẩu wifi nhà mình hiện tại đang dùng là abc123"
            )
        )

    def test_blocks_grouped_card_number(self) -> None:
        self.assertTrue(
            memory.is_sensitive_content("thẻ tín dụng 4111 1111 1111 1111")
        )

    def test_blocks_otp(self) -> None:
        self.assertTrue(
            memory.is_sensitive_content("mã OTP vừa gửi là 123456")
        )

    def test_does_not_block_phone_number(self) -> None:
        self.assertFalse(
            memory.is_sensitive_content("số điện thoại của mình là 0912345678")
        )

    def test_does_not_block_birthday(self) -> None:
        self.assertFalse(
            memory.is_sensitive_content("sinh nhật của mình là 01/01/1990")
        )

    def test_does_not_block_normal_student_id(self) -> None:
        self.assertFalse(
            memory.is_sensitive_content("mã số sinh viên của mình là 20240101")
        )

    def test_does_not_block_plain_16_digit_order(self) -> None:
        self.assertFalse(
            memory.is_sensitive_content("mã đơn hàng 1234567890123456")
        )

    def test_does_not_block_password_question(self) -> None:
        self.assertFalse(memory.is_sensitive_content("mật khẩu là gì nhỉ"))

    def test_does_not_block_normal_text_with_o(self) -> None:
        self.assertFalse(
            memory.is_sensitive_content("mình thích ăn phở ở Hà Nội")
        )


class TestMemoryClassification(unittest.TestCase):
    """P1-1: location không được nuốt work/study/preference."""

    def test_work_at_company(self) -> None:
        self.assertEqual(memory.classify_memory("mình làm ở công ty FPT"), "work")

    def test_study_at_school(self) -> None:
        self.assertEqual(
            memory.classify_memory("mình đang học ở trường Bách Khoa"), "study"
        )

    def test_preference_with_location_phrase(self) -> None:
        self.assertEqual(
            memory.classify_memory("mình thích ăn phở ở Hà Nội"), "preference"
        )

    def test_location_plain(self) -> None:
        self.assertEqual(memory.classify_memory("mình ở Hà Nội"), "location")

    def test_location_with_dang(self) -> None:
        self.assertEqual(memory.classify_memory("mình đang ở Đà Nẵng"), "location")

    def test_location_address(self) -> None:
        self.assertEqual(
            memory.classify_memory("địa chỉ của mình là 12 Nguyễn Trãi"), "location"
        )

    def test_location_from_house_subject(self) -> None:
        self.assertEqual(memory.classify_memory("nhà mình ở Hà Nội"), "location")

    def test_no_false_location_on_oi(self) -> None:
        self.assertEqual(memory.classify_memory("mình ơi"), "explicit")


class TestRememberSubjectIsolation(unittest.TestCase):
    """P1-1: hai fact khác loại phải có subject khác nhau và cùng active."""

    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="berry_p1_memory_"))
        self.db_path = self.tmpdir / "memory.db"

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _remember_command(self, text: str) -> int:
        command = memory.detect_memory_command(text)
        self.assertIsNotNone(command, f"Không nhận được lệnh nhớ: {text}")
        self.assertEqual(command.get("action"), "remember")
        return memory.remember(
            command["content"],
            kind=command.get("kind"),
            subject=command.get("subject"),
            source="explicit",
            db_path=self.db_path,
        )

    def test_work_and_location_coexist(self) -> None:
        work_id = self._remember_command("nhớ giúp mình mình làm ở công ty FPT")
        location_id = self._remember_command("nhớ giúp mình mình ở Hà Nội")
        self.assertGreater(work_id, 0)
        self.assertGreater(location_id, 0)

        rows = memory.list_memories(db_path=self.db_path)
        self.assertEqual(len(rows), 2)
        kinds = {row["kind"] for row in rows}
        self.assertEqual(kinds, {"work", "location"})

    def test_study_and_preference_coexist(self) -> None:
        self._remember_command("nhớ giúp mình mình đang học ở trường Bách Khoa")
        self._remember_command("nhớ giúp mình mình thích ăn phở ở Hà Nội")

        rows = memory.list_memories(db_path=self.db_path)
        self.assertEqual(len(rows), 2)
        kinds = {row["kind"] for row in rows}
        self.assertEqual(kinds, {"study", "preference"})

    def test_sensitive_remember_is_rejected(self) -> None:
        saved = memory.remember(
            "mật khẩu wifi nhà mình hiện tại đang dùng là abc123",
            kind="explicit",
            source="explicit",
            db_path=self.db_path,
        )
        self.assertEqual(saved, 0)
        self.assertEqual(memory.list_memories(db_path=self.db_path), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
