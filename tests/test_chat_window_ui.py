"""Kiểm thử giao diện chat Cute Compact Pastel và tối ưu hiệu năng ChatWindow."""

from __future__ import annotations

import sys
import unittest

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from face.chat_markdown import parse_message_blocks
from face.chat_window import ChatWindow, _CodeBlockWidget


class TestChatMarkdown(unittest.TestCase):
    def test_vietnamese_and_windows_path_preserved(self):
        text = r"Mở file `D:\AI Chat\berry_face\berry\core\db.py` để kiểm tra tiếng Việt có dấu."
        blocks = parse_message_blocks(text)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].kind, "markdown")
        self.assertIn(r"D:\AI Chat\berry_face\berry\core\db.py", blocks[0].content)
        self.assertIn("tiếng Việt có dấu", blocks[0].content)

    def test_fenced_code_blocks_and_table(self):
        text = (
            "## Hướng dẫn\n"
            "- Bước 1: Chạy Python\n"
            "- Bước 2: Kiểm tra SQL\n\n"
            "| Mục | Giá trị |\n"
            "| --- | --- |\n"
            "| RAM | 16GB |\n"
            "| GPU | RTX 3050 |\n\n"
            "```python\n"
            "def greet(name: str) -> str:\n"
            "    return f'Xin chào {name}'\n"
            "```\n\n"
            "```powershell\n"
            "Get-ChildItem -Path 'D:\\AI Chat\\berry_face'\n"
            "```"
        )
        blocks = parse_message_blocks(text)
        kinds = [b.kind for b in blocks]
        self.assertEqual(kinds, ["markdown", "code", "code"])
        self.assertIn("<table", blocks[0].content)
        self.assertIn("RTX 3050", blocks[0].content)
        self.assertIn("<ul", blocks[0].content)
        self.assertEqual(blocks[1].language, "python")
        self.assertIn("def greet", blocks[1].content)
        self.assertEqual(blocks[2].language, "powershell")
        self.assertIn(r"D:\AI Chat\berry_face", blocks[2].content)

    def test_unclosed_code_fence_preserved(self):
        text = "```sql\nSELECT * FROM memories;"
        blocks = parse_message_blocks(text)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].kind, "code")
        self.assertEqual(blocks[0].language, "sql")
        self.assertIn("SELECT * FROM memories;", blocks[0].content)


class TestChatWindowUiAndPerformance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([sys.argv[0]])

    def test_incremental_history_update_reuses_widgets(self):
        win = ChatWindow()
        history = [
            {"role": "user", "content": "Xin chào Berry", "timestamp": "2026-12-11T10:00:00"},
            {"role": "assistant", "content": "Chào bạn!", "timestamp": "2026-12-11T10:00:02"},
        ]
        win.set_history(history)
        first_row = win._view._message_rows[0]
        second_row = win._view._message_rows[1]

        history.append({"role": "user", "content": "Hôm nay thế nào?", "timestamp": "2026-12-11T10:01:00"})
        history.append({"role": "assistant", "content": "Rất tốt nhé!", "timestamp": "2026-12-11T10:01:03"})
        win.set_history(history)
        win.show_history()

        self.assertEqual(len(win._view._message_rows), 4)
        self.assertIs(win._view._message_rows[0], first_row)
        self.assertIs(win._view._message_rows[1], second_row)
        win.shutdown()

    def test_thinking_tick_does_not_rebuild_history(self):
        win = ChatWindow()
        history = [{"role": "user", "content": "Kiểm tra hiệu năng"}]
        win.set_history(history)
        existing_row = win._view._message_rows[0]

        win.set_thinking(True)
        win._tick_thinking()
        win._tick_thinking()

        self.assertIs(win._view._message_rows[0], existing_row)
        win.set_thinking(False)
        win.shutdown()

    def test_consecutive_berry_messages_grouped(self):
        win = ChatWindow()
        history = [
            {"role": "assistant", "content": "Tin 1"},
            {"role": "assistant", "content": "Tin 2"},
        ]
        win.set_history(history)
        self.assertFalse(win._view._message_rows[0]._grouped)
        self.assertTrue(win._view._message_rows[1]._grouped)
        win.shutdown()

    def test_long_history_pagination_preserves_data(self):
        win = ChatWindow()
        history = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"Tin nhắn số {i}"}
            for i in range(80)
        ]
        win.set_history(history)
        self.assertEqual(len(history), 80)
        self.assertEqual(len(win._view._message_rows), 30)
        self.assertFalse(win._view._load_more_btn.isHidden())

        win._on_load_more()
        self.assertEqual(len(win._view._message_rows), 60)
        win.shutdown()

    def test_code_block_renders_and_copies(self):
        win = ChatWindow()
        code = "print('Xin chào Berry')"
        win.set_history([{"role": "assistant", "content": f"```python\n{code}\n```"}])
        code_widgets = win._view.findChildren(_CodeBlockWidget)
        self.assertEqual(len(code_widgets), 1)
        code_widgets[0]._copy_to_clipboard()
        self.assertEqual(QApplication.clipboard().text(), code)
        win.shutdown()

    def test_input_enter_vs_shift_enter_and_draft_preserved(self):
        win = ChatWindow()
        submitted = []
        win.submitted.connect(submitted.append)

        win._input.setText("Dòng 1")
        shift_enter = QKeyEvent(
            QKeyEvent.Type.KeyPress,
            Qt.Key.Key_Return,
            Qt.KeyboardModifier.ShiftModifier,
        )
        win._input.keyPressEvent(shift_enter)
        self.assertEqual(submitted, [])

        win.set_status("Đang kiểm tra…")
        win.set_voice(False)
        self.assertTrue(win.has_draft())

        enter = QKeyEvent(
            QKeyEvent.Type.KeyPress,
            Qt.Key.Key_Return,
            Qt.KeyboardModifier.NoModifier,
        )
        win._input.keyPressEvent(enter)
        self.assertEqual(len(submitted), 1)
        self.assertIn("Dòng 1", submitted[0])
        win.shutdown()

    def test_quick_actions_and_doc_links(self):
        win = ChatWindow()
        actions = []
        viewed = []
        win.quick_action.connect(actions.append)
        win.doc_view_requested.connect(viewed.append)

        for key in ("schedule", "documents", "tasks", "chat"):
            win._quick_buttons[key].click()
            self.assertTrue(win._quick_buttons[key].isChecked())
        self.assertEqual(actions, ["schedule", "documents", "tasks", "chat"])

        win._on_anchor_clicked(QUrl("doc:view:abc123"))
        self.assertEqual(viewed, ["abc123"])
        win.shutdown()


if __name__ == "__main__":
    unittest.main()
