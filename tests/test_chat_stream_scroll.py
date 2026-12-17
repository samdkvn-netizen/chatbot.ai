"""Kiểm thử hồi quy: tự động cuộn khi Berry streaming.

Các test này kiểm tra HÀNH VI THỰC của Qt (thanh cuộn, kích thước bong bóng),
không mock hàm cuộn, và không dựa vào việc đọc source code.

Bối cảnh lỗi đã sửa:
- ``QTimer.singleShot(0, scroll_to_bottom)`` chạy trước khi layout cập nhật
  ``QScrollBar.maximum()``, nên khung chat đứng yên trong khi Berry trả lời.
- ``_BubbleLabel`` cache chiều rộng lý tưởng nhưng không bao giờ vô hiệu hoá,
  khiến bong bóng đang stream co lại thành một cột rất hẹp.
"""

from __future__ import annotations

import sys
import unittest

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from face.chat_window import ChatWindow, _BubbleLabel

CHUNK = "một cụm bốn từ vậy "


def build_window() -> ChatWindow:
    """Cửa sổ hiển thị thật (không setFixedSize để không ghi đè minimumSize)."""
    win = ChatWindow()
    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    win.resize(470, 700)
    win.show()
    win._view._bg._prep_timer.stop()
    win._view._bg._prepare_background()
    return win


class TestStreamingAutoScroll(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([sys.argv[0]])

    def setUp(self):
        self.win = build_window()
        self.win.set_history([
            {
                "role": "user" if i % 2 == 0 else "assistant",
                "content": f"Tin nhắn số {i} với nội dung vừa phải để tạo chiều cao.",
            }
            for i in range(12)
        ])
        self.pump(60)
        self.win._view.scroll_to_bottom()
        self.pump(60)

    def tearDown(self):
        self.win.shutdown()

    def pump(self, n: int = 1) -> None:
        for _ in range(n):
            self.app.processEvents()

    # -- 1 & 2 & 3 ---------------------------------------------------
    def test_scrollbar_follows_each_chunk_at_bottom(self):
        """Đang ở cuối: sau mỗi chunk thanh cuộn phải theo nội dung mới."""
        view = self.win._view
        bar = view.verticalScrollBar()
        self.assertTrue(view.is_near_bottom(), "phải bắt đầu ở gần cuối")

        self.win.begin_stream()
        self.pump(30)

        for i in range(25):
            self.win.append_stream(CHUNK)
            self.pump(3)
            self.assertLessEqual(
                bar.maximum() - bar.value(),
                56,
                f"chunk {i}: thanh cuộn không theo nội dung "
                f"(value={bar.value()}, max={bar.maximum()})",
            )

        # maximum() đã tăng thật sự sau khi layout -> nội dung mới được tính
        self.assertGreater(bar.maximum(), 0)
        self.assertEqual(bar.value(), bar.maximum())

    def test_maximum_updates_after_layout(self):
        """maximum() phải phản ánh nội dung mới sau khi layout chạy xong."""
        bar = self.win._view.verticalScrollBar()
        before = bar.maximum()

        self.win.begin_stream()
        self.pump(20)
        for _ in range(10):
            self.win.append_stream(CHUNK)
            self.pump(2)

        self.assertGreater(bar.maximum(), before, "maximum() không cập nhật")
        self.assertEqual(bar.value(), bar.maximum())

    # -- 4 -----------------------------------------------------------
    def test_no_forced_scroll_while_reading_old_messages(self):
        """Đang đọc tin cũ: streaming không được kéo người dùng xuống."""
        view = self.win._view
        bar = view.verticalScrollBar()
        bar.setValue(0)
        self.pump(20)
        self.assertFalse(view.is_near_bottom())

        self.win.begin_stream()
        self.pump(5)
        for _ in range(20):
            self.win.append_stream(CHUNK)
            self.pump(2)

        self.assertLess(
            bar.value(), 100,
            f"người dùng bị kéo xuống (value={bar.value()})",
        )
        self.assertFalse(view.is_sticking_to_bottom())

    # -- 5 -----------------------------------------------------------
    def test_auto_scroll_resumes_when_user_returns_to_bottom(self):
        """Quay lại cuối hội thoại: auto-scroll phải hoạt động trở lại."""
        view = self.win._view
        bar = view.verticalScrollBar()

        bar.setValue(0)
        self.pump(20)
        self.win.begin_stream()
        self.pump(5)
        for _ in range(10):
            self.win.append_stream(CHUNK)
            self.pump(2)
        self.assertFalse(view.is_sticking_to_bottom())

        # người dùng tự cuộn xuống đáy
        bar.setValue(bar.maximum())
        self.pump(20)

        for _ in range(10):
            self.win.append_stream(CHUNK)
            self.pump(3)
            self.assertLessEqual(
                bar.maximum() - bar.value(),
                56,
                "không tự cuộn lại sau khi người dùng về cuối",
            )

    # -- 6 -----------------------------------------------------------
    def test_many_consecutive_chunks_keep_up(self):
        """Nhiều chunk liên tiếp: không tụt lại phía sau."""
        view = self.win._view
        bar = view.verticalScrollBar()
        self.win.begin_stream()
        self.pump(20)

        for i in range(60):
            self.win.append_stream(CHUNK)
            self.pump(2)
            self.assertLessEqual(
                bar.maximum() - bar.value(),
                56,
                f"tụt lại ở chunk {i}",
            )

    # -- 7 -----------------------------------------------------------
    def test_begin_stream_complete_stream_cycle(self):
        """begin -> stream -> complete: nội dung nguyên vẹn, không cuộn sai."""
        self.win.begin_stream()
        self.pump(10)
        for _ in range(8):
            self.win.append_stream(CHUNK)
            self.pump(2)

        text = self.win.complete_stream()
        self.assertIn(CHUNK.strip(), text)
        self.assertFalse(self.win.is_streaming)

        history = [{"role": "user", "content": "Kể chuyện"},
                   {"role": "assistant", "content": text}]
        self.win.set_history(history)
        self.pump(30)
        # ``_normalized_turns`` strip() nội dung nên so sánh sau khi strip.
        self.assertEqual(text.strip(), self.win._view._message_rows[-1].plain_text())
        self.win.show_history()
        self.pump(20)
        bar = self.win._view.verticalScrollBar()
        self.assertEqual(bar.value(), bar.maximum())

    # -- 8 -----------------------------------------------------------
    def test_begin_stream_cancel_stream_cycle(self):
        """begin -> stream -> cancel: không exception, dọn sạch bong bóng live."""
        self.win.begin_stream()
        self.pump(10)
        for _ in range(5):
            self.win.append_stream(CHUNK)
            self.pump(2)
        self.win.cancel_stream()
        self.pump(20)

        self.assertFalse(self.win.is_streaming)
        self.assertIsNone(self.win._view._stream_row)
        self.assertEqual(self.win._view.toPlainText().count("một cụm"), 0)

    # -- 9 -----------------------------------------------------------
    def test_no_pending_scroll_timers_after_stream(self):
        """Không còn timer cuộn tồn đọng sau khi stream kết thúc.

        Cơ chế cuộn mới dựa trên tín hiệu ``rangeChanged`` của Qt nên không tạo
        timer nào. Timer 40-45 ms còn lại thuộc lớp nền/hiệu ứng, không liên quan.
        """
        view = self.win._view
        self.assertFalse(
            hasattr(view, "_scroll_timer"),
            "khung chat không được tạo timer riêng cho việc cuộn",
        )

        self.win.begin_stream()
        self.pump(10)
        for _ in range(10):
            self.win.append_stream(CHUNK)
            self.pump(2)
        self.win.complete_stream()
        self.pump(20)

        from PySide6.QtCore import QTimer
        scroll_like = [
            t for t in view.findChildren(QTimer)
            if t.interval() == 0 and t.isActive()
        ]
        self.assertEqual(
            scroll_like, [],
            "còn timer interval=0 (kiểu cuộn cũ) đang chạy sau khi stream xong",
        )

    # -- 10 ----------------------------------------------------------
    def test_chunks_do_not_rebuild_message_list(self):
        """Mỗi chunk chỉ cập nhật bubble live, không dựng lại danh sách tin nhắn."""
        view = self.win._view
        rows_before = list(view._message_rows)
        stream_row = None

        self.win.begin_stream()
        self.pump(10)
        stream_row = view._stream_row
        self.assertIsNotNone(stream_row)

        for _ in range(15):
            self.win.append_stream(CHUNK)
            self.pump(2)

        self.assertEqual(view._message_rows, rows_before,
                         "danh sách tin nhắn bị dựng lại khi streaming")
        self.assertIs(view._stream_row, stream_row,
                      "bong bóng live bị tạo lại thay vì cập nhật")

    # -- bổ sung: bong bóng phải giữ bề rộng đọc được ---------------
    def test_stream_bubble_keeps_readable_width(self):
        """Bong bóng streaming không được co lại thành cột hẹp."""
        view = self.win._view
        self.win.begin_stream()
        self.pump(10)

        label = view._stream_row._stream_label
        for _ in range(12):
            self.win.append_stream(CHUNK)
            self.pump(3)

        bubble = view._stream_row._bubble
        self.assertGreaterEqual(
            bubble.width(), 200,
            f"bong bóng streaming quá hẹp ({bubble.width()}px)",
        )
        self.assertLessEqual(bubble.width(), view.max_bubble_width() + 2)
        # chiều cao phải hợp lý, không phải một cột 1 từ x cao nghìn pixel
        self.assertLess(bubble.height(), 600)
        self.assertGreater(label._ideal_width(), 100)


class TestBubbleLabelCacheInvalidation(unittest.TestCase):
    """Cache chiều rộng phải được vô hiệu hoá khi nội dung hoặc font đổi."""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([sys.argv[0]])

    def test_ideal_width_updates_when_text_changes(self):
        label = _BubbleLabel("", rich=False)
        label.set_limit_width(400)
        first = label._ideal_width()

        label.setText("Một câu dài hơn nhiều so với nội dung ban đầu của nhãn.")
        second = label._ideal_width()
        self.assertGreater(second, first, "cache chiều rộng không được làm mới")

    def test_height_cache_invalidated_on_text_change(self):
        label = _BubbleLabel("ngắn", rich=False)
        label.set_limit_width(300)
        self.app.processEvents()
        h1 = label.heightForWidth(300)

        label.setText("một nội dung dài hơn hẳn " * 8)
        self.app.processEvents()
        h2 = label.heightForWidth(300)
        self.assertGreater(h2, h1, "cache chiều cao không được làm mới")

    def test_setting_same_text_keeps_cache(self):
        label = _BubbleLabel("giữ nguyên", rich=False)
        label.set_limit_width(300)
        self.app.processEvents()
        label._ideal_width()
        cached = label._ideal
        label.setText("giữ nguyên")
        self.assertEqual(label._ideal, cached)


if __name__ == "__main__":
    unittest.main()
