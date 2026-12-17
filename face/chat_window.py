"""Cửa sổ trò chuyện Cute Compact Pastel của Berry AI.

Tách khỏi cửa sổ nhân vật neon 2D; chỉ hiển thị, gửi sự kiện và thẻ tài liệu.
Không tự gọi LLM, không tạo cửa sổ nhân vật thứ hai, không gửi dữ liệu ra Internet.

Tối ưu hiệu năng PySide6:
- Cập nhật tăng dần (chỉ thêm/sửa bong bóng thay đổi, không dựng lại toàn bộ lịch sử).
- Streaming & trạng thái đang suy nghĩ chỉ cập nhật đúng 1 widget mục tiêu.
- Giữ vị trí cuộn khi người dùng đang đọc tin nhắn cũ; chỉ tự cuộn khi ở gần cuối.
- Phân trang hiển thị lịch sử dài (không xóa dữ liệu SQLite/JSON).
- Phân tích Markdown & code block có bộ nhớ đệm (LRU), cuộn ngang riêng cho code block.
"""

from __future__ import annotations

import html
from datetime import datetime
from typing import Any

from core import config

from PySide6.QtCore import (
    QEasingCurve,
    QEvent,
    QPoint,
    QPropertyAnimation,
    QRect,
    QSize,
    Qt,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import QFont, QFontMetrics
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from face.chat_markdown import ContentBlock, parse_message_blocks
from face.chat_appearance import (
    ChatAppearanceStore,
    ChatBackgroundCanvas,
    normalize_appearance,
)

COLOR_BG_MAIN = "#FFF9F5"
COLOR_BG_CHAT = "#FFFFFF"
COLOR_BUBBLE_BERRY = "#F0E9FF"
COLOR_BUBBLE_USER = "#DFF2FF"
COLOR_ACCENT_PURPLE = "#A78BFA"
COLOR_ACCENT_PINK = "#FFB7C9"
COLOR_ACCENT_MINT = "#A8DCCB"
COLOR_TEXT_PRIMARY = "#393449"
COLOR_TEXT_SECONDARY = "#827B94"
COLOR_BORDER = "#F3DCE8"

STYLE = f"""
QWidget#ChatRoot {{
    background: {COLOR_BG_MAIN};
    color: {COLOR_TEXT_PRIMARY};
    font-family: "Segoe UI", "Inter", sans-serif;
}}
QFrame#HeaderBar {{
    background: {COLOR_BG_CHAT};
    border: 1px solid {COLOR_BORDER};
    border-radius: 14px;
}}
QLabel#Title {{
    color: {COLOR_TEXT_PRIMARY};
    font-weight: 700;
    font-size: 13.5px;
}}
QLabel#StateBadge {{
    background: #EDF9F4;
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid {COLOR_ACCENT_MINT};
    border-radius: 9px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
}}
QLabel#MicBadge {{
    background: {COLOR_BG_MAIN};
    color: {COLOR_TEXT_SECONDARY};
    border: 1px solid {COLOR_BORDER};
    border-radius: 9px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
}}
QFrame#QuickBar {{
    background: transparent;
}}
QPushButton#QuickBtn {{
    background: {COLOR_BG_CHAT};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid {COLOR_BORDER};
    border-radius: 11px;
    padding: 4px 10px;
    font-size: 12px;
    font-weight: 500;
    min-height: 24px;
}}
QPushButton#QuickBtn:hover {{
    background: #F8F4FF;
    border-color: {COLOR_ACCENT_PURPLE};
}}
QPushButton#QuickBtn:checked {{
    background: {COLOR_BUBBLE_BERRY};
    color: {COLOR_TEXT_PRIMARY};
    border: 1.5px solid {COLOR_ACCENT_PURPLE};
    font-weight: 700;
}}
QPushButton#HeaderChipBtn {{
    background: {COLOR_BG_MAIN};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid {COLOR_BORDER};
    border-radius: 10px;
    padding: 3px 8px;
    font-size: 11px;
    font-weight: 500;
}}
QPushButton#HeaderChipBtn:hover {{
    background: {COLOR_BUBBLE_BERRY};
    border-color: {COLOR_ACCENT_PURPLE};
}}
QScrollArea#ChatScroll {{
    background: {COLOR_BG_CHAT};
    border: 1px solid {COLOR_BORDER};
    border-radius: 16px;
}}
QWidget#ChatCanvas {{
    background: transparent;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 8px;
    margin: 6px 2px 6px 0;
}}
QScrollBar::handle:vertical {{
    background: #E2D6F3;
    border-radius: 4px;
    min-height: 28px;
}}
QScrollBar::handle:vertical:hover {{
    background: {COLOR_ACCENT_PURPLE};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
    height: 0px;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 7px;
    margin: 0 4px 2px 4px;
}}
QScrollBar::handle:horizontal {{
    background: #5B5274;
    border-radius: 3px;
    min-width: 24px;
}}
QScrollBar::handle:horizontal:hover {{
    background: {COLOR_ACCENT_PURPLE};
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    background: transparent;
    width: 0px;
}}
QFrame#BerryBubble {{
    background: {COLOR_BUBBLE_BERRY};
    border: 1px solid #E5DAFA;
    border-radius: 16px;
    border-top-left-radius: 6px;
}}
QFrame#BerryBubbleGrouped {{
    background: {COLOR_BUBBLE_BERRY};
    border: 1px solid #E5DAFA;
    border-radius: 16px;
}}
QFrame#UserBubble {{
    background: {COLOR_BUBBLE_USER};
    border: 1px solid #C9E6FA;
    border-radius: 16px;
    border-top-right-radius: 6px;
}}
QFrame#UserBubbleGrouped {{
    background: {COLOR_BUBBLE_USER};
    border: 1px solid #C9E6FA;
    border-radius: 16px;
}}
QFrame#SystemPill {{
    background: {COLOR_BG_MAIN};
    border: 1px solid {COLOR_BORDER};
    border-radius: 12px;
}}
QLabel#BerryAvatar {{
    background: {COLOR_BUBBLE_BERRY};
    border: 1.5px solid {COLOR_ACCENT_PURPLE};
    border-radius: 14px;
    font-size: 13px;
}}
QLabel#SenderName {{
    color: #6B53B8;
    font-size: 14px;
    font-weight: 700;
}}
QLabel#Timestamp {{
    color: {COLOR_TEXT_SECONDARY};
    font-size: 11.5px;
}}
QLabel#BubbleText {{
    color: {COLOR_TEXT_PRIMARY};
    font-size: 15.5px;
    line-height: 1.55;
    background: transparent;
}}
QLabel#SystemText {{
    color: {COLOR_TEXT_PRIMARY};
    font-size: 13.5px;
    background: transparent;
}}
QLabel#EmptyHint {{
    color: {COLOR_TEXT_SECONDARY};
    font-size: 14px;
    padding: 24px 12px;
}}
QFrame#CodeBlockFrame {{
    background: #2B263B;
    border: 1px solid #403857;
    border-radius: 10px;
}}
QLabel#CodeLangLabel {{
    color: #D5C8F5;
    font-family: "Cascadia Code", Consolas, "Courier New", monospace;
    font-size: 11px;
    font-weight: 600;
    background: transparent;
}}
QPushButton#CopyCodeBtn {{
    background: #3D3654;
    color: #F4F0FF;
    border: 1px solid #574D75;
    border-radius: 7px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 500;
}}
QPushButton#CopyCodeBtn:hover {{
    background: {COLOR_ACCENT_PURPLE};
    color: #FFFFFF;
    border-color: {COLOR_ACCENT_PURPLE};
}}
QPlainTextEdit#CodeView {{
    background: #241F33;
    color: #F4F0FF;
    border: none;
    border-bottom-left-radius: 9px;
    border-bottom-right-radius: 9px;
    padding: 6px 8px;
    font-family: "Cascadia Code", Consolas, "Courier New", monospace;
    font-size: 12px;
    selection-background-color: {COLOR_ACCENT_PURPLE};
    selection-color: #FFFFFF;
}}
QPushButton#LoadMoreBtn {{
    background: {COLOR_BG_MAIN};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid {COLOR_BORDER};
    border-radius: 12px;
    padding: 4px 14px;
    font-size: 11.5px;
    font-weight: 600;
}}
QPushButton#LoadMoreBtn:hover {{
    background: {COLOR_BUBBLE_BERRY};
    border-color: {COLOR_ACCENT_PURPLE};
}}
QFrame#DocBar {{
    background: {COLOR_BG_CHAT};
    border: 1px solid {COLOR_ACCENT_PURPLE};
    border-radius: 12px;
}}
QLabel#DocTitle {{
    color: {COLOR_TEXT_PRIMARY};
    font-weight: 600;
    font-size: 12px;
}}
QLabel#DocMeta {{
    color: {COLOR_TEXT_SECONDARY};
    font-size: 11px;
}}
QProgressBar#DocProgress {{
    background: {COLOR_BG_MAIN};
    border: 1px solid {COLOR_BORDER};
    border-radius: 5px;
    height: 7px;
    text-align: center;
}}
QProgressBar#DocProgress::chunk {{
    background: {COLOR_ACCENT_PURPLE};
    border-radius: 4px;
}}
QLineEdit#SearchInput {{
    background: {COLOR_BG_CHAT};
    color: {COLOR_TEXT_PRIMARY};
    border: 1.5px solid {COLOR_BORDER};
    border-radius: 12px;
    padding: 5px 10px;
    font-size: 13px;
}}
QLineEdit#SearchInput:focus {{
    border-color: {COLOR_ACCENT_PURPLE};
}}
QFrame#ComposerBox {{
    background: {COLOR_BG_CHAT};
    border: 1.5px solid {COLOR_BORDER};
    border-radius: 16px;
}}
QFrame#ComposerBox[focused="true"] {{
    border-color: {COLOR_ACCENT_PURPLE};
}}
QPlainTextEdit#ChatInput {{
    background: transparent;
    color: {COLOR_TEXT_PRIMARY};
    border: none;
    padding: 6px 4px;
    font-size: 14.5px;
    selection-background-color: {COLOR_ACCENT_PINK};
    selection-color: {COLOR_TEXT_PRIMARY};
}}
QPushButton {{
    background: {COLOR_BG_CHAT};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid {COLOR_BORDER};
    border-radius: 10px;
    padding: 4px 9px;
    font-size: 12px;
    font-weight: 500;
}}
QPushButton:hover {{
    background: #FAF5FF;
    border-color: {COLOR_ACCENT_PURPLE};
}}
QPushButton:checked {{
    background: {COLOR_BUBBLE_BERRY};
    color: {COLOR_TEXT_PRIMARY};
    border-color: {COLOR_ACCENT_PURPLE};
    font-weight: 600;
}}
QPushButton:disabled {{
    color: #B4ACC4;
    background: #FAF5F8;
    border-color: {COLOR_BORDER};
}}
QPushButton#ControlChip {{
    background: {COLOR_BG_CHAT};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid {COLOR_BORDER};
    border-radius: 10px;
    padding: 3px 8px;
    font-size: 11.5px;
    font-weight: 500;
}}
QPushButton#ControlChip:hover {{
    background: #F6F0FF;
    border-color: {COLOR_ACCENT_PURPLE};
}}
QPushButton#ControlChip:checked {{
    background: {COLOR_BUBBLE_BERRY};
    color: {COLOR_TEXT_PRIMARY};
    border-color: {COLOR_ACCENT_PURPLE};
    font-weight: 600;
}}
QPushButton#StopBtn {{
    background: #FFF3F6;
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid {COLOR_ACCENT_PINK};
    border-radius: 10px;
    padding: 3px 9px;
    font-size: 11.5px;
    font-weight: 600;
}}
QPushButton#StopBtn:hover {{
    background: {COLOR_ACCENT_PINK};
    border-color: #F49BB2;
}}
QPushButton#MicComposerBtn {{
    background: {COLOR_ACCENT_PINK};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid #F6A1B7;
    border-radius: 12px;
    padding: 5px 10px;
    font-size: 12.5px;
    font-weight: 600;
    min-height: 26px;
}}
QPushButton#MicComposerBtn:hover {{
    background: #FFA3BA;
    border-color: #F08DA6;
}}
QPushButton#MicComposerBtn:disabled {{
    background: #FFE2EA;
    color: {COLOR_TEXT_SECONDARY};
    border-color: {COLOR_BORDER};
}}
QPushButton#SendBtn {{
    background: {COLOR_ACCENT_PURPLE};
    color: #FFFFFF;
    border: 1px solid #9576F6;
    border-radius: 12px;
    font-size: 12.5px;
    font-weight: 700;
    padding: 5px 14px;
    min-height: 26px;
}}
QPushButton#SendBtn:hover {{
    background: #9372F8;
    border-color: #825EF5;
}}
QPushButton#IconBtn {{
    background: transparent;
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid transparent;
    border-radius: 10px;
    padding: 4px 7px;
    font-size: 13px;
}}
QPushButton#IconBtn:hover {{
    background: #F6F0FF;
    border-color: {COLOR_BORDER};
}}
QPushButton#HeaderIconBtn {{
    background: {COLOR_BG_MAIN};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid {COLOR_BORDER};
    border-radius: 9px;
    padding: 3px 8px;
    font-size: 13px;
    font-weight: 700;
    min-width: 20px;
}}
QPushButton#HeaderIconBtn:hover {{
    background: {COLOR_BUBBLE_BERRY};
    border-color: {COLOR_ACCENT_PURPLE};
}}
QLabel#Status {{
    color: {COLOR_TEXT_SECONDARY};
    font-size: 11px;
    padding-left: 4px;
}}
"""


class _FlowLayout(QLayout):
    """Layout xuống dòng: giữ nguyên chiều rộng tự nhiên của từng nút, không cắt chữ."""

    def __init__(self, parent: QWidget | None = None, spacing: int = 5) -> None:
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self._spacing = spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item) -> None:  # noqa: N802 - Qt API
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):  # noqa: N802 - Qt API
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int):  # noqa: N802 - Qt API
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def expandingDirections(self):  # noqa: N802 - Qt API
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt API
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt API
        return self._do_layout(QRect(0, 0, width, 0), apply=False)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802 - Qt API
        super().setGeometry(rect)
        self._do_layout(rect, apply=True)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802 - Qt API
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        return size + QSize(
            margins.left() + margins.right(), margins.top() + margins.bottom()
        )

    def _do_layout(self, rect: QRect, *, apply: bool) -> int:
        margins = self.contentsMargins()
        area = rect.adjusted(margins.left(), margins.top(), -margins.right(), -margins.bottom())
        x, y, line_height = area.x(), area.y(), 0
        for item in self._items:
            widget = item.widget()
            if widget is not None and widget.isHidden():
                continue
            hint = item.sizeHint()
            next_x = x + hint.width() + self._spacing
            if next_x - self._spacing > area.right() + 1 and line_height > 0:
                x = area.x()
                y = y + line_height + self._spacing
                next_x = x + hint.width() + self._spacing
                line_height = 0
            if apply:
                item.setGeometry(QRect(QPoint(x, y), hint))
            x = next_x
            line_height = max(line_height, hint.height())
        return y + line_height - rect.y() + margins.bottom()


class _ChatInput(QPlainTextEdit):
    """Ô nhập đa dòng gọn nhẹ: Enter gửi tin, Shift+Enter xuống dòng."""

    submit_requested = Signal()
    focus_changed = Signal(bool)

    MIN_HEIGHT = 34
    MAX_HEIGHT = 88

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ChatInput")
        self.setPlaceholderText("Nhắn cho Berry...")
        self.setFixedHeight(self.MIN_HEIGHT)
        self.setTabChangesFocus(True)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.textChanged.connect(self._adjust_height)

    def _adjust_height(self) -> None:
        doc = self.document()
        doc.setTextWidth(max(120.0, float(self.viewport().width())))
        line_count = max(1, int(doc.lineCount()))
        fm = QFontMetrics(self.font())
        desired = line_count * (fm.lineSpacing() + 1) + 14
        clamped = max(self.MIN_HEIGHT, min(self.MAX_HEIGHT, desired))
        if self.height() != clamped:
            self.setFixedHeight(clamped)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._adjust_height()

    def focusInEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().focusInEvent(event)
        self.focus_changed.emit(True)

    def focusOutEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().focusOutEvent(event)
        self.focus_changed.emit(False)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                super().keyPressEvent(event)
                return
            self.submit_requested.emit()
            return
        super().keyPressEvent(event)

    def text(self) -> str:
        return self.toPlainText()

    def setText(self, value: str) -> None:  # noqa: N802 - Qt API
        self.setPlainText(str(value or ""))


def _format_time(stamp: str | None = None) -> str:
    if stamp:
        try:
            dt = datetime.fromisoformat(str(stamp))
            return dt.strftime("%H:%M")
        except Exception:
            pass
    return datetime.now().strftime("%H:%M")


def render_document_card_html(rec: Any) -> str:
    """Dựng thẻ tóm tắt tài liệu phong cách Pastel trực tiếp trong khung chat."""
    doc_id = html.escape(str(getattr(rec, "doc_id", "")))
    name = html.escape(str(getattr(rec, "name", "Tài liệu")))
    fmt = html.escape(str(getattr(rec, "fmt", "")))
    size = html.escape(str(getattr(rec, "size_label", "")))
    status = html.escape(str(getattr(rec, "status_label", "")))
    pages = getattr(rec, "page_count", None)
    pages_done = getattr(rec, "pages_processed", 0)
    sections = getattr(rec, "section_count", 0)
    scope = str(getattr(rec, "processed_scope", "") or "")
    meta_parts = [p for p in (fmt, size) if p]
    if pages:
        meta_parts.append(f"{pages_done or pages}/{pages} trang")
    elif sections:
        meta_parts.append(f"{sections} đoạn")
    if scope:
        meta_parts.append(scope)
    meta_line = " • ".join(meta_parts)

    summary = getattr(rec, "summary", None)
    body_blocks: list[str] = []

    if summary is not None:
        if summary.partial_note:
            body_blocks.append(
                '<div style="background:#FFF3DB;border-radius:8px;padding:6px 8px;'
                f'margin:6px 0;font-size:11.5px;color:{COLOR_TEXT_PRIMARY};">⚠️ {html.escape(summary.partial_note)}</div>'
            )
        if summary.main_content:
            body_blocks.append(
                '<div style="margin:6px 0;"><b>📝 NỘI DUNG CHÍNH</b>'
                f'<div style="margin-top:3px;color:{COLOR_TEXT_PRIMARY};">{html.escape(summary.main_content)}</div></div>'
            )
        if summary.key_points:
            items = "".join(
                f"<li style='margin:2px 0;'>{html.escape(pt)}</li>"
                for pt in summary.key_points
            )
            body_blocks.append(
                '<div style="margin:6px 0;"><b>⭐ CÁC Ý QUAN TRỌNG</b>'
                f'<ol style="margin:3px 0 0 18px;padding:0;">{items}</ol></div>'
            )
        if summary.metrics:
            items = "".join(
                f"<li style='margin:2px 0;'>{html.escape(m)}</li>"
                for m in summary.metrics
            )
            body_blocks.append(
                '<div style="margin:6px 0;"><b>📊 SỐ LIỆU ĐÁNG CHÚ Ý</b>'
                f'<ul style="margin:3px 0 0 18px;padding:0;">{items}</ul></div>'
            )
        if summary.tasks_deadlines:
            items = "".join(
                f"<li style='margin:2px 0;'>{html.escape(t)}</li>"
                for t in summary.tasks_deadlines
            )
            body_blocks.append(
                '<div style="margin:6px 0;"><b>📅 CÔNG VIỆC / THỜI HẠN</b>'
                f'<ul style="margin:3px 0 0 18px;padding:0;">{items}</ul></div>'
            )
        if summary.notable_issues:
            items = "".join(
                f"<li style='margin:2px 0;'>{html.escape(i)}</li>"
                for i in summary.notable_issues
            )
            body_blocks.append(
                '<div style="margin:6px 0;"><b>⚠️ ĐIỂM CẦN CHÚ Ý</b>'
                f'<ul style="margin:3px 0 0 18px;padding:0;">{items}</ul></div>'
            )
        if summary.sources:
            src_str = ", ".join(html.escape(s) for s in summary.sources)
            body_blocks.append(
                f'<div style="margin:6px 0;font-size:11.5px;color:{COLOR_TEXT_SECONDARY};">'
                f'<b>📍 NGUỒN:</b> {src_str}</div>'
            )
    elif getattr(rec, "error", ""):
        body_blocks.append(
            f'<div style="color:#B04A6E;margin:6px 0;">{html.escape(rec.error)}</div>'
        )

    actions_html = (
        f'<div style="margin-top:8px;padding-top:6px;border-top:1px solid {COLOR_BORDER};">'
        f'<a href="doc:view:{doc_id}" style="color:#6D4AE2;text-decoration:none;font-weight:600;">[👁 Mở nội dung]</a>'
        "&nbsp;&nbsp;"
        f'<a href="doc:ask:{doc_id}" style="color:#C94B78;text-decoration:none;font-weight:600;">[💬 Tiếp tục hỏi đáp]</a>'
        "&nbsp;&nbsp;"
        f'<a href="doc:delete:{doc_id}" style="color:{COLOR_TEXT_SECONDARY};text-decoration:none;">[✕ Gỡ tài liệu]</a>'
        "</div>"
    )

    return (
        f'<div style="background:{COLOR_BG_MAIN};border:1.5px solid {COLOR_ACCENT_PINK};border-radius:14px;'
        f'padding:10px 12px;margin:4px 0;color:{COLOR_TEXT_PRIMARY};">'
        f'<div style="border-bottom:1px solid {COLOR_BORDER};padding-bottom:6px;margin-bottom:6px;">'
        f'<div style="font-weight:700;font-size:13px;color:{COLOR_TEXT_PRIMARY};">📄 {name}</div>'
        f'<div style="font-size:11px;color:{COLOR_TEXT_SECONDARY};margin-top:2px;">{meta_line} • '
        f'<span style="background:#EDF9F4;color:{COLOR_TEXT_PRIMARY};padding:1px 6px;border-radius:6px;">Trạng thái: {status}</span></div>'
        "</div>"
        f"{''.join(body_blocks)}"
        f"{actions_html}"
        "</div>"
    )


class _CodeBlockWidget(QFrame):
    """Khối mã nguồn riêng biệt: monospace, cuộn ngang mượt và nút sao chép."""

    def __init__(self, code: str, language: str = "code", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("CodeBlockFrame")
        self._raw_code = code

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        bar = QHBoxLayout()
        bar.setContentsMargins(10, 5, 8, 5)
        bar.setSpacing(6)

        lang_label = QLabel(language or "code")
        lang_label.setObjectName("CodeLangLabel")
        bar.addWidget(lang_label)
        bar.addStretch(1)

        self._copy_btn = QPushButton("📋 Sao chép")
        self._copy_btn.setObjectName("CopyCodeBtn")
        self._copy_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._copy_btn.clicked.connect(self._copy_to_clipboard)
        bar.addWidget(self._copy_btn)
        layout.addLayout(bar)

        self._editor = QPlainTextEdit()
        self._editor.setObjectName("CodeView")
        self._editor.setReadOnly(True)
        self._editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self._editor.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._editor.setPlainText(code)

        lines = max(1, code.count("\n") + 1)
        visible_lines = min(lines, 18)
        fm = QFontMetrics(self._editor.font())
        line_h = max(16, fm.lineSpacing())
        has_long_line = any(len(ln) > 54 for ln in code.splitlines())
        extra_h = 26 if has_long_line else 18
        self._editor.setFixedHeight(visible_lines * line_h + extra_h)
        self._editor.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
            if lines > 18
            else Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        layout.addWidget(self._editor)

    def _copy_to_clipboard(self) -> None:
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self._raw_code)
        self._copy_btn.setText("✓ Đã chép")
        QTimer.singleShot(1400, self, self._reset_copy_label)

    def _reset_copy_label(self) -> None:
        self._copy_btn.setText("📋 Sao chép")


class _BubbleLabel(QLabel):
    """Nhãn nội dung bong bóng báo sizeHint đúng theo chiều rộng thật của chữ.

    ``QLabel`` với rich text + wordWrap báo sizeHint hẹp hơn rất nhiều so với nội
    dung thực tế (chữ cần 212 px nhưng chỉ báo 118 px), khiến bong bóng bị bóp nhỏ
    và câu ngắn bị xuống dòng không cần thiết.

    Chiều rộng lý tưởng được cache nhưng phải được vô hiệu hoá mỗi khi nội dung
    hoặc font thay đổi — nếu không bong bóng đang stream sẽ giữ mãi chiều rộng
    đo từ nội dung ban đầu (placeholder).
    """

    def __init__(self, text: str, *, rich: bool = True, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setObjectName("BubbleText")
        self.setTextFormat(Qt.TextFormat.RichText if rich else Qt.TextFormat.PlainText)
        self.setWordWrap(True)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._limit_width = 320
        self._ideal = -1
        # Cache chiều cao theo bề rộng. Qt hỏi heightForWidth nhiều lần (đo được
        # 5 lần, 2 bề rộng khác nhau) trong *cùng* một chu kỳ layout sau mỗi lần
        # đổi chữ; cache theo bề rộng nên chỉ reflow 1 lần cho mỗi bề rộng.
        self._hfw_cache: dict[int, int] = {}

    def _invalidate(self) -> None:
        self._ideal = -1
        if self._hfw_cache:
            self._hfw_cache.clear()

    def set_limit_width(self, width: int) -> None:
        width = max(120, int(width))
        if width != self._limit_width:
            self._limit_width = width
            self._invalidate()
            self.updateGeometry()

    def setText(self, text: str) -> None:  # noqa: N802 - Qt API
        if text == self.text():
            return
        self._invalidate()
        super().setText(text)

    def setPlainText(self, text: str) -> None:  # noqa: N802 - Qt API
        self._invalidate()
        super().setPlainText(text)

    def setFont(self, font) -> None:  # noqa: N802 - Qt API
        self._invalidate()
        super().setFont(font)

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt API
        width = int(width)
        cached = self._hfw_cache.get(width)
        if cached is not None:
            return cached
        height = super().heightForWidth(width)
        if height >= 0:
            self._hfw_cache[width] = height
        return height

    def _ideal_width(self) -> int:
        """Chiều rộng lý tưởng của nội dung, dừng ngay khi đã vượt ``_limit_width``.

        Đoạn đang stream có thể dài hàng nghìn ký tự, nhưng ``sizeHint`` chỉ dùng
        ``min(ideal, _limit_width)``. Đo hết cả đoạn chỉ để lấy một con số chắc chắn
        bị cắt là việc thừa (đo được ~31 ms ở 2.300 ký tự). Vì vậy ta đo từng
        dòng, cắt thành từng khúc và thoát sớm khi đã vượt giới hạn.

        Với nội dung ngắn (chưa vượt giới hạn) kết quả giống hệt cách cũ.
        """
        if self._ideal < 0:
            fm = QFontMetrics(self.font())
            widest = 0
            step = 64
            for line in self.text().split("\n"):
                if len(line) <= step:
                    adv = fm.horizontalAdvance(line)
                    if adv > widest:
                        widest = adv
                    if widest >= self._limit_width:
                        break
                    continue
                for i in range(0, len(line), step):
                    adv = fm.horizontalAdvance(line[i : i + step])
                    if adv > widest:
                        widest = adv
                    if widest >= self._limit_width:
                        break
                if widest >= self._limit_width:
                    break
            self._ideal = widest + 2
        return self._ideal

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        width = min(self._ideal_width(), self._limit_width)
        return QSize(width, self.heightForWidth(width))

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API
        fm = QFontMetrics(self.font())
        return QSize(min(fm.height(), self._limit_width), fm.height())


class _MessageRowWidget(QWidget):
    """Một dòng tin nhắn (Berry, người dùng hoặc thông báo hệ thống)."""

    def __init__(
        self,
        role: str,
        content: str,
        ts: str,
        *,
        grouped: bool = False,
        max_bubble_width: int = 340,
        streaming: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.role = role
        self._plain_text = content
        self._grouped = grouped
        self._streaming = streaming
        self._stream_label: QLabel | None = None
        self._bubble: QFrame | None = None
        self._has_code_block = False

        outer = QHBoxLayout(self)
        top_margin = 3 if grouped else 10
        outer.setContentsMargins(6, top_margin, 6, 1)
        outer.setSpacing(7)

        if role == "system":
            outer.addStretch(1)
            pill = QFrame()
            pill.setObjectName("SystemPill")
            pill_layout = QHBoxLayout(pill)
            pill_layout.setContentsMargins(11, 5, 11, 5)
            lbl = QLabel(f"✨ {html.escape(content).replace(chr(10), '<br>')}")
            lbl.setObjectName("SystemText")
            lbl.setTextFormat(Qt.TextFormat.RichText)
            lbl.setWordWrap(True)
            lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            pill_layout.addWidget(lbl)
            pill.setMaximumWidth(max(220, int(max_bubble_width * 1.15)))
            self._bubble = pill
            outer.addWidget(pill)
            outer.addStretch(1)
            return

        if role == "user":
            outer.addStretch(1)
            bubble = QFrame()
            bubble.setObjectName("UserBubbleGrouped" if grouped else "UserBubble")
            bubble.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Minimum)
            self._bubble = bubble
            self._populate_bubble(bubble, content, ts, is_berry=False, grouped=grouped, streaming=False)
            outer.addWidget(bubble)
        else:
            if not grouped:
                avatar = QLabel("🍓")
                avatar.setObjectName("BerryAvatar")
                avatar.setFixedSize(28, 28)
                avatar.setAlignment(Qt.AlignmentFlag.AlignCenter)
                outer.addWidget(avatar, 0, Qt.AlignmentFlag.AlignTop)
            else:
                spacer = QWidget()
                spacer.setFixedWidth(28)
                outer.addWidget(spacer, 0, Qt.AlignmentFlag.AlignTop)

            bubble = QFrame()
            bubble.setObjectName("BerryBubbleGrouped" if grouped else "BerryBubble")
            bubble.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Minimum)
            self._bubble = bubble
            self._populate_bubble(bubble, content, ts, is_berry=True, grouped=grouped, streaming=streaming)
            outer.addWidget(bubble)
            outer.addStretch(1)

        self.set_max_bubble_width(max_bubble_width)

    def _populate_bubble(
        self,
        bubble: QFrame,
        content: str,
        ts: str,
        *,
        is_berry: bool,
        grouped: bool,
        streaming: bool,
    ) -> None:
        layout = QVBoxLayout(bubble)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(5)

        if is_berry and not grouped:
            # Avatar 🍓 đã nằm ngay cạnh bong bóng nên không lặp lại chữ "Berry" ở đây;
            # chỉ giữ mốc thời gian để bong bóng gọn và không bị trùng nhãn.
            if ts:
                meta = QHBoxLayout()
                meta.setContentsMargins(0, 0, 0, 0)
                meta.setSpacing(6)
                ts_lbl = QLabel(ts)
                ts_lbl.setObjectName("Timestamp")
                meta.addWidget(ts_lbl)
                meta.addStretch(1)
                layout.addLayout(meta)

        if streaming:
            lbl = _BubbleLabel(content or "• • •", rich=False)
            layout.addWidget(lbl)
            self._stream_label = lbl
        else:
            blocks: tuple[ContentBlock, ...] = parse_message_blocks(content)
            for block in blocks:
                if block.kind == "code":
                    self._has_code_block = True
                    code_w = _CodeBlockWidget(block.content, block.language, bubble)
                    layout.addWidget(code_w)
                else:
                    lbl = _BubbleLabel(block.content, rich=True)
                    lbl.setOpenExternalLinks(False)
                    layout.addWidget(lbl)

        if not is_berry and ts:
            ts_row = QHBoxLayout()
            ts_row.setContentsMargins(0, 0, 0, 0)
            ts_row.addStretch(1)
            ts_lbl = QLabel(ts)
            ts_lbl.setObjectName("Timestamp")
            ts_row.addWidget(ts_lbl)
            layout.addLayout(ts_row)
        elif is_berry and grouped and ts:
            ts_row = QHBoxLayout()
            ts_row.setContentsMargins(0, 0, 0, 0)
            ts_row.addStretch(1)
            ts_lbl = QLabel(ts)
            ts_lbl.setObjectName("Timestamp")
            ts_row.addWidget(ts_lbl)
            layout.addLayout(ts_row)

    def update_stream_text(self, text: str) -> None:
        """Cập nhật nhanh nội dung đang stream mà không dựng lại layout lịch sử."""
        self._plain_text = text
        if self._stream_label is not None:
            self._stream_label.setText(text if text else "• • •")

    def set_max_bubble_width(self, width: int) -> None:
        if self._bubble is None:
            return
        w = max(180, int(width))
        self._bubble.setMaximumWidth(w)
        # Nội dung chữ chỉ được rộng bằng lòng bong bóng (trừ padding 12px mỗi bên)
        for lbl in self._bubble.findChildren(_BubbleLabel):
            lbl.set_limit_width(w - 26)
        if self._has_code_block:
            # Code block tự cuộn ngang bên trong nên không cần ép bong bóng phải rộng:
            # minimum width lớn sẽ đội minimumSizeHint của khung chat và làm cửa sổ
            # phình ra ngoài kích thước compact.
            self._bubble.setMinimumWidth(min(w, 240))

    def plain_text(self) -> str:
        return self._plain_text


class _ThinkingRowWidget(QWidget):
    """Bong bóng nhỏ hiển thị trạng thái Berry đang suy nghĩ (tái sử dụng)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(6, 10, 6, 2)
        outer.setSpacing(7)

        avatar = QLabel("🍓")
        avatar.setObjectName("BerryAvatar")
        avatar.setFixedSize(28, 28)
        avatar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        outer.addWidget(avatar, 0, Qt.AlignmentFlag.AlignTop)

        bubble = QFrame()
        bubble.setObjectName("BerryBubble")
        bubble.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Minimum)
        b_layout = QHBoxLayout(bubble)
        b_layout.setContentsMargins(12, 8, 12, 8)
        self._dots_label = QLabel("•")
        self._dots_label.setStyleSheet(
            f"color:{COLOR_ACCENT_PURPLE};font-weight:700;font-size:14px;background:transparent;"
        )
        b_layout.addWidget(self._dots_label)
        outer.addWidget(bubble)
        outer.addStretch(1)

    def set_phase(self, phase: int) -> None:
        self._dots_label.setText(" ".join(["•"] * ((phase % 3) + 1)))


class _HtmlCardWidget(QTextBrowser):
    """Thẻ tài liệu / danh sách tài liệu tương tác gọn nhẹ nằm trong luồng chat."""

    def __init__(self, card_html: str, anchor_callback, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setOpenExternalLinks(False)
        self.setOpenLinks(False)
        self.setReadOnly(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setStyleSheet("background:transparent;border:none;")
        self.anchorClicked.connect(anchor_callback)
        self.setHtml(card_html)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._sync_height()

    def _sync_height(self) -> None:
        w = max(240, self.viewport().width() or self.width() or 320)
        doc = self.document()
        doc.setTextWidth(float(w))
        h = int(doc.size().height()) + 8
        self.setFixedHeight(max(44, h))

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._sync_height()


class _ChatMessageList(QScrollArea):
    """Khung cuộn hội thoại tối ưu hiệu năng, tương thích ``toPlainText()``."""

    load_more_requested = Signal()

    def __init__(self, anchor_callback, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ChatScroll")
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._anchor_callback = anchor_callback

        self._canvas = QWidget()
        self._canvas.setObjectName("ChatCanvas")
        self._layout = QVBoxLayout(self._canvas)
        self._layout.setContentsMargins(8, 10, 8, 10)
        self._layout.setSpacing(2)

        self._load_more_btn = QPushButton("⬆ Tải thêm tin nhắn cũ")
        self._load_more_btn.setObjectName("LoadMoreBtn")
        self._load_more_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._load_more_btn.clicked.connect(self.load_more_requested.emit)
        self._load_more_btn.hide()
        self._layout.addWidget(self._load_more_btn, 0, Qt.AlignmentFlag.AlignHCenter)

        self._empty_label = QLabel(
            "🍓 Chào bạn! Nhắn tin hoặc nhấn 📎 để gửi tài liệu cho Berry nhé."
        )
        self._empty_label.setObjectName("EmptyHint")
        self._empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_label.setWordWrap(True)
        self._layout.addWidget(self._empty_label)

        self._msg_container = QWidget()
        self._msg_layout = QVBoxLayout(self._msg_container)
        self._msg_layout.setContentsMargins(0, 0, 0, 0)
        self._msg_layout.setSpacing(0)
        self._layout.addWidget(self._msg_container)

        self._cards_container = QWidget()
        self._cards_layout = QVBoxLayout(self._cards_container)
        self._cards_layout.setContentsMargins(4, 4, 4, 4)
        self._cards_layout.setSpacing(6)
        self._layout.addWidget(self._cards_container)

        self._live_container = QWidget()
        self._live_layout = QVBoxLayout(self._live_container)
        self._live_layout.setContentsMargins(0, 0, 0, 0)
        self._live_layout.setSpacing(0)
        self._layout.addWidget(self._live_container)

        self._thinking_row = _ThinkingRowWidget()
        self._thinking_row.hide()
        self._layout.addWidget(self._thinking_row)

        self._layout.addStretch(1)
        self.setWidget(self._canvas)

        # Lớp nền (hình nền + hiệu ứng) nằm dưới các bong bóng chat, phủ kín
        # khung nhìn. QScrollArea chỉ di chuyển widget nội dung nên nền đứng yên.
        self._bg = ChatBackgroundCanvas(self.viewport())
        self._bg.set_corner_radius(15)
        self._bg.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._bg.stackUnder(self._canvas)
        self._bg.setGeometry(self.viewport().rect())
        self.viewport().installEventFilter(self)

        self._message_rows: list[_MessageRowWidget] = []
        self._card_widgets: list[_HtmlCardWidget] = []
        self._stream_row: _MessageRowWidget | None = None
        self._transient_row: _MessageRowWidget | None = None
        self._active_anims: list[QPropertyAnimation] = []

        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.setInterval(40)
        self._resize_timer.timeout.connect(self._apply_bubble_widths)

        # Bám đáy: cuộn lại mỗi khi phạm vi thanh cuộn đổi (sau khi layout xong).
        # Không dùng timer nên không có timer tồn đọng khi stream kết thúc.
        self._stick_to_bottom = True
        self._follow_user_scroll = True
        self.verticalScrollBar().rangeChanged.connect(self._on_range_changed)
        self.verticalScrollBar().valueChanged.connect(self._on_user_scrolled)

    def max_bubble_width(self) -> int:
        vp_w = self.viewport().width() or 420
        return max(220, int(vp_w * 0.72))

    def set_appearance(self, values: dict) -> None:
        """Áp dụng hình nền/hiệu ứng mà không dựng lại danh sách tin nhắn."""
        self._bg.set_appearance(values)

    def background_missing(self) -> bool:
        return self._bg.background_missing()

    def shutdown_appearance(self) -> None:
        self._bg.shutdown()

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt API
        if obj is self.viewport() and event.type() == QEvent.Type.Resize:
            self._bg.setGeometry(self.viewport().rect())
        return super().eventFilter(obj, event)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        if getattr(self, "_bg", None) is not None:
            self._bg.setGeometry(self.viewport().rect())
        self._resize_timer.start()

    def _apply_bubble_widths(self) -> None:
        max_w = self.max_bubble_width()
        for row in self._message_rows:
            row.set_max_bubble_width(max_w)
        if self._stream_row is not None:
            self._stream_row.set_max_bubble_width(max_w)
        if self._transient_row is not None:
            self._transient_row.set_max_bubble_width(max_w)

    def is_near_bottom(self, threshold: int = 56) -> bool:
        bar = self.verticalScrollBar()
        return (bar.maximum() - bar.value()) <= threshold

    def scroll_to_bottom(self) -> None:
        bar = self.verticalScrollBar()
        bar.setValue(bar.maximum())

    def schedule_scroll_bottom(self, enable: bool = True) -> None:
        """Giữ khung chat bám đáy sau khi layout cập nhật chiều cao nội dung.

        ``QTimer.singleShot(0, ...)`` chạy trước khi layout mới được áp dụng nên
        ``QScrollBar.maximum()`` vẫn là giá trị cũ — lệnh cuộn vì thế bị mất.

        Cách làm ở đây: bật cờ "bám đáy" và cuộn ngay khi phạm vi thanh cuộn
        thực sự thay đổi (``rangeChanged`` phát ra sau khi layout xong).
        ``enable=False`` sẽ tắt cờ để người dùng đang đọc tin cũ không bị kéo xuống.
        """
        self._stick_to_bottom = bool(enable)
        if not enable:
            return
        # Nếu phạm vi đã đúng (nội dung không đổi chiều cao), cuộn luôn.
        bar = self.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _on_range_changed(self, _minimum: int, maximum: int) -> None:
        """Layout vừa đổi chiều cao: bám đáy bằng giá trị maximum mới."""
        if not self._stick_to_bottom:
            return
        bar = self.verticalScrollBar()
        if bar.value() != maximum:
            bar.setValue(maximum)

    def _on_user_scrolled(self, value: int) -> None:
        """Người dùng tự cuộn: rời đáy thì ngừng bám, về đáy thì bật lại."""
        if not self._follow_user_scroll:
            return
        bar = self.verticalScrollBar()
        self._stick_to_bottom = (bar.maximum() - value) <= 56

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt API
        # Cuộn chuột lên là ý định đọc tin cũ -> tạm ngừng bám đáy ngay lập tức,
        # trước khi giá trị thanh cuộn kịp đổi (tránh bị kéo xuống lại).
        if event.angleDelta().y() > 0:
            self._stick_to_bottom = False
        super().wheelEvent(event)

    def set_follow_user_scroll(self, enabled: bool) -> None:
        """Bật/tắt việc theo dõi thao tác cuộn của người dùng (test dùng)."""
        self._follow_user_scroll = bool(enabled)

    def is_sticking_to_bottom(self) -> bool:
        return self._stick_to_bottom

    def set_load_more_visible(self, visible: bool, remaining: int = 0) -> None:
        if visible and remaining > 0:
            self._load_more_btn.setText(f"⬆ Tải thêm tin nhắn cũ (còn {remaining})")
            self._load_more_btn.show()
        else:
            self._load_more_btn.hide()

    def set_empty_state(self, visible: bool, text: str | None = None) -> None:
        if text is not None:
            self._empty_label.setText(text)
        self._empty_label.setVisible(visible)

    def clear_messages(self) -> None:
        for row in self._message_rows:
            self._msg_layout.removeWidget(row)
            row.deleteLater()
        self._message_rows.clear()

    def remove_leading_rows(self, count: int) -> None:
        """Gỡ ``count`` hàng tin nhắn cũ nhất ở đầu danh sách (cập nhật cửa sổ trượt O(count))."""
        n = min(max(0, int(count)), len(self._message_rows))
        if n <= 0:
            return
        for row in self._message_rows[:n]:
            self._msg_layout.removeWidget(row)
            row.hide()
            row.deleteLater()
        del self._message_rows[:n]

    def append_message_row(
        self,
        role: str,
        content: str,
        ts: str,
        *,
        grouped: bool = False,
        animate: bool = False,
    ) -> _MessageRowWidget:
        row = _MessageRowWidget(
            role,
            content,
            ts,
            grouped=grouped,
            max_bubble_width=self.max_bubble_width(),
        )
        self._msg_layout.addWidget(row)
        self._message_rows.append(row)
        if animate and self.isVisible():
            self._fade_in(row)
        return row

    def append_card(self, card_html: str, max_cards: int = 16) -> None:
        card = _HtmlCardWidget(card_html, self._anchor_callback)
        self._cards_layout.addWidget(card)
        self._card_widgets.append(card)
        while len(self._card_widgets) > max_cards:
            old = self._card_widgets.pop(0)
            self._cards_layout.removeWidget(old)
            old.deleteLater()

    def set_cards_visible(self, visible: bool) -> None:
        self._cards_container.setVisible(visible)

    def show_stream_row(self, text: str, ts: str, *, grouped: bool = False) -> None:
        if self._stream_row is None:
            self._stream_row = _MessageRowWidget(
                "assistant",
                text,
                ts,
                grouped=grouped,
                max_bubble_width=self.max_bubble_width(),
                streaming=True,
            )
            self._live_layout.addWidget(self._stream_row)
            if self.isVisible():
                self._fade_in(self._stream_row)
        else:
            self._stream_row.update_stream_text(text)

    def clear_stream_row(self) -> None:
        if self._stream_row is not None:
            self._live_layout.removeWidget(self._stream_row)
            self._stream_row.deleteLater()
            self._stream_row = None

    def show_transient_row(self, text: str, ts: str) -> None:
        self.clear_transient_row()
        self._transient_row = _MessageRowWidget(
            "assistant",
            text,
            ts,
            grouped=False,
            max_bubble_width=self.max_bubble_width(),
        )
        self._live_layout.addWidget(self._transient_row)

    def clear_transient_row(self) -> None:
        if self._transient_row is not None:
            self._live_layout.removeWidget(self._transient_row)
            self._transient_row.deleteLater()
            self._transient_row = None

    def set_thinking_visible(self, visible: bool, phase: int = 0) -> None:
        self._thinking_row.set_phase(phase)
        self._thinking_row.setVisible(visible)

    def update_thinking_phase(self, phase: int) -> None:
        self._thinking_row.set_phase(phase)

    def _fade_in(self, widget: QWidget) -> None:
        """Hiệu ứng hiện nhẹ 150ms cho tin nhắn mới; tự gỡ effect khi xong."""
        effect = QGraphicsOpacityEffect(widget)
        effect.setOpacity(0.0)
        widget.setGraphicsEffect(effect)
        anim = QPropertyAnimation(effect, b"opacity", widget)
        anim.setDuration(150)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        def _cleanup() -> None:
            if anim in self._active_anims:
                self._active_anims.remove(anim)
            try:
                widget.setGraphicsEffect(None)
            except RuntimeError:
                pass

        anim.finished.connect(_cleanup)
        self._active_anims.append(anim)
        anim.start()

    def toPlainText(self) -> str:  # noqa: N802 - tương thích QTextBrowser/tests cũ
        chunks: list[str] = []
        for row in self._message_rows:
            chunks.append(row.plain_text())
        if self._cards_container.isVisible():
            for card in self._card_widgets:
                chunks.append(card.toPlainText())
        if self._transient_row is not None:
            chunks.append(self._transient_row.plain_text())
        if self._stream_row is not None:
            chunks.append(self._stream_row.plain_text())
        return "\n".join(c for c in chunks if c)


class ChatWindow(QWidget):
    """Cửa sổ chat Cute Compact Pastel: gọn nhẹ, mượt mà, đủ tác vụ nhanh."""

    submitted = Signal(str)
    mic_requested = Signal()
    hands_free_toggled = Signal(bool)
    mic_enabled_toggled = Signal()
    stt_test_requested = Signal()
    enroll_owner_requested = Signal()
    stop_requested = Signal()
    voice_toggled = Signal(bool)
    quiet_toggled = Signal(bool)
    expanded_changed = Signal(bool)
    closed = Signal()
    typing = Signal()

    appearance_changed = Signal(dict)

    attach_requested = Signal()
    doc_read_requested = Signal(str)
    doc_view_requested = Signal(str)
    doc_summary_requested = Signal(str)
    doc_ask_requested = Signal(str)
    doc_cancel_requested = Signal()
    doc_delete_requested = Signal(str)
    quick_action = Signal(str)

    COMPACT_SIZE = (470, 620)
    EXPANDED_SIZE = (860, 730)
    PAGE_STEP = 30

    def set_character_name(self, name: str) -> None:
        clean = (name or "Berry").strip() or "Berry"
        self.setWindowTitle(f"{clean} — Người bạn AI")

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ChatRoot")
        self.setStyleSheet(STYLE)
        self.set_character_name(config.get_communication_settings().char_name)
        self.setWindowFlags(Qt.WindowType.Window)
        self.resize(*self.COMPACT_SIZE)
        self.setMinimumSize(390, 460)

        self._history: list[dict] = []
        self._rendered_keys: list[tuple[str, str, str]] = []
        self._rendered_query: str = ""
        self._visible_limit: int = self.PAGE_STEP
        self._cards_html: list[str] = []
        self._expanded = False
        self._voice = True
        self._quiet = False
        self._allow_close = False
        self._status = ""
        self._thinking = False
        self._dot_phase = 0
        self._pending_doc_id: str | None = None
        self._active_quick_key: str = "chat"

        self._appearance_panel: Any = None
        self._appearance_store = ChatAppearanceStore()
        self._appearance_values, self._appearance_notice = self._appearance_store.load()

        self._stream_text = ""
        self._streaming = False
        self._stream_dom_ready = False
        self._stream_turn_index: int | None = None

        self._think_timer = QTimer(self)
        self._think_timer.setInterval(420)
        self._think_timer.timeout.connect(self._tick_thinking)

        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(150)
        self._search_timer.timeout.connect(self._on_search_debounced)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(6)

        header_frame = QFrame()
        header_frame.setObjectName("HeaderBar")
        # Hai hàng: hàng trên là danh tính/trạng thái, hàng dưới là các nút hành động.
        # Ở bề ngang compact (~470 px) một hàng duy nhất sẽ bị cắt mất chữ tiếng Việt.
        header_stack = QVBoxLayout(header_frame)
        header_stack.setContentsMargins(10, 5, 8, 5)
        header_stack.setSpacing(3)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)

        title = QLabel("🍓 Berry")
        title.setObjectName("Title")
        title.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        header.addWidget(title)

        self._state_badge = QLabel("● Sẵn sàng")
        self._state_badge.setObjectName("StateBadge")
        header.addWidget(self._state_badge)

        self._mic_badge = QLabel("🔇 Mic: Tắt")
        self._mic_badge.setObjectName("MicBadge")
        header.addWidget(self._mic_badge)
        header.addStretch(1)
        header_stack.addLayout(header)

        header_actions = QHBoxLayout()
        header_actions.setContentsMargins(0, 0, 0, 0)
        header_actions.setSpacing(6)

        self._owner_btn = QPushButton("👤 Giọng chủ nhân")
        self._owner_btn.setObjectName("HeaderChipBtn")
        self._owner_btn.setToolTip("Đăng ký / cập nhật hồ sơ giọng nói chủ nhân")
        self._owner_btn.clicked.connect(self.enroll_owner_requested.emit)
        header_actions.addWidget(self._owner_btn)
        header_actions.addStretch(1)

        self._appearance_btn = QPushButton("🎨")
        self._appearance_btn.setObjectName("HeaderIconBtn")
        self._appearance_btn.setToolTip("Chat Appearance — hình nền & hiệu ứng")
        self._appearance_btn.clicked.connect(self._open_appearance_panel)
        header_actions.addWidget(self._appearance_btn)

        self._min_btn = QPushButton("—")
        self._min_btn.setObjectName("HeaderIconBtn")
        self._min_btn.setToolTip("Thu nhỏ")
        self._min_btn.clicked.connect(self.showMinimized)
        header_actions.addWidget(self._min_btn)

        self._expand_btn = QPushButton("⤢ Mở rộng")
        self._expand_btn.setObjectName("HeaderChipBtn")
        self._expand_btn.setCheckable(True)
        self._expand_btn.clicked.connect(self._toggle_expanded)
        header_actions.addWidget(self._expand_btn)

        self._close_btn = QPushButton("✕")
        self._close_btn.setObjectName("HeaderIconBtn")
        self._close_btn.setToolTip("Ẩn khung chat (Berry vẫn hoạt động)")
        self._close_btn.clicked.connect(self.close)
        header_actions.addWidget(self._close_btn)
        header_stack.addLayout(header_actions)
        root.addWidget(header_frame)

        quick_frame = QFrame()
        quick_frame.setObjectName("QuickBar")
        quick_row = QHBoxLayout(quick_frame)
        quick_row.setContentsMargins(0, 0, 0, 0)
        quick_row.setSpacing(6)
        self._quick_buttons: dict[str, QPushButton] = {}
        for label, key in (
            ("📅 Lịch trình", "schedule"),
            ("📄 Tài liệu", "documents"),
            ("✅ Công việc", "tasks"),
            ("💬 Hội thoại", "chat"),
        ):
            btn = QPushButton(label)
            btn.setObjectName("QuickBtn")
            btn.setCheckable(True)
            btn.setChecked(key == self._active_quick_key)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, k=key: self._on_quick_clicked(k))
            self._quick_buttons[key] = btn
            quick_row.addWidget(btn)
        root.addWidget(quick_frame)

        self._search = QLineEdit()
        self._search.setObjectName("SearchInput")
        self._search.setPlaceholderText("🔍 Tìm trong lịch sử trò chuyện…")
        self._search.setClearButtonEnabled(True)
        self._search.textChanged.connect(self._schedule_search)
        self._search.hide()
        root.addWidget(self._search)

        self._view = _ChatMessageList(self._on_anchor_clicked)
        self._view.load_more_requested.connect(self._on_load_more)
        root.addWidget(self._view, 1)

        self._doc_bar = QFrame()
        self._doc_bar.setObjectName("DocBar")
        doc_layout = QVBoxLayout(self._doc_bar)
        doc_layout.setContentsMargins(10, 7, 10, 7)
        doc_layout.setSpacing(5)

        doc_top = QHBoxLayout()
        self._doc_title = QLabel("📄 Chưa có tài liệu")
        self._doc_title.setObjectName("DocTitle")
        self._doc_meta = QLabel("")
        self._doc_meta.setObjectName("DocMeta")
        doc_top.addWidget(self._doc_title, 1)
        doc_top.addWidget(self._doc_meta)
        doc_layout.addLayout(doc_top)

        self._doc_progress = QProgressBar()
        self._doc_progress.setObjectName("DocProgress")
        self._doc_progress.setRange(0, 100)
        self._doc_progress.setTextVisible(False)
        self._doc_progress.hide()
        doc_layout.addWidget(self._doc_progress)

        doc_btns = QHBoxLayout()
        doc_btns.setSpacing(5)
        self._doc_read_btn = QPushButton("📖 Đọc tài liệu")
        self._doc_read_btn.clicked.connect(
            lambda: self._pending_doc_id and self.doc_read_requested.emit(self._pending_doc_id)
        )
        self._doc_view_btn = QPushButton("👁 Xem nội dung")
        self._doc_view_btn.clicked.connect(
            lambda: self._pending_doc_id and self.doc_view_requested.emit(self._pending_doc_id)
        )
        self._doc_sum_btn = QPushButton("📝 Xem tóm tắt")
        self._doc_sum_btn.clicked.connect(
            lambda: self._pending_doc_id and self.doc_summary_requested.emit(self._pending_doc_id)
        )
        self._doc_cancel_btn = QPushButton("✕ Hủy")
        self._doc_cancel_btn.clicked.connect(self._on_doc_cancel_clicked)
        for b in (
            self._doc_read_btn,
            self._doc_view_btn,
            self._doc_sum_btn,
            self._doc_cancel_btn,
        ):
            doc_btns.addWidget(b)
        doc_layout.addLayout(doc_btns)
        self._doc_bar.hide()
        root.addWidget(self._doc_bar)

        self._status_label = QLabel("")
        self._status_label.setObjectName("Status")
        self._status_label.hide()
        root.addWidget(self._status_label)

        # Hàng chip điều khiển dùng layout xuống dòng: ở bề ngang hẹp các nút
        # chuyển xuống hàng thay vì bị cắt mất chữ ("Rảnh tay", "Thử nghe"...).
        controls = _FlowLayout(spacing=5)
        self._hf_btn = QPushButton("🎧 Rảnh tay")
        self._hf_btn.setObjectName("ControlChip")
        self._hf_btn.setCheckable(True)
        self._hf_btn.setToolTip("Bật/tắt chế độ lắng nghe rảnh tay (Ctrl+Shift+H)")
        self._hf_btn.clicked.connect(
            lambda: self.hands_free_toggled.emit(self._hf_btn.isChecked())
        )
        self._mic_toggle_btn = QPushButton("🔇 Tắt Mic")
        self._mic_toggle_btn.setObjectName("ControlChip")
        self._mic_toggle_btn.setToolTip("Bật/tắt hoàn toàn micro (Ctrl+Shift+M)")
        self._mic_toggle_btn.clicked.connect(self.mic_enabled_toggled.emit)
        self._stt_test_btn = QPushButton("🧪 Thử nghe")
        self._stt_test_btn.setObjectName("ControlChip")
        self._stt_test_btn.setToolTip("Kiểm tra micro & nhận dạng tiếng Việt 3 lần với câu 'Chào Berry'")
        self._stt_test_btn.clicked.connect(self.stt_test_requested.emit)
        self._voice_btn = QPushButton("🔊 Giọng")
        self._voice_btn.setObjectName("ControlChip")
        self._voice_btn.setCheckable(True)
        self._voice_btn.setChecked(True)
        self._voice_btn.clicked.connect(self._emit_voice)
        self._quiet_btn = QPushButton("🌙 Yên lặng")
        self._quiet_btn.setObjectName("ControlChip")
        self._quiet_btn.setCheckable(True)
        self._quiet_btn.clicked.connect(self._emit_quiet)
        self._stop_btn = QPushButton("⏹ Dừng")
        self._stop_btn.setObjectName("StopBtn")
        self._stop_btn.setToolTip("Dừng nghe và dừng phát giọng")
        self._stop_btn.clicked.connect(self.stop_requested.emit)

        for button in (
            self._hf_btn,
            self._mic_toggle_btn,
            self._stt_test_btn,
            self._voice_btn,
            self._quiet_btn,
        ):
            controls.addWidget(button)
        root.addLayout(controls)

        self._composer_box = QFrame()
        self._composer_box.setObjectName("ComposerBox")
        self._composer_box.setProperty("focused", False)
        entry = QHBoxLayout(self._composer_box)
        entry.setContentsMargins(6, 5, 6, 5)
        entry.setSpacing(5)

        self._attach_btn = QPushButton("📎")
        self._attach_btn.setObjectName("IconBtn")
        self._attach_btn.setToolTip("Đính kèm tài liệu (PDF, DOCX, TXT)")
        self._attach_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._attach_btn.clicked.connect(self.attach_requested.emit)

        self._input = _ChatInput()
        self._input.submit_requested.connect(self._submit)
        self._input.textChanged.connect(self._on_input_changed)
        self._input.focus_changed.connect(self._on_input_focus_changed)

        self._clear_btn = QPushButton("✖")
        self._clear_btn.setObjectName("IconBtn")
        self._clear_btn.setToolTip("Xóa nội dung đang nhập")
        self._clear_btn.clicked.connect(self._input.clear)
        self._clear_btn.hide()

        self._mic_btn = QPushButton("🎤")
        self._mic_btn.setObjectName("MicComposerBtn")
        self._mic_btn.setToolTip("Nhấn để nói (Ctrl+M) hoặc giữ F2 (Push-to-talk)")
        self._mic_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._mic_btn.clicked.connect(self.mic_requested.emit)

        self._send_btn = QPushButton("Gửi")
        self._send_btn.setObjectName("SendBtn")
        self._send_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._send_btn.clicked.connect(self._submit)

        entry.addWidget(self._attach_btn, 0, Qt.AlignmentFlag.AlignBottom)
        entry.addWidget(self._input, 1)
        entry.addWidget(self._clear_btn, 0, Qt.AlignmentFlag.AlignBottom)
        entry.addWidget(self._stop_btn, 0, Qt.AlignmentFlag.AlignBottom)
        entry.addWidget(self._mic_btn, 0, Qt.AlignmentFlag.AlignBottom)
        entry.addWidget(self._send_btn, 0, Qt.AlignmentFlag.AlignBottom)
        root.addWidget(self._composer_box)

        self._view.set_appearance(self._appearance_values)
        self._refresh_controls()
        if self._appearance_notice:
            QTimer.singleShot(
                600, self, lambda: self._show_appearance_notice(self._appearance_notice)
            )

    def _on_quick_clicked(self, key: str) -> None:
        self._active_quick_key = key
        for k, btn in self._quick_buttons.items():
            btn.setChecked(k == key)
        self.quick_action.emit(key)

    # -- Giao diện hội thoại (hình nền & hiệu ứng) ----------------------
    def appearance_values(self) -> dict:
        return dict(self._appearance_values)

    def _apply_appearance_values(self, values: dict, persist: bool = True) -> None:
        self._appearance_values = normalize_appearance(values)
        self._view.set_appearance(self._appearance_values)
        if persist:
            self._appearance_store.save(self._appearance_values)
        self.appearance_changed.emit(dict(self._appearance_values))

    def _open_appearance_panel(self) -> None:
        panel = self._appearance_panel
        if panel is not None:
            try:
                panel.raise_()
                panel.activateWindow()
                return
            except RuntimeError:
                self._appearance_panel = None
        from face.chat_appearance_panel import ChatAppearancePanel

        try:
            panel = ChatAppearancePanel(
                self._appearance_store,
                self._appearance_values,
                self._apply_appearance_values,
                parent=self,
            )
        except Exception:
            self._show_appearance_notice("Không mở được bảng Chat Appearance.")
            return
        self._appearance_panel = panel
        panel.finished.connect(self._on_appearance_panel_finished)
        panel.show()
        panel.raise_()
        panel.activateWindow()

    def _on_appearance_panel_finished(self, _result: int = 0) -> None:
        self._appearance_panel = None

    def _show_appearance_notice(self, text: str) -> None:
        if not text or self._status:
            return
        self.set_status(text)
        QTimer.singleShot(7000, self, lambda: self._dismiss_appearance_notice(text))

    def _dismiss_appearance_notice(self, text: str) -> None:
        if self._status == text:
            self.set_status("")

    def _on_input_changed(self) -> None:
        self._clear_btn.setVisible(bool(self._input.text()))
        self.typing.emit()

    def _on_input_focus_changed(self, focused: bool) -> None:
        self._composer_box.setProperty("focused", focused)
        self._composer_box.style().unpolish(self._composer_box)
        self._composer_box.style().polish(self._composer_box)

    def _schedule_search(self) -> None:
        self._search_timer.start()

    def _on_search_debounced(self) -> None:
        self._sync_messages(force_rebuild=True)

    def _on_load_more(self) -> None:
        bar = self._view.verticalScrollBar()
        old_max = bar.maximum()
        old_val = bar.value()
        self._visible_limit += self.PAGE_STEP
        self._sync_messages(force_rebuild=True, auto_scroll=False)

        def _restore_scroll() -> None:
            new_max = bar.maximum()
            bar.setValue(max(0, old_val + (new_max - old_max)))

        QTimer.singleShot(0, self, _restore_scroll)

    def show_document_bar(self, rec: Any) -> None:
        """Hiển thị thẻ tài liệu phía trên ô nhập trước/trong/sau khi đọc."""
        self._pending_doc_id = getattr(rec, "doc_id", None)
        name = getattr(rec, "name", "Tài liệu")
        fmt = getattr(rec, "fmt", "")
        size = getattr(rec, "size_label", "")
        status = getattr(rec, "status", "pending")
        status_label = getattr(rec, "status_label", "")
        scope = str(getattr(rec, "processed_scope", "") or "")
        meta_txt = f"{fmt} • {size} • {status_label}"
        if scope:
            meta_txt += f" ({scope})"
        self._doc_title.setText(f"📄 {name}")
        self._doc_meta.setText(meta_txt)

        is_processing = status == "processing"
        is_ready = status in ("ready", "partial")
        self._doc_read_btn.setEnabled(not is_processing)
        self._doc_read_btn.setText("⏳ Đang đọc…" if is_processing else "📖 Đọc tài liệu")
        self._doc_view_btn.setEnabled(is_ready)
        self._doc_sum_btn.setEnabled(is_ready)
        self._doc_progress.setVisible(is_processing)
        if not is_processing:
            self._doc_progress.setValue(0)
        self._doc_bar.show()

    def append_document_list_card(self, docs: list[Any]) -> None:
        """Hiển thị danh sách nhiều tài liệu với nút thao tác trực tiếp trong khung chat."""
        rows: list[str] = []
        for d in docs:
            did = html.escape(str(getattr(d, "doc_id", "")))
            dname = html.escape(str(getattr(d, "name", "")))
            dfmt = html.escape(str(getattr(d, "fmt", "")))
            dsize = html.escape(str(getattr(d, "size_label", "")))
            dstatus = html.escape(str(getattr(d, "status_label", "")))
            dscope = html.escape(str(getattr(d, "processed_scope", "") or ""))
            scope_part = f" • {dscope}" if dscope else ""
            is_q = bool(getattr(d, "is_queryable", False))
            links = (
                f'<a href="doc:view:{did}" style="color:#6D4AE2;text-decoration:none;font-weight:600;">[👁 Mở nội dung]</a> '
                f'<a href="doc:ask:{did}" style="color:#C94B78;text-decoration:none;font-weight:600;">[💬 Hỏi tiếp]</a> '
                f'<a href="doc:summary:{did}" style="color:{COLOR_TEXT_PRIMARY};text-decoration:none;">[📝 Tóm tắt]</a> '
                if is_q
                else f'<a href="doc:read:{did}" style="color:#C94B78;text-decoration:none;font-weight:600;">[📖 Đọc]</a> '
            )
            links += f'<a href="doc:delete:{did}" style="color:{COLOR_TEXT_SECONDARY};text-decoration:none;">[✕ Gỡ]</a>'
            rows.append(
                f'<div style="padding:6px 0;border-bottom:1px solid {COLOR_BORDER};">'
                f'<div><b>📄 {dname}</b> <span style="font-size:11px;color:{COLOR_TEXT_SECONDARY};">({dfmt} • {dsize}{scope_part})</span></div>'
                f'<div style="font-size:11px;color:{COLOR_TEXT_SECONDARY};margin:2px 0;">Trạng thái: {dstatus}</div>'
                f'<div style="font-size:11.5px;margin-top:3px;">{links}</div>'
                "</div>"
            )
        card = (
            f'<div style="background:{COLOR_BG_MAIN};border:1.5px solid {COLOR_ACCENT_PURPLE};border-radius:14px;'
            f'padding:10px 12px;margin:4px 0;color:{COLOR_TEXT_PRIMARY};">'
            f'<div style="font-weight:700;font-size:13px;margin-bottom:4px;">📚 Danh sách tài liệu ({len(docs)})</div>'
            f"{''.join(rows)}"
            "</div>"
        )
        self._append_card_html(card, max_cards=16)

    def set_document_progress(self, percent: int, message: str = "") -> None:
        self._doc_progress.show()
        self._doc_progress.setValue(max(0, min(100, int(percent))))
        if message:
            self.set_status(message)
            self._state_badge.setText("📖 Đang đọc tài liệu…")

    def hide_document_bar(self) -> None:
        self._pending_doc_id = None
        self._doc_bar.hide()

    def append_document_card(self, rec: Any) -> None:
        """Chèn thẻ tóm tắt tài liệu pastel vào khung hội thoại."""
        self._append_card_html(render_document_card_html(rec), max_cards=12)

    def append_system_notice(self, text: str) -> None:
        """Hiển thị thông báo hệ thống phân biệt với tin nhắn thường."""
        if not text:
            return
        safe = html.escape(str(text)).replace("\n", "<br>")
        card = (
            '<div style="text-align:center;margin:4px 0;">'
            f'<span style="background:{COLOR_BG_MAIN};color:{COLOR_TEXT_PRIMARY};'
            f'border:1px solid {COLOR_BORDER};border-radius:10px;padding:4px 10px;'
            f'font-size:12px;">✨ {safe}</span></div>'
        )
        self._append_card_html(card, max_cards=16)

    def _append_card_html(self, card_html: str, max_cards: int = 16) -> None:
        near_bottom = self._view.is_near_bottom()
        self._cards_html.append(card_html)
        if len(self._cards_html) > max_cards:
            del self._cards_html[:-max_cards]
        self._view.append_card(card_html, max_cards=max_cards)
        self._update_empty_state()
        if near_bottom:
            self._view.schedule_scroll_bottom()

    def _on_doc_cancel_clicked(self) -> None:
        self.doc_cancel_requested.emit()
        self.hide_document_bar()

    def _on_anchor_clicked(self, url: QUrl) -> None:
        raw = url.toString()
        if not raw.startswith("doc:"):
            return
        parts = raw.split(":", 2)
        if len(parts) != 3:
            return
        action, doc_id = parts[1], parts[2]
        if action == "read":
            self.doc_read_requested.emit(doc_id)
        elif action == "view":
            self.doc_view_requested.emit(doc_id)
        elif action == "ask":
            self.doc_ask_requested.emit(doc_id)
        elif action == "summary":
            self.doc_summary_requested.emit(doc_id)
        elif action == "delete":
            self.doc_delete_requested.emit(doc_id)

    def set_history(self, history: list[dict]) -> None:
        """Dùng chính danh sách lịch sử của ứng dụng (cập nhật tăng dần, không sao chép DB)."""
        self._history = history
        self._stream_turn_index = None
        if not self._streaming:
            self._view.clear_stream_row()
            self._view.clear_transient_row()
        self._sync_messages(force_rebuild=False)

    def append_message(self, role: str, content: str) -> None:
        if not content:
            return
        if self._streaming:
            self.finish_stream()
        self._history.append({"role": role, "content": content})
        self._sync_messages(force_rebuild=False)

    def begin_stream(self) -> None:
        near_bottom = self._view.is_near_bottom()
        self._stream_text = ""
        self._streaming = True
        self._stream_dom_ready = False
        self.set_thinking(False)
        self._view.clear_transient_row()
        self._state_badge.setText("💬 Đang trả lời…")
        self.set_status("")
        if not self._search.text().strip():
            grouped = bool(
                self._rendered_keys and self._rendered_keys[-1][0] == "assistant"
            )
            self._view.show_stream_row("", _format_time(), grouped=grouped)
            self._stream_dom_ready = True
            self._update_empty_state()
            if near_bottom:
                self._view.schedule_scroll_bottom()

    def append_stream(self, text: str) -> None:
        if not text:
            return
        if not self._streaming:
            self.begin_stream()
        near_bottom = self._view.is_near_bottom()
        self._stream_text += text
        if not self._search.text().strip():
            grouped = bool(
                self._rendered_keys and self._rendered_keys[-1][0] == "assistant"
            )
            self._view.show_stream_row(self._stream_text, _format_time(), grouped=grouped)
            self._stream_dom_ready = True
            self._update_empty_state()
            if near_bottom:
                self._view.schedule_scroll_bottom()

    def finish_stream(self, content: str | None = None) -> str:
        if not self._streaming:
            return self._stream_text
        self._streaming = False
        if content is not None:
            self._stream_text = content
        text = self._stream_text
        self._stream_text = ""
        self._stream_dom_ready = False
        self._state_badge.setText("● Sẵn sàng")
        self._view.clear_stream_row()
        self._update_empty_state()
        return text

    def complete_stream(self) -> str:
        """Chốt stream nhưng giữ bong bóng live tạm thời tới khi set_history cập nhật (tránh nháy)."""
        if not self._streaming:
            return self._stream_text
        self._streaming = False
        text = self._stream_text
        self._stream_text = ""
        self._stream_dom_ready = False
        self._state_badge.setText("● Sẵn sàng")
        return text

    def cancel_stream(self) -> None:
        self._streaming = False
        self._stream_text = ""
        self._stream_dom_ready = False
        self._state_badge.setText("● Sẵn sàng")
        self._view.clear_stream_row()
        self._update_empty_state()

    @property
    def is_streaming(self) -> bool:
        return self._streaming

    def render_transient(self, content: str) -> None:
        near_bottom = self._view.is_near_bottom()
        self._streaming = False
        self._stream_text = ""
        self._stream_dom_ready = False
        self.set_thinking(False)
        self._view.clear_stream_row()
        if content:
            self._view.show_transient_row(str(content), _format_time())
        self._update_empty_state()
        if near_bottom:
            self._view.schedule_scroll_bottom()

    def show_history(self) -> None:
        self._sync_messages(force_rebuild=False, auto_scroll=False)
        self._view.schedule_scroll_bottom()

    def _normalized_turns(self, query: str) -> tuple[list[tuple[str, str, str]], int]:
        """Lọc danh sách lượt hội thoại hợp lệ và áp dụng cửa sổ phân trang."""
        valid: list[tuple[str, str, str]] = []
        for turn in self._history:
            if not isinstance(turn, dict):
                continue
            role = turn.get("role")
            content = str(turn.get("content") or "").strip()
            if not content or role not in ("user", "assistant", "system"):
                continue
            if query and query not in content.casefold():
                continue
            ts = _format_time(turn.get("ts") or turn.get("timestamp"))
            valid.append((role, content, ts))

        if query:
            return valid, 0
        limit = max(self._visible_limit, 60 if self._expanded else self.PAGE_STEP)
        if len(valid) > limit:
            return valid[-limit:], len(valid) - limit
        return valid, 0

    def _sync_messages(
        self,
        *,
        force_rebuild: bool = False,
        auto_scroll: bool = True,
    ) -> None:
        """Đồng bộ danh sách tin nhắn theo kiểu tăng dần O(delta) thay vì dựng lại toàn bộ."""
        query = self._search.text().strip().casefold()
        near_bottom = self._view.is_near_bottom()
        self._view.set_cards_visible(not bool(query))

        turns, remaining = self._normalized_turns(query)
        self._view.set_load_more_visible(not bool(query) and remaining > 0, remaining)

        old_keys = self._rendered_keys
        can_append_only = (
            not force_rebuild
            and query == self._rendered_query
            and len(turns) >= len(old_keys)
            and turns[: len(old_keys)] == old_keys
        )

        slide_shift = 0
        if (
            not can_append_only
            and not force_rebuild
            and query == self._rendered_query
            and old_keys
            and turns
        ):
            first_new = turns[0]
            max_shift = len(old_keys)
            for s in range(1, max_shift):
                overlap = len(old_keys) - s
                if overlap > len(turns):
                    continue
                if old_keys[s] == first_new and old_keys[s:] == turns[:overlap]:
                    slide_shift = s
                    break

        if can_append_only:
            delta = turns[len(old_keys) :]
            if delta:
                prev_role = old_keys[-1][0] if old_keys else None
                animate_new = len(delta) <= 2 and bool(old_keys)
                for role, content, ts in delta:
                    grouped = role == prev_role and role in ("user", "assistant")
                    self._view.append_message_row(
                        role, content, ts, grouped=grouped, animate=animate_new
                    )
                    prev_role = role
                self._rendered_keys.extend(delta)
                if auto_scroll and near_bottom:
                    self._view.schedule_scroll_bottom()
        elif slide_shift > 0:
            overlap = len(old_keys) - slide_shift
            self._view.remove_leading_rows(slide_shift)
            delta = turns[overlap:]
            if delta:
                prev_role = turns[overlap - 1][0] if overlap > 0 else None
                animate_new = len(delta) <= 2
                for role, content, ts in delta:
                    grouped = role == prev_role and role in ("user", "assistant")
                    self._view.append_message_row(
                        role, content, ts, grouped=grouped, animate=animate_new
                    )
                    prev_role = role
            self._rendered_keys = list(turns)
            if auto_scroll and near_bottom:
                self._view.schedule_scroll_bottom()
        else:
            self._view.clear_messages()
            self._rendered_keys = []
            prev_role = None
            for role, content, ts in turns:
                grouped = role == prev_role and role in ("user", "assistant")
                self._view.append_message_row(
                    role, content, ts, grouped=grouped, animate=False
                )
                prev_role = role
            self._rendered_keys = list(turns)
            self._rendered_query = query
            if auto_scroll and near_bottom:
                self._view.schedule_scroll_bottom()

        self._update_empty_state()

    def _update_empty_state(self) -> None:
        query = self._search.text().strip()
        has_content = bool(
            self._rendered_keys
            or (self._cards_html and not query)
            or self._streaming
            or self._thinking
            or self._view._stream_row is not None
            or self._view._transient_row is not None
        )
        if has_content:
            self._view.set_empty_state(False)
        else:
            self._view.set_empty_state(
                True,
                "Không tìm thấy đoạn hội thoại phù hợp."
                if query
                else "🍓 Chào bạn! Nhắn tin hoặc nhấn 📎 để gửi tài liệu cho Berry nhé.",
            )

    def _render(self, *, transient_reply: str | None = None) -> None:
        """Giữ tương thích nội bộ: cập nhật tăng dần thay vì vẽ lại toàn bộ HTML."""
        if transient_reply:
            self.render_transient(transient_reply)
            return
        self._sync_messages(force_rebuild=False)

    def _tick_thinking(self) -> None:
        if not self._thinking or self._streaming:
            self._think_timer.stop()
            self._view.set_thinking_visible(False)
            return
        self._dot_phase = (self._dot_phase + 1) % 3
        self._view.update_thinking_phase(self._dot_phase)

    def _scroll_bottom(self) -> None:
        self._view.scroll_to_bottom()

    def set_status(self, text: str) -> None:
        self._status = str(text or "")
        self._status_label.setText(self._status)
        self._status_label.setVisible(bool(self._status))
        if not self._status and not self._thinking and not self._streaming:
            self._state_badge.setText("● Sẵn sàng")

    def set_voice(self, on: bool) -> None:
        self._voice = bool(on)
        self._refresh_controls()

    def set_quiet(self, on: bool) -> None:
        self._quiet = bool(on)
        self._refresh_controls()

    def set_listening(self, on: bool) -> None:
        self._mic_btn.setText("🎙" if on else "🎤")
        self._mic_btn.setEnabled(not on)
        self._state_badge.setText("🎙 Đang nghe…" if on else "● Sẵn sàng")
        status_text = "Đang nghe bạn nói…" if on else self._status
        self._status_label.setText(status_text)
        self._status_label.setVisible(bool(status_text))

    def set_owner_enrolled(self, enrolled: bool) -> None:
        self._owner_btn.setText("👤 Đã đăng ký giọng" if enrolled else "👤 Đăng ký giọng")

    def set_mic_state(self, enabled: bool, hands_free: bool = False) -> None:
        """Hiển thị rõ trạng thái quyền riêng tư của microphone."""
        self._hf_btn.setChecked(bool(enabled and hands_free))
        if not enabled:
            self._mic_badge.setText("🔇 Mic: Tắt")
            self._mic_toggle_btn.setText("🎙 Bật Mic")
        elif hands_free:
            self._mic_badge.setText("🟢 Mic: Rảnh tay")
            self._mic_toggle_btn.setText("🔇 Tắt Mic")
        else:
            self._mic_badge.setText("🎙 Mic: Bật")
            self._mic_toggle_btn.setText("🔇 Tắt Mic")

    def set_thinking(self, on: bool) -> None:
        on = bool(on)
        self._thinking = on
        if on:
            near_bottom = self._view.is_near_bottom()
            self._dot_phase = 0
            self._state_badge.setText("💭 Đang suy nghĩ…")
            self.set_status("Berry đang suy nghĩ…")
            self._view.set_thinking_visible(not bool(self._search.text().strip()), 0)
            self._update_empty_state()
            if not self._think_timer.isActive():
                self._think_timer.start()
            if near_bottom:
                self._view.schedule_scroll_bottom()
        else:
            self._think_timer.stop()
            self._view.set_thinking_visible(False)
            self._update_empty_state()
            if not self._streaming:
                self._state_badge.setText("● Sẵn sàng")

    def _refresh_controls(self) -> None:
        self._voice_btn.setChecked(self._voice)
        self._voice_btn.setText("🔊 Giọng" if self._voice else "🔇 Tắt giọng")
        self._quiet_btn.setChecked(self._quiet)
        self._quiet_btn.setText("🌙 Yên lặng" if not self._quiet else "🌙 Đang yên lặng")
        self._input.setEnabled(not self._quiet)

    def _submit(self) -> None:
        text = self._input.text().strip()
        if not text:
            return
        self._input.clear()
        self.submitted.emit(text)
        self._view.schedule_scroll_bottom()

    def _emit_voice(self) -> None:
        self.voice_toggled.emit(self._voice_btn.isChecked())

    def _emit_quiet(self) -> None:
        self.quiet_toggled.emit(self._quiet_btn.isChecked())

    def _toggle_expanded(self) -> None:
        self.set_expanded(self._expand_btn.isChecked())

    def set_expanded(self, on: bool) -> None:
        on = bool(on)
        if on == self._expanded:
            return
        self._expanded = on
        self._expand_btn.setChecked(on)
        self._expand_btn.setText("⤡ Thu gọn" if on else "⤢ Mở rộng")
        self._search.setVisible(on)
        if not on:
            self._search.clear()
        self.resize(*(self.EXPANDED_SIZE if on else self.COMPACT_SIZE))
        self._sync_messages(force_rebuild=False, auto_scroll=False)
        self.expanded_changed.emit(on)

    @property
    def expanded(self) -> bool:
        return self._expanded

    def focus_input(self) -> None:
        self._input.setFocus()
        self._input.selectAll()

    def has_draft(self) -> bool:
        """True nếu người dùng đang có chữ chưa gửi trong ô nhập."""
        return bool(self._input.text().strip())

    def shutdown(self) -> None:
        """Đóng thật khi thoát ứng dụng."""
        self._think_timer.stop()
        self._search_timer.stop()
        self._allow_close = True
        self.close()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self._allow_close:
            self._think_timer.stop()
            self._search_timer.stop()
            self._view.shutdown_appearance()
            super().closeEvent(event)
            return
        event.ignore()
        self.hide()
        self.closed.emit()
