"""Thanh công cụ nổi khi rê chuột quanh nhân vật Berry."""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QWidget

STYLE = """
QWidget#ToolBarRoot {
    background: rgba(13, 17, 26, 235);
    border: 1px solid rgba(80, 220, 255, 120);
    border-radius: 12px;
}
QPushButton {
    background: transparent;
    color: #d8ecff;
    border: none;
    border-radius: 8px;
    padding: 6px 8px;
    font-size: 14px;
}
QPushButton:hover { background: rgba(80, 220, 255, 45); }
QPushButton:checked { background: rgba(255, 120, 220, 45); color: #ffe0f4; }
QPushButton:disabled { color: #5e6d7c; }
"""


class HoverToolbar(QWidget):
    """Năm nút tối giản; ẩn/hiện do cửa sổ nhân vật điều phối."""

    chat_clicked = Signal()
    mic_clicked = Signal()
    voice_clicked = Signal()
    quiet_clicked = Signal()
    camera_clicked = Signal()
    settings_clicked = Signal()
    hover_entered = Signal()
    hover_left = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ToolBarRoot")
        self.setStyleSheet(STYLE)
        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 5, 8, 5)
        layout.setSpacing(2)

        self._chat = self._button("💬", "Mở cửa sổ trò chuyện")
        self._mic = self._button("🎤", "Nói với Berry")
        self._voice = self._button("🔊", "Bật/tắt giọng nói")
        self._voice.setCheckable(True)
        self._quiet = self._button("🌙", "Chế độ yên lặng")
        self._quiet.setCheckable(True)
        self._camera = self._button("📷", "Bật/tắt camera quan sát (local)")
        self._camera.setCheckable(True)
        self._settings = self._button("⚙", "Cài đặt")

        self._chat.clicked.connect(self.chat_clicked.emit)
        self._mic.clicked.connect(self.mic_clicked.emit)
        self._voice.clicked.connect(self.voice_clicked.emit)
        self._quiet.clicked.connect(self.quiet_clicked.emit)
        self._camera.clicked.connect(self.camera_clicked.emit)
        self._settings.clicked.connect(self.settings_clicked.emit)

        for button in (
            self._chat, self._mic, self._voice, self._quiet, self._camera, self._settings
        ):
            layout.addWidget(button)

        self.adjustSize()

    def _button(self, text: str, tooltip: str) -> QPushButton:
        button = QPushButton(text, self)
        button.setToolTip(tooltip)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setFixedSize(38, 34)
        return button

    def set_voice(self, on: bool) -> None:
        self._voice.setChecked(bool(on))
        self._voice.setText("🔊" if on else "🔇")

    def set_quiet(self, on: bool) -> None:
        self._quiet.setChecked(bool(on))
        self._quiet.setText("🌙" if not on else "🌑")

    def set_camera(self, on: bool) -> None:
        """Trạng thái camera rõ ràng: 📷 bật, 🚫 tắt."""
        self._camera.setChecked(bool(on))
        self._camera.setText("📷" if on else "🚫")

    def set_listening(self, on: bool) -> None:
        self._mic.setText("🎙" if on else "🎤")
        self._mic.setEnabled(not on)

    def show_near(self, anchor: QRect) -> None:
        """Hiện phía trên nhân vật; nếu thiếu chỗ thì xuống dưới."""
        self.adjustSize()
        width = max(1, self.width())
        height = max(1, self.height())
        screen = QGuiApplication.screenAt(anchor.center()) or QGuiApplication.primaryScreen()
        geo = screen.availableGeometry() if screen else QRect(0, 0, 1920, 1080)

        x = anchor.center().x() - width // 2
        y = anchor.top() - height - 8
        if y < geo.top():
            y = anchor.bottom() + 8
        x = max(geo.left() + 4, min(x, geo.right() - width - 4))
        y = max(geo.top() + 4, min(y, geo.bottom() - height - 4))
        self.move(QPoint(x, y))
        if not self.isVisible():
            self.show()

    def enterEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.hover_entered.emit()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.hover_left.emit()
        super().leaveEvent(event)
