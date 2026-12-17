"""Hộp điều khiển riêng của Berry AI (Face-only Desktop Companion).

Tách biệt hoàn toàn với ``FaceCanvas``:
- Chỉ mở khi người dùng nhấp chuột trái vào nhân vật Berry.
- Không gắn trực tiếp trên đầu nhân vật, không làm thay đổi kích thước khuôn mặt.
- Đóng hộp điều khiển chỉ ẩn hộp và đưa giao diện về trạng thái chỉ có khuôn mặt
  (không làm Berry thoát).
"""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

STYLE = """
QWidget#ControlPanelRoot {
    background: #0d1018;
    color: #e6f4ff;
    font-family: "Segoe UI";
}
QLabel#PanelTitle {
    color: #7ae0ff;
    font-size: 13px;
    font-weight: 700;
}
QLabel#PanelSubtitle {
    color: #8fa9c2;
    font-size: 11px;
}
QFrame#Divider {
    background: #1f2c3f;
    max-height: 1px;
    min-height: 1px;
}
QPushButton {
    background: #151c29;
    color: #e6f4ff;
    border: 1px solid #293a50;
    border-radius: 10px;
    padding: 8px 12px;
    font-size: 12.5px;
    font-weight: 600;
    text-align: left;
}
QPushButton:hover {
    background: #1b2638;
    border-color: #50dcff;
}
QPushButton:checked {
    background: rgba(80, 220, 255, 0.16);
    border-color: #50dcff;
    color: #e8f8ff;
}
QPushButton#SecondaryBtn {
    text-align: center;
    padding: 6px 8px;
    font-size: 12px;
    font-weight: 500;
}
QPushButton#SecondaryBtn:checked {
    background: rgba(255, 120, 220, 0.18);
    border-color: #ff78dc;
    color: #ffe6f6;
}
QPushButton#CloseBtn {
    background: #131823;
    color: #b7cce0;
    border: 1px solid #243347;
    text-align: center;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 500;
}
QPushButton#CloseBtn:hover {
    border-color: #ff78dc;
    color: #ffe6f6;
}
"""


class BerryControlPanel(QWidget):
    """Hộp điều khiển độc lập cho Berry (Micro, Âm thanh, Cài đặt và tiện ích)."""

    mic_toggled = Signal()
    audio_toggled = Signal()
    settings_clicked = Signal()
    chat_clicked = Signal()
    quiet_toggled = Signal()
    camera_toggled = Signal()
    closed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._allow_close = False
        self._mic_enabled = True
        self._listening = False
        self._audio_enabled = True
        self._quiet_mode = False
        self._camera_enabled = False

        self.setObjectName("ControlPanelRoot")
        self.setWindowTitle("Berry — Điều khiển")
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.WindowCloseButtonHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setStyleSheet(STYLE)
        self.setFixedWidth(268)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(8)

        header_box = QVBoxLayout()
        header_box.setSpacing(2)
        title = QLabel("Berry — Điều khiển", self)
        title.setObjectName("PanelTitle")
        subtitle = QLabel("Đóng hộp này để quay lại chế độ chỉ khuôn mặt", self)
        subtitle.setObjectName("PanelSubtitle")
        header_box.addWidget(title)
        header_box.addWidget(subtitle)
        root.addLayout(header_box)

        div1 = QFrame(self)
        div1.setObjectName("Divider")
        root.addWidget(div1)

        self._mic_btn = QPushButton(self)
        self._mic_btn.setCheckable(True)
        self._mic_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._mic_btn.setToolTip("Bật hoặc tắt micro (Ctrl+Shift+M)")
        self._mic_btn.clicked.connect(self.mic_toggled.emit)
        root.addWidget(self._mic_btn)

        self._audio_btn = QPushButton(self)
        self._audio_btn.setCheckable(True)
        self._audio_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._audio_btn.setToolTip("Bật hoặc tắt giọng nói TTS của Berry")
        self._audio_btn.clicked.connect(self.audio_toggled.emit)
        root.addWidget(self._audio_btn)

        self._settings_btn = QPushButton("⚙  Cài đặt", self)
        self._settings_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._settings_btn.setToolTip("Mở cửa sổ cài đặt Berry")
        self._settings_btn.clicked.connect(self.settings_clicked.emit)
        root.addWidget(self._settings_btn)

        div2 = QFrame(self)
        div2.setObjectName("Divider")
        root.addWidget(div2)

        secondary = QHBoxLayout()
        secondary.setSpacing(6)

        self._chat_btn = QPushButton("💬 Chat", self)
        self._chat_btn.setObjectName("SecondaryBtn")
        self._chat_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._chat_btn.setToolTip("Mở cửa sổ trò chuyện (Ctrl+Space)")
        self._chat_btn.clicked.connect(self.chat_clicked.emit)
        secondary.addWidget(self._chat_btn)

        self._quiet_btn = QPushButton("🌙 Yên lặng", self)
        self._quiet_btn.setObjectName("SecondaryBtn")
        self._quiet_btn.setCheckable(True)
        self._quiet_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._quiet_btn.setToolTip("Bật/tắt chế độ yên lặng")
        self._quiet_btn.clicked.connect(self.quiet_toggled.emit)
        secondary.addWidget(self._quiet_btn)

        self._camera_btn = QPushButton("📷 Cam", self)
        self._camera_btn.setObjectName("SecondaryBtn")
        self._camera_btn.setCheckable(True)
        self._camera_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._camera_btn.setToolTip("Bật/tắt camera quan sát cục bộ")
        self._camera_btn.clicked.connect(self.camera_toggled.emit)
        secondary.addWidget(self._camera_btn)

        root.addLayout(secondary)

        self._close_btn = QPushButton("Đóng", self)
        self._close_btn.setObjectName("CloseBtn")
        self._close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._close_btn.clicked.connect(self._hide_panel)
        root.addWidget(self._close_btn)

        self._refresh_mic_button()
        self._refresh_audio_button()
        self._refresh_quiet_button()
        self._refresh_camera_button()
        self.adjustSize()

    def set_mic_enabled(self, on: bool) -> None:
        self._mic_enabled = bool(on)
        self._refresh_mic_button()

    def set_listening(self, on: bool) -> None:
        self._listening = bool(on)
        self._refresh_mic_button()

    def set_audio_enabled(self, on: bool) -> None:
        self._audio_enabled = bool(on)
        self._refresh_audio_button()

    def set_quiet_mode(self, on: bool) -> None:
        self._quiet_mode = bool(on)
        self._refresh_quiet_button()

    def set_camera_enabled(self, on: bool) -> None:
        self._camera_enabled = bool(on)
        self._refresh_camera_button()

    def _refresh_mic_button(self) -> None:
        self._mic_btn.blockSignals(True)
        self._mic_btn.setChecked(self._mic_enabled)
        if not self._mic_enabled:
            self._mic_btn.setText("🔇  Micro: Đang tắt")
        elif self._listening:
            self._mic_btn.setText("🎙  Micro: Đang nghe…")
        else:
            self._mic_btn.setText("🎤  Micro: Đang bật")
        self._mic_btn.blockSignals(False)

    def _refresh_audio_button(self) -> None:
        self._audio_btn.blockSignals(True)
        self._audio_btn.setChecked(self._audio_enabled)
        self._audio_btn.setText(
            "🔊  Âm thanh: Đang bật" if self._audio_enabled else "🔇  Âm thanh: Đang tắt"
        )
        self._audio_btn.blockSignals(False)

    def _refresh_quiet_button(self) -> None:
        self._quiet_btn.blockSignals(True)
        self._quiet_btn.setChecked(self._quiet_mode)
        self._quiet_btn.setText("🌑 Yên lặng" if self._quiet_mode else "🌙 Yên lặng")
        self._quiet_btn.blockSignals(False)

    def _refresh_camera_button(self) -> None:
        self._camera_btn.blockSignals(True)
        self._camera_btn.setChecked(self._camera_enabled)
        self._camera_btn.setText("📷 Cam: Bật" if self._camera_enabled else "📷 Cam")
        self._camera_btn.blockSignals(False)

    def show_beside(self, anchor: QRect) -> None:
        """Mở hộp điều khiển ở cạnh bên nhân vật (không đặt trên đầu nhân vật)."""
        self.adjustSize()
        width = max(1, self.width())
        height = max(1, self.height())
        screen = QGuiApplication.screenAt(anchor.center()) or QGuiApplication.primaryScreen()
        geo = screen.availableGeometry() if screen else QRect(0, 0, 1920, 1080)

        gap = 14
        left_x = anchor.left() - width - gap
        right_x = anchor.right() + gap
        if left_x >= geo.left() + 8:
            x = left_x
        elif right_x + width <= geo.right() - 8:
            x = right_x
        else:
            x = max(geo.left() + 8, min(anchor.center().x() - width // 2, geo.right() - width - 8))

        y = anchor.bottom() - height
        y = max(geo.top() + 8, min(y, geo.bottom() - height - 8))
        self.move(QPoint(x, y))
        self.show()
        self.raise_()
        self.activateWindow()

    def _hide_panel(self) -> None:
        if self.isVisible():
            self.hide()
            self.closed.emit()

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.key() == Qt.Key.Key_Escape:
            self._hide_panel()
            event.accept()
            return
        super().keyPressEvent(event)

    def shutdown(self) -> None:
        """Đóng thật khi ứng dụng Berry thoát."""
        self._allow_close = True
        self.close()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self._allow_close:
            super().closeEvent(event)
            return
        event.ignore()
        self.hide()
        self.closed.emit()
