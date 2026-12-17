"""Panel "Chat Appearance" gọn nhẹ cho khung trò chuyện Berry.

Cho phép chọn hình nền từ thư viện có sẵn hoặc ảnh cá nhân trên máy, xem trước,
chỉnh chế độ hiển thị / độ mờ / độ sáng / lớp phủ và bật-tắt hiệu ứng trang trí.
Mọi thay đổi được áp dụng trực tiếp lên ``ChatWindow`` (không cần bấm Lưu).
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon, QImage, QImageReader, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from face.chat_appearance import (
    DEFAULT_APPEARANCE,
    WALLPAPER_GROUPS,
    WALLPAPERS,
    ChatAppearanceStore,
    normalize_appearance,
    render_wallpaper,
)

PANEL_STYLE = """
QDialog#ChatAppearancePanel {
    background: #FFF9FC;
    color: #3A3350;
    font-family: "Segoe UI", "Inter", sans-serif;
}
QLabel { color: #3A3350; font-size: 12.5px; }
QLabel#PanelTitle { font-size: 16px; font-weight: 700; color: #5B4B8A; }
QLabel#GroupLabel { font-size: 12.5px; font-weight: 700; color: #6D5AA8; }
QLabel#Hint { color: #857C9B; font-size: 11.5px; }
QFrame#ControlCard {
    background: #FFFFFF;
    border: 1px solid #F1E3F2;
    border-radius: 14px;
}
QFrame#GroupCard {
    background: rgba(255, 255, 255, 210);
    border: 1px solid #F4E7F4;
    border-radius: 13px;
}
QToolButton#ThumbBtn {
    background: #FFFFFF;
    border: 2px solid #F0E4F5;
    border-radius: 12px;
    padding: 3px;
    color: #5B5274;
    font-size: 11px;
}
QToolButton#ThumbBtn:hover { border-color: #C4B5FD; }
QToolButton#ThumbBtn:checked {
    border-color: #A78BFA;
    background: #F7F1FF;
    color: #4C3F79;
    font-weight: 600;
}
QScrollArea { border: none; background: transparent; }
QScrollArea > QWidget > QWidget { background: transparent; }
QScrollArea#LibraryScroll QWidget#qt_scrollarea_viewport { background: transparent; }
QWidget#LibraryPane, QWidget#ControlPane { background: transparent; }
QSlider::groove:horizontal {
    height: 6px; background: #EFE6FA; border-radius: 3px;
}
QSlider::sub-page:horizontal { background: #C4B5FD; border-radius: 3px; }
QSlider::handle:horizontal {
    width: 16px; margin: -6px 0; border-radius: 8px; background: #A78BFA;
}
QComboBox {
    background: #FFFFFF; color: #3A3350;
    border: 1px solid #E6D8F0; border-radius: 9px; padding: 3px 8px;
    font-size: 12.5px; min-height: 22px;
}
QComboBox QAbstractItemView {
    background: #FFFFFF; color: #3A3350; selection-background-color: #EDE3FF;
}
QCheckBox { color: #3A3350; font-size: 12.5px; }
QPushButton {
    background: #FFFFFF; color: #4A4166;
    border: 1px solid #E8DAF2; border-radius: 10px;
    padding: 5px 12px; font-size: 12.5px; font-weight: 500;
}
QPushButton:hover { background: #F8F1FF; border-color: #C4B5FD; }
QPushButton#PrimaryBtn {
    background: #A78BFA; color: #FFFFFF; border-color: #9576F6; font-weight: 700;
}
QPushButton#PrimaryBtn:hover { background: #9A7CF8; }
QPushButton#DangerBtn { color: #B04A6E; border-color: #F4CBD8; }
QPushButton#DangerBtn:hover { background: #FFF1F5; border-color: #EEA9BE; }
QScrollBar:vertical { background: transparent; width: 8px; margin: 2px; }
QScrollBar::handle:vertical { background: #E2D6F3; border-radius: 4px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { height: 0px; background: transparent; }
"""


class ChatAppearancePanel(QDialog):
    """Cửa sổ nhỏ, áp dụng thay đổi ngay khi người dùng thao tác."""

    def __init__(
        self,
        store: ChatAppearanceStore,
        values: dict,
        apply_callback,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("ChatAppearancePanel")
        self.setWindowTitle("Berry — Chat Appearance")
        self.setStyleSheet(PANEL_STYLE)
        self.setModal(False)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setMinimumSize(700, 580)
        self.resize(720, 600)

        self._store = store
        self._apply_callback = apply_callback
        self._initial = normalize_appearance(values)
        self._values = dict(self._initial)
        self._accepted = False
        self._thumb_buttons: dict[str, QToolButton] = {}
        self._custom_container: QWidget | None = None
        self._custom_layout: QGridLayout | None = None
        self._preview_image: QPixmap | None = None
        self._pending_path: Path | None = None
        self._thumb_cache: dict[str, QPixmap] = {}
        self._slider_rows: list[tuple[QSlider, QLabel, str]] = []

        self._build_ui()
        self._rebuild_library()
        self._sync_controls()
        self._refresh_preview()

    # ------------------------------------------------------------------
    # Dựng giao diện
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        title = QLabel("🎨 Chat Appearance")
        title.setObjectName("PanelTitle")
        root.addWidget(title)

        subtitle = QLabel(
            "Chọn nền, ảnh của bạn và hiệu ứng trang trí. Thay đổi được lưu tự động."
        )
        subtitle.setObjectName("Hint")
        root.addWidget(subtitle)

        body = QHBoxLayout()
        body.setSpacing(10)
        root.addLayout(body, 1)

        # -- thư viện ----------------------------------------------------
        library = QWidget()
        library.setObjectName("LibraryPane")
        library_layout = QVBoxLayout(library)
        library_layout.setContentsMargins(0, 0, 0, 0)
        library_layout.setSpacing(6)

        scroll = QScrollArea()
        scroll.setObjectName("LibraryScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # Bề mặt cuộn mặc định là xám của Windows; phải tô trong suốt để
        # nền hồng nhạt của dialog không bị lộ một dải xám phía sau thẻ.
        viewport = scroll.viewport()
        if viewport is not None:
            viewport.setAutoFillBackground(False)
            viewport.setStyleSheet("background: transparent;")
        self._library_pane = QWidget()
        self._library_pane.setObjectName("LibraryPane")
        self._library_pane.setAutoFillBackground(False)
        self._library_layout = QVBoxLayout(self._library_pane)
        self._library_layout.setContentsMargins(2, 2, 6, 2)
        self._library_layout.setSpacing(8)
        scroll.setWidget(self._library_pane)
        library_layout.addWidget(scroll, 1)
        body.addWidget(library, 1)

        # -- điều khiển --------------------------------------------------
        controls = QWidget()
        controls.setObjectName("ControlPane")
        controls.setFixedWidth(268)
        control_layout = QVBoxLayout(controls)
        control_layout.setContentsMargins(0, 0, 0, 0)
        control_layout.setSpacing(8)

        preview_card = QFrame()
        preview_card.setObjectName("ControlCard")
        preview_layout = QVBoxLayout(preview_card)
        preview_layout.setContentsMargins(8, 8, 8, 8)
        preview_layout.setSpacing(5)
        self._preview = QLabel("Chưa chọn nền")
        self._preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._preview.setFixedSize(244, 148)
        self._preview.setStyleSheet(
            "background:#F4EEFB;border:1px solid #E8DAF2;border-radius:11px;"
            "color:#8A7FA5;font-size:11.5px;"
        )
        preview_layout.addWidget(self._preview, 0, Qt.AlignmentFlag.AlignHCenter)
        self._preview_name = QLabel("")
        self._preview_name.setObjectName("Hint")
        self._preview_name.setAlignment(Qt.AlignmentFlag.AlignCenter)
        preview_layout.addWidget(self._preview_name)
        control_layout.addWidget(preview_card)

        control_card = QFrame()
        control_card.setObjectName("ControlCard")
        card_layout = QVBoxLayout(control_card)
        card_layout.setContentsMargins(10, 9, 10, 9)
        card_layout.setSpacing(7)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Hiển thị"))
        self._mode = QComboBox()
        self._mode.addItem("Fill — phủ kín", "fill")
        self._mode.addItem("Fit — vừa khung", "fit")
        self._mode.addItem("Center — căn giữa", "center")
        self._mode.currentIndexChanged.connect(self._on_mode_changed)
        mode_row.addWidget(self._mode, 1)
        card_layout.addLayout(mode_row)

        self._blur = self._add_slider(card_layout, "Độ mờ", 0, 20, "")
        self._brightness = self._add_slider(card_layout, "Độ sáng", 60, 140, "%")
        self._overlay = self._add_slider(card_layout, "Lớp phủ", 0, 80, "%")

        self._flowers = QCheckBox("🌸 Hiệu ứng hoa rơi")
        self._flowers.toggled.connect(self._on_effects_changed)
        card_layout.addWidget(self._flowers)

        self._neon = QCheckBox("✨ Hạt sáng neon")
        self._neon.toggled.connect(self._on_effects_changed)
        card_layout.addWidget(self._neon)

        self._static = QCheckBox("🖼 Chế độ nền tĩnh (tắt hiệu ứng)")
        self._static.toggled.connect(self._on_static_changed)
        card_layout.addWidget(self._static)
        control_layout.addWidget(control_card)

        # -- ảnh cá nhân -------------------------------------------------
        self._pending_frame = QFrame()
        self._pending_frame.setObjectName("ControlCard")
        pending_layout = QVBoxLayout(self._pending_frame)
        pending_layout.setContentsMargins(9, 8, 9, 8)
        pending_layout.setSpacing(5)
        self._pending_label = QLabel("")
        self._pending_label.setObjectName("Hint")
        self._pending_label.setWordWrap(True)
        pending_layout.addWidget(self._pending_label)
        pending_row = QHBoxLayout()
        confirm = QPushButton("✔ Xác nhận")
        confirm.setObjectName("PrimaryBtn")
        confirm.clicked.connect(self._confirm_pending_image)
        cancel = QPushButton("✕ Hủy")
        cancel.clicked.connect(self._cancel_pending_image)
        pending_row.addWidget(confirm)
        pending_row.addWidget(cancel)
        pending_layout.addLayout(pending_row)
        self._pending_frame.hide()
        control_layout.addWidget(self._pending_frame)

        control_layout.addStretch(1)
        body.addWidget(controls)

        # -- nút cuối ----------------------------------------------------
        buttons = QHBoxLayout()
        pick_btn = QPushButton("🖼 Chọn ảnh của tôi")
        pick_btn.clicked.connect(self._choose_image)
        buttons.addWidget(pick_btn)

        self._delete_btn = QPushButton("🗑 Xóa ảnh này")
        self._delete_btn.setObjectName("DangerBtn")
        self._delete_btn.clicked.connect(self._delete_current_custom)
        buttons.addWidget(self._delete_btn)

        reset_btn = QPushButton("↺ Mặc định")
        reset_btn.clicked.connect(self._reset_default)
        buttons.addWidget(reset_btn)
        buttons.addStretch(1)

        cancel_btn = QPushButton("Hủy")
        cancel_btn.clicked.connect(self.reject)
        buttons.addWidget(cancel_btn)

        done_btn = QPushButton("Xong")
        done_btn.setObjectName("PrimaryBtn")
        done_btn.clicked.connect(self.accept)
        buttons.addWidget(done_btn)
        root.addLayout(buttons)

    def _add_slider(
        self,
        parent_layout: QVBoxLayout,
        label: str,
        minimum: int,
        maximum: int,
        suffix: str,
    ) -> QSlider:
        row = QHBoxLayout()
        row.setSpacing(6)
        name = QLabel(label)
        name.setFixedWidth(64)
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(minimum, maximum)
        slider.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        value_label = QLabel("")
        value_label.setFixedWidth(36)
        value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        value_label.setObjectName("Hint")
        value_label.setText(str(slider.value()) + suffix)
        slider.valueChanged.connect(
            lambda v, lbl=value_label, sfx=suffix: lbl.setText(str(v) + sfx)
        )
        slider.valueChanged.connect(self._on_controls_changed)
        row.addWidget(name)
        row.addWidget(slider, 1)
        row.addWidget(value_label)
        parent_layout.addLayout(row)
        self._slider_rows.append((slider, value_label, suffix))
        return slider

    # ------------------------------------------------------------------
    # Thư viện thumbnail
    # ------------------------------------------------------------------
    def _thumb(self, key: str, image: QImage | None) -> QPixmap:
        cached = self._thumb_cache.get(key)
        if cached is not None:
            return cached
        if image is None or image.isNull():
            image = render_wallpaper(key, 320, 200)
        pixmap = QPixmap.fromImage(
            image.scaled(
                156,
                96,
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        self._thumb_cache[key] = pixmap
        return pixmap

    def _make_thumb(self, key: str, label: str, image: QImage | None) -> QToolButton:
        btn = QToolButton()
        btn.setObjectName("ThumbBtn")
        btn.setCheckable(True)
        btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        btn.setIcon(QIcon(self._thumb(key, image)))
        btn.setIconSize(QSize(148, 92))
        btn.setFixedSize(162, 128)
        btn.setText(label)
        btn.setToolTip(label)
        btn.clicked.connect(lambda _=False, k=key: self._select_background(k))
        self._thumb_buttons[key] = btn
        return btn

    def _rebuild_library(self) -> None:
        layout = self._library_layout
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._thumb_buttons.clear()

        for group_name, items in WALLPAPER_GROUPS:
            card = QFrame()
            card.setObjectName("GroupCard")
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(8, 7, 8, 8)
            card_layout.setSpacing(5)
            head = QLabel(group_name)
            head.setObjectName("GroupLabel")
            card_layout.addWidget(head)

            grid = QGridLayout()
            grid.setHorizontalSpacing(6)
            grid.setVerticalSpacing(6)
            for index, wallpaper in enumerate(items):
                grid.addWidget(
                    self._make_thumb(wallpaper.key, wallpaper.label, None),
                    index // 2,
                    index % 2,
                )
            card_layout.addLayout(grid)
            layout.addWidget(card)

        custom_card = QFrame()
        custom_card.setObjectName("GroupCard")
        custom_layout = QVBoxLayout(custom_card)
        custom_layout.setContentsMargins(8, 7, 8, 8)
        custom_layout.setSpacing(5)
        head = QLabel("🖼 Custom — Ảnh của tôi")
        head.setObjectName("GroupLabel")
        custom_layout.addWidget(head)
        self._custom_container = QWidget()
        self._custom_layout = QGridLayout(self._custom_container)
        self._custom_layout.setContentsMargins(0, 0, 0, 0)
        self._custom_layout.setHorizontalSpacing(6)
        self._custom_layout.setVerticalSpacing(6)
        custom_layout.addWidget(self._custom_container)
        layout.addWidget(custom_card)

        layout.addStretch(1)
        self._fill_custom_group()
        self._update_selection()

    def _fill_custom_group(self) -> None:
        if self._custom_layout is None:
            return
        while self._custom_layout.count():
            item = self._custom_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        entries = self._store.custom_entries()
        if not entries:
            hint = QLabel("Chưa có ảnh cá nhân. Nhấn “Chọn ảnh của tôi” để thêm.")
            hint.setObjectName("Hint")
            hint.setWordWrap(True)
            self._custom_layout.addWidget(hint, 0, 0, 1, 2)
            return

        for index, (key, label, path) in enumerate(entries):
            image = self._load_thumb_image(path)
            self._custom_layout.addWidget(
                self._make_thumb(key, label, image), index // 2, index % 2
            )

    def _load_thumb_image(self, path: Path) -> QImage | None:
        try:
            reader = QImageReader(str(path))
            reader.setAutoTransform(True)
            size = reader.size()
            if size.isValid() and size.width() > 0 and size.height() > 0:
                scale = max(244.0 / size.width(), 148.0 / size.height())
                if scale < 1.0:
                    reader.setScaledSize(
                        QSize(
                            max(1, int(size.width() * scale)),
                            max(1, int(size.height() * scale)),
                        )
                    )
            image = reader.read()
            return image if not image.isNull() else None
        except (OSError, ValueError):
            return None

    def _update_selection(self) -> None:
        current = self._values["background"]
        for key, btn in self._thumb_buttons.items():
            btn.setChecked(key == current)
        is_custom = current.startswith("custom:")
        self._delete_btn.setEnabled(is_custom)

    # ------------------------------------------------------------------
    # Hành vi
    # ------------------------------------------------------------------
    def _push(self) -> None:
        self._values = normalize_appearance(self._values)
        self._apply_callback(dict(self._values), True)
        self._update_selection()

    def _select_background(self, key: str) -> None:
        self._pending_path = None
        self._pending_frame.hide()
        self._values["background"] = key
        self._push()
        self._refresh_preview()

    def _on_mode_changed(self) -> None:
        self._values["mode"] = str(self._mode.currentData() or "fill")
        self._push()

    def _on_controls_changed(self) -> None:
        self._values["mode"] = str(self._mode.currentData() or "fill")
        self._values["blur"] = self._blur.value()
        self._values["brightness"] = self._brightness.value()
        self._values["overlay"] = self._overlay.value()
        self._push()

    def _on_effects_changed(self) -> None:
        self._values["effects_flowers"] = self._flowers.isChecked()
        self._values["effects_neon"] = self._neon.isChecked()
        self._static.blockSignals(True)
        self._static.setChecked(
            not self._flowers.isChecked() and not self._neon.isChecked()
        )
        self._static.blockSignals(False)
        self._push()

    def _on_static_changed(self, checked: bool) -> None:
        if checked:
            self._flowers.blockSignals(True)
            self._neon.blockSignals(True)
            self._flowers.setChecked(False)
            self._neon.setChecked(False)
            self._flowers.blockSignals(False)
            self._neon.blockSignals(False)
            self._values["effects_flowers"] = False
            self._values["effects_neon"] = False
            self._push()
        else:
            self._flowers.blockSignals(True)
            self._neon.blockSignals(True)
            self._flowers.setChecked(True)
            self._neon.setChecked(True)
            self._flowers.blockSignals(False)
            self._neon.blockSignals(False)
            self._values["effects_flowers"] = True
            self._values["effects_neon"] = True
            self._push()

    def _sync_controls(self) -> None:
        values = self._values
        index = self._mode.findData(values["mode"])
        self._mode.blockSignals(True)
        self._mode.setCurrentIndex(index if index >= 0 else 0)
        self._mode.blockSignals(False)
        for widget, value in (
            (self._blur, values["blur"]),
            (self._brightness, values["brightness"]),
            (self._overlay, values["overlay"]),
        ):
            widget.blockSignals(True)
            widget.setValue(int(value))
            widget.blockSignals(False)
        self._flowers.blockSignals(True)
        self._neon.blockSignals(True)
        self._static.blockSignals(True)
        self._flowers.setChecked(bool(values["effects_flowers"]))
        self._neon.setChecked(bool(values["effects_neon"]))
        self._static.setChecked(
            not values["effects_flowers"] and not values["effects_neon"]
        )
        self._flowers.blockSignals(False)
        self._neon.blockSignals(False)
        self._static.blockSignals(False)
        # cập nhật nhãn giá trị slider
        for slider, label, suffix in self._slider_rows:
            label.setText(str(slider.value()) + suffix)

    def _refresh_preview(self) -> None:
        key = self._values["background"]
        if self._pending_path is not None:
            image = self._load_thumb_image(self._pending_path)
            name = self._pending_path.name
        else:
            image = None
            if key.startswith("custom:"):
                path = self._custom_path(key)
                if path is not None and path.is_file():
                    image = self._load_thumb_image(path)
            else:
                wallpaper = WALLPAPERS.get(key)
                name = wallpaper.label if wallpaper else "Mặc định"
            if key.startswith("custom:"):
                path = self._custom_path(key)
                name = path.stem if path is not None else "Ảnh cá nhân"
            if image is None:
                image = render_wallpaper(
                    key if key in WALLPAPERS else DEFAULT_APPEARANCE["background"],
                    640, 400,
                )
        if image is None or image.isNull():
            self._preview.setPixmap(QPixmap())
            self._preview.setText("Ảnh không đọc được")
        else:
            pixmap = QPixmap.fromImage(
                image.scaled(
                    244,
                    148,
                    Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            self._preview_image = pixmap
            self._preview.setPixmap(pixmap)
        self._preview_name.setText(name)

    def _custom_path(self, key: str) -> Path | None:
        return self._store._resolve_custom(key)  # noqa: SLF001 - cùng module UI

    # -- ảnh từ máy tính -------------------------------------------------
    def stage_custom_image(self, path: Path | str) -> bool:
        """Đặt ảnh vào trạng thái xem trước trước khi người dùng nhấn Xác nhận."""
        src = Path(path)
        reader = QImageReader(str(src))
        reader.setAutoTransform(True)
        if not reader.canRead():
            return False
        self._pending_path = src
        self._pending_label.setText(f"Ảnh đang chờ: {self._pending_path.name}")
        self._pending_frame.show()
        self._refresh_preview()
        return True

    def _choose_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn ảnh nền cho Berry",
            str(Path.home()),
            "Ảnh (*.png *.jpg *.jpeg *.webp)",
        )
        if not path:
            return
        if not self.stage_custom_image(path):
            QMessageBox.warning(
                self,
                "Ảnh không hợp lệ",
                "Berry không đọc được ảnh này. Bạn thử chọn PNG, JPG, JPEG hoặc WEBP nhé.",
            )

    def _confirm_pending_image(self) -> None:
        if self._pending_path is None:
            return
        key = self._store.import_image(self._pending_path)
        if not key:
            QMessageBox.warning(
                self,
                "Không lưu được ảnh",
                "Berry không thể sao chép ảnh vào thư mục dữ liệu. Ảnh gốc không bị thay đổi.",
            )
            return
        self._pending_path = None
        self._pending_frame.hide()
        self._values["background"] = key
        self._rebuild_library()
        self._push()
        self._refresh_preview()

    def _cancel_pending_image(self) -> None:
        self._pending_path = None
        self._pending_frame.hide()
        self._refresh_preview()

    def _delete_current_custom(self) -> None:
        key = self._values["background"]
        if not key.startswith("custom:"):
            return
        reply = QMessageBox.question(
            self,
            "Xóa ảnh khỏi thư viện",
            "Xóa bản sao ảnh này khỏi thư viện cá nhân của Berry?\n"
            "Ảnh gốc trên máy của bạn không bị ảnh hưởng.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self._store.delete_custom(key)
        self._thumb_cache.pop(key, None)
        self._values["background"] = DEFAULT_APPEARANCE["background"]
        self._rebuild_library()
        self._push()
        self._refresh_preview()

    def _reset_default(self) -> None:
        self._pending_path = None
        self._pending_frame.hide()
        self._values = normalize_appearance(DEFAULT_APPEARANCE)
        self._sync_controls()
        self._rebuild_library()
        self._push()
        self._refresh_preview()

    # -- đóng panel ------------------------------------------------------
    def _release_previews(self) -> None:
        self._thumb_cache.clear()
        self._preview_image = None

    def accept(self) -> None:  # noqa: N802 - Qt API
        self._accepted = True
        self._release_previews()
        super().accept()

    def reject(self) -> None:  # noqa: N802 - Qt API
        if not self._accepted:
            self._apply_callback(dict(self._initial), True)
        self._release_previews()
        super().reject()
