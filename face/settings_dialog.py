"""Hộp thoại cài đặt hợp nhất cho Berry AI.

Không tạo cửa sổ cài đặt riêng; mở rộng trực tiếp ``SettingsDialog`` bằng
3 tab:
1. Hành vi & Hiển thị (Voice, Eye Tracking, Idle, Lip Sync, Proactive, Quiet Hours).
2. Trí thông minh & Tính cách (Memory, Context Intelligence, Emotional Response, 6 Traits).
3. Quản lý ký ức (Xem, tìm kiếm, sửa, xóa từng ký ức, xóa toàn bộ có xác nhận).

Trả về dict tương thích ngược hoàn toàn với ``data/face_config.json`` cũ.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core import config as config_module
from core import memory as memory_module
from core import personality as personality_module

STYLE = """
QDialog { background: #0d1018; color: #e6f4ff; }
QLabel { color: #cfe6f7; }
QCheckBox { color: #e6f4ff; }
QTabWidget::pane { border: 1px solid #243347; border-radius: 8px; padding: 6px; }
QTabBar::tab {
    background: #141a26; color: #b9d4ec; padding: 6px 12px;
    border: 1px solid #243347; border-top-left-radius: 6px; border-top-right-radius: 6px;
}
QTabBar::tab:selected { background: #1d293b; color: #7ae0ff; }
QComboBox, QSpinBox, QLineEdit, QListWidget {
    background: #151b27; color: #e6f4ff;
    border: 1px solid #2c3d52; border-radius: 8px; padding: 4px 8px;
}
QPushButton {
    background: #17202e; color: #d8ecff;
    border: 1px solid #2b3c52; border-radius: 8px; padding: 5px 12px;
}
QPushButton:hover { border-color: #50dcff; }
"""

_TRAIT_LABELS: dict[str, str] = {
    "curiosity": "Tò mò (Curious):",
    "playfulness": "Tinh nghịch (Playful):",
    "calm": "Điềm tĩnh (Calm):",
    "caring": "Quan tâm (Caring):",
    "analytical": "Phân tích (Analytical):",
    "assertive": "Chính kiến / Phản biện (Assertive):",
}


class SettingsDialog(QDialog):
    def __init__(
        self,
        values: dict,
        parent=None,
        *,
        db_path=None,
        initial_tab: int = 0,
    ) -> None:
        super().__init__(parent)
        self._db_path = db_path
        comm_init = config_module.CommunicationSettings.from_dict(values)
        self.setWindowTitle(f"{comm_init.char_name} — Cài đặt")
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self.setStyleSheet(STYLE)
        self.setMinimumWidth(480)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)

        tabs = QTabWidget(self)
        tabs.addTab(self._build_behavior_tab(values), "Hành vi & Hiển thị")
        tabs.addTab(self._build_intelligence_tab(values), "Trí thông minh & Tính cách")
        tabs.addTab(self._build_memory_tab(), "Quản lý ký ức")
        tabs.addTab(self._build_communication_tab(values), "Giao tiếp & Xưng hô")
        if 0 <= int(initial_tab) < tabs.count():
            tabs.setCurrentIndex(int(initial_tab))
        self._tabs = tabs
        layout.addWidget(tabs)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _build_behavior_tab(self, values: dict) -> QWidget:
        page = QWidget(self)
        form = QFormLayout(page)
        form.setSpacing(7)

        self._voice = QCheckBox("Bật giọng nói")
        self._voice.setChecked(bool(values.get("voice_enabled", True)))
        form.addRow(self._voice)

        self._quiet = QCheckBox("Chế độ yên lặng (không tự nói)")
        self._quiet.setChecked(bool(values.get("quiet_mode", False)))
        form.addRow(self._quiet)

        self._proactive = QCheckBox("Bật trò chuyện chủ động (Proactive Companion)")
        self._proactive.setChecked(bool(values.get("proactive_enabled", True)))
        form.addRow(self._proactive)

        self._return_greeting = QCheckBox("Chào khi khởi động / người dùng quay lại")
        self._return_greeting.setChecked(
            bool(
                values.get(
                    "return_greeting_enabled",
                    values.get("proactive_greeting", True),
                )
            )
        )
        form.addRow(self._return_greeting)

        self._eye_tracking = QCheckBox("Nhìn theo con trỏ chuột (Smart Eye Tracking)")
        self._eye_tracking.setChecked(bool(values.get("eye_tracking_enabled", True)))
        form.addRow(self._eye_tracking)

        self._idle_behavior = QCheckBox("Hành vi tự nhiên khi rảnh / buồn ngủ")
        self._idle_behavior.setChecked(bool(values.get("idle_behavior_enabled", True)))
        form.addRow(self._idle_behavior)

        self._lip_sync = QCheckBox("Đồng bộ chuyển động miệng theo giọng nói (Lip Sync)")
        self._lip_sync.setChecked(bool(values.get("lip_sync_enabled", True)))
        form.addRow(self._lip_sync)

        self._camera = QCheckBox("Bật camera quan sát (chỉ xử lý local, không lưu ảnh)")
        self._camera.setChecked(bool(values.get("camera_enabled", False)))
        form.addRow(self._camera)

        self._toolbar = QCheckBox("Hiện thanh công cụ khi rê chuột")
        self._toolbar.setChecked(bool(values.get("toolbar_enabled", True)))
        form.addRow(self._toolbar)

        self._idle = QSpinBox()
        self._idle.setRange(10, 600)
        self._idle.setSuffix(" giây")
        self._idle.setValue(int(values.get("idle_timeout", 30)))
        form.addRow("Chuyển sang rảnh sau:", self._idle)

        self._sleep = QSpinBox()
        self._sleep.setRange(60, 3600)
        self._sleep.setSuffix(" giây")
        self._sleep.setValue(
            int(values.get("sleep_timeout", values.get("resting_timeout", 180)))
        )
        form.addRow("Chuyển sang ngủ sau:", self._sleep)

        self._proactive_level = QComboBox()
        self._proactive_level.addItem("Cao (HIGH — mặc định, 10–40s)", "HIGH")
        self._proactive_level.addItem("Trung bình (MEDIUM)", "MEDIUM")
        self._proactive_level.addItem("Thấp (LOW)", "LOW")
        self._proactive_level.addItem("Tắt (OFF)", "OFF")
        saved_level = str(values.get("proactive_level", "HIGH")).strip().upper()
        level_idx = self._proactive_level.findData(saved_level)
        self._proactive_level.setCurrentIndex(level_idx if level_idx >= 0 else 0)
        form.addRow("Mức độ chủ động:", self._proactive_level)

        self._proactive_cooldown = QSpinBox()
        self._proactive_cooldown.setRange(10, 300)
        self._proactive_cooldown.setSuffix(" giây")
        self._proactive_cooldown.setValue(int(values.get("proactive_cooldown", 15)))
        form.addRow("Khoảng nghỉ chủ động:", self._proactive_cooldown)

        self._quiet_hours_enabled = QCheckBox("Bật giờ yên tĩnh (Quiet Hours)")
        self._quiet_hours_enabled.setChecked(
            bool(values.get("quiet_hours_enabled", False))
        )
        form.addRow(self._quiet_hours_enabled)

        qh_row = QHBoxLayout()
        qh_row.setSpacing(6)
        self._quiet_start = QSpinBox()
        self._quiet_start.setRange(0, 23)
        self._quiet_start.setSuffix("h")
        self._quiet_start.setValue(int(values.get("quiet_hours_start", 23)))
        self._quiet_end = QSpinBox()
        self._quiet_end.setRange(0, 23)
        self._quiet_end.setSuffix("h")
        self._quiet_end.setValue(int(values.get("quiet_hours_end", 7)))
        qh_row.addWidget(QLabel("Từ"))
        qh_row.addWidget(self._quiet_start)
        qh_row.addWidget(QLabel("đến"))
        qh_row.addWidget(self._quiet_end)
        form.addRow("Khung giờ yên tĩnh:", qh_row)

        self._mode = QComboBox()
        self._mode.addItem("Desktop Companion (nổi trên desktop)", "desktop")
        self._mode.addItem("Window Mode (cửa sổ thường)", "window")
        index = 1 if values.get("display_mode") == "window" else 0
        self._mode.setCurrentIndex(index)
        form.addRow("Chế độ hiển thị:", self._mode)
        return page

    def _build_intelligence_tab(self, values: dict) -> QWidget:
        page = QWidget(self)
        form = QFormLayout(page)
        form.setSpacing(8)

        self._memory_enabled = QCheckBox("Bật bộ nhớ dài hạn (Long-Term Memory)")
        self._memory_enabled.setChecked(bool(values.get("memory_enabled", True)))
        form.addRow(self._memory_enabled)

        self._memory_retention = QSpinBox()
        self._memory_retention.setRange(0, 3650)
        self._memory_retention.setSuffix(" ngày (0 = giữ mãi)")
        self._memory_retention.setValue(int(values.get("memory_retention_days", 90)))
        form.addRow("Lưu giữ ký ức tạm:", self._memory_retention)

        self._context_intel = QCheckBox("Bật nhận biết ngữ cảnh (Context Intelligence)")
        self._context_intel.setChecked(
            bool(values.get("context_intelligence_enabled", True))
        )
        form.addRow(self._context_intel)

        self._emotional_resp = QCheckBox("Bật phản hồi cảm xúc mô phỏng (Emotional Response)")
        self._emotional_resp.setChecked(
            bool(values.get("emotional_response_enabled", True))
        )
        form.addRow(self._emotional_resp)

        section = QLabel("Cấu hình tính cách (10% – 95%):")
        section.setStyleSheet("color:#7ae0ff;font-weight:600;margin-top:6px;")
        form.addRow(section)

        saved_traits = values.get("personality_traits")
        if not isinstance(saved_traits, dict):
            saved_traits = {}
        self._trait_boxes: dict[str, QSpinBox] = {}
        for trait in personality_module.CONFIGURABLE_TRAITS:
            default_val = personality_module.TRAIT_DEFAULTS.get(trait, 0.65)
            raw_val = saved_traits.get(trait, default_val)
            try:
                pct = int(round(max(0.10, min(0.95, float(raw_val))) * 100))
            except (TypeError, ValueError):
                pct = int(round(default_val * 100))
            spin = QSpinBox()
            spin.setRange(10, 95)
            spin.setSuffix("%")
            spin.setValue(pct)
            self._trait_boxes[trait] = spin
            form.addRow(_TRAIT_LABELS.get(trait, trait), spin)
        return page

    def _build_memory_tab(self) -> QWidget:
        page = QWidget(self)
        vbox = QVBoxLayout(page)
        vbox.setSpacing(8)

        search_row = QHBoxLayout()
        self._mem_search = QLineEdit()
        self._mem_search.setPlaceholderText("Tìm kiếm ký ức...")
        self._mem_search.textChanged.connect(self.refresh_memory_list)
        btn_refresh = QPushButton("Làm mới")
        btn_refresh.clicked.connect(self.refresh_memory_list)
        search_row.addWidget(self._mem_search)
        search_row.addWidget(btn_refresh)
        vbox.addLayout(search_row)

        self._mem_list = QListWidget()
        self._mem_list.setMinimumHeight(200)
        vbox.addWidget(self._mem_list)

        btn_row = QHBoxLayout()
        btn_edit = QPushButton("Sửa")
        btn_edit.clicked.connect(self._edit_selected_memory)
        btn_delete = QPushButton("Xóa")
        btn_delete.clicked.connect(self._delete_selected_memory)
        btn_clear = QPushButton("Xóa tất cả...")
        btn_clear.clicked.connect(self._clear_all_memories)
        btn_row.addWidget(btn_edit)
        btn_row.addWidget(btn_delete)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_clear)
        vbox.addLayout(btn_row)

        self.refresh_memory_list()
        return page

    def refresh_memory_list(self) -> None:
        self._mem_list.clear()
        query = self._mem_search.text().strip()
        rows = memory_module.search_memories(
            query, active_only=True, limit=100, db_path=self._db_path
        )
        for row in rows:
            tier = str(row.get("tier") or "long_term")
            pin = "★ " if row.get("pinned") else ""
            label = f"{pin}[{tier}] {row.get('content', '')}"
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, int(row["id"]))
            item.setData(Qt.ItemDataRole.UserRole + 1, str(row.get("content") or ""))
            self._mem_list.addItem(item)

    def _edit_selected_memory(self) -> None:
        item = self._mem_list.currentItem()
        if item is None:
            return
        mem_id = int(item.data(Qt.ItemDataRole.UserRole))
        old_text = str(item.data(Qt.ItemDataRole.UserRole + 1) or "")
        new_text, ok = QInputDialog.getText(
            self, "Sửa ký ức", "Nội dung ký ức:", text=old_text
        )
        if ok and new_text.strip():
            memory_module.update_memory(mem_id, new_text.strip(), db_path=self._db_path)
            self.refresh_memory_list()

    def _delete_selected_memory(self) -> None:
        item = self._mem_list.currentItem()
        if item is None:
            return
        mem_id = int(item.data(Qt.ItemDataRole.UserRole))
        memory_module.delete_memory_by_id(mem_id, force=True, db_path=self._db_path)
        self.refresh_memory_list()

    def _clear_all_memories(self) -> None:
        reply = QMessageBox.question(
            self,
            "Xác nhận xóa ký ức",
            "Bạn có chắc muốn xóa toàn bộ ký ức đang lưu (không tự xóa backup cũ)?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            memory_module.clear_all_memories(
                confirm=True, include_pinned=False, db_path=self._db_path
            )
            self.refresh_memory_list()

    def _build_communication_tab(self, values: dict) -> QWidget:
        page = QWidget(self)
        root = QVBoxLayout(page)
        root.setSpacing(8)

        comm = config_module.CommunicationSettings.from_dict(values)
        form = QFormLayout()
        form.setSpacing(7)

        self._comm_char_name = QLineEdit(comm.char_name)
        self._comm_char_name.setMaxLength(config_module.COMM_NAME_MAX_LEN)
        self._comm_char_name.setPlaceholderText("Mặc định: Berry")
        form.addRow("Tên nhân vật:", self._comm_char_name)

        note = QLabel(
            "Đổi tên sẽ cập nhật lời thoại & hiển thị; từ khóa gọi dậy qua mic vẫn giữ là 'Berry'."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #8fb3cc; font-size: 11px;")
        form.addRow("", note)

        self._comm_user_name = QLineEdit(comm.user_name)
        self._comm_user_name.setMaxLength(config_module.COMM_NAME_MAX_LEN)
        self._comm_user_name.setPlaceholderText("Để trống nếu không muốn gọi tên riêng")
        form.addRow("Tên / biệt danh của bạn:", self._comm_user_name)

        self._comm_preset = QComboBox()
        for key, label in config_module.COMM_PRESET_LABELS:
            self._comm_preset.addItem(label, key)
        p_idx = self._comm_preset.findData(comm.preset)
        self._comm_preset.setCurrentIndex(max(0, p_idx))
        form.addRow("Mẫu xưng hô nhanh:", self._comm_preset)

        self._comm_bot_pronoun = QLineEdit(comm.bot_pronoun)
        self._comm_bot_pronoun.setMaxLength(config_module.COMM_PRONOUN_MAX_LEN)
        self._comm_bot_pronoun.setPlaceholderText("Mặc định: mình")
        form.addRow("Nhân vật tự xưng:", self._comm_bot_pronoun)

        self._comm_user_pronoun = QLineEdit(comm.user_pronoun)
        self._comm_user_pronoun.setMaxLength(config_module.COMM_PRONOUN_MAX_LEN)
        self._comm_user_pronoun.setPlaceholderText("Mặc định: bạn")
        form.addRow("Gọi bạn là:", self._comm_user_pronoun)

        root.addLayout(form)

        preview_title = QLabel("Xem trước trực tiếp:")
        preview_title.setStyleSheet("font-weight: bold; color: #7ae0ff;")
        root.addWidget(preview_title)

        self._comm_preview = QLabel("")
        self._comm_preview.setWordWrap(True)
        self._comm_preview.setStyleSheet(
            "background: #121926; border: 1px solid #26384f; "
            "border-radius: 8px; padding: 8px 10px; color: #e6f4ff;"
        )
        root.addWidget(self._comm_preview)

        self._reset_chat_cb = QCheckBox("Bắt đầu đoạn chat mới sau khi lưu")
        self._reset_chat_cb.setChecked(False)
        root.addWidget(self._reset_chat_cb)

        btn_row = QHBoxLayout()
        btn_reset = QPushButton("Khôi phục mặc định")
        btn_reset.clicked.connect(self._reset_communication_defaults)
        btn_row.addWidget(btn_reset)
        btn_row.addStretch(1)
        root.addLayout(btn_row)
        root.addStretch(1)

        self._comm_syncing = False
        self._comm_preset.currentIndexChanged.connect(self._on_comm_preset_changed)
        self._comm_bot_pronoun.textEdited.connect(self._on_comm_pronoun_edited)
        self._comm_user_pronoun.textEdited.connect(self._on_comm_pronoun_edited)
        self._comm_char_name.textChanged.connect(self._refresh_comm_preview)
        self._comm_user_name.textChanged.connect(self._refresh_comm_preview)
        self._comm_bot_pronoun.textChanged.connect(self._refresh_comm_preview)
        self._comm_user_pronoun.textChanged.connect(self._refresh_comm_preview)
        self._refresh_comm_preview()
        return page

    def _current_comm_settings(self) -> config_module.CommunicationSettings:
        return config_module.CommunicationSettings.from_dict(
            {
                "char_name": self._comm_char_name.text(),
                "user_name": self._comm_user_name.text(),
                "preset": self._comm_preset.currentData() or "custom",
                "bot_pronoun": self._comm_bot_pronoun.text(),
                "user_pronoun": self._comm_user_pronoun.text(),
            }
        )

    def _on_comm_preset_changed(self) -> None:
        if getattr(self, "_comm_syncing", False):
            return
        key = str(self._comm_preset.currentData() or "")
        if key in config_module.COMM_PRESETS:
            bot_p, user_p = config_module.COMM_PRESETS[key]
            self._comm_syncing = True
            try:
                self._comm_bot_pronoun.setText(bot_p)
                self._comm_user_pronoun.setText(user_p)
            finally:
                self._comm_syncing = False
        self._refresh_comm_preview()

    def _on_comm_pronoun_edited(self) -> None:
        if getattr(self, "_comm_syncing", False):
            return
        idx = self._comm_preset.findData("custom")
        if idx >= 0 and self._comm_preset.currentIndex() != idx:
            self._comm_syncing = True
            try:
                self._comm_preset.setCurrentIndex(idx)
            finally:
                self._comm_syncing = False
        self._refresh_comm_preview()

    def _reset_communication_defaults(self) -> None:
        self._comm_syncing = True
        try:
            self._comm_char_name.setText(config_module.COMM_DEFAULT_CHAR_NAME)
            self._comm_user_name.setText("")
            idx = self._comm_preset.findData("friendly")
            if idx >= 0:
                self._comm_preset.setCurrentIndex(idx)
            self._comm_bot_pronoun.setText(config_module.COMM_DEFAULT_BOT_PRONOUN)
            self._comm_user_pronoun.setText(config_module.COMM_DEFAULT_USER_PRONOUN)
        finally:
            self._comm_syncing = False
        self._refresh_comm_preview()

    def _refresh_comm_preview(self) -> None:
        comm = self._current_comm_settings()
        greet, pout = config_module.preview_communication_lines(comm)
        self._comm_preview.setText(f"• Chào: {greet}\n• Bắt chuyện: {pout}")

    def values(self) -> dict:
        traits = {
            name: round(box.value() / 100.0, 2)
            for name, box in self._trait_boxes.items()
        }
        comm = self._current_comm_settings()
        return {
            "voice_enabled": self._voice.isChecked(),
            "quiet_mode": self._quiet.isChecked(),
            "proactive_enabled": self._proactive.isChecked(),
            "return_greeting_enabled": self._return_greeting.isChecked(),
            "proactive_greeting": self._return_greeting.isChecked(),
            "eye_tracking_enabled": self._eye_tracking.isChecked(),
            "idle_behavior_enabled": self._idle_behavior.isChecked(),
            "lip_sync_enabled": self._lip_sync.isChecked(),
            "camera_enabled": self._camera.isChecked(),
            "toolbar_enabled": self._toolbar.isChecked(),
            "idle_timeout": self._idle.value(),
            "sleep_timeout": self._sleep.value(),
            "resting_timeout": self._sleep.value(),
            "proactive_level": self._proactive_level.currentData(),
            "proactive_cooldown": self._proactive_cooldown.value(),
            "quiet_hours_enabled": self._quiet_hours_enabled.isChecked(),
            "quiet_hours_start": self._quiet_start.value(),
            "quiet_hours_end": self._quiet_end.value(),
            "display_mode": self._mode.currentData(),
            "memory_enabled": self._memory_enabled.isChecked(),
            "memory_retention_days": self._memory_retention.value(),
            "context_intelligence_enabled": self._context_intel.isChecked(),
            "emotional_response_enabled": self._emotional_resp.isChecked(),
            "personality_traits": traits,
            "communication": comm.to_dict(),
            "reset_chat_after_save": self._reset_chat_cb.isChecked(),
        }
