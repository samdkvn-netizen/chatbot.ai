"""
Hệ thống điều khiển chớp mắt Berry AI (nâng cấp).

8 loại chớp mắt:
1. normal      - chớp bình thường
2. slow        - chớp chậm
3. double      - chớp hai lần liên tiếp
4. quick       - chớp nhanh
5. left_wink   - nháy mắt trái
6. right_wink  - nháy mắt phải
7. thinking    - chớp khi suy nghĩ (nhẹ, hơi lâu)
8. sleepy      - chớp chậm, mí mắt khép lâu hơn (có plateau)

Cơ chế:
- Chạy theo delta time (dt), không dùng time.time() nên không lệch khi FPS dao động.
- Mí mắt đóng/mở theo tiến trình liên tục với easing (sin / plateau).
- Lập lịch: khoảng nghỉ ngẫu nhiên giữa các lần chớp, có thể lấy từ
  khoảng blink_interval của cảm xúc (FaceCanvas truyền vào).
- Không xung đột: chỉ một nhịp chớp hoạt động tại một thời điểm.

Không phụ thuộc Qt -> kiểm thử headless được.
"""

from __future__ import annotations

import math
import random
from typing import Optional, Tuple

BLINK_DURATIONS: dict[str, float] = {
    "normal": 0.30,
    "slow": 0.80,
    "quick": 0.15,
    "left_wink": 0.30,
    "right_wink": 0.30,
    "thinking": 0.50,
    "sleepy": 1.10,
}

BLINK_WEIGHTS: list[tuple[str, float]] = [
    ("normal", 0.48),
    ("slow", 0.12),
    ("double", 0.14),
    ("quick", 0.10),
    ("left_wink", 0.05),
    ("right_wink", 0.05),
    ("thinking", 0.04),
    ("sleepy", 0.02),
]

VALID_TYPES = frozenset(BLINK_DURATIONS)

DOUBLE_GAP = 0.12

DEFAULT_INTERVAL: Tuple[float, float] = (2.5, 6.0)


def _close_amount(progress: float, sleepy: bool) -> float:
    """Mức khép mí mắt 0..1 tại tiến độ progress (0..1).

    Normal: sin(pi*p) - đóng rồi mở, mượt.
    Sleepy: sin tăng nhanh và giữ mức 1 lâu hơn (plateau).
    """
    p = max(0.0, min(1.0, progress))
    if sleepy:
        v = math.sin(math.pi * p) * 1.8
        return min(1.0, v)
    return math.sin(math.pi * p)


class BlinkController:
    """Bộ lập lịch + điều khiển chớp mắt theo delta time."""

    def __init__(self, rng: random.Random | None = None) -> None:
        self._rng = rng or random.Random()

        self._type: str = "none"
        self._eye: str = "none"
        self._progress: float = 0.0
        self._duration: float = 0.3
        self._sleepy: bool = False

        self._pending: list[str] = []
        self._gap_timer: float = 0.0

        self._next_in: float = self._rng.uniform(*DEFAULT_INTERVAL)
        self._interval: Tuple[float, float] = DEFAULT_INTERVAL
        self._duration_scale: float = 1.0

        self._open_left: float = 1.0
        self._open_right: float = 1.0


    def set_timing(self, interval: Tuple[float, float] | None = None,
                   duration_scale: float | None = None) -> None:
        """Đặt khoảng chờ và hệ số thời lượng (từ cảm xúc hiện tại)."""
        if interval is not None:
            lo, hi = interval
            self._interval = (max(0.8, lo), max(1.2, hi))
        if duration_scale is not None:
            self._duration_scale = max(0.4, min(2.5, duration_scale))


    def trigger(self, blink_type: str) -> bool:
        """Ra lệnh một loại chớp cụ thể ngay lập tức. Trả về True nếu nhận."""
        if blink_type not in VALID_TYPES:
            return False
        self._start(blink_type)
        return True

    def stop(self) -> None:
        """Hủy nhịp đang chạy và hàng đợi (không nhắm cưỡng bức)."""
        self._type = "none"
        self._eye = "none"
        self._pending.clear()
        self._gap_timer = 0.0
        self._open_left = self._open_right = 1.0
        self._next_in = self._rng.uniform(*self._interval)


    def update(self, dt: float) -> None:
        """Cập nhật trạng thái. ``dt`` = giây (thực tế)."""
        dt = max(0.0, min(0.1, dt))

        if self._type != "none":
            self._progress += dt / max(0.05, self._duration)
            if self._progress >= 1.0:
                self._finish()
            else:
                self._apply_progress()
                return

        if self._gap_timer > 0.0:
            self._gap_timer -= dt
            if self._gap_timer <= 0.0 and self._pending:
                self._start(self._pending.pop(0))
            return

        if self._pending:
            self._gap_timer = DOUBLE_GAP
            return

        self._next_in -= dt
        if self._next_in <= 0.0:
            self._start(self._weighted_pick())
            self._next_in = self._rng.uniform(*self._interval)

        self._apply_progress()


    @property
    def open_left(self) -> float:
        """Độ mở mắt trái 0..1 (nhân với độ mở cơ bản khi vẽ)."""
        return self._open_left

    @property
    def open_right(self) -> float:
        """Độ mở mắt phải 0..1."""
        return self._open_right

    @property
    def blink_type(self) -> str:
        return self._type

    @property
    def eye(self) -> str:
        return self._eye

    def is_blinking(self) -> bool:
        return self._type != "none"


    def _start(self, blink_type: str) -> None:
        if self._type != "none":
            return
        if blink_type == "double":
            blink_type = "normal"
            self._pending.append("normal")
        self._type = blink_type
        self._sleepy = blink_type == "sleepy"
        self._duration = BLINK_DURATIONS[blink_type] * self._duration_scale
        self._progress = 0.0
        if blink_type == "left_wink":
            self._eye = "left"
        elif blink_type == "right_wink":
            self._eye = "right"
        else:
            self._eye = "both"

    def _finish(self) -> None:
        self._type = "none"
        self._eye = "none"
        self._progress = 0.0
        self._open_left = self._open_right = 1.0

    def _apply_progress(self) -> None:
        if self._type == "none":
            self._open_left = self._open_right = 1.0
            return
        closed = _close_amount(self._progress, self._sleepy)
        if self._eye == "left":
            self._open_left = 1.0 - closed
            self._open_right = 1.0
        elif self._eye == "right":
            self._open_left = 1.0
            self._open_right = 1.0 - closed
        else:
            self._open_left = 1.0 - closed
            self._open_right = 1.0 - closed

    def _weighted_pick(self) -> str:
        total = sum(w for _, w in BLINK_WEIGHTS)
        r = self._rng.random() * total
        for name, w in BLINK_WEIGHTS:
            r -= w
            if r <= 0:
                return name
        return "normal"


_global_blink_controller: Optional[BlinkController] = None


def get_blink_controller() -> BlinkController:
    """Lấy singleton BlinkController instance."""
    global _global_blink_controller
    if _global_blink_controller is None:
        _global_blink_controller = BlinkController()
    return _global_blink_controller


def reset_blink_controller() -> None:
    """Reset singleton blink controller."""
    global _global_blink_controller
    _global_blink_controller = None
