"""
Hệ thống điều khiển ánh mắt Berry AI (nâng cấp).

Cung cấp:
- 9 hướng nhìn rõ ràng (chính diện, 4 hướng chính, 4 hướng chéo)
- Saccades (liếc nhanh) + micro-saccades (dao động nhỏ khi nhìn cố định)
- Ambient gaze (khi idle) / Focused gaze (khi tương tác)
- Tham số cảm xúc (pupil scale, eyelid, gaze bias, asymmetry...) có nội suy
- Chuyển tiếp mượt theo delta time, clamp trong vùng mắt an toàn

Toàn bộ hoạt động trong hệ tọa độ ảo 100x64 của khuôn mặt (giống screen_face).
Không phụ thuộc Qt -> có thể kiểm thử thuần Python.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Optional, Tuple


GAZE_CENTER = (0.0, 0.0)
GAZE_LEFT = (-5.0, 0.0)
GAZE_RIGHT = (5.0, 0.0)
GAZE_UP = (0.0, -2.5)
GAZE_DOWN = (0.0, 2.5)
GAZE_UP_LEFT = (-4.0, -2.0)
GAZE_UP_RIGHT = (4.0, -2.0)
GAZE_DOWN_LEFT = (-4.0, 2.0)
GAZE_DOWN_RIGHT = (4.0, 2.0)

ALL_GAZE: tuple[tuple[float, float], ...] = (
    GAZE_CENTER,
    GAZE_LEFT,
    GAZE_RIGHT,
    GAZE_UP,
    GAZE_DOWN,
    GAZE_UP_LEFT,
    GAZE_UP_RIGHT,
    GAZE_DOWN_LEFT,
    GAZE_DOWN_RIGHT,
)

GAZE_MAX_X = 5.5
GAZE_MAX_Y = 3.5

GAZE_DAMPING = 0.14
GAZE_MIN_INTERVAL = 0.45
MICRO_SACCADE_INTERVAL = (1.2, 3.5)
SACCADE_OVERSHOOT_CHANCE = 0.25
GAZE_HOLD_RANGE = (0.9, 2.6)


def ease_in_out(u: float) -> float:
    """Smoothstep."""
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v



@dataclass
class EyeEmotion:
    """Bộ tham số biểu diễn một cảm xúc qua ánh mắt.

    Mọi giá trị đều có khoảng giới hạn để không phá hình dạng mắt neon.
    """
    eye_openness: float = 1.0
    eyelid_top: float = 0.0
    eyelid_bottom: float = 0.0
    eyelid_tilt: float = 0.0
    pupil_scale: float = 1.0
    gaze_bias_x: float = 0.0
    gaze_bias_y: float = 0.0
    gaze_speed: float = 1.0
    gaze_stability: float = 1.0
    blink_interval: Tuple[float, float] = (2.5, 6.0)
    blink_duration: float = 0.16
    asymmetry: float = 0.0
    idle_gaze_freq: float = 1.0


EMOTION_PRESETS: dict[str, EyeEmotion] = {
    "HAPPY":        EyeEmotion(eye_openness=1.06, pupil_scale=1.10, gaze_speed=1.25, gaze_stability=0.9, blink_interval=(2.2, 5.0), asymmetry=0.05),
    "EXCITED":      EyeEmotion(eye_openness=1.14, pupil_scale=1.22, gaze_speed=1.5, gaze_stability=0.6, blink_interval=(3.0, 6.5), asymmetry=0.08),
    "CURIOUS":      EyeEmotion(eye_openness=1.12, eyelid_top=-0.06, pupil_scale=1.12, gaze_bias_x=0.35, gaze_bias_y=-0.25, gaze_speed=1.35, gaze_stability=0.6, asymmetry=0.10),
    "PLAYFUL":      EyeEmotion(eye_openness=1.04, eyelid_top=0.08, pupil_scale=1.08, gaze_bias_x=0.5, gaze_speed=1.4, gaze_stability=0.7, asymmetry=0.14),
    "AFFECTIONATE": EyeEmotion(eye_openness=0.92, eyelid_top=0.16, pupil_scale=1.15, gaze_speed=0.8, blink_interval=(2.0, 4.5), blink_duration=0.22, asymmetry=0.06),
    "PROUD":        EyeEmotion(eye_openness=0.96, eyelid_top=0.12, eyelid_tilt=-0.18, pupil_scale=1.05, gaze_bias_x=-0.25, gaze_speed=0.9, asymmetry=0.10),
    "SAD":          EyeEmotion(eye_openness=0.85, eyelid_top=0.26, eyelid_tilt=0.22, pupil_scale=0.95, gaze_bias_y=0.55, gaze_speed=0.6, gaze_stability=1.3, blink_interval=(3.0, 6.5), blink_duration=0.24, idle_gaze_freq=0.5),
    "ANGRY":        EyeEmotion(eye_openness=0.80, eyelid_top=0.30, eyelid_bottom=0.18, eyelid_tilt=-0.30, pupil_scale=0.88, gaze_stability=1.8, blink_interval=(4.0, 8.0), idle_gaze_freq=0.3),
    "WORRIED":      EyeEmotion(eye_openness=1.02, eyelid_top=0.14, eyelid_tilt=0.16, pupil_scale=1.02, gaze_speed=1.2, gaze_stability=0.7, asymmetry=0.12),
    "DISAPPOINTED": EyeEmotion(eye_openness=0.88, eyelid_top=0.24, pupil_scale=0.92, gaze_bias_y=0.45, gaze_speed=0.7, blink_duration=0.22, idle_gaze_freq=0.5),
    "LONELY":       EyeEmotion(eye_openness=0.90, eyelid_top=0.20, pupil_scale=0.95, gaze_bias_x=-0.35, gaze_speed=0.7, blink_interval=(3.5, 7.0), blink_duration=0.24, idle_gaze_freq=0.6),
    "FRUSTRATED":   EyeEmotion(eye_openness=0.86, eyelid_top=0.26, eyelid_bottom=0.12, eyelid_tilt=-0.20, pupil_scale=0.90, gaze_speed=1.1, gaze_stability=1.5, blink_interval=(4.0, 8.0), idle_gaze_freq=0.4),
    "THINKING":     EyeEmotion(eye_openness=0.94, eyelid_top=0.18, pupil_scale=1.02, gaze_bias_x=-0.6, gaze_bias_y=-0.35, gaze_speed=0.5, gaze_stability=1.6, blink_interval=(4.0, 9.0), blink_duration=0.28, idle_gaze_freq=0.4),
    "CONFUSED":     EyeEmotion(eye_openness=1.08, pupil_scale=1.05, gaze_speed=1.3, gaze_stability=0.5, asymmetry=0.16, idle_gaze_freq=1.3),
    "FOCUSED":      EyeEmotion(eye_openness=1.00, eyelid_top=0.08, pupil_scale=0.96, gaze_stability=2.2, blink_interval=(5.0, 10.0), idle_gaze_freq=0.2),
    "SURPRISED":    EyeEmotion(eye_openness=1.20, pupil_scale=1.35, gaze_stability=1.5, blink_interval=(4.0, 8.0), asymmetry=0.03, idle_gaze_freq=0.3),
    "SUSPICIOUS":   EyeEmotion(eye_openness=0.84, eyelid_top=0.28, eyelid_bottom=0.14, pupil_scale=0.88, gaze_bias_x=0.4, gaze_stability=1.6, blink_interval=(4.5, 9.0), asymmetry=0.12),
    "SHY":          EyeEmotion(eye_openness=0.80, eyelid_top=0.30, pupil_scale=1.00, gaze_bias_y=0.5, gaze_speed=0.6, blink_interval=(2.5, 5.5), asymmetry=0.18, idle_gaze_freq=0.5),
    "IDLE":         EyeEmotion(),
    "RELAXED":      EyeEmotion(eye_openness=0.94, eyelid_top=0.12, pupil_scale=1.02, gaze_speed=0.9, blink_interval=(2.5, 6.0), blink_duration=0.20),
    "SLEEPY":       EyeEmotion(eye_openness=0.62, eyelid_top=0.42, eyelid_bottom=0.10, pupil_scale=0.95, gaze_speed=0.4, gaze_stability=1.5, blink_interval=(1.8, 4.0), blink_duration=0.45, idle_gaze_freq=0.3),
    "DROWSY":       EyeEmotion(eye_openness=0.55, eyelid_top=0.48, eyelid_bottom=0.12, pupil_scale=0.92, gaze_speed=0.35, gaze_stability=1.8, blink_interval=(1.5, 3.5), blink_duration=0.55, idle_gaze_freq=0.2),
    "ATTENTIVE":    EyeEmotion(eye_openness=1.08, pupil_scale=1.08, gaze_stability=1.8, blink_interval=(4.0, 8.0), idle_gaze_freq=0.4),
    "DAYDREAMING":  EyeEmotion(eye_openness=0.90, eyelid_top=0.18, pupil_scale=1.05, gaze_bias_y=-0.4, gaze_speed=0.5, gaze_stability=1.2, blink_interval=(3.0, 7.0), blink_duration=0.25, idle_gaze_freq=0.6),
}

DEFAULT_EMOTION = "IDLE"



class GazeController:
    """Điều khiển hướng nhìn + tham số cảm xúc của đôi mắt Berry.

    Cấu trúc logic bên trong:
      - Gaze/Saccade/Micro-saccade: quản lý mục tiêu và quá trình chuyển tiếp
      - Ambient/Focused: chọn hành vi theo trạng thái
      - Emotion params: nội suy mượt về preset của cảm xúc hiện tại
    Chỉ cần gọi ``update(dt)`` mỗi frame rồi đọc các thuộc tính công khai.
    """

    def __init__(self, rng: random.Random | None = None) -> None:
        self._rng = rng or random.Random()

        self._current: list[float] = [0.0, 0.0]
        self._goal: tuple[float, float] = GAZE_CENTER
        self._hold: float = 1.5
        self._cooldown: float = 0.0
        self._saccade_cooldown: float = 0.0

        self._micro_timer: float = 2.0
        self._micro_offset: tuple[float, float] = (0.0, 0.0)
        self._micro_goal: tuple[float, float] = (0.0, 0.0)
        self._micro_life: float = 0.0

        self._focused: bool = False
        self._eye_tracking_enabled: bool = True
        self._cursor_active: float = 0.0
        self._interaction_mode: str = "IDLE"
        self._ambient_timer: float = 0.0
        self._ambient_next: float = 2.0
        self._ambient_queue: list[tuple[float, float]] = []

        self._emotion_name: str = DEFAULT_EMOTION
        self._emotion: EyeEmotion = dict_preset(DEFAULT_EMOTION)
        self._emotion_goal: EyeEmotion = dict_preset(DEFAULT_EMOTION)
        self._emotion_speed: float = 1.5


    def set_emotion(self, name: str) -> None:
        """Đặt cảm xúc (tên preset, ví dụ 'HAPPY'). Tên lạ -> IDLE."""
        name = (name or DEFAULT_EMOTION).upper()
        if name not in EMOTION_PRESETS:
            name = DEFAULT_EMOTION
        if name == self._emotion_name:
            return
        self._emotion_name = name
        self._emotion_goal = dict_preset(name)

    def emotion(self) -> str:
        return self._emotion_name

    def set_focused(self, focused: bool) -> None:
        """Bật/tắt chế độ tương tác (ưu tiên cao nhất)."""
        self._focused = bool(focused)
        if self._focused:
            self.look_at(GAZE_CENTER, hold=self._rng.uniform(2.0, 4.0), fast=True)
            self._ambient_queue.clear()
            self._ambient_timer = 0.0
            self._ambient_next = self._rng.uniform(3.0, 6.0)

    def is_focused(self) -> bool:
        return self._focused

    def set_eye_tracking_enabled(self, enabled: bool) -> None:
        """Bật/tắt chế độ nhìn theo con trỏ chuột."""
        self._eye_tracking_enabled = bool(enabled)
        if not self._eye_tracking_enabled:
            self.release_cursor_tracking()

    def release_cursor_tracking(self) -> None:
        """Ngừng theo dõi con trỏ và đưa ánh mắt trở về trạng thái tự nhiên mượt mà."""
        if self._cursor_active <= 0.0:
            return
        self._cursor_active = 0.0
        if self._interaction_mode not in ("THINKING", "SLEEPING"):
            self._goal = GAZE_CENTER
            self._hold = 0.8
            self._ambient_timer = 0.0
            self._ambient_queue.clear()

    def is_tracking_cursor(self) -> bool:
        return self._cursor_active > 0.0

    def eye_tracking_enabled(self) -> bool:
        return self._eye_tracking_enabled

    def set_interaction_mode(self, mode: str) -> None:
        """Đồng bộ hành vi ánh mắt theo trạng thái tương tác hiện tại."""
        clean = (mode or "IDLE").strip().upper()
        if clean == self._interaction_mode:
            return
        self._interaction_mode = clean
        if clean == "THINKING":
            self._cursor_active = 0.0
            self._ambient_queue.clear()
            self.look_at(GAZE_UP_LEFT, hold=2.5, fast=False)
        elif clean in ("SPEAKING", "LISTENING", "WAKING_UP"):
            self._ambient_queue.clear()
            self.look_at(GAZE_CENTER, hold=2.0, fast=True)
        elif clean == "SLEEPING":
            self._cursor_active = 0.0
            self._ambient_queue.clear()
            self.look_at((0.0, 1.5), hold=4.0, fast=False)

    def interaction_mode(self) -> str:
        return self._interaction_mode

    def track_cursor(
        self,
        norm_x: float,
        norm_y: float,
        *,
        hold: float = 1.6,
    ) -> tuple[float, float]:
        """Hướng ánh mắt mượt theo tọa độ chuẩn hóa của con trỏ (-1..1).

        Luôn giới hạn trong vùng mắt an toàn (``GAZE_MAX_X``, ``GAZE_MAX_Y``).
        Không lưu tọa độ chuột ra ngoài bộ nhớ tạm của khung hình.
        """
        if not self._eye_tracking_enabled:
            return self.gaze
        if self._interaction_mode in ("THINKING", "SLEEPING"):
            return self.gaze
        nx = clamp(float(norm_x), -1.0, 1.0)
        ny = clamp(float(norm_y), -1.0, 1.0)
        if abs(nx) < 0.04:
            nx = 0.0
        if abs(ny) < 0.04:
            ny = 0.0
        scale = 0.45 if self._interaction_mode == "SPEAKING" else 1.0
        tx, ty = self._clamp_in_eye((nx * GAZE_MAX_X * scale, ny * GAZE_MAX_Y * scale))
        self._goal = (tx, ty)
        self._cursor_active = clamp(float(hold), 0.3, 6.0)
        self._hold = self._cursor_active
        self._ambient_timer = 0.0
        self._ambient_queue.clear()
        return (tx, ty)

    def look_at(self, target: tuple[float, float], hold: float | None = None,
                fast: bool = False) -> None:
        """Ra lệnh nhìn một hướng cụ thể (được clamp trong vùng mắt)."""
        tx, ty = self._clamp_in_eye(target)
        self._goal = (tx, ty)
        self._hold = clamp(
            hold if hold is not None else self._rng.uniform(*GAZE_HOLD_RANGE),
            0.3, 8.0,
        )
        self._cooldown = GAZE_MIN_INTERVAL
        self._ambient_timer = 0.0
        self._ambient_next = max(self._ambient_next, self._hold + 0.5)
        if fast:
            self._saccade_cooldown = 0.0

    def look_direction(self, name: str, hold: float | None = None) -> None:
        """Nhìn theo tên hướng: 'center','left','right','up','down',
        'up_left','up_right','down_left','down_right'."""
        mapping = {
            "center": GAZE_CENTER, "left": GAZE_LEFT, "right": GAZE_RIGHT,
            "up": GAZE_UP, "down": GAZE_DOWN,
            "up_left": GAZE_UP_LEFT, "up_right": GAZE_UP_RIGHT,
            "down_left": GAZE_DOWN_LEFT, "down_right": GAZE_DOWN_RIGHT,
        }
        target = mapping.get(name)
        if target is not None:
            self.look_at(target, hold=hold)

    def update(self, dt: float) -> None:
        """Cập nhật mỗi frame. ``dt`` = giây (thực tế, không giả định cố định)."""
        dt = clamp(dt, 0.0, 0.1)
        self._cooldown = max(0.0, self._cooldown - dt)
        self._saccade_cooldown = max(0.0, self._saccade_cooldown - dt)

        self._update_emotion(dt)
        self._update_ambient(dt)
        self._update_micro(dt)
        self._apply_goal(dt)


    @property
    def gaze(self) -> tuple[float, float]:
        """Hướng nhìn hiện tại (px ảo, đã clamp, gồm micro-saccade)."""
        g = self._clamp_in_eye((
            self._current[0] + self._micro_offset[0],
            self._current[1] + self._micro_offset[1],
        ))
        return g

    @property
    def emotion_params(self) -> EyeEmotion:
        """Tham số cảm xúc đã nội suy (dùng cho vẽ)."""
        return self._emotion


    def _update_emotion(self, dt: float) -> None:
        cur, goal = self._emotion, self._emotion_goal
        k = clamp(dt * self._emotion_speed * 2.0, 0.0, 1.0)
        cur.eye_openness = _lerp(cur.eye_openness, goal.eye_openness, k)
        cur.eyelid_top = _lerp(cur.eyelid_top, goal.eyelid_top, k)
        cur.eyelid_bottom = _lerp(cur.eyelid_bottom, goal.eyelid_bottom, k)
        cur.eyelid_tilt = _lerp(cur.eyelid_tilt, goal.eyelid_tilt, k)
        cur.pupil_scale = _lerp(cur.pupil_scale, goal.pupil_scale, k)
        cur.gaze_bias_x = _lerp(cur.gaze_bias_x, goal.gaze_bias_x, k)
        cur.gaze_bias_y = _lerp(cur.gaze_bias_y, goal.gaze_bias_y, k)
        cur.gaze_speed = _lerp(cur.gaze_speed, goal.gaze_speed, k)
        cur.gaze_stability = _lerp(cur.gaze_stability, goal.gaze_stability, k)
        cur.blink_duration = _lerp(cur.blink_duration, goal.blink_duration, k)
        cur.asymmetry = _lerp(cur.asymmetry, goal.asymmetry, k)
        cur.idle_gaze_freq = _lerp(cur.idle_gaze_freq, goal.idle_gaze_freq, k)
        cur.blink_interval = (
            _lerp(cur.blink_interval[0], goal.blink_interval[0], k),
            _lerp(cur.blink_interval[1], goal.blink_interval[1], k),
        )


    def _update_ambient(self, dt: float) -> None:
        self._ambient_timer += dt
        if self._cursor_active > 0.0:
            self._cursor_active = max(0.0, self._cursor_active - dt)
            return
        if self._focused or self._interaction_mode in (
            "THINKING",
            "SPEAKING",
            "LISTENING",
            "SLEEPING",
        ):
            return

        if self._hold > 0.0:
            self._hold -= dt
            return

        if self._ambient_timer >= self._ambient_next:
            self._start_ambient_chain()
            self._ambient_timer = 0.0
            return

        if self._ambient_queue:
            self._ambient_next = self._rng.uniform(1.5, 3.5) / max(0.2, self._emotion.idle_gaze_freq)
            nxt = self._ambient_queue.pop(0)
            self.look_at(nxt)
        else:
            self._ambient_next = self._rng.uniform(2.0, 5.0) / max(0.2, self._emotion.idle_gaze_freq)

    def _start_ambient_chain(self) -> None:
        """Chọn một chuỗi hành vi ambient theo trọng số, có tính cảm xúc."""
        st = self._emotion
        bias_x, bias_y = st.gaze_bias_x, st.gaze_bias_y
        stable = st.gaze_stability

        choices: list[tuple[str, float]] = [
            ("center", 3.0 * stable),
            ("single", 3.0),
            ("left_right", 2.2),
            ("up_down", 1.2),
            ("around", 1.6),
            ("distant", 1.0),
        ]
        name = _weighted_choice(self._rng, choices)

        if name == "center":
            self._ambient_queue = [GAZE_CENTER]
            self._ambient_next = self._rng.uniform(2.5, 6.0) / max(0.2, st.idle_gaze_freq)
        elif name == "single":
            d = self._pick_biased_direction()
            self._ambient_queue = [d, GAZE_CENTER]
        elif name == "left_right":
            a = GAZE_LEFT if self._rng.random() < 0.5 else GAZE_RIGHT
            self._ambient_queue = [a, GAZE_CENTER]
        elif name == "up_down":
            a = GAZE_UP if self._rng.random() < 0.5 else GAZE_DOWN
            self._ambient_queue = [a, GAZE_CENTER]
        elif name == "around":
            dirs = list(ALL_GAZE[1:])
            self._rng.shuffle(dirs)
            self._ambient_queue = dirs[: self._rng.randint(2, 4)] + [GAZE_CENTER]
        elif name == "distant":
            d = self._pick_biased_direction()
            self._ambient_queue = [d]
            self._ambient_next = self._rng.uniform(4.0, 8.0) / max(0.2, st.idle_gaze_freq)

    def _pick_biased_direction(self) -> tuple[float, float]:
        """Chọn một hướng ngẫu nhiên nhưng có thiên hướng theo cảm xúc."""
        dirs = list(ALL_GAZE[1:])
        weights = []
        for d in dirs:
            w = 1.0
            if d[0] * self._emotion.gaze_bias_x > 0:
                w += abs(self._emotion.gaze_bias_x) * 1.5
            if d[1] * self._emotion.gaze_bias_y > 0:
                w += abs(self._emotion.gaze_bias_y) * 1.5
            weights.append(w)
        return _weighted_choice(self._rng, list(zip(dirs, weights)))


    def _update_micro(self, dt: float) -> None:
        """Dao động rất nhỏ quanh điểm nhìn - biên độ thấp, tần suất thấp."""
        st = self._emotion
        k = clamp(dt * 2.5, 0.0, 1.0)
        amp = 0.55 / max(0.5, st.gaze_stability)
        self._micro_timer -= dt
        if self._micro_timer <= 0.0:
            self._micro_timer = self._rng.uniform(*MICRO_SACCADE_INTERVAL) / max(0.4, st.gaze_speed)
            self._micro_goal = (
                self._rng.uniform(-amp, amp),
                self._rng.uniform(-amp, amp),
            )
            self._micro_life = self._rng.uniform(0.6, 1.6)
        if self._micro_life > 0.0:
            self._micro_life -= dt
            self._micro_offset = (
                _lerp(self._micro_offset[0], self._micro_goal[0], k),
                _lerp(self._micro_offset[1], self._micro_goal[1], k),
            )
        else:
            self._micro_offset = (
                _lerp(self._micro_offset[0], 0.0, k),
                _lerp(self._micro_offset[1], 0.0, k),
            )


    def _apply_goal(self, dt: float) -> None:
        """Di chuyển current về goal mượt mà (damped, theo dt)."""
        gx, gy = self._goal
        cx, cy = self._current
        speed = clamp(self._emotion.gaze_speed, 0.4, 1.2)
        k = clamp(1.0 - (1.0 - GAZE_DAMPING) ** (dt * 60.0 * speed), 0.0, 1.0)
        max_step = clamp(0.5 * speed * dt * 60.0, 0.20, 0.55)
        nx = cx + (gx - cx) * k
        ny = cy + (gy - cy) * k
        dx = nx - cx
        dy = ny - cy
        dist = math.hypot(dx, dy)
        if dist > max_step:
            f = max_step / dist
            nx = cx + dx * f
            ny = cy + dy * f
        self._current = [nx, ny]

    def _clamp_in_eye(self, g: tuple[float, float]) -> tuple[float, float]:
        return (clamp(g[0], -GAZE_MAX_X, GAZE_MAX_X),
                clamp(g[1], -GAZE_MAX_Y, GAZE_MAX_Y))


def dict_preset(name: str) -> EyeEmotion:
    """Bản sao preset cảm xúc (để nội suy không ghi đè preset gốc)."""
    base = EMOTION_PRESETS.get(name, EMOTION_PRESETS[DEFAULT_EMOTION])
    return EyeEmotion(
        eye_openness=base.eye_openness,
        eyelid_top=base.eyelid_top,
        eyelid_bottom=base.eyelid_bottom,
        eyelid_tilt=base.eyelid_tilt,
        pupil_scale=base.pupil_scale,
        gaze_bias_x=base.gaze_bias_x,
        gaze_bias_y=base.gaze_bias_y,
        gaze_speed=base.gaze_speed,
        gaze_stability=base.gaze_stability,
        blink_interval=base.blink_interval,
        blink_duration=base.blink_duration,
        asymmetry=base.asymmetry,
        idle_gaze_freq=base.idle_gaze_freq,
    )


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _weighted_choice(rng: random.Random, choices) -> object:
    """Chọn theo trọng số [(item, w), ...]."""
    total = sum(w for _, w in choices)
    if total <= 0:
        return choices[0][0]
    r = rng.random() * total
    for item, w in choices:
        r -= w
        if r <= 0:
            return item
    return choices[-1][0]


_global_gaze_controller: Optional[GazeController] = None


def get_gaze_controller() -> GazeController:
    """Lấy singleton GazeController instance."""
    global _global_gaze_controller
    if _global_gaze_controller is None:
        _global_gaze_controller = GazeController()
    return _global_gaze_controller


def reset_gaze_controller() -> None:
    """Reset singleton gaze controller."""
    global _global_gaze_controller
    _global_gaze_controller = None
