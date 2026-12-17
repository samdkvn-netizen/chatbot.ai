"""Máy trạng thái hợp nhất cho Berry 2.0.

Một nguồn sự thật duy nhất cho trạng thái tương tác chính. Cảm xúc là lớp
thứ hai, không được phép lấn át trạng thái chính có ưu tiên cao hơn.

Quy ước:
- ``InteractionState`` chỉ chứa trạng thái tương tác chính.
- Cảm xúc vẫn dùng các nhãn tiếng Việt sẵn có của Berry để tương thích với
  LLM, TTS và hệ thống khuôn mặt.
- Không phụ thuộc Qt ngoài ``QObject``/``Signal`` để dễ kiểm thử offscreen.
"""

from __future__ import annotations

import logging
import time
from enum import Enum

from PySide6.QtCore import QObject, Signal

log = logging.getLogger(__name__)


class InteractionState(str, Enum):
    """Trạng thái tương tác chính."""

    IDLE = "IDLE"
    WAITING = "WAITING"
    LISTENING = "LISTENING"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"
    INTERRUPTED = "INTERRUPTED"
    RESTING = "RESTING"
    SLEEPING = "SLEEPING"
    WAKING_UP = "WAKING_UP"
    HIDDEN = "HIDDEN"
    ERROR = "ERROR"
    DISABLED = "DISABLED"


PRIORITY: dict[InteractionState, int] = {
    InteractionState.ERROR: 100,
    InteractionState.HIDDEN: 95,
    InteractionState.DISABLED: 90,
    InteractionState.INTERRUPTED: 85,
    InteractionState.LISTENING: 82,
    InteractionState.SPEAKING: 80,
    InteractionState.THINKING: 70,
    InteractionState.WAKING_UP: 50,
    InteractionState.WAITING: 40,
    InteractionState.RESTING: 30,
    InteractionState.SLEEPING: 25,
    InteractionState.IDLE: 20,
}

ALLOWED_TRANSITIONS: dict[InteractionState, frozenset[InteractionState]] = {
    InteractionState.IDLE: frozenset(
        {
            InteractionState.WAITING,
            InteractionState.LISTENING,
            InteractionState.THINKING,
            InteractionState.SPEAKING,
            InteractionState.INTERRUPTED,
            InteractionState.RESTING,
            InteractionState.SLEEPING,
            InteractionState.WAKING_UP,
            InteractionState.ERROR,
            InteractionState.HIDDEN,
            InteractionState.DISABLED,
        }
    ),
    InteractionState.WAITING: frozenset(
        {
            InteractionState.IDLE,
            InteractionState.LISTENING,
            InteractionState.THINKING,
            InteractionState.SPEAKING,
            InteractionState.INTERRUPTED,
            InteractionState.RESTING,
            InteractionState.SLEEPING,
            InteractionState.WAKING_UP,
            InteractionState.ERROR,
            InteractionState.HIDDEN,
            InteractionState.DISABLED,
        }
    ),
    InteractionState.LISTENING: frozenset(
        {
            InteractionState.IDLE,
            InteractionState.THINKING,
            InteractionState.SPEAKING,
            InteractionState.INTERRUPTED,
            InteractionState.ERROR,
            InteractionState.HIDDEN,
            InteractionState.DISABLED,
        }
    ),
    InteractionState.THINKING: frozenset(
        {
            InteractionState.IDLE,
            InteractionState.SPEAKING,
            InteractionState.INTERRUPTED,
            InteractionState.ERROR,
            InteractionState.HIDDEN,
            InteractionState.DISABLED,
        }
    ),
    InteractionState.SPEAKING: frozenset(
        {
            InteractionState.IDLE,
            InteractionState.WAITING,
            InteractionState.INTERRUPTED,
            InteractionState.ERROR,
            InteractionState.HIDDEN,
            InteractionState.DISABLED,
        }
    ),
    InteractionState.INTERRUPTED: frozenset(
        {
            InteractionState.IDLE,
            InteractionState.WAITING,
            InteractionState.LISTENING,
            InteractionState.THINKING,
            InteractionState.SPEAKING,
            InteractionState.ERROR,
            InteractionState.HIDDEN,
            InteractionState.DISABLED,
        }
    ),
    InteractionState.RESTING: frozenset(
        {
            InteractionState.IDLE,
            InteractionState.WAITING,
            InteractionState.SLEEPING,
            InteractionState.WAKING_UP,
            InteractionState.LISTENING,
            InteractionState.THINKING,
            InteractionState.SPEAKING,
            InteractionState.ERROR,
            InteractionState.HIDDEN,
            InteractionState.DISABLED,
        }
    ),
    InteractionState.SLEEPING: frozenset(
        {
            InteractionState.WAKING_UP,
            InteractionState.IDLE,
            InteractionState.LISTENING,
            InteractionState.THINKING,
            InteractionState.SPEAKING,
            InteractionState.ERROR,
            InteractionState.HIDDEN,
            InteractionState.DISABLED,
        }
    ),
    InteractionState.WAKING_UP: frozenset(
        {
            InteractionState.IDLE,
            InteractionState.WAITING,
            InteractionState.LISTENING,
            InteractionState.THINKING,
            InteractionState.SPEAKING,
            InteractionState.ERROR,
            InteractionState.HIDDEN,
            InteractionState.DISABLED,
        }
    ),
    InteractionState.ERROR: frozenset(
        {InteractionState.IDLE, InteractionState.HIDDEN, InteractionState.DISABLED}
    ),
    InteractionState.DISABLED: frozenset(
        {InteractionState.IDLE, InteractionState.HIDDEN, InteractionState.ERROR}
    ),
    InteractionState.HIDDEN: frozenset(
        {
            InteractionState.IDLE,
            InteractionState.WAITING,
            InteractionState.LISTENING,
            InteractionState.THINKING,
            InteractionState.SPEAKING,
            InteractionState.INTERRUPTED,
            InteractionState.RESTING,
            InteractionState.SLEEPING,
            InteractionState.WAKING_UP,
            InteractionState.ERROR,
            InteractionState.DISABLED,
        }
    ),
}

BASELINE_EMOTION = "binh_thuong"

EMOTION_EXPRESSION: dict[str, str] = {
    "binh_thuong": "binh_thuong",
    "vui": "vui",
    "buon": "buon",
    "ngac_nhien": "ngac_nhien",
    "lo_lang": "lo_lang",
    "dang_nghi": "dang_nghi",
    "buon_ngu": "buon_ngu",
    "quan_tam": "quan_tam",
    "tinh_nghich": "tinh_nghich",
    "gian_doi": "gian_doi",
    "dong_cam": "quan_tam",
    "nhac_nho": "nhac_nho",
    "to_mo": "ngac_nhien",
    "ngai_ngung": "ngai",
    "met_moi": "buon_ngu",
}

EMOTION_TO_BASELINE = {name: BASELINE_EMOTION for name in EMOTION_EXPRESSION}


def canonical_emotion(name: str | None) -> str:
    """Chuẩn hóa nhãn cảm xúc; nhãn lạ/mất -> bình thường."""
    if isinstance(name, str):
        clean = name.strip().lower()
        if clean in EMOTION_EXPRESSION:
            return clean
    return BASELINE_EMOTION


def expression_for(name: str | None) -> str:
    """Nhãn cảm xúc -> tên biểu cảm khuôn mặt hợp lệ."""
    return EMOTION_EXPRESSION.get(canonical_emotion(name), BASELINE_EMOTION)


class StateManager(QObject):
    """Quản lý trạng thái chính + cảm xúc + mood ngắn hạn."""

    state_changed = Signal(str, str)
    emotion_changed = Signal(str)
    mood_changed = Signal(str)

    MOOD_HOLD_SECONDS = 20.0
    MOOD_DECAY_SECONDS = 60.0

    def __init__(self, parent: QObject | None = None, state: InteractionState = InteractionState.IDLE) -> None:
        super().__init__(parent)
        self._state = state
        self._previous = InteractionState.IDLE
        self._emotion = BASELINE_EMOTION
        self._mood = BASELINE_EMOTION
        self._mood_until = 0.0
        self._mood_changed_at = time.monotonic()
        self._changed_at = time.monotonic()
        self._history: list[tuple[float, InteractionState]] = [(self._changed_at, state)]

    @property
    def state(self) -> InteractionState:
        return self._state

    @property
    def state_value(self) -> str:
        return self._state.value

    @property
    def previous_state(self) -> InteractionState:
        return self._previous

    def can_transition(self, target: InteractionState) -> bool:
        if target == self._state:
            return True
        return target in ALLOWED_TRANSITIONS.get(self._state, frozenset())

    def request_state(
        self,
        target: InteractionState,
        *,
        force: bool = False,
        respect_priority: bool = False,
    ) -> bool:
        """Yêu cầu chuyển trạng thái; trả về True nếu đã áp dụng.

        Khi ``respect_priority=True``, yêu cầu từ nguồn có ưu tiên thấp hơn
        (ví dụ tác vụ nền đề xuất IDLE/SLEEPING trong khi đang LISTENING hoặc
        THINKING) sẽ bị từ chối an toàn.
        """
        if not isinstance(target, InteractionState):
            try:
                target = InteractionState(str(target).upper())
            except ValueError:
                log.warning("Trạng thái không hợp lệ: %r", target)
                return False
        if target == self._state:
            return True
        if not force and respect_priority:
            if PRIORITY.get(target, 0) < PRIORITY.get(self._state, 0):
                log.debug(
                    "Từ chối chuyển %s -> %s (ưu tiên thấp hơn)",
                    self._state.value,
                    target.value,
                )
                return False
        if not force and not self.can_transition(target):
            log.debug(
                "Từ chối chuyển %s -> %s (không hợp lệ)",
                self._state.value,
                target.value,
            )
            return False
        old = self._state
        if target == InteractionState.HIDDEN and old != InteractionState.HIDDEN:
            self._previous = old
        elif old == InteractionState.HIDDEN and target != InteractionState.HIDDEN:
            self._previous = InteractionState.IDLE
        self._state = target
        self._changed_at = time.monotonic()
        self._history.append((self._changed_at, target))
        if len(self._history) > 64:
            del self._history[:-64]
        self.state_changed.emit(target.value, old.value)
        return True

    def force_state(self, target: InteractionState) -> bool:
        """Bỏ qua bảng chuyển tiếp (dùng cho lỗi khẩn cấp)."""
        return self.request_state(target, force=True)

    def interrupt(self) -> bool:
        """Chuyển sang trạng thái INTERRUPTED khi bị ngắt giữa chừng."""
        return self.request_state(InteractionState.INTERRUPTED)

    def wake_up(self) -> bool:
        """Đánh thức từ SLEEPING/RESTING sang WAKING_UP (không ghi đè khi bận)."""
        if self._state in (InteractionState.SLEEPING, InteractionState.RESTING):
            return self.request_state(InteractionState.WAKING_UP)
        return False

    def is_busy(self) -> bool:
        """True khi đang nghe, suy nghĩ, nói hoặc vừa bị ngắt."""
        return self._state in (
            InteractionState.LISTENING,
            InteractionState.THINKING,
            InteractionState.SPEAKING,
            InteractionState.INTERRUPTED,
        )

    def recover_from_error(self) -> bool:
        """Phục hồi an toàn từ trạng thái ERROR về IDLE."""
        if self._state != InteractionState.ERROR:
            return True
        self._emotion = BASELINE_EMOTION
        self._mood = BASELINE_EMOTION
        return self.request_state(InteractionState.IDLE)

    def hide(self) -> bool:
        if self._state == InteractionState.HIDDEN:
            return True
        self._previous = self._state
        return self.request_state(InteractionState.HIDDEN, force=True)

    def show(self) -> bool:
        if self._state != InteractionState.HIDDEN:
            return True
        target = self._previous
        if target == InteractionState.HIDDEN:
            target = InteractionState.IDLE
        return self.request_state(target, force=True)

    @property
    def emotion(self) -> str:
        return self._emotion

    @property
    def mood(self) -> str:
        return self._mood

    def set_emotion(self, name: str | None, hold_seconds: float = 0.0) -> str:
        """Đặt cảm xúc tức thời và mood ngắn hạn.

        Giữ cảm xúc ít nhất ``hold_seconds`` (mặc định 20 giây) trước khi
        mood phân rã về bình thường. Trạng thái chính không bị thay đổi.
        """
        label = canonical_emotion(name)
        now = time.monotonic()
        hold = max(self.MOOD_HOLD_SECONDS, float(hold_seconds or 0.0))
        self._emotion = label
        self._mood = label
        self._mood_until = now + hold
        self._mood_changed_at = now
        self.emotion_changed.emit(label)
        return label

    def tick(self, now: float | None = None) -> None:
        """Phân rã mood sau thời gian giữ; không đụng trạng thái chính."""
        now = time.monotonic() if now is None else now
        if self._mood == BASELINE_EMOTION:
            return
        if now < self._mood_until:
            return
        if now - self._mood_changed_at < self.MOOD_DECAY_SECONDS:
            return
        self._mood = BASELINE_EMOTION
        self._emotion = BASELINE_EMOTION
        self._mood_changed_at = now
        self.mood_changed.emit(self._mood)

    @staticmethod
    def resolve(candidates: list[InteractionState] | tuple[InteractionState, ...]) -> InteractionState:
        """Chọn trạng thái ưu tiên cao nhất trong nhiều đề xuất."""
        if not candidates:
            return InteractionState.IDLE
        return max(candidates, key=lambda s: PRIORITY.get(s, 0))

    @property
    def elapsed_in_state(self) -> float:
        return time.monotonic() - self._changed_at

    def recent_states(self, limit: int = 10) -> list[tuple[float, str]]:
        return [(ts, state.value) for ts, state in self._history[-limit:]]


class ActivityState(str, Enum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"
    SINGING = "SINGING"
    RAPPING = "RAPPING"
    RECITING = "RECITING"
    STORYTELLING = "STORYTELLING"
    READING = "READING"
    RESTING = "RESTING"
    HIDDEN = "HIDDEN"
    ERROR = "ERROR"
    DISABLED = "DISABLED"


class EmotionState(str, Enum):
    NEUTRAL = "NEUTRAL"
    HAPPY = "HAPPY"
    EXCITED = "EXCITED"
    SAD = "SAD"
    CURIOUS = "CURIOUS"
    THINKING = "THINKING"
    CARING = "CARING"
    SURPRISED = "SURPRISED"
    SLEEPY = "SLEEPY"


_LEGACY_TO_ACTIVITY = {
    InteractionState.IDLE: ActivityState.IDLE,
    InteractionState.LISTENING: ActivityState.LISTENING,
    InteractionState.THINKING: ActivityState.THINKING,
    InteractionState.SPEAKING: ActivityState.SPEAKING,
    InteractionState.RESTING: ActivityState.RESTING,
    InteractionState.HIDDEN: ActivityState.HIDDEN,
    InteractionState.ERROR: ActivityState.ERROR,
}

ACTIVITY_TRANSITIONS: dict[ActivityState, frozenset[ActivityState]] = {
    ActivityState.IDLE: frozenset({ActivityState.LISTENING, ActivityState.THINKING, ActivityState.SPEAKING, ActivityState.RESTING, ActivityState.HIDDEN, ActivityState.ERROR, ActivityState.SINGING, ActivityState.RAPPING, ActivityState.RECITING, ActivityState.STORYTELLING, ActivityState.READING}),
    ActivityState.LISTENING: frozenset({ActivityState.IDLE, ActivityState.THINKING, ActivityState.SPEAKING, ActivityState.ERROR, ActivityState.HIDDEN}),
    ActivityState.THINKING: frozenset({ActivityState.IDLE, ActivityState.SPEAKING, ActivityState.ERROR, ActivityState.HIDDEN}),
    ActivityState.SPEAKING: frozenset({ActivityState.IDLE, ActivityState.ERROR, ActivityState.HIDDEN}),
    ActivityState.SINGING: frozenset({ActivityState.IDLE, ActivityState.ERROR, ActivityState.HIDDEN}),
    ActivityState.RAPPING: frozenset({ActivityState.IDLE, ActivityState.ERROR, ActivityState.HIDDEN}),
    ActivityState.RECITING: frozenset({ActivityState.IDLE, ActivityState.ERROR, ActivityState.HIDDEN}),
    ActivityState.STORYTELLING: frozenset({ActivityState.IDLE, ActivityState.ERROR, ActivityState.HIDDEN}),
    ActivityState.READING: frozenset({ActivityState.IDLE, ActivityState.ERROR, ActivityState.HIDDEN}),
    ActivityState.RESTING: frozenset({ActivityState.IDLE, ActivityState.LISTENING, ActivityState.THINKING, ActivityState.SPEAKING, ActivityState.ERROR, ActivityState.HIDDEN}),
    ActivityState.HIDDEN: frozenset({ActivityState.IDLE, ActivityState.LISTENING, ActivityState.THINKING, ActivityState.SPEAKING, ActivityState.RESTING, ActivityState.ERROR}),
    ActivityState.ERROR: frozenset({ActivityState.IDLE, ActivityState.HIDDEN}),
}


class ActivityStateManager(QObject):
    activity_changed = Signal(str, str)
    emotion_changed2 = Signal(str)

    def __init__(self, parent=None, activity=ActivityState.IDLE, emotion=EmotionState.NEUTRAL):
        super().__init__(parent)
        self._activity = activity if isinstance(activity, ActivityState) else ActivityState(str(activity).upper())
        self._emotion = emotion if isinstance(emotion, EmotionState) else EmotionState(str(emotion).upper())
        self._previous_activity = ActivityState.IDLE

    @property
    def activity(self) -> ActivityState:
        return self._activity

    @property
    def emotion(self) -> EmotionState:
        return self._emotion

    def can_transition_activity(self, target: ActivityState) -> bool:
        if target == self._activity:
            return True
        return target in ACTIVITY_TRANSITIONS.get(self._activity, frozenset())

    def request_activity(self, target, *, force=False) -> bool:
        if not isinstance(target, ActivityState):
            try:
                target = ActivityState(str(target).upper())
            except ValueError:
                log.warning("Invalid activity: %r", target)
                return False
        if target == self._activity:
            return True
        if not force and not self.can_transition_activity(target):
            log.debug("Reject activity %s -> %s", self._activity.value, target.value)
            return False
        old = self._activity
        if target == ActivityState.HIDDEN:
            self._previous_activity = old
        self._activity = target
        self.activity_changed.emit(target.value, old.value)
        return True

    def force_activity(self, target) -> bool:
        return self.request_activity(target, force=True)

    def set_emotion_state(self, emotion) -> EmotionState:
        if not isinstance(emotion, EmotionState):
            try:
                emotion = EmotionState(str(emotion).upper())
            except ValueError:
                emotion = EmotionState.NEUTRAL
        self._emotion = emotion
        self.emotion_changed2.emit(emotion.value)
        return emotion

    def fallback_after_error(self) -> None:
        self.force_activity(ActivityState.IDLE)
        self.set_emotion_state(EmotionState.NEUTRAL)
