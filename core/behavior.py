"""Chính sách hành vi thích ứng của Berry 2.0.

Chỉ dùng tín hiệu nhẹ và minh bạch trong ứng dụng:
- lần tương tác gần nhất,
- cửa sổ chat có mở hay không,
- đang nghe / đang nói,
- chế độ yên lặng do người dùng bật.

Không đọc màn hình, bàn phím, micro hay ứng dụng khác. Không gọi LLM.
"""

from __future__ import annotations

import time
from enum import Enum

from PySide6.QtCore import QObject, Signal


class BehaviorMode(str, Enum):
    ACTIVE = "ACTIVE"
    AVAILABLE = "AVAILABLE"
    RESTING = "RESTING"
    QUIET = "QUIET"


class IdleStage(str, Enum):
    """Chu kỳ hành vi tự nhiên khi không có tương tác."""

    ACTIVE = "ACTIVE"
    IDLE = "IDLE"
    CURIOUS = "CURIOUS"
    SLEEPY = "SLEEPY"
    SLEEPING = "SLEEPING"
    WAKING_UP = "WAKING_UP"


class CompanionBehavior(QObject):
    """Tính chế độ hành vi từ tín hiệu nội bộ, không chặn luồng Qt."""

    mode_changed = Signal(str)
    idle_stage_changed = Signal(str)
    woke_up = Signal()

    ACTIVE_SECONDS = 60.0
    RESTING_SECONDS = 300.0
    IDLE_TIMEOUT_SECONDS = 30.0
    CURIOUS_TIMEOUT_SECONDS = 60.0
    SLEEPY_TIMEOUT_SECONDS = 90.0
    SLEEP_TIMEOUT_SECONDS = 180.0
    WAKE_UP_HOLD_SECONDS = 2.0

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._mode = BehaviorMode.AVAILABLE
        self._idle_stage = IdleStage.ACTIVE
        self._quiet = False
        self._proactive = True
        self._idle_behavior_enabled = True
        self._last_interaction = time.monotonic()
        self._last_greeting = 0.0
        self._waking_until = 0.0
        self._active_seconds = self.ACTIVE_SECONDS
        self._resting_seconds = self.RESTING_SECONDS
        self._idle_timeout = self.IDLE_TIMEOUT_SECONDS
        self._curious_timeout = self.CURIOUS_TIMEOUT_SECONDS
        self._sleepy_timeout = self.SLEEPY_TIMEOUT_SECONDS
        self._sleep_timeout = self.SLEEP_TIMEOUT_SECONDS

    @property
    def mode(self) -> BehaviorMode:
        return self._mode

    @property
    def mode_value(self) -> str:
        return self._mode.value

    @property
    def idle_stage(self) -> IdleStage:
        return self._idle_stage

    @property
    def idle_stage_value(self) -> str:
        return self._idle_stage.value

    @property
    def idle_behavior_enabled(self) -> bool:
        return self._idle_behavior_enabled

    @property
    def quiet(self) -> bool:
        return self._quiet

    @property
    def proactive_enabled(self) -> bool:
        return self._proactive

    def configure(
        self,
        *,
        active_seconds: float | None = None,
        resting_seconds: float | None = None,
        proactive: bool | None = None,
        idle_behavior_enabled: bool | None = None,
        idle_timeout: float | None = None,
        curious_timeout: float | None = None,
        sleepy_timeout: float | None = None,
        sleep_timeout: float | None = None,
    ) -> None:
        if active_seconds is not None:
            self._active_seconds = max(10.0, float(active_seconds))
        if resting_seconds is not None:
            self._resting_seconds = max(
                self._active_seconds + 10.0, float(resting_seconds)
            )
        if proactive is not None:
            self._proactive = bool(proactive)
        if idle_behavior_enabled is not None:
            self._idle_behavior_enabled = bool(idle_behavior_enabled)
        if idle_timeout is not None:
            self._idle_timeout = max(5.0, float(idle_timeout))
        if curious_timeout is not None:
            self._curious_timeout = max(self._idle_timeout + 5.0, float(curious_timeout))
        elif idle_timeout is not None:
            self._curious_timeout = max(self._idle_timeout + 15.0, self._idle_timeout * 1.5)
        if sleepy_timeout is not None:
            self._sleepy_timeout = max(self._curious_timeout + 5.0, float(sleepy_timeout))
        elif idle_timeout is not None:
            self._sleepy_timeout = max(self._curious_timeout + 15.0, self._idle_timeout * 3.0)
        if sleep_timeout is not None:
            self._sleep_timeout = max(self._sleepy_timeout + 10.0, float(sleep_timeout))
        elif sleepy_timeout is not None or idle_timeout is not None:
            self._sleep_timeout = max(self._sleepy_timeout + 30.0, self._sleep_timeout)

    def set_quiet(self, on: bool) -> BehaviorMode:
        self._quiet = bool(on)
        self._last_interaction = time.monotonic()
        return self.evaluate(listening=False, speaking=False, chat_open=False)

    def note_interaction(self) -> None:
        """Ghi nhận người dùng vừa tương tác (click, gõ, mở chat...)."""
        self._last_interaction = time.monotonic()

    def note_greeting(self) -> None:
        self._last_greeting = time.monotonic()

    def seconds_since_interaction(self) -> float:
        return max(0.0, time.monotonic() - self._last_interaction)

    def seconds_since_greeting(self) -> float:
        return max(0.0, time.monotonic() - self._last_greeting)

    def evaluate_idle_stage(
        self,
        *,
        listening: bool = False,
        thinking: bool = False,
        speaking: bool = False,
        now: float | None = None,
    ) -> IdleStage:
        """Tính giai đoạn Idle & Daily Life (không ngủ khi đang nghe/nghĩ/nói)."""
        now = time.monotonic() if now is None else now
        idle = max(0.0, now - self._last_interaction)
        was_asleep = self._idle_stage in (IdleStage.SLEEPY, IdleStage.SLEEPING)

        if not self._idle_behavior_enabled:
            stage = IdleStage.ACTIVE
        elif listening or thinking or speaking:
            stage = IdleStage.ACTIVE
            self._waking_until = 0.0
        elif idle < self._idle_timeout:
            if was_asleep:
                self._waking_until = now + self.WAKE_UP_HOLD_SECONDS
                stage = IdleStage.WAKING_UP
            elif self._idle_stage == IdleStage.WAKING_UP and now < self._waking_until:
                stage = IdleStage.WAKING_UP
            else:
                stage = IdleStage.ACTIVE
        elif idle >= self._sleep_timeout:
            stage = IdleStage.SLEEPING
        elif idle >= self._sleepy_timeout:
            stage = IdleStage.SLEEPY
        elif idle >= self._curious_timeout:
            stage = IdleStage.CURIOUS
        else:
            stage = IdleStage.IDLE

        if stage != self._idle_stage:
            old_stage = self._idle_stage
            self._idle_stage = stage
            self.idle_stage_changed.emit(stage.value)
            if old_stage in (IdleStage.SLEEPY, IdleStage.SLEEPING) and stage in (
                IdleStage.WAKING_UP,
                IdleStage.ACTIVE,
            ):
                self.woke_up.emit()
        return stage

    def evaluate(
        self,
        *,
        listening: bool = False,
        thinking: bool = False,
        speaking: bool = False,
        chat_open: bool = False,
        now: float | None = None,
    ) -> BehaviorMode:
        """Tính chế độ mới và phát tín hiệu nếu thay đổi."""
        now = time.monotonic() if now is None else now
        idle = max(0.0, now - self._last_interaction)

        self.evaluate_idle_stage(
            listening=listening,
            thinking=thinking,
            speaking=speaking,
            now=now,
        )

        if self._quiet:
            mode = BehaviorMode.QUIET
        elif listening or thinking or speaking or chat_open or idle < self._active_seconds:
            mode = BehaviorMode.ACTIVE
        elif self._idle_behavior_enabled and idle >= self._resting_seconds:
            mode = BehaviorMode.RESTING
        else:
            mode = BehaviorMode.AVAILABLE

        if mode != self._mode:
            old = self._mode
            self._mode = mode
            self.mode_changed.emit(mode.value)
            if old == BehaviorMode.RESTING and mode in (
                BehaviorMode.ACTIVE,
                BehaviorMode.AVAILABLE,
            ):
                self.woke_up.emit()
        return mode

    def can_speak_proactively(self) -> bool:
        """Chỉ nói khi không yên lặng và đang ở trạng thái cho phép."""
        return (
            not self._quiet
            and self._proactive
            and self._mode in (BehaviorMode.ACTIVE, BehaviorMode.AVAILABLE)
        )

    def should_wake_greeting(self, cooldown_seconds: float = 300.0) -> bool:
        """Có nên chào nhẹ khi người dùng quay lại sau thời gian nghỉ không."""
        return (
            self.can_speak_proactively()
            and self._mode == BehaviorMode.ACTIVE
            and self.seconds_since_greeting() >= cooldown_seconds
        )
