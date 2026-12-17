"""Performance Engine: lightweight task orchestration for Berry activities."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from enum import Enum
from typing import Callable, Optional

from PySide6.QtCore import QObject, Signal

log = logging.getLogger(__name__)


class TaskStatus(str, Enum):
    CREATED = "CREATED"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    CANCELLING = "CANCELLING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class PerformanceEngine(QObject):
    task_status_changed = Signal(str, str)
    task_completed = Signal(str, bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lock = threading.Lock()
        self._active_task_id: Optional[str] = None
        self._tasks: dict[str, dict] = {}
        self._cancel_tokens: dict[str, threading.Event] = {}

    def submit(self, kind: str, runner: Callable[[threading.Event], bool], *, cancel_previous: bool = True) -> str:
        tid = uuid.uuid4().hex[:12]
        token = threading.Event()
        with self._lock:
            if cancel_previous and self._active_task_id is not None:
                self._request_cancel(self._active_task_id)
            self._tasks[tid] = {"kind": kind, "status": TaskStatus.CREATED, "started": None}
            self._cancel_tokens[tid] = token
            self._set_status(tid, TaskStatus.QUEUED)
        threading.Thread(target=self._run, args=(tid, runner, token), daemon=True, name=f"berry-task-{tid}").start()
        return tid

    def _set_status(self, tid: str, status: TaskStatus) -> None:
        if tid in self._tasks:
            self._tasks[tid]["status"] = status
        self.task_status_changed.emit(tid, status.value)

    def _run(self, tid: str, runner, token: threading.Event) -> None:
        with self._lock:
            if self._active_task_id is not None and self._active_task_id != tid:
                pass
            self._active_task_id = tid
        try:
            self._set_status(tid, TaskStatus.RUNNING)
            self._tasks[tid]["started"] = time.monotonic()
            ok = bool(runner(token))
            if token.is_set():
                self._set_status(tid, TaskStatus.CANCELLED)
                self.task_completed.emit(tid, False)
            else:
                self._set_status(tid, TaskStatus.COMPLETED)
                self.task_completed.emit(tid, ok)
        except Exception as exc:
            log.exception("Task %s failed: %s", tid, exc)
            self._set_status(tid, TaskStatus.FAILED)
            self.task_completed.emit(tid, False)
        finally:
            with self._lock:
                if self._active_task_id == tid:
                    self._active_task_id = None

    def cancel(self, tid: str) -> bool:
        with self._lock:
            return self._request_cancel(tid)

    def _request_cancel(self, tid: str) -> bool:
        token = self._cancel_tokens.get(tid)
        if token is None:
            return False
        token.set()
        if tid in self._tasks and self._tasks[tid]["status"] in (TaskStatus.RUNNING, TaskStatus.QUEUED):
            self._set_status(tid, TaskStatus.CANCELLING)
        return True

    def cancel_active(self) -> Optional[str]:
        with self._lock:
            tid = self._active_task_id
        if tid:
            self.cancel(tid)
        return tid

    def active_task_id(self) -> Optional[str]:
        with self._lock:
            return self._active_task_id

    def is_busy(self) -> bool:
        with self._lock:
            return self._active_task_id is not None
