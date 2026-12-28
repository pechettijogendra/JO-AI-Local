"""Task control: Stop / Cancel and user-takeover pause.

Like Skydive's Stop button and "moving your mouse or typing can pause
Skydive" behavior.
"""

from __future__ import annotations

import threading
import time


class TaskController:
    """Thread-safe cancellation and user-activity pause state."""

    def __init__(self, pause_on_user_input: bool = True, pause_seconds: float = 3.0) -> None:
        self._cancel = threading.Event()
        self._lock = threading.Lock()
        self._paused_until = 0.0
        self._task_active = False
        self._activity_generation = 0
        self.pause_on_user_input = pause_on_user_input
        self.pause_seconds = pause_seconds

    def cancel(self) -> None:
        """Stop the current task immediately."""
        self._cancel.set()

    def clear_cancel(self) -> None:
        self._cancel.clear()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    @property
    def cancel_event(self) -> threading.Event:
        """The underlying Event so long-running tools can poll for cancel."""
        return self._cancel

    def set_task_active(self, active: bool) -> None:
        """Enable takeover monitoring only while a task is running."""
        with self._lock:
            self._task_active = active
            if not active:
                self._paused_until = 0.0

    @property
    def activity_generation(self) -> int:
        with self._lock:
            return self._activity_generation

    def user_activity(self) -> None:
        """Called when the user moves the mouse or types."""
        with self._lock:
            if self.pause_on_user_input and self._task_active:
                self._activity_generation += 1
                self._paused_until = time.monotonic() + self.pause_seconds

    def clear_pause(self) -> None:
        """Resume immediately (for example right after the user approves a plan)."""
        with self._lock:
            self._paused_until = 0.0

    def wait_if_paused(self) -> None:
        """Block while paused; raise InterruptedError if cancelled."""
        while True:
            if self._cancel.is_set():
                raise InterruptedError("Task stopped by user")
            with self._lock:
                remaining = self._paused_until - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(0.05, remaining))

    def check(self) -> None:
        """Raise if cancelled."""
        if self._cancel.is_set():
            raise InterruptedError("Task stopped by user")
