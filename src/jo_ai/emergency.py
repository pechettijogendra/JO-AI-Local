"""Global emergency STOP hotkey for JO AI.

Default combo: Ctrl+Alt+Esc (configurable via ``emergency_stop_hotkey``).
When pressed, the registered callback runs in the listener thread and should
be quick and non-blocking (it cancels the active task, stops speech and stops
the screen monitor).  The hotkey works even when the notch is hidden.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable

logger = logging.getLogger("jo_ai.emergency")

DEFAULT_COMBO = "<ctrl>+<alt>+<esc>"


class EmergencyStop:
    """Global hotkey listener that triggers a stop callback."""

    def __init__(self, combo: str = DEFAULT_COMBO, on_stop: Callable[[], Any] | None = None) -> None:
        self.combo = (combo or DEFAULT_COMBO).strip() or DEFAULT_COMBO
        self.on_stop = on_stop
        self._listener: Any = None
        self._running = False
        self._lock = threading.Lock()
        self._trigger_count = 0
        self._last_triggered_at: float | None = None
        self._last_error: str | None = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def start(self) -> bool:
        """Start listening. Returns True if the hotkey listener is running."""
        with self._lock:
            if self._running:
                return True
            try:
                from pynput import keyboard  # type: ignore

                # Validate the combo before starting the thread.
                keyboard.HotKey.parse(self.combo)
                listener = keyboard.GlobalHotKeys({self.combo: self._fire})
                listener.daemon = True
                listener.start()
            except Exception as exc:  # noqa: BLE001
                self._last_error = str(exc)
                logger.warning("Emergency-stop hotkey %s unavailable: %s", self.combo, exc)
                return False
            self._listener = listener
            self._running = True
            self._last_error = None
            return True

    def stop(self) -> None:
        with self._lock:
            listener = self._listener
            self._listener = None
            self._running = False
        if listener is not None:
            try:
                listener.stop()
                if listener is not threading.current_thread():
                    listener.join(timeout=1.0)
            except Exception:  # noqa: BLE001
                logger.debug("Emergency-stop listener did not stop cleanly.", exc_info=True)

    def _fire(self) -> None:
        with self._lock:
            self._trigger_count += 1
            self._last_triggered_at = time.time()
        logger.warning("Emergency stop triggered (%s).", self.combo)
        if self.on_stop is None:
            return
        try:
            self.on_stop()
        except Exception:  # noqa: BLE001
            logger.exception("Emergency-stop callback failed.")

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": self._running,
                "combo": self.combo,
                "trigger_count": self._trigger_count,
                "last_triggered_at": self._last_triggered_at,
                "last_error": self._last_error,
            }
