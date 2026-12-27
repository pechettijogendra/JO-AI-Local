"""Global hotkey listener for JO AI notch toggle.

Listens for Ctrl+J (configurable) in a background thread and calls a
callback to show/hide the floating notch.

Requires: pip install pynput
"""

from __future__ import annotations

from pynput import keyboard
from PySide6.QtCore import QObject, Signal


class HotkeyListener(QObject):
    """Global hotkey listener that runs in a daemon thread."""

    triggered = Signal()

    def __init__(self, hotkey_combo: str = "<ctrl>+j", callback=None) -> None:
        super().__init__()
        self.hotkey_combo = hotkey_combo
        self.callback = callback
        self._listener: keyboard.GlobalHotKeys | None = None
        self._running = False
        if callback:
            self.triggered.connect(callback)

    def start(self) -> None:
        """Start listening in a non-blocking daemon thread."""
        if self._running:
            return
        self._running = True
        self._listener = keyboard.GlobalHotKeys(
            {self.hotkey_combo: self._trigger}
        )
        self._listener.start()

    def stop(self) -> None:
        """Stop the hotkey listener."""
        self._running = False
        if self._listener:
            self._listener.stop()
            self._listener = None

    def _trigger(self) -> None:
        """Called when the hotkey is pressed."""
        if self.callback:
            self.triggered.emit()
