"""Observe physical keyboard and mouse activity for task takeover."""

from __future__ import annotations

from pynput import keyboard, mouse

from jo_ai.agent.task_control import TaskController


class UserActivityMonitor:
    """Non-suppressing system-wide input listeners for an active task."""

    def __init__(self, task_controller: TaskController) -> None:
        self.task_controller = task_controller
        self._keyboard_listener: keyboard.Listener | None = None
        self._mouse_listener: mouse.Listener | None = None

    def start(self) -> None:
        if self._keyboard_listener or self._mouse_listener:
            return

        keyboard_listener = keyboard.Listener(on_press=self._on_key_press)
        mouse_listener = mouse.Listener(
            on_move=self._on_mouse_move,
            on_click=self._on_mouse_click,
            on_scroll=self._on_mouse_scroll,
        )
        self._keyboard_listener = keyboard_listener
        self._mouse_listener = mouse_listener
        try:
            keyboard_listener.start()
            mouse_listener.start()
            keyboard_listener.wait()
            mouse_listener.wait()
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        listeners = (self._keyboard_listener, self._mouse_listener)
        self._keyboard_listener = None
        self._mouse_listener = None
        for listener in listeners:
            if listener and listener.is_alive():
                listener.stop()
                listener.join(timeout=1)

    def _on_key_press(self, key: keyboard.Key | keyboard.KeyCode, injected: bool = False) -> None:
        del key
        if not injected:
            self.task_controller.user_activity()

    def _on_mouse_move(self, x: int, y: int, injected: bool = False) -> None:
        del x, y
        if not injected:
            self.task_controller.user_activity()

    def _on_mouse_click(
        self,
        x: int,
        y: int,
        button: mouse.Button,
        pressed: bool,
        injected: bool = False,
    ) -> None:
        del x, y, button
        if pressed and not injected:
            self.task_controller.user_activity()

    def _on_mouse_scroll(
        self,
        x: int,
        y: int,
        dx: int,
        dy: int,
        injected: bool = False,
    ) -> None:
        del x, y, dx, dy
        if not injected:
            self.task_controller.user_activity()
