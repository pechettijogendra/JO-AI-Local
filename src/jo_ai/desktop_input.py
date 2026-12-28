"""Low-level mouse and keyboard control for JO AI (Windows / pynput).

All physical input goes through a :class:`DesktopInput` instance so tests can
inject fake controllers and every multi-step gesture can be interrupted by a
``should_stop`` callback (used by the emergency STOP hotkey and the Stop
button).  Nothing here launches processes or touches files.

pynput is imported lazily so importing this module never blocks or grabs the
real input devices until an action is actually performed.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Iterable

logger = logging.getLogger("jo_ai.desktop_input")

StopCheck = Callable[[], None] | None


class InputError(RuntimeError):
    """Raised when mouse/keyboard input cannot be performed."""


# Named keys -> pynput.keyboard.Key attribute names.
_KEY_ALIASES: dict[str, str] = {
    "ctrl": "ctrl", "control": "ctrl", "ctrl_l": "ctrl_l", "ctrl_r": "ctrl_r",
    "alt": "alt", "alt_l": "alt_l", "alt_r": "alt_r", "alt_gr": "alt_gr",
    "shift": "shift", "shift_l": "shift_l", "shift_r": "shift_r",
    "win": "cmd", "cmd": "cmd", "super": "cmd", "meta": "cmd",
    "win_l": "cmd_l", "cmd_l": "cmd_l", "win_r": "cmd_r", "cmd_r": "cmd_r",
    "enter": "enter", "return": "enter", "tab": "tab",
    "esc": "esc", "escape": "esc", "space": "space", "spacebar": "space",
    "backspace": "backspace", "delete": "delete", "del": "delete",
    "insert": "insert", "ins": "insert", "home": "home", "end": "end",
    "page_up": "page_up", "pageup": "page_up", "pgup": "page_up",
    "page_down": "page_down", "pagedown": "page_down", "pgdn": "page_down",
    "up": "up", "down": "down", "left": "left", "right": "right",
    "caps_lock": "caps_lock", "capslock": "caps_lock",
    "num_lock": "num_lock", "numlock": "num_lock",
    "scroll_lock": "scroll_lock", "print_screen": "print_screen",
    "printscreen": "print_screen", "prtsc": "print_screen",
    "prtscn": "print_screen", "pause": "pause", "menu": "menu",
    "apps": "menu", "media_play_pause": "media_play_pause",
    "media_next": "media_next", "media_previous": "media_previous",
    "volume_up": "media_volume_up", "volume_down": "media_volume_down",
    "volume_mute": "media_volume_mute",
    **{f"f{i}": f"f{i}" for i in range(1, 21)},
}

_BUTTON_NAMES = {"left": "left", "right": "right", "middle": "middle"}


def _load_pynput():
    try:
        from pynput import keyboard, mouse  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise InputError(
            "Desktop input needs 'pynput'. Install it with: python -m pip install pynput"
        ) from exc
    return keyboard, mouse


def is_available() -> bool:
    """Return True if pynput can be imported."""
    try:
        _load_pynput()
        return True
    except InputError:
        return False


def parse_hotkey(combo: str | Iterable[str]) -> list[str]:
    """Parse ``'ctrl+shift+s'`` or ``['ctrl', 'shift', 's']`` into tokens."""
    if isinstance(combo, str):
        raw = combo.strip().lower()
        if not raw:
            raise InputError("Hotkey cannot be empty.")
        # Allow a trailing "key"/"keys" word and spaces around '+'.
        tokens = [token.strip() for token in raw.replace(" ", "").split("+")]
    else:
        tokens = [str(token).strip().lower() for token in combo]
    tokens = [token for token in tokens if token]
    if not tokens:
        raise InputError("Hotkey cannot be empty.")
    if len(tokens) > 5:
        raise InputError("A hotkey can combine at most 5 keys.")
    return tokens


def _lookup_named_key(keyboard_mod: Any, token: str) -> Any | None:
    attr = _KEY_ALIASES.get(token)
    if attr is None:
        return None
    key = getattr(getattr(keyboard_mod, "Key", None), attr, None)
    return key


def resolve_key(keyboard_mod: Any, token: str) -> Any:
    """Resolve a single token to a pynput key object."""
    token = str(token).strip()
    if not token:
        raise InputError("Empty key name.")
    named = _lookup_named_key(keyboard_mod, token.lower())
    if named is not None:
        return named
    if len(token) == 1:
        return keyboard_mod.KeyCode.from_char(token)
    raise InputError(
        f"Unknown key '{token}'. Use a single character, a key name like "
        "'enter' or 'f5', or a combo like 'ctrl+s'."
    )


def is_key_spec(combo: str | Iterable[str]) -> bool:
    """Return True if every token in *combo* resolves to a known key."""
    try:
        tokens = parse_hotkey(combo)
        keyboard_mod, _ = _load_pynput()
    except InputError:
        return False
    for token in tokens:
        named = _lookup_named_key(keyboard_mod, token.lower())
        if named is not None:
            continue
        if len(token) == 1:
            continue
        return False
    return True


class DesktopInput:
    """Mouse/keyboard controller with injectable pynput controllers."""

    def __init__(self, mouse_controller: Any = None, keyboard_controller: Any = None) -> None:
        self._mouse = mouse_controller
        self._keyboard = keyboard_controller

    # ---------- backends ----------

    def _ensure(self) -> tuple[Any, Any]:
        if self._mouse is None or self._keyboard is None:
            _keyboard_mod, mouse_mod = _load_pynput()
            if self._mouse is None:
                self._mouse = mouse_mod.Controller()
            if self._keyboard is None:
                self._keyboard = _keyboard_mod.Controller()
        return self._mouse, self._keyboard

    @staticmethod
    def _check(should_stop: StopCheck) -> None:
        if should_stop is not None:
            should_stop()

    # ---------- mouse ----------

    def position(self) -> tuple[int, int]:
        mouse, _ = self._ensure()
        x, y = mouse.position
        return int(round(x)), int(round(y))

    def move_to(
        self,
        x: int,
        y: int,
        *,
        duration: float = 0.15,
        should_stop: StopCheck = None,
    ) -> tuple[int, int]:
        """Move the pointer to (x, y), interpolating for *duration* seconds."""
        try:
            target_x, target_y = int(x), int(y)
        except (TypeError, ValueError) as exc:
            raise InputError("Mouse coordinates must be integers.") from exc
        mouse, _ = self._ensure()
        start_x, start_y = self.position()
        distance = abs(target_x - start_x) + abs(target_y - start_y)
        duration = max(0.0, min(3.0, float(duration or 0.0)))
        if duration > 0 and distance > 1:
            steps = max(2, min(40, distance // 12 + 1))
            for step in range(1, steps):
                self._check(should_stop)
                ratio = step / steps
                mouse.position = (
                    int(round(start_x + (target_x - start_x) * ratio)),
                    int(round(start_y + (target_y - start_y) * ratio)),
                )
                time.sleep(duration / steps)
        self._check(should_stop)
        mouse.position = (target_x, target_y)
        return self.position()

    def click(
        self,
        x: int | None = None,
        y: int | None = None,
        *,
        button: str = "left",
        clicks: int = 1,
        interval: float = 0.05,
        duration: float = 0.0,
        should_stop: StopCheck = None,
    ) -> tuple[int, int]:
        """Optionally move to (x, y) then click *clicks* times."""
        button_name = str(button or "left").lower()
        if button_name not in _BUTTON_NAMES:
            raise InputError(f"Unknown mouse button '{button}'. Use left, right or middle.")
        try:
            click_count = int(clicks)
        except (TypeError, ValueError) as exc:
            raise InputError("clicks must be an integer.") from exc
        if not 1 <= click_count <= 3:
            raise InputError("clicks must be between 1 and 3.")
        mouse, _ = self._ensure()
        if x is not None or y is not None:
            if x is None or y is None:
                raise InputError("Provide both x and y, or neither.")
            self.move_to(x, y, duration=duration, should_stop=should_stop)
        button_obj = getattr(mouse, "Button", None)
        button_value = getattr(button_obj, button_name, None) if button_obj is not None else None
        for index in range(click_count):
            self._check(should_stop)
            if button_value is None:
                mouse.click(button_name)
            else:
                mouse.press(button_value)
                self._check(should_stop)
                mouse.release(button_value)
            if index < click_count - 1:
                time.sleep(max(0.01, min(0.5, float(interval))))
        return self.position()

    def drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        *,
        button: str = "left",
        duration: float = 0.4,
        should_stop: StopCheck = None,
    ) -> tuple[int, int]:
        """Press *button* at (x1, y1), move to (x2, y2), then release.

        The button is always released in ``finally`` so an interrupted drag or
        emergency STOP never leaves the mouse button stuck down.
        """
        button_name = str(button or "left").lower()
        if button_name not in _BUTTON_NAMES:
            raise InputError(f"Unknown mouse button '{button}'. Use left, right or middle.")
        try:
            start_x, start_y = int(x1), int(y1)
            target_x, target_y = int(x2), int(y2)
        except (TypeError, ValueError) as exc:
            raise InputError("Drag coordinates must be integers.") from exc
        mouse, _ = self._ensure()
        button_obj = getattr(getattr(mouse, "Button", None), button_name, None)
        if button_obj is None:
            raise InputError("Mouse backend does not expose drag buttons.")
        self.move_to(start_x, start_y, duration=0.05, should_stop=should_stop)
        duration = max(0.0, min(3.0, float(duration or 0.0)))
        self._check(should_stop)
        mouse.press(button_obj)
        try:
            from_x, from_y = self.position()
            distance = abs(target_x - from_x) + abs(target_y - from_y)
            if duration > 0 and distance > 1:
                steps = max(2, min(40, distance // 12 + 1))
                for step in range(1, steps):
                    self._check(should_stop)
                    ratio = step / steps
                    mouse.position = (
                        int(round(from_x + (target_x - from_x) * ratio)),
                        int(round(from_y + (target_y - from_y) * ratio)),
                    )
                    time.sleep(duration / steps)
            self._check(should_stop)
            mouse.position = (target_x, target_y)
        finally:
            try:
                mouse.release(button_obj)
            except Exception:  # noqa: BLE001
                logger.debug("Could not release mouse button after drag")
        return self.position()

    def scroll(
        self,
        amount: int,
        *,
        x: int | None = None,
        y: int | None = None,
        should_stop: StopCheck = None,
    ) -> tuple[int, int]:
        """Turn the mouse wheel. Positive scrolls up, negative scrolls down."""
        try:
            steps = int(amount)
        except (TypeError, ValueError) as exc:
            raise InputError("Scroll amount must be an integer.") from exc
        if steps == 0:
            raise InputError("Scroll amount cannot be zero.")
        steps = max(-3600, min(3600, steps))
        mouse, _ = self._ensure()
        if x is not None and y is not None:
            self.move_to(x, y, duration=0.0, should_stop=should_stop)
        self._check(should_stop)
        mouse.scroll(0, steps)
        return self.position()

    # ---------- keyboard ----------

    def type_text(self, text: str, *, interval: float = 0.01, should_stop: StopCheck = None) -> int:
        """Type *text* character by character into the focused control."""
        if text is None:
            raise InputError("Nothing to type.")
        text = str(text)
        if not text:
            raise InputError("Nothing to type.")
        keyboard_mod, _ = _load_pynput()
        _, keyboard = self._ensure()
        pause = max(0.0, min(0.2, float(interval)))
        typed = 0
        for char in text:
            self._check(should_stop)
            if char == "\n":
                keyboard.press(keyboard_mod.Key.enter)
                keyboard.release(keyboard_mod.Key.enter)
            elif char == "\t":
                keyboard.press(keyboard_mod.Key.tab)
                keyboard.release(keyboard_mod.Key.tab)
            else:
                keyboard.type(char)
            typed += 1
            if pause:
                time.sleep(pause)
        return typed

    def press_key(self, key: str, *, should_stop: StopCheck = None) -> str:
        """Press and release one key (name or single character)."""
        keyboard_mod, _ = _load_pynput()
        _, keyboard = self._ensure()
        try:
            key_obj = resolve_key(keyboard_mod, str(key))
        except InputError:
            raise
        self._check(should_stop)
        keyboard.press(key_obj)
        try:
            self._check(should_stop)
        finally:
            keyboard.release(key_obj)
        return str(key)

    def hotkey(self, combo: str | Iterable[str], *, should_stop: StopCheck = None) -> str:
        """Press a key combination such as ``ctrl+shift+s`` in order."""
        tokens = parse_hotkey(combo)
        keyboard_mod, _ = _load_pynput()
        _, keyboard = self._ensure()
        key_objs = [resolve_key(keyboard_mod, token) for token in tokens]
        pressed: list[Any] = []
        self._check(should_stop)
        try:
            for key_obj in key_objs:
                keyboard.press(key_obj)
                pressed.append(key_obj)
            self._check(should_stop)
        finally:
            for key_obj in reversed(pressed):
                try:
                    keyboard.release(key_obj)
                except Exception:  # noqa: BLE001
                    logger.debug("Could not release key %r", key_obj)
        return "+".join(tokens)


# ---------- module-level default (used by DesktopUIA / helper scripts) ----------

_default: DesktopInput | None = None


def get_input() -> DesktopInput:
    global _default
    if _default is None:
        _default = DesktopInput()
    return _default
