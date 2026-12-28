"""On-screen virtual keyboard overlay for JO AI.

Two uses:

* **Manual typing** — toggle it from the notch and click keys to type into
  whatever application currently has keyboard focus.  The overlay is shown
  without activating (``WindowDoesNotAcceptFocus``), so the target app keeps
  focus while keys are injected through the normal desktop input layer.
* **Typing HUD** — when JO AI types, presses a key or sends a hotkey, the
  keyboard flashes the keys involved and shows the text being sent.

The widget only emits signals; :class:`jo_ai.ui.floating_bar.FloatingBar` wires
them to :class:`jo_ai.desktop_input.DesktopInput`.
"""

from __future__ import annotations

from typing import Any, Callable

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

_ROWS = (
    "1234567890-=",
    "qwertyuiop",
    "asdfghjkl;'",
    "zxcvbnm,./",
)
_SHIFT_MAP = {
    "1": "!", "2": "@", "3": "#", "4": "$", "5": "%",
    "6": "^", "7": "&", "8": "*", "9": "(", "0": ")",
    "-": "_", "=": "+", ";": ":", "'": '"',
    ",": "<", ".": ">", "/": "?", "[": "{", "]": "}", "\\": "|",
}
_SPECIAL_KEYS = ("Tab", "Space", "Backspace", "Enter", "Esc")
_SPECIAL_TOKENS = {
    "tab": "Tab",
    "space": "Space",
    "spacebar": "Space",
    "backspace": "Backspace",
    "enter": "Enter",
    "return": "Enter",
    "esc": "Esc",
    "escape": "Esc",
}

BUTTON_STYLE = """
QPushButton {
    background: #121212;
    color: #F2F2F2;
    border: 1px solid #2C2C2C;
    border-radius: 8px;
    font-weight: 600;
    font-size: 12px;
    padding: 0;
}
QPushButton:hover { background: #1E1E1E; border-color: #6A6A6A; }
QPushButton[active="true"] { background: #FFFFFF; color: #000000; border-color: #FFFFFF; }
QPushButton:checked { background: #FFFFFF; color: #000000; border-color: #FFFFFF; }
QPushButton#special { background: #1A1A1A; color: #D8D8D8; font-size: 11px; }
QPushButton#special[active="true"] { background: #FFFFFF; color: #000000; }
"""


class VirtualKeyboardOverlay(QWidget):
    """Compact monochrome virtual keyboard + typing HUD."""

    text_key = Signal(str)       # one printable character
    special_key = Signal(str)    # space | backspace | enter | tab | esc

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("virtualKeyboard")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setFixedSize(704, 286)

        self._shift = False
        self._pinned = False
        self._pressed_text = ""
        self._char_buttons: dict[str, QPushButton] = {}
        self._special_buttons: dict[str, QPushButton] = {}
        self._all_buttons: list[QPushButton] = []

        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.setInterval(2800)
        self._hide_timer.timeout.connect(self._on_hide_timeout)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 14)
        root.setSpacing(6)

        header = QHBoxLayout()
        header.setSpacing(10)
        title = QLabel("JO AI · VIRTUAL KEYBOARD")
        title.setStyleSheet("color: #9A9A9A; font-size: 10px; font-weight: 700; background: transparent;")
        header.addWidget(title)
        header.addStretch()
        self.preview_label = QLabel("Pinned — click keys to type into the active app")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.preview_label.setStyleSheet("color: #FFFFFF; font-size: 12px; font-weight: 600; background: transparent;")
        self.preview_label.setFixedHeight(20)
        header.addWidget(self.preview_label, stretch=1)
        root.addLayout(header)

        for row_index, row_text in enumerate(_ROWS):
            row = QHBoxLayout()
            row.setSpacing(5)
            if len(row_text) < len(_ROWS[0]):
                row.addStretch()
            if row_index == 3:
                self._shift_btn = self._make_button("Shift", width=70, checkable=True)
                self._shift_btn.toggled.connect(self._on_shift_toggled)
                row.addWidget(self._shift_btn)
            for char in row_text:
                button = self._make_button(char.upper() if char.isalpha() else char, width=44)
                button.clicked.connect(lambda _checked=False, c=char: self._on_char_clicked(c))
                self._char_buttons[char] = button
                row.addWidget(button)
            if len(row_text) < len(_ROWS[0]):
                row.addStretch()
            root.addLayout(row)

        specials = QHBoxLayout()
        specials.setSpacing(6)
        special_widths = {"Tab": 56, "Space": 250, "Backspace": 96, "Enter": 76, "Esc": 56}
        for name in _SPECIAL_KEYS:
            button = self._make_button(name, width=special_widths[name], special=True)
            button.clicked.connect(lambda _checked=False, n=name: self._on_special_clicked(n))
            self._special_buttons[name] = button
            specials.addWidget(button)
        root.addLayout(specials)

        self._place()

    # ---------- construction helpers ----------

    def _make_button(self, text: str, *, width: int, checkable: bool = False, special: bool = False) -> QPushButton:
        button = QPushButton(text)
        button.setFixedSize(width, 38)
        button.setCheckable(checkable)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setStyleSheet(BUTTON_STYLE)
        button.setProperty("active", False)
        if special:
            button.setObjectName("special")
        self._all_buttons.append(button)
        return button

    def _place(self) -> None:
        screen = QApplication.primaryScreen()
        if not screen:
            return
        geometry = screen.availableGeometry()
        x = geometry.center().x() - self.width() // 2
        y = geometry.bottom() - self.height() - 14
        self.move(max(geometry.left(), x), max(geometry.top(), y))

    # ---------- manual key handling ----------

    def _on_shift_toggled(self, checked: bool) -> None:
        self._shift = bool(checked)
        self._refresh_key_labels()

    def _refresh_key_labels(self) -> None:
        for char, button in self._char_buttons.items():
            if self._shift:
                label = char.upper() if char.isalpha() else _SHIFT_MAP.get(char, char)
            else:
                label = char.upper() if char.isalpha() else char
            button.setText(label)
        self._shift_btn.setText("SHIFT" if self._shift else "Shift")

    def _set_shift(self, value: bool) -> None:
        if self._shift_btn.isChecked() != value:
            self._shift_btn.blockSignals(True)
            self._shift_btn.setChecked(value)
            self._shift_btn.blockSignals(False)
        self._shift = value
        self._refresh_key_labels()

    def _on_char_clicked(self, base: str) -> None:
        if self._shift:
            char = base.upper() if base.isalpha() else _SHIFT_MAP.get(base, base)
        else:
            char = base
        self.text_key.emit(char)
        if len(self._pressed_text) < 120:
            self._pressed_text += char
        self.preview_label.setText(self._pressed_text or " ")
        self._set_active_keys([base])
        if self._shift and (base.isalpha() or base in _SHIFT_MAP):
            self._set_shift(False)
        self._schedule_hide()

    def _on_special_clicked(self, name: str) -> None:
        token = name.lower()
        self.special_key.emit(token)
        if token == "backspace":
            self._pressed_text = self._pressed_text[:-1]
        elif token in {"space", "spacebar"}:
            self._pressed_text += " "
        elif token in {"enter", "return"}:
            self._pressed_text += "\n"
        elif token == "tab":
            self._pressed_text += "    "
        self.preview_label.setText(self._pressed_text.strip() or self._pressed_text or " ")
        self._set_active_keys([token])
        self._schedule_hide()

    # ---------- HUD for JO AI typing / keys ----------

    def flash_typing(self, event: dict[str, Any]) -> None:
        """Show keys/text for a desktop input event emitted by the executor."""
        if not isinstance(event, dict):
            return
        action = str(event.get("action", "")).lower()
        keys: list[str] = []
        if action == "type":
            text = str(event.get("text", ""))
            keys = [ch.lower() for ch in text if not ch.isspace()][:64]
            shown = text.replace("\n", " ⏎ ")
            preview = "JO is typing: " + shown
        elif action == "press":
            key = str(event.get("key", ""))
            keys = [key.lower()]
            preview = "JO pressed: " + key
        elif action == "hotkey":
            raw_keys = event.get("keys", [])
            if isinstance(raw_keys, str):
                keys = [part for part in raw_keys.replace(" ", "+").split("+") if part]
            else:
                keys = [str(part) for part in raw_keys]
            preview = "JO pressed: " + "+".join(keys)
        else:
            return

        preview = " ".join(preview.split())
        if len(preview) > 96:
            preview = preview[:93] + "…"
        self.preview_label.setText(preview)
        self._set_active_keys(keys)
        if not self.isVisible():
            self._place()
            self.show()
            self.raise_()
        self._schedule_hide()

    def _schedule_hide(self) -> None:
        if self._pinned:
            self._hide_timer.stop()
        else:
            self._hide_timer.start()

    def _on_hide_timeout(self) -> None:
        self._set_active_keys([])
        if not self._pinned:
            self.hide()

    # ---------- pinning (notch toggle) ----------

    def set_pinned(self, pinned: bool) -> None:
        self._pinned = bool(pinned)
        if self._pinned:
            self._hide_timer.stop()
            self._pressed_text = ""
            self.preview_label.setText("Pinned — click keys to type into the active app")
            self._set_active_keys([])
            self._place()
            self.show()
            self.raise_()
        else:
            self._hide_timer.stop()
            self._set_active_keys([])
            self.hide()

    @property
    def pinned(self) -> bool:
        return self._pinned

    # ---------- key highlighting ----------

    def _button_for_token(self, token: str) -> QPushButton | None:
        key = str(token or "").strip().lower()
        if not key:
            return None
        if key in self._char_buttons:
            return self._char_buttons[key]
        special = _SPECIAL_TOKENS.get(key)
        if special:
            return self._special_buttons.get(special)
        return None

    def _set_active_keys(self, keys: list[str]) -> None:
        active = {str(key).lower() for key in keys if key is not None}
        for token in list(active):
            special = _SPECIAL_TOKENS.get(token)
            if special:
                active.add(special.lower())
        for base, shifted in _SHIFT_MAP.items():
            if shifted in active:
                active.add(base)
        for button in self._all_buttons:
            if button is self._shift_btn:
                continue
            button_text = button.text().lower()
            is_active = button_text in active
            if button.property("active") != is_active:
                button.setProperty("active", is_active)
                button.style().unpolish(button)
                button.style().polish(button)
                button.update()

    # ---------- painting ----------

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        painter.setPen(QPen(QColor(62, 62, 62, 255), 1.5))
        painter.setBrush(QColor(7, 7, 7, 246))
        painter.drawRoundedRect(rect, 18, 18)
