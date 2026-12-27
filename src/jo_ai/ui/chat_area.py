"""Scrollable chat area with animated message bubbles and typing indicator (monochrome)."""

from __future__ import annotations

from PySide6.QtCore import QEasingCurve, QPropertyAnimation, QTimer, Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from jo_ai.ui.theme import (
    BACKGROUND,
    DOT_INTERVAL,
    FADE_DURATION,
    RADIUS_MD,
    TEXT_MAIN,
    TEXT_SECONDARY,
)
from jo_ai.ui.widgets import ChatBubble, StatusDot


class ChatArea(QScrollArea):
    """Scrollable container that holds chat bubbles and a typing indicator."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setStyleSheet(f"background: {BACKGROUND}; border: none;")

        self.inner = QWidget()
        self.inner.setStyleSheet(f"background: {BACKGROUND};")
        self.layout = QVBoxLayout(self.inner)
        self.layout.setContentsMargins(24, 24, 24, 24)
        self.layout.setSpacing(14)
        self.layout.addStretch()

        self.setWidget(self.inner)

        # Typing indicator row
        self.typing_row = QWidget()
        self.typing_layout = QHBoxLayout(self.typing_row)
        self.typing_layout.setContentsMargins(0, 0, 0, 0)
        self.typing_layout.setSpacing(10)

        self.status_dot = StatusDot()
        self.typing_label = QLabel("JO is thinking")
        self.typing_label.setStyleSheet(
            f"color: {TEXT_SECONDARY}; font-size: 12px; font-weight: 500;"
        )

        self.typing_layout.addWidget(self.status_dot)
        self.typing_layout.addWidget(self.typing_label)
        self.typing_layout.addStretch()

        self.typing_row.hide()
        self.layout.insertWidget(self.layout.count() - 1, self.typing_row)

        # Dot animation timer
        self._dot_count = 0
        self._dot_timer = QTimer(self)
        self._dot_timer.timeout.connect(self._animate_dots)

        # Fade animation for typing row
        self._typing_anim = QPropertyAnimation(self.typing_row, b"windowOpacity", self)
        self._typing_anim.setDuration(FADE_DURATION)
        self._typing_anim.setEasingCurve(QEasingCurve.Type.OutCubic)

    def add_user_message(self, text: str) -> None:
        bubble = ChatBubble(text, is_user=True)
        self.layout.insertWidget(self.layout.count() - 1, bubble)
        bubble.fade_in()
        self._scroll_to_bottom()

    def add_assistant_message(self, text: str) -> None:
        bubble = ChatBubble(text, is_user=False)
        self.layout.insertWidget(self.layout.count() - 1, bubble)
        bubble.fade_in()
        self._scroll_to_bottom()

    def show_typing(self, show: bool = True) -> None:
        if show:
            self.typing_row.show()
            self.status_dot.set_status("thinking")
            self._dot_count = 0
            self._dot_timer.start(DOT_INTERVAL)
            self._typing_anim.setStartValue(0.0)
            self._typing_anim.setEndValue(1.0)
            self._typing_anim.start()
            self._scroll_to_bottom()
        else:
            self._dot_timer.stop()
            self.typing_row.hide()

    def _animate_dots(self) -> None:
        self._dot_count = (self._dot_count % 3) + 1
        dots = "." * self._dot_count
        self.typing_label.setText(f"JO is thinking{dots}")
        self._scroll_to_bottom()

    def _scroll_to_bottom(self) -> None:
        QTimer.singleShot(60, lambda: self.verticalScrollBar().setValue(
            self.verticalScrollBar().maximum()
        ))
