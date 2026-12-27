"""Reusable animated widgets for JO AI liquid glass notch UI."""

from __future__ import annotations

from PySide6.QtCore import QEasingCurve, QPropertyAnimation, QTimer, Qt
from PySide6.QtGui import QColor, QPainter, QBrush
from PySide6.QtWidgets import QFrame, QGraphicsOpacityEffect, QLabel, QVBoxLayout, QWidget

from jo_ai.ui.theme import ANIM_DURATION, BORDER, RADIUS_MD


class StatusDot(QWidget):
    """Animated pulsing status dot (monochrome)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(8, 8)
        self._color = QColor("#FFFFFF")
        self._alpha = 0
        self._direction = 1
        self._active = False
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)

    def set_status(self, status: str) -> None:
        self._active = status in ("online", "thinking", "listening")
        colors = {
            "online": "#FFFFFF",
            "thinking": "#888888",
            "listening": "#FFFFFF",
            "error": "#555555",
            "offline": "#444444",
        }
        self._color = QColor(colors.get(status, "#FFFFFF"))
        if self._active:
            self._timer.start(50)
        else:
            self._timer.stop()
            self._alpha = 0
        self.update()

    def _tick(self) -> None:
        self._alpha += 20 * self._direction
        if self._alpha >= 90:
            self._alpha = 90
            self._direction = -1
        elif self._alpha <= 0:
            self._alpha = 0
            self._direction = 1
        self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        if self._active and self._alpha > 0:
            glow = QColor(self._color)
            glow.setAlpha(self._alpha)
            painter.setBrush(QBrush(glow))
            painter.drawEllipse(-4, -4, 16, 16)
        painter.setBrush(QBrush(self._color))
        painter.drawEllipse(0, 0, 8, 8)


class ChatBubble(QFrame):
    """Animated chat message bubble with real opacity effect."""

    def __init__(self, text: str, is_user: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("chatBubble")
        self._is_user = is_user

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(0)

        self.label = QLabel(text)
        self.label.setWordWrap(True)
        self.label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.LinksAccessibleByMouse
        )
        layout.addWidget(self.label)

        if is_user:
            self.setStyleSheet(
                f"QFrame#chatBubble {{ background: #FFFFFF; color: #000000; "
                f"border: 1px solid #FFFFFF; border-radius: {RADIUS_MD}px; }}"
            )
            self.label.setStyleSheet("color: #000000; font-size: 13px; background: transparent; border: none;")
        else:
            self.setStyleSheet(
                f"QFrame#chatBubble {{ background: #0C0C0C; color: #FFFFFF; "
                f"border: 1px solid #202020; border-radius: {RADIUS_MD}px; }}"
            )
            self.label.setStyleSheet("color: #FFFFFF; font-size: 13px; background: transparent; border: none;")

        # Real fade-in using QGraphicsOpacityEffect (works on child widgets)
        self._effect = QGraphicsOpacityEffect(self)
        self._effect.setOpacity(0.0)
        self.setGraphicsEffect(self._effect)
        self._anim = QPropertyAnimation(self._effect, b"opacity", self)
        self._anim.setDuration(ANIM_DURATION)
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.start()

    def fade_in(self) -> None:
        self._anim.start()
