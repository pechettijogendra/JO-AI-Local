"""Visible cursor animation synchronized with the physical OS pointer."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Event
from typing import Callable

from PySide6.QtCore import QEasingCurve, QPoint, QPropertyAnimation, QTimer, Qt
from PySide6.QtGui import QColor, QCursor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget


@dataclass
class CursorMoveState:
    should_abort: Callable[[], bool]
    interrupted: bool = False


class CursorOverlay(QWidget):
    """Animate the physical pointer while drawing a visible cursor treatment."""

    _HOTSPOT = QPoint(4, 3)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setFixedSize(30, 36)

        self._phase = 0.0
        self._completion: Event | None = None
        self._move_state: CursorMoveState | None = None
        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(32)
        self._pulse_timer.timeout.connect(self._tick)
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self.hide)

        self._animation = QPropertyAnimation(self, b"pos", self)
        self._animation.finished.connect(self._on_animation_finished)
        self._animation.valueChanged.connect(self._sync_os_cursor)

    def move_to(
        self,
        target: QPoint,
        duration_ms: int,
        completion: Event,
        move_state: CursorMoveState,
    ) -> None:
        self._hide_timer.stop()
        if self._animation.state() != QPropertyAnimation.State.Stopped:
            if self._move_state is not None:
                self._move_state.interrupted = True
            self._animation.stop()
            self._on_animation_finished()

        self._completion = completion
        self._move_state = move_state
        self.move(QCursor.pos() - self._HOTSPOT)
        self.show()
        self.raise_()
        self._pulse_timer.start()

        self._animation.setDuration(duration_ms)
        self._animation.setStartValue(self.pos())
        self._animation.setEndValue(target - self._HOTSPOT)
        self._animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._animation.start()

    def _sync_os_cursor(self, position: object = None) -> None:
        state = self._move_state
        if state and state.should_abort():
            state.interrupted = True
            self._animation.stop()
            self._on_animation_finished()
            return
        cursor_position = position if isinstance(position, QPoint) else self.pos()
        QCursor.setPos(cursor_position + self._HOTSPOT)

    def _on_animation_finished(self) -> None:
        completion = self._completion
        state = self._move_state
        if state and state.should_abort():
            state.interrupted = True
        self._completion = None
        self._move_state = None
        if completion:
            completion.set()
        self._hide_timer.start(500)

    def _tick(self) -> None:
        self._phase = (self._phase + 0.16) % 6.28
        self.update()

    def hideEvent(self, event) -> None:  # type: ignore[override]
        self._pulse_timer.stop()
        super().hideEvent(event)

    def paintEvent(self, event) -> None:  # type: ignore[override]
        del event
        import math

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        pulse = (math.sin(self._phase) + 1) / 2
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(130, 198, 255, int(38 + pulse * 55)))
        radius = 7 + pulse * 3
        painter.drawEllipse(
            self._HOTSPOT.x() - radius,
            self._HOTSPOT.y() - radius,
            radius * 2,
            radius * 2,
        )

        pointer = QPainterPath()
        pointer.moveTo(3, 2)
        pointer.lineTo(3, 25)
        pointer.lineTo(9, 19)
        pointer.lineTo(14, 30)
        pointer.lineTo(18, 28)
        pointer.lineTo(13, 17)
        pointer.lineTo(22, 17)
        pointer.closeSubpath()

        painter.setPen(QPen(QColor(8, 10, 14, 235), 2.2))
        painter.setBrush(QColor(248, 250, 255))
        painter.drawPath(pointer)

        painter.setPen(QPen(QColor(125, 190, 255, 230), 0.9))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(pointer)
