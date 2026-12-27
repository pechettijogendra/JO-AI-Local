"""On-screen guidance overlay — Skydive-style visual annotations.

Draws a pulsing highlight ring and label around a target UI element so
"show me where the setting is" works visually without touching the app.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRect, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QApplication, QWidget


class GuideOverlay(QWidget):
    """Transparent always-on-top overlay that highlights a screen region."""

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

        self._targets: list[tuple[QRect, str]] = []
        self._phase = 0.0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)

    def show_target(self, rect: QRect, label: str = "") -> None:
        """Highlight *rect* (screen coordinates) with optional *label*."""
        self.show_targets([(rect, label)])

    def show_targets(self, targets: list[tuple[QRect, str]]) -> None:
        """Draw numbered callouts for validated screen-space target rectangles."""
        if not 1 <= len(targets) <= 8:
            raise ValueError("Screen annotations require between 1 and 8 targets.")
        screen = QApplication.primaryScreen()
        if not screen:
            raise RuntimeError("Cannot display annotations without a screen.")
        virtual_geometry = screen.virtualGeometry()

        validated: list[tuple[QRect, str]] = []
        for rect, label in targets:
            if rect.isEmpty() or not virtual_geometry.intersects(rect):
                raise ValueError("Annotation target is outside the virtual screen bounds.")
            if not isinstance(label, str):
                raise ValueError("Annotation labels must be text.")
            validated.append((QRect(rect), label[:80]))

        margin = 64
        bounds = QRect(validated[0][0])
        for rect, _label in validated[1:]:
            bounds = bounds.united(rect)
        overlay_bounds = bounds.adjusted(-margin, -margin, margin, margin)
        self._targets = validated
        self.setGeometry(overlay_bounds)
        self.show()
        self.raise_()
        self._timer.start(40)

    def clear(self) -> None:
        self._timer.stop()
        self._targets.clear()
        self.hide()

    def _tick(self) -> None:
        self._phase += 0.12
        self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        if not self._targets:
            return

        import math

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pulse = (math.sin(self._phase) + 1) / 2  # 0..1
        painter.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))

        for index, (rect, label) in enumerate(self._targets, start=1):
            local = QRectF(rect.topLeft() - self.geometry().topLeft(), rect.size())
            pad = 4 + 4 * pulse
            outer_pen = QPen(QColor(105, 190, 255, int(100 + 130 * pulse)), 2)
            painter.setPen(outer_pen)
            painter.setBrush(QColor(55, 145, 235, 32))
            painter.drawRoundedRect(local.adjusted(-pad, -pad, pad, pad), 10, 10)

            painter.setPen(QPen(QColor(225, 243, 255, 245), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(local, 8, 8)

            text = f"{index}. {label or 'Target'}"
            text_width = min(painter.fontMetrics().horizontalAdvance(text) + 20, 360)
            label_rect = QRectF(
                max(4, min(local.center().x() - text_width / 2, self.width() - text_width - 4)),
                max(4, local.top() - 38),
                text_width,
                28,
            )
            painter.setPen(QPen(QColor(105, 190, 255, 235), 1))
            painter.setBrush(QColor(10, 20, 34, 238))
            painter.drawRoundedRect(label_rect, 12, 12)
            painter.setPen(QColor(245, 250, 255))
            painter.drawText(
                label_rect.adjusted(10, 0, -10, 0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                text,
            )

            start = QPointF(label_rect.center().x(), label_rect.bottom())
            end = QPointF(local.center().x(), local.top())
            painter.setPen(QPen(QColor(120, 200, 255, 230), 2))
            painter.drawLine(start, end)
            angle = math.atan2(end.y() - start.y(), end.x() - start.x())
            arrow_size = 8
            for offset in (-0.55, 0.55):
                point = QPointF(
                    end.x() - arrow_size * math.cos(angle + offset),
                    end.y() - arrow_size * math.sin(angle + offset),
                )
                painter.drawLine(end, point)
