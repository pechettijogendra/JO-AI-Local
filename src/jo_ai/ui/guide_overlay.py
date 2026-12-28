"""On-screen guidance and annotation overlay — Skydive-style visual layer.

Draws pulsing highlights, arrows, circles and text notes directly over the
user's applications.  The overlay is click-through, always on top and never
takes keyboard focus, so the user can keep working underneath it.  Nothing is
painted into other applications; clearing the overlay removes every mark.

Used by "show me where X is" (UIA target boxes) and by drawing commands such
as "draw an arrow from 100,100 to 400,250".
"""

from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import QPointF, QRect, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QApplication, QWidget

from jo_ai.annotations import (
    annotation_bounds,
    arrow_head,
    normalize_annotations,
)

_PEN_DARK = QColor(8, 16, 28, 235)
_PEN_ACCENT = QColor(105, 190, 255, 235)
_PEN_BRIGHT = QColor(232, 245, 255, 250)
_LABEL_BG = QColor(10, 20, 34, 240)
_TEXT = QColor(245, 250, 255)


class GuideOverlay(QWidget):
    """Transparent, click-through, always-on-top annotation layer."""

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
        self._annotations: list[dict[str, Any]] = []
        self._phase = 0.0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)

    # ---------- public API ----------

    @property
    def annotation_count(self) -> int:
        return len(self._annotations)

    def show_target(self, rect: QRect, label: str = "") -> None:
        """Highlight *rect* (screen coordinates) with optional *label*."""
        self.show_targets([(rect, label)])

    def show_targets(self, targets: list[tuple[QRect, str]]) -> None:
        """Draw numbered callouts for validated screen-space target rectangles."""
        if not 1 <= len(targets) <= 8:
            raise ValueError("Screen annotations require between 1 and 8 targets.")
        items: list[dict[str, Any]] = []
        for rect, label in targets:
            if rect.isEmpty():
                raise ValueError("Annotation target has no area.")
            if not isinstance(label, str):
                raise ValueError("Annotation labels must be text.")
            items.append(
                {
                    "type": "box",
                    "left": rect.left(),
                    "top": rect.top(),
                    "right": rect.left() + rect.width(),
                    "bottom": rect.top() + rect.height(),
                    "label": label,
                }
            )
        self.show_annotations(items)

    def show_annotations(self, annotations: list[dict[str, Any]]) -> None:
        """Draw boxes, circles, arrows and/or text notes over the screen."""
        normalized = normalize_annotations(annotations)
        screen = QApplication.primaryScreen()
        if not screen:
            raise RuntimeError("Cannot display annotations without a screen.")
        virtual_geometry = screen.virtualGeometry()
        bounds = annotation_bounds(normalized)
        visible = QRect(bounds["left"], bounds["top"], bounds["right"] - bounds["left"], bounds["bottom"] - bounds["top"])
        if not virtual_geometry.intersects(visible):
            raise ValueError("Annotation is outside the virtual screen bounds.")

        self._annotations = normalized
        self._targets = [
            (
                QRect(item["left"], item["top"], item["right"] - item["left"], item["bottom"] - item["top"]),
                str(item.get("label") or ""),
            )
            for item in normalized
            if item["type"] in {"box", "circle"}
        ]
        # Extra room for label pills above boxes and beside arrows/text notes.
        overlay_bounds = QRect(
            bounds["left"] - 70,
            bounds["top"] - 70,
            (bounds["right"] - bounds["left"]) + 140,
            (bounds["bottom"] - bounds["top"]) + 140,
        )
        self.setGeometry(overlay_bounds)
        self.show()
        self.raise_()
        self._timer.start(40)

    def clear(self) -> None:
        self._timer.stop()
        self._targets.clear()
        self._annotations.clear()
        self.hide()

    # ---------- painting ----------

    def _tick(self) -> None:
        self._phase += 0.12
        self.update()

    def _draw_pill(self, painter: QPainter, rect: QRectF, text: str) -> None:
        rect = QRectF(rect)
        rect.setWidth(min(rect.width(), 460.0))
        rect.setLeft(max(4.0, min(rect.left(), self.width() - rect.width() - 4.0)))
        rect.setTop(max(4.0, min(rect.top(), self.height() - rect.height() - 4.0)))
        painter.setPen(QPen(QColor(105, 190, 255, 235), 1))
        painter.setBrush(_LABEL_BG)
        painter.drawRoundedRect(rect, 12, 12)
        painter.setPen(_TEXT)
        painter.drawText(
            rect.adjusted(10, 0, -10, 0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            text,
        )

    def _draw_connector(self, painter: QPainter, start: QPointF, end: QPointF) -> None:
        painter.setPen(QPen(QColor(120, 200, 255, 230), 2))
        painter.drawLine(start, end)
        w1, w2 = arrow_head(start.x(), start.y(), end.x(), end.y(), size=8.0)
        painter.drawLine(end, QPointF(*w1))
        painter.drawLine(end, QPointF(*w2))

    def paintEvent(self, event) -> None:  # type: ignore[override]
        if not self._annotations:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pulse = (math.sin(self._phase) + 1) / 2  # 0..1
        painter.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        metrics = painter.fontMetrics()
        origin = self.geometry().topLeft()

        for index, item in enumerate(self._annotations, start=1):
            kind = item["type"]
            label = str(item.get("label") or "")
            if kind in {"box", "circle"}:
                rect = QRect(item["left"], item["top"], item["right"] - item["left"], item["bottom"] - item["top"])
                local = QRectF(rect.topLeft() - origin, rect.size())
                pad = 4 + 4 * pulse
                painter.setPen(QPen(QColor(105, 190, 255, int(100 + 130 * pulse)), 2))
                painter.setBrush(QColor(55, 145, 235, 32))
                if kind == "circle":
                    painter.drawEllipse(local.adjusted(-pad, -pad, pad, pad))
                    painter.setPen(QPen(QColor(225, 243, 255, 245), 2))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawEllipse(local)
                else:
                    painter.drawRoundedRect(local.adjusted(-pad, -pad, pad, pad), 10, 10)
                    painter.setPen(QPen(QColor(225, 243, 255, 245), 2))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawRoundedRect(local, 8, 8)

                text = f"{index}. {label or 'Target'}"
                text_width = min(metrics.horizontalAdvance(text) + 20, 360)
                label_rect = QRectF(
                    local.center().x() - text_width / 2,
                    local.top() - 38,
                    text_width,
                    28,
                )
                pill_left = max(4.0, min(label_rect.left(), self.width() - text_width - 4.0))
                label_rect.moveLeft(pill_left)
                self._draw_pill(painter, label_rect, text)
                self._draw_connector(
                    painter,
                    QPointF(label_rect.center().x(), label_rect.bottom()),
                    QPointF(local.center().x(), local.top()),
                )
            elif kind == "arrow":
                start = QPointF(item["x1"] - origin.x(), item["y1"] - origin.y())
                end = QPointF(item["x2"] - origin.x(), item["y2"] - origin.y())
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(_PEN_DARK, 9, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                painter.drawLine(start, end)
                painter.setPen(QPen(_PEN_ACCENT, 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                painter.drawLine(start, end)
                wing1, wing2 = arrow_head(start.x(), start.y(), end.x(), end.y(), size=14.0, spread=0.55)
                painter.setPen(QPen(_PEN_BRIGHT, 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                painter.drawLine(end, QPointF(*wing1))
                painter.drawLine(end, QPointF(*wing2))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(105, 190, 255, int(180 + 60 * pulse)))
                painter.drawEllipse(start, 5.0, 5.0)
                if label:
                    text = f"{index}. {label}"
                    text_width = min(metrics.horizontalAdvance(text) + 20, 360)
                    mid_x = (start.x() + end.x()) / 2
                    mid_y = (start.y() + end.y()) / 2
                    self._draw_pill(
                        painter,
                        QRectF(mid_x - text_width / 2, mid_y - 42, text_width, 28),
                        text,
                    )
            elif kind == "text":
                text = f"{index}. {item['text']}"
                width = min(metrics.horizontalAdvance(text) + 24, 460)
                note = QRectF(item["x"] - origin.x(), item["y"] - origin.y(), width, 30)
                glow = QColor(105, 190, 255, int(70 + 90 * pulse))
                painter.setPen(QPen(glow, 4))
                painter.setBrush(_LABEL_BG)
                painter.drawRoundedRect(note, 12, 12)
                painter.setPen(QPen(QColor(225, 243, 255, 235), 1))
                painter.drawRoundedRect(note, 12, 12)
                painter.setPen(_TEXT)
                painter.drawText(
                    note.adjusted(12, 0, -10, 0),
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                    text,
                )
