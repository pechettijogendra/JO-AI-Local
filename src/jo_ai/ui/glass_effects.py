"""Glossy liquid glass painting helpers (monochrome macOS notch style)."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPen, QRadialGradient


def draw_glass_panel(
    painter: QPainter,
    rect: QRectF,
    radius: float = 20,
    *,
    opacity: int = 235,
    gloss: bool = True,
) -> None:
    """Draw a translucent glass panel with a visible rim and reflected sheen."""
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)

    # Soft outer shadow
    painter.setBrush(QColor(0, 0, 0, 120))
    painter.drawRoundedRect(rect.adjusted(2, 4, 2, 4), radius, radius)

    # Cool silver-to-charcoal gradient keeps the glass legible on dark desktops.
    base = QLinearGradient(rect.topLeft(), rect.bottomLeft())
    base.setColorAt(0, QColor(53, 55, 62, opacity))
    base.setColorAt(0.12, QColor(31, 32, 37, opacity))
    base.setColorAt(0.55, QColor(16, 17, 20, opacity))
    base.setColorAt(1, QColor(8, 9, 12, opacity))
    painter.setBrush(base)
    painter.drawRoundedRect(rect, radius, radius)

    # Inner top gloss (liquid highlight)
    if gloss:
        sheen_height = min(max(rect.height() * 0.24, 38), 72)
        sheen = QRectF(rect.left() + 3, rect.top() + 2, rect.width() - 6, sheen_height)
        grad = QLinearGradient(sheen.topLeft(), sheen.bottomLeft())
        grad.setColorAt(0, QColor(255, 255, 255, 58))
        grad.setColorAt(0.22, QColor(220, 224, 232, 24))
        grad.setColorAt(1, QColor(255, 255, 255, 0))
        painter.setBrush(grad)
        painter.drawRoundedRect(sheen, max(radius - 3, 1), max(radius - 3, 1))

    # Crisp internal border
    pen = QPen(QColor(225, 228, 236, 88))
    pen.setWidth(1)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), radius, radius)


def draw_status_glow(
    painter: QPainter,
    cx: float,
    cy: float,
    radius_px: float,
    color: QColor,
    alpha: int = 60,
) -> None:
    """Draw a pulsing radial glow behind the status dot."""
    glow = QColor(color)
    glow.setAlpha(alpha)
    grad = QRadialGradient(cx, cy, radius_px)
    grad.setColorAt(0, glow)
    grad.setColorAt(1, QColor(color.red(), color.green(), color.blue(), 0))
    painter.setBrush(grad)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawEllipse(cx - radius_px, cy - radius_px, radius_px * 2, radius_px * 2)
