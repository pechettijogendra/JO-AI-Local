"""JO AI floating notch — redesigned macOS-style liquid glass capsule.

Fixes from previous version:
  • Real expand/collapse size animation
  • Send button enables as soon as text is typed
  • Model requests run on a worker thread (UI never freezes)
  • Drag AND click both work on the pill
  • Auto-collapse resets on activity and never fires while busy
  • Bubble fade uses QGraphicsOpacityEffect (actually animates)
  • Rounded corner mask clips all child widgets cleanly
  • Crisp monochrome vector icons
  • Single _on_mic_toggled handler
  • Approval dialog for high-risk actions
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import (
    QEasingCurve,
    QObject,
    QPoint,
    QPropertyAnimation,
    QRect,
    QRectF,
    QSize,
    QThread,
    QTimer,
    Qt,
    Signal,
    Slot,
)
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap, QRegion
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from jo_ai.ui.glass_effects import draw_glass_panel
from jo_ai.ui.theme import (
    ACCENT_PRIMARY,
    ACCENT_HOVER,
    ACCENT_SECONDARY,
    ACCENT_TERTIARY,
    BACKGROUND,
    BORDER,
    BORDER_FOCUS,
    PANEL,
    RADIUS_XL,
    TEXT_MAIN,
    TEXT_SECONDARY,
)
from jo_ai.ui.widgets import ChatBubble, StatusDot
from jo_ai.ui.guide_overlay import GuideOverlay
from jo_ai.ui.cursor_overlay import CursorMoveState, CursorOverlay
from jo_ai.ui.virtual_keyboard import VirtualKeyboardOverlay

PILL_W, PILL_H = 440, 54
PANEL_W, PANEL_H = 480, 460
EXPANDED_W = PANEL_W
PEEK_TAB_H = 6          # visible sliver height when auto-hidden
EDGE_MARGIN = 14        # gap between notch and screen edge
MAX_CHAT_ROWS = 300     # trim oldest bubbles so long sessions stay fast
NOTCH_PRESETS = [
    "top-center", "top-left", "top-right",
    "bottom-center", "bottom-left", "bottom-right",
]


def apply_core_settings(
    core,
    cfg,
    *,
    workspace: str,
    model: str,
    voice_tts: bool,
    microphone: bool,
    action_speed: str,
    cursor_speed: str,
    custom_instructions: str,
    pause_on_user_input: bool,
) -> None:
    """Apply settings from the notch dialog to the running JOApp core.

    Safe when the workspace field is empty or invalid: existing workspace and
    tools stay untouched instead of crashing or rebinding to a bad path.
    """
    if workspace and Path(workspace).is_dir():
        core.set_workspace(workspace)
    model = (model or "").strip()
    if model and model != getattr(core, "model_id", ""):
        core.reload_model(model)
    core.enable_voice = bool(voice_tts)
    core.enable_microphone = bool(microphone)
    if cfg is not None:
        cfg.set("action_speed", action_speed.lower())
        cfg.set("cursor_speed", cursor_speed.lower())
        cfg.set("custom_instructions", (custom_instructions or "").strip())
        cfg.set("pause_on_user_input", bool(pause_on_user_input))
        cfg.set("model_id", core.model_id)
        cfg.set("workspace", str(core.workspace_root))
        cfg.set("voice_tts", bool(core.enable_voice))
        cfg.set("microphone_permission", bool(core.enable_microphone))
    if hasattr(core, "action_executor"):
        core.action_executor.action_delay = cfg.action_delay if cfg is not None else 0.0
    if hasattr(core, "task_controller"):
        core.task_controller.pause_on_user_input = bool(pause_on_user_input)


class _StreamCancel:
    """Duck-typed cancel_event for chat_stream: UI stop OR task cancel."""

    def __init__(self, event: threading.Event, task_controller) -> None:
        self._event = event
        self._task = task_controller

    def is_set(self) -> bool:
        if self._event.is_set():
            return True
        task = self._task
        try:
            return bool(task is not None and task.cancelled)
        except Exception:  # noqa: BLE001
            return False


class _Worker(QObject):
    """Runs JOApp.handle_request on a background thread."""

    request = Signal(str, str)   # request_id, text
    finished = Signal(str, str)  # request_id, response
    delta = Signal(str, str)     # request_id, streamed text piece
    voice_requested = Signal(object)
    voice_finished = Signal(object)

    def __init__(self, app_core) -> None:
        super().__init__()
        self.app_core = app_core
        self.cancel_event = threading.Event()
        self.request.connect(self.run_request)
        self.voice_requested.connect(self.run_voice)

    @Slot(str, str)
    def run_request(self, request_id: str, text: str) -> None:
        task = getattr(self.app_core, "task_controller", None)
        cancel = _StreamCancel(self.cancel_event, task)
        try:
            reply = self.app_core.handle_request(
                text,
                on_delta=lambda piece: self.delta.emit(request_id, piece),
                cancel_event=cancel,
            )
        except Exception as exc:  # noqa: BLE001
            reply = f"❌ Error: {exc}"
        self.finished.emit(request_id, reply)

    @Slot(object)
    def run_voice(self, cancel_event: threading.Event) -> None:
        try:
            self.voice_finished.emit(
                (self.app_core.listen(timeout=10, cancel_event=cancel_event), None)
            )
        except Exception as exc:  # noqa: BLE001
            self.voice_finished.emit((None, str(exc)))


class _CursorBridge(QObject):
    requested = Signal(QPoint, int, object, object)
    step_requested = Signal(str)
    input_event = Signal(object)


class FloatingBar(QFrame):
    """macOS Notch-style floating capsule with liquid glass UI."""

    def __init__(self, app_core, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.app_core = app_core
        self._config = getattr(app_core, "config", None)
        self._expanded = False
        self._request_active = False
        self._voice_active = False
        self._busy = False
        self._voice_listening = False
        self._voice_cancel_event = threading.Event()
        self._request_counter = 0
        self._drag_pos = None
        self._press_pos = None
        self._pending_texts: list[str] = []
        self._stream_bubble = None
        self._stream_row = None
        self._stream_text = ""
        self._peek_hidden = False
        self._busy_since: float | None = None
        self._panel_h = PANEL_H
        self._dock_bottom = False
        self._last_rect = QRect(0, EDGE_MARGIN, PILL_W, PILL_H)
        self._anim_pos: QPropertyAnimation | None = None
        self._anim_size: QPropertyAnimation | None = None

        # Frameless, always on top, translucent
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        # Start at collapsed size (no setFixedSize so animation can run)
        self.setMinimumSize(PILL_W, PILL_H)
        self.setMaximumSize(EXPANDED_W, PANEL_H + PILL_H + EDGE_MARGIN * 2)
        self.resize(PILL_W, PILL_H)
        self._apply_saved_geometry(animate=False)

        # Auto-collapse timer (resets on activity)
        self._collapse_timer = QTimer(self)
        self._collapse_timer.setSingleShot(True)
        self._collapse_timer.setInterval(20000)
        self._collapse_timer.timeout.connect(self._on_idle_timeout)

        # Auto-hide (temporary hide) + busy elapsed timers
        self._autohide_timer = QTimer(self)
        self._autohide_timer.setSingleShot(True)
        self._autohide_timer.timeout.connect(self._on_autohide_timeout)
        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(1000)
        self._elapsed_timer.timeout.connect(self._on_elapsed_tick)

        # Skydive-style on-screen guidance overlay
        self.guide = GuideOverlay()
        self.cursor_overlay = CursorOverlay()
        self.keyboard_overlay = VirtualKeyboardOverlay()
        self._live_was_running = False
        self._cursor_bridge = _CursorBridge(self)
        self._cursor_bridge.requested.connect(self._start_cursor_animation)
        self._cursor_bridge.step_requested.connect(self._update_step)
        self._cursor_bridge.input_event.connect(self._on_input_event)

        # System tray icon (Show/Hide/Quit)
        self._tray = None
        self._tray_autohide_action = None
        self._setup_tray()

        # Worker thread for model/action calls
        self._thread = QThread(self)
        self._worker = _Worker(app_core)
        self._worker.moveToThread(self._thread)
        self._thread.finished.connect(self._worker.deleteLater)
        self._worker.finished.connect(self._on_request_finished)
        self._worker.delta.connect(self._on_stream_delta)
        self._worker.voice_finished.connect(self._on_voice_finished)
        self._thread.start()

        self._init_ui()
        self.setMask(self._rounded_mask(self.size()))
        self.keyboard_overlay.text_key.connect(self._on_virtual_key_text)
        self.keyboard_overlay.special_key.connect(self._on_virtual_key_special)
        self._live_timer = QTimer(self)
        self._live_timer.setInterval(1000)
        self._live_timer.timeout.connect(self._poll_screen_monitor)
        self._refresh_live_indicator()

    # ---------- Geometry, position presets & mask ----------

    def _screen_rect(self) -> QRect:
        screen = QApplication.screenAt(self.pos()) or QApplication.primaryScreen()
        return screen.availableGeometry() if screen else QRect(0, 0, 1920, 1080)

    def _current_preset(self) -> str:
        cfg = self._config
        if cfg is None:
            return "top-center"
        try:
            return cfg.notch_position
        except Exception:  # noqa: BLE001
            return "top-center"

    def _panel_height_for(self, screen: QRect) -> int:
        """Chat panel height clamped so the expanded notch never overflows."""
        available = screen.height() - PILL_H - EDGE_MARGIN * 2 - 8
        return max(240, min(PANEL_H, available))

    def _target_geometry(self, expanded: bool) -> QRect:
        """Rect the notch should occupy for the saved position preset."""
        screen = self._screen_rect()
        preset = self._current_preset()
        w = PANEL_W if expanded else PILL_W
        h = (PILL_H + self._panel_h) if expanded else PILL_H
        self._panel_h = self._panel_height_for(screen)
        if expanded:
            h = PILL_H + self._panel_h

        margin = EDGE_MARGIN
        if preset == "custom":
            x, y = self._config.notch_custom_pos if self._config else (0, margin)
            cx = x + PILL_W // 2
            cy = y + PILL_H // 2
            dock_bottom = cy > screen.center().y()
            left = cx - w // 2
            if dock_bottom:
                top = y + PILL_H - h
            else:
                top = y
        else:
            dock_bottom = preset.startswith("bottom")
            if preset.endswith("left"):
                left = screen.left() + margin
            elif preset.endswith("right"):
                left = screen.right() - margin - w + 1
            else:
                left = screen.center().x() - w // 2
            if dock_bottom:
                top = screen.bottom() - margin - h + 1
            else:
                top = screen.top() + margin

        left = max(screen.left() + 4, min(left, screen.right() - w + 4))
        top = max(screen.top() + 4, min(top, screen.bottom() - h + 4))
        self._dock_bottom = dock_bottom
        return QRect(left, top, w, h)

    def _apply_saved_geometry(self, animate: bool = True) -> None:
        """Move/size the notch to its saved preset (or dragged custom spot)."""
        rect = self._target_geometry(self._expanded)
        self._last_rect = rect
        if animate and self.isVisible():
            self._animate_geometry(rect)
        else:
            self.move(rect.topLeft())
            self.resize(rect.size())

    def set_notch_position(self, preset: str) -> None:
        """Switch dock preset (or 'custom'), persist it and re-dock smoothly."""
        preset = str(preset or "").lower()
        if preset not in NOTCH_PRESETS and preset != "custom":
            preset = "top-center"
        if self._config is not None:
            try:
                self._config.set("notch_position", preset)
            except Exception:  # noqa: BLE001
                pass
        self._apply_saved_geometry(animate=True)

    def _save_custom_position(self) -> None:
        """Persist the current dragged position as the custom anchor."""
        if self._config is None or self._expanded:
            return
        try:
            self._config.set("notch_position", "custom")
            self._config.set("notch_x", int(self.pos().x()))
            self._config.set("notch_y", int(self.pos().y()))
        except Exception:  # noqa: BLE001
            pass

    def _rounded_mask(self, size: QSize) -> QRegion:
        path = QPainterPath()
        path.addRoundedRect(QRectF(0, 0, size.width(), size.height()), RADIUS_XL, RADIUS_XL)
        return QRegion(path.toFillPolygon().toPolygon())

    def _arrange_children(self) -> None:
        """Place pill/panel inside the widget; bottom docks put the panel above."""
        if not hasattr(self, "pill"):
            return
        expanded_h = PILL_H + self._panel_h
        if self._expanded and self._dock_bottom:
            self.panel.setGeometry(0, 0, PANEL_W, self._panel_h)
            self.pill.setGeometry(0, self._panel_h, PANEL_W, PILL_H)
        elif self._expanded:
            self.pill.setGeometry(0, 0, PANEL_W, PILL_H)
            self.panel.setGeometry(0, PILL_H, PANEL_W, self._panel_h)
        else:
            self.pill.setGeometry(0, 0, PILL_W, PILL_H)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self.setMask(self._rounded_mask(self.size()))
        self._arrange_children()

    # ---------- Animated geometry ----------

    def _animate_geometry(self, rect: QRect, duration: int = 180) -> None:
        if self._anim_pos is not None:
            self._anim_pos.stop()
        if self._anim_size is not None:
            self._anim_size.stop()
        self._anim_pos = QPropertyAnimation(self, b"pos", self)
        self._anim_pos.setDuration(duration)
        self._anim_pos.setStartValue(self.pos())
        self._anim_pos.setEndValue(rect.topLeft())
        self._anim_pos.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim_size = QPropertyAnimation(self, b"size", self)
        self._anim_size.setDuration(duration)
        self._anim_size.setStartValue(self.size())
        self._anim_size.setEndValue(rect.size())
        self._anim_size.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim_pos.start()
        self._anim_size.start()

    # ---------- Temporary hide (peek tab) ----------

    def _arm_autohide(self) -> None:
        seconds = 0
        if self._config is not None:
            try:
                seconds = int(self._config.notch_autohide_seconds)
            except Exception:  # noqa: BLE001
                seconds = 0
        if seconds > 0 and not self._expanded and not self._busy and self.isVisible():
            self._autohide_timer.start(seconds * 1000)
        else:
            self._autohide_timer.stop()

    def _on_autohide_timeout(self) -> None:
        if (
            not self.isVisible()
            or self._expanded
            or self._busy
            or self._voice_active
            or self._peek_hidden
        ):
            self._arm_autohide()
            return
        self._peek_hide()

    def _peek_hide(self) -> None:
        """Slide the collapsed notch until only a thin tab stays on the edge."""
        if self._peek_hidden or self._expanded or not self.isVisible():
            return
        screen = self._screen_rect()
        h = self.height()
        dock_bottom = self.pos().y() + h // 2 > screen.center().y()
        if dock_bottom:
            target_y = screen.bottom() - PEEK_TAB_H + 1
        else:
            target_y = screen.top() - h + PEEK_TAB_H
        self._peek_hidden = True
        self._autohide_timer.stop()
        if self._anim_pos is not None:
            self._anim_pos.stop()
        self._anim_pos = QPropertyAnimation(self, b"pos", self)
        self._anim_pos.setDuration(160)
        self._anim_pos.setStartValue(self.pos())
        self._anim_pos.setEndValue(QPoint(self.pos().x(), target_y))
        self._anim_pos.setEasingCurve(QEasingCurve.Type.InCubic)
        self._anim_pos.start()

    def _peek_restore(self) -> None:
        """Slide the notch back from the edge tab to its saved position."""
        if not self._peek_hidden:
            return
        self._peek_hidden = False
        rect = self._target_geometry(False)
        self._last_rect = rect
        if self._anim_pos is not None:
            self._anim_pos.stop()
        if self._anim_size is not None:
            self._anim_size.stop()
        self.resize(QSize(PILL_W, PILL_H))
        self._arrange_children()
        self._anim_pos = QPropertyAnimation(self, b"pos", self)
        self._anim_pos.setDuration(160)
        self._anim_pos.setStartValue(self.pos())
        self._anim_pos.setEndValue(rect.topLeft())
        self._anim_pos.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim_pos.start()
        self._arm_autohide()

    def enterEvent(self, event) -> None:  # type: ignore[override]
        if self._peek_hidden:
            self._peek_restore()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # type: ignore[override]
        super().leaveEvent(event)

    # ---------- Public show/hide (hotkey) ----------

    def show_notch(self) -> None:
        self._peek_hidden = False
        if not self.isVisible():
            self._apply_saved_geometry(animate=False)
        self.show()
        self.raise_()
        self._arm_autohide()

    def hide_notch(self) -> None:
        self._peek_hidden = False
        self._autohide_timer.stop()
        self.hide()

    def toggle_notch(self) -> None:
        if self._peek_hidden:
            self._peek_restore()
        elif self.isVisible():
            self.hide_notch()
        else:
            self.show_notch()

    def _setup_tray(self) -> None:
        """Add a taskbar tray icon with Show/Hide/Quit (Skydive-style)."""
        try:
            from PySide6.QtWidgets import QMenu, QSystemTrayIcon
            if not QSystemTrayIcon.isSystemTrayAvailable():
                return
            tray = QSystemTrayIcon(self._make_icon("microphone"), self)
            menu = QMenu()
            show_action = menu.addAction("Show / Hide JO AI (Ctrl+J)")
            show_action.triggered.connect(self.toggle_notch)

            position_menu = menu.addMenu("Notch position")
            from PySide6.QtGui import QActionGroup
            position_group = QActionGroup(position_menu)
            position_group.setExclusive(True)
            current = self._current_preset()
            for preset in NOTCH_PRESETS + ["custom"]:
                label = preset.replace("-", " ").title()
                action = position_menu.addAction(label)
                action.setCheckable(True)
                action.setChecked(current == preset)
                position_group.addAction(action)
                action.triggered.connect(
                    lambda _checked=False, p=preset: self.set_notch_position(p)
                )

            seconds = 0
            if self._config is not None:
                try:
                    seconds = int(self._config.notch_autohide_seconds)
                except Exception:  # noqa: BLE001
                    seconds = 0
            autohide_action = menu.addAction("Auto-hide when idle (2 min)")
            autohide_action.setCheckable(True)
            autohide_action.setChecked(seconds > 0)
            autohide_action.triggered.connect(self._on_tray_autohide_toggled)
            self._tray_autohide_action = autohide_action

            clear_action = menu.addAction("Clear guide / annotations")
            clear_action.triggered.connect(self.guide.clear)
            quit_action = menu.addAction("Quit JO AI")
            quit_action.triggered.connect(QApplication.quit)
            tray.setContextMenu(menu)
            tray.setToolTip("JO AI — Local desktop assistant")
            tray.activated.connect(lambda reason: self.toggle_notch()
                                   if reason == QSystemTrayIcon.ActivationReason.Trigger else None)
            tray.show()
            self._tray = tray
        except Exception:  # noqa: BLE001
            self._tray = None

    def _on_tray_autohide_toggled(self, checked: bool) -> None:
        if self._config is None:
            return
        try:
            self._config.set("notch_autohide_seconds", 120 if checked else 0)
        except Exception:  # noqa: BLE001
            pass
        self._arm_autohide()

    # ---------- UI construction ----------

    def _make_icon(self, name: str, color: str = "#E6E7EB") -> QIcon:
        pixmap = QPixmap(20, 20)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(
            QPen(
                QColor(color),
                1.7,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
        )
        painter.setBrush(Qt.BrushStyle.NoBrush)

        if name == "microphone":
            painter.drawRoundedRect(QRectF(7, 2.5, 6, 9), 3, 3)
            path = QPainterPath()
            path.moveTo(4.5, 9)
            path.lineTo(4.5, 10.5)
            path.cubicTo(4.5, 17, 15.5, 17, 15.5, 10.5)
            path.lineTo(15.5, 9)
            painter.drawPath(path)
            painter.drawLine(10, 15, 10, 18)
            painter.drawLine(7, 18, 13, 18)
        elif name == "capture":
            painter.drawRoundedRect(QRectF(2.5, 4, 15, 13), 2, 2)
            painter.drawLine(3, 7.5, 17, 7.5)
            painter.drawEllipse(QRectF(7.5, 9, 5, 5))
            painter.drawLine(5, 5.8, 6, 5.8)
        elif name == "chevron_up":
            painter.drawLine(5, 12.5, 10, 7.5)
            painter.drawLine(10, 7.5, 15, 12.5)
        elif name == "chevron_down":
            painter.drawLine(5, 7.5, 10, 12.5)
            painter.drawLine(10, 12.5, 15, 7.5)
        elif name == "elements":
            for y in (5, 10, 15):
                painter.drawEllipse(QRectF(3, y - 1, 2, 2))
                painter.drawLine(8, y, 17, y)
        elif name == "window":
            painter.drawRoundedRect(QRectF(3, 3, 14, 14), 2, 2)
            painter.drawLine(3, 7, 17, 7)
            painter.drawLine(5.5, 5, 6.5, 5)
            painter.drawLine(8, 5, 9, 5)
        elif name == "clear":
            painter.drawLine(4, 5, 16, 5)
            painter.drawLine(7, 3, 13, 3)
            path = QPainterPath()
            path.moveTo(5.5, 7)
            path.lineTo(6.5, 17)
            path.lineTo(13.5, 17)
            path.lineTo(14.5, 7)
            painter.drawPath(path)
            painter.drawLine(8.5, 9, 8.5, 15)
            painter.drawLine(11.5, 9, 11.5, 15)
        elif name == "hide":
            path = QPainterPath()
            path.moveTo(2.5, 10)
            path.quadTo(10, 2, 17.5, 10)
            path.quadTo(10, 18, 2.5, 10)
            painter.drawPath(path)
            painter.drawEllipse(QRectF(8, 8, 4, 4))
            painter.drawLine(4, 16, 16, 4)
        elif name == "send":
            path = QPainterPath()
            path.moveTo(2, 9)
            path.lineTo(18, 2)
            path.lineTo(12, 18)
            path.lineTo(9, 11)
            path.closeSubpath()
            painter.drawPath(path)
            painter.drawLine(9, 11, 18, 2)
        elif name == "eye":
            path = QPainterPath()
            path.moveTo(2.5, 10)
            path.quadTo(10, 2, 17.5, 10)
            path.quadTo(10, 18, 2.5, 10)
            painter.drawPath(path)
            painter.drawEllipse(QRectF(7.2, 7.2, 5.6, 5.6))
            painter.drawEllipse(QRectF(9.2, 9.2, 1.6, 1.6))
        elif name == "keyboard":
            painter.drawRoundedRect(QRectF(1.5, 4.5, 17, 11), 2, 2)
            for row_y in (7.2, 9.8):
                for col_x in (4.5, 7.5, 10.5, 13.5):
                    painter.drawPoint(QRectF(col_x, row_y, 0.6, 0.6).center())
            painter.drawLine(6, 13, 14, 13)
        elif name == "settings":
            painter.drawEllipse(QRectF(7.5, 7.5, 5, 5))
            for angle in range(0, 360, 45):
                import math
                rad = math.radians(angle)
                x1 = 10 + 6.5 * math.cos(rad)
                y1 = 10 + 6.5 * math.sin(rad)
                x2 = 10 + 8.5 * math.cos(rad)
                y2 = 10 + 8.5 * math.sin(rad)
                painter.drawLine(x1, y1, x2, y2)
        else:
            painter.end()
            raise ValueError(f"Unknown icon name: {name}")

        painter.end()
        return QIcon(pixmap)

    def _icon_btn(self, icon_name: str, tooltip: str, checkable: bool = False) -> QPushButton:
        btn = QPushButton()
        btn.setIcon(self._make_icon(icon_name))
        btn.setIconSize(QSize(17, 17))
        btn.setFixedSize(30, 30)
        btn.setToolTip(tooltip)
        btn.setCheckable(checkable)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setStyleSheet(
            f"""
            QPushButton {{
                background: #101010;
                color: #FFFFFF;
                border: 1px solid #262626;
                border-radius: 15px;
                font-size: 13px;
                font-weight: 700;
            }}
            QPushButton:hover {{ border: 1px solid #505050; background: #1C1C1C; }}
            QPushButton:checked {{ background: #FFFFFF; color: #000000; border: 1px solid #FFFFFF; }}
            QPushButton:disabled {{ color: #555555; border: 1px solid #1A1A1A; }}
            """
        )
        return btn

    def _init_ui(self) -> None:
        # Pill background panel (always visible)
        self.pill = QWidget(self)
        self.pill.setGeometry(0, 0, PILL_W, PILL_H)
        self.pill.setAccessibleName("JO AI status bar")
        pill_layout = QHBoxLayout(self.pill)
        pill_layout.setContentsMargins(16, 10, 16, 10)
        pill_layout.setSpacing(10)

        self.icon = QLabel("JO")
        self.icon.setFixedSize(30, 30)
        self.icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.icon.setStyleSheet(
            "QLabel { background: #FFFFFF; color: #000000; border-radius: 15px; "
            "font-weight: 800; font-size: 14px; }"
        )
        pill_layout.addWidget(self.icon)

        self.status_dot = StatusDot(self.pill)
        self.status_dot.set_status("online")
        pill_layout.addWidget(self.status_dot)

        self.status_text = QLabel("Local model ready")
        self.status_text.setMaximumWidth(190)
        self.status_text.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px; font-weight: 500;")
        pill_layout.addWidget(self.status_text)
        pill_layout.addStretch()

        self.mic_btn = self._icon_btn("microphone", "Voice command (Windows Speech Recognition)", checkable=True)
        self.mic_btn.setAccessibleName("Voice command")
        self.mic_btn.setEnabled(bool(getattr(self.app_core, "enable_microphone", True)))
        self.mic_btn.toggled.connect(self._on_mic_toggled)
        pill_layout.addWidget(self.mic_btn)

        self.screen_btn = self._icon_btn("capture", "Capture active window")
        self.screen_btn.setAccessibleName("Capture active window")
        self.screen_btn.clicked.connect(self._capture_screen)
        pill_layout.addWidget(self.screen_btn)

        self.live_btn = self._icon_btn(
            "eye",
            "Live screen awareness: periodic screenshots + local VLM (not video)",
            checkable=True,
        )
        self.live_btn.setAccessibleName("Live screen sharing")
        self.live_btn.toggled.connect(self._on_live_toggled)
        pill_layout.addWidget(self.live_btn)

        self.keyboard_btn = self._icon_btn(
            "keyboard",
            "Virtual keyboard (click keys to type into the active app)",
            checkable=True,
        )
        self.keyboard_btn.setAccessibleName("Virtual keyboard")
        self.keyboard_btn.toggled.connect(self._on_keyboard_toggled)
        pill_layout.addWidget(self.keyboard_btn)

        self.collapse_button = QPushButton()
        self.collapse_button.setIcon(self._make_icon("chevron_down"))
        self.collapse_button.setIconSize(QSize(17, 17))
        self.collapse_button.setFixedSize(30, 30)
        self.collapse_button.setToolTip("Expand chat")
        self.collapse_button.setAccessibleName("Expand or collapse chat")
        self.collapse_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.collapse_button.setStyleSheet(
            "QPushButton { background: #292A2E; color: #FFFFFF; "
            "border: 1px solid #676970; border-radius: 15px; "
            "font-size: 14px; font-weight: 600; }"
            "QPushButton:hover { background: #414248; border-color: #A8A9AE; }"
            "QPushButton:pressed { background: #55565C; }"
        )
        self.collapse_button.clicked.connect(self.toggle_expand)
        pill_layout.addWidget(self.collapse_button)

        model_id = str(getattr(self.app_core, "model_id", "") or "")
        workspace = str(getattr(self.app_core, "workspace_root", "") or "")
        self.setToolTip(
            f"JO AI — {model_id}\nWorkspace: {workspace}\n"
            "Drag to move · Click to expand · Ctrl+J show/hide"
        )

        # Expanded dropdown panel (starts hidden, positioned below pill)
        self.panel = QWidget(self)
        self.panel.setGeometry(0, PILL_H, PANEL_W, self._panel_h)
        self.panel.hide()
        exp_layout = QVBoxLayout(self.panel)
        exp_layout.setContentsMargins(0, 0, 0, 0)
        exp_layout.setSpacing(0)

        # Divider
        divider = QFrame()
        divider.setFixedHeight(1)
        divider.setStyleSheet(f"background: {BORDER}; border: none;")
        exp_layout.addWidget(divider)

        # Quick action bar
        actions_bar = QWidget()
        actions_bar.setFixedHeight(44)
        actions_bar.setStyleSheet("background: transparent;")
        act_layout = QHBoxLayout(actions_bar)
        act_layout.setContentsMargins(16, 6, 16, 6)
        act_layout.setSpacing(8)

        elements_btn = QPushButton("Elements")
        elements_btn.setIcon(self._make_icon("elements"))
        elements_btn.setIconSize(QSize(14, 14))
        elements_btn.setAccessibleName("List UI elements")
        elements_btn.setToolTip("List controls in the active window")
        elements_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        elements_btn.setStyleSheet(
            "QPushButton { background: #111111; color: #BBBBBB; border: 1px solid #262626; "
            "border-radius: 12px; padding: 4px 12px; font-size: 11px; }"
            "QPushButton:hover { border: 1px solid #555555; color: #FFFFFF; }"
        )
        elements_btn.clicked.connect(self._list_elements)
        act_layout.addWidget(elements_btn)

        window_btn = QPushButton("Window")
        window_btn.setIcon(self._make_icon("window"))
        window_btn.setIconSize(QSize(14, 14))
        window_btn.setAccessibleName("Describe active window")
        window_btn.setToolTip("Describe the active window")
        window_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        window_btn.setStyleSheet(elements_btn.styleSheet())
        window_btn.clicked.connect(self._describe_window)
        act_layout.addWidget(window_btn)

        clear_btn = QPushButton("Clear")
        clear_btn.setIcon(self._make_icon("clear"))
        clear_btn.setIconSize(QSize(14, 14))
        clear_btn.setAccessibleName("Clear chat")
        clear_btn.setToolTip("Remove all messages")
        clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        clear_btn.setStyleSheet(elements_btn.styleSheet())
        clear_btn.clicked.connect(self._clear_chat)
        act_layout.addWidget(clear_btn)

        settings_btn = QPushButton("Settings")
        settings_btn.setIcon(self._make_icon("settings"))
        settings_btn.setIconSize(QSize(14, 14))
        settings_btn.setAccessibleName("Open settings")
        settings_btn.setToolTip("Workspace, model, voice settings")
        settings_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        settings_btn.setStyleSheet(elements_btn.styleSheet())
        settings_btn.clicked.connect(self._open_settings)
        act_layout.addWidget(settings_btn)

        act_layout.addStretch()

        hide_btn = QPushButton("Hide  Ctrl+J")
        hide_btn.setIcon(self._make_icon("hide"))
        hide_btn.setIconSize(QSize(14, 14))
        hide_btn.setAccessibleName("Hide notch")
        hide_btn.setToolTip("Hide JO AI (Ctrl+J)")
        hide_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        hide_btn.setStyleSheet(elements_btn.styleSheet())
        hide_btn.clicked.connect(self.hide_notch)
        act_layout.addWidget(hide_btn)

        exp_layout.addWidget(actions_bar)

        # Chat area
        self.chat_scroll = QScrollArea()
        self.chat_scroll.setWidgetResizable(True)
        self.chat_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.chat_scroll.setStyleSheet(
            "QScrollArea { background: transparent; border: none; }"
            "QScrollBar:vertical { background: #0A0A0A; width: 6px; border-radius: 3px; }"
            "QScrollBar::handle:vertical { background: #333333; border-radius: 3px; }"
            "QScrollBar::handle:vertical:hover { background: #555555; }"
        )
        self.chat_container = QWidget()
        self.chat_container.setStyleSheet("background: transparent;")
        self.chat_layout = QVBoxLayout(self.chat_container)
        self.chat_layout.setContentsMargins(16, 10, 16, 10)
        self.chat_layout.setSpacing(10)
        self.chat_layout.addStretch()
        self.chat_scroll.setWidget(self.chat_container)
        exp_layout.addWidget(self.chat_scroll, stretch=1)

        # Input bar
        self.input_bar = QWidget()
        self.input_bar.setFixedHeight(70)
        self.input_bar.setStyleSheet(
            f"QWidget {{ background: #0C0C0C; border-top: 1px solid {BORDER}; }}"
        )
        in_layout = QHBoxLayout(self.input_bar)
        in_layout.setContentsMargins(14, 12, 14, 12)
        in_layout.setSpacing(10)

        self.text_input = QLineEdit()
        self.text_input.setPlaceholderText("Ask JO AI or type /help...")
        self.text_input.setAccessibleName("Message")
        self.text_input.setClearButtonEnabled(True)
        self.text_input.setStyleSheet(
            f"""
            QLineEdit {{
                background: #000000;
                color: {TEXT_MAIN};
                border: 1px solid {BORDER};
                border-radius: 20px;
                padding: 10px 16px;
                font-size: 13px;
            }}
            QLineEdit:focus {{ border: 1px solid {BORDER_FOCUS}; }}
            QLineEdit:disabled {{ color: {ACCENT_TERTIARY}; }}
            """
        )
        self.text_input.textChanged.connect(self._on_text_changed)
        in_layout.addWidget(self.text_input, stretch=1)

        self.send_btn = QPushButton("Send")
        self.send_btn.setIcon(self._make_icon("send", "#111111"))
        self.send_btn.setIconSize(QSize(16, 16))
        self.send_btn.setAccessibleName("Send message")
        self.send_btn.setToolTip("Send message (Enter)")
        self.send_btn.setFixedSize(88, 42)
        self.send_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.send_btn.setEnabled(False)
        self.send_btn.setStyleSheet(
            f"""
            QPushButton {{
                background: {ACCENT_PRIMARY}; color: #000000; border: none;
                border-radius: 21px; font-weight: 700; font-size: 13px;
            }}
            QPushButton:hover {{ background: #CCCCCC; }}
            QPushButton:pressed {{ background: #999999; }}
            QPushButton:disabled {{ background: #222222; color: #555555; }}
            """
        )
        self.send_btn.clicked.connect(self._send_from_expanded)
        self.text_input.returnPressed.connect(self.send_btn.click)
        in_layout.addWidget(self.send_btn)

        # Stop button (Skydive-style: ends active task without closing notch)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setAccessibleName("Stop current task")
        self.stop_btn.setToolTip("Stop voice capture or the current task")
        self.stop_btn.setFixedSize(56, 42)
        self.stop_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stop_btn.hide()
        self.stop_btn.setStyleSheet(
            "QPushButton { background: #FFFFFF; color: #000000; border: none; "
            "border-radius: 21px; font-weight: 700; font-size: 12px; }"
            "QPushButton:hover { background: #CCCCCC; }"
        )
        self.stop_btn.clicked.connect(self._stop_task)
        in_layout.addWidget(self.stop_btn)
        exp_layout.addWidget(self.input_bar)

    # ---------- Expand / collapse animation ----------

    def expand(self) -> None:
        if self._expanded:
            return
        if self._peek_hidden:
            self._peek_restore()
        self._expanded = True
        self.collapse_button.setIcon(self._make_icon("chevron_up"))
        self.collapse_button.setText("Collapse")
        self.collapse_button.setFixedWidth(88)
        self.collapse_button.setToolTip("Collapse chat")
        self.collapse_button.setAccessibleName("Collapse chat")
        self.panel.show()
        self._panel_h = self._panel_height_for(self._screen_rect())
        self._arrange_children()
        self._animate_geometry(self._target_geometry(True))
        self._autohide_timer.stop()
        self._reset_auto_collapse()
        QTimer.singleShot(100, lambda: self.text_input.setFocus())

    def collapse(self) -> None:
        if not self._expanded:
            return
        self._expanded = False
        self.collapse_button.setIcon(self._make_icon("chevron_down"))
        self.collapse_button.setText("")
        self.collapse_button.setFixedWidth(30)
        self.collapse_button.setToolTip("Expand chat")
        self.collapse_button.setAccessibleName("Expand chat")
        self.text_input.clearFocus()
        self._arrange_children()
        self._animate_geometry(self._target_geometry(False))
        QTimer.singleShot(190, lambda: self.panel.hide() if not self._expanded else None)
        self._reset_auto_collapse()

    def toggle_expand(self) -> None:
        self.collapse() if self._expanded else self.expand()

    def _reset_auto_collapse(self) -> None:
        self._collapse_timer.stop()
        if self._expanded and not self._busy:
            self._collapse_timer.start()
        self._arm_autohide()

    def _on_idle_timeout(self) -> None:
        if self._expanded and not self._busy:
            self.collapse()

    # ---------- Drag & click on pill ----------

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            if self._peek_hidden:
                self._peek_restore()
                self._press_pos = event.globalPosition().toPoint()
                return
            self._press_pos = event.globalPosition().toPoint()
            if not self._expanded:
                self._drag_pos = self._press_pos
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        if self._drag_pos and event.buttons() & Qt.MouseButton.LeftButton and not self._expanded:
            delta = event.globalPosition().toPoint() - self._drag_pos
            if delta.manhattanLength() > 3:
                self.move(self.pos() + delta)
                self._drag_pos = event.globalPosition().toPoint()
                self._autohide_timer.stop()
                event.accept()
                return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        dragged = False
        if event.button() == Qt.MouseButton.LeftButton and self._press_pos and not self._expanded:
            moved = (event.globalPosition().toPoint() - self._press_pos).manhattanLength()
            if moved >= 5 and self._drag_pos is not None:
                dragged = True
            elif moved < 5:
                self.toggle_expand()
        if dragged:
            self._save_custom_position()
            self._apply_saved_geometry(animate=False)
        self._drag_pos = None
        self._press_pos = None
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:  # type: ignore[override]
        # Skydive-style: Esc twice within 1 second stops the active task
        if event.key() == Qt.Key.Key_Escape:
            import time
            now = time.time()
            if getattr(self, "_last_esc", 0) and now - self._last_esc < 1.0:
                if self._busy:
                    self._stop_task()
            self._last_esc = now
            if self.guide.isVisible():
                self.guide.clear()
            return
        super().keyPressEvent(event)

    def _set_status(self, text: str) -> None:
        """Set status text, eliding long step names to the pill width."""
        fm = self.status_text.fontMetrics()
        self.status_text.setText(
            fm.elidedText(str(text), Qt.TextElideMode.ElideRight, 190)
        )

    def _trim_chat(self) -> None:
        """Drop oldest bubbles so long sessions don't slow the UI down."""
        while self.chat_layout.count() > MAX_CHAT_ROWS + 1:
            item = self.chat_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    # ---------- Chat ----------

    def add_user_message(self, text: str) -> None:
        bubble = ChatBubble(text, is_user=True)
        bubble.setMaximumWidth(PANEL_W - 64)
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addStretch()
        row_layout.addWidget(bubble)
        self.chat_layout.insertWidget(self.chat_layout.count() - 1, row)
        self._scroll_to_bottom()
        self._reset_auto_collapse()

    def add_assistant_message(self, text: str) -> None:
        bubble = ChatBubble(text, is_user=False)
        bubble.setMaximumWidth(PANEL_W - 64)
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addWidget(bubble)
        row_layout.addStretch()
        self.chat_layout.insertWidget(self.chat_layout.count() - 1, row)
        self._trim_chat()
        self._scroll_to_bottom()
        self._reset_auto_collapse()

    def _scroll_to_bottom(self) -> None:
        QTimer.singleShot(60, lambda: self.chat_scroll.verticalScrollBar().setValue(
            self.chat_scroll.verticalScrollBar().maximum()
        ))

    def _clear_chat(self) -> None:
        while self.chat_layout.count() > 1:
            item = self.chat_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()

    def _on_text_changed(self, text: str) -> None:
        self.send_btn.setEnabled(bool(text.strip()))
        self._reset_auto_collapse()

    def _sync_busy(self) -> None:
        """_busy mirrors 'a request or a voice capture is in flight'."""
        self._busy = bool(self._request_active or self._voice_active)

    def _send_from_expanded(self) -> None:
        text = self.text_input.text().strip()
        if not text:
            return
        self.text_input.clear()
        self._enqueue_text(text)

    def _enqueue_text(self, text: str) -> None:
        """Queue a user request; dispatch immediately when the worker is free."""
        if self._request_active or self._voice_active:
            self._pending_texts.append(text)
            self.add_user_message(text)
            self.add_assistant_message(
                f"⏳ Queued ({len(self._pending_texts)} waiting) — runs after the current task."
            )
            self._set_status(f"Queued — {len(self._pending_texts)} waiting")
            return
        self.add_user_message(text)
        self._dispatch_request(text)

    def _dispatch_next(self) -> None:
        """Start the next queued request, if any."""
        if self._pending_texts and not self._request_active and not self._voice_active:
            self._dispatch_request(self._pending_texts.pop(0))

    def _dispatch_request(self, text: str) -> None:
        """Send a request to the worker thread and flip the UI to busy."""
        self._request_active = True
        self._sync_busy()
        self._collapse_timer.stop()
        self._autohide_timer.stop()
        self._worker.cancel_event.clear()
        self._stream_text = ""
        self._stream_bubble = None
        self._stream_row = None
        self._busy_since = time.monotonic()
        self._elapsed_timer.start()
        self._step_status = False
        if hasattr(self.app_core, "task_controller"):
            self.app_core.task_controller.clear_cancel()
            self.app_core.task_controller.set_task_active(True)
            self.app_core.step_callback = self._on_step
        if hasattr(self.app_core, "action_executor"):
            self.app_core.action_executor.step_callback = self._on_step
            self.app_core.action_executor.cursor_callback = self._animate_cursor_for_action
            self.app_core.action_executor.input_event_callback = self._emit_input_event
        # Input stays enabled so the user can keep typing; send queues instead.
        self.send_btn.setEnabled(bool(self.text_input.text().strip()))
        self.mic_btn.setEnabled(False)
        self.stop_btn.show()
        self.stop_btn.setEnabled(True)
        self._set_status("JO is working")
        self.status_dot.set_status("thinking")

        self._request_counter += 1
        req_id = f"req-{self._request_counter}"
        self._worker.request.emit(req_id, text)  # queued to worker thread

    def _on_elapsed_tick(self) -> None:
        if not self._request_active or getattr(self, "_step_status", False):
            return
        elapsed = int(time.monotonic() - (self._busy_since or 0))
        self._set_status(f"JO is working · {elapsed}s")

    # ---------- Streaming reply ----------

    _PROTOCOL_PREFIXES = ("__ANNOTATIONS__:", "__GUIDES__:", "__GUIDE__:")

    def _ensure_stream_bubble(self) -> ChatBubble:
        """Create (once) the live assistant bubble that deltas update."""
        if self._stream_bubble is not None:
            return self._stream_bubble
        bubble = ChatBubble("…", is_user=False)
        bubble.setMaximumWidth(PANEL_W - 64)
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addWidget(bubble)
        row_layout.addStretch()
        self.chat_layout.insertWidget(self.chat_layout.count() - 1, row)
        self._trim_chat()
        self._stream_bubble = bubble
        self._stream_row = row
        return bubble

    @Slot(str, str)
    def _on_stream_delta(self, request_id: str, piece: str) -> None:
        """Append a streamed piece to the live bubble (GUI thread)."""
        if not self._request_active or not piece:
            return
        self._stream_text += piece
        # Internal protocol payloads are never shown raw.
        if self._stream_text.lstrip().startswith("__"):
            return
        try:
            bubble = self._ensure_stream_bubble()
            bubble.label.setText(self._stream_text)
        except RuntimeError:
            self._stream_bubble = None
            self._stream_row = None
            return
        self._scroll_to_bottom()

    def _discard_stream_bubble(self) -> None:
        row = self._stream_row
        self._stream_bubble = None
        self._stream_row = None
        self._stream_text = ""
        if row is not None:
            try:
                self.chat_layout.removeWidget(row)
                row.deleteLater()
            except RuntimeError:
                pass

    def _finalize_stream_reply(self, reply: str) -> bool:
        """Reuse the live bubble for the final text. Returns True if handled."""
        bubble = self._stream_bubble
        row = self._stream_row
        self._stream_bubble = None
        self._stream_row = None
        self._stream_text = ""
        if bubble is None:
            return False
        if reply.startswith(self._PROTOCOL_PREFIXES) or not reply.strip():
            try:
                self.chat_layout.removeWidget(row)
                row.deleteLater()
            except RuntimeError:
                pass
            return True
        try:
            bubble.label.setText(reply)
        except RuntimeError:
            return False
        self._scroll_to_bottom()
        return True

    def _on_step(self, step: str) -> None:
        """Live task timeline update from the worker thread."""
        self._cursor_bridge.step_requested.emit(step[:34])

    @Slot(str)
    def _update_step(self, step: str) -> None:
        self._step_status = True
        self._set_status(step)

    def _emit_input_event(self, event: dict) -> None:
        """Thread-safe bridge: flash keys on the virtual keyboard HUD."""
        self._cursor_bridge.input_event.emit(event)

    @Slot(object)
    def _on_input_event(self, event: object) -> None:
        if isinstance(event, dict):
            self.keyboard_overlay.flash_typing(event)

    def _animate_cursor_for_action(self, bounds: dict[str, int]) -> None:
        left, top = bounds["left"], bounds["top"]
        right, bottom = bounds["right"], bounds["bottom"]
        if right <= left or bottom <= top:
            raise ValueError("Target has no visible screen bounds.")

        config = getattr(self.app_core, "config", None)
        duration_ms = int(config.cursor_duration_ms) if config else 320
        task = getattr(self.app_core, "task_controller", None)
        generation = task.activity_generation if task else None
        move_state = CursorMoveState(
            should_abort=lambda: bool(
                task and (task.cancelled or task.activity_generation != generation)
            )
        )
        completed = threading.Event()
        target = QPoint((left + right) // 2, (top + bottom) // 2)
        self._cursor_bridge.requested.emit(target, duration_ms, completed, move_state)
        if not completed.wait(timeout=2):
            raise TimeoutError("Animated cursor did not reach the target.")
        if move_state.interrupted:
            if task and task.cancelled:
                raise InterruptedError("Task stopped by user")
            raise InterruptedError("User input interrupted the desktop action")
        if task and task.activity_generation != generation:
            raise InterruptedError("User input interrupted the desktop action")

    @Slot(QPoint, int, object, object)
    def _start_cursor_animation(
        self,
        target: QPoint,
        duration_ms: int,
        completed: threading.Event,
        move_state: CursorMoveState,
    ) -> None:
        self.cursor_overlay.move_to(target, duration_ms, completed, move_state)

    def _stop_task(self) -> None:
        """Skydive-style Stop: cancel active task without closing notch."""
        self._pending_texts.clear()
        self._worker.cancel_event.set()
        if self._voice_listening:
            self._voice_cancel_event.set()
            self.stop_btn.setEnabled(False)
            self._set_status("Stopping voice input")
            return
        if hasattr(self.app_core, "task_controller"):
            self.app_core.task_controller.cancel()
            self.app_core.task_controller.set_task_active(False)
        self.guide.clear()
        self._set_status("Stopped")
        self.stop_btn.hide()

    def _finish_activity_ui(self) -> None:
        """Common UI restore after a request or voice capture ends."""
        self._elapsed_timer.stop()
        self.stop_btn.hide()
        self.stop_btn.setEnabled(True)
        self.send_btn.setEnabled(bool(self.text_input.text().strip()))
        self.mic_btn.setEnabled(bool(getattr(self.app_core, "enable_microphone", True)))
        self._refresh_live_indicator()
        self._reset_auto_collapse()

    def _on_request_finished(self, request_id: str, reply: str) -> None:
        self._request_active = False
        self._sync_busy()
        self._step_status = False
        if hasattr(self.app_core, "task_controller"):
            self.app_core.task_controller.set_task_active(False)
        self.guide.clear()
        if reply.startswith(self._PROTOCOL_PREFIXES):
            self._discard_stream_bubble()

        if reply.startswith("__ANNOTATIONS__:"):
            try:
                items = json.loads(reply[len("__ANNOTATIONS__:"):])
                if not isinstance(items, list):
                    raise ValueError("Expected a list of annotations.")
                if items:
                    self.guide.show_annotations(items)
                    self.add_assistant_message(
                        f"✏️ Drawing {len(items)} annotation(s) over your screen — "
                        "click-through only; nothing in your apps was modified."
                    )
                    self._set_status("Annotations active — Esc or tray to clear")
                else:
                    self.guide.clear()
                    self.add_assistant_message("Cleared on-screen annotations.")
            except (TypeError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
                self.add_assistant_message(f"Could not draw annotations: {exc}")
        elif reply.startswith("__GUIDES__:"):
            try:
                annotations = json.loads(reply[len("__GUIDES__:"):])
                if not isinstance(annotations, list) or not 1 <= len(annotations) <= 8:
                    raise ValueError("Expected 1 to 8 screen annotations.")
                targets = []
                labels = []
                for annotation in annotations:
                    if not isinstance(annotation, dict):
                        raise ValueError("Each annotation must be an object.")
                    left = int(annotation["left"])
                    top = int(annotation["top"])
                    right = int(annotation["right"])
                    bottom = int(annotation["bottom"])
                    if right <= left or bottom <= top:
                        raise ValueError("Annotation bounds are invalid.")
                    label = str(annotation.get("label", "Target"))[:80]
                    targets.append((QRect(left, top, right - left, bottom - top), label))
                    labels.append(label)
                self.guide.show_targets(targets)
                self.add_assistant_message(
                    "👆 Highlighting: " + ", ".join(labels)
                )
                self._set_status("Guide active — clear from tray menu")
                self.status_dot.set_status("online")
            except (KeyError, TypeError, ValueError, json.JSONDecodeError, RuntimeError) as exc:
                self.add_assistant_message(f"Could not render screen annotations: {exc}")
        elif reply.startswith("__GUIDE__:"):
            try:
                parts = reply.split(":", 2)
                coords = [int(x) for x in parts[1].split(",")]
                if len(coords) != 4:
                    raise ValueError("Expected four screen coordinates.")
                left, top, right, bottom = coords
                if right <= left or bottom <= top:
                    raise ValueError("Guide bounds are invalid.")
                label = parts[2] if len(parts) > 2 else ""
                self.guide.show_target(
                    QRect(left, top, right - left, bottom - top), label
                )
                self.add_assistant_message(f"👆 Highlighting: {label or 'target on screen'}")
                self._set_status("Guide active — clear from tray menu")
                self.status_dot.set_status("online")
            except (IndexError, ValueError, RuntimeError) as exc:
                self.add_assistant_message(f"Could not render screen guide: {exc}")
        else:
            if not self._finalize_stream_reply(reply):
                self.add_assistant_message(reply)

        self._finish_activity_ui()
        self._dispatch_next()
        if not self.guide.isVisible() and not self._busy:
            self._set_status("Local model ready")
        self.status_dot.set_status("thinking" if self._busy else "online")

    # ---------- Voice ----------

    def _on_mic_toggled(self, active: bool) -> None:
        self.mic_btn.setIcon(self._make_icon("microphone", "#111111" if active else "#E6E7EB"))
        if active:
            if self._request_active:
                self.mic_btn.setChecked(False)
                self._set_status("Wait for the current task to finish")
                return
            self._set_status("Listening…")
            self.status_dot.set_status("listening")
            self.expand()
            QTimer.singleShot(100, self._process_voice)
        else:
            if self._voice_listening:
                self._voice_cancel_event.set()
            if not self._busy:
                self._set_status("Local model ready")
                self.status_dot.set_status("online")

    def _process_voice(self) -> None:
        if not self.mic_btn.isChecked():
            return
        if not getattr(self.app_core, "enable_microphone", True):
            self.mic_btn.setChecked(False)
            self._set_status("Microphone disabled in Settings")
            return
        if self._voice_active or self._request_active:
            self.mic_btn.setChecked(False)
            self._set_status("Wait for the current task to finish")
            return
        self._voice_active = True
        self._sync_busy()
        self._voice_listening = True
        self._voice_cancel_event.clear()
        if hasattr(self.app_core, "task_controller"):
            self.app_core.task_controller.clear_cancel()
            self.app_core.task_controller.set_task_active(True)
        self._collapse_timer.stop()
        self._autohide_timer.stop()
        self.stop_btn.show()
        self.stop_btn.setEnabled(True)
        self.mic_btn.setEnabled(False)
        self._worker.voice_requested.emit(self._voice_cancel_event)

    @Slot(object)
    def _on_voice_finished(self, result: tuple[str | None, str | None]) -> None:
        transcript, error = result
        self._voice_active = False
        self._sync_busy()
        if hasattr(self.app_core, "task_controller"):
            self.app_core.task_controller.set_task_active(False)
        self._voice_listening = False
        self.send_btn.setEnabled(bool(self.text_input.text().strip()))
        self.stop_btn.hide()
        self.stop_btn.setEnabled(True)
        self.mic_btn.setEnabled(bool(getattr(self.app_core, "enable_microphone", True)))
        self.mic_btn.setChecked(False)
        if self._voice_cancel_event.is_set():
            self._set_status("Voice input cancelled")
            self._reset_auto_collapse()
            return
        if error:
            self.add_assistant_message(f"Voice recognition failed: {error}")
            self._set_status("Voice recognition failed")
            self._reset_auto_collapse()
            return
        if transcript:
            self._enqueue_text(transcript)
        else:
            self._set_status("No speech detected")
            self.status_dot.set_status("online")
            self._reset_auto_collapse()
            QTimer.singleShot(2000, lambda: self._set_status("Local model ready"))

    # ---------- Live screen awareness (eye button + sharing indicator) ----------

    def _screen_monitor_status(self) -> dict:
        try:
            status = self.app_core.screen_monitor_status()
            return dict(status) if isinstance(status, dict) else {"running": False}
        except Exception:  # noqa: BLE001
            return {"running": False}

    def _refresh_live_indicator(self) -> None:
        status = self._screen_monitor_status()
        running = bool(status.get("running") or status.get("sharing"))
        was_running = getattr(self, "_live_was_running", False)
        self._live_was_running = running
        if self.live_btn.isChecked() != running:
            self.live_btn.blockSignals(True)
            self.live_btn.setChecked(running)
            self.live_btn.blockSignals(False)
        if running:
            interval = status.get("interval", "?")
            captures = status.get("captures", 0)
            self.live_btn.setToolTip(
                f"Sharing screen: sampled every {interval}s ({captures} capture(s); "
                "periodic screenshots, not continuous video). Click to stop."
            )
            if not self._busy and not self.guide.isVisible():
                self._set_status(f"Sharing screen · {interval}s sampled")
                self.status_dot.set_status("listening")
            if not self._live_timer.isActive():
                self._live_timer.start()
        else:
            self.live_btn.setToolTip(
                "Live screen awareness: periodic screenshots + local VLM (not video)"
            )
            if self._live_timer.isActive():
                self._live_timer.stop()
            if was_running and not self._busy and not self.guide.isVisible():
                self._set_status("Local model ready")
                self.status_dot.set_status("online")

    def _poll_screen_monitor(self) -> None:
        self._refresh_live_indicator()

    def _on_live_toggled(self, active: bool) -> None:
        if active:
            try:
                status = self.app_core.start_screen_monitor()
            except Exception as exc:  # noqa: BLE001
                self.live_btn.blockSignals(True)
                self.live_btn.setChecked(False)
                self.live_btn.blockSignals(False)
                self.expand()
                self.add_assistant_message(f"Live screen could not start: {exc}")
                self._refresh_live_indicator()
                return
            self.expand()
            interval = status.get("interval", "?") if isinstance(status, dict) else "?"
            self.add_assistant_message(
                f"👁 Live screen awareness is ON — a screenshot every {interval}s is analyzed by the "
                "local GenieX VLM. This is periodic sampling, not continuous video. The eye button "
                "stays white and the status bar shows 'Sharing screen' while active. Click the eye "
                "again, say 'stop screen sharing', or press the emergency STOP hotkey to stop."
            )
        else:
            try:
                self.app_core.stop_screen_monitor()
            except Exception as exc:  # noqa: BLE001
                self.add_assistant_message(f"Could not stop live screen: {exc}")
            self.add_assistant_message("Live screen awareness is OFF.")
        self._refresh_live_indicator()

    # ---------- Virtual keyboard (click-to-type overlay + typing HUD) ----------

    def _on_keyboard_toggled(self, active: bool) -> None:
        self.keyboard_overlay.set_pinned(bool(active))
        self.keyboard_btn.setToolTip(
            "Virtual keyboard is ON — click keys to type into the active app"
            if active
            else "Virtual keyboard (click keys to type into the active app)"
        )
        if not self._busy and not self.guide.isVisible() and not self._live_was_running:
            self._set_status(
                "Virtual keyboard — click keys to type" if active else "Local model ready"
            )
            self.status_dot.set_status("online")

    def _desktop_input_for_vk(self):
        executor = getattr(self.app_core, "action_executor", None)
        return getattr(executor, "desktop_input", None) if executor is not None else None

    def _input_failure(self, exc: Exception) -> None:
        self.expand()
        self.add_assistant_message(f"Virtual keyboard could not send input: {exc}")

    def _on_virtual_key_text(self, char: str) -> None:
        try:
            desktop_input = self._desktop_input_for_vk()
            if desktop_input is None:
                raise RuntimeError("Desktop input is unavailable in this mode.")
            desktop_input.type_text(str(char), interval=0.0)
        except Exception as exc:  # noqa: BLE001
            self._input_failure(exc)

    def _on_virtual_key_special(self, token: str) -> None:
        key = {
            "space": "space", "spacebar": "space",
            "backspace": "backspace",
            "enter": "enter", "return": "enter",
            "tab": "tab", "esc": "esc", "escape": "esc",
        }.get(str(token).lower())
        if key is None:
            return
        try:
            desktop_input = self._desktop_input_for_vk()
            if desktop_input is None:
                raise RuntimeError("Desktop input is unavailable in this mode.")
            desktop_input.press_key(key)
        except Exception as exc:  # noqa: BLE001
            self._input_failure(exc)

    # ---------- Quick actions ----------

    def _capture_screen(self) -> None:
        self.expand()
        try:
            path = self.app_core.capture_active_window()
        except Exception:  # noqa: BLE001
            path = None
        if path:
            self.add_assistant_message(f"📸 Screenshot saved: {path}")
            info = self.app_core.get_active_window()
            if info:
                self.add_assistant_message(
                    f"🪟 Active window: {info.get('name', 'Unknown')}\n"
                    f"Class: {info.get('class_name', 'Unknown')}"
                )
        else:
            self.add_assistant_message("❌ Could not capture screen (Pillow required).")

    def _list_elements(self) -> None:
        self.expand()
        self._enqueue_text("/elements")

    def _describe_window(self) -> None:
        self.expand()
        self._enqueue_text("/window")

    def _open_settings(self) -> None:
        """Open a compact monochrome settings dialog for workspace/model/voice."""
        from PySide6.QtWidgets import QCheckBox, QDialog, QFileDialog, QFormLayout, QLineEdit, QPushButton

        dialog = QDialog(self)
        dialog.setWindowTitle("JO AI — Settings")
        dialog.setFixedWidth(440)
        dialog.setStyleSheet(
            "QDialog { background: #0A0A0A; color: #FFFFFF; }"
            "QLabel { color: #BBBBBB; font-size: 12px; }"
            "QLineEdit { background: #000000; color: #FFFFFF; border: 1px solid #262626; "
            "border-radius: 8px; padding: 8px; font-size: 12px; }"
            "QPushButton { background: #1A1A1A; color: #FFFFFF; border: 1px solid #333333; "
            "border-radius: 8px; padding: 7px 14px; font-size: 12px; }"
            "QPushButton:hover { border: 1px solid #666666; }"
            "QCheckBox { color: #FFFFFF; font-size: 12px; }"
        )

        form = QFormLayout(dialog)
        form.setContentsMargins(20, 20, 20, 20)
        form.setSpacing(12)

        workspace_edit = QLineEdit(str(self.app_core.workspace_root))
        ws_browse = QPushButton("Browse")
        ws_row = QWidget()
        ws_h = QHBoxLayout(ws_row)
        ws_h.setContentsMargins(0, 0, 0, 0)
        ws_h.addWidget(workspace_edit, stretch=1)
        ws_h.addWidget(ws_browse)
        ws_browse.clicked.connect(
            lambda: workspace_edit.setText(
                QFileDialog.getExistingDirectory(dialog, "Select workspace", workspace_edit.text())
                or workspace_edit.text()
            )
        )
        form.addRow("Workspace:", ws_row)

        model_edit = QLineEdit(str(self.app_core.model_id))
        form.addRow("Model ID:", model_edit)

        from PySide6.QtWidgets import QComboBox, QPlainTextEdit
        cfg = getattr(self.app_core, "config", None)

        speed_combo = QComboBox()
        speed_combo.addItems(["Deliberate", "Balanced", "Fast"])
        speed_combo.setCurrentText(str(cfg.get("action_speed", "balanced")).capitalize() if cfg else "Balanced")
        form.addRow("Action speed:", speed_combo)

        cursor_speed_combo = QComboBox()
        cursor_speed_combo.addItems(["Slow", "Balanced", "Fast"])
        cursor_speed_combo.setCurrentText(
            str(cfg.get("cursor_speed", "balanced")).capitalize() if cfg else "Balanced"
        )
        form.addRow("Cursor speed:", cursor_speed_combo)

        custom_edit = QPlainTextEdit()
        custom_edit.setFixedHeight(64)
        custom_edit.setPlaceholderText("e.g. Always use Python; prefer concise answers...")
        custom_edit.setPlainText(str(cfg.get("custom_instructions", "")) if cfg else "")
        custom_edit.setStyleSheet(
            "QPlainTextEdit { background: #000000; color: #FFFFFF; border: 1px solid #262626; "
            "border-radius: 8px; padding: 6px; font-size: 12px; }"
        )
        form.addRow("Custom instructions:", custom_edit)

        voice_check = QCheckBox("Speak responses aloud (TTS)")
        voice_check.setChecked(bool(self.app_core.enable_voice))
        form.addRow("", voice_check)

        microphone_check = QCheckBox("Allow microphone input")
        microphone_check.setChecked(bool(getattr(self.app_core, "enable_microphone", True)))
        form.addRow("", microphone_check)

        pause_check = QCheckBox("Pause when I move mouse or type")
        pause_check.setChecked(bool(cfg.get("pause_on_user_input", True)) if cfg else True)
        form.addRow("", pause_check)

        grounding_check = QCheckBox("Visual grounding (find controls UIA can't see)")
        grounding_check.setChecked(bool(cfg.get("visual_grounding", True)) if cfg else True)
        form.addRow("", grounding_check)

        pos_labels = {
            "top-center": "Top center", "top-left": "Top left", "top-right": "Top right",
            "bottom-center": "Bottom center", "bottom-left": "Bottom left",
            "bottom-right": "Bottom right", "custom": "Custom (dragged)",
        }
        pos_combo = QComboBox()
        pos_combo.addItems(list(pos_labels.values()))
        current_pos = "custom" if self._current_preset() == "custom" else self._current_preset()
        pos_combo.setCurrentText(pos_labels.get(current_pos, "Top center"))
        form.addRow("Notch position:", pos_combo)

        from PySide6.QtWidgets import QSpinBox
        autohide_spin = QSpinBox()
        autohide_spin.setRange(0, 86400)
        autohide_spin.setSuffix(" s")
        autohide_spin.setSpecialValueText("Off")
        autohide_spin.setValue(int(cfg.notch_autohide_seconds) if cfg else 0)
        form.addRow("Auto-hide after idle:", autohide_spin)

        buttons = QHBoxLayout()
        buttons.addStretch()
        save_btn = QPushButton("Save")
        cancel_btn = QPushButton("Cancel")
        buttons.addWidget(cancel_btn)
        buttons.addWidget(save_btn)
        form.addRow("", buttons)

        cancel_btn.clicked.connect(dialog.reject)

        def _save() -> None:
            apply_core_settings(
                self.app_core,
                cfg,
                workspace=workspace_edit.text().strip(),
                model=model_edit.text().strip(),
                voice_tts=voice_check.isChecked(),
                microphone=microphone_check.isChecked(),
                action_speed=speed_combo.currentText().lower(),
                cursor_speed=cursor_speed_combo.currentText().lower(),
                custom_instructions=custom_edit.toPlainText(),
                pause_on_user_input=pause_check.isChecked(),
            )
            label_to_pos = {v: k for k, v in pos_labels.items()}
            self.set_notch_position(label_to_pos.get(pos_combo.currentText(), "top-center"))
            if cfg is not None:
                try:
                    cfg.set("notch_autohide_seconds", int(autohide_spin.value()))
                    cfg.set("visual_grounding", grounding_check.isChecked())
                except Exception:  # noqa: BLE001
                    pass
            self._arm_autohide()
            if self._tray_autohide_action is not None:
                self._tray_autohide_action.setChecked(autohide_spin.value() > 0)
            self.mic_btn.setEnabled(self.app_core.enable_microphone)
            self.add_assistant_message("⚙️ Settings applied.")
            dialog.accept()

        save_btn.clicked.connect(_save)
        dialog.exec()

    # ---------- Paint ----------

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        draw_glass_panel(painter, QRectF(self.rect()), RADIUS_XL)
        super().paintEvent(event)

    def shutdown(self) -> None:
        if self._thread.isRunning():
            if self._voice_listening:
                self._voice_cancel_event.set()
            task_controller = getattr(self.app_core, "task_controller", None)
            if task_controller is not None:
                task_controller.cancel()
            self._collapse_timer.stop()
            self._autohide_timer.stop()
            self._elapsed_timer.stop()
            self.guide.clear()
            self.cursor_overlay.close()
            if hasattr(self, "_live_timer"):
                self._live_timer.stop()
            self.keyboard_overlay.close()
            try:
                self.app_core.stop_screen_monitor()
            except Exception:  # noqa: BLE001
                pass
            self._thread.quit()
            self._thread.wait()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self.shutdown()
        super().closeEvent(event)
