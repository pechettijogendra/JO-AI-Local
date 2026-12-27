from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QRect, Qt
from PySide6.QtWidgets import QApplication

from jo_ai.agent.config import Config
from jo_ai.agent.input_monitor import UserActivityMonitor
from jo_ai.agent.task_control import TaskController
from jo_ai.ui.cursor_overlay import CursorMoveState, CursorOverlay
from jo_ai.ui.guide_overlay import GuideOverlay


class DesktopTakeoverTests(unittest.TestCase):
    def test_system_monitor_tracks_only_physical_input_during_active_tasks(self) -> None:
        task = TaskController(pause_seconds=0.01)
        monitor = UserActivityMonitor(task)

        monitor._on_key_press("a", injected=False)
        self.assertEqual(task.activity_generation, 0)

        task.set_task_active(True)
        monitor._on_key_press("a", injected=True)
        monitor._on_mouse_move(10, 20, injected=True)
        monitor._on_mouse_click(10, 20, object(), True, injected=True)
        monitor._on_mouse_scroll(10, 20, 0, 1, injected=True)
        self.assertEqual(task.activity_generation, 0)

        monitor._on_key_press("a", injected=False)
        monitor._on_mouse_move(10, 20, injected=False)
        monitor._on_mouse_click(10, 20, object(), True, injected=False)
        monitor._on_mouse_scroll(10, 20, 0, 1, injected=False)
        self.assertEqual(task.activity_generation, 4)
        task.wait_if_paused()

        task.set_task_active(False)
        monitor._on_mouse_move(11, 21, injected=False)
        self.assertEqual(task.activity_generation, 4)

    def test_stop_interrupts_a_task_while_paused(self) -> None:
        task = TaskController()
        task.set_task_active(True)
        task.user_activity()
        task.cancel()

        with self.assertRaisesRegex(InterruptedError, "Task stopped"):
            task.wait_if_paused()

    def test_cursor_speed_has_independent_travel_durations(self) -> None:
        config = Config(path="unused-config-do-not-save.json")
        config.data["cursor_speed"] = "slow"
        self.assertEqual(config.cursor_duration_ms, 650)
        config.data["cursor_speed"] = "fast"
        self.assertEqual(config.cursor_duration_ms, 140)

    def test_cursor_overlay_warps_real_pointer_during_animation(self) -> None:
        from unittest.mock import patch

        app = QApplication.instance() or QApplication([])
        self.assertIsInstance(app, QApplication)
        overlay = CursorOverlay()
        overlay._move_state = CursorMoveState(should_abort=lambda: False)

        with patch("jo_ai.ui.cursor_overlay.QCursor.setPos") as set_pos:
            overlay._sync_os_cursor()

        set_pos.assert_called_once()
        overlay.close()

    def test_guide_overlay_renders_multiple_click_through_targets(self) -> None:
        app = QApplication.instance() or QApplication([])
        screen = app.primaryScreen()
        self.assertIsNotNone(screen)
        origin = screen.virtualGeometry().topLeft()
        overlay = GuideOverlay()
        targets = [
            (QRect(origin.x() + 40, origin.y() + 40, 60, 30), "Search"),
            (QRect(origin.x() + 140, origin.y() + 80, 60, 30), "Save"),
        ]

        overlay.show_targets(targets)

        self.assertTrue(overlay.isVisible())
        self.assertEqual(len(overlay._targets), 2)
        self.assertTrue(
            overlay.testAttribute(
                Qt.WidgetAttribute.WA_TransparentForMouseEvents
            )
        )
        overlay.clear()
        self.assertFalse(overlay.isVisible())
        overlay.close()


if __name__ == "__main__":
    unittest.main()
