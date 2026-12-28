"""Launch JO AI floating notch capsule (Skydive-style features).

Features:
  • Float at top center (notch style), always on top, liquid glass
  • Ctrl+J global hotkey to show/hide (configurable in Settings)
  • Text chat, voice commands (STT/TTS), multi-turn memory, workspace context
  • Voice-driven UI Automation with an animated cursor and on-screen guides
  • Bounded multi-step action plans, one approval preview, and Stop/cancel
  • Stop / cancel task, pause on user activity, action speed, custom instructions
  • System tray icon, approval dialogs, non-blocking worker thread

Requires GenieX server running in another terminal:

    geniex serve

Then run:

    python scripts/run_capsule.py
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from PySide6.QtCore import QObject, Qt, Signal, Slot
from PySide6.QtWidgets import QApplication, QMessageBox

from jo_ai import __version__ as JO_AI_VERSION
from jo_ai.agent.config import Config
from jo_ai.agent.input_monitor import UserActivityMonitor
from jo_ai.agent.task_control import TaskController
from jo_ai.app import JOApp
from jo_ai.ui.floating_bar import FloatingBar
from jo_ai.hotkey import HotkeyListener


class _ApprovalBridge(QObject):
    requested = Signal(str, object, object)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.requested.connect(self._show_dialog)

    @Slot(str, object, object)
    def _show_dialog(self, preview: str, result: dict, done: threading.Event) -> None:
        # Built manually so it can be forced above the always-on-top notch.
        box = QMessageBox()
        box.setWindowTitle("JO AI — Approve Action Plan")
        box.setIcon(QMessageBox.Icon.Question)
        box.setText("Review the complete plan before it runs:")
        box.setInformativeText(preview + "\n\nAllow these steps?")
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        box.setDefaultButton(QMessageBox.StandardButton.No)
        box.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        box.setWindowModality(Qt.WindowModality.ApplicationModal)
        box.raise_()
        box.activateWindow()
        reply = box.exec()
        result["ok"] = reply == QMessageBox.StandardButton.Yes
        done.set()


def make_approval_callback(app: QApplication):
    """Return a thread-safe approval callback that shows a dialog on the main thread."""
    bridge = _ApprovalBridge(app)

    def approve(preview: str) -> bool:
        result = {"ok": False}
        done = threading.Event()
        bridge.requested.emit(preview, result, done)
        if not done.wait(timeout=60):
            return False
        return result["ok"]

    return approve


def main() -> None:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("JO AI")

    config = Config()
    task = TaskController(pause_on_user_input=bool(config.get("pause_on_user_input", True)))

    core = JOApp(
        workspace_root=config.get("workspace") or str(Path.cwd()),
        model_id=config.get("model_id", "ai-hub-models/Qwen3-0.6B"),
        enable_voice=bool(config.get("voice_tts", False)),
        enable_microphone=bool(config.get("microphone_permission", True)),
        enable_desktop=True,
        approval_callback=make_approval_callback(app),
        config=config,
        task_controller=task,
    )

    capsule = FloatingBar(core)
    capsule.show_notch()

    hotkey = HotkeyListener(
        hotkey_combo=config.get("hotkey", "<ctrl>+j"),
        callback=capsule.toggle_notch,
    )
    activity_monitor = UserActivityMonitor(task)
    try:
        hotkey.start()
        activity_monitor.start()
        emergency = core.start_emergency_stop_listener()

        print(f"JO AI {JO_AI_VERSION} notch is running.")
        print("Press Ctrl+J to show/hide the notch.")
        if emergency.get("running"):
            print(f"Emergency STOP hotkey: {emergency.get('combo')} (cancels the active task instantly).")
        else:
            print("Emergency STOP hotkey could not be registered:", emergency.get("last_error"))
        print("Close this terminal to exit JO AI.")

        sys.exit(app.exec())
    finally:
        hotkey.stop()
        activity_monitor.stop()
        core.stop_emergency_stop_listener()
        capsule.shutdown()


if __name__ == "__main__":
    main()
