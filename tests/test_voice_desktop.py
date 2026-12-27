from __future__ import annotations

import json
import unittest
from threading import Event
from unittest.mock import patch

from jo_ai.actions import ActionExecutor
from jo_ai.agent.task_control import TaskController
from jo_ai.app import JOApp
from jo_ai.voice.stt import listen_once


class FakeDesktop:
    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.controls = [
            {"name": "Save", "runtime_id": [1], "is_enabled": True, "is_offscreen": False, "bounding_rect": {"left": 0, "top": 0, "right": 20, "bottom": 20}},
            {"name": "Search box", "runtime_id": [2], "is_enabled": True, "is_offscreen": False, "bounding_rect": {"left": 20, "top": 0, "right": 40, "bottom": 20}},
            {"name": "Save as", "runtime_id": [3], "is_enabled": True, "is_offscreen": False, "bounding_rect": {"left": 40, "top": 0, "right": 60, "bottom": 20}},
            {"name": "Hidden save", "runtime_id": [4], "is_enabled": True, "is_offscreen": True, "bounding_rect": {"left": 60, "top": 0, "right": 80, "bottom": 20}},
            {"name": "Disabled save", "runtime_id": [5], "is_enabled": False, "is_offscreen": False, "bounding_rect": {"left": 80, "top": 0, "right": 100, "bottom": 20}},
        ]

    def get_active_window(self) -> dict[str, str]:
        return {"name": "Test window"}

    def list_ui_elements(self, max_depth: int) -> list[dict]:
        return self.controls

    def get_element_bounds(self, runtime_id: list[int]) -> dict[str, int]:
        return {"left": 0, "top": 0, "right": 20, "bottom": 20}

    def click_element(self, runtime_id: list[int]) -> bool:
        self.calls.append(("click", runtime_id))
        return True

    def type_text(self, runtime_id: list[int], text: str) -> bool:
        self.calls.append(("type", runtime_id, text))
        return True


class RecordingExecutor:
    def __init__(self) -> None:
        self.action: dict | None = None

    def execute(self, action: dict) -> str:
        self.action = action
        return "executed"


class FakeMemory:
    def __init__(self) -> None:
        self.items: list[tuple[str, str]] = []

    def add(self, role: str, text: str) -> None:
        self.items.append((role, text))


class VoiceDesktopTests(unittest.TestCase):
    def test_voice_commands_resolve_visible_enabled_controls(self) -> None:
        app = JOApp.__new__(JOApp)
        app.desktop = FakeDesktop()
        app.action_executor = RecordingExecutor()

        self.assertEqual(app._deterministic_action("click Save"), "executed")
        self.assertEqual(app.action_executor.action["args"]["runtime_id"], [1])
        self.assertEqual(
            app._deterministic_action("type hello into Search box"),
            "executed",
        )
        self.assertEqual(app.action_executor.action["args"]["text"], "hello")
        self.assertIn("Multiple controls", app._resolve_ui_target("Sav")[1])
        self.assertIn("couldn't find", app._resolve_ui_target("Hidden save")[1])
        self.assertIn("couldn't find", app._resolve_ui_target("Disabled save")[1])

    def test_multi_target_highlights_use_visible_named_controls(self) -> None:
        desktop = FakeDesktop()
        app = JOApp.__new__(JOApp)
        app.desktop = desktop
        app.action_executor = ActionExecutor(None, None, desktop=desktop)

        marker = app._deterministic_action("show me where Save and Search box are")

        self.assertTrue(marker.startswith("__GUIDES__:"))
        annotations = json.loads(marker[len("__GUIDES__:"):])
        self.assertEqual([item["label"] for item in annotations], ["Save", "Search box"])
        self.assertEqual(
            [(item["left"], item["right"]) for item in annotations],
            [(0, 20), (20, 40)],
        )
        self.assertIn("Multiple controls", app.action_executor.execute({
            "tool": "highlight_elements",
            "args": {"names": ["Sav", "Search box"]},
        }))

    def test_multi_step_voice_request_is_planned_and_approved_once(self) -> None:
        class FakeModel:
            prompts: list[str] = []

            def chat(self, messages: list[dict], max_tokens: int, temperature: float) -> str:
                self.prompts.append(messages[0]["content"])
                return (
                    '```json\n{"tool":"click_element","args":{"runtime_id":[1],"name":"Save"}}\n```'
                    '\n```json\n{"tool":"type_text","args":{"runtime_id":[2],'
                    '"name":"Search box","text":"hello"}}\n```'
                )

        desktop = FakeDesktop()
        model = FakeModel()
        approvals: list[str] = []
        app = JOApp.__new__(JOApp)
        app.desktop = desktop
        app.model = model
        app.memory = FakeMemory()
        app.enable_voice = False
        app.action_executor = ActionExecutor(
            None,
            None,
            desktop=desktop,
            approval_callback=lambda preview: approvals.append(preview) or True,
        )

        reply = app.handle_request("please click Save and then type hello into Search box")

        self.assertEqual(len(reply.splitlines()), 2)
        self.assertTrue(reply.splitlines()[0].endswith("Clicked element"))
        self.assertTrue(reply.splitlines()[1].endswith("Typed text"))
        self.assertEqual(len(model.prompts), 1)
        self.assertIn("runtime_id=[1]", model.prompts[0])
        self.assertEqual(len(approvals), 1)
        self.assertEqual(desktop.calls, [("click", [1]), ("type", [2], "hello")])

    def test_batch_shows_one_preview_and_moves_cursor_before_each_action(self) -> None:
        desktop = FakeDesktop()
        approvals: list[str] = []
        cursor_targets: list[dict[str, int]] = []
        plan = [
            {"tool": "click_element", "args": {"runtime_id": [1], "name": "Save"}},
            {
                "tool": "type_text",
                "args": {"runtime_id": [2], "name": "Search box", "text": "hello"},
            },
        ]
        executor = ActionExecutor(
            None,
            None,
            desktop=desktop,
            approval_callback=lambda preview: approvals.append(preview) or True,
            cursor_callback=cursor_targets.append,
        )

        results = executor.execute_batch(plan)

        self.assertTrue(results[0].endswith("Clicked element"))
        self.assertTrue(results[1].endswith("Typed text"))
        self.assertEqual(len(approvals), 1)
        self.assertIn("Click UI element: Save", approvals[0])
        self.assertIn("Type 'hello' into Search box", approvals[0])
        self.assertEqual(desktop.calls, [("click", [1]), ("type", [2], "hello")])
        self.assertEqual(len(cursor_targets), 2)

    def test_denial_or_missing_approval_never_executes_desktop_actions(self) -> None:
        desktop = FakeDesktop()
        action = {"tool": "click_element", "args": {"runtime_id": [1], "name": "Save"}}

        denied = ActionExecutor(None, None, desktop=desktop, approval_callback=lambda _: False)
        self.assertIn("denied", denied.execute_batch([action])[0].lower())
        self.assertEqual(desktop.calls, [])

        unconfigured = ActionExecutor(None, None, desktop=desktop)
        self.assertIn("Approval is required", unconfigured.execute(action))
        self.assertEqual(desktop.calls, [])

    def test_batch_stops_after_first_failed_step(self) -> None:
        desktop = FakeDesktop()
        desktop.click_element = lambda runtime_id: False
        plan = [
            {"tool": "click_element", "args": {"runtime_id": [1], "name": "Save"}},
            {
                "tool": "type_text",
                "args": {"runtime_id": [2], "name": "Search box", "text": "hello"},
            },
        ]
        executor = ActionExecutor(
            None,
            None,
            desktop=desktop,
            approval_callback=lambda _: True,
        )

        results = executor.execute_batch(plan)

        self.assertEqual(len(results), 1)
        self.assertIn("Click failed", results[0])

    def test_user_takeover_during_cursor_motion_stops_before_ui_action(self) -> None:
        desktop = FakeDesktop()
        task = TaskController()
        task.set_task_active(True)
        executor = ActionExecutor(
            None,
            None,
            desktop=desktop,
            approval_callback=lambda _: True,
            task_controller=task,
            cursor_callback=lambda _bounds: task.user_activity(),
        )
        action = {"tool": "click_element", "args": {"runtime_id": [1], "name": "Save"}}

        results = executor.execute_batch([action])

        self.assertEqual(len(results), 1)
        self.assertTrue(results[0].startswith("⏹"))
        self.assertEqual(desktop.calls, [])

    def test_microphone_permission_is_independent_of_tts(self) -> None:
        app = JOApp.__new__(JOApp)
        app.enable_microphone = True
        app.enable_voice = False
        cancel_event = Event()
        with patch("jo_ai.app.listen_once", return_value="spoken command") as listen:
            self.assertEqual(app.listen(timeout=5, cancel_event=cancel_event), "spoken command")
            listen.assert_called_once_with(timeout=5, cancel_event=cancel_event)

            app.enable_microphone = False
            self.assertIsNone(app.listen(timeout=5, cancel_event=cancel_event))
            listen.assert_called_once()

    def test_cancelled_voice_capture_does_not_start_powershell(self) -> None:
        cancel_event = Event()
        cancel_event.set()
        with patch("jo_ai.voice.stt.subprocess.Popen") as popen:
            self.assertIsNone(listen_once(cancel_event=cancel_event))
            popen.assert_not_called()

    def test_running_voice_capture_terminates_when_cancelled(self) -> None:
        class CancelAfterTwoChecks:
            checks = 0

            def is_set(self) -> bool:
                self.checks += 1
                return self.checks >= 3

        class RunningProcess:
            returncode = None
            terminated = False

            def poll(self) -> int | None:
                return self.returncode

            def terminate(self) -> None:
                self.terminated = True
                self.returncode = -1

            def communicate(self, timeout: int | None = None) -> tuple[str, str]:
                return "", ""

            def kill(self) -> None:
                self.returncode = -9

        process = RunningProcess()
        with patch("jo_ai.voice.stt.subprocess.Popen", return_value=process):
            self.assertIsNone(listen_once(cancel_event=CancelAfterTwoChecks()))
        self.assertTrue(process.terminated)


if __name__ == "__main__":
    unittest.main()
