"""Tests for chat routing fixes: screen questions → local VLM, desktop phrasing, pause/resume."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from jo_ai import __version__
from jo_ai.actions import ActionExecutor
from jo_ai.agent.config import Config
from jo_ai.agent.task_control import TaskController
from jo_ai.app import JOApp
from jo_ai.tools.write_tool import WriteTool


class ScreenQuestionRoutingTests(unittest.TestCase):
    def test_screen_question_detection(self) -> None:
        positives = [
            "Can you see my desktop screen?",
            "can you see my screen",
            "Can you see the screen?",
            "What are you seeing?",
            "what do you see",
            "What can you see?",
            "What is on my screen?",
            "what's on my desktop?",
            "What is on the display",
            "What am I looking at?",
            "Describe my screen",
            "read the screen",
            "analyze my desktop",
            "look at my screen",
            "Tell me what is on my screen",
            "what is showing on my screen?",
        ]
        for text in positives:
            self.assertTrue(JOApp._wants_screen_question(text), text)

        negatives = [
            "What is your name?",
            "hi",
            "Take a screenshot of my screen",
            "capture screen",
            "/vision what is this",
            "/help",
            "open notepad",
            "what files are in my workspace",
            "Can you see the bug in this function?",
            "what is a python decorator",
            "",
        ]
        for text in negatives:
            self.assertFalse(JOApp._wants_screen_question(text), text)

    def test_yes_no_visibility_question_gets_describe_hint(self) -> None:
        prompt = JOApp._screen_question_prompt("Can you see my desktop screen?")
        self.assertTrue(prompt.startswith("Can you see my desktop screen?"))
        self.assertNotIn("briefly", prompt.lower())
        self.assertIn("in detail what is actually visible", prompt)
        self.assertIn("Only state what you can really see", prompt)
        self.assertEqual(
            JOApp._screen_question_prompt("What are you seeing?"), "What are you seeing?"
        )


class ScreenRoutingInHandleRequestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name)
        self.ws = self.root / "ws"
        self.ws.mkdir()
        self.app = JOApp(
            str(self.ws),
            config=Config(self.root / "config.json"),
            history_db_path=str(self.root / "h.db"),
        )

    def tearDown(self) -> None:
        self.app.history.close()
        self.tmp.cleanup()

    def test_screen_questions_call_the_vlm_with_a_real_capture(self) -> None:
        fake = MagicMock(return_value={"answer": "I can see Visual Studio Code with app.py open.", "frame": {}, "question": "q"})
        with patch.object(self.app, "ask_about_screen", fake):
            reply = self.app.handle_request("Can you see my desktop screen?")
        self.assertEqual(reply, "I can see Visual Studio Code with app.py open.")
        fake.assert_called_once()
        args, kwargs = fake.call_args
        self.assertTrue(args[0].startswith("Can you see my desktop screen?"))
        self.assertIn("in detail what is actually visible", args[0])
        self.assertTrue(kwargs["use_memory"])
        self.assertIn("on_delta", kwargs)

        with patch.object(self.app, "ask_about_screen", fake) as fake2:
            reply = self.app.handle_request("What are you seeing?")
        self.assertEqual(reply, "I can see Visual Studio Code with app.py open.")
        self.assertEqual(fake2.call_args[0][0], "What are you seeing?")

    def test_screen_routing_does_not_call_the_text_model(self) -> None:
        with patch.object(self.app, "ask_about_screen", return_value={"answer": "A browser is open.", "frame": {}, "question": "q"}), \
             patch.object(self.app, "_generate", side_effect=AssertionError("text model must not be used")):
            self.assertEqual(self.app.handle_request("What's on my screen?"), "A browser is open.")

    def test_screen_errors_are_reported_clearly(self) -> None:
        with patch.object(self.app, "ask_about_screen", side_effect=RuntimeError("Screen access is disabled. Enable screen permission to capture the screen.")):
            reply = self.app.handle_request("Can you see my screen?")
        self.assertTrue(reply.startswith("❌ Screen analysis failed:"))
        self.assertIn("Screen access is disabled", reply)

    def test_plain_chat_still_uses_the_text_model(self) -> None:
        with patch.object(self.app, "ask_about_screen", side_effect=AssertionError("vision must not be used")), \
             patch.object(self.app, "_generate", return_value="I am JO AI, your local assistant."):
            reply = self.app.handle_request("What is your name?")
        self.assertEqual(reply, "I am JO AI, your local assistant.")

    def test_screenshot_command_is_not_treated_as_screen_question(self) -> None:
        self.assertFalse(self.app._wants_screen_question("Take a screenshot of my screen"))
        with patch.object(self.app.action_executor, "execute", return_value="📸 Screenshot saved") as execute:
            reply = self.app.handle_request("take a screenshot")
        self.assertEqual(reply, "📸 Screenshot saved")
        self.assertEqual(execute.call_args[0][0]["tool"], "capture_active_window")

    def test_chat_prompt_forbids_claiming_to_see_the_screen(self) -> None:
        prompt = self.app._build_chat_prompt("hello")
        self.assertIn("cannot see the user's screen", prompt)
        self.assertIn("never claim to see the screen", prompt)

    def test_image_turns_use_the_vision_system_prompt(self) -> None:
        captured: dict = {}

        def fake_generate(messages, **kwargs):
            captured["messages"] = messages
            return "A red square."

        with patch.object(self.app, "_generate", side_effect=fake_generate):
            reply = self.app.handle_request(
                "What is this?", images=["data:image/png;base64,AAAA"]
            )
        self.assertEqual(reply, "A red square.")
        system = captured["messages"][0]["content"]
        self.assertIn("so you CAN see it", system)
        self.assertIn("Never invent details that are not visible", system)
        self.assertNotIn("never claim to see the screen", system)

    def test_ask_about_images_with_memory_uses_vision_prompt(self) -> None:
        captured: dict = {}

        def fake_generate(messages, **kwargs):
            captured["messages"] = messages
            return "The screen shows a browser."

        (self.ws / "shot.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        with patch.object(self.app, "_generate", side_effect=fake_generate):
            reply = self.app.ask_about_images(
                "What is on screen?", [str(self.ws / "shot.png")], use_memory=True
            )
        self.assertEqual(reply, "The screen shows a browser.")
        system = captured["messages"][0]["content"]
        self.assertIn("so you CAN see it", system)
        self.assertIn("Never invent details that are not visible", system)
        self.assertNotIn("cannot see the user's screen", system)
        last = captured["messages"][-1]
        self.assertEqual(last["role"], "user")
        self.assertIsInstance(last["content"], list)
        self.assertTrue(any(part.get("type") == "image_url" for part in last["content"]))

    def test_version_command(self) -> None:
        reply = self.app.handle_request("/version")
        self.assertIn(__version__, reply)
        self.assertIn("JO AI", reply)
        self.assertIn(__version__, self.app._help_text())


class FakePlanExecutor:
    def __init__(self) -> None:
        self.executed: list[dict] = []
        self.batches: list[list[dict]] = []

    def execute(self, action: dict) -> str:
        self.executed.append(action)
        return "single"

    def execute_batch(self, actions: list[dict]) -> list[str]:
        self.batches.append(list(actions))
        return [f"step{i}" for i, _ in enumerate(actions, start=1)]


class PhrasingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = JOApp.__new__(JOApp)
        self.app.desktop = None
        self.app.action_executor = FakePlanExecutor()

    def test_plain_and_multi_step(self) -> None:
        reply = self.app._deterministic_action("open notepad and type hello")
        self.assertEqual(reply, "step1\nstep2")
        self.assertEqual(
            self.app.action_executor.batches[-1],
            [
                {"tool": "open_app", "args": {"app": "notepad"}},
                {"tool": "keyboard_type", "args": {"text": "hello"}},
            ],
        )
        self.app._deterministic_action("scroll down and press enter")
        self.assertEqual(
            [a["tool"] for a in self.app.action_executor.batches[-1]],
            ["scroll", "press_key"],
        )

    def test_and_is_not_used_when_a_part_is_not_a_command(self) -> None:
        self.assertIsNone(self.app._deterministic_action("open notepad and explain decorators"))
        self.assertEqual(self.app.action_executor.batches, [])
        # "type X into Y" (UIA target path) must not be split by "and".
        self.assertEqual(self.app._deterministic_action("open notepad and type hello"), "step1\nstep2")

    def test_close_window_phrasings(self) -> None:
        for text in ("close notepad", "close the notepad", "close window Notepad", "close the window Notepad", "quit notepad"):
            self.assertEqual(
                self.app._plan_global_command(text),
                [{"tool": "close_window", "args": {"title": "Notepad" if "Notepad" in text else "notepad"}}],
                text,
            )
        for text in ("close", "close the window", "close window"):
            self.assertIsNone(self.app._plan_global_command(text), text)


class PauseAfterApprovalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.ws = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_clear_pause_resumes_immediately(self) -> None:
        task = TaskController(pause_on_user_input=True, pause_seconds=5.0)
        task.set_task_active(True)
        task.user_activity()
        task.clear_pause()
        started = time.monotonic()
        task.wait_if_paused()
        self.assertLess(time.monotonic() - started, 0.5)

    def test_clicking_approve_does_not_pause_the_approved_plan(self) -> None:
        task = TaskController(pause_on_user_input=True, pause_seconds=5.0)
        task.set_task_active(True)
        calls: list[str] = []

        class FakeInput:
            def move_to(self, x, y, *, duration=0.0, should_stop=None):
                calls.append("move")
                return (x, y)

        def approve(preview: str) -> bool:
            # Simulate the physical click on the approval dialog.
            task.user_activity()
            return True

        executor = ActionExecutor(
            WriteTool(str(self.ws)), None,
            approval_callback=approve, task_controller=task, desktop_input=FakeInput(),
        )
        started = time.monotonic()
        results = executor.execute_batch([
            {"tool": "move_mouse", "args": {"x": 1, "y": 2}},
            {"tool": "move_mouse", "args": {"x": 3, "y": 4}},
        ])
        elapsed = time.monotonic() - started
        self.assertEqual(len(results), 2)
        self.assertEqual(calls, ["move", "move"])
        self.assertLess(elapsed, 1.0)

        task.user_activity()
        started = time.monotonic()
        single = executor.execute({"tool": "move_mouse", "args": {"x": 5, "y": 6}})
        self.assertIn("Moved mouse", single)
        self.assertLess(time.monotonic() - started, 1.0)


class OpenAppActivationTests(unittest.TestCase):
    def test_open_app_activates_new_window_and_reports_it(self) -> None:
        from jo_ai import desktop_windows as dw

        new_window = {"hwnd": 77, "title": "Character Map", "pid": 4321}
        old = {"hwnd": 1, "title": "Old window", "pid": 1}
        processed: list[str] = []

        def fake_list_windows(visible_only=True):
            processed.append("list")
            # First call is the before-launch snapshot; afterwards the new window exists.
            return [old] if processed.count("list") == 1 else [old, new_window]

        with patch.object(dw, "resolve_app_target", return_value=("C:\\Windows\\charmap.exe", [], False)), \
             patch.object(dw.subprocess, "Popen", return_value=type("P", (), {"pid": 4321})()), \
             patch.object(dw, "list_windows", side_effect=fake_list_windows), \
             patch.object(dw, "activate_window", return_value=True) as activate, \
             patch.object(dw.time, "sleep"):
            result = dw.open_app("charmap", wait=1)
        activate.assert_called_once_with(77)
        self.assertTrue(result["verified"])
        self.assertTrue(result["activated"])
        self.assertIn("brought to the foreground", result["detail"])


if __name__ == "__main__":
    unittest.main()
