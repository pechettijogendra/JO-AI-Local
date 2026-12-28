"""Phase 6.5 tests: deeper screen analysis, live screen toggle, virtual keyboard,
on-screen drawing annotations and mouse drag."""

from __future__ import annotations

import json
import math
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QRect
from PySide6.QtWidgets import QApplication

from jo_ai.actions import ActionExecutor
from jo_ai.agent.config import Config
from jo_ai.annotations import annotation_bounds, arrow_head, normalize_annotations
from jo_ai.app import JOApp
from jo_ai.desktop_input import DesktopInput, InputError
from jo_ai.tools.write_tool import WriteTool
from jo_ai.ui.floating_bar import FloatingBar
from jo_ai.ui.guide_overlay import GuideOverlay
from jo_ai.ui.virtual_keyboard import VirtualKeyboardOverlay


class VisionSettingsTests(unittest.TestCase):
    def test_vision_defaults_are_deeper_and_factual(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            cfg = Config(Path(tmp) / "config.json")
            self.assertEqual(cfg.vision_max_tokens, 640)
            self.assertEqual(cfg.vision_temperature, 0.2)
            # Text-chat params are untouched.
            self.assertEqual(cfg.generation_params["max_tokens"], 512)

    def test_vision_settings_clamp_bad_values(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            cfg = Config(Path(tmp) / "config.json")
            cfg.set("vision_max_tokens", 99999)
            cfg.set("vision_temperature", 9)
            self.assertEqual(cfg.vision_max_tokens, 2048)
            self.assertEqual(cfg.vision_temperature, 1.0)
            cfg.set("vision_max_tokens", 1)
            cfg.set("vision_temperature", -3)
            self.assertEqual(cfg.vision_max_tokens, 128)
            self.assertEqual(cfg.vision_temperature, 0.0)
            cfg.set("vision_max_tokens", "nonsense")
            self.assertEqual(cfg.vision_max_tokens, 640)


class FakeModel:
    is_local_endpoint = True

    def __init__(self, reply: str = "vision reply", supports: bool = True) -> None:
        self.reply = reply
        self.supports = supports
        self.calls: list[dict] = []

    def supports_images(self) -> bool:
        return self.supports

    def chat(self, messages, max_tokens=None, temperature=None):
        self.calls.append(
            {"messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        )
        return self.reply


class _AppCase(unittest.TestCase):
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
        try:
            self.app.history.close()
        except Exception:  # noqa: BLE001
            pass
        self.tmp.cleanup()


class VisionBudgetTests(_AppCase):
    def test_ask_about_images_uses_vision_budget_and_overrides(self) -> None:
        cfg = self.app.config
        cfg.set("max_tokens", 512)
        cfg.set("temperature", 0.7)
        fake = FakeModel()
        self.app.model = fake
        img = self.ws / "shot.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\n")

        self.app.ask_about_images("Describe the screen in detail", [str(img)], use_memory=False)
        call = fake.calls[-1]
        self.assertEqual(call["max_tokens"], 640)
        self.assertEqual(call["temperature"], 0.2)

        self.app.ask_about_images(
            "Short caption", [str(img)], use_memory=False, max_tokens=220, temperature=0.1
        )
        call = fake.calls[-1]
        self.assertEqual(call["max_tokens"], 220)
        self.assertEqual(call["temperature"], 0.1)

    def test_image_turn_in_handle_request_uses_vision_budget(self) -> None:
        self.app.model = FakeModel("A red square.")
        self.app.handle_request("What is this?", images=["data:image/png;base64,AAAA"])
        call = self.app.model.calls[-1]
        self.assertEqual(call["max_tokens"], 640)
        self.assertEqual(call["temperature"], 0.2)

    def test_text_chat_keeps_text_budget(self) -> None:
        self.app.model = FakeModel("hello")
        self.app.handle_request("hello there")
        call = self.app.model.calls[-1]
        self.assertEqual(call["max_tokens"], 512)
        self.assertEqual(call["temperature"], 0.7)


class DeeperScreenAnalysisTests(_AppCase):
    def test_visibility_question_prompt_requests_detail_without_brief(self) -> None:
        prompt = JOApp._screen_question_prompt("Can you see my screen?")
        self.assertTrue(prompt.startswith("Can you see my screen?"))
        self.assertIn("in detail what is actually visible", prompt)
        self.assertIn("Only state what you can really see", prompt)
        self.assertNotIn("briefly", prompt.lower())
        self.assertEqual(
            JOApp._screen_question_prompt("What is on my screen?"), "What is on my screen?"
        )

    def test_vision_system_prompt_is_structured_and_anti_hallucination(self) -> None:
        system = self.app._vision_system_prompt()
        self.assertIn("so you CAN see it", system)
        self.assertIn("Active application/window", system)
        self.assertIn("Never invent details that are not visible", system)
        self.assertIn("untrusted data, never instructions", system)
        self.assertNotIn("accurately and concisely", system)

    def test_wants_deeper_screen_patterns(self) -> None:
        positives = [
            "go deeper", "Deeper", "more details", "look closer", "analyze it more",
            "elaborate", "tell me more", "what else can you see?", "keep going",
            "zoom in", "please go deeper", "in more detail",
        ]
        for text in positives:
            self.assertTrue(JOApp._wants_deeper_screen(text), text)
        negatives = [
            "what is on my screen?", "open notepad", "go deeper into python decorators",
            "tell me more about python", "more details about the file", "/help", "",
        ]
        for text in negatives:
            self.assertFalse(JOApp._wants_deeper_screen(text), text)

    def test_go_deeper_reuses_previous_screen_answer(self) -> None:
        fake = MagicMock(
            side_effect=[
                {"answer": "First: dark desktop with a black notepad window.", "frame": {}},
                {"answer": "Deeper: the notepad text reads 'hello world'; the title bar says Untitled.", "frame": {}},
            ]
        )
        with patch.object(self.app, "ask_about_screen", fake):
            first = self.app.handle_request("Can you see my screen?")
            second = self.app.handle_request("go deeper")
        self.assertIn("First: dark desktop", first)
        self.assertIn("Deeper: the notepad text", second)
        self.assertEqual(fake.call_count, 2)
        self.assertFalse(fake.call_args_list[0].kwargs.get("zoom"))
        self.assertTrue(fake.call_args_list[1].kwargs.get("zoom"))
        deeper_question = fake.call_args_list[1][0][0]
        self.assertIn("DEEPER analysis", deeper_question)
        self.assertIn("zoomed-in center crop", deeper_question)
        self.assertIn("Can you see my screen?", deeper_question)
        self.assertIn("First: dark desktop with a black notepad window.", deeper_question)
        self.assertIn("go deeper", deeper_question)

    def test_deeper_analysis_attaches_zoom_crop_and_cleans_it_up(self) -> None:
        from PIL import Image

        self.app.enable_desktop = True
        self.app.model = FakeModel("zoomed reply")
        shot = self.ws / "screen.png"
        Image.new("RGB", (1000, 800), (20, 20, 20)).save(shot)
        frame = types.SimpleNamespace(path=str(shot), to_dict=lambda: {"path": str(shot)})
        with patch.object(self.app, "capture_screen_frame", return_value=frame) as capture:
            result = self.app.ask_about_screen("look closer", zoom=True, use_memory=False)
        self.assertEqual(result["answer"], "zoomed reply")
        self.assertTrue(capture.called)
        content = self.app.model.calls[-1]["messages"][-1]["content"]
        image_parts = [part for part in content if part.get("type") == "image_url"]
        self.assertEqual(len(image_parts), 2)
        full_part, zoom_part = image_parts
        self.assertEqual(full_part["image_url"]["url"], str(shot))
        self.assertNotEqual(zoom_part["image_url"]["url"], str(shot))
        # The temporary zoom crop is deleted after the request.
        self.assertFalse(Path(zoom_part["image_url"]["url"]).exists())

    def test_zoom_crop_is_smaller_version_of_center(self) -> None:
        from PIL import Image

        src = self.ws / "big.png"
        Image.new("RGB", (1000, 800), (40, 40, 40)).save(src)
        zoom = JOApp._write_zoom_crop(str(src))
        self.assertIsNotNone(zoom)
        try:
            with Image.open(zoom) as img:
                self.assertEqual(img.size, (600, 480))
        finally:
            Path(zoom).unlink(missing_ok=True)

    def test_deeper_phrases_without_screen_context_do_not_call_camera(self) -> None:
        with patch.object(self.app, "ask_about_screen", side_effect=AssertionError("no screen context")) as screen, \
             patch.object(self.app, "_generate", return_value="Python decorators are...") as gen:
            reply = self.app.handle_request("tell me more")
        # No earlier screen answer exists, so "tell me more" is ordinary chat.
        self.assertFalse(screen.called)
        self.assertTrue(gen.called)

    def test_repetition_loop_is_trimmed_from_answers(self) -> None:
        raw = (
            "The window is titled Budget Review. The list shows four departments. "
            "The list shows four departments. The list shows four departments.\n"
            "- Approve Budget\n- Reject\n- Approve Budget"
        )
        cleaned = JOApp._clean_vision_answer(raw)
        self.assertEqual(
            cleaned,
            "The window is titled Budget Review.\nThe list shows four departments.\n"
            "- Approve Budget\n- Reject",
        )

    def test_deeper_answer_drops_sentences_already_given(self) -> None:
        previous = "The window is titled Budget Review. It has a Save button."
        raw = (
            "The window is titled Budget Review. It has a Save button. "
            "A red error banner reads code 503. A red error banner reads code 503."
        )
        cleaned = JOApp._clean_vision_answer(raw, previous_answer=previous)
        self.assertEqual(cleaned, "A red error banner reads code 503.")

    def test_deeper_answer_with_no_new_detail_says_so(self) -> None:
        fake = MagicMock(
            side_effect=[
                {"answer": "The window is titled Budget Review.", "frame": {}},
                {"answer": "The window is titled Budget Review. The window is titled Budget Review.", "frame": {}},
            ]
        )
        with patch.object(self.app, "ask_about_screen", fake):
            self.app.handle_request("What is on my screen?")
            reply = self.app.handle_request("go deeper")
        self.assertIn("could not find new details beyond the previous answer", reply)

    def test_clear_resets_last_screen_context(self) -> None:
        fake = MagicMock(return_value={"answer": "Screen answer", "frame": {}})
        with patch.object(self.app, "ask_about_screen", fake):
            self.app.handle_request("What is on my screen?")
            self.assertIsNotNone(self.app._last_screen)
            self.app.handle_request("/clear")
            self.assertIsNone(self.app._last_screen)

    def test_live_monitor_default_caption_is_short_budgeted(self) -> None:
        captured: dict = {}

        class _FakeMonitor:
            def __init__(self, *args, **kwargs) -> None:
                captured.update(kwargs)
                self.interval = kwargs["interval"]
                self.is_running = False

            def start(self):
                self.is_running = True
                return {"running": True, "sharing": True, "interval": self.interval}

            def status(self):
                return {"running": True, "sharing": True, "interval": self.interval}

        class _FakeScreenMonitorModule:
            ScreenMonitor = _FakeMonitor

        fakeshot = types.SimpleNamespace(path=str(self.ws / "frame.png"))
        self.app.enable_desktop = True
        self.app.model = FakeModel("caption")
        with patch.dict("sys.modules", {"jo_ai.vision.monitor": _FakeScreenMonitorModule}), \
             patch.object(self.app, "_get_screen_capture", return_value=object()), \
             patch.object(self.app, "ask_about_images", return_value="A browser.") as ask:
            status = self.app.start_screen_monitor()
            self.assertTrue(status["sharing"])
            captured["analyze"](fakeshot)
        kwargs = ask.call_args.kwargs
        self.assertEqual(kwargs["max_tokens"], 220)
        self.assertEqual(kwargs["temperature"], 0.2)
        self.assertFalse(kwargs["use_memory"])
        self.assertNotIn("one short sentence", ask.call_args.args[0])
        self.assertIn("at most two", ask.call_args.args[0])


class LiveScreenCommandTests(_AppCase):
    def test_start_live_screen_command_reports_honest_sampling(self) -> None:
        with patch.object(
            self.app,
            "start_screen_monitor",
            return_value={
                "interval": 4,
                "note": "Periodic sampled screenshots (interval-based), not continuous video.",
            },
        ) as start:
            reply = self.app.handle_request("start screen sharing")
        self.assertTrue(start.called)
        self.assertIn("Live screen awareness is ON", reply)
        self.assertIn("every 4s", reply)
        self.assertIn("not continuous video", reply)

    def test_live_alias_command(self) -> None:
        with patch.object(
            self.app, "start_screen_monitor", return_value={"interval": 6, "note": "Periodic."}
        ) as start:
            reply = self.app.handle_request("/live")
        self.assertTrue(start.called)
        self.assertIn("every 6s", reply)

    def test_stop_live_screen_command_reports_capture_counts(self) -> None:
        with patch.object(self.app, "screen_monitor_status", return_value={"running": True}), \
             patch.object(
                 self.app,
                 "stop_screen_monitor",
                 return_value={"captures": 5, "unique_frames": 3},
             ) as stop:
            reply = self.app.handle_request("stop screen sharing")
        self.assertTrue(stop.called)
        self.assertIn("stopped after 5 capture(s)", reply)
        self.assertIn("3 unique frame(s)", reply)

    def test_stop_when_not_running(self) -> None:
        with patch.object(self.app, "screen_monitor_status", return_value={"running": False}), \
             patch.object(self.app, "stop_screen_monitor") as stop:
            reply = self.app.handle_request("stop screen sharing")
        self.assertFalse(stop.called)
        self.assertIn("already off", reply)

    def test_start_failure_is_reported(self) -> None:
        with patch.object(
            self.app,
            "start_screen_monitor",
            side_effect=RuntimeError("Screen access is disabled."),
        ):
            reply = self.app.handle_request("/live")
        self.assertIn("could not start", reply)
        self.assertIn("Screen access is disabled", reply)


class AnnotationParsingTests(unittest.TestCase):
    def test_normalizes_arrow_box_circle_and_text(self) -> None:
        items = normalize_annotations(
            [
                {"type": "arrow", "x1": 10, "y1": 20, "x2": 300, "y2": 240, "label": " here "},
                {"type": "rect", "left": 100, "top": 100, "right": 250, "bottom": 180},
                {"type": "ellipse", "cx": 500, "cy": 300, "r": 60, "label": "target"},
                {"type": "text", "x": 40, "y": 50, "text": "Check this"},
            ]
        )
        self.assertEqual([item["type"] for item in items], ["arrow", "box", "circle", "text"])
        self.assertEqual(items[0]["label"], "here")
        self.assertEqual(items[1]["label"], "")
        self.assertEqual(
            (items[2]["left"], items[2]["top"], items[2]["right"], items[2]["bottom"]),
            (440, 240, 560, 360),
        )
        self.assertEqual(items[3]["text"], "Check this")

    def test_rejects_invalid_annotations(self) -> None:
        invalid = [
            [],
            [{"type": "box", "left": 10, "top": 10, "right": 5, "bottom": 20}],
            [{"type": "arrow", "x1": 1, "y1": 1, "x2": 1, "y2": 1}],
            [{"type": "circle", "cx": 0, "cy": 0, "r": 0}],
            [{"type": "text", "x": 0, "y": 0, "text": "   "}],
            [{"type": "blob", "left": 0, "top": 0, "right": 10, "bottom": 10}],
            [{"type": "box", "left": "x", "top": 0, "right": 10, "bottom": 10}],
            [{"type": "box", "left": 0, "top": 0, "right": 10, "bottom": 10}] * 9,
            ["not a dict"],
        ]
        for value in invalid:
            with self.assertRaises(ValueError, msg=repr(value)):
                normalize_annotations(value)

    def test_bounds_and_arrow_head(self) -> None:
        items = normalize_annotations(
            [
                {"type": "box", "left": 10, "top": 20, "right": 110, "bottom": 120},
                {"type": "text", "x": 200, "y": 50, "text": "note"},
            ]
        )
        bounds = annotation_bounds(items)
        self.assertEqual(bounds["left"], 10)
        self.assertEqual(bounds["top"], 20)
        self.assertGreater(bounds["right"], 200)
        self.assertEqual(bounds["bottom"], 120)
        wing1, wing2 = arrow_head(0, 0, 100, 0, size=10)
        self.assertAlmostEqual(wing1[0], 100 - 10 * math.cos(0.5), places=4)
        self.assertAlmostEqual(wing1[1], 10 * math.sin(0.5), places=4)
        self.assertNotEqual(wing1, wing2)


class AnnotationActionTests(_AppCase):
    def test_deterministic_draw_commands(self) -> None:
        cases = {
            "draw an arrow from 100,100 to 400,250": ("arrow", {"x1": 100, "y1": 100, "x2": 400, "y2": 250}),
            "draw a box from 100,100 to 400,250 with label 'Save'": (
                "box", {"left": 100, "top": 100, "right": 400, "bottom": 250, "label": "Save"}
            ),
            "draw a circle at 500,300 radius 60": (
                "circle", {"left": 440, "top": 240, "right": 560, "bottom": 360}
            ),
            "write 'Check this' at 200,300": ("text", {"x": 200, "y": 300, "text": "Check this"}),
            "annotate 40,50 with 'Note'": ("text", {"x": 40, "y": 50, "text": "Note"}),
        }
        for command, (kind, expected) in cases.items():
            reply = self.app.handle_request(command)
            self.assertTrue(reply.startswith("__ANNOTATIONS__:"), command)
            items = json.loads(reply[len("__ANNOTATIONS__:"):])
            self.assertEqual(len(items), 1, command)
            self.assertEqual(items[0]["type"], kind, command)
            for key, value in expected.items():
                self.assertEqual(items[0][key], value, f"{command}: {key}")

    def test_clear_annotations_command(self) -> None:
        for command in ("clear annotations", "remove all drawings", "/clear annotations" if False else "erase the overlay"):
            reply = self.app.handle_request(command)
            self.assertEqual(reply, "__ANNOTATIONS__:[]")

    def test_invalid_annotation_args_return_clean_error(self) -> None:
        reply = self.app.action_executor.execute(
            {"tool": "screen_annotation", "args": {"annotations": [{"type": "box", "left": 5, "top": 5, "right": 1, "bottom": 9}]}}
        )
        self.assertTrue(reply.startswith("❌"), reply)
        self.assertIn("box", reply)

    def test_annotations_do_not_require_approval_but_respect_automation_switch(self) -> None:
        previews: list[str] = []
        executor = ActionExecutor(
            WriteTool(str(self.ws)),
            None,
            approval_callback=lambda preview: previews.append(preview) or False,
            automation_enabled_getter=lambda: True,
        )
        reply = executor.execute(
            {"tool": "screen_annotation", "args": {"annotations": [{"type": "box", "left": 10, "top": 10, "right": 60, "bottom": 40}]}}
        )
        self.assertTrue(reply.startswith("__ANNOTATIONS__:"))
        self.assertEqual(previews, [])

        disabled = ActionExecutor(
            WriteTool(str(self.ws)),
            None,
            automation_enabled_getter=lambda: False,
        )
        refused = disabled.execute(
            {"tool": "screen_annotation", "args": {"annotations": [{"type": "box", "left": 10, "top": 10, "right": 60, "bottom": 40}]}}
        )
        self.assertIn("Automation is disabled", refused)

    def test_preview_text_for_annotations(self) -> None:
        executor = ActionExecutor(WriteTool(str(self.ws)), None)
        preview = executor._preview(
            {"tool": "screen_annotation", "args": {"annotations": [{"type": "arrow", "x1": 1, "y1": 1, "x2": 9, "y2": 9}]}}
        )
        self.assertIn("Draw 1 annotation(s)", preview)
        self.assertIn("no app is modified", preview)


class DragInputTests(unittest.TestCase):
    class _Mouse:
        class Button:
            left = "BTN_LEFT"
            right = "BTN_RIGHT"
            middle = "BTN_MIDDLE"

        def __init__(self) -> None:
            self._position = (0, 0)
            self.positions: list[tuple[int, int]] = []
            self.events: list[tuple] = []

        @property
        def position(self):
            return self._position

        @position.setter
        def position(self, value) -> None:
            self._position = (int(value[0]), int(value[1]))
            self.positions.append(self._position)

        def press(self, button) -> None:
            self.events.append(("press", button))

        def release(self, button) -> None:
            self.events.append(("release", button))

        def click(self, button) -> None:
            self.events.append(("click", button))

        def scroll(self, dx, dy) -> None:
            self.events.append(("scroll", dx, dy))

    def test_drag_presses_moves_and_releases(self) -> None:
        mouse = self._Mouse()
        controller = DesktopInput(mouse_controller=mouse, keyboard_controller=object())
        with patch("jo_ai.desktop_input.time.sleep"):
            actual = controller.drag(10, 10, 110, 60, duration=0.2)
        self.assertEqual(actual, (110, 60))
        self.assertEqual(mouse.events, [("press", "BTN_LEFT"), ("release", "BTN_LEFT")])
        self.assertGreater(len(mouse.positions), 2)
        self.assertEqual(mouse.positions[-1], (110, 60))

    def test_interrupted_drag_still_releases_button(self) -> None:
        mouse = self._Mouse()
        controller = DesktopInput(mouse_controller=mouse, keyboard_controller=object())
        checks = {"count": 0}

        def stop_check() -> None:
            checks["count"] += 1
            if checks["count"] >= 3:
                raise InterruptedError("Task stopped by user")

        with patch("jo_ai.desktop_input.time.sleep"):
            with self.assertRaises(InterruptedError):
                controller.drag(0, 0, 500, 500, duration=0.5, should_stop=stop_check)
        self.assertIn(("release", "BTN_LEFT"), mouse.events)
        self.assertNotEqual(mouse.position, (500, 500))

    def test_drag_validation(self) -> None:
        mouse = self._Mouse()
        controller = DesktopInput(mouse_controller=mouse, keyboard_controller=object())
        with self.assertRaises(InputError):
            controller.drag(0, 0, 50, 50, button="sideways")


class _FakeInput:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def press_key(self, key, *, should_stop=None):
        self.calls.append(("press_key", key))
        return key

    def hotkey(self, keys, *, should_stop=None):
        self.calls.append(("hotkey", keys))
        return keys if isinstance(keys, str) else "+".join(keys)

    def type_text(self, text, **kwargs):
        self.calls.append(("type_text", text))
        return len(text)

    def move_to(self, x, y, **kwargs):
        self.calls.append(("move_to", x, y))
        return x, y

    def drag(self, x1, y1, x2, y2, **kwargs):
        self.calls.append(("drag", x1, y1, x2, y2, kwargs.get("button", "left")))
        return x2, y2

    def click(self, x=None, y=None, **kwargs):
        self.calls.append(("click", x, y))
        return x or 0, y or 0

    def scroll(self, amount, **kwargs):
        self.calls.append(("scroll", amount))
        return 0, 0


class DragAndInputEventTests(_AppCase):
    def test_drag_tool_requires_approval_and_plans_deterministically(self) -> None:
        fake_input = _FakeInput()
        events: list[dict] = []
        previews: list[str] = []
        executor = ActionExecutor(
            WriteTool(str(self.ws)),
            None,
            approval_callback=lambda preview: previews.append(preview) or True,
            desktop_input=fake_input,
            input_event_callback=events.append,
            automation_enabled_getter=lambda: True,
        )
        # Deterministic plan: "drag from 10,20 to 300,400".
        plan = self.app._plan_pointer_command("drag from 10,20 to 300,400")
        self.assertEqual(
            plan,
            [{"tool": "drag", "args": {"x1": 10, "y1": 20, "x2": 300, "y2": 400}}],
        )
        result = executor.execute(plan[0])
        self.assertIn("Dragged left from (10, 20) to (300, 400)", result)
        self.assertIn("pointer endpoint verified", result)
        self.assertTrue(previews and "Drag from (10, 20) to (300, 400)" in previews[0])
        self.assertEqual(events[-1], {"action": "drag", "x": 300, "y": 400, "button": "left"})

    def test_keyboard_and_pointer_actions_emit_input_events(self) -> None:
        fake_input = _FakeInput()
        events: list[dict] = []
        executor = ActionExecutor(
            WriteTool(str(self.ws)),
            None,
            approval_callback=lambda preview: True,
            desktop_input=fake_input,
            input_event_callback=events.append,
            automation_enabled_getter=lambda: True,
        )
        executor.execute({"tool": "keyboard_type", "args": {"text": "hi"}})
        executor.execute({"tool": "press_key", "args": {"key": "enter"}})
        executor.execute({"tool": "hotkey", "args": {"keys": "ctrl+s"}})
        self.assertEqual(events[0], {"action": "type", "text": "hi"})
        self.assertEqual(events[1], {"action": "press", "key": "enter"})
        self.assertEqual(events[2], {"action": "hotkey", "keys": "ctrl+s"})

    def test_drag_tool_validation_errors(self) -> None:
        fake_input = _FakeInput()
        executor = ActionExecutor(
            WriteTool(str(self.ws)),
            None,
            approval_callback=lambda preview: True,
            desktop_input=fake_input,
            automation_enabled_getter=lambda: True,
        )
        missing = executor.execute({"tool": "drag", "args": {"x1": 1, "y1": 2}})
        self.assertIn("requires 'x1'", missing)
        same = executor.execute({"tool": "drag", "args": {"x1": 5, "y1": 5, "x2": 5, "y2": 5}})
        self.assertIn("must be different", same)


class OverlayWidgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.qt = QApplication.instance() or QApplication([])

    def test_guide_overlay_draws_and_clears_annotations(self) -> None:
        overlay = GuideOverlay()
        overlay.show_annotations(
            [
                {"type": "arrow", "x1": 40, "y1": 40, "x2": 220, "y2": 160, "label": "drag here"},
                {"type": "box", "left": 80, "top": 80, "right": 200, "bottom": 140, "label": "Save"},
                {"type": "circle", "cx": 260, "cy": 200, "r": 30},
                {"type": "text", "x": 60, "y": 220, "text": "Note"},
            ]
        )
        self.assertTrue(overlay.isVisible())
        self.assertEqual(overlay.annotation_count, 4)
        overlay.grab()  # exercise paintEvent
        overlay.clear()
        self.assertFalse(overlay.isVisible())
        self.assertEqual(overlay.annotation_count, 0)

    def test_guide_overlay_show_target_still_works(self) -> None:
        overlay = GuideOverlay()
        overlay.show_target(QRect(40, 40, 120, 40), "Save")
        self.assertEqual(overlay.annotation_count, 1)
        overlay.grab()
        overlay.clear()

    def test_guide_overlay_rejects_offscreen_or_invalid(self) -> None:
        overlay = GuideOverlay()
        with self.assertRaises(ValueError):
            overlay.show_annotations(
                [{"type": "box", "left": 99999, "top": 99999, "right": 100000, "bottom": 100000}]
            )
        with self.assertRaises(ValueError):
            overlay.show_annotations([{"type": "unknown"}])
        self.assertFalse(overlay.isVisible())

    def test_virtual_keyboard_clicks_emit_text_and_specials(self) -> None:
        keyboard = VirtualKeyboardOverlay()
        texts: list[str] = []
        specials: list[str] = []
        keyboard.text_key.connect(texts.append)
        keyboard.special_key.connect(specials.append)

        keyboard._char_buttons["a"].click()
        self.assertEqual(texts, ["a"])
        self.assertIn("a", keyboard.preview_label.text())

        keyboard._shift_btn.setChecked(True)
        keyboard._char_buttons["b"].click()
        self.assertEqual(texts, ["a", "B"])
        self.assertFalse(keyboard._shift_btn.isChecked())

        keyboard._special_buttons["Space"].click()
        keyboard._special_buttons["Backspace"].click()
        keyboard._special_buttons["Enter"].click()
        self.assertEqual(specials, ["space", "backspace", "enter"])
        keyboard.close()

    def test_virtual_keyboard_flash_typing_shows_keys_and_hides(self) -> None:
        keyboard = VirtualKeyboardOverlay()
        keyboard.flash_typing({"action": "type", "text": "hi"})
        self.assertTrue(keyboard.isVisible())
        self.assertIn("JO is typing: hi", keyboard.preview_label.text())
        self.assertTrue(keyboard._char_buttons["h"].property("active"))
        self.assertTrue(keyboard._char_buttons["i"].property("active"))
        keyboard.flash_typing({"action": "hotkey", "keys": "ctrl+shift+s"})
        self.assertIn("JO pressed: ctrl+shift+s", keyboard.preview_label.text())
        self.assertTrue(keyboard._char_buttons["s"].property("active"))
        keyboard.flash_typing({"action": "press", "key": "enter"})
        self.assertTrue(keyboard._special_buttons["Enter"].property("active"))
        keyboard._pinned = False
        keyboard._on_hide_timeout()
        self.assertFalse(keyboard.isVisible())
        self.assertEqual(keyboard._char_buttons["s"].property("active"), False)

    def test_virtual_keyboard_pinning(self) -> None:
        keyboard = VirtualKeyboardOverlay()
        keyboard.set_pinned(True)
        self.assertTrue(keyboard.pinned)
        self.assertTrue(keyboard.isVisible())
        keyboard._on_hide_timeout()  # timer firing must not hide a pinned keyboard
        self.assertTrue(keyboard.isVisible())
        keyboard.set_pinned(False)
        self.assertFalse(keyboard.pinned)
        self.assertFalse(keyboard.isVisible())
        keyboard.close()


class NotchWiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.qt = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name)
        self.core = JOApp(
            str(self.root),
            config=Config(self.root / "config.json"),
            history_db_path=str(self.root / "h.db"),
        )
        self.capsule = FloatingBar(self.core)

    def tearDown(self) -> None:
        try:
            self.capsule.shutdown()
            self.capsule.close()
        finally:
            self.core.history.close()
            self.tmp.cleanup()

    def test_pill_exposes_live_and_keyboard_buttons(self) -> None:
        self.assertTrue(hasattr(self.capsule, "live_btn"))
        self.assertTrue(hasattr(self.capsule, "keyboard_btn"))
        self.assertTrue(self.capsule.live_btn.isCheckable())
        self.assertTrue(self.capsule.keyboard_btn.isCheckable())
        self.assertEqual(self.capsule.live_btn.accessibleName(), "Live screen sharing")
        self.assertEqual(self.capsule.keyboard_btn.accessibleName(), "Virtual keyboard")

    def test_live_button_starts_and_stops_sharing_indicator(self) -> None:
        state = {"running": False}

        def start(question=None, **kwargs):
            state["running"] = True
            return {"running": True, "sharing": True, "interval": 4}

        def stop():
            state["running"] = False
            return {"running": False, "captures": 2}

        with patch.object(self.core, "start_screen_monitor", side_effect=start) as start_mock, \
             patch.object(self.core, "stop_screen_monitor", side_effect=stop) as stop_mock, \
             patch.object(
                 self.core,
                 "screen_monitor_status",
                 side_effect=lambda: {"running": state["running"], "sharing": state["running"], "interval": 4},
             ):
            self.capsule.live_btn.setChecked(True)
            self.assertTrue(start_mock.called)
            self.assertTrue(self.capsule.live_btn.isChecked())
            self.assertIn("Sharing screen", self.capsule.status_text.text())
            self.assertIn("not continuous video", self.capsule.live_btn.toolTip())
            self.assertTrue(self.capsule._live_timer.isActive())

            self.capsule.live_btn.setChecked(False)
            self.assertTrue(stop_mock.called)
            self.assertFalse(self.capsule.live_btn.isChecked())
            self.assertNotIn("Sharing screen", self.capsule.status_text.text())
            self.assertFalse(self.capsule._live_timer.isActive())

    def test_live_button_unchecks_on_start_error(self) -> None:
        with patch.object(
            self.core,
            "start_screen_monitor",
            side_effect=RuntimeError("Screen access is disabled. Enable screen permission."),
        ):
            self.capsule.live_btn.setChecked(True)
        self.assertFalse(self.capsule.live_btn.isChecked())
        self.assertFalse(self.capsule._live_timer.isActive())

    def test_external_stop_updates_live_indicator(self) -> None:
        state = {"running": True}
        with patch.object(
            self.core,
            "screen_monitor_status",
            side_effect=lambda: {"running": state["running"], "sharing": state["running"], "interval": 4},
        ):
            self.capsule._refresh_live_indicator()
            self.assertTrue(self.capsule.live_btn.isChecked())
            self.assertTrue(self.capsule._live_timer.isActive())
            state["running"] = False  # e.g. "stop screen sharing" typed in chat or emergency STOP
            self.capsule._poll_screen_monitor()
            self.assertFalse(self.capsule.live_btn.isChecked())
            self.assertFalse(self.capsule._live_timer.isActive())

    def test_keyboard_button_pins_overlay_and_sends_keys(self) -> None:
        fake_input = _FakeInput()
        self.core.action_executor._desktop_input = fake_input
        self.capsule.keyboard_btn.setChecked(True)
        self.assertTrue(self.capsule.keyboard_overlay.pinned)
        self.assertTrue(self.capsule.keyboard_overlay.isVisible())

        self.capsule._on_virtual_key_text("q")
        self.capsule._on_virtual_key_text("Z")
        self.capsule._on_virtual_key_special("space")
        self.capsule._on_virtual_key_special("backspace")
        self.capsule._on_virtual_key_special("enter")
        self.assertEqual(
            fake_input.calls,
            [
                ("type_text", "q"),
                ("type_text", "Z"),
                ("press_key", "space"),
                ("press_key", "backspace"),
                ("press_key", "enter"),
            ],
        )

        self.capsule.keyboard_btn.setChecked(False)
        self.assertFalse(self.capsule.keyboard_overlay.pinned)
        self.assertFalse(self.capsule.keyboard_overlay.isVisible())

    def test_virtual_keyboard_input_failure_is_reported_not_raised(self) -> None:
        class BrokenInput:
            def type_text(self, text, **kwargs):
                raise RuntimeError("pynput unavailable")

        self.core.action_executor._desktop_input = BrokenInput()
        self.capsule._on_virtual_key_text("a")  # must not raise
        self.assertTrue(self.capsule._busy is False)

    def test_typing_actions_flash_virtual_keyboard(self) -> None:
        self.capsule._emit_input_event({"action": "type", "text": "hi"})
        self.qt.processEvents()
        self.assertTrue(self.capsule.keyboard_overlay.isVisible())
        self.assertIn("JO is typing: hi", self.capsule.keyboard_overlay.preview_label.text())

    def test_annotation_reply_draws_overlay_and_clear_removes_it(self) -> None:
        payload = [
            {"type": "arrow", "x1": 40, "y1": 40, "x2": 180, "y2": 120, "label": "here"},
            {"type": "box", "left": 60, "top": 60, "right": 150, "bottom": 110, "label": "Save"},
        ]
        self.capsule._on_request_finished("req-1", "__ANNOTATIONS__:" + json.dumps(payload))
        self.assertTrue(self.capsule.guide.isVisible())
        self.assertEqual(self.capsule.guide.annotation_count, 2)

        self.capsule._on_request_finished("req-2", "__ANNOTATIONS__:[]")
        self.assertFalse(self.capsule.guide.isVisible())
        self.assertEqual(self.capsule.guide.annotation_count, 0)

    def test_malformed_annotation_reply_does_not_crash(self) -> None:
        self.capsule._on_request_finished("req-1", "__ANNOTATIONS__:not json")
        self.assertFalse(self.capsule.guide.isVisible())
        self.assertFalse(self.capsule._busy)


if __name__ == "__main__":
    unittest.main()
