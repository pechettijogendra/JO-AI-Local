"""Phase 4 tests: visual grounding fallback for UIA-invisible controls."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from jo_ai.actions import ActionExecutor
from jo_ai.agent.task_control import TaskController
from jo_ai.tools.write_tool import WriteTool
from jo_ai.vision.capture import Frame
from jo_ai.vision.grounding import GroundedTarget, GroundingError, VisualGrounder


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

def make_frame(width=400, height=300, orig_w=800, orig_h=600, path="C:/tmp/shot.png") -> Frame:
    return Frame(
        path=path,
        sha256="0" * 64,
        width=width,
        height=height,
        original_width=orig_w,
        original_height=orig_h,
        bytes=1234,
        captured_at=0.0,
        mode="visual_ground",
        monitor=1,
        label="ground",
        resized=True,
    )


class FakeCapture:
    """ScreenCapture stand-in: fixed region + canned Frame."""

    def __init__(self, frame: Frame | None = None, region: dict | None = None) -> None:
        self.frame = frame or make_frame()
        self.region = region or {"left": 100, "top": 50, "width": 800, "height": 600}
        self.saved: list[dict] = []

    def monitor_rect(self, monitor: int = 1) -> dict:
        return {"left": 0, "top": 0, "width": 1920, "height": 1080}

    def grab(self, region: dict):
        return object()

    def save_image(self, image, *, mode, monitor, label, window_title=None) -> Frame:
        self.saved.append({"mode": mode, "label": label})
        return self.frame


class FakeModel:
    def __init__(self, reply: str = '{"found": true, "x": 10, "y": 10, "w": 40, "h": 20, "confidence": 0.8, "label": "Save"}') -> None:
        self.reply = reply
        self.calls: list[dict] = []
        self.supports_images_flag = True
        self.is_local_endpoint = True

    def supports_images(self) -> bool:
        return self.supports_images_flag

    def chat(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        return self.reply


def make_grounder(reply=None, *, enabled=True, frame=None, region=None, desktop=None):
    model = FakeModel(reply) if reply is not None else FakeModel()
    if frame is None:
        # build_user_content requires a real file on disk.
        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        tmp.write(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
        tmp.close()
        frame = make_frame(path=tmp.name)
    capture = FakeCapture(frame=frame, region=region)
    grounder = VisualGrounder(
        model_getter=lambda: model,
        capture_getter=lambda: capture,
        desktop_getter=lambda: desktop,
        enabled_getter=lambda: enabled,
    )
    return grounder, model, capture


class FakeDesktop:
    def __init__(self, window=None) -> None:
        self.window = window if window is not None else {
            "name": "FakeApp",
            "bounding_rect": {"left": 100, "top": 50, "right": 900, "bottom": 650},
        }
        self.clicks = 0

    def get_active_window(self):
        return self.window

    def get_element_bounds(self, runtime_id):
        return {"left": 0, "top": 0, "right": 20, "bottom": 20}

    def list_ui_elements(self, max_depth=3):
        return []

    def click_element(self, runtime_id):
        self.clicks += 1
        return False

    def type_text(self, runtime_id, text):
        return False

    def scroll_element(self, runtime_id, direction, amount=3):
        return False


class FakeInput:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def move_to(self, x, y, *, duration=0.0, should_stop=None):
        self.calls.append(("move_to", int(x), int(y)))
        return (int(x), int(y))

    def click(self, x=None, y=None, *, button="left", clicks=1, duration=0.0, should_stop=None):
        self.calls.append(("click", x, y, button, clicks))
        return (x, y)

    def type_text(self, text, *, interval=0.01, should_stop=None):
        self.calls.append(("type_text", text))
        return len(text)

    def scroll(self, amount, *, x=None, y=None, should_stop=None):
        self.calls.append(("scroll", amount, x, y))
        return (x, y)


def make_executor(**kwargs) -> ActionExecutor:
    ws = Path(tempfile.mkdtemp()) / "ws"
    ws.mkdir()
    executor = ActionExecutor(
        WriteTool(str(ws)),
        None,
        desktop=kwargs.pop("desktop", FakeDesktop()),
        approval_callback=lambda preview: True,
        task_controller=TaskController(pause_on_user_input=False),
        desktop_input=kwargs.pop("desktop_input", FakeInput()),
        **kwargs,
    )
    return executor


# ---------------------------------------------------------------------------
# VisualGrounder unit tests
# ---------------------------------------------------------------------------

class GrounderTests(unittest.TestCase):
    def test_locate_maps_box_to_screen_coordinates(self) -> None:
        # Active window region: left=100, top=50, 800x600.
        # Frame is half-size (400x300) -> scale 2x.
        # VLM box x=10,y=10,w=40,h=20 in resized px -> screen:
        # left=100+20=120, top=50+20=70, right=100+100=200, bottom=50+60=110.
        grounder, model, _ = make_grounder(
            '{"found": true, "x": 10, "y": 10, "w": 40, "h": 20, '
            '"confidence": 0.8, "label": "Save button"}',
            desktop=FakeDesktop(),
        )
        target = grounder.locate("Save button")
        self.assertTrue(target.found)
        self.assertEqual((target.left, target.top, target.right, target.bottom), (120, 70, 200, 110))
        self.assertEqual(target.center, (160, 90))
        self.assertEqual(target.label, "Save button")
        self.assertAlmostEqual(target.confidence, 0.8)
        self.assertIn("not verified", target.note)
        # The model received the screenshot path as an image part.
        self.assertEqual(len(model.calls), 1)
        content = model.calls[0]["messages"][0]["content"]
        self.assertIsInstance(content, list)
        self.assertTrue(any(p.get("type") == "image_url" for p in content))

    def test_locate_without_window_uses_monitor(self) -> None:
        grounder, _, capture = make_grounder(
            '{"found": true, "x": 0, "y": 0, "w": 100, "h": 50, "confidence": 0.9}',
            desktop=FakeDesktop(window=None),
        )
        # FakeDesktop.get_active_window returns None -> monitor fallback.
        desktop = FakeDesktop(window=None)
        grounder2, _, _ = make_grounder(
            '{"found": true, "x": 0, "y": 0, "w": 100, "h": 50, "confidence": 0.9}',
            desktop=desktop,
        )
        # get_active_window returns None -> falls to monitor_rect path.
        desktop.get_active_window = lambda: None
        target = grounder2.locate("anything")
        self.assertTrue(target.found)

    def test_locate_not_found_raises(self) -> None:
        grounder, _, _ = make_grounder('{"found": false}')
        with self.assertRaises(GroundingError):
            grounder.locate("nonexistent widget")

    def test_locate_garbage_reply_raises(self) -> None:
        grounder, _, _ = make_grounder("I cannot help with that.")
        with self.assertRaises(GroundingError):
            grounder.locate("button")

    def test_locate_low_confidence_raises(self) -> None:
        grounder, _, _ = make_grounder(
            '{"found": true, "x": 10, "y": 10, "w": 40, "h": 20, "confidence": 0.1}'
        )
        with self.assertRaises(GroundingError):
            grounder.locate("maybe button")

    def test_locate_degenerate_box_raises(self) -> None:
        grounder, _, _ = make_grounder(
            '{"found": true, "x": 10, "y": 10, "w": 2, "h": 20, "confidence": 0.9}'
        )
        with self.assertRaises(GroundingError):
            grounder.locate("tiny")

    def test_locate_empty_description_raises(self) -> None:
        grounder, _, _ = make_grounder()
        with self.assertRaises(GroundingError):
            grounder.locate("   ")

    def test_available_gates(self) -> None:
        grounder, model, _ = make_grounder()
        ok, _ = grounder.available()
        self.assertTrue(ok)

        grounder, _, _ = make_grounder(enabled=False)
        ok, reason = grounder.available()
        self.assertFalse(ok)
        self.assertIn("disabled", reason)

        model.supports_images_flag = False
        grounder, model, _ = make_grounder()
        model.supports_images_flag = False
        ok, reason = grounder.available()
        self.assertFalse(ok)
        self.assertIn("vision model", reason)

        grounder, model, _ = make_grounder()
        model.is_local_endpoint = False
        ok, reason = grounder.available()
        self.assertFalse(ok)
        self.assertIn("local", reason)

        grounder = VisualGrounder(
            model_getter=lambda: None,
            capture_getter=lambda: FakeCapture(),
        )
        ok, reason = grounder.available()
        self.assertFalse(ok)
        self.assertIn("no model", reason)


# ---------------------------------------------------------------------------
# ActionExecutor integration
# ---------------------------------------------------------------------------

class ExecutorGroundingTests(unittest.TestCase):
    def test_locate_element_returns_guide_protocol(self) -> None:
        grounder, _, _ = make_grounder(
            '{"found": true, "x": 10, "y": 10, "w": 40, "h": 20, '
            '"confidence": 0.8, "label": "Save"}',
            desktop=FakeDesktop(),
        )
        executor = make_executor(desktop=FakeDesktop())
        executor.visual_grounder = grounder
        result = executor.execute({"tool": "locate_element", "args": {"name": "Save"}})
        self.assertTrue(result.startswith("__GUIDE__:"), result)
        # 120,70,200,110 per coordinate mapping above.
        self.assertIn("120,70,200,110", result)

    def test_locate_element_requires_name(self) -> None:
        executor = make_executor()
        executor.visual_grounder = make_grounder()[0]
        result = executor.execute({"tool": "locate_element", "args": {}})
        self.assertIn("requires 'name'", result)

    def test_locate_element_without_grounder_fails_cleanly(self) -> None:
        executor = make_executor()
        self.assertIsNone(executor.visual_grounder)
        result = executor.execute({"tool": "locate_element", "args": {"name": "Save"}})
        self.assertIn("not available", result)

    def test_click_element_falls_back_to_visual_grounding(self) -> None:
        grounder, _, _ = make_grounder(
            '{"found": true, "x": 10, "y": 10, "w": 40, "h": 20, '
            '"confidence": 0.8, "label": "Save button"}',
            desktop=FakeDesktop(),
        )
        desktop_input = FakeInput()
        executor = make_executor(desktop=FakeDesktop(), desktop_input=desktop_input)
        executor.visual_grounder = grounder
        # UIA path fails (FakeDesktop.click_element -> False), name triggers fallback.
        result = executor.execute(
            {"tool": "click_element", "args": {"runtime_id": [1, 2], "name": "Save button"}}
        )
        self.assertIn("Clicked 'Save button'", result)
        self.assertIn("located visually", result)
        # Pointer moved to the grounded center (160, 90) then clicked there.
        click_calls = [c for c in desktop_input.calls if c[0] == "click"]
        self.assertTrue(click_calls)
        self.assertEqual((click_calls[-1][1], click_calls[-1][2]), (160, 90))

    def test_type_text_falls_back_to_visual_grounding(self) -> None:
        grounder, _, _ = make_grounder(
            '{"found": true, "x": 10, "y": 10, "w": 40, "h": 20, '
            '"confidence": 0.8, "label": "Search box"}',
            desktop=FakeDesktop(),
        )
        desktop_input = FakeInput()
        executor = make_executor(desktop=FakeDesktop(), desktop_input=desktop_input)
        executor.visual_grounder = grounder
        result = executor.execute(
            {"tool": "type_text", "args": {"name": "Search box", "text": "hi"}}
        )
        self.assertIn("Typed 2 characters", result)
        self.assertIn("Search box", result)
        type_calls = [c for c in desktop_input.calls if c[0] == "type_text"]
        self.assertEqual(type_calls[-1][1], "hi")

    def test_scroll_element_falls_back_to_visual_grounding(self) -> None:
        grounder, _, _ = make_grounder(
            '{"found": true, "x": 10, "y": 10, "w": 40, "h": 20, '
            '"confidence": 0.8, "label": "Feed"}',
            desktop=FakeDesktop(),
        )
        desktop_input = FakeInput()
        executor = make_executor(desktop=FakeDesktop(), desktop_input=desktop_input)
        executor.visual_grounder = grounder
        result = executor.execute(
            {"tool": "scroll_element", "args": {"name": "Feed", "direction": "down", "amount": 3}}
        )
        self.assertIn("Scrolled down", result)
        scroll_calls = [c for c in desktop_input.calls if c[0] == "scroll"]
        self.assertEqual(scroll_calls[-1][1], -360)  # down = negative wheel
        self.assertEqual((scroll_calls[-1][2], scroll_calls[-1][3]), (160, 90))

    def test_highlight_element_falls_back_to_visual_grounding(self) -> None:
        grounder, _, _ = make_grounder(
            '{"found": true, "x": 10, "y": 10, "w": 40, "h": 20, '
            '"confidence": 0.8, "label": "Save"}',
            desktop=FakeDesktop(),
        )
        executor = make_executor(desktop=FakeDesktop())
        executor.visual_grounder = grounder
        # UIA sees no elements -> visual grounding supplies the guide box.
        result = executor.execute({"tool": "highlight_element", "args": {"name": "Save"}})
        self.assertTrue(result.startswith("__GUIDE__:"), result)
        self.assertIn("120,70,200,110", result)
        self.assertIn("visual", result)

    def test_visual_fallback_without_grounder_reports_error(self) -> None:
        executor = make_executor()
        result = executor.execute(
            {"tool": "click_element", "args": {"name": "Save"}}
        )
        self.assertIn("not available", result)


if __name__ == "__main__":
    unittest.main()
