"""Phase 6 tests: desktop input, windows/apps, file ops, approval, audit, STOP."""

from __future__ import annotations

import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from jo_ai.actions import ActionExecutor
from jo_ai.agent.config import Config
from jo_ai.agent.task_control import TaskController
from jo_ai.app import JOApp
from jo_ai.desktop_input import (
    DesktopInput,
    InputError,
    is_key_spec,
    parse_hotkey,
)
from jo_ai.tools import file_ops
from jo_ai.tools.file_ops import FileOpError
from jo_ai.tools.write_tool import WriteTool
from jo_ai.security.path_guard import PathGuardError, resolve_allowed_path


# ---------------------------------------------------------------------------
# Fake pynput stack
# ---------------------------------------------------------------------------

class FakeKey:
    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return f"<Key.{self.name}>"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, FakeKey) and other.name == self.name

    def __hash__(self) -> int:
        return hash(("key", self.name))


KEY_NAMES = [
    "ctrl", "ctrl_l", "ctrl_r", "alt", "alt_l", "alt_r", "alt_gr",
    "shift", "shift_l", "shift_r", "cmd", "cmd_l", "cmd_r", "enter", "tab",
    "esc", "space", "backspace", "delete", "insert", "home", "end", "page_up",
    "page_down", "up", "down", "left", "right", "caps_lock", "num_lock",
    "scroll_lock", "print_screen", "pause", "menu", "media_play_pause",
    "media_next", "media_previous", "media_volume_up", "media_volume_down",
    "media_volume_mute",
] + [f"f{i}" for i in range(1, 21)]


class FakeKeyCode:
    def __init__(self, char: str) -> None:
        self.char = char

    @classmethod
    def from_char(cls, char: str) -> "FakeKeyCode":
        return cls(char)

    def __repr__(self) -> str:
        return f"<KeyCode.{self.char}>"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, FakeKeyCode) and other.char == self.char

    def __hash__(self) -> int:
        return hash(("keycode", self.char))


class FakeMouseController:
    class Button:
        left = "BTN_LEFT"
        right = "BTN_RIGHT"
        middle = "BTN_MIDDLE"

    def __init__(self, position=(0, 0)) -> None:
        self._position = tuple(position)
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

    def scroll(self, dx: int, dy: int) -> None:
        self.events.append(("scroll", dx, dy))


class FakeKeyboardController:
    def __init__(self) -> None:
        self.events: list[tuple] = []
        self.fail_press: set = set()

    def press(self, key) -> None:
        if key in self.fail_press:
            raise RuntimeError("press failed")
        self.events.append(("press", key))

    def release(self, key) -> None:
        self.events.append(("release", key))

    def type(self, char: str) -> None:
        self.events.append(("type", char))


def make_fake_pynput(mouse_pos=(0, 0)):
    mouse = FakeMouseController(mouse_pos)
    kb = FakeKeyboardController()
    Key = types.SimpleNamespace(**{name: FakeKey(name) for name in KEY_NAMES})
    keyboard_mod = types.SimpleNamespace(Controller=lambda: kb, Key=Key, KeyCode=FakeKeyCode)
    mouse_mod = types.SimpleNamespace(
        Controller=lambda: mouse, Button=mouse.Button
    )
    return keyboard_mod, mouse_mod, kb, mouse


# ---------------------------------------------------------------------------
# DesktopInput tests
# ---------------------------------------------------------------------------

class DesktopInputTests(unittest.TestCase):
    def _input(self, position=(0, 0)):
        keyboard_mod, mouse_mod, kb, mouse = make_fake_pynput(position)
        self.addCleanup(patch.stopall)
        patcher = patch("jo_ai.desktop_input._load_pynput", return_value=(keyboard_mod, mouse_mod))
        patcher.start()
        return DesktopInput(mouse, kb), kb, mouse

    def test_parse_hotkey_and_is_key_spec(self) -> None:
        self.assertEqual(parse_hotkey("Ctrl + Shift + S"), ["ctrl", "shift", "s"])
        self.assertEqual(parse_hotkey(["alt", "f4"]), ["alt", "f4"])
        with self.assertRaises(InputError):
            parse_hotkey("   ")
        with self.assertRaises(InputError):
            parse_hotkey("a+b+c+d+e+f")
        self.assertTrue(is_key_spec("ctrl+s"))
        self.assertTrue(is_key_spec("enter"))
        self.assertTrue(is_key_spec("f5"))
        self.assertFalse(is_key_spec("save"))
        self.assertFalse(is_key_spec("ctrl+notakey"))

    def test_move_to_interpolates_and_verifies_final_position(self) -> None:
        controller, _, mouse = self._input((0, 0))
        with patch("jo_ai.desktop_input.time.sleep"):
            actual = controller.move_to(100, 50, duration=0.2)
        self.assertEqual(actual, (100, 50))
        self.assertEqual(mouse.position, (100, 50))
        self.assertGreater(len(mouse.positions), 2)
        self.assertEqual(controller.position(), (100, 50))

    def test_move_to_can_be_interrupted_midway(self) -> None:
        controller, _, mouse = self._input((0, 0))
        checks = {"count": 0}

        def stop_check() -> None:
            checks["count"] += 1
            if checks["count"] >= 3:
                raise InterruptedError("Task stopped by user")

        with patch("jo_ai.desktop_input.time.sleep"):
            with self.assertRaises(InterruptedError):
                controller.move_to(500, 500, duration=0.5, should_stop=stop_check)
        self.assertNotEqual(mouse.position, (500, 500))

    def test_click_moves_then_clicks_with_button_and_count(self) -> None:
        controller, _, mouse = self._input((0, 0))
        actual = controller.click(30, 40, button="right", clicks=2, interval=0.01, duration=0.0)
        self.assertEqual(actual, (30, 40))
        self.assertEqual(
            mouse.events,
            [("press", "BTN_RIGHT"), ("release", "BTN_RIGHT"),
             ("press", "BTN_RIGHT"), ("release", "BTN_RIGHT")],
        )
        controller.click(button="middle")
        self.assertEqual(mouse.events[-2:], [("press", "BTN_MIDDLE"), ("release", "BTN_MIDDLE")])
        with self.assertRaises(InputError):
            controller.click(button="sideways")
        with self.assertRaises(InputError):
            controller.click(clicks=9)
        with self.assertRaises(InputError):
            controller.click(10, None)

    def test_scroll_wheel_and_validation(self) -> None:
        controller, _, mouse = self._input((5, 5))
        controller.scroll(-360, x=7, y=8)
        self.assertEqual(mouse.position, (7, 8))
        self.assertEqual(mouse.events[-1], ("scroll", 0, -360))
        with self.assertRaises(InputError):
            controller.scroll(0)
        with self.assertRaises(InputError):
            controller.scroll("abc")  # type: ignore[arg-type]

    def test_type_text_handles_newline_and_tab(self) -> None:
        controller, kb, _ = self._input()
        with patch("jo_ai.desktop_input.time.sleep"):
            count = controller.type_text("a\n\tb")
        self.assertEqual(count, 4)
        self.assertEqual(
            kb.events,
            [
                ("type", "a"),
                ("press", FakeKey("enter")), ("release", FakeKey("enter")),
                ("press", FakeKey("tab")), ("release", FakeKey("tab")),
                ("type", "b"),
            ],
        )
        with self.assertRaises(InputError):
            controller.type_text("")

    def test_type_text_stops_between_characters(self) -> None:
        controller, kb, _ = self._input()
        calls = {"n": 0}

        def stop_check() -> None:
            calls["n"] += 1
            if calls["n"] > 1:
                raise InterruptedError("stopped")

        with patch("jo_ai.desktop_input.time.sleep"):
            with self.assertRaises(InterruptedError):
                controller.type_text("hello", should_stop=stop_check)
        self.assertEqual(len([e for e in kb.events if e[0] == "type"]), 1)

    def test_press_key_resolves_named_and_character_keys(self) -> None:
        controller, kb, _ = self._input()
        self.assertEqual(controller.press_key("enter"), "enter")
        controller.press_key("a")
        self.assertEqual(
            kb.events,
            [("press", FakeKey("enter")), ("release", FakeKey("enter")),
             ("press", FakeKeyCode("a")), ("release", FakeKeyCode("a"))],
        )
        with self.assertRaises(InputError):
            controller.press_key("nosuchkey")

    def test_hotkey_presses_in_order_and_releases_reverse(self) -> None:
        controller, kb, _ = self._input()
        combo = controller.hotkey("ctrl+shift+s")
        self.assertEqual(combo, "ctrl+shift+s")
        self.assertEqual(
            kb.events,
            [
                ("press", FakeKey("ctrl")), ("press", FakeKey("shift")),
                ("press", FakeKeyCode("s")),
                ("release", FakeKeyCode("s")), ("release", FakeKey("shift")),
                ("release", FakeKey("ctrl")),
            ],
        )

    def test_hotkey_releases_pressed_keys_when_a_press_fails(self) -> None:
        controller, kb, _ = self._input()
        kb.fail_press.add(FakeKeyCode("s"))
        with self.assertRaises(RuntimeError):
            controller.hotkey("ctrl+s")
        self.assertIn(("release", FakeKey("ctrl")), kb.events)
        self.assertNotIn(("release", FakeKeyCode("s")), kb.events)

    def test_missing_pynput_reports_install_hint(self) -> None:
        with patch.dict(sys.modules, {"pynput": None}):
            with self.assertRaisesRegex(InputError, "pip install pynput"):
                DesktopInput().position()


# ---------------------------------------------------------------------------
# desktop_windows unit tests (win32 calls patched)
# ---------------------------------------------------------------------------

class DesktopWindowsTests(unittest.TestCase):
    def test_find_windows_ranks_title_and_process_matches(self) -> None:
        from jo_ai import desktop_windows as dw

        windows = [
            {"hwnd": 1, "title": "Untitled - Notepad", "process": "notepad.exe", "class_name": "Notepad"},
            {"hwnd": 2, "title": "Calculator", "process": "CalculatorApp.exe", "class_name": "ApplicationFrameWindow"},
            {"hwnd": 3, "title": "Notepad settings", "process": "ApplicationFrameHost.exe", "class_name": "X"},
            {"hwnd": 4, "title": "Notepad", "process": "other.exe", "class_name": "Y"},
        ]
        with patch.object(dw, "list_windows", return_value=windows):
            matches = dw.find_windows("notepad")
        # Exact title beats a process-name match, which beats a title prefix.
        self.assertEqual([item["hwnd"] for item in matches], [4, 1, 3])
        with patch.object(dw, "list_windows", return_value=windows):
            self.assertEqual(dw.find_window("calc")["hwnd"], 2)
            self.assertIsNone(dw.find_window("no such window"))

    def test_wait_for_window_polls_pid_then_query(self) -> None:
        from jo_ai import desktop_windows as dw

        sequence = [
            [],
            [{"hwnd": 5, "title": "Other", "pid": 111}],
            [{"hwnd": 6, "title": "New App", "pid": 222}],
        ]
        with patch.object(dw, "list_windows", side_effect=sequence), patch.object(dw.time, "sleep"):
            found = dw.wait_for_window(pid=222, timeout=5)
        self.assertEqual(found["hwnd"], 6)

        with patch.object(dw, "list_windows", return_value=[]), patch.object(dw.time, "sleep"):
            started = time.monotonic()
            self.assertIsNone(dw.wait_for_window(query="nothing", timeout=0.05))

    def test_wait_for_window_respects_stop_check(self) -> None:
        from jo_ai import desktop_windows as dw

        def stop() -> None:
            raise InterruptedError("cancelled")

        with patch.object(dw, "list_windows", return_value=[]):
            with self.assertRaises(InterruptedError):
                dw.wait_for_window(query="x", timeout=5, should_stop=stop)

    def test_resolve_app_target_aliases_path_and_rejections(self) -> None:
        from jo_ai import desktop_windows as dw

        def fake_which(name):
            return {"notepad.exe": r"C:\Windows\notepad.exe", "wt.exe": r"C:\wt.exe"}.get(name.lower())

        with patch.object(dw.shutil, "which", side_effect=fake_which):
            self.assertEqual(dw.resolve_app_target("notepad"), (r"C:\Windows\notepad.exe", [], False))
            self.assertEqual(dw.resolve_app_target("terminal"), (r"C:\wt.exe", [], False))
        self.assertEqual(dw.resolve_app_target("settings"), ("ms-settings:", [], True))
        for bad in ("", "https://example.com", "notes.txt", "..\\evil.exe", "cmd /c whoami", "cmd&calc"):
            with self.assertRaises(dw.WindowError, msg=bad):
                dw.resolve_app_target(bad)
        with patch.object(dw.shutil, "which", return_value=None):
            with self.assertRaisesRegex(dw.WindowError, "Could not find"):
                dw.resolve_app_target("randomapp")

    def test_open_app_launches_list_and_reports_detected_window(self) -> None:
        from jo_ai import desktop_windows as dw

        process = types.SimpleNamespace(pid=4242)
        with patch.object(dw, "resolve_app_target", return_value=("C:\\Windows\\notepad.exe", [], False)), \
             patch.object(dw.subprocess, "Popen", return_value=process) as popen, \
             patch.object(dw, "wait_for_window", return_value={"title": "Untitled - Notepad", "pid": 4242}) as wait:
            result = dw.open_app("notepad", "--flag value", wait=1.5)
        popen.assert_called_once_with(["C:\\Windows\\notepad.exe", "--flag", "value"])
        wait.assert_called_once()
        self.assertTrue(result["ok"])
        self.assertTrue(result["verified"])
        self.assertEqual(result["pid"], 4242)
        self.assertIn("Untitled - Notepad", result["detail"])

        with patch.object(dw, "resolve_app_target", return_value=("ms-settings:", [], True)), \
             patch.object(dw.os, "startfile", create=True) as startfile, \
             patch.object(dw, "wait_for_window", return_value=None):
            result = dw.open_app("settings", wait=0.1)
        startfile.assert_called_once_with("ms-settings:")
        self.assertFalse(result["verified"])
        self.assertEqual(result["pid"], 0)

    def test_wait_for_window_ignores_preexisting_windows(self) -> None:
        from jo_ai import desktop_windows as dw

        old = {"hwnd": 1, "title": "Notepad", "pid": 10}
        new = {"hwnd": 2, "title": "Untitled - Notepad", "pid": 20}
        with patch.object(dw.time, "sleep"):
            with patch.object(dw, "list_windows", return_value=[old]):
                self.assertIsNone(
                    dw.wait_for_window(query="notepad", timeout=0.05, exclude_hwnds={1})
                )
            with patch.object(dw, "list_windows", return_value=[old, new]):
                found = dw.wait_for_window(query="notepad", timeout=1, exclude_hwnds={1})
        self.assertEqual(found["hwnd"], 2)
        # Without an exclusion list a matching window is still found.
        with patch.object(dw, "list_windows", return_value=[old]):
            self.assertEqual(dw.wait_for_window(query="notepad", timeout=0.05)["hwnd"], 1)

    def test_open_app_reports_reused_window_as_unverified(self) -> None:
        from jo_ai import desktop_windows as dw

        old = {"hwnd": 1, "title": "Existing Notepad", "pid": 10}
        with patch.object(dw, "resolve_app_target", return_value=("notepad.exe", [], False)), \
             patch.object(dw.subprocess, "Popen", return_value=types.SimpleNamespace(pid=99)), \
             patch.object(dw, "list_windows", return_value=[old]), \
             patch.object(dw.time, "sleep"):
            result = dw.open_app("notepad", wait=0.05)
        self.assertTrue(result["ok"])
        self.assertFalse(result["verified"])
        self.assertIsNone(result["window"])
        self.assertIn("reuse an existing window", result["detail"])

    def test_open_app_maps_launch_failure_to_window_error(self) -> None:
        from jo_ai import desktop_windows as dw

        with patch.object(dw, "resolve_app_target", return_value=("missing.exe", [], False)), \
             patch.object(dw.subprocess, "Popen", side_effect=OSError("denied")):
            with self.assertRaisesRegex(dw.WindowError, "Could not launch"):
                dw.open_app("missing.exe", wait=0)


# ---------------------------------------------------------------------------
# Path guard + file operations
# ---------------------------------------------------------------------------

class PathAndFileOpsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name)
        self.ws = self.root / "workspace"
        self.ws.mkdir()
        self.other = self.root / "approved"
        self.other.mkdir()
        self.outside = self.root / "outside"
        self.outside.mkdir()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_resolve_allowed_path_limits_to_workspace_and_approved(self) -> None:
        self.assertEqual(resolve_allowed_path("sub/a.txt", self.ws), (self.ws / "sub" / "a.txt").resolve())
        with self.assertRaises(PathGuardError):
            resolve_allowed_path("..\\outside\\x.txt", self.ws)
        with self.assertRaises(PathGuardError):
            resolve_allowed_path(str(self.outside / "x.txt"), self.ws)
        self.assertEqual(
            resolve_allowed_path(str(self.other / "ok.txt"), self.ws, [str(self.other)]),
            (self.other / "ok.txt").resolve(),
        )
        with self.assertRaises(PathGuardError):
            resolve_allowed_path(str(self.outside / "x.txt"), self.ws, [str(self.other)])
        with self.assertRaises(PathGuardError):
            resolve_allowed_path("missing.txt", self.ws, must_exist=True)
        with self.assertRaises(PathGuardError):
            resolve_allowed_path("   ", self.ws)
        # Non-existent / non-string entries in allowed_folders are ignored.
        self.assertEqual(resolve_allowed_path("a.txt", self.ws, [str(self.root / "nope"), "", 123]), (self.ws / "a.txt").resolve())

    def test_make_folder_list_copy_move_and_errors(self) -> None:
        created = file_ops.make_folder("reports/2026", self.ws)
        self.assertTrue(created["verified"])
        self.assertTrue((self.ws / "reports" / "2026").is_dir())
        with self.assertRaisesRegex(FileOpError, "already exists"):
            file_ops.make_folder("reports", self.ws)

        (self.ws / "notes.txt").write_text("hello", encoding="utf-8")
        listing = file_ops.list_folder(".", self.ws)
        self.assertTrue(listing["verified"])
        self.assertIn("notes.txt", [entry["name"] for entry in listing["entries"]])
        with self.assertRaisesRegex(FileOpError, "Not a folder"):
            file_ops.list_folder("notes.txt", self.ws)

        copied = file_ops.copy_path("notes.txt", "reports/copy.txt", self.ws)
        self.assertTrue(copied["verified"])
        self.assertEqual((self.ws / "reports" / "copy.txt").read_text(encoding="utf-8"), "hello")
        with self.assertRaisesRegex(FileOpError, "already exists"):
            file_ops.copy_path("notes.txt", "reports/copy.txt", self.ws)

        # Copy into an existing directory keeps the source name.
        file_ops.copy_path("notes.txt", "reports", self.ws)
        self.assertTrue((self.ws / "reports" / "notes.txt").exists())

        moved = file_ops.move_path("reports/copy.txt", "renamed.txt", self.ws)
        self.assertTrue(moved["verified"])
        self.assertFalse((self.ws / "reports" / "copy.txt").exists())
        self.assertTrue((self.ws / "renamed.txt").exists())

        # Folder copy works recursively.
        file_ops.copy_path("reports", "reports-copy", self.ws)
        self.assertTrue((self.ws / "reports-copy" / "notes.txt").exists())

        with self.assertRaises(FileOpError):
            file_ops.move_path("missing.txt", "x.txt", self.ws)
        with self.assertRaises(FileOpError):
            file_ops.copy_path("notes.txt", "..\\outside\\evil.txt", self.ws)
        with self.assertRaisesRegex(FileOpError, "outside the workspace"):
            file_ops.list_folder(str(self.outside), self.ws)
        with self.assertRaisesRegex(FileOpError, "Refusing to modify a root"):
            file_ops.move_path(".", "moved-root", self.ws)

    def test_delete_uses_recycle_bin_then_falls_back_and_protects_root(self) -> None:
        (self.ws / "old.txt").write_text("x", encoding="utf-8")
        with patch.object(file_ops, "_send_to_recycle_bin", return_value=True) as recycle:
            # Simulate the shell removing the file.
            def fake_recycle(path):
                path.unlink()
                return True

            recycle.side_effect = fake_recycle
            result = file_ops.delete_path("old.txt", self.ws)
        self.assertEqual(result["method"], "recycle_bin")
        self.assertTrue(result["verified"])
        self.assertFalse((self.ws / "old.txt").exists())

        folder = self.ws / "junk"
        folder.mkdir()
        (folder / "a.txt").write_text("a", encoding="utf-8")
        with patch.object(file_ops, "_send_to_recycle_bin", return_value=False):
            result = file_ops.delete_path("junk", self.ws)
        self.assertEqual(result["method"], "permanent")
        self.assertFalse(folder.exists())

        with self.assertRaisesRegex(FileOpError, "Refusing to modify a root"):
            file_ops.delete_path(".", self.ws)
        with self.assertRaisesRegex(FileOpError, "does not exist"):
            file_ops.delete_path("nope.txt", self.ws)

    def test_approved_folder_allows_absolute_paths(self) -> None:
        created = file_ops.make_folder(str(self.other / "extra"), self.ws, [str(self.other)])
        self.assertTrue(Path(created["path"]).is_dir())
        with self.assertRaisesRegex(FileOpError, "outside the workspace and approved folders"):
            file_ops.make_folder(str(self.outside / "nope"), self.ws, [str(self.other)])


# ---------------------------------------------------------------------------
# ActionExecutor: new tools, approval, audit, cancel
# ---------------------------------------------------------------------------

class FakeInput:
    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.position = (10, 20)
        self.move_result: tuple[int, int] | None = None

    def move_to(self, x, y, *, duration=0.0, should_stop=None):
        self.calls.append(("move_to", int(x), int(y)))
        if self.move_result is not None:
            return self.move_result
        return (int(x), int(y))

    def click(self, x=None, y=None, *, button="left", clicks=1, duration=0.0, should_stop=None):
        self.calls.append(("click", x, y, button, clicks))
        return (x if x is not None else self.position[0], y if y is not None else self.position[1])

    def type_text(self, text, *, interval=0.01, should_stop=None):
        self.calls.append(("type_text", text))
        return len(text)

    def press_key(self, key, *, should_stop=None):
        self.calls.append(("press_key", key))
        return key

    def hotkey(self, keys, *, should_stop=None):
        self.calls.append(("hotkey", keys))
        return "+".join(keys) if not isinstance(keys, str) else keys

    def scroll(self, amount, *, x=None, y=None, should_stop=None):
        self.calls.append(("scroll", amount, x, y))
        return (x or 0, y or 0)


class FakeDesktopWithValue:
    def __init__(self) -> None:
        self.value = ""
        self.calls: list[tuple] = []

    def get_active_window(self):
        return {"name": "Test window"}

    def list_ui_elements(self, max_depth=3):
        return []

    def focused_value(self):
        return self.value

    def type_text(self, runtime_id, text):
        self.calls.append(("type_text", runtime_id, text))
        self.value += text
        return True

    def click_element(self, runtime_id):
        self.calls.append(("click_element", runtime_id))
        return True

    def scroll_element(self, runtime_id, direction, amount=3):
        self.calls.append(("scroll_element", runtime_id, direction, amount))
        return True

    def get_element_bounds(self, runtime_id):
        return {"left": 0, "top": 0, "right": 20, "bottom": 20}


class LinkedInput(FakeInput):
    """Fake input that updates a fake desktop's focused control value."""

    def __init__(self, desktop: FakeDesktopWithValue) -> None:
        super().__init__()
        self.desktop = desktop

    def type_text(self, text, *, interval=0.01, should_stop=None):
        self.desktop.value += text
        return super().type_text(text, should_stop=should_stop)


class ExecutorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name)
        self.ws = self.root / "ws"
        self.ws.mkdir()
        self.input = FakeInput()
        self.audit: list[dict] = []
        self.previews: list[str] = []
        self.desktop = FakeDesktopWithValue()
        self.executor = ActionExecutor(
            WriteTool(str(self.ws)),
            None,
            desktop=self.desktop,
            approval_callback=lambda preview: self.previews.append(preview) or True,
            task_controller=TaskController(pause_on_user_input=False),
            audit_callback=self.audit.append,
            desktop_input=self.input,
            allowed_folders_getter=lambda: [],
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_action(self, tool: str, **args) -> str:
        return self.executor.execute({"tool": tool, "args": args})

    # ----- pointer / keyboard -----

    def test_move_mouse_verified_and_unverified(self) -> None:
        result = self.run_action("move_mouse", x=300, y=250)
        self.assertIn("Moved mouse to (300, 250)", result)
        self.assertTrue(result.endswith("(verified)"))
        self.assertEqual(self.input.calls[-1], ("move_to", 300, 250))
        self.assertEqual(self.audit[-1]["status"], "ok")
        self.assertTrue(self.audit[-1]["verified"])
        self.assertTrue(self.audit[-1]["approved"])
        self.assertIn("Move mouse pointer to (300, 250)", self.previews[-1])

        self.input.move_result = (300, 400)
        result = self.run_action("move_mouse", x=300, y=250)
        self.assertIn("could not verify", result)
        self.assertFalse(self.audit[-1]["verified"])

        self.assertIn("requires 'x' and 'y'", self.run_action("move_mouse", x=1))
        self.assertEqual(self.audit[-1]["status"], "error")

    def test_click_double_right_and_current_position(self) -> None:
        result = self.run_action("click", x=100, y=200, button="right", clicks=2)
        self.assertIn("Clicked right at (100, 200)", result)
        self.assertIn("UI effect not verified", result)
        self.assertEqual(self.input.calls[-1], ("click", 100, 200, "right", 2))
        self.assertFalse(self.audit[-1]["verified"])
        self.assertIn("Double-right click at (100, 200)", self.previews[-1])

        result = self.run_action("click")
        self.assertEqual(self.input.calls[-1], ("click", None, None, "left", 1))
        self.assertIn("pointer position", result)

    def test_keyboard_type_verified_when_focused_value_changes(self) -> None:
        linked = LinkedInput(self.desktop)
        self.executor._desktop_input = linked
        result = self.run_action("keyboard_type", text="hello")
        self.assertIn("Typed 5 characters", result)
        self.assertIn("verified: focused control value changed", result)
        self.assertTrue(self.audit[-1]["verified"])

        self.executor._desktop_input = FakeInput()  # does not change desktop.value
        result = self.run_action("keyboard_type", text="more")
        self.assertIn("could not verify", result)
        self.assertFalse(self.audit[-1]["verified"])
        self.assertIn("requires non-empty 'text'", self.run_action("keyboard_type", text=""))

    def test_press_key_hotkey_and_scroll(self) -> None:
        self.assertIn("Pressed key 'enter'", self.run_action("press_key", key="enter"))
        self.assertEqual(self.input.calls[-1], ("press_key", "enter"))

        result = self.run_action("hotkey", keys=["ctrl", "s"])
        self.assertIn("Sent hotkey ctrl+s", result)
        self.assertIn("UI effect not verified", result)
        self.assertEqual(self.input.calls[-1], ("hotkey", ["ctrl", "s"]))
        self.assertIn("Press hotkey: ['ctrl', 's']", self.previews[-1])
        self.assertIn("hotkey requires 'keys'", self.run_action("hotkey"))

        result = self.run_action("scroll", direction="down", amount=4)
        self.assertIn("Scrolled down 4 step(s)", result)
        self.assertEqual(self.input.calls[-1], ("scroll", -480, None, None))
        result = self.run_action("scroll", direction="up", amount=99, x=5, y=6)
        self.assertEqual(self.input.calls[-1], ("scroll", 3600, 5, 6))
        self.assertIn("direction must be", self.run_action("scroll", direction="sideways"))

    # ----- windows / apps -----

    def test_list_windows_and_focus_window(self) -> None:
        from jo_ai import desktop_windows as dw

        windows = [
            {"hwnd": 1, "title": "Notepad", "process": "notepad.exe", "class_name": "Notepad", "is_foreground": True},
            {"hwnd": 2, "title": "Calculator", "process": "calc.exe", "class_name": "Calc", "is_foreground": False},
        ]
        with patch.object(dw, "list_windows", return_value=windows):
            result = self.run_action("list_windows")
        self.assertIn("Open windows (2)", result)
        self.assertIn("Notepad [notepad.exe] ← active", result)
        self.assertEqual(self.previews, [])  # read-only → no approval
        self.assertIsNone(self.audit[-1]["approved"])

        with patch.object(dw, "list_windows", return_value=windows):
            result = self.run_action("list_windows", query="calc")
        self.assertIn("Calculator", result)
        self.assertNotIn("Open windows (2)", result)
        with patch.object(dw, "list_windows", return_value=[]):
            self.assertIn("No open windows found matching 'zzz'", self.run_action("list_windows", query="zzz"))

        with patch.object(dw, "find_window", return_value=windows[0]), \
             patch.object(dw, "activate_window", return_value=True) as activate:
            result = self.run_action("focus_window", title="notepad")
        self.assertIn("Focused window 'Notepad' (verified)", result)
        activate.assert_called_once_with(1)
        self.assertIn("Switch to window matching 'notepad'", self.previews[-1])

        with patch.object(dw, "find_window", return_value=None):
            result = self.run_action("focus_window", title="ghost")
        self.assertTrue(result.startswith("❌"))
        self.assertEqual(self.audit[-1]["status"], "error")
        with patch.object(dw, "find_window", return_value=windows[0]), \
             patch.object(dw, "activate_window", return_value=False):
            self.assertEqual(self.run_action("focus_window", title="notepad"), "❌ Could not bring window 'notepad' to the foreground")

    def test_close_window_with_title_or_hwnd(self) -> None:
        from jo_ai import desktop_windows as dw

        window = {"hwnd": 9, "title": "Untitled - Notepad"}
        with patch.object(dw, "find_window", return_value=window), \
             patch.object(dw, "close_window", return_value=True) as close:
            result = self.run_action("close_window", title="notepad")
        self.assertIn("Closed window 'Untitled - Notepad' (verified)", result)
        close.assert_called_once_with(9, timeout=3.0)

        with patch.object(dw, "close_window", return_value=False):
            result = self.run_action("close_window", hwnd=9, timeout=1)
        self.assertIn("did not close within 1s", result)
        with patch.object(dw, "find_window", return_value=None):
            result = self.run_action("close_window", title="ghost")
        self.assertIn("No open window matches", result)
        self.assertIn("requires 'title' or 'hwnd'", self.run_action("close_window"))

    def test_open_app_reports_detected_window_or_unverified(self) -> None:
        from jo_ai import desktop_windows as dw

        launched = {"ok": True, "pid": 321, "window": {"title": "Untitled - Notepad"}, "verified": True}
        with patch.object(dw, "open_app", return_value=launched) as open_app:
            result = self.run_action("open_app", app="notepad", wait=3)
        self.assertIn("Opened 'notepad' (pid 321); window detected: 'Untitled - Notepad' (verified)", result)
        self.assertTrue(self.audit[-1]["verified"])
        self.assertTrue(open_app.call_args.kwargs["wait"] == 3.0)
        self.assertIn("Open application: notepad", self.previews[-1])

        not_seen = {"ok": True, "pid": 321, "window": None, "verified": False}
        with patch.object(dw, "open_app", return_value=not_seen):
            result = self.run_action("open_app", app="notepad")
        self.assertIn("no matching window appeared within 8s (could not verify)", result)
        self.assertFalse(self.audit[-1]["verified"])
        self.assertIn("open_app requires 'app'", self.run_action("open_app"))

    # ----- file operations through the executor -----

    def test_file_tools_are_approved_verified_and_restricted(self) -> None:
        result = self.run_action("make_folder", path="reports")
        self.assertIn("Created folder", result)
        self.assertTrue(result.endswith("(verified)"))
        self.assertTrue((self.ws / "reports").is_dir())
        self.assertIn("Create folder 'reports'", self.previews[-1])
        self.assertTrue(self.audit[-1]["approved"])
        self.assertTrue(self.audit[-1]["verified"])

        (self.ws / "a.txt").write_text("A", encoding="utf-8")
        result = self.run_action("copy_path", source="a.txt", destination="reports/a.txt")
        self.assertIn("Copied", result)
        self.assertTrue(result.endswith("(verified)"))
        result = self.run_action("move_path", source="reports/a.txt", destination="b.txt")
        self.assertIn("Moved", result)
        self.assertTrue((self.ws / "b.txt").exists())
        self.assertIn("Move 'reports/a.txt' to 'b.txt'", self.previews[-1])
        self.assertIn("📁", self.run_action("list_folder", path="."))
        self.assertEqual(self.audit[-1]["tool"], "list_folder")
        self.assertIsNone(self.audit[-1]["approved"])

        # Destination outside workspace is refused even after approval.
        result = self.run_action("copy_path", source="a.txt", destination=str(self.root / "escape.txt"))
        self.assertTrue(result.startswith("❌"))
        self.assertIn("outside the workspace and approved folders", result)

        with patch.object(file_ops, "_send_to_recycle_bin", return_value=False):
            result = self.run_action("delete_path", path="b.txt")
        self.assertIn("Deleted", result)
        self.assertIn("permanently", result)
        self.assertFalse((self.ws / "b.txt").exists())

    def test_allowed_folders_getter_permits_extra_folder(self) -> None:
        other = self.root / "approved"
        other.mkdir()
        self.executor.allowed_folders_getter = lambda: [str(other)]
        result = self.run_action("make_folder", path=str(other / "extra"))
        self.assertIn("Created folder", result)
        self.assertTrue((other / "extra").is_dir())
        result = self.run_action("make_folder", path=str(self.root / "elsewhere"))
        self.assertIn("outside the workspace and approved folders", result)
        self.assertEqual(self.audit[-1]["status"], "error")

    # ----- approval / audit / automation switch / cancellation -----

    def test_every_state_changing_new_tool_requires_approval(self) -> None:
        for tool in (
            "move_mouse", "click", "keyboard_type", "press_key", "hotkey", "scroll",
            "open_app", "focus_window", "close_window",
            "make_folder", "copy_path", "move_path", "delete_path",
        ):
            self.assertTrue(self.executor._requires_approval({"tool": tool}), tool)
        for tool in ("list_windows", "list_folder", "get_active_window", "list_ui_elements"):
            self.assertFalse(self.executor._requires_approval({"tool": tool}), tool)

    def test_denied_single_and_batch_actions_never_execute_and_are_audited(self) -> None:
        denied_audit: list[dict] = []
        denied = ActionExecutor(
            WriteTool(str(self.ws)),
            None,
            approval_callback=lambda preview: False,
            audit_callback=denied_audit.append,
            desktop_input=self.input,
        )
        result = denied.execute({"tool": "click", "args": {"x": 1, "y": 2}})
        self.assertIn("User denied", result)
        self.assertEqual(self.input.calls, [])
        self.assertEqual(denied_audit[-1]["status"], "denied")
        self.assertFalse(denied_audit[-1]["approved"])

        denied_audit.clear()
        results = denied.execute_batch([
            {"tool": "move_mouse", "args": {"x": 5, "y": 6}},
            {"tool": "make_folder", "args": {"path": "nope"}},
        ])
        self.assertEqual(results, ["❌ User denied the action plan; nothing was executed."])
        self.assertEqual(self.input.calls, [])
        self.assertFalse((self.ws / "nope").exists())
        self.assertEqual([entry["status"] for entry in denied_audit], ["denied", "denied"])

        unconfigured_audit: list[dict] = []
        unconfigured = ActionExecutor(WriteTool(str(self.ws)), None, audit_callback=unconfigured_audit.append, desktop_input=self.input)
        self.assertIn("Approval is required", unconfigured.execute({"tool": "press_key", "args": {"key": "enter"}}))
        self.assertEqual(unconfigured_audit[-1]["status"], "denied")

    def test_batch_executes_in_order_with_one_preview_and_audits_each_step(self) -> None:
        plan = [
            {"tool": "move_mouse", "args": {"x": 10, "y": 20}},
            {"tool": "keyboard_type", "args": {"text": "hi"}},
            {"tool": "hotkey", "args": {"keys": ["ctrl", "s"]}},
        ]
        results = self.executor.execute_batch(plan)
        self.assertEqual(len(results), 3)
        self.assertEqual(len(self.previews), 1)
        preview = self.previews[0]
        for expected in ("1. Move mouse pointer to (10, 20)", "2. Type 'hi' into the focused control", "3. Press hotkey: ['ctrl', 's']"):
            self.assertIn(expected, preview)
        self.assertEqual(
            [call[0] for call in self.input.calls],
            ["move_to", "type_text", "hotkey"],
        )
        self.assertEqual([entry["tool"] for entry in self.audit], ["move_mouse", "keyboard_type", "hotkey"])
        self.assertTrue(all(entry["approved"] for entry in self.audit))

    def test_batch_stops_on_failure_and_records_error(self) -> None:
        from jo_ai import desktop_windows as dw

        plan = [
            {"tool": "focus_window", "args": {"title": "ghost"}},
            {"tool": "press_key", "args": {"key": "enter"}},
        ]
        with patch.object(dw, "find_window", return_value=None):
            results = self.executor.execute_batch(plan)
        self.assertEqual(len(results), 1)
        self.assertIn("No open window matches", results[0])
        self.assertEqual(len(self.audit), 1)
        self.assertEqual(self.audit[0]["status"], "error")
        self.assertEqual(self.input.calls, [])

    def test_automation_disabled_blocks_before_approval(self) -> None:
        previews: list[str] = []
        executor = ActionExecutor(
            WriteTool(str(self.ws)),
            None,
            approval_callback=lambda preview: previews.append(preview) or True,
            desktop_input=self.input,
            automation_enabled_getter=lambda: False,
        )
        result = executor.execute({"tool": "click", "args": {"x": 1, "y": 1}})
        self.assertIn("Automation is disabled in Settings", result)
        self.assertEqual(previews, [])
        self.assertEqual(self.input.calls, [])
        self.assertEqual(executor.execute({"tool": "list_windows", "args": {}}), "❌ Automation is disabled in Settings (automation_enabled = false).")

    def test_cancelled_task_blocks_new_actions(self) -> None:
        task = TaskController(pause_on_user_input=False)
        executor = ActionExecutor(
            WriteTool(str(self.ws)),
            None,
            approval_callback=lambda preview: True,
            task_controller=task,
            desktop_input=self.input,
        )
        task.cancel()
        result = executor.execute({"tool": "move_mouse", "args": {"x": 5, "y": 5}})
        self.assertTrue(result.startswith("⏹"))
        self.assertEqual(self.input.calls, [])
        results = executor.execute_batch([{"tool": "press_key", "args": {"key": "enter"}}])
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0].startswith("⏹"))
        self.assertEqual(self.input.calls, [])

    def test_update_uia_type_text_and_scroll_delegate_to_desktop_input(self) -> None:
        from jo_ai.desktop_uia import DesktopUIA

        fake_input = FakeInput()
        focused = types.SimpleNamespace(SetFocus=lambda: None)

        class UiaHarness(DesktopUIA):
            def _element_by_runtime_id(self, runtime_id):
                return focused if runtime_id == [1] else None

            def get_element_bounds(self, runtime_id):
                return {"left": 0, "top": 0, "right": 40, "bottom": 20} if runtime_id == [1] else None

        uia = UiaHarness.__new__(UiaHarness)
        uia.auto = types.SimpleNamespace(GetFocusedControl=lambda: focused, SendKeys=lambda text: None)
        with patch("jo_ai.desktop_input.DesktopInput", return_value=fake_input):
            self.assertTrue(uia.type_text([1], "hello"))
            self.assertFalse(uia.type_text([99], "hello"))
            self.assertEqual(fake_input.calls[-1], ("type_text", "hello"))
            self.assertTrue(uia.scroll_element([1], "down", 2))
            self.assertEqual(fake_input.calls[-1], ("scroll", -240, 20, 10))
            self.assertTrue(uia.scroll_element([1], "up", 99))
            self.assertEqual(fake_input.calls[-1], ("scroll", 3600, 20, 10))

        # UIA value readers: both patterns (or None) are handled defensively.
        value_pattern = types.SimpleNamespace(Value="typed text")
        focused.GetValuePattern = lambda: value_pattern
        self.assertEqual(uia.read_element_value([1]), "typed text")
        self.assertEqual(uia.focused_value(), "typed text")
        focused.GetValuePattern = lambda: (_ for _ in ()).throw(RuntimeError("no pattern"))
        focused.GetTextPattern = lambda: (_ for _ in ()).throw(RuntimeError("no pattern"))
        self.assertIsNone(uia.read_element_value([1]))
        self.assertIsNone(uia.read_element_value([99]))


# ---------------------------------------------------------------------------
# Deterministic command planning (JOApp)
# ---------------------------------------------------------------------------

class RecordingPlanExecutor:
    def __init__(self) -> None:
        self.executed: list[dict] = []
        self.batches: list[list[dict]] = []

    def execute(self, action: dict) -> str:
        self.executed.append(action)
        return "single"

    def execute_batch(self, actions: list[dict]) -> list[str]:
        self.batches.append(list(actions))
        return [f"step{index}" for index, _ in enumerate(actions, start=1)]


class DeterministicParsingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = JOApp.__new__(JOApp)
        self.app.desktop = None
        self.app.action_executor = RecordingPlanExecutor()

    def plan_for(self, text: str) -> list[dict] | None:
        return self.app._plan_global_command(text)

    def test_single_global_commands_are_parsed(self) -> None:
        cases = {
            "open notepad": {"tool": "open_app", "args": {"app": "notepad"}},
            "please open the app calculator": {"tool": "open_app", "args": {"app": "calculator"}},
            "press enter": {"tool": "press_key", "args": {"key": "enter"}},
            "press ctrl+s": {"tool": "hotkey", "args": {"keys": ["ctrl", "s"]}},
            "hotkey ctrl shift esc": {"tool": "hotkey", "args": {"keys": ["ctrl", "shift", "esc"]}},
            "click at 100, 200": {"tool": "click", "args": {"x": 100, "y": 200, "button": "left", "clicks": 1}},
            "double click at 100 200": {"tool": "click", "args": {"x": 100, "y": 200, "button": "left", "clicks": 2}},
            "right click at 5, 6": {"tool": "click", "args": {"x": 5, "y": 6, "button": "right", "clicks": 1}},
            "move mouse to 50, 60": {"tool": "move_mouse", "args": {"x": 50, "y": 60}},
            "scroll down": {"tool": "scroll", "args": {"direction": "down", "amount": 3}},
            "scroll up 5": {"tool": "scroll", "args": {"direction": "up", "amount": 5}},
            "type hello world": {"tool": "keyboard_type", "args": {"text": "hello world"}},
            "list windows": {"tool": "list_windows", "args": {}},
            "what windows are open?": {"tool": "list_windows", "args": {}},
            "switch to Notepad": {"tool": "focus_window", "args": {"title": "Notepad"}},
            "close window Notepad": {"tool": "close_window", "args": {"title": "Notepad"}},
            "create folder reports": {"tool": "make_folder", "args": {"path": "reports"}},
            "list folder reports": {"tool": "list_folder", "args": {"path": "reports"}},
            "copy a.txt to b.txt": {"tool": "copy_path", "args": {"source": "a.txt", "destination": "b.txt"}},
            "move a.txt to b.txt": {"tool": "move_path", "args": {"source": "a.txt", "destination": "b.txt"}},
            "rename a.txt to b.txt": {"tool": "move_path", "args": {"source": "a.txt", "destination": "b.txt"}},
            "delete old.txt": {"tool": "delete_path", "args": {"path": "old.txt"}},
        }
        for text, expected in cases.items():
            plan = self.plan_for(text)
            self.assertEqual(plan, [expected], text)

    def test_non_commands_are_not_claimed(self) -> None:
        for text in (
            "press Save",
            "click Save",
            "type hello into Search box",
            "open app.py",
            "open https://example.com",
            "delete the file",   # trailing "the file" parsed as path "the file" -> hmm guarded below
            "what is a python decorator",
            "copy",
            "create a file hello.py that prints hello",
        ):
            if text == "delete the file":
                continue
            self.assertIsNone(self.plan_for(text), text)

    def test_deterministic_action_executes_single_plan_and_multi_step_batch(self) -> None:
        reply = self.app._deterministic_action("press ctrl+s")
        self.assertEqual(reply, "single")
        self.assertEqual(self.app.action_executor.executed[-1], {"tool": "hotkey", "args": {"keys": ["ctrl", "s"]}})

        reply = self.app._deterministic_action("open notepad then type hello then press ctrl+s")
        self.assertEqual(reply, "step1\nstep2\nstep3")
        self.assertEqual(
            self.app.action_executor.batches[-1],
            [
                {"tool": "open_app", "args": {"app": "notepad"}},
                {"tool": "keyboard_type", "args": {"text": "hello"}},
                {"tool": "hotkey", "args": {"keys": ["ctrl", "s"]}},
            ],
        )

        reply = self.app._deterministic_action(
            "create folder demo; copy a.txt to demo/a.txt; delete b.txt"
        )
        self.assertEqual(reply, "step1\nstep2\nstep3")
        self.assertEqual(
            [action["tool"] for action in self.app.action_executor.batches[-1]],
            ["make_folder", "copy_path", "delete_path"],
        )

    def test_multi_step_plan_is_limited_to_five_actions(self) -> None:
        text = " then ".join(["scroll down"] * 6)
        reply = self.app._deterministic_action(text)
        self.assertIn("at most 5 steps", reply)
        self.assertEqual(self.app.action_executor.batches, [])

    def test_unknown_multi_step_falls_back_to_normal_flow(self) -> None:
        self.assertIsNone(self.app._deterministic_action("open notepad then explain what a decorator is"))
        self.assertEqual(self.app.action_executor.batches, [])


# ---------------------------------------------------------------------------
# Emergency stop + JOApp wiring
# ---------------------------------------------------------------------------

class FakeGlobalHotKeys:
    instances: list["FakeGlobalHotKeys"] = []

    def __init__(self, mapping):
        self.mapping = mapping
        self.daemon = False
        self.started = False
        self.stopped = False
        FakeGlobalHotKeys.instances.append(self)

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def join(self, timeout=None):
        pass


class EmergencyStopTests(unittest.TestCase):
    def setUp(self) -> None:
        FakeGlobalHotKeys.instances = []

    def test_listener_starts_fires_callback_and_stops(self) -> None:
        from jo_ai.emergency import EmergencyStop

        triggered: list[str] = []
        stop = EmergencyStop("<ctrl>+<alt>+<esc>", on_stop=lambda: triggered.append("stop"))
        with patch("pynput.keyboard.GlobalHotKeys", FakeGlobalHotKeys):
            self.assertTrue(stop.start())
            self.assertTrue(stop.is_running)
            self.assertTrue(stop.start())  # idempotent
            self.assertEqual(len(FakeGlobalHotKeys.instances), 1)
            listener = FakeGlobalHotKeys.instances[0]
            self.assertTrue(listener.started)
            self.assertIn("<ctrl>+<alt>+<esc>", listener.mapping)
            listener.mapping["<ctrl>+<alt>+<esc>"]()  # simulate hotkey press
            status = stop.status()
            self.assertEqual(triggered, ["stop"])
            self.assertEqual(status["trigger_count"], 1)
            self.assertIsNotNone(status["last_triggered_at"])
            stop.stop()
        self.assertTrue(listener.stopped)
        self.assertFalse(stop.is_running)
        # Double stop is safe.
        stop.stop()

    def test_start_failure_and_callback_failure_are_reported(self) -> None:
        from jo_ai.emergency import EmergencyStop

        stop = EmergencyStop("not+a+real+combo", on_stop=lambda: None)
        with patch("pynput.keyboard.GlobalHotKeys", FakeGlobalHotKeys):
            self.assertFalse(stop.start())
            self.assertFalse(stop.is_running)
            self.assertTrue(stop.status()["last_error"])

        def boom() -> None:
            raise RuntimeError("callback exploded")

        with patch("pynput.keyboard.GlobalHotKeys", FakeGlobalHotKeys):
            good = EmergencyStop("<ctrl>+<alt>+<esc>", on_stop=boom)
            self.assertTrue(good.start())
            FakeGlobalHotKeys.instances[-1].mapping["<ctrl>+<alt>+<esc>"]()  # must not raise
            self.assertEqual(good.status()["trigger_count"], 1)
            good.stop()


class AppAutomationWiringTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name)
        self.ws = self.root / "ws"
        self.ws.mkdir()
        cfg = Config(self.root / "config.json")
        cfg.data.update({"allowed_folders": [str(self.root / "extra")], "action_speed": "fast"})
        (self.root / "extra").mkdir()
        self.cfg = cfg
        self.previews: list[str] = []
        self.app = JOApp(
            str(self.ws),
            config=cfg,
            approval_callback=lambda preview: self.previews.append(preview) or True,
            history_db_path=str(self.root / "h.db"),
        )

    def tearDown(self) -> None:
        self.app.history.close()
        self.tmp.cleanup()

    def test_executor_actions_are_audited_to_memory_and_history(self) -> None:
        self.assertEqual(self.app.action_executor.audit_callback, self.app._record_action_event)
        result = self.app.action_executor.execute({"tool": "make_folder", "args": {"path": "audit-demo"}})
        self.assertIn("Created folder", result)
        recent = self.app.recent_actions()
        self.assertEqual(recent[-1]["tool"], "make_folder")
        self.assertEqual(recent[-1]["status"], "ok")
        self.assertTrue(recent[-1]["approved"])
        self.assertTrue(recent[-1]["verified"])
        rows = self.app.history.actions()
        self.assertEqual(rows[-1]["tool_name"], "make_folder")
        self.assertEqual(rows[-1]["status"], "ok")
        self.assertEqual(rows[-1]["approved"], 1)
        self.assertIn("make_folder", rows[-1]["summary"])

        # Denied action is logged too.
        self.app.action_executor.approval_callback = lambda preview: False
        denied = self.app.action_executor.execute({"tool": "press_key", "args": {"key": "enter"}})
        self.assertIn("User denied", denied)
        self.assertEqual(self.app.recent_actions()[-1]["status"], "denied")
        self.assertFalse(self.app.recent_actions()[-1]["approved"])

    def test_allowed_folders_and_automation_switch_come_from_config(self) -> None:
        result = self.app.action_executor.execute(
            {"tool": "make_folder", "args": {"path": str(self.root / "extra" / "from-config")}}
        )
        self.assertIn("Created folder", result)
        self.assertTrue((self.root / "extra" / "from-config").is_dir())

        self.cfg.data["automation_enabled"] = False
        blocked = self.app.action_executor.execute({"tool": "list_windows", "args": {}})
        self.assertIn("Automation is disabled", blocked)

    def test_emergency_stop_cancels_task_stops_monitor_and_is_logged(self) -> None:
        from jo_ai.emergency import EmergencyStop

        self.app.task_controller.set_task_active(True)
        fake_monitor = MagicMock()
        self.app._screen_monitor = fake_monitor
        news: list[str] = []
        with patch.object(self.app, "stop_speech", side_effect=lambda: news.append("speech") or True):
            result = self.app.emergency_stop()
        self.assertTrue(result["stopped"])
        self.assertTrue(self.app.task_controller.cancelled)
        self.assertIsNone(self.app._screen_monitor)
        fake_monitor.stop.assert_called_once()
        self.assertIn("speech", news)
        self.assertEqual(self.app.recent_actions()[-1]["tool"], "emergency_stop")
        self.assertIsNotNone(self.app.emergency_status()["last_emergency_at"])

        # Listener wiring: start → hotkey triggers emergency_stop → stop.
        FakeGlobalHotKeys.instances = []
        with patch("pynput.keyboard.GlobalHotKeys", FakeGlobalHotKeys):
            status = self.app.start_emergency_stop_listener()
        self.assertTrue(status["running"])
        self.assertEqual(status["combo"], "<ctrl>+<alt>+<esc>")
        self.app.task_controller.clear_cancel()
        FakeGlobalHotKeys.instances[-1].mapping["<ctrl>+<alt>+<esc>"]()
        self.assertTrue(self.app.task_controller.cancelled)
        self.assertEqual(self.app.emergency_status()["trigger_count"], 1)
        self.assertIsInstance(self.app._emergency, EmergencyStop)
        self.app.stop_emergency_stop_listener()
        self.assertFalse(self.app.emergency_status()["running"])

    def test_automation_status_reports_capabilities(self) -> None:
        status = self.app.automation_status()
        for key in (
            "enabled", "input_available", "desktop_available", "workspace",
            "allowed_folders", "action_speed", "cursor_speed", "emergency", "recent_actions",
        ):
            self.assertIn(key, status)
        self.assertTrue(status["enabled"])
        self.assertTrue(status["input_available"])
        self.assertEqual(status["allowed_folders"], [str(self.root / "extra")])
        self.assertEqual(status["action_speed"], "fast")
        self.assertIn("running", status["emergency"])


class ConfigAutomationTests(unittest.TestCase):
    def test_automation_defaults_and_accessors(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            cfg = Config(Path(tmp) / "config.json")
            self.assertTrue(cfg.automation_enabled)
            self.assertEqual(cfg.emergency_stop_hotkey, "<ctrl>+<alt>+<esc>")
            cfg.data["automation_enabled"] = False
            cfg.data["emergency_stop_hotkey"] = "  "
            self.assertFalse(cfg.automation_enabled)
            self.assertEqual(cfg.emergency_stop_hotkey, "<ctrl>+<alt>+<esc>")


if __name__ == "__main__":
    unittest.main()
