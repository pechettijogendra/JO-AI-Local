"""Phase 5 tests: MSS capture, resize/dedup, screen monitor, app screen Q&A."""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image

from jo_ai.agent.config import Config
from jo_ai.app import JOApp
from jo_ai.vision.capture import (
    CaptureError,
    Frame,
    ScreenCapture,
    capture_error,
)
from jo_ai.vision.monitor import ScreenMonitor


class _FakeShot:
    def __init__(self, size, rgb: bytes):
        self.size = size
        self.rgb = rgb


class _FakeSct:
    """Context-manager stand-in for an mss session."""

    monitors = [
        {"left": 0, "top": 0, "width": 3840, "height": 1200},
        {"left": 0, "top": 0, "width": 1920, "height": 1200},
        {"left": 1920, "top": 0, "width": 1920, "height": 1200},
    ]
    next_color = (30, 60, 90)
    grabs: list[dict] = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def grab(self, region):
        type(self).grabs.append(dict(region))
        img = Image.new("RGB", (int(region["width"]), int(region["height"])), type(self).next_color)
        return _FakeShot(img.size, img.tobytes())


def _fake_mss(sct_cls=_FakeSct):
    return types.SimpleNamespace(MSS=lambda: sct_cls())


class CaptureTests(unittest.TestCase):
    def setUp(self) -> None:
        _FakeSct.next_color = (30, 60, 90)
        _FakeSct.grabs = []
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.out = Path(self.tmp.name) / "shots"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_full_screen_capture_resizes_hashes_and_saves_png(self) -> None:
        cap = ScreenCapture(self.out, max_width=1280, max_height=960)
        with patch.dict(sys.modules, {"mss": _fake_mss()}):
            frame = cap.capture(mode="full_screen", monitor=1)
        self.assertEqual(frame.mode, "full_screen")
        self.assertEqual(frame.label, "screen")
        self.assertEqual(frame.original_width, 1920)
        self.assertEqual(frame.original_height, 1200)
        self.assertTrue(frame.resized)
        self.assertEqual((frame.width, frame.height), (1280, 800))  # aspect preserved
        self.assertLessEqual(frame.width, 1280)
        self.assertLessEqual(frame.height, 960)
        self.assertEqual(len(frame.sha256), 64)
        self.assertTrue(Path(frame.path).exists())
        self.assertGreater(frame.bytes, 0)
        with Image.open(frame.path) as saved:
            self.assertEqual(saved.size, (1280, 800))
            self.assertEqual(saved.format, "PNG")
            self.assertEqual(hashlib.sha256(saved.tobytes()).hexdigest(), frame.sha256)
        self.assertEqual(_FakeSct.grabs[-1], {"left": 0, "top": 0, "width": 1920, "height": 1200})

    def test_hash_is_content_based_for_dedup(self) -> None:
        cap = ScreenCapture(self.out)
        with patch.dict(sys.modules, {"mss": _fake_mss()}):
            first = cap.capture()
            second = cap.capture()  # same color → identical pixels
        self.assertEqual(first.sha256, second.sha256)
        self.assertNotEqual(first.path, second.path)
        _FakeSct.next_color = (200, 10, 10)
        with patch.dict(sys.modules, {"mss": _fake_mss()}):
            third = cap.capture()
        self.assertNotEqual(first.sha256, third.sha256)

    def test_small_capture_is_not_resized(self) -> None:
        cap = ScreenCapture(self.out, max_width=1280, max_height=960)
        img = Image.new("RGB", (800, 600), (1, 2, 3))
        frame = cap.save_image(img, mode="full_screen", monitor=1, label="screen")
        self.assertFalse(frame.resized)
        self.assertEqual((frame.width, frame.height), (800, 600))

    def test_active_window_region_capture_and_fallback(self) -> None:
        cap = ScreenCapture(self.out)
        bounds = {"left": 100, "top": 50, "right": 700, "bottom": 450}
        with patch.dict(sys.modules, {"mss": _fake_mss()}):
            frame = cap.capture(mode="active_window", bounds=bounds, window_title="Notepad")
            fallback = cap.capture(mode="active_window", bounds=None)
            bad = cap.capture(mode="active_window", bounds={"left": 10, "top": 10, "right": 10, "bottom": 20})
        self.assertEqual(frame.mode, "active_window")
        self.assertEqual(frame.label, "window")
        self.assertEqual(frame.window_title, "Notepad")
        self.assertEqual((frame.original_width, frame.original_height), (600, 400))
        self.assertEqual(_FakeSct.grabs[0], {"left": 100, "top": 50, "width": 600, "height": 400})
        self.assertEqual(fallback.mode, "full_screen")
        self.assertEqual(fallback.label, "screen")
        self.assertEqual(bad.mode, "full_screen")

    def test_region_from_bounds_edge_cases(self) -> None:
        self.assertEqual(
            ScreenCapture.region_from_bounds({"left": 1, "top": 2, "right": 11, "bottom": 22}),
            {"left": 1, "top": 2, "width": 10, "height": 20},
        )
        self.assertIsNone(ScreenCapture.region_from_bounds(None))
        self.assertIsNone(ScreenCapture.region_from_bounds({"left": 5, "top": 5, "right": 5, "bottom": 5}))
        self.assertIsNone(ScreenCapture.region_from_bounds("bad"))
        self.assertIsNone(ScreenCapture.region_from_bounds({"left": "x", "top": 0, "right": 5, "bottom": 5}))

    def test_monitor_index_fallback_secondary_and_all(self) -> None:
        cap = ScreenCapture(self.out)
        with patch.dict(sys.modules, {"mss": _fake_mss()}):
            secondary = cap.capture(monitor=2)
            out_of_range = cap.capture(monitor=9)
            every = cap.capture(monitor=0)
        self.assertEqual((secondary.original_width, secondary.original_height), (1920, 1200))
        self.assertEqual(_FakeSct.grabs[0]["left"], 1920)
        self.assertEqual(_FakeSct.grabs[1]["left"], 0)
        self.assertEqual((out_of_range.original_width, out_of_range.original_height), (1920, 1200))
        self.assertEqual((every.original_width, every.original_height), (3840, 1200))

    def test_no_monitors_raises_capture_error(self) -> None:
        class NoMonitors(_FakeSct):
            monitors = []

        cap = ScreenCapture(self.out)
        with patch.dict(sys.modules, {"mss": _fake_mss(NoMonitors)}):
            with self.assertRaisesRegex(CaptureError, "No monitors"):
                cap.monitor_rect(1)

    def test_missing_mss_reports_install_hint(self) -> None:
        cap = ScreenCapture(self.out)
        with patch.dict(sys.modules, {"mss": None}):
            with self.assertRaisesRegex(CaptureError, "pip install -e .\\[web\\]"):
                cap.capture()
        self.assertIn("Could not capture", str(capture_error(RuntimeError("boom"))))

    def test_old_screenshots_are_pruned(self) -> None:
        cap = ScreenCapture(self.out, max_keep=3)
        with patch.dict(sys.modules, {"mss": _fake_mss()}):
            for i in range(5):
                _FakeSct.next_color = (10 * i, 20, 30)
                cap.capture()
        files = list(self.out.glob("jo-screen-*.png"))
        self.assertEqual(len(files), 3)


def _frame(seq: int, digest: str, path: str = "x.png") -> Frame:
    return Frame(
        path=path,
        sha256=digest,
        width=100,
        height=80,
        original_width=100,
        original_height=80,
        bytes=10,
        captured_at=time.time(),
        mode="full_screen",
        monitor=1,
        label="screen",
        sequence=seq,
    )


class _FakeCapture:
    def __init__(self, sequence: list[Frame], error: Exception | None = None) -> None:
        self.sequence = sequence
        self.error = error
        self.calls: list[dict] = []
        self.lock = threading.Lock()

    def capture(self, **kwargs) -> Frame:
        with self.lock:
            self.calls.append(dict(kwargs))
            if self.error is not None:
                raise self.error
            return self.sequence.pop(0) if len(self.sequence) > 1 else self.sequence[0]


class MonitorTests(unittest.TestCase):
    def test_polls_dedups_bounds_memory_and_analyzes(self) -> None:
        frames = [
            _frame(1, "a" * 64, "f1.png"),
            _frame(2, "a" * 64, "f2.png"),  # duplicate content → skipped
            _frame(3, "b" * 64, "f3.png"),
        ]
        capture = _FakeCapture(frames)
        seen: list[int] = []
        dupes: list[int] = []
        answers: list[tuple[int, str]] = []
        errors: list[str] = []
        monitor = ScreenMonitor(
            capture,
            interval=0.1,
            analyze=lambda frame: f"answer for {frame.sequence}",
            on_frame=lambda f: seen.append(f.sequence),
            on_duplicate=lambda f: dupes.append(f.sequence),
            on_analysis=lambda f, a: answers.append((f.sequence, a)),
            on_error=errors.append,
            max_frames=2,
        )
        status = monitor.start()
        self.assertTrue(status["running"])
        self.assertTrue(status["sharing"])
        self.assertTrue(monitor.is_running)
        deadline = time.time() + 3.0
        while time.time() < deadline and len(answers) < 2:
            time.sleep(0.05)
        stopped = monitor.stop()

        self.assertFalse(stopped["running"])
        self.assertFalse(stopped["sharing"])
        self.assertEqual(seen, [1, 3])
        self.assertEqual(dupes,[2])
        self.assertEqual(answers, [(1, "answer for 1"), (3, "answer for 3")])
        self.assertEqual(stopped["unique_frames"], 2)
        self.assertEqual(stopped["duplicates_skipped"], 1)
        self.assertEqual(stopped["analyses"], 2)
        self.assertNotIn("error", " ".join(errors).lower())
        self.assertEqual(stopped["latest_frame"]["path"], "f3.png")
        self.assertEqual(stopped["latest_analysis"]["answer"], "answer for 3")
        self.assertEqual(len(stopped["frames"]), 2)  # capped at max_frames
        self.assertEqual(stopped["max_frames_in_memory"], 2)
        self.assertIn("interval-based", stopped["note"])
        self.assertIsNone(stopped["last_error"])

    def test_start_is_idempotent_and_double_stop_safe(self) -> None:
        monitor = ScreenMonitor(_FakeCapture([_frame(1, "c" * 64)]), interval=0.1)
        first = monitor.start()
        thread = monitor._thread
        second = monitor.start()
        self.assertIs(monitor._thread, thread)
        self.assertTrue(second["running"])
        monitor.stop()
        again = monitor.stop()
        self.assertFalse(again["running"])
        self.assertTrue(first["running"])

    def test_capture_errors_are_reported_and_monitor_survives(self) -> None:
        capture = _FakeCapture([_frame(1, "d" * 64)], error=CaptureError("screen locked"))
        errors: list[str] = []
        monitor = ScreenMonitor(capture, interval=0.1, on_error=errors.append)
        monitor.start()
        time.sleep(0.25)
        status = monitor.stop()
        self.assertFalse(status["running"])
        self.assertGreaterEqual(len(errors), 1)
        self.assertIn("screen locked", status["last_error"])
        self.assertEqual(status["unique_frames"], 0)

    def test_analysis_errors_are_isolated(self) -> None:
        def bad_analyze(frame):
            raise RuntimeError("vlm offline")

        capture = _FakeCapture([_frame(1, "e" * 64)])
        monitor = ScreenMonitor(capture, interval=0.1, analyze=bad_analyze)
        status = monitor.start()
        time.sleep(0.25)
        status = monitor.stop()
        self.assertGreaterEqual(status["unique_frames"], 1)
        self.assertEqual(status["analyses"], 0)
        self.assertIn("vlm offline", status["last_analysis_error"])

    def test_active_window_mode_uses_provider_bounds(self) -> None:
        capture = _FakeCapture([_frame(1, "f" * 64)])
        monitor = ScreenMonitor(
            capture,
            interval=5,
            mode="active_window",
            window_provider=lambda: {
                "name": "Notepad",
                "bounding_rect": {"left": 1, "top": 2, "right": 301, "bottom": 202},
            },
        )
        monitor.sample_once()
        kwargs = capture.calls[0]
        self.assertEqual(kwargs["mode"], "active_window")
        self.assertEqual(kwargs["bounds"], {"left": 1, "top": 2, "right": 301, "bottom": 202})
        self.assertEqual(kwargs["window_title"], "Notepad")


class _VisionModel:
    base_url = "http://127.0.0.1:18181"

    def __init__(self, vision: bool = True, local: bool = True) -> None:
        self.vision = vision
        self.is_local_endpoint = local
        self.calls: list[dict] = []

    def supports_images(self) -> bool:
        return self.vision

    def chat(self, messages, max_tokens=None, temperature=None):
        self.calls.append({"stream": False, "messages": messages})
        return "I see a code editor with a terminal."

    def chat_stream(self, messages, *, max_tokens=None, temperature=None, on_delta=None, cancel_event=None):
        self.calls.append({"stream": True, "messages": messages})
        text = "I see a code editor with a terminal."
        if on_delta:
            on_delta(text)
        return text


class _FakeDesktopForVision:
    def __init__(self, info=None) -> None:
        self.info = info

    def get_active_window(self):
        return self.info


class AppVisionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name)
        self.ws = self.root / "ws"
        self.ws.mkdir()
        cfg = Config(self.root / "config.json")
        cfg.data.update({"model_id": "qualcomm/Qwen3-VL-4B-Instruct", "capture_max_width": 1280, "capture_max_height": 960})
        self.cfg = cfg
        self.app = JOApp(str(self.ws), config=cfg, enable_desktop=True, history_db_path=str(self.root / "h.db"))
        self.app.model = _VisionModel()
        self.img_dir = self.root / "frames"
        self.img_dir.mkdir()
        self.frame_counter = 0
        self.fake_capture_calls: list[dict] = []
        self.app._get_screen_capture = self._get_capture  # type: ignore[method-assign]

    def tearDown(self) -> None:
        monitor = getattr(self.app, "_screen_monitor", None)
        if monitor is not None:
            monitor.stop()
        self.tmp.cleanup()

    def _make_png(self, color=(5, 10, 15)) -> Path:
        self.frame_counter += 1
        path = self.img_dir / f"frame-{self.frame_counter}.png"
        Image.new("RGB", (100, 80), color).save(path)
        return path

    def _frame(self, color=(5, 10, 15)) -> Frame:
        path = self._make_png(color)
        return Frame(
            path=str(path),
            sha256=hashlib.sha256(Image.open(path).tobytes()).hexdigest(),
            width=100,
            height=80,
            original_width=100,
            original_height=80,
            bytes=path.stat().st_size,
            captured_at=time.time(),
            mode="full_screen",
            monitor=1,
            label="screen",
            sequence=self.frame_counter,
        )

    def _get_capture(self):
        owner = self

        class FakeCap:
            def capture(self, **kwargs):
                owner.fake_capture_calls.append(dict(kwargs))
                return owner._frame(color=(owner.frame_counter * 7 % 255, 10, 15))

        return FakeCap()

    def test_ask_about_screen_sends_local_screenshot_to_vlm(self) -> None:
        result = self.app.ask_about_screen("What app is open?")
        self.assertEqual(result["answer"], "I see a code editor with a terminal.")
        self.assertEqual(result["question"], "What app is open?")
        self.assertEqual(result["frame"]["width"], 100)
        self.assertTrue(Path(result["frame"]["path"]).exists())
        last_msg = self.app.model.calls[-1]["messages"][-1]
        parts = last_msg["content"]
        self.assertEqual(parts[0], {"type": "text", "text": "What app is open?"})
        self.assertEqual(parts[1]["image_url"]["url"], result["frame"]["path"])
        self.assertEqual(self.fake_capture_calls[-1]["mode"], "full_screen")
        rows = self.app.history.messages()
        self.assertEqual(rows[-2]["content"], "What app is open?")
        self.assertEqual(rows[-1]["content"], "I see a code editor with a terminal.")

    def test_ask_about_screen_guards_without_capturing(self) -> None:
        self.app.model = _VisionModel(vision=False)
        with self.assertRaisesRegex(RuntimeError, "does not support images"):
            self.app.ask_about_screen("q")
        self.app.model = _VisionModel(local=False)
        with self.assertRaisesRegex(RuntimeError, "local GenieX endpoint"):
            self.app.ask_about_screen("q")
        self.app.enable_desktop = False
        with self.assertRaisesRegex(RuntimeError, "disabled"):
            self.app.ask_about_screen("q")
        self.assertEqual(self.fake_capture_calls, [])

    def test_active_window_capture_uses_desktop_bounds_and_title(self) -> None:
        self.app.desktop = _FakeDesktopForVision(
            {
                "name": "Notepad",
                "bounding_rect": {"left": 10, "top": 20, "right": 410, "bottom": 320},
            }
        )
        frame = self.app.capture_screen_frame(mode="active_window")
        call = self.fake_capture_calls[-1]
        self.assertEqual(call["mode"], "active_window")
        self.assertEqual(call["bounds"], {"left": 10, "top": 20, "right": 410, "bottom": 320})
        self.assertEqual(call["window_title"], "Notepad")
        self.assertTrue(frame.path)

        # Desktop unavailable / error info → bounds None, capture falls back itself.
        self.app.desktop = _FakeDesktopForVision({"error": "no uia"})
        self.app.capture_screen_frame(mode="active_window")
        self.assertIsNone(self.fake_capture_calls[-1]["bounds"])

    def test_vision_slash_command_answers_and_screen_command_reports_path(self) -> None:
        reply = self.app.handle_request("/vision what is this?")
        self.assertEqual(reply, "I see a code editor with a terminal.")
        self.assertEqual(self.app.model.calls[-1]["messages"][-1]["content"][0]["text"], "what is this?")

        captured = self.app.handle_request("/screen")
        self.assertIn("Screenshot saved", captured)
        self.assertIn("full_screen", captured)
        self.assertIn(str(self.img_dir), captured)

        self.app.model = _VisionModel(vision=False)
        refused = self.app.handle_request("/vision describe")
        self.assertIn("does not support images", refused)

    def test_capture_screen_png_returns_mss_frame_bytes(self) -> None:
        data = self.app.capture_screen_png()
        self.assertTrue(data.startswith(b"\x89PNG"))
        with Image.open(io_bytes(data)) as img:
            self.assertEqual(img.size, (100, 80))

    def test_monitor_requires_vision_and_reports_sharing(self) -> None:
        self.app.model = _VisionModel(vision=False)
        with self.assertRaisesRegex(RuntimeError, "needs a GenieX VLM"):
            self.app.start_screen_monitor()
        idle = self.app.screen_status()
        self.assertFalse(idle["sharing"])
        self.assertFalse(idle["can_analyze"])
        self.assertFalse(idle["monitor_status"]["running"])

        self.app.model = _VisionModel(vision=True)
        status = self.app.start_screen_monitor(question="What changed?", interval=60, analyze=True)
        self.assertTrue(status["running"])
        self.assertTrue(status["sharing"])
        sharing = self.app.screen_status()
        self.assertTrue(sharing["sharing"])
        self.assertTrue(sharing["can_analyze"])
        self.assertTrue(sharing["screen_access"])

        # Direct sample exercises analyzer wiring + dedup without waiting 60s.
        first = self.app._screen_monitor.sample_once()
        second = self.app._screen_monitor.sample_once()  # same fake color-ish frame hash? may differ
        self.assertIsNotNone(first)
        live_status = self.app.screen_monitor_status()
        self.assertGreaterEqual(live_status["unique_frames"], 1)
        self.assertGreaterEqual(live_status["analyses"], 1)
        self.assertEqual(live_status["latest_analysis"]["answer"], "I see a code editor with a terminal.")
        stopped = self.app.stop_screen_monitor()
        self.assertFalse(stopped["running"])
        self.assertFalse(self.app.screen_status()["sharing"])
        # Analysis frames must not pollute chat history.
        self.assertEqual(self.app.history.messages(), [])

    def test_capture_only_monitor_allowed_with_text_model(self) -> None:
        self.app.model = _VisionModel(vision=False)
        status = self.app.start_screen_monitor(analyze=False, interval=60)
        self.assertTrue(status["running"])
        self.assertFalse(status["analysis_enabled"])
        self.app.stop_screen_monitor()


def io_bytes(data: bytes):
    import io

    return io.BytesIO(data)


if __name__ == "__main__":
    unittest.main()
