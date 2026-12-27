"""Phase 2 tests: config, adapter plumbing, path guard, safe TTS, history wiring."""

from __future__ import annotations

import base64
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from jo_ai.agent.config import Config
from jo_ai.agent.history import ChatHistory
from jo_ai.app import JOApp
from jo_ai.models.geniex_adapter import GenieXAdapter
from jo_ai.security.path_guard import (
    PathGuardError,
    safe_join,
    validate_no_symlink_escape,
)
from jo_ai.ui.floating_bar import FloatingBar, apply_core_settings


class _FakeResponse:
    def __init__(self, body: str, status: int = 200) -> None:
        self._body = body.encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *exc) -> bool:
        return False


class ConfigTests(unittest.TestCase):
    def test_defaults_include_new_inference_and_ui_keys(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            cfg = Config(Path(tmp) / "missing.json")
            self.assertEqual(cfg.geniex_url, "http://127.0.0.1:18181")
            self.assertEqual(cfg.geniex_timeout, 120)
            self.assertEqual(cfg.theme, "dark")
            self.assertEqual(cfg.capture_mode, "full_screen")
            self.assertEqual(cfg.capture_interval, 4)
            self.assertEqual(cfg.allowed_folders, [])
            params = cfg.generation_params
            self.assertEqual(set(params), {"temperature", "top_p", "max_tokens"})

    def test_generation_params_are_clamped_and_invalid_url_falls_back(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            cfg = Config(Path(tmp) / "config.json")
            cfg.data.update({
                "temperature": 9,
                "top_p": -3,
                "max_tokens": 999999,
                "top_k": 40,
                "geniex_url": "ftp://evil.example",
                "geniex_timeout": 1,
                "capture_interval": 0,
                "theme": "neon",
                "cursor_speed": "warp",
            })
            params = cfg.generation_params
            self.assertEqual(params["temperature"], 2.0)
            self.assertEqual(params["top_p"], 0.0)
            self.assertEqual(params["max_tokens"], 4096)
            self.assertEqual(params["top_k"], 40)
            self.assertEqual(cfg.geniex_url, "http://127.0.0.1:18181")
            self.assertEqual(cfg.geniex_timeout, 5)
            self.assertEqual(cfg.capture_interval, 1)
            self.assertEqual(cfg.theme, "dark")
            self.assertEqual(cfg.cursor_speed, "balanced")

    def test_save_and_reload_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            path = Path(tmp) / "sub" / "config.json"
            cfg = Config(path)
            cfg.set("model_id", "qualcomm/Qwen3-VL-4B-Instruct")
            cfg.set("temperature", 0.2)
            cfg.set("geniex_url", "http://127.0.0.1:18181/")
            again = Config(path)
            self.assertEqual(again.get("model_id"), "qualcomm/Qwen3-VL-4B-Instruct")
            self.assertEqual(again.get("temperature"), 0.2)
            self.assertEqual(again.geniex_url, "http://127.0.0.1:18181")


class AdapterTests(unittest.TestCase):
    def test_vlm_capability_and_local_endpoint_detection(self) -> None:
        vision = GenieXAdapter("qualcomm/Qwen3-VL-4B-Instruct:W4A16")
        text = GenieXAdapter("qualcomm/Qwen3-4B-Instruct-2507")
        remote = GenieXAdapter(
            "qualcomm/Qwen3-VL-4B-Instruct",
            base_url="https://models.example.com",
        )

        self.assertTrue(vision.supports_images())
        self.assertTrue(vision.is_local_endpoint)
        self.assertFalse(text.supports_images())
        self.assertFalse(remote.is_local_endpoint)

    def test_payload_uses_configured_url_params_and_reasoning_fallback(self) -> None:
        adapter = GenieXAdapter(
            "qualcomm/Qwen3-VL-4B-Instruct",
            base_url="http://127.0.0.1:18181/",
            timeout=30,
            temperature=0.3,
            top_p=0.8,
            top_k=20,
            max_tokens=256,
        )
        captured = {}

        def fake_urlopen(request, timeout=None):
            captured["url"] = request.full_url
            captured["payload"] = json.loads(request.data.decode("utf-8"))
            captured["timeout"] = timeout
            return _FakeResponse(
                '{"choices":[{"message":{"content":"","reasoning_content":"  hi from qwen3  "}}]}'
            )

        with patch("jo_ai.models.geniex_adapter.urlopen", side_effect=fake_urlopen):
            reply = adapter.chat([{"role": "user", "content": "hello"}])

        self.assertEqual(reply, "hi from qwen3")
        self.assertEqual(captured["url"], "http://127.0.0.1:18181/v1/chat/completions")
        self.assertEqual(captured["timeout"], 30)
        payload = captured["payload"]
        self.assertEqual(payload["model"], "qualcomm/Qwen3-VL-4B-Instruct")
        self.assertEqual(payload["temperature"], 0.3)
        self.assertEqual(payload["top_p"], 0.8)
        self.assertEqual(payload["top_k"], 20)
        self.assertEqual(payload["max_tokens"], 256)
        self.assertFalse(payload["stream"])

    def test_chat_preserves_openai_image_content_parts(self) -> None:
        adapter = GenieXAdapter("qualcomm/Qwen3-VL-4B-Instruct")
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this."},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,c2FtcGxl"},
                },
            ],
        }]
        captured = {}

        def fake_urlopen(request, timeout=None):
            captured["payload"] = json.loads(request.data.decode("utf-8"))
            return _FakeResponse('{"choices":[{"message":{"content":"A window."}}]}')

        with patch("jo_ai.models.geniex_adapter.urlopen", side_effect=fake_urlopen):
            self.assertEqual(adapter.chat(messages), "A window.")

        self.assertEqual(captured["payload"]["messages"], messages)

    def test_omits_top_k_when_zero_and_uses_overrides(self) -> None:
        adapter = GenieXAdapter("m", temperature=0.5, top_p=None, top_k=0, max_tokens=100)
        payload = adapter._build_payload([], max_tokens=None, temperature=None, stream=False)
        self.assertNotIn("top_k", payload)
        self.assertNotIn("top_p", payload)
        payload = adapter._build_payload([], max_tokens=42, temperature=0.1, stream=False)
        self.assertEqual(payload["max_tokens"], 42)
        self.assertEqual(payload["temperature"], 0.1)

    def test_health_reports_models_and_unreachable_errors(self) -> None:
        adapter = GenieXAdapter("qualcomm/Qwen3-VL-4B-Instruct")

        with patch(
            "jo_ai.models.geniex_adapter.urlopen",
            return_value=_FakeResponse(
                '{"data":[{"id":"qualcomm/Qwen3-VL-4B-Instruct:W4A16"},{"id":"qualcomm/Qwen3-0.6B:W4A16"}]}'
            ),
        ):
            health = adapter.health()
        self.assertTrue(health["ok"])
        self.assertTrue(health["model_loaded"])
        self.assertEqual(len(health["models"]), 2)

        with patch("jo_ai.models.geniex_adapter.urlopen", side_effect=URLError("refused")):
            health = adapter.health()
        self.assertFalse(health["ok"])
        self.assertIn("Could not reach GenieX server", health["error"])

    def test_http_error_raises_runtime_error_without_cloud_fallback(self) -> None:
        adapter = GenieXAdapter("m")
        error = HTTPError(
            "http://127.0.0.1:18181/v1/chat/completions",
            500,
            "Server Error",
            {},
            io.BytesIO(b'{"error":"model load failed"}'),
        )
        with patch("jo_ai.models.geniex_adapter.urlopen", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, "GenieX HTTP 500"):
                adapter.chat([{"role": "user", "content": "x"}])

    def test_rejects_non_http_base_url(self) -> None:
        with self.assertRaises(ValueError):
            GenieXAdapter("m", base_url="ftp://127.0.0.1:18181")


class PathGuardTests(unittest.TestCase):
    def test_safe_join_still_blocks_escapes(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            self.assertEqual(safe_join(root, "a/b.txt"), (root / "a" / "b.txt").resolve())
            with self.assertRaises(PathGuardError):
                safe_join(root, "../outside.txt")
            with self.assertRaises(PathGuardError):
                safe_join(root, str(root / "abs.txt"))

    def test_validate_symlink_escape_raises_only_when_escaping(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp).resolve()
            outside = root.parent / "elsewhere"
            link = root / "link"

            with patch.object(Path, "is_symlink", autospec=True, side_effect=lambda self: self == link):
                with patch.object(Path, "resolve", autospec=True, side_effect=lambda self, strict=False: outside if self == link else Path(os.path.normpath(str(self)))):
                    with self.assertRaises(PathGuardError):
                        validate_no_symlink_escape(link / "file.txt", root)

            target = root / "link"
            other = root / "target"
            with patch.object(Path, "is_symlink", autospec=True, side_effect=lambda self: self == target):
                with patch.object(Path, "resolve", autospec=True, side_effect=lambda self, strict=False: other if self == target else Path(os.path.normpath(str(self)))):
                    validate_no_symlink_escape(root / "link", root)  # inside root: allowed

            with patch.object(Path, "is_symlink", return_value=False):
                validate_no_symlink_escape(root / "plain.txt", root)


class TtsSafetyTests(unittest.TestCase):
    def test_fallback_passes_text_through_environment_not_script(self) -> None:
        from jo_ai.voice import tts

        payload = 'quote " and $(calc) `x` ; rm -rf'
        with patch.dict(sys.modules, {"win32com": None, "win32com.client": None}):
            with patch("jo_ai.voice.tts.subprocess.run") as run:
                tts.speak(payload)

        run.assert_called_once()
        args, kwargs = run.call_args
        command = args[0]
        self.assertEqual(command[0], "powershell")
        self.assertIn("-EncodedCommand", command)
        self.assertNotIn(payload, " ".join(command))
        self.assertEqual(kwargs["env"]["JO_TTS_TEXT"], payload)
        self.assertNotIn(payload, kwargs["env"].get("PATH", ""))


class HistoryTests(unittest.TestCase):
    def test_messages_and_actions_persist_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db = Path(tmp) / "history.db"
            history = ChatHistory(db)
            first_session = history.session_id
            history.record("user", "hello")
            history.record("assistant", "hi there")
            history.record_action("write_file", "completed", approved=True, summary="Wrote a.py")
            history.close()

            reopened = ChatHistory(db)
            self.assertTrue(reopened.use_session(first_session))
            messages = reopened.messages()
            self.assertEqual([(m["role"], m["content"]) for m in messages], [("user", "hello"), ("assistant", "hi there")])
            actions = reopened.actions()
            self.assertEqual(actions[0]["tool_name"], "write_file")
            self.assertEqual(actions[0]["approved"], 1)
            self.assertIn(first_session, [s["id"] for s in reopened.sessions()])
            reopened.close()


class AppWiringTests(unittest.TestCase):
    def test_capsule_shutdown_stops_worker_thread(self) -> None:
        qt_app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            core = JOApp(
                tmp,
                config=Config(Path(tmp) / "config.json"),
                history_db_path=str(Path(tmp) / "h.db"),
            )
            capsule = FloatingBar(core)
            self.assertTrue(capsule._thread.isRunning())

            capsule.shutdown()

            self.assertFalse(capsule._thread.isRunning())
            capsule.close()
            core.history.close()
        self.assertIsInstance(qt_app, QApplication)

    def test_vision_command_sends_ephemeral_image_only_to_local_vlm(self) -> None:
        screenshot = b"\x89PNG\r\n\x1a\nsynthetic"

        class FakeModel:
            is_local_endpoint = True

            def __init__(self) -> None:
                self.messages = None

            def supports_images(self) -> bool:
                return True

            def chat(self, messages, max_tokens=None, temperature=None):
                self.messages = messages
                return "A sample app window."

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            cfg = Config(Path(tmp) / "config.json")
            app = JOApp(
                tmp,
                config=cfg,
                enable_desktop=True,
                history_db_path=str(Path(tmp) / "h.db"),
            )
            model = FakeModel()
            app.model = model

            from PIL import Image
            from jo_ai.vision.capture import Frame

            shot_path = Path(tmp) / "vision-shot.png"
            Image.new("RGB", (64, 48), "blue").save(shot_path)
            frame = Frame(
                path=str(shot_path), sha256="x", width=64, height=48,
                original_width=64, original_height=48, bytes=shot_path.stat().st_size,
                captured_at=0.0, mode="active_window", monitor=1, label="window",
            )
            with patch.object(app, "capture_screen_frame", return_value=frame) as capture:
                reply = app.handle_request("/vision What is visible?")

            self.assertEqual(reply, "A sample app window.")
            capture.assert_called_once_with(mode="active_window", monitor=None)
            self.assertEqual(
                model.messages[-1]["content"][0],
                {"type": "text", "text": "What is visible?"},
            )
            # Images are passed to GenieX as a local absolute file path (no binary in memory/history).
            encoded = model.messages[-1]["content"][1]["image_url"]["url"]
            self.assertEqual(encoded, str(shot_path))
            self.assertTrue(Path(encoded).is_absolute())
            self.assertNotIn(str(shot_path), str(app.memory.messages))
            self.assertEqual(app.memory.messages[0]["content"], "What is visible?")
            app.history.close()

    def test_vision_command_requires_screen_permission_and_vlm(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            cfg = Config(Path(tmp) / "config.json")
            app = JOApp(
                tmp,
                config=cfg,
                enable_desktop=False,
                history_db_path=str(Path(tmp) / "h.db"),
            )
            self.assertIn("Screen access is disabled", app.handle_request("/vision"))
            app.history.close()

            cfg.set("model_id", "qualcomm/Qwen3-4B-Instruct-2507")
            denied = JOApp(
                tmp,
                config=cfg,
                enable_desktop=True,
                history_db_path=str(Path(tmp) / "h2.db"),
            )
            self.assertIn("does not support images", denied.handle_request("/vision"))
            denied.history.close()

            local_only = JOApp(
                tmp,
                config=Config(Path(tmp) / "config.json"),
                enable_desktop=True,
                history_db_path=str(Path(tmp) / "h3.db"),
            )
            local_only.model = GenieXAdapter(
                "qualcomm/Qwen3-VL-4B-Instruct",
                base_url="https://models.example.com",
            )
            with patch.object(local_only, "capture_screen_frame") as capture:
                self.assertIn(
                    "local GenieX endpoint",
                    local_only.handle_request("/vision"),
                )
                capture.assert_not_called()
            local_only.history.close()

    def test_screen_capture_uses_mss_and_is_bounded(self) -> None:
        import types
        from PIL import Image

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            cfg = Config(Path(tmp) / "config.json")
            app = JOApp(
                tmp,
                config=cfg,
                enable_desktop=True,
                history_db_path=str(Path(tmp) / "h.db"),
            )
            app.screen_dir = str(Path(tmp) / "shots")
            sample = Image.new("RGB", (2560, 1440), "blue")
            grabbed = []

            class FakeShot:
                size = sample.size
                rgb = sample.tobytes()

            class FakeSct:
                monitors = [{"left": 0, "top": 0, "width": 3840, "height": 1440},
                            {"left": 0, "top": 0, "width": 2560, "height": 1440}]

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    return False

                def grab(self, region):
                    grabbed.append(dict(region))
                    return FakeShot()

            fake_mss = types.SimpleNamespace(MSS=lambda: FakeSct())
            with patch.dict(sys.modules, {"mss": fake_mss}):
                png = app.capture_screen_png()

            self.assertEqual(grabbed, [{"left": 0, "top": 0, "width": 2560, "height": 1440}])
            self.assertTrue(png.startswith(b"\x89PNG"))
            with Image.open(io.BytesIO(png)) as captured:
                self.assertLessEqual(captured.width, 1280)
                self.assertLessEqual(captured.height, 960)
                self.assertEqual(captured.size, (1280, 720))
            # Only the latest frame metadata lives in memory; old screenshots are pruned.
            self.assertEqual(len(list((Path(tmp) / "shots").glob("jo-screen-*.png"))), 1)
            app.history.close()

    def test_handle_request_records_history_and_clears_into_new_session(self) -> None:
        class FakeModel:
            def chat(self, messages, max_tokens=None, temperature=None):
                return "Hi from local model"

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            cfg = Config(Path(tmp) / "config.json")
            app = JOApp(tmp, config=cfg, history_db_path=str(Path(tmp) / "h.db"))
            app.model = FakeModel()
            old_session = app.history.session_id

            reply = app.handle_request("hello there")
            self.assertEqual(reply, "Hi from local model")
            rows = app.history.messages()
            self.assertEqual([(r["role"], r["content"]) for r in rows], [("user", "hello there"), ("assistant", "Hi from local model")])

            cleared = app.handle_request("/clear")
            self.assertIn("cleared", cleared)
            self.assertNotEqual(app.history.session_id, old_session)
            self.assertEqual(app.history.messages(), [])

    def test_reload_model_builds_adapter_from_config(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            cfg = Config(Path(tmp) / "config.json")
            cfg.data.update({
                "geniex_url": "http://127.0.0.1:18181",
                "geniex_timeout": 45,
                "temperature": 0.25,
                "top_p": 0.75,
                "top_k": 12,
                "max_tokens": 300,
            })
            app = JOApp(tmp, config=cfg, history_db_path=str(Path(tmp) / "h.db"))
            app.reload_model("qualcomm/Qwen3-VL-4B-Instruct")
            self.assertEqual(app.model_id, "qualcomm/Qwen3-VL-4B-Instruct")
            self.assertEqual(app.model.base_url, "http://127.0.0.1:18181")
            payload = app.model._build_payload([], max_tokens=None, temperature=None, stream=False)
            self.assertEqual(payload["temperature"], 0.25)
            self.assertEqual(payload["top_p"], 0.75)
            self.assertEqual(payload["top_k"], 12)
            self.assertEqual(payload["max_tokens"], 300)
            self.assertEqual(cfg.get("model_id"), "qualcomm/Qwen3-VL-4B-Instruct")

    def test_set_workspace_rebinds_tools_and_rejects_missing_dir(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            first = Path(tmp) / "one"
            second = Path(tmp) / "two"
            first.mkdir()
            second.mkdir()
            cfg = Config(Path(tmp) / "config.json")
            app = JOApp(str(first), config=cfg, history_db_path=str(Path(tmp) / "h.db"))
            app.set_workspace(str(second))
            self.assertEqual(app.workspace_root, second.resolve())
            self.assertEqual(app.write_tool.workspace_root, second.resolve())
            self.assertEqual(app.terminal.workspace_root, second.resolve())
            self.assertEqual(cfg.get("workspace"), str(second.resolve()))
            with self.assertRaises(ValueError):
                app.set_workspace(str(Path(tmp) / "missing"))


class ApplySettingsTests(unittest.TestCase):
    def test_empty_or_invalid_workspace_does_not_crash_and_keeps_workspace(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            cfg = Config(Path(tmp) / "config.json")
            app = JOApp(tmp, config=cfg, history_db_path=str(Path(tmp) / "h.db"))
            original_ws = app.workspace_root

            apply_core_settings(
                app,
                cfg,
                workspace="",
                model="qualcomm/Qwen3-4B-Instruct-2507",
                voice_tts=True,
                microphone=False,
                action_speed="fast",
                cursor_speed="slow",
                custom_instructions="Be brief",
                pause_on_user_input=False,
            )

            self.assertEqual(app.workspace_root, original_ws)
            self.assertEqual(app.model_id, "qualcomm/Qwen3-4B-Instruct-2507")
            self.assertTrue(app.enable_voice)
            self.assertFalse(app.enable_microphone)
            self.assertEqual(cfg.get("action_speed"), "fast")
            self.assertEqual(cfg.get("cursor_speed"), "slow")
            self.assertEqual(cfg.get("custom_instructions"), "Be brief")
            self.assertFalse(app.task_controller.pause_on_user_input)
            self.assertEqual(app.action_executor.action_delay, cfg.action_delay)

            apply_core_settings(
                app,
                cfg,
                workspace=str(Path(tmp) / "does-not-exist"),
                model="",
                voice_tts=False,
                microphone=True,
                action_speed="deliberate",
                cursor_speed="balanced",
                custom_instructions="",
                pause_on_user_input=True,
            )
            self.assertEqual(app.workspace_root, original_ws)
            self.assertEqual(app.model_id, "qualcomm/Qwen3-4B-Instruct-2507")
            self.assertEqual(cfg.get("action_speed"), "deliberate")


if __name__ == "__main__":
    unittest.main()
