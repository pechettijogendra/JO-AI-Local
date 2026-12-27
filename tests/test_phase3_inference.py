"""Phase 3 tests: GenieX streaming, VLM image payloads, status/connection."""

from __future__ import annotations

import io
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from jo_ai.agent.config import Config
from jo_ai.app import JOApp
from jo_ai.models.geniex_adapter import (
    GenieXAdapter,
    GenieXError,
    build_user_content,
    is_vision_model,
)


class _JsonResponse:
    def __init__(self, body: str, status: int = 200) -> None:
        self._body = body.encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_JsonResponse":
        return self

    def __exit__(self, *exc) -> bool:
        return False


class _StreamResponse:
    def __init__(self, lines: list[str], cancel_after: int | None = None, event=None) -> None:
        self._lines = lines
        self._cancel_after = cancel_after
        self._event = event

    def __enter__(self) -> "_StreamResponse":
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def __iter__(self):
        for i, line in enumerate(self._lines):
            if self._event is not None and i == self._cancel_after:
                self._event.set()
            yield (line + "\n").encode("utf-8")


def _sse(delta: dict, finish: str | None = None) -> str:
    return "data:" + json.dumps(
        {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
    )


class _FakeModel:
    def __init__(self, reply: str = "streamed reply") -> None:
        self.reply = reply
        self.calls: list[dict] = []
        self.base_url = "http://127.0.0.1:18181"
        self.supports_images_result = True
        self.is_local_endpoint = True

    def supports_images(self) -> bool:
        return self.supports_images_result

    def chat(self, messages, max_tokens=None, temperature=None):
        self.calls.append({"stream": False, "messages": messages, "max_tokens": max_tokens, "temperature": temperature})
        return self.reply

    def chat_stream(self, messages, *, max_tokens=None, temperature=None, on_delta=None, cancel_event=None):
        self.calls.append({"stream": True, "messages": messages, "max_tokens": max_tokens, "temperature": temperature})
        for piece in self.reply.split(" "):
            if cancel_event is not None and cancel_event.is_set():
                break
            if on_delta is not None:
                on_delta(piece + " ")
        return self.reply


class StreamingAdapterTests(unittest.TestCase):
    def test_stream_parses_content_and_reasoning_deltas_until_done(self) -> None:
        lines = [
            _sse({"role": "assistant", "content": ""}),
            _sse({"reasoning_content": "thinking "}),
            _sse({"content": "Hello"}),
            ": keepalive",
            "",
            _sse({"content": " world"}),
            _sse({}, finish="stop"),
            "data:[DONE]",
        ]
        adapter = GenieXAdapter("qualcomm/Qwen3-VL-4B-Instruct", temperature=0.2, max_tokens=64)
        captured = {}

        def fake_urlopen(request, timeout=None):
            captured["payload"] = json.loads(request.data.decode("utf-8"))
            return _StreamResponse(lines)

        deltas: list[str] = []
        with patch("jo_ai.models.geniex_adapter.urlopen", side_effect=fake_urlopen):
            reply = adapter.chat_stream(
                [{"role": "user", "content": "hi"}], on_delta=deltas.append
            )

        self.assertEqual(reply, "Hello world")
        self.assertEqual(deltas, ["thinking ", "Hello", " world"])
        self.assertTrue(captured["payload"]["stream"])
        self.assertEqual(captured["payload"]["max_tokens"], 64)
        self.assertEqual(captured["payload"]["temperature"], 0.2)

    def test_stream_stops_when_cancel_event_is_set(self) -> None:
        event = threading.Event()
        lines = [
            _sse({"content": "one "}),
            _sse({"content": "two "}),
            _sse({"content": "three"}),
            "data:[DONE]",
        ]
        adapter = GenieXAdapter("m")
        deltas: list[str] = []
        with patch(
            "jo_ai.models.geniex_adapter.urlopen",
            return_value=_StreamResponse(lines, cancel_after=1, event=event),
        ):
            reply = adapter.chat_stream(
                [{"role": "user", "content": "hi"}], on_delta=deltas.append, cancel_event=event
            )
        self.assertEqual(reply, "one")
        self.assertEqual(deltas, ["one "])

    def test_stream_http_error_raises_structured_error(self) -> None:
        err = HTTPError(
            "http://127.0.0.1:18181/v1/chat/completions",
            400,
            "Bad Request",
            {},
            io.BytesIO(b'{"error":"bad image"}'),
        )
        adapter = GenieXAdapter("m")
        with patch("jo_ai.models.geniex_adapter.urlopen", side_effect=err):
            with self.assertRaises(GenieXError) as ctx:
                adapter.chat_stream([{"role": "user", "content": "x"}])
        self.assertEqual(ctx.exception.kind, "http")
        self.assertEqual(ctx.exception.status, 400)
        self.assertIn("bad image", str(ctx.exception))

    def test_stream_offline_raises_structured_error(self) -> None:
        adapter = GenieXAdapter("m")
        with patch("jo_ai.models.geniex_adapter.urlopen", side_effect=URLError("refused")):
            with self.assertRaises(GenieXError) as ctx:
                adapter.chat_stream([{"role": "user", "content": "x"}])
        self.assertEqual(ctx.exception.kind, "offline")
        self.assertIn("geniex serve", str(ctx.exception))

    def test_stream_empty_raises_invalid_response(self) -> None:
        adapter = GenieXAdapter("m")
        with patch(
            "jo_ai.models.geniex_adapter.urlopen",
            return_value=_StreamResponse(["data:[DONE]"]),
        ):
            with self.assertRaises(GenieXError) as ctx:
                adapter.chat_stream([{"role": "user", "content": "x"}])
        self.assertEqual(ctx.exception.kind, "invalid_response")


class VisionPayloadTests(unittest.TestCase):
    def test_is_vision_model(self) -> None:
        self.assertTrue(is_vision_model("qualcomm/Qwen3-VL-4B-Instruct"))
        self.assertTrue(is_vision_model("qualcomm/Qwen3-VL-4B-Instruct:W4A16"))
        self.assertFalse(is_vision_model("qualcomm/Qwen3-4B-Instruct-2507"))
        self.assertFalse(is_vision_model("qualcomm/Qwen3-0.6B"))

    def test_build_user_content_plain_and_images(self) -> None:
        self.assertEqual(build_user_content("hello"), "hello")
        self.assertEqual(build_user_content("hello", []), "hello")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            img = Path(tmp) / "shot.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\n")
            content = build_user_content("what is this?", [str(img), "https://example.invalid/x.png", "data:image/png;base64,AAAA"])
        self.assertIsInstance(content, list)
        self.assertEqual(content[0], {"type": "text", "text": "what is this?"})
        self.assertEqual(content[1]["type"], "image_url")
        self.assertEqual(content[1]["image_url"]["url"], str(img.resolve()))
        self.assertEqual(content[2]["image_url"]["url"], "https://example.invalid/x.png")
        self.assertEqual(content[3]["image_url"]["url"], "data:image/png;base64,AAAA")

    def test_build_user_content_rejects_missing_file(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            with self.assertRaises(ValueError):
                build_user_content("q", [str(Path(tmp) / "missing.png")])

    def test_supports_images_and_local_endpoint(self) -> None:
        vlm = GenieXAdapter("qualcomm/Qwen3-VL-4B-Instruct")
        text = GenieXAdapter("qualcomm/Qwen3-4B-Instruct-2507")
        self.assertTrue(vlm.supports_images())
        self.assertFalse(text.supports_images())
        self.assertTrue(vlm.is_local_endpoint)
        self.assertTrue(GenieXAdapter("m", base_url="http://localhost:18181").is_local_endpoint)
        self.assertTrue(GenieXAdapter("m", base_url="http://[::1]:18181").is_local_endpoint)
        self.assertFalse(GenieXAdapter("m", base_url="http://192.168.1.50:18181").is_local_endpoint)
        self.assertFalse(GenieXAdapter("m", base_url="https://api.example.com").is_local_endpoint)

    def test_health_matches_precision_suffix_and_test_connection_message(self) -> None:
        adapter = GenieXAdapter("qualcomm/Qwen3-VL-4B-Instruct")
        body = '{"data":[{"id":"qualcomm/Qwen3-VL-4B-Instruct:W4A16"},{"id":"qualcomm/Qwen3-0.6B:W4A16"}]}'
        with patch("jo_ai.models.geniex_adapter.urlopen", return_value=_JsonResponse(body)):
            health = adapter.test_connection()
        self.assertTrue(health["ok"])
        self.assertTrue(health["model_loaded"])
        self.assertTrue(health["vision"])
        self.assertIn("is available", health["message"])

    def test_test_connection_reports_missing_model(self) -> None:
        adapter = GenieXAdapter("qualcomm/Not-Cached")
        body = '{"data":[{"id":"qualcomm/Qwen3-0.6B:W4A16"}]}'
        with patch("jo_ai.models.geniex_adapter.urlopen", return_value=_JsonResponse(body)):
            health = adapter.test_connection()
        self.assertTrue(health["ok"])
        self.assertFalse(health["model_loaded"])
        self.assertIn("is not listed", health["message"])


class AppInferenceTests(unittest.TestCase):
    def _make_app(self, tmp: str, model_id: str = "qualcomm/Qwen3-VL-4B-Instruct"):
        cfg = Config(Path(tmp) / "config.json")
        cfg.data.update({"model_id": model_id, "temperature": 0.4, "max_tokens": 123})
        app = JOApp(tmp, config=cfg, history_db_path=str(Path(tmp) / "h.db"))
        fake = _FakeModel()
        app.model = fake
        return app, fake

    def test_handle_request_streams_deltas_and_records_full_reply(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            app, fake = self._make_app(tmp)
            deltas: list[str] = []
            reply = app.handle_request("Tell me a fun fact", on_delta=deltas.append)
            self.assertEqual(reply, "streamed reply")
            self.assertTrue(fake.calls[0]["stream"])
            self.assertEqual(fake.calls[0]["max_tokens"], 123)
            self.assertEqual(fake.calls[0]["temperature"], 0.4)
            self.assertEqual("".join(deltas), "streamed reply ")
            rows = app.history.messages()
            self.assertEqual(rows[-1]["content"], "streamed reply")

    def test_handle_request_attaches_images_to_current_user_turn(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            app, fake = self._make_app(tmp)
            img = Path(tmp) / "shot.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\n")
            app.handle_request("What is on this image?", images=[str(img)])
            user_msg = fake.calls[0]["messages"][-1]
            self.assertEqual(user_msg["role"], "user")
            self.assertIsInstance(user_msg["content"], list)
            self.assertEqual(user_msg["content"][0]["text"], "What is on this image?")
            self.assertEqual(user_msg["content"][1]["image_url"]["url"], str(img.resolve()))
            # Persisted memory text stays plain (no binary payload in history).
            self.assertEqual(app.history.messages()[-2]["content"], "What is on this image?")

    def test_handle_request_missing_image_returns_error_and_drops_turn(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            app, fake = self._make_app(tmp)
            reply = app.handle_request("q", images=[str(Path(tmp) / "nope.png")])
            self.assertIn("Image error", reply)
            self.assertEqual(fake.calls, [])
            self.assertEqual(app.history.messages(), [])

    def test_handle_request_model_error_returns_friendly_message(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            app, fake = self._make_app(tmp)

            def fail(*args, **kwargs):
                raise GenieXError("Could not reach GenieX server at http://127.0.0.1:18181", kind="offline")

            fake.chat = fail
            reply = app.handle_request("hello there")
            self.assertIn("Model error", reply)
            self.assertIn("Could not reach GenieX server", reply)
            # Failed turn dropped from memory/history so it does not poison context.
            self.assertEqual(app.history.messages(), [])

    def test_handle_request_without_callbacks_uses_non_streaming(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            app, fake = self._make_app(tmp)
            reply = app.handle_request("hello there")
            self.assertEqual(reply, "streamed reply")
            self.assertFalse(fake.calls[0]["stream"])

    def test_ask_about_images_success_and_guards(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            app, fake = self._make_app(tmp)
            img = Path(tmp) / "shot.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\n")

            reply = app.ask_about_images("What is shown?", [str(img)], use_memory=False)
            self.assertEqual(reply, "streamed reply")
            msg = fake.calls[-1]["messages"][-1]
            self.assertIsInstance(msg["content"], list)
            self.assertEqual(msg["content"][1]["type"], "image_url")
            # use_memory=False must not pollute chat history.
            self.assertEqual(app.history.messages(), [])

            fake.supports_images_result = False
            with self.assertRaisesRegex(RuntimeError, "does not support images"):
                app.ask_about_images("q", [str(img)])
            fake.supports_images_result = True
            fake.is_local_endpoint = False
            with self.assertRaisesRegex(RuntimeError, "local GenieX endpoint"):
                app.ask_about_images("q", [str(img)])
            fake.is_local_endpoint = True
            with self.assertRaises(ValueError):
                app.ask_about_images("q", [])

    def test_app_status_helpers_delegate_to_model(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            app, fake = self._make_app(tmp)
            self.assertEqual(app.list_models(), [])
            health = app.health()
            self.assertEqual(health["model_id"], "qualcomm/Qwen3-VL-4B-Instruct")
            self.assertTrue(health["vision"])
            result = app.test_connection()
            self.assertIn("message", result)


if __name__ == "__main__":
    unittest.main()
