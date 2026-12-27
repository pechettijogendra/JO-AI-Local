"""JO AI application core — full desktop agent with memory and workspace context.

Design:
  • Multi-turn conversation memory (bounded for 16 GB RAM / small context)
  • Compact workspace context (tree + relevant file snippets)
  • Plain chat by default; structured actions only for clear action requests
  • Deterministic local intent parser for common coding tasks (reliable on 0.6B)
  • Model text is never discarded; failed actions never replace the reply
  • All actions pass through approval_callback before execution
"""

from __future__ import annotations

import base64
import logging
import re
import sys
import threading
from io import BytesIO
from pathlib import Path
from typing import Callable, Optional

from jo_ai.models.geniex_adapter import GenieXAdapter, build_user_content
from jo_ai.agent.session import SessionMemory, ContextBuilder
from jo_ai.agent.config import Config
from jo_ai.agent.history import ChatHistory
from jo_ai.agent.task_control import TaskController
from jo_ai.tools.filesystem import workspace_tree
from jo_ai.tools.write_tool import WriteTool
from jo_ai.tools.terminal import TerminalTool
from jo_ai.tools.git_tools import GitTools
from jo_ai.desktop_uia import DesktopUIA, HAS_UIA
from jo_ai.actions import ActionExecutor
from jo_ai.voice.tts import speak, stop_speech
from jo_ai.voice.stt import listen_once

logger = logging.getLogger("jo_ai.app")

ACTION_KEYWORDS = (
    "create", "write", "make a file", "make a script", "generate a file",
    "edit", "modify", "patch", "fix the file", "delete",
    "run ", "execute", "start ", "launch ", "pytest", "npm test",
    "click", "press", "type ", "scroll", "focus",
    "commit", "push", "git ",
    "screenshot", "capture screen", "take a screenshot",
)


class JOApp:
    """JO AI main application — local-first desktop coding assistant."""

    def __init__(
        self,
        workspace_root: str,
        model_id: str | None = None,
        journal_path: str | None = None,
        enable_voice: bool = False,
        enable_desktop: bool = False,
        approval_callback: Optional[Callable[[str], bool]] = None,
        config: Optional[Config] = None,
        task_controller: Optional[TaskController] = None,
        step_callback: Optional[Callable[[str], None]] = None,
        enable_microphone: bool = True,
        history: Optional[ChatHistory] = None,
        history_db_path: str | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve(strict=False)
        self.config = config or Config()
        self.model_id = model_id or str(self.config.get("model_id") or "qualcomm/Qwen3-VL-4B-Instruct")
        self.enable_voice = enable_voice
        self.enable_desktop = enable_desktop and bool(self.config.get("screen_permission", True))
        self.enable_microphone = enable_microphone
        self.task_controller = task_controller or TaskController(
            pause_on_user_input=bool(self.config.get("pause_on_user_input", True))
        )
        self.step_callback = step_callback

        self.model = self._make_adapter(self.model_id)
        self.memory = SessionMemory(max_turns=6)
        self.context = ContextBuilder(str(self.workspace_root))
        self.journal_path = journal_path

        self.history: Optional[ChatHistory] = history
        if self.history is None:
            try:
                self.history = ChatHistory(history_db_path)
            except Exception:  # noqa: BLE001
                logger.exception("Chat history database unavailable; continuing in memory only.")
                self.history = None

        self.write_tool = WriteTool(str(self.workspace_root), journal_path=journal_path)
        self.terminal = TerminalTool(str(self.workspace_root))
        self.git = GitTools(str(self.workspace_root))

        self.desktop: Optional[DesktopUIA] = None
        if self.enable_desktop and HAS_UIA:
            try:
                self.desktop = DesktopUIA()
            except Exception:
                self.desktop = None

        self.action_executor = ActionExecutor(
            write_tool=self.write_tool,
            terminal=self.terminal,
            git=self.git,
            desktop=self.desktop,
            approval_callback=approval_callback,
            task_controller=self.task_controller,
            step_callback=step_callback,
            action_delay=self.config.action_delay,
        )

    # ---------- Configuration / lifecycle ----------

    def _make_adapter(self, model_id: str) -> GenieXAdapter:
        """Create the local GenieX adapter from current config values."""
        params = self.config.generation_params
        return GenieXAdapter(
            model_id=model_id,
            base_url=self.config.geniex_url,
            timeout=self.config.geniex_timeout,
            temperature=params["temperature"],
            top_p=params.get("top_p"),
            top_k=params.get("top_k"),
            max_tokens=params["max_tokens"],
        )

    def reload_model(self, model_id: str | None = None, *, save: bool = True) -> None:
        """Rebuild the GenieX adapter (server URL, timeout, sampling params)."""
        model_id = (model_id or self.model_id or "").strip()
        if not model_id:
            raise ValueError("Model ID cannot be empty.")
        self.model_id = model_id
        self.model = self._make_adapter(model_id)
        if save:
            cfg = getattr(self, "config", None)
            if cfg is not None and model_id != cfg.get("model_id"):
                cfg.set("model_id", model_id)

    def reload_inference_settings(self) -> None:
        """Rebuild the adapter after URL/timeout/generation settings changed."""
        if getattr(self, "model_id", ""):
            self.model = self._make_adapter(self.model_id)

    def set_workspace(self, workspace_root: str, *, save: bool = True) -> None:
        """Switch workspace and rebind file, terminal and git tools safely."""
        path = Path(workspace_root).resolve(strict=False)
        if not path.is_dir():
            raise ValueError(f"Workspace folder does not exist: {workspace_root}")
        self.workspace_root = path
        self.write_tool = WriteTool(str(path), journal_path=getattr(self, "journal_path", None))
        self.terminal = TerminalTool(str(path))
        self.git = GitTools(str(path))
        self.action_executor.write_tool = self.write_tool
        self.action_executor.terminal = self.terminal
        self.action_executor.git = self.git
        self.context = ContextBuilder(str(path))
        self.memory.clear()
        if self.history is not None:
            try:
                self.history.record("system", f"Workspace switched to {path}")
            except Exception:  # noqa: BLE001
                logger.exception("Could not record workspace switch.")
        if save:
            cfg = getattr(self, "config", None)
            if cfg is not None:
                cfg.set("workspace", str(path))

    def _remember(self, role: str, content: str) -> str | None:
        """Add to in-memory turns and best-effort SQLite history.

        Returns the persisted history message ID (or None).
        """
        try:
            self.memory.add(role, content)
        except Exception:  # noqa: BLE001
            logger.exception("Could not add message to session memory.")
        history = getattr(self, "history", None)
        if history is not None:
            try:
                return history.record(role, content)
            except Exception:  # noqa: BLE001
                logger.exception("Could not record message to history database.")
        return None

    def _drop_history_message(self, message_id: str | None) -> None:
        history = getattr(self, "history", None)
        if history is not None and message_id:
            try:
                history.delete_message(message_id)
            except Exception:  # noqa: BLE001
                logger.exception("Could not remove failed message from history.")

    # ---------- Voice ----------

    def speak(self, text: str, interrupt: bool = True) -> None:
        if self.enable_voice:
            speak(text, interrupt=interrupt)

    def stop_speech(self) -> None:
        stop_speech()

    def listen(
        self, timeout: int = 10, cancel_event: threading.Event | None = None
    ) -> str | None:
        if not self.enable_microphone:
            return None
        return listen_once(timeout=timeout, cancel_event=cancel_event)

    # ---------- Desktop perception ----------

    def get_active_window(self) -> dict | None:
        if not self.desktop:
            return None
        return self.desktop.get_active_window()

    def list_ui_elements(self, max_depth: int = 3) -> list[dict]:
        if not self.desktop:
            return []
        return self.desktop.list_ui_elements(max_depth=max_depth)

    def capture_active_window(self) -> str | None:
        if not self.desktop:
            return None
        return self.desktop.capture_active_window()

    def capture_screen_png(self) -> bytes:
        if not self.enable_desktop:
            raise PermissionError("Screen access is disabled.")
        try:
            from PIL import ImageGrab

            image = ImageGrab.grab(all_screens=True)
            image.thumbnail((1920, 1080))
            buffer = BytesIO()
            image.save(buffer, format="PNG")
            return buffer.getvalue()
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Could not capture the desktop: {exc}") from exc

    # ---------- Local inference status ----------

    def list_models(self) -> list[str]:
        """List models currently served by the local GenieX server."""
        try:
            return self.model.list_models()
        except Exception as exc:  # noqa: BLE001
            logger.error("Could not list GenieX models: %s", exc)
            return []

    def health(self) -> dict:
        """Non-blocking GenieX connection/model status for UIs."""
        checker = getattr(self.model, "health", None)
        if callable(checker):
            return checker()
        return {
            "ok": getattr(self.model, "is_local_endpoint", False),
            "base_url": getattr(self.model, "base_url", ""),
            "model_id": self.model_id,
            "models": [],
            "model_loaded": None,
            "vision": bool(self.model.supports_images()),
            "error": None,
        }

    def test_connection(self) -> dict:
        """Connection test used by the Settings UI (never loads a model)."""
        tester = getattr(self.model, "test_connection", None)
        if callable(tester):
            return tester()
        status = self.health()
        status.setdefault("message", status.get("error") or "OK")
        return status

    # ---------- Main request handler ----------

    def handle_request(
        self,
        user_input: str,
        *,
        images: list[str] | None = None,
        on_delta: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> str:
        """Process a user request and return a response.

        Optional *images* attach local image files / data URLs to the current
        user turn for GenieX VLM models. When *on_delta* is given the reply is
        streamed incrementally through it; *cancel_event* stops generation.
        """
        user_input = user_input.strip()
        if not user_input:
            return "Please type a request."

        low = user_input.lower()
        if low in {"quit", "exit", "/q"}:
            return "__QUIT__"
        if low in {"/help", "? "}:
            return self._help_text()
        if low == "/tree":
            return self._show_tree()
        if low == "/window":
            return self._describe_active_window()
        if low == "/elements":
            return self._describe_ui_elements()
        if low == "/screen":
            return self._capture_screen()
        if low == "/vision" or low.startswith("/vision "):
            return self._describe_screen_visually(user_input[len("/vision"):].strip())
        if low in {"/clear", "/new"}:
            self.memory.clear()
            if getattr(self, "history", None) is not None:
                try:
                    self.history.start_session(workspace_root=str(self.workspace_root))
                except Exception:  # noqa: BLE001
                    logger.exception("Could not start a new history session.")
            return "🧹 Conversation cleared."

        # 1. Try deterministic local intents first (reliable on small models)
        deterministic = self._deterministic_action(user_input)
        if deterministic is not None:
            self._remember("user", user_input)
            self._remember("assistant", deterministic)
            if self.enable_voice:
                self.speak(deterministic)
            return deterministic

        desktop_action_request = self._wants_desktop_action(user_input)
        if desktop_action_request:
            if not self.desktop:
                return "Desktop automation is unavailable. Enable screen access and install the Windows UI Automation dependencies."
            actions = self.action_executor.parse_actions(self._propose_action(user_input))[:5]
            if actions:
                self._remember("user", user_input)
                reply = "\n".join(self.action_executor.execute_batch(actions))
                self._remember("assistant", reply)
                if self.enable_voice:
                    self.speak(reply)
                return reply

        # 2. Build messages: clean system prompt + workspace context + history
        user_msg_id = self._remember("user", user_input)
        system_prompt = self._build_chat_prompt(user_input)
        messages = self.memory.as_messages(system_prompt)
        if images:
            try:
                messages[-1] = {
                    "role": "user",
                    "content": build_user_content(user_input, images),
                }
            except ValueError as exc:
                self.memory.messages.pop()
                self._drop_history_message(user_msg_id)
                return f"❌ Image error: {exc}"

        try:
            reply = self._generate(messages, on_delta=on_delta, cancel_event=cancel_event)
        except Exception as exc:  # noqa: BLE001
            logger.error("Model request failed: %s", exc)
            self.memory.messages.pop()  # drop failed user turn
            self._drop_history_message(user_msg_id)
            return f"❌ Model error: {exc}"

        reply = (reply or "").strip()
        if not reply:
            reply = "(No response from local model.)"

        # 3. For action requests not handled deterministically, ask planner once
        if self._wants_action(user_input) and not desktop_action_request:
            action_text = self._propose_action(user_input)
            actions = self.action_executor.parse_actions(action_text)
            if actions:
                results = self.action_executor.execute_batch(actions[:5])
                reply = reply + "\n\n" + "\n".join(results)

        self._remember("assistant", reply)
        if self.enable_voice:
            self.speak(reply)
        return reply

    def _generate(
        self,
        messages: list[dict],
        *,
        on_delta: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> str:
        """Run local generation using configured sampling params.

        Streaming is used whenever the caller supplies a delta callback or a
        cancel event and the adapter supports it.
        """
        params = self.config.generation_params
        if on_delta is not None or cancel_event is not None:
            streamer = getattr(self.model, "chat_stream", None)
            if callable(streamer):
                return streamer(
                    messages,
                    max_tokens=params["max_tokens"],
                    temperature=params["temperature"],
                    on_delta=on_delta,
                    cancel_event=cancel_event,
                )
        return self.model.chat(
            messages,
            max_tokens=params["max_tokens"],
            temperature=params["temperature"],
        )

    def ask_about_images(
        self,
        question: str,
        images: list[str],
        *,
        on_delta: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
        use_memory: bool = True,
    ) -> str:
        """Ask the local VLM about one or more local image files.

        Images are sent only to a loopback GenieX endpoint. Raises RuntimeError
        on unsupported model / non-local endpoint so callers can surface it.
        """
        question = (question or "").strip() or "Describe what is shown in this image."
        if not images:
            raise ValueError("No images supplied.")
        if not self.model.supports_images():
            raise RuntimeError(
                "The selected model does not support images. Select a GenieX VLM "
                "such as qualcomm/Qwen3-VL-4B-Instruct."
            )
        if not getattr(self.model, "is_local_endpoint", False):
            raise RuntimeError("Images are sent only to a local GenieX endpoint.")

        content = build_user_content(question, images)
        if use_memory:
            messages = self.memory.as_messages(self._build_chat_prompt(question))
            messages.append({"role": "user", "content": content})
        else:
            messages = [
                {
                    "role": "system",
                    "content": "You are JO AI, a local assistant that analyses screenshots accurately and concisely.",
                },
                {"role": "user", "content": content},
            ]

        reply = (self._generate(messages, on_delta=on_delta, cancel_event=cancel_event) or "").strip()
        if not reply:
            reply = "(No response from local model.)"
        if use_memory:
            self._remember("user", question)
            self._remember("assistant", reply)
            if self.enable_voice:
                self.speak(reply)
        return reply

    # ---------- Deterministic local intents ----------

    def _deterministic_action(self, text: str) -> Optional[str]:
        """Handle common coding requests without relying on LLM JSON output.

        Returns a result string if matched, else None (fall through to model).
        """
        low = text.lower().strip()

        # --- Workspace listing questions (0.6B often ignores injected context) ---
        if any(k in low for k in ("what files", "list files", "show files", "files in my workspace", "what's in my workspace", "what is in my workspace")):
            return "📁 Workspace files:\n" + self._show_tree()

        # --- Read / explain a specific file in workspace ---
        m = re.search(r"\b(?:explain|read|show|open|inspect)\s+(?:the\s+)?(?:file\s+)?([\w./\\-]+\.[a-z0-9]+)\b", low)
        if m:
            rel = m.group(1)
            try:
                from jo_ai.tools.filesystem import read_file
                content = read_file(str(self.workspace_root), rel, byte_limit=2500)
                return f"📄 {rel}:\n```\n{content}\n```"
            except Exception as exc:  # noqa: BLE001
                return f"❌ Could not read {rel}: {exc}"

        # --- Create a file: "create a file hello.py that prints hello" ---
        m = re.search(
            r"\b(?:create|make|write|generate)\s+(?:a\s+|new\s+)?(?:file|script|python file)\s*"
            r"(?:named\s+|called\s+)?([\w./\\-]+\.[a-z0-9]+)",
            low,
        )
        if m:
            rel = m.group(1)
            description = text[m.end():].strip(" that to which with which will ")
            lang = Path(rel).suffix.lower()
            content = self._starter_content(rel, description, lang)
            action = {
                "tool": "write_file",
                "args": {"path": rel, "content": content},
                "requires_approval": True,
            }
            return self.action_executor.execute(action)

        # --- Run command: "run pytest", "run python hello.py", "run git status" ---
        m = re.match(
            r"^(?:please\s+)?(?:run|execute|start)\s+(python\s+[\w./\\-]+\.py|pytest|npm\s+test|"
            r"git\s+(?:status|diff|log|branch)|pip\s+list)",
            low,
        )
        if m:
            action = {"tool": "run_command", "args": {"command": m.group(1)}}
            return self.action_executor.execute(action)

        # --- Git shortcuts ---
        if low in {"git status", "status"}:
            return self.action_executor.execute({"tool": "git_status", "args": {}})
        if low in {"git diff", "diff"}:
            return self.action_executor.execute({"tool": "git_diff", "args": {}})
        m = re.match(r"^commit\s+(?:with\s+message\s+)?['\"]?(.+?)['\"]?$", low)
        if m:
            return self.action_executor.execute(
                {"tool": "git_commit", "args": {"message": m.group(1)}}
            )

        # --- Screen / desktop shortcuts ---
        if "screenshot" in low or "capture screen" in low or "take a screenshot" in low:
            return self.action_executor.execute({"tool": "capture_active_window", "args": {}})
        if "active window" in low or "what app" in low or "current window" in low:
            return self.action_executor.execute({"tool": "get_active_window", "args": {}})
        if "list ui elements" in low or "list elements" in low or "what buttons" in low:
            return self.action_executor.execute({"tool": "list_ui_elements", "args": {}})

        # --- Voice-friendly single UIA actions; targets must match visible controls ---
        type_match = re.match(
            r"^(?:(?:please|can you|could you|would you)\s+)?"
            r"(?:type|enter|write)\s+(.+?)\s+(?:into|in)\s+(?:the\s+)?(.+)$",
            text.strip(),
            re.IGNORECASE,
        )
        if type_match and " and " not in type_match.group(2).lower():
            typed_text = type_match.group(1).strip().strip("\"'")
            target_query = type_match.group(2).strip().strip("\"'")
            element, error = self._resolve_ui_target(target_query)
            if error:
                return error
            return self.action_executor.execute({
                "tool": "type_text",
                "args": {
                    "runtime_id": element["runtime_id"],
                    "name": element.get("name", target_query),
                    "text": typed_text,
                },
            })

        click_match = re.match(
            r"^(?:(?:please|can you|could you|would you)\s+)?"
            r"(?:click|press|select|activate)\s+(?:on\s+|the\s+)?(.+)$",
            text.strip(),
            re.IGNORECASE,
        )
        if click_match and " and " not in click_match.group(1).lower():
            target_query = click_match.group(1).strip().strip("\"'")
            element, error = self._resolve_ui_target(target_query)
            if error:
                return error
            return self.action_executor.execute({
                "tool": "click_element",
                "args": {
                    "runtime_id": element["runtime_id"],
                    "name": element.get("name", target_query),
                },
            })

        scroll_match = re.match(
            r"^(?:(?:please|can you|could you|would you)\s+)?"
            r"scroll\s+(up|down)\s+(?:in|on)\s+(?:the\s+)?(.+)$",
            text.strip(),
            re.IGNORECASE,
        )
        if scroll_match and " and " not in scroll_match.group(2).lower():
            target_query = scroll_match.group(2).strip().strip("\"'")
            element, error = self._resolve_ui_target(target_query)
            if error:
                return error
            return self.action_executor.execute({
                "tool": "scroll_element",
                "args": {
                    "runtime_id": element["runtime_id"],
                    "name": element.get("name", target_query),
                    "direction": scroll_match.group(1).lower(),
                },
            })

        # --- Skydive-style "show me where X is" (guide without clicking) ---
        m = re.search(
            r"\b(?:show me where|where is|where do i (?:find|turn on|change)|"
            r"point to|point out|highlight|locate)\s+(?:the\s+)?(.+?)\??$",
            low,
        )
        if m:
            target = m.group(1).strip().rstrip("?. ")
            target = re.sub(r"^(?:the|a|an)\s+", "", target, flags=re.IGNORECASE)
            target = re.sub(r"\s+(?:are|is)$", "", target, flags=re.IGNORECASE)
            targets = [
                re.sub(r"^(?:the|a|an)\s+", "", part.strip().strip(" ?."), flags=re.IGNORECASE)
                for part in re.split(r"\s+and\s+|,\s*", target, flags=re.IGNORECASE)
                if part.strip().strip(" ?.")
            ]
            if len(targets) > 1:
                return self.action_executor.execute(
                    {"tool": "highlight_elements", "args": {"names": targets}}
                )
            return self.action_executor.execute(
                {"tool": "highlight_element", "args": {"name": target}}
            )

        return None

    def _resolve_ui_target(self, query: str) -> tuple[dict | None, str]:
        if not self.desktop:
            return None, "Desktop automation is unavailable."
        controls = [
            item for item in self.desktop.list_ui_elements(max_depth=4)
            if item.get("name") and item.get("runtime_id")
            and item.get("is_enabled", False) and not item.get("is_offscreen", False)
        ]
        exact = [item for item in controls if str(item["name"]).casefold() == query.casefold()]
        matches = exact or [
            item for item in controls
            if query.casefold() in str(item["name"]).casefold()
        ]
        unique = {tuple(item["runtime_id"]): item for item in matches}
        matches = list(unique.values())
        if len(matches) == 1:
            element = matches[0]
            if not element.get("is_enabled", False):
                return None, f"'{element['name']}' is disabled."
            return element, ""
        if matches:
            names = ", ".join(str(item["name"]) for item in matches[:5])
            return None, f"Multiple controls match '{query}': {names}. Please be more specific."
        return None, f"I couldn't find a visible control named '{query}'."

    @staticmethod
    def _wants_desktop_action(text: str) -> bool:
        return bool(re.match(
            r"^\s*(?:(?:please|can you|could you|would you)\s+)*"
            r"(?:click|press|type|enter|scroll|select|activate)\b",
            text,
            re.IGNORECASE,
        ))

    @staticmethod
    def _starter_content(path: str, description: str, lang: str) -> str:
        """Generate sensible starter content for a new file."""
        name = Path(path).stem
        if lang == ".py":
            header = f'""" {name} — created by JO AI. """\n\n'
            if description:
                header += f'# Request: {description}\n\n'
            if "test" in name.lower() or "test" in description.lower():
                return header + "def test_placeholder():\n    assert True\n"
            return header + "def main():\n    print('Hello from JO AI')\n\n\nif __name__ == '__main__':\n    main()\n"
        if lang in {".js", ".ts"}:
            return f"// {name} — created by JO AI\nconsole.log('Hello from JO AI');\n"
        if lang in {".html", ".htm"}:
            return "<!DOCTYPE html>\n<html>\n<head><meta charset='utf-8'><title>JO AI</title></head>\n<body>\n  <h1>Hello from JO AI</h1>\n</body>\n</html>\n"
        if lang == ".md":
            return f"# {name}\n\n{description or 'Created by JO AI.'}\n"
        return description + "\n" if description else ""

    def _wants_action(self, text: str) -> bool:
        low = text.lower()
        if low.startswith("/"):
            return False
        return any(kw in low for kw in ACTION_KEYWORDS)

    def _build_chat_prompt(self, user_input: str) -> str:
        """Short system prompt + custom instructions + bounded workspace context."""
        base = (
            "You are JO AI, a helpful local coding assistant on Windows ARM64. "
            "Answer concisely and clearly. Do not output JSON or tool calls "
            "unless explicitly asked for code."
        )
        custom = str(self.config.get("custom_instructions", "") or "").strip()
        if custom:
            base += "\n\nUser preferences:\n" + custom[:600]
        context = self.context.build(user_input)
        if context:
            return base + "\n\n--- Workspace context ---\n" + context + "\n--- End context ---"
        return base

    def _propose_action(self, user_input: str) -> str:
        """Ask the model for a bounded, ordered action plan."""
        desktop_context = ""
        if self.desktop:
            window = self.desktop.get_active_window() or {}
            controls = self.desktop.list_ui_elements(max_depth=3)
            lines = [
                f"- {str(element.get('name', ''))[:80]} "
                f"[{element.get('control_type', 'control')}] "
                f"enabled={bool(element.get('is_enabled'))} "
                f"runtime_id={element.get('runtime_id')}"
                for element in controls[:40]
                if element.get("name") and element.get("runtime_id")
                and element.get("is_enabled", False)
                and not element.get("is_offscreen", False)
            ]
            desktop_context = (
                "\nActive window: " + str(window.get("name", "Unknown"))[:120]
                + "\nVisible controls:\n" + ("\n".join(lines) or "(none)")
            )

        prompt = """Output ONLY up to five fenced JSON blocks, one tool call per block, in execution order.
Tools:
- write_file: {"tool":"write_file","args":{"path":"relative/path.py","content":"..."}}
- run_command: {"tool":"run_command","args":{"command":"python script.py"}}
- git_status / git_diff / git_commit / get_active_window / list_ui_elements / capture_active_window
- click_element: {"tool":"click_element","args":{"runtime_id":[...],"name":"exact visible control name"}}
- type_text: {"tool":"type_text","args":{"runtime_id":[...],"name":"exact visible control name","text":"..."}}
- scroll_element: {"tool":"scroll_element","args":{"runtime_id":[...],"name":"exact visible control name","direction":"up|down","amount":3}}

Rules:
- Use only runtime_id values from the visible controls below; never invent IDs or coordinates.
- If the target is missing or ambiguous, output NONE and ask the user to clarify.
- Use the fewest steps needed, at most five. Do not add steps the user did not request.
- Relative paths only; commands remain subject to the existing allowlist.
- UI-changing plans are shown to the user and require approval before any step runs.
- If this is only a question, output NONE.

User request: """ + user_input + desktop_context

        try:
            raw = self.model.chat(
                [{"role": "user", "content": prompt}],
                max_tokens=700,
                temperature=0.2,
            )
            if "NONE" in raw.upper() and "```" not in raw:
                return ""
            return raw
        except Exception:  # noqa: BLE001
            return ""

    # ---------- Slash commands ----------

    def _help_text(self) -> str:
        return """JO AI — Local Desktop Assistant

Notch commands (Ctrl+J to show/hide):
  /tree       Show workspace file tree
  /window     Describe active window
  /elements   List UI elements on screen
  /screen     Capture active window
  /vision     Ask the local VLM about the desktop
  /clear      Clear conversation memory
  /help       Show this help

Try:
  "Create a file hello.py that prints hello"
  "Run pytest"
  "Explain app.py"
  "Git status"
  "Click Search"
  "Type hello into Search box"

Voice desktop actions use controls from the active window. A multi-step plan
shows one approval preview before it runs; use Stop to cancel the remaining steps.
"""

    def _show_tree(self) -> str:
        try:
            tree = workspace_tree(str(self.workspace_root), max_depth=3)
            return "\n".join(self._format_tree(tree.get("children", {})))
        except Exception as exc:  # noqa: BLE001
            return f"❌ Error reading tree: {exc}"

    def _format_tree(self, children: dict, indent: int = 0) -> list[str]:
        lines: list[str] = []
        prefix = "  " * indent
        for name, entry in children.items():
            if entry.get("_error"):
                lines.append(f"{prefix}{name}: [error] {entry['_error']}")
                continue
            lines.append(
                f"{prefix}{name}/" if entry["type"] == "directory" else f"{prefix}{name}"
            )
            if entry["type"] == "directory" and "children" in entry:
                lines.extend(self._format_tree(entry["children"], indent + 1))
        return lines

    def _describe_active_window(self) -> str:
        info = self.get_active_window()
        if not info:
            return "❌ No active window detected."
        if "error" in info:
            return f"❌ {info['error']}"
        return (
            f"🪟 Active window: {info.get('name', 'Unknown')}\n"
            f"Class: {info.get('class_name', 'Unknown')}\n"
            f"Bounds: {info.get('bounding_rect', {})}"
        )

    def _describe_ui_elements(self) -> str:
        elements = self.list_ui_elements(max_depth=2)
        if not elements:
            return "📭 No UI elements detected."
        lines = ["📋 UI Elements (active window):"]
        for el in elements[:25]:
            name = el.get("name", "") or "(no name)"
            ctype = el.get("control_type", "Unknown")
            enabled = "enabled" if el.get("is_enabled") else "disabled"
            lines.append(f"  • {name} [{ctype}] ({enabled})")
        return "\n".join(lines)

    def _capture_screen(self) -> str:
        path = self.capture_active_window()
        if not path:
            return "❌ Could not capture screen."
        return f"📸 Screenshot saved: {path}"

    def _describe_screen_visually(self, prompt: str) -> str:
        if not self.enable_desktop:
            return "❌ Screen access is disabled. Enable screen permission to use /vision."
        if not self.model.supports_images():
            return (
                "❌ The selected model does not support images. Select a GenieX VLM, "
                "such as qualcomm/Qwen3-VL-4B-Instruct."
            )
        if not self.model.is_local_endpoint:
            return "❌ Screen images are sent only to a local GenieX endpoint."

        try:
            image = self.capture_screen_png()
        except Exception as exc:  # noqa: BLE001
            logger.error("Could not capture desktop for visual analysis: %s", exc)
            return f"❌ Could not capture the desktop: {exc}"

        question = prompt or "Describe the visible app window and its important controls."
        image_url = "data:image/png;base64," + base64.b64encode(image).decode("ascii")
        messages = self.memory.as_messages(self._build_chat_prompt(question))
        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": question},
                {"type": "image_url", "image_url": {"url": image_url}},
            ],
        })

        try:
            reply = self.model.chat(messages, max_tokens=512).strip()
        except Exception as exc:  # noqa: BLE001
            logger.error("Visual model request failed: %s", exc)
            return f"❌ Model error: {exc}"
        if not reply:
            return "❌ The vision model returned an empty response."

        self._remember("user", question)
        self._remember("assistant", reply)
        if self.enable_voice:
            self.speak(reply)
        return reply


def run_console(workspace_root: str, model_id: str = "qualcomm/Qwen3-VL-4B-Instruct") -> None:
    """Run a simple console chat loop."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")

    def approve_in_console(preview: str) -> bool:
        print(f"\nJO AI wants to perform:\n{preview}")
        return input("Approve? [y/N] ").strip().lower() in {"y", "yes"}

    app = JOApp(
        workspace_root=workspace_root,
        model_id=model_id,
        approval_callback=approve_in_console,
    )
    print("JO AI - Local Desktop Assistant")
    print(f"Workspace: {workspace_root}")
    print(f"Model: {model_id}")
    print("Type /help for commands, /quit to exit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        response = app.handle_request(user_input)
        if response == "__QUIT__":
            print("Goodbye.")
            break
        print(f"\nJO: {response}\n")
