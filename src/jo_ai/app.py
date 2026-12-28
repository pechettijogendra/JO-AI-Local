"""JO AI application core — full desktop agent with memory and workspace context.

Design:
  • Multi-turn conversation memory (bounded for 16 GB RAM / small context)
  • Compact workspace context (tree + relevant file snippets)
  • Plain chat by default; structured actions only for clear action requests
  • Deterministic local intent parser for common coding tasks (reliable on 0.6B);
    the parsing rules live in ``jo_ai.agent.intents`` and all prompt text in
    ``jo_ai.agent.prompts`` — this module keeps thin delegates for compatibility
  • Model text is never discarded; failed actions never replace the reply
  • All actions pass through approval_callback before execution
"""

from __future__ import annotations

import logging
import os
import re
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable, Optional

from jo_ai import __version__ as JO_AI_VERSION
from jo_ai.models.geniex_adapter import GenieXAdapter, build_user_content
from jo_ai.agent.session import SessionMemory, ContextBuilder
from jo_ai.agent.config import Config
from jo_ai.agent.history import ChatHistory
from jo_ai.agent.task_control import TaskController
from jo_ai.agent import intents as _intents
from jo_ai.agent import prompts as _prompts
from jo_ai.tools.filesystem import workspace_tree
from jo_ai.tools.write_tool import WriteTool
from jo_ai.tools.terminal import TerminalTool
from jo_ai.tools.git_tools import GitTools
from jo_ai.desktop_uia import DesktopUIA, HAS_UIA
from jo_ai.actions import ActionExecutor
from jo_ai.voice.tts import speak, stop_speech
from jo_ai.voice.stt import listen_once, listen_whisper

logger = logging.getLogger("jo_ai.app")

ACTION_KEYWORDS = _intents.ACTION_KEYWORDS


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
        self._action_log: deque[dict] = deque(maxlen=200)
        self._action_log_lock = threading.Lock()
        self._emergency: Optional[object] = None
        self._last_emergency_at: Optional[float] = None

        self.model = self._make_adapter(self.model_id)
        self.memory = SessionMemory(max_turns=6)
        self._last_screen: Optional[dict] = None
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
            audit_callback=self._record_action_event,
            allowed_folders_getter=lambda: self.config.allowed_folders if getattr(self, "config", None) is not None else [],
            automation_enabled_getter=lambda: bool(self.config.get("automation_enabled", True)) if getattr(self, "config", None) is not None else True,
        )

        # Visual grounding fallback for controls UIA cannot expose
        # (Electron/custom-rendered UIs). Uses the local VLM only.
        self.visual_grounder = None
        try:
            from jo_ai.vision.grounding import VisualGrounder

            self.visual_grounder = VisualGrounder(
                model_getter=lambda: self.model,
                capture_getter=self._get_screen_capture,
                desktop_getter=lambda: self.desktop,
                enabled_getter=lambda: bool(
                    self.config.get("visual_grounding", True)
                )
                and self.enable_desktop,
            )
            self.action_executor.visual_grounder = self.visual_grounder
        except Exception:  # noqa: BLE001
            logger.debug("Visual grounding unavailable.", exc_info=True)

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

    # ---------- Action audit log & emergency stop (Phase 6) ----------

    def _record_action_event(self, event: dict) -> None:
        """Store one executed/denied action in memory and SQLite history."""
        entry = dict(event or {})
        with self._action_log_lock:
            self._action_log.append(entry)
        history = getattr(self, "history", None)
        if history is not None:
            try:
                summary = f"{entry.get('tool', '')}: {str(entry.get('summary', ''))[:240]}"
                history.record_action(
                    str(entry.get("tool", "")),
                    str(entry.get("status", "")),
                    approved=bool(entry.get("approved")),
                    summary=summary,
                )
            except Exception:  # noqa: BLE001
                logger.exception("Could not record action to history database.")

    def recent_actions(self, limit: int = 50) -> list[dict]:
        """Return the most recent action audit entries (oldest first)."""
        try:
            limit = max(1, int(limit))
        except (TypeError, ValueError):
            limit = 50
        with self._action_log_lock:
            return [dict(item) for item in list(self._action_log)[-limit:]]

    def emergency_stop(self) -> dict:
        """Immediately cancel the active task, stop speech and screen sharing.

        Wired to the global emergency hotkey (default Ctrl+Alt+Esc) and usable
        from the dashboard / notch STOP control.
        """
        self._last_emergency_at = time.time()
        task = getattr(self, "task_controller", None)
        if task is not None:
            try:
                task.cancel()
                task.set_task_active(False)
            except Exception:  # noqa: BLE001
                logger.exception("Could not cancel task during emergency stop.")
        try:
            self.stop_speech()
        except Exception:  # noqa: BLE001
            logger.exception("Could not stop speech during emergency stop.")
        monitor = getattr(self, "_screen_monitor", None)
        if monitor is not None:
            try:
                monitor.stop(timeout=2.0)
            except Exception:  # noqa: BLE001
                logger.exception("Could not stop screen monitor during emergency stop.")
            self._screen_monitor = None
        self._record_action_event({
            "tool": "emergency_stop",
            "status": "ok",
            "approved": None,
            "verified": True,
            "summary": "Emergency stop: task cancelled, speech and screen sharing stopped",
            "args": {},
            "duration_ms": 0,
            "timestamp": self._last_emergency_at,
        })
        return {"stopped": True, "at": self._last_emergency_at}

    def start_emergency_stop_listener(self) -> dict:
        """Start the global emergency STOP hotkey listener (config: emergency_stop_hotkey)."""
        from jo_ai.emergency import EmergencyStop

        existing = getattr(self, "_emergency", None)
        if existing is not None and existing.is_running:
            return self.emergency_status()
        cfg = getattr(self, "config", None)
        combo = cfg.emergency_stop_hotkey if cfg is not None else "<ctrl>+<alt>+<esc>"
        stop = EmergencyStop(combo, on_stop=self.emergency_stop)
        stop.start()
        self._emergency = stop
        return self.emergency_status()

    def stop_emergency_stop_listener(self) -> None:
        emergency = getattr(self, "_emergency", None)
        if emergency is not None:
            emergency.stop()
        self._emergency = None

    def emergency_status(self) -> dict:
        emergency = getattr(self, "_emergency", None)
        status = emergency.status() if emergency is not None else {
            "running": False,
            "combo": self.config.emergency_stop_hotkey if getattr(self, "config", None) is not None else "<ctrl>+<alt>+<esc>",
            "trigger_count": 0,
            "last_triggered_at": None,
            "last_error": None,
        }
        status["last_emergency_at"] = getattr(self, "_last_emergency_at", None)
        return status

    def automation_status(self) -> dict:
        """Summary of automation capabilities, safety limits and recent actions."""
        from jo_ai import desktop_input

        cfg = getattr(self, "config", None)
        try:
            allowed = list(cfg.allowed_folders) if cfg is not None else []
        except Exception:  # noqa: BLE001
            allowed = []
        return {
            "enabled": bool(cfg.get("automation_enabled", True)) if cfg is not None else True,
            "input_available": bool(desktop_input.is_available()),
            "desktop_available": bool(getattr(self, "desktop", None) is not None),
            "workspace": str(getattr(self, "workspace_root", "")),
            "allowed_folders": allowed,
            "action_speed": cfg.action_speed if cfg is not None else "balanced",
            "cursor_speed": cfg.cursor_speed if cfg is not None else "balanced",
            "emergency": self.emergency_status(),
            "recent_actions": self.recent_actions(20),
        }

    # ---------- Voice ----------

    def speak(self, text: str, interrupt: bool = True) -> None:
        if self.enable_voice:
            speak(text, interrupt=interrupt)

    def stop_speech(self) -> bool:
        return stop_speech()

    def listen(
        self, timeout: int = 10, cancel_event: threading.Event | None = None
    ) -> str | None:
        if not self.enable_microphone:
            return None
        cfg = getattr(self, "config", None)
        engine = str(cfg.get("stt_engine", "whisper")).lower() if cfg is not None else "system"
        if cfg is not None and engine == "whisper":
            from jo_ai.voice import whisper_stt

            if whisper_stt.is_available():
                model_name = str(cfg.get("whisper_model") or "base.en")
                return listen_whisper(
                    timeout=timeout, cancel_event=cancel_event, model_name=model_name
                )
        return listen_once(timeout=timeout, cancel_event=cancel_event)

    def transcribe_audio(self, audio: object, *, model_name: str | None = None) -> dict:
        """Transcribe WAV bytes/path or float32 samples with offline Whisper."""
        from jo_ai.voice import whisper_stt

        cfg = getattr(self, "config", None)
        name = model_name or (str(cfg.get("whisper_model") or "base.en") if cfg else "base.en")
        return whisper_stt.transcribe(audio, model_name=name, language=None)

    def voice_status(self) -> dict:
        """Microphone, Whisper and TTS status for the UI."""
        from jo_ai.voice import whisper_stt
        from jo_ai.voice.recorder import mic_status
        from jo_ai.voice.tts import tts_status

        cfg = getattr(self, "config", None)
        model_name = str(cfg.get("whisper_model") or "base.en") if cfg else "base.en"
        return {
            "microphone": mic_status(),
            "stt": {**whisper_stt.status(model_name), "engine_pref": str(cfg.get("stt_engine", "whisper")) if cfg else "system"},
            "tts": tts_status(),
            "permissions": {
                "microphone": bool(getattr(self, "enable_microphone", False)),
                "voice": bool(getattr(self, "enable_voice", False)),
            },
        }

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
        frame = self.capture_screen_frame()
        try:
            return Path(frame.path).read_bytes()
        except OSError as exc:
            raise RuntimeError(f"Could not read captured screenshot: {exc}") from exc

    # ---------- Screen understanding (Phase 5) ----------

    def _get_screen_capture(self):
        """Return a cached :class:`ScreenCapture` matching current settings."""
        from jo_ai.vision.capture import ScreenCapture

        cfg = self.config
        key = (
            str(getattr(self, "screen_dir", "") or ""),
            cfg.capture_max_width,
            cfg.capture_max_height,
        )
        existing = getattr(self, "_screen_capture_obj", None)
        if existing is None or getattr(self, "_screen_capture_key", None) != key:
            existing = ScreenCapture(
                getattr(self, "screen_dir", None) or None,
                max_width=cfg.capture_max_width,
                max_height=cfg.capture_max_height,
            )
            self._screen_capture_obj = existing
            self._screen_capture_key = key
        return existing

    def capture_screen_frame(
        self,
        *,
        mode: str | None = None,
        monitor: int | None = None,
        bounds: dict | None = None,
        window_title: str | None = None,
    ) -> "Frame":
        """Capture a downscaled, hashed screenshot locally using MSS.

        ``mode`` defaults to the configured ``capture_mode``
        (``full_screen`` or ``active_window``). For ``active_window`` the
        foreground window bounds come from UI Automation when available and
        silently fall back to full-screen capture otherwise.
        """
        if not self.enable_desktop:
            raise RuntimeError("Screen access is disabled. Enable screen permission to capture the screen.")
        cfg = self.config
        chosen_mode = (mode or cfg.capture_mode or "full_screen").lower()
        chosen_monitor = cfg.capture_monitor if monitor is None else int(monitor)
        if bounds is None and chosen_mode == "active_window" and self.desktop:
            try:
                info = self.get_active_window()
            except Exception:  # noqa: BLE001
                info = None
            if isinstance(info, dict) and not info.get("error"):
                bounds = info.get("bounding_rect") if isinstance(info.get("bounding_rect"), dict) else None
                window_title = window_title or info.get("name") or info.get("class_name")
        return self._get_screen_capture().capture(
            mode=chosen_mode,
            monitor=chosen_monitor,
            bounds=bounds,
            window_title=str(window_title) if window_title else None,
        )

    @staticmethod
    def _write_zoom_crop(frame_path: str, *, fraction: float = 0.6) -> str | None:
        """Write a center crop of *frame_path* so small text is legible to the VLM."""
        try:
            from PIL import Image

            src = Path(frame_path)
            with Image.open(src) as img:
                width, height = img.size
                crop_w = min(width, max(320, int(width * fraction)))
                crop_h = min(height, max(240, int(height * fraction)))
                left = max(0, (width - crop_w) // 2)
                top = max(0, (height - crop_h) // 2)
                crop = img.crop((left, top, left + crop_w, top + crop_h))
                out_dir = Path(tempfile.gettempdir()) / "jo-ai-zoom"
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / f"zoom-{os.getpid()}-{time.time_ns()}.png"
                crop.save(out_path, format="PNG")
            return str(out_path)
        except Exception:  # noqa: BLE001
            logger.debug("Could not create zoom crop for deeper screen analysis.", exc_info=True)
            return None

    def ask_about_screen(
        self,
        question: str,
        *,
        mode: str | None = None,
        monitor: int | None = None,
        on_delta: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
        use_memory: bool = True,
        max_tokens: int | None = None,
        temperature: float | None = None,
        zoom: bool = False,
    ) -> dict:
        """Capture the screen and ask the local GenieX VLM about it.

        With ``zoom=True`` a center crop of the fresh screenshot is attached as
        a second image so small text is readable (used for "go deeper").

        Returns ``{"answer": str, "frame": dict, "question": str}``. Raises
        RuntimeError with a clear message when screen access is off, the model
        is not a VLM, or the GenieX endpoint is not local.
        """
        question = (question or "").strip() or "Describe what is visible on the screen."
        if not self.enable_desktop:
            raise RuntimeError("Screen access is disabled. Enable screen permission to capture the screen.")
        if not self.model.supports_images():
            raise RuntimeError(
                "The selected model does not support images. Select a GenieX VLM "
                "such as qualcomm/Qwen3-VL-4B-Instruct."
            )
        if not getattr(self.model, "is_local_endpoint", False):
            raise RuntimeError("Screen images are sent only to a local GenieX endpoint.")
        frame = self.capture_screen_frame(mode=mode, monitor=monitor)
        images = [frame.path]
        zoom_path = self._write_zoom_crop(frame.path) if zoom else None
        if zoom_path:
            images.append(zoom_path)
        try:
            answer = self.ask_about_images(
                question,
                images,
                on_delta=on_delta,
                cancel_event=cancel_event,
                use_memory=use_memory,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        finally:
            if zoom_path:
                try:
                    os.remove(zoom_path)
                except OSError:
                    pass
        return {"answer": answer, "frame": frame.to_dict(), "question": question}

    def start_screen_monitor(
        self,
        question: str | None = None,
        *,
        interval: int | None = None,
        mode: str | None = None,
        monitor: int | None = None,
        analyze: bool = True,
        on_frame: Callable[[object], None] | None = None,
        on_analysis: Callable[[object, str], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> dict:
        """Start periodic screen sampling with dedup and optional VLM analysis.

        While running, :meth:`screen_status` reports ``sharing: True`` so the UI
        can show a visible screen-sharing indicator.
        """
        from jo_ai.vision.monitor import ScreenMonitor

        if not self.enable_desktop:
            raise RuntimeError("Screen access is disabled. Enable screen permission to share the screen.")
        cfg = self.config
        if analyze:
            if not self.model.supports_images():
                raise RuntimeError(
                    "Live screen analysis needs a GenieX VLM model (for example "
                    "qualcomm/Qwen3-VL-4B-Instruct). Select one in Settings or start "
                    "with analyze=False for capture-only monitoring."
                )
            if not getattr(self.model, "is_local_endpoint", False):
                raise RuntimeError("Screen images are sent only to a local GenieX endpoint.")
        current = getattr(self, "_screen_monitor", None)
        if current is not None and current.is_running:
            return current.status()

        capture = self._get_screen_capture()
        chosen_interval = cfg.capture_interval if interval is None else max(1, min(3600, int(interval)))
        chosen_mode = (mode or cfg.capture_mode or "full_screen").lower()
        chosen_monitor = cfg.capture_monitor if monitor is None else int(monitor)
        default_question = (
            "Describe the active application/window and what is currently visible in at most two "
            "short sentences. Mention any important change, dialog, alert or error you notice."
        )

        def _window_provider():
            if not self.desktop:
                return None
            try:
                return self.get_active_window()
            except Exception:  # noqa: BLE001
                return None

        analyzer = None
        if analyze:
            prompt = (question or "").strip() or default_question

            def analyzer(frame):  # noqa: ANN001
                # Short captions keep periodic live observation responsive; no
                # memory writes so live sampling does not flood the chat history.
                caption = self.ask_about_images(
                    prompt,
                    [frame.path],
                    use_memory=False,
                    max_tokens=220,
                    temperature=0.2,
                )
                return self._clean_vision_answer(caption)

        screen_monitor = ScreenMonitor(
            capture,
            interval=chosen_interval,
            mode=chosen_mode,
            monitor=chosen_monitor,
            window_provider=_window_provider if chosen_mode == "active_window" else None,
            analyze=analyzer,
            on_frame=on_frame,
            on_analysis=on_analysis,
            on_error=on_error,
            max_frames=12,
        )
        self._screen_monitor = screen_monitor
        self._screen_monitor_question = question if analyze else None
        self._screen_monitor_analyze = bool(analyze)
        return screen_monitor.start()

    def stop_screen_monitor(self) -> dict:
        monitor = getattr(self, "_screen_monitor", None)
        if monitor is None:
            return self._idle_monitor_status()
        status = monitor.stop()
        self._screen_monitor = None
        return status

    def _idle_monitor_status(self) -> dict:
        cfg = getattr(self, "config", None)
        return {
            "running": False,
            "sharing": False,
            "mode": cfg.capture_mode if cfg is not None else "full_screen",
            "monitor": cfg.capture_monitor if cfg is not None else 1,
            "interval": cfg.capture_interval if cfg is not None else 4,
            "started_at": None,
            "captures": 0,
            "unique_frames": 0,
            "duplicates_skipped": 0,
            "analyses": 0,
            "latest_frame": None,
            "latest_analysis": None,
            "frames": [],
            "analysis_enabled": False,
            "last_error": None,
            "last_analysis_error": None,
            "note": "Periodic sampled screenshots (interval-based), not continuous video.",
        }

    def screen_monitor_status(self) -> dict:
        monitor = getattr(self, "_screen_monitor", None)
        if monitor is None:
            return self._idle_monitor_status()
        return monitor.status()

    def screen_status(self) -> dict:
        """Combined screen capture/sharing status for indicators and UIs."""
        cfg = getattr(self, "config", None)
        monitor_status = self.screen_monitor_status()
        vision_ok = False
        local_endpoint = False
        try:
            vision_ok = bool(self.model.supports_images())
            local_endpoint = bool(getattr(self.model, "is_local_endpoint", False))
        except Exception:  # noqa: BLE001
            pass
        return {
            "screen_access": bool(getattr(self, "enable_desktop", False)),
            "model": self.model_id,
            "model_supports_images": vision_ok,
            "local_endpoint": local_endpoint,
            "can_analyze": bool(vision_ok and local_endpoint),
            "mode": cfg.capture_mode if cfg is not None else monitor_status.get("mode", "full_screen"),
            "monitor": cfg.capture_monitor if cfg is not None else monitor_status.get("monitor", 1),
            "interval": cfg.capture_interval if cfg is not None else monitor_status.get("interval", 4),
            "max_width": cfg.capture_max_width if cfg is not None else 1280,
            "max_height": cfg.capture_max_height if cfg is not None else 960,
            "sharing": bool(monitor_status.get("sharing", monitor_status.get("running", False))),
            "monitor_status": monitor_status,
        }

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
        if low in {"/version", "version"}:
            return f"JO AI {JO_AI_VERSION} — local GenieX desktop assistant (model: {getattr(self.model, 'model_id', '?')})"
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
        if low in {"/live", "/live on", "start live screen", "start screen sharing", "share my screen"}:
            return self._start_live_screen_command()
        if low in {
            "/live off", "/stop live", "stop live screen", "stop live screen sharing",
            "stop screen sharing", "stop sharing screen", "stop screen share", "stop sharing my screen",
        }:
            return self._stop_live_screen_command()
        if low in {"/clear", "/new"}:
            self.memory.clear()
            self._reset_last_screen()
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

        # 1b. Natural screen questions ("what are you seeing?") go straight to
        # the local VLM with a real screenshot, never to the text-only chat path.
        if not images and self._wants_screen_question(user_input):
            return self._answer_screen_question(
                user_input, on_delta=on_delta, cancel_event=cancel_event
            )
        # Follow-ups like "go deeper" / "look closer" re-analyze the screen
        # with the previous answer as context instead of falling to text chat.
        if (
            not images
            and getattr(self, "_last_screen", None)
            and self._wants_deeper_screen(user_input)
        ):
            return self._answer_screen_question(
                user_input, on_delta=on_delta, cancel_event=cancel_event, deeper=True
            )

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
        system_prompt = (
            self._vision_system_prompt() if images else self._build_chat_prompt(user_input)
        )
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
            if images:
                reply = self._generate(
                    messages,
                    on_delta=on_delta,
                    cancel_event=cancel_event,
                    max_tokens=self.config.vision_max_tokens,
                    temperature=self.config.vision_temperature,
                )
            else:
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
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        """Run local generation using configured sampling params.

        *max_tokens* / *temperature* override the text-chat defaults (used by
        the vision path so screen analysis gets a longer, more factual budget).
        Streaming is used whenever the caller supplies a delta callback or a
        cancel event and the adapter supports it.
        """
        params = self.config.generation_params
        token_budget = params["max_tokens"] if max_tokens is None else int(max_tokens)
        temp = params["temperature"] if temperature is None else float(temperature)
        if on_delta is not None or cancel_event is not None:
            streamer = getattr(self.model, "chat_stream", None)
            if callable(streamer):
                return streamer(
                    messages,
                    max_tokens=token_budget,
                    temperature=temp,
                    on_delta=on_delta,
                    cancel_event=cancel_event,
                )
        return self.model.chat(
            messages,
            max_tokens=token_budget,
            temperature=temp,
        )

    def ask_about_images(
        self,
        question: str,
        images: list[str],
        *,
        on_delta: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
        use_memory: bool = True,
        max_tokens: int | None = None,
        temperature: float | None = None,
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
            # A dedicated vision system prompt: the text-chat prompt tells the
            # model it cannot see the screen without an attachment, which makes
            # a small VLM deny seeing an image that *is* attached.
            messages = self.memory.as_messages(self._vision_system_prompt())
            messages.append({"role": "user", "content": content})
        else:
            messages = [
                {"role": "system", "content": self._vision_system_prompt()},
                {"role": "user", "content": content},
            ]

        cfg = getattr(self, "config", None)
        vision_tokens = cfg.vision_max_tokens if cfg is not None else 640
        vision_temp = cfg.vision_temperature if cfg is not None else 0.2
        if max_tokens is not None:
            vision_tokens = max(32, min(4096, int(max_tokens)))
        if temperature is not None:
            vision_temp = max(0.0, min(2.0, float(temperature)))
        reply = (
            self._generate(
                messages,
                on_delta=on_delta,
                cancel_event=cancel_event,
                max_tokens=vision_tokens,
                temperature=vision_temp,
            )
            or ""
        ).strip()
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

        # --- On-screen drawing annotations (click-through overlay) ---
        annotation_plan = self._plan_annotation_command(text)
        if annotation_plan:
            return self.action_executor.execute(annotation_plan[0])

        # --- Deterministic multi-step desktop/file plans (one approval preview) ---
        parts = self._split_multi_step(text)
        if len(parts) > 1:
            planned = self._plan_multi_step(parts)
            if planned is not None:
                return self._run_plan(planned)
            # A multi-step phrasing where at least one part is not a local
            # command is left to the model planner instead of letting greedy
            # single-command patterns swallow the whole sentence.
            return None
        # "open notepad and type hello": a plain "and" is accepted only when
        # every part is itself a recognised desktop/file command.
        and_parts = [
            part.strip(" ,")
            for part in re.split(r"\s+and\s+", text.strip(), flags=re.IGNORECASE)
            if part.strip(" ,")
        ]
        if len(and_parts) > 1:
            planned = self._plan_multi_step(and_parts)
            if planned is not None:
                return self._run_plan(planned)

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
            if element is None and not error.startswith("I couldn't find"):
                return error
            args = {"name": target_query, "text": typed_text}
            if element is not None:
                args["runtime_id"] = element["runtime_id"]
                args["name"] = element.get("name", target_query)
            return self.action_executor.execute({"tool": "type_text", "args": args})

        # --- Keyboard shortcuts / key presses (must precede generic "press X" click) ---
        key_plan = self._plan_key_command(text)
        if key_plan:
            return self.action_executor.execute(key_plan[0])

        # --- Pointer coordinates (must precede generic "click X" element search) ---
        pointer_plan = self._plan_pointer_command(text)
        if pointer_plan:
            return self.action_executor.execute(pointer_plan[0])

        click_match = re.match(
            r"^(?:(?:please|can you|could you|would you)\s+)?"
            r"(?:click|press|select|activate)\s+(?:on\s+|the\s+)?(.+)$",
            text.strip(),
            re.IGNORECASE,
        )
        if click_match and " and " not in click_match.group(1).lower():
            target_query = click_match.group(1).strip().strip("\"'")
            element, error = self._resolve_ui_target(target_query)
            if element is None and not error.startswith("I couldn't find"):
                return error
            args = {"name": target_query}
            if element is not None:
                args["runtime_id"] = element["runtime_id"]
                args["name"] = element.get("name", target_query)
            return self.action_executor.execute({"tool": "click_element", "args": args})

        scroll_match = re.match(
            r"^(?:(?:please|can you|could you|would you)\s+)?"
            r"scroll\s+(up|down)\s+(?:in|on)\s+(?:the\s+)?(.+)$",
            text.strip(),
            re.IGNORECASE,
        )
        if scroll_match and " and " not in scroll_match.group(2).lower():
            target_query = scroll_match.group(2).strip().strip("\"'")
            element, error = self._resolve_ui_target(target_query)
            if element is None and not error.startswith("I couldn't find"):
                return error
            args = {"name": target_query, "direction": scroll_match.group(1).lower()}
            if element is not None:
                args["runtime_id"] = element["runtime_id"]
                args["name"] = element.get("name", target_query)
            return self.action_executor.execute({"tool": "scroll_element", "args": args})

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

        # --- Global desktop / window / file commands (Phase 6) ---
        global_plan = self._plan_global_command(text)
        if global_plan and len(global_plan) == 1:
            return self.action_executor.execute(global_plan[0])

        return None

    # ---------- Deterministic command planning ----------
    # Implementations live in jo_ai.agent.intents (pure functions); these
    # wrappers keep the historical call sites and tests working.

    _REQUEST_PREFIX = _intents.REQUEST_PREFIX
    _DOCUMENT_EXT = _intents.DOCUMENT_EXT

    @classmethod
    def _strip_request_prefix(cls, text: str) -> str:
        return _intents.strip_request_prefix(text)

    @staticmethod
    def _split_multi_step(text: str) -> list[str]:
        return _intents.split_multi_step(text)

    @staticmethod
    def _unquote(text: str) -> str:
        return _intents.unquote(text)

    def _plan_annotation_command(self, text: str) -> list[dict] | None:
        """Parse drawing-overlay commands: arrows, boxes, circles, text notes."""
        return _intents.plan_annotation_command(text)

    def _plan_multi_step(self, parts: list[str]) -> list[dict] | None:
        """Return a combined plan only if *every* part is a local command."""
        return _intents.plan_multi_step(parts)

    def _run_plan(self, planned: list[dict]) -> str:
        if len(planned) > 5:
            return "❌ A plan can have at most 5 steps; please shorten the request."
        if len(planned) == 1:
            return self.action_executor.execute(planned[0])
        return "\n".join(self.action_executor.execute_batch(planned))

    def _plan_key_command(self, text: str) -> list[dict] | None:
        """Plan ``press enter`` / ``press ctrl+s`` / ``hotkey ctrl+shift+esc``."""
        return _intents.plan_key_command(text)

    def _plan_pointer_command(self, text: str) -> list[dict] | None:
        """Plan raw pointer commands (coordinates / wheel) without UIA targets."""
        return _intents.plan_pointer_command(text)

    def _plan_global_command(self, text: str) -> list[dict] | None:
        """Parse one global desktop/window/file command into action dicts."""
        return _intents.plan_global_command(text)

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
        return _intents.wants_desktop_action(text)

    @staticmethod
    def _starter_content(path: str, description: str, lang: str) -> str:
        """Generate sensible starter content for a new file."""
        return _intents.starter_content(path, description, lang)

    def _wants_action(self, text: str) -> bool:
        return _intents.wants_action(text)

    def _vision_system_prompt(self) -> str:
        """System prompt for turns that include one or more images."""
        return _prompts.vision_system_prompt(
            str(self.config.get("custom_instructions", "") or "")
        )

    def _build_chat_prompt(self, user_input: str) -> str:
        """Short system prompt + custom instructions + bounded workspace context."""
        return _prompts.chat_system_prompt(
            str(self.config.get("custom_instructions", "") or ""),
            self.context.build(user_input),
        )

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

        prompt = _prompts.action_plan_prompt(user_input, desktop_context)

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
        return _prompts.help_text()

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
        try:
            frame = self.capture_screen_frame(mode="active_window")
        except Exception as exc:  # noqa: BLE001
            logger.error("Screen capture failed: %s", exc)
            return f"❌ Could not capture screen: {exc}"
        title = f" ({frame.window_title})" if frame.window_title else ""
        resized = "resized" if frame.resized else "original size"
        return (
            f"📸 Screenshot saved ({frame.mode}{title}, {frame.width}x{frame.height}, "
            f"{resized}, {frame.bytes // 1024} KB): {frame.path}"
        )

    # ---------- Natural-language screen questions (real VLM analysis) ----------
    # Classifiers/cleaners live in jo_ai.agent.intents; wrappers remain for
    # backwards compatibility.

    _SCREEN_QUESTION_RE = _intents.SCREEN_QUESTION_RE
    _DEEPER_SCREEN_RE = _intents.DEEPER_SCREEN_RE
    _BULLET_RE = _intents.BULLET_RE

    @classmethod
    def _wants_screen_question(cls, text: str) -> bool:
        """True for chat questions about what is currently visible on screen."""
        return _intents.wants_screen_question(text)

    @classmethod
    def _wants_deeper_screen(cls, text: str) -> bool:
        """True for short follow-ups asking for a deeper look at the same screen."""
        return _intents.wants_deeper_screen(text)

    def _reset_last_screen(self) -> None:
        self._last_screen = None

    @classmethod
    def _split_answer_units(cls, text: str) -> list[str]:
        """Split a VLM answer into sentences, keeping bullet lines intact."""
        return _intents.split_answer_units(text)

    @classmethod
    def _normalize_unit(cls, unit: str) -> str:
        return _intents.normalize_unit(unit)

    @classmethod
    def _clean_vision_answer(cls, text: str, *, previous_answer: str = "") -> str:
        """Remove VLM repetition loops and, for deeper follow-ups, old sentences."""
        return _intents.clean_vision_answer(text, previous_answer=previous_answer)

    @staticmethod
    def _screen_question_prompt(text: str, *, previous: dict | None = None, deeper: bool = False) -> str:
        """Turn a chat question into a clear, detail-seeking VLM prompt."""
        return _intents.screen_question_prompt(text, previous=previous, deeper=deeper)

    def _answer_screen_question(
        self,
        text: str,
        *,
        on_delta: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
        deeper: bool = False,
    ) -> str:
        """Capture the screen and answer *text* with the local GenieX VLM."""
        previous = getattr(self, "_last_screen", None)
        question = self._screen_question_prompt(
            text, previous=previous, deeper=deeper and previous is not None
        )
        try:
            result = self.ask_about_screen(
                question,
                on_delta=on_delta,
                cancel_event=cancel_event,
                use_memory=True,
                zoom=bool(deeper and previous is not None),
            )
            frame = result.get("frame") or {}
            raw_answer = str(result.get("answer") or "").strip()
            previous_answer = str((previous or {}).get("answer") or "") if deeper else ""
            reply = self._clean_vision_answer(raw_answer, previous_answer=previous_answer)
            if not raw_answer:
                reply = "(No answer from the local vision model.)"
            elif not reply:
                reply = (
                    "I re-checked a fresh screenshot but could not find new details beyond "
                    "the previous answer."
                )
            self._last_screen = {
                "question": str(text or "").strip(),
                "answer": reply,
                "frame_path": frame.get("path") if isinstance(frame, dict) else None,
            }
            return reply
        except Exception as exc:  # noqa: BLE001
            logger.error("Screen question failed: %s", exc)
            return f"❌ Screen analysis failed: {exc}"

    def _describe_screen_visually(self, prompt: str) -> str:
        question = prompt or (
            "Describe the visible app window in detail: its title, purpose, layout, "
            "important visible text and controls, and current state."
        )
        try:
            result = self.ask_about_screen(question, mode="active_window", use_memory=True)
        except Exception as exc:  # noqa: BLE001
            logger.error("Visual screen analysis failed: %s", exc)
            return f"❌ {exc}"
        return self._clean_vision_answer(str(result.get("answer") or "")) or "(No answer from the local vision model.)"

    def _start_live_screen_command(self) -> str:
        """Start periodic sampled screen awareness from a chat/natural command."""
        try:
            status = self.start_screen_monitor()
        except Exception as exc:  # noqa: BLE001
            return f"? Live screen could not start: {exc}"
        interval = status.get("interval")
        return (
            f"Live screen awareness is ON (screenshots every {interval}s, analyzed locally; "
            f"this is periodic sampling, not continuous video). Say 'stop screen sharing' or press "
            f"the emergency STOP hotkey to turn it off. {status.get('note', '')}"
        ).strip()

    def _stop_live_screen_command(self) -> str:
        status = self.screen_monitor_status()
        if not status.get("running"):
            return "Live screen awareness is already off."
        stopped = self.stop_screen_monitor()
        captures = stopped.get("captures", 0)
        unique = stopped.get("unique_frames", 0)
        return (
            f"Live screen awareness stopped after {captures} capture(s) "
            f"({unique} unique frame(s))."
        )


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
