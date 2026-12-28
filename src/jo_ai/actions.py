"""Action executor for JO AI.

Parses structured action proposals from the model and executes them
through the approved tools: filesystem writes, terminal commands, git,
and desktop automation (UIA).

Actions are sent by the model in a fenced JSON block like:

```json
{
  "tool": "write_file",
  "args": {"path": "hello.py", "content": "print('hi')\n"},
  "requires_approval": true
}
```

The app decides whether approval is needed based on policy, not the
model's `requires_approval` field.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from typing import Any, Callable

from jo_ai.tools.write_tool import WriteTool, WriteToolError
from jo_ai.tools.terminal import TerminalTool, TerminalError
from jo_ai.tools.git_tools import GitTools
from jo_ai.tools import file_ops
from jo_ai.desktop_uia import DesktopUIA

logger = logging.getLogger("jo_ai.actions")


class ActionError(Exception):
    """Raised when an action cannot be parsed or executed."""


# Tools that change the desktop, files or other state and therefore need
# explicit approval before they run.
_ALWAYS_APPROVE = {
    "write_file", "apply_patch", "run_command", "git_commit", "git_push",
    "click_element", "type_text", "scroll_element",
    # Phase 6 - pointer/keyboard/window application control
    "move_mouse", "click", "drag", "keyboard_type", "press_key", "hotkey", "scroll",
    "open_app", "focus_window", "close_window",
    # Phase 6 — file/folder operations
    "make_folder", "copy_path", "move_path", "delete_path",
}

# Tools that require the global automation switch to be on.
_AUTOMATION_TOOLS = {
    "click_element", "type_text", "scroll_element", "highlight_element",
    "highlight_elements", "capture_active_window", "get_active_window",
    "list_ui_elements", "move_mouse", "click", "drag", "keyboard_type", "press_key",
    "hotkey", "scroll", "open_app", "focus_window", "close_window",
    "list_windows", "make_folder", "copy_path", "move_path", "delete_path",
    "list_folder",
    # On-screen overlays (click-through; never modify other apps)
    "screen_annotation", "clear_annotations",
    # Visual grounding (screenshot -> VLM -> screen coordinates)
    "locate_element",
}


def _derive_status(result: str) -> str:
    text = str(result or "")
    if text.startswith("⏹"):
        return "cancelled"
    if text.startswith("⏱"):
        return "timeout"
    if "denied" in text.lower() and text.startswith("❌"):
        return "denied"
    if "Approval is required" in text:
        return "denied"
    if text.startswith("❌"):
        return "error"
    return "ok"


def _derive_verified(result: str) -> bool | None:
    lower = str(result or "").lower()
    if "could not verify" in lower or "not verified" in lower or "unverified" in lower:
        return False
    if "verified" in lower:
        return True
    return None


class ActionExecutor:
    """Executes model-proposed actions through safe tool adapters."""

    def __init__(
        self,
        write_tool: WriteTool,
        terminal: TerminalTool,
        git: GitTools | None = None,
        desktop: DesktopUIA | None = None,
        approval_callback=None,
        task_controller=None,
        step_callback=None,
        cursor_callback: Callable[[dict[str, int]], None] | None = None,
        action_delay: float = 0.0,
        audit_callback: Callable[[dict[str, Any]], None] | None = None,
        desktop_input: Any = None,
        allowed_folders_getter: Callable[[], list[str]] | None = None,
        automation_enabled_getter: Callable[[], bool] | None = None,
        allowed_folders: list[str] | None = None,
        input_event_callback: Callable[[dict[str, Any]], None] | None = None,
        visual_grounder=None,
    ) -> None:
        self.write_tool = write_tool
        self.terminal = terminal
        self.git = git
        self.desktop = desktop
        self.approval_callback = approval_callback  # callable(change) -> bool
        self.task_controller = task_controller
        self.step_callback = step_callback  # callable(str) -> None
        self.cursor_callback = cursor_callback
        self.action_delay = action_delay
        self.audit_callback = audit_callback
        self._desktop_input = desktop_input
        self.allowed_folders_getter = allowed_folders_getter
        self.automation_enabled_getter = automation_enabled_getter
        self.allowed_folders = list(allowed_folders or [])
        # Optional observer for virtual-keyboard typing HUD (thread-safe callers).
        self.input_event_callback = input_event_callback
        # Optional VisualGrounder for controls UIA cannot expose.
        self.visual_grounder = visual_grounder

    def _notify_input(self, action: str, **fields: Any) -> None:
        callback = getattr(self, "input_event_callback", None)
        if not callable(callback):
            return
        try:
            callback({"action": action, **fields})
        except Exception:  # noqa: BLE001
            logger.debug("Input event callback failed", exc_info=True)

    # ---------- Input / config helpers ----------

    @property
    def desktop_input(self):
        """Lazily create a :class:`DesktopInput` (so imports stay cheap)."""
        if self._desktop_input is None:
            from jo_ai.desktop_input import DesktopInput

            self._desktop_input = DesktopInput()
        return self._desktop_input

    def _wait_if_paused(self) -> None:
        if self.task_controller is not None:
            self.task_controller.wait_if_paused()

    def _automation_enabled(self) -> bool:
        if callable(self.automation_enabled_getter):
            try:
                return bool(self.automation_enabled_getter())
            except Exception:  # noqa: BLE001
                return True
        return True

    def _current_allowed_folders(self) -> list[str]:
        if callable(self.allowed_folders_getter):
            try:
                value = self.allowed_folders_getter()
                return [str(item) for item in (value or [])]
            except Exception:  # noqa: BLE001
                return list(self.allowed_folders)
        return list(self.allowed_folders)

    def _workspace_root(self) -> str:
        root = getattr(self.write_tool, "workspace_root", None)
        if root is None:
            raise ActionError("No workspace is configured for file operations.")
        return str(root)

    def parse_actions(self, text: str) -> list[dict[str, Any]]:
        """Extract action JSON blocks from model response text.

        Returns a list of action dicts. Plain text (no actions) returns [].
        """
        actions: list[dict[str, Any]] = []

        # Find fenced JSON blocks
        pattern = r"```(?:json)?\s*\n(.*?)\n```"
        matches = re.findall(pattern, text, re.DOTALL | re.IGNORECASE)

        for match in matches:
            match = match.strip()
            if not match:
                continue
            try:
                action = json.loads(match)
                if isinstance(action, dict) and "tool" in action:
                    actions.append(action)
            except json.JSONDecodeError:
                continue

        return actions

    def execute(self, action: dict[str, Any]) -> str:
        """Execute a single action dict. Returns a human-readable result."""
        return self._execute_logged(action)

    def execute_batch(self, actions: list[dict[str, Any]], limit: int = 5) -> list[str]:
        """Preview and approve one bounded plan, then execute its steps in order."""
        plan = actions[:min(max(limit, 0), 5)]
        if not plan:
            return []

        if any(self._requires_approval(action) for action in plan):
            if not self.approval_callback:
                message = "❌ Approval is required, but no approval dialog is configured; nothing was executed."
                for action in plan:
                    self._audit(action, message, 0.0, approved=False, status="denied")
                return [message]
            preview = "Approve this plan?\n\n" + "\n".join(
                f"{index}. {self._preview(action)}"
                for index, action in enumerate(plan, start=1)
            )
            if not self.approval_callback(preview):
                message = "❌ User denied the action plan; nothing was executed."
                for action in plan:
                    self._audit(action, message, 0.0, approved=False, status="denied")
                return [message]
            # Clicking "Yes" in the approval dialog is itself physical input;
            # do not let that pause the very plan the user just approved.
            if self.task_controller is not None:
                self.task_controller.clear_pause()

        results = []
        for action in plan:
            result = self._execute_logged(action, approval_granted=True)
            results.append(result)
            if result.startswith(("❌", "⏹")):
                break
        return results

    # ---------- Audit logging ----------

    @staticmethod
    def _short_args(args: Any) -> dict[str, Any]:
        if not isinstance(args, dict):
            return {}
        cleaned: dict[str, Any] = {}
        for key, value in args.items():
            if isinstance(value, str) and len(value) > 160:
                cleaned[str(key)] = value[:157] + "..."
            elif isinstance(value, (list, tuple)) and len(value) > 12:
                cleaned[str(key)] = list(value[:12]) + ["..."]
            else:
                cleaned[str(key)] = value
        return cleaned

    def _audit(
        self,
        action: dict[str, Any],
        result: str,
        duration: float,
        *,
        approved: bool | None = None,
        status: str | None = None,
    ) -> None:
        if self.audit_callback is None:
            return
        tool = str(action.get("tool", "")) if isinstance(action, dict) else ""
        args = action.get("args", {}) if isinstance(action, dict) else {}
        final_status = status or _derive_status(result)
        if approved is None:
            if self._requires_approval(action):
                approved = final_status not in {"denied", "cancelled"}
            else:
                approved = None
        entry = {
            "tool": tool,
            "status": final_status,
            "approved": approved,
            "verified": _derive_verified(result),
            "summary": str(result or "")[:400],
            "args": self._short_args(args),
            "duration_ms": int(max(0.0, duration) * 1000),
            "timestamp": time.time(),
        }
        try:
            self.audit_callback(entry)
        except Exception:  # noqa: BLE001
            logger.debug("Audit callback failed for %s", tool, exc_info=True)

    def _execute_logged(self, action: dict[str, Any], approval_granted: bool = False) -> str:
        started = time.monotonic()
        try:
            result = self._execute_action(action, approval_granted=approval_granted)
        except Exception as exc:  # noqa: BLE001
            tool = action.get("tool", "action") if isinstance(action, dict) else "action"
            result = f"❌ {tool} failed: {exc}"
        self._audit(action, result, time.monotonic() - started)
        return result

    def _requires_approval(self, action: dict[str, Any]) -> bool:
        return bool(action.get("requires_approval", False)) or action.get("tool", "") in _ALWAYS_APPROVE

    def _execute_action(
        self, action: dict[str, Any], approval_granted: bool = False
    ) -> str:
        """Execute one action after task cancellation and approval checks."""
        # Only respect cancellation here.  The "pause on user input" state is
        # for physical activity *during* execution (checked between steps and
        # keystrokes); the typing/click that submitted the request must not
        # delay the plan the user just asked for.
        if self.task_controller:
            try:
                self.task_controller.check()
            except InterruptedError as exc:
                return f"⏹️ {exc}"

        tool = action.get("tool", "")
        args = action.get("args", {})
        if not isinstance(args, dict):
            args = {}

        if self.step_callback:
            self.step_callback(f"→ {tool}")

        if tool in _AUTOMATION_TOOLS and not self._automation_enabled():
            return "❌ Automation is disabled in Settings (automation_enabled = false)."

        if self._requires_approval(action) and not approval_granted:
            if not self.approval_callback:
                return f"❌ Approval is required for {tool}, but no approval dialog is configured."
            # Build a preview for the user
            preview = self._preview(action)
            if not self.approval_callback(preview):
                return f"❌ User denied: {tool}"
            if self.task_controller is not None:
                self.task_controller.clear_pause()

        try:
            if tool == "write_file":
                return self._write_file(args)
            elif tool == "apply_patch":
                return self._apply_patch(args)
            elif tool == "run_command":
                return self._run_command(args)
            elif tool == "git_status":
                return self._git_status()
            elif tool == "git_diff":
                return self._git_diff()
            elif tool == "git_commit":
                return self._git_commit(args)
            elif tool == "git_push":
                return self._git_push(args)
            elif tool == "get_active_window":
                return self._get_active_window()
            elif tool == "list_ui_elements":
                return self._list_ui_elements()
            elif tool == "capture_active_window":
                return self._capture_active_window()
            elif tool == "click_element":
                return self._click_element(args)
            elif tool == "type_text":
                return self._type_text(args)
            elif tool == "scroll_element":
                return self._scroll_element(args)
            elif tool == "locate_element":
                return self._locate_element(args)
            elif tool == "highlight_element":
                return self._highlight_element(args)
            elif tool == "highlight_elements":
                return self._highlight_elements(args)
            # --- Phase 6: pointer / keyboard / window / file operations ---
            elif tool == "list_windows":
                return self._list_windows(args)
            elif tool == "move_mouse":
                return self._move_mouse(args)
            elif tool == "click":
                return self._click(args)
            elif tool == "drag":
                return self._drag(args)
            elif tool == "screen_annotation":
                return self._screen_annotation(args)
            elif tool == "clear_annotations":
                return self._clear_annotations()
            elif tool == "keyboard_type":
                return self._keyboard_type(args)
            elif tool == "press_key":
                return self._press_key(args)
            elif tool == "hotkey":
                return self._hotkey(args)
            elif tool == "scroll":
                return self._scroll(args)
            elif tool == "open_app":
                return self._open_app(args)
            elif tool == "focus_window":
                return self._focus_window(args)
            elif tool == "close_window":
                return self._close_window(args)
            elif tool == "make_folder":
                return self._make_folder(args)
            elif tool == "copy_path":
                return self._copy_path(args)
            elif tool == "move_path":
                return self._move_path(args)
            elif tool == "delete_path":
                return self._delete_path(args)
            elif tool == "list_folder":
                return self._list_folder(args)
            else:
                return f"❌ Unknown tool: {tool}"
        except InterruptedError as exc:
            return f"⏹️ {exc}"
        except Exception as exc:  # noqa: BLE001
            return f"❌ {tool} failed: {exc}"

    # ---------- Tool implementations ----------

    def _preview(self, action: dict[str, Any]) -> str:
        tool = action.get("tool", "")
        args = action.get("args", {})
        if tool == "write_file":
            return f"Write file '{args.get('path', '')}' ({len(args.get('content', ''))} bytes)"
        if tool == "apply_patch":
            diff = str(args.get("diff", ""))
            return f"Apply {len(diff.splitlines())} patch lines to '{args.get('path', '')}'"
        if tool == "run_command":
            return f"Run command: {args.get('command', '')}"
        if tool == "git_commit":
            files = args.get("files", [])
            suffix = f" (files: {', '.join(files)})" if files else ""
            return f"Create git commit: {args.get('message', 'Commit via JO AI')}{suffix}"
        if tool == "git_push":
            remote = args.get("remote", "origin")
            branch = args.get("branch") or "current branch"
            return f"Push {branch} to {remote}"
        if tool == "click_element":
            return f"Click UI element: {args.get('name', 'unknown')}"
        if tool == "type_text":
            return f"Type {args.get('text', '')!r} into {args.get('name', 'target')}"
        if tool == "scroll_element":
            return f"Scroll {args.get('direction', 'down')} in {args.get('name', 'target')}"
        if tool == "highlight_elements":
            names = args.get("names", [])
            return f"Highlight controls: {', '.join(map(str, names))}"
        if tool == "move_mouse":
            return f"Move mouse pointer to ({args.get('x')}, {args.get('y')})"
        if tool == "click":
            button = str(args.get("button", "left"))
            clicks = args.get("clicks", 1)
            prefix = "Double-" if str(clicks) == "2" else ""
            where = (
                f"({args.get('x')}, {args.get('y')})"
                if args.get("x") is not None or args.get("y") is not None
                else "the current pointer position"
            )
            return f"{prefix}{button} click at {where}"
        if tool == "drag":
            return (
                f"Drag from ({args.get('x1')}, {args.get('y1')}) to "
                f"({args.get('x2')}, {args.get('y2')}) with the {args.get('button', 'left')} button"
            )
        if tool == "screen_annotation":
            items = args.get("annotations")
            count = len(items) if isinstance(items, list) else 0
            return f"Draw {count} annotation(s) on screen (click-through overlay; no app is modified)"
        if tool == "clear_annotations":
            return "Clear on-screen annotations"
        if tool == "keyboard_type":
            return f"Type {str(args.get('text', ''))[:200]!r} into the focused control"
        if tool == "press_key":
            return f"Press key: {args.get('key', '')}"
        if tool == "hotkey":
            return f"Press hotkey: {args.get('keys', args.get('combo', ''))}"
        if tool == "scroll":
            return f"Scroll {args.get('direction', 'down')} {args.get('amount', 3)} step(s)"
        if tool == "open_app":
            extra = args.get("args")
            suffix = f" with arguments {extra!r}" if extra else ""
            return f"Open application: {args.get('app', '')}{suffix}"
        if tool == "focus_window":
            return f"Switch to window matching '{args.get('title', args.get('query', ''))}'"
        if tool == "close_window":
            return f"Close window matching '{args.get('title', args.get('query', args.get('hwnd', '')))}'"
        if tool == "make_folder":
            return f"Create folder '{args.get('path', '')}'"
        if tool == "copy_path":
            return f"Copy '{args.get('source', '')}' to '{args.get('destination', args.get('to', ''))}'"
        if tool == "move_path":
            return f"Move '{args.get('source', '')}' to '{args.get('destination', args.get('to', ''))}'"
        if tool == "delete_path":
            return f"Delete '{args.get('path', '')}' (Recycle Bin when possible)"
        if tool == "list_folder":
            return f"List folder '{args.get('path', '')}'"
        if tool == "list_windows":
            return "List open windows"
        return f"Execute {tool}"

    def _move_cursor_to_element(self, runtime_id: list[int]) -> None:
        if not self.desktop:
            raise ActionError("Desktop automation is unavailable.")
        bounds = self.desktop.get_element_bounds(runtime_id)
        if not bounds:
            raise ActionError("Target is not visible; no desktop action was performed.")
        generation = (
            self.task_controller.activity_generation if self.task_controller else None
        )
        if self.cursor_callback:
            self.cursor_callback(bounds)
        if (
            self.task_controller
            and generation != self.task_controller.activity_generation
        ):
            raise InterruptedError("User input interrupted the desktop action")

    def _write_file(self, args: dict[str, Any]) -> str:
        path = args.get("path", "")
        content = args.get("content", "")
        if not path:
            raise ActionError("write_file requires 'path'")
        change = self.write_tool.stage_write(path, content)
        self.write_tool.approve(0)
        applied = self.write_tool.apply_approved()
        self.write_tool.record(path, "write", f"Created/updated {path}")
        return f"✅ Wrote {path} ({len(content)} bytes)"

    def _apply_patch(self, args: dict[str, Any]) -> str:
        path = args.get("path", "")
        diff = args.get("diff", "")
        if not path:
            raise ActionError("apply_patch requires 'path'")
        change = self.write_tool.stage_patch(path, diff)
        self.write_tool.approve(0)
        applied = self.write_tool.apply_approved()
        self.write_tool.record(path, "patch", f"Patched {path}")
        return f"✅ Patched {path}"

    def _run_command(self, args: dict[str, Any]) -> str:
        cmd = args.get("command", "")
        if not cmd:
            raise ActionError("run_command requires 'command'")
        # Split into args array (no shell=True)
        parts = cmd.split()
        timeout = args.get("timeout")
        try:
            timeout = int(timeout) if timeout is not None else None
        except (TypeError, ValueError):
            timeout = None
        if timeout is not None:
            timeout = max(5, min(timeout, 600))
        task = self.task_controller
        cancel_event = getattr(task, "cancel_event", None) if task is not None else None
        if self.step_callback:
            self.step_callback(f"⌨ {cmd[:40]}")
        result = self.terminal.run(parts, timeout=timeout, cancel_event=cancel_event)
        if getattr(result, "cancelled", False):
            return f"⏹️ Command cancelled by user: {cmd}\n{result.stdout}\n{result.stderr}"
        if result.timed_out:
            return f"⏱️ Command timed out: {cmd}\n{result.stdout}\n{result.stderr}"
        return (
            f"✅ Exit {result.exit_code}\n"
            f"STDOUT:\n{result.stdout}\n"
            f"STDERR:\n{result.stderr}"
        )

    def _git_status(self) -> str:
        if not self.git:
            return "❌ Git tools not available"
        result = self.git.status()
        return f"✅ Git status:\n{result.stdout}\n{result.stderr}"

    def _git_diff(self) -> str:
        if not self.git:
            return "❌ Git tools not available"
        result = self.git.diff()
        return f"✅ Git diff:\n{result.stdout}\n{result.stderr}"

    def _git_commit(self, args: dict[str, Any]) -> str:
        if not self.git:
            return "❌ Git tools not available"
        message = args.get("message", "Commit via JO AI")
        files = args.get("files", [])
        if files:
            self.git.add(files)
        result = self.git.commit(message)
        return f"✅ Git commit:\n{result.stdout}\n{result.stderr}"

    def _git_push(self, args: dict[str, Any]) -> str:
        if not self.git:
            return "❌ Git tools not available"
        remote = args.get("remote", "origin")
        branch = args.get("branch")
        result = self.git.push(remote, branch)
        return f"✅ Git push:\n{result.stdout}\n{result.stderr}"

    def _get_active_window(self) -> str:
        if not self.desktop:
            return "❌ Desktop automation not available"
        info = self.desktop.get_active_window()
        if not info or "error" in info:
            return f"❌ {info.get('error', 'No active window')}"
        return (
            f"🪟 Active window: {info.get('name', 'Unknown')}\n"
            f"Class: {info.get('class_name', 'Unknown')}\n"
            f"Bounds: {info.get('bounding_rect', {})}"
        )

    def _list_ui_elements(self) -> str:
        if not self.desktop:
            return "❌ Desktop automation not available"
        elements = self.desktop.list_ui_elements(max_depth=2)
        if not elements:
            return "📭 No UI elements detected"
        lines = ["📋 UI Elements:"]
        for el in elements[:25]:
            name = el.get("name", "") or "(no name)"
            ctype = el.get("control_type", "Unknown")
            enabled = "enabled" if el.get("is_enabled") else "disabled"
            lines.append(f"  • {name} [{ctype}] ({enabled})")
        return "\n".join(lines)

    def _capture_active_window(self) -> str:
        if not self.desktop:
            return "❌ Desktop automation not available"
        path = self.desktop.capture_active_window()
        if not path:
            return "❌ Could not capture screen"
        return f"📸 Screenshot saved: {path}"

    def _highlight_element(self, args: dict[str, Any]) -> str:
        """Find a UI element by name/runtime_id and return a __GUIDE__ marker.

        The notch parses this marker and draws the on-screen highlight ring
        on the main Qt thread.
        """
        if not self.desktop:
            return "❌ Desktop automation not available"
        name_query = str(args.get("name", "")).lower()
        runtime_id = args.get("runtime_id", [])

        if runtime_id:
            elements = self.desktop.list_ui_elements(max_depth=6)
            for el in elements:
                if el.get("runtime_id") == runtime_id:
                    r = el.get("bounding_rect", {})
                    if r:
                        return (
                            f"__GUIDE__:{r.get('left',0)},{r.get('top',0)},"
                            f"{r.get('right',0)},{r.get('bottom',0)}:{el.get('name','Target')}"
                        )
            return "❌ Element not found"

        if not name_query:
            return "❌ highlight_element requires 'name' or 'runtime_id'"

        elements = self.desktop.list_ui_elements(max_depth=6)
        best = None
        best_score = 0
        for el in elements:
            el_name = str(el.get("name", "") or "").lower()
            if not el_name:
                continue
            score = sum(1 for w in name_query.split() if len(w) > 2 and w in el_name)
            if score > best_score:
                best_score = score
                best = el

        if best and best.get("bounding_rect"):
            r = best["bounding_rect"]
            label = best.get("name", "Target")
            return (
                f"__GUIDE__:{r.get('left',0)},{r.get('top',0)},"
                f"{r.get('right',0)},{r.get('bottom',0)}:{label}"
            )
        # UIA found nothing — try locating the control visually instead.
        try:
            target = self._ground_target(str(args.get("name", "")))
        except ActionError as exc:
            return (
                f"🔍 Could not find a control matching '{args.get('name', '')}' "
                f"on screen ({exc})."
            )
        return (
            f"__GUIDE__:{target.left},{target.top},{target.right},{target.bottom}:"
            f"{target.label} (visual {target.confidence:.0%})"
        )

    def _highlight_elements(self, args: dict[str, Any]) -> str:
        """Return validated UIA bounds for a small multi-target annotation."""
        if not self.desktop:
            return "❌ Desktop automation not available"
        names = args.get("names")
        if not isinstance(names, list) or not 1 <= len(names) <= 8:
            return "❌ highlight_elements requires 1 to 8 control names"
        if any(not isinstance(name, str) or not name.strip() for name in names):
            return "❌ Every highlighted control must have a non-empty name"

        controls = [
            item
            for item in self.desktop.list_ui_elements(max_depth=6)
            if item.get("name")
            and item.get("runtime_id")
            and item.get("is_enabled", False)
            and not item.get("is_offscreen", False)
            and item.get("bounding_rect")
        ]
        annotations: list[dict[str, Any]] = []
        for query in names:
            normalized = query.strip().casefold()
            exact = [
                item for item in controls
                if str(item["name"]).casefold() == normalized
            ]
            matches = exact or [
                item for item in controls
                if normalized in str(item["name"]).casefold()
            ]
            unique = {tuple(item["runtime_id"]): item for item in matches}
            if len(unique) != 1:
                if not unique:
                    return f"❌ Could not find a visible control named '{query}'"
                choices = ", ".join(str(item["name"]) for item in list(unique.values())[:5])
                return f"❌ Multiple controls match '{query}': {choices}"

            element = next(iter(unique.values()))
            rect = element["bounding_rect"]
            left, top = int(rect["left"]), int(rect["top"])
            right, bottom = int(rect["right"]), int(rect["bottom"])
            if right <= left or bottom <= top:
                return f"❌ Control '{element['name']}' has invalid screen bounds"
            annotations.append({
                "left": left,
                "top": top,
                "right": right,
                "bottom": bottom,
                "label": str(element["name"])[:80],
            })

        return "__GUIDES__:" + json.dumps(annotations, ensure_ascii=True)

    def _pause_after_action(self) -> None:
        if self.action_delay > 0:
            import time
            time.sleep(self.action_delay)

    def _name_arg(self, args: dict[str, Any]) -> str:
        return str(args.get("name", "") or "").strip()

    def _ground_target(self, description: str):
        """Ask the visual grounder for a validated screen target."""
        grounder = getattr(self, "visual_grounder", None)
        if grounder is None:
            raise ActionError("Visual grounding is not available.")
        try:
            return grounder.locate(description)
        except Exception as exc:  # noqa: BLE001
            raise ActionError(str(exc)) from exc

    def _move_cursor_to_bounds(self, bounds: dict[str, int]) -> None:
        """Animate the OS pointer to a bounds dict (UIA or visual target)."""
        if not self.cursor_callback:
            return
        generation = (
            self.task_controller.activity_generation if self.task_controller else None
        )
        self.cursor_callback(bounds)
        if (
            self.task_controller
            and generation != self.task_controller.activity_generation
        ):
            raise InterruptedError("User input interrupted the desktop action")

    def _visual_pointer_click(self, x: int, y: int) -> None:
        self.desktop_input.click(
            x, y, button="left", clicks=1, should_stop=self._wait_if_paused
        )
        self._notify_input("click", x=x, y=y, button="left", clicks=1)

    def _click_element(self, args: dict[str, Any]) -> str:
        if not self.desktop:
            return "❌ Desktop automation not available"
        runtime_id = args.get("runtime_id", [])
        name = self._name_arg(args)
        if runtime_id:
            self._move_cursor_to_element(runtime_id)
            ok = self.desktop.click_element(runtime_id)
            self._pause_after_action()
            if ok:
                return "✅ Clicked element"
            if not name:
                return "❌ Click failed"
            # UIA click failed — try visual grounding with the control name.
        elif not name:
            return "❌ click_element requires 'runtime_id' or 'name'"
        return self._visual_click(name)

    def _visual_click(self, name: str) -> str:
        try:
            target = self._ground_target(name)
        except ActionError as exc:
            return f"❌ Click failed — could not locate '{name}' on screen: {exc}"
        self._move_cursor_to_bounds(target.bounds)
        x, y = target.center
        self._visual_pointer_click(x, y)
        self._pause_after_action()
        return f"✅ Clicked '{target.label}' at ({x}, {y}) — {target.note}"

    def _type_text(self, args: dict[str, Any]) -> str:
        if not self.desktop:
            return "❌ Desktop automation not available"
        runtime_id = args.get("runtime_id", [])
        text = args.get("text", "")
        name = self._name_arg(args)
        if not runtime_id and not name:
            return "❌ type_text requires 'runtime_id' or 'name'"
        if runtime_id:
            self._move_cursor_to_element(runtime_id)
            ok = self.desktop.type_text(runtime_id, text)
            if ok:
                return "✅ Typed text"
            if not name:
                return "❌ Type failed"
        return self._visual_type(name, str(text))

    def _visual_type(self, name: str, text: str) -> str:
        try:
            target = self._ground_target(name)
        except ActionError as exc:
            return f"❌ Type failed — could not locate '{name}' on screen: {exc}"
        before = self._focused_value()
        self._move_cursor_to_bounds(target.bounds)
        x, y = target.center
        self._visual_pointer_click(x, y)  # focus the control first
        self._notify_input("type", text=text)
        typed = self.desktop_input.type_text(
            text, should_stop=self._wait_if_paused
        )
        after = self._focused_value()
        self._pause_after_action()
        x, y = target.center
        verify = ""
        if before is not None and after is not None and after != before:
            verify = " (verified: focused control value changed)"
        return (
            f"✅ Typed {typed} characters into '{target.label}' at ({x}, {y})"
            f" — {target.note}{verify}"
        )

    def _scroll_element(self, args: dict[str, Any]) -> str:
        if not self.desktop:
            return "❌ Desktop automation not available"
        runtime_id = args.get("runtime_id", [])
        direction = args.get("direction", "down")
        amount = args.get("amount", 3)
        name = self._name_arg(args)
        if not runtime_id and not name:
            return "❌ scroll_element requires 'runtime_id' or 'name'"
        if runtime_id:
            self._move_cursor_to_element(runtime_id)
            ok = self.desktop.scroll_element(runtime_id, direction, amount)
            if ok:
                return f"✅ Scrolled {direction}"
            if not name:
                return "❌ Scroll failed"
        return self._visual_scroll(name, direction, amount)

    def _visual_scroll(self, name: str, direction: Any, amount: Any) -> str:
        try:
            target = self._ground_target(name)
        except ActionError as exc:
            return f"❌ Scroll failed — could not locate '{name}' on screen: {exc}"
        direction = str(direction or "down").lower()
        if direction not in {"up", "down"}:
            direction = "down"
        try:
            steps = max(1, min(30, int(amount or 3)))
        except (TypeError, ValueError):
            steps = 3
        wheel = steps * 120 if direction == "up" else -steps * 120
        self._move_cursor_to_bounds(target.bounds)
        x, y = target.center
        self.desktop_input.scroll(
            wheel, x=x, y=y, should_stop=self._wait_if_paused
        )
        self._notify_input("scroll", direction=direction, amount=steps, x=x, y=y)
        self._pause_after_action()
        return (
            f"✅ Scrolled {direction} {steps} step(s) over '{target.label}' "
            f"at ({x}, {y}) — {target.note}"
        )

    def _locate_element(self, args: dict[str, Any]) -> str:
        """Read-only: highlight where the VLM thinks a control is on screen."""
        name = self._name_arg(args)
        if not name:
            raise ActionError("locate_element requires 'name'")
        target = self._ground_target(name)
        label = f"{target.label} (visual {target.confidence:.0%})"
        return (
            f"__GUIDE__:{target.left},{target.top},{target.right},{target.bottom}:{label}"
        )

    # ---------- Phase 6: global pointer / keyboard tools ----------

    def _focused_value(self) -> str | None:
        if not self.desktop:
            return None
        reader = getattr(self.desktop, "focused_value", None)
        if not callable(reader):
            return None
        try:
            return reader()
        except Exception:  # noqa: BLE001
            return None

    def _list_windows(self, args: dict[str, Any]) -> str:
        from jo_ai import desktop_windows as dw

        query = str(args.get("query", "") or "").strip().lower()
        try:
            windows = dw.list_windows(visible_only=True)
        except Exception as exc:  # noqa: BLE001
            return f"❌ Could not list windows: {exc}"
        if query:
            windows = [
                window
                for window in windows
                if query in str(window.get("title", "")).lower()
                or query in str(window.get("process", "")).lower()
                or query in str(window.get("class_name", "")).lower()
            ]
        if not windows:
            suffix = f" matching '{query}'" if query else ""
            return f"🪟 No open windows found{suffix}."
        lines = [f"🪟 Open windows ({len(windows)}):"]
        for window in windows[:20]:
            active = " ← active" if window.get("is_foreground") else ""
            process = window.get("process") or "?"
            lines.append(f"  • {str(window.get('title', ''))[:70]} [{process}]{active}")
        return "\n".join(lines)

    def _move_mouse(self, args: dict[str, Any]) -> str:
        if args.get("x") is None or args.get("y") is None:
            raise ActionError("move_mouse requires 'x' and 'y'")
        target_x, target_y = int(args["x"]), int(args["y"])
        duration = float(args.get("duration", 0.15) or 0.0)
        actual_x, actual_y = self.desktop_input.move_to(
            target_x, target_y, duration=duration, should_stop=self._wait_if_paused
        )
        self._pause_after_action()
        if abs(actual_x - target_x) <= 3 and abs(actual_y - target_y) <= 3:
            return f"✅ Moved mouse to ({actual_x}, {actual_y}) (verified)"
        return (
            f"⚠️ Mouse ended at ({actual_x}, {actual_y}) instead of "
            f"({target_x}, {target_y}); could not verify exact position."
        )

    def _click(self, args: dict[str, Any]) -> str:
        x = args.get("x")
        y = args.get("y")
        button = str(args.get("button", "left") or "left")
        clicks = int(args.get("clicks", 1) or 1)
        duration = float(args.get("duration", 0.05) or 0.0)
        actual_x, actual_y = self.desktop_input.click(
            None if x is None else int(x),
            None if y is None else int(y),
            button=button,
            clicks=clicks,
            duration=duration,
            should_stop=self._wait_if_paused,
        )
        self._pause_after_action()
        self._notify_input("click", x=actual_x, y=actual_y, button=button, clicks=clicks)
        where = f"({actual_x}, {actual_y})" if (x is not None or y is not None) else "the pointer position"
        return (
            f"✅ Clicked {button} at {where} "
            f"(pointer position confirmed; UI effect not verified)"
        )

    def _keyboard_type(self, args: dict[str, Any]) -> str:
        text = args.get("text")
        if text is None or str(text) == "":
            raise ActionError("keyboard_type requires non-empty 'text'")
        before = self._focused_value()
        self._notify_input("type", text=str(text))
        typed = self.desktop_input.type_text(
            str(text), should_stop=self._wait_if_paused
        )
        after = self._focused_value()
        self._pause_after_action()
        if before is not None and after is not None and after != before:
            return f"✅ Typed {typed} characters (verified: focused control value changed)"
        return (
            f"✅ Typed {typed} characters "
            f"(could not verify text in the focused control)"
        )

    def _press_key(self, args: dict[str, Any]) -> str:
        key = str(args.get("key", "") or "").strip()
        if not key:
            raise ActionError("press_key requires 'key'")
        self._notify_input("press", key=key)
        self.desktop_input.press_key(key, should_stop=self._wait_if_paused)
        self._pause_after_action()
        return f"✅ Pressed key '{key}' (key event sent; UI effect not verified)"

    def _hotkey(self, args: dict[str, Any]) -> str:
        keys = args.get("keys", args.get("combo", args.get("hotkey")))
        if not keys:
            raise ActionError("hotkey requires 'keys' (for example 'ctrl+s')")
        self._notify_input("hotkey", keys=str(keys))
        combo = self.desktop_input.hotkey(keys, should_stop=self._wait_if_paused)
        self._pause_after_action()
        return f"✅ Sent hotkey {combo} (key events sent; UI effect not verified)"

    def _scroll(self, args: dict[str, Any]) -> str:
        direction = str(args.get("direction", "down") or "down").lower()
        if direction not in {"up", "down"}:
            raise ActionError("scroll direction must be 'up' or 'down'")
        try:
            steps = max(1, min(30, int(args.get("amount", 3) or 3)))
        except (TypeError, ValueError) as exc:
            raise ActionError("scroll amount must be an integer") from exc
        wheel = steps * 120 if direction == "up" else -steps * 120
        x = args.get("x")
        y = args.get("y")
        actual_x, actual_y = self.desktop_input.scroll(
            wheel,
            x=None if x is None else int(x),
            y=None if y is None else int(y),
            should_stop=self._wait_if_paused,
        )
        self._pause_after_action()
        return (
            f"✅ Scrolled {direction} {steps} step(s) at ({actual_x}, {actual_y}) "
            f"(wheel event sent; scroll effect not verified)"
        )

    def _drag(self, args: dict[str, Any]) -> str:
        for name in ("x1", "y1", "x2", "y2"):
            if args.get(name) is None:
                raise ActionError("drag requires 'x1', 'y1', 'x2' and 'y2'")
        x1, y1 = int(args["x1"]), int(args["y1"])
        x2, y2 = int(args["x2"]), int(args["y2"])
        if x1 == x2 and y1 == y2:
            raise ActionError("drag start and end points must be different")
        if abs(x1 - x2) > 10_000 or abs(y1 - y2) > 10_000:
            raise ActionError("drag distance is too large")
        button = str(args.get("button", "left") or "left")
        duration = float(args.get("duration", 0.4) or 0.0)
        actual_x, actual_y = self.desktop_input.drag(
            x1,
            y1,
            x2,
            y2,
            button=button,
            duration=duration,
            should_stop=self._wait_if_paused,
        )
        self._pause_after_action()
        self._notify_input("drag", x=actual_x, y=actual_y, button=button)
        if abs(actual_x - x2) <= 3 and abs(actual_y - y2) <= 3:
            return (
                f"✅ Dragged {button} from ({x1}, {y1}) to ({actual_x}, {actual_y}) "
                f"(pointer endpoint verified; UI effect not verified)"
            )
        return (
            f"⚠️ Drag ended at ({actual_x}, {actual_y}) instead of ({x2}, {y2}); "
            f"could not verify the endpoint."
        )

    def _screen_annotation(self, args: dict[str, Any]) -> str:
        """Validate drawing annotations and return them for the Qt overlay."""
        from jo_ai.annotations import normalize_annotations

        items = normalize_annotations(args.get("annotations"))
        return "__ANNOTATIONS__:" + json.dumps(items, ensure_ascii=True)

    def _clear_annotations(self) -> str:
        return "__ANNOTATIONS__:[]"

    # ---------- Phase 6: windows & applications ----------

    def _open_app(self, args: dict[str, Any]) -> str:
        from jo_ai import desktop_windows as dw

        app = str(args.get("app", "") or "").strip()
        if not app:
            raise ActionError("open_app requires 'app'")
        try:
            wait = max(0.0, min(30.0, float(args.get("wait", 8) or 0)))
        except (TypeError, ValueError):
            wait = 8.0
        query = args.get("query")
        result = dw.open_app(
            app,
            args.get("args"),
            wait=wait,
            should_stop=self._wait_if_paused,
            query=str(query) if query else None,
        )
        pid = result.get("pid") or "?"
        window = result.get("window")
        if window:
            focus_note = ", brought to the foreground" if result.get("activated") else ""
            return (
                f"✅ Opened '{app}' (pid {pid}); window detected: "
                f"'{str(window.get('title', ''))[:70]}' (verified{focus_note})"
            )
        return (
            f"✅ Launched '{app}' (pid {pid}); no matching window appeared within "
            f"{wait:g}s (could not verify)"
        )

    def _focus_window(self, args: dict[str, Any]) -> str:
        from jo_ai import desktop_windows as dw

        title = str(args.get("title", args.get("query", args.get("name", ""))) or "").strip()
        if not title:
            raise ActionError("focus_window requires 'title'")
        window = dw.find_window(title)
        if not window:
            return f"❌ No open window matches '{title}'"
        if dw.activate_window(int(window["hwnd"])):
            return f"✅ Focused window '{str(window.get('title', title))[:70]}' (verified)"
        return f"❌ Could not bring window '{title}' to the foreground"

    def _close_window(self, args: dict[str, Any]) -> str:
        from jo_ai import desktop_windows as dw

        hwnd = args.get("hwnd")
        title = str(args.get("title", args.get("query", "")) or "").strip()
        window = None
        if hwnd is None:
            if not title:
                raise ActionError("close_window requires 'title' or 'hwnd'")
            window = dw.find_window(title)
            if not window:
                return f"❌ No open window matches '{title}'"
            hwnd = window["hwnd"]
        try:
            timeout = max(0.3, min(15.0, float(args.get("timeout", 3) or 3)))
        except (TypeError, ValueError):
            timeout = 3.0
        label = str(window.get("title", title))[:70] if window else f"hwnd {hwnd}"
        if dw.close_window(int(hwnd), timeout=timeout):
            return f"✅ Closed window '{label}' (verified)"
        return f"❌ Window '{label}' did not close within {timeout:g}s"

    # ---------- Phase 6: file / folder operations ----------

    def _path_arg(self, args: dict[str, Any], *names: str) -> str:
        for name in names:
            value = args.get(name)
            if isinstance(value, str) and value.strip():
                return value.strip()
        raise ActionError(f"Missing required path argument ({names[0]})")

    def _make_folder(self, args: dict[str, Any]) -> str:
        result = file_ops.make_folder(
            self._path_arg(args, "path"),
            self._workspace_root(),
            self._current_allowed_folders(),
        )
        return f"✅ Created folder {result['path']} (verified)"

    def _copy_path(self, args: dict[str, Any]) -> str:
        result = file_ops.copy_path(
            self._path_arg(args, "source", "src", "from"),
            self._path_arg(args, "destination", "dest", "to"),
            self._workspace_root(),
            self._current_allowed_folders(),
        )
        return f"✅ Copied {result['source']} → {result['destination']} (verified)"

    def _move_path(self, args: dict[str, Any]) -> str:
        result = file_ops.move_path(
            self._path_arg(args, "source", "src", "from"),
            self._path_arg(args, "destination", "dest", "to"),
            self._workspace_root(),
            self._current_allowed_folders(),
        )
        return f"✅ Moved {result['source']} → {result['destination']} (verified)"

    def _delete_path(self, args: dict[str, Any]) -> str:
        result = file_ops.delete_path(
            self._path_arg(args, "path"),
            self._workspace_root(),
            self._current_allowed_folders(),
        )
        where = "Recycle Bin" if result.get("method") == "recycle_bin" else "permanently"
        return f"✅ Deleted {result['path']} ({where}) (verified)"

    def _list_folder(self, args: dict[str, Any]) -> str:
        result = file_ops.list_folder(
            self._path_arg(args, "path"),
            self._workspace_root(),
            self._current_allowed_folders(),
            limit=int(args.get("limit", 40) or 40),
        )
        lines = [f"📁 {result['path']} ({result['count']}{'+' if result['truncated'] else ''} items):"]
        for entry in result["entries"]:
            if entry["type"] == "directory":
                lines.append(f"  {entry['name']}/")
            else:
                size = entry.get("size")
                lines.append(f"  {entry['name']} ({size} bytes)" if size is not None else f"  {entry['name']}")
        if result["count"] == 0:
            lines.append("  (empty)")
        return "\n".join(lines)
