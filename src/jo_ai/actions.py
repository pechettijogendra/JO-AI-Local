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
import re
from typing import Any, Callable

from jo_ai.tools.write_tool import WriteTool, WriteToolError
from jo_ai.tools.terminal import TerminalTool, TerminalError
from jo_ai.tools.git_tools import GitTools
from jo_ai.desktop_uia import DesktopUIA


class ActionError(Exception):
    """Raised when an action cannot be parsed or executed."""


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
        return self._execute_action(action)

    def execute_batch(self, actions: list[dict[str, Any]], limit: int = 5) -> list[str]:
        """Preview and approve one bounded plan, then execute its steps in order."""
        plan = actions[:min(max(limit, 0), 5)]
        if not plan:
            return []

        if any(self._requires_approval(action) for action in plan):
            if not self.approval_callback:
                return ["❌ Approval is required, but no approval dialog is configured; nothing was executed."]
            preview = "Approve this plan?\n\n" + "\n".join(
                f"{index}. {self._preview(action)}"
                for index, action in enumerate(plan, start=1)
            )
            if not self.approval_callback(preview):
                return ["❌ User denied the action plan; nothing was executed."]

        results = []
        for action in plan:
            result = self._execute_action(action, approval_granted=True)
            results.append(result)
            if result.startswith(("❌", "⏹")):
                break
        return results

    @staticmethod
    def _requires_approval(action: dict[str, Any]) -> bool:
        always_approve = {
            "write_file", "apply_patch", "run_command", "git_commit",
            "git_push", "click_element", "type_text", "scroll_element",
        }
        return bool(action.get("requires_approval", False)) or action.get("tool", "") in always_approve

    def _execute_action(
        self, action: dict[str, Any], approval_granted: bool = False
    ) -> str:
        """Execute one action after task cancellation and approval checks."""
        if self.task_controller:
            try:
                self.task_controller.wait_if_paused()
            except InterruptedError as exc:
                return f"⏹️ {exc}"

        tool = action.get("tool", "")
        args = action.get("args", {})

        if self.step_callback:
            self.step_callback(f"→ {tool}")

        if self._requires_approval(action) and not approval_granted:
            if not self.approval_callback:
                return f"❌ Approval is required for {tool}, but no approval dialog is configured."
            # Build a preview for the user
            preview = self._preview(action)
            if not self.approval_callback(preview):
                return f"❌ User denied: {tool}"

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
            elif tool == "highlight_element":
                return self._highlight_element(args)
            elif tool == "highlight_elements":
                return self._highlight_elements(args)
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
        result = self.terminal.run(parts)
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
        return f"🔍 Could not find a control matching '{args.get('name', '')}' on screen."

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

    def _click_element(self, args: dict[str, Any]) -> str:
        if not self.desktop:
            return "❌ Desktop automation not available"
        runtime_id = args.get("runtime_id", [])
        if not runtime_id:
            return "❌ click_element requires 'runtime_id'"
        self._move_cursor_to_element(runtime_id)
        ok = self.desktop.click_element(runtime_id)
        self._pause_after_action()
        return f"✅ Clicked element" if ok else "❌ Click failed"

    def _type_text(self, args: dict[str, Any]) -> str:
        if not self.desktop:
            return "❌ Desktop automation not available"
        runtime_id = args.get("runtime_id", [])
        text = args.get("text", "")
        if not runtime_id:
            return "❌ type_text requires 'runtime_id'"
        self._move_cursor_to_element(runtime_id)
        ok = self.desktop.type_text(runtime_id, text)
        return f"✅ Typed text" if ok else "❌ Type failed"

    def _scroll_element(self, args: dict[str, Any]) -> str:
        if not self.desktop:
            return "❌ Desktop automation not available"
        runtime_id = args.get("runtime_id", [])
        direction = args.get("direction", "down")
        amount = args.get("amount", 3)
        if not runtime_id:
            return "❌ scroll_element requires 'runtime_id'"
        self._move_cursor_to_element(runtime_id)
        ok = self.desktop.scroll_element(runtime_id, direction, amount)
        return f"✅ Scrolled {direction}" if ok else "❌ Scroll failed"
