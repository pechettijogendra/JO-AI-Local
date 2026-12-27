"""Terminal command runner for JO AI.

Runs allowlisted commands with argument arrays (no shell=True), timeouts,
working directory scoped to the workspace, and process-tree cancellation.
Output is captured and capped to prevent memory issues.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class TerminalError(Exception):
    """Raised when a terminal command cannot run safely."""


@dataclass
class CommandResult:
    """Result of a terminal command execution."""

    command: list[str]
    cwd: str
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool
    duration_seconds: float


class TerminalTool:
    """Runs allowlisted commands inside the workspace."""

    # Commands allowed by default in MVP. Extend carefully.
    ALLOWLIST = {
        "python",
        "python3",
        "py",
        "git",
        "npm",
        "node",
        "pip",
    }

    # Dangerous sub-commands that always require extra scrutiny even if
    # the binary is allowlisted.
    HIGH_RISK_ARGS = {
        "rm", "del", "del", "format", "shutdown", "restart",
        "reg", "netsh", "sc", "net", "takeown", "icacls",
    }

    def __init__(self, workspace_root: str, timeout_default: int = 60) -> None:
        self.workspace_root = Path(workspace_root).resolve(strict=False)
        self.timeout_default = timeout_default

    def is_allowed(self, command: list[str]) -> tuple[bool, str]:
        """Check if *command* is allowed to run.

        Returns (allowed, reason).
        """
        if not command:
            return False, "Empty command"

        binary = Path(command[0]).name.lower()

        # Block shell metacharacters and pipe tricks in arguments.
        for arg in command[1:]:
            if any(ch in arg for ch in ["|", "&", ";", "<", ">", "`", "$("]):
                return False, f"Shell metacharacter in argument: {arg}"

        # Block high-risk sub-commands.
        for arg in command[1:]:
            if Path(arg).name.lower() in self.HIGH_RISK_ARGS:
                return False, f"High-risk sub-command: {arg}"

        if binary not in self.ALLOWLIST:
            return False, f"Command not in allowlist: {binary}"

        return True, "OK"

    def run(
        self,
        command: list[str],
        *,
        cwd: str | None = None,
        timeout: int | None = None,
    ) -> CommandResult:
        """Run *command* and capture output.

        Args:
            command: Executable + argument array (never shell=True).
            cwd: Working directory (defaults to workspace root).
            timeout: Seconds before killing the process.

        Returns:
            CommandResult with exit code, stdout, stderr, timeout flag.
        """
        allowed, reason = self.is_allowed(command)
        if not allowed:
            raise TerminalError(f"Command blocked: {reason}")

        workdir = Path(cwd).resolve(strict=False) if cwd else self.workspace_root

        # Ensure cwd stays inside workspace.
        try:
            workdir.relative_to(self.workspace_root)
        except ValueError:
            raise TerminalError(f"Working directory outside workspace: {cwd}")

        if not workdir.exists():
            raise TerminalError(f"Working directory does not exist: {workdir}")

        timeout_sec = timeout if timeout is not None else self.timeout_default
        import time

        start = time.time()
        timed_out = False

        try:
            proc = subprocess.run(
                command,
                cwd=str(workdir),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                encoding="utf-8",
                errors="replace",
            )
            exit_code = proc.returncode
            stdout = proc.stdout or ""
            stderr = proc.stderr or ""
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            exit_code = None
            stdout = exc.stdout.decode("utf-8", errors="replace") if exc.stdout else ""
            stderr = exc.stderr.decode("utf-8", errors="replace") if exc.stderr else ""
            stderr += f"\nCommand timed out after {timeout_sec} seconds."
        except FileNotFoundError as exc:
            raise TerminalError(f"Executable not found: {command[0]}") from exc
        except Exception as exc:  # noqa: BLE001
            raise TerminalError(f"Command failed: {exc}") from exc

        duration = time.time() - start

        # Cap output size to prevent memory issues.
        max_output = 100_000  # 100 KB
        if len(stdout) > max_output:
            stdout = stdout[:max_output] + "\n... (stdout truncated)"
        if len(stderr) > max_output:
            stderr = stderr[:max_output] + "\n... (stderr truncated)"

        return CommandResult(
            command=command,
            cwd=str(workdir),
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            duration_seconds=round(duration, 3),
        )

    def run_python(self, script_path: str, args: list[str] | None = None) -> CommandResult:
        """Run a Python script inside the workspace."""
        cmd = ["python", script_path]
        if args:
            cmd.extend(args)
        return self.run(cmd)

    def run_git(self, args: list[str]) -> CommandResult:
        """Run a git command inside the workspace."""
        cmd = ["git"] + args
        return self.run(cmd)
