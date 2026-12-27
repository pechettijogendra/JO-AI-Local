"""Git tools for JO AI.

Read-only operations allowed by default. Commit and push require explicit
approval (handled by the caller/approval gate).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from jo_ai.tools.terminal import TerminalTool, TerminalError


class GitTools:
    """Git operations scoped to a workspace."""

    def __init__(self, workspace_root: str) -> None:
        self.workspace_root = Path(workspace_root).resolve(strict=False)
        self.terminal = TerminalTool(str(self.workspace_root))

    def status(self) -> Any:
        return self.terminal.run_git(["status", "--porcelain"])

    def diff(self) -> Any:
        return self.terminal.run_git(["diff"])

    def diff_cached(self) -> Any:
        return self.terminal.run_git(["diff", "--cached"])

    def log(self, limit: int = 10) -> Any:
        return self.terminal.run_git(["log", f"-{limit}", "--oneline"])

    def branch(self) -> Any:
        return self.terminal.run_git(["branch", "--show-current"])

    def add(self, files: list[str]) -> Any:
        return self.terminal.run_git(["add"] + files)

    def commit(self, message: str) -> Any:
        return self.terminal.run_git(["commit", "-m", message])

    def push(self, remote: str = "origin", branch: str | None = None) -> Any:
        args = ["push", remote]
        if branch:
            args.append(branch)
        return self.terminal.run_git(args)

    def is_git_repo(self) -> bool:
        result = self.terminal.run_git(["rev-parse", "--is-inside-work-tree"])
        return result.exit_code == 0 and "true" in result.stdout.lower()
