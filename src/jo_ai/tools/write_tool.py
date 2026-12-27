"""File write and patch tools for JO AI.

All writes go through an approval flow:
1. Tool stages the proposed change (content or unified diff).
2. Caller previews/stages it.
3. `apply()` writes it to disk only after approval.
4. A change journal is kept for undo/audit.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jo_ai.security.path_guard import PathGuardError, safe_join


class WriteToolError(Exception):
    """Raised when a write operation cannot complete safely."""


class StagedChange:
    """A proposed file change awaiting approval."""

    def __init__(
        self,
        workspace_root: str,
        relative_path: str,
        *,
        operation: str = "write",  # "write" or "patch"
        content: str | None = None,
        diff: str | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve(strict=False)
        self.relative_path = relative_path
        self.operation = operation
        self.content = content
        self.diff = diff
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.approved = False
        self.applied_at: str | None = None

    @property
    def target_path(self) -> Path:
        """Resolved absolute path inside the workspace."""
        return safe_join(self.workspace_root, self.relative_path)

    def preview(self) -> str:
        """Human-readable preview of the staged change."""
        lines = [
            f"Operation: {self.operation}",
            f"Path: {self.relative_path}",
            f"Created: {self.created_at}",
            f"Approved: {self.approved}",
        ]
        if self.operation == "write" and self.content is not None:
            lines.append(f"Size: {len(self.content.encode('utf-8'))} bytes")
            lines.append("--- Content preview ---")
            lines.append(self.content[:500])
            if len(self.content) > 500:
                lines.append("... (truncated)")
        elif self.operation == "patch" and self.diff is not None:
            lines.append("--- Patch ---")
            lines.append(self.diff[:1000])
            if len(self.diff) > 1000:
                lines.append("... (truncated)")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "relative_path": self.relative_path,
            "operation": self.operation,
            "content": self.content,
            "diff": self.diff,
            "created_at": self.created_at,
            "approved": self.approved,
            "applied_at": self.applied_at,
        }


class WriteTool:
    """Stages and applies file writes inside the workspace."""

    def __init__(self, workspace_root: str, journal_path: str | None = None) -> None:
        self.workspace_root = Path(workspace_root).resolve(strict=False)
        self.journal_path = Path(journal_path) if journal_path else None
        self._staged: list[StagedChange] = []
        self._journal: list[dict[str, Any]] = []
        self._load_journal()

    # ---------- Staging ----------

    def stage_write(self, relative_path: str, content: str) -> StagedChange:
        """Stage a file write. Does not touch disk yet."""
        try:
            safe_join(self.workspace_root, relative_path)
        except PathGuardError as exc:
            raise WriteToolError(str(exc)) from exc

        change = StagedChange(
            str(self.workspace_root),
            relative_path,
            operation="write",
            content=content,
        )
        self._staged.append(change)
        return change

    def stage_patch(self, relative_path: str, diff: str) -> StagedChange:
        """Stage a unified-diff patch. Does not touch disk yet."""
        try:
            safe_join(self.workspace_root, relative_path)
        except PathGuardError as exc:
            raise WriteToolError(str(exc)) from exc

        change = StagedChange(
            str(self.workspace_root),
            relative_path,
            operation="patch",
            diff=diff,
        )
        self._staged.append(change)
        return change

    def list_staged(self) -> list[dict[str, Any]]:
        """Return all staged changes awaiting approval."""
        return [c.to_dict() for c in self._staged]

    def approve(self, index: int) -> None:
        """Mark a staged change as approved."""
        if not 0 <= index < len(self._staged):
            raise WriteToolError(f"Invalid staged change index: {index}")
        self._staged[index].approved = True

    def deny(self, index: int) -> None:
        """Remove a staged change without applying."""
        if not 0 <= index < len(self._staged):
            raise WriteToolError(f"Invalid staged change index: {index}")
        self._staged.pop(index)

    # ---------- Applying ----------

    def apply_approved(self) -> list[str]:
        """Apply all approved staged changes. Returns list of applied paths."""
        applied: list[str] = []

        for change in self._staged:
            if not change.approved:
                continue
            if change.applied_at is not None:
                continue  # already applied

            target = change.target_path

            if change.operation == "write":
                self._apply_write(change, target)
            elif change.operation == "patch":
                self._apply_patch(change, target)
            else:
                raise WriteToolError(f"Unknown operation: {change.operation}")

            change.applied_at = datetime.now(timezone.utc).isoformat()
            applied.append(change.relative_path)

        self._save_journal()
        return applied

    def _apply_write(self, change: StagedChange, target: Path) -> None:
        """Write file content atomically."""
        target.parent.mkdir(parents=True, exist_ok=True)

        fd, tmp_path = tempfile.mkstemp(
            dir=str(target.parent), prefix=".jo-ai-tmp-", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(change.content or "")
            os.replace(tmp_path, target)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def _apply_patch(self, change: StagedChange, target: Path) -> None:
        """Apply a unified diff patch to an existing file."""
        if not target.exists():
            raise WriteToolError(f"Cannot patch missing file: {change.relative_path}")

        original = target.read_text(encoding="utf-8").splitlines(keepends=True)
        diff_lines = (change.diff or "").splitlines(keepends=True)

        result = self._apply_unified_diff(original, diff_lines)
        target.write_text("".join(result), encoding="utf-8")

    def _apply_unified_diff(self, original: list[str], diff_lines: list[str]) -> list[str]:
        """Apply unified diff lines to original file lines (minimal implementation)."""
        result: list[str] = []
        orig_index = 0
        i = 0

        while i < len(diff_lines):
            line = diff_lines[i]

            if line.startswith("---") or line.startswith("+++") or line.startswith("diff"):
                i += 1
                continue

            if line.startswith("@@"):
                parts = line.split("@@")[1].strip()
                old_part = parts.split(" ")[0]
                old_start = int(old_part.lstrip("-").split(",")[0]) - 1

                while orig_index < old_start:
                    result.append(original[orig_index])
                    orig_index += 1

                i += 1
                continue

            if line.startswith(" "):
                result.append(line[1:])
                orig_index += 1
                i += 1
                continue

            if line.startswith("+"):
                result.append(line[1:])
                i += 1
                continue

            if line.startswith("-"):
                orig_index += 1
                i += 1
                continue

            i += 1

        while orig_index < len(original):
            result.append(original[orig_index])
            orig_index += 1

        return result

    # ---------- Journal ----------

    def _load_journal(self) -> None:
        if self.journal_path and self.journal_path.exists():
            try:
                self._journal = json.loads(self.journal_path.read_text(encoding="utf-8"))
            except Exception:
                self._journal = []
        else:
            self._journal = []

    def _save_journal(self) -> None:
        if not self.journal_path:
            return
        self.journal_path.parent.mkdir(parents=True, exist_ok=True)
        self.journal_path.write_text(
            json.dumps(self._journal, indent=2), encoding="utf-8"
        )

    def record(self, relative_path: str, operation: str, summary: str) -> None:
        """Record an applied change to the journal."""
        entry = {
            "relative_path": relative_path,
            "operation": operation,
            "summary": summary,
            "applied_at": datetime.now(timezone.utc).isoformat(),
        }
        self._journal.append(entry)
        self._save_journal()

    def get_journal(self) -> list[dict[str, Any]]:
        return list(self._journal)
