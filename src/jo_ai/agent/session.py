"""Conversation history and workspace context for JO AI.

Gives the small local model:
  • Multi-turn conversation memory (so "explain that", "now add tests" work)
  • A compact snapshot of the selected workspace (tree + relevant file snippets)
  • Automatic trimming to protect 16 GB RAM and small context windows
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from jo_ai.tools.filesystem import workspace_tree

# Files worth skipping when building context
SKIP_NAMES = {
    "__pycache__", "node_modules", ".venv", ".git", "build", "dist",
    "package-lock.json", ".pyc",
}


class SessionMemory:
    """Bounded chat history for a JO AI session."""

    def __init__(self, max_turns: int = 6, max_chars_per_message: int = 1200) -> None:
        self.max_turns = max_turns
        self.max_chars = max_chars_per_message
        self.messages: list[dict[str, str]] = []

    def add(self, role: str, content: str) -> None:
        content = (content or "").strip()
        if not content:
            return
        if len(content) > self.max_chars:
            content = content[: self.max_chars] + "\n... (truncated)"
        self.messages.append({"role": role, "content": content})
        # Keep last max_turns * 2 messages (user + assistant pairs)
        limit = self.max_turns * 2
        if len(self.messages) > limit:
            self.messages = self.messages[-limit:]

    def clear(self) -> None:
        self.messages.clear()

    def as_messages(self, system_prompt: str) -> list[dict[str, str]]:
        return [{"role": "system", "content": system_prompt}] + list(self.messages)

    def count(self) -> int:
        return len(self.messages)


class ContextBuilder:
    """Builds a compact workspace context string for the model."""

    def __init__(self, workspace_root: str, max_tree_chars: int = 600, max_file_chars: int = 500) -> None:
        self.root = Path(workspace_root).resolve(strict=False)
        self.max_tree_chars = max_tree_chars
        self.max_file_chars = max_file_chars

    def build(self, user_request: str, max_files: int = 2) -> str:
        """Return a compact context block: file tree + relevant file snippets."""
        parts: list[str] = []

        try:
            tree = workspace_tree(str(self.root), max_depth=2)
            lines = self._flatten_tree(tree.get("children", {}))
            tree_text = "\n".join(lines)
            if len(tree_text) > self.max_tree_chars:
                tree_text = tree_text[: self.max_tree_chars] + "\n... (truncated)"
            if tree_text:
                parts.append("Workspace files:\n" + tree_text)
        except Exception:  # noqa: BLE001
            pass

        # Pick files whose names appear in the user request
        keywords = [w.lower() for w in user_request.replace("_", " ").replace(".", " ").split() if len(w) > 2]
        candidates = self._relevant_files(keywords)
        for rel in candidates[:max_files]:
            try:
                path = (self.root / rel).resolve(strict=False)
                path.relative_to(self.root)
                if not path.is_file() or path.stat().st_size > 20_000:
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
                if len(text) > self.max_file_chars:
                    text = text[: self.max_file_chars] + "\n... (truncated)"
                parts.append(f"File {rel}:\n{text}")
            except Exception:  # noqa: BLE001
                continue

        return "\n\n".join(parts)

    def _flatten_tree(self, children: dict, indent: int = 0) -> list[str]:
        lines: list[str] = []
        prefix = "  " * indent
        for name, entry in children.items():
            if name in SKIP_NAMES or name.startswith("."):
                continue
            if entry.get("_error"):
                continue
            lines.append(f"{prefix}{name}/" if entry["type"] == "directory" else f"{prefix}{name}")
            if entry["type"] == "directory" and "children" in entry:
                lines.extend(self._flatten_tree(entry["children"], indent + 1))
        return lines

    def _relevant_files(self, keywords: list[str]) -> list[str]:
        """Score files by keyword matches in their names, return best first."""
        scored: list[tuple[int, str]] = []
        for path in self.root.rglob("*"):
            if any(skip in path.parts for skip in SKIP_NAMES):
                continue
            if not path.is_file():
                continue
            rel = path.relative_to(self.root).as_posix()
            low = rel.lower()
            score = sum(1 for kw in keywords if kw in low)
            if score > 0:
                scored.append((score, rel))
        scored.sort(key=lambda x: (-x[0], len(x[1])))
        return [rel for _, rel in scored]
