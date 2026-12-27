"""Read-only filesystem tools for JO AI.

These tools inspect the selected workspace and return file contents or
directory listings. They do not write or delete anything.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from jo_ai.security.path_guard import PathGuardError, safe_join


class FilesystemError(Exception):
    """Raised when a filesystem tool cannot complete safely."""


def workspace_tree(workspace_root: str, max_depth: int = 3) -> dict[str, Any]:
    """Return a filtered directory listing of *workspace_root*.

    Args:
        workspace_root: Absolute path to the selected workspace.
        max_depth: Maximum recursion depth (default 3).

    Returns:
        A nested dict with keys: name, type, children (for directories).
    """
    root = Path(workspace_root).resolve(strict=False)

    def _scan(directory: Path, depth: int) -> dict[str, Any]:
        entries: dict[str, Any] = {}
        try:
            children = sorted(directory.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        except PermissionError:
            return {"_error": "permission denied"}
        except OSError as exc:
            return {"_error": str(exc)}

        for child in children:
            # Skip hidden files and common noise folders.
            if child.name.startswith(".") or child.name in {"__pycache__", "node_modules", ".venv"}:
                continue
            entry: dict[str, Any] = {
                "name": child.name,
                "type": "directory" if child.is_dir() else "file",
            }
            if child.is_dir() and depth < max_depth:
                entry["children"] = _scan(child, depth + 1)
            elif child.is_file():
                try:
                    entry["size_bytes"] = child.stat().st_size
                except OSError:
                    entry["size_bytes"] = None
            entries[child.name] = entry
        return entries

    return {"root": root.name, "path": str(root), "children": _scan(root, 0)}


def read_file(workspace_root: str, relative_path: str, byte_limit: int = 4096) -> str:
    """Read up to *byte_limit* bytes of a file inside *workspace_root*.

    Args:
        workspace_root: Absolute path to the selected workspace.
        relative_path: Relative path to the file (never absolute).
        byte_limit: Maximum bytes to read (default 4096).

    Returns:
        File content as text (UTF-8, errors replaced).

    Raises:
        FilesystemError: If the path escapes the workspace or the file
            cannot be read.
    """
    try:
        target = safe_join(workspace_root, relative_path)
    except PathGuardError as exc:
        raise FilesystemError(str(exc)) from exc

    if not target.exists():
        raise FilesystemError(f"File not found: {relative_path}")
    if not target.is_file():
        raise FilesystemError(f"Not a file: {relative_path}")

    try:
        with target.open("r", encoding="utf-8", errors="replace") as fh:
            content = fh.read(byte_limit)
        return content
    except OSError as exc:
        raise FilesystemError(f"Could not read {relative_path}: {exc}") from exc
