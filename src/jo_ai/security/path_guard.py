"""Workspace boundary enforcement for JO AI file tools.

Every path supplied by the model or user is canonicalized and checked against
the selected workspace root. Relative path escapes (`..`), absolute paths,
and symlink traversal outside the workspace are rejected.
"""

from __future__ import annotations

import os
from pathlib import Path


class PathGuardError(Exception):
    """Raised when a path attempt violates the workspace boundary."""


def safe_join(workspace_root: str | Path, user_path: str) -> Path:
    """Join *user_path* to *workspace_root* and guarantee it stays inside.

    Args:
        workspace_root: The absolute root directory of the selected workspace.
        user_path: A relative path supplied by the model or user.

    Returns:
        A resolved Path inside workspace_root.

    Raises:
        PathGuardError: If the path escapes the workspace, is absolute, or
            resolves through a symlink outside the root.
    """
    root = Path(workspace_root).resolve(strict=False)

    # Reject absolute paths from the model/user.
    if os.path.isabs(user_path):
        raise PathGuardError(f"Absolute paths are not allowed: {user_path}")

    # Reject path components that escape upward.
    parts = Path(user_path).parts
    if ".." in parts:
        raise PathGuardError(f"Parent directory escape not allowed: {user_path}")

    joined = root / user_path
    resolved = joined.resolve(strict=False)

    # Ensure the resolved path is still under the workspace root.
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise PathGuardError(
            f"Path escapes workspace root: {user_path}"
        ) from exc

    validate_no_symlink_escape(resolved, root)
    return resolved


def is_within_workspace(workspace_root: str | Path, target: str | Path) -> bool:
    """Return True if *target* resolves inside *workspace_root*."""
    root = Path(workspace_root).resolve(strict=False)
    try:
        resolved = Path(target).resolve(strict=False)
        resolved.relative_to(root)
        return True
    except ValueError:
        return False


def allowed_roots(workspace_root: str | Path, allowed_folders: list[str] | tuple[str, ...] | None = ()) -> list[Path]:
    """Return resolved roots a file operation may touch: workspace + approved folders."""
    roots = [Path(workspace_root).resolve(strict=False)]
    for folder in allowed_folders or []:
        if not isinstance(folder, (str, os.PathLike)):
            continue
        text = str(folder).strip()
        if not text:
            continue
        candidate = Path(text).expanduser().resolve(strict=False)
        if candidate.is_dir() and candidate not in roots:
            roots.append(candidate)
    return roots


def resolve_allowed_path(
    target: str | Path,
    workspace_root: str | Path,
    allowed_folders: list[str] | tuple[str, ...] | None = (),
    *,
    must_exist: bool = False,
) -> Path:
    """Resolve *target* inside the workspace or an explicitly approved folder.

    Relative paths are resolved against the workspace root (``..`` escapes are
    rejected).  Absolute paths are allowed only when they resolve inside the
    workspace or one of *allowed_folders*.  Symlinks that resolve outside the
    matched root are rejected.
    """
    text = str(target if target is not None else "").strip()
    if not text:
        raise PathGuardError("Path is required.")
    roots = allowed_roots(workspace_root, allowed_folders)
    workspace = roots[0]
    if os.path.isabs(text):
        candidate = Path(text).expanduser()
    else:
        if ".." in Path(text).parts:
            raise PathGuardError(f"Parent directory escape not allowed: {text}")
        candidate = workspace / text
    resolved = candidate.resolve(strict=False)

    matched: Path | None = None
    for root in roots:
        try:
            resolved.relative_to(root)
            matched = root
            break
        except ValueError:
            continue
    if matched is None:
        raise PathGuardError(
            f"Path is outside the workspace and approved folders: {text}"
        )
    validate_no_symlink_escape(resolved, matched)
    if must_exist and not resolved.exists():
        raise PathGuardError(f"Path does not exist: {text}")
    return resolved


def validate_no_symlink_escape(
    path: str | Path, workspace_root: str | Path | None = None
) -> None:
    """Raise PathGuardError if *path* or any ancestor is a symlink escaping root.

    When *workspace_root* is provided, every symlink component must resolve
    inside it. Without a root, any symlink component is treated as unsafe.
    """
    target = Path(path)
    root = Path(workspace_root).resolve(strict=False) if workspace_root is not None else None

    current = target
    checked: set[Path] = set()
    while True:
        if current in checked:
            break
        checked.add(current)
        try:
            is_link = current.is_symlink()
        except OSError:
            is_link = False
        if is_link:
            try:
                resolved = current.resolve(strict=False)
            except OSError as exc:
                raise PathGuardError(f"Could not resolve symlink: {current}") from exc
            if root is None:
                raise PathGuardError(f"Symlink not allowed: {current}")
            try:
                resolved.relative_to(root)
            except ValueError as exc:
                raise PathGuardError(
                    f"Symlink escapes workspace root: {current} -> {resolved}"
                ) from exc
        parent = current.parent
        if parent == current:
            break
        current = parent
