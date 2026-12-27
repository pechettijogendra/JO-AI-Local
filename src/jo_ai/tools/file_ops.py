"""File and folder operations restricted to the workspace / approved folders.

Used by the desktop automation action executor (Phase 6).  Every path goes
through :func:`jo_ai.security.path_guard.resolve_allowed_path`; deleting or
moving a workspace root itself is refused.  Deletions go to the Windows
Recycle Bin when possible and fall back to permanent removal only if the shell
API rejects the request.  Each successful operation is verified on disk.
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Any

from jo_ai.security.path_guard import (
    PathGuardError,
    allowed_roots,
    resolve_allowed_path,
)

logger = logging.getLogger("jo_ai.file_ops")


class FileOpError(RuntimeError):
    """Raised when a file/folder operation cannot complete safely."""


def _resolve(
    target: str | Path,
    workspace_root: str | Path,
    allowed_folders: list[str] | None,
    *,
    must_exist: bool = True,
) -> Path:
    try:
        return resolve_allowed_path(
            target,
            workspace_root,
            allowed_folders or [],
            must_exist=must_exist,
        )
    except PathGuardError as exc:
        raise FileOpError(str(exc)) from exc


def _reject_root(path: Path, workspace_root: str | Path, allowed_folders: list[str] | None) -> None:
    for root in allowed_roots(workspace_root, allowed_folders or []):
        if path == root:
            raise FileOpError(f"Refusing to modify a root folder: {path}")


def _destination(
    source: Path,
    destination: str | Path,
    workspace_root: str | Path,
    allowed_folders: list[str] | None,
) -> Path:
    dest = _resolve(destination, workspace_root, allowed_folders, must_exist=False)
    if dest.exists() and dest.is_dir():
        dest = dest / source.name
    if dest.exists():
        raise FileOpError(f"Destination already exists: {dest}")
    return dest


# ---------- Recycle Bin ----------

def _send_to_recycle_bin(path: Path) -> bool:
    """Move *path* to the Windows Recycle Bin. Returns True on success."""
    if os.name != "nt":
        return False
    try:
        import ctypes
        import ctypes.wintypes as wt

        class _ShFileOp(ctypes.Structure):
            _fields_ = [
                ("hwnd", wt.HWND),
                ("wFunc", wt.UINT),
                ("pFrom", wt.LPCWSTR),
                ("pTo", wt.LPCWSTR),
                ("fFlags", ctypes.c_uint16),
                ("fAnyOperationsAborted", wt.BOOL),
                ("hNameMappings", ctypes.c_void_p),
                ("lpszProgressTitle", wt.LPCWSTR),
            ]

        fo_delete = 3
        flags = 0x0040 | 0x0010 | 0x0004 | 0x0400  # ALLOWUNDO|NOCONFIRMATION|SILENT|NOERRORUI
        text = str(path)
        buffer = ctypes.create_unicode_buffer(text + "\0", len(text) + 2)
        operation = _ShFileOp()
        operation.hwnd = None
        operation.wFunc = fo_delete
        operation.pFrom = ctypes.cast(buffer, wt.LPCWSTR)
        operation.pTo = None
        operation.fFlags = flags
        result = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(operation))
        return result == 0 and not operation.fAnyOperationsAborted and not path.exists()
    except Exception as exc:  # noqa: BLE001
        logger.debug("Recycle Bin operation failed for %s: %s", path, exc)
        return False


def _permanent_delete(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


# ---------- Public operations ----------

def list_folder(
    path: str | Path,
    workspace_root: str | Path,
    allowed_folders: list[str] | None = None,
    *,
    limit: int = 40,
) -> dict[str, Any]:
    """List a folder inside the workspace / approved folders."""
    target = _resolve(path, workspace_root, allowed_folders, must_exist=True)
    if not target.is_dir():
        raise FileOpError(f"Not a folder: {target}")
    entries: list[dict[str, Any]] = []
    try:
        children = sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name.casefold()))
    except OSError as exc:
        raise FileOpError(f"Could not list {target}: {exc}") from exc
    for child in children[: max(1, int(limit))]:
        is_dir = child.is_dir()
        entry: dict[str, Any] = {"name": child.name, "type": "directory" if is_dir else "file"}
        if not is_dir:
            try:
                entry["size"] = child.stat().st_size
            except OSError:
                entry["size"] = None
        entries.append(entry)
    return {
        "path": str(target),
        "count": len(entries),
        "truncated": len(children) > len(entries),
        "entries": entries,
        "verified": target.is_dir(),
    }


def make_folder(
    path: str | Path,
    workspace_root: str | Path,
    allowed_folders: list[str] | None = None,
) -> dict[str, Any]:
    """Create a folder (and parents) inside the allowed roots."""
    target = _resolve(path, workspace_root, allowed_folders, must_exist=False)
    if target.exists():
        if target.is_dir():
            raise FileOpError(f"Folder already exists: {target}")
        raise FileOpError(f"A file already exists at: {target}")
    try:
        target.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        raise FileOpError(f"Could not create folder {target}: {exc}") from exc
    if not target.is_dir():
        raise FileOpError(f"Folder was not created: {target}")
    return {"path": str(target), "created": True, "verified": target.is_dir()}


def copy_path(
    source: str | Path,
    destination: str | Path,
    workspace_root: str | Path,
    allowed_folders: list[str] | None = None,
) -> dict[str, Any]:
    """Copy a file or folder to a new location inside the allowed roots."""
    src = _resolve(source, workspace_root, allowed_folders, must_exist=True)
    dest = _destination(src, destination, workspace_root, allowed_folders)
    try:
        if src.is_dir():
            shutil.copytree(src, dest)
        else:
            shutil.copy2(src, dest)
    except OSError as exc:
        raise FileOpError(f"Could not copy {src} to {dest}: {exc}") from exc
    if not dest.exists():
        raise FileOpError(f"Copy was not created: {dest}")
    return {"source": str(src), "destination": str(dest), "verified": dest.exists()}


def move_path(
    source: str | Path,
    destination: str | Path,
    workspace_root: str | Path,
    allowed_folders: list[str] | None = None,
) -> dict[str, Any]:
    """Move or rename a file or folder inside the allowed roots."""
    src = _resolve(source, workspace_root, allowed_folders, must_exist=True)
    _reject_root(src, workspace_root, allowed_folders)
    dest = _destination(src, destination, workspace_root, allowed_folders)
    try:
        shutil.move(str(src), str(dest))
    except OSError as exc:
        raise FileOpError(f"Could not move {src} to {dest}: {exc}") from exc
    verified = dest.exists() and not src.exists()
    if not verified:
        raise FileOpError(f"Move could not be verified for {src} -> {dest}")
    return {"source": str(src), "destination": str(dest), "verified": True}


def delete_path(
    path: str | Path,
    workspace_root: str | Path,
    allowed_folders: list[str] | None = None,
) -> dict[str, Any]:
    """Delete a file or folder (Recycle Bin first, permanent as fallback)."""
    target = _resolve(path, workspace_root, allowed_folders, must_exist=True)
    _reject_root(target, workspace_root, allowed_folders)
    method = "recycle_bin"
    if not _send_to_recycle_bin(target):
        method = "permanent"
        try:
            _permanent_delete(target)
        except OSError as exc:
            raise FileOpError(f"Could not delete {target}: {exc}") from exc
    if target.exists():
        raise FileOpError(f"Delete could not be verified: {target} still exists")
    return {"path": str(target), "method": method, "verified": not target.exists()}
