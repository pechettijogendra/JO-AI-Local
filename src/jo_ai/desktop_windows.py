"""Window detection, focusing, closing and app launching for JO AI.

Uses pywin32 (``win32gui`` / ``win32process`` / ``win32con``) which is already
a dependency of the desktop UI Automation layer.  Every function is defensive:
failures are raised as :class:`WindowError` or returned as ``None``/``False`` so
callers can report honest results instead of crashing a chat turn.
"""

from __future__ import annotations

import ctypes
import logging
import os
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger("jo_ai.desktop_windows")

StopCheck = Callable[[], None] | None

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


class WindowError(RuntimeError):
    """Raised when window management cannot be performed."""


def _check(should_stop: StopCheck) -> None:
    if should_stop is not None:
        should_stop()


def _win32():
    try:
        import win32con  # type: ignore
        import win32gui  # type: ignore
        import win32process  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise WindowError(
            "Window management needs pywin32. Install it with: python -m pip install pywin32"
        ) from exc
    return win32gui, win32process, win32con


def _process_name(pid: int) -> str:
    if not pid:
        return ""
    if os.name != "nt":
        return ""
    try:
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return ""
        try:
            size = ctypes.c_ulong(260)
            buffer = ctypes.create_unicode_buffer(260)
            ok = kernel32.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size))
            if not ok:
                return ""
            return Path(buffer.value).name
        finally:
            kernel32.CloseHandle(handle)
    except Exception:  # noqa: BLE001
        return ""


def _window_info(hwnd: int, title: str, class_name: str, pid: int, rect: tuple[int, int, int, int], foreground: int) -> dict[str, Any]:
    left, top, right, bottom = rect
    return {
        "hwnd": int(hwnd),
        "title": title or "",
        "class_name": class_name or "",
        "pid": int(pid),
        "process": _process_name(int(pid)),
        "rect": {"left": int(left), "top": int(top), "right": int(right), "bottom": int(bottom)},
        "is_foreground": int(hwnd) == int(foreground or 0),
    }


def list_windows(*, visible_only: bool = True) -> list[dict[str, Any]]:
    """Return top-level windows with title, class, PID, process and rect."""
    win32gui, win32process, _ = _win32()
    foreground = win32gui.GetForegroundWindow()
    windows: list[dict[str, Any]] = []

    def _callback(hwnd: int, _extra: Any) -> bool:
        try:
            if visible_only and not win32gui.IsWindowVisible(hwnd):
                return True
            title = win32gui.GetWindowText(hwnd) or ""
            if visible_only and not title.strip():
                return True
            class_name = win32gui.GetClassName(hwnd) or ""
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            rect = win32gui.GetWindowRect(hwnd)
            windows.append(_window_info(hwnd, title, class_name, pid, rect, foreground))
        except Exception:  # noqa: BLE001
            logger.debug("Skipping window handle %s", hwnd, exc_info=True)
        return True

    try:
        win32gui.EnumWindows(_callback, None)
    except Exception as exc:  # noqa: BLE001
        raise WindowError(f"Could not enumerate windows: {exc}") from exc
    return windows


def _match_score(window: dict[str, Any], query: str) -> int:
    title = str(window.get("title", "")).casefold()
    process = str(window.get("process", "")).casefold()
    class_name = str(window.get("class_name", "")).casefold()
    process_stem = Path(process).stem.casefold() if process else ""
    query = query.casefold().strip()
    if not query:
        return 0
    if title == query:
        return 100
    if process == query or process_stem == query:
        return 90
    if title.startswith(query):
        return 80
    if query in title:
        return 70
    if query in process or query in process_stem:
        return 60
    if query in class_name:
        return 50
    return 0


def find_windows(query: str) -> list[dict[str, Any]]:
    """Return windows matching *query* (title, process or class), best first."""
    query = str(query or "").strip()
    if not query:
        return []
    matches = []
    for window in list_windows(visible_only=True):
        score = _match_score(window, query)
        if score > 0:
            matches.append((score, window))
    matches.sort(key=lambda item: (-item[0], str(item[1].get("title", "")).casefold()))
    return [window for _, window in matches]


def find_window(query: str) -> dict[str, Any] | None:
    matches = find_windows(query)
    return matches[0] if matches else None


def activate_window(hwnd: int, *, attempts: int = 3) -> bool:
    """Restore and bring *hwnd* to the foreground. Returns True only if verified."""
    win32gui, _, win32con = _win32()
    hwnd = int(hwnd)
    try:
        if win32gui.IsIconic(hwnd):
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        for attempt in range(max(1, int(attempts))):
            if win32gui.GetForegroundWindow() == hwnd:
                return True
            # A synthetic Alt tap lets SetForegroundWindow succeed when the
            # calling process does not own the foreground lock.
            try:
                import win32api  # type: ignore

                win32api.keybd_event(win32con.VK_MENU, 0, 0, 0)
                win32api.keybd_event(win32con.VK_MENU, 0, win32con.KEYEVENTF_KEYUP, 0)
            except Exception:  # noqa: BLE001
                pass
            try:
                win32gui.SetForegroundWindow(hwnd)
            except Exception:  # noqa: BLE001
                try:
                    win32gui.BringWindowToTop(hwnd)
                except Exception:  # noqa: BLE001
                    pass
            time.sleep(0.15 + 0.1 * attempt)
            if win32gui.GetForegroundWindow() == hwnd:
                return True
    except Exception as exc:  # noqa: BLE001
        logger.debug("activate_window failed for %s: %s", hwnd, exc)
    return False


def close_window(hwnd: int, *, timeout: float = 3.0) -> bool:
    """Ask a window to close (WM_CLOSE) and verify it disappears."""
    win32gui, _, win32con = _win32()
    hwnd = int(hwnd)
    try:
        if not win32gui.IsWindow(hwnd):
            return True
        win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
    except Exception as exc:  # noqa: BLE001
        logger.debug("PostMessage(WM_CLOSE) failed: %s", exc)
        return False
    deadline = time.monotonic() + max(0.2, float(timeout))
    while time.monotonic() < deadline:
        try:
            if not win32gui.IsWindow(hwnd) or not win32gui.IsWindowVisible(hwnd):
                return True
        except Exception:  # noqa: BLE001
            return True
        time.sleep(0.1)
    return False


# ---------- launching applications ----------

# Friendly names that do not resolve through PATH.
_APP_ALIASES: dict[str, list[str]] = {
    "notepad": ["notepad.exe"],
    "calculator": ["calc.exe"],
    "calc": ["calc.exe"],
    "paint": ["mspaint.exe"],
    "mspaint": ["mspaint.exe"],
    "explorer": ["explorer.exe"],
    "file explorer": ["explorer.exe"],
    "cmd": ["cmd.exe"],
    "command prompt": ["cmd.exe"],
    "powershell": ["powershell.exe"],
    "pwsh": ["pwsh.exe", "powershell.exe"],
    "terminal": ["wt.exe", "powershell.exe"],
    "windows terminal": ["wt.exe", "powershell.exe"],
    "task manager": ["taskmgr.exe"],
    "taskmgr": ["taskmgr.exe"],
    "registry editor": ["regedit.exe"],
    "regedit": ["regedit.exe"],
}

_URI_APPS: dict[str, str] = {
    "settings": "ms-settings:",
    "windows settings": "ms-settings:",
}

_NON_APP_EXTENSIONS = {
    ".py", ".txt", ".md", ".json", ".js", ".ts", ".tsx", ".jsx", ".html", ".htm",
    ".css", ".csv", ".xml", ".yml", ".yaml", ".toml", ".ini", ".log", ".bat",
    ".cmd", ".ps1", ".sh", ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt",
    ".pptx", ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".zip", ".7z", ".rar",
}


def parse_args(args: Any) -> list[str]:
    """Normalise optional app arguments to a list of strings."""
    if args is None:
        return []
    if isinstance(args, str):
        text = args.strip()
        if not text:
            return []
        return shlex.split(text, posix=False)
    if isinstance(args, (list, tuple)):
        return [str(item) for item in args]
    raise WindowError("App arguments must be a string or list of strings.")


def resolve_app_target(app: str) -> tuple[str, list[str], bool]:
    """Resolve *app* to ``(command, prefix_args, is_uri)``.

    Accepts executables on PATH, absolute/relative ``.exe`` paths and a small
    list of friendly Windows app names.  URLs and document paths are rejected so
    "open X" never launches an arbitrary file.
    """
    name = str(app or "").strip().strip('"')
    if not name:
        raise WindowError("App name is required.")
    lowered = name.casefold()
    if "://" in name or lowered.startswith(("http:", "https:", "file:")):
        raise WindowError("Opening URLs is not supported by open_app.")
    if re.search(r"[<>|&`$]", name):
        raise WindowError("App name contains unsupported characters.")
    if "/" in name or "\\" in name:
        raise WindowError("open_app expects an application name, not a path.")
    if Path(name).suffix.casefold() in _NON_APP_EXTENSIONS:
        raise WindowError(f"'{name}' looks like a document, not an application.")

    if lowered in _URI_APPS:
        return _URI_APPS[lowered], [], True

    candidates: list[str] = []
    candidates.append(name)
    if lowered in _APP_ALIASES:
        candidates.extend(_APP_ALIASES[lowered])
    if not name.casefold().endswith(".exe"):
        candidates.append(name + ".exe")

    for candidate in candidates:
        found = shutil.which(candidate)
        if found:
            return found, [], False
    raise WindowError(
        f"Could not find an application named '{name}'. Use an installed "
        "executable name (for example 'notepad' or 'notepad.exe')."
    )


def open_app(app: str, args: Any = None, *, wait: float = 8.0, should_stop: StopCheck = None, query: str | None = None) -> dict[str, Any]:
    """Launch an application and try to detect a window it newly created.

    Returns ``{"ok", "app", "pid", "command", "window", "verified", "detail"}``.
    Only windows that did not exist before the launch count as "new": some
    packaged apps (for example Windows 11 Notepad) hand off to an existing
    process and merely focus an existing window, which is reported honestly
    as unverified instead of pretending a new window was opened.
    """
    command, prefix, is_uri = resolve_app_target(app)
    extra = parse_args(args)
    _check(should_stop)
    try:
        before = {int(w["hwnd"]) for w in list_windows(visible_only=True)}
    except Exception:  # noqa: BLE001
        before = set()
    try:
        if is_uri:
            os.startfile(command)  # type: ignore[attr-defined]  # Windows shell URI
            pid = 0
        else:
            process = subprocess.Popen([command, *prefix, *extra])
            pid = int(getattr(process, "pid", 0) or 0)
    except WindowError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise WindowError(f"Could not launch '{app}': {exc}") from exc

    window = None
    if wait > 0:
        window = wait_for_window(
            pid=pid if pid else None,
            query=query or app,
            timeout=wait,
            should_stop=should_stop,
            ignore_uri=is_uri,
            exclude_hwnds=before,
        )
    activated = False
    if window and window.get("hwnd") is not None:
        try:
            activated = activate_window(int(window["hwnd"]))
        except Exception:  # noqa: BLE001
            activated = False
    if window:
        detail = f"window '{window['title']}' detected"
        if activated:
            detail += " and brought to the foreground"
    else:
        existing = None
        try:
            matches = find_windows(query or app)
            existing = matches[0] if matches else None
        except Exception:  # noqa: BLE001
            existing = None
        if existing:
            detail = (
                "no new window was created; the app appears to reuse an existing "
                f"window ('{existing.get('title', '')}')"
            )
        else:
            detail = "no matching window detected before timeout"
    return {
        "ok": True,
        "app": str(app),
        "pid": pid,
        "command": command,
        "window": window,
        "verified": bool(window),
        "activated": activated,
        "detail": detail,
    }


def wait_for_window(
    *,
    pid: int | None = None,
    query: str | None = None,
    timeout: float = 8.0,
    should_stop: StopCheck = None,
    ignore_uri: bool = False,
    exclude_hwnds: set[int] | None = None,
) -> dict[str, Any] | None:
    """Poll for a *new* window matching *pid* first, then *query*.

    Handles listed in *exclude_hwnds* (windows that existed before a launch)
    are ignored so a pre-existing window is never mistaken for a new one.
    """
    excluded = {int(h) for h in (exclude_hwnds or set())}
    deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        _check(should_stop)
        try:
            windows = [
                w for w in list_windows(visible_only=True)
                if int(w.get("hwnd") or 0) not in excluded
            ]
        except WindowError:
            windows = []
        if pid:
            for window in windows:
                if int(window.get("pid") or 0) == int(pid):
                    return window
        if query and not ignore_uri:
            for window in windows:
                if _match_score(window, query) > 0:
                    return window
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.25)
