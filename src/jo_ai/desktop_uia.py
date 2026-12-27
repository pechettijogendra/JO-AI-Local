"""Windows UI Automation (UIA) for Skydive-like screen perception.

Enumerates the active window's element tree: names, roles, bounds, actions.
Provides click, type, scroll, and focus operations on UI elements.

Requires: pywin32 (pip install pywin32)
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any


def _check_pywin32() -> bool:
    try:
        import win32com.client  # noqa: F401
        import uiautomation  # noqa: F401
        return True
    except Exception:
        return False


HAS_UIA = _check_pywin32()


@dataclass
class UIElement:
    """Represents a UI Automation element."""

    name: str
    control_type: str
    class_name: str
    automation_id: str
    bounding_rect: dict[str, int]  # left, top, right, bottom
    is_enabled: bool
    is_keyboard_focusable: bool
    runtime_id: list[int]
    element_handle: Any = None  # raw COM object (internal)


class DesktopUIA:
    """Windows UI Automation wrapper for desktop perception and control."""

    def __init__(self) -> None:
        if not HAS_UIA:
            raise RuntimeError(
                "pywin32 and uiautomation are required for desktop UIA. "
                "Install: pip install pywin32 uiautomation"
            )
        import uiautomation as auto

        self.auto = auto

    # ---------- Perception ----------

    def get_active_window(self) -> dict[str, Any] | None:
        """Return info about the currently active window."""
        try:
            window = self.auto.GetForegroundControl()
            if not window:
                return None
            return self._element_to_dict(window)
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}

    def list_ui_elements(self, max_depth: int = 3) -> list[dict[str, Any]]:
        """Enumerate UI elements of the active window up to *max_depth*."""
        window = self.auto.GetForegroundControl()
        if not window:
            return []
        return self._walk_elements(window, depth=0, max_depth=max_depth)

    def capture_active_window(self) -> str | None:
        """Capture a screenshot of the active window. Returns file path or None."""
        import tempfile
        from PIL import ImageGrab

        window = self.auto.GetForegroundControl()
        if not window:
            return None
        try:
            rect = window.BoundingRectangle
            img = ImageGrab.grab(bbox=(rect.left, rect.top, rect.right, rect.bottom))
            path = tempfile.mktemp(suffix=".png", prefix="jo-ai-screen-")
            img.save(path)
            return path
        except Exception as exc:  # noqa: BLE001
            return None

    def capture_active_window_png(self) -> bytes:
        """Capture the active window in memory without writing a screenshot file."""
        from io import BytesIO

        from PIL import ImageGrab

        window = self.auto.GetForegroundControl()
        if not window:
            raise RuntimeError("No active window is available to capture.")
        try:
            rect = window.BoundingRectangle
            if rect.right <= rect.left or rect.bottom <= rect.top:
                raise RuntimeError("The active window has invalid screen bounds.")
            image = ImageGrab.grab(
                bbox=(rect.left, rect.top, rect.right, rect.bottom)
            )
            buffer = BytesIO()
            image.save(buffer, format="PNG")
            return buffer.getvalue()
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Could not capture the active window: {exc}") from exc

    # ---------- Action ----------

    def focus_element(self, runtime_id: list[int]) -> bool:
        """Set keyboard focus to the element identified by runtime_id."""
        try:
            element = self._element_by_runtime_id(runtime_id)
            if element:
                element.SetFocus()
                return True
        except Exception:  # noqa: BLE001
            pass
        return False

    def get_element_bounds(self, runtime_id: list[int]) -> dict[str, int] | None:
        """Return the screen-space bounds for a UIA element."""
        try:
            element = self._element_by_runtime_id(runtime_id)
            if not element:
                return None
            if not getattr(element, "IsEnabled", False) or getattr(element, "IsOffscreen", False):
                return None
            rect = element.BoundingRectangle
            if rect.right <= rect.left or rect.bottom <= rect.top:
                return None
            return {
                "left": int(rect.left),
                "top": int(rect.top),
                "right": int(rect.right),
                "bottom": int(rect.bottom),
            }
        except Exception:  # noqa: BLE001
            return None

    def click_element(self, runtime_id: list[int]) -> bool:
        """Click the element identified by runtime_id."""
        try:
            element = self._element_by_runtime_id(runtime_id)
            if element:
                element.Click()
                return True
        except Exception:  # noqa: BLE001
            pass
        return False

    def type_text(self, runtime_id: list[int], text: str) -> bool:
        """Type text into the element identified by runtime_id."""
        try:
            element = self._element_by_runtime_id(runtime_id)
            if element:
                element.SetFocus()
                self.auto.SendKeys(text)
                return True
        except Exception:  # noqa: BLE001
            pass
        return False

    def scroll_element(self, runtime_id: list[int], direction: str, amount: int = 3) -> bool:
        """Scroll the element. direction: 'up' or 'down'."""
        try:
            element = self._element_by_runtime_id(runtime_id)
            if element:
                element.SetFocus()
                if direction == "up":
                    self.auto.SendKeys("{VK_UP " + str(amount) + "}")
                else:
                    self.auto.SendKeys("{VK_DOWN " + str(amount) + "}")
                return True
        except Exception:  # noqa: BLE001
            pass
        return False

    # ---------- Internals ----------

    def _element_to_dict(self, element: Any) -> dict[str, Any]:
        try:
            rect = element.BoundingRectangle
        except Exception:
            rect = None

        return {
            "name": getattr(element, "Name", "") or "",
            "control_type": str(getattr(element, "ControlType", "")),
            "class_name": getattr(element, "ClassName", "") or "",
            "automation_id": getattr(element, "AutomationId", "") or "",
            "bounding_rect": (
                {"left": rect.left, "top": rect.top, "right": rect.right, "bottom": rect.bottom}
                if rect
                else {}
            ),
            "is_enabled": getattr(element, "IsEnabled", False),
            "is_offscreen": getattr(element, "IsOffscreen", False),
            "is_keyboard_focusable": getattr(element, "IsKeyboardFocusable", False),
            "runtime_id": list(getattr(element, "RuntimeId", []) or []),
        }

    def _walk_elements(
        self, element: Any, depth: int, max_depth: int
    ) -> list[dict[str, Any]]:
        if depth > max_depth:
            return []
        results = [self._element_to_dict(element)]
        try:
            children = element.GetChildren()
        except Exception:
            children = []
        for child in children:
            results.extend(self._walk_elements(child, depth + 1, max_depth))
        return results

    def _element_by_runtime_id(self, runtime_id: list[int]) -> Any:
        try:
            return self.auto.ControlFromRuntimeId(tuple(runtime_id))
        except Exception:  # noqa: BLE001
            return None
