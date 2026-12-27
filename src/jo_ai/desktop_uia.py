"""Windows UI Automation (UIA) for Skydive-like screen perception.

Enumerates the active window's element tree: names, roles, bounds, actions.
Provides click, type, scroll, and focus operations on UI elements.

Requires: pywin32 (pip install pywin32)
"""

from __future__ import annotations

import ctypes
import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("jo_ai.desktop_uia")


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
        """Type text into the element identified by runtime_id.

        Uses pynput character injection (via :class:`DesktopInput`) instead of
        UIA SendKeys, because SendKeys treats characters like ``{``, ``+`` and
        ``^`` as control syntax.  Falls back to SendKeys only if pynput fails.
        """
        try:
            element = self._element_by_runtime_id(runtime_id)
            if not element:
                return False
            element.SetFocus()
            try:
                from jo_ai.desktop_input import DesktopInput

                DesktopInput().type_text(str(text))
                return True
            except Exception:  # noqa: BLE001
                logger.debug("pynput typing failed; falling back to SendKeys.", exc_info=True)
            self.auto.SendKeys(str(text).replace("{", "{{").replace("}", "}}"))
            return True
        except Exception:  # noqa: BLE001
            return False

    def scroll_element(self, runtime_id: list[int], direction: str, amount: int = 3) -> bool:
        """Scroll the element's region with the mouse wheel at its center.

        Direction: 'up' or 'down'.  Uses real wheel events instead of arrow-key
        SendKeys, which often did nothing in scrollable panes.
        """
        try:
            element = self._element_by_runtime_id(runtime_id)
            if not element:
                return False
            element.SetFocus()
            bounds = self.get_element_bounds(runtime_id)
            try:
                steps = max(1, min(30, int(amount)))
            except (TypeError, ValueError):
                steps = 3
            wheel = steps * 120 if str(direction).lower() == "up" else -steps * 120
            from jo_ai.desktop_input import DesktopInput

            controller = DesktopInput()
            if bounds:
                cx = (bounds["left"] + bounds["right"]) // 2
                cy = (bounds["top"] + bounds["bottom"]) // 2
                controller.scroll(wheel, x=cx, y=cy)
            else:
                controller.scroll(wheel)
            return True
        except Exception:  # noqa: BLE001
            return False

    # ---------- Verification helpers ----------

    def _element_value(self, element: Any) -> str | None:
        """Best-effort read of an element's text value (None if unsupported)."""
        if element is None:
            return None
        try:
            pattern = element.GetValuePattern()
            value = pattern.Value
            if value is not None:
                return str(value)
        except Exception:  # noqa: BLE001
            pass
        try:
            pattern = element.GetTextPattern()
            value = pattern.DocumentRange.GetText(2048)
            if value is not None:
                return str(value)
        except Exception:  # noqa: BLE001
            pass
        return None

    def read_element_value(self, runtime_id: list[int]) -> str | None:
        """Return the text/value of an element, or None when unavailable."""
        try:
            element = self._element_by_runtime_id(runtime_id)
            return self._element_value(element)
        except Exception:  # noqa: BLE001
            return None

    def focused_value(self) -> str | None:
        """Return the value of the focused control if it exposes text."""
        try:
            element = self.auto.GetFocusedControl()
            return self._element_value(element)
        except Exception:  # noqa: BLE001
            return None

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
