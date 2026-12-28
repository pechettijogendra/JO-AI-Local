"""Visual grounding: locate UI controls the UIA tree cannot see.

Some applications (Electron shells, custom-rendered canvases, games) do not
expose accessible controls to Windows UI Automation. For those, JO AI can ask
the local vision model (VLM) where a described control appears in a real
screenshot, validate the returned bounding box, and map it back to physical
screen coordinates.

Safety rules enforced here:
  * The target must come from an actual screenshot sent to the *local* GenieX
    endpoint — the model never gets to invent coordinates.
  * Boxes are validated (finite numbers, minimum size, inside the captured
    region) and clamped before use.
  * Results are honest: callers must report that the target was located
    visually and that the UI effect is unverified.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Callable

from jo_ai.models.geniex_adapter import build_user_content

logger = logging.getLogger("jo_ai.vision.grounding")

_MIN_BOX_PX = 6          # smallest acceptable box edge, in image pixels
_MIN_CONFIDENCE = 0.35    # below this the VLM answer is treated as "not found"


class GroundingError(RuntimeError):
    """Raised when visual grounding cannot run or the target is not found."""


@dataclass
class GroundedTarget:
    """A validated on-screen target located by the vision model."""

    found: bool
    label: str
    confidence: float
    # Screen-space bounding box (absolute pixels).
    left: int
    top: int
    right: int
    bottom: int
    # Capture region the screenshot covered (absolute screen pixels).
    region_left: int
    region_top: int
    region_width: int
    region_height: int
    note: str = ""

    @property
    def center(self) -> tuple[int, int]:
        return ((self.left + self.right) // 2, (self.top + self.bottom) // 2)

    @property
    def bounds(self) -> dict[str, int]:
        return {
            "left": self.left,
            "top": self.top,
            "right": self.right,
            "bottom": self.bottom,
        }


_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json(text: str) -> dict[str, Any] | None:
    """Pull the first JSON object out of a VLM reply."""
    match = _JSON_BLOCK.search(str(text or ""))
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except (json.JSONDecodeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _as_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


class VisualGrounder:
    """Locates described controls on screen using the local VLM."""

    def __init__(
        self,
        *,
        model_getter: Callable[[], Any],
        capture_getter: Callable[[], Any],
        desktop_getter: Callable[[], Any] | None = None,
        enabled_getter: Callable[[], bool] | None = None,
    ) -> None:
        self._model_getter = model_getter
        self._capture_getter = capture_getter
        self._desktop_getter = desktop_getter
        self._enabled_getter = enabled_getter or (lambda: True)

    # ---------- availability ----------

    def available(self) -> tuple[bool, str]:
        """Return (ok, reason) — checked before every grounding attempt."""
        try:
            if not self._enabled_getter():
                return False, "visual grounding is disabled"
        except Exception:  # noqa: BLE001
            return False, "visual grounding is disabled"
        model = self._model_getter()
        if model is None:
            return False, "no model is configured"
        if not getattr(model, "supports_images", lambda: False)():
            return False, "the selected model is not a vision model (VLM)"
        if not getattr(model, "is_local_endpoint", False):
            return False, "visual grounding only sends screenshots to a local endpoint"
        return True, "ok"

    # ---------- capture region ----------

    def _capture_region(self) -> tuple[dict[str, int], str | None, int]:
        """Pick the screenshot region: active window first, else primary monitor.

        Returns ``(region, window_title, monitor_index)`` where region uses
        absolute screen pixels {left, top, width, height}.
        """
        desktop = self._desktop_getter() if self._desktop_getter else None
        if desktop is not None:
            try:
                info = desktop.get_active_window() or {}
            except Exception:  # noqa: BLE001
                info = {}
            bounds = info.get("bounding_rect") if isinstance(info, dict) else None
            if isinstance(bounds, dict):
                try:
                    left = int(bounds["left"])
                    top = int(bounds["top"])
                    right = int(bounds["right"])
                    bottom = int(bounds["bottom"])
                    width = right - left
                    height = bottom - top
                    if width > 40 and height > 40:
                        title = info.get("name") or info.get("class_name")
                        return (
                            {"left": left, "top": top, "width": width, "height": height},
                            str(title) if title else None,
                            1,
                        )
                except (KeyError, TypeError, ValueError):
                    pass
        capture = self._capture_getter()
        rect = capture.monitor_rect(1)
        return rect, None, 1

    # ---------- VLM query ----------

    @staticmethod
    def _prompt(description: str, width: int, height: int) -> str:
        return (
            "You are a precise UI grounding engine. The attached screenshot is "
            f"{width}x{height} pixels.\n\n"
            f"Find the on-screen control described as: \"{description}\".\n\n"
            "Reply with ONLY one JSON object and nothing else, in this exact shape:\n"
            '{"found": true, "x": 0, "y": 0, "w": 0, "h": 0, '
            '"confidence": 0.0, "label": "short name"}\n'
            "where x, y, w, h are the control's bounding box in screenshot pixel "
            "coordinates (integers), confidence is 0.0-1.0, and label is a "
            "short human-readable name for the control.\n"
            "If the control is not clearly visible, reply ONLY: "
            '{"found": false}\n'
            "Never guess coordinates for something you cannot actually see."
        )

    # ---------- public API ----------

    def locate(self, description: str) -> GroundedTarget:
        """Locate *description* on screen. Raises GroundingError on failure."""
        description = str(description or "").strip()
        if not description:
            raise GroundingError("visual grounding requires a target description")
        ok, reason = self.available()
        if not ok:
            raise GroundingError(reason)

        capture = self._capture_getter()
        region, window_title, monitor = self._capture_region()
        image = capture.grab(region)
        frame = capture.save_image(
            image,
            mode="visual_ground",
            monitor=monitor,
            label="ground",
            window_title=window_title,
        )

        model = self._model_getter()
        prompt = self._prompt(description, frame.width, frame.height)
        try:
            content = build_user_content(prompt, [frame.path])
            reply = model.chat(
                [{"role": "user", "content": content}],
                max_tokens=220,
                temperature=0.1,
            )
        except Exception as exc:  # noqa: BLE001
            raise GroundingError(f"vision model request failed: {exc}") from exc

        data = _extract_json(reply)
        if not data or data.get("found") is not True:
            raise GroundingError(
                f"vision model could not find '{description}' on screen"
            )

        # Image-space box -> screen-space box.
        scale_x = frame.original_width / frame.width if frame.width else 1.0
        scale_y = frame.original_height / frame.height if frame.height else 1.0
        try:
            ix, iy = float(data["x"]), float(data["y"])
            iw, ih = float(data["w"]), float(data["h"])
        except (KeyError, TypeError, ValueError) as exc:
            raise GroundingError("vision model returned an invalid bounding box") from exc
        if not all(v == v and abs(v) != float("inf") for v in (ix, iy, iw, ih)):
            raise GroundingError("vision model returned non-finite coordinates")
        if iw < _MIN_BOX_PX or ih < _MIN_BOX_PX:
            raise GroundingError("vision model returned a degenerate bounding box")

        # Clamp the box to the captured image, then map to screen pixels.
        ix = max(0.0, min(ix, frame.width))
        iy = max(0.0, min(iy, frame.height))
        iw = min(iw, frame.width - ix)
        ih = min(ih, frame.height - iy)
        if iw < _MIN_BOX_PX or ih < _MIN_BOX_PX:
            raise GroundingError("vision model bounding box is outside the capture")

        left = int(round(region["left"] + ix * scale_x))
        top = int(round(region["top"] + iy * scale_y))
        right = int(round(region["left"] + (ix + iw) * scale_x))
        bottom = int(round(region["top"] + (iy + ih) * scale_y))
        if right <= left or bottom <= top:
            raise GroundingError("vision model bounding box is empty after mapping")

        try:
            confidence = float(data.get("confidence", 0.6))
        except (TypeError, ValueError):
            confidence = 0.6
        confidence = max(0.0, min(1.0, confidence))
        if confidence < _MIN_CONFIDENCE:
            raise GroundingError(
                f"vision model confidence too low ({confidence:.2f}) for '{description}'"
            )

        label = str(data.get("label") or description)[:80]
        logger.info(
            "Visual grounding: '%s' -> (%d,%d)-(%d,%d) conf=%.2f",
            description, left, top, right, bottom, confidence,
        )
        return GroundedTarget(
            found=True,
            label=label,
            confidence=confidence,
            left=left,
            top=top,
            right=right,
            bottom=bottom,
            region_left=int(region["left"]),
            region_top=int(region["top"]),
            region_width=int(region["width"]),
            region_height=int(region["height"]),
            note=(
                f"located visually at confidence {confidence:.2f}; "
                "UI effect not verified"
            ),
        )
