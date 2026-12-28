"""Pure validation/normalization for on-screen drawing annotations.

Annotations are drawn by :class:`jo_ai.ui.guide_overlay.GuideOverlay` on top of
applications (click-through, always on top).  Keeping the validation here means
the action executor and the Qt overlay agree on the exact accepted shapes and
no Qt import is needed for parsing/planning/tests.

Supported annotation types (JSON-serializable dicts):

* ``box``    – ``left, top, right, bottom`` (+ optional ``label``)
* ``circle`` – ``left, top, right, bottom`` ellipse bounds (or ``cx, cy, r``) (+ ``label``)
* ``arrow``  – ``x1, y1, x2, y2`` (+ optional ``label``)
* ``text``   – ``x, y`` top-left of a note label + ``text``
"""

from __future__ import annotations

from typing import Any

ANNOTATION_LIMIT = 8
LABEL_LIMIT = 80
TEXT_LIMIT = 160
_COORD_MIN = -100_000
_COORD_MAX = 100_000


def _coord(value: Any, name: str) -> int:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"Annotation '{name}' must be an integer.")
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Annotation '{name}' must be an integer.") from exc
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"Annotation '{name}' must be an integer.")
    if number < _COORD_MIN or number > _COORD_MAX:
        raise ValueError(f"Annotation '{name}' is outside the supported range.")
    return number


def _label(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, (str, int, float)):
        raise ValueError("Annotation labels must be text.")
    return str(value).strip()[:LABEL_LIMIT]


def _nonempty_text(value: Any) -> str:
    if not isinstance(value, (str, int, float)):
        raise ValueError("Text annotations require a non-empty text value.")
    text = str(value).strip()
    if not text:
        raise ValueError("Text annotations require a non-empty text value.")
    return text[:TEXT_LIMIT]


def _rect(item: dict[str, Any], kind: str) -> dict[str, Any]:
    left = _coord(item.get("left"), "left")
    top = _coord(item.get("top"), "top")
    right = _coord(item.get("right"), "right")
    bottom = _coord(item.get("bottom"), "bottom")
    if right <= left or bottom <= top:
        raise ValueError(f"Annotation {kind} bounds are invalid (right/bottom must exceed left/top).")
    return {
        "type": kind,
        "left": left,
        "top": top,
        "right": right,
        "bottom": bottom,
        "label": _label(item.get("label")),
    }


def normalize_annotations(items: Any) -> list[dict[str, Any]]:
    """Validate and normalize 1..8 annotations. Raises ValueError."""
    if not isinstance(items, list) or not 1 <= len(items) <= ANNOTATION_LIMIT:
        raise ValueError(f"Expected 1 to {ANNOTATION_LIMIT} annotations.")
    normalized: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Each annotation must be an object.")
        kind = str(item.get("type") or "box").strip().lower()
        if kind in {"box", "rect", "rectangle"}:
            normalized.append(_rect(item, "box"))
        elif kind in {"circle", "ellipse"}:
            if item.get("cx") is not None or item.get("cy") is not None or item.get("r") is not None:
                cx = _coord(item.get("cx"), "cx")
                cy = _coord(item.get("cy"), "cy")
                radius = _coord(item.get("r"), "r")
                if radius <= 0:
                    raise ValueError("Circle radius must be positive.")
                box = {
                    "left": cx - radius,
                    "top": cy - radius,
                    "right": cx + radius,
                    "bottom": cy + radius,
                    "label": item.get("label"),
                }
                ellipse = _rect(box, "circle")
            else:
                ellipse = _rect(item, "circle")
            normalized.append(ellipse)
        elif kind == "arrow":
            x1 = _coord(item.get("x1"), "x1")
            y1 = _coord(item.get("y1"), "y1")
            x2 = _coord(item.get("x2"), "x2")
            y2 = _coord(item.get("y2"), "y2")
            if x1 == x2 and y1 == y2:
                raise ValueError("Arrow start and end must be different points.")
            normalized.append(
                {
                    "type": "arrow",
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "label": _label(item.get("label")),
                }
            )
        elif kind == "text":
            normalized.append(
                {
                    "type": "text",
                    "x": _coord(item.get("x"), "x"),
                    "y": _coord(item.get("y"), "y"),
                    "text": _nonempty_text(item.get("text", item.get("label"))),
                }
            )
        else:
            raise ValueError(f"Unknown annotation type '{kind}'.")
    return normalized


def annotation_bounds(annotations: list[dict[str, Any]]) -> dict[str, int]:
    """Return the integer bounding box covering all normalized annotations."""
    if not annotations:
        raise ValueError("No annotations to measure.")
    left = top = _COORD_MAX
    right = bottom = _COORD_MIN

    def include(l: int, t: int, r: int, b: int) -> None:
        nonlocal left, top, right, bottom
        left = min(left, l)
        top = min(top, t)
        right = max(right, r)
        bottom = max(bottom, b)

    for item in annotations:
        kind = item.get("type")
        if kind in {"box", "circle"}:
            include(int(item["left"]), int(item["top"]), int(item["right"]), int(item["bottom"]))
        elif kind == "arrow":
            x1, y1, x2, y2 = int(item["x1"]), int(item["y1"]), int(item["x2"]), int(item["y2"])
            include(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        elif kind == "text":
            x, y = int(item["x"]), int(item["y"])
            width = min(460, 26 + 8 * len(str(item.get("text", ""))))
            include(x, y, x + width, y + 30)
        else:
            raise ValueError(f"Unknown annotation type '{kind}'.")
    return {"left": left, "top": top, "right": right, "bottom": bottom}


def arrow_head(
    x1: float, y1: float, x2: float, y2: float, *, size: float = 12.0, spread: float = 0.5
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return the two wing points of an arrow head ending at (x2, y2)."""
    import math

    angle = math.atan2(y2 - y1, x2 - x1)
    wing1 = (x2 - size * math.cos(angle - spread), y2 - size * math.sin(angle - spread))
    wing2 = (x2 - size * math.cos(angle + spread), y2 - size * math.sin(angle + spread))
    return wing1, wing2
