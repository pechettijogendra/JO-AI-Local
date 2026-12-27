"""MSS-based screenshot capture for JO AI.

Captures a monitor (full screen) or a region (active window bounds), resizes
the image to configured limits to keep memory/latency low on 16 GB ARM64
machines, saves a PNG locally and computes a content hash for frame de-dup.

Only local files are produced; images are never uploaded anywhere except the
local loopback GenieX server by :mod:`jo_ai.models.geniex_adapter`.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger("jo_ai.vision.capture")

DEFAULT_OUT_DIR = Path.home() / ".jo-ai" / "screens"


class CaptureError(RuntimeError):
    """Raised when a screenshot cannot be taken."""


def capture_error(exc: Exception) -> CaptureError:
    return CaptureError(f"Could not capture the screen: {exc}")


@dataclass
class Frame:
    """One captured screenshot and its metadata."""

    path: str
    sha256: str
    width: int
    height: int
    original_width: int
    original_height: int
    bytes: int
    captured_at: float
    mode: str
    monitor: int
    label: str
    window_title: str | None = None
    resized: bool = False
    sequence: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _mss_module():
    try:
        import mss  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise CaptureError(
            "Screen capture needs 'mss'. Install it with: python -m pip install -e .[web]"
        ) from exc
    return mss


def _open_mss():
    mss = _mss_module()
    # Recent mss releases prefer the MSS class; older ones expose mss.mss().
    factory = getattr(mss, "MSS", None) or getattr(mss, "mss", None)
    if factory is None:
        raise CaptureError("The installed 'mss' package has no capture factory.")
    return factory()


class ScreenCapture:
    """Captures, downscales, hashes and stores screenshots."""

    def __init__(
        self,
        out_dir: str | Path | None = None,
        *,
        max_width: int = 1280,
        max_height: int = 960,
        max_keep: int = 12,
    ) -> None:
        self.out_dir = Path(out_dir) if out_dir else DEFAULT_OUT_DIR
        self.max_width = max(320, int(max_width))
        self.max_height = max(240, int(max_height))
        self.max_keep = max(1, int(max_keep))
        self._lock = threading.Lock()
        self._sequence = 0

    # ---------- region helpers ----------

    def monitor_rect(self, monitor: int = 1) -> dict[str, int]:
        mss = _mss_module()
        with _open_mss() as sct:
            monitors = list(sct.monitors)
        if len(monitors) <= 1:
            raise CaptureError("No monitors detected for screen capture.")
        if monitor < 0 or monitor >= len(monitors):
            logger.warning("Monitor %s not available; falling back to primary.", monitor)
            monitor = 1 if len(monitors) > 1 else 0
        rect = monitors[monitor]
        return {"left": int(rect["left"]), "top": int(rect["top"]), "width": int(rect["width"]), "height": int(rect["height"])}

    @staticmethod
    def region_from_bounds(bounds: dict[str, Any] | None) -> dict[str, int] | None:
        """Convert UIA bounds {left, top, right, bottom} to an MSS region."""
        if not isinstance(bounds, dict):
            return None
        try:
            left = int(bounds["left"])
            top = int(bounds["top"])
            right = int(bounds["right"])
            bottom = int(bounds["bottom"])
        except (KeyError, TypeError, ValueError):
            return None
        width = right - left
        height = bottom - top
        if width <= 0 or height <= 0:
            return None
        return {"left": left, "top": top, "width": width, "height": height}

    # ---------- grabbing ----------

    def grab(self, region: dict[str, int]) -> Any:
        """Grab an MSS region and return a PIL RGB image (no resizing)."""
        from PIL import Image  # type: ignore

        width = int(region.get("width", 0))
        height = int(region.get("height", 0))
        if width <= 0 or height <= 0:
            raise CaptureError("Capture region has no area.")
        try:
            with _open_mss() as sct:
                shot = sct.grab(
                    {
                        "left": int(region["left"]),
                        "top": int(region["top"]),
                        "width": width,
                        "height": height,
                    }
                )
                image = Image.frombytes("RGB", shot.size, shot.rgb)
        except CaptureError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise capture_error(exc) from exc
        return image

    def _resize(self, image: Any) -> tuple[Any, bool]:
        original = image.size
        if image.width > self.max_width or image.height > self.max_height:
            image = image.copy()
            image.thumbnail((self.max_width, self.max_height))
            return image, image.size != original
        return image, False

    def _prune(self) -> None:
        try:
            files = sorted(
                self.out_dir.glob("jo-screen-*.png"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for stale in files[self.max_keep:]:
                try:
                    stale.unlink()
                except OSError:
                    pass
        except OSError:
            logger.debug("Could not prune old screenshots.", exc_info=True)

    def save_image(self, image: Any, *, mode: str, monitor: int, label: str, window_title: str | None = None) -> Frame:
        """Resize, hash and save a PIL image, returning its :class:`Frame`."""
        with self._lock:
            resized_image, was_resized = self._resize(image)
            original_w, original_h = int(image.width), int(image.height)
            width, height = int(resized_image.width), int(resized_image.height)
            digest = hashlib.sha256(resized_image.tobytes()).hexdigest()
            self._sequence += 1
            sequence = self._sequence
            self.out_dir.mkdir(parents=True, exist_ok=True)
            safe_label = "".join(ch for ch in label if ch.isalnum() or ch in "-_") or "screen"
            stamp = time.strftime("%Y%m%d-%H%M%S")
            filename = f"jo-screen-{sequence:05d}-{stamp}-{os.getpid()}-{safe_label}.png"
            path = self.out_dir / filename
            try:
                resized_image.save(path, format="PNG", optimize=True)
            except Exception as exc:  # noqa: BLE001
                raise capture_error(exc) from exc
            self._prune()
        return Frame(
            path=str(path),
            sha256=digest,
            width=width,
            height=height,
            original_width=original_w,
            original_height=original_h,
            bytes=path.stat().st_size if path.exists() else 0,
            captured_at=time.time(),
            mode=mode,
            monitor=int(monitor),
            label=label,
            window_title=window_title,
            resized=was_resized,
            sequence=sequence,
        )

    # ---------- public capture API ----------

    def capture(self, *, mode: str = "full_screen", monitor: int = 1, bounds: dict[str, Any] | None = None, window_title: str | None = None) -> Frame:
        """Capture full screen (or a window region) and return its Frame."""
        mode = "active_window" if str(mode).lower() == "active_window" else "full_screen"
        region = None
        if mode == "active_window":
            region = self.region_from_bounds(bounds)
            if region is None:
                logger.info("Active window bounds unavailable; capturing full screen instead.")
                mode = "full_screen"
        if region is None:
            region = self.monitor_rect(int(monitor))
            label = "screen"
        else:
            label = "window"
        image = self.grab(region)
        return self.save_image(
            image,
            mode=mode,
            monitor=int(monitor),
            label=label,
            window_title=window_title,
        )
