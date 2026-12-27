"""Periodic screen monitor with frame de-duplication.

Samples the screen every *interval* seconds on a background thread, skips
identical frames (same resized-pixel SHA-256), caps how many frame metadata
records are kept in RAM, and optionally hands each new frame to an analyzer
(for example the local GenieX VLM). This is periodic sampling with an interval
— not continuous video streaming — and the status dict exposes ``sharing`` so
UIs can show a visible screen-sharing indicator while it runs.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Any, Callable

from jo_ai.vision.capture import CaptureError, Frame, ScreenCapture

logger = logging.getLogger("jo_ai.vision.monitor")


class ScreenMonitor:
    """Background periodic screenshot sampler with de-duplication."""

    def __init__(
        self,
        capture: ScreenCapture,
        *,
        interval: float = 4.0,
        mode: str = "full_screen",
        monitor: int = 1,
        window_provider: Callable[[], dict[str, Any] | None] | None = None,
        on_frame: Callable[[Frame], None] | None = None,
        on_duplicate: Callable[[Frame], None] | None = None,
        on_analysis: Callable[[Frame, str], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        analyze: Callable[[Frame], str] | None = None,
        max_frames: int = 12,
    ) -> None:
        self.capture = capture
        self.interval = max(0.1, float(interval))
        self.mode = "active_window" if str(mode).lower() == "active_window" else "full_screen"
        self.monitor = max(0, int(monitor))
        self.window_provider = window_provider
        self.on_frame = on_frame
        self.on_duplicate = on_duplicate
        self.on_analysis = on_analysis
        self.on_error = on_error
        self.analyze = analyze
        self.max_frames = max(1, int(max_frames))

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._running = False
        self._started_at: float | None = None
        self._last_hash: str | None = None
        self._frames: deque[dict[str, Any]] = deque(maxlen=self.max_frames)
        self._captures = 0
        self._unique = 0
        self._duplicates = 0
        self._analyses = 0
        self._last_frame: Frame | None = None
        self._latest_frame: dict[str, Any] | None = None
        self._latest_analysis: dict[str, Any] | None = None
        self._last_error: str | None = None
        self._last_analysis_error: str | None = None

    # ---------- properties ----------

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def latest_frame(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._latest_frame) if self._latest_frame else None

    @property
    def latest_analysis(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._latest_analysis) if self._latest_analysis else None

    # ---------- lifecycle ----------

    def start(self) -> dict[str, Any]:
        with self._lock:
            if self._running:
                return self.status()
            self._stop_event.clear()
            self._running = True
            self._started_at = time.time()
            self._last_error = None
            self._thread = threading.Thread(target=self._loop, name="jo-screen-monitor", daemon=True)
            self._thread.start()
        logger.info("Screen monitor started (mode=%s, monitor=%s, interval=%ss).", self.mode, self.monitor, self.interval)
        return self.status()

    def stop(self, timeout: float = 8.0) -> dict[str, Any]:
        with self._lock:
            self._stop_event.set()
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        with self._lock:
            self._running = False
            self._thread = None
        logger.info("Screen monitor stopped.")
        return self.status()

    def _sleep(self) -> None:
        self._stop_event.wait(self.interval)

    def _window_info(self) -> dict[str, Any] | None:
        if self.mode != "active_window" or self.window_provider is None:
            return None
        try:
            info = self.window_provider()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Window provider failed: %s", exc)
            return None
        return info if isinstance(info, dict) else None

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.sample_once()
            except Exception as exc:  # noqa: BLE001
                message = str(exc)
                with self._lock:
                    self._last_error = message
                logger.warning("Screen monitor capture error: %s", exc)
                if self.on_error is not None:
                    try:
                        self.on_error(message)
                    except Exception:  # noqa: BLE001
                        logger.debug("on_error callback failed.", exc_info=True)
            self._sleep()

    def sample_once(self) -> dict[str, Any] | None:
        """Capture and process one frame. Returns the new frame dict or None if duplicate."""
        window = self._window_info() or {}
        bounds = window.get("bounding_rect") if isinstance(window.get("bounding_rect"), dict) else None
        title = window.get("name") or window.get("class_name") or window.get("title")
        frame = self.capture.capture(
            mode=self.mode,
            monitor=self.monitor,
            bounds=bounds,
            window_title=str(title) if title else None,
        )
        with self._lock:
            self._captures += 1
            duplicate = self._last_hash is not None and frame.sha256 == self._last_hash
            if duplicate:
                self._duplicates += 1
                self._last_error = None
        if duplicate:
            logger.debug("Duplicate frame skipped (#%s).", self._duplicates)
            if self.on_duplicate is not None:
                try:
                    self.on_duplicate(frame)
                except Exception:  # noqa: BLE001
                    logger.debug("on_duplicate callback failed.", exc_info=True)
            return None

        frame_dict = frame.to_dict()
        with self._lock:
            self._unique += 1
            self._last_hash = frame.sha256
            self._last_frame = frame
            self._latest_frame = frame_dict
            self._frames.append(
                {
                    "sequence": frame.sequence,
                    "path": frame.path,
                    "sha256": frame.sha256,
                    "width": frame.width,
                    "height": frame.height,
                    "bytes": frame.bytes,
                    "captured_at": frame.captured_at,
                    "mode": frame.mode,
                    "window_title": frame.window_title,
                }
            )
            self._last_error = None
        if self.on_frame is not None:
            try:
                self.on_frame(frame)
            except Exception:  # noqa: BLE001
                logger.debug("on_frame callback failed.", exc_info=True)

        if self.analyze is not None:
            try:
                answer = str(self.analyze(frame) or "").strip()
                with self._lock:
                    self._analyses += 1
                    self._latest_analysis = {
                        "sequence": frame.sequence,
                        "path": frame.path,
                        "captured_at": frame.captured_at,
                        "answer": answer,
                        "analyzed_at": time.time(),
                    }
                    self._last_analysis_error = None
                if self.on_analysis is not None:
                    try:
                        self.on_analysis(frame, answer)
                    except Exception:  # noqa: BLE001
                        logger.debug("on_analysis callback failed.", exc_info=True)
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self._last_analysis_error = str(exc)
                logger.warning("Screen analysis failed: %s", exc)
        return frame_dict

    # ---------- status ----------

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": self._running,
                "sharing": self._running,
                "mode": self.mode,
                "monitor": self.monitor,
                "interval": self.interval,
                "started_at": self._started_at,
                "captures": self._captures,
                "unique_frames": self._unique,
                "duplicates_skipped": self._duplicates,
                "analyses": self._analyses,
                "latest_frame": dict(self._latest_frame) if self._latest_frame else None,
                "latest_analysis": dict(self._latest_analysis) if self._latest_analysis else None,
                "frames": list(self._frames),
                "max_frames_in_memory": self.max_frames,
                "analysis_enabled": self.analyze is not None,
                "last_error": self._last_error,
                "last_analysis_error": self._last_analysis_error,
                "note": "Periodic sampled screenshots (interval-based), not continuous video.",
            }
