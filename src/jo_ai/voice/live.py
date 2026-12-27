"""Near-live microphone transcription using faster-whisper.

Chunked (not word-streaming) approach: audio is captured continuously through
one sounddevice InputStream and every ``window_seconds`` the latest audio
window is transcribed locally with the cached Whisper model. Each chunk is
emitted to ``on_text(text, is_final=False)``; :meth:`stop` flushes the tail
with ``is_final=True``. No audio ever leaves the machine.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable

from jo_ai.voice import whisper_stt
from jo_ai.voice.recorder import CHANNELS, SAMPLE_RATE, RecorderError, _sd

logger = logging.getLogger("jo_ai.voice.live")


class LiveTranscriber:
    """Continuous chunked microphone transcription."""

    def __init__(
        self,
        on_text: Callable[[str, bool], None],
        *,
        model_name: str = "base.en",
        window_seconds: float = 3.0,
        on_error: Callable[[str], None] | None = None,
        on_level: Callable[[float], None] | None = None,
    ) -> None:
        self.on_text = on_text
        self.on_error = on_error
        self.on_level = on_level
        self.model_name = model_name
        self.window_seconds = max(1.0, float(window_seconds))
        self._stop_event = threading.Event()
        self._stream: Any = None
        self._thread: threading.Thread | None = None
        self._buffer: list[Any] = []
        self._buffer_lock = threading.Lock()
        self._running = False
        self._started_at = 0.0
        self._chunks = 0
        self._error: str | None = None

    @property
    def is_running(self) -> bool:
        return self._running

    def status(self) -> dict[str, Any]:
        return {
            "running": self._running,
            "model": self.model_name,
            "chunks": self._chunks,
            "window_seconds": self.window_seconds,
            "error": self._error,
        }

    # ---------- audio callback ----------

    def _audio_callback(self, indata, frames, time_info, status) -> None:  # noqa: ANN001
        if status:
            logger.debug("Live audio status: %s", status)
        try:
            import numpy as np  # type: ignore

            samples = np.asarray(indata, dtype="float32").reshape(-1).copy()
        except Exception:  # noqa: BLE001
            return
        with self._buffer_lock:
            self._buffer.append(samples)
        if self.on_level is not None:
            try:
                self.on_level(float((samples * samples).mean() ** 0.5))
            except Exception:  # noqa: BLE001
                pass

    # ---------- lifecycle ----------

    def start(self) -> None:
        if self._running:
            return
        if not whisper_stt.is_available():
            raise RecorderError(
                "Live transcription needs 'faster-whisper'. Install it with: "
                "python -m pip install -e .[web]"
            )
        sd = _sd()
        try:
            self._stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                dtype="float32",
                callback=self._audio_callback,
            )
            self._stream.start()
        except Exception as exc:  # noqa: BLE001
            raise RecorderError(
                f"Could not open the microphone for live transcription: {exc}"
            ) from exc
        self._stop_event.clear()
        self._running = True
        self._started_at = time.monotonic()
        self._error = None
        self._thread = threading.Thread(target=self._worker, name="jo-live-transcriber", daemon=True)
        self._thread.start()

    def _take_samples(self, drain: bool = False):
        import numpy as np  # type: ignore

        with self._buffer_lock:
            chunks = self._buffer
            self._buffer = []
        if not chunks:
            return np.zeros(0, dtype="float32")
        return np.concatenate(chunks).astype("float32")

    def _worker(self) -> None:
        target = int(self.window_seconds * SAMPLE_RATE)
        while not self._stop_event.is_set():
            # Wait until the window is filled or stopping.
            while not self._stop_event.is_set():
                with self._buffer_lock:
                    pending = sum(len(c) for c in self._buffer)
                if pending >= target:
                    break
                time.sleep(0.1)
            if self._stop_event.is_set():
                break
            samples = self._take_samples()
            if samples.size == 0:
                continue
            self._transcribe(samples, final=False)
        # Flush remaining tail after stop.
        self._stop_event.set()
        time.sleep(0.15)  # let any final callback land
        tail = self._take_samples()
        if tail.size >= int(0.25 * SAMPLE_RATE):
            self._transcribe(tail, final=True)

    def _transcribe(self, samples, final: bool) -> None:  # noqa: ANN001
        try:
            result = whisper_stt.transcribe(samples, model_name=self.model_name)
            text = (result.get("text") or "").strip()
            self._chunks += 1
            if text:
                self.on_text(text, bool(final))
        except Exception as exc:  # noqa: BLE001
            self._error = str(exc)
            logger.exception("Live transcription chunk failed")
            if self.on_error is not None:
                try:
                    self.on_error(str(exc))
                except Exception:  # noqa: BLE001
                    pass

    def stop(self, timeout: float = 15.0) -> dict[str, Any]:
        """Stop capture and flush the final audio tail."""
        if not self._running and self._stream is None:
            return self.status()
        self._stop_event.set()
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:  # noqa: BLE001
                pass
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        self._thread = None
        self._running = False
        return self.status()
