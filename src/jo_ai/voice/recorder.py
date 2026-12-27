"""Microphone recording for JO AI (offline, via sounddevice).

Records 16 kHz mono float32 audio suitable for faster-whisper. All errors are
turned into :class:`RecorderError` with actionable messages so the UI can show
"microphone busy / not found / permission denied" states.
"""

from __future__ import annotations

import logging
import threading
import time
import wave
from array import array
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger("jo_ai.voice.recorder")

SAMPLE_RATE = 16000
CHANNELS = 1


class RecorderError(RuntimeError):
    """Raised when the microphone cannot be opened or read."""


def _sd():
    try:
        import sounddevice as sd  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise RecorderError(
            "Microphone recording needs 'sounddevice'. Install it with: "
            "python -m pip install -e .[web]"
        ) from exc
    return sd


def mic_status() -> dict[str, Any]:
    """Return default input device info without opening the microphone."""
    try:
        sd = _sd()
        device = sd.default.device
        try:
            default_in = device[0]
        except (TypeError, IndexError):
            default_in = device
        if default_in is None or int(default_in) < 0:
            return {"available": False, "device": None, "error": "No microphone detected."}
        info = sd.query_devices(int(default_in))
        return {
            "available": True,
            "device": str(info.get("name", "Microphone")),
            "channels": int(info.get("max_input_channels", 0)),
            "samplerate": int(info.get("default_samplerate", SAMPLE_RATE)),
            "error": None,
        }
    except RecorderError as exc:
        return {"available": False, "device": None, "error": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "device": None, "error": f"Microphone unavailable: {exc}"}


def _to_int16(pcm) -> bytes:
    """Convert float32 numpy samples (-1..1) into little-endian int16 PCM."""
    import numpy as np  # type: ignore

    clipped = np.clip(pcm, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def save_wav(path: str | Path, pcm, samplerate: int = SAMPLE_RATE) -> Path:
    """Save float32 mono PCM as a 16-bit WAV file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as wav:
        wav.setnchannels(CHANNELS)
        wav.setsampwidth(2)
        wav.setframerate(int(samplerate))
        wav.writeframes(_to_int16(pcm))
    return out


def load_wav(path: str | Path) -> "Any":
    """Load a PCM WAV file into float32 mono samples at its native rate."""
    import numpy as np  # type: ignore

    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2:
            raise RecorderError("Only 16-bit WAV files are supported.")
        channels = wav.getnchannels()
        rate = wav.getframerate()
        raw = wav.readframes(wav.getnframes())
    data = np.frombuffer(raw, dtype="<i2").astype("float32") / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, rate


class MicRecorder:
    """One-shot recorder that stops on silence or cancellation."""

    def __init__(self, samplerate: int = SAMPLE_RATE, block_duration: float = 0.05) -> None:
        self.samplerate = int(samplerate)
        self.blocksize = max(1, int(self.samplerate * block_duration))

    def record(
        self,
        max_seconds: float = 10.0,
        cancel_event: threading.Event | None = None,
        *,
        silence_seconds: float = 1.2,
        silence_threshold: float = 0.012,
        min_seconds: float = 0.35,
        on_level: Callable[[float], None] | None = None,
    ) -> "Any":
        """Record until silence is detected, *max_seconds* elapse, or cancelled.

        Returns float32 mono numpy array (possibly empty when cancelled).
        """
        import numpy as np  # type: ignore

        sd = _sd()
        chunks: list[Any] = []
        started = time.monotonic()
        last_voice = started
        heard_voice = False
        stream = None
        try:
            stream = sd.InputStream(
                samplerate=self.samplerate,
                channels=CHANNELS,
                dtype="float32",
                blocksize=self.blocksize,
            )
            stream.start()
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    break
                block, overflowed = stream.read(self.blocksize)
                if overflowed:
                    logger.debug("Microphone input overflowed.")
                samples = np.asarray(block, dtype="float32").reshape(-1)
                chunks.append(samples)
                level = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0
                now = time.monotonic()
                if level >= silence_threshold:
                    heard_voice = True
                    last_voice = now
                if on_level is not None:
                    try:
                        on_level(level)
                    except Exception:  # noqa: BLE001
                        logger.debug("Level callback failed.", exc_info=True)
                elapsed = now - started
                if elapsed >= max_seconds:
                    break
                if heard_voice and elapsed >= min_seconds and (now - last_voice) >= silence_seconds:
                    break
                if not heard_voice and elapsed >= min_seconds and max_seconds <= min_seconds:
                    break
        except RecorderError:
            raise
        except Exception as exc:  # noqa: BLE001
            message = str(exc) or exc.__class__.__name__
            raise RecorderError(
                f"Could not record from microphone: {message}. "
                "Check Windows microphone privacy settings and that no other app is using it."
            ) from exc
        finally:
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:  # noqa: BLE001
                    pass
        if not chunks:
            return np.zeros(0, dtype="float32")
        return np.concatenate(chunks).astype("float32")
