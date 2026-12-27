"""Offline speech-to-text with faster-whisper (CTranslate2, CPU).

The Whisper model is loaded once and kept in memory between calls (no model
reload per utterance). Weights are cached locally by faster-whisper /
Hugging Face the first time; after that the engine works fully offline.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger("jo_ai.voice.whisper")

DEFAULT_MODEL = "base.en"

_model_lock = threading.RLock()
_models: dict[tuple[str, str, str], Any] = {}
_last_error: str | None = None


class WhisperError(RuntimeError):
    """Raised when Whisper cannot be loaded or transcription fails."""


def is_available() -> bool:
    """Return True if the faster-whisper runtime is importable."""
    try:
        import faster_whisper  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


def is_loaded(model_name: str = DEFAULT_MODEL) -> bool:
    with _model_lock:
        return any(key[0] == model_name for key in _models)


def loaded_models() -> list[str]:
    with _model_lock:
        return sorted({key[0] for key in _models})


def last_error() -> str | None:
    return _last_error


def reset_models() -> None:
    """Clear cached models (used by tests)."""
    global _last_error
    with _model_lock:
        _models.clear()
        _last_error = None


def get_model(
    model_name: str = DEFAULT_MODEL,
    *,
    device: str = "cpu",
    compute_type: str = "int8",
) -> Any:
    """Return a cached WhisperModel, loading it once per configuration."""
    global _last_error
    with _model_lock:
        # Reuse any loaded model for this (name, device) regardless of the
        # compute type that actually succeeded (e.g. int8 -> float32 fallback).
        for (loaded_name, loaded_device, _compute), loaded in _models.items():
            if loaded_name == model_name and loaded_device == device:
                return loaded
        if not is_available():
            _last_error = "faster-whisper is not installed."
            raise WhisperError(
                "Offline Whisper STT needs 'faster-whisper'. Install it with: "
                "python -m pip install -e .[web]"
            )
        try:
            # Some networks block Hugging Face's Xet CDN; plain HTTP downloads work.
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            from faster_whisper import WhisperModel  # type: ignore

            # Snapdragon ARM64 CTranslate2 builds often lack int8 kernels.
            # Try the requested compute type, then fall back safely.
            attempts = [compute_type]
            for fallback in ("float32", "default", "auto"):
                if fallback not in attempts:
                    attempts.append(fallback)
            model = None
            last_exc: Exception | None = None
            for attempt in attempts:
                try:
                    logger.info("Loading Whisper model %s (%s/%s)…", model_name, device, attempt)
                    model = WhisperModel(model_name, device=device, compute_type=attempt)
                    compute_type = attempt
                    break
                except Exception as exc:  # noqa: BLE001
                    message = str(exc).lower()
                    last_exc = exc
                    if "compute type" in message or "not support" in message:
                        logger.warning(
                            "Whisper compute_type '%s' unsupported (%s); trying fallback.",
                            attempt,
                            exc,
                        )
                        continue
                    raise
            if model is None:
                raise last_exc or RuntimeError("No supported compute type.")
        except Exception as exc:  # noqa: BLE001
            _last_error = str(exc)
            logger.exception("Could not load Whisper model %s", model_name)
            raise WhisperError(
                f"Could not load Whisper model '{model_name}': {exc}. "
                "The first run downloads the model weights; check your internet "
                "connection or set a different whisper_model in Settings."
            ) from exc
        _models[(model_name, device, compute_type)] = model
        _last_error = None
        return model


def _to_float32(audio: Any) -> Any:
    """Accept a WAV path, WAV bytes or numpy samples; return float32 mono 16k."""
    import numpy as np  # type: ignore

    if isinstance(audio, (str, Path)):
        from jo_ai.voice.recorder import load_wav

        data, rate = load_wav(audio)
    elif isinstance(audio, (bytes, bytearray)):
        import io
        import wave

        try:
            with wave.open(io.BytesIO(audio), "rb") as wav:
                if wav.getsampwidth() != 2:
                    raise WhisperError("Only 16-bit PCM WAV audio is supported.")
                channels = wav.getnchannels()
                rate = wav.getframerate()
                raw = wav.readframes(wav.getnframes())
        except wave.Error as exc:
            raise WhisperError(f"Invalid WAV audio: {exc}") from exc
        data = np.frombuffer(raw, dtype="<i2").astype("float32") / 32768.0
        if channels > 1:
            data = data.reshape(-1, channels).mean(axis=1)
    else:
        data = np.asarray(audio, dtype="float32").reshape(-1)
        rate = 16000
    if rate != 16000:
        # Linear resample to 16 kHz (adequate for speech features).
        duration = data.size / float(rate)
        target_n = max(1, int(duration * 16000))
        x_old = np.linspace(0.0, 1.0, num=data.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_n, endpoint=False)
        data = np.interp(x_new, x_old, data).astype("float32")
    if data.size == 0:
        raise WhisperError("Audio is empty.")
    return np.ascontiguousarray(data, dtype="float32")


def transcribe(
    audio: Any,
    *,
    model_name: str = DEFAULT_MODEL,
    language: str | None = None,
    beam_size: int = 1,
    vad_filter: bool = True,
) -> dict[str, Any]:
    """Transcribe numpy samples, a WAV file path, or WAV bytes.

    Returns ``{"text": str, "language": str | None, "duration": float,
    "segments": [...], "model": str}``.
    """
    global _last_error
    samples = _to_float32(audio)
    model = get_model(model_name)
    try:
        segments_iter, info = model.transcribe(
            samples,
            language=language,
            beam_size=beam_size,
            vad_filter=bool(vad_filter),
        )
        segments = []
        for seg in segments_iter:
            text = str(getattr(seg, "text", "") or "").strip()
            if text:
                segments.append(
                    {
                        "start": float(getattr(seg, "start", 0.0) or 0.0),
                        "end": float(getattr(seg, "end", 0.0) or 0.0),
                        "text": text,
                    }
                )
        text = " ".join(seg["text"] for seg in segments).strip()
        return {
            "text": text,
            "language": getattr(info, "language", None),
            "duration": float(getattr(info, "duration", samples.size / 16000.0) or 0.0),
            "segments": segments,
            "model": model_name,
        }
    except WhisperError:
        raise
    except Exception as exc:  # noqa: BLE001
        _last_error = str(exc)
        logger.exception("Whisper transcription failed")
        raise WhisperError(f"Whisper transcription failed: {exc}") from exc


def transcribe_file(
    path: str | Path,
    *,
    model_name: str = DEFAULT_MODEL,
    language: str | None = None,
) -> dict[str, Any]:
    """Transcribe an audio file (WAV) and return the structured result."""
    return transcribe(path, model_name=model_name, language=language)


def status(model_name: str = DEFAULT_MODEL) -> dict[str, Any]:
    """Structured engine status for the UI."""
    return {
        "engine": "faster-whisper",
        "available": is_available(),
        "model": model_name,
        "loaded": is_loaded(model_name),
        "last_error": last_error(),
    }
