"""Offline text-to-speech using Windows built-in SAPI voices.

Primary: a single persistent ``SAPI.SpVoice`` COM object (no per-call
dispatch, supports async speech, interrupt and speaking-state queries).
Fallback: PowerShell ``System.Speech`` with the text passed through an
environment variable (never interpolated into the script; the script itself
is base64-encoded), avoiding command injection.
"""

from __future__ import annotations

import base64
import logging
import os
import subprocess
import threading
from typing import Any

logger = logging.getLogger("jo_ai.tts")

_SVSF_ASYNC = 1
_SVSF_PURGE_BEFORE_SPEAK = 2


class TtsEngine:
    """Persistent Windows SAPI voice with interrupt and status support."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._speaker: Any = None
        self._engine = "none"

    # ---------- COM helpers ----------

    def _get_speaker(self) -> Any:
        if self._speaker is not None:
            return self._speaker
        import win32com.client  # type: ignore

        self._speaker = win32com.client.Dispatch("SAPI.SpVoice")
        self._engine = "sapi"
        return self._speaker

    @property
    def engine(self) -> str:
        return self._engine

    # ---------- Public API ----------

    def speak(self, text: str, interrupt: bool = True) -> dict[str, Any]:
        """Speak *text*. Returns a structured status dict."""
        text = (text or "").strip()
        if not text:
            return {"ok": True, "engine": self._engine, "skipped": True, "error": None}
        with self._lock:
            try:
                speaker = self._get_speaker()
                flags = _SVSF_ASYNC | (_SVSF_PURGE_BEFORE_SPEAK if interrupt else 0)
                speaker.Speak(text, flags)
                return {"ok": True, "engine": "sapi", "error": None}
            except Exception as exc:  # noqa: BLE001
                logger.debug("SAPI COM TTS unavailable (%s); using System.Speech fallback.", exc)
                self._speaker = None
                self._engine = "system_speech"
        ok = self._speak_powershell(text)
        return {
            "ok": ok,
            "engine": "system_speech",
            "error": None if ok else "TTS failed in both SAPI and System.Speech.",
        }

    def _speak_powershell(self, text: str) -> bool:
        script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.Speak($env:JO_TTS_TEXT);"
        )
        encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
        env = dict(os.environ)
        env["JO_TTS_TEXT"] = text
        try:
            result = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                capture_output=True,
                timeout=60,
                env=env,
                check=False,
            )
            if result.returncode != 0:
                logger.warning("System.Speech TTS exited with code %s", result.returncode)
                return False
            return True
        except Exception:  # noqa: BLE001
            logger.warning("TTS failed.", exc_info=True)
            return False

    def stop(self) -> bool:
        """Stop any ongoing speech immediately."""
        stopped = False
        with self._lock:
            speaker = self._speaker
            if speaker is not None:
                try:
                    speaker.Speak("", 2)  # SVSFPurgeBeforeSpeak
                    stopped = True
                except Exception:  # noqa: BLE001
                    self._speaker = None
        # Also purge through a fresh dispatch (speech may come from fallback).
        try:
            import win32com.client  # type: ignore

            win32com.client.Dispatch("SAPI.SpVoice").Speak("", 2)
            stopped = True
        except Exception:  # noqa: BLE001
            pass
        return stopped

    def is_speaking(self) -> bool:
        """Return True while SAPI reports active speech."""
        speaker = self._speaker
        if speaker is None:
            return False
        try:
            # SAPI SpeechVoiceSpeakFlags / SpeechRunState: 2 = SRSEIsSpeaking
            return bool(speaker.Status.RunningState == 2)
        except Exception:  # noqa: BLE001
            return False

    def status(self) -> dict[str, Any]:
        return {
            "engine": self._engine,
            "speaking": self.is_speaking(),
            "available": True,
        }


_engine = TtsEngine()


def get_engine() -> TtsEngine:
    return _engine


def speak(text: str, interrupt: bool = True) -> None:
    """Speak *text* using Windows built-in SAPI voices."""
    _engine.speak(text, interrupt=interrupt)


def stop_speech() -> bool:
    """Stop any ongoing speech."""
    return _engine.stop()


def is_speaking() -> bool:
    return _engine.is_speaking()


def tts_status() -> dict[str, Any]:
    return _engine.status()
