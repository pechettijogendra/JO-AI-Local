"""Text-to-speech using Windows SAPI (built-in, no extra deps).

Primary: SAPI.SpVoice through pywin32.
Fallback: PowerShell System.Speech with the text passed via an environment
variable (never interpolated into the script, avoiding command injection).
"""

from __future__ import annotations

import base64
import logging
import os
import subprocess

logger = logging.getLogger("jo_ai.tts")


def speak(text: str, interrupt: bool = True) -> None:
    """Speak *text* using Windows built-in SAPI voices."""
    text = (text or "").strip()
    if not text:
        return
    try:
        import win32com.client  # type: ignore

        speaker = win32com.client.Dispatch("SAPI.SpVoice")
        flags = 3 if interrupt else 1  # async + purge-before-speak, or async
        speaker.Speak(text, flags)
        return
    except Exception:  # noqa: BLE001
        logger.debug("SAPI COM TTS unavailable; trying System.Speech fallback.")

    # Fallback: PowerShell System.Speech. Text travels via env var, never script
    # interpolation, and the script is passed base64-encoded (-EncodedCommand).
    script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.Speak($env:JO_TTS_TEXT);"
    )
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    env = dict(os.environ)
    env["JO_TTS_TEXT"] = text
    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
            capture_output=True,
            timeout=30,
            env=env,
            check=False,
        )
    except Exception:  # noqa: BLE001
        logger.warning("TTS failed.", exc_info=True)


def stop_speech() -> None:
    """Stop any ongoing speech."""
    try:
        import win32com.client  # type: ignore

        speaker = win32com.client.Dispatch("SAPI.SpVoice")
        speaker.Speak("", 2)  # SVSFPurgeBeforeSpeak
    except Exception:  # noqa: BLE001
        pass
