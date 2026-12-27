"""Text-to-speech using Windows SAPI (built-in, no extra deps).

Falls back to PowerShell System.Speech if pywin32 is unavailable.
"""

from __future__ import annotations

import subprocess


def speak(text: str, interrupt: bool = True) -> None:
    """Speak *text* using Windows built-in SAPI voices."""
    try:
        import win32com.client  # type: ignore

        speaker = win32com.client.Dispatch("SAPI.SpVoice")
        if interrupt:
            speaker.Speak(text, 3)  # SVSFlagsAsync + SVSFPurgeBeforeSpeak
        else:
            speaker.Speak(text, 1)  # SVSFlagsAsync
        return
    except Exception:
        pass

    # Fallback: PowerShell System.Speech
    ps_script = (
        'Add-Type -AssemblyName System.Speech; '
        f'(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak("{text}");'
    )
    try:
        subprocess.run(
            ["powershell", "-Command", ps_script],
            capture_output=True,
            timeout=10,
        )
    except Exception:  # noqa: BLE001
        pass


def stop_speech() -> None:
    """Stop any ongoing speech."""
    try:
        import win32com.client  # type: ignore

        speaker = win32com.client.Dispatch("SAPI.SpVoice")
        speaker.Speak("", 2)  # SVSFPurgeBeforeSpeak
    except Exception:
        pass
