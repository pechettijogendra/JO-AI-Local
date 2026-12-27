"""Speech-to-text using Windows built-in System.Speech recognition.

No extra pip packages needed — uses the speech engine already on Windows.
Requires a microphone and Windows Speech Recognition language pack.
"""

from __future__ import annotations

import subprocess
import tempfile
import os
import time
from threading import Event


def listen_whisper(
    timeout: int = 10,
    cancel_event: Event | None = None,
    *,
    model_name: str = "base.en",
) -> str | None:
    """Record one utterance from the microphone and transcribe with Whisper.

    Returns the recognized text, or None when cancelled / no speech heard.
    Raises RecorderError or WhisperError with actionable messages on failure.
    """
    if cancel_event and cancel_event.is_set():
        return None
    from jo_ai.voice import whisper_stt
    from jo_ai.voice.recorder import MicRecorder

    recorder = MicRecorder()
    samples = recorder.record(max_seconds=float(timeout), cancel_event=cancel_event)
    if samples.size == 0 or (cancel_event and cancel_event.is_set()):
        return None
    result = whisper_stt.transcribe(samples, model_name=model_name)
    text = (result.get("text") or "").strip()
    return text or None


def listen_once(timeout: int = 10, cancel_event: Event | None = None) -> str | None:
    """Recognize one spoken utterance using Windows Speech Recognition.

    Returns recognized text, or None if no speech was detected or listening was cancelled.
    Raises when the speech process cannot start or exceeds its timeout.
    """
    if cancel_event and cancel_event.is_set():
        return None

    ps_script = r'''
Add-Type -AssemblyName System.Speech
$recog = New-Object System.Speech.Recognition.SpeechRecognitionEngine
$grammar = New-Object System.Speech.Recognition.DictationGrammar
$recog.LoadGrammar($grammar)
$result = $recog.Recognize([System.TimeSpan]::FromSeconds(%d))
if ($result -ne $null) { $result.Text } else { "__NONE__" }
''' % timeout

    file_descriptor, tmp = tempfile.mkstemp(suffix=".ps1", prefix="jo-ai-stt-")
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as f:
            f.write(ps_script)

        process = subprocess.Popen(
            ["powershell", "-ExecutionPolicy", "Bypass", "-File", tmp],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.monotonic() + timeout + 10
        while process.poll() is None:
            if cancel_event and cancel_event.is_set():
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass
                try:
                    process.communicate(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate()
                return None
            if time.monotonic() >= deadline:
                process.kill()
                process.communicate()
                raise TimeoutError("Windows speech recognition timed out.")
            time.sleep(0.05)

        output_text, error_text = process.communicate()
        if process.returncode:
            raise RuntimeError(
                error_text.strip() or f"PowerShell exited with code {process.returncode}."
            )
        output = output_text.strip()
        if output and output != "__NONE__":
            return output
        return None
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass
