"""Manual verification helper for JO AI voice features (Phase 4).

Usage (PowerShell):
    python scripts/voice_check.py status          # mic / Whisper / TTS status
    python scripts/voice_check.py tts             # speak a test sentence
    python scripts/voice_check.py listen          # record once, print transcript
    python scripts/voice_check.py listen --send   # ...and send it to JOApp
    python scripts/voice_check.py live            # 8s of near-live chunked captions
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from jo_ai.agent.config import Config  # noqa: E402
from jo_ai.app import JOApp  # noqa: E402


def _make_app() -> JOApp:
    cfg = Config()
    workspace = cfg.get("workspace") or str(Path.cwd())
    if not Path(workspace).is_dir():
        workspace = str(Path.cwd())
    app = JOApp(
        workspace,
        config=cfg,
        enable_voice=False,        # do not auto-speak replies during the check
        enable_microphone=True,
        enable_desktop=False,
    )
    return app


def cmd_status(app: JOApp) -> int:
    cfg = app.config
    print("Config:")
    print("  stt_engine:", cfg.get("stt_engine"), "| whisper_model:", cfg.get("whisper_model"))
    print("  voice_tts:", cfg.get("voice_tts"), "| microphone_permission:", cfg.get("microphone_permission"))
    print("Status:")
    status = app.voice_status()
    mic = status["microphone"]
    print("  microphone:", "OK -> " + str(mic["device"]) if mic["available"] else "UNAVAILABLE -> " + str(mic["error"]))
    stt = status["stt"]
    print("  whisper:", "available" if stt["available"] else "NOT INSTALLED", "| model:", stt["model"],
          "| loaded:", stt["loaded"], "| last_error:", stt["last_error"])
    print("  tts:", status["tts"])
    problems = []
    if not mic["available"]:
        problems.append("microphone unavailable")
    if not stt["available"]:
        problems.append("faster-whisper missing (pip install -e .[web])")
    if problems:
        print("ISSUES:", "; ".join(problems))
        return 1
    print("Voice stack looks ready. Run: listen | tts | live")
    return 0


def cmd_tts(app: JOApp) -> int:
    from jo_ai.voice import tts

    result = tts.get_engine().speak("JO AI voice test. Voice output is working.")
    print("speak result:", result)
    time.sleep(0.5)
    print("is_speaking:", tts.is_speaking())
    return 0 if result.get("ok") else 1


def cmd_listen(app: JOApp, timeout: int, send: bool) -> int:
    print(f"Speak now (up to {timeout}s, stops after ~1.2s silence)…")
    cancel = threading.Event()
    started = time.time()
    try:
        text = app.listen(timeout=timeout, cancel_event=cancel)
    except Exception as exc:  # noqa: BLE001
        print("ERROR:", exc)
        return 1
    print(f"({time.time() - started:.1f}s) transcript:", repr(text))
    if not text:
        print("No speech recognized.")
        return 2
    if send:
        print("Sending transcript to JOApp…")
        reply = app.handle_request(text)
        print("Reply:", reply)
    return 0


def cmd_live(app: JOApp, seconds: float) -> int:
    from jo_ai.voice.live import LiveTranscriber

    print(f"Listening for {seconds:.0f}s of near-live chunked transcription (Ctrl+C to stop)…")
    stop = threading.Event()

    def on_text(text: str, final: bool) -> None:
        tag = "FINAL" if final else "chunk"
        print(f"  [{tag}] {text}", flush=True)

    def on_error(message: str) -> None:
        print("  [error]", message, flush=True)

    transcriber = LiveTranscriber(
        on_text,
        model_name=str(app.config.get("whisper_model") or "base.en"),
        window_seconds=3.0,
        on_error=on_error,
    )
    try:
        transcriber.start()
        deadline = time.time() + seconds
        while time.time() < deadline and not stop.is_set():
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        status = transcriber.stop()
    print("live status:", status)
    return 0


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    parser = argparse.ArgumentParser(description="JO AI voice verification helper")
    parser.add_argument("mode", choices=["status", "tts", "listen", "live"])
    parser.add_argument("--timeout", type=int, default=8, help="listen: max seconds to record")
    parser.add_argument("--seconds", type=float, default=8.0, help="live: capture duration")
    parser.add_argument("--send", action="store_true", help="listen: send transcript to JOApp")
    args = parser.parse_args()

    app = _make_app()
    if args.mode == "status":
        return cmd_status(app)
    if args.mode == "tts":
        return cmd_tts(app)
    if args.mode == "listen":
        return cmd_listen(app, args.timeout, args.send)
    return cmd_live(app, args.seconds)


if __name__ == "__main__":
    raise SystemExit(main())
