"""Manual verification helper for JO AI screen understanding (Phase 5).

Usage (PowerShell):
    python scripts/vision_check.py status
    python scripts/vision_check.py capture [--capture-mode active_window]
    python scripts/vision_check.py ask "What is on the screen?" [--capture-mode active_window]
    python scripts/vision_check.py monitor --seconds 8 [--capture-mode full_screen] [--no-analyze]
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from jo_ai.agent.config import Config  # noqa: E402
from jo_ai.app import JOApp  # noqa: E402


def _make_app(*, analyze: bool = True) -> JOApp:
    cfg = Config()
    workspace = cfg.get("workspace") or str(Path.cwd())
    if not Path(workspace).is_dir():
        workspace = str(Path.cwd())
    model_id = cfg.get("model_id") or ""
    if analyze and "vl" not in model_id.lower():
        # Vision checks need a VLM; use the configured primary VL model for this run only.
        model_id = "qualcomm/Qwen3-VL-4B-Instruct"
    return JOApp(
        workspace,
        model_id=model_id,
        config=cfg,
        enable_desktop=bool(cfg.get("screen_permission", True)),
        enable_voice=False,
        enable_microphone=False,
    )


def cmd_status(app: JOApp) -> int:
    status = app.screen_status()
    status.pop("monitor_status", None)
    print(json.dumps(status, indent=2))
    if not status["screen_access"]:
        print("ISSUE: screen permission is disabled.")
        return 1
    if not status["can_analyze"]:
        print("NOTE: current model cannot analyse images; use a GenieX VLM (Qwen3-VL-4B-Instruct).")
    return 0


def cmd_capture(app: JOApp, mode: str) -> int:
    frame = app.capture_screen_frame(mode=mode)
    print(json.dumps(frame.to_dict(), indent=2))
    return 0


def cmd_ask(app: JOApp, question: str, mode: str) -> int:
    started = time.time()
    try:
        result = app.ask_about_screen(question, mode=mode)
    except Exception as exc:  # noqa: BLE001
        print("ERROR:", exc)
        return 1
    frame = result["frame"]
    print(f"screenshot: {frame['mode']} {frame['width']}x{frame['height']} -> {frame['path']}")
    print(f"answer ({time.time() - started:.1f}s): {result['answer']}")
    return 0


def cmd_monitor(app: JOApp, seconds: float, mode: str, analyze: bool, interval: int) -> int:
    events: list[str] = []

    def on_frame(frame) -> None:  # noqa: ANN001
        events.append(f"  + frame #{frame.sequence} {frame.width}x{frame.height} {frame.bytes // 1024} KB")

    def on_analysis(frame, answer: str) -> None:  # noqa: ANN001
        events.append(f"  = analysis #{frame.sequence}: {answer}")

    def on_error(message: str) -> None:
        events.append(f"  ! error: {message}")

    status = app.start_screen_monitor(
        question="Describe what is on the screen in one short sentence.",
        interval=interval,
        mode=mode,
        analyze=analyze,
        on_frame=on_frame,
        on_analysis=on_analysis,
        on_error=on_error,
    )
    print(f"monitor started: sharing={status['sharing']} mode={status['mode']} interval={status['interval']}s analyze={analyze}")
    print("screen_status().sharing while running:", app.screen_status()["sharing"])
    deadline = time.time() + seconds
    last_captures = 0
    try:
        while time.time() < deadline:
            time.sleep(0.25)
            st = app.screen_monitor_status()
            if st["captures"] != last_captures:
                last_captures = st["captures"]
                for line in events:
                    print(line, flush=True)
                events.clear()
    except KeyboardInterrupt:
        pass
    finally:
        final = app.stop_screen_monitor()
    for line in events:
        print(line)
    print(
        f"final: running={final['running']} sharing={final['sharing']} captures={final['captures']} "
        f"unique={final['unique_frames']} duplicates_skipped={final['duplicates_skipped']} analyses={final['analyses']}"
    )
    print("latest_analysis:", (final.get("latest_analysis") or {}).get("answer"))
    print("last_error:", final.get("last_error"), "| last_analysis_error:", final.get("last_analysis_error"))
    return 0


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    parser = argparse.ArgumentParser(description="JO AI vision verification helper")
    parser.add_argument("mode", choices=["status", "capture", "ask", "monitor"])
    parser.add_argument("question", nargs="?", default="Describe what is visible on the screen in one sentence.")
    parser.add_argument("--capture-mode", dest="capture_mode", default=None, choices=["full_screen", "active_window"])
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--interval", type=int, default=1)
    parser.add_argument("--no-analyze", action="store_true")
    args = parser.parse_args()

    if args.mode == "status":
        return cmd_status(_make_app(analyze=False))
    app = _make_app(analyze=args.mode in {"ask", "monitor"} and not args.no_analyze)
    capture_mode = args.capture_mode or app.config.capture_mode
    if args.mode == "capture":
        return cmd_capture(app, capture_mode)
    if args.mode == "ask":
        return cmd_ask(app, args.question, capture_mode)
    return cmd_monitor(app, args.seconds, capture_mode, not args.no_analyze, max(1, args.interval))


if __name__ == "__main__":
    raise SystemExit(main())
