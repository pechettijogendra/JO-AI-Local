"""JO AI user settings — persisted locally as JSON (no cloud).

Mirrors Skydive's customizable options: action speed, custom instructions,
hotkey, privacy toggles, workspace/model preferences, GenieX connection
settings and generation parameters.

All values are validated before use so a hand-edited config file cannot
inject invalid types or out-of-range sampling parameters into GenieX.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("jo_ai.config")

DEFAULT_CONFIG: dict[str, Any] = {
    "hotkey": "<ctrl>+j",
    "action_speed": "balanced",        # deliberate | balanced | fast
    "cursor_speed": "balanced",        # slow | balanced | fast
    "custom_instructions": "",
    "screen_permission": True,         # allow screenshots / UIA
    "microphone_permission": True,     # allow voice input
    "pause_on_user_input": True,       # pause agent on system-wide physical input
    "workspace": "",
    "model_id": "qualcomm/Qwen3-VL-4B-Instruct",
    "voice_tts": False,
    # --- GenieX local inference ---
    "geniex_url": "http://127.0.0.1:18181",
    "geniex_timeout": 120,             # seconds per request
    "temperature": 0.7,                # 0.0 .. 2.0
    "top_p": 0.9,                      # 0.0 .. 1.0
    "top_k": 0,                        # 0 = server default (omitted)
    "max_tokens": 512,                 # 1 .. 4096
    # --- Voice ---
    "stt_engine": "whisper",           # whisper (offline faster-whisper) | system (System.Speech)
    "whisper_model": "base.en",        # faster-whisper model name
    "tts_engine": "sapi",              # sapi | system_speech
    # --- Screen understanding ---
    "capture_interval": 4,             # seconds between sampled screenshots
    "capture_mode": "full_screen",     # full_screen | active_window
    "capture_monitor": 1,              # MSS monitor index (1 = primary)
    "capture_max_width": 1280,         # screenshots are downscaled to this width cap
    "capture_max_height": 960,         # ...and this height cap before sending to the VLM
    "vision_max_tokens": 640,          # longer answers for VLM screen analysis (128..2048)
    "vision_temperature": 0.2,         # factual, less hallucination on screenshots (0.0..1.0)
    # --- Automation ---
    "automation_enabled": True,
    "allowed_folders": [],             # extra folders allowed for file tools
    "visual_grounding": True,          # locate UIA-invisible controls via the local VLM
    "emergency_stop_hotkey": "<ctrl>+<alt>+<esc>",  # global emergency STOP hotkey
    # --- UI ---
    "theme": "dark",                   # dark | light
    # --- Notch ---
    "notch_position": "top-center",    # top-center|top-left|top-right|bottom-center|bottom-left|bottom-right|custom
    "notch_x": 0,                      # custom dragged position (collapsed pill top-left)
    "notch_y": 18,
    "notch_autohide_seconds": 0,       # 0 = off; slide notch into edge tab after idle
}

_ACTION_SPEEDS = {"deliberate", "balanced", "fast"}
_CURSOR_SPEEDS = {"slow", "balanced", "fast"}
_THEMES = {"dark", "light"}
_CAPTURE_MODES = {"full_screen", "active_window"}
NOTCH_POSITIONS = {
    "top-center", "top-left", "top-right",
    "bottom-center", "bottom-left", "bottom-right",
    "custom",
}


def _clamp_number(value: Any, default: float, lo: float, hi: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number:  # NaN
        return default
    return max(lo, min(hi, number))


def _clamp_int(value: Any, default: int, lo: int, hi: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, number))


class Config:
    """Local JSON config store with validating accessors."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else Path.home() / ".jo-ai" / "config.json"
        self.data: dict[str, Any] = dict(DEFAULT_CONFIG)
        self.load()

    def load(self) -> None:
        try:
            if self.path.exists():
                saved = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    self.data.update(saved)
        except Exception:  # noqa: BLE001
            logger.warning("Could not read config at %s; using defaults.", self.path)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value
        self.save()

    # ---------- Typed accessors ----------

    @property
    def geniex_url(self) -> str:
        url = str(self.data.get("geniex_url") or DEFAULT_CONFIG["geniex_url"]).strip()
        if not url.startswith(("http://", "https://")):
            url = DEFAULT_CONFIG["geniex_url"]
        return url.rstrip("/")

    @property
    def geniex_timeout(self) -> int:
        return _clamp_int(self.data.get("geniex_timeout"), 120, 5, 600)

    @property
    def generation_params(self) -> dict[str, Any]:
        """Validated sampling parameters for GenieX chat completions."""
        params: dict[str, Any] = {
            "temperature": _clamp_number(self.data.get("temperature"), 0.7, 0.0, 2.0),
            "top_p": _clamp_number(self.data.get("top_p"), 0.9, 0.0, 1.0),
            "max_tokens": _clamp_int(self.data.get("max_tokens"), 512, 1, 4096),
        }
        top_k = _clamp_int(self.data.get("top_k"), 0, 0, 1000)
        if top_k > 0:
            params["top_k"] = top_k
        return params

    @property
    def capture_interval(self) -> int:
        return _clamp_int(self.data.get("capture_interval"), 4, 1, 3600)

    @property
    def capture_monitor(self) -> int:
        return _clamp_int(self.data.get("capture_monitor"), 1, 0, 16)

    @property
    def capture_max_width(self) -> int:
        return _clamp_int(self.data.get("capture_max_width"), 1280, 320, 3840)

    @property
    def capture_max_height(self) -> int:
        return _clamp_int(self.data.get("capture_max_height"), 960, 240, 2160)

    @property
    def vision_max_tokens(self) -> int:
        return _clamp_int(self.data.get("vision_max_tokens"), 640, 128, 2048)

    @property
    def vision_temperature(self) -> float:
        return _clamp_number(self.data.get("vision_temperature"), 0.2, 0.0, 1.0)

    @property
    def capture_mode(self) -> str:
        mode = str(self.data.get("capture_mode", "full_screen")).lower()
        return mode if mode in _CAPTURE_MODES else "full_screen"

    @property
    def theme(self) -> str:
        theme = str(self.data.get("theme", "dark")).lower()
        return theme if theme in _THEMES else "dark"

    @property
    def action_speed(self) -> str:
        speed = str(self.data.get("action_speed", "balanced")).lower()
        return speed if speed in _ACTION_SPEEDS else "balanced"

    @property
    def cursor_speed(self) -> str:
        speed = str(self.data.get("cursor_speed", "balanced")).lower()
        return speed if speed in _CURSOR_SPEEDS else "balanced"

    @property
    def allowed_folders(self) -> list[str]:
        raw = self.data.get("allowed_folders", [])
        if not isinstance(raw, list):
            return []
        return [str(p) for p in raw if isinstance(p, str) and p.strip()]

    @property
    def automation_enabled(self) -> bool:
        return bool(self.data.get("automation_enabled", True))

    @property
    def visual_grounding(self) -> bool:
        return bool(self.data.get("visual_grounding", True))

    @property
    def emergency_stop_hotkey(self) -> str:
        combo = str(self.data.get("emergency_stop_hotkey", "") or "").strip()
        return combo or str(DEFAULT_CONFIG["emergency_stop_hotkey"])

    @property
    def action_delay(self) -> float:
        """Seconds between desktop actions based on action speed."""
        return {"deliberate": 0.45, "balanced": 0.20, "fast": 0.03}.get(
            self.action_speed, 0.20
        )

    @property
    def cursor_duration_ms(self) -> int:
        """Milliseconds for the physical OS pointer to travel to a target."""
        return {"slow": 650, "balanced": 320, "fast": 140}.get(
            self.cursor_speed, 320
        )

    # ---------- Notch ----------

    @property
    def notch_position(self) -> str:
        pos = str(self.data.get("notch_position", "top-center")).lower()
        return pos if pos in NOTCH_POSITIONS else "top-center"

    @property
    def notch_autohide_seconds(self) -> int:
        return _clamp_int(self.data.get("notch_autohide_seconds"), 0, 0, 86400)

    @property
    def notch_custom_pos(self) -> tuple[int, int]:
        x = _clamp_int(self.data.get("notch_x"), 0, -100000, 100000)
        y = _clamp_int(self.data.get("notch_y"), 18, -100000, 100000)
        return x, y
