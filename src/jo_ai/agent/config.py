"""JO AI user settings — persisted locally as JSON (no cloud).

Mirrors Skydive's customizable options: action speed, custom instructions,
hotkey, privacy toggles, and workspace/model preferences.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


DEFAULT_CONFIG: dict[str, Any] = {
    "hotkey": "<ctrl>+j",
    "action_speed": "balanced",        # deliberate | balanced | fast
    "cursor_speed": "balanced",        # slow | balanced | fast
    "custom_instructions": "",
    "screen_permission": True,         # allow screenshots / UIA
    "microphone_permission": True,     # allow voice input
    "pause_on_user_input": True,       # pause agent on system-wide physical input
    "workspace": "",
    "model_id": "ai-hub-models/Qwen3-0.6B",
    "voice_tts": False,
}


class Config:
    """Local JSON config store."""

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
            pass

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value
        self.save()

    @property
    def action_delay(self) -> float:
        """Seconds between desktop actions based on action speed."""
        return {"deliberate": 0.45, "balanced": 0.20, "fast": 0.03}.get(
            str(self.get("action_speed", "balanced")).lower(), 0.20
        )

    @property
    def cursor_duration_ms(self) -> int:
        """Milliseconds for the physical OS pointer to travel to a target."""
        return {"slow": 650, "balanced": 320, "fast": 140}.get(
            str(self.get("cursor_speed", "balanced")).lower(), 320
        )
