"""Smoke test for the GenieXAdapter.

Run with GenieX server already started:

    geniex serve
    python scripts/test_adapter.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make sure "src" folder is on the path so "import jo_ai" works.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from jo_ai.models.geniex_adapter import GenieXAdapter

# Change this to whatever `geniex list` shows as your cached model.
MODEL_ID = "ai-hub-models/Qwen3-0.6B"


def main() -> None:
    adapter = GenieXAdapter(model_id=MODEL_ID)

    messages = [
        {"role": "system", "content": "You are JO AI, a helpful local coding assistant."},
        {"role": "user", "content": "Say hello in one short sentence."},
    ]

    try:
        reply = adapter.chat(messages)
        print(f"Model ({adapter.model_id}): {reply}")
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
