"""Launch JO AI GUI (PySide6).

Requires GenieX server running in another terminal:

    geniex serve

Then run:

    python scripts/run_gui.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from jo_ai.ui.main_window import launch_gui

if __name__ == "__main__":
    launch_gui()
