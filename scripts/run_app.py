"""Run JO AI console chat."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from jo_ai.app import run_console

if __name__ == "__main__":
    workspace = str(Path.cwd())
    run_console(workspace)
