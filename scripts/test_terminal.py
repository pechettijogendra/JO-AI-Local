"""Smoke test for TerminalTool."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from jo_ai.tools.terminal import TerminalTool


def main() -> None:
    workspace = Path(tempfile.mkdtemp(prefix="jo-ai-term-test-"))

    # Write a tiny python script to run
    (workspace / "hello.py").write_text('print("Hello from terminal")\n')

    tool = TerminalTool(str(workspace))

    # 1. Check allowlist
    allowed, reason = tool.is_allowed(["python", "hello.py"])
    print(f"Allowed: {allowed}, Reason: {reason}")

    # 2. Run python script
    result = tool.run(["python", "hello.py"])
    print(f"Exit code: {result.exit_code}")
    print(f"Stdout: {result.stdout.strip()}")
    print(f"Stderr: {result.stderr.strip()}")
    print(f"Timed out: {result.timed_out}")
    print(f"Duration: {result.duration_seconds}s")

    # 3. Blocked command test
    try:
        tool.run(["rm", "hello.py"])
        print("ERROR: rm should have been blocked")
    except Exception as exc:
        print(f"Blocked correctly: {exc}")

    # 4. Git status (should work even if no git repo)
    result = tool.run_git(["status"])
    print(f"Git status exit: {result.exit_code}")
    print(f"Git status output: {result.stdout[:200]}")

    shutil.rmtree(workspace)
    print("Terminal test passed.")


if __name__ == "__main__":
    main()
