"""Smoke test for GitTools."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from jo_ai.tools.git_tools import GitTools


def main() -> None:
    workspace = Path(tempfile.mkdtemp(prefix="jo-ai-git-test-"))

    # Init a git repo
    import subprocess
    subprocess.run(["git", "init"], cwd=str(workspace), capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@test.com"], cwd=str(workspace), capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(workspace), capture_output=True)

    git = GitTools(str(workspace))

    assert git.is_git_repo()
    branch = git.branch()
    print(f"Current branch: {branch.stdout.strip()}")

    status = git.status()
    print(f"Git status exit: {status.exit_code}")

    log = git.log()
    print(f"Git log exit: {log.exit_code}")

    shutil.rmtree(workspace)
    print("Git tools test passed.")


if __name__ == "__main__":
    main()
