"""Smoke test for the WriteTool."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from jo_ai.tools.write_tool import WriteTool


def main() -> None:
    workspace = Path(tempfile.mkdtemp(prefix="jo-ai-test-"))
    tool = WriteTool(str(workspace))

    # 1. Stage a write
    change = tool.stage_write("hello.py", 'print("Hello from JO AI")\n')
    print("Staged change:")
    print(change.preview())
    print()

    # 2. Approve it
    tool.approve(0)
    print("Approved staged changes:", tool.list_staged())

    # 3. Apply
    applied = tool.apply_approved()
    print("Applied paths:", applied)

    # 4. Verify
    written = (workspace / "hello.py").read_text(encoding="utf-8")
    print("File content:", written.strip())

    # 5. Check journal
    journal = tool.get_journal()
    print("Journal entries:", len(journal))

    # Cleanup
    shutil.rmtree(workspace)
    print("Test passed.")


if __name__ == "__main__":
    main()
