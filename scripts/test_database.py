"""Smoke test for the SQLite database layer."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from jo_ai.storage.database import Database


def main() -> None:
    db_path = Path(tempfile.mkdtemp()) / "jo_ai_test.db"
    db = Database(str(db_path))

    # Create session
    db.create_session("s1", "Test Session", r"C:\workspace")
    sessions = db.list_sessions()
    assert len(sessions) == 1
    assert sessions[0]["title"] == "Test Session"

    # Add message
    db.add_message("m1", "s1", "user", "hello")
    db.add_message("m2", "s1", "assistant", "hi there")
    messages = db.get_messages("s1")
    assert len(messages) == 2
    assert messages[0]["role"] == "user"

    # Add action
    db.add_action("a1", "s1", "write_file", "completed", approved=1, summary="created hello.py")
    actions = db.get_actions("s1")
    assert len(actions) == 1
    assert actions[0]["tool_name"] == "write_file"

    print("Database test passed.")
    db.close()


if __name__ == "__main__":
    main()
