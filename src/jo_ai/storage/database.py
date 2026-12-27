"""SQLite database layer for JO AI sessions, messages, and actions.

Schema matches the blueprint sections 15 and 17.

The connection is created with ``check_same_thread=False`` and every public
method is guarded by an ``RLock`` so the GUI thread, the notch worker thread
and the local web server can share one :class:`Database` safely.
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    """Wrapper around a SQLite connection for JO AI data."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                title TEXT NOT NULL,
                workspace_root TEXT
            );
            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(session_id) REFERENCES sessions(id)
            );
            CREATE TABLE IF NOT EXISTS actions (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                status TEXT NOT NULL,
                approved INTEGER NOT NULL DEFAULT 0,
                summary TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY(session_id) REFERENCES sessions(id)
            );
            CREATE TABLE IF NOT EXISTS project_memory (
                id TEXT PRIMARY KEY,
                workspace_root TEXT NOT NULL,
                note TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    # ---------- Sessions ----------

    def create_session(self, session_id: str, title: str, workspace_root: str | None = None) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO sessions (id, created_at, title, workspace_root) VALUES (?, ?, ?, ?)",
                (session_id, now_utc(), title, workspace_root),
            )
            self._conn.commit()

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, created_at, title, workspace_root FROM sessions ORDER BY created_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        return dict(row) if row else None

    # ---------- Messages ----------

    def add_message(self, message_id: str, session_id: str, role: str, content: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO messages (id, session_id, role, content, created_at) VALUES (?, ?, ?, ?, ?)",
                (message_id, session_id, role, content, now_utc()),
            )
            self._conn.commit()

    def delete_message(self, message_id: str) -> None:
        """Remove one message (used when a turn fails before completion)."""
        with self._lock:
            self._conn.execute("DELETE FROM messages WHERE id = ?", (message_id,))
            self._conn.commit()

    def get_messages(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM messages WHERE session_id = ? ORDER BY created_at ASC, rowid ASC",
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ---------- Actions ----------

    def add_action(
        self,
        action_id: str,
        session_id: str,
        tool_name: str,
        status: str,
        approved: int = 0,
        summary: str | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO actions (id, session_id, tool_name, status, approved, summary, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (action_id, session_id, tool_name, status, int(approved), summary, now_utc()),
            )
            self._conn.commit()

    def get_actions(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM actions WHERE session_id = ? ORDER BY created_at ASC, rowid ASC",
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ---------- Project memory ----------

    def set_memory(self, memory_id: str, workspace_root: str, note: str) -> None:
        with self._lock:
            existing = self._conn.execute(
                "SELECT id FROM project_memory WHERE id = ?", (memory_id,)
            ).fetchone()
            if existing:
                self._conn.execute(
                    "UPDATE project_memory SET note = ?, updated_at = ? WHERE id = ?",
                    (note, now_utc(), memory_id),
                )
            else:
                self._conn.execute(
                    "INSERT INTO project_memory (id, workspace_root, note, updated_at) VALUES (?, ?, ?, ?)",
                    (memory_id, workspace_root, note, now_utc()),
                )
            self._conn.commit()

    def get_memory(self, memory_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM project_memory WHERE id = ?", (memory_id,)
            ).fetchone()
        return dict(row) if row else None

    def close(self) -> None:
        with self._lock:
            self._conn.close()
