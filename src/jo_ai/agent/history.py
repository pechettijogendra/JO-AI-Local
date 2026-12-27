"""SQLite-backed conversation history for JO AI.

Wraps the existing :class:`Database` layer so chats, sessions and executed
actions survive restarts. All writes are best-effort: a history failure must
never break a chat response.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any

from jo_ai.storage.database import Database

logger = logging.getLogger("jo_ai.history")

DEFAULT_DB_PATH = Path.home() / ".jo-ai" / "jo_ai.db"


class ChatHistory:
    """Persistent session/message/action store."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db = Database(self.db_path)
        self.session_id: str = ""
        self.ensure_session()

    def ensure_session(self, title: str = "New conversation") -> str:
        if self.session_id and self.db.get_session(self.session_id):
            return self.session_id
        session_id = uuid.uuid4().hex
        self.db.create_session(session_id, title)
        self.session_id = session_id
        return session_id

    def start_session(self, title: str = "New conversation", workspace_root: str | None = None) -> str:
        session_id = uuid.uuid4().hex
        self.db.create_session(session_id, title, workspace_root)
        self.session_id = session_id
        return session_id

    def use_session(self, session_id: str) -> bool:
        if self.db.get_session(session_id):
            self.session_id = session_id
            return True
        return False

    def record(self, role: str, content: str) -> str:
        """Persist one message in the current session."""
        self.ensure_session()
        message_id = uuid.uuid4().hex
        try:
            self.db.add_message(message_id, self.session_id, role, content)
        except Exception:  # noqa: BLE001
            logger.exception("Could not persist %s message", role)
        return message_id

    def messages(self, session_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        sid = session_id or self.session_id
        if not sid:
            return []
        rows = self.db.get_messages(sid)
        if limit and len(rows) > limit:
            rows = rows[-limit:]
        return rows

    def sessions(self) -> list[dict[str, Any]]:
        return self.db.list_sessions()

    def delete_message(self, message_id: str | None) -> None:
        if not message_id:
            return
        try:
            self.db.delete_message(message_id)
        except Exception:  # noqa: BLE001
            logger.exception("Could not delete failed history message.")

    def record_action(
        self,
        tool_name: str,
        status: str,
        approved: bool = False,
        summary: str | None = None,
        session_id: str | None = None,
    ) -> str | None:
        """Persist one executed action for the audit trail."""
        sid = session_id or self.session_id
        if not sid:
            return None
        action_id = uuid.uuid4().hex
        try:
            self.db.add_action(
                action_id,
                sid,
                tool_name,
                status,
                approved=int(approved),
                summary=summary,
            )
        except Exception:  # noqa: BLE001
            logger.exception("Could not persist action log")
            return None
        return action_id

    def actions(self, session_id: str | None = None) -> list[dict[str, Any]]:
        sid = session_id or self.session_id
        if not sid:
            return []
        return self.db.get_actions(sid)

    def close(self) -> None:
        try:
            self.db.close()
        except Exception:  # noqa: BLE001
            pass
