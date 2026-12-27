"""Project memory helper using the database layer."""

from __future__ import annotations

from jo_ai.storage.database import Database


class ProjectMemory:
    """Simple key-value memory store for project conventions and decisions."""

    def __init__(self, db: Database, workspace_root: str) -> None:
        self.db = db
        self.workspace_root = workspace_root

    def get(self, key: str) -> str | None:
        row = self.db.get_memory(key)
        return row["note"] if row else None

    def set(self, key: str, note: str) -> None:
        self.db.set_memory(key, self.workspace_root, note)
