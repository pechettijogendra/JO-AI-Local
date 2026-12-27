"""Database migration helpers.

Future schema changes go here as versioned functions.
"""

from __future__ import annotations

from jo_ai.storage.database import Database


def run_migrations(db: Database) -> None:
    """Apply any pending migrations to *db*."""
    # Placeholder for future schema versions.
    # Example:
    # if db.user_version < 1:
    #     db._conn.execute("ALTER TABLE messages ADD COLUMN tokens INTEGER")
    #     db._conn.execute("PRAGMA user_version = 1")
    pass
