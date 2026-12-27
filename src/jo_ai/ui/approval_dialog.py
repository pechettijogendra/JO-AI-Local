"""Approval dialog for staged changes.

Console-based approval for now; replace with PySide6 dialog later.
"""

from __future__ import annotations

from jo_ai.tools.write_tool import StagedChange, WriteTool


def preview_change(change: StagedChange) -> None:
    """Print a staged change to the console for review."""
    print("\n" + "=" * 60)
    print("JO AI - Proposed Change")
    print("=" * 60)
    print(change.preview())
    print("=" * 60)


def ask_approval(change: StagedChange) -> bool:
    """Ask the user to approve or deny a staged change.

    Returns True if approved, False if denied.
    """
    preview_change(change)
    while True:
        choice = input(f"Approve {change.relative_path}? (y/n): ").strip().lower()
        if choice in {"y", "yes"}:
            return True
        if choice in {"n", "no"}:
            return False
        print("Please answer y or n.")


def approve_staged(write_tool: WriteTool) -> list[str]:
    """Interactively approve all staged changes and apply them.

    Returns list of applied file paths.
    """
    staged = write_tool.list_staged()
    if not staged:
        print("No staged changes.")
        return []

    for index, change_dict in enumerate(staged):
        change = StagedChange(
            write_tool.workspace_root,
            change_dict["relative_path"],
            operation=change_dict["operation"],
            content=change_dict.get("content"),
            diff=change_dict.get("diff"),
        )
        change.approved = change_dict.get("approved", False)
        if change.approved:
            continue
        approved = ask_approval(change)
        if approved:
            write_tool.approve(index)
        else:
            write_tool.deny(index)

    return write_tool.apply_approved()
