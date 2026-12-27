"""Left sidebar with session list and quick actions (monochrome)."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from jo_ai.ui.theme import (
    ACCENT_PRIMARY,
    ACCENT_SECONDARY,
    BACKGROUND,
    BORDER,
    PANEL,
    RADIUS_MD,
    RAISED,
    TEXT_MAIN,
    TEXT_SECONDARY,
    TEXT_MUTED,
)


class Sidebar(QFrame):
    """Left navigation sidebar."""

    session_selected = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedWidth(270)
        self.setStyleSheet(
            f"""
            QFrame {{
                background-color: {PANEL};
                border-right: 1px solid {BORDER};
            }}
            """
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 24, 20, 24)
        layout.setSpacing(16)

        # Header
        header = QLabel("JO AI")
        header.setStyleSheet(
            f"color: {ACCENT_PRIMARY}; font-size: {FONT_SIZE_TITLE}px; font-weight: 800; letter-spacing: -0.5px;"
        )
        layout.addWidget(header)

        subtitle = QLabel("Local coding assistant")
        subtitle.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        layout.addWidget(subtitle)

        layout.addSpacing(24)

        # Sessions list
        sessions_label = QLabel("SESSIONS")
        sessions_label.setStyleSheet(
            f"color: {ACCENT_SECONDARY}; font-size: 10px; font-weight: 700; "
            f"text-transform: uppercase; letter-spacing: 1.5px;"
        )
        layout.addWidget(sessions_label)

        self.session_list = QListWidget()
        self.session_list.setStyleSheet(
            f"""
            QListWidget {{
                background-color: {BACKGROUND};
                border: 1px solid {BORDER};
                border-radius: {RADIUS_MD}px;
                outline: none;
            }}
            QListWidget::item {{
                background-color: transparent;
                color: {TEXT_MAIN};
                padding: 12px 16px;
                border-bottom: 1px solid {BORDER};
                font-size: 13px;
            }}
            QListWidget::item:selected {{
                background-color: {ACCENT_PRIMARY};
                color: #000000;
                border-radius: 8px;
                margin: 2px 8px;
            }}
            QListWidget::item:hover {{
                background-color: {BORDER};
                border-radius: 8px;
                margin: 2px 8px;
            }}
            """
        )
        self.session_list.itemClicked.connect(self._on_item_clicked)
        layout.addWidget(self.session_list)

        layout.addStretch()

        # New session button
        new_btn = QPushButton("+ New Session")
        new_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        new_btn.setStyleSheet(
            f"""
            QPushButton {{
                background-color: {RAISED};
                color: {TEXT_MAIN};
                border: 1px solid {BORDER};
                border-radius: {RADIUS_MD}px;
                padding: 12px;
                font-size: 13px;
                font-weight: 700;
            }}
            QPushButton:hover {{
                border: 1px solid {ACCENT_SECONDARY};
                background-color: #161616;
            }}
            QPushButton:pressed {{
                background-color: #0D0D0D;
            }}
            """
        )
        new_btn.clicked.connect(self._new_session)
        layout.addWidget(new_btn)

    def add_session(self, title: str, session_id: str) -> None:
        item = QListWidgetItem(title)
        item.setData(Qt.ItemDataRole.UserRole, session_id)
        self.session_list.addItem(item)

    def _on_item_clicked(self, item: QListWidgetItem) -> None:
        session_id = item.data(Qt.ItemDataRole.UserRole)
        self.session_selected.emit(session_id)

    def _new_session(self) -> None:
        self.session_selected.emit("__NEW__")


# Lazy import FONT_SIZE_TITLE if missing
try:
    from jo_ai.ui.theme import FONT_SIZE_TITLE  # noqa: F401
except Exception:  # noqa: BLE001
    FONT_SIZE_TITLE = 20
