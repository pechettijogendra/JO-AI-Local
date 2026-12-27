"""Modern input bar with send button and mic toggle (monochrome)."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QWidget,
)

from jo_ai.ui.theme import (
    ACCENT_PRIMARY,
    ACCENT_SECONDARY,
    BACKGROUND,
    BORDER,
    BORDER_FOCUS,
    PANEL,
    RADIUS_LG,
    TEXT_MAIN,
    TEXT_SECONDARY,
    TEXT_MUTED,
)


class InputBar(QFrame):
    """Bottom input bar: text field + send + mic buttons."""

    send_clicked = Signal(str)
    mic_toggled = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(76)
        self.setStyleSheet(
            f"""
            QFrame {{
                background-color: {PANEL};
                border-top: 1px solid {BORDER};
            }}
            """
        )

        layout = QHBoxLayout(self)
        layout.setContentsMargins(20, 14, 20, 14)
        layout.setSpacing(12)

        # Text input
        self.input = QLineEdit()
        self.input.setPlaceholderText("Ask JO AI to create, edit, or explain code...")
        self.input.setStyleSheet(
            f"""
            QLineEdit {{
                background-color: {BACKGROUND};
                color: {TEXT_MAIN};
                border: 1px solid {BORDER};
                border-radius: {RADIUS_LG}px;
                padding: 12px 20px;
                font-size: 13px;
            }}
            QLineEdit:focus {{
                border: 1px solid {BORDER_FOCUS};
            }}
            QLineEdit:disabled {{
                color: {TEXT_MUTED};
                background-color: #060606;
            }}
            """
        )
        self.input.returnPressed.connect(self._emit_send)
        layout.addWidget(self.input)

        # Send button
        self.send_btn = QPushButton("Send")
        self.send_btn.setFixedSize(92, 44)
        self.send_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.send_btn.setStyleSheet(
            f"""
            QPushButton {{
                background-color: {ACCENT_PRIMARY};
                color: #000000;
                border: none;
                border-radius: {RADIUS_LG}px;
                font-weight: 700;
                font-size: 13px;
            }}
            QPushButton:hover {{
                background-color: #CCCCCC;
            }}
            QPushButton:pressed {{
                background-color: #999999;
            }}
            QPushButton:disabled {{
                background-color: #333333;
                color: #666666;
            }}
            """
        )
        self.send_btn.clicked.connect(self._emit_send)
        layout.addWidget(self.send_btn)

        # Mic button
        self.mic_btn = QPushButton("🎤")
        self.mic_btn.setFixedSize(44, 44)
        self.mic_btn.setCheckable(True)
        self.mic_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.mic_btn.setStyleSheet(
            f"""
            QPushButton {{
                background-color: {PANEL};
                color: {TEXT_MAIN};
                border: 1px solid {BORDER};
                border-radius: 22px;
                font-size: 18px;
            }}
            QPushButton:checked {{
                background-color: #FFFFFF;
                color: #000000;
            }}
            QPushButton:hover {{
                border: 1px solid {BORDER_FOCUS};
            }}
            """
        )
        self.mic_btn.toggled.connect(self.mic_toggled.emit)
        layout.addWidget(self.mic_btn)

    def _emit_send(self) -> None:
        text = self.input.text().strip()
        if text:
            self.input.clear()
            self.send_clicked.emit(text)

    def set_sending(self, sending: bool) -> None:
        self.send_btn.setEnabled(not sending)
        self.input.setEnabled(not sending)
        self.send_btn.setText("…" if sending else "Send")

    def set_mic(self, active: bool) -> None:
        self.mic_btn.setChecked(active)
