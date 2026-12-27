"""JO AI main window — OpenCode inspired monochrome sleek UI."""

from __future__ import annotations

from PySide6.QtCore import QEasingCurve, QPropertyAnimation, QTimer, Qt
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from jo_ai.app import JOApp
from jo_ai.ui.chat_area import ChatArea
from jo_ai.ui.input_bar import InputBar
from jo_ai.ui.sidebar import Sidebar
from jo_ai.ui.theme import (
    ACCENT_PRIMARY,
    BACKGROUND,
    BORDER,
    PANEL,
    RADIUS_LG,
    TEXT_MAIN,
    TEXT_SECONDARY,
)


class MainWindow(QMainWindow):
    """JO AI desktop application window."""

    def __init__(self, app_core: JOApp, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.app_core = app_core
        self._typing = False

        self.setWindowTitle("JO AI — Your code. Your computer. Your intelligence.")
        self.resize(1200, 800)
        self.setMinimumSize(850, 520)
        self.setStyleSheet(f"QMainWindow {{ background-color: {BACKGROUND}; }}")

        # Central widget
        central = QWidget()
        central.setStyleSheet(f"background-color: {BACKGROUND};")
        self.setCentralWidget(central)

        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Sidebar
        self.sidebar = Sidebar()
        self.sidebar.session_selected.connect(self._on_session_selected)
        root.addWidget(self.sidebar)

        # Main content
        content = QWidget()
        content.setStyleSheet(f"background-color: {BACKGROUND};")
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(0)

        # Header bar
        header = QWidget()
        header.setFixedHeight(58)
        header.setStyleSheet(
            f"""
            QWidget {{
                background-color: {PANEL};
                border-bottom: 1px solid {BORDER};
            }}
            """
        )
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(24, 0, 24, 0)

        self.project_label = QLabel("Local Workspace")
        self.project_label.setStyleSheet(
            f"color: {TEXT_MAIN}; font-size: 15px; font-weight: 700;"
        )
        header_layout.addWidget(self.project_label)

        header_layout.addStretch()

        self.status_label = QLabel("● Local model ready")
        self.status_label.setStyleSheet(
            f"color: {ACCENT_PRIMARY}; font-size: 12px; font-weight: 600;"
        )
        header_layout.addWidget(self.status_label)

        content_layout.addWidget(header)

        # Chat area
        self.chat_area = ChatArea()
        content_layout.addWidget(self.chat_area, stretch=1)

        # Input bar
        self.input_bar = InputBar()
        self.input_bar.send_clicked.connect(self._on_send)
        self.input_bar.mic_toggled.connect(self._on_mic_toggled)
        content_layout.addWidget(self.input_bar)

        root.addWidget(content, stretch=1)

        # Fade in window
        self._fade_in()

    # ---------- Events ----------

    def _on_send(self, text: str) -> None:
        self.chat_area.add_user_message(text)
        self.input_bar.set_sending(True)
        self.status_label.setText("● JO is thinking")
        self.status_label.setStyleSheet("color: #888888; font-size: 12px; font-weight: 600;")
        self.chat_area.show_typing(True)

        QTimer.singleShot(100, lambda: self._get_ai_response(text))

    def _get_ai_response(self, text: str) -> None:
        try:
            reply = self.app_core.handle_request(text)
        except Exception as exc:  # noqa: BLE001
            reply = f"Error: {exc}"

        self.chat_area.show_typing(False)
        self.chat_area.add_assistant_message(reply)
        self.input_bar.set_sending(False)
        self.status_label.setText("● Local model ready")
        self.status_label.setStyleSheet(
            f"color: {ACCENT_PRIMARY}; font-size: 12px; font-weight: 600;"
        )

    def _on_mic_toggled(self, active: bool) -> None:
        if active:
            self.status_label.setText("● Listening…")
            self.status_label.setStyleSheet(
                f"color: {ACCENT_PRIMARY}; font-size: 12px; font-weight: 600;"
            )
        else:
            self.status_label.setText("● Local model ready")
            self.status_label.setStyleSheet(
                f"color: {ACCENT_PRIMARY}; font-size: 12px; font-weight: 600;"
            )

    def _on_session_selected(self, session_id: str) -> None:
        if session_id == "__NEW__":
            self.status_label.setText("● New session")
        else:
            self.status_label.setText(f"● Session: {session_id}")

    # ---------- Animations ----------

    def _fade_in(self) -> None:
        self.setWindowOpacity(0.0)
        self._anim = QPropertyAnimation(self, b"windowOpacity", self)
        self._anim.setDuration(600)
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.start()


def launch_gui(workspace_root: str = ".", model_id: str = "ai-hub-models/Qwen3-0.6B") -> None:
    """Create QApplication and show the JO AI main window."""
    app = QApplication.instance() or QApplication([])
    app.setApplicationName("JO AI")

    def approve_action(preview: str) -> bool:
        result = QMessageBox.question(
            None,
            "JO AI — Approve Action",
            f"Review the requested action:\n\n{preview}\n\nAllow it?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return result == QMessageBox.StandardButton.Yes

    core = JOApp(
        workspace_root=workspace_root,
        model_id=model_id,
        approval_callback=approve_action,
    )
    window = MainWindow(core)
    window.show()

    app.exec()
