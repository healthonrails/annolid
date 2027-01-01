"""Non-blocking inline tool-approval card for Annolid Bot chat dock."""

from __future__ import annotations

from typing import Optional

from qtpy import QtCore, QtWidgets


class ToolApprovalCard(QtWidgets.QFrame):
    """Inline confirmation card shown in the chat dock for destructive tool calls.

    Unlike a modal ``QMessageBox``, this card keeps the Annolid window
    interactive while the worker thread awaits a decision on a
    ``threading.Event`` (supporting Approve Once, Approve for Session, Deny,
    and Deny with Note).
    """

    decision_made = QtCore.Signal(bool, str, str)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("toolApprovalCard")
        self.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.setVisible(False)
        self._active_tool: str = ""
        self._pending: bool = False

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        header_row = QtWidgets.QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        self.title_label = QtWidgets.QLabel("Confirm Agent Action", self)
        self.title_label.setObjectName("toolApprovalTitle")
        font = self.title_label.font()
        font.setBold(True)
        self.title_label.setFont(font)
        header_row.addWidget(self.title_label, 1)
        layout.addLayout(header_row)

        self.reason_label = QtWidgets.QLabel("", self)
        self.reason_label.setWordWrap(True)
        layout.addWidget(self.reason_label)

        self.args_preview_edit = QtWidgets.QPlainTextEdit(self)
        self.args_preview_edit.setReadOnly(True)
        self.args_preview_edit.setMaximumHeight(90)
        self.args_preview_edit.setVisible(False)
        layout.addWidget(self.args_preview_edit)

        self.note_input = QtWidgets.QLineEdit(self)
        self.note_input.setPlaceholderText(
            "Optional guidance note when denying (sent back to Annolid Bot)..."
        )
        layout.addWidget(self.note_input)

        btn_row = QtWidgets.QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(6)

        self.approve_once_btn = QtWidgets.QPushButton("Approve Once", self)
        self.approve_session_btn = QtWidgets.QPushButton("Approve for Session", self)
        self.deny_btn = QtWidgets.QPushButton("Deny", self)
        self.deny_note_btn = QtWidgets.QPushButton("Deny with Note", self)

        self.approve_once_btn.clicked.connect(
            lambda: self._resolve(True, "once", include_note=False)
        )
        self.approve_session_btn.clicked.connect(
            lambda: self._resolve(True, "session", include_note=False)
        )
        self.deny_btn.clicked.connect(
            lambda: self._resolve(False, "denied", include_note=False)
        )
        self.deny_note_btn.clicked.connect(
            lambda: self._resolve(False, "denied", include_note=True)
        )

        btn_row.addWidget(self.approve_once_btn)
        btn_row.addWidget(self.approve_session_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self.deny_note_btn)
        btn_row.addWidget(self.deny_btn)
        layout.addLayout(btn_row)

    @property
    def is_pending(self) -> bool:
        return self._pending

    @property
    def active_tool(self) -> str:
        return self._active_tool

    def present_request(
        self,
        *,
        tool_name: str,
        reason: str,
        args_preview: str = "",
    ) -> None:
        self._active_tool = str(tool_name or "").strip()
        self._pending = True
        self.title_label.setText(
            f"Confirm Agent Action · {self._active_tool or 'tool'}"
        )
        self.reason_label.setText(str(reason or "Run a destructive action").strip())
        preview = str(args_preview or "").strip()
        if preview:
            self.args_preview_edit.setPlainText(preview[:1000])
            self.args_preview_edit.setVisible(True)
        else:
            self.args_preview_edit.clear()
            self.args_preview_edit.setVisible(False)
        self.note_input.clear()
        self.setVisible(True)
        self.raise_()

    def _resolve(self, approved: bool, scope: str, *, include_note: bool) -> None:
        if not self._pending:
            return
        note = self.note_input.text().strip() if include_note else ""
        self._pending = False
        self.setVisible(False)
        self.decision_made.emit(bool(approved), str(scope), note)

    def cancel_pending(self, note: str = "Cancelled by user.") -> None:
        if not self._pending:
            return
        self._pending = False
        self.setVisible(False)
        self.decision_made.emit(False, "cancelled", str(note or ""))


__all__ = ["ToolApprovalCard"]
