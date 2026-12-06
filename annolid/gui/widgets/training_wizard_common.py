"""Shared UI primitives and YOLO weight helpers for TrainingWizard."""

from __future__ import annotations

from typing import Any, List, Optional

from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import Qt

from annolid.gui.widgets.yolo_training_ui_shared import (
    compute_weight_for_selectors,
    yolo_registry_weight_configs,
)
from annolid.yolo import (
    YOLO_MODEL_SIZES as YOLO11_MODEL_SIZES,
    YOLO_TASK_SUFFIXES as YOLO11_TASK_SUFFIXES,  # noqa: F401
)


def _has_training_wizard_pages(wizard: Any) -> bool:
    """Return True when *wizard* exposes the TrainingWizard page attributes."""
    return (
        wizard is not None
        and hasattr(wizard, "select_backend_page")
        and hasattr(wizard, "select_dataset_page")
    )


YOLO_TASKS = {
    "Detection": "",
    "Instance Segmentation": "-seg",
    "Pose Estimation": "-pose",
}
YOLO_SIZES = YOLO11_MODEL_SIZES


# ---------------------------
# Theme + small UI primitives
# ---------------------------


class ClickableCard(QtWidgets.QFrame):
    clicked = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setProperty("card", True)
        self.setCursor(QtGui.QCursor(Qt.PointingHandCursor))

    def mousePressEvent(self, e: QtGui.QMouseEvent) -> None:
        if e.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(e)

    def setSelected(self, selected: bool) -> None:
        self.setProperty("cardSelected", selected)
        self.style().unpolish(self)
        self.style().polish(self)
        self.update()


class PathPicker(QtWidgets.QWidget):
    changed = QtCore.Signal(str)

    def __init__(
        self,
        label: str,
        placeholder: str,
        mode: str = "file",
        parent=None,
        *,
        file_filter: str = "All Files (*)",
        allow_folder_button: bool = False,
    ):
        super().__init__(parent)
        self._mode = mode  # "file" or "dir"
        self._file_filter = str(file_filter or "All Files (*)")

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        top = QtWidgets.QHBoxLayout()
        self._label = QtWidgets.QLabel(label)
        self._label.setProperty("muted", True)
        top.addWidget(self._label)
        top.addStretch()

        self.status = QtWidgets.QLabel("—")
        self.status.setProperty("muted", True)
        top.addWidget(self.status)
        root.addLayout(top)

        row = QtWidgets.QHBoxLayout()
        self.edit = QtWidgets.QLineEdit()
        self.edit.setPlaceholderText(placeholder)
        self.edit.setClearButtonEnabled(True)
        self.edit.textChanged.connect(self._on_text_changed)

        # Drag/drop support
        self.edit.setAcceptDrops(True)
        self.edit.installEventFilter(self)

        row.addWidget(self.edit, 1)

        self.browse = QtWidgets.QPushButton("Browse…")
        self.browse.clicked.connect(self._browse)
        row.addWidget(self.browse)

        self.folder_btn: Optional[QtWidgets.QPushButton] = None
        if allow_folder_button and self._mode == "file":
            self.folder_btn = QtWidgets.QPushButton("Folder…")
            self.folder_btn.setToolTip("Select a dataset folder directly")
            self.folder_btn.clicked.connect(self._browse_folder)
            row.addWidget(self.folder_btn)

        root.addLayout(row)

    def path(self) -> str:
        return self.edit.text().strip()

    def setPath(self, p: str) -> None:
        self.edit.setText(p)

    def setStatus(self, text: str, ok: Optional[bool] = None) -> None:
        self.status.setText(text)
        self.status.setProperty("good", ok is True)
        self.status.setProperty("bad", ok is False)
        self.status.setProperty("muted", ok is None)
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)
        self.status.update()

    def _browse(self) -> None:
        if self._mode == "file":
            p, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Select File", "", self._file_filter
            )
        else:
            p = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Folder")
        if p:
            self.setPath(p)

    def _browse_folder(self) -> None:
        p = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Folder")
        if p:
            self.setPath(p)

    def _on_text_changed(self, t: str) -> None:
        self.changed.emit(t.strip())

    def eventFilter(self, obj, event):
        if obj is self.edit:
            if event.type() == QtCore.QEvent.DragEnter:
                if event.mimeData().hasUrls():
                    event.setDropAction(QtCore.Qt.CopyAction)
                    event.accept()
                    return True
            if event.type() == QtCore.QEvent.Drop:
                urls = event.mimeData().urls()
                if urls:
                    self.setPath(urls[0].toLocalFile())
                event.setDropAction(QtCore.Qt.CopyAction)
                event.accept()
                return True
        return super().eventFilter(obj, event)


def _header(title: str, subtitle: str) -> QtWidgets.QWidget:
    w = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(w)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(6)

    t = QtWidgets.QLabel(title)
    t.setProperty("role", "title")
    s = QtWidgets.QLabel(subtitle)
    s.setProperty("role", "subtitle")
    s.setWordWrap(True)

    layout.addWidget(t)
    layout.addWidget(s)
    return w


class _AutoHeightStackedWidget(QtWidgets.QStackedWidget):
    """QStackedWidget whose sizeHint reflects the active page instead of the tallest page."""

    def sizeHint(self) -> QtCore.QSize:
        cur = self.currentWidget()
        return cur.sizeHint() if cur is not None else super().sizeHint()

    def minimumSizeHint(self) -> QtCore.QSize:
        cur = self.currentWidget()
        return cur.minimumSizeHint() if cur is not None else super().minimumSizeHint()


def _yolo_weight_configs() -> List[Any]:
    """Return trainable YOLO configs from MODEL_REGISTRY."""
    return yolo_registry_weight_configs(include_yoloe=False)


def _default_yolo_weight_from_registry() -> str:
    cfgs = _yolo_weight_configs()
    return str(cfgs[0].weight_file) if cfgs else "yolo11n-seg.pt"


def _compute_yolo_weight_name(
    task_text: str, size_text: str, *, family: str = "yolo11"
) -> str:
    return compute_weight_for_selectors(family=family, task=task_text, size=size_text)


def _try_select_registry_weight(weight_file: str, combo: QtWidgets.QComboBox) -> bool:
    """Select preset combo item matching weight_file. Returns True if matched."""
    target = str(weight_file or "").strip().lower()
    if not target:
        return False
    for i in range(combo.count()):
        wf = str(combo.itemData(i) or "").strip().lower()
        if wf == target:
            combo.setCurrentIndex(i)
            return True
    return False
