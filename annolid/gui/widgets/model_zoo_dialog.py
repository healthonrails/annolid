"""Non-modal Pretrained Model Zoo dialog for browsing, downloading, installing, and sharing models.

Groups curated and local models by behavioral paradigm so researchers can reuse
pretrained weights without retraining or fine-tune with fewer annotated frames.
"""

from __future__ import annotations

import contextlib
import html
from pathlib import Path
import threading
from typing import Any, Callable, Dict, List, Optional
import urllib.parse

from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import Qt, Signal

from annolid.domain.model_zoo import ModelZooStatus
from annolid.gui.qt_threads import configure_worker_thread_stack
from annolid.services.model_zoo import (
    DEFAULT_SHARED_DRIVE_FOLDER_URL,
    ModelDownloadResult,
    download_zoo_model,
    export_model_bundle,
    format_model_usage_commands,
    get_catalog_links,
    get_pretrained_models_dir,
    install_local_model,
    list_zoo_models,
    remove_local_model,
    resolve_preview_image_path,
)


def _open_external_url(url: str, parent: Optional[QtWidgets.QWidget] = None) -> bool:
    candidate = str(url or "").strip()
    parsed = urllib.parse.urlparse(candidate)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        if parent is not None:
            QtWidgets.QMessageBox.warning(
                parent,
                "Invalid URL",
                f"Cannot open unsupported URL: {candidate}",
            )
        return False
    return bool(QtGui.QDesktopServices.openUrl(QtCore.QUrl(candidate)))


def _open_local_folder(path: Path) -> bool:
    path.mkdir(parents=True, exist_ok=True)
    return bool(
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path.resolve())))
    )


_RETIRING_ZOO_WORKERS: List[QtCore.QThread] = []


class _ModelZooDownloadWorker(QtCore.QThread):
    """Background downloader for Model Zoo checkpoints with cooperative cancel."""

    progress = Signal(
        object, object, str
    )  # bytes_done, total_bytes (-1 if unknown), message
    succeeded = Signal(object)  # ModelDownloadResult
    failed = Signal(str)

    def __init__(
        self,
        entry_id: str,
        *,
        models_dir: Optional[Path] = None,
        force: bool = False,
        parent: Optional[QtCore.QObject] = None,
    ) -> None:
        super().__init__(parent)
        configure_worker_thread_stack(self)
        self._entry_id = str(entry_id)
        self._models_dir = models_dir
        self._force = bool(force)
        self._stop_event = threading.Event()

    def request_cancel(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        try:
            result: ModelDownloadResult = download_zoo_model(
                self._entry_id,
                models_dir=self._models_dir,
                force=self._force,
                stop_event=self._stop_event,
                progress_callback=self._emit_progress,
            )
            self.succeeded.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))

    def _emit_progress(
        self, bytes_done: int, total_bytes: int | None, message: str
    ) -> None:
        total = int(total_bytes) if total_bytes is not None else -1
        self.progress.emit(int(bytes_done), total, str(message))


class _ModelZooTaskWorker(QtCore.QThread):
    """Background worker for local checkpoint install and shareable bundle export."""

    succeeded = Signal(str, object)  # kind, result
    failed = Signal(str, str)  # kind, error

    def __init__(
        self,
        kind: str,
        fn: Callable[[], Any],
        *,
        parent: Optional[QtCore.QObject] = None,
    ) -> None:
        super().__init__(parent)
        configure_worker_thread_stack(self)
        self._kind = str(kind)
        self._fn = fn

    def run(self) -> None:
        try:
            self.succeeded.emit(self._kind, self._fn())
        except Exception as exc:
            self.failed.emit(self._kind, str(exc))


class _InstallOrExportModelDialog(QtWidgets.QDialog):
    """Metadata form for installing a local model or exporting a shareable Zoo bundle."""

    def __init__(
        self,
        *,
        mode: str = "install",
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._mode = "export" if mode == "export" else "install"
        if self._mode == "install":
            self.setWindowTitle(
                "Install Local Checkpoint into Pretrained Models Folder"
            )
        else:
            self.setWindowTitle("Export Shareable Model Zoo Bundle")
        self.setMinimumWidth(560)

        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()

        # Source checkpoint or run folder
        src_row = QtWidgets.QHBoxLayout()
        self.source_edit = QtWidgets.QLineEdit()
        self.source_edit.setPlaceholderText(
            "Select weight file (.pt/.pth/.onnx/...) or trained run folder"
        )
        src_row.addWidget(self.source_edit, 1)
        src_file_btn = QtWidgets.QPushButton("File…")
        src_file_btn.clicked.connect(self._browse_source_file)
        src_row.addWidget(src_file_btn)
        src_dir_btn = QtWidgets.QPushButton("Run Folder…")
        src_dir_btn.clicked.connect(self._browse_source_dir)
        src_row.addWidget(src_dir_btn)
        form.addRow("Trained checkpoint / run*:", src_row)

        self.output_edit: Optional[QtWidgets.QLineEdit] = None
        if self._mode == "export":
            out_row = QtWidgets.QHBoxLayout()
            self.output_edit = QtWidgets.QLineEdit()
            self.output_edit.setPlaceholderText(
                "Destination folder for model_card.json, README.md, and weights"
            )
            out_row.addWidget(self.output_edit, 1)
            out_btn = QtWidgets.QPushButton("Browse…")
            out_btn.clicked.connect(self._browse_output_dir)
            out_row.addWidget(out_btn)
            form.addRow("Output bundle folder*:", out_row)

        self.name_edit = QtWidgets.QLineEdit()
        self.name_edit.setPlaceholderText("e.g. Open-Field Mouse YOLO11s-seg (Lab A)")
        form.addRow("Display name:", self.name_edit)

        self.paradigm_combo = QtWidgets.QComboBox()
        self.paradigm_combo.setEditable(True)
        self.paradigm_combo.addItems(
            [
                "Open Field & Object Investigation",
                "Resident-Intruder & Multi-Animal Social Tracking",
                "Three-Chamber & Place Preference",
                "Elevated Plus Maze / Y-Maze",
                "Multi-Animal Body-Part Segmentation",
                "Sparse Body-Part & Keypoint Tracking",
                "Dense Multi-Animal & Small-Object Counting",
                "Thermal Imaging & Microscopy",
                "Custom Lab Paradigm",
            ]
        )
        form.addRow("Behavioral paradigm:", self.paradigm_combo)

        self.species_edit = QtWidgets.QLineEdit("mouse")
        self.species_edit.setPlaceholderText("Comma-separated, e.g. mouse, rat, fly")
        form.addRow("Species:", self.species_edit)

        self.camera_view_combo = QtWidgets.QComboBox()
        self.camera_view_combo.setEditable(True)
        self.camera_view_combo.addItems(
            ["top-down", "side-view", "multi-view", "microscopy", "any"]
        )
        form.addRow("Camera view:", self.camera_view_combo)

        self.classes_edit = QtWidgets.QLineEdit()
        self.classes_edit.setPlaceholderText(
            "Optional comma-separated classes (auto-read from data.yaml when blank)"
        )
        form.addRow("Classes / keypoints:", self.classes_edit)

        self.summary_edit = QtWidgets.QLineEdit()
        self.summary_edit.setPlaceholderText(
            "Short arena, lighting, and camera setup notes for reuse"
        )
        form.addRow("Summary:", self.summary_edit)

        preview_row = QtWidgets.QHBoxLayout()
        self.preview_edit = QtWidgets.QLineEdit()
        self.preview_edit.setPlaceholderText("Optional example frame (.png / .jpg)")
        preview_row.addWidget(self.preview_edit, 1)
        preview_btn = QtWidgets.QPushButton("Browse…")
        preview_btn.clicked.connect(self._browse_preview)
        preview_row.addWidget(preview_btn)
        form.addRow("Example image:", preview_row)

        self.copy_checkbox = QtWidgets.QCheckBox(
            "Copy weight file into destination folder"
            if self._mode == "install"
            else "Include binary weight file in exported bundle"
        )
        self.copy_checkbox.setChecked(True)
        form.addRow("", self.copy_checkbox)

        layout.addLayout(form)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel,
            parent=self,
        )
        ok_btn = buttons.button(QtWidgets.QDialogButtonBox.Ok)
        if ok_btn is not None:
            ok_btn.setText("Install" if self._mode == "install" else "Export Bundle")
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _browse_source_file(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Trained Model Checkpoint",
            "",
            "Model Checkpoints (*.pt *.pth *.onnx *.engine *.safetensors *.ckpt);;All Files (*)",
        )
        if path:
            self.source_edit.setText(path)

    def _browse_source_dir(self) -> None:
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Training Run Folder"
        )
        if path:
            self.source_edit.setText(path)

    def _browse_output_dir(self) -> None:
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Bundle Output Folder"
        )
        if path and self.output_edit is not None:
            self.output_edit.setText(path)

    def _browse_preview(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Example Preview Image",
            "",
            "Images (*.png *.jpg *.jpeg *.gif);;All Files (*)",
        )
        if path:
            self.preview_edit.setText(path)

    def _validate_and_accept(self) -> None:
        if not self.source_edit.text().strip():
            QtWidgets.QMessageBox.warning(
                self,
                "Missing checkpoint",
                "Please select a trained checkpoint file or run directory.",
            )
            return
        if self._mode == "export" and (
            self.output_edit is None or not self.output_edit.text().strip()
        ):
            QtWidgets.QMessageBox.warning(
                self,
                "Missing output folder",
                "Please select an output folder for the exported bundle.",
            )
            return
        self.accept()

    def values(self) -> Dict[str, object]:
        return {
            "source": self.source_edit.text().strip(),
            "output": (
                self.output_edit.text().strip() if self.output_edit is not None else ""
            ),
            "name": self.name_edit.text().strip() or None,
            "paradigm": self.paradigm_combo.currentText().strip()
            or "Custom Lab Paradigm",
            "species": self.species_edit.text().strip() or "mouse",
            "camera_view": self.camera_view_combo.currentText().strip() or "any",
            "classes": self.classes_edit.text().strip() or None,
            "summary": self.summary_edit.text().strip(),
            "preview_image": self.preview_edit.text().strip() or None,
            "copy_or_include": bool(self.copy_checkbox.isChecked()),
        }


class ModelZooDialog(QtWidgets.QDialog):
    """Interactive Pretrained Model Zoo browser organized by behavioral paradigm."""

    useModelRequested = Signal(str, str)  # weight_path, display_name
    runInferenceRequested = Signal(str)  # weight_path
    fineTuneRequested = Signal(str, str)  # weight_path, backend

    def __init__(
        self,
        *,
        models_dir: Optional[Path] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._models_dir = models_dir
        self._statuses: List[ModelZooStatus] = []
        self._status_by_id: Dict[str, ModelZooStatus] = {}
        self._download_worker: Optional[_ModelZooDownloadWorker] = None
        self._task_worker: Optional[_ModelZooTaskWorker] = None

        self.setWindowTitle("Annolid Pretrained Model Zoo")
        self.resize(1040, 680)
        self._build_ui()
        self.refresh_catalog()

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setSpacing(10)

        # Header + local pretrained models folder bar
        header_row = QtWidgets.QHBoxLayout()
        models_path = get_pretrained_models_dir(self._models_dir, create=False)
        self.folder_label = QtWidgets.QLabel(
            f"<b>Shared Pretrained Models Folder:</b> <code>{html.escape(str(models_path))}</code>"
        )
        self.folder_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        header_row.addWidget(self.folder_label, 1)

        self.open_folder_btn = QtWidgets.QPushButton("Open Folder")
        self.open_folder_btn.setToolTip(
            "Open the shared local pretrained models folder (~/.annolid/models)"
        )
        self.open_folder_btn.clicked.connect(self._on_open_folder)
        header_row.addWidget(self.open_folder_btn)

        self.install_local_btn = QtWidgets.QPushButton("Install Local Model…")
        self.install_local_btn.setToolTip(
            "Copy or link a trained checkpoint into the shared pretrained models folder"
        )
        self.install_local_btn.clicked.connect(self._on_install_local)
        header_row.addWidget(self.install_local_btn)

        self.export_bundle_btn = QtWidgets.QPushButton("Export Shareable Bundle…")
        self.export_bundle_btn.setToolTip(
            "Package a trained run with model_card.json, README.md, and SHA-256 for community sharing"
        )
        self.export_bundle_btn.clicked.connect(self._on_export_bundle)
        header_row.addWidget(self.export_bundle_btn)

        self.drive_folder_btn = QtWidgets.QPushButton("Shared Drive Zoo ↗")
        self.drive_folder_btn.setToolTip(
            "Open the official Annolid shared pretrained models folder on Google Drive"
        )
        self.drive_folder_btn.clicked.connect(self._on_open_shared_drive)
        header_row.addWidget(self.drive_folder_btn)
        root.addLayout(header_row)

        # Filter bar
        filter_row = QtWidgets.QHBoxLayout()
        self.search_edit = QtWidgets.QLineEdit()
        self.search_edit.setPlaceholderText(
            "Search paradigms, species, models, classes (e.g. open field, mouse, body parts, yolo)…"
        )
        self.search_edit.textChanged.connect(self._apply_filters)
        filter_row.addWidget(self.search_edit, 2)

        self.paradigm_combo = QtWidgets.QComboBox()
        self.paradigm_combo.currentIndexChanged.connect(self._apply_filters)
        filter_row.addWidget(self.paradigm_combo, 1)

        self.species_combo = QtWidgets.QComboBox()
        self.species_combo.currentIndexChanged.connect(self._apply_filters)
        filter_row.addWidget(self.species_combo, 1)

        self.installed_only_cb = QtWidgets.QCheckBox("Installed only")
        self.installed_only_cb.stateChanged.connect(lambda _s: self._apply_filters())
        filter_row.addWidget(self.installed_only_cb)

        self.refresh_btn = QtWidgets.QPushButton("Refresh")
        self.refresh_btn.clicked.connect(self.refresh_catalog)
        filter_row.addWidget(self.refresh_btn)
        root.addLayout(filter_row)

        # Main splitter: paradigm tree on left, model card on right
        splitter = QtWidgets.QSplitter(Qt.Horizontal)

        self.tree = QtWidgets.QTreeWidget()
        self.tree.setColumnCount(3)
        self.tree.setHeaderLabels(["Behavioral Paradigm / Model", "Status", "Backend"])
        self.tree.setAlternatingRowColors(True)
        self.tree.setRootIsDecorated(True)
        self.tree.currentItemChanged.connect(lambda *_: self._update_details())
        splitter.addWidget(self.tree)

        detail_scroll = QtWidgets.QScrollArea()
        detail_scroll.setWidgetResizable(True)
        detail_container = QtWidgets.QWidget()
        detail_layout = QtWidgets.QVBoxLayout(detail_container)
        detail_layout.setSpacing(10)

        self.title_label = QtWidgets.QLabel("Select a model to inspect details")
        self.title_label.setWordWrap(True)
        self.title_label.setStyleSheet("font-size: 14px; font-weight: bold;")
        detail_layout.addWidget(self.title_label)

        self.status_badge = QtWidgets.QLabel("")
        self.status_badge.setWordWrap(True)
        detail_layout.addWidget(self.status_badge)

        self.preview_label = QtWidgets.QLabel()
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setVisible(False)
        self.preview_label.setStyleSheet(
            "border: 1px solid palette(mid); border-radius: 4px; padding: 4px;"
        )
        detail_layout.addWidget(self.preview_label)

        self.meta_label = QtWidgets.QLabel("")
        self.meta_label.setWordWrap(True)
        self.meta_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        detail_layout.addWidget(self.meta_label)

        self.summary_label = QtWidgets.QLabel("")
        self.summary_label.setWordWrap(True)
        self.summary_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        detail_layout.addWidget(self.summary_label)

        self.finetune_label = QtWidgets.QLabel("")
        self.finetune_label.setWordWrap(True)
        self.finetune_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        detail_layout.addWidget(self.finetune_label)

        cmd_group = QtWidgets.QGroupBox(
            "CLI Commands (Download / Inference / Few-Shot Fine-Tuning)"
        )
        cmd_layout = QtWidgets.QVBoxLayout(cmd_group)
        self.commands_edit = QtWidgets.QPlainTextEdit()
        self.commands_edit.setReadOnly(True)
        self.commands_edit.setMaximumHeight(110)
        cmd_layout.addWidget(self.commands_edit)
        detail_layout.addWidget(cmd_group)

        # External links row
        links_row = QtWidgets.QHBoxLayout()
        self.open_dataset_btn = QtWidgets.QPushButton("Example Dataset ↗")
        self.open_dataset_btn.clicked.connect(self._on_open_dataset_link)
        self.open_dataset_btn.setVisible(False)
        links_row.addWidget(self.open_dataset_btn)

        self.open_demo_btn = QtWidgets.QPushButton("Video Demo ↗")
        self.open_demo_btn.clicked.connect(self._on_open_demo_link)
        self.open_demo_btn.setVisible(False)
        links_row.addWidget(self.open_demo_btn)

        self.open_source_btn = QtWidgets.QPushButton("Model Source / Weights Link ↗")
        self.open_source_btn.clicked.connect(self._on_open_source_link)
        self.open_source_btn.setVisible(False)
        links_row.addWidget(self.open_source_btn)
        links_row.addStretch()
        detail_layout.addLayout(links_row)

        detail_layout.addStretch()
        detail_scroll.setWidget(detail_container)
        splitter.addWidget(detail_scroll)
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 6)
        root.addWidget(splitter, 1)

        # Progress bar + status text
        progress_row = QtWidgets.QHBoxLayout()
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setVisible(False)
        progress_row.addWidget(self.progress_bar, 1)
        self.progress_status = QtWidgets.QLabel("")
        progress_row.addWidget(self.progress_status)
        root.addLayout(progress_row)

        # Bottom action buttons
        action_row = QtWidgets.QHBoxLayout()
        self.download_btn = QtWidgets.QPushButton("Download to Models Folder")
        self.download_btn.clicked.connect(self._on_download_clicked)
        action_row.addWidget(self.download_btn)

        self.cancel_download_btn = QtWidgets.QPushButton("Cancel Download")
        self.cancel_download_btn.setVisible(False)
        self.cancel_download_btn.clicked.connect(self._on_cancel_download)
        action_row.addWidget(self.cancel_download_btn)

        self.use_toolbar_btn = QtWidgets.QPushButton("Use in Toolbar")
        self.use_toolbar_btn.clicked.connect(self._on_use_in_toolbar)
        action_row.addWidget(self.use_toolbar_btn)

        self.run_inference_btn = QtWidgets.QPushButton("Run Inference…")
        self.run_inference_btn.clicked.connect(self._on_run_inference)
        action_row.addWidget(self.run_inference_btn)

        self.finetune_btn = QtWidgets.QPushButton("Fine-Tune…")
        self.finetune_btn.clicked.connect(self._on_fine_tune)
        action_row.addWidget(self.finetune_btn)

        self.remove_local_btn = QtWidgets.QPushButton("Remove Local Copy")
        self.remove_local_btn.clicked.connect(self._on_remove_local)
        action_row.addWidget(self.remove_local_btn)

        action_row.addStretch()
        close_btn = QtWidgets.QPushButton("Close")
        close_btn.clicked.connect(self.close)
        action_row.addWidget(close_btn)
        root.addLayout(action_row)

    def refresh_catalog(self, select_id: Optional[str] = None) -> None:
        prev_selected = select_id or self._selected_entry_id()
        self._statuses = list_zoo_models(models_dir=self._models_dir)
        self._status_by_id = {st.entry.id: st for st in self._statuses}

        paradigms = sorted(
            {st.entry.paradigm for st in self._statuses if st.entry.paradigm}
        )
        species = sorted({sp for st in self._statuses for sp in st.entry.species if sp})

        prev_paradigm = self.paradigm_combo.currentData()
        prev_species = self.species_combo.currentData()

        self.paradigm_combo.blockSignals(True)
        self.paradigm_combo.clear()
        self.paradigm_combo.addItem("All Paradigms", "")
        for p in paradigms:
            self.paradigm_combo.addItem(p, p)
        if prev_paradigm:
            idx = self.paradigm_combo.findData(prev_paradigm)
            if idx >= 0:
                self.paradigm_combo.setCurrentIndex(idx)
        self.paradigm_combo.blockSignals(False)

        self.species_combo.blockSignals(True)
        self.species_combo.clear()
        self.species_combo.addItem("All Species", "")
        for s in species:
            self.species_combo.addItem(s, s)
        if prev_species:
            idx = self.species_combo.findData(prev_species)
            if idx >= 0:
                self.species_combo.setCurrentIndex(idx)
        self.species_combo.blockSignals(False)

        self._apply_filters(select_id=prev_selected)

    def _apply_filters(self, select_id: Optional[str] = None) -> None:
        query = self.search_edit.text().strip().lower()
        paradigm = str(self.paradigm_combo.currentData() or "").strip().lower()
        species = str(self.species_combo.currentData() or "").strip().lower()
        installed_only = bool(self.installed_only_cb.isChecked())
        target_id = select_id or self._selected_entry_id()

        self.tree.clear()
        groups: Dict[str, QtWidgets.QTreeWidgetItem] = {}
        selected_item: Optional[QtWidgets.QTreeWidgetItem] = None
        first_leaf: Optional[QtWidgets.QTreeWidgetItem] = None

        for st in self._statuses:
            e = st.entry
            if installed_only and not st.installed:
                continue
            if query and query not in e.searchable_text:
                continue
            if paradigm and paradigm not in e.paradigm.lower():
                continue
            if species and not any(species == sp.lower() for sp in e.species):
                continue

            parent_item = groups.get(e.paradigm)
            if parent_item is None:
                parent_item = QtWidgets.QTreeWidgetItem([e.paradigm, "", ""])
                parent_item.setFlags(parent_item.flags() & ~Qt.ItemIsSelectable)
                font = parent_item.font(0)
                font.setBold(True)
                parent_item.setFont(0, font)
                self.tree.addTopLevelItem(parent_item)
                groups[e.paradigm] = parent_item

            status_text = (
                f"Installed ({st.total_size_mb:.1f} MB)"
                if st.installed
                else "Downloadable"
            )
            leaf = QtWidgets.QTreeWidgetItem([e.name, status_text, e.backend])
            leaf.setData(0, Qt.UserRole, e.id)
            parent_item.addChild(leaf)
            if first_leaf is None:
                first_leaf = leaf
            if target_id and e.id == target_id:
                selected_item = leaf

        self.tree.expandAll()
        self.tree.resizeColumnToContents(0)
        self.tree.resizeColumnToContents(1)
        if selected_item is not None:
            self.tree.setCurrentItem(selected_item)
        elif first_leaf is not None:
            self.tree.setCurrentItem(first_leaf)
        self._update_details()

    def _selected_entry_id(self) -> Optional[str]:
        item = self.tree.currentItem()
        if item is None:
            return None
        entry_id = item.data(0, Qt.UserRole)
        return str(entry_id) if entry_id else None

    def _current_status(self) -> Optional[ModelZooStatus]:
        entry_id = self._selected_entry_id()
        if not entry_id:
            return None
        return self._status_by_id.get(entry_id)

    def _update_details(self) -> None:
        st = self._current_status()
        downloading = (
            self._download_worker is not None and self._download_worker.isRunning()
        )
        if st is None:
            self.title_label.setText("No matching pretrained models")
            self.status_badge.setText("")
            self.preview_label.setVisible(False)
            self.meta_label.setText("")
            self.summary_label.setText("")
            self.finetune_label.setText("")
            self.commands_edit.setPlainText("")
            for btn in (
                self.download_btn,
                self.use_toolbar_btn,
                self.run_inference_btn,
                self.finetune_btn,
                self.remove_local_btn,
            ):
                btn.setEnabled(False)
            self.open_dataset_btn.setVisible(False)
            self.open_demo_btn.setVisible(False)
            self.open_source_btn.setVisible(False)
            return

        e = st.entry
        self.title_label.setText(e.name)
        if st.installed:
            self.status_badge.setText(
                f"<b>Status:</b> Installed ({st.total_size_mb:.1f} MB) — "
                f"<code>{html.escape(str(st.primary_weight_path))}</code>"
            )
        else:
            self.status_badge.setText(
                f"<b>Status:</b> {html.escape(str(st.location_hint))}"
            )

        preview_path = resolve_preview_image_path(e)
        if preview_path is not None:
            pix = QtGui.QPixmap(str(preview_path))
            if not pix.isNull():
                scaled = pix.scaled(
                    420, 220, Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
                self.preview_label.setPixmap(scaled)
                self.preview_label.setVisible(True)
            else:
                self.preview_label.setVisible(False)
        else:
            self.preview_label.setVisible(False)

        classes_text = html.escape(", ".join(e.classes)) if e.classes else "—"
        species_text = html.escape(", ".join(e.species)) if e.species else "—"
        meta_lines = [
            f"<b>ID:</b> <code>{html.escape(str(e.id))}</code> &nbsp;|&nbsp; "
            f"<b>Origin:</b> {html.escape(str(e.origin))}",
            f"<b>Paradigm:</b> {html.escape(str(e.paradigm))}",
            f"<b>Species:</b> {species_text} &nbsp;|&nbsp; "
            f"<b>Camera:</b> {html.escape(str(e.camera_view))}",
            f"<b>Task:</b> {html.escape(str(e.task))} &nbsp;|&nbsp; "
            f"<b>Backend:</b> {html.escape(str(e.backend))} &nbsp;|&nbsp; "
            f"<b>Mode:</b> {html.escape(str(e.training_mode))}",
            f"<b>Classes / Keypoints:</b> {classes_text}",
        ]
        if e.recommended_imgsz:
            meta_lines.append(
                f"<b>Recommended Image Size:</b> {int(e.recommended_imgsz)}px"
            )
        if e.license:
            meta_lines.append(f"<b>License:</b> {html.escape(str(e.license))}")
        self.meta_label.setText("<br>".join(meta_lines))

        self.summary_label.setText(
            f"<b>Description:</b> {html.escape(str(e.summary))}" if e.summary else ""
        )
        self.finetune_label.setText(
            f"<b>Usage & Few-Shot Fine-Tuning:</b> {html.escape(str(e.fine_tune_guide))}"
            if e.fine_tune_guide
            else ""
        )

        cmds = format_model_usage_commands(st)
        self.commands_edit.setPlainText(
            "\n".join(f"# {k}\n{v}" for k, v in cmds.items())
        )

        has_downloadable = bool(
            e.artifacts
            and any(art.url or art.source_type == "ultralytics" for art in e.artifacts)
        )
        self.download_btn.setEnabled((not downloading) and has_downloadable)
        self.download_btn.setText(
            "Re-Download" if st.installed else "Download to Models Folder"
        )
        self.use_toolbar_btn.setEnabled(
            st.installed and st.primary_weight_path is not None
        )
        self.run_inference_btn.setEnabled(
            st.installed and st.primary_weight_path is not None
        )
        self.finetune_btn.setEnabled(
            e.backend in {"yolo", "detectron2", "dino_kpseg", "fastpose"}
            and (st.installed or e.backend == "yolo")
        )

        # Removable only if inside local models_dir
        models_root = get_pretrained_models_dir(self._models_dir, create=False)
        removable = False
        if st.installed and models_root.is_dir():
            resolved_root = models_root.resolve()
            if (resolved_root / e.id).is_dir():
                removable = True
            elif e.origin == "local_dropin" and st.primary_weight_path is not None:
                try:
                    st.primary_weight_path.resolve().relative_to(resolved_root)
                    removable = True
                except ValueError:
                    removable = False
        self.remove_local_btn.setEnabled((not downloading) and removable)

        self.open_dataset_btn.setVisible(bool(e.dataset_url))
        self.open_demo_btn.setVisible(bool(e.video_demo_url))
        primary_url = (
            e.artifacts[0].url if e.artifacts and e.artifacts[0].url else e.folder_url
        )
        self.open_source_btn.setVisible(bool(primary_url))

    def _on_open_folder(self) -> None:
        _open_local_folder(get_pretrained_models_dir(self._models_dir, create=True))

    def _on_open_shared_drive(self) -> None:
        links = get_catalog_links()
        _open_external_url(
            links.get("shared_drive_folder", DEFAULT_SHARED_DRIVE_FOLDER_URL),
            parent=self,
        )

    def _on_open_dataset_link(self) -> None:
        st = self._current_status()
        if st and st.entry.dataset_url:
            _open_external_url(st.entry.dataset_url, parent=self)

    def _on_open_demo_link(self) -> None:
        st = self._current_status()
        if st and st.entry.video_demo_url:
            _open_external_url(st.entry.video_demo_url, parent=self)

    def _on_open_source_link(self) -> None:
        st = self._current_status()
        if not st:
            return
        url = (
            st.entry.artifacts[0].url
            if st.entry.artifacts and st.entry.artifacts[0].url
            else st.entry.folder_url
        )
        if url:
            _open_external_url(url, parent=self)

    def _on_download_clicked(self) -> None:
        st = self._current_status()
        if st is None:
            return
        if self._download_worker is not None and self._download_worker.isRunning():
            return

        worker = _ModelZooDownloadWorker(
            st.entry.id,
            models_dir=self._models_dir,
            force=st.installed,
            parent=self,
        )
        self._download_worker = worker
        worker.progress.connect(self._on_download_progress)
        worker.succeeded.connect(self._on_download_succeeded)
        worker.failed.connect(self._on_download_failed)
        worker.finished.connect(self._on_download_finished)

        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(True)
        self.progress_status.setText(f"Downloading {st.entry.name}…")
        self.cancel_download_btn.setVisible(True)
        self.download_btn.setEnabled(False)
        worker.start()

    def _on_cancel_download(self) -> None:
        if self._download_worker is not None and self._download_worker.isRunning():
            self.progress_status.setText("Cancelling download…")
            self._download_worker.request_cancel()

    def _on_download_progress(
        self, bytes_done: object, total_bytes: object, message: str
    ) -> None:
        done_int = int(bytes_done or 0)
        total_int = int(total_bytes if total_bytes is not None else -1)
        if total_int > 0:
            self.progress_bar.setRange(0, 100)
            pct = max(0, min(100, int((done_int * 100) / total_int)))
            self.progress_bar.setValue(pct)
            done_mb = done_int / (1024.0 * 1024.0)
            tot_mb = total_int / (1024.0 * 1024.0)
            self.progress_status.setText(f"{message} ({done_mb:.1f} / {tot_mb:.1f} MB)")
        else:
            self.progress_bar.setRange(0, 0)
            self.progress_status.setText(message)

    def _on_download_succeeded(self, result: object) -> None:
        res = result if isinstance(result, ModelDownloadResult) else None
        if res is not None:
            self.progress_status.setText(f"Ready: {res.entry_id} -> {res.target_dir}")
            self.refresh_catalog(select_id=res.entry_id)
        else:
            self.refresh_catalog()

    def _on_download_failed(self, error_text: str) -> None:
        self.progress_status.setText(f"Download failed: {error_text}")
        QtWidgets.QMessageBox.warning(
            self,
            "Model Download Failed",
            f"Could not download pretrained weights:\n\n{error_text}",
        )

    def _on_download_finished(self) -> None:
        self.progress_bar.setVisible(False)
        self.cancel_download_btn.setVisible(False)
        self._download_worker = None
        self._update_details()

    def _start_background_task(
        self, kind: str, status_text: str, fn: Callable[[], Any]
    ) -> None:
        if self._task_worker is not None and self._task_worker.isRunning():
            QtWidgets.QMessageBox.information(
                self,
                "Operation In Progress",
                "Another install or export operation is currently running.",
            )
            return
        worker = _ModelZooTaskWorker(kind, fn, parent=self)
        self._task_worker = worker
        worker.succeeded.connect(self._on_task_succeeded)
        worker.failed.connect(self._on_task_failed)
        worker.finished.connect(self._on_task_finished)
        self.install_local_btn.setEnabled(False)
        self.export_bundle_btn.setEnabled(False)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(True)
        self.progress_status.setText(status_text)
        worker.start()

    def _on_task_succeeded(self, kind: str, result: object) -> None:
        if kind == "install" and isinstance(result, ModelZooStatus):
            self.progress_status.setText(
                f"Installed '{result.entry.name}' to {result.primary_weight_path}"
            )
            self.refresh_catalog(select_id=result.entry.id)
        elif kind == "export" and isinstance(result, dict):
            self.progress_status.setText(
                f"Exported bundle '{result.get('entry_id', '')}' to {result.get('bundle_dir', '')}"
            )
            QtWidgets.QMessageBox.information(
                self,
                "Model Zoo Bundle Exported",
                f"Exported shareable bundle '{result['entry_id']}' to:\n{result['bundle_dir']}\n\n"
                f"Share this folder via Google Drive, Hugging Face, Zenodo, or GitHub Releases.",
            )

    def _on_task_failed(self, kind: str, error_text: str) -> None:
        if kind == "install":
            self.progress_status.setText(f"Install failed: {error_text}")
            QtWidgets.QMessageBox.warning(
                self, "Install Failed", f"Could not install model:\n\n{error_text}"
            )
        else:
            self.progress_status.setText(f"Export failed: {error_text}")
            QtWidgets.QMessageBox.warning(
                self,
                "Export Failed",
                f"Could not export Model Zoo bundle:\n\n{error_text}",
            )

    def _on_task_finished(self) -> None:
        self.install_local_btn.setEnabled(True)
        self.export_bundle_btn.setEnabled(True)
        if self._download_worker is None or not self._download_worker.isRunning():
            self.progress_bar.setVisible(False)
        self._task_worker = None

    def _on_install_local(self) -> None:
        dlg = _InstallOrExportModelDialog(mode="install", parent=self)
        if not dlg.exec_():
            return
        vals = dlg.values()
        models_dir = self._models_dir
        self._start_background_task(
            "install",
            "Installing local checkpoint into pretrained models folder…",
            lambda: install_local_model(
                str(vals["source"]),
                name=vals["name"],  # type: ignore[arg-type]
                paradigm=str(vals["paradigm"]),
                species=str(vals["species"]),
                camera_view=str(vals["camera_view"]),
                classes=vals["classes"],  # type: ignore[arg-type]
                summary=str(vals["summary"]),
                preview_image=vals["preview_image"],  # type: ignore[arg-type]
                copy=bool(vals["copy_or_include"]),
                models_dir=models_dir,
            ),
        )

    def _on_export_bundle(self) -> None:
        dlg = _InstallOrExportModelDialog(mode="export", parent=self)
        if not dlg.exec_():
            return
        vals = dlg.values()
        self._start_background_task(
            "export",
            "Exporting shareable Model Zoo bundle…",
            lambda: export_model_bundle(
                str(vals["source"]),
                str(vals["output"]),
                name=vals["name"],  # type: ignore[arg-type]
                paradigm=str(vals["paradigm"]),
                species=str(vals["species"]),
                camera_view=str(vals["camera_view"]),
                classes=vals["classes"],  # type: ignore[arg-type]
                summary=str(vals["summary"]),
                preview_image=vals["preview_image"],  # type: ignore[arg-type]
                include_weights=bool(vals["copy_or_include"]),
            ),
        )

    def _on_use_in_toolbar(self) -> None:
        st = self._current_status()
        if st is None or st.primary_weight_path is None:
            return
        self.useModelRequested.emit(str(st.primary_weight_path), st.entry.name)

    def _on_run_inference(self) -> None:
        st = self._current_status()
        if st is None or st.primary_weight_path is None:
            return
        self.runInferenceRequested.emit(str(st.primary_weight_path))

    def _on_fine_tune(self) -> None:
        st = self._current_status()
        if st is None:
            return
        weight_ref = (
            str(st.primary_weight_path)
            if st.primary_weight_path is not None
            else (st.entry.artifacts[0].file_name if st.entry.artifacts else "")
        )
        self.fineTuneRequested.emit(weight_ref, st.entry.backend)

    def _on_remove_local(self) -> None:
        st = self._current_status()
        if st is None:
            return
        reply = QtWidgets.QMessageBox.question(
            self,
            "Remove Local Model",
            f"Delete local files for '{st.entry.name}' from the pretrained models folder?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
        )
        if reply != QtWidgets.QMessageBox.Yes:
            return
        try:
            remove_local_model(st.entry.id, models_dir=self._models_dir)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Remove Failed", str(exc))
            return
        self.progress_status.setText(f"Removed local copy of '{st.entry.id}'.")
        self.refresh_catalog()

    def _retire_running_worker(self, worker: Optional[QtCore.QThread]) -> None:
        if worker is None or not worker.isRunning():
            return
        worker.setParent(None)
        _RETIRING_ZOO_WORKERS.append(worker)

        def _drop(w: QtCore.QThread = worker) -> None:
            with contextlib.suppress(ValueError):
                _RETIRING_ZOO_WORKERS.remove(w)
            with contextlib.suppress(Exception):
                w.deleteLater()

        with contextlib.suppress(Exception):
            worker.finished.connect(_drop)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        dl = self._download_worker
        self._download_worker = None
        if dl is not None:
            for sig, slot in (
                (dl.progress, self._on_download_progress),
                (dl.succeeded, self._on_download_succeeded),
                (dl.failed, self._on_download_failed),
                (dl.finished, self._on_download_finished),
            ):
                with contextlib.suppress(Exception):
                    sig.disconnect(slot)
            if dl.isRunning():
                dl.request_cancel()
                if not dl.wait(1500):
                    self._retire_running_worker(dl)
        task = self._task_worker
        self._task_worker = None
        if task is not None:
            for sig, slot in (
                (task.succeeded, self._on_task_succeeded),
                (task.failed, self._on_task_failed),
                (task.finished, self._on_task_finished),
            ):
                with contextlib.suppress(Exception):
                    sig.disconnect(slot)
            if task.isRunning():
                if not task.wait(1500):
                    self._retire_running_worker(task)
        super().closeEvent(event)
