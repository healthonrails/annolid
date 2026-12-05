"""Zero-Copy Blinded Scoring Manager dialog for ARRIVE-compliant behavioral annotation."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from qtpy import QtCore, QtWidgets

from annolid.services.blinding import (
    BlindingError,
    create_blinding_session,
    load_blinding_manifest,
    record_blinding_audit_event,
    resolve_blinded_media_path,
    summarize_blinding_status,
    unblind_to_cohort_metadata_csv,
)

__all__ = ["BlindingManagerDialog"]


class BlindingManagerDialog(QtWidgets.QDialog):
    """GUI dialog for creating zero-copy blinded manifests, reviewing blinded queues, and unblinding."""

    openBlindedVideoRequested = QtCore.Signal(
        str, str
    )  # (actual_media_path, blind_alias)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Blinded Scoring Manager (Zero-Copy ARRIVE Workflow)")
        self.resize(780, 560)
        self._manifest_path: Optional[Path] = None
        self._key_path: Optional[Path] = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        self.tabs = QtWidgets.QTabWidget(self)
        self.tabs.addTab(self._build_setup_tab(), "1. Create & Unblind Study (PI)")
        self.tabs.addTab(self._build_queue_tab(), "2. Blinded Review Queue (Annotator)")
        root.addWidget(self.tabs, 1)

        self.status_label = QtWidgets.QLabel(
            "Zero-copy blinding masks filenames and group labels in the GUI without duplicating raw videos.",
            self,
        )
        self.status_label.setWordWrap(True)
        root.addWidget(self.status_label)

    def _build_setup_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget(self)
        lay = QtWidgets.QVBoxLayout(page)

        self.videos_list = QtWidgets.QListWidget(page)
        self.videos_list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        lay.addWidget(QtWidgets.QLabel("Source Videos / Sessions to Blind:"))
        lay.addWidget(self.videos_list, 1)

        vid_btns = QtWidgets.QHBoxLayout()
        add_btn = QtWidgets.QPushButton("Add Videos…", page)
        add_btn.clicked.connect(self._add_videos)
        rem_btn = QtWidgets.QPushButton("Remove Selected", page)
        rem_btn.clicked.connect(self._remove_selected_videos)
        clear_btn = QtWidgets.QPushButton("Clear", page)
        clear_btn.clicked.connect(self.videos_list.clear)
        vid_btns.addWidget(add_btn)
        vid_btns.addWidget(rem_btn)
        vid_btns.addWidget(clear_btn)
        vid_btns.addStretch(1)
        lay.addLayout(vid_btns)

        form = QtWidgets.QFormLayout()
        meta_row = QtWidgets.QHBoxLayout()
        self.meta_csv_edit = QtWidgets.QLineEdit(page)
        self.meta_csv_edit.setPlaceholderText(
            "Optional metadata CSV (filename, group, subject, sex)"
        )
        meta_btn = QtWidgets.QPushButton("Browse…", page)
        meta_btn.clicked.connect(self._browse_metadata_csv)
        meta_row.addWidget(self.meta_csv_edit, 1)
        meta_row.addWidget(meta_btn)
        form.addRow("Experimental Metadata CSV:", meta_row)

        out_row = QtWidgets.QHBoxLayout()
        self.out_dir_edit = QtWidgets.QLineEdit(page)
        self.out_dir_edit.setPlaceholderText(
            "Output directory for blinding_manifest.json & blinding_key.json"
        )
        out_btn = QtWidgets.QPushButton("Browse…", page)
        out_btn.clicked.connect(self._browse_output_dir)
        out_row.addWidget(self.out_dir_edit, 1)
        out_row.addWidget(out_btn)
        form.addRow("Blinded Study Folder:", out_row)

        opts_row = QtWidgets.QHBoxLayout()
        self.prefix_edit = QtWidgets.QLineEdit("blind", page)
        self.seed_spin = QtWidgets.QSpinBox(page)
        self.seed_spin.setRange(0, 999999999)
        self.seed_spin.setSpecialValueText("Random")
        self.seed_spin.setValue(0)
        opts_row.addWidget(QtWidgets.QLabel("Alias prefix:"))
        opts_row.addWidget(self.prefix_edit)
        opts_row.addSpacing(12)
        opts_row.addWidget(QtWidgets.QLabel("Shuffle seed:"))
        opts_row.addWidget(self.seed_spin)
        opts_row.addStretch(1)
        form.addRow("Options:", opts_row)
        lay.addLayout(form)

        act_row = QtWidgets.QHBoxLayout()
        self.create_btn = QtWidgets.QPushButton("Create Zero-Copy Blinded Study", page)
        self.create_btn.clicked.connect(self._create_study)
        self.unblind_btn = QtWidgets.QPushButton(
            "Unblind Key → Cohort Metadata CSV…", page
        )
        self.unblind_btn.clicked.connect(self._export_unblinded_csv)
        act_row.addWidget(self.create_btn)
        act_row.addWidget(self.unblind_btn)
        act_row.addStretch(1)
        lay.addLayout(act_row)
        return page

    def _build_queue_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget(self)
        lay = QtWidgets.QVBoxLayout(page)

        top = QtWidgets.QGridLayout()
        self.manifest_edit = QtWidgets.QLineEdit(page)
        self.manifest_edit.setPlaceholderText("Path to blinding_manifest.json")
        m_btn = QtWidgets.QPushButton("Manifest…", page)
        m_btn.clicked.connect(self._browse_manifest)

        self.key_edit = QtWidgets.QLineEdit(page)
        self.key_edit.setEchoMode(QtWidgets.QLineEdit.PasswordEchoOnEdit)
        self.key_edit.setPlaceholderText(
            "Path to blinding_key.json (used internally to resolve video paths without showing filenames)"
        )
        k_btn = QtWidgets.QPushButton("Key…", page)
        k_btn.clicked.connect(self._browse_key)

        self.annotator_edit = QtWidgets.QLineEdit(page)
        self.annotator_edit.setPlaceholderText(
            "Annotator initials / ID (logged to audit trail)"
        )

        top.addWidget(QtWidgets.QLabel("Manifest:"), 0, 0)
        top.addWidget(self.manifest_edit, 0, 1)
        top.addWidget(m_btn, 0, 2)
        top.addWidget(QtWidgets.QLabel("Private Key:"), 1, 0)
        top.addWidget(self.key_edit, 1, 1)
        top.addWidget(k_btn, 1, 2)
        top.addWidget(QtWidgets.QLabel("Annotator:"), 2, 0)
        top.addWidget(self.annotator_edit, 2, 1, 1, 2)
        lay.addLayout(top)

        self.queue_table = QtWidgets.QTableWidget(0, 4, page)
        self.queue_table.setHorizontalHeaderLabels(
            ["Blinded Alias", "Token", "Status", "Notes"]
        )
        self.queue_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.queue_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.queue_table.horizontalHeader().setStretchLastSection(True)
        self.queue_table.cellDoubleClicked.connect(self._open_selected_blinded_row)
        lay.addWidget(self.queue_table, 1)

        q_btns = QtWidgets.QHBoxLayout()
        load_btn = QtWidgets.QPushButton("Load Queue", page)
        load_btn.clicked.connect(self.refresh_queue)
        open_btn = QtWidgets.QPushButton("Open Selected (Blinded)", page)
        open_btn.clicked.connect(self._open_selected_blinded_row)
        done_btn = QtWidgets.QPushButton("Mark Completed", page)
        done_btn.clicked.connect(lambda: self._mark_selected_status("completed"))
        q_btns.addWidget(load_btn)
        q_btns.addWidget(open_btn)
        q_btns.addWidget(done_btn)
        q_btns.addStretch(1)
        lay.addLayout(q_btns)
        return page

    def _add_videos(self) -> None:
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            "Select Videos to Blind",
            str(Path.cwd()),
            "Videos (*.mp4 *.avi *.mov *.mkv *.webm *.m4v);;All Files (*)",
        )
        existing = {
            self.videos_list.item(i).text() for i in range(self.videos_list.count())
        }
        for f in files:
            if f not in existing:
                self.videos_list.addItem(f)

    def _remove_selected_videos(self) -> None:
        for item in self.videos_list.selectedItems():
            self.videos_list.takeItem(self.videos_list.row(item))

    def _browse_metadata_csv(self) -> None:
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Experimental Metadata CSV",
            str(Path.cwd()),
            "CSV Files (*.csv)",
        )
        if chosen:
            self.meta_csv_edit.setText(chosen)

    def _browse_output_dir(self) -> None:
        chosen = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Output Folder for Blinded Study", str(Path.cwd())
        )
        if chosen:
            self.out_dir_edit.setText(chosen)

    def _browse_manifest(self) -> None:
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select Blinding Manifest", str(Path.cwd()), "JSON Files (*.json)"
        )
        if chosen:
            self.manifest_edit.setText(chosen)
            sibling_key = Path(chosen).parent / "blinding_key.json"
            if sibling_key.is_file() and not self.key_edit.text().strip():
                self.key_edit.setText(str(sibling_key))
            self.refresh_queue()

    def _browse_key(self) -> None:
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select Blinding Key", str(Path.cwd()), "JSON Files (*.json)"
        )
        if chosen:
            self.key_edit.setText(chosen)

    def _create_study(self) -> None:
        paths: List[str] = [
            self.videos_list.item(i).text() for i in range(self.videos_list.count())
        ]
        out_dir = self.out_dir_edit.text().strip()
        if not paths or not out_dir:
            QtWidgets.QMessageBox.warning(
                self,
                "Missing Inputs",
                "Add at least one video and choose an output folder.",
            )
            return
        seed_val = int(self.seed_spin.value())
        try:
            bundle = create_blinding_session(
                paths,
                output_dir=out_dir,
                metadata_csv=self.meta_csv_edit.text().strip() or None,
                seed=seed_val if seed_val > 0 else None,
                prefix=self.prefix_edit.text().strip() or "blind",
            )
        except (BlindingError, FileNotFoundError, OSError) as exc:
            QtWidgets.QMessageBox.warning(self, "Blinding Failed", str(exc))
            return

        self._manifest_path = bundle.manifest_path
        self._key_path = bundle.key_path
        self.manifest_edit.setText(str(bundle.manifest_path))
        self.key_edit.setText(str(bundle.key_path))
        self.refresh_queue()
        self.tabs.setCurrentIndex(1)
        self.status_label.setText(
            f"Created blinded study ({bundle.session_count} sessions, seed={bundle.seed}). "
            f"Store {bundle.key_path.name} separately from annotators."
        )

    def _export_unblinded_csv(self) -> None:
        key_str = self.key_edit.text().strip()
        if not key_str:
            key_str, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Select Blinding Key JSON", str(Path.cwd()), "JSON Files (*.json)"
            )
        if not key_str:
            return
        out_csv, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Unblinded Cohort Metadata CSV",
            str(Path(key_str).parent / "unblinded_cohort_metadata.csv"),
            "CSV Files (*.csv)",
        )
        if not out_csv:
            return
        try:
            dst = unblind_to_cohort_metadata_csv(key_str, output_csv=out_csv)
            self.status_label.setText(
                f"Exported unblinded Cohort Metadata CSV to {dst}"
            )
        except (BlindingError, FileNotFoundError, OSError) as exc:
            QtWidgets.QMessageBox.warning(self, "Unblind Failed", str(exc))

    def refresh_queue(self) -> None:
        m_str = self.manifest_edit.text().strip()
        if not m_str:
            return
        try:
            data = load_blinding_manifest(m_str)
            summary = summarize_blinding_status(m_str)
        except (BlindingError, FileNotFoundError, OSError) as exc:
            self.status_label.setText(f"Could not load manifest: {exc}")
            return
        self._manifest_path = Path(m_str).expanduser().resolve()
        sessions = list(data.get("sessions") or [])
        self.queue_table.setRowCount(len(sessions))
        for row_idx, s in enumerate(sessions):
            vals = [
                str(s.get("alias", "")),
                str(s.get("token", "")),
                str(s.get("status", "pending")),
                str(s.get("notes", "")),
            ]
            for col_idx, txt in enumerate(vals):
                self.queue_table.setItem(
                    row_idx, col_idx, QtWidgets.QTableWidgetItem(txt)
                )
        counts = summary["status_counts"]
        self.status_label.setText(
            f"Blinded queue loaded: {summary['total_sessions']} sessions "
            f"({counts.get('completed', 0)} completed, {counts.get('pending', 0)} pending)."
        )

    def _selected_alias(self) -> Optional[str]:
        row = self.queue_table.currentRow()
        if row < 0:
            return None
        item = self.queue_table.item(row, 0)
        return item.text().strip() if item is not None else None

    def _open_selected_blinded_row(self, *_args: object) -> None:
        alias = self._selected_alias()
        key_str = self.key_edit.text().strip()
        if not alias:
            return
        if not key_str:
            QtWidgets.QMessageBox.warning(
                self,
                "Missing Key",
                "Specify blinding_key.json to resolve the local video path.",
            )
            return
        try:
            media_path = resolve_blinded_media_path(alias, key_str)
            if self._manifest_path is not None:
                record_blinding_audit_event(
                    self._manifest_path,
                    alias=alias,
                    action="opened",
                    annotator=self.annotator_edit.text().strip(),
                    mark_status="in_progress",
                )
                self.refresh_queue()
            self.openBlindedVideoRequested.emit(str(media_path), alias)
            self.status_label.setText(
                f"Opened blinded session '{alias}' (filename masked)."
            )
        except (BlindingError, KeyError, FileNotFoundError, OSError) as exc:
            QtWidgets.QMessageBox.warning(
                self, "Could Not Open Blinded Session", str(exc)
            )

    def _mark_selected_status(self, status: str) -> None:
        alias = self._selected_alias()
        if not alias or self._manifest_path is None:
            return
        try:
            record_blinding_audit_event(
                self._manifest_path,
                alias=alias,
                action=f"status_{status}",
                annotator=self.annotator_edit.text().strip(),
                mark_status=status,
            )
            self.refresh_queue()
        except (BlindingError, KeyError, FileNotFoundError, OSError) as exc:
            QtWidgets.QMessageBox.warning(self, "Audit Update Failed", str(exc))
