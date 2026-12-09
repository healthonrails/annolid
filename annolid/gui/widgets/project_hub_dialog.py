"""Project & Workflow Hub dialog for inspecting, managing, and navigating Annolid projects."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.widgets.dashboard import (
    DashboardWidget,
    RecentProject,
    _parse_iso_datetime,
)
from annolid.services.project_workspace import PROJECT_CONFIG_FILENAME
from annolid.services.study_manager import (
    BatchStudyManifest,
    StudySessionRow,
    discover_study_sessions,
    filter_study_sessions,
    list_assay_recipes,
    list_workspace_profiles,
    load_study_manifest,
    refresh_study_status,
    run_study_batch,
    save_study_manifest,
)


class _StudyBatchWorker(QtCore.QObject):
    progressChanged = QtCore.Signal(int, int, str)
    batchCompleted = QtCore.Signal(object)
    errorOccurred = QtCore.Signal(str)
    finished = QtCore.Signal()

    def __init__(
        self,
        manifest_path: Path,
        session_runner: Callable[[StudySessionRow], Any],
        *,
        retry_failed: bool = False,
    ) -> None:
        super().__init__()
        self._manifest_path = manifest_path
        self._session_runner = session_runner
        self._retry_failed = bool(retry_failed)

    @QtCore.Slot()
    def run(self) -> None:
        try:
            manifest = load_study_manifest(self._manifest_path)
            total = max(1, len(manifest.sessions))
            done = 0

            def _wrapped(row: StudySessionRow):
                nonlocal done
                res = self._session_runner(row)
                done += 1
                self.progressChanged.emit(done, total, f"Processed {row.session_id}")
                return res

            updated = run_study_batch(
                self._manifest_path,
                session_runner=_wrapped,
                resume=True,
                retry_failed=self._retry_failed,
            )
            self.batchCompleted.emit(updated)
        except Exception as exc:
            self.errorOccurred.emit(str(exc))
        finally:
            self.finished.emit()


class ProjectHubDialog(QtWidgets.QDialog):
    """Unified dialog showing active project metadata, live workflow progress, and quick actions."""

    newProjectRequested = QtCore.Signal()
    openProjectRequested = QtCore.Signal(str)  # empty string means prompt picker
    closeProjectRequested = QtCore.Signal()
    exportProjectRequested = QtCore.Signal()
    addVideosRequested = QtCore.Signal()
    editSchemaRequested = QtCore.Signal()
    auditAnnotationsRequested = QtCore.Signal()
    openVideoRequested = QtCore.Signal(str)
    workflowStepRequested = QtCore.Signal(str)
    workspaceProfileSelected = QtCore.Signal(str)
    assayRecipeSelected = QtCore.Signal(str)

    def __init__(
        self,
        *,
        project_controller: Any = None,
        recent_projects_getter: Optional[Callable[[], List[Dict[str, str]]]] = None,
        recent_files_getter: Optional[Callable[[], List[str]]] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._project_controller = project_controller
        self._recent_projects_getter = recent_projects_getter
        self._recent_files_getter = recent_files_getter
        self._study_manifest: Optional[BatchStudyManifest] = None
        self._study_manifest_path: Optional[Path] = None
        self._batch_thread: Optional[QtCore.QThread] = None
        self._batch_worker: Optional[_StudyBatchWorker] = None
        self.setWindowTitle("Project & Workflow Hub")
        self.resize(1040, 760)
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # Active Project overview card
        self.project_group = QtWidgets.QGroupBox("Active Project", self)
        pg_layout = QtWidgets.QVBoxLayout(self.project_group)
        pg_layout.setSpacing(6)

        header_row = QtWidgets.QHBoxLayout()
        self.project_name_label = QtWidgets.QLabel("No project loaded", self)
        font = self.project_name_label.font()
        font.setPointSize(max(12, font.pointSize() + 2))
        font.setBold(True)
        self.project_name_label.setFont(font)
        header_row.addWidget(self.project_name_label, 1)

        self.refresh_btn = QtWidgets.QPushButton("Refresh", self)
        self.refresh_btn.clicked.connect(self.refresh)
        header_row.addWidget(self.refresh_btn)

        self.validate_btn = QtWidgets.QPushButton("Validate Structure", self)
        self.validate_btn.clicked.connect(self._validate_project)
        header_row.addWidget(self.validate_btn)

        self.open_folder_btn = QtWidgets.QPushButton("Open Folder", self)
        self.open_folder_btn.clicked.connect(self._open_project_folder)
        header_row.addWidget(self.open_folder_btn)

        self.close_project_btn = QtWidgets.QPushButton("Close Project", self)
        self.close_project_btn.clicked.connect(self._on_close_project_clicked)
        header_row.addWidget(self.close_project_btn)
        pg_layout.addLayout(header_row)

        self.project_path_label = QtWidgets.QLabel("", self)
        self.project_path_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.project_path_label.setEnabled(False)
        pg_layout.addWidget(self.project_path_label)

        self.stats_label = QtWidgets.QLabel(
            "Open an existing Annolid project or create a new one below.", self
        )
        self.stats_label.setWordWrap(True)
        pg_layout.addWidget(self.stats_label)

        action_row = QtWidgets.QHBoxLayout()
        self.new_project_btn = QtWidgets.QPushButton("New Project…", self)
        self.new_project_btn.clicked.connect(self.newProjectRequested.emit)
        action_row.addWidget(self.new_project_btn)

        self.open_project_btn = QtWidgets.QPushButton("Open Project…", self)
        self.open_project_btn.clicked.connect(
            lambda: self.openProjectRequested.emit("")
        )
        action_row.addWidget(self.open_project_btn)

        self.add_videos_btn = QtWidgets.QPushButton("Add Videos…", self)
        self.add_videos_btn.clicked.connect(self.addVideosRequested.emit)
        action_row.addWidget(self.add_videos_btn)

        self.edit_schema_btn = QtWidgets.QPushButton("Edit Schema…", self)
        self.edit_schema_btn.clicked.connect(self.editSchemaRequested.emit)
        action_row.addWidget(self.edit_schema_btn)

        self.audit_annotations_btn = QtWidgets.QPushButton("Audit Annotations…", self)
        self.audit_annotations_btn.clicked.connect(self.auditAnnotationsRequested.emit)
        action_row.addWidget(self.audit_annotations_btn)

        self.export_project_btn = QtWidgets.QPushButton("Export Project…", self)
        self.export_project_btn.clicked.connect(self.exportProjectRequested.emit)
        action_row.addWidget(self.export_project_btn)
        action_row.addStretch(1)
        pg_layout.addLayout(action_row)

        root.addWidget(self.project_group)

        self.tabs = QtWidgets.QTabWidget(self)

        # Tab 1: Overview & Workflow (embedded DashboardWidget)
        self.dashboard = DashboardWidget(self)
        self.dashboard.new_project_requested.connect(self.newProjectRequested.emit)
        self.dashboard.open_project_requested.connect(
            lambda: self.openProjectRequested.emit("")
        )
        self.dashboard.open_video_requested.connect(
            lambda: self.openVideoRequested.emit("")
        )
        self.dashboard.import_videos_requested.connect(self.addVideosRequested.emit)
        self.dashboard.train_model_requested.connect(
            lambda: self.workflowStepRequested.emit("train")
        )
        self.dashboard.run_inference_requested.connect(
            lambda: self.workflowStepRequested.emit("inference")
        )
        self.dashboard.workflow_step_requested.connect(self.workflowStepRequested.emit)
        self.dashboard.open_recent_requested.connect(self._on_recent_clicked)
        self.tabs.addTab(self.dashboard, "Overview & Workflow")

        # Tab 2: Workspace Profiles, Guided Assay Recipes & Batch Study Table
        self._study_tab = self._build_study_and_profiles_tab()
        self.tabs.addTab(self._study_tab, "Batch Study & Workspace Profiles")

        root.addWidget(self.tabs, 1)

        footer = QtWidgets.QHBoxLayout()
        self.status_label = QtWidgets.QLabel("", self)
        self.status_label.setEnabled(False)
        footer.addWidget(self.status_label, 1)
        self.close_btn = QtWidgets.QPushButton("Close", self)
        self.close_btn.clicked.connect(self.accept)
        footer.addWidget(self.close_btn)
        root.addLayout(footer)

    def refresh(self) -> None:
        info: Optional[Dict[str, Any]] = None
        if self._project_controller is not None:
            try:
                info = self._project_controller.get_project_info()
            except Exception:
                info = None

        has_project = bool(info and info.get("path"))
        for btn in (
            self.validate_btn,
            self.open_folder_btn,
            self.close_project_btn,
            self.add_videos_btn,
            self.export_project_btn,
        ):
            btn.setEnabled(has_project)

        if has_project and info is not None:
            name = str(info.get("name") or Path(str(info["path"])).name)
            self.project_name_label.setText(name)
            self.project_path_label.setText(str(info.get("path") or ""))
            stats = dict(info.get("statistics") or {})
            store_only = int(stats.get("store_only_annotations", 0) or 0)
            ann_label = str(int(stats.get("total_annotations", 0) or 0))
            if store_only > 0:
                ann_label += f" ({store_only} in NDJSON store)"
            missing_v = int(stats.get("missing_videos", 0) or 0)
            vid_label = str(int(stats.get("total_videos", 0) or 0))
            if missing_v > 0:
                vid_label += f" ({missing_v} missing)"
            parts = [
                f"Videos: {vid_label}",
                f"Images: {int(stats.get('total_images', 0) or 0)}",
                f"Annotations: {ann_label}",
                f"Models: {int(stats.get('total_models', 0) or 0)}",
                f"Exports: {int(stats.get('total_exports', 0) or 0)}",
            ]
            if stats.get("has_behavior_schema"):
                parts.append("Behavior schema ✓")
            if stats.get("has_pose_schema"):
                parts.append("Pose schema ✓")
            self.stats_label.setText("  |  ".join(parts))

            wf = dict(info.get("workflow_status") or {})
            self.dashboard.update_workflow_status(
                dict(wf.get("steps") or {}),
                summary=str(wf.get("summary") or ""),
            )
        else:
            self.project_name_label.setText("No project loaded")
            self.project_path_label.setText("")
            self.stats_label.setText(
                "Create a new project or open an existing project folder to track "
                "videos, annotations, models, and workflow progress."
            )
            self.dashboard.update_workflow_status(
                {
                    "project": "active",
                    "collect": "pending",
                    "annotate": "pending",
                    "train": "pending",
                    "inference": "pending",
                    "analyze": "pending",
                },
                summary="Create or open a project to start tracking workflow progress.",
            )

        self._refresh_recent_items()

    def _refresh_recent_items(self) -> None:
        items: List[RecentProject] = []
        seen: set[str] = set()

        if callable(self._recent_projects_getter):
            try:
                raw_projects = list(self._recent_projects_getter() or [])
            except Exception:
                raw_projects = []
            for entry in raw_projects:
                raw_path = str((entry or {}).get("path") or "").strip()
                if not raw_path or raw_path in seen or not Path(raw_path).exists():
                    continue
                seen.add(raw_path)
                items.append(
                    RecentProject(
                        name=str((entry or {}).get("name") or Path(raw_path).name),
                        path=raw_path,
                        last_opened=_parse_iso_datetime(
                            (entry or {}).get("last_opened")
                        ),
                        kind="project",
                    )
                )

        if callable(self._recent_files_getter):
            try:
                raw_files = list(self._recent_files_getter() or [])
            except Exception:
                raw_files = []
            video_suffixes = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
            for raw_path in raw_files:
                text = str(raw_path or "").strip()
                if not text or text in seen:
                    continue
                p = Path(text)
                if not p.exists():
                    continue
                seen.add(text)
                if p.is_dir() and (p / PROJECT_CONFIG_FILENAME).is_file():
                    kind = "project"
                elif p.suffix.lower() in video_suffixes:
                    kind = "video"
                else:
                    kind = "file"
                items.append(
                    RecentProject(
                        name=p.name,
                        path=text,
                        last_opened=_parse_iso_datetime(None),
                        kind=kind,
                    )
                )

        self.dashboard.set_recent_items(items)

    def _on_recent_clicked(self, path_str: str) -> None:
        p = Path(str(path_str or "")).expanduser()
        if p.is_dir() or p.name == PROJECT_CONFIG_FILENAME:
            self.openProjectRequested.emit(str(p))
            self.refresh()
        else:
            self.openVideoRequested.emit(str(p))

    def _validate_project(self) -> None:
        if self._project_controller is None:
            return
        project_path = self._project_controller.get_current_project_path()
        if project_path is None:
            self.status_label.setText("No active project to validate.")
            return
        ok, errors = self._project_controller.validate_project_structure(project_path)
        if ok:
            self.status_label.setText(
                f"Project structure is valid: {project_path.name}"
            )
        else:
            self.status_label.setText("Validation issues: " + "; ".join(errors))

    def _on_close_project_clicked(self) -> None:
        self.closeProjectRequested.emit()
        self.refresh()

    def _open_project_folder(self) -> None:
        if self._project_controller is None:
            return
        project_path = self._project_controller.get_current_project_path()
        if project_path is None or not Path(project_path).exists():
            self.status_label.setText("Project folder does not exist on disk.")
            return
        QtGui.QDesktopServices.openUrl(
            QtCore.QUrl.fromLocalFile(str(Path(project_path).resolve()))
        )

    def _build_study_and_profiles_tab(self) -> QtWidgets.QWidget:
        tab = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # Workspace profile & guided assay recipe bar
        prof_group = QtWidgets.QGroupBox("Workspace Profile & Guided Assay Recipe", tab)
        prof_grid = QtWidgets.QGridLayout(prof_group)

        prof_grid.addWidget(QtWidgets.QLabel("Workspace Profile:", prof_group), 0, 0)
        self.workspace_profile_combo = QtWidgets.QComboBox(prof_group)
        for prof in list_workspace_profiles():
            self.workspace_profile_combo.addItem(prof.title, prof.key)
        self.workspace_profile_combo.currentIndexChanged.connect(
            self._on_workspace_profile_changed
        )
        prof_grid.addWidget(self.workspace_profile_combo, 0, 1)

        self.apply_profile_btn = QtWidgets.QPushButton("Apply Profile", prof_group)
        self.apply_profile_btn.clicked.connect(
            lambda: self.workspaceProfileSelected.emit(
                str(self.workspace_profile_combo.currentData() or "behavioral_assay")
            )
        )
        prof_grid.addWidget(self.apply_profile_btn, 0, 2)

        prof_grid.addWidget(QtWidgets.QLabel("Assay Recipe:", prof_group), 1, 0)
        self.assay_recipe_combo = QtWidgets.QComboBox(prof_group)
        for rec in list_assay_recipes():
            self.assay_recipe_combo.addItem(rec.title, rec.key)
        self.assay_recipe_combo.currentIndexChanged.connect(
            self._on_assay_recipe_changed
        )
        prof_grid.addWidget(self.assay_recipe_combo, 1, 1)

        self.apply_recipe_btn = QtWidgets.QPushButton("Use Recipe", prof_group)
        self.apply_recipe_btn.clicked.connect(
            lambda: self.assayRecipeSelected.emit(
                str(self.assay_recipe_combo.currentData() or "open_field_maze")
            )
        )
        prof_grid.addWidget(self.apply_recipe_btn, 1, 2)

        self.recipe_steps_label = QtWidgets.QLabel("", prof_group)
        self.recipe_steps_label.setWordWrap(True)
        prof_grid.addWidget(self.recipe_steps_label, 2, 0, 1, 3)
        layout.addWidget(prof_group)

        # Study batch table toolbar
        study_bar = QtWidgets.QHBoxLayout()
        self.scan_study_btn = QtWidgets.QPushButton("Scan Video Folder…", tab)
        self.scan_study_btn.clicked.connect(self._scan_study_folder)
        study_bar.addWidget(self.scan_study_btn)

        self.load_study_btn = QtWidgets.QPushButton("Load Study Manifest…", tab)
        self.load_study_btn.clicked.connect(self._load_study_manifest_dialog)
        study_bar.addWidget(self.load_study_btn)

        self.save_study_btn = QtWidgets.QPushButton("Save Manifest…", tab)
        self.save_study_btn.clicked.connect(self._save_study_manifest_dialog)
        study_bar.addWidget(self.save_study_btn)

        self.refresh_study_btn = QtWidgets.QPushButton("Refresh Status", tab)
        self.refresh_study_btn.clicked.connect(self._refresh_study_table_status)
        study_bar.addWidget(self.refresh_study_btn)

        self.run_batch_btn = QtWidgets.QPushButton("Run Batch Queue", tab)
        self.run_batch_btn.setToolTip(
            "Run crash-safe resumable timing & report audit across pending study sessions in background"
        )
        self.run_batch_btn.clicked.connect(lambda: self.start_study_batch())
        study_bar.addWidget(self.run_batch_btn)

        self.qc_alerts_only_check = QtWidgets.QCheckBox("QC Alerts Only", tab)
        self.qc_alerts_only_check.toggled.connect(
            lambda _c: self._populate_study_table()
        )
        study_bar.addWidget(self.qc_alerts_only_check)
        study_bar.addStretch(1)
        layout.addLayout(study_bar)

        self.batch_progress_bar = QtWidgets.QProgressBar(tab)
        self.batch_progress_bar.setVisible(False)
        layout.addWidget(self.batch_progress_bar)

        self.study_table = QtWidgets.QTableWidget(0, 10, tab)
        self.study_table.setHorizontalHeaderLabels(
            [
                "Session / Arena",
                "Subject",
                "Group",
                "Sex",
                "Day",
                "Timing",
                "Seeded",
                "Tracked",
                "QC Warnings",
                "Status",
            ]
        )
        self.study_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.study_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.study_table.horizontalHeader().setStretchLastSection(True)
        self.study_table.cellDoubleClicked.connect(self._on_study_row_double_clicked)
        layout.addWidget(self.study_table, 1)

        self._on_assay_recipe_changed()
        return tab

    def set_study_manifest(
        self,
        manifest: BatchStudyManifest,
        manifest_path: Optional[Path | str] = None,
    ) -> None:
        self._study_manifest = manifest
        self._study_manifest_path = (
            Path(manifest_path).expanduser().resolve() if manifest_path else None
        )
        self._populate_study_table()

    def _on_workspace_profile_changed(self) -> None:
        key = str(self.workspace_profile_combo.currentData() or "")
        for prof in list_workspace_profiles():
            if prof.key == key:
                self.status_label.setText(prof.description)
                break

    def _on_assay_recipe_changed(self) -> None:
        key = str(self.assay_recipe_combo.currentData() or "")
        for rec in list_assay_recipes():
            if rec.key == key:
                steps_txt = " → ".join(rec.recommended_steps)
                self.recipe_steps_label.setText(
                    f"{rec.description}\nSteps: {steps_txt}"
                )
                break

    def _scan_study_folder(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Cohort Video Folder"
        )
        if not folder:
            return
        try:
            manifest = discover_study_sessions(
                folder,
                workspace_profile=str(
                    self.workspace_profile_combo.currentData() or "behavioral_assay"
                ),
                recipe_key=str(
                    self.assay_recipe_combo.currentData() or "open_field_maze"
                ),
            )
            self.set_study_manifest(manifest)
            self.status_label.setText(
                f"Discovered {len(manifest.sessions)} study session(s) in {Path(folder).name}."
            )
        except Exception as exc:
            self.status_label.setText(f"Study scan failed: {exc}")

    def _load_study_manifest_dialog(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load Batch Study Manifest", "", "JSON Files (*.json)"
        )
        if not path:
            return
        try:
            manifest = load_study_manifest(path)
            self.set_study_manifest(manifest, path)
            self.status_label.setText(
                f"Loaded study '{manifest.study_name}' ({len(manifest.sessions)} sessions)."
            )
        except Exception as exc:
            self.status_label.setText(f"Failed to load study manifest: {exc}")

    def _save_study_manifest_dialog(self) -> None:
        if self._study_manifest is None:
            self.status_label.setText("No study loaded to save.")
            return
        default_path = (
            str(self._study_manifest_path)
            if self._study_manifest_path is not None
            else "study_manifest.json"
        )
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Batch Study Manifest", default_path, "JSON Files (*.json)"
        )
        if not path:
            return
        try:
            saved = save_study_manifest(self._study_manifest, path)
            self._study_manifest_path = saved
            self.status_label.setText(f"Saved study manifest: {saved.name}")
        except Exception as exc:
            self.status_label.setText(f"Failed to save study manifest: {exc}")

    def _refresh_study_table_status(self) -> None:
        if self._study_manifest is None:
            return
        refresh_study_status(self._study_manifest, probe_timing=False)
        self._populate_study_table()

    def _populate_study_table(self) -> None:
        self.study_table.setRowCount(0)
        if self._study_manifest is None:
            return
        rows = filter_study_sessions(
            self._study_manifest,
            qc_alerts_only=self.qc_alerts_only_check.isChecked(),
        )
        self.study_table.setRowCount(len(rows))
        for r_idx, row in enumerate(rows):
            vals = [
                row.session_id,
                row.subject,
                row.group,
                row.sex,
                row.day,
                row.timing_status,
                "Yes" if row.seeded else "No",
                "Yes" if row.tracked else "No",
                str(row.qc_warnings) + (f" ({row.qc_notes})" if row.qc_notes else ""),
                row.status,
            ]
            for c_idx, text in enumerate(vals):
                item = QtWidgets.QTableWidgetItem(text)
                if c_idx == 0:
                    item.setData(QtCore.Qt.UserRole, row.video_path)
                self.study_table.setItem(r_idx, c_idx, item)

    def _on_study_row_double_clicked(self, row: int, _col: int) -> None:
        item = self.study_table.item(row, 0)
        if item is None:
            return
        video_path = str(item.data(QtCore.Qt.UserRole) or "").strip()
        if video_path:
            self.openVideoRequested.emit(video_path)

    @staticmethod
    def _default_study_session_runner(row: StudySessionRow) -> Dict[str, Any]:
        from annolid.core.media.timing import inspect_video_timing

        vpath = Path(row.video_path)
        if not vpath.is_file():
            raise FileNotFoundError(f"Video missing: {vpath}")
        t_rep = inspect_video_timing(vpath, max_packets=600)
        gap_cnt = len(t_rep.dropped_frame_gaps)
        qc_w = 1 if (t_rep.is_vfr or gap_cnt > 0) else 0
        return {
            "qc_warnings": qc_w,
            "qc_notes": f"VFR={t_rep.is_vfr}, gaps={gap_cnt}" if qc_w else "",
        }

    def start_study_batch(
        self,
        *,
        session_runner: Optional[Callable[[StudySessionRow], Any]] = None,
        retry_failed: bool = False,
    ) -> bool:
        """Run the active study manifest in a background ``QThread`` with live progress."""
        if self._study_manifest is None or self._batch_thread is not None:
            self.status_label.setText(
                "Load or scan a study manifest before running batch queue."
            )
            return False
        if self._study_manifest_path is None:
            root = Path(self._study_manifest.root_dir or Path.cwd())
            self._study_manifest_path = save_study_manifest(
                self._study_manifest, root / "study_manifest.json"
            )
        else:
            save_study_manifest(self._study_manifest, self._study_manifest_path)

        runner = session_runner or self._default_study_session_runner
        self.run_batch_btn.setEnabled(False)
        self.batch_progress_bar.setRange(0, max(1, len(self._study_manifest.sessions)))
        self.batch_progress_bar.setValue(0)
        self.batch_progress_bar.setVisible(True)
        self.status_label.setText("Running resumable batch study queue…")

        from annolid.gui.qt_threads import attach_worker_to_thread

        worker = _StudyBatchWorker(
            self._study_manifest_path, runner, retry_failed=retry_failed
        )
        thread, bridge = attach_worker_to_thread(worker, owner=self)
        thread.started.connect(worker.run)
        bridge.connect(worker.progressChanged, self._on_batch_progress, arity=3)
        bridge.connect(worker.batchCompleted, self._on_batch_completed, arity=1)
        bridge.connect(
            worker.errorOccurred,
            lambda msg: self.status_label.setText(f"Batch queue failed: {msg}"),
            arity=1,
        )
        bridge.connect(worker.finished, self._cleanup_batch_thread, arity=0)
        worker.finished.connect(thread.quit, QtCore.Qt.DirectConnection)
        self._batch_thread = thread
        self._batch_worker = worker
        self._batch_bridge = bridge
        thread.start()
        return True

    def _on_batch_progress(self, done: int, total: int, msg: str) -> None:
        self.batch_progress_bar.setMaximum(max(1, int(total)))
        self.batch_progress_bar.setValue(int(done))
        self.status_label.setText(f"[{done}/{total}] {msg}")

    def _on_batch_completed(self, manifest: BatchStudyManifest) -> None:
        self._study_manifest = manifest
        self._populate_study_table()
        counts = manifest.summary_counts()
        self.status_label.setText(
            f"Batch complete: {counts['completed']}/{counts['total']} completed, "
            f"{counts['failed']} failed, {counts['qc_alert_sessions']} QC alert(s)."
        )

    def _cleanup_batch_thread(self) -> None:
        from annolid.gui.qt_threads import retire_thread

        self.run_batch_btn.setEnabled(True)
        self.batch_progress_bar.setVisible(False)
        thread = self._batch_thread
        worker = self._batch_worker
        bridge = getattr(self, "_batch_bridge", None)
        self._batch_thread = None
        self._batch_worker = None
        self._batch_bridge = None
        if thread is not None:
            retire_thread(thread, worker, bridge=bridge, wait_ms=2000)
