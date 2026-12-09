from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from qtpy import QtCore, QtWidgets

from annolid.gui.controllers._binding import resolve_window_controller
from annolid.gui.controllers.behavior_catalog_controller import (
    BehaviorCatalogController,
)
from annolid.gui.controllers.project_lifecycle_controller import (
    ProjectLifecycleController,
    _ProjectExportBridge as _ProjectExportBridge,
    _ProjectExportWorker as _ProjectExportWorker,
)
from annolid.gui.controllers.training_wizard_controller import (
    TrainingWizardController,
)
from annolid.services.project_workspace import DEFAULT_VIDEO_EXTENSIONS
from annolid.utils.logger import logger


def _behavior_catalog_controller_for(host: Any) -> BehaviorCatalogController:
    return resolve_window_controller(
        host,
        mixin_cls=ProjectWorkflowMixin,
        prop_name="behavior_catalog_controller",
        cache_attr="_behavior_catalog_controller",
        factory=BehaviorCatalogController,
    )


def _project_lifecycle_controller_for(host: Any) -> ProjectLifecycleController:
    return resolve_window_controller(
        host,
        mixin_cls=ProjectWorkflowMixin,
        prop_name="project_lifecycle_controller",
        cache_attr="_project_lifecycle_controller",
        factory=ProjectLifecycleController,
    )


def _training_wizard_controller_for(host: Any) -> TrainingWizardController:
    return resolve_window_controller(
        host,
        mixin_cls=ProjectWorkflowMixin,
        prop_name="training_wizard_controller",
        cache_attr="_training_wizard_controller",
        factory=TrainingWizardController,
    )


class ProjectWorkflowMixin:
    """Project schema, wizard workflow, and DINO tool proxy helpers."""

    @property
    def behavior_catalog_controller(self) -> BehaviorCatalogController:
        return _behavior_catalog_controller_for(self)

    @property
    def project_lifecycle_controller(self) -> ProjectLifecycleController:
        return _project_lifecycle_controller_for(self)

    @property
    def training_wizard_controller(self) -> TrainingWizardController:
        return _training_wizard_controller_for(self)

    def _behavior_catalog_save_path(self) -> Path:
        return _behavior_catalog_controller_for(self).save_path()

    def _refresh_behavior_catalog_views(self) -> None:
        _behavior_catalog_controller_for(self).refresh_views()

    def behavior_catalog_entries(self) -> List[Dict[str, Any]]:
        return _behavior_catalog_controller_for(self).entries()

    def _behavior_catalog_entry_for_code(self, code: str) -> Dict[str, Any]:
        return _behavior_catalog_controller_for(self).entry_for_code(code)

    def sync_behavior_catalog_from_ui(self, *, save: bool = True) -> Dict[str, Any]:
        return _behavior_catalog_controller_for(self).sync_from_ui(save=save)

    def list_behavior_catalog(self) -> Dict[str, Any]:
        return _behavior_catalog_controller_for(self).list_catalog()

    def save_behavior_catalog(self) -> Dict[str, Any]:
        return _behavior_catalog_controller_for(self).save_catalog()

    def create_behavior_catalog_item(
        self,
        *,
        code: str,
        name: Optional[str] = None,
        description: Optional[str] = None,
        category_id: Optional[str] = None,
        modifier_ids: Optional[List[str]] = None,
        key_binding: Optional[str] = None,
        is_state: Optional[bool] = None,
        exclusive_with: Optional[List[str]] = None,
        save: bool = True,
    ) -> Dict[str, Any]:
        return _behavior_catalog_controller_for(self).create_item(
            code=code,
            name=name,
            description=description,
            category_id=category_id,
            modifier_ids=modifier_ids,
            key_binding=key_binding,
            is_state=is_state,
            exclusive_with=exclusive_with,
            save=save,
        )

    def update_behavior_catalog_item(
        self,
        *,
        code: str,
        updates: Dict[str, Any],
        save: bool = True,
    ) -> Dict[str, Any]:
        return _behavior_catalog_controller_for(self).update_item(
            code=code,
            updates=updates,
            save=save,
        )

    def delete_behavior_catalog_item(
        self,
        *,
        code: str,
        save: bool = True,
    ) -> Dict[str, Any]:
        return _behavior_catalog_controller_for(self).delete_item(
            code=code,
            save=save,
        )

    def open_project_schema_dialog(self) -> None:
        """Open the schema editor dialog and persist changes."""
        _project_lifecycle_controller_for(self).open_project_schema_dialog()

    def open_new_project_wizard(self) -> None:
        """Open the new project wizard for guided project creation."""
        _project_lifecycle_controller_for(self).open_new_project_wizard()

    def _register_videos_in_manager(self, videos: List[str]) -> None:
        _project_lifecycle_controller_for(self).register_videos_in_manager(videos)

    def get_recent_projects(
        self, *, prune_missing: bool = True
    ) -> List[Dict[str, str]]:
        """Return persisted recent projects as normalized dicts."""
        return _project_lifecycle_controller_for(self).get_recent_projects(
            prune_missing=prune_missing
        )

    def _record_recent_project(self, project_path: Path | str, name: str = "") -> None:
        _project_lifecycle_controller_for(self).record_recent_project(
            project_path, name=name
        )

    def _refresh_project_hub(self, *, context: str) -> None:
        _project_lifecycle_controller_for(self).refresh_project_hub(context=context)

    def clear_recent_history(self) -> None:
        """Clear both recent projects and recent files from memory and QSettings."""
        _project_lifecycle_controller_for(self).clear_recent_history()

    def _on_project_created(
        self,
        project_path: Path,
        schema,
        videos: list,
        *,
        open_first_video: bool = True,
    ) -> None:
        """Handle project creation from the wizard."""
        _project_lifecycle_controller_for(self).on_project_created(
            project_path,
            schema,
            videos,
            open_first_video=open_first_video,
        )

    def open_project(
        self,
        project_path: Optional[str | Path] = None,
        *,
        open_first_video: bool = True,
    ) -> bool:
        """Open an existing Annolid project folder (or `project.annolid.json`)."""
        return _project_lifecycle_controller_for(self).open_project(
            project_path,
            open_first_video=open_first_video,
        )

    def add_videos_to_active_project(
        self,
        video_paths: Optional[List[str]] = None,
        *,
        copy_into_project: bool = False,
    ) -> List[str]:
        """Add video files to the active project and Video Manager."""
        return _project_lifecycle_controller_for(self).add_videos_to_active_project(
            video_paths,
            copy_into_project=copy_into_project,
        )

    def close_active_project(self) -> None:
        """Close the currently loaded project and refresh Project Hub views."""
        _project_lifecycle_controller_for(self).close_active_project()

    def _cancel_active_project_export(self, *, wait_ms: int = 2000) -> None:
        """Cooperatively cancel and join any running project export worker."""
        _project_lifecycle_controller_for(self).cancel_active_project_export(
            wait_ms=wait_ms
        )

    def export_current_project(
        self,
        *,
        target_path: Optional[str | Path] = None,
        include_data: bool = True,
        include_models: bool = False,
        async_export: bool = True,
    ) -> bool:
        """Export the active Annolid project to a `.zip` archive or folder.

        Runs on a cancellable background `QThread` with a progress dialog by default
        so multi-GB video exports never block the UI thread.
        """
        return _project_lifecycle_controller_for(self).export_current_project(
            target_path=target_path,
            include_data=include_data,
            include_models=include_models,
            async_export=async_export,
        )

    def _open_audited_file(self, path_str: str) -> bool:
        """Open a file selected from FileAuditWidget, FileAuditDialog, or recent history."""
        raw = str(path_str or "").strip()
        if not raw:
            return False
        target = Path(raw).expanduser()
        if not target.exists():
            status_bar = self.statusBar() if hasattr(self, "statusBar") else None
            if status_bar is not None:
                status_bar.showMessage(self.tr("Missing file: %s") % str(target), 4000)
            return False

        opened = False
        if target.suffix.lower() in DEFAULT_VIDEO_EXTENSIONS and hasattr(
            self, "openVideo"
        ):
            self.openVideo(from_video_list=True, video_path=str(target))
            opened = True
        elif hasattr(self, "loadFile"):
            result = self.loadFile(str(target))
            opened = True if result is None else bool(result)

        if opened:
            try:
                self.raise_()
                self.activateWindow()
            except (AttributeError, RuntimeError) as exc:
                logger.debug(
                    "Failed raising main window after opening audited file: %s",
                    exc,
                    exc_info=True,
                )
        return opened

    def open_annotation_audit_dialog(
        self,
        initial_dir: Optional[str | Path] = None,
        *,
        auto_scan: bool = True,
    ):
        """Open (or raise) the project-scoped Annotation Audit dialog."""
        from annolid.gui.widgets.file_audit_widget import FileAuditDialog

        controller = getattr(self, "project_controller", None)
        project_info = (
            controller.get_project_info()
            if controller is not None and controller.is_project_loaded()
            else None
        )
        project_config = (
            {"directories": dict(project_info.get("directories") or {})}
            if project_info
            else None
        )

        resolved_dir: Optional[Path] = None
        if initial_dir:
            resolved_dir = Path(initial_dir).expanduser()
        elif project_info and project_info.get("path"):
            resolved_dir = Path(str(project_info["path"]))
        elif getattr(self, "video_results_folder", None):
            resolved_dir = Path(str(self.video_results_folder))
        elif getattr(self, "annotation_dir", None):
            resolved_dir = Path(str(self.annotation_dir))
        elif getattr(self, "lastOpenDir", None):
            resolved_dir = Path(str(self.lastOpenDir))

        dialog = getattr(self, "_file_audit_dialog", None)
        if dialog is None:
            dialog = FileAuditDialog(
                initial_dir=resolved_dir,
                project_config=project_config,
                auto_scan=auto_scan,
                parent=self,
            )
            dialog.fileOpenRequested.connect(self._open_audited_file)
            dialog.finished.connect(
                lambda *_: setattr(self, "_file_audit_dialog", None)
            )
            dialog.destroyed.connect(
                lambda *_: setattr(self, "_file_audit_dialog", None)
            )
            self._file_audit_dialog = dialog
        elif resolved_dir is not None and resolved_dir.is_dir() and auto_scan:
            dialog.scan_directory(
                resolved_dir,
                project_config=project_config,
            )

        dialog.show()
        dialog.setWindowState(dialog.windowState() & ~QtCore.Qt.WindowMinimized)
        dialog.raise_()
        dialog.activateWindow()
        return dialog

    def _dispatch_workflow_step(self, step_id: str) -> None:
        step = str(step_id or "").strip().lower()
        controller = getattr(self, "project_controller", None)
        has_project = bool(controller is not None and controller.is_project_loaded())
        if step == "project":
            if has_project:
                self.open_project_schema_dialog()
            else:
                self.open_new_project_wizard()
            return
        if step == "collect":
            if has_project:
                self.add_videos_to_active_project()
            elif hasattr(self, "openDirDialog"):
                self.openDirDialog()
            return
        if step == "annotate":
            videos = controller.get_project_videos() if has_project else []
            existing = [v for v in videos if Path(v).is_file()]
            if existing and hasattr(self, "openVideo"):
                self.openVideo(from_video_list=True, video_path=existing[0])
            elif hasattr(self, "openVideo"):
                self.openVideo()
            return
        if step == "train":
            self.open_training_wizard()
            return
        if step == "inference":
            self.open_inference_wizard()
            return
        if step == "analyze":
            if hasattr(self, "open_analysis_studio"):
                self.open_analysis_studio()
            else:
                self.open_export_dataset_wizard()

    def open_project_hub(self):
        """Open (or raise) the Project & Workflow Hub dialog."""
        from annolid.gui.widgets.project_hub_dialog import ProjectHubDialog

        dialog = getattr(self, "_project_hub_dialog", None)
        if dialog is None:
            dialog = ProjectHubDialog(
                project_controller=getattr(self, "project_controller", None),
                recent_projects_getter=lambda: self.get_recent_projects(
                    prune_missing=True
                ),
                recent_files_getter=lambda: list(
                    getattr(self, "recentFiles", []) or []
                ),
                parent=self,
            )
            dialog.newProjectRequested.connect(self.open_new_project_wizard)
            dialog.openProjectRequested.connect(
                lambda path: self.open_project(path or None)
            )
            dialog.closeProjectRequested.connect(self.close_active_project)
            dialog.exportProjectRequested.connect(self.export_current_project)
            dialog.addVideosRequested.connect(
                lambda: self.add_videos_to_active_project()
            )
            dialog.editSchemaRequested.connect(self.open_project_schema_dialog)
            dialog.auditAnnotationsRequested.connect(self.open_annotation_audit_dialog)
            dialog.openVideoRequested.connect(
                lambda path: self._open_audited_file(path)
                if path
                else (self.openVideo() if hasattr(self, "openVideo") else None)
            )
            dialog.workflowStepRequested.connect(self._dispatch_workflow_step)
            if hasattr(dialog, "workspaceProfileSelected"):
                dialog.workspaceProfileSelected.connect(self.apply_workspace_profile)
            if hasattr(dialog, "assayRecipeSelected"):
                dialog.assayRecipeSelected.connect(self.apply_assay_recipe)
            dialog.finished.connect(
                lambda *_: setattr(self, "_project_hub_dialog", None)
            )
            dialog.destroyed.connect(
                lambda *_: setattr(self, "_project_hub_dialog", None)
            )
            self._project_hub_dialog = dialog

        dialog.refresh()
        dialog.show()
        dialog.setWindowState(dialog.windowState() & ~QtCore.Qt.WindowMinimized)
        dialog.raise_()
        dialog.activateWindow()
        return dialog

    def apply_workspace_profile(self, profile_key: str) -> bool:
        """Apply a named workspace profile by showing relevant docks and hiding unrelated toolboxes."""
        from annolid.services.study_manager import get_workspace_profile

        try:
            profile = get_workspace_profile(profile_key)
        except KeyError:
            return False

        self._active_workspace_profile = profile.key
        settings = getattr(self, "settings", None)
        if settings is not None and hasattr(settings, "setValue"):
            try:
                settings.setValue("ui/workspace_profile", profile.key)
            except Exception as exc:
                logger.debug(
                    "Could not persist workspace profile %s: %s", profile.key, exc
                )

        visible_set = set(profile.visible_docks)
        hidden_groups = set(profile.hidden_menu_groups)
        group_docks = {
            "pdf_reader": (
                "pdf_reader_dock",
                "pdf_controls_dock",
                "pdf_log_dock",
                "pdf_tts_dock",
            ),
            "ocr": ("florence_dock", "caption_dock"),
            "microscopy": ("viewer_layer_dock", "vector_overlay_dock"),
            "3d_atlas": ("brain3d_session_dock",),
            "sim2real": ("image_editing_dock",),
        }

        for dock_attr in visible_set:
            dock = getattr(self, dock_attr, None)
            if dock is not None and hasattr(dock, "setVisible"):
                try:
                    dock.setVisible(True)
                except RuntimeError:
                    pass

        for grp, dock_attrs in group_docks.items():
            should_hide = grp in hidden_groups
            for dock_attr in dock_attrs:
                dock = getattr(self, dock_attr, None)
                if dock is not None and hasattr(dock, "setVisible") and should_hide:
                    try:
                        dock.setVisible(False)
                    except RuntimeError:
                        pass

        status_fn = getattr(self, "status", None)
        if callable(status_fn):
            status_fn(f"Workspace profile applied: {profile.title}")
        return True

    def apply_assay_recipe(self, recipe_key: str) -> bool:
        """Apply a guided assay recipe (switching workspace profile and recording default assay)."""
        from annolid.services.study_manager import list_assay_recipes

        norm = str(recipe_key or "").strip().lower()
        recipe = next((r for r in list_assay_recipes() if r.key == norm), None)
        if recipe is None:
            return False
        self.apply_workspace_profile(recipe.workspace_profile)
        self._active_assay_recipe = recipe.key
        if recipe.assay_profile:
            self._preferred_assay_profile = recipe.assay_profile
        status_fn = getattr(self, "status", None)
        if callable(status_fn):
            status_fn(f"Assay recipe active: {recipe.title}")
        return True

    def restore_saved_workspace_profile(self) -> Optional[str]:
        """Restore the last persisted workspace profile from ``settings`` if set."""
        settings = getattr(self, "settings", None)
        if settings is None or not hasattr(settings, "value"):
            return None
        try:
            saved = str(settings.value("ui/workspace_profile", "") or "").strip()
        except Exception:
            return None
        if not saved:
            return None
        if self.apply_workspace_profile(saved):
            return saved
        return None

    def open_export_dataset_wizard(self) -> None:
        """Open the dataset export wizard."""
        from annolid.gui.widgets.dataset_wizard import DatasetExportWizard

        source_dir = None
        if self.video_file:
            potential_dir = Path(self.video_file).with_suffix("")
            if potential_dir.is_dir():
                source_dir = str(potential_dir)

        wizard = DatasetExportWizard(source_dir=source_dir, parent=self)
        wizard.export_complete.connect(self._on_dataset_exported)
        if hasattr(wizard, "file_open_requested"):
            wizard.file_open_requested.connect(self._open_audited_file)
        wizard.exec_()

    def _on_dataset_exported(self, output_path: Path, format_type: str) -> None:
        """Handle dataset export completion."""
        self.statusBar().showMessage(
            self.tr("Dataset exported to %s (%s format)")
            % (output_path.name, format_type.upper()),
            5000,
        )

    def open_training_wizard(
        self,
        *,
        initial_weights: Optional[str] = None,
        initial_backend: Optional[str] = None,
        dataset_path: Optional[str] = None,
    ) -> None:
        """Open the training wizard for guided model training or few-shot fine-tuning."""
        _training_wizard_controller_for(self).open_training_wizard(
            initial_weights=initial_weights,
            initial_backend=initial_backend,
            dataset_path=dataset_path,
        )

    def _on_training_requested(self, config: dict) -> None:
        """Handle training request from the wizard."""
        _training_wizard_controller_for(self).on_training_requested(config)

    def _start_yolo_training_from_wizard(self, config: dict) -> bool:
        """Start YOLO training with wizard configuration."""
        return _training_wizard_controller_for(self).start_yolo_training_from_wizard(
            config
        )

    def _start_dino_training_from_wizard(self, config: dict) -> bool:
        """Start DINO KPSEG training with wizard configuration."""
        return _training_wizard_controller_for(self).start_dino_training_from_wizard(
            config
        )

    def _start_maskrcnn_training_from_wizard(self, config: dict) -> bool:
        """Start Torchvision Mask R-CNN training with wizard configuration."""
        return _training_wizard_controller_for(
            self
        ).start_maskrcnn_training_from_wizard(config)

    def _start_keypoint_rcnn_training_from_wizard(self, config: dict) -> bool:
        """Start Torchvision Keypoint R-CNN training with wizard configuration."""
        return _training_wizard_controller_for(
            self
        ).start_keypoint_rcnn_training_from_wizard(config)

    def _start_rcnn_training_from_wizard(self, backend: str, config: dict) -> bool:
        """Delegate wizard Mask R-CNN / Keypoint R-CNN launches to the shared launcher."""
        return _training_wizard_controller_for(self).start_rcnn_training_from_wizard(
            backend, config
        )

    def _start_fastpose_training_from_wizard(self, config: dict) -> bool:
        """Delegate wizard Annolid FastPose launches to the shared launcher."""
        return _training_wizard_controller_for(
            self
        ).start_fastpose_training_from_wizard(config)

    def _start_behavior_classifier_training_from_wizard(self, config: dict) -> bool:
        """Delegate wizard Behavior Classifier launches to the shared launcher."""
        return _training_wizard_controller_for(
            self
        ).start_behavior_classifier_training_from_wizard(config)

    def _start_tcn_behavior_training_from_wizard(self, config: dict) -> bool:
        """Delegate wizard TCN Behavior launches to the shared launcher."""
        return _training_wizard_controller_for(
            self
        ).start_tcn_behavior_training_from_wizard(config)

    def _start_polygon_classifier_training_from_wizard(self, config: dict) -> bool:
        """Delegate wizard Polygon Classifier launches to the shared launcher."""
        return _training_wizard_controller_for(
            self
        ).start_polygon_classifier_training_from_wizard(config)

    def _open_training_dashboard(
        self,
        *,
        initial_tab: Optional[str] = None,
        run_dir: Optional[str | Path] = None,
        start_tensorboard: bool = False,
    ) -> None:
        """Open the unified Training Monitor & Visualization Dashboard."""
        _training_wizard_controller_for(self).open_training_dashboard(
            initial_tab=initial_tab,
            run_dir=run_dir,
            start_tensorboard=start_tensorboard,
        )

    def open_labeling_progress_dashboard(self) -> None:
        """Open the labeling progress dashboard (project stats + gamification)."""
        try:
            from annolid.gui.widgets.labeling_progress_dashboard import (
                LabelingProgressDashboardDialog,
            )

            dialog = getattr(self, "_labeling_progress_dashboard_dialog", None)
            if dialog is None:
                project_root = self.project_controller.get_current_project_path()
                annotation_root = None
                try:
                    annotation_root = self.project_controller.get_project_directory(
                        "annotations"
                    )
                except Exception:
                    annotation_root = None
                if project_root is None and getattr(self, "video_results_folder", None):
                    project_root = Path(self.video_results_folder).resolve()
                if annotation_root is None and getattr(self, "annotation_dir", None):
                    annotation_root = Path(self.annotation_dir).resolve()
                if project_root is None:
                    project_root = Path.cwd()
                if annotation_root is None:
                    annotation_root = project_root

                dialog = LabelingProgressDashboardDialog(
                    initial_project_root=project_root,
                    initial_annotation_root=annotation_root,
                    parent=self,
                )
                dialog.finished.connect(
                    lambda *_: setattr(
                        self, "_labeling_progress_dashboard_dialog", None
                    )
                )
                dialog.destroyed.connect(
                    lambda *_: setattr(
                        self, "_labeling_progress_dashboard_dialog", None
                    )
                )
                self._labeling_progress_dashboard_dialog = dialog

            dialog.show()
            dialog.setWindowState(dialog.windowState() & ~QtCore.Qt.WindowMinimized)
            dialog.raise_()
            dialog.activateWindow()
            QtWidgets.QApplication.processEvents()
        except Exception as exc:
            logger.debug("Could not open labeling progress dashboard: %s", exc)

    def open_inference_wizard(self, model_path: Optional[str] = None) -> None:
        """Open the inference wizard for running model predictions."""
        from annolid.gui.widgets.inference_wizard import InferenceWizard
        from annolid.yolo import discover_yolo_checkpoints

        video_path = self.video_file if self.video_file else None
        recent_models: list[str] = []
        seen: set[str] = set()

        def _append_model(candidate: Optional[str]) -> None:
            raw = str(candidate or "").strip()
            if not raw or raw in seen:
                return
            seen.add(raw)
            recent_models.append(raw)

        if model_path:
            _append_model(model_path)

        ai_mgr = getattr(self, "ai_model_manager", None)
        if ai_mgr is not None:
            try:
                current_weight = ai_mgr.get_current_weight()
                if current_weight and Path(current_weight).expanduser().is_file():
                    if not model_path:
                        model_path = str(Path(current_weight).expanduser().resolve())
                    _append_model(current_weight)
            except Exception as exc:
                logger.debug(
                    "Failed reading current weight from AI model manager: %s",
                    exc,
                    exc_info=True,
                )
            try:
                for cfg in ai_mgr.all_model_configs:
                    wf = str(getattr(cfg, "weight_file", "") or "").strip()
                    if wf and Path(wf).expanduser().is_file():
                        _append_model(wf)
            except Exception as exc:
                logger.debug(
                    "Failed reading model configs from AI model manager: %s",
                    exc,
                    exc_info=True,
                )

        try:
            for ckpt in discover_yolo_checkpoints(limit=12):
                _append_model(str(ckpt.path))
        except Exception as exc:
            logger.debug(
                "Failed discovering recent YOLO checkpoints: %s",
                exc,
                exc_info=True,
            )

        wizard = InferenceWizard(
            video_path=video_path,
            model_path=model_path,
            recent_models=recent_models,
            parent=self,
        )
        if hasattr(self, "open_colab_studio"):
            wizard.colab_requested.connect(
                lambda cfg: self.open_colab_studio(
                    initial_tab="predict", inference_config=cfg
                )
            )
        wizard.exec_()

    def open_polygon_classifier_workbench(
        self,
        *,
        initial_tab: str | None = None,
        initial_checkpoint: str | None = None,
    ) -> None:
        """Open the polygon classifier dataset/training/inference workbench."""
        from annolid.gui.widgets.polygon_classifier_workbench import (
            PolygonClassifierWorkbench,
        )

        source_dir = None
        if self.video_file:
            candidate = Path(self.video_file).with_suffix("")
            if candidate.is_dir():
                source_dir = str(candidate)

        dialog = getattr(self, "_polygon_classifier_workbench", None)
        if dialog is None:
            dialog = PolygonClassifierWorkbench(
                default_source_dir=source_dir,
                parent=self,
            )
            dialog.finished.connect(
                lambda *_: setattr(self, "_polygon_classifier_workbench", None)
            )
            dialog.destroyed.connect(
                lambda *_: setattr(self, "_polygon_classifier_workbench", None)
            )
            self._polygon_classifier_workbench = dialog

        if initial_checkpoint and hasattr(dialog, "set_inference_checkpoint"):
            dialog.set_inference_checkpoint(initial_checkpoint)
        if initial_tab and hasattr(dialog, "select_tab"):
            dialog.select_tab(initial_tab)

        dialog.show()
        dialog.setWindowState(dialog.windowState() & ~QtCore.Qt.WindowMinimized)
        dialog.raise_()
        dialog.activateWindow()

    def _load_labels(self, labels_csv_file):
        """Load labels from the given CSV file."""
        from annolid.gui.csv_table import read_csv_table

        self._df = read_csv_table(labels_csv_file)
        self._df.rename(columns={"Unnamed: 0": "frame_number"}, inplace=True)

    def _toggle_patch_similarity_tool(self, checked=False):
        controller = getattr(self, "dino_controller", None)
        if controller is None and hasattr(self, "ensure_dino_controller"):
            try:
                controller = self.ensure_dino_controller()
            except Exception:
                controller = None
        if controller is not None:
            controller.toggle_patch_similarity(checked)

    def _toggle_pca_map_tool(self, checked=False):
        controller = getattr(self, "dino_controller", None)
        if controller is None and hasattr(self, "ensure_dino_controller"):
            try:
                controller = self.ensure_dino_controller()
            except Exception:
                controller = None
        if controller is not None:
            controller.toggle_pca_map(checked)

    def _deactivate_pca_map(self):
        controller = getattr(self, "dino_controller", None)
        if controller is not None:
            controller.deactivate_pca_map()

    def _request_pca_map(self) -> None:
        controller = getattr(self, "dino_controller", None)
        if controller is None and hasattr(self, "ensure_dino_controller"):
            try:
                controller = self.ensure_dino_controller()
            except Exception:
                controller = None
        if controller is not None:
            controller.request_pca_map()

    def _open_patch_similarity_settings(self):
        controller = getattr(self, "dino_controller", None)
        if controller is None and hasattr(self, "ensure_dino_controller"):
            try:
                controller = self.ensure_dino_controller()
            except Exception:
                controller = None
        if controller is not None:
            controller.open_patch_similarity_settings()
