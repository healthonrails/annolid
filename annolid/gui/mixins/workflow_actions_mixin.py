from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

from qtpy import QtCore, QtWidgets

from annolid.annotation import coco2labelme, labelme2coco
from annolid.gui.controllers._binding import resolve_window_controller
from annolid.gui.controllers.export_workflow_controller import (
    ExportWorkflowController,
    _Glitter2ExportBridge,
    _Glitter2ExportWorker,
    _QualityControlExportBridge,
    _QualityControlExportWorker,
)
from annolid.gui.widgets.progressing_dialog import ProgressingWindow
from annolid.gui.widgets.training_dashboard import TrainingDashboardDialog
from annolid.gui.widgets.convert_coco_dialog import ConvertCOODialog
from annolid.gui.widgets.convert_coco2labelme_dialog import ConvertCOCO2LabelMeDialog
from annolid.gui.widgets.glitter2_dialog import Glitter2Dialog
from annolid.gui.qt_threads import safe_single_shot
from annolid.utils.logger import logger

__all__ = [
    "WorkflowActionsMixin",
    "_Glitter2ExportBridge",
    "_Glitter2ExportWorker",
    "_QualityControlExportBridge",
    "_QualityControlExportWorker",
]


def _export_workflow_controller_for(window: object) -> ExportWorkflowController:
    return resolve_window_controller(
        window,
        mixin_cls=WorkflowActionsMixin,
        prop_name="export_workflow_controller",
        cache_attr="_export_workflow_controller",
        factory=ExportWorkflowController,
    )


class WorkflowActionsMixin:
    """Dataset/training/post-processing action helpers."""

    @property
    def export_workflow_controller(self) -> ExportWorkflowController:
        return _export_workflow_controller_for(self)

    def coco(self):
        """Convert Labelme annotations to COCO format."""
        coco_dlg = ConvertCOODialog(annotation_dir=self.annotation_dir)
        output_dir = None
        labels_file = None
        input_anno_dir = None
        num_train_frames = 0.7
        output_mode = "segmentation"
        pose_schema_path = None
        recursive = False
        if coco_dlg.exec_():
            input_anno_dir = coco_dlg.annotation_dir
            labels_file = coco_dlg.label_list_text
            output_dir = coco_dlg.out_dir
            num_train_frames = coco_dlg.num_train_frames
            output_mode = coco_dlg.output_mode
            pose_schema_path = getattr(coco_dlg, "pose_schema_path", None)
            recursive = bool(getattr(coco_dlg, "recursive", False))
        else:
            return

        if input_anno_dir is None:
            QtWidgets.QMessageBox.about(
                self,
                "No input file or directory",
                "Please select an annotation file or directory first.",
            )
            return

        if output_dir is None:
            export_dir = Path(input_anno_dir).parent / (
                Path(input_anno_dir).name + "_coco_dataset"
            )
        else:
            export_dir = Path(output_dir)
        self.output_dir = str(export_dir)

        ensure_mgr = getattr(self, "ensure_background_task_manager", None)
        if callable(ensure_mgr):
            self._start_coco_export_background_task(
                input_anno_dir=str(input_anno_dir),
                export_dir=export_dir,
                labels_file=labels_file,
                num_train_frames=num_train_frames,
                output_mode=output_mode,
                pose_schema_path=pose_schema_path,
                recursive=recursive,
            )
            return

        label_gen = labelme2coco.convert(
            str(input_anno_dir),
            output_annotated_dir=str(export_dir),
            labels_file=labels_file,
            train_valid_split=num_train_frames,
            output_mode=output_mode,
            pose_schema_path=pose_schema_path,
            recursive=recursive,
        )
        pw = ProgressingWindow(label_gen)
        pw.exec_()
        if (
            getattr(pw, "runner_thread", None) is not None
            and pw.runner_thread.isRunning()
        ):
            pw.runner_thread.requestInterruption()
            pw.runner_thread.quit()
            pw.runner_thread.wait(2000)

        self.statusBar().showMessage(self.tr("%s ...") % "converting")
        QtWidgets.QMessageBox.about(
            self,
            "Finished",
            (
                f"COCO export finished.\n\n"
                f"Output: {str(export_dir)}\n"
                f"Train split: {int(round(float(num_train_frames) * 100))}%\n"
                f"Mode: {output_mode}"
            ),
        )
        self.statusBar().showMessage(self.tr("%s Done.") % "converting")
        try:
            shutil.make_archive(
                str(export_dir),
                "zip",
                str(export_dir.parent),
                export_dir.name,
            )
        except Exception as exc:
            logger.warning(
                "Failed to create COCO zip archive for %s: %s", export_dir, exc
            )

    def _start_coco_export_background_task(
        self,
        *,
        input_anno_dir: str,
        export_dir: Path,
        labels_file: Any,
        num_train_frames: float,
        output_mode: str,
        pose_schema_path: Any,
        recursive: bool = False,
    ) -> str:
        """Run COCO conversion and zip archival asynchronously in BackgroundTaskManager."""
        manager = self.ensure_background_task_manager()
        show_dock = getattr(self, "show_background_tasks_dock", None)
        if callable(show_dock):
            show_dock()

        status_bar_fn = getattr(self, "statusBar", None)
        if callable(status_bar_fn):
            try:
                sb = status_bar_fn()
                if sb is not None:
                    sb.showMessage(self.tr("%s ...") % "converting")
            except RuntimeError:
                logger.debug(
                    "Ignored statusBar update starting COCO export.", exc_info=True
                )

        def _worker(cancel_event, report_progress) -> dict[str, Any]:
            label_gen = labelme2coco.convert(
                str(input_anno_dir),
                output_annotated_dir=str(export_dir),
                labels_file=labels_file,
                train_valid_split=num_train_frames,
                output_mode=output_mode,
                pose_schema_path=pose_schema_path,
                recursive=bool(recursive),
            )
            steps = 0
            for pct, msg in label_gen:
                if cancel_event.is_set():
                    return {"cancelled": True, "steps": steps}
                steps += 1
                scaled_pct = min(95, max(0, int(int(pct) * 0.95)))
                report_progress(scaled_pct, str(msg))
            if cancel_event.is_set():
                return {"cancelled": True, "steps": steps}
            report_progress(97, f"Archiving {export_dir.name}.zip...")
            zip_path = None
            try:
                zip_path = shutil.make_archive(
                    str(export_dir),
                    "zip",
                    str(export_dir.parent),
                    export_dir.name,
                )
            except Exception as exc:
                logger.warning(
                    "Failed to create COCO zip archive for %s: %s", export_dir, exc
                )
            report_progress(100, f"COCO export finished: {export_dir.name}")
            return {
                "cancelled": False,
                "steps": steps,
                "export_dir": str(export_dir),
                "zip_path": zip_path,
            }

        def _on_result(payload: dict[str, Any]) -> None:
            if payload.get("cancelled"):
                return
            sb_fn = getattr(self, "statusBar", None)
            if callable(sb_fn):
                try:
                    sb = sb_fn()
                    if sb is not None:
                        sb.showMessage(
                            f"COCO export finished: {export_dir}",
                            6000,
                        )
                except RuntimeError:
                    logger.debug(
                        "Ignored statusBar update after COCO export teardown.",
                        exc_info=True,
                    )

        def _on_error(err: str) -> None:
            sb_fn = getattr(self, "statusBar", None)
            if callable(sb_fn):
                try:
                    sb = sb_fn()
                    if sb is not None:
                        sb.showMessage(f"COCO export failed: {err}", 8000)
                except RuntimeError:
                    logger.debug(
                        "Ignored statusBar error update after COCO export teardown.",
                        exc_info=True,
                    )

        return manager.submit(
            f"COCO Export ({export_dir.name})",
            _worker,
            category="export",
            output_path=export_dir,
            on_result=_on_result,
            on_error=_on_error,
        )

    def _start_coco_to_labelme_background_task(self, cfg: Any) -> str:
        """Convert COCO annotations into LabelMe dataset asynchronously via BackgroundTaskManager."""
        manager = self.ensure_background_task_manager()
        show_dock = getattr(self, "show_background_tasks_dock", None)
        if callable(show_dock):
            show_dock()

        out_dir = Path(cfg.output_dir)

        def _worker(cancel_event, report_progress) -> dict[str, Any]:
            if cancel_event.is_set():
                return {"cancelled": True, "output_path": str(out_dir)}
            report_progress(15, f"Converting COCO annotations to {out_dir.name}...")
            summary = coco2labelme.convert_coco_annotations_dir_to_labelme_dataset(
                cfg.annotations_dir,
                output_dir=cfg.output_dir,
                images_dir=cfg.images_dir,
                recursive=cfg.recursive,
                link_mode=cfg.link_mode,
                write_pose_schema=bool(getattr(cfg, "write_pose_schema", True)),
            )
            result = dict(summary) if isinstance(summary, dict) else {}
            result["output_path"] = str(out_dir)
            report_progress(
                100,
                f"Converted {result.get('converted_images', 0)} image(s), "
                f"{result.get('shapes_total', 0)} shape(s).",
            )
            return result

        def _on_result(summary: dict[str, Any]) -> None:
            if summary.get("cancelled"):
                return
            sb_fn = getattr(self, "statusBar", None)
            if callable(sb_fn):
                try:
                    sb = sb_fn()
                    if sb is not None:
                        sb.showMessage(
                            f"COCO to LabelMe finished: {summary.get('converted_images', 0)} image(s) -> {out_dir}",
                            6000,
                        )
                except RuntimeError:
                    logger.debug(
                        "Ignored statusBar update after COCO-to-LabelMe teardown.",
                        exc_info=True,
                    )

        def _on_error(err: str) -> None:
            sb_fn = getattr(self, "statusBar", None)
            if callable(sb_fn):
                try:
                    sb = sb_fn()
                    if sb is not None:
                        sb.showMessage(f"COCO to LabelMe failed: {err}", 8000)
                except RuntimeError:
                    logger.debug(
                        "Ignored statusBar error update after COCO-to-LabelMe teardown.",
                        exc_info=True,
                    )

        return manager.submit(
            f"COCO to LabelMe ({out_dir.name})",
            _worker,
            category="export",
            output_path=out_dir,
            on_result=_on_result,
            on_error=_on_error,
        )

    def coco_to_labelme(self):
        """Convert a COCO annotations directory into a LabelMe dataset."""
        start_dir = str(
            self.annotation_dir or self.output_dir or self.lastOpenDir or Path.home()
        )
        dlg = ConvertCOCO2LabelMeDialog(self, start_dir=start_dir)
        if not dlg.exec_() or dlg.config is None:
            return
        cfg = dlg.config

        ensure_mgr = getattr(self, "ensure_background_task_manager", None)
        if callable(ensure_mgr):
            self._start_coco_to_labelme_background_task(cfg)
            return

        try:
            summary = coco2labelme.convert_coco_annotations_dir_to_labelme_dataset(
                cfg.annotations_dir,
                output_dir=cfg.output_dir,
                images_dir=cfg.images_dir,
                recursive=cfg.recursive,
                link_mode=cfg.link_mode,
                write_pose_schema=bool(getattr(cfg, "write_pose_schema", True)),
            )
        except Exception as exc:
            QtWidgets.QMessageBox.critical(
                self, "COCO to LabelMe", f"Conversion failed:\n{exc}"
            )
            return

        QtWidgets.QMessageBox.information(
            self,
            "COCO to LabelMe",
            (
                f"Processed JSON files: {summary.get('json_files_total', 0)}\n"
                f"Converted images: {summary.get('converted_images', 0)} / "
                f"{summary.get('images_total', 0)}\n"
                f"Copied/linked images: {summary.get('copied_images', 0)}\n"
                f"Missing images: {summary.get('missing_images', 0)}\n"
                f"Total shapes: {summary.get('shapes_total', 0)}\n\n"
                f"Output dataset: {cfg.output_dir}"
            ),
        )

    def open_training_dashboard(
        self,
        *,
        initial_tab: str | None = None,
        run_dir: str | Path | None = None,
        start_tensorboard: bool = False,
        open_projector: bool = False,
    ) -> TrainingDashboardDialog:
        """Open (or raise) the unified Training Monitor & Visualization Dashboard."""
        dialog = getattr(self, "_training_dashboard_dialog", None)
        if dialog is None:
            yolo_manager = (
                self.ensure_yolo_training_manager()
                if hasattr(self, "ensure_yolo_training_manager")
                else getattr(self, "yolo_training_manager", None)
            )
            dino_manager = (
                self.ensure_dino_kpseg_training_manager()
                if hasattr(self, "ensure_dino_kpseg_training_manager")
                else getattr(self, "dino_kpseg_training_manager", None)
            )
            dialog = TrainingDashboardDialog(settings=self.settings, parent=None)
            if yolo_manager is not None:
                dialog.dashboard.register_training_manager(yolo_manager)
            if dino_manager is not None:
                dialog.dashboard.register_training_manager(dino_manager)
            if hasattr(dialog.dashboard, "train_model_requested"):

                def _on_train_model_requested(mode: str) -> None:
                    if mode == "fastpose_studio" and hasattr(
                        self, "open_fastpose_studio"
                    ):
                        self.open_fastpose_studio(initial_tab="train")
                    elif mode == "dialog" and hasattr(self, "models"):
                        self.models()
                    elif hasattr(self, "open_training_wizard"):
                        self.open_training_wizard()
                    elif hasattr(self, "models"):
                        self.models()

                dialog.dashboard.train_model_requested.connect(
                    _on_train_model_requested
                )
            dialog.finished.connect(
                lambda *_: setattr(self, "_training_dashboard_dialog", None)
            )
            dialog.destroyed.connect(
                lambda *_: setattr(self, "_training_dashboard_dialog", None)
            )
            self._training_dashboard_dialog = dialog

        try:
            dialog.show()
            dialog.setWindowState(dialog.windowState() & ~QtCore.Qt.WindowMinimized)
            dialog.raise_()
            dialog.activateWindow()
            QtWidgets.QApplication.processEvents()
        except (RuntimeError, TypeError, AttributeError):
            logger.debug(
                "Failed showing or activating training dashboard dialog", exc_info=True
            )

        if run_dir is not None:
            try:
                dialog.dashboard.select_run_dir(run_dir)
            except (RuntimeError, OSError, ValueError, TypeError, AttributeError):
                logger.debug(
                    "Failed selecting run_dir %s in training dashboard",
                    run_dir,
                    exc_info=True,
                )
        else:
            try:
                dialog.dashboard._refresh_runs_list()
            except (RuntimeError, OSError, ValueError, TypeError, AttributeError):
                logger.debug(
                    "Failed refreshing training dashboard runs list", exc_info=True
                )

        if initial_tab:
            try:
                dialog.dashboard.select_tab(initial_tab)
            except (RuntimeError, ValueError, TypeError, AttributeError):
                logger.debug(
                    "Failed selecting training dashboard tab %r",
                    initial_tab,
                    exc_info=True,
                )

        if start_tensorboard or open_projector:
            try:
                dialog.dashboard.start_tensorboard_for_current_scope(
                    open_projector=bool(open_projector),
                    switch_to_tab=True,
                )
            except (RuntimeError, OSError, ValueError, TypeError, AttributeError):
                logger.debug(
                    "Failed starting TensorBoard from training dashboard",
                    exc_info=True,
                )

        return dialog

    def visualization(self):
        """Open the unified Training Monitor & Visualization Dashboard."""
        return self.open_training_dashboard(initial_tab="monitor")

    @QtCore.Slot(object)
    def _show_training_dashboard_for_training(self, payload: object) -> None:
        """Auto-open the training dashboard window when training starts."""
        if isinstance(payload, dict) and payload.get("open_dashboard") is False:
            return
        was_open = getattr(self, "_training_dashboard_dialog", None) is not None
        dialog = self.open_training_dashboard(initial_tab="monitor")
        sender_fn = getattr(self, "sender", None)
        sender_obj = sender_fn() if callable(sender_fn) else None
        registered_managers = getattr(dialog.dashboard, "_training_managers", ())
        if was_open and sender_obj is not None and sender_obj in registered_managers:
            return
        try:
            dialog.dashboard._on_training_started(payload)
        except (RuntimeError, ValueError, TypeError, AttributeError):
            logger.debug(
                "Failed forwarding training-started payload to dashboard",
                exc_info=True,
            )

    def open_colab_studio(
        self,
        *,
        initial_tab: str = "auth",
        training_config: dict | None = None,
        inference_config: dict | None = None,
    ):
        """Open the Google Colab Studio dialog for auth, training, and inference."""
        from annolid.gui.widgets.colab_dialog import ColabStudioDialog

        dialog = getattr(self, "_colab_studio_dialog", None)
        if dialog is None:
            dataset_path = None
            video_file = str(getattr(self, "video_file", "") or "").strip() or None
            if video_file:
                candidate = Path(video_file).with_suffix("") / "data.yaml"
                if candidate.is_file():
                    dataset_path = str(candidate)
            if dataset_path is None and getattr(self, "annotation_dir", None):
                ann_dir = Path(str(self.annotation_dir))
                if (ann_dir / "data.yaml").is_file():
                    dataset_path = str(ann_dir / "data.yaml")
                elif ann_dir.is_dir():
                    dataset_path = str(ann_dir)

            dialog = ColabStudioDialog(
                initial_dataset_path=dataset_path,
                initial_video_path=video_file,
                initial_tab=initial_tab,
                auto_refresh_account=not bool(os.environ.get("PYTEST_CURRENT_TEST")),
                parent=None,
            )
            dialog.openPredictionsRequested.connect(self._open_colab_predictions_target)
            if hasattr(dialog, "openTrainingDashboardRequested"):
                dialog.openTrainingDashboardRequested.connect(
                    lambda run_dir: self.open_training_dashboard(
                        initial_tab="monitor", run_dir=run_dir
                    )
                )
            dialog.finished.connect(
                lambda *_: setattr(self, "_colab_studio_dialog", None)
            )
            dialog.destroyed.connect(
                lambda *_: setattr(self, "_colab_studio_dialog", None)
            )
            self._colab_studio_dialog = dialog
        else:
            dialog.select_tab(initial_tab)

        if training_config:
            dialog.prefill_training_config(dict(training_config))
        if inference_config:
            dialog.prefill_inference_config(dict(inference_config))

        dialog.show()
        dialog.setWindowState(dialog.windowState() & ~QtCore.Qt.WindowMinimized)
        dialog.raise_()
        dialog.activateWindow()
        return dialog

    def _open_colab_predictions_target(self, target_path: str) -> None:
        """Open a downloaded Colab output video, file, or prediction folder in Annolid."""
        raw = str(target_path or "").strip()
        if not raw:
            return
        path = Path(raw)
        video_suffixes = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
        if path.is_file() and path.suffix.lower() in video_suffixes:
            open_video_fn = getattr(self, "openVideo", None)
            if callable(open_video_fn):
                open_video_fn(
                    from_video_list=True,
                    video_path=str(path),
                    programmatic_call=True,
                )
                self._bring_main_window_to_front()
                return
        if path.is_dir():
            open_dir_fn = getattr(self, "importDirImages", None)
            if callable(open_dir_fn):
                open_dir_fn(str(path))
                self._bring_main_window_to_front()
                return
        if path.is_file():
            load_file_fn = getattr(self, "loadFile", None)
            if callable(load_file_fn):
                load_file_fn(str(path))
                self._bring_main_window_to_front()

    def _bring_main_window_to_front(self) -> None:
        for attr in ("raise_", "activateWindow"):
            fn = getattr(self, attr, None)
            if callable(fn):
                fn()

    def train_on_colab(self):
        """Open Google Colab Studio (backward-compatible entry point for menu/toolbar)."""
        return self.open_colab_studio(initial_tab="train")

    def open_sim2real_studio(
        self,
        *,
        project_dir: str | None = None,
        initial_video_paths: list[str] | None = None,
    ):
        """Open Sim-to-Real Studio for example-video matching, 3D Mouse/Fly simulation, and Colab iteration."""
        from annolid.gui.widgets.sim2real_dialog import Sim2RealStudioDialog

        dialog = getattr(self, "_sim2real_studio_dialog", None)
        resolved_videos = [
            str(v).strip() for v in (initial_video_paths or []) if str(v).strip()
        ]
        if dialog is None:
            video_file = str(getattr(self, "video_file", "") or "").strip() or None
            initial_videos = resolved_videos or ([video_file] if video_file else None)
            colab_dlg = getattr(self, "_colab_studio_dialog", None)
            colab_svc = (
                getattr(colab_dlg, "_service", None) if colab_dlg is not None else None
            )
            dialog = Sim2RealStudioDialog(
                project_dir=project_dir,
                initial_video_paths=initial_videos,
                colab_service=colab_svc,
                parent=self,
            )
            dialog.finished.connect(
                lambda *_: setattr(self, "_sim2real_studio_dialog", None)
            )
            dialog.destroyed.connect(
                lambda *_: setattr(self, "_sim2real_studio_dialog", None)
            )
            self._sim2real_studio_dialog = dialog
        elif project_dir or resolved_videos:
            load_project = getattr(dialog, "load_project", None)
            if callable(load_project):
                load_project(
                    project_dir=project_dir,
                    initial_video_paths=resolved_videos or None,
                )

        dialog.show()
        dialog.setWindowState(dialog.windowState() & ~QtCore.Qt.WindowMinimized)
        dialog.raise_()
        dialog.activateWindow()
        return dialog

    def open_mouse_body_part_studio(
        self,
        *,
        selected_instance: str | None = None,
        auto_preview: bool = False,
    ):
        """Open the 3D Mouse Body-Part Registration (ANTs SyN) & Small MorphNet Studio."""
        from annolid.gui.widgets.mouse_body_part_studio_dialog import (
            MouseBodyPartStudioDialog,
        )

        dialog = getattr(self, "_mouse_body_part_studio_dialog", None)
        if dialog is None:
            video_file = str(getattr(self, "video_file", "") or "").strip() or None
            ann_dir = (
                str(getattr(self, "video_results_folder", "") or "").strip() or None
            )
            dialog = MouseBodyPartStudioDialog(
                main_window=self,
                initial_video_path=video_file,
                initial_annotation_dir=ann_dir,
                initial_instance_label=selected_instance,
                parent=self,
            )
            dialog.applyToCanvasRequested.connect(
                self.apply_estimated_mouse_body_parts_to_canvas
            )
            if hasattr(self, "_show_frame_on_canvas"):
                dialog.jumpToFrameRequested.connect(self._show_frame_on_canvas)
            dialog.finished.connect(
                lambda *_: setattr(self, "_mouse_body_part_studio_dialog", None)
            )
            dialog.destroyed.connect(
                lambda *_: setattr(self, "_mouse_body_part_studio_dialog", None)
            )
            self._mouse_body_part_studio_dialog = dialog
        else:
            dialog.refresh_instances_from_canvas(preferred_label=selected_instance)

        dialog.show()
        dialog.setWindowState(dialog.windowState() & ~QtCore.Qt.WindowMinimized)
        dialog.raise_()
        dialog.activateWindow()
        if auto_preview:
            safe_single_shot(dialog, 0, dialog._on_run_preview_clicked)
        return dialog

    def apply_estimated_mouse_body_parts_to_canvas(
        self,
        part_shapes: list[dict],
        keypoint_shapes: list[dict] | None = None,
        *,
        replace_existing_parts: bool = True,
    ) -> int:
        """Apply estimated mouse body-part polygons (and optional keypoints) to the canvas."""
        from annolid.annotation.shape_io import deserialize_shape_record
        from annolid.utils.body_part_shapes import (
            extract_body_part_parent_instance,
            is_body_part_shape_payload,
        )

        canvas = getattr(self, "canvas", None)
        if canvas is None:
            return 0
        incoming_dicts = [dict(s) for s in (part_shapes or ())] + [
            dict(s) for s in (keypoint_shapes or ())
        ]
        if not incoming_dicts:
            return 0

        target_parents = {
            str(s.get("parent_instance") or s.get("instance_label") or "").strip()
            for s in incoming_dicts
            if str(s.get("parent_instance") or s.get("instance_label") or "").strip()
        }
        has_incoming_kps = bool(keypoint_shapes)

        # Ensure an Undo baseline exists before mutating canvas shapes.
        if not getattr(canvas, "shapesBackups", None) and hasattr(
            canvas, "storeShapes"
        ):
            canvas.storeShapes()

        existing_shapes = list(getattr(canvas, "shapes", ()) or ())
        kept: list = []
        for sh in existing_shapes:
            if replace_existing_parts and is_body_part_shape_payload(sh):
                parent_lbl = extract_body_part_parent_instance(sh)
                if not target_parents or parent_lbl in target_parents:
                    continue
            if (
                replace_existing_parts
                and has_incoming_kps
                and str(getattr(sh, "description", "") or "") == "Mouse3DAtlasKeypoint"
            ):
                other = getattr(sh, "other_data", None) or {}
                kp_parent = str(
                    other.get("parent_instance") or other.get("instance_label") or ""
                ).strip()
                if not target_parents or kp_parent in target_parents:
                    continue
            kept.append(sh)

        normalized_dicts = [deserialize_shape_record(d) for d in incoming_dicts]
        new_shapes = self._materialize_label_shapes(normalized_dicts)
        merged = kept + new_shapes
        self.loadShapes(merged, replace=True)
        if hasattr(self, "setDirty"):
            self.setDirty()
        bar = self.statusBar() if hasattr(self, "statusBar") else None
        if bar is not None:
            bar.showMessage(
                self.tr(
                    "Added {n} estimated mouse body-part shape(s) to current frame."
                ).format(n=len(new_shapes)),
                5000,
            )
        return len(new_shapes)

    def quality_control(self, *, async_export: bool = True):
        return _export_workflow_controller_for(self).quality_control(
            async_export=async_export
        )

    def _handle_qc_export_result(
        self,
        out_dir: Path,
        exported_count: int,
        *,
        cancelled: bool = False,
        error_message: str = "",
    ) -> None:
        _export_workflow_controller_for(self).handle_qc_export_result(
            out_dir,
            exported_count,
            cancelled=cancelled,
            error_message=error_message,
        )

    def glitter2(self, *, async_export: bool = True):
        return _export_workflow_controller_for(self).glitter2(
            async_export=async_export,
            glitter2_dialog_cls=Glitter2Dialog,
        )

    def _handle_glitter2_export_result(
        self,
        result: object,
        *,
        error_message: str = "",
        cancelled: bool = False,
    ) -> None:
        _export_workflow_controller_for(self).handle_glitter2_export_result(
            result,
            error_message=error_message,
            cancelled=cancelled,
        )

    def run_sam3d_reconstruction(self):
        manager = getattr(self, "sam3d_manager", None)
        if manager is None and hasattr(self, "ensure_sam3d_manager"):
            try:
                manager = self.ensure_sam3d_manager()
            except Exception:
                manager = None
        if manager is not None:
            manager.run_sam3d_reconstruction()
