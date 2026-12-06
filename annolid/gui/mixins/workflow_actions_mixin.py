from __future__ import annotations

import os
import shutil
import threading
from pathlib import Path

from qtpy import QtCore, QtWidgets

from annolid.annotation import coco2labelme, labelme2coco
from annolid.gui.widgets.progressing_dialog import ProgressingWindow
from annolid.gui.widgets.training_dashboard import TrainingDashboardDialog
from annolid.gui.widgets.convert_coco_dialog import ConvertCOODialog
from annolid.gui.widgets.convert_coco2labelme_dialog import ConvertCOCO2LabelMeDialog
from annolid.gui.widgets.glitter2_dialog import Glitter2Dialog
from annolid.utils.logger import logger


class _QualityControlExportWorker(QtCore.QObject):
    """Background worker exporting tracking CSV frames to LabelMe JSON without blocking UI."""

    progress = QtCore.Signal(int, str)
    finished = QtCore.Signal(int, bool, str)

    def __init__(
        self,
        *,
        video_file: str,
        tracking_results: str,
        output_dir: str,
        skip_frames: int = 30,
        keypoint_area_threshold: int = 265,
        key_frames: bool = False,
        swap_left_right: bool = False,
        score_threshold: float = 0.01,
    ) -> None:
        super().__init__()
        self._video_file = str(video_file)
        self._tracking_results = str(tracking_results)
        self._output_dir = str(output_dir)
        self._skip_frames = max(1, int(skip_frames or 1))
        self._keypoint_area_threshold = int(keypoint_area_threshold)
        self._key_frames = bool(key_frames)
        self._swap_left_right = bool(swap_left_right)
        self._score_threshold = float(score_threshold)
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    @QtCore.Slot()
    def run(self) -> None:
        from annolid.postprocessing.quality_control import TracksResults

        exported_count = 0
        error_message = ""
        cancelled = False
        try:
            with TracksResults(self._video_file, self._tracking_results) as trs:
                for pct, msg in trs.to_labelme_json(
                    self._output_dir,
                    keypoint_area_threshold=self._keypoint_area_threshold,
                    key_frames=self._key_frames,
                    skip_frames=self._skip_frames,
                    swap_left_right_by_arena_half=self._swap_left_right,
                    score_threshold=self._score_threshold,
                    cancel_check=self._cancel_event.is_set,
                ):
                    msg_str = str(msg or "")
                    if msg_str.endswith(".json"):
                        exported_count += 1
                    elif msg_str == "Cancelled":
                        cancelled = True
                        break
                    self.progress.emit(int(round(float(pct))), msg_str)
                    if self._cancel_event.is_set():
                        trs.stop()
                        cancelled = True
                        break
        except Exception as exc:
            logger.exception("Quality Control LabelMe conversion failed")
            error_message = str(exc) or exc.__class__.__name__
        finally:
            self.finished.emit(
                exported_count,
                bool(cancelled or self._cancel_event.is_set()),
                error_message,
            )


class _QualityControlExportBridge(QtCore.QObject):
    """Main-thread QObject receiver ensuring Qt widgets are updated on the GUI thread."""

    def __init__(self, on_progress, on_finished, parent=None) -> None:
        super().__init__(parent)
        self._on_progress = on_progress
        self._on_finished = on_finished

    @QtCore.Slot(int, str)
    def handle_progress(self, pct: int, label: str) -> None:
        self._on_progress(pct, label)

    @QtCore.Slot(int, bool, str)
    def handle_finished(
        self, exported_count: int, cancelled: bool, error_message: str
    ) -> None:
        self._on_finished(exported_count, cancelled, error_message)


class _Glitter2ExportWorker(QtCore.QObject):
    """Background worker executing Glitter2 NIX export without blocking the UI thread."""

    progress = QtCore.Signal(int, int, str)
    finished = QtCore.Signal(object, str)

    def __init__(self, export_kwargs: dict[str, object]) -> None:
        super().__init__()
        self._export_kwargs = dict(export_kwargs)
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    @QtCore.Slot()
    def run(self) -> None:
        from annolid.services.export import export_glitter2_nix

        result = None
        error_message = ""
        try:
            result = export_glitter2_nix(
                **self._export_kwargs,
                progress_callback=lambda done, total, msg: self.progress.emit(
                    int(done), int(total), str(msg)
                ),
                cancel_check=self._cancel_event.is_set,
            )
        except Exception as exc:
            logger.exception("Glitter2 NIX export failed")
            error_message = str(exc) or exc.__class__.__name__
        finally:
            self.finished.emit(result, error_message)


class _Glitter2ExportBridge(QtCore.QObject):
    """Main-thread QObject receiver ensuring Qt widgets are only touched on the UI thread."""

    def __init__(self, on_progress, on_finished, parent=None) -> None:
        super().__init__(parent)
        self._on_progress = on_progress
        self._on_finished = on_finished

    @QtCore.Slot(int, int, str)
    def handle_progress(self, done: int, total: int, label: str) -> None:
        self._on_progress(done, total, label)

    @QtCore.Slot(object, str)
    def handle_finished(self, result: object, error_message: str) -> None:
        self._on_finished(result, error_message)


class WorkflowActionsMixin:
    """Dataset/training/post-processing action helpers."""

    def coco(self):
        """Convert Labelme annotations to COCO format."""
        coco_dlg = ConvertCOODialog(annotation_dir=self.annotation_dir)
        output_dir = None
        labels_file = None
        input_anno_dir = None
        num_train_frames = 0.7
        output_mode = "segmentation"
        pose_schema_path = None
        if coco_dlg.exec_():
            input_anno_dir = coco_dlg.annotation_dir
            labels_file = coco_dlg.label_list_text
            output_dir = coco_dlg.out_dir
            num_train_frames = coco_dlg.num_train_frames
            output_mode = coco_dlg.output_mode
            pose_schema_path = getattr(coco_dlg, "pose_schema_path", None)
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

        label_gen = labelme2coco.convert(
            str(input_anno_dir),
            output_annotated_dir=str(export_dir),
            labels_file=labels_file,
            train_valid_split=num_train_frames,
            output_mode=output_mode,
            pose_schema_path=pose_schema_path,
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

    def coco_to_labelme(self):
        """Convert a COCO annotations directory into a LabelMe dataset."""
        start_dir = str(
            self.annotation_dir or self.output_dir or self.lastOpenDir or Path.home()
        )
        dlg = ConvertCOCO2LabelMeDialog(self, start_dir=start_dir)
        if not dlg.exec_() or dlg.config is None:
            return
        cfg = dlg.config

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
        dialog = self.open_training_dashboard(initial_tab="monitor")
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
                parent=self,
            )
            open_dir_fn = getattr(self, "importDirImages", None)
            if callable(open_dir_fn):
                dialog.openPredictionsRequested.connect(open_dir_fn)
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
            QtCore.QTimer.singleShot(0, dialog._on_run_preview_clicked)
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
        from annolid.gui.widgets.quality_control_dialog import QualityControlDialog
        from annolid.postprocessing.quality_control import TracksResults

        existing_thread = getattr(self, "_qc_export_thread", None)
        if existing_thread is not None:
            try:
                if existing_thread.isRunning():
                    QtWidgets.QMessageBox.information(
                        self,
                        "Quality Control Export",
                        "A Quality Control conversion is already in progress.",
                    )
                    return False
            except RuntimeError:
                self._qc_export_thread = None

        initial_video = None
        raw_video = str(getattr(self, "video_file", "") or "").strip()
        if raw_video and Path(raw_video).is_file():
            initial_video = raw_video
        suffix = str(
            getattr(self, "_pred_res_folder_suffix", "_pred_res") or "_pred_res"
        )

        try:
            qc_dialog = QualityControlDialog(
                parent=self,
                initial_video_file=initial_video,
                default_output_suffix=suffix,
            )
        except TypeError:
            qc_dialog = QualityControlDialog()

        if not qc_dialog.exec_():
            return False

        video_file = str(getattr(qc_dialog, "video_file", "") or "").strip() or None
        tracking_results = (
            str(getattr(qc_dialog, "tracking_results", "") or "").strip() or None
        )
        skip_num_frames = max(1, int(getattr(qc_dialog, "skip_num_frames", 30) or 30))
        score_threshold = float(getattr(qc_dialog, "score_threshold", 0.01))
        keypoint_area_threshold = int(
            getattr(qc_dialog, "keypoint_area_threshold", 265)
        )
        key_frames = bool(getattr(qc_dialog, "key_frames", False))
        swap_left_right = bool(getattr(qc_dialog, "swap_left_right", False))
        explicit_out = str(getattr(qc_dialog, "output_dir", "") or "").strip() or None

        if video_file is None or tracking_results is None:
            QtWidgets.QMessageBox.about(
                self,
                "No input video or tracking results",
                "Please select both a video file and tracking results first.",
            )
            return False

        out_dir = (
            Path(explicit_out).expanduser()
            if explicit_out
            else Path(f"{str(Path(video_file).with_suffix(''))}{suffix}")
        )
        out_dir.mkdir(exist_ok=True, parents=True)

        if not async_export:
            exported_count = 0
            try:
                with TracksResults(video_file, tracking_results) as trs:
                    for _pct, msg in trs.to_labelme_json(
                        str(out_dir),
                        keypoint_area_threshold=keypoint_area_threshold,
                        key_frames=key_frames,
                        skip_frames=skip_num_frames,
                        swap_left_right_by_arena_half=swap_left_right,
                        score_threshold=score_threshold,
                    ):
                        if str(msg or "").endswith(".json"):
                            exported_count += 1
            except Exception as exc:
                self._handle_qc_export_result(
                    out_dir, 0, cancelled=False, error_message=str(exc)
                )
                return False
            self._handle_qc_export_result(
                out_dir, exported_count, cancelled=False, error_message=""
            )
            return exported_count > 0

        worker = _QualityControlExportWorker(
            video_file=video_file,
            tracking_results=tracking_results,
            output_dir=str(out_dir),
            skip_frames=skip_num_frames,
            keypoint_area_threshold=keypoint_area_threshold,
            key_frames=key_frames,
            swap_left_right=swap_left_right,
            score_threshold=score_threshold,
        )
        thread = QtCore.QThread(self)
        worker.moveToThread(thread)

        progress = QtWidgets.QProgressDialog(
            "Converting tracking results to LabelMe frames…",
            "Cancel",
            0,
            100,
            self,
        )
        progress.setWindowTitle("Quality Control Export")
        progress.setWindowModality(QtCore.Qt.WindowModal)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setMinimumDuration(0)
        progress.canceled.connect(worker.cancel, QtCore.Qt.DirectConnection)

        def _on_progress(pct: int, label: str) -> None:
            if getattr(self, "_qc_export_progress", None) is not progress:
                return
            try:
                progress.setValue(max(0, min(100, int(pct))))
                if label:
                    progress.setLabelText(f"Exporting for QC: {label}")
            except RuntimeError:
                pass

        def _on_finished(
            exported_count: int, cancelled: bool, error_message: str
        ) -> None:
            if getattr(self, "_qc_export_progress", None) is progress:
                self._qc_export_progress = None
            try:
                progress.canceled.disconnect()
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "QC export progress canceled signal already disconnected",
                    exc_info=True,
                )
            try:
                progress.close()
                progress.deleteLater()
            except RuntimeError:
                pass

            if getattr(self, "_qc_export_thread", None) is thread:
                self._qc_export_thread = None
            if getattr(self, "_qc_export_worker", None) is worker:
                self._qc_export_worker = None
            if getattr(self, "_qc_export_bridge", None) is bridge:
                self._qc_export_bridge = None
            try:
                thread.quit()
                thread.wait(2000)
                thread.deleteLater()
            except RuntimeError:
                pass
            try:
                worker.deleteLater()
            except RuntimeError:
                pass
            try:
                bridge.deleteLater()
            except RuntimeError:
                pass

            self._handle_qc_export_result(
                out_dir,
                exported_count,
                cancelled=cancelled,
                error_message=error_message,
            )

        bridge = _QualityControlExportBridge(_on_progress, _on_finished, parent=self)
        worker.progress.connect(bridge.handle_progress, QtCore.Qt.QueuedConnection)
        worker.finished.connect(bridge.handle_finished, QtCore.Qt.QueuedConnection)
        thread.started.connect(worker.run)

        self._qc_export_worker = worker
        self._qc_export_thread = thread
        self._qc_export_bridge = bridge
        self._qc_export_progress = progress
        progress.show()
        thread.start()
        return True

    def _handle_qc_export_result(
        self,
        out_dir: Path,
        exported_count: int,
        *,
        cancelled: bool = False,
        error_message: str = "",
    ) -> None:
        status_bar = self.statusBar() if hasattr(self, "statusBar") else None
        if cancelled:
            if status_bar is not None:
                status_bar.showMessage("Quality Control export cancelled.", 4000)
            return
        if error_message:
            if status_bar is not None:
                status_bar.showMessage("Quality Control export failed.", 4000)
            QtWidgets.QMessageBox.critical(
                self,
                "Quality Control Export Failed",
                f"Failed to convert tracking results to LabelMe:\n{error_message}",
            )
            return
        if exported_count <= 0:
            if status_bar is not None:
                status_bar.showMessage(
                    "Quality Control export produced 0 frames.", 4000
                )
            QtWidgets.QMessageBox.information(
                self,
                "Quality Control Export",
                "No frames matched the selected sampling interval and confidence threshold.",
            )
            return
        if status_bar is not None:
            status_bar.showMessage(
                f"Exported {exported_count} frame(s) to {out_dir}.", 5000
            )
        self.importDirImages(str(out_dir))

    def glitter2(self, *, async_export: bool = True):
        """
        Overlay predicted masks and bboxes on the inference video
        and convert to Glitter2 NIX CSV format:
        https://github.com/matham/glitter2
        """
        existing_thread = getattr(self, "_glitter2_export_thread", None)
        if existing_thread is not None:
            try:
                if existing_thread.isRunning():
                    QtWidgets.QMessageBox.information(
                        self,
                        "Glitter2 Export",
                        "A Glitter2 export is already in progress.",
                    )
                    return False
            except RuntimeError:
                self._glitter2_export_thread = None

        initial_video = None
        raw_video = str(getattr(self, "video_file", "") or "").strip()
        if raw_video and Path(raw_video).is_file():
            initial_video = raw_video

        try:
            g_dialog = Glitter2Dialog(parent=self, initial_video_file=initial_video)
        except TypeError:
            g_dialog = Glitter2Dialog()

        if not g_dialog.exec_():
            return False

        video_file = str(getattr(g_dialog, "video_file", "") or "").strip() or None
        tracking_results = (
            str(getattr(g_dialog, "tracking_results", "") or "").strip() or None
        )
        out_nix_csv_file = (
            str(getattr(g_dialog, "out_nix_csv_file", "") or "").strip() or None
        )
        zone_info_json = (
            str(getattr(g_dialog, "zone_info_json", "") or "").strip() or None
        )
        score_threshold = getattr(g_dialog, "score_threshold", None)
        motion_threshold = getattr(g_dialog, "motion_threshold", None)
        pretrained_model = (
            str(getattr(g_dialog, "pretrained_model", "") or "").strip() or None
        )
        subject_names = getattr(g_dialog, "subject_names", None)
        behavior_names = getattr(g_dialog, "behaviors", None)
        overlay_mask = bool(getattr(g_dialog, "overlay_mask", True))
        write_video = bool(getattr(g_dialog, "write_video", True))
        swap_left_right = bool(getattr(g_dialog, "swap_left_right", True))

        if video_file is None or tracking_results is None:
            QtWidgets.QMessageBox.about(
                self,
                "No input video or tracking results",
                "Please select both a video file and tracking results first.",
            )
            return False

        from annolid.services.export import (
            default_glitter2_nix_csv_path,
            export_glitter2_nix,
        )

        if out_nix_csv_file is None:
            out_nix_csv_file = str(default_glitter2_nix_csv_path(tracking_results))

        export_kwargs: dict[str, object] = {
            "video_file": video_file,
            "tracking_results": tracking_results,
            "out_nix_csv_file": out_nix_csv_file,
            "zone_info": zone_info_json,
            "overlay_mask": overlay_mask,
            "score_threshold": score_threshold,
            "motion_threshold": motion_threshold,
            "pretrained_model": pretrained_model,
            "subject_names": subject_names,
            "behavior_names": behavior_names,
            "write_video": write_video,
            "show_window": False,
            "swap_left_right": swap_left_right,
        }

        if not async_export:
            try:
                result = export_glitter2_nix(**export_kwargs)
            except Exception as exc:
                logger.exception("Glitter2 NIX export failed")
                QtWidgets.QMessageBox.critical(
                    self,
                    "Glitter2 Export Failed",
                    f"Glitter2 export failed:\n{exc}",
                )
                return False
            self._handle_glitter2_export_result(result, error_message="")
            return not bool(getattr(result, "cancelled", False))

        worker = _Glitter2ExportWorker(export_kwargs)
        thread = QtCore.QThread(self)
        worker.moveToThread(thread)

        progress = QtWidgets.QProgressDialog(
            "Preparing Glitter2 NIX export…",
            "Cancel",
            0,
            0,
            self,
        )
        progress.setWindowTitle("Glitter2 Export")
        progress.setWindowModality(QtCore.Qt.WindowModal)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setMinimumDuration(0)
        progress.canceled.connect(worker.cancel, QtCore.Qt.DirectConnection)

        def _on_progress(done: int, total: int, label: str) -> None:
            if getattr(self, "_glitter2_export_progress", None) is not progress:
                return
            try:
                if total > 0:
                    if progress.maximum() != total:
                        progress.setRange(0, total)
                    progress.setValue(min(done, total))
                if label:
                    progress.setLabelText(label)
            except RuntimeError:
                pass

        def _on_finished(result: object, error_message: str) -> None:
            cancelled = worker.is_cancelled() or bool(
                getattr(result, "cancelled", False)
            )
            if getattr(self, "_glitter2_export_progress", None) is progress:
                self._glitter2_export_progress = None
            try:
                progress.canceled.disconnect()
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Glitter2 export progress canceled signal already disconnected",
                    exc_info=True,
                )
            try:
                progress.close()
                progress.deleteLater()
            except RuntimeError:
                pass

            if getattr(self, "_glitter2_export_thread", None) is thread:
                self._glitter2_export_thread = None
            if getattr(self, "_glitter2_export_worker", None) is worker:
                self._glitter2_export_worker = None
            if getattr(self, "_glitter2_export_bridge", None) is bridge:
                self._glitter2_export_bridge = None
            try:
                thread.quit()
                thread.wait(2000)
                thread.deleteLater()
            except RuntimeError:
                pass
            try:
                worker.deleteLater()
            except RuntimeError:
                pass
            try:
                bridge.deleteLater()
            except RuntimeError:
                pass

            self._handle_glitter2_export_result(
                result,
                error_message=error_message,
                cancelled=cancelled,
            )

        bridge = _Glitter2ExportBridge(_on_progress, _on_finished, parent=self)
        worker.progress.connect(bridge.handle_progress, QtCore.Qt.QueuedConnection)
        worker.finished.connect(bridge.handle_finished, QtCore.Qt.QueuedConnection)
        thread.started.connect(worker.run)

        self._glitter2_export_worker = worker
        self._glitter2_export_thread = thread
        self._glitter2_export_bridge = bridge
        self._glitter2_export_progress = progress
        progress.show()
        thread.start()
        return True

    def _handle_glitter2_export_result(
        self,
        result: object,
        *,
        error_message: str = "",
        cancelled: bool = False,
    ) -> None:
        status_bar = self.statusBar() if hasattr(self, "statusBar") else None
        if cancelled or bool(getattr(result, "cancelled", False)):
            if status_bar is not None:
                status_bar.showMessage("Glitter2 export cancelled.", 4000)
            return

        if error_message:
            if status_bar is not None:
                status_bar.showMessage("Glitter2 export failed.", 4000)
            QtWidgets.QMessageBox.critical(
                self,
                "Glitter2 Export Failed",
                f"Glitter2 export failed:\n{error_message}",
            )
            return

        lines = ["Glitter2 export finished."]
        nix_csv = getattr(result, "nix_csv_path", None)
        tracked_video = getattr(result, "tracked_video_path", None)
        motion_csv = getattr(result, "motion_csv_path", None)
        frames_processed = getattr(result, "frames_processed", None)
        warnings = list(getattr(result, "warnings", None) or ())

        if nix_csv is not None:
            lines.append(f"NIX CSV: {nix_csv}")
        if tracked_video is not None:
            lines.append(f"Tracked video: {tracked_video}")
        if motion_csv is not None:
            lines.append(f"Motion CSV: {motion_csv}")
        if frames_processed is not None:
            lines.append(f"Frames processed: {frames_processed}")
        if warnings:
            lines.append("")
            lines.append("Warnings:")
            for warning in warnings:
                lines.append(f"- {warning}")

        if status_bar is not None:
            status_bar.showMessage("Glitter2 export completed.", 4000)
        QtWidgets.QMessageBox.information(
            self,
            "Glitter2 Export Finished",
            "\n".join(lines),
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
