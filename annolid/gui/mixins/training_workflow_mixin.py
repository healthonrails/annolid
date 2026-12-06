from __future__ import annotations

import contextlib
import logging
import shlex
import subprocess
import threading
from pathlib import Path
from typing import Mapping, Optional, Sequence

from qtpy import QtCore, QtWidgets

from annolid.utils.runs import allocate_run_dir, shared_runs_root

logger = logging.getLogger(__name__)


class TrainingWorkflowMixin:
    """Frame selection/extraction and training workflow dialogs."""

    def _sync_label_queue_slider_marks(self, frames: Sequence[int]) -> None:
        """Render ``label_queue`` marks on the active video seekbar."""
        seekbar = getattr(self, "seekbar", None)
        if seekbar is None:
            return
        from annolid.gui.widgets.video_slider import VideoSliderMark

        total_frames = getattr(self, "num_frames", None)
        valid = sorted(
            {
                int(f)
                for f in (frames or ())
                if int(f) >= 0 and (total_frames is None or int(f) < int(total_frames))
            }
        )
        seekbar.blockSignals(True)
        try:
            seekbar.removeMarksByType("label_queue")
            for fidx in valid:
                seekbar.addMark(
                    VideoSliderMark(mark_type="label_queue", val=fidx), update=False
                )
        finally:
            seekbar.blockSignals(False)
        seekbar._update_visual_positions()
        seekbar.update()

    def _show_label_queue_dock(self) -> None:
        dock = getattr(self, "label_queue_dock", None)
        if dock is not None:
            dock.setVisible(True)
            dock.show()
            dock.raise_()

    def _queue_frames_for_labeling(
        self,
        frame_indices: Sequence[int],
        *,
        video_path: Optional[str | Path] = None,
        task: str = "general",
        algo: str = "custom",
        feature_backend: str = "none",
        reasons_by_frame: Optional[Mapping[int, str]] = None,
        scores_by_frame: Optional[Mapping[int, float]] = None,
        role: str = "custom",
        jump_to_first: bool = True,
    ) -> None:
        """Populate the interactive Label Queue dock with an explicit set of video frames."""
        target_video = video_path or getattr(self, "video_file", None)
        if not target_video:
            self.statusBar().showMessage(
                self.tr("Open a video to queue frames for labeling."), 4000
            )
            return
        from annolid.services.frame_selection import (
            build_selection_result_from_indices,
        )

        ann_dir = getattr(self, "video_results_folder", None) or getattr(
            self, "annotation_dir", None
        )
        result = build_selection_result_from_indices(
            target_video,
            frame_indices,
            task=task,
            algo=algo,
            feature_backend=feature_backend,
            annotation_dir=ann_dir,
            reasons_by_frame=reasons_by_frame,
            scores_by_frame=scores_by_frame,
            role=role,
            persist_queue_manifest=True,
        )
        self._activate_frame_selection_result(
            result, open_output_in_files=False, jump_to_first=jump_to_first
        )

    def _activate_frame_selection_result(
        self,
        result,
        *,
        open_output_in_files: bool = True,
        jump_to_first: bool = True,
    ) -> None:
        """Apply a completed ``FrameSelectionResult`` to the main window UI."""
        if not result.selected_items:
            QtWidgets.QMessageBox.information(
                self,
                self.tr("No Frames Selected"),
                self.tr("No matching frames were selected with the current settings."),
            )
            return

        if result.extract_images and result.output_dir:
            out_dir = str(result.output_dir)
            self.annotation_dir = out_dir
            self.statusBar().showMessage(
                self.tr("Extracted %s frames (%s · %s) to %s")
                % (
                    len(result.saved_paths),
                    result.algo,
                    result.feature_backend,
                    out_dir,
                ),
                6000,
            )
            QtWidgets.QMessageBox.information(
                self,
                self.tr("Frames Extracted"),
                self.tr("Extracted %s frame(s) (%s, %s) to:\n%s")
                % (
                    len(result.saved_paths),
                    result.algo,
                    result.feature_backend,
                    out_dir,
                ),
            )
            if open_output_in_files and hasattr(self, "importDirImages"):
                self.importDirImages(out_dir)
            return

        # Zero-extraction workflow: queue selected frames directly inside the video!
        current_video = getattr(self, "video_file", None)
        target_video = Path(result.video_path).expanduser().resolve()
        if (
            not current_video
            or Path(str(current_video)).expanduser().resolve() != target_video
        ):
            if hasattr(self, "openVideo"):
                self.openVideo(
                    from_video_list=True,
                    video_path=str(target_video),
                    programmatic_call=True,
                )

        queue_widget = getattr(self, "frame_selection_queue_widget", None)
        if queue_widget is not None:
            queue_widget.set_selection_result(result, persist=True)
            self._show_label_queue_dock()
            if jump_to_first:
                queue_widget.jump_to_next_unlabeled()
        else:
            self._sync_label_queue_slider_marks(result.selected_indices)
            if (
                jump_to_first
                and result.selected_indices
                and hasattr(self, "set_frame_number")
            ):
                self.set_frame_number(int(result.selected_indices[0]))

        cache_note = " (cached embeddings)" if result.embedding_cache_hit else ""
        self.statusBar().showMessage(
            self.tr(
                "Queued %s %s frames (%s · %s%s) — label directly in video without extracting PNGs."
            )
            % (
                len(result.selected_items),
                result.task,
                result.algo,
                result.feature_backend,
                cache_note,
            ),
            6000,
        )

    def frames(self):
        """Select or extract diverse frames for pose/segmentation labeling."""
        from annolid.gui.widgets.extract_frame_dialog import (
            ExtractFrameDialog,
            FrameSelectionWorker,
        )

        active_worker = getattr(self, "_frame_selection_worker", None)
        if active_worker is not None and active_worker.isRunning():
            QtWidgets.QMessageBox.information(
                self,
                self.tr("Frame Selection Running"),
                self.tr(
                    "A frame selection job is already running. Please wait or cancel it."
                ),
            )
            return

        slider_sel = None
        seekbar = getattr(self, "seekbar", None)
        if seekbar is not None and hasattr(seekbar, "hasSelection"):
            try:
                if seekbar.hasSelection():
                    slider_sel = seekbar.getSelection()
            except Exception:
                slider_sel = None

        ann_dir = getattr(self, "video_results_folder", None) or getattr(
            self, "annotation_dir", None
        )
        dlg = ExtractFrameDialog(
            self.video_file,
            self,
            annotation_dir=ann_dir,
            owner_window=self,
            total_frames=getattr(self, "num_frames", None),
            fps=getattr(self, "fps", None),
            slider_selection=slider_sel,
        )
        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            return

        video_file = dlg.video_file
        if not video_file:
            return
        config = dlg.build_config()

        progress_dlg = QtWidgets.QProgressDialog(
            self.tr("Selecting frames…"),
            self.tr("Cancel"),
            0,
            100,
            self,
        )
        progress_dlg.setWindowTitle(
            self.tr("Extracting Frames")
            if config.extract_images
            else self.tr("Selecting Frames for Label Queue")
        )
        progress_dlg.setWindowModality(QtCore.Qt.WindowModal)
        progress_dlg.setMinimumDuration(0)
        progress_dlg.setAutoClose(False)
        progress_dlg.setAutoReset(False)
        progress_dlg.setValue(0)
        progress_dlg.show()

        worker = FrameSelectionWorker(video_file, config, parent=self)
        self._frame_selection_worker = worker
        self._frame_selection_progress_dlg = progress_dlg

        def _cleanup() -> None:
            dlg_ref = getattr(self, "_frame_selection_progress_dlg", None)
            if dlg_ref is progress_dlg:
                self._frame_selection_progress_dlg = None
            with contextlib.suppress(Exception):
                progress_dlg.close()
                progress_dlg.deleteLater()
            if getattr(self, "_frame_selection_worker", None) is worker:
                self._frame_selection_worker = None
            worker.deleteLater()

        def _on_progress(pct: int, msg: str) -> None:
            with contextlib.suppress(RuntimeError):
                progress_dlg.setValue(int(pct))
                progress_dlg.setLabelText(str(msg))

        def _on_finished(result) -> None:
            _cleanup()
            self._activate_frame_selection_result(
                result,
                open_output_in_files=bool(config.open_output_in_files),
                jump_to_first=True,
            )

        def _on_failed(err_msg: str) -> None:
            _cleanup()
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("Frame Selection Failed"),
                str(err_msg),
            )
            self.statusBar().showMessage(
                self.tr("Frame selection failed: %s") % err_msg, 5000
            )

        def _on_cancelled() -> None:
            _cleanup()
            self.statusBar().showMessage(self.tr("Frame selection cancelled."), 4000)

        def _on_cancel_clicked() -> None:
            worker.stop()
            with contextlib.suppress(RuntimeError):
                progress_dlg.setLabelText(self.tr("Cancelling…"))

        progress_dlg.canceled.connect(_on_cancel_clicked)
        worker.progress.connect(_on_progress)
        worker.finishedResult.connect(_on_finished)
        worker.failed.connect(_on_failed)
        worker.cancelled.connect(_on_cancelled)
        worker.start()

    def tracks(self):
        """Open the inference wizard for tracking and batch inference."""
        if self.tracking_controller.is_tracking_busy():
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("Tracking Busy"),
                self.tr("Another tracking job is already active. Please wait."),
            )
            return

        self.open_inference_wizard()

    def models(
        self,
        *,
        initial_algo: Optional[str] = None,
        dataset_path: Optional[str] = None,
        initial_weights: Optional[str] = None,
    ):
        """Train a model with the provided dataset and selected params."""
        from annolid.gui.training_launch import detect_project_training_dataset
        from annolid.gui.widgets.train_model_dialog import TrainModelDialog

        resolved_dataset = dataset_path or detect_project_training_dataset(self)
        dlg = TrainModelDialog(
            parent=self,
            dataset_path=resolved_dataset,
            initial_algo=initial_algo,
            initial_weights=initial_weights,
        )

        if hasattr(self, "open_colab_studio"):
            dlg.colab_requested.connect(
                lambda cfg: self.open_colab_studio(
                    initial_tab="train", training_config=cfg
                )
            )
        if hasattr(self, "open_training_wizard"):
            dlg.open_wizard_requested.connect(
                lambda cfg: self.open_training_wizard(
                    initial_backend=cfg.get("backend"),
                    initial_weights=cfg.get("weights") or cfg.get("model"),
                    dataset_path=cfg.get("dataset_path") or None,
                )
            )
        if hasattr(self, "open_training_dashboard"):
            dlg.open_monitor_requested.connect(
                lambda: self.open_training_dashboard(initial_tab="monitor")
            )
        if hasattr(self, "open_fastpose_studio"):
            dlg.open_fastpose_studio_requested.connect(
                lambda path="": self.open_fastpose_studio(
                    initial_tab="train",
                    initial_data_source=path or None,
                )
            )
        if hasattr(self, "open_polygon_classifier_workbench"):
            dlg.open_polygon_workbench_requested.connect(
                self.open_polygon_classifier_workbench
            )

        if not dlg.exec_():
            return

        config_file = dlg.config_file
        if not config_file:
            return

        algo = dlg.algo
        batch_size = dlg.batch_size
        out_dir = dlg.out_dir
        max_iterations = dlg.max_iterations
        model_path = dlg.trained_model
        epochs = dlg.epochs
        image_size = dlg.image_size
        yolo_model_file = dlg.yolo_model_file
        yolo_device = getattr(dlg, "yolo_device", None)
        yolo_plots = getattr(dlg, "yolo_plots", False)
        yolo_resume = bool(getattr(dlg, "yolo_resume", False))
        yolo_train_overrides = (
            dlg.get_yolo_train_overrides()
            if hasattr(dlg, "get_yolo_train_overrides")
            else {}
        )
        rcnn_opts = (
            dlg.get_rcnn_train_options()
            if hasattr(dlg, "get_rcnn_train_options")
            else {}
        )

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
        if algo == "YOLO":
            if yolo_manager is None:
                return
            expected_task = yolo_manager._infer_expected_task(
                yolo_model_file,
                model_path=model_path,
            )
            data_config = yolo_manager.prepare_data_config(
                config_file,
                expected_task=expected_task,
            )
            if data_config is None:
                return
            yolo_manager.start_training(
                yolo_model_file=yolo_model_file,
                model_path=model_path,
                data_config_path=data_config,
                epochs=epochs,
                image_size=image_size,
                batch_size=batch_size,
                device=yolo_device,
                plots=yolo_plots,
                train_overrides=yolo_train_overrides,
                out_dir=out_dir,
                resume=yolo_resume,
            )

        elif algo == "DINO KPSEG":
            if dino_manager is None:
                return
            dino_kwargs = dlg.get_dino_training_kwargs()
            data_config = dino_manager.prepare_data_config(
                config_file,
                data_format=str(dino_kwargs.get("data_format") or "auto"),
            )
            if data_config is None:
                return
            dino_manager.start_training(
                data_config_path=data_config,
                **dino_kwargs,
            )

        elif algo == "YOLACT":
            try:
                import torch
            except ImportError:
                torch = None
            if torch is None or not torch.cuda.is_available():
                QtWidgets.QMessageBox.about(
                    self,
                    "GPU or PyTorch unavailable",
                    "PyTorch with CUDA support is required to train YOLACT models.",
                )
                return

            proc = subprocess.Popen(
                [
                    "annolid-train",
                    f"--config={config_file}",
                    f"--batch_size={batch_size}",
                ]
            )
            if not hasattr(self, "_active_training_subprocesses"):
                self._active_training_subprocesses = []
            self._active_training_subprocesses.append(proc)

            if out_dir is None:
                out_runs_dir = shared_runs_root()
            else:
                out_runs_dir = Path(out_dir) / Path(config_file).name / "runs"

            out_runs_dir.mkdir(exist_ok=True, parents=True)
            QtWidgets.QMessageBox.about(
                self,
                "Started",
                f"Results are in folder: {str(out_runs_dir)}",
            )

        elif algo == "Annolid FastPose":
            fp_opts = (
                dlg.get_fastpose_train_options()
                if hasattr(dlg, "get_fastpose_train_options")
                else {}
            )
            self._launch_fastpose_training(
                data_path=config_file,
                out_dir=out_dir,
                **fp_opts,
            )

        elif algo == "Behavior Classifier":
            beh_opts = (
                dlg.get_behavior_train_options()
                if hasattr(dlg, "get_behavior_train_options")
                else {}
            )
            self._launch_behavior_classifier_training(
                video_folder=config_file,
                out_dir=out_dir,
                **beh_opts,
            )

        elif algo == "TCN Behavior":
            tcn_opts = (
                dlg.get_tcn_train_options()
                if hasattr(dlg, "get_tcn_train_options")
                else {}
            )
            self._launch_tcn_behavior_training(
                config_path=config_file,
                out_dir=out_dir,
                **tcn_opts,
            )

        elif algo == "Polygon Classifier":
            poly_opts = (
                dlg.get_polygon_train_options()
                if hasattr(dlg, "get_polygon_train_options")
                else {}
            )
            self._launch_polygon_classifier_training(
                input_path=config_file,
                out_dir=out_dir,
                **poly_opts,
            )

        elif algo in {"MaskRCNN", "Keypoint RCNN"}:
            backend = "keypoint_rcnn" if algo == "Keypoint RCNN" else "maskrcnn"
            self._launch_rcnn_training(
                backend=backend,
                dataset_path=config_file,
                out_dir=out_dir,
                max_iterations=max_iterations,
                batch_size=batch_size,
                weights=model_path,
                base_lr=rcnn_opts.get("base_lr"),
                score_threshold=rcnn_opts.get("score_threshold"),
                checkpoint_period=rcnn_opts.get("checkpoint_period"),
                model_arch=rcnn_opts.get("model_arch"),
            )

    def _launch_rcnn_training(
        self,
        *,
        backend: str,
        dataset_path: str | Path,
        out_dir: Optional[str | Path] = None,
        max_iterations: int = 2000,
        batch_size: int = 8,
        weights: Optional[str] = None,
        base_lr: Optional[float] = None,
        score_threshold: Optional[float] = None,
        checkpoint_period: Optional[int] = None,
        model_arch: Optional[str] = None,
    ) -> bool:
        """Validate COCO layout and launch monitored Torchvision Mask/Keypoint R-CNN training."""
        from annolid.gui.training_launch import (
            build_keypoint_rcnn_train_command,
            build_maskrcnn_train_command,
            inspect_rcnn_dataset,
            normalize_training_backend,
            resolve_coco_training_dataset_dir,
        )

        norm_backend = normalize_training_backend(backend)
        is_keypoint = norm_backend == "keypoint_rcnn"
        dataset_dir = resolve_coco_training_dataset_dir(dataset_path)
        inspection = inspect_rcnn_dataset(dataset_dir, require_keypoints=is_keypoint)
        if not inspection.is_valid:
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("Invalid COCO Dataset"),
                "\n".join(inspection.issues) + f"\n\nResolved folder:\n{dataset_dir}",
            )
            return False

        if not out_dir:
            run_dir = allocate_run_dir(
                task="keypoint_rcnn" if is_keypoint else "maskrcnn",
                model="train",
                runs_root=shared_runs_root(),
            )
        else:
            run_dir = Path(out_dir).expanduser().resolve()
            run_dir.mkdir(exist_ok=True, parents=True)

        if is_keypoint:
            cmd = build_keypoint_rcnn_train_command(
                dataset_dir=dataset_dir,
                output_dir=run_dir,
                max_iterations=int(max_iterations),
                batch_size=int(batch_size),
                weights=weights,
                base_lr=base_lr,
                score_threshold=score_threshold,
                checkpoint_period=checkpoint_period,
                num_workers=0,
            )
            task = "keypoint_rcnn"
            model_name = "keypointrcnn_resnet50_fpn"
            cli_hint = "annolid-run train keypoint_rcnn"
            status_msg = self.tr(
                "Keypoint R-CNN training started — monitoring in Training Dashboard."
            )
        else:
            cmd = build_maskrcnn_train_command(
                dataset_dir=dataset_dir,
                output_dir=run_dir,
                max_iterations=int(max_iterations),
                batch_size=int(batch_size),
                weights=weights,
                base_lr=base_lr,
                score_threshold=score_threshold,
                checkpoint_period=checkpoint_period,
                model_arch=model_arch,
                num_workers=0,
            )
            task = "maskrcnn"
            arch_suffix = str(model_arch or "resnet50_fpn_v2")
            model_name = f"maskrcnn_{arch_suffix}"
            cli_hint = "annolid-run train maskrcnn_detectron2"
            status_msg = self.tr(
                "Mask R-CNN training started — monitoring in Training Dashboard."
            )

        proc = self._launch_monitored_cli_training(
            cmd=cmd,
            task=task,
            model=model_name,
            run_dir=run_dir,
            total_steps=int(max_iterations),
            step_unit="iteration",
            missing_cli_title="annolid-run CLI not found",
            missing_cli_hint=cli_hint,
        )
        if proc is None:
            return False
        if hasattr(self, "statusBar") and self.statusBar() is not None:
            self.statusBar().showMessage(status_msg)
        return True

    def _launch_fastpose_training(
        self,
        *,
        data_path: str | Path,
        out_dir: Optional[str | Path] = None,
        backbone: str = "resnet18",
        variant: str = "small",
        mode: str = "auto",
        input_size: str = "256",
        epochs: int = 35,
        batch_size: int = 16,
        lr: float = 2.0e-3,
        device: Optional[str] = "auto",
        pretrained: bool = True,
        export_onnx: bool = True,
        seed: int = 42,
        pose_schema: Optional[str] = None,
    ) -> bool:
        """Validate pose dataset and launch monitored Annolid FastPose CLI training."""
        from annolid.gui.training_launch import (
            build_fastpose_train_command,
            inspect_fastpose_dataset,
        )

        inspection = inspect_fastpose_dataset(data_path)
        if not inspection.is_valid:
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("Invalid FastPose Dataset"),
                "\n".join(inspection.issues),
            )
            return False

        if not out_dir:
            run_dir = allocate_run_dir(
                task="fast_pose",
                model=f"{backbone}_{variant}",
                runs_root=shared_runs_root(),
            )
        else:
            run_dir = Path(out_dir).expanduser().resolve()
            run_dir.mkdir(exist_ok=True, parents=True)

        cmd = build_fastpose_train_command(
            data_path=data_path,
            output_dir=run_dir,
            backbone=backbone,
            variant=variant,
            mode=mode,
            input_size=input_size,
            epochs=int(epochs),
            batch_size=int(batch_size),
            lr=float(lr),
            device=device,
            pretrained=bool(pretrained),
            export_onnx=bool(export_onnx),
            seed=int(seed),
            pose_schema=pose_schema,
        )
        proc = self._launch_monitored_cli_training(
            cmd=cmd,
            task="fast_pose",
            model=f"fastpose_{backbone}_{variant}",
            run_dir=run_dir,
            total_steps=max(1, int(epochs)),
            step_unit="epoch",
            missing_cli_title="annolid-run CLI not found",
            missing_cli_hint="annolid-run train fast_pose",
        )
        if proc is None:
            return False
        if hasattr(self, "statusBar") and self.statusBar() is not None:
            self.statusBar().showMessage(
                self.tr(
                    "Annolid FastPose training started — monitoring in Training Dashboard."
                )
            )
        return True

    def _launch_behavior_classifier_training(
        self,
        *,
        video_folder: str | Path,
        out_dir: Optional[str | Path] = None,
        feature_backbone: str = "dinov3",
        epochs: int = 10,
        batch_size: int = 1,
        learning_rate: float = 1e-3,
        validation_split: float = 0.2,
        dinov3_model_name: Optional[str] = None,
        unfreeze_dinov3: bool = False,
        transformer_dim: Optional[int] = None,
        feature_dim: Optional[int] = None,
        device: Optional[str] = None,
    ) -> bool:
        """Validate video folder and launch monitored Behavior Classifier CLI training."""
        from annolid.gui.training_launch import (
            build_behavior_classifier_train_command,
            inspect_behavior_video_folder,
        )

        inspection = inspect_behavior_video_folder(video_folder)
        if not inspection.is_valid:
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("Invalid Behavior Video Folder"),
                "\n".join(inspection.issues),
            )
            return False

        if not out_dir:
            run_dir = allocate_run_dir(
                task="behavior_classifier",
                model=str(feature_backbone or "dinov3"),
                runs_root=shared_runs_root(),
            )
        else:
            run_dir = Path(out_dir).expanduser().resolve()
            run_dir.mkdir(exist_ok=True, parents=True)

        cmd = build_behavior_classifier_train_command(
            video_folder=video_folder,
            output_dir=run_dir,
            feature_backbone=feature_backbone,
            epochs=int(epochs),
            batch_size=int(batch_size),
            learning_rate=float(learning_rate),
            validation_split=float(validation_split),
            dinov3_model_name=dinov3_model_name,
            unfreeze_dinov3=bool(unfreeze_dinov3),
            transformer_dim=transformer_dim,
            feature_dim=feature_dim,
            device=device,
        )
        proc = self._launch_monitored_cli_training(
            cmd=cmd,
            task="behavior_classifier",
            model=f"behavior_{feature_backbone}",
            run_dir=run_dir,
            total_steps=max(1, int(epochs)),
            step_unit="epoch",
            missing_cli_title="annolid-run CLI not found",
            missing_cli_hint="annolid-run train behavior_classifier",
        )
        if proc is None:
            return False
        if hasattr(self, "statusBar") and self.statusBar() is not None:
            self.statusBar().showMessage(
                self.tr(
                    "Behavior Classifier training started — monitoring in Training Dashboard."
                )
            )
        return True

    def _launch_tcn_behavior_training(
        self,
        *,
        config_path: str | Path,
        out_dir: Optional[str | Path] = None,
        checkpoint_name: str = "best_model.pt",
        epochs: Optional[int] = None,
        device: Optional[str] = None,
    ) -> bool:
        """Validate TCN config YAML and launch monitored TCN Behavior CLI training."""
        from annolid.gui.training_launch import (
            build_tcn_behavior_train_command,
            inspect_tcn_behavior_config,
        )

        inspection = inspect_tcn_behavior_config(config_path)
        if not inspection.is_valid:
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("Invalid TCN Behavior Config"),
                "\n".join(inspection.issues),
            )
            return False

        if not out_dir:
            run_dir = allocate_run_dir(
                task="tcn_behavior",
                model=Path(config_path).stem or "tcn",
                runs_root=shared_runs_root(),
            )
        else:
            run_dir = Path(out_dir).expanduser().resolve()
            run_dir.mkdir(exist_ok=True, parents=True)

        cmd = build_tcn_behavior_train_command(
            config_path=config_path,
            output_dir=run_dir,
            checkpoint_name=checkpoint_name,
            epochs=epochs,
            device=device,
        )
        proc = self._launch_monitored_cli_training(
            cmd=cmd,
            task="tcn_behavior",
            model="tcn_behavior",
            run_dir=run_dir,
            total_steps=int(epochs) if epochs and int(epochs) > 0 else None,
            step_unit="epoch",
            missing_cli_title="annolid-run CLI not found",
            missing_cli_hint="annolid-run train tcn_behavior",
        )
        if proc is None:
            return False
        if hasattr(self, "statusBar") and self.statusBar() is not None:
            self.statusBar().showMessage(
                self.tr(
                    "TCN Behavior training started — monitoring in Training Dashboard."
                )
            )
        return True

    def _launch_polygon_classifier_training(
        self,
        *,
        input_path: str | Path,
        out_dir: Optional[str | Path] = None,
        model_type: str = "tcn",
        test_csv: Optional[str | Path] = None,
        run_name: str = "exp",
        num_epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        learning_rate: Optional[float] = None,
        window_size: Optional[int] = None,
        hidden_dim: Optional[int] = None,
        num_residual_blocks: Optional[int] = None,
        kernel_size: Optional[int] = None,
        dropout: Optional[float] = None,
        device: Optional[str] = None,
    ) -> bool:
        """Validate polygon classifier input and launch monitored CLI training."""
        from annolid.gui.training_launch import (
            build_polygon_classifier_train_command,
            inspect_polygon_classifier_input,
        )

        inspection = inspect_polygon_classifier_input(input_path, test_csv=test_csv)
        if not inspection.is_valid:
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("Invalid Polygon Classifier Input"),
                "\n".join(inspection.issues),
            )
            return False

        if not out_dir:
            run_dir = allocate_run_dir(
                task="polygon_classifier",
                model=str(model_type or "tcn"),
                runs_root=shared_runs_root(),
                run_name=run_name,
            )
        else:
            run_dir = Path(out_dir).expanduser().resolve()
            run_dir.mkdir(exist_ok=True, parents=True)

        cmd = build_polygon_classifier_train_command(
            input_path=input_path,
            output_dir=run_dir,
            model_type=model_type,
            test_csv=test_csv,
            run_name=run_name,
            num_epochs=num_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            window_size=window_size,
            hidden_dim=hidden_dim,
            num_residual_blocks=num_residual_blocks,
            kernel_size=kernel_size,
            dropout=dropout,
            device=device,
        )
        proc = self._launch_monitored_cli_training(
            cmd=cmd,
            task="polygon_classifier",
            model=f"polygon_{model_type}",
            run_dir=run_dir,
            total_steps=int(num_epochs) if num_epochs and int(num_epochs) > 0 else None,
            step_unit="epoch",
            missing_cli_title="annolid-run CLI not found",
            missing_cli_hint="annolid-run train polygon_classifier",
        )
        if proc is None:
            return False
        if hasattr(self, "statusBar") and self.statusBar() is not None:
            self.statusBar().showMessage(
                self.tr(
                    "Polygon Classifier training started — monitoring in Training Dashboard."
                )
            )
        return True

    def _launch_monitored_cli_training(
        self,
        *,
        cmd: list[str],
        task: str,
        model: str,
        run_dir: Path,
        total_steps: int | None = None,
        step_unit: str = "iteration",
        missing_cli_title: str = "annolid-run CLI not found",
        missing_cli_hint: str = "annolid-run train",
    ) -> subprocess.Popen | None:
        """Spawn a CLI training subprocess, log to ``train.log``, and register in the Training Dashboard."""
        run_dir = Path(run_dir).expanduser().resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        cmd_line = shlex.join(str(tok) for tok in cmd)
        with contextlib.suppress(OSError):
            (run_dir / "command.txt").write_text(cmd_line + "\n", encoding="utf-8")

        log_path = run_dir / "train.log"
        log_fh = None
        try:
            log_fh = log_path.open("a", encoding="utf-8")
            log_fh.write("Command:\n" + cmd_line + "\n\n")
            log_fh.flush()
        except OSError:
            log_fh = None

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=log_fh if log_fh is not None else None,
                stderr=subprocess.STDOUT if log_fh is not None else None,
            )
        except FileNotFoundError:
            if log_fh is not None:
                with contextlib.suppress(Exception):
                    log_fh.close()
            QtWidgets.QMessageBox.critical(
                self,
                missing_cli_title,
                f"Could not launch '{missing_cli_hint}'.\n"
                "Please ensure the annolid-run CLI is on your PATH.\n\n"
                "Try: pip install -e .",
            )
            return None

        if log_fh is not None:

            def _close_log_when_done(p: subprocess.Popen, fh) -> None:
                with contextlib.suppress(Exception):
                    p.wait()
                with contextlib.suppress(Exception):
                    fh.flush()
                    fh.close()

            threading.Thread(
                target=_close_log_when_done,
                args=(proc, log_fh),
                name=f"annolid-{task}-log-close",
                daemon=True,
            ).start()

        if not hasattr(self, "_active_training_subprocesses"):
            self._active_training_subprocesses = []
        self._active_training_subprocesses = [
            p for p in self._active_training_subprocesses if p.poll() is None
        ]
        self._active_training_subprocesses.append(proc)

        open_dashboard = getattr(self, "open_training_dashboard", None)
        if callable(open_dashboard):
            try:
                dialog = open_dashboard(initial_tab="monitor")
                dashboard = getattr(dialog, "dashboard", None)
                if dashboard is not None and hasattr(
                    dashboard, "register_subprocess_run"
                ):
                    dashboard.register_subprocess_run(
                        task=task,
                        model=model,
                        run_dir=run_dir,
                        process=proc,
                        total_steps=total_steps,
                        step_unit=step_unit,
                    )
            except (
                AttributeError,
                ImportError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
            ):
                logger.debug(
                    "Failed to open training dashboard monitor for subprocess run %s",
                    run_dir,
                    exc_info=True,
                )
        return proc
