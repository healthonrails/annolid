from __future__ import annotations

import contextlib
import logging
import subprocess
from pathlib import Path
from typing import Mapping, Optional, Sequence

from qtpy import QtCore, QtWidgets

from annolid.gui.controllers._binding import resolve_window_controller
from annolid.gui.controllers.training_launcher_controller import (
    TrainingLauncherController,
)

logger = logging.getLogger(__name__)


def _training_launcher_controller_for(window: object) -> TrainingLauncherController:
    return resolve_window_controller(
        window,
        mixin_cls=TrainingWorkflowMixin,
        prop_name="training_launcher_controller",
        cache_attr="_training_launcher_controller",
        factory=TrainingLauncherController,
    )


class TrainingWorkflowMixin:
    """Frame selection/extraction and training workflow dialogs."""

    @property
    def training_launcher_controller(self) -> TrainingLauncherController:
        return _training_launcher_controller_for(self)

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
        return _training_launcher_controller_for(self).open_models_dialog(
            initial_algo=initial_algo,
            dataset_path=dataset_path,
            initial_weights=initial_weights,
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
        return _training_launcher_controller_for(self).launch_rcnn_training(
            backend=backend,
            dataset_path=dataset_path,
            out_dir=out_dir,
            max_iterations=max_iterations,
            batch_size=batch_size,
            weights=weights,
            base_lr=base_lr,
            score_threshold=score_threshold,
            checkpoint_period=checkpoint_period,
            model_arch=model_arch,
        )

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
        preset: Optional[str] = None,
    ) -> bool:
        return _training_launcher_controller_for(self).launch_fastpose_training(
            data_path=data_path,
            out_dir=out_dir,
            preset=preset,
            backbone=backbone,
            variant=variant,
            mode=mode,
            input_size=input_size,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            device=device,
            pretrained=pretrained,
            export_onnx=export_onnx,
            seed=seed,
            pose_schema=pose_schema,
        )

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
        return _training_launcher_controller_for(
            self
        ).launch_behavior_classifier_training(
            video_folder=video_folder,
            out_dir=out_dir,
            feature_backbone=feature_backbone,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            validation_split=validation_split,
            dinov3_model_name=dinov3_model_name,
            unfreeze_dinov3=unfreeze_dinov3,
            transformer_dim=transformer_dim,
            feature_dim=feature_dim,
            device=device,
        )

    def _launch_tcn_behavior_training(
        self,
        *,
        config_path: str | Path,
        out_dir: Optional[str | Path] = None,
        checkpoint_name: str = "best_model.pt",
        epochs: Optional[int] = None,
        device: Optional[str] = None,
    ) -> bool:
        return _training_launcher_controller_for(self).launch_tcn_behavior_training(
            config_path=config_path,
            out_dir=out_dir,
            checkpoint_name=checkpoint_name,
            epochs=epochs,
            device=device,
        )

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
        return _training_launcher_controller_for(
            self
        ).launch_polygon_classifier_training(
            input_path=input_path,
            out_dir=out_dir,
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
        return _training_launcher_controller_for(self).launch_monitored_cli_training(
            cmd=cmd,
            task=task,
            model=model,
            run_dir=run_dir,
            total_steps=total_steps,
            step_unit=step_unit,
            missing_cli_title=missing_cli_title,
            missing_cli_hint=missing_cli_hint,
        )
