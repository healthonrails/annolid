"""Controller for non-modal studio/workbench dialogs, identity governor, and pose schema dock."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qtpy import QtCore, QtWidgets

from annolid.annotation.pose_schema import PoseSchema, find_pose_schema_in_dir
from annolid.domain import (
    DEFAULT_SCHEMA_FILENAME,
    default_behavior_spec,
    save_behavior_spec,
)
from annolid.gui.keypoint_catalog import (
    extract_labels_from_uniq_label_list,
    merge_keypoint_lists,
)
from annolid.utils.logger import logger

__all__ = ["StudioDialogsController"]


class StudioDialogsController:
    """Coordinate studio/workbench dialog lifecycles, timestamp annotation, and pose schemas."""

    def __init__(self, window: Any) -> None:
        self._window = window

    def _tr(self, text: str) -> str:
        tr_fn = getattr(self._window, "tr", None)
        return str(tr_fn(text)) if callable(tr_fn) else text

    def _parent_widget(self) -> QtWidgets.QWidget | None:
        return self._window if isinstance(self._window, QtWidgets.QWidget) else None

    @staticmethod
    def _present_dialog(dialog: Any) -> None:
        dialog.show()
        dialog.setWindowState(dialog.windowState() & ~QtCore.Qt.WindowMinimized)
        dialog.raise_()
        dialog.activateWindow()

    def _report_open_failure(self, studio_name: str, exc: Exception) -> None:
        logger.warning("Could not open %s: %s", studio_name, exc, exc_info=True)
        status_fn = getattr(self._window, "statusBar", None)
        if callable(status_fn):
            try:
                sb = status_fn()
                if sb is not None:
                    sb.showMessage(f"Could not open {studio_name}: {exc}", 6000)
            except (RuntimeError, AttributeError, TypeError) as exc:
                logger.debug(
                    "Could not display %s open failure in status bar: %s",
                    studio_name,
                    exc,
                )

    def open_pose_workbench(self, *, initial_tab: str = "eval") -> None:
        """Open the non-modal Pose Estimation Workbench (Eval, Filter, Outliers, Kinematics, Video/Swap)."""
        win = self._window
        try:
            from annolid.gui.widgets.pose_workbench_dialog import PoseWorkbenchDialog

            dialog = getattr(win, "_pose_workbench_dialog", None)
            if dialog is None:
                dialog = PoseWorkbenchDialog(
                    owner_window=win,
                    initial_tab=initial_tab,
                    parent=self._parent_widget(),
                )
                jump_fn = getattr(win, "_jump_to_frame_from_log", None)
                if callable(jump_fn):
                    dialog.jumpToFrameRequested.connect(jump_fn)
                open_dir_fn = getattr(win, "importDirImages", None)
                if callable(open_dir_fn):
                    dialog.openDirectoryRequested.connect(open_dir_fn)
                queue_fn = getattr(win, "_queue_frames_for_labeling", None)
                if callable(queue_fn) and hasattr(dialog, "queueFramesRequested"):
                    dialog.queueFramesRequested.connect(
                        lambda indices, vpath, reasons: queue_fn(
                            indices,
                            video_path=vpath,
                            task="pose",
                            algo="pose_outliers",
                            feature_backend="pose_metrics",
                            reasons_by_frame=reasons,
                            role="pose_outlier",
                        )
                    )
                if hasattr(dialog, "correctionApplied"):
                    on_repair = getattr(
                        win,
                        "_on_identity_governor_repair_applied",
                        self.on_identity_governor_repair_applied,
                    )
                    dialog.correctionApplied.connect(on_repair)
                dialog.finished.connect(
                    lambda *_: setattr(win, "_pose_workbench_dialog", None)
                )
                dialog.destroyed.connect(
                    lambda *_: setattr(win, "_pose_workbench_dialog", None)
                )
                win._pose_workbench_dialog = dialog
            else:
                dialog.workbench.apply_owner_context()
                dialog.workbench.select_tab(initial_tab)

            self._present_dialog(dialog)
        except Exception as exc:
            self._report_open_failure("Pose Estimation Workbench", exc)

    def open_fastpose_studio(
        self,
        *,
        initial_tab: str = "train",
        initial_data_source: str | None = None,
        initial_weights: str | None = None,
    ) -> None:
        """Open the non-modal FastPose Studio (Train, Infer, Export/Process, Benchmark & Reports)."""
        win = self._window
        try:
            from annolid.gui.widgets.fastpose_studio_dialog import FastPoseStudioDialog

            dialog = getattr(win, "_fastpose_studio_dialog", None)
            if dialog is None:
                dialog = FastPoseStudioDialog(
                    owner_window=win,
                    initial_tab=initial_tab,
                    parent=self._parent_widget(),
                )
                open_dir_fn = getattr(win, "importDirImages", None)
                if callable(open_dir_fn):
                    dialog.openDirectoryRequested.connect(open_dir_fn)
                open_wb_fn = getattr(win, "open_pose_workbench", None)
                if callable(open_wb_fn):
                    dialog.openPoseWorkbenchRequested.connect(
                        lambda tab: open_wb_fn(initial_tab=str(tab or "eval"))
                    )
                dialog.finished.connect(
                    lambda *_: setattr(win, "_fastpose_studio_dialog", None)
                )
                dialog.destroyed.connect(
                    lambda *_: setattr(win, "_fastpose_studio_dialog", None)
                )
                win._fastpose_studio_dialog = dialog
            else:
                dialog.studio.apply_owner_context()
                dialog.studio.refresh_discovered_models()
                dialog.studio.select_tab(initial_tab)

            if initial_data_source and hasattr(dialog.studio, "set_train_source"):
                dialog.studio.set_train_source(str(initial_data_source))
            if initial_weights and hasattr(dialog.studio, "set_infer_weights"):
                dialog.studio.set_infer_weights(str(initial_weights))

            self._present_dialog(dialog)
        except Exception as exc:
            self._report_open_failure("FastPose Studio", exc)

    def open_vlm_keypoint_draft_studio(
        self,
        *,
        initial_tab: str = "define",
    ) -> None:
        """Open the non-modal VLM Keypoint Draft Studio (Zero-Shot Prelabeling & Selective Review)."""
        win = self._window
        try:
            from annolid.gui.widgets.vlm_keypoint_draft_dialog import (
                VLMKeypointDraftDialog,
                apply_frame_keypoint_draft_to_window,
            )

            dialog = getattr(win, "_vlm_keypoint_draft_dialog", None)
            if dialog is None:
                dialog = VLMKeypointDraftDialog(
                    owner_window=win,
                    initial_tab=initial_tab,
                    parent=self._parent_widget(),
                )
                jump_fn = getattr(win, "_jump_to_frame_from_log", None)
                if callable(jump_fn):
                    dialog.jumpToFrameRequested.connect(jump_fn)
                load_img_fn = getattr(win, "loadFile", None)
                if callable(load_img_fn):
                    dialog.openImageRequested.connect(load_img_fn)
                open_dir_fn = getattr(win, "importDirImages", None)
                if callable(open_dir_fn):
                    dialog.openDirectoryRequested.connect(open_dir_fn)
                open_fp_fn = getattr(win, "open_fastpose_studio", None)
                if callable(open_fp_fn):
                    dialog.openFastPoseStudioRequested.connect(
                        lambda data_src: open_fp_fn(
                            initial_tab="train",
                            initial_data_source=str(data_src or "") or None,
                        )
                    )
                open_wb_fn = getattr(win, "open_pose_workbench", None)
                if callable(open_wb_fn):
                    dialog.openPoseWorkbenchRequested.connect(
                        lambda tab: open_wb_fn(initial_tab=str(tab or "qc"))
                    )
                dialog.applyFrameDraftRequested.connect(
                    lambda draft, schema: apply_frame_keypoint_draft_to_window(
                        win,
                        draft,
                        pose_schema=schema,
                        preserve_manual_edits=dialog.studio.preserve_manual_cb.isChecked(),
                    )
                )
                dialog.finished.connect(
                    lambda *_: setattr(win, "_vlm_keypoint_draft_dialog", None)
                )
                dialog.destroyed.connect(
                    lambda *_: setattr(win, "_vlm_keypoint_draft_dialog", None)
                )
                win._vlm_keypoint_draft_dialog = dialog
            else:
                dialog.studio.apply_owner_context()
                dialog.studio.select_tab(initial_tab)

            self._present_dialog(dialog)
        except Exception as exc:
            self._report_open_failure("VLM Keypoint Draft Studio", exc)

    def open_keypoint_moseq_studio(self, *, initial_tab: str = "setup") -> None:
        """Open the non-modal Keypoint-MoSeq Studio (PCA, Kappa Scan, Student-t SLDS, Syllables & Stats)."""
        win = self._window
        try:
            from annolid.gui.widgets.keypoint_moseq_dialog import (
                KeypointMoSeqStudioDialog,
            )

            dialog = getattr(win, "_keypoint_moseq_dialog", None)
            if dialog is None:
                dialog = KeypointMoSeqStudioDialog(
                    owner_window=win,
                    initial_tab=initial_tab,
                    parent=self._parent_widget(),
                )
                jump_fn = getattr(win, "_jump_to_frame_from_log", None)
                if callable(jump_fn):
                    dialog.jumpToFrameRequested.connect(jump_fn)
                replay_fn = getattr(win, "_replay_frame_range", None)
                if callable(replay_fn):
                    dialog.replayBoutRequested.connect(replay_fn)
                open_dir_fn = getattr(win, "importDirImages", None)
                if callable(open_dir_fn):
                    dialog.openDirectoryRequested.connect(open_dir_fn)
                dialog.finished.connect(
                    lambda *_: setattr(win, "_keypoint_moseq_dialog", None)
                )
                dialog.destroyed.connect(
                    lambda *_: setattr(win, "_keypoint_moseq_dialog", None)
                )
                win._keypoint_moseq_dialog = dialog
            else:
                dialog.studio.apply_owner_context()
                dialog.studio.select_tab(initial_tab)

            self._present_dialog(dialog)
        except Exception as exc:
            self._report_open_failure("Keypoint-MoSeq Studio", exc)

    def open_model_zoo(self) -> None:
        """Open the non-modal Pretrained Model Zoo browser (~/.annolid/models)."""
        win = self._window
        try:
            from annolid.gui.widgets.model_zoo_dialog import ModelZooDialog

            dialog = getattr(win, "_model_zoo_dialog", None)
            if dialog is None:
                dialog = ModelZooDialog(parent=self._parent_widget())
                ai_mgr = getattr(win, "ai_model_manager", None)
                if ai_mgr is not None and hasattr(ai_mgr, "select_or_add_custom_model"):
                    dialog.useModelRequested.connect(
                        lambda weight_path,
                        display_name: ai_mgr.select_or_add_custom_model(
                            weight_path, display_name=display_name
                        )
                    )
                open_infer = getattr(win, "open_inference_wizard", None)
                if callable(open_infer):
                    dialog.runInferenceRequested.connect(
                        lambda weight_path: open_infer(model_path=weight_path)
                    )
                open_train = getattr(win, "open_training_wizard", None)
                if callable(open_train):
                    dialog.fineTuneRequested.connect(
                        lambda weight_path, backend: open_train(
                            initial_weights=weight_path,
                            initial_backend=backend,
                        )
                    )
                dialog.finished.connect(
                    lambda *_: setattr(win, "_model_zoo_dialog", None)
                )
                dialog.destroyed.connect(
                    lambda *_: setattr(win, "_model_zoo_dialog", None)
                )
                win._model_zoo_dialog = dialog
            else:
                dialog.refresh_catalog()

            self._present_dialog(dialog)
        except Exception as exc:
            self._report_open_failure("Pretrained Model Zoo", exc)

    def open_voice_studio(self, *, initial_tab: str = "voice") -> None:
        """Open the non-modal Voice & Narration Studio (TTS, Profiles, Audio Export, Batch SRT)."""
        win = self._window
        try:
            from annolid.gui.widgets.voice_studio_dialog import VoiceStudioDialog

            dialog = getattr(win, "_voice_studio_dialog", None)
            if dialog is None:
                dialog = VoiceStudioDialog(
                    initial_tab=initial_tab,
                    parent=self._parent_widget(),
                )

                def _sync_pdf_tts(_settings=None) -> None:
                    pdf_mgr = getattr(win, "pdf_manager", None)
                    controls = getattr(pdf_mgr, "pdf_tts_controls", None)
                    if controls is not None and callable(
                        getattr(controls, "reload_from_disk", None)
                    ):
                        controls.reload_from_disk()

                dialog.studio.tts_controls.settingsChanged.connect(_sync_pdf_tts)
                dialog.studio.tts_controls.profilesChanged.connect(_sync_pdf_tts)
                dialog.finished.connect(
                    lambda *_: setattr(win, "_voice_studio_dialog", None)
                )
                dialog.destroyed.connect(
                    lambda *_: setattr(win, "_voice_studio_dialog", None)
                )
                win._voice_studio_dialog = dialog
            else:
                dialog.studio.refresh()
                dialog.studio.select_tab(initial_tab)

            self._present_dialog(dialog)
        except Exception as exc:
            self._report_open_failure("Voice & Narration Studio", exc)

    def open_explainer_video_studio(
        self,
        *,
        initial_tab: str = "storyboard",
        initial_preset: str = "softmax_3b1b",
    ) -> None:
        """Open the non-modal 3Blue1Brown / Andrew Ng Explainer Video Studio."""
        win = self._window
        try:
            from annolid.gui.widgets.explainer_video_studio_dialog import (
                ExplainerVideoStudioDialog,
            )

            dialog = getattr(win, "_explainer_video_studio_dialog", None)
            if dialog is None:
                dialog = ExplainerVideoStudioDialog(
                    initial_tab=initial_tab,
                    initial_preset=initial_preset,
                    parent=self._parent_widget(),
                )
                open_voice = getattr(win, "open_voice_studio", None)
                if callable(open_voice):
                    dialog.openVoiceStudioRequested.connect(
                        lambda: open_voice(initial_tab="voice")
                    )
                dialog.finished.connect(
                    lambda *_: setattr(win, "_explainer_video_studio_dialog", None)
                )
                dialog.destroyed.connect(
                    lambda *_: setattr(win, "_explainer_video_studio_dialog", None)
                )
                win._explainer_video_studio_dialog = dialog
            else:
                dialog.studio.select_tab(initial_tab)

            self._present_dialog(dialog)
        except Exception as exc:
            self._report_open_failure("Explainer Video Studio", exc)

    def open_ocr_studio(self, *, initial_tab: str = "frame") -> None:
        """Open the non-modal OCR Studio powered by ``llamaindex/OCRia-nano-1``."""
        win = self._window
        try:
            from annolid.gui.shape import Shape
            from annolid.gui.widgets.ocr_studio_dialog import OcrStudioDialog

            def _get_current_image():
                getter = getattr(win, "_get_pil_image_from_state", None)
                return getter() if callable(getter) else None

            def _get_selected_roi() -> tuple[int, int, int, int] | None:
                canvas = getattr(win, "canvas", None)
                selected = list(getattr(canvas, "selectedShapes", None) or [])
                if not selected:
                    return None
                pts = list(getattr(selected[0], "points", None) or [])
                if len(pts) < 2:
                    return None
                xs = [float(p.x()) for p in pts]
                ys = [float(p.y()) for p in pts]
                x1, y1 = max(0, int(round(min(xs)))), max(0, int(round(min(ys))))
                x2, y2 = int(round(max(xs))), int(round(max(ys)))
                if x2 <= x1 or y2 <= y1:
                    return None
                return (x1, y1, x2, y2)

            def _get_current_pdf() -> str | None:
                pdf_mgr = getattr(win, "pdf_manager", None)
                viewer = (
                    pdf_mgr.pdf_widget()
                    if pdf_mgr is not None
                    and callable(getattr(pdf_mgr, "pdf_widget", None))
                    else None
                )
                if viewer is not None and callable(
                    getattr(viewer, "current_pdf_path", None)
                ):
                    raw = str(viewer.current_pdf_path() or "").strip()
                    return raw or None
                return None

            def _apply_ocr_shapes(shape_dicts, replace_existing: bool) -> int:
                canvas = getattr(win, "canvas", None)
                if canvas is None:
                    return 0
                new_shapes: list[Shape] = []
                for sd in shape_dicts:
                    shape_type = str(sd.get("shape_type") or "polygon")
                    shp = Shape(
                        label=str(sd.get("label") or "ocr_text"),
                        shape_type=shape_type,
                        flags=dict(sd.get("flags") or {"ocr": True}),
                        group_id=sd.get("group_id"),
                        description=str(sd.get("description") or ""),
                    )
                    shp.points = [
                        QtCore.QPointF(float(pt[0]), float(pt[1]))
                        for pt in (sd.get("points") or [])
                    ]
                    other_meta = {
                        k: v
                        for k, v in sd.items()
                        if k
                        not in {
                            "label",
                            "points",
                            "shape_type",
                            "flags",
                            "group_id",
                            "description",
                            "visible",
                        }
                    }
                    if other_meta:
                        shp.other_data = other_meta
                    if hasattr(shp, "close"):
                        shp.close()
                    new_shapes.append(shp)

                if replace_existing:
                    preserved = [
                        s.copy()
                        for s in canvas.shapes
                        if not (
                            bool((getattr(s, "flags", None) or {}).get("ocr"))
                            or bool(
                                (getattr(s, "other_data", None) or {}).get("ocr_model")
                            )
                        )
                    ]
                    win.loadShapes(preserved + new_shapes, replace=True)
                elif new_shapes:
                    win.loadShapes(new_shapes, replace=False)

                if new_shapes or replace_existing:
                    win.setDirty()
                    bar = win.statusBar() if hasattr(win, "statusBar") else None
                    if bar is not None:
                        bar.showMessage(
                            self._tr("OCRia-nano-1 added %d shape(s).")
                            % len(new_shapes),
                            5000,
                        )
                return len(new_shapes)

            def _jump_to_frame(frame_idx: int) -> None:
                setter = getattr(win, "set_frame_number", None)
                if callable(setter):
                    num_frames = int(getattr(win, "num_frames", 0) or 0)
                    if num_frames <= 0 or 0 <= int(frame_idx) < num_frames:
                        setter(int(frame_idx))

            def _get_current_frame_token() -> tuple[object, object, object]:
                return (
                    getattr(win, "filename", None),
                    getattr(win, "video_file", None),
                    getattr(
                        win,
                        "frame_number",
                        getattr(
                            win,
                            "current_frame_index",
                            getattr(win, "frame_index", None),
                        ),
                    ),
                )

            dialog = getattr(win, "_ocr_studio_dialog", None)
            if dialog is None:
                dialog = OcrStudioDialog(
                    initial_tab=initial_tab,
                    current_image_getter=_get_current_image,
                    current_roi_getter=_get_selected_roi,
                    current_video_getter=lambda: getattr(win, "video_file", None),
                    current_pdf_getter=_get_current_pdf,
                    frame_token_getter=_get_current_frame_token,
                    apply_shapes_callback=_apply_ocr_shapes,
                    parent=self._parent_widget(),
                )
                dialog.studio.jumpToFrameRequested.connect(_jump_to_frame)
                dialog.finished.connect(
                    lambda *_: setattr(win, "_ocr_studio_dialog", None)
                )
                dialog.destroyed.connect(
                    lambda *_: setattr(win, "_ocr_studio_dialog", None)
                )
                win._ocr_studio_dialog = dialog
            else:
                dialog.studio.refresh()
                dialog.studio.select_tab(initial_tab)

            self._present_dialog(dialog)
        except Exception as exc:
            self._report_open_failure("OCR Studio", exc)

    def add_real_time_stamps(self) -> None:
        win = self._window
        existing_thread = getattr(win, "_timestamp_annotator_thread", None)
        if existing_thread is not None and existing_thread.isRunning():
            QtWidgets.QMessageBox.information(
                self._parent_widget(),
                self._tr("Busy"),
                self._tr("Timestamp annotation is already running."),
            )
            return

        start_dir = (
            str(Path(win.video_file).parent)
            if getattr(win, "video_file", None)
            else getattr(win, "lastOpenDir", None) or str(Path.home())
        )
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self._parent_widget(), self._tr("Select folder to annotate"), start_dir
        )
        if not folder:
            return

        class _TimestampAnnotatorWorker(QtCore.QObject):
            finished = QtCore.Signal(dict)
            failed = QtCore.Signal(str)

            def __init__(self, target_folder: str) -> None:
                super().__init__()
                self._target_folder = target_folder

            @QtCore.Slot()
            def run(self) -> None:
                try:
                    from annolid.postprocessing.video_timestamp_annotator import (
                        process_directory,
                    )

                    stats = process_directory(Path(self._target_folder))
                    self.finished.emit(dict(stats or {}))
                except Exception as exc:
                    self.failed.emit(str(exc))

        from annolid.gui.qt_threads import attach_worker_to_thread

        worker = _TimestampAnnotatorWorker(folder)

        def _cleanup() -> None:
            if getattr(win, "_timestamp_annotator_thread", None) is thread:
                win._timestamp_annotator_thread = None
                win._timestamp_annotator_worker = None
                win._timestamp_annotator_bridge = None

        thread, bridge = attach_worker_to_thread(
            worker,
            owner=self._parent_widget(),
            on_thread_finished=_cleanup,
        )

        def _on_finished(stats: dict) -> None:
            updated = int(stats.get("updated", 0))
            csvs_found = int(stats.get("csvs_found", 0))
            skipped = int(stats.get("skipped", 0))
            unmatched = int(stats.get("unmatched", 0))
            if hasattr(win, "status"):
                win.status(
                    f"Real-time timestamps updated for {updated}/{csvs_found} CSV(s)."
                )
            if csvs_found == 0:
                QtWidgets.QMessageBox.warning(
                    self._parent_widget(),
                    self._tr("No CSV Files Found"),
                    f"{self._tr('No CSV files were found in:')}\n{folder}",
                )
            elif updated == 0:
                QtWidgets.QMessageBox.warning(
                    self._parent_widget(),
                    self._tr("No CSVs Updated"),
                    (
                        f"{self._tr('No CSVs were updated in:')}\n{folder}\n\n"
                        f"CSVs found: {csvs_found}, skipped: {skipped}, unmatched: {unmatched}"
                    ),
                )
            else:
                QtWidgets.QMessageBox.information(
                    self._parent_widget(),
                    self._tr("Done"),
                    (
                        f"{self._tr('Timestamp annotation complete in:')}\n{folder}\n\n"
                        f"Updated: {updated}/{csvs_found} CSV(s) "
                        f"(skipped: {skipped}, unmatched: {unmatched})"
                    ),
                )

        def _on_failed(err_text: str) -> None:
            QtWidgets.QMessageBox.critical(
                self._parent_widget(),
                self._tr("Error"),
                f"{self._tr('Failed to add real-time stamps:')}\n{err_text}",
            )

        thread.started.connect(worker.run)
        bridge.connect(worker.finished, _on_finished, arity=1)
        bridge.connect(worker.failed, _on_failed, arity=1)
        worker.finished.connect(thread.quit, QtCore.Qt.DirectConnection)
        worker.failed.connect(thread.quit, QtCore.Qt.DirectConnection)

        win._timestamp_annotator_thread = thread
        win._timestamp_annotator_worker = worker
        win._timestamp_annotator_bridge = bridge
        if hasattr(win, "status"):
            win.status(f"Annotating real-time timestamps in {folder}...")
        thread.start()

    def open_identity_governor_dialog(
        self, *, annotation_dir: str | Path | None = None
    ) -> None:
        from annolid.gui.widgets.identity_governor_dialog import (
            IdentityGovernorDialog,
        )

        win = self._window
        try:
            dialog = getattr(win, "_identity_governor_dialog", None)
            if dialog is None:
                if annotation_dir and str(annotation_dir).strip():
                    initial_root = Path(str(annotation_dir)).expanduser().resolve()
                elif getattr(win, "video_results_folder", None):
                    initial_root = Path(win.video_results_folder).resolve()
                elif getattr(win, "annotation_dir", None):
                    initial_root = Path(win.annotation_dir).resolve()
                elif getattr(win, "lastOpenDir", None):
                    initial_root = Path(str(win.lastOpenDir)).resolve()
                else:
                    initial_root = Path.cwd()

                dialog = IdentityGovernorDialog(
                    initial_annotation_dir=initial_root,
                    parent=self._parent_widget(),
                )
                on_jump = getattr(
                    win,
                    "_on_identity_governor_jump_to_frame",
                    self.on_identity_governor_jump_to_frame,
                )
                on_repair = getattr(
                    win,
                    "_on_identity_governor_repair_applied",
                    self.on_identity_governor_repair_applied,
                )
                dialog.jump_to_frame_requested.connect(on_jump)
                dialog.repair_applied.connect(on_repair)
                dialog.finished.connect(
                    lambda *_: setattr(win, "_identity_governor_dialog", None)
                )
                dialog.destroyed.connect(
                    lambda *_: setattr(win, "_identity_governor_dialog", None)
                )
                win._identity_governor_dialog = dialog
            elif annotation_dir and str(annotation_dir).strip():
                resolved_target = str(Path(str(annotation_dir)).expanduser().resolve())
                if hasattr(dialog, "annotation_dir_edit"):
                    dialog.annotation_dir_edit.setText(resolved_target)
                    inspect_fn = getattr(dialog, "_inspect_current_folder", None)
                    if callable(inspect_fn):
                        inspect_fn(quiet=True)

            self._present_dialog(dialog)
            QtWidgets.QApplication.processEvents()
        except Exception as exc:
            self._report_open_failure("Identity Governor", exc)

    def on_identity_governor_jump_to_frame(self, frame_number: int) -> None:
        win = self._window
        try:
            if hasattr(win, "set_frame_number"):
                win.set_frame_number(int(frame_number))
        except Exception:
            logger.debug(
                "Failed to jump to frame %s from Identity Governor.",
                frame_number,
                exc_info=True,
            )

    def on_identity_governor_repair_applied(self, result: object) -> None:
        from annolid.infrastructure import AnnotationStore

        win = self._window
        try:
            AnnotationStore.invalidate_cache()
        except Exception:
            logger.debug(
                "Failed to invalidate AnnotationStore cache after identity repair.",
                exc_info=True,
            )

        try:
            repaired_dir = (
                getattr(result, "annotation_dir", None)
                or getattr(result, "output_path", None)
                or getattr(result, "pose_source", None)
            )
            active_dir = getattr(win, "video_results_folder", None) or getattr(
                win, "annotation_dir", None
            )
            same_folder = False
            if repaired_dir and active_dir:
                same_folder = (
                    Path(repaired_dir).expanduser().resolve()
                    == Path(active_dir).expanduser().resolve()
                )
            if (
                same_folder
                and not bool(getattr(win, "dirty", False))
                and hasattr(win, "set_frame_number")
                and getattr(win, "frame_number", None) is not None
            ):
                win.set_frame_number(int(win.frame_number))
        except Exception:
            logger.debug(
                "Failed to reload active frame after identity repair.", exc_info=True
            )

        try:
            dashboard_dialog = getattr(win, "_labeling_progress_dashboard_dialog", None)
            dashboard = getattr(dashboard_dialog, "dashboard", None)
            if dashboard is not None:
                dashboard.refresh_stats()
        except Exception:
            logger.debug(
                "Failed to refresh dashboard after identity repair.", exc_info=True
            )

    def open_pose_schema_dialog(self) -> None:
        win = self._window
        canvas = getattr(win, "canvas", None)
        point_labels = [
            getattr(shape, "label", None)
            for shape in getattr(canvas, "shapes", []) or []
            if str(getattr(shape, "shape_type", "")).lower() == "point"
            and getattr(shape, "label", None)
        ]
        uniq_labels = extract_labels_from_uniq_label_list(
            getattr(win, "uniqLabelList", None)
        )
        seq_labels = []
        try:
            widget = getattr(win, "keypoint_sequence_widget", None)
            if widget is not None:
                seq_labels = list(getattr(widget, "keypoint_order", lambda: [])() or [])
        except Exception:
            seq_labels = []
        keypoints = merge_keypoint_lists(seq_labels, point_labels, uniq_labels)

        start_dir = (
            str(win.video_results_folder)
            if getattr(win, "video_results_folder", None)
            else getattr(win, "outputDir", None)
            or getattr(win, "lastOpenDir", None)
            or str(Path.home())
        )

        found_schema = find_pose_schema_in_dir(start_dir)
        default_path = (
            str(found_schema)
            if found_schema is not None
            else str(Path(start_dir) / "pose_schema.json")
        )
        widget = getattr(win, "keypoint_sequence_widget", None)
        dock = getattr(win, "keypoint_sequence_dock", None)
        if widget is None:
            QtWidgets.QMessageBox.warning(
                self._parent_widget(),
                "Pose Manager Unavailable",
                "Keypoint sequencer dock is not available in this window.",
            )
            return

        schema = getattr(win, "_pose_schema", None)
        project_schema = getattr(win, "project_schema", None)
        if (
            schema is None
            and project_schema
            and getattr(project_schema, "pose_schema", None)
        ):
            try:
                schema = PoseSchema.from_dict(project_schema.pose_schema)  # type: ignore[arg-type]
            except Exception:
                schema = None

        schema_path = getattr(win, "_pose_schema_path", None) or default_path
        loaded_from_disk = False
        if schema is None and schema_path and Path(schema_path).expanduser().is_file():
            try:
                loaded_from_disk = bool(
                    widget.load_schema_from_path(str(schema_path), quiet=True)
                )
            except Exception:
                loaded_from_disk = False

        if not loaded_from_disk:
            widget.set_pose_schema(schema, schema_path)
            if schema is None:
                widget.load_keypoints_from_labels(keypoints)
            elif point_labels:
                # Only merge observed point keypoint labels into an existing schema
                # so non-keypoint polygon/zone labels do not pollute the skeleton.
                widget.load_keypoints_from_labels(point_labels)

        if dock is not None:
            try:
                dock.show()
                dock.raise_()
            except (RuntimeError, AttributeError, TypeError):
                logger.debug(
                    "Failed to show or raise pose schema dock",
                    exc_info=True,
                )

    def persist_pose_schema_to_project_schema(
        self, schema: PoseSchema, schema_path: str
    ) -> None:
        win = self._window
        project_schema = getattr(win, "project_schema", None) or default_behavior_spec()
        project_path = getattr(win, "project_schema_path", None)
        if project_path is None:
            if getattr(win, "video_file", None):
                project_path = (
                    Path(win.video_file).with_suffix("") / DEFAULT_SCHEMA_FILENAME
                )
            else:
                project_path = Path.cwd() / DEFAULT_SCHEMA_FILENAME

        try:
            project_path.parent.mkdir(parents=True, exist_ok=True)
            stored_path = schema_path
            try:
                stored_path = str(
                    Path(schema_path)
                    .resolve()
                    .relative_to(project_path.parent.resolve())
                )
            except Exception:
                stored_path = schema_path

            project_schema.pose_schema_path = stored_path
            project_schema.pose_schema = schema.to_dict()
            save_behavior_spec(project_schema, project_path)
            win.project_schema = project_schema
            win.project_schema_path = project_path
        except Exception:
            logger.debug(
                "Failed to persist pose schema into project schema.", exc_info=True
            )
