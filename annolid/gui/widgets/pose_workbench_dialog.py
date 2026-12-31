"""Non-modal Pose Estimation Workbench dialog (SLEAP / DeepLabCut workflow parity).

Provides a seven-tab background-threaded workbench integrated with the main Annolid
canvas (including live canvas pose rendering controls and double-click frame seeking):

1. Evaluate Pose (DLC RMSE/p-cutoff, SLEAP p50/p90/p95, PCK, OKS mAP, L/R swaps, worst frames)
2. Filter & Clean Pose (p-cutoff masking, jump/bone outlier cleaning, gap interpolation, smoothing)
3. Active Learning Outliers (extract diverse high-risk frames + editable LabelMe JSONs)
4. Pose Kinematics (per-keypoint speeds, bone lengths, joint angles, egocentric pose, dyadic pairs)
5. Labeled Video & Swap IDs (offline skeleton video renderer + swap identities from frame t forward)
6. Label QC (automated checks for L/R flips, chimeras, duplicate/split instances, bone/extent outliers, chain order, negative conflicts)
7. Cutie Mask -> Pose ID (auto-correct pose instance IDs from Cutie tracked masks & audit only ambiguous spans)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

from qtpy import QtCore, QtGui, QtWidgets

from annolid.annotation.pose_schema import find_pose_schema_in_dir
from annolid.gui.qt_threads import (
    NamedTaskThread,
    retire_worker_thread,
    safe_single_shot,
)
from annolid.gui.widgets.pose_workbench_tabs import PoseWorkbenchTabsMixin
from annolid.gui.widgets._qc_ui_helpers import (
    SortableTableWidgetItem,
    apply_status_label_style,
    infer_sort_key,
    severity_color,
)

_PoseWorkbenchWorker = NamedTaskThread


class PoseWorkbenchWidget(PoseWorkbenchTabsMixin, QtWidgets.QWidget):
    """Tabbed pose estimation workbench embeddable in a dialog or dock."""

    jumpToFrameRequested = QtCore.Signal(int)

    openDirectoryRequested = QtCore.Signal(str)

    queueFramesRequested = QtCore.Signal(list, str, dict)

    correctionApplied = QtCore.Signal(object)

    _TAB_KEYS = (
        "eval",
        "filter",
        "outliers",
        "kinematics",
        "video",
        "qc",
        "cutie_pose_id",
    )

    def __init__(
        self,
        owner_window: Optional[Any] = None,
        *,
        initial_tab: str = "eval",
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._owner_window = owner_window
        self._active_worker: Optional[_PoseWorkbenchWorker] = None
        self._last_eval_report = None
        self._last_kinematics_report = None
        self._last_qc_report = None
        self._qc_reviewed_keys: set[tuple[int, str, str, str, int]] = set()
        self._qc_visible_flags: list[Any] = []
        self._qc_table_populating: bool = False
        self._last_outlier_output_dir: Optional[str] = None
        self._build_ui()
        self.apply_owner_context()
        self.select_tab(initial_tab)

    def select_tab(self, tab_key: str) -> None:
        key = str(tab_key or "eval").strip().lower()
        if key in self._TAB_KEYS:
            self.tabs.setCurrentIndex(self._TAB_KEYS.index(key))

    def apply_owner_context(self) -> None:
        owner = self._owner_window
        if owner is None:
            return

        cand_dir: Optional[Path] = None
        video_file = getattr(owner, "video_file", None)
        if video_file and Path(str(video_file)).is_file():
            vp = str(Path(str(video_file)).resolve())
            for edit in (self.out_vid_edit, self.ren_vid_edit):
                if not edit.text().strip():
                    edit.setText(vp)
            maybe_dir = Path(vp).with_suffix("")
            if maybe_dir.is_dir():
                cand_dir = maybe_dir

        if cand_dir is None:
            for attr in ("video_results_folder", "annotation_dir"):
                raw_dir = getattr(owner, attr, None)
                if raw_dir and str(raw_dir).strip():
                    maybe_dir = Path(str(raw_dir)).expanduser()
                    if maybe_dir.is_dir():
                        cand_dir = maybe_dir.resolve()
                        break

        if cand_dir is not None:
            c_str = str(cand_dir)
            for edit in (
                self.eval_pred_edit,
                self.filter_src_edit,
                self.out_src_edit,
                self.kin_src_edit,
                self.ren_pose_edit,
                self.swap_dir_edit,
                self.qc_src_edit,
            ):
                if not edit.text().strip():
                    edit.setText(c_str)
            if hasattr(self, "cutie_pose_audit_widget"):
                self.cutie_pose_audit_widget.apply_owner_context()

        cur_frame = getattr(owner, "frame_number", None)
        if cur_frame is None:
            cur_frame = getattr(owner, "current_frame_number", None)
        if isinstance(cur_frame, int) and cur_frame >= 0:
            self.swap_start_spin.setValue(cur_frame)

        # Sync PoseSchema path
        ps_path = getattr(owner, "pose_schema_path", None)
        if not ps_path:
            seq = getattr(owner, "keypoint_sequencer", None)
            if seq is not None and callable(getattr(seq, "schema_path", None)):
                ps_path = seq.schema_path()
        if not ps_path and self.filter_src_edit.text().strip():
            found = find_pose_schema_in_dir(
                self.filter_src_edit.text().strip(), search_parent=True
            )
            if found is not None:
                ps_path = str(found)
        if ps_path and not self.pose_schema_edit.text().strip():
            self.pose_schema_edit.setText(str(ps_path))

        # Sync live Canvas display controls
        canvas = getattr(owner, "canvas", None)
        if canvas is not None:
            mode = getattr(canvas, "poseColorMode", lambda: "instance")()
            idx = self.canvas_color_combo.findData(mode)
            if idx >= 0:
                self.canvas_color_combo.blockSignals(True)
                self.canvas_color_combo.setCurrentIndex(idx)
                self.canvas_color_combo.blockSignals(False)
            thr = float(getattr(canvas, "poseConfidenceThreshold", lambda: 0.0)())
            self.canvas_pcutoff_spin.blockSignals(True)
            self.canvas_pcutoff_spin.setValue(thr)
            self.canvas_pcutoff_spin.blockSignals(False)
            show_lbl = bool(getattr(canvas, "showPoseLabels", lambda: False)())
            self.canvas_show_labels_cb.blockSignals(True)
            self.canvas_show_labels_cb.setChecked(show_lbl)
            self.canvas_show_labels_cb.blockSignals(False)

            show_occ = bool(getattr(canvas, "showOccludedKeypoints", lambda: True)())
            self.canvas_show_occluded_cb.blockSignals(True)
            self.canvas_show_occluded_cb.setChecked(show_occ)
            self.canvas_show_occluded_cb.blockSignals(False)

            focus_mode = str(getattr(canvas, "instanceFocusMode", lambda: "manual")())
            f_idx = self.canvas_focus_combo.findData(focus_mode)
            if f_idx >= 0:
                self.canvas_focus_combo.blockSignals(True)
                self.canvas_focus_combo.setCurrentIndex(f_idx)
                self.canvas_focus_combo.blockSignals(False)

            show_trails = bool(getattr(canvas, "showPoseTrails", lambda: False)())
            self.canvas_trails_cb.blockSignals(True)
            self.canvas_trails_cb.setChecked(show_trails)
            self.canvas_trails_cb.blockSignals(False)

            trail_len = int(getattr(canvas, "poseTrailLength", lambda: 15)())
            self.canvas_trail_len_spin.blockSignals(True)
            self.canvas_trail_len_spin.setValue(max(2, min(120, trail_len)))
            self.canvas_trail_len_spin.blockSignals(False)

            trail_node = str(getattr(canvas, "poseTrailNode", lambda: "centroid")())
            t_idx = self.canvas_trail_node_combo.findData(trail_node)
            if t_idx >= 0:
                self.canvas_trail_node_combo.blockSignals(True)
                self.canvas_trail_node_combo.setCurrentIndex(t_idx)
                self.canvas_trail_node_combo.blockSignals(False)

    def _apply_canvas_display_settings(self) -> None:
        owner = self._owner_window
        canvas = getattr(owner, "canvas", None) if owner is not None else None
        if canvas is None:
            return
        mode = str(self.canvas_color_combo.currentData() or "instance")
        if hasattr(canvas, "setPoseColorMode"):
            canvas.setPoseColorMode(mode)
        if hasattr(canvas, "setPoseConfidenceThreshold"):
            canvas.setPoseConfidenceThreshold(float(self.canvas_pcutoff_spin.value()))
        if hasattr(canvas, "setShowPoseLabels"):
            canvas.setShowPoseLabels(bool(self.canvas_show_labels_cb.isChecked()))
        if hasattr(canvas, "setShowOccludedKeypoints"):
            canvas.setShowOccludedKeypoints(
                bool(self.canvas_show_occluded_cb.isChecked())
            )
        if hasattr(canvas, "setInstanceFocusMode"):
            canvas.setInstanceFocusMode(
                str(self.canvas_focus_combo.currentData() or "manual")
            )
        if hasattr(canvas, "setShowPoseTrails"):
            canvas.setShowPoseTrails(bool(self.canvas_trails_cb.isChecked()))
        if hasattr(canvas, "setPoseTrailLength"):
            canvas.setPoseTrailLength(int(self.canvas_trail_len_spin.value()))
        if hasattr(canvas, "setPoseTrailNode"):
            canvas.setPoseTrailNode(
                str(self.canvas_trail_node_combo.currentData() or "centroid")
            )

    def _browse_file(self, edit: QtWidgets.QLineEdit, title: str, filt: str) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, title, edit.text().strip() or str(Path.home()), filt
        )
        if path:
            edit.setText(path)

    def _browse_dir(self, edit: QtWidgets.QLineEdit, title: str) -> None:
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, title, edit.text().strip() or str(Path.home())
        )
        if path:
            edit.setText(path)

    def _browse_save_file(
        self, edit: QtWidgets.QLineEdit, title: str, filt: str
    ) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, title, edit.text().strip() or str(Path.home()), filt
        )
        if path:
            edit.setText(path)

    def _pose_schema_arg(self) -> Optional[str]:
        raw = self.pose_schema_edit.text().strip()
        return raw if raw else None

    def _open_fastpose_studio(self) -> None:
        owner = self._owner_window
        if owner is not None and callable(getattr(owner, "open_fastpose_studio", None)):
            owner.open_fastpose_studio(initial_tab="train")
            return
        from annolid.gui.widgets.fastpose_studio_dialog import FastPoseStudioDialog

        dlg = FastPoseStudioDialog(owner_window=owner, initial_tab="train", parent=self)
        dlg.show()

    def _open_vlm_keypoint_draft_studio(self) -> None:
        owner = self._owner_window
        if owner is not None and callable(
            getattr(owner, "open_vlm_keypoint_draft_studio", None)
        ):
            owner.open_vlm_keypoint_draft_studio(initial_tab="define")
            return
        from annolid.gui.widgets.vlm_keypoint_draft_dialog import (
            VLMKeypointDraftDialog,
        )

        dlg = VLMKeypointDraftDialog(
            owner_window=owner, initial_tab="define", parent=self
        )
        dlg.show()

    def _open_keypoint_moseq_studio(self) -> None:
        owner = self._owner_window
        if owner is not None and callable(
            getattr(owner, "open_keypoint_moseq_studio", None)
        ):
            owner.open_keypoint_moseq_studio(initial_tab="setup")
            return
        from annolid.gui.widgets.keypoint_moseq_dialog import KeypointMoSeqStudioDialog

        dlg = KeypointMoSeqStudioDialog(
            owner_window=owner, initial_tab="setup", parent=self
        )
        dlg.show()

    def _emit_jump_from_table(self, table: QtWidgets.QTableWidget, row: int) -> None:
        cell = table.item(row, 0)
        if cell is None:
            return
        try:
            self.jumpToFrameRequested.emit(max(0, int(float(cell.text().strip()))))
        except ValueError:
            pass

    def _start_job(self, task_name: str, fn: Callable[[], Any]) -> None:
        if self._active_worker is not None and self._active_worker.isRunning():
            QtWidgets.QMessageBox.information(
                self,
                "Task Running",
                "Another Pose Workbench task is still running. Please wait for it to finish.",
            )
            return
        self.status_label.setText(f"Running {task_name}…")
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(True)
        worker = _PoseWorkbenchWorker(task_name, fn, parent=self)
        worker.finishedResult.connect(self._on_worker_finished)
        worker.failed.connect(self._on_worker_failed)
        worker.finished.connect(self._on_worker_cleanup)
        self._active_worker = worker
        worker.start()

    def _on_worker_cleanup(self) -> None:
        self.progress_bar.setVisible(False)
        self.progress_bar.setRange(0, 100)
        if self._active_worker is not None:
            self._active_worker.deleteLater()
            self._active_worker = None

    def _on_worker_failed(self, task_name: str, error_msg: str) -> None:
        self.status_label.setText(f"{task_name} failed: {error_msg}")
        QtWidgets.QMessageBox.warning(self, f"{task_name} Failed", error_msg)

    def _on_worker_finished(self, task_name: str, result: Any) -> None:
        if task_name == "eval":
            self._populate_eval_result(result)
        elif task_name == "filter":
            self._populate_filter_result(result)
        elif task_name == "outliers":
            self._populate_outliers_result(result)
        elif task_name == "kinematics":
            self._populate_kinematics_result(result)
        elif task_name == "render_video":
            self.video_swap_log.appendPlainText(
                f"Rendered labeled video: {result.output_video_path} "
                f"({result.frames_rendered} frames, {result.frames_with_pose} with pose, mode={result.color_mode})"
            )
            self.status_label.setText(
                f"Labeled video written to {result.output_video_path}"
            )
        elif task_name == "swap_pose":
            tag = "DRY-RUN" if result.dry_run else "APPLIED"
            self.video_swap_log.appendPlainText(
                f"[{tag}] Swapped '{result.instance_a}' <-> '{result.instance_b}' from frame {result.start_frame}: "
                f"{result.frames_modified}/{result.frames_scanned} frames, "
                f"{result.points_swapped} keypoints + {result.polygons_swapped} polygons."
            )
            self.status_label.setText(
                f"Swap {tag.lower()} complete ({result.frames_modified} frames)."
            )
        elif task_name == "qc":
            self._populate_qc_result(result)

    def _run_eval(self) -> None:
        gt = self.eval_gt_edit.text().strip()
        pred = self.eval_pred_edit.text().strip()
        if not gt or not pred:
            QtWidgets.QMessageBox.warning(
                self,
                "Missing Inputs",
                "Please specify both Ground Truth and Predictions paths.",
            )
            return
        ps = self._pose_schema_arg()
        pcut = float(self.eval_pcutoff_spin.value())
        sigma = float(self.eval_sigma_spin.value())

        def _job():
            from annolid.postprocessing.pose_evaluation import evaluate_pose_predictions

            return evaluate_pose_predictions(
                gt, pred, pose_schema=ps, pcutoff=pcut, oks_sigma=sigma
            )

        self._start_job("eval", _job)

    def _populate_eval_result(self, report) -> None:
        self._last_eval_report = report
        self.eval_export_btn.setEnabled(True)

        def _f(v):
            return "n/a" if v is None else f"{v:.2f}"

        swap_txt = (
            "n/a" if report.swap_rate is None else f"{report.swap_rate * 100:.1f}%"
        )
        self.eval_summary_label.setText(
            f"RMSE: {_f(report.rmse_px)} px (at pcut={report.pcutoff:.2f}: {_f(report.rmse_pcutoff_px)} px) | "
            f"Median/p90/p95: {_f(report.p50_px)} / {_f(report.p90_px)} / {_f(report.p95_px)} px | "
            f"OKS mAP: {report.oks_map:.3f} (AP50={report.oks_ap50:.3f}) | "
            f"KP F1: {report.keypoint_f1:.3f} | L/R Swap: {swap_txt}"
        )

        self.eval_kp_table.setRowCount(len(report.per_keypoint))
        for r_i, row in enumerate(report.per_keypoint):
            vals = [
                row.keypoint,
                f"{row.matched_count}/{row.gt_count}",
                f"{row.recall * 100:.1f}%",
                _f(row.rmse_px),
                _f(row.rmse_pcutoff_px),
                _f(row.p50_px),
                _f(row.p90_px),
                _f(row.p95_px),
            ]
            for c_i, txt in enumerate(vals):
                self.eval_kp_table.setItem(r_i, c_i, QtWidgets.QTableWidgetItem(txt))

        self.eval_worst_table.setRowCount(len(report.worst_frames))
        for r_i, wf in enumerate(report.worst_frames):
            vals = [
                str(wf.frame_index),
                wf.image_path or "",
                f"{wf.matched_instances}/{wf.gt_instances}",
                str(wf.missing_keypoints),
                _f(wf.mean_error_px),
                str(wf.swaps),
            ]
            for c_i, txt in enumerate(vals):
                self.eval_worst_table.setItem(r_i, c_i, QtWidgets.QTableWidgetItem(txt))

        self.status_label.setText(
            f"Evaluated {report.frames_evaluated}/{report.frames_gt} frames ({report.matched_keypoints_total} keypoints)."
        )

    def _export_eval_report(self) -> None:
        if self._last_eval_report is None:
            return
        out_dir = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Output Folder for Pose Evaluation Report", str(Path.home())
        )
        if not out_dir:
            return
        from annolid.postprocessing.pose_evaluation import write_pose_eval_report_bundle

        artifacts = write_pose_eval_report_bundle(self._last_eval_report, out_dir)
        self.status_label.setText(f"Evaluation report exported to {artifacts['html']}")

    def _run_filter(self) -> None:
        src = self.filter_src_edit.text().strip()
        if not src:
            QtWidgets.QMessageBox.warning(
                self, "Missing Input", "Please specify an Input Pose source."
            )
            return
        out = self.filter_out_edit.text().strip() or None
        ps = self._pose_schema_arg()
        method = str(self.filter_method_combo.currentData() or "savgol")
        interp = str(self.filter_interp_combo.currentData() or "linear")
        window = int(self.filter_window_spin.value())
        max_gap = int(self.filter_max_gap_spin.value())
        min_conf = float(self.filter_min_conf_spin.value())
        max_jump = float(self.filter_max_jump_spin.value())
        enforce_bones = bool(self.filter_bone_cb.isChecked())

        def _job():
            from annolid.postprocessing.pose_filtering import (
                PoseFilterConfig,
                filter_pose_source,
            )

            cfg = PoseFilterConfig(
                min_confidence=min_conf if min_conf > 0.0 else None,
                max_jump_px=max_jump if max_jump > 0.0 else None,
                enforce_bone_bounds=enforce_bones,
                interpolate=interp,
                max_gap_frames=max_gap,
                method=method,
                window_length=window,
            )
            return filter_pose_source(src, output_path=out, config=cfg, pose_schema=ps)

        self._start_job("filter", _job)

    def _populate_filter_result(self, report) -> None:
        msg = (
            f"Filtered {report.frames_processed} frames ({report.method}, interp={report.interpolate})\n"
            f"Output: {report.output_path}\n"
            f"Masked: low_conf={report.masked_low_confidence}, jumps={report.masked_jump_outliers}, "
            f"bones={report.masked_bone_outliers}\n"
            f"Interpolated gaps: {report.gaps_interpolated} | Smoothed points: {report.points_smoothed}\n"
            f"Mean displacement: {report.mean_displacement_px:.2f} px (max {report.max_displacement_px:.2f} px)\n"
        )
        self.filter_log_text.appendPlainText(msg)
        self.status_label.setText(f"Filtered pose saved to {report.output_path}")

    def _on_outlier_queue_mode_toggled(self, _checked: bool) -> None:
        queue_only = bool(self.out_queue_only_cb.isChecked())
        self.out_dst_edit.setEnabled(not queue_only)
        self.out_run_btn.setText(
            "Queue Outlier Frames" if queue_only else "Extract Outlier Frames"
        )

    def _run_outliers(self) -> None:
        src = self.out_src_edit.text().strip()
        vid = self.out_vid_edit.text().strip()
        dst = self.out_dst_edit.text().strip()
        queue_only = bool(self.out_queue_only_cb.isChecked())
        if not src or not vid or (not queue_only and not dst):
            QtWidgets.QMessageBox.warning(
                self,
                "Missing Inputs",
                (
                    "Please specify Pose Predictions and Source Video."
                    if queue_only
                    else "Please specify Pose Predictions, Source Video, and Output Folder."
                ),
            )
            return
        ps = self._pose_schema_arg()
        n_frames = int(self.out_num_spin.value())
        min_gap = int(self.out_gap_spin.value())
        min_conf = float(self.out_conf_spin.value())

        def _job():
            from annolid.data.frame_sampling import extract_pose_outlier_frames

            return extract_pose_outlier_frames(
                src,
                vid,
                dst if not queue_only else None,
                pose_schema=ps,
                num_frames=n_frames,
                min_frame_gap=min_gap,
                min_confidence=min_conf,
                extract_images=not queue_only,
            )

        self._start_job("outliers", _job)

    def _populate_outliers_result(self, res) -> None:
        extracted = bool(res.frames_extracted > 0 and res.saved_images)
        self._last_outlier_output_dir = res.output_dir if extracted else None
        self.out_open_btn.setEnabled(extracted)
        self.out_table.setRowCount(len(res.selected_frames))
        reasons_map = {}
        for r_i, item in enumerate(res.selected_frames):
            reason_text = (
                "; ".join(item.reasons) or f"outlier score={item.total_score:.2f}"
            )
            reasons_map[int(item.frame_index)] = reason_text
            vals = [
                str(item.frame_index),
                f"{item.total_score:.2f}",
                str(item.low_conf_count),
                str(item.jump_count),
                str(item.bone_outlier_count),
                reason_text,
            ]
            for c_i, txt in enumerate(vals):
                self.out_table.setItem(r_i, c_i, QtWidgets.QTableWidgetItem(txt))
        if extracted:
            self.status_label.setText(
                f"Extracted {res.frames_extracted} outlier frame(s) -> {res.output_dir}"
            )
        else:
            indices = [int(item.frame_index) for item in res.selected_frames]
            self.status_label.setText(
                f"Queued {len(indices)} pose outlier frame(s) directly in video (no PNGs extracted)."
            )
            if indices:
                self.queueFramesRequested.emit(
                    indices, str(res.video_path), reasons_map
                )

    def _open_outlier_output(self) -> None:
        if self._last_outlier_output_dir:
            self.openDirectoryRequested.emit(self._last_outlier_output_dir)

    def _run_kinematics(self) -> None:
        src = self.kin_src_edit.text().strip()
        if not src:
            QtWidgets.QMessageBox.warning(
                self, "Missing Input", "Please specify a Pose Source."
            )
            return
        ps = self._pose_schema_arg()
        fps = float(self.kin_fps_spin.value())
        ppc = float(self.kin_ppc_spin.value())
        conf = float(self.kin_conf_spin.value())

        def _job():
            from annolid.postprocessing.pose_kinematics import analyze_pose_kinematics

            return analyze_pose_kinematics(
                src,
                pose_schema=ps,
                fps=fps,
                px_per_cm=ppc if ppc > 0.0 else None,
                min_confidence=conf if conf > 0.0 else None,
            )

        self._start_job("kinematics", _job)

    def _populate_kinematics_result(self, report) -> None:
        self._last_kinematics_report = report
        self.kin_export_btn.setEnabled(True)

        self.kin_kp_table.setRowCount(len(report.keypoint_rows))
        for r_i, r in enumerate(report.keypoint_rows):
            for c_i, txt in enumerate(
                [
                    r.instance,
                    r.keypoint,
                    str(r.observed_frames),
                    f"{r.mean_speed_px_s:.2f}",
                    f"{r.p95_speed_px_s:.2f}",
                    f"{r.total_distance_px:.1f}",
                ]
            ):
                self.kin_kp_table.setItem(r_i, c_i, QtWidgets.QTableWidgetItem(txt))

        self.kin_bone_table.setRowCount(len(report.bone_rows))
        for r_i, b in enumerate(report.bone_rows):
            for c_i, txt in enumerate(
                [
                    b.instance,
                    f"{b.kp_a}-{b.kp_b}",
                    str(b.count),
                    f"{b.median_px:.2f}",
                    f"{b.std_px:.2f}",
                ]
            ):
                self.kin_bone_table.setItem(r_i, c_i, QtWidgets.QTableWidgetItem(txt))

        self.kin_angle_table.setRowCount(len(report.joint_angle_rows))
        for r_i, j in enumerate(report.joint_angle_rows):
            for c_i, txt in enumerate(
                [
                    j.instance,
                    f"{j.kp_a}-{j.vertex}-{j.kp_b}",
                    str(j.count),
                    f"{j.mean_deg:.1f}",
                    f"{j.std_deg:.1f}",
                    f"{j.mean_angular_velocity_deg_s:.1f}",
                ]
            ):
                self.kin_angle_table.setItem(r_i, c_i, QtWidgets.QTableWidgetItem(txt))

        self.kin_dyadic_table.setRowCount(len(report.dyadic_rows))
        for r_i, d in enumerate(report.dyadic_rows):
            for c_i, txt in enumerate(
                [
                    d.instance_a,
                    d.kp_a,
                    d.instance_b,
                    d.kp_b,
                    f"{d.mean_distance_px:.1f}",
                    f"{d.close_contact_seconds:.2f}",
                ]
            ):
                self.kin_dyadic_table.setItem(r_i, c_i, QtWidgets.QTableWidgetItem(txt))

        self.status_label.setText(
            f"Analyzed {report.frames_analyzed} frames ({len(report.keypoint_rows)} keypoint tracks, "
            f"{len(report.joint_angle_rows)} joint angles)."
        )

    def _export_kinematics_bundle(self) -> None:
        if self._last_kinematics_report is None:
            return
        out_dir = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Output Folder for Pose Kinematics Bundle", str(Path.home())
        )
        if not out_dir:
            return
        from annolid.postprocessing.pose_kinematics import write_pose_kinematics_bundle

        artifacts = write_pose_kinematics_bundle(self._last_kinematics_report, out_dir)
        self.status_label.setText(
            f"Exported {len(artifacts)} pose kinematics files to {out_dir}"
        )

    def _run_render_video(self) -> None:
        vid = self.ren_vid_edit.text().strip()
        pose = self.ren_pose_edit.text().strip()
        out = self.ren_out_edit.text().strip()
        if not vid or not pose or not out:
            QtWidgets.QMessageBox.warning(
                self,
                "Missing Inputs",
                "Please specify Source Video, Pose Source, and Output Video path.",
            )
            return
        ps = self._pose_schema_arg()
        color_mode = str(self.ren_color_combo.currentData() or "instance")
        min_conf = float(self.ren_conf_spin.value())
        trail = int(self.ren_trail_spin.value())
        draw_lbl = bool(self.ren_labels_cb.isChecked())
        raw_node_text = self.ren_trail_node_combo.currentText().strip()
        raw_node_idx = self.ren_trail_node_combo.findText(raw_node_text)
        trail_node = (
            str(self.ren_trail_node_combo.itemData(raw_node_idx) or "all")
            if raw_node_idx >= 0
            else (raw_node_text or "all")
        )
        trail_alpha = float(self.ren_trail_alpha_spin.value())
        trail_fade = bool(self.ren_trail_fade_cb.isChecked())
        start_f = int(self.ren_start_spin.value())
        end_raw = int(self.ren_end_spin.value())
        end_f = end_raw if end_raw >= 0 else None
        include_unlabeled = bool(self.ren_include_unlabeled_cb.isChecked())

        def _job():
            from annolid.postprocessing.pose_video_renderer import (
                PoseVideoRenderConfig,
                render_pose_video,
            )

            cfg = PoseVideoRenderConfig(
                color_mode=color_mode,
                min_confidence=min_conf if min_conf > 0.0 else None,
                trail_length=trail,
                trail_node=trail_node,
                trail_alpha=trail_alpha,
                trail_alpha_fade=trail_fade,
                draw_labels=draw_lbl,
                include_unlabeled=include_unlabeled,
                start_frame=start_f,
                end_frame=end_f,
            )
            return render_pose_video(vid, pose, out, pose_schema=ps, config=cfg)

        self._start_job("render_video", _job)

    def _toggle_qc_thresholds(self, checked: bool) -> None:
        self.qc_thresholds_box.setVisible(bool(checked))
        self.qc_thresholds_toggle_btn.setText(
            "Thresholds ▾" if checked else "Thresholds ▸"
        )

    def _reset_qc_defaults(self) -> None:
        self.qc_user_only_cb.setChecked(True)
        self.qc_exclude_occluded_cb.setChecked(True)
        for key, cb in self.qc_detector_cbs.items():
            cb.setChecked(key != "chain_order")
        self.qc_chains_edit.clear()
        self.qc_bone_mad_spin.setValue(4.0)
        self.qc_extent_mad_spin.setValue(4.0)
        self.qc_chimera_ratio_spin.setValue(2.6)
        self.qc_dup_score_spin.setValue(0.55)
        self.qc_chain_angle_spin.setValue(135.0)

    def _build_qc_config(self):
        from annolid.postprocessing.pose_label_qc import PoseLabelQCConfig

        chains: list[tuple[str, ...]] = []
        raw_chains = self.qc_chains_edit.text().strip()
        if raw_chains:
            for chunk in raw_chains.split(";"):
                parts = tuple(p.strip() for p in chunk.split(",") if p.strip())
                if len(parts) >= 3:
                    chains.append(parts)
        return PoseLabelQCConfig(
            user_instances_only=bool(self.qc_user_only_cb.isChecked()),
            exclude_occluded_geometry=bool(self.qc_exclude_occluded_cb.isChecked()),
            detect_lr_flip=bool(self.qc_detector_cbs["lr_flip"].isChecked()),
            detect_chimera=bool(self.qc_detector_cbs["chimera"].isChecked()),
            chimera_bridge_ratio=float(self.qc_chimera_ratio_spin.value()),
            detect_duplicate_split=bool(
                self.qc_detector_cbs["duplicate_split"].isChecked()
            ),
            duplicate_score_threshold=float(self.qc_dup_score_spin.value()),
            detect_bone_outliers=bool(self.qc_detector_cbs["bone_outlier"].isChecked()),
            bone_mad_threshold=float(self.qc_bone_mad_spin.value()),
            detect_pose_extent=bool(self.qc_detector_cbs["pose_extent"].isChecked()),
            extent_mad_threshold=float(self.qc_extent_mad_spin.value()),
            detect_chain_order=bool(
                self.qc_detector_cbs["chain_order"].isChecked() or chains
            ),
            ordered_chains=tuple(chains),
            chain_turn_angle_deg=float(self.qc_chain_angle_spin.value()),
            detect_negative_conflicts=bool(
                self.qc_detector_cbs["negative_conflict"].isChecked()
            ),
        )

    def _run_qc(self) -> None:
        src = self.qc_src_edit.text().strip()
        if not src:
            QtWidgets.QMessageBox.warning(
                self, "Missing Input", "Please specify a Pose Source to check."
            )
            return
        ps = self._pose_schema_arg()
        cfg = self._build_qc_config()

        def _job():
            from annolid.postprocessing.pose_label_qc import run_pose_label_qc

            return run_pose_label_qc(src, pose_schema=ps, config=cfg)

        self._start_job("qc", _job)

    def _populate_qc_result(self, report) -> None:
        from annolid.postprocessing.pose_label_qc import ISSUE_LABELS

        self._last_qc_report = report
        # Keep only reviewed keys that still exist in the new scan.
        valid_keys = {fl.review_key for fl in report.flags}
        self._qc_reviewed_keys &= valid_keys

        self.qc_export_btn.setEnabled(True)
        self.qc_queue_btn.setEnabled(bool(report.flags))

        self.qc_filter_combo.blockSignals(True)
        self.qc_filter_combo.clear()
        self.qc_filter_combo.addItem(f"All Issues ({len(report.flags)})", "all")
        for issue_type, count in sorted(report.issue_counts.items()):
            label = ISSUE_LABELS.get(issue_type, issue_type)
            self.qc_filter_combo.addItem(f"{label} ({count})", issue_type)
        self.qc_filter_combo.blockSignals(False)

        warn_suffix = (
            f" | Note: {'; '.join(report.warnings)}" if report.warnings else ""
        )
        self.qc_summary_label.setText(
            f"Scanned {report.frames_scanned} frame(s), {report.instances_scanned} instance(s) "
            f"-> {len(report.flags)} issue(s) across {len(report.flagged_frames)} frame(s)"
            f"{warn_suffix}"
        )
        apply_status_label_style(
            self.qc_summary_label, "warning" if report.flags else "passed"
        )
        self._render_qc_table()
        self.status_label.setText(
            f"Pose Label QC found {len(report.flags)} issue(s) across {len(report.flagged_frames)} frame(s)."
        )

    def _qc_flag_for_row(self, row: int) -> Any:
        rev_item = self.qc_table.item(row, 0)
        if rev_item is not None:
            flag = rev_item.data(QtCore.Qt.UserRole + 1)
            if flag is not None:
                return flag
        if 0 <= row < len(self._qc_visible_flags):
            return self._qc_visible_flags[row]
        return None

    def _apply_qc_row_reviewed_style(self, row: int, reviewed: bool) -> None:
        pal = self.qc_table.palette()
        muted = pal.color(QtGui.QPalette.Disabled, QtGui.QPalette.Text)
        normal = pal.color(QtGui.QPalette.Active, QtGui.QPalette.Text)
        brush = QtGui.QBrush(muted if reviewed else normal)
        for col in range(1, self.qc_table.columnCount()):
            cell = self.qc_table.item(row, col)
            if cell is None:
                continue
            if not reviewed and col == 4:
                sev_col = severity_color("warning", widget=self.qc_table)
                if sev_col is not None:
                    cell.setForeground(QtGui.QBrush(sev_col))
                    continue
            cell.setForeground(brush)

    def _render_qc_table(self) -> None:
        report = self._last_qc_report
        if report is None:
            self.qc_table.setRowCount(0)
            self._qc_visible_flags = []
            self.qc_reviewed_label.setText("0 / 0 reviewed")
            for btn in (
                self.qc_prev_btn,
                self.qc_next_unreviewed_btn,
                self.qc_mark_all_btn,
                self.qc_clear_reviewed_btn,
            ):
                btn.setEnabled(False)
            return

        selected_type = str(self.qc_filter_combo.currentData() or "all")
        hide_reviewed = bool(self.qc_hide_reviewed_cb.isChecked())
        query = self.qc_search_edit.text().strip().lower()

        visible_flags = []
        for fl in report.flags:
            if selected_type != "all" and fl.issue_type != selected_type:
                continue
            if hide_reviewed and fl.review_key in self._qc_reviewed_keys:
                continue
            if query:
                hay = " ".join(
                    [
                        str(fl.frame_index),
                        str(fl.instance_name),
                        str(fl.issue_label),
                        str(fl.issue_type),
                        " ".join(fl.keypoints),
                        str(fl.details),
                    ]
                ).lower()
                if query not in hay:
                    continue
            visible_flags.append(fl)

        self._qc_visible_flags = visible_flags
        was_sorting = self.qc_table.isSortingEnabled()
        self.qc_table.setSortingEnabled(False)
        self._qc_table_populating = True
        try:
            self.qc_table.setRowCount(len(visible_flags))
            for r_i, fl in enumerate(visible_flags):
                is_reviewed = fl.review_key in self._qc_reviewed_keys
                rev_item = SortableTableWidgetItem("", sort_key=1 if is_reviewed else 0)
                rev_item.setFlags(
                    QtCore.Qt.ItemIsEnabled
                    | QtCore.Qt.ItemIsSelectable
                    | QtCore.Qt.ItemIsUserCheckable
                )
                rev_item.setCheckState(
                    QtCore.Qt.Checked if is_reviewed else QtCore.Qt.Unchecked
                )
                rev_item.setData(QtCore.Qt.UserRole, fl.review_key)
                rev_item.setData(QtCore.Qt.UserRole + 1, fl)
                self.qc_table.setItem(r_i, 0, rev_item)

                vals = (
                    (str(fl.frame_index), float(fl.frame_index)),
                    (fl.instance_name, str(fl.instance_name).lower()),
                    (f"{fl.score:.2f}", float(fl.score)),
                    (fl.issue_label, str(fl.issue_label).lower()),
                    (fl.details, infer_sort_key(fl.details)),
                )
                for c_offset, (txt, skey) in enumerate(vals, start=1):
                    item = SortableTableWidgetItem(txt, sort_key=skey)
                    self.qc_table.setItem(r_i, c_offset, item)
                self._apply_qc_row_reviewed_style(r_i, is_reviewed)
        finally:
            self._qc_table_populating = False
            self.qc_table.setSortingEnabled(was_sorting)
        self._update_qc_reviewed_counter()

    def _update_qc_reviewed_counter(self) -> None:
        report = self._last_qc_report
        total = len(report.flags) if report is not None else 0
        reviewed = len(self._qc_reviewed_keys)
        self.qc_reviewed_label.setText(f"{reviewed} / {total} reviewed")
        has_rows = self.qc_table.rowCount() > 0
        self.qc_prev_btn.setEnabled(has_rows)
        self.qc_next_unreviewed_btn.setEnabled(has_rows)
        self.qc_mark_all_btn.setEnabled(has_rows)
        self.qc_clear_reviewed_btn.setEnabled(reviewed > 0)
        self.qc_queue_btn.setEnabled(bool(self._qc_visible_flags or total))

    def _on_qc_table_item_changed(self, item: QtWidgets.QTableWidgetItem) -> None:
        if self._qc_table_populating or item.column() != 0:
            return
        key = item.data(QtCore.Qt.UserRole)
        if not isinstance(key, tuple):
            return
        is_checked = item.checkState() == QtCore.Qt.Checked
        if is_checked:
            self._qc_reviewed_keys.add(key)
        else:
            self._qc_reviewed_keys.discard(key)
        self._apply_qc_row_reviewed_style(item.row(), is_checked)
        self._update_qc_reviewed_counter()
        if self.qc_hide_reviewed_cb.isChecked():
            safe_single_shot(self, 0, self._render_qc_table)

    def _activate_qc_row(self, row: int, *, mark_reviewed: bool = True) -> None:
        fl = self._qc_flag_for_row(row)
        if fl is None:
            return
        self.qc_table.selectRow(row)
        if mark_reviewed:
            self._qc_reviewed_keys.add(fl.review_key)
            rev_item = self.qc_table.item(row, 0)
            if rev_item is not None:
                self._qc_table_populating = True
                try:
                    rev_item.setCheckState(QtCore.Qt.Checked)
                finally:
                    self._qc_table_populating = False
            self._apply_qc_row_reviewed_style(row, True)
            self._update_qc_reviewed_counter()
        self.jumpToFrameRequested.emit(max(0, int(fl.frame_index)))
        if mark_reviewed and self.qc_hide_reviewed_cb.isChecked():
            safe_single_shot(self, 0, self._render_qc_table)

    def _on_qc_table_double_clicked(self, row: int, _col: int) -> None:
        self._activate_qc_row(row, mark_reviewed=True)

    def _step_qc_issue(self, delta: int) -> None:
        count = self.qc_table.rowCount()
        if count <= 0:
            return
        cur = self.qc_table.currentRow()
        nxt = (cur + delta) % count if cur >= 0 else 0
        self._activate_qc_row(nxt, mark_reviewed=False)

    def _jump_next_unreviewed_qc(self) -> None:
        count = self.qc_table.rowCount()
        if count <= 0:
            return
        start = max(0, self.qc_table.currentRow() + 1)
        for offset in range(count):
            row = (start + offset) % count
            fl = self._qc_flag_for_row(row)
            if fl is not None and fl.review_key not in self._qc_reviewed_keys:
                self._activate_qc_row(row, mark_reviewed=True)
                return
        self.status_label.setText("All visible QC issues have been reviewed.")

    def _mark_visible_qc_reviewed(self) -> None:
        for row in range(self.qc_table.rowCount()):
            fl = self._qc_flag_for_row(row)
            if fl is not None:
                self._qc_reviewed_keys.add(fl.review_key)
        self._render_qc_table()

    def _clear_qc_reviewed(self) -> None:
        self._qc_reviewed_keys.clear()
        self._render_qc_table()

    def _send_qc_to_queue(self) -> None:
        flags = [
            fl
            for row in range(self.qc_table.rowCount())
            if (fl := self._qc_flag_for_row(row)) is not None
        ]
        if not flags and self._last_qc_report is not None:
            flags = list(self._last_qc_report.flags)
        if not flags:
            return
        reasons_map: dict[int, str] = {}
        ordered_frames: list[int] = []
        seen: set[int] = set()
        for fl in flags:
            f_idx = int(fl.frame_index)
            entry = f"{fl.issue_label}: {fl.details}"
            if f_idx in reasons_map:
                reasons_map[f_idx] = f"{reasons_map[f_idx]} | {entry}"
            else:
                reasons_map[f_idx] = entry
            if f_idx not in seen:
                seen.add(f_idx)
                ordered_frames.append(f_idx)
        video_path = ""
        if self._owner_window is not None:
            video_path = str(getattr(self._owner_window, "video_file", "") or "")
        if not video_path:
            video_path = (
                self.ren_vid_edit.text().strip() or self.out_vid_edit.text().strip()
            )
        self.queueFramesRequested.emit(ordered_frames, video_path, reasons_map)
        self.status_label.setText(
            f"Queued {len(ordered_frames)} QC-flagged frame(s) in Frame Selection Queue."
        )

    def _export_qc_report(self) -> None:
        if self._last_qc_report is None:
            return
        start_dir = self.qc_src_edit.text().strip()
        base_dir = (
            str(Path(start_dir).parent)
            if start_dir and Path(start_dir).exists()
            else str(Path.home())
        )
        out_dir = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Output Folder for Pose Label QC Report", base_dir
        )
        if not out_dir:
            return
        from annolid.postprocessing.pose_label_qc import write_pose_label_qc_report

        try:
            artifacts = write_pose_label_qc_report(self._last_qc_report, out_dir)
        except OSError as exc:
            QtWidgets.QMessageBox.warning(
                self,
                "Export Failed",
                f"Could not export Pose Label QC report:\n{exc}",
            )
            return
        self.status_label.setText(f"QC report exported to {artifacts['json']}")

    def _run_swap(self, *, dry_run: bool) -> None:
        folder = self.swap_dir_edit.text().strip()
        inst_a = self.swap_a_edit.text().strip()
        inst_b = self.swap_b_edit.text().strip()
        if not folder or not inst_a or not inst_b:
            QtWidgets.QMessageBox.warning(
                self,
                "Missing Inputs",
                "Please specify LabelMe Folder, Instance A, and Instance B.",
            )
            return
        start_f = int(self.swap_start_spin.value())
        end_raw = int(self.swap_end_spin.value())
        end_f = end_raw if end_raw >= 0 else None
        ps = self._pose_schema_arg()

        def _job():
            from annolid.postprocessing.pose_filtering import (
                swap_pose_instances_from_frame,
            )

            return swap_pose_instances_from_frame(
                folder,
                start_frame=start_f,
                end_frame=end_f,
                instance_a=inst_a,
                instance_b=inst_b,
                pose_schema=ps,
                dry_run=dry_run,
            )

        self._start_job("swap_pose", _job)

    def shutdown_workers(self, timeout_ms: int = 3000) -> None:
        if hasattr(self, "cutie_pose_audit_widget"):
            self.cutie_pose_audit_widget.shutdown_workers(timeout_ms=timeout_ms)
        worker = self._active_worker
        self._active_worker = None
        if worker is None:
            return
        retire_worker_thread(
            worker,
            wait_ms=timeout_ms,
            disconnect_pairs=(
                (worker.finishedResult, self._on_worker_finished),
                (worker.failed, self._on_worker_failed),
                (worker.finished, self._on_worker_cleanup),
            ),
        )


class PoseWorkbenchDialog(QtWidgets.QDialog):
    """Non-modal top-level dialog wrapping ``PoseWorkbenchWidget``."""

    jumpToFrameRequested = QtCore.Signal(int)
    openDirectoryRequested = QtCore.Signal(str)
    queueFramesRequested = QtCore.Signal(list, str, dict)
    correctionApplied = QtCore.Signal(object)

    def __init__(
        self,
        owner_window: Optional[Any] = None,
        *,
        initial_tab: str = "eval",
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Pose Estimation Workbench")
        self.resize(960, 720)
        self.setModal(False)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.workbench = PoseWorkbenchWidget(
            owner_window=owner_window,
            initial_tab=initial_tab,
            parent=self,
        )
        self.workbench.jumpToFrameRequested.connect(self.jumpToFrameRequested.emit)
        self.workbench.openDirectoryRequested.connect(self.openDirectoryRequested.emit)
        self.workbench.queueFramesRequested.connect(self.queueFramesRequested.emit)
        self.workbench.correctionApplied.connect(self.correctionApplied.emit)
        layout.addWidget(self.workbench)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.workbench.shutdown_workers()
        super().closeEvent(event)
