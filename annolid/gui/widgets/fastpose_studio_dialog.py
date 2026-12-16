"""Non-modal FastPose Studio dialog for end-to-end training, inference, processing, benchmarking, and reporting.

Integrates directly with ``annolid.services.fastpose_studio`` and the main Annolid
window without eager ML imports so ``annolid[gui]`` and frozen desktop bundles
stay lean.

Tabs:
1. Train Model — video-direct or dataset training with hardware presets, live
   native Qt loss/RMSE curves, cooperative Cancel, validation eval, and ONNX/INT8 export.
2. Inference & Tracking — video/folder/image inference across PyTorch, ONNX CPU,
   and CoreML with Hungarian tracking, confidence-weighted One-Euro, opt-in Viterbi
   heading, NDJSON/CSV outputs, skeleton video rendering, and kinematics.
3. Optimize, Process & Benchmark — standalone ONNX FP32/INT8 export + CPU speed
   probe, temporal/Savitzky-Golay post-processing, and head-to-head FastPose vs.
   SLEAP benchmarking.
4. Results & Reports — unified HTML5/SVG + Markdown + JSON + CSV results report
   bundle with KPI summary cards, per-keypoint table, and live preview.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
import threading
from typing import Any, Callable, Dict, List, Optional

from qtpy import QtCore, QtGui, QtWidgets

from annolid.annotation.pose_schema import find_pose_schema_in_dir
from annolid.gui.qt_threads import configure_worker_thread_stack
from annolid.gui.widgets.fastpose_studio_tabs import (
    FastPoseStudioTabsMixin,
    _scroll_wrap,
)
from annolid.gui.widgets.training_charts import (
    ChartSeries,
    series_color,
)
from annolid.services.fastpose_studio import (
    FASTPOSE_PRESETS,
    FastPoseModelInfo,
    FastPoseStudioBenchmarkRequest,
    FastPoseStudioInferRequest,
    FastPoseStudioProcessRequest,
    FastPoseStudioReportRequest,
    FastPoseStudioTrainRequest,
    discover_fastpose_models,
    export_and_quantize_fastpose_model,
    generate_fastpose_demo_dataset,
    generate_fastpose_results_report,
    inspect_fastpose_checkpoint,
    inspect_fastpose_source,
    postprocess_fastpose_predictions,
    run_fastpose_studio_benchmark,
    run_fastpose_studio_inference,
    run_fastpose_studio_training,
)


class _FastPoseStudioWorker(QtCore.QThread):
    """Background worker for FastPose Studio tasks with cooperative progress & cancel."""

    progressUpdated = QtCore.Signal(str, int, int, object)
    finishedResult = QtCore.Signal(str, object)
    failed = QtCore.Signal(str, str)

    def __init__(
        self,
        task_name: str,
        fn: Callable[
            [Callable[[int, int, Dict[str, float]], None], threading.Event], Any
        ],
        parent: Optional[QtCore.QObject] = None,
    ) -> None:
        super().__init__(parent)
        configure_worker_thread_stack(self)
        self._task_name = str(task_name)
        self._fn = fn
        self.cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self.cancel_event.set()

    def _emit_progress(
        self, current: int, total: int, metrics: Dict[str, float]
    ) -> None:
        self.progressUpdated.emit(
            self._task_name, int(current), int(total), dict(metrics or {})
        )

    def run(self) -> None:  # noqa: N802
        try:
            result = self._fn(self._emit_progress, self.cancel_event)
        except Exception as exc:
            self.failed.emit(self._task_name, str(exc))
            return
        self.finishedResult.emit(self._task_name, result)


class FastPoseStudioWidget(FastPoseStudioTabsMixin, QtWidgets.QWidget):
    """Four-tab FastPose Studio widget embeddable in a dialog or dock."""

    openDirectoryRequested = QtCore.Signal(str)
    openPoseWorkbenchRequested = QtCore.Signal(str)

    _TAB_KEYS = ("train", "infer", "process", "report")

    def __init__(
        self,
        owner_window: Optional[Any] = None,
        *,
        initial_tab: str = "train",
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._owner_window = owner_window
        self._active_worker: Optional[_FastPoseStudioWorker] = None
        self._active_task_name: str = ""
        self._train_history: List[Dict[str, float]] = []
        self._discovered_models: List[FastPoseModelInfo] = []
        self._last_train_outcome: Optional[Any] = None
        self._last_infer_outcome: Optional[Any] = None
        self._last_report_outcome: Optional[Any] = None
        self._last_benchmark_outcome: Optional[Any] = None

        self._build_ui()
        self.apply_owner_context()
        self.refresh_discovered_models()
        self.select_tab(initial_tab)

    # ------------------------------------------------------------------
    # Context & Discovery Helpers
    # ------------------------------------------------------------------
    def select_tab(self, tab_key: str) -> None:
        key = str(tab_key or "train").strip().lower()
        if key in self._TAB_KEYS:
            self.tabs.setCurrentIndex(self._TAB_KEYS.index(key))

    def set_train_source(self, path: str) -> None:
        cleaned = str(path or "").strip()
        if cleaned:
            self.train_src_edit.setText(cleaned)

    def set_infer_weights(self, path: str) -> None:
        cleaned = str(path or "").strip()
        if cleaned:
            self.infer_weights_edit.setText(cleaned)

    def apply_owner_context(self) -> None:
        owner = self._owner_window
        if owner is None:
            return
        video_file = str(getattr(owner, "video_file", "") or "").strip()
        output_dir = str(getattr(owner, "output_dir", "") or "").strip()
        last_dir = str(getattr(owner, "lastOpenDir", "") or "").strip()
        base_dir = output_dir or last_dir

        if video_file:
            if not self.train_src_edit.text().strip():
                self.train_src_edit.setText(video_file)
            if not self.infer_input_edit.text().strip():
                self.infer_input_edit.setText(video_file)
            if not self.proc_vid_edit.text().strip():
                self.proc_vid_edit.setText(video_file)
            if not self.bench_vid_edit.text().strip():
                self.bench_vid_edit.setText(video_file)
        elif base_dir:
            if not self.train_src_edit.text().strip():
                self.train_src_edit.setText(base_dir)
            if not self.infer_input_edit.text().strip():
                self.infer_input_edit.setText(base_dir)

        ps_path = getattr(owner, "pose_schema_path", None)
        if not ps_path and base_dir:
            found = find_pose_schema_in_dir(base_dir, search_parent=True)
            if found is not None:
                ps_path = str(found)
        if ps_path and not self.pose_schema_edit.text().strip():
            self.pose_schema_edit.setText(str(ps_path))

    def refresh_discovered_models(self) -> None:
        extra: List[str] = []
        if self._owner_window is not None:
            for attr in ("output_dir", "lastOpenDir"):
                val = str(getattr(self._owner_window, attr, "") or "").strip()
                if val:
                    extra.append(val)
        if self._last_train_outcome is not None:
            extra.append(str(self._last_train_outcome.output_dir))
        try:
            models = discover_fastpose_models(extra_roots=extra, limit=24)
        except Exception:
            models = []
        self._discovered_models = models
        self.infer_discovered_combo.blockSignals(True)
        self.infer_discovered_combo.clear()
        self.infer_discovered_combo.addItem(
            f"— Select discovered FastPose model ({len(models)} found) —", ""
        )
        for m in models:
            self.infer_discovered_combo.addItem(m.display_name, m.path)
        self.infer_discovered_combo.blockSignals(False)

    def _on_discovered_model_selected(self) -> None:
        val = str(self.infer_discovered_combo.currentData() or "").strip()
        if val:
            self.infer_weights_edit.setText(val)
            if not self.exp_ckpt_edit.text().strip():
                self.exp_ckpt_edit.setText(val)

    def _update_infer_model_info(self) -> None:
        raw = self.infer_weights_edit.text().strip()
        if not raw or not Path(raw).is_file():
            return
        try:
            info = inspect_fastpose_checkpoint(raw)
        except Exception as exc:
            self.infer_model_info_label.setText(f"Could not read model info: {exc}")
            return
        rmse_txt = (
            f" · val RMSE={info.best_val_rmse_px:.2f} px"
            if info.best_val_rmse_px is not None
            else ""
        )
        tags: List[str] = []
        if str(getattr(info, "subpixel_mode", "")).lower() == "dark":
            tags.append("DARK")
        if bool(getattr(info, "use_repvgg_heads", False)):
            tags.append("RepVGG")
        if bool(getattr(info, "compact_heads", False)):
            tags.append("Compact")
        tag_txt = f" · [{'+'.join(tags)}]" if tags else ""
        self.infer_model_info_label.setText(
            f"Backbone: {info.backbone} · Mode: {info.mode} · "
            f"Input: {info.input_size[0]}x{info.input_size[1]} · "
            f"Size: {info.size_mb:.2f} MB · Keypoints: {len(info.keypoints)}{tag_txt}{rmse_txt}"
        )
        if info.run_dir and not self.rep_run_dir_edit.text().strip():
            self.rep_run_dir_edit.setText(info.run_dir)

    def _apply_train_preset(self) -> None:
        key = str(self.train_preset_combo.currentData() or "").strip()
        if not key or key not in FASTPOSE_PRESETS:
            self.train_preset_note_label.setText("")
            return
        preset = FASTPOSE_PRESETS[key]
        idx_bb = self.train_backbone_combo.findData(preset["backbone"])
        if idx_bb >= 0:
            self.train_backbone_combo.setCurrentIndex(idx_bb)
        idx_v = self.train_variant_combo.findData(preset["variant"])
        if idx_v >= 0:
            self.train_variant_combo.setCurrentIndex(idx_v)
        idx_m = self.train_mode_combo.findData(preset["mode"])
        if idx_m >= 0:
            self.train_mode_combo.setCurrentIndex(idx_m)
        self.train_pretrained_cb.setChecked(bool(preset["pretrained"]))
        self.train_input_size_edit.setText(str(preset["input_size"]))
        self.train_epochs_spin.setValue(int(preset["epochs"]))
        self.train_batch_spin.setValue(int(preset["batch_size"]))
        self.train_lr_spin.setValue(float(preset["lr"]))
        self.train_sppf_cb.setChecked(bool(preset.get("use_sppf", True)))
        self.train_v4_repvgg_cb.setChecked(
            bool(
                preset.get("use_repvgg_heads", True) or preset.get("adaptive_ema", True)
            )
        )
        self.train_compact_relu_cb.setChecked(
            bool(
                preset.get("compact_heads", False)
                or preset.get("single_v4_loss", False)
            )
        )
        self.train_v3_scale_oks_cb.setChecked(
            bool(
                preset.get("predict_scale", False)
                or preset.get("scale_normalized_loss", False)
                or preset.get("fuse_hrnet_s32", False)
            )
        )
        self.train_polinv_cb.setChecked(
            float(preset.get("polarity_invert_prob", 0.0) or 0.0) > 0.0
        )
        self.train_export_onnx_cb.setChecked(bool(preset["export_onnx"]))
        self.train_quantize_int8_cb.setChecked(bool(preset["quantize_int8"]))
        self.train_preset_note_label.setText(str(preset.get("note") or ""))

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

    def _pose_schema_arg(self) -> Optional[str]:
        raw = self.pose_schema_edit.text().strip()
        return raw if raw else None

    # ------------------------------------------------------------------
    # Worker Lifecycle
    # ------------------------------------------------------------------
    def _start_job(
        self,
        task_name: str,
        fn: Callable[
            [Callable[[int, int, Dict[str, float]], None], threading.Event], Any
        ],
        *,
        cancellable: bool = False,
    ) -> None:
        if self._active_worker is not None and self._active_worker.isRunning():
            QtWidgets.QMessageBox.information(
                self,
                "Task Running",
                f"FastPose Studio is still running '{self._active_task_name}'. Please wait or cancel it.",
            )
            return
        self._active_task_name = task_name
        self.status_label.setText(f"Running {task_name}…")
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(True)
        self.cancel_btn.setVisible(bool(cancellable))
        self.cancel_btn.setEnabled(bool(cancellable))

        worker = _FastPoseStudioWorker(task_name, fn, parent=self)
        worker.progressUpdated.connect(self._on_worker_progress)
        worker.finishedResult.connect(self._on_worker_finished)
        worker.failed.connect(self._on_worker_failed)
        worker.finished.connect(self._on_worker_cleanup)
        self._active_worker = worker
        worker.start()

    def _cancel_active_job(self) -> None:
        if self._active_worker is not None and self._active_worker.isRunning():
            self._active_worker.request_cancel()
            self.cancel_btn.setEnabled(False)
            self.status_label.setText(
                f"Cancelling {self._active_task_name} (finishing current step cleanly)…"
            )

    def _on_worker_cleanup(self) -> None:
        self.progress_bar.setVisible(False)
        self.progress_bar.setRange(0, 100)
        self.cancel_btn.setVisible(False)
        self.cancel_btn.setEnabled(False)
        self._active_task_name = ""
        if self._active_worker is not None:
            self._active_worker.deleteLater()
            self._active_worker = None

    def _on_worker_failed(self, task_name: str, error_msg: str) -> None:
        self.status_label.setText(f"{task_name} failed: {error_msg}")
        QtWidgets.QMessageBox.warning(self, f"{task_name} Failed", error_msg)

    def _on_worker_progress(
        self, task_name: str, current: int, total: int, metrics: object
    ) -> None:
        if total > 0:
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(min(current, total))
        m = metrics if isinstance(metrics, dict) else {}
        if task_name == "train":
            self._train_history.append(dict(m))
            self._refresh_training_charts()
            loss_s = f"train_loss={m['train_loss']:.4f}" if "train_loss" in m else ""
            val_s = f", val_loss={m['val_loss']:.4f}" if "val_loss" in m else ""
            rmse_s = (
                f", val_rmse={m['val_rmse_px']:.2f} px" if "val_rmse_px" in m else ""
            )
            line = f"Epoch {current}/{total}: {loss_s}{val_s}{rmse_s}"
            self.train_log.appendPlainText(line)
            self.status_label.setText(line)
        elif task_name == "infer":
            fps = float(m.get("fps") or 0.0)
            tot_s = f"/{total}" if total > 0 else ""
            self.status_label.setText(
                f"Inference: {current}{tot_s} frames ({fps:.1f} FPS)"
            )

    def _refresh_training_charts(self) -> None:
        if not self._train_history:
            return
        tr_steps = tuple(
            int(round(r.get("epoch", i + 1)))
            for i, r in enumerate(self._train_history)
            if "train_loss" in r
        )
        tr_vals = tuple(
            float(r["train_loss"]) for r in self._train_history if "train_loss" in r
        )
        va_steps = tuple(
            int(round(r.get("epoch", i + 1)))
            for i, r in enumerate(self._train_history)
            if "val_loss" in r
        )
        va_vals = tuple(
            float(r["val_loss"]) for r in self._train_history if "val_loss" in r
        )
        loss_series: List[ChartSeries] = []
        if tr_steps:
            loss_series.append(
                ChartSeries("Train Loss", tr_steps, tr_vals, series_color(4))
            )
        if va_steps:
            loss_series.append(
                ChartSeries("Val Loss", va_steps, va_vals, series_color(1), dashed=True)
            )
        self.loss_chart.set_chart_data(series=loss_series, step_unit="epoch")

        rm_steps = tuple(
            int(round(r.get("epoch", i + 1)))
            for i, r in enumerate(self._train_history)
            if r.get("val_rmse_px") is not None
        )
        rm_vals = tuple(
            float(r["val_rmse_px"])
            for r in self._train_history
            if r.get("val_rmse_px") is not None
        )
        if rm_steps:
            self.rmse_chart.set_chart_data(
                series=[
                    ChartSeries("Val RMSE (px)", rm_steps, rm_vals, series_color(0))
                ],
                step_unit="epoch",
            )

    def _on_worker_finished(self, task_name: str, result: Any) -> None:
        if task_name == "demo_dataset":
            self._populate_demo_dataset(result)
        elif task_name == "inspect_source":
            self._populate_source_summary(result)
        elif task_name == "train":
            self._populate_train_outcome(result)
        elif task_name == "infer":
            self._populate_infer_outcome(result)
        elif task_name == "export_quantize":
            self._populate_export_outcome(result)
        elif task_name == "postprocess":
            self._populate_process_outcome(result)
        elif task_name == "benchmark":
            self._populate_benchmark_outcome(result)
        elif task_name == "report":
            self._populate_report_outcome(result)

    # ------------------------------------------------------------------
    # Job Launchers & Result Populators
    # ------------------------------------------------------------------
    def _open_local_path(self, path_str: str) -> None:
        raw = str(path_str or "").strip()
        if raw and Path(raw).exists():
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(raw))

    def _run_generate_demo_dataset(self) -> None:
        choice, ok = QtWidgets.QInputDialog.getItem(
            self,
            "Generate Synthetic Demo Dataset",
            "Choose a synthetic pose scenario:",
            [
                "Single Mouse (48 frames, 256x256 + demo_clip.mp4)",
                "Multi-Mouse (48 frames, 2 interacting mice + demo_clip.mp4)",
            ],
            0,
            False,
        )
        if not ok:
            return
        multi = choice.lower().startswith("multi")
        out_dir = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select Folder for Generated Demo Dataset",
            self.train_src_edit.text().strip() or str(Path.home()),
        )
        if not out_dir:
            return
        target = Path(out_dir) / (
            "fastpose_demo_multi" if multi else "fastpose_demo_single"
        )

        def _job(_progress, _cancel):
            return generate_fastpose_demo_dataset(
                target, multi_animal=multi, num_frames=48, image_size=(256, 256)
            )

        self._start_job("demo_dataset", _job)

    def _populate_demo_dataset(self, info: Dict[str, Any]) -> None:
        ds_dir = str(info.get("dataset_dir") or "")
        vid_p = str(info.get("video_path") or "")
        ps_p = str(info.get("pose_schema_path") or "")
        if ds_dir:
            self.train_src_edit.setText(ds_dir)
            self.infer_gt_edit.setText(ds_dir)
            self.rep_gt_edit.setText(ds_dir)
        if vid_p:
            self.infer_input_edit.setText(vid_p)
            self.proc_vid_edit.setText(vid_p)
            self.exp_calib_edit.setText(vid_p)
        if ps_p:
            self.pose_schema_edit.setText(ps_p)
        mode_lbl = "multi-animal" if info.get("multi_animal") else "single-animal"
        self.train_source_info_label.setText(
            f"Generated {mode_lbl} demo dataset ({info.get('num_frames')} frames, "
            f"{info.get('num_negative_frames')} negative) at {ds_dir}"
        )
        self.status_label.setText(f"Demo dataset ready: {ds_dir}")

    def _run_inspect_source(self) -> None:
        src = self.train_src_edit.text().strip()
        if not src:
            QtWidgets.QMessageBox.warning(
                self,
                "Missing Source",
                "Select a dataset folder or annotated video first.",
            )
            return
        ps = self._pose_schema_arg()
        max_v = int(self.train_max_video_spin.value())

        def _job(_progress, _cancel):
            return inspect_fastpose_source(
                src, pose_schema=ps, max_video_samples=min(120, max_v)
            )

        self._start_job("inspect_source", _job)

    def _populate_source_summary(self, summary: Any) -> None:
        hw_txt = (
            f"{summary.native_hw[0]}x{summary.native_hw[1]}"
            if summary.native_hw
            else "unknown"
        )
        rec_hw = f"{summary.recommended_input_hw[0]}x{summary.recommended_input_hw[1]}"
        span_frac = getattr(summary, "median_animal_span_frac", None)
        span_txt = f" · Span: {span_frac * 100.0:.1f}% frame" if span_frac else ""
        regime_txt = str(getattr(summary, "regime_recommendation", "") or "").strip()
        regime_suffix = f"\nRegime Guide: {regime_txt}" if regime_txt else ""
        self.train_source_info_label.setText(
            f"[{summary.source_kind.upper()}] {summary.num_samples} samples "
            f"({summary.num_negative_frames} negative) · Mode: {summary.detected_mode} · "
            f"{len(summary.keypoints)} keypoints ({', '.join(summary.keypoints[:6])}"
            f"{'…' if len(summary.keypoints) > 6 else ''}) · Native: {hw_txt} -> Rec: {rec_hw}"
            f"{span_txt} · {summary.orientation_summary}{regime_suffix}"
        )
        if span_frac is not None and span_frac < 0.07:
            self.train_source_info_label.setStyleSheet(
                "background: #fffbeb; color: #92400e; border: 1px solid #f59e0b; "
                "border-radius: 6px; padding: 6px 8px; font-weight: 600;"
            )
        else:
            self.train_source_info_label.setStyleSheet("")
        if summary.pose_schema_path and not self.pose_schema_edit.text().strip():
            self.pose_schema_edit.setText(summary.pose_schema_path)
        idx_p = self.train_preset_combo.findData(summary.recommended_preset)
        if idx_p >= 0 and self.train_preset_combo.currentIndex() == 0:
            self.train_preset_combo.setCurrentIndex(idx_p)
            preset_sz = str(
                FASTPOSE_PRESETS.get(summary.recommended_preset, {}).get(
                    "input_size", "auto"
                )
            ).lower()
            if preset_sz == "auto":
                self.train_input_size_edit.setText(rec_hw)
        elif self.train_preset_combo.currentIndex() == 0:
            self.train_input_size_edit.setText(rec_hw)
        self.status_label.setText(
            f"Inspected {summary.num_samples} pose samples ({summary.detected_mode})."
        )

    def _run_training(self) -> None:
        src = self.train_src_edit.text().strip()
        if not src:
            QtWidgets.QMessageBox.warning(
                self, "Missing Data", "Specify a pose dataset folder or video path."
            )
            return
        self._train_history = []
        self.train_log.clear()
        self.loss_chart.set_chart_data(series=[], step_unit="epoch")
        self.rmse_chart.set_chart_data(series=[], step_unit="epoch")

        backbone = str(self.train_backbone_combo.currentData() or "resnet18")
        mode = str(self.train_mode_combo.currentData() or "auto")
        use_v4_repvgg = bool(self.train_v4_repvgg_cb.isChecked())
        use_compact_relu = bool(self.train_compact_relu_cb.isChecked())
        use_v3_scale_oks = bool(self.train_v3_scale_oks_cb.isChecked())
        use_polinv = bool(self.train_polinv_cb.isChecked())
        transfer_on = bool(self.train_transfer_box.isChecked())
        init_w = (
            self.train_init_weights_edit.text().strip() or None if transfer_on else None
        )
        teacher_w = (
            self.train_teacher_weights_edit.text().strip() or None
            if transfer_on
            else None
        )

        req = FastPoseStudioTrainRequest(
            data_source=src,
            output_dir=self.train_out_edit.text().strip() or None,
            pose_schema=self._pose_schema_arg(),
            backbone=backbone,
            variant=str(self.train_variant_combo.currentData() or "small"),
            pretrained=bool(self.train_pretrained_cb.isChecked()),
            mode=mode,
            input_size=self.train_input_size_edit.text().strip() or "auto",
            epochs=int(self.train_epochs_spin.value()),
            batch_size=int(self.train_batch_spin.value()),
            lr=float(self.train_lr_spin.value()),
            device=str(self.train_device_combo.currentData() or "auto"),
            seed=int(self.train_seed_spin.value()),
            val_fraction=float(self.train_val_frac_spin.value()),
            temporal_split=bool(self.train_temporal_split_cb.isChecked()),
            gap_fraction=float(self.train_gap_frac_spin.value()),
            max_video_samples=int(self.train_max_video_spin.value()),
            auto_orient_augment=bool(self.train_auto_orient_cb.isChecked()),
            use_sppf=bool(self.train_sppf_cb.isChecked()),
            export_onnx=bool(self.train_export_onnx_cb.isChecked()),
            quantize_int8=bool(self.train_quantize_int8_cb.isChecked()),
            run_val_eval=bool(self.train_val_eval_cb.isChecked()),
            preprocess_mode=str(
                self.train_preprocess_combo.currentData() or "standard"
            ),
            anisotropic_scale_jitter=(
                0.18 if self.train_curled_aug_cb.isChecked() else 0.0
            ),
            local_contrast_prob=(0.35 if self.train_curled_aug_cb.isChecked() else 0.0),
            kp_stride=4 if (use_v3_scale_oks and mode != "single") else 2,
            kp_offset_max=1.55 if use_v3_scale_oks else 0.75,
            predict_scale=use_v3_scale_oks and mode != "single",
            fuse_hrnet_s32=(use_v3_scale_oks and backbone == "hrnet_w18_small_v2"),
            subpixel_mode="dark",
            unbiased_gaussian=True,
            center_mode=(
                "anatomical_centroid"
                if (use_v3_scale_oks and mode != "single")
                else "bbox"
            ),
            scale_normalized_loss=use_v3_scale_oks and mode != "single",
            oks_weight=1.0 if (use_v3_scale_oks and mode != "single") else 0.0,
            scale_weight=0.25 if (use_v3_scale_oks and mode != "single") else 0.0,
            polarity_invert_prob=(
                (0.25 if mode == "single" else 0.15) if use_polinv else 0.0
            ),
            bg_washout_prob=(0.0 if mode == "single" else 0.08) if use_polinv else 0.0,
            head_act="relu" if (use_compact_relu and mode != "multi") else "silu",
            use_repvgg_heads=use_v4_repvgg,
            compact_heads=use_compact_relu and mode != "multi",
            single_v4_loss=use_compact_relu and mode != "multi",
            adaptive_ema=use_v4_repvgg,
            init_weights=init_w,
            init_mode=str(self.train_init_mode_combo.currentData() or "finetune"),
            memory_replay=bool(transfer_on and self.train_memory_replay_cb.isChecked()),
            replay_threshold=float(self.train_replay_thr_spin.value()),
            balanced_group_sampling=bool(
                transfer_on and self.train_balanced_groups_cb.isChecked()
            ),
            teacher_weights=teacher_w,
            distill_weight=float(self.train_distill_weight_spin.value()),
            distill_cwd_weight=float(self.train_distill_cwd_spin.value()),
            distill_flip_tta=bool(self.train_distill_tta_cb.isChecked()),
        )

        def _job(progress_cb, cancel_ev):
            return run_fastpose_studio_training(
                req, progress_callback=progress_cb, cancel_event=cancel_ev
            )

        self._start_job("train", _job, cancellable=True)

    def _populate_train_outcome(self, outcome: Any) -> None:
        self._last_train_outcome = outcome
        self._train_history = list(outcome.history)
        self._refresh_training_charts()

        tag = "CANCELLED (best weights saved)" if outcome.cancelled else "COMPLETE"
        self.train_log.appendPlainText(
            f"\n[{tag}] Run dir: {outcome.output_dir}\n"
            f"  Best checkpoint: {outcome.best_checkpoint} (epoch {outcome.best_epoch}/{outcome.epochs_trained}, "
            f"val_loss={outcome.best_val_loss:.4f}, train_time={outcome.train_seconds:.1f}s)\n"
            f"  ONNX FP32: {outcome.onnx_path or 'none'}"
            + (f" ({outcome.fp32_size_mb:.2f} MB)" if outcome.fp32_size_mb else "")
            + "\n"
            + f"  ONNX INT8: {outcome.int8_onnx_path or 'none'}"
            + (f" ({outcome.int8_size_mb:.2f} MB)" if outcome.int8_size_mb else "")
        )
        if outcome.val_eval:
            ev = outcome.val_eval
            self.train_log.appendPlainText(
                f"  Holdout Eval: RMSE={ev.get('rmse_px')} px | p50={ev.get('p50_px')} px | "
                f"p95={ev.get('p95_px')} px | OKS mAP={ev.get('oks_map')} | AP50={ev.get('oks_ap50')} | "
                f"FPS(b1/b8)={outcome.val_fps_b1}/{outcome.val_fps_b8}"
            )
        for w in outcome.warnings:
            self.train_log.appendPlainText(f"  [Warning] {w}")

        # Auto-wire downstream tabs!
        preferred_weights = (
            outcome.int8_onnx_path or outcome.onnx_path or outcome.best_checkpoint
        )
        self.infer_weights_edit.setText(preferred_weights)
        self.exp_ckpt_edit.setText(outcome.best_checkpoint)
        self.rep_run_dir_edit.setText(outcome.output_dir)
        if not self.rep_out_dir_edit.text().strip():
            self.rep_out_dir_edit.setText(str(Path(outcome.output_dir) / "report"))
        self.train_use_in_infer_btn.setEnabled(True)
        self.train_goto_report_btn.setEnabled(True)
        self.train_open_dir_btn.setEnabled(True)
        self.refresh_discovered_models()
        self.status_label.setText(
            f"Training {tag.lower()}: {outcome.backbone} ({outcome.mode}) saved to {outcome.output_dir}"
        )

    def _run_inference(self) -> None:
        weights = self.infer_weights_edit.text().strip()
        inp = self.infer_input_edit.text().strip()
        out = self.infer_out_edit.text().strip()
        if not weights or not inp:
            QtWidgets.QMessageBox.warning(
                self, "Missing Inputs", "Select both Weights and Input Video/Folder."
            )
            return
        if not out:
            in_p = Path(inp).expanduser().resolve()
            out = str(
                (in_p.parent if in_p.is_file() else in_p)
                / f"{in_p.stem}_fastpose_preds"
            )
            self.infer_out_edit.setText(out)

        max_f_raw = int(self.infer_max_frames_spin.value())
        max_a_raw = int(self.infer_max_animals_spin.value())
        ort_t_raw = int(self.infer_ort_threads_spin.value())
        req = FastPoseStudioInferRequest(
            weights_path=weights,
            input_path=inp,
            output_dir=out,
            backend=str(self.infer_backend_combo.currentData() or "auto"),
            device=str(self.infer_device_combo.currentData() or "auto"),
            ort_provider=str(self.infer_provider_combo.currentData() or "auto"),
            ort_num_threads=ort_t_raw if ort_t_raw > 0 else None,
            batch_size=int(self.infer_batch_spin.value()),
            score_threshold=float(self.infer_score_spin.value()),
            center_threshold=float(self.infer_center_spin.value()),
            pose_rescore_alpha=float(self.infer_rescore_alpha_spin.value()),
            flip_tta=bool(self.infer_flip_tta_cb.isChecked()),
            max_frames=max_f_raw if max_f_raw > 0 else None,
            temporal_smooth=bool(self.infer_temporal_cb.isChecked()),
            confidence_weighted=bool(self.infer_conf_weighted_cb.isChecked()),
            viterbi_heading=bool(self.infer_viterbi_cb.isChecked()),
            appearance_reid=bool(self.infer_reid_cb.isChecked()),
            max_animals=max_a_raw if max_a_raw > 0 else None,
            save_ndjson=bool(self.infer_ndjson_cb.isChecked()),
            save_tracking_csv=bool(self.infer_csv_cb.isChecked()),
            render_labeled_video=bool(self.infer_render_vid_cb.isChecked()),
            compute_kinematics=bool(self.infer_kinematics_cb.isChecked()),
            gt_eval_source=self.infer_gt_edit.text().strip() or None,
            pose_schema=self._pose_schema_arg(),
        )

        def _job(progress_cb, cancel_ev):
            return run_fastpose_studio_inference(
                req, progress_callback=progress_cb, cancel_event=cancel_ev
            )

        self._start_job("infer", _job, cancellable=True)

    def _populate_infer_outcome(self, outcome: Any) -> None:
        self._last_infer_outcome = outcome
        lines = [
            f"Inference finished ({'CANCELLED' if outcome.cancelled else 'OK'}): "
            f"{outcome.frames_processed} frames at {outcome.fps:.1f} FPS "
            f"({outcome.ms_per_frame:.2f} ms/frame, backend={outcome.backend})",
            f"  Output dir: {outcome.output_dir}",
        ]
        if outcome.ndjson_path:
            lines.append(f"  Streaming NDJSON: {outcome.ndjson_path}")
        if outcome.tracking_csv_path:
            lines.append(f"  Tracking CSV: {outcome.tracking_csv_path}")
        if outcome.labeled_video_path:
            lines.append(f"  Labeled video: {outcome.labeled_video_path}")
        if outcome.kinematics_dir:
            lines.append(f"  Kinematics bundle: {outcome.kinematics_dir}")
        if outcome.eval_summary:
            ev = outcome.eval_summary
            lines.append(
                f"  GT Eval: RMSE={ev.get('rmse_px')} px | OKS mAP={ev.get('oks_map')} | AP50={ev.get('oks_ap50')}"
            )
        for w in outcome.warnings:
            lines.append(f"  [Warning] {w}")
        self.infer_log.appendPlainText("\n".join(lines))

        # Auto-wire into Process & Report tabs
        self.proc_src_edit.setText(outcome.output_dir)
        self.rep_pred_edit.setText(outcome.output_dir)
        if not self.rep_out_dir_edit.text().strip():
            self.rep_out_dir_edit.setText(str(Path(outcome.output_dir) / "report"))
        self.infer_load_canvas_btn.setEnabled(True)
        self.infer_open_report_btn.setEnabled(True)
        self.infer_open_dir_btn.setEnabled(True)
        self.status_label.setText(
            f"Inference complete: {outcome.frames_processed} frames ({outcome.fps:.1f} FPS)."
        )

    def _open_last_infer_in_canvas(self) -> None:
        if self._last_infer_outcome is not None:
            self.openDirectoryRequested.emit(str(self._last_infer_outcome.output_dir))

    def _sync_export_quant_controls(self) -> None:
        do_i8 = bool(self.exp_int8_cb.isChecked())
        qmode = str(self.exp_quant_mode_combo.currentData() or "ptq_a8w8")
        is_qat = do_i8 and qmode == "cle_qat"
        self.exp_quant_mode_combo.setEnabled(do_i8)
        self.exp_calib_method_combo.setEnabled(do_i8)
        self.exp_qat_epochs_spin.setEnabled(is_qat)
        if is_qat:
            self.exp_excl_cb.setToolTip(
                "CLE + STE QAT always keeps leaf output heads in FP32 to preserve sub-pixel precision."
            )
        else:
            self.exp_excl_cb.setToolTip(
                "Keep HardSwish/HardSigmoid and output-head nodes in FP32 during static PTQ."
            )

    def _run_export_quantize(self) -> None:
        ckpt = self.exp_ckpt_edit.text().strip()
        if not ckpt:
            QtWidgets.QMessageBox.warning(
                self,
                "Missing Checkpoint",
                "Select a trained FastPose .pt or .onnx model.",
            )
            return
        calib = self.exp_calib_edit.text().strip() or None
        do_i8 = bool(self.exp_int8_cb.isChecked())
        qmode = str(self.exp_quant_mode_combo.currentData() or "ptq_a8w8")
        cmethod = str(self.exp_calib_method_combo.currentData() or "minmax")
        excl_checked = bool(self.exp_excl_cb.isChecked())
        excl = excl_checked or (qmode == "ptq_a16w8")
        act_bits = 16 if qmode == "ptq_a16w8" else 8
        apply_cle = qmode == "cle_ptq"
        qat_ep = (
            int(self.exp_qat_epochs_spin.value())
            if (do_i8 and qmode == "cle_qat")
            else 0
        )
        excl_heads_only = True if qat_ep > 0 else False
        bench = bool(self.exp_speed_cb.isChecked())

        def _job(_progress, _cancel):
            return export_and_quantize_fastpose_model(
                ckpt,
                quantize_int8=do_i8,
                exclude_sensitive_ops=excl,
                exclude_heads_only=excl_heads_only,
                activation_bits=act_bits,
                calibration_method=cmethod,
                apply_cle=apply_cle,
                qat_epochs=qat_ep,
                qat_data_source=calib if qat_ep > 0 else None,
                calibration_source=calib,
                benchmark_speed=bench,
            )

        self._start_job("export_quantize", _job)

    def _populate_export_outcome(self, outcome: Any) -> None:
        msg = (
            f"Export complete:\n"
            f"  ONNX FP32: {outcome.onnx_path} ({outcome.fp32_size_mb:.2f} MB"
            + (f", {outcome.fp32_cpu_fps:.1f} FPS CPU" if outcome.fp32_cpu_fps else "")
            + ")"
        )
        if outcome.int8_onnx_path:
            msg += (
                f"\n  ONNX INT8: {outcome.int8_onnx_path} ({outcome.int8_size_mb:.2f} MB"
                + (
                    f", {outcome.int8_cpu_fps:.1f} FPS CPU"
                    if outcome.int8_cpu_fps
                    else ""
                )
                + ")"
            )
            self.infer_weights_edit.setText(outcome.int8_onnx_path)
        for w in outcome.warnings:
            msg += f"\n  [Warning] {w}"
        self.process_log.appendPlainText(msg)
        self.refresh_discovered_models()
        self.status_label.setText(f"Exported ONNX to {outcome.onnx_path}")

    def _run_postprocess(self) -> None:
        src = self.proc_src_edit.text().strip()
        if not src:
            QtWidgets.QMessageBox.warning(
                self, "Missing Pose Source", "Select a pose predictions folder or file."
            )
            return
        out = self.proc_out_edit.text().strip()
        if not out:
            sp = Path(src).expanduser().resolve()
            out = str(sp.parent / f"{sp.stem}_processed")
            self.proc_out_edit.setText(out)

        req = FastPoseStudioProcessRequest(
            pose_source=src,
            output_dir=out,
            pose_schema=self._pose_schema_arg(),
            video_path=self.proc_vid_edit.text().strip() or None,
            fps=float(self.proc_fps_spin.value()),
            mode=str(self.proc_mode_combo.currentData() or "temporal"),
            confidence_weighted=bool(self.proc_conf_oe_cb.isChecked()),
            viterbi_heading=bool(self.proc_viterbi_cb.isChecked()),
            render_labeled_video=bool(self.proc_render_cb.isChecked()),
            compute_kinematics=bool(self.proc_kin_cb.isChecked()),
        )

        def _job(_progress, _cancel):
            return postprocess_fastpose_predictions(req)

        self._start_job("postprocess", _job)

    def _populate_process_outcome(self, outcome: Any) -> None:
        self.process_log.appendPlainText(
            f"Post-process complete: {outcome.summary_text}\n  Output: {outcome.output_dir}"
        )
        if outcome.labeled_video_path:
            self.process_log.appendPlainText(
                f"  Labeled video: {outcome.labeled_video_path}"
            )
        if outcome.kinematics_dir:
            self.process_log.appendPlainText(f"  Kinematics: {outcome.kinematics_dir}")
        self.rep_pred_edit.setText(outcome.output_dir)
        self.status_label.setText(outcome.summary_text)

    def _run_benchmark(self) -> None:
        out = self.bench_out_edit.text().strip()
        if not out:
            from annolid.utils.runs import allocate_run_dir, shared_runs_root

            out = str(
                allocate_run_dir(
                    task="fast_pose",
                    model="benchmark",
                    runs_root=shared_runs_root(),
                )
            )
            self.bench_out_edit.setText(out)
        req = FastPoseStudioBenchmarkRequest(
            output_dir=out,
            mode=str(self.bench_mode_combo.currentData() or "synthetic"),
            preset=str(self.bench_preset_combo.currentData() or "single_mouse"),
            video_path=self.bench_vid_edit.text().strip() or None,
            num_frames=int(self.bench_frames_spin.value()),
            image_size=self.bench_size_edit.text().strip() or "160x160",
            epochs=int(self.bench_epochs_spin.value()),
            device=str(self.bench_device_combo.currentData() or "auto"),
        )

        def _job(_progress, _cancel):
            return run_fastpose_studio_benchmark(req)

        self._start_job("benchmark", _job)

    def _populate_benchmark_outcome(self, outcome: Any) -> None:
        self._last_benchmark_outcome = outcome
        self.bench_table.setRowCount(len(outcome.entries))
        for r_i, e in enumerate(outcome.entries):
            vals = [
                str(e.get("model_name") or ""),
                str(e.get("backend") or ""),
                f"{int(e.get('num_parameters') or 0):,}",
                f"{float(e.get('model_size_mb') or 0.0):.2f}",
                f"{float(e.get('train_seconds') or 0.0):.1f}",
                f"{float(e.get('fps_b1') or 0.0):.1f} / {float(e.get('fps_b8') or 0.0):.1f}",
                "n/a" if e.get("rmse_px") is None else f"{float(e['rmse_px']):.2f}",
                f"{float(e.get('oks_map') or 0.0):.3f}",
                f"{float(e.get('oks_ap50') or 0.0):.3f}",
            ]
            for c_i, txt in enumerate(vals):
                self.bench_table.setItem(r_i, c_i, QtWidgets.QTableWidgetItem(txt))
        self.bench_table.resizeColumnsToContents()
        self.rep_bench_json_edit.setText(outcome.report_json_path)
        self.process_log.appendPlainText(
            f"Benchmark complete ({len(outcome.entries)} entries) -> {outcome.report_md_path}"
        )
        self.status_label.setText(
            f"Benchmark complete: {len(outcome.entries)} model entries saved."
        )

    def _run_generate_report(self) -> None:
        out = self.rep_out_dir_edit.text().strip()
        if not out:
            from annolid.utils.runs import allocate_run_dir, shared_runs_root

            out = str(
                allocate_run_dir(
                    task="fast_pose",
                    model="report",
                    runs_root=shared_runs_root(),
                )
            )
            self.rep_out_dir_edit.setText(out)
        req = FastPoseStudioReportRequest(
            output_dir=out,
            title=self.rep_title_edit.text().strip()
            or "Annolid FastPose Results Report",
            run_dir=self.rep_run_dir_edit.text().strip() or None,
            predictions_source=self.rep_pred_edit.text().strip() or None,
            ground_truth_source=self.rep_gt_edit.text().strip() or None,
            tracking_csv_path=self.rep_track_csv_edit.text().strip() or None,
            benchmark_json_path=self.rep_bench_json_edit.text().strip() or None,
            pose_schema=self._pose_schema_arg(),
            oks_sigma=float(self.rep_sigma_spin.value()),
            include_kinematics=bool(self.rep_kin_cb.isChecked()),
        )

        def _job(_progress, _cancel):
            return generate_fastpose_results_report(req)

        self._start_job("report", _job)

    def _populate_report_outcome(self, outcome: Any) -> None:
        self._last_report_outcome = outcome
        k = outcome.kpis

        def _fmt(v: Any, digits: int = 2, suffix: str = "") -> str:
            if v is None:
                return "n/a"
            try:
                return f"{float(v):.{digits}f}{suffix}"
            except Exception:
                return str(v)

        self.rep_kpi_label.setText(
            f"Backbone: {k.get('backbone')} ({k.get('mode')})  |  "
            f"FPS: {_fmt(k.get('inference_fps'), 1)}  |  "
            f"RMSE: {_fmt(k.get('rmse_px'), 2, ' px')}  |  "
            f"p50/p95: {_fmt(k.get('p50_px'), 2)} / {_fmt(k.get('p95_px'), 2)} px  |  "
            f"OKS mAP: {_fmt(k.get('oks_map'), 3)}  |  "
            f"AP50: {_fmt(k.get('oks_ap50'), 3)}"
        )
        if hasattr(self.rep_preview, "setMarkdown"):
            self.rep_preview.setMarkdown(outcome.markdown_preview)
        else:
            self.rep_preview.setPlainText(outcome.markdown_preview)
        self.rep_open_html_btn.setEnabled(Path(outcome.html_path).is_file())
        self.rep_open_dir_btn.setEnabled(Path(outcome.output_dir).is_dir())
        self.status_label.setText(f"Report exported: {outcome.html_path}")

    def _open_report_html(self) -> None:
        if self._last_report_outcome is None:
            return
        url = QtCore.QUrl.fromLocalFile(str(self._last_report_outcome.html_path))
        QtGui.QDesktopServices.openUrl(url)

    def shutdown_workers(self, timeout_ms: int = 3000) -> None:
        worker = self._active_worker
        self._active_worker = None
        if worker is None:
            return
        for sig, slot in (
            (worker.progressUpdated, self._on_worker_progress),
            (worker.finishedResult, self._on_worker_finished),
            (worker.failed, self._on_worker_failed),
            (worker.finished, self._on_worker_cleanup),
        ):
            with contextlib.suppress(Exception):
                sig.disconnect(slot)
        if worker.isRunning():
            worker.request_cancel()
            if not worker.wait(timeout_ms):
                worker.setParent(None)
                _RETIRING_FASTPOSE_WORKERS.append(worker)

                def _drop(w: QtCore.QThread = worker) -> None:
                    with contextlib.suppress(ValueError):
                        _RETIRING_FASTPOSE_WORKERS.remove(w)
                    with contextlib.suppress(Exception):
                        w.deleteLater()

                with contextlib.suppress(Exception):
                    worker.finished.connect(_drop)


_RETIRING_FASTPOSE_WORKERS: List[QtCore.QThread] = []


class FastPoseStudioDialog(QtWidgets.QDialog):
    """Non-modal top-level dialog wrapping ``FastPoseStudioWidget``."""

    openDirectoryRequested = QtCore.Signal(str)
    openPoseWorkbenchRequested = QtCore.Signal(str)

    def __init__(
        self,
        owner_window: Optional[Any] = None,
        *,
        initial_tab: str = "train",
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(
            "Annolid FastPose v4 Studio (Train, Infer, Process & Reports)"
        )
        self.resize(1040, 780)
        self.setModal(False)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.studio = FastPoseStudioWidget(
            owner_window=owner_window,
            initial_tab=initial_tab,
            parent=self,
        )
        self.studio.openDirectoryRequested.connect(self.openDirectoryRequested.emit)
        self.studio.openPoseWorkbenchRequested.connect(
            self.openPoseWorkbenchRequested.emit
        )
        layout.addWidget(self.studio)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.studio.shutdown_workers()
        super().closeEvent(event)


__all__ = [
    "FastPoseStudioDialog",
    "FastPoseStudioTabsMixin",
    "FastPoseStudioWidget",
    "_FastPoseStudioWorker",
    "_scroll_wrap",
]
