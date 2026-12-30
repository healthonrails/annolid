"""Unified Training Monitor & Visualization Dashboard for Annolid.

Combines:
- Live & historical training run tracking across YOLO, DINO KPSEG, Mask R-CNN,
  Keypoint R-CNN, Behavior classifiers, and Colab outputs.
- Native pure-Qt interactive metric curves (with EMA smoothing, hover readout,
  log Y-scale, PNG export, and multi-run comparison) backed by both CSV logs
  and TensorBoard event files.
- Training plot & visual artifact gallery.
- Non-blocking embedded & external TensorBoard + Embedding Projector integration.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.tensorboard import (
    TensorBoardEmbedWidget as TensorBoardEmbedWidget,
    TensorBoardSession,
    _terminate_process,
)
from annolid.gui.widgets.training_charts import (
    RunComparisonMatrixWidget as RunComparisonMatrixWidget,
    SystemTelemetryWidget as SystemTelemetryWidget,
    TrainingArtifactsGalleryWidget as TrainingArtifactsGalleryWidget,
    TrainingMetricsCanvas as TrainingMetricsCanvas,
)
from annolid.gui.widgets.training_dashboard_charts import (
    _ORIG_DASHBOARD_SYMBOLS,
    TrainingDashboardChartsMixin,
    TrainingRunState,
    _DashboardExportWorker,
    _format_metric,
    _format_timestamp,
    collect_artifact_badges,
    collect_signal_badges,
    format_health_banner_spec,
    format_progress_state,
    format_run_info_lines,
)
from annolid.gui.widgets.training_dashboard_panels import TrainingDashboardPanelsMixin
from annolid.services.training_interop import (
    detect_available_trackers as detect_available_trackers,
    export_run_to_rerun as export_run_to_rerun,
    export_run_to_wandb as export_run_to_wandb,
    export_runs_comparison_csv as export_runs_comparison_csv,
    export_runs_to_mlflow as export_runs_to_mlflow,
    export_training_experiment_report as export_training_experiment_report,
)
from annolid.services.training_monitor import (
    DiscoveredRun,
    RunHealthFinding as RunHealthFinding,
    RunMetadata,
    analyze_run_health as analyze_run_health,
    build_tensorboard_logdir_spec,
    canonicalize_run_dir,
    discover_training_runs,
    find_config_file,
    find_results_csv,
    find_train_log,
    format_timeline_line,
    format_timeline_lines,
    inspect_run_dir,
    normalize_run_tags,
    read_csv_rows,
    save_run_metadata,
    tail_log_text,
)
from annolid.services.training_telemetry import (
    SystemTelemetrySampler,
    format_telemetry_summary as format_telemetry_summary,
)
from annolid.utils.logger import logger
from annolid.utils.runs import shared_runs_root


# Backward-compatible helper aliases for callers/tests importing them directly.
_find_results_csv = find_results_csv
_find_args_yaml = find_config_file
_find_train_log = find_train_log
_read_csv_rows = read_csv_rows
_tail_text = tail_log_text
_format_timeline_line = format_timeline_line


class TrainingDashboardWidget(
    TrainingDashboardPanelsMixin, TrainingDashboardChartsMixin, QtWidgets.QWidget
):
    """Unified training monitoring, native curves, artifacts, and TensorBoard dashboard."""

    train_model_requested = QtCore.Signal(str)  # "wizard" | "dialog"

    _COL_COMPARE = 0
    _COL_TASK = 1
    _COL_MODEL = 2
    _COL_STATUS = 3
    _COL_PROGRESS = 4
    _COL_TRAIN_LOSS = 5
    _COL_VAL_LOSS = 6
    _COL_METRIC = 7
    _COL_ARTIFACTS = 8
    _COL_UPDATED = 9
    _COL_RUN_DIR = 10

    def __init__(
        self, *, settings: Optional[QtCore.QSettings] = None, parent=None
    ) -> None:
        super().__init__(parent=parent)
        self._settings = settings
        self._tb_process: Optional[subprocess.Popen] = None
        self._tb_url = "http://127.0.0.1:6006/"
        self._runs: Dict[str, TrainingRunState] = {}
        self._compared_keys: set[str] = set()
        self._stopping_keys: set[str] = set()
        self._training_managers: List[QtCore.QObject] = []
        self._selected_run_key: Optional[str] = None
        self._metadata_loaded_key: Optional[str] = None
        self._meta_dirty = False
        self._loading_metadata = False
        self._follow_log = True
        self._raw_log_text = ""
        self._rebuilding_table = False
        self._cleaned_up = False
        self._export_generation = 0
        self._export_thread: Optional[QtCore.QThread] = None
        self._export_worker: Optional[_DashboardExportWorker] = None
        self._export_callbacks: Dict[int, Tuple[Callable[[object], None], str]] = {}

        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(1500)
        self._timer.timeout.connect(self._refresh_active_metrics)

        self._telemetry_sampler = SystemTelemetrySampler(disk_path=shared_runs_root())
        self._telemetry_timer = QtCore.QTimer(self)
        self._telemetry_timer.setInterval(3000)
        self._telemetry_timer.timeout.connect(self._sample_telemetry)

        self._build_ui()
        self._load_settings()
        self._sync_env_runs_root()
        self._telemetry_sampler.set_disk_path(self.runs_root())
        self._sample_telemetry()
        self._telemetry_timer.start()
        self._refresh_runs_list()

    def cleanup(self) -> None:
        if self._cleaned_up:
            return
        self._cleaned_up = True
        try:
            self._timer.stop()
        except (RuntimeError, AttributeError) as exc:
            logger.debug("Failed stopping dashboard poll timer: %s", exc)
        try:
            self._telemetry_timer.stop()
        except (RuntimeError, AttributeError) as exc:
            logger.debug("Failed stopping dashboard telemetry timer: %s", exc)
        try:
            self._cancel_export_worker()
        except Exception as exc:
            logger.debug("Failed cancelling dashboard export worker: %s", exc)
        try:
            self.tb_embed.cleanup()
        except Exception as exc:
            logger.debug("Failed cleaning up embedded TensorBoard widget: %s", exc)
        for manager in list(self._training_managers):
            started = getattr(manager, "training_started", None)
            finished = getattr(manager, "training_finished", None)
            if hasattr(started, "disconnect"):
                try:
                    started.disconnect(self._on_training_started)
                except (RuntimeError, TypeError) as exc:
                    logger.debug(
                        "Failed disconnecting training_started signal: %s", exc
                    )
            if hasattr(finished, "disconnect"):
                try:
                    finished.disconnect(self._on_training_finished)
                except (RuntimeError, TypeError) as exc:
                    logger.debug(
                        "Failed disconnecting training_finished signal: %s", exc
                    )
        self._training_managers.clear()
        self._tb_process = None

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self.cleanup()
        super().closeEvent(event)

    # ------------------------------------------------------------------ #
    # Public integration API
    # ------------------------------------------------------------------ #

    def register_training_manager(self, manager: QtCore.QObject) -> None:
        if manager in self._training_managers:
            return
        self._training_managers.append(manager)
        started = getattr(manager, "training_started", None)
        finished = getattr(manager, "training_finished", None)
        if hasattr(started, "connect"):
            try:
                started.connect(self._on_training_started)
            except (RuntimeError, TypeError) as exc:
                logger.debug("Failed connecting training_started signal: %s", exc)
        if hasattr(finished, "connect"):
            try:
                finished.connect(self._on_training_finished)
            except (RuntimeError, TypeError) as exc:
                logger.debug("Failed connecting training_finished signal: %s", exc)

    def register_subprocess_run(
        self,
        *,
        task: str,
        model: str,
        run_dir: Path | str,
        process: subprocess.Popen,
        total_steps: Optional[int] = None,
        step_unit: str = "iteration",
    ) -> None:
        """Track a CLI subprocess training job (e.g. Mask R-CNN, Keypoint R-CNN, YOLACT)."""
        if self._cleaned_up:
            return
        resolved = canonicalize_run_dir(Path(run_dir))
        key = str(resolved)
        state = TrainingRunState(
            run_dir=resolved,
            task=str(task or "train"),
            model=str(model or resolved.name),
            status="running",
            started_at=time.time(),
            total_epochs=int(total_steps) if total_steps else None,
            step_unit=str(step_unit or "iteration"),
            process=process,
            is_live=True,
        )
        self._stopping_keys.discard(key)
        self._runs[key] = state
        self._sync_state_from_disk(state, include_tb_scalars=True)
        self._refresh_active_table()
        self._select_run(key)
        if not self._timer.isActive():
            self._timer.start()

    def runs_root(self) -> Path:
        raw = self.runs_root_edit.text().strip()
        if not raw:
            return shared_runs_root()
        return Path(raw).expanduser().resolve()

    def select_tab(self, tab_key: str) -> None:
        key = str(tab_key or "").strip().lower()
        sub_mapping = {
            "compare": self.compare_tab,
            "diff": self.compare_tab,
            "notes": self.notes_tab,
            "tags": self.notes_tab,
            "system": self.system_tab,
            "telemetry": self.system_tab,
            "plots": self.plots_tab,
            "log": self.log_tab,
        }
        if key in sub_mapping:
            self.tabs.setCurrentWidget(self.active_tab)
            self.details_tabs.setCurrentWidget(sub_mapping[key])
            return
        mapping = {
            "monitor": self.active_tab,
            "active": self.active_tab,
            "curves": self.active_tab,
            "tensorboard": self.tb_tab,
            "tb": self.tb_tab,
            "runs": self.runs_tab,
        }
        widget = mapping.get(key)
        if widget is not None:
            self.tabs.setCurrentWidget(widget)

    def select_run_dir(self, run_dir: Path | str) -> None:
        """Load (even if outside runs_root) and select a specific run directory."""
        resolved = canonicalize_run_dir(Path(run_dir))
        if not resolved.exists():
            return
        key = str(resolved)
        state = self._runs.get(key)
        if state is None:
            disc = inspect_run_dir(
                resolved,
                runs_root=self.runs_root(),
                include_tb_scalars=True,
            )
            state = self._state_from_discovered(disc)
            self._stopping_keys.discard(key)
            self._runs[key] = state
        else:
            self._sync_state_from_disk(state, include_tb_scalars=True)
        self._refresh_active_table()
        self._select_run(key)

    # ------------------------------------------------------------------ #
    # Settings & Runs Root
    # ------------------------------------------------------------------ #

    def _load_settings(self) -> None:
        root = None
        if self._settings is not None:
            root = self._settings.value("training/runs_root", "", type=str)
        if root:
            self.runs_root_edit.setText(root)
            return
        self.runs_root_edit.setText(str(shared_runs_root()))

    def _save_settings(self) -> None:
        if self._settings is None:
            return
        self._settings.setValue(
            "training/runs_root", self.runs_root_edit.text().strip()
        )

    def _sync_env_runs_root(self) -> None:
        root = self.runs_root_edit.text().strip()
        if root:
            os.environ["ANNOLID_RUNS_ROOT"] = root

    def _on_runs_root_changed(self) -> None:
        self._save_settings()
        self._sync_env_runs_root()
        self._telemetry_sampler.set_disk_path(self.runs_root())
        self._sample_telemetry()
        self._refresh_runs_list()

    def _browse_runs_root(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, self.tr("Select runs root"), str(self.runs_root())
        )
        if not folder:
            return
        self.runs_root_edit.setText(folder)
        self._on_runs_root_changed()

    def _open_runs_root(self) -> None:
        root = self.runs_root()
        if not root.exists():
            QtWidgets.QMessageBox.information(
                self, self.tr("Not found"), f"Runs root does not exist:\n{root}"
            )
            return
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(root)))

    # ------------------------------------------------------------------ #
    # TensorBoard Controls (Non-Blocking)
    # ------------------------------------------------------------------ #

    def _resolve_tb_scope(self) -> Tuple[Optional[Path], Optional[str]]:
        scope_mode = str(self.tb_scope_combo.currentData() or "selected")
        if scope_mode == "compared":
            entries: List[Tuple[str, Path]] = []
            for key in sorted(self._compared_keys):
                st = self._runs.get(key)
                if st is not None and st.run_dir.exists():
                    alias = (
                        st.discovered.metadata.alias
                        if st.discovered is not None
                        else ""
                    )
                    label = (
                        alias
                        if alias
                        else (
                            f"{st.model}_{st.run_dir.name}"
                            if st.model and st.model != st.run_dir.name
                            else st.run_dir.name
                        )
                    )
                    entries.append((label, st.run_dir))
            spec = build_tensorboard_logdir_spec(entries)
            if spec:
                return None, spec
        if scope_mode == "selected":
            key = self._selected_run_key or self._current_selected_run_key()
            if key and key in self._runs:
                run_dir = self._runs[key].run_dir
                if run_dir.exists():
                    return run_dir, None
        root = self.runs_root()
        root.mkdir(parents=True, exist_ok=True)
        return root, None

    def start_tensorboard_for_current_scope(
        self,
        *,
        open_projector: bool = False,
        initial_plugin: Optional[str] = None,
        switch_to_tab: bool = True,
        log_dir_override: Optional[Path] = None,
        logdir_spec_override: Optional[str] = None,
    ) -> bool:
        if log_dir_override is not None or logdir_spec_override is not None:
            log_dir, spec = log_dir_override, logdir_spec_override
        else:
            log_dir, spec = self._resolve_tb_scope()

        parsed = QtCore.QUrl(self._tb_url)
        preferred_port = parsed.port() if parsed.port() != -1 else 6006
        started = self.tb_embed.start_server(
            log_dir=log_dir,
            logdir_spec=spec,
            preferred_port=preferred_port,
            host="127.0.0.1",
            open_projector=open_projector,
            initial_plugin=initial_plugin,
            open_external_if_no_webengine=True,
            check_capability=True,
        )
        if started and switch_to_tab:
            self.tabs.setCurrentWidget(self.tb_tab)
        return started

    def _start_tensorboard(self) -> None:
        self.start_tensorboard_for_current_scope(
            open_projector=False, switch_to_tab=True
        )

    def _stop_tensorboard(self) -> None:
        self.tb_embed.stop_server()
        self._tb_process = None

    def _open_tensorboard_in_browser(self) -> None:
        self.tb_embed.open_in_browser()

    @QtCore.Slot(str, str)
    def _on_tb_status_changed(self, state: str, message: str) -> None:
        self.tb_status.setText(
            message
            if message.lower().startswith("tensorboard")
            else f"TensorBoard: {message}"
        )
        running = state == "running"
        starting = state == "starting"
        self.start_tb_btn.setEnabled(not starting)
        self.start_tb_btn.setText(
            self.tr("Restart TensorBoard") if running else self.tr("Start TensorBoard")
        )
        self.stop_tb_btn.setEnabled(running or starting)
        self.open_tb_btn.setEnabled(running)

    @QtCore.Slot(object)
    def _on_tb_session_started(self, session: object) -> None:
        if isinstance(session, TensorBoardSession):
            self._tb_process = session.process
            self._tb_url = session.url

    @QtCore.Slot()
    def _on_tb_session_stopped(self) -> None:
        self._tb_process = None

    def _launch_tensorboard_for_selected_run(self) -> None:
        key = self._selected_run_key or self._current_selected_run_key()
        if not key or key not in self._runs:
            return
        idx = self.tb_scope_combo.findData("selected")
        if idx >= 0:
            self.tb_scope_combo.setCurrentIndex(idx)
        self.start_tensorboard_for_current_scope(
            log_dir_override=self._runs[key].run_dir,
            switch_to_tab=True,
        )

    def _launch_tensorboard_images_for_selected_run(self) -> None:
        key = self._selected_run_key or self._current_selected_run_key()
        if not key or key not in self._runs:
            return
        run_dir = self._runs[key].run_dir
        sess = self.tb_embed.session
        if sess is not None and sess.log_dir == run_dir:
            self.tb_embed.navigate_plugin("images")
            self.tabs.setCurrentWidget(self.tb_tab)
            return
        self.start_tensorboard_for_current_scope(
            log_dir_override=run_dir,
            initial_plugin="images",
            switch_to_tab=True,
        )

    def _launch_tensorboard_for_compared(self) -> None:
        if not self._compared_keys:
            return
        idx = self.tb_scope_combo.findData("compared")
        if idx >= 0:
            self.tb_scope_combo.setCurrentIndex(idx)
        self.start_tensorboard_for_current_scope(switch_to_tab=True)

    # ------------------------------------------------------------------ #
    # Run Discovery, Live Sync & Training Manager Signal Handlers
    # ------------------------------------------------------------------ #

    def _state_from_discovered(self, disc: DiscoveredRun) -> TrainingRunState:
        timeline = format_timeline_lines(
            disc.csv_rows, step_unit=disc.step_unit, max_lines=800
        )
        return TrainingRunState(
            run_dir=disc.run_dir,
            task=disc.task,
            model=disc.model,
            status=disc.status,
            started_at=disc.started_at,
            last_epoch=disc.last_step,
            total_epochs=disc.total_steps,
            train_loss=disc.train_loss,
            val_loss=disc.val_loss,
            updated_at=disc.updated_at,
            results_csv=disc.results_csv,
            csv_columns=disc.csv_columns,
            csv_rows=list(disc.csv_rows),
            log_path=disc.log_path,
            timeline_last_epoch=disc.last_step,
            epoch_timeline=timeline,
            step_unit=disc.step_unit,
            primary_metric_name=disc.primary_metric_name,
            primary_metric_value=disc.primary_metric_value,
            tensorboard_dir=disc.tensorboard_dir,
            has_projector=disc.has_projector,
            checkpoints=disc.checkpoints,
            plot_images=disc.plot_images,
            discovered=disc,
            is_live=False,
        )

    def _sync_state_from_disk(
        self, state: TrainingRunState, *, include_tb_scalars: bool = False
    ) -> None:
        if state.process is not None and state.status == "running":
            rc = state.process.poll()
            if rc is not None:
                state.status = "finished" if rc == 0 else "failed"
                state.updated_at = time.time()

        disc = inspect_run_dir(
            state.run_dir,
            runs_root=self.runs_root(),
            include_tb_scalars=include_tb_scalars,
            status=state.status,
            task_override=state.task if state.is_live else None,
            model_override=state.model if (state.is_live and state.model) else None,
        )
        state.discovered = disc
        state.step_unit = disc.step_unit or state.step_unit
        if disc.last_step is not None:
            state.last_epoch = disc.last_step
        if disc.total_steps is not None and state.total_epochs is None:
            state.total_epochs = disc.total_steps
        if disc.train_loss is not None:
            state.train_loss = disc.train_loss
        if disc.val_loss is not None:
            state.val_loss = disc.val_loss
        if disc.primary_metric_name is not None:
            state.primary_metric_name = disc.primary_metric_name
            state.primary_metric_value = disc.primary_metric_value
        if disc.updated_at is not None:
            state.updated_at = disc.updated_at
        state.results_csv = disc.results_csv
        state.csv_columns = disc.csv_columns
        state.csv_rows = list(disc.csv_rows)
        state.log_path = disc.log_path
        state.tensorboard_dir = disc.tensorboard_dir
        state.has_projector = disc.has_projector
        state.checkpoints = disc.checkpoints
        state.plot_images = disc.plot_images
        if disc.csv_rows:
            state.epoch_timeline = format_timeline_lines(
                disc.csv_rows, step_unit=state.step_unit, max_lines=800
            )
            state.timeline_last_epoch = disc.last_step

    def _refresh_runs_list(self) -> None:
        root = self.runs_root()
        self.runs_list.clear()

        discovered_runs = discover_training_runs(
            root, max_runs=200, include_tb_scalars=False
        )
        live_keys = {k for k, st in self._runs.items() if st.is_live}
        # Remove stale non-live runs that no longer exist on disk
        for k in list(self._runs.keys()):
            if k not in live_keys and not self._runs[k].run_dir.exists():
                self._runs.pop(k, None)
                self._compared_keys.discard(k)

        for disc in discovered_runs:
            key = str(disc.run_dir)
            if key in self._runs and self._runs[key].is_live:
                self._sync_state_from_disk(self._runs[key], include_tb_scalars=False)
            else:
                self._runs[key] = self._state_from_discovered(disc)

            item = QtWidgets.QListWidgetItem(str(disc.run_dir))
            item.setData(QtCore.Qt.UserRole, key)
            self.runs_list.addItem(item)

        self._refresh_active_table()
        if self._selected_run_key is None and self.active_table.rowCount() > 0:
            first_key = self._run_key_at_row(0)
            if first_key:
                self._select_run(first_key)

    def _filtered_ordered_runs(self) -> List[TrainingRunState]:
        query = self.run_filter_edit.text().strip().lower()
        active_only = bool(self.active_only_check.isChecked())
        starred_only = bool(self.starred_only_check.isChecked())

        items: List[TrainingRunState] = []
        for state in self._runs.values():
            if active_only and not state.is_live:
                continue
            meta = (
                state.discovered.metadata
                if state.discovered is not None
                else RunMetadata()
            )
            if starred_only and not meta.starred:
                continue
            if query:
                tags_blob = " ".join(meta.tags)
                haystack = (
                    f"{state.task} {state.model} {state.status} {state.run_dir} "
                    f"{meta.alias} {tags_blob} {meta.notes}"
                ).lower()
                if query not in haystack:
                    continue
            items.append(state)

        def _sort_key(st: TrainingRunState) -> Tuple[int, float]:
            tier = 0 if st.status == "running" else (1 if st.is_live else 2)
            ts = st.updated_at or st.started_at or 0.0
            return (tier, -ts)

        items.sort(key=_sort_key)
        return items

    def _run_key_at_row(self, row: int) -> Optional[str]:
        if row < 0 or row >= self.active_table.rowCount():
            return None
        item = self.active_table.item(row, self._COL_COMPARE)
        if item is not None:
            raw = item.data(QtCore.Qt.UserRole)
            if raw:
                return str(raw)
        dir_item = self.active_table.item(row, self._COL_RUN_DIR)
        if dir_item is not None and dir_item.text().strip():
            return str(canonicalize_run_dir(Path(dir_item.text().strip())))
        return None

    def _current_selected_run_key(self) -> Optional[str]:
        return self._run_key_at_row(self.active_table.currentRow())

    @QtCore.Slot(object)
    def _on_training_started(self, payload: object) -> None:
        if self._cleaned_up:
            return
        if not isinstance(payload, dict):
            return
        run_dir = payload.get("run_dir")
        if not run_dir:
            return
        resolved = canonicalize_run_dir(Path(str(run_dir)))
        key = str(resolved)
        state = TrainingRunState(
            run_dir=resolved,
            task=str(payload.get("task") or "train"),
            model=str(payload.get("model") or resolved.name),
            status="running",
            started_at=time.time(),
            total_epochs=(
                int(payload["total_steps"]) if payload.get("total_steps") else None
            ),
            step_unit=str(payload.get("step_unit") or "epoch"),
            is_live=True,
        )
        self._stopping_keys.discard(key)
        self._runs[key] = state
        self._refresh_active_table()
        self._select_run(key)
        if not self._timer.isActive():
            self._timer.start()

    @QtCore.Slot(object)
    def _on_training_finished(self, payload: object) -> None:
        if self._cleaned_up:
            return
        if not isinstance(payload, dict):
            return
        run_dir = payload.get("run_dir")
        if not run_dir:
            return
        resolved = canonicalize_run_dir(Path(str(run_dir)))
        key = str(resolved)
        self._stopping_keys.discard(key)
        state = self._runs.get(key)
        if state is None:
            return
        state.status = "finished" if payload.get("ok", True) else "failed"
        state.updated_at = time.time()
        self._refresh_active_metrics()

    def _refresh_active_metrics(self) -> None:
        any_running = False
        for key, state in list(self._runs.items()):
            if (
                state.status == "running"
                or key == self._selected_run_key
                or key in self._compared_keys
            ):
                include_tb = key == self._selected_run_key or key in self._compared_keys
                self._sync_state_from_disk(state, include_tb_scalars=include_tb)
            if state.status == "running":
                any_running = True

        self._refresh_active_table(sync_selected=False)
        if not any_running:
            self._timer.stop()

    def _find_run_checkpoint(self, state: TrainingRunState) -> Optional[Path]:
        if state.checkpoints:
            for ckpt in state.checkpoints:
                if ckpt.is_file():
                    return ckpt
        for filename in ("best.pt", "last.pt"):
            candidate = state.run_dir / "weights" / filename
            if candidate.is_file():
                return candidate
        for filename in (
            "best.pt",
            "last.pt",
            "best.onnx",
            "model_final.pth",
            "best_model.pth",
            "best_model.pt",
            "polygon_tcn_classifier_best.pt",
            "polygon_frame_classifier_best.pt",
        ):
            candidate = state.run_dir / filename
            if candidate.is_file():
                return candidate
        if state.run_dir.is_dir():
            for pattern in (
                "*/polygon_tcn_classifier_best.pt",
                "*/polygon_frame_classifier_best.pt",
            ):
                matches = sorted(state.run_dir.glob(pattern))
                if matches:
                    return matches[-1]
        return None

    # ------------------------------------------------------------------ #
    # Run Actions, Metadata Persistence & Export Completion Slots
    # ------------------------------------------------------------------ #

    def _manager_matches_run(
        self, manager: QtCore.QObject, state: Optional[TrainingRunState]
    ) -> bool:
        if state is None:
            return False
        active_dir_fn = getattr(manager, "active_run_dir", None)
        if callable(active_dir_fn):
            active_dir = active_dir_fn()
            if active_dir is not None:
                try:
                    return canonicalize_run_dir(
                        Path(active_dir)
                    ) == canonicalize_run_dir(state.run_dir)
                except OSError:
                    return str(active_dir) == str(state.run_dir)
        cls_name = type(manager).__name__.lower()
        task = str(state.task or "").strip().lower()
        if "yolo" in cls_name and task == "yolo":
            return True
        if "dino" in cls_name and task in {"dino", "dino_kpseg"}:
            return True
        return False

    def _stop_selected_training(self) -> None:
        stopped_any = False
        key = self._selected_run_key
        state = self._runs.get(key) if key else None
        if state is None or state.status != "running":
            return
        if state.process is not None:
            rc = state.process.poll()
            if rc is None:
                _terminate_process(state.process, grace_s=1.5)
                state.status = "failed"
                state.updated_at = time.time()
                stopped_any = True
            else:
                state.status = "finished" if rc == 0 else "failed"
                state.updated_at = time.time()
                self._stopping_keys.discard(key)
                self.stop_training_btn.setEnabled(False)
                self._refresh_active_table()
                return

        if not stopped_any:
            running_managers = [
                manager
                for manager in list(self._training_managers)
                if callable(getattr(manager, "stop_training", None))
                and (
                    not callable(getattr(manager, "is_running", None))
                    or manager.is_running()
                )
            ]
            targeted = [
                manager
                for manager in running_managers
                if self._manager_matches_run(manager, state)
            ]
            known_task = str(state.task or "").strip().lower()
            candidates = (
                targeted
                if (targeted or (known_task and known_task != "train"))
                else running_managers
            )
            for manager in candidates:
                try:
                    if manager.stop_training():
                        stopped_any = True
                except Exception as exc:
                    logger.debug("Training manager stop_training failed: %s", exc)

        if stopped_any:
            if state.status == "running":
                self._stopping_keys.add(key)
            self.stop_training_btn.setEnabled(False)
            self._refresh_active_table()

    def _run_inference_for_selected_run(self) -> None:
        key = self._selected_run_key
        if not key or key not in self._runs:
            return
        state = self._runs[key]
        ckpt = self._find_run_checkpoint(state)
        if ckpt is None:
            return
        win = self.window()
        parent_win = win.parent() if win is not None else None
        task_key = str(state.task or "").strip().lower()
        if task_key == "fast_pose":
            for target in (parent_win, win):
                if target is not None and hasattr(target, "open_fastpose_studio"):
                    try:
                        target.open_fastpose_studio(
                            initial_tab="infer", initial_weights=str(ckpt)
                        )
                        return
                    except Exception as exc:
                        logger.debug(
                            "Host open_fastpose_studio failed; falling back to inference wizard: %s",
                            exc,
                        )
        elif task_key == "polygon_classifier":
            for target in (parent_win, win):
                if target is not None and hasattr(
                    target, "open_polygon_classifier_workbench"
                ):
                    try:
                        target.open_polygon_classifier_workbench(
                            initial_tab="inference", initial_checkpoint=str(ckpt)
                        )
                        return
                    except Exception as exc:
                        logger.debug(
                            "Host open_polygon_classifier_workbench failed: %s",
                            exc,
                        )
            from annolid.gui.widgets.polygon_classifier_workbench import (
                PolygonClassifierWorkbench,
            )

            wb = PolygonClassifierWorkbench(parent=self)
            wb.set_inference_checkpoint(str(ckpt))
            wb.select_tab("inference")
            wb.exec_()
            return
        elif task_key in {"tcn_behavior", "behavior_classifier"}:
            if task_key == "tcn_behavior":
                example_cmd = (
                    f"annolid-run predict tcn_behavior --config <config.yaml> "
                    f'--checkpoint-path "{ckpt}" --output-csv predictions.csv'
                )
            else:
                example_cmd = (
                    f"annolid-run predict behavior_classifier --video-folder <videos_dir> "
                    f'--checkpoint-path "{ckpt}"'
                )
            QtWidgets.QMessageBox.information(
                self,
                self.tr("Behavior Model Inference"),
                self.tr("Checkpoint saved at:\n%s\n\nRun inference via CLI:\n%s")
                % (ckpt, example_cmd),
            )
            return
        for target in (parent_win, win):
            if target is not None and hasattr(target, "open_inference_wizard"):
                try:
                    target.open_inference_wizard(model_path=str(ckpt))
                    return
                except Exception as exc:
                    logger.debug(
                        "Host open_inference_wizard failed; falling back to modal wizard: %s",
                        exc,
                    )
        from annolid.gui.widgets.inference_wizard import InferenceWizard

        wizard = InferenceWizard(model_path=str(ckpt), parent=self)
        wizard.exec_()

    def _open_selected_run_dir(self, *_args) -> None:
        key = self._selected_run_key or self._current_selected_run_key()
        if not key or key not in self._runs:
            return
        path = self._runs[key].run_dir
        if path.exists():
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path)))

    def _open_selected_log(self) -> None:
        key = self._selected_run_key
        if not key or key not in self._runs:
            return
        path = self._runs[key].log_path
        if path is not None and path.exists():
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path)))

    def _toggle_selected_run_star(self, checked: bool) -> None:
        key = self._selected_run_key
        state = self._runs.get(key) if key else None
        if state is None:
            return
        cur = (
            state.discovered.metadata if state.discovered is not None else RunMetadata()
        )
        updated = RunMetadata(
            alias=cur.alias,
            tags=cur.tags,
            notes=cur.notes,
            starred=bool(checked),
            updated_at=time.time(),
        )
        try:
            save_run_metadata(state.run_dir, updated)
        except Exception as exc:
            self.star_run_btn.setChecked(not bool(checked))
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("Could Not Save Metadata"),
                self.tr("Failed to update starred status:\n%s") % exc,
            )
            return
        self._sync_state_from_disk(state, include_tb_scalars=True)
        self._loading_metadata = True
        try:
            self.meta_starred_check.setChecked(bool(checked))
        finally:
            self._loading_metadata = False
        self._refresh_active_table(sync_selected=False)

    def _save_selected_run_metadata(self) -> None:
        key = self._selected_run_key
        state = self._runs.get(key) if key else None
        if state is None:
            return
        meta = RunMetadata(
            alias=self.meta_alias_edit.text().strip(),
            tags=normalize_run_tags(self.meta_tags_edit.text()),
            notes=self.meta_notes_edit.toPlainText(),
            starred=bool(self.meta_starred_check.isChecked()),
            updated_at=time.time(),
        )
        try:
            saved_path = save_run_metadata(state.run_dir, meta)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("Could Not Save Notes & Tags"),
                self.tr("Failed to write run metadata:\n%s") % exc,
            )
            return
        self._sync_state_from_disk(state, include_tb_scalars=True)
        self._metadata_loaded_key = key
        self._load_metadata_editor(state, force=True)
        self.meta_status_label.setText(self.tr("Saved to %s") % saved_path.name)
        self._refresh_active_table(sync_selected=False)

    @QtCore.Slot(int, object)
    def _on_export_succeeded(self, generation: int, result: object) -> None:
        self.export_menu_btn.setEnabled(True)
        self.export_menu_btn.setText(self.tr("Export / Trackers"))
        entry = self._export_callbacks.pop(int(generation), None)
        if (
            entry is None
            or self._cleaned_up
            or int(generation) != self._export_generation
        ):
            return
        on_success, _error_title = entry
        on_success(result)

    @QtCore.Slot(int, str)
    def _on_export_failed(self, generation: int, error_text: str) -> None:
        self.export_menu_btn.setEnabled(True)
        self.export_menu_btn.setText(self.tr("Export / Trackers"))
        entry = self._export_callbacks.pop(int(generation), None)
        if (
            entry is None
            or self._cleaned_up
            or int(generation) != self._export_generation
        ):
            return
        _on_success, error_title = entry
        QtWidgets.QMessageBox.warning(self, error_title, error_text)

    def _resolve_dashboard_symbol(self, name: str, local_value: Any) -> Any:
        orig = _ORIG_DASHBOARD_SYMBOLS.get(name)
        if local_value is not orig:
            return local_value
        mod_val = globals().get(name, orig)
        return mod_val if mod_val is not orig else local_value


class TrainingDashboardDialog(QtWidgets.QDialog):
    """Standalone non-modal window hosting the unified Training Monitor & Visualization Dashboard."""

    def __init__(
        self, *, settings: Optional[QtCore.QSettings] = None, parent=None
    ) -> None:
        super().__init__(parent=parent)
        self.setWindowTitle(self.tr("Training Monitor & Visualization"))
        self.setModal(False)
        self.setWindowFlags(
            self.windowFlags() | QtCore.Qt.Window | QtCore.Qt.WindowMinMaxButtonsHint
        )
        self.resize(1220, 780)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.dashboard = TrainingDashboardWidget(settings=settings, parent=self)
        layout.addWidget(self.dashboard)

    def select_tab(self, tab_key: str) -> None:
        self.dashboard.select_tab(tab_key)

    def select_run_dir(self, run_dir: Path | str) -> None:
        self.dashboard.select_run_dir(run_dir)

    def done(self, result: int) -> None:
        try:
            self.dashboard.cleanup()
        except Exception as exc:
            logger.debug("Failed cleaning up TrainingDashboardWidget on done: %s", exc)
        super().done(result)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        try:
            self.dashboard.cleanup()
        except Exception as exc:
            logger.debug("Failed cleaning up TrainingDashboardWidget on close: %s", exc)
        super().closeEvent(event)


__all__ = [
    "TrainingDashboardChartsMixin",
    "TrainingDashboardDialog",
    "TrainingDashboardPanelsMixin",
    "TrainingDashboardWidget",
    "TrainingRunState",
    "_DashboardExportWorker",
    "_format_metric",
    "_format_timestamp",
    "collect_artifact_badges",
    "collect_signal_badges",
    "format_health_banner_spec",
    "format_progress_state",
    "format_run_info_lines",
]
