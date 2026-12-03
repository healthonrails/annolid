"""Run state, metric/banner formatting, background export worker, and chart/export mixin."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from qtpy import QtCore, QtGui, QtWidgets

from annolid.services.training_interop import (
    detect_available_trackers,
    export_run_to_rerun,
    export_run_to_wandb,
    export_runs_comparison_csv,
    export_runs_to_mlflow,
    export_training_experiment_report,
)
from annolid.services.training_monitor import (
    DiscoveredRun,
    RunHealthFinding,
    RunMetadata,
    analyze_run_health,
    tail_log_text,
)
from annolid.services.training_telemetry import format_telemetry_summary
from annolid.utils.logger import logger

__all__ = [
    "TrainingDashboardChartsMixin",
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


@dataclass
class TrainingRunState:
    """Live or discovered training run tracked by the dashboard."""

    run_dir: Path
    task: str
    model: str
    status: str  # running | finished | failed | recorded
    started_at: float
    last_epoch: Optional[int] = None
    total_epochs: Optional[int] = None
    train_loss: Optional[float] = None
    val_loss: Optional[float] = None
    updated_at: Optional[float] = None
    results_csv: Optional[Path] = None
    csv_columns: Tuple[str, ...] = ()
    csv_rows: List[Dict[str, str]] = field(default_factory=list)
    log_path: Optional[Path] = None
    timeline_last_epoch: Optional[int] = None
    epoch_timeline: List[str] = field(default_factory=list)
    step_unit: str = "epoch"
    primary_metric_name: Optional[str] = None
    primary_metric_value: Optional[float] = None
    tensorboard_dir: Optional[Path] = None
    has_projector: bool = False
    checkpoints: Tuple[Path, ...] = ()
    plot_images: Tuple[Path, ...] = ()
    discovered: Optional[DiscoveredRun] = None
    process: Optional[subprocess.Popen] = None
    is_live: bool = False


def _format_metric(value: Optional[float], digits: int = 4) -> str:
    if value is None:
        return "—"
    if abs(value) > 0 and abs(value) < 1e-3:
        return f"{value:.2e}"
    return f"{value:.{digits}f}"


def _format_timestamp(ts: Optional[float]) -> str:
    if ts is None or ts <= 0:
        return ""
    now = time.time()
    if abs(now - ts) < 86400:
        return time.strftime("%H:%M:%S", time.localtime(ts))
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))


def collect_signal_badges(state: TrainingRunState, meta: RunMetadata) -> List[str]:
    """Build compact signal badges shown in the active runs table."""
    signals: List[str] = []
    if state.results_csv is not None:
        signals.append("CSV")
    if state.tensorboard_dir is not None:
        signals.append("TB")
    if state.has_projector:
        signals.append("Proj")
    if state.plot_images:
        signals.append(f"{len(state.plot_images)} img")
    if meta.tags:
        signals.append(" ".join(f"#{t}" for t in meta.tags[:2]))
    return signals


def collect_artifact_badges(state: TrainingRunState) -> List[str]:
    """Build artifact summary tokens displayed in the inspector KPI card."""
    art_parts: List[str] = []
    if state.tensorboard_dir is not None:
        art_parts.append("TB")
    if state.has_projector:
        art_parts.append("Projector")
    if state.plot_images:
        art_parts.append(f"{len(state.plot_images)} plots")
    if state.checkpoints:
        art_parts.append(f"{len(state.checkpoints)} ckpt")
    return art_parts


def format_health_banner_spec(
    findings: Sequence[RunHealthFinding],
) -> Optional[Tuple[str, str, str]]:
    """Return ``(border_hex, bg_rgba, banner_text)`` for non-empty health findings."""
    if not findings:
        return None
    has_crit = any(f.severity == "critical" for f in findings)
    has_warn = any(f.severity == "warning" for f in findings)
    if has_crit:
        border, bg = "#DC2626", "rgba(220, 38, 38, 0.16)"
        prefix = "Health Alert"
    elif has_warn:
        border, bg = "#EA580C", "rgba(234, 88, 12, 0.16)"
        prefix = "Health Warning"
    else:
        border, bg = "#2563EB", "rgba(37, 99, 235, 0.14)"
        prefix = "Training Insight"

    summary = " · ".join(f.message for f in findings[:3])
    if len(findings) > 3:
        summary += f" (+{len(findings) - 3} more)"
    return border, bg, f"{prefix}: {summary}"


def format_progress_state(
    state: TrainingRunState,
) -> Tuple[bool, int, int, Optional[int], str]:
    """Compute ``(enabled, range_min, range_max, value_or_none, format_text)``."""
    unit_label = (
        "Iter"
        if state.step_unit == "iteration"
        else ("Step" if state.step_unit == "step" else "Epoch")
    )
    if state.last_epoch is None:
        if state.status == "running":
            return True, 0, 0, None, "Running…"
        return False, 0, 100, 0, "Progress: —"
    if state.total_epochs is None or state.total_epochs <= 0:
        if state.status == "running":
            return True, 0, 0, None, f"{unit_label} {state.last_epoch}"
        last_step = int(state.last_epoch)
        return True, 0, max(1, last_step), last_step, f"{unit_label} {state.last_epoch}"

    total = int(state.total_epochs)
    clamped = int(max(0, min(state.last_epoch, state.total_epochs)))
    return (
        True,
        0,
        total,
        clamped,
        f"{unit_label} {state.last_epoch}/{state.total_epochs}",
    )


def format_run_info_lines(state: TrainingRunState) -> List[str]:
    """Render the plain-text Config & Artifacts summary lines for a training run."""
    disc = state.discovered
    lines = [
        f"Run directory : {state.run_dir}",
        f"Task / Model  : {state.task} / {state.model}",
        f"Status        : {state.status}",
        f"Metrics CSV   : {state.results_csv or '(none)'}",
        f"TensorBoard   : {state.tensorboard_dir or '(none)'}",
        f"Projector     : {'available (projector_config.pbtxt)' if state.has_projector else 'not generated'}",
        f"Log file      : {state.log_path or '(none)'}",
        "",
    ]
    if disc is not None and (
        disc.metadata.alias
        or disc.metadata.tags
        or disc.metadata.starred
        or disc.metadata.notes
    ):
        lines.append("Run Metadata (annolid_run_meta.json):")
        if disc.metadata.alias:
            lines.append(f"  Alias   : {disc.metadata.alias}")
        if disc.metadata.starred:
            lines.append("  Starred : yes")
        if disc.metadata.tags:
            lines.append(f"  Tags    : {', '.join(disc.metadata.tags)}")
        if disc.metadata.notes:
            lines.append(f"  Notes   : {disc.metadata.notes.strip()}")
        lines.append("")
    if disc is not None and disc.health_findings:
        lines.append("Health Diagnostics:")
        for finding in disc.health_findings:
            lines.append(
                f"  - [{finding.severity.upper()}] ({finding.code}) {finding.message}"
            )
        lines.append("")
    if state.checkpoints:
        lines.append("Checkpoints:")
        for ckpt in state.checkpoints:
            lines.append(f"  - {ckpt}")
        lines.append("")
    if (
        disc is not None
        and disc.command_path is not None
        and disc.command_path.is_file()
    ):
        try:
            cmd_text = disc.command_path.read_text(
                encoding="utf-8", errors="replace"
            ).strip()
        except OSError as exc:
            logger.debug("Failed reading command file %s: %s", disc.command_path, exc)
        else:
            lines.append("Command:")
            lines.append(cmd_text)
            lines.append("")
    if disc is not None and disc.hparams:
        lines.append("Configuration / Hyperparameters:")
        for k in sorted(disc.hparams.keys()):
            lines.append(f"  {k}: {disc.hparams[k]}")
        lines.append("")
    if disc is not None and disc.metrics:
        lines.append(f"Available Metric Tags ({len(disc.metrics)}):")
        for tag, metric_series in sorted(disc.metrics.items()):
            lines.append(
                f"  - {tag} [{metric_series.source}] ({len(metric_series.steps)} pts, latest={_format_metric(metric_series.latest_value, 4)})"
            )
    return lines


class _DashboardExportWorker(QtCore.QObject):
    """Runs experiment report or external tracker exports off the Qt UI thread."""

    succeeded = QtCore.Signal(int, object)
    failed = QtCore.Signal(int, str)

    def __init__(self, generation: int, fn: Callable[[], object]) -> None:
        super().__init__()
        self._generation = int(generation)
        self._fn = fn

    @QtCore.Slot()
    def run(self) -> None:
        try:
            result = self._fn()
            self.succeeded.emit(self._generation, result)
        except Exception as exc:
            self.failed.emit(self._generation, str(exc))


_ORIG_DASHBOARD_SYMBOLS: Dict[str, Any] = {
    "_DashboardExportWorker": _DashboardExportWorker,
    "analyze_run_health": analyze_run_health,
    "detect_available_trackers": detect_available_trackers,
    "export_run_to_rerun": export_run_to_rerun,
    "export_run_to_wandb": export_run_to_wandb,
    "export_runs_comparison_csv": export_runs_comparison_csv,
    "export_runs_to_mlflow": export_runs_to_mlflow,
    "export_training_experiment_report": export_training_experiment_report,
    "format_telemetry_summary": format_telemetry_summary,
    "tail_log_text": tail_log_text,
}


def _resolve_dashboard_symbol(name: str, local_value: Any) -> Any:
    """Honor monkeypatches applied to either training_dashboard or this module."""
    orig = _ORIG_DASHBOARD_SYMBOLS.get(name)
    if local_value is not orig:
        return local_value
    mod = sys.modules.get("annolid.gui.widgets.training_dashboard")
    if mod is not None:
        mod_val = getattr(mod, name, orig)
        if mod_val is not orig:
            return mod_val
    return local_value


class TrainingDashboardChartsMixin:
    """Curves/comparison sync, health banner, telemetry sampling, and async export mixin."""

    def _refresh_curves_canvas(self) -> None:
        primary_state = (
            self._runs.get(self._selected_run_key) if self._selected_run_key else None
        )
        primary_disc = primary_state.discovered if primary_state is not None else None
        compared_discs: List[DiscoveredRun] = []
        for k in sorted(self._compared_keys):
            st = self._runs.get(k)
            if st is not None and st.discovered is not None:
                compared_discs.append(st.discovered)
        self.metrics_canvas.set_runs(primary_disc, compared_discs)

    def _runs_for_comparison(self) -> Tuple[List[DiscoveredRun], Optional[str]]:
        checked: List[DiscoveredRun] = []
        for k in sorted(self._compared_keys):
            st = self._runs.get(k)
            if st is not None and st.discovered is not None:
                checked.append(st.discovered)
        if len(checked) >= 2:
            return (
                checked,
                self.tr("Comparing %d checked runs · highlighted rows differ")
                % len(checked),
            )
        if len(checked) == 1:
            sel = (
                self._runs.get(self._selected_run_key)
                if self._selected_run_key
                else None
            )
            if (
                sel is not None
                and sel.discovered is not None
                and sel.discovered.run_dir != checked[0].run_dir
            ):
                return (
                    [checked[0], sel.discovered],
                    self.tr(
                        "Comparing checked + selected run · highlighted rows differ"
                    ),
                )
            return checked, None

        # Default: show up to 5 most recent visible runs (selected run first).
        visible = self._filtered_ordered_runs()
        ordered_discs: List[DiscoveredRun] = []
        seen_dirs: set[Path] = set()
        if self._selected_run_key and self._selected_run_key in self._runs:
            sel_disc = self._runs[self._selected_run_key].discovered
            if sel_disc is not None:
                ordered_discs.append(sel_disc)
                seen_dirs.add(sel_disc.run_dir)
        for st in visible:
            if st.discovered is not None and st.discovered.run_dir not in seen_dirs:
                ordered_discs.append(st.discovered)
                seen_dirs.add(st.discovered.run_dir)
            if len(ordered_discs) >= 5:
                break
        if len(ordered_discs) >= 2:
            return (
                ordered_discs,
                self.tr(
                    "Showing %d recent runs (check Cmp boxes to pick specific runs)"
                )
                % len(ordered_discs),
            )
        return ordered_discs, None

    def _refresh_comparison_matrix(self) -> None:
        runs, subtitle = self._runs_for_comparison()
        self.compare_matrix.set_runs(runs, subtitle=subtitle)

    def _render_health_banner(self, state: Optional[TrainingRunState]) -> None:
        if state is None or state.discovered is None:
            self.health_banner.setVisible(False)
            self.health_banner.setText("")
            return
        latest_sample = self._telemetry_sampler.latest()
        disk_free = latest_sample.disk_free_gb if latest_sample is not None else None
        analyze_fn = _resolve_dashboard_symbol("analyze_run_health", analyze_run_health)
        findings: List[RunHealthFinding] = analyze_fn(
            state.discovered, disk_free_gb=disk_free
        )
        spec = format_health_banner_spec(findings)
        if spec is None:
            self.health_banner.setVisible(False)
            self.health_banner.setText("")
            return

        border, bg, text = spec
        self.health_banner.setStyleSheet(
            f"QLabel {{ border: 1px solid {border}; border-radius: 6px; "
            f"background-color: {bg}; padding: 5px 8px; }}"
        )
        self.health_banner.setText(text)
        self.health_banner.setVisible(True)

    # ------------------------------------------------------------------ #
    # System Telemetry, Reports & External Tracker Interop
    # ------------------------------------------------------------------ #

    def _sample_telemetry(self) -> None:
        sample = self._telemetry_sampler.sample_now()
        fmt_fn = _resolve_dashboard_symbol(
            "format_telemetry_summary", format_telemetry_summary
        )
        self.telemetry_status_label.setText(fmt_fn(sample))
        self.telemetry_widget.set_samples(self._telemetry_sampler.history())

    def _runs_for_export(self) -> List[DiscoveredRun]:
        if self._compared_keys:
            out: List[DiscoveredRun] = []
            for k in sorted(self._compared_keys):
                st = self._runs.get(k)
                if st is not None:
                    self._sync_state_from_disk(st, include_tb_scalars=True)
                    if st.discovered is not None:
                        out.append(st.discovered)
            if out:
                return out
        if self._selected_run_key and self._selected_run_key in self._runs:
            st = self._runs[self._selected_run_key]
            self._sync_state_from_disk(st, include_tb_scalars=True)
            if st.discovered is not None:
                return [st.discovered]
        return [
            st.discovered
            for st in self._filtered_ordered_runs()[:50]
            if st.discovered is not None
        ]

    def _cancel_export_worker(self) -> None:
        from annolid.gui.qt_threads import retire_thread

        self._export_generation += 1
        self._export_callbacks.clear()
        worker = self._export_worker
        thread = self._export_thread
        self._export_worker = None
        self._export_thread = None
        if worker is not None:
            try:
                worker.succeeded.disconnect(self._on_export_succeeded)
            except (RuntimeError, TypeError) as exc:
                logger.debug("Failed disconnecting export succeeded signal: %s", exc)
            try:
                worker.failed.disconnect(self._on_export_failed)
            except (RuntimeError, TypeError) as exc:
                logger.debug("Failed disconnecting export failed signal: %s", exc)
        retire_thread(thread, worker, wait_ms=1500)

    def _start_background_export(
        self,
        *,
        label: str,
        error_title: str,
        fn: Callable[[], object],
        on_success: Callable[[object], None],
    ) -> bool:
        """Run report or tracker export asynchronously on a QThread."""
        if self._export_thread is not None and self._export_thread.isRunning():
            QtWidgets.QMessageBox.information(
                self,
                self.tr("Export In Progress"),
                self.tr(
                    "Another export is currently running. Please wait for it to finish."
                ),
            )
            return False

        from annolid.gui.qt_threads import anchor_thread, configure_worker_thread_stack

        self._export_generation += 1
        gen = self._export_generation
        self._export_callbacks[gen] = (on_success, error_title)
        self.export_menu_btn.setEnabled(False)
        self.export_menu_btn.setText(f"{label}…")

        worker_cls = _resolve_dashboard_symbol(
            "_DashboardExportWorker", _DashboardExportWorker
        )
        worker = worker_cls(gen, fn)
        thread = configure_worker_thread_stack(QtCore.QThread())
        worker.moveToThread(thread)
        anchor_thread(thread, worker)
        thread.started.connect(worker.run)
        worker.succeeded.connect(self._on_export_succeeded, QtCore.Qt.QueuedConnection)
        worker.failed.connect(self._on_export_failed, QtCore.Qt.QueuedConnection)
        worker.succeeded.connect(thread.quit, QtCore.Qt.DirectConnection)
        worker.failed.connect(thread.quit, QtCore.Qt.DirectConnection)
        thread.finished.connect(self._on_export_thread_finished)

        self._export_worker = worker
        self._export_thread = thread
        thread.start()
        return True

    def _on_export_thread_finished(self) -> None:
        thread = self.sender()
        if thread is self._export_thread:
            self._export_worker = None
            self._export_thread = None

    def _export_experiment_report(self) -> None:
        runs = self._runs_for_export()
        if not runs:
            QtWidgets.QMessageBox.information(
                self,
                self.tr("No Runs Available"),
                self.tr("Select or check at least one training run to export."),
            )
            return
        default_dir = str(self.runs_root() / "experiment_report")
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, self.tr("Select Folder for Experiment Report"), default_dir
        )
        if not folder:
            return
        out_dir = Path(folder)
        run_count = len(runs)
        export_fn = _resolve_dashboard_symbol(
            "export_training_experiment_report", export_training_experiment_report
        )

        def _on_done(artifacts: object) -> None:
            msg = (
                f"Exported report for {run_count} run(s):\n"
                f"- {artifacts.html_path}\n"
                f"- {artifacts.markdown_path}\n"
                f"- {artifacts.csv_path}\n"
                f"- {artifacts.json_path}"
            )
            box = QtWidgets.QMessageBox(self)
            box.setWindowTitle(self.tr("Experiment Report Exported"))
            box.setText(msg)
            open_btn = box.addButton(
                self.tr("Open HTML Report"), QtWidgets.QMessageBox.AcceptRole
            )
            box.addButton(QtWidgets.QMessageBox.Ok)
            box.exec_()
            if box.clickedButton() is open_btn:
                QtGui.QDesktopServices.openUrl(
                    QtCore.QUrl.fromLocalFile(str(artifacts.html_path))
                )

        self._start_background_export(
            label=self.tr("Exporting Report"),
            error_title=self.tr("Report Export Failed"),
            fn=lambda: export_fn(
                runs, out_dir, title="Annolid Training Experiment Report"
            ),
            on_success=_on_done,
        )

    def _export_comparison_csv(self) -> None:
        runs = self._runs_for_export()
        if not runs:
            QtWidgets.QMessageBox.information(
                self,
                self.tr("No Runs Available"),
                self.tr("Select or check at least one training run to export."),
            )
            return
        default_path = str(self.runs_root() / "runs_comparison.csv")
        out_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            self.tr("Export Runs Comparison CSV"),
            default_path,
            "CSV Files (*.csv)",
        )
        if not out_path:
            return
        export_fn = _resolve_dashboard_symbol(
            "export_runs_comparison_csv", export_runs_comparison_csv
        )
        try:
            written = export_fn(runs, Path(out_path))
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("CSV Export Failed"),
                self.tr("Could not export CSV:\n%s") % exc,
            )
            return
        QtWidgets.QMessageBox.information(
            self,
            self.tr("CSV Exported"),
            self.tr("Exported %d run(s) to:\n%s") % (len(runs), written),
        )

    def _export_to_mlflow(self) -> None:
        runs = self._runs_for_export()
        if not runs:
            QtWidgets.QMessageBox.information(
                self,
                self.tr("No Runs Available"),
                self.tr("Select or check at least one training run to export."),
            )
            return
        default_uri = (self.runs_root() / "mlruns").resolve().as_uri()
        uri, ok = QtWidgets.QInputDialog.getText(
            self,
            self.tr("Export Runs to MLflow"),
            self.tr("MLflow tracking URI (local directory URI or remote server):"),
            text=default_uri,
        )
        if not ok or not uri.strip():
            return
        tracking_uri = uri.strip()
        export_fn = _resolve_dashboard_symbol(
            "export_runs_to_mlflow", export_runs_to_mlflow
        )

        def _on_done(res: object) -> None:
            if not isinstance(res, dict):
                return
            QtWidgets.QMessageBox.information(
                self,
                self.tr("MLflow Export Complete"),
                self.tr("Exported %d run(s) to MLflow (%s).\nRun IDs: %s")
                % (
                    len(res["exported_run_ids"]),
                    res["tracking_uri"],
                    ", ".join(res["exported_run_ids"][:5]),
                ),
            )

        self._start_background_export(
            label=self.tr("Exporting MLflow"),
            error_title=self.tr("MLflow Export Unavailable"),
            fn=lambda: export_fn(runs, tracking_uri=tracking_uri),
            on_success=_on_done,
        )

    def _export_to_wandb(self) -> None:
        runs = self._runs_for_export()
        if not runs:
            QtWidgets.QMessageBox.information(
                self,
                self.tr("No Run Selected"),
                self.tr("Select a training run to export to Weights & Biases."),
            )
            return
        project, ok = QtWidgets.QInputDialog.getText(
            self,
            self.tr("Export Run to Weights & Biases (Offline)"),
            self.tr("W&B project name:"),
            text="annolid",
        )
        if not ok or not project.strip():
            return
        target_run = runs[0]
        project_name = project.strip()
        export_fn = _resolve_dashboard_symbol(
            "export_run_to_wandb", export_run_to_wandb
        )

        def _on_done(res: object) -> None:
            if not isinstance(res, dict):
                return
            QtWidgets.QMessageBox.information(
                self,
                self.tr("W&B Offline Export Complete"),
                self.tr(
                    "Exported run '%s' to Weights & Biases (offline).\n"
                    "Sync later with `wandb sync` from:\n%s"
                )
                % (
                    target_run.run_dir.name,
                    res.get("wandb_dir") or "(default wandb dir)",
                ),
            )

        self._start_background_export(
            label=self.tr("Exporting W&B"),
            error_title=self.tr("Weights & Biases Export Unavailable"),
            fn=lambda: export_fn(target_run, project=project_name, mode="offline"),
            on_success=_on_done,
        )

    def _export_to_rerun(self) -> None:
        runs = self._runs_for_export()
        if not runs:
            QtWidgets.QMessageBox.information(
                self,
                self.tr("No Run Selected"),
                self.tr("Select a training run to export to Rerun (.rrd)."),
            )
            return
        target_run = runs[0]
        default_path = str(target_run.run_dir / f"{target_run.run_dir.name}.rrd")
        out_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            self.tr("Export Run to Rerun Recording"),
            default_path,
            "Rerun Recording (*.rrd)",
        )
        if not out_path:
            return
        out_file = Path(out_path)
        export_fn = _resolve_dashboard_symbol(
            "export_run_to_rerun", export_run_to_rerun
        )

        def _on_done(written: object) -> None:
            QtWidgets.QMessageBox.information(
                self,
                self.tr("Rerun Recording Exported"),
                self.tr("Saved Rerun recording to:\n%s\n\nOpen with: rerun %s")
                % (written, written),
            )

        self._start_background_export(
            label=self.tr("Exporting Rerun"),
            error_title=self.tr("Rerun Export Unavailable"),
            fn=lambda: export_fn(target_run, out_file),
            on_success=_on_done,
        )

    def _show_trackers_status(self) -> None:
        detect_fn = _resolve_dashboard_symbol(
            "detect_available_trackers", detect_available_trackers
        )
        trackers = detect_fn()
        lines = [
            "Optional Experiment Tracking & Visualization Backends:",
            "",
        ]
        for trk in trackers:
            status = (
                f"Installed (v{trk.version})"
                if trk.installed and trk.version
                else (
                    "Installed"
                    if trk.installed
                    else f"Not installed — {trk.install_hint}"
                )
            )
            lines.append(f"• {trk.display_name}: {status}")
            lines.append(f"  {trk.description}")
        QtWidgets.QMessageBox.information(
            self,
            self.tr("External Trackers Status"),
            "\n".join(lines),
        )
