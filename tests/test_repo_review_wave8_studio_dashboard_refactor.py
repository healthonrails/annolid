"""Wave 8C regression tests: AnalysisStudioDialog & TrainingDashboardWidget decompositions."""

from __future__ import annotations

import ast
import csv
import logging
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import threading
import time
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from qtpy import QtCore, QtWidgets

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ANNOLID_DISABLE_BOT_AUTOSTART", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
WIDGETS_DIR = REPO_ROOT / "annolid" / "gui" / "widgets"

WAVE8C_TARGET_FILES: tuple[Path, ...] = (
    WIDGETS_DIR / "analysis_studio_dialog.py",
    WIDGETS_DIR / "analysis_studio_tabs.py",
    WIDGETS_DIR / "analysis_studio_runners.py",
    WIDGETS_DIR / "training_dashboard.py",
    WIDGETS_DIR / "training_dashboard_charts.py",
    WIDGETS_DIR / "training_dashboard_panels.py",
)

FORBIDDEN_TOP_LEVEL_IMPORT_PREFIXES: tuple[str, ...] = (
    "pandas",
    "matplotlib",
    "annolid.core.agent",
    "torch",
    "torchvision",
    "ultralytics",
    "scipy",
    "sklearn",
    "skimage",
    "h5py",
    "onnxruntime",
    "transformers",
    "diffusers",
    "lancedb",
    "fitz",
    "gdown",
    "tensorboard",
    "openai",
    "anthropic",
    "sounddevice",
    "librosa",
    "pyvips",
    "openslide",
    "ffpyplayer",
)


@pytest.fixture(scope="module")
def qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _pump_until(
    app: QtWidgets.QApplication, predicate: Any, timeout_s: float = 5.0
) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        app.processEvents()
        time.sleep(0.02)
    return bool(predicate())


def _is_thread_done(thread: QtCore.QThread) -> bool:
    try:
        return not thread.isRunning()
    except RuntimeError:
        return True


def _assert_sorted_literal_all(module_path: Path, module_obj: Any) -> list[str]:
    tree = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))
    all_node = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    all_node = node.value
                    break
    assert isinstance(all_node, ast.List), (
        f"{module_path} must define a literal list __all__"
    )
    literals: list[str] = []
    for elt in all_node.elts:
        assert isinstance(elt, ast.Constant) and isinstance(elt.value, str), (
            f"{module_path} __all__ must contain only string literals"
        )
        literals.append(elt.value)
    assert literals == sorted(literals), (
        f"{module_path} __all__ must be sorted: {literals}"
    )
    assert list(module_obj.__all__) == literals
    for name in literals:
        assert hasattr(module_obj, name), (
            f"{module_path} __all__ entry {name!r} is not defined"
        )
    return literals


# ---------------------------------------------------------------------------
# 1. Decomposition invariants: __all__, re-export parity, MRO, and LOC budgets
# ---------------------------------------------------------------------------


def test_wave8c_sorted_all_reexport_parity_and_loc_reductions() -> None:
    from annolid.gui.widgets import (
        analysis_studio_dialog,
        analysis_studio_runners,
        analysis_studio_tabs,
        training_dashboard,
        training_dashboard_charts,
        training_dashboard_panels,
    )

    # Sorted literal __all__ across all 6 touched/created modules.
    tabs_exports = _assert_sorted_literal_all(
        WIDGETS_DIR / "analysis_studio_tabs.py", analysis_studio_tabs
    )
    runners_exports = _assert_sorted_literal_all(
        WIDGETS_DIR / "analysis_studio_runners.py", analysis_studio_runners
    )
    dialog_exports = _assert_sorted_literal_all(
        WIDGETS_DIR / "analysis_studio_dialog.py", analysis_studio_dialog
    )
    charts_exports = _assert_sorted_literal_all(
        WIDGETS_DIR / "training_dashboard_charts.py", training_dashboard_charts
    )
    panels_exports = _assert_sorted_literal_all(
        WIDGETS_DIR / "training_dashboard_panels.py", training_dashboard_panels
    )
    dashboard_exports = _assert_sorted_literal_all(
        WIDGETS_DIR / "training_dashboard.py", training_dashboard
    )

    assert tabs_exports and runners_exports and dialog_exports
    assert charts_exports and panels_exports and dashboard_exports

    # Re-export parity on analysis_studio_dialog.
    for sym in tabs_exports:
        assert getattr(analysis_studio_dialog, sym) is getattr(
            analysis_studio_tabs, sym
        ), f"analysis_studio_dialog.{sym} must re-export analysis_studio_tabs.{sym}"
    for sym in runners_exports:
        assert getattr(analysis_studio_dialog, sym) is getattr(
            analysis_studio_runners, sym
        ), f"analysis_studio_dialog.{sym} must re-export analysis_studio_runners.{sym}"

    assert (
        analysis_studio_dialog._CallableWorker
        is analysis_studio_runners._CallableWorker
    )
    assert issubclass(
        analysis_studio_dialog.AnalysisStudioWidget,
        analysis_studio_tabs.AnalysisStudioTabsMixin,
    )
    assert issubclass(
        analysis_studio_dialog.AnalysisStudioWidget,
        analysis_studio_runners.AnalysisStudioRunnersMixin,
    )
    assert issubclass(analysis_studio_dialog.AnalysisStudioWidget, QtWidgets.QWidget)

    # Re-export parity on training_dashboard.
    for sym in charts_exports:
        assert getattr(training_dashboard, sym) is getattr(
            training_dashboard_charts, sym
        ), f"training_dashboard.{sym} must re-export training_dashboard_charts.{sym}"
    for sym in panels_exports:
        assert getattr(training_dashboard, sym) is getattr(
            training_dashboard_panels, sym
        ), f"training_dashboard.{sym} must re-export training_dashboard_panels.{sym}"

    assert (
        training_dashboard._DashboardExportWorker
        is training_dashboard_charts._DashboardExportWorker
    )
    assert (
        training_dashboard.TrainingRunState
        is training_dashboard_charts.TrainingRunState
    )
    for alias in (
        "_find_results_csv",
        "_find_args_yaml",
        "_find_train_log",
        "_read_csv_rows",
        "_tail_text",
        "_format_timeline_line",
    ):
        assert callable(getattr(training_dashboard, alias))

    assert issubclass(
        training_dashboard.TrainingDashboardWidget,
        training_dashboard_panels.TrainingDashboardPanelsMixin,
    )
    assert issubclass(
        training_dashboard.TrainingDashboardWidget,
        training_dashboard_charts.TrainingDashboardChartsMixin,
    )
    assert issubclass(training_dashboard.TrainingDashboardWidget, QtWidgets.QWidget)

    # LOC budget enforcement (< 1,400 LOC for both main modules).
    studio_loc = len(
        (WIDGETS_DIR / "analysis_studio_dialog.py")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    dashboard_loc = len(
        (WIDGETS_DIR / "training_dashboard.py").read_text(encoding="utf-8").splitlines()
    )
    assert studio_loc < 1400, (
        f"Expected analysis_studio_dialog.py LOC < 1400, got {studio_loc}"
    )
    assert dashboard_loc < 1400, (
        f"Expected training_dashboard.py LOC < 1400, got {dashboard_loc}"
    )


# ---------------------------------------------------------------------------
# 2. Static AST invariants: zero broad silent catches & forbidden eager imports
# ---------------------------------------------------------------------------


def test_wave8c_zero_broad_silent_catches_and_forbidden_imports() -> None:
    silent_offenders: list[str] = []
    suppress_offenders: list[str] = []
    import_offenders: list[str] = []

    for path in WAVE8C_TARGET_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(REPO_ROOT)

        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                is_broad = (
                    node.type is None
                    or (
                        isinstance(node.type, ast.Name)
                        and node.type.id in {"Exception", "BaseException"}
                    )
                    or (
                        isinstance(node.type, ast.Tuple)
                        and any(
                            isinstance(elt, ast.Name)
                            and elt.id in {"Exception", "BaseException"}
                            for elt in node.type.elts
                        )
                    )
                )
                is_silent_body = len(node.body) == 1 and (
                    isinstance(node.body[0], ast.Pass)
                    or (
                        isinstance(node.body[0], ast.Expr)
                        and isinstance(node.body[0].value, ast.Constant)
                        and node.body[0].value.value is Ellipsis
                    )
                )
                if is_broad and is_silent_body:
                    silent_offenders.append(f"{rel}:{node.lineno}")

            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "suppress"
            ):
                for arg in node.args:
                    if isinstance(arg, ast.Name) and arg.id in {
                        "Exception",
                        "BaseException",
                    }:
                        suppress_offenders.append(f"{rel}:{node.lineno}")

        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(FORBIDDEN_TOP_LEVEL_IMPORT_PREFIXES):
                        import_offenders.append(f"{rel}:{alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.startswith(FORBIDDEN_TOP_LEVEL_IMPORT_PREFIXES):
                    import_offenders.append(f"{rel}:{node.module}")

    assert silent_offenders == [], (
        f"Found broad silent except-pass handlers: {silent_offenders}"
    )
    assert suppress_offenders == [], (
        f"Found broad contextlib.suppress(Exception): {suppress_offenders}"
    )
    assert import_offenders == [], (
        f"Found forbidden eager top-level imports: {import_offenders}"
    )


# ---------------------------------------------------------------------------
# 3. Lean-install subprocess import safety across all 6 modules
# ---------------------------------------------------------------------------


def test_wave8c_modules_import_cleanly_without_optional_extras(tmp_path: Path) -> None:
    probe = textwrap.dedent(
        """
        import importlib
        import importlib.abc
        import sys

        BLOCKED = {
            "pandas", "matplotlib", "torch", "torchvision", "torchaudio",
            "ultralytics", "scipy", "sklearn", "skimage", "h5py",
            "gdown", "tensorboard", "openai", "anthropic",
            "lancedb", "pyarrow", "tantivy", "fitz",
            "pyvips", "openslide", "ffpyplayer", "onnxruntime",
            "transformers", "diffusers", "accelerate", "safetensors",
            "sounddevice", "librosa", "numba", "pocket_tts",
            "annolid.core.agent",
        }

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                for prefix in BLOCKED:
                    if fullname == prefix or fullname.startswith(prefix + "."):
                        raise ModuleNotFoundError(
                            f"Blocked optional dep: {fullname}", name=fullname
                        )
                return None

        sys.meta_path.insert(0, Blocker())

        targets = [
            "annolid.gui.widgets.analysis_studio_tabs",
            "annolid.gui.widgets.analysis_studio_runners",
            "annolid.gui.widgets.analysis_studio_dialog",
            "annolid.gui.widgets.training_dashboard_charts",
            "annolid.gui.widgets.training_dashboard_panels",
            "annolid.gui.widgets.training_dashboard",
        ]
        for mod in targets:
            importlib.import_module(mod)
        print("WAVE8C_LEAN_IMPORT_OK")
        """
    )
    env = dict(os.environ)
    env["HOME"] = str(tmp_path)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["ANNOLID_DISABLE_BOT_AUTOSTART"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "WAVE8C_LEAN_IMPORT_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 4. Headless Qt smoke tests for AnalysisStudioWidget / Dialog & extracted helpers
# ---------------------------------------------------------------------------


def test_analysis_studio_extracted_helpers_dialog_and_monkeypatch_seams(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _ = qapp
    monkeypatch.setenv("HOME", str(tmp_path))

    from annolid.gui.widgets import analysis_studio_dialog as studio_mod
    from annolid.gui.widgets.analysis_studio_dialog import (
        AnalysisStudioDialog,
        AnalysisStudioWidget,
        _CallableWorker,
        _configure_table,
        _fill_table_rows,
        _fmt_num,
        _require_pandas_analytics,
    )
    from annolid.utils.logger import logger as annolid_logger

    # Pure formatting & table helpers.
    assert _fmt_num(None) == "—"
    assert _fmt_num("") == "—"
    assert _fmt_num(1.23456, 2, "%") == "1.23%"
    assert _fmt_num("non-numeric") == "non-numeric"

    table = _configure_table(QtWidgets.QTableWidget(), ["Frame", "Severity", "Note"])
    _fill_table_rows(
        table,
        [[12, "ERROR", "jump"], [4, "WARN", "gap"]],
        frame_targets=[12, 4],
        severity_col=1,
    )
    assert table.columnCount() == 3
    assert table.rowCount() == 2
    assert table.item(0, 0).data(QtCore.Qt.UserRole) == 12
    table.deleteLater()

    # _require_pandas_analytics honors sys.modules with real ModuleType and raises cleanly when missing.
    fake_pandas = ModuleType("pandas")
    monkeypatch.setitem(sys.modules, "pandas", fake_pandas)
    _require_pandas_analytics("Smoke Feature")

    monkeypatch.setitem(sys.modules, "pandas", None)
    with pytest.raises(RuntimeError, match="requires the 'pandas' analysis runtime"):
        _require_pandas_analytics("Smoke Feature")
    monkeypatch.undo()
    monkeypatch.setenv("HOME", str(tmp_path))

    # _CallableWorker emits (task_name, result, "") on success and (task_name, None, err) on failure.
    ok_events: list[tuple[str, object, str]] = []
    w_ok = _CallableWorker("demo", lambda: {"count": 3})
    w_ok.finished.connect(lambda n, r, e: ok_events.append((n, r, e)))
    w_ok.run()
    assert ok_events == [("demo", {"count": 3}, "")]

    err_events: list[tuple[str, object, str]] = []
    w_err = _CallableWorker("broken", lambda: (_ for _ in ()).throw(ValueError("bad")))
    w_err.finished.connect(lambda n, r, e: err_events.append((n, r, e)))
    w_err.run()
    assert err_events == [("broken", None, "bad")]

    # AnalysisStudioDialog & AnalysisStudioWidget headless lifecycle.
    track_csv = tmp_path / "clip_tracking.csv"
    track_csv.write_text(
        "frame_number,instance_name,x1,y1,x2,y2,cx,cy,class_score\n"
        "0,mouse_1,10,10,20,20,15,15,0.95\n"
        "1,mouse_1,12,10,22,20,17,15,0.95\n"
        "4,mouse_1,14,10,24,20,19,15,0.95\n",
        encoding="utf-8",
    )
    owner = SimpleNamespace(
        video_file=str(track_csv),
        zone_path=str(tmp_path / "arena_zones.json"),
        fps=25.0,
    )
    dlg = AnalysisStudioDialog(owner_window=owner, initial_tab="behavior")
    try:
        assert isinstance(dlg.studio, AnalysisStudioWidget)
        assert dlg.studio.tabs.count() == 7
        assert dlg.studio.tabs.currentIndex() == 3
        dlg.studio.select_tab("social_hierarchy")
        assert dlg.studio.tabs.currentIndex() == 6
        dlg.studio.select_tab("behavior")
        assert dlg.studio.tabs.currentIndex() == 3
        assert dlg.studio.fps_spin.value() == pytest.approx(25.0)
        assert dlg.studio.zone_file_edit.text().endswith("arena_zones.json")

        # Tab selection & threshold drawer toggle/reset.
        dlg.studio.select_tab("track_qc")
        assert dlg.studio.tabs.currentIndex() == 1
        dlg.studio.tqc_thresholds_toggle_btn.setChecked(True)
        assert not dlg.studio.tqc_thresholds_box.isHidden()
        assert "▾" in dlg.studio.tqc_thresholds_toggle_btn.text()
        dlg.studio.tqc_min_score_spin.setValue(0.80)
        dlg.studio._reset_tqc_thresholds()
        assert dlg.studio.tqc_min_score_spin.value() == pytest.approx(0.35)

        # Fallback gaps builder works without pandas.
        fake_tqc = SimpleNamespace(
            total_frame_span=10,
            issues=[
                SimpleNamespace(
                    code="missing_instance_gap",
                    instances=["mouse_1"],
                    frame_start=2,
                    frame_end=3,
                )
            ],
            instances=[
                SimpleNamespace(
                    instance="mouse_1",
                    observed_frames=8,
                    missing_frames=2,
                    coverage_ratio=0.8,
                )
            ],
        )
        fallback_gaps = AnalysisStudioWidget._fallback_gaps_from_track_qc(
            fake_tqc, track_csv, 25.0
        )
        assert fallback_gaps["total_gap_events"] == 1
        assert fallback_gaps["instances"][0]["longest_gap_frames"] == 2

        # Unreadable markdown report preview falls back to plain text and logs DEBUG.
        missing_md = tmp_path / "does_not_exist.md"
        html_path = tmp_path / "report.html"
        html_path.write_text("<html></html>", encoding="utf-8")
        fake_artifacts = SimpleNamespace(
            payload={
                "overall_status": "PASS",
                "source": {"total_frames": 3, "fps": 25.0},
                "sections": {},
            },
            html_path=html_path,
            markdown_path=missing_md,
            output_dir=tmp_path,
        )
        prev_prop = annolid_logger.propagate
        annolid_logger.propagate = True
        try:
            with caplog.at_level(logging.DEBUG, logger="annolid"):
                dlg.studio._apply_task_result("report", fake_artifacts)
        finally:
            annolid_logger.propagate = prev_prop
        assert str(html_path) in dlg.studio.report_preview.toPlainText()
        assert any(
            "Failed rendering markdown report preview" in rec.getMessage()
            for rec in caplog.records
        )

        # Monkeypatch seam on analysis_studio_dialog._CallableWorker is honored during dispatch.
        worker_inits: list[str] = []

        class _SpyWorker(_CallableWorker):
            def __init__(self, task_name: str, fn: Any) -> None:
                worker_inits.append(task_name)
                super().__init__(task_name, fn)

        monkeypatch.setattr(studio_mod, "_CallableWorker", _SpyWorker)
        dlg.show()
        dlg.studio._dispatch_task("smoke_async", lambda: {"ok": True})
        assert worker_inits == ["smoke_async"]
        dlg.shutdown()
        assert dlg.studio._active_thread is None
    finally:
        dlg.close()
        dlg.deleteLater()


# ---------------------------------------------------------------------------
# 5. Headless Qt smoke tests for TrainingDashboardWidget / Dialog & helpers
# ---------------------------------------------------------------------------


def _make_run_dir(root: Path, name: str) -> Path:
    run_dir = root / "yolo" / "yolo11n" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "results.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["epoch", "train/box_loss", "val/box_loss", "metrics/mAP50(B)"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "epoch": "1",
                "train/box_loss": "1.10",
                "val/box_loss": "0.95",
                "metrics/mAP50(B)": "0.52",
            }
        )
        writer.writerow(
            {
                "epoch": "2",
                "train/box_loss": "0.75",
                "val/box_loss": "0.70",
                "metrics/mAP50(B)": "0.68",
            }
        )
    (run_dir / "args.yaml").write_text(
        "epochs: 10\nmodel: yolo11n.pt\n", encoding="utf-8"
    )
    (run_dir / "train.log").write_text(
        "Epoch 1/10 loss=1.10\nEpoch 2/10 loss=0.75 mAP=0.68\n", encoding="utf-8"
    )
    (run_dir / "weights").mkdir(exist_ok=True)
    (run_dir / "weights" / "best.pt").write_bytes(b"weights")
    return run_dir


def test_training_dashboard_extracted_helpers_dialog_and_monkeypatch_seams(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    runs_root = tmp_path / "runs"
    run_dir = _make_run_dir(runs_root, "smoke_run")
    monkeypatch.setenv("ANNOLID_RUNS_ROOT", str(runs_root))

    from annolid.gui.widgets import training_dashboard as td_mod
    from annolid.gui.widgets.training_dashboard import (
        TrainingDashboardDialog,
        TrainingDashboardWidget,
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
    from annolid.services.training_monitor import (
        DiscoveredRun,
        MetricSeries,
        RunHealthFinding,
        RunMetadata,
    )
    from annolid.utils.logger import logger as annolid_logger

    # Extracted pure formatting helpers.
    assert _format_metric(None) == "—"
    assert _format_metric(0.00025) == "2.50e-04"
    assert _format_metric(0.75, 2) == "0.75"
    assert _format_timestamp(None) == ""
    assert _format_timestamp(time.time()) != ""

    # Health banner spec formatting across severities & truncation.
    assert format_health_banner_spec([]) is None
    crit_spec = format_health_banner_spec(
        [
            RunHealthFinding(
                severity="critical", code="nan_metric", message="NaN loss"
            ),
            RunHealthFinding(severity="warning", code="loss_spike", message="Spike"),
            RunHealthFinding(severity="info", code="plateau", message="Plateau"),
            RunHealthFinding(severity="info", code="extra", message="Extra finding"),
        ]
    )
    assert crit_spec is not None
    assert crit_spec[0] == "#DC2626"
    assert "Health Alert:" in crit_spec[2] and "(+1 more)" in crit_spec[2]

    warn_spec = format_health_banner_spec(
        [RunHealthFinding(severity="warning", code="overfit", message="Overfit")]
    )
    assert warn_spec is not None and warn_spec[0] == "#EA580C"
    assert warn_spec[2].startswith("Health Warning:")

    info_spec = format_health_banner_spec(
        [RunHealthFinding(severity="info", code="plateau", message="Plateau detected")]
    )
    assert info_spec is not None and info_spec[2].startswith("Training Insight:")

    # Progress & badges & run info helpers.
    disc = DiscoveredRun(
        run_dir=run_dir,
        display_name="smoke_run",
        task="yolo",
        model="yolo11n",
        status="running",
        metadata=RunMetadata(
            alias="exp-1", tags=("baseline", "v2"), starred=True, notes="ok"
        ),
        hparams={"epochs": 10},
        metrics={"train_loss": MetricSeries("train_loss", (1, 2), (1.1, 0.75))},
    )
    st = TrainingRunState(
        run_dir=run_dir,
        task="yolo",
        model="yolo11n",
        status="running",
        started_at=time.time(),
        last_epoch=2,
        total_epochs=10,
        results_csv=run_dir / "results.csv",
        tensorboard_dir=run_dir,
        has_projector=True,
        checkpoints=(run_dir / "weights" / "best.pt",),
        discovered=disc,
    )
    assert format_progress_state(st) == (True, 0, 10, 2, "Epoch 2/10")
    assert format_progress_state(
        TrainingRunState(
            run_dir=run_dir, task="t", model="m", status="running", started_at=1.0
        )
    ) == (True, 0, 0, None, "Running…")
    assert "CSV" in collect_signal_badges(st, disc.metadata)
    assert "#baseline #v2" in collect_signal_badges(st, disc.metadata)
    assert "Projector" in collect_artifact_badges(st)
    assert "1 ckpt" in collect_artifact_badges(st)
    info_text = "\n".join(format_run_info_lines(st))
    assert "Alias   : exp-1" in info_text
    assert "epochs: 10" in info_text

    # _DashboardExportWorker direct success & failure signals.
    ok_res: list[tuple[int, object]] = []
    ew_ok = _DashboardExportWorker(7, lambda: "exported")
    ew_ok.succeeded.connect(lambda g, r: ok_res.append((g, r)))
    ew_ok.run()
    assert ok_res == [(7, "exported")]

    fail_res: list[tuple[int, str]] = []
    ew_fail = _DashboardExportWorker(
        8, lambda: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    ew_fail.failed.connect(lambda g, e: fail_res.append((g, e)))
    ew_fail.run()
    assert fail_res == [(8, "boom")]

    # TrainingDashboardDialog + TrainingDashboardWidget headless smoke test.
    dlg = TrainingDashboardDialog()
    try:
        dash = dlg.dashboard
        assert isinstance(dash, TrainingDashboardWidget)
        assert dash.active_table.rowCount() == 1
        assert dash.runs_list.count() == 1

        # Tab navigation across top-level & inspector sub-tabs.
        dlg.select_tab("log")
        assert dash.details_tabs.currentWidget() is dash.log_tab
        dash.log_filter_edit.setText("mAP")
        assert "mAP=0.68" in dash.log_view.toPlainText()
        assert "Epoch 1/10" not in dash.log_view.toPlainText()
        dash.follow_log_checkbox.setChecked(False)
        assert dash._follow_log is False

        dlg.select_tab("runs")
        assert dash.tabs.currentWidget() is dash.runs_tab
        dlg.select_tab("monitor")
        assert dash.tabs.currentWidget() is dash.active_tab

        # Double-connect guard on register_training_manager.
        class _FakeMgr(QtCore.QObject):
            training_started = QtCore.Signal(object)
            training_finished = QtCore.Signal(object)

        mgr = _FakeMgr()
        seen: list[object] = []
        monkeypatch.setattr(dash, "_on_training_started", seen.append)
        dash.register_training_manager(mgr)
        dash.register_training_manager(mgr)
        mgr.training_started.emit({"task": "yolo"})
        qapp.processEvents()
        assert len(seen) == 1

        # Monkeypatch seam on training_dashboard.export_runs_comparison_csv is honored.
        csv_calls: list[Path] = []
        out_csv = tmp_path / "cmp.csv"
        monkeypatch.setattr(
            QtWidgets.QFileDialog,
            "getSaveFileName",
            lambda *_a, **_kw: (str(out_csv), "CSV Files (*.csv)"),
        )
        monkeypatch.setattr(
            QtWidgets.QMessageBox, "information", lambda *_a, **_kw: None
        )
        monkeypatch.setattr(
            td_mod,
            "export_runs_comparison_csv",
            lambda _runs, path: (csv_calls.append(Path(path)), Path(path))[1],
        )
        dash._export_comparison_csv()
        assert csv_calls == [out_csv]

        # Background export thread stays unparented and cancels cleanly.
        started_ev = threading.Event()
        release_ev = threading.Event()

        def _slow_job() -> str:
            started_ev.set()
            release_ev.wait(timeout=3.0)
            return "ok"

        assert dash._start_background_export(
            label="Exporting",
            error_title="Err",
            fn=_slow_job,
            on_success=lambda _r: None,
        )
        assert started_ev.wait(timeout=2.0)
        thread = dash._export_thread
        assert thread is not None and thread.parent() is None
        dash._cancel_export_worker()
        release_ev.set()
        assert _pump_until(qapp, lambda: _is_thread_done(thread))

        # Cleanup logs DEBUG rather than silently swallowing tb_embed.cleanup errors.
        monkeypatch.setattr(
            dash.tb_embed,
            "cleanup",
            lambda: (_ for _ in ()).throw(RuntimeError("tb stop error")),
        )
        prev_prop = annolid_logger.propagate
        annolid_logger.propagate = True
        try:
            with caplog.at_level(logging.DEBUG, logger="annolid"):
                dash.cleanup()
        finally:
            annolid_logger.propagate = prev_prop
        assert any(
            "Failed cleaning up embedded TensorBoard widget" in rec.getMessage()
            for rec in caplog.records
        )
    finally:
        dlg.close()
        dlg.deleteLater()
