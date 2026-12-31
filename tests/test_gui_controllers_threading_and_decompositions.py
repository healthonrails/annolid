"""Tests for GUI controller QThread lifecycle, canvas enrichment, frame playback, DINO patch service, and decomposed workflow helpers."""

from __future__ import annotations
import asyncio
import json
from pathlib import Path
from PIL import Image
import pytest


def test_extracted_workflow_controllers_exports_and_partial_hosts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Wave 3 extracted controllers' lazy exports, AST hygiene, and partial-host safety."""
    import ast
    from types import SimpleNamespace

    from qtpy import QtWidgets

    from annolid.gui import controllers as gui_controllers
    from annolid.gui.controllers.boris_sync_controller import BorisSyncController
    from annolid.gui.controllers.brain3d_reconstruction_controller import (
        Brain3dReconstructionController,
    )
    from annolid.gui.controllers.label_visibility_list_controller import (
        LabelVisibilityListController,
    )
    from annolid.gui.controllers.simulation_viewer_controller import (
        SimulationViewerController,
    )

    repo_root = Path(__file__).resolve().parents[1]
    assert list(gui_controllers.__all__) == sorted(gui_controllers.__all__)
    expected = {
        "BorisSyncController": BorisSyncController,
        "Brain3dReconstructionController": Brain3dReconstructionController,
        "LabelVisibilityListController": LabelVisibilityListController,
        "SimulationViewerController": SimulationViewerController,
    }
    for name, cls in expected.items():
        assert name in gui_controllers.__all__
        assert getattr(gui_controllers, name) is cls

    # Zero forbidden eager top-level imports in extracted Wave 3 controllers
    ctrl_files = (
        "boris_sync_controller.py",
        "brain3d_reconstruction_controller.py",
        "label_visibility_list_controller.py",
        "simulation_viewer_controller.py",
    )
    for fname in ctrl_files:
        tree = ast.parse(
            (repo_root / "annolid" / "gui" / "controllers" / fname).read_text(
                encoding="utf-8"
            )
        )
        for stmt in tree.body:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    assert alias.name.split(".")[0] not in {"pandas", "matplotlib"}
                    assert not alias.name.startswith("annolid.core.agent")
            elif isinstance(stmt, ast.ImportFrom) and stmt.module:
                assert stmt.module.split(".")[0] not in {"pandas", "matplotlib"}
                assert not stmt.module.startswith("annolid.core.agent")

    # Partial host safety across all 4 newly extracted controllers
    boris_host = SimpleNamespace(fps=30.0, num_frames=100, seekbar=object())
    boris_ctrl = BorisSyncController(boris_host)
    assert boris_ctrl._parent_widget() is None
    assert boris_ctrl._tr("BORIS") == "BORIS"
    assert boris_ctrl._estimate_time(15) == pytest.approx(0.5)
    boris_ctrl.jump_to_time_from_sync_widget(1.0)  # no _jump_to_frame_from_log

    brain_host = SimpleNamespace(otherData=None, threejs_manager=None)
    brain_ctrl = Brain3dReconstructionController(brain_host)
    assert brain_ctrl._parent_widget() is None
    assert brain_ctrl.open_mesh_preview() is False
    assert brain_ctrl.apply_current_coronal_edits() is False
    brain_ctrl.on_mesh_region_picked("CA1")
    assert getattr(brain_host, "_brain3d_pending_region_id") == "CA1"

    warnings_seen: list[tuple[object, str, str]] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        staticmethod(
            lambda parent, title, msg: warnings_seen.append((parent, title, msg))
        ),
    )
    sim_ctrl = SimulationViewerController(SimpleNamespace())
    assert sim_ctrl._parent_widget() is None
    sim_ctrl.start_live_flybody_behavior_example(
        behavior="walk_imitation", label="FlyBody Walk"
    )
    assert len(warnings_seen) == 1
    assert warnings_seen[0][0] is None
    assert warnings_seen[0][1] == "FlyBody Walk"

    label_host = SimpleNamespace(
        canvas=None,
        large_image_view=None,
        _pending_shape_visibility={1: ("s", True)},
        _shape_visibility_apply_pending=True,
    )
    label_ctrl = LabelVisibilityListController(label_host)
    assert label_ctrl.checked_file_paths() == []
    assert label_ctrl.nearest_checked_file_path(0) is None
    assert label_ctrl.try_open_pdf_from_file_list_path("manual.pdf") is False
    label_ctrl.cancel_pending_shape_visibility_apply()
    assert label_host._shape_visibility_apply_pending is False
    assert label_host._pending_shape_visibility == {}


def test_decomposed_gui_workflow_helpers_invariants_and_behavior(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Step 4 function decompositions stay concise and preserve full runtime behavior."""
    import ast

    monkeypatch.setenv("HOME", str(tmp_path))

    from annolid.core.agent.tools.function_registry import FunctionToolRegistry
    from annolid.core.agent.tools.nanobot import register_nanobot_style_tools
    from annolid.postprocessing.body_part_ethogram import analyze_body_part_ethogram
    from annolid.segmentation.dino_kpseg.cli import build_arg_parser

    repo_root = Path(__file__).resolve().parents[1]
    max_lines = {
        (
            "annolid/gui/widgets/advanced_parameters_dialog.py",
            "_build_tracker_tab",
        ): 80,
        ("annolid/segmentation/dino_kpseg/cli.py", "build_arg_parser"): 40,
        (
            "annolid/postprocessing/body_part_ethogram.py",
            "analyze_body_part_ethogram",
        ): 100,
        (
            "annolid/core/agent/tools/nanobot.py",
            "register_nanobot_style_tools",
        ): 140,
    }
    for (rel_path, fn_name), limit in max_lines.items():
        tree = ast.parse((repo_root / rel_path).read_text(encoding="utf-8"))
        matched = [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == fn_name
        ]
        assert len(matched) == 1
        span = (matched[0].end_lineno or 0) - matched[0].lineno + 1
        assert span <= limit, f"{rel_path}::{fn_name} grew to {span} lines (> {limit})"

    # 1. dino_kpseg CLI parser flags and defaults
    parser = build_arg_parser()
    args = parser.parse_args(
        ["--data", "dataset.yaml", "--no-balanced-bce", "--batch", "8"]
    )
    assert args.data == "dataset.yaml"
    assert args.balanced_bce is False
    assert args.cos_lr is True
    assert args.batch == 8
    assert isinstance(args.head_type, str)

    # 2. body_part_ethogram multi-stage pipeline on synthetic 2-mouse sequence
    frames = []
    for fnum in range(4):
        frames.append(
            (
                fnum,
                {
                    "shapes": [
                        {
                            "label": "mouse1",
                            "shape_type": "polygon",
                            "points": [
                                [10.0, 20.0],
                                [60.0, 20.0],
                                [60.0, 50.0],
                                [10.0, 50.0],
                            ],
                        },
                        {
                            "label": "mouse1_head",
                            "shape_type": "polygon",
                            "shape_category": "body_part",
                            "parent_instance": "mouse1",
                            "part_name": "head",
                            "points": [
                                [45.0, 22.0],
                                [60.0, 22.0],
                                [60.0, 48.0],
                                [45.0, 48.0],
                            ],
                        },
                        {
                            "label": "mouse1_torso",
                            "shape_type": "polygon",
                            "shape_category": "body_part",
                            "parent_instance": "mouse1",
                            "part_name": "torso",
                            "points": [
                                [20.0, 22.0],
                                [44.0, 22.0],
                                [44.0, 48.0],
                                [20.0, 48.0],
                            ],
                        },
                        {
                            "label": "mouse1_tail",
                            "shape_type": "polygon",
                            "shape_category": "body_part",
                            "parent_instance": "mouse1",
                            "part_name": "tail",
                            "points": [
                                [10.0, 32.0],
                                [19.0, 32.0],
                                [19.0, 38.0],
                                [10.0, 38.0],
                            ],
                        },
                        {
                            "label": "mouse2",
                            "shape_type": "polygon",
                            "points": [
                                [61.0, 20.0],
                                [111.0, 20.0],
                                [111.0, 50.0],
                                [61.0, 50.0],
                            ],
                        },
                        {
                            "label": "mouse2_head",
                            "shape_type": "polygon",
                            "shape_category": "body_part",
                            "parent_instance": "mouse2",
                            "part_name": "head",
                            "points": [
                                [61.0, 22.0],
                                [76.0, 22.0],
                                [76.0, 48.0],
                                [61.0, 48.0],
                            ],
                        },
                        {
                            "label": "mouse2_torso",
                            "shape_type": "polygon",
                            "shape_category": "body_part",
                            "parent_instance": "mouse2",
                            "part_name": "torso",
                            "points": [
                                [77.0, 22.0],
                                [101.0, 22.0],
                                [101.0, 48.0],
                                [77.0, 48.0],
                            ],
                        },
                    ]
                },
            )
        )
    report = analyze_body_part_ethogram(
        frames, fps=30.0, contact_margin_px=6.0, min_bout_frames=2
    )
    assert len(report.kinematics_df) == 8
    assert set(report.kinematics_df["instance_name"]) == {"mouse1", "mouse2"}
    assert "posture_state" in report.kinematics_df.columns
    assert not report.contacts_df.empty
    assert len(report.bouts) >= 1

    # 3. nanobot tool registration respects ignored_tools and registers core domains
    registry = FunctionToolRegistry()
    asyncio.run(
        register_nanobot_style_tools(
            registry,
            allowed_dir=tmp_path,
            ignored_tools=["web_search"],
        )
    )
    registered = set(registry.tool_names)
    assert {"read_file", "write_file", "list_dir", "video_info"}.issubset(registered)
    assert "web_search" not in registered


def test_gui_controller_workflow_edge_cases(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify Wave 3 residual-risk fixes across simulation, Brain 3D, BORIS, label-list, time-budget, and CSV controllers."""
    from types import SimpleNamespace

    from qtpy import QtCore, QtWidgets

    from annolid.behavior.boris_io import (
        BorisObservation,
        write_boris_project,
    )
    from annolid.domain import default_behavior_spec
    from annolid.gui.controllers import simulation_viewer_controller as sim_mod
    from annolid.gui.controllers.behavior_time_budget_controller import (
        BehaviorTimeBudgetController,
    )
    from annolid.gui.controllers.boris_sync_controller import BorisSyncController
    from annolid.gui.controllers.brain3d_reconstruction_controller import (
        Brain3dReconstructionController,
    )
    from annolid.gui.controllers.csv_conversion_controller import (
        CsvConversionController,
    )
    from annolid.gui.controllers.label_visibility_list_controller import (
        LabelVisibilityListController,
    )
    from annolid.gui.controllers.simulation_viewer_controller import (
        SimulationViewerController,
    )

    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert _app is not None

    # 1. SimulationViewerController: cancel/timeout/re-entry/stop must not double-fire failure dialogs
    class _FakeSignal:
        def __init__(self) -> None:
            self._slots: list[object] = []

        def connect(self, fn) -> None:
            self._slots.append(fn)

        def disconnect(self) -> None:
            self._slots.clear()

        def emit(self, *args) -> None:
            for fn in list(self._slots):
                fn(*args)

    created_procs: list[object] = []
    created_timers: list[object] = []
    created_progress: list[object] = []

    class _FakeProcess:
        def __init__(self, _parent=None) -> None:
            self.finished = _FakeSignal()
            self._state = QtCore.QProcess.NotRunning
            self.killed = False
            self.deleted = False
            created_procs.append(self)

        def setWorkingDirectory(self, _d) -> None:
            return None

        def setProgram(self, _p) -> None:
            return None

        def setArguments(self, _a) -> None:
            return None

        def setProcessChannelMode(self, _m) -> None:
            return None

        def setStandardOutputFile(self, _f) -> None:
            return None

        def start(self) -> None:
            self._state = QtCore.QProcess.Running

        def state(self):
            return self._state

        def kill(self) -> None:
            self.killed = True
            self._state = QtCore.QProcess.NotRunning

        def deleteLater(self) -> None:
            self.deleted = True

    class _FakeTimer:
        def __init__(self, _parent=None) -> None:
            self.timeout = _FakeSignal()
            self.stopped = False
            created_timers.append(self)

        def setSingleShot(self, _flag: bool) -> None:
            return None

        def start(self, _ms: int) -> None:
            return None

        def stop(self) -> None:
            self.stopped = True

        def deleteLater(self) -> None:
            return None

    class _FakeProgress:
        def __init__(self, *_args, **_kwargs) -> None:
            self.canceled = _FakeSignal()
            self.closed = False
            self.deleted = False
            created_progress.append(self)

        def setWindowTitle(self, _t) -> None:
            return None

        def setCancelButton(self, _b) -> None:
            return None

        def setMinimumDuration(self, _d) -> None:
            return None

        def setWindowModality(self, _m) -> None:
            return None

        def setLabelText(self, _t) -> None:
            return None

        def setCancelButtonText(self, _t) -> None:
            return None

        def setAutoClose(self, _b) -> None:
            return None

        def setAutoReset(self, _b) -> None:
            return None

        def show(self) -> None:
            return None

        def close(self) -> None:
            self.closed = True

        def deleteLater(self) -> None:
            self.deleted = True

    warnings_seen: list[tuple[object, str, str]] = []
    fallbacks_seen: list[object] = []
    orig_qprocess = QtCore.QProcess
    _FakeProcess.NotRunning = orig_qprocess.NotRunning
    _FakeProcess.Running = orig_qprocess.Running
    _FakeProcess.MergedChannels = orig_qprocess.MergedChannels
    _FakeProcess.NormalExit = orig_qprocess.NormalExit
    _FakeProcess.CrashExit = orig_qprocess.CrashExit
    monkeypatch.setattr(sim_mod.QtCore, "QProcess", _FakeProcess)
    monkeypatch.setattr(sim_mod.QtCore, "QTimer", _FakeTimer)
    monkeypatch.setattr(sim_mod.QtWidgets, "QProgressDialog", _FakeProgress)
    monkeypatch.setattr(
        sim_mod.QtWidgets.QMessageBox,
        "warning",
        staticmethod(lambda p, t, m: warnings_seen.append((p, t, m))),
    )

    sim_host = SimpleNamespace()
    sim_ctrl = SimulationViewerController(sim_host)
    dummy_mgr = SimpleNamespace(
        show_simulation_in_viewer=lambda path: fallbacks_seen.append(path),
        update_simulation_in_viewer=lambda path, title="": None,
    )

    def _launch() -> bool:
        return sim_ctrl.start_live_flybody_process(
            dummy_mgr,
            behavior="walk_imitation",
            label="FlyBody Walk",
            is_recent_payload_fn=lambda *a, **k: False,
            pick_runtime_fn=lambda: (tmp_path / "python", {}),
            generate_example_fn=lambda name, out_dir: str(out_dir / f"{name}.json"),
            prepare_payload_fn=lambda path, base_dir: str(path),
            read_log_tail_fn=lambda _p: "boom",
        )

    # 1a. Cancel followed by CrashExit finished must not emit any failure warning
    assert _launch() is True
    p0, pr0 = created_procs[-1], created_progress[-1]
    pr0.canceled.emit()
    p0.finished.emit(9, _FakeProcess.CrashExit)
    assert p0.killed is True
    assert pr0.deleted is True
    assert warnings_seen == []
    assert fallbacks_seen == []

    # 1b. Timeout followed by CrashExit finished must warn exactly once
    assert _launch() is True
    p1, t1 = created_procs[-1], created_timers[-1]
    t1.timeout.emit()
    p1.finished.emit(9, _FakeProcess.CrashExit)
    assert len(warnings_seen) == 1
    assert len(fallbacks_seen) == 1

    # 1c. Re-entry kills prior process without letting its stale finished clobber new one
    warnings_seen.clear()
    assert _launch() is True
    first_proc = created_procs[-1]
    assert _launch() is True
    second_proc = created_procs[-1]
    assert first_proc.killed is True
    first_proc.finished.emit(9, _FakeProcess.CrashExit)
    assert sim_host._flybody_live_process is second_proc
    assert warnings_seen == []

    # 1d. Explicit stop followed by CrashExit finished emits no failure warning
    sim_ctrl.stop_live_flybody_example()
    second_proc.finished.emit(9, _FakeProcess.CrashExit)
    assert second_proc.killed is True
    assert sim_host._flybody_live_process is None
    assert warnings_seen == []

    # 2. Brain3dReconstructionController: plane_index=0 & radius=0, None config values, partial large-image host
    brain_host = SimpleNamespace(
        frame_number=5,
        _config={
            "brain3d_coronal_spacing": None,
            "brain3d_coronal_plane_count": None,
            "brain3d_point_count": None,
            "brain3d_interpolation_density": None,
            "brain3d_smoothing_longitudinal": None,
            "brain3d_smoothing_inplane": None,
            "brain3d_snapping_strength": None,
            "brain3d_snapping_max_distance": None,
        },
        _has_large_image_page_navigation=lambda: True,
        large_image_backend=SimpleNamespace(get_page_count=lambda: 2),
        canvas=SimpleNamespace(shapes=["shape_page0"]),
    )
    brain_ctrl = Brain3dReconstructionController(brain_host)
    fake_model = SimpleNamespace(
        metadata={
            "local_regeneration_requests": [{"plane_index": 0, "radius": 0}],
        }
    )
    assert brain_ctrl.target_planes_for_local_regeneration(fake_model) == {0}
    assert fake_model.metadata["local_regeneration_requests"] == []

    monkeypatch.setattr(
        QtWidgets.QDialog, "exec_", lambda self: QtWidgets.QDialog.Rejected
    )
    assert brain_ctrl.prompt_reconstruction_config() is None

    brain_host.frame_number = 0
    assert brain_ctrl.collect_sagittal_pages() == [
        {"page_index": 0, "shapes": ["shape_page0"]}
    ]

    # 3. BorisSyncController: missing behavior_controller on save and import
    info_seen: list[tuple[object, str, str]] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        staticmethod(lambda p, t, m: info_seen.append((p, t, m))),
    )
    boris_host = SimpleNamespace(behavior_controller=None)
    boris_ctrl = BorisSyncController(boris_host)
    boris_ctrl.save_timestamp_list()
    assert len(info_seen) == 1
    assert info_seen[0][0] is None

    boris_path = tmp_path / "sample.boris"
    write_boris_project(
        boris_path,
        default_behavior_spec(),
        observations=[BorisObservation(observation_id="obs1", events=())],
        project_name="Demo",
    )
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *a, **k: (str(boris_path), "BORIS Project (*.boris)")),
    )
    boris_ctrl.import_boris_dialog()
    assert getattr(boris_host, "project_schema", None) is not None

    # 4. LabelVisibilityListController: missing widgets & non-QWidget labelList double
    empty_label_host = SimpleNamespace()
    empty_label_ctrl = LabelVisibilityListController(empty_label_host)
    empty_label_ctrl.setup_label_list_connections()
    assert not getattr(empty_label_host, "_label_list_connections_setup", False)
    empty_label_ctrl.setup_file_list_connections()
    assert not getattr(empty_label_host, "_file_list_connections_setup", False)

    fake_label_list = SimpleNamespace(
        itemSelectionChanged=_FakeSignal(),
        itemDoubleClicked=_FakeSignal(),
        selectedItems=lambda: [],
    )
    partial_label_host = SimpleNamespace(labelList=fake_label_list)
    LabelVisibilityListController(partial_label_host).setup_label_list_connections()
    assert partial_label_host._label_list_connections_setup is True
    assert not hasattr(partial_label_host, "_label_list_shortcuts")

    # 5. BehaviorTimeBudgetController: _estimate_time fallback without _estimate_recording_time
    assert BehaviorTimeBudgetController(SimpleNamespace(fps=30.0))._estimate_time(
        30
    ) == pytest.approx(1.0)
    assert BehaviorTimeBudgetController(SimpleNamespace())._estimate_time(
        30
    ) == pytest.approx(30.0 / 29.97)

    # 6. CsvConversionController: null worker/thread guard
    CsvConversionController(SimpleNamespace()).connect_worker_signals()


def test_controller_qthread_lifecycle_and_gui_thread_delivery(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Enforce unparented anchored QThreads, zero silent except:pass in controllers, and GUI-thread delivery."""
    import ast
    import time
    from types import SimpleNamespace

    from qtpy import QtCore, QtWidgets

    from annolid.annotation import labelme2csv
    from annolid.gui.controllers.csv_conversion_controller import (
        CsvConversionController,
    )
    from annolid.gui.controllers.project_lifecycle_controller import (
        ProjectLifecycleController,
        _ProjectExportBridge,
    )

    repo_root = Path(__file__).resolve().parents[1]
    ctrl_dir = repo_root / "annolid" / "gui" / "controllers"
    violations: list[str] = []
    for path in sorted(ctrl_dir.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                if (
                    isinstance(func, ast.Attribute)
                    and func.attr == "QThread"
                    and (node.args or node.keywords)
                ):
                    violations.append(
                        f"{path.name}:{node.lineno} parented QThread(...) call"
                    )
                if (
                    isinstance(func, ast.Name)
                    and func.id == "QThread"
                    and (node.args or node.keywords)
                ):
                    violations.append(
                        f"{path.name}:{node.lineno} parented QThread(...) call"
                    )
            if isinstance(node, ast.ExceptHandler):
                if node.type is None:
                    violations.append(f"{path.name}:{node.lineno} bare except")
                elif len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                    violations.append(f"{path.name}:{node.lineno} silent except: pass")
    assert violations == []

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    def _pump_until(pred, timeout_s: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            app.processEvents()
            if pred():
                return True
            time.sleep(0.01)
        app.processEvents()
        return bool(pred())

    # 1. _ProjectExportBridge.deactivate() blocks subsequent slot dispatch
    seen_bridge: list[tuple[str, object]] = []
    bridge = _ProjectExportBridge(
        on_progress=lambda d, t, lbl: seen_bridge.append(("p", (d, t, lbl))),
        on_finished=lambda ok, msg: seen_bridge.append(("f", (ok, msg))),
    )
    bridge.handle_progress(1, 2, "a")
    bridge.deactivate()
    bridge.handle_progress(2, 2, "b")
    bridge.handle_finished(True, "done")
    assert seen_bridge == [("p", (1, 2, "a"))]

    # 2. ProjectLifecycleController creates an unparented QThread and cleans up cleanly
    project_dir = tmp_path / "proj"
    project_dir.mkdir()
    (project_dir / "project.annolid.json").write_text('{"name":"P"}', encoding="utf-8")
    out_zip = tmp_path / "bundle.zip"
    owner_widget = QtWidgets.QWidget()
    proj_controller = SimpleNamespace(
        is_project_loaded=lambda: True,
        get_project_info=lambda: {"name": "P", "directories": {}},
        get_current_project_path=lambda: project_dir,
    )
    export_host = SimpleNamespace(
        project_controller=proj_controller,
        _refresh_project_hub=lambda context="": None,
    )
    lifecycle_ctrl = ProjectLifecycleController(export_host)
    monkeypatch.setattr(lifecycle_ctrl, "_parent_widget", lambda: owner_widget)
    monkeypatch.setattr(lifecycle_ctrl, "_parent_qobject", lambda: owner_widget)
    assert lifecycle_ctrl.export_current_project(target_path=out_zip) is True
    export_thread = getattr(export_host, "_project_export_thread", None)
    assert export_thread is None or export_thread.parent() is None
    assert _pump_until(
        lambda: getattr(export_host, "_project_export_thread", None) is None
        and out_zip.is_file()
    )
    assert getattr(export_host, "_project_export_worker", None) is None
    assert getattr(export_host, "_project_export_bridge", None) is None
    owner_widget.close()

    # 3. CsvConversionController delivers finished callback strictly on the GUI thread with unparented QThread
    json_dir = tmp_path / "preds"
    json_dir.mkdir()
    csv_out = tmp_path / "preds_tracking.csv"
    finished_threads: list[tuple[bool, object]] = []

    def _fake_convert(json_folder, csv_file, **_kwargs):
        Path(csv_file).write_text("frame\n0\n", encoding="utf-8")
        return str(csv_file)

    monkeypatch.setattr(labelme2csv, "convert_json_to_csv", _fake_convert)
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        staticmethod(lambda *_a, **_k: None),
    )

    csv_host = SimpleNamespace(fps=30.0)
    csv_ctrl = CsvConversionController(csv_host)

    orig_finish = csv_ctrl.on_csv_conversion_finished

    def _recording_finish(result=None) -> None:
        finished_threads.append(
            (QtCore.QThread.currentThread() == app.thread(), result)
        )
        orig_finish(result)

    csv_host._on_csv_conversion_finished = _recording_finish
    csv_ctrl.start_csv_conversion(json_dir, csv_out, include_tracked_output=False)
    started_thread = getattr(csv_host, "csv_thread", None)
    assert isinstance(started_thread, QtCore.QThread)
    assert started_thread.parent() is None
    assert _pump_until(
        lambda: len(finished_threads) == 1
        and getattr(csv_host, "csv_thread", None) is None
    )
    assert finished_threads == [(True, str(csv_out))]
    assert getattr(csv_host, "csv_worker", None) is None
    assert getattr(csv_host, "_csv_bridge", None) is None


def test_export_and_monitor_controllers_exports_and_partial_hosts() -> None:
    """Verify Wave 4 controller lazy exports, sorted __all__, import hygiene, and partial-host safety."""
    import ast
    import importlib
    from types import SimpleNamespace

    from qtpy import QtWidgets

    from annolid.gui import controllers as controllers_pkg
    from annolid.gui.controllers import (
        ExportWorkflowController,
        PredictionFolderMonitorController,
        RasterLayerController,
        TrainingLauncherController,
    )
    from annolid.gui.controllers.export_workflow_controller import (
        _Glitter2ExportBridge,
        _QualityControlExportBridge,
    )
    from annolid.gui.mixins.prediction_progress_mixin import PredictionProgressMixin
    from annolid.gui.mixins.raster_layer_mixin import RasterLayerMixin
    from annolid.gui.mixins.training_workflow_mixin import TrainingWorkflowMixin
    from annolid.gui.mixins.workflow_actions_mixin import WorkflowActionsMixin

    repo_root = Path(__file__).resolve().parents[1]
    assert list(controllers_pkg.__all__) == sorted(controllers_pkg.__all__)
    for expected_name in (
        "ExportWorkflowController",
        "PredictionFolderMonitorController",
        "RasterLayerController",
        "TrainingLauncherController",
    ):
        assert expected_name in controllers_pkg.__all__

    forbidden_top_level = {"pandas", "matplotlib", "torch", "annolid.core.agent"}
    controller_modules = [
        "annolid.gui.controllers.export_workflow_controller",
        "annolid.gui.controllers.training_launcher_controller",
        "annolid.gui.controllers.prediction_folder_monitor_controller",
        "annolid.gui.controllers.raster_layer_controller",
    ]
    for mod_name in controller_modules:
        mod = importlib.import_module(mod_name)
        mod_path = Path(mod.__file__)
        tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
        all_names = None
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "__all__":
                        all_names = [elt.value for elt in node.value.elts]
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_top_level, mod_name
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_top_level, mod_name
                assert not node.module.startswith("annolid.core.agent"), mod_name
        assert all_names is not None and all_names == sorted(all_names), mod_name
        assert list(mod.__all__) == all_names

    # Verify mixin properties resolve to the right controller instances
    class _ExportHost(WorkflowActionsMixin):
        pass

    class _TrainHost(TrainingWorkflowMixin):
        pass

    class _PredHost(PredictionProgressMixin):
        pass

    class _RasterHost(RasterLayerMixin):
        pass

    assert isinstance(
        _ExportHost().export_workflow_controller, ExportWorkflowController
    )
    assert isinstance(
        _TrainHost().training_launcher_controller, TrainingLauncherController
    )
    assert isinstance(
        _PredHost().prediction_folder_monitor_controller,
        PredictionFolderMonitorController,
    )
    assert isinstance(_RasterHost().raster_layer_controller, RasterLayerController)

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    # ExportWorkflowController bridges suppress callbacks after deactivate()
    qc_seen: list[tuple[object, ...]] = []
    qc_bridge = _QualityControlExportBridge(
        on_progress=lambda p, lbl: qc_seen.append(("p", p, lbl)),
        on_finished=lambda c, canc, err: qc_seen.append(("f", c, canc, err)),
    )
    qc_bridge.handle_progress(10, "frame_0.json")
    qc_bridge.deactivate()
    qc_bridge.handle_progress(20, "frame_1.json")
    qc_bridge.handle_finished(1, False, "")
    assert qc_seen == [("p", 10, "frame_0.json")]

    g2_seen: list[tuple[object, ...]] = []
    g2_bridge = _Glitter2ExportBridge(
        on_progress=lambda d, t, msg: g2_seen.append(("p", d, t, msg)),
        on_finished=lambda res, err: g2_seen.append(("f", res, err)),
    )
    g2_bridge.handle_progress(1, 5, "ok")
    g2_bridge.deactivate()
    g2_bridge.handle_progress(2, 5, "ignored")
    g2_bridge.handle_finished({"ok": True}, "")
    assert g2_seen == [("p", 1, 5, "ok")]

    # TrainingLauncherController partial host helpers
    train_ctrl = TrainingLauncherController(SimpleNamespace())
    assert train_ctrl._parent_widget() is None
    assert train_ctrl._tr("hello") == "hello"

    # PredictionFolderMonitorController partial host safety
    pred_host = SimpleNamespace(
        stop_prediction_flag=True,
        _prediction_progress_bar=None,
        _prediction_watcher=None,
        _prediction_watcher_timer=None,
        _prediction_store_watcher_timer=None,
        _prediction_folder_dir=None,
    )
    pred_ctrl = PredictionFolderMonitorController(pred_host)
    pred_ctrl.stop_prediction_folder_watcher()
    pred_ctrl.finalize_prediction_progress("done")
    assert pred_host.stop_prediction_flag is False

    # RasterLayerController partial host safety
    raster_ctrl = RasterLayerController(SimpleNamespace())
    assert raster_ctrl._get_records() == []
    assert raster_ctrl.remove_layer("nonexistent") is False
    assert raster_ctrl.rename_layer("nonexistent", "Renamed") is False
    assert raster_ctrl.translate_layer("nonexistent", 5.0, -3.0) is False
    assert (repo_root / "annolid" / "gui" / "controllers" / "__init__.py").is_file()


def test_decomposed_tracking_and_dialog_helpers_behavior(
    tmp_path: Path,
) -> None:
    """Verify Step 5 decomposed monolithic functions stay concise and preserve exact behavior."""
    import ast
    from types import SimpleNamespace

    import cv2
    import numpy as np
    from qtpy import QtGui, QtWidgets

    from annolid.annotation import labelme2coco
    from annolid.gui.widgets.canvas_context_menu import build_canvas_context_menu
    from annolid.segmentation.body_parts_pose import estimate_body_frame_pose
    from annolid.sim2real.analyzer import analyze_example_videos

    repo_root = Path(__file__).resolve().parents[1]
    caps = {
        ("annolid/sim2real/analyzer.py", "analyze_example_videos"): 230,
        ("annolid/segmentation/body_parts_pose.py", "estimate_body_frame_pose"): 220,
        ("annolid/gui/widgets/canvas_context_menu.py", "build_canvas_context_menu"): 40,
        ("annolid/annotation/labelme2coco.py", "convert"): 230,
    }
    for (rel_path, fn_name), max_lines in caps.items():
        tree = ast.parse((repo_root / rel_path).read_text(encoding="utf-8"))
        fn_nodes = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == fn_name
        ]
        assert len(fn_nodes) == 1, f"Missing {rel_path}::{fn_name}"
        loc = fn_nodes[0].end_lineno - fn_nodes[0].lineno + 1
        assert loc <= max_lines, (
            f"{rel_path}::{fn_name} grew to {loc} > {max_lines} LOC"
        )

    # 1. estimate_body_frame_pose on empty + elongated keypoint-oriented mask
    empty_pose = estimate_body_frame_pose(np.zeros((24, 32), dtype=bool))
    assert empty_pose.axial_vec == (1.0, 0.0)

    mask = np.zeros((48, 80), dtype=bool)
    mask[18:30, 12:68] = True
    pose = estimate_body_frame_pose(
        mask,
        keypoints_work={"nose": (64.0, 24.0), "tail_base": (16.0, 24.0)},
    )
    assert pose.axial_vec[0] > 0.95
    assert abs(pose.axial_vec[1]) < 0.2
    assert pose.aspect_ratio > 2.0
    assert np.isfinite(pose.u_map).all() and np.isfinite(pose.v_map).all()

    # 2. build_canvas_context_menu on lightweight stub canvas/window
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None
    canvas_widget = QtWidgets.QWidget()
    canvas_widget.selectedShapes = []
    canvas_widget.selectedShapesCopy = []
    canvas_widget._icon = lambda _name: QtGui.QIcon()
    canvas_widget._ensure_action_icon = lambda *_a, **_kw: None
    canvas_widget.cancelCurrentDrawing = lambda **_kw: None
    canvas_widget.isNegativeFrame = lambda: False

    edit_act = QtWidgets.QAction("Edit Polygons", canvas_widget)
    poly_act = QtWidgets.QAction("Create Polygons", canvas_widget)
    stub_window = SimpleNamespace(
        actions=SimpleNamespace(editMode=edit_act, createMode=poly_act),
        reset_sam3_session=lambda: None,
        toggleNegativeFrame=lambda: None,
    )
    menu = build_canvas_context_menu(canvas_widget, stub_window)
    action_texts = [a.text() for a in menu.actions() if not a.isSeparator()]
    assert "Edit Polygons" in action_texts
    assert "Create Polygons" in action_texts
    assert "Reset SAM3 Session" in action_texts
    assert "Mark as Negative (Background) Frame" in action_texts
    canvas_widget.close()

    # 3. labelme2coco.convert in both segmentation and keypoints modes
    in_dir = tmp_path / "lm_in"
    in_dir.mkdir()
    for idx in range(2):
        img_name = f"frame_{idx:03d}.png"
        Image.fromarray(np.full((40, 50, 3), 120 + idx * 10, dtype=np.uint8)).save(
            in_dir / img_name
        )
        payload = {
            "version": "5.0.1",
            "flags": {},
            "imagePath": img_name,
            "imageData": None,
            "imageHeight": 40,
            "imageWidth": 50,
            "shapes": [
                {
                    "label": "mouse_1",
                    "group_id": 1,
                    "shape_type": "polygon",
                    "points": [[8.0, 8.0], [30.0, 8.0], [30.0, 28.0], [8.0, 28.0]],
                    "flags": {},
                },
                {
                    "label": "nose",
                    "group_id": 1,
                    "shape_type": "point",
                    "points": [[28.0, 18.0]],
                    "flags": {},
                },
                {
                    "label": "tail_base",
                    "group_id": 1,
                    "shape_type": "point",
                    "points": [[10.0, 18.0]],
                    "flags": {},
                },
            ],
        }
        (in_dir / f"frame_{idx:03d}.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    seg_out = tmp_path / "coco_seg"
    seg_events = list(
        labelme2coco.convert(
            str(in_dir), str(seg_out), labels_file=None, output_mode="segmentation"
        )
    )
    assert seg_events and seg_events[-1][0] == 100
    assert (seg_out / "train" / "annotations.json").is_file()
    assert (seg_out / "valid" / "annotations.json").is_file()
    assert (seg_out / "data.yaml").is_file()

    kp_out = tmp_path / "coco_kp"
    kp_events = list(
        labelme2coco.convert(
            str(in_dir), str(kp_out), labels_file=None, output_mode="keypoints"
        )
    )
    assert kp_events and kp_events[-1][0] == 100
    kp_train = json.loads(
        (kp_out / "train" / "annotations.json").read_text(encoding="utf-8")
    )
    assert kp_train["categories"][0]["keypoints"] == ["nose", "tail_base"]

    # 4. analyze_example_videos on a synthetic mouse image directory
    frames_dir = tmp_path / "mouse_arena_frames"
    frames_dir.mkdir()
    for i in range(4):
        img = np.full((64, 80, 3), 180, dtype=np.uint8)
        cv2.circle(img, (20 + i * 10, 32), 7, (30, 30, 30), -1)
        cv2.imwrite(str(frames_dir / f"f_{i:03d}.png"), img)
    analysis_out = tmp_path / "analysis_out"
    profile = analyze_example_videos(
        [frames_dir],
        species_hint="mouse",
        output_dir=analysis_out,
        max_samples_per_video=4,
    )
    assert profile.species == "mouse"
    assert profile.sampled_frames == 4
    assert (analysis_out / "reference_background.png").is_file()
    assert (analysis_out / "example_samples.png").is_file()
    assert (analysis_out / "sampled_frames_manifest.json").is_file()


def test_dino_patch_service_and_progressing_dialog_thread_teardown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DinoPatchSimilarityService, DinoPCAMapService, and ProgressingWindow retire unparented QThreads cleanly."""
    import time

    from qtpy import QtCore, QtWidgets

    from annolid.gui import dino_patch_service as dps_mod
    from annolid.gui.widgets.progressing_dialog import ProgressingWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    def _pump_until(pred, timeout_s: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            app.processEvents()
            if pred():
                return True
            time.sleep(0.01)
        app.processEvents()
        return bool(pred())

    def _boom_extractor(*_a, **_kw):
        raise RuntimeError("synthetic extractor failure")

    monkeypatch.setattr(dps_mod, "_get_or_create_extractor", _boom_extractor)

    # 1. DinoPatchSimilarityService delivers error on GUI thread and clears thread refs
    patch_errors: list[tuple[bool, str]] = []
    patch_svc = dps_mod.DinoPatchSimilarityService()
    patch_svc.error.connect(
        lambda msg: patch_errors.append(
            (QtCore.QThread.currentThread() == app.thread(), str(msg))
        )
    )
    img = Image.new("RGB", (16, 16), (120, 130, 140))
    assert patch_svc.request(
        dps_mod.DinoPatchRequest(image=img, click_xy=(8, 8), model_name="fake-dino")
    )
    assert patch_svc._thread is None or patch_svc._thread.parent() is None
    assert _pump_until(lambda: len(patch_errors) == 1 and patch_svc._thread is None)
    assert patch_errors[0][0] is True
    assert "synthetic extractor failure" in patch_errors[0][1]
    patch_svc.close()

    # 2. DinoPCAMapService delivers error on GUI thread and clears thread refs
    pca_errors: list[tuple[bool, str]] = []
    pca_svc = dps_mod.DinoPCAMapService()
    pca_svc.error.connect(
        lambda msg: pca_errors.append(
            (QtCore.QThread.currentThread() == app.thread(), str(msg))
        )
    )
    assert pca_svc.request(dps_mod.DinoPCARequest(image=img, model_name="fake-dino"))
    assert pca_svc._thread is None or pca_svc._thread.parent() is None
    assert _pump_until(lambda: len(pca_errors) == 1 and pca_svc._thread is None)
    assert pca_errors[0][0] is True
    pca_svc.close()

    # 3. ProgressingWindow retires its unparented QThread cleanly on close
    dlg = ProgressingWindow(iter([(25, "step 1"), (100, "done")]))
    try:
        assert dlg.runner_thread is not None
        assert dlg.runner_thread.parent() is None
        dlg.close()
        assert dlg.runner_thread is None
        assert dlg.runner is None
    finally:
        dlg.stop_runner()
        dlg.deleteLater()


def test_canvas_enrichment_and_frame_playback_controllers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Wave 5 controllers (exports, AST, partial hosts) and decomposed pipeline functions."""
    import ast
    import importlib
    from types import SimpleNamespace

    import pandas as pd

    from annolid.behavior.qc import validate_behavior_events
    from annolid.core.agent.security_audit import run_agent_security_audit
    from annolid.gui import controllers as controllers_pkg
    from annolid.gui.controllers import (
        CanvasEnrichmentController,
        FramePlaybackController,
    )
    from annolid.gui.mixins.canvas_workflow_mixin import CanvasWorkflowMixin
    from annolid.gui.mixins.frame_playback_mixin import FramePlaybackMixin
    from annolid.postprocessing.kinematics_stats import analyze_kinematics

    assert list(controllers_pkg.__all__) == sorted(controllers_pkg.__all__)
    for expected_name in ("CanvasEnrichmentController", "FramePlaybackController"):
        assert expected_name in controllers_pkg.__all__

    forbidden_top_level = {"pandas", "matplotlib", "torch", "annolid.core.agent"}
    for mod_name in (
        "annolid.gui.controllers.canvas_enrichment_controller",
        "annolid.gui.controllers.frame_playback_controller",
    ):
        mod = importlib.import_module(mod_name)
        mod_path = Path(mod.__file__)
        tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
        all_names = None
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "__all__":
                        all_names = [elt.value for elt in node.value.elts]
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_top_level, mod_name
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_top_level, mod_name
                assert not node.module.startswith("annolid.core.agent"), mod_name
        assert all_names is not None and all_names == sorted(all_names), mod_name
        assert list(mod.__all__) == all_names

    # Mixin properties and partial-host safety
    class _CanvasHost(CanvasWorkflowMixin):
        pass

    class _PlaybackHost(FramePlaybackMixin):
        pass

    assert isinstance(
        _CanvasHost().canvas_enrichment_controller, CanvasEnrichmentController
    )
    assert isinstance(
        _PlaybackHost().frame_playback_controller, FramePlaybackController
    )

    bc_host = SimpleNamespace(
        video_file=str(tmp_path / "clip.mp4"),
        video_brightness_contrast_values={},
        settings=None,
    )
    canvas_ctrl = CanvasEnrichmentController(bc_host)
    assert canvas_ctrl.get_video_brightness_contrast_values() == (0, 0)
    canvas_ctrl.set_video_brightness_contrast_values(25, -15)
    assert canvas_ctrl.get_video_brightness_contrast_values() == (25, -15)

    pb_host = SimpleNamespace(
        frame_number=5,
        _last_rendered_token=(2, 10),
        frame_loader=SimpleNamespace(current_generation=2),
    )
    pb_ctrl = FramePlaybackController(pb_host)
    assert pb_ctrl.is_stale_frame_token((1, 99)) is True
    assert pb_ctrl.is_stale_frame_token((2, 9)) is True
    assert pb_ctrl.is_stale_frame_token((2, 11)) is False
    assert pb_ctrl.frame_image_path(5) == Path()
    pb_ctrl.on_frame_load_error(5, "decode glitch", generation=2, request_seq=12)

    # Decomposed behavior QC round-trip
    qc_report = validate_behavior_events(
        [
            {
                "Recording time": "0.0",
                "Subject": "m1",
                "Behavior": "groom",
                "Event": "start",
            },
            {
                "Recording time": "1.0",
                "Subject": "m1",
                "Behavior": "groom",
                "Event": "stop",
            },
            {
                "Recording time": "1.0",
                "Subject": "m1",
                "Behavior": "groom",
                "Event": "start",
            },
            {
                "Recording time": "2.5",
                "Subject": "m1",
                "Behavior": "groom",
                "Event": "stop",
            },
            {
                "Recording time": "3.0",
                "Subject": "m1",
                "Behavior": "rear",
                "Event": "stop",
            },
        ]
    )
    assert qc_report.valid_interval_count == 2
    assert any(issue.code == "orphan_state_end" for issue in qc_report.issues)

    # Decomposed kinematics analysis round-trip
    track_csv = tmp_path / "demo_tracking.csv"
    rows = []
    for f in range(10):
        rows.append(
            {
                "frame_number": f,
                "instance_name": "mouse_a",
                "cx": float(10 + f * 5),
                "cy": 20.0,
                "x1": float(5 + f * 5),
                "y1": 15.0,
                "x2": float(15 + f * 5),
                "y2": 25.0,
            }
        )
        rows.append(
            {
                "frame_number": f,
                "instance_name": "mouse_b",
                "cx": float(12 + f * 5),
                "cy": 22.0,
                "x1": float(7 + f * 5),
                "y1": 17.0,
                "x2": float(17 + f * 5),
                "y2": 27.0,
            }
        )
    pd.DataFrame(rows).to_csv(track_csv, index=False)
    kin = analyze_kinematics(track_csv, fps=10.0)
    assert len(kin.instances) == 2
    assert len(kin.pairwise) == 1
    assert kin.pairwise[0].close_contact_frames == 10

    # Decomposed agent security audit round-trip in isolated HOME
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg_dir = tmp_path / ".annolid" / "agent"
    cfg_dir.mkdir(parents=True)
    cfg_file = cfg_dir / "config.json"
    cfg_file.write_text("{}", encoding="utf-8")
    audit = run_agent_security_audit(config_path=cfg_file, fix=False)
    assert audit["status"] in {"ok", "warning"}
    assert "findings" in audit and "resolved_tool_policy" in audit


def test_canvas_and_playback_controller_edge_cases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Wave 5 residual-risk fixes across DINO services, ProgressingWindow, and Wave 4-5 controllers."""
    import time
    from types import SimpleNamespace

    import pandas as pd
    from qtpy import QtCore, QtGui, QtWidgets

    from annolid.gui import dino_patch_service as dps_mod
    from annolid.gui.controllers.canvas_enrichment_controller import (
        CanvasEnrichmentController,
    )
    from annolid.gui.controllers.dino import DinoController
    from annolid.gui.controllers.frame_playback_controller import (
        FramePlaybackController,
    )
    from annolid.gui.controllers.prediction_folder_monitor_controller import (
        PredictionFolderMonitorController,
    )
    from annolid.gui.mixins.lifecycle_mixin import LifecycleMixin
    from annolid.gui.widgets.progressing_dialog import ProgressingWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    def _pump_until(pred, timeout_s: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            app.processEvents()
            if pred():
                return True
            time.sleep(0.01)
        app.processEvents()
        return bool(pred())

    # 1. DINO services allow synchronous chained request() inside error callback
    #    without spurious is_busy() drops, and DinoController + LifecycleMixin close them.
    call_counter = {"n": 0}

    def _counting_boom(*_a, **_kw):
        call_counter["n"] += 1
        raise RuntimeError(f"boom-{call_counter['n']}")

    monkeypatch.setattr(dps_mod, "_get_or_create_extractor", _counting_boom)
    img = Image.new("RGB", (16, 16), (80, 90, 100))

    patch_svc = dps_mod.DinoPatchSimilarityService()
    patch_errors: list[str] = []
    patch_chain_accepted: list[bool] = []

    def _on_patch_err(msg: str) -> None:
        patch_errors.append(msg)
        if len(patch_errors) == 1:
            patch_chain_accepted.append(
                patch_svc.request(
                    dps_mod.DinoPatchRequest(
                        image=img, click_xy=(4, 4), model_name="fake-dino"
                    )
                )
            )

    patch_svc.error.connect(_on_patch_err)
    assert patch_svc.request(
        dps_mod.DinoPatchRequest(image=img, click_xy=(8, 8), model_name="fake-dino")
    )
    assert _pump_until(
        lambda: len(patch_errors) == 2
        and patch_svc._thread is None
        and not patch_svc.is_busy()
    )
    assert patch_chain_accepted == [True]
    patch_svc.close()

    pca_svc = dps_mod.DinoPCAMapService()
    pca_errors: list[str] = []
    pca_chain_accepted: list[bool] = []

    def _on_pca_err(msg: str) -> None:
        pca_errors.append(msg)
        if len(pca_errors) == 1:
            pca_chain_accepted.append(
                pca_svc.request(
                    dps_mod.DinoPCARequest(image=img, model_name="fake-dino")
                )
            )

    pca_svc.error.connect(_on_pca_err)
    assert pca_svc.request(dps_mod.DinoPCARequest(image=img, model_name="fake-dino"))
    assert _pump_until(
        lambda: len(pca_errors) == 2
        and pca_svc._thread is None
        and not pca_svc.is_busy()
    )
    assert pca_chain_accepted == [True]
    pca_svc.close()

    closed_services: list[str] = []
    dino_ctrl = DinoController(SimpleNamespace())
    monkeypatch.setattr(
        dino_ctrl.patch_similarity_service,
        "close",
        lambda: closed_services.append("patch"),
    )
    monkeypatch.setattr(
        dino_ctrl.pca_map_service,
        "close",
        lambda: closed_services.append("pca"),
    )
    dino_ctrl.close()
    assert closed_services == ["patch", "pca"]

    lifecycle_closed: list[str] = []

    class _LifecycleStub(LifecycleMixin):
        def __init__(self) -> None:
            self.dino_controller = SimpleNamespace(
                close=lambda: lifecycle_closed.append("dino")
            )
            self.video_loader = None
            self.frame_loader = None
            self.audio_loader = None
            self.label_list_thread = None
            self.seg_pred_thread = None
            self.train_thread = None
            self.csv_thread = None
            self.active_threads = []

    _LifecycleStub().clean_up()
    assert lifecycle_closed == ["dino"]

    # 2. ProgressingWindow catches raising generators, shows an Error row, retires
    #    its thread automatically on finish, and clear_running does not re-run.
    run_count = {"n": 0}

    def _failing_gen():
        run_count["n"] += 1
        yield (10, "started")
        raise RuntimeError("synthetic job crash")

    dlg = ProgressingWindow(_failing_gen())
    try:
        err_msgs: list[str] = []
        if dlg.runner is not None:
            dlg.runner.error.connect(err_msgs.append)
        assert _pump_until(
            lambda: dlg.runner_thread is None
            and any(
                dlg.results.item(r, 0) is not None
                and dlg.results.item(r, 0).text() == "Error"
                for r in range(dlg.results.rowCount())
            )
        )
        error_rows = [
            dlg.results.item(r, 1).text()
            for r in range(dlg.results.rowCount())
            if dlg.results.item(r, 0) is not None
            and dlg.results.item(r, 0).text() == "Error"
        ]
        assert any("synthetic job crash" in text for text in error_rows)
        dlg.clear_running()
        app.processEvents()
        assert dlg.results.rowCount() == 0
        assert run_count["n"] == 1
    finally:
        dlg.stop_runner()
        dlg.close()
        dlg.deleteLater()
        app.processEvents()

    # 3. Destroyed QWidget hosts never raise RuntimeError in delayed callbacks.
    dead_canvas_win = QtWidgets.QWidget()
    canvas_ctrl_dead = CanvasEnrichmentController(dead_canvas_win)
    dead_canvas_win.deleteLater()
    app.processEvents()
    canvas_ctrl_dead.run_cold_store_enrichment_fallback(
        token="tok", frame_number=0, filename="frame_0.png"
    )
    canvas_ctrl_dead.apply_pending_initial_store_enrichment()
    canvas_ctrl_dead.run_scheduled_scrub_enrichment(
        token="tok", frame_number=0, filename=Path("frame_0.png"), qimage=QtGui.QImage()
    )
    canvas_ctrl_dead.run_scheduled_frame_enrichment(
        token="tok", frame_number=0, filename=Path("frame_0.png"), qimage=QtGui.QImage()
    )

    dead_pb_win = QtWidgets.QWidget()
    pb_ctrl_dead = FramePlaybackController(dead_pb_win)
    dead_pb_win.deleteLater()
    app.processEvents()
    pb_ctrl_dead.on_seek_status_timeout()
    pb_ctrl_dead.on_frame_seek_progress(5, 2, 2000)
    pb_ctrl_dead.on_frame_loaded(5, QtGui.QImage())
    pb_ctrl_dead.on_frame_load_error(5, "err")

    dead_pred_win = QtWidgets.QWidget()
    pred_ctrl_dead = PredictionFolderMonitorController(dead_pred_win)
    dead_pred_win.deleteLater()
    app.processEvents()
    pred_ctrl_dead.force_stop_prediction_thread()
    pred_ctrl_dead.cleanup_prediction_worker()
    pred_ctrl_dead.finalize_prediction_progress("after destroy")
    pred_ctrl_dead.handle_prediction_folder_change()

    # 4. Partial-host safety in CanvasEnrichmentController and FramePlaybackController
    #    plus non-int playback index guard in FramePlaybackController.on_frame_loaded.
    minimal_canvas_host = SimpleNamespace()
    minimal_canvas_ctrl = CanvasEnrichmentController(minimal_canvas_host)
    minimal_canvas_ctrl.image_to_canvas(
        QtGui.QImage(4, 4, QtGui.QImage.Format_RGB888), tmp_path / "f0.png", 0
    )
    assert minimal_canvas_host._last_rendered_frame_number == 0
    assert (
        minimal_canvas_ctrl.run_fast_annotation_enrichment(
            frame_number=0, filename=tmp_path / "f0.png"
        )
        is False
    )

    rendered: list[int] = []
    pb_non_int_host = SimpleNamespace(
        frame_number="bad-current",
        isPlaying=True,
        image_to_canvas=lambda _img, _path, idx: rendered.append(idx),
    )
    pb_non_int_ctrl = FramePlaybackController(pb_non_int_host)
    valid_qimg = QtGui.QImage(4, 4, QtGui.QImage.Format_RGB888)
    valid_qimg.fill(QtCore.Qt.black)
    pb_non_int_ctrl.on_frame_loaded(7, valid_qimg)
    assert rendered == [7]
    pb_non_int_ctrl.on_frame_loaded("bad-frame", valid_qimg)
    assert rendered == [7]

    partial_pb_ctrl = FramePlaybackController(SimpleNamespace(isPlaying=False))
    partial_pb_ctrl.toggle_play()
    partial_pb_ctrl_playing = FramePlaybackController(SimpleNamespace(isPlaying=True))
    partial_pb_ctrl_playing.toggle_play()

    dlc_cols = pd.MultiIndex.from_tuples(
        [
            ("scorer", "nose", "x"),
            ("scorer", "nose", "y"),
            ("scorer", "nose", "likelihood"),
        ],
        names=["scorer", "bodyparts", "coords"],
    )
    dlc_df = pd.DataFrame([[10.0, 20.0, 0.9]], index=[0], columns=dlc_cols)
    FramePlaybackController(
        SimpleNamespace(_df_deeplabcut=dlc_df)
    ).load_deeplabcut_results(0)
