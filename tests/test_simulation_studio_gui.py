"""Tests for Annolid Simulation Studio service, 3D viewer bridge, and Qt GUI."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ANNOLID_DISABLE_BOT_AUTOSTART", "1")


def _get_qapp():
    from qtpy import QtWidgets

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _pump_until(app, predicate, *, timeout_sec: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.005)
    app.processEvents()
    return bool(predicate())


def test_simulation_studio_service_probes_templates_and_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    from annolid.services.simulation_studio import (
        MouseSimulationStudioRequest,
        build_blender_export_assets_command,
        build_live_mouse_mujoco_viewer_command,
        discover_simulation_runs,
        generate_mapping_template_file,
        inspect_blender_asset_dir,
        probe_simulation_runtimes,
        summarize_key_assay_readout,
    )

    # Asset inspection on synthetic folder with skin + fur PNGs + organ OBJ
    asset_dir = tmp_path / "mujoco_assets"
    asset_dir.mkdir()
    (asset_dir / "mouse_body_skin.npz").write_bytes(b"fake")
    (asset_dir / "mouse_fur_agouti.png").write_bytes(b"png")
    (asset_dir / "mouse_ear_L.obj").write_text("v 0 0 0\n", encoding="utf-8")

    info = inspect_blender_asset_dir(asset_dir)
    assert info["ready"] is True
    assert info["has_skin"] is True
    assert "agouti" in info["fur_textures"]
    assert "ear_L" in info["organ_meshes"]

    status = probe_simulation_runtimes(
        mesh_dir=asset_dir, include_external_probes=False
    )
    assert status.blender_assets["has_skin"] is True

    # Mapping templates across all 4 backends
    for backend in ("mouse_mujoco", "flybody", "rat_ncap", "identity"):
        tpl = generate_mapping_template_file(backend, tmp_path / f"{backend}_map.json")
        assert tpl.is_file()
        data = json.loads(tpl.read_text(encoding="utf-8"))
        assert isinstance(data, dict)

    # Live viewer command construction
    cmd = build_live_mouse_mujoco_viewer_command(
        MouseSimulationStudioRequest(
            task="social_dyad",
            strain="c57bl6",
            partner_strain="balbc",
            duration_sec=12.0,
            seed=42,
            mesh_dir=str(asset_dir),
            out_dir=str(tmp_path / "out"),
        )
    )
    assert "--viewer" in cmd
    assert "social_dyad" in cmd
    assert "c57bl6" in cmd
    assert "balbc" in cmd

    # Blender asset export command passes target dir directly to --export-mujoco-assets
    bl_cmd = build_blender_export_assets_command(
        asset_dir, blender_executable="/usr/bin/blender"
    )
    flag_idx = bl_cmd.index("--export-mujoco-assets")
    assert bl_cmd[flag_idx + 1] == str(asset_dir.resolve())
    assert "--mujoco-assets-dir" not in bl_cmd
    assert "--output-blend" in bl_cmd

    # Saved run discovery
    reports_dir = tmp_path / "runs" / "reports"
    reports_dir.mkdir(parents=True)
    (reports_dir / "t_maze_agouti_report.json").write_text(
        json.dumps(
            {
                "metadata": {"task": "t_maze", "strain": "agouti", "seed": 9},
                "metrics": {
                    "task": "t_maze",
                    "duration_sec": 10.0,
                    "total_distance_m": 0.25,
                    "peak_speed_mps": 0.21,
                    "n_ethogram_bouts": 5,
                    "chosen_arm": "left",
                    "correct_choice": True,
                    "vte_duration_sec": 1.66,
                },
                "ethogram_bouts": [
                    {
                        "subject": "mouse",
                        "behavior": "vte_scan",
                        "start_sec": 1.0,
                        "stop_sec": 2.66,
                        "duration_sec": 1.66,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    runs = discover_simulation_runs(tmp_path / "runs")
    assert len(runs) == 1
    assert runs[0].task == "t_maze"
    assert "Correct" in summarize_key_assay_readout(runs[0].metrics)


def test_viewer_export_supports_mouse_mujoco_ndjson(tmp_path: Path) -> None:
    from annolid.simulation import export_simulation_view_payload

    ndjson_path = tmp_path / "open_field_agouti_annolid.ndjson"
    record = {
        "version": "Annolid",
        "video_name": "mouse_mujoco_open_field_agouti",
        "frame_index": 0,
        "timestamp_sec": 0.0,
        "otherData": {
            "simulation": {
                "adapter": "mouse_mujoco",
                "run_metadata": {
                    "task": "open_field",
                    "strain": "agouti",
                    "viewer_edges": [["nose", "neck"], ["neck", "spine_mid"]],
                },
                "state": {
                    "site_targets": {
                        "nose": [0.05, 0.01, 0.02],
                        "neck": [0.02, 0.01, 0.02],
                        "spine_mid": [0.0, 0.01, 0.02],
                    },
                    "qpos": [0.0, 0.01, 0.024],
                },
            }
        },
    }
    ndjson_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    out_path = export_simulation_view_payload(ndjson_path, out_dir=tmp_path)
    payload = json.loads(out_path.read_text(encoding="utf-8"))

    assert payload["adapter"] == "mouse_mujoco"
    assert payload["edges"] == [["nose", "neck"], ["neck", "spine_mid"]]
    assert payload["metadata"]["coordinate_system"]["up_axis"] == "Y"
    assert payload["environment"]["floor"]["type"] == "plane"
    assert payload["mesh"]["type"] == "mouse_mujoco_twin"
    assert payload["mesh"]["task"] == "open_field"
    assert payload["mesh"]["strain"] == "agouti"
    assert payload["mesh"]["is_dyad"] is False
    assert payload["display"]["show_trails"] is True
    assert payload["display"]["show_edges"] is False
    # MuJoCo Z-up meters (x=0.05, y=0.01, z=0.02) -> Three.js Y-up decimeters (0.5, 0.2, -0.1)
    nose_pt = next(p for p in payload["frames"][0]["points"] if p["label"] == "nose")
    assert nose_pt["x"] == pytest.approx(0.5)
    assert nose_pt["y"] == pytest.approx(0.2)
    assert nose_pt["z"] == pytest.approx(-0.1)


def test_viewer_export_preserves_mouse_mujoco_social_dyad_and_arena(
    tmp_path: Path,
) -> None:
    from annolid.simulation import export_simulation_view_payload

    ndjson_path = tmp_path / "social_dyad_annolid.ndjson"
    record = {
        "version": "Annolid",
        "video_name": "mouse_mujoco_social_dyad_agouti",
        "frame_index": 0,
        "timestamp_sec": 0.04,
        "otherData": {
            "simulation": {
                "adapter": "mouse_mujoco",
                "behavior": "social_nose_sniff",
                "run_metadata": {
                    "task": "social_dyad",
                    "strain": "agouti",
                    "partner_strain": "balbc",
                    "arena": {"task": "social_dyad", "half": 0.21},
                },
                "state": {
                    "root_pos": [-0.08, -0.02, 0.0242],
                    "root_euler": [0.0, 0.0, 0.25],
                    "site_targets": {"nose": [-0.01, -0.01, 0.024]},
                    "qpos": [-0.08, -0.02, 0.0242],
                },
                "agents": {
                    "resident": {
                        "strain": "agouti",
                        "behavior": "social_nose_sniff",
                        "root_pos": [-0.08, -0.02, 0.0242],
                        "root_euler": [0.0, 0.0, 0.25],
                        "speed_mps": 0.06,
                        "keypoints_3d": {"nose": [-0.01, -0.01, 0.024]},
                    },
                    "intruder": {
                        "strain": "balbc",
                        "behavior": "approach",
                        "root_pos": [0.08, 0.02, 0.0242],
                        "root_euler": [0.0, 0.0, -2.8],
                        "speed_mps": 0.08,
                        "keypoints_3d": {"nose": [0.01, 0.01, 0.024]},
                    },
                },
            }
        },
    }
    ndjson_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    out_path = export_simulation_view_payload(ndjson_path, out_dir=tmp_path)
    payload = json.loads(out_path.read_text(encoding="utf-8"))

    assert payload["mesh"]["type"] == "mouse_mujoco_twin"
    assert payload["mesh"]["is_dyad"] is True
    assert payload["mesh"]["partner_strain"] == "balbc"
    assert payload["mesh"]["arena"]["half"] == pytest.approx(0.21)
    frame0 = payload["frames"][0]
    assert frame0["behavior"] == "social_nose_sniff"
    assert frame0["root_pos"] == [-0.08, -0.02, 0.0242]
    assert set(frame0["agents"].keys()) == {"resident", "intruder"}
    assert frame0["agents"]["intruder"]["root_euler"] == [0.0, 0.0, -2.8]


def test_ethogram_and_preview_widgets_render_cleanly(tmp_path: Path) -> None:
    app = _get_qapp()
    from qtpy import QtGui

    from annolid.gui.widgets.simulation_studio_widgets import (
        EthogramTimelineWidget,
        SimulationPreviewWidget,
    )

    timeline = EthogramTimelineWidget()
    timeline.resize(520, 150)
    timeline.show()
    app.processEvents()
    timeline.set_ethogram(
        [
            {
                "subject": "resident",
                "behavior": "social_nose_sniff",
                "start_sec": 0.0,
                "stop_sec": 3.5,
                "duration_sec": 3.5,
            },
            {
                "subject": "intruder",
                "behavior": "rear",
                "start_sec": 1.0,
                "stop_sec": 2.5,
                "duration_sec": 1.5,
            },
        ],
        duration_sec=5.0,
        behavior_fractions={"social_nose_sniff": 0.7, "rear": 0.3},
    )
    pix = timeline.grab()
    assert not pix.isNull()
    timeline.close()

    preview = SimulationPreviewWidget()
    preview.resize(400, 260)
    img_path = tmp_path / "sample.png"
    img = QtGui.QImage(160, 90, QtGui.QImage.Format_RGB32)
    img.fill(QtGui.QColor("#334155"))
    assert img.save(str(img_path))
    assert preview.set_image(img_path) is True
    assert preview.current_image_path == img_path
    assert preview.set_image(tmp_path / "missing.png") is False
    preview.close()


def test_simulation_studio_dialog_tabs_signals_and_worker_error_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dialog tabs, signals, and worker error cleanup must work without optional MuJoCo."""
    monkeypatch.setenv("HOME", str(tmp_path))
    app = _get_qapp()
    from qtpy import QtCore, QtWidgets

    from annolid.gui.widgets.simulation_studio_dialog import SimulationStudioDialog

    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda _parent, title, text, *_args, **_kwargs: (
            warnings.append((str(title), str(text))) or QtWidgets.QMessageBox.Ok
        ),
    )

    def _failing_batch(*_args, **_kwargs):
        raise RuntimeError("MuJoCo runtime unavailable in lean environment")

    dlg = SimulationStudioDialog(
        initial_output_dir=tmp_path / "sim_err_out",
        initial_mesh_dir=None,
        run_mouse_batch_fn=_failing_batch,
        auto_probe_external=False,
    )
    try:
        assert dlg.tabs.count() == 4
        assert dlg.partner_strain_combo.isEnabled() is False
        for multi_task in ("social_dyad", "fpct_competition", "tube_test"):
            matched = False
            for row in range(dlg.task_list.count()):
                item = dlg.task_list.item(row)
                if item.data(QtCore.Qt.UserRole) == multi_task:
                    dlg.task_list.setCurrentRow(row)
                    matched = True
                    break
            assert matched is True
            assert dlg.partner_strain_combo.isEnabled() is True

        seen_examples: list[str] = []
        seen_flybody: list[str] = []
        seen_sim2real: list[bool] = []
        dlg.openThreejsExampleRequested.connect(seen_examples.append)
        dlg.runLiveFlybodyRequested.connect(seen_flybody.append)
        dlg.openSim2RealRequested.connect(lambda: seen_sim2real.append(True))

        dlg.openThreejsExampleRequested.emit("two_mice_html")
        dlg.runLiveFlybodyRequested.emit("walk_imitation")
        dlg.openSim2RealRequested.emit()
        assert seen_examples == ["two_mice_html"]
        assert seen_flybody == ["walk_imitation"]
        assert seen_sim2real == [True]

        dlg._on_run_mouse_clicked()
        assert _pump_until(
            app,
            lambda: dlg._worker is None and len(warnings) == 1,
            timeout_sec=5.0,
        )
        assert dlg.run_mouse_btn.isEnabled() is True
        assert "MuJoCo runtime unavailable" in warnings[0][1]
        assert "ERROR: MuJoCo runtime unavailable" in dlg.log_text.toPlainText()
    finally:
        dlg.close()


@pytest.mark.skipif(
    os.environ.get("GITHUB_ACTIONS", "").lower() == "true",
    reason=(
        "Live MuJoCo QThread GUI run is skipped on GitHub Actions; "
        "covered locally and by non-MuJoCo studio tests."
    ),
)
def test_simulation_studio_dialog_tabs_signals_and_live_mujoco_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("mujoco")
    monkeypatch.setenv("HOME", str(tmp_path))
    app = _get_qapp()
    from qtpy import QtCore, QtWidgets

    from annolid.gui.widgets.simulation_studio_dialog import SimulationStudioDialog

    warnings: list[str] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda _parent, _title, text, *_args, **_kwargs: (
            warnings.append(str(text)) or QtWidgets.QMessageBox.Ok
        ),
    )

    out_dir = tmp_path / "sim_out"
    procedural_mesh_dir = tmp_path / "procedural_mesh"
    procedural_mesh_dir.mkdir()
    dlg = SimulationStudioDialog(
        initial_output_dir=out_dir,
        initial_mesh_dir=procedural_mesh_dir,
        auto_probe_external=False,
    )
    try:
        assert dlg.tabs.count() == 4
        # Partner strain disabled on single-mouse Open Field, enabled on Social Dyad & All
        assert dlg.partner_strain_combo.isEnabled() is False
        for multi_task in ("social_dyad", "fpct_competition", "tube_test"):
            matched = False
            for row in range(dlg.task_list.count()):
                item = dlg.task_list.item(row)
                if item.data(QtCore.Qt.UserRole) == multi_task:
                    dlg.task_list.setCurrentRow(row)
                    matched = True
                    break
            assert matched is True
            assert dlg.partner_strain_combo.isEnabled() is True

        # Switch back to Open Field for a fast live 500 Hz MuJoCo background run
        # (use procedural geometry here so local GUI tests stay fast; Blender skin
        # asset loading is covered by test_bundled_mouse_mujoco_assets_* & test_mouse_mujoco.py).
        dlg.task_list.setCurrentRow(0)
        dlg.duration_spin.setValue(0.4)
        dlg.render_video_box.setChecked(False)
        dlg.auto_download_assets_box.setChecked(False)
        req = dlg.build_mouse_request_from_ui()
        assert req.task == "open_field"
        assert req.render_video is False

        # Verify Multi-Species tab signals
        seen_examples: list[str] = []
        seen_flybody: list[str] = []
        seen_sim2real: list[bool] = []
        dlg.openThreejsExampleRequested.connect(seen_examples.append)
        dlg.runLiveFlybodyRequested.connect(seen_flybody.append)
        dlg.openSim2RealRequested.connect(lambda: seen_sim2real.append(True))

        dlg.openThreejsExampleRequested.emit("two_mice_html")
        dlg.runLiveFlybodyRequested.emit("walk_imitation")
        dlg.openSim2RealRequested.emit()
        assert seen_examples == ["two_mice_html"]
        assert seen_flybody == ["walk_imitation"]
        assert seen_sim2real == [True]

        # Run real MuJoCo open_field physics in background QThread!
        dlg._on_run_mouse_clicked()
        assert _pump_until(
            app,
            lambda: dlg._worker is None and (dlg._current_run is not None or warnings),
            timeout_sec=15.0,
        )
        assert warnings == [], f"Unexpected simulation error: {warnings}"
        run = dlg._current_run
        assert run is not None
        assert run.task == "open_field"
        assert run.report_path is not None and run.report_path.is_file()
        assert run.boris_csv_path is not None and run.boris_csv_path.is_file()
        assert run.annolid_ndjson_path is not None and run.annolid_ndjson_path.is_file()
        assert dlg.metrics_table.rowCount() >= 5
        assert dlg.open_3d_track_btn.isEnabled() is True
        assert dlg.history_table.rowCount() == 1

        # Clicking Open 3D Track emits the exported NDJSON path
        opened_tracks: list[str] = []
        dlg.openSimulationInViewerRequested.connect(opened_tracks.append)
        dlg.open_3d_track_btn.click()
        assert opened_tracks == [str(run.annolid_ndjson_path)]

        # Run History comparison works cleanly
        dlg.history_table.selectRow(0)
        dlg._on_compare_selected_history_runs()
        assert "Open Field" in dlg.comparison_text.toPlainText()
    finally:
        dlg.close()


def test_simulation_studio_pose_replay_and_controller_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    app = _get_qapp()
    from qtpy import QtWidgets

    from annolid.gui.controllers.simulation_viewer_controller import (
        SimulationViewerController,
    )
    from annolid.gui.widgets.simulation_studio_dialog import SimulationStudioDialog

    # 1. Pose-to-Simulation Replay tab drives workflow in background and emits viewer signal
    pose_file = tmp_path / "pose.json"
    pose_file.write_text("{}", encoding="utf-8")
    map_file = tmp_path / "map.json"
    map_file.write_text("{}", encoding="utf-8")
    expected_out = tmp_path / "replayed.ndjson"

    captured_requests = []

    def _fake_workflow(req):
        captured_requests.append(req)
        expected_out.write_text("{}\n", encoding="utf-8")
        return expected_out

    dlg = SimulationStudioDialog(
        initial_tab="pose_replay",
        initial_output_dir=tmp_path / "out",
        run_pose_workflow_fn=_fake_workflow,
        auto_probe_external=False,
    )
    try:
        assert dlg.tabs.currentIndex() == 2
        dlg.replay_input_edit.setText(str(pose_file))
        dlg.replay_mapping_edit.setText(str(map_file))
        dlg.replay_output_edit.setText(str(expected_out))
        opened: list[str] = []
        dlg.openSimulationInViewerRequested.connect(opened.append)
        dlg._on_run_pose_replay_clicked()
        assert _pump_until(app, lambda: len(opened) == 1, timeout_sec=5.0)
        assert opened == [str(expected_out)]
        assert captured_requests[0].backend == "mouse_mujoco"
    finally:
        dlg.close()

    # 2. Controller singleton wiring connects signals cleanly to main window
    shown_sims: list[str] = []
    opened_examples: list[str] = []
    s2r_calls: list[bool] = []

    class _FakeWindow(QtWidgets.QMainWindow):
        def _resolve_threejs_manager(self):
            return SimpleNamespace(show_simulation_in_viewer=shown_sims.append)

        def open_threejs_example(self, key: str) -> None:
            opened_examples.append(key)

        def open_sim2real_studio(self) -> None:
            s2r_calls.append(True)

    win = _FakeWindow()
    ctrl = SimulationViewerController(win)
    studio1 = ctrl.open_simulation_studio(auto_probe_external=False)
    studio2 = ctrl.open_simulation_studio(
        initial_tab="simulators", auto_probe_external=False
    )
    try:
        assert studio1 is studio2
        assert studio1.tabs.currentIndex() == 1
        studio1.openSimulationInViewerRequested.emit("/tmp/demo.ndjson")
        studio1.openThreejsExampleRequested.emit("rat_ncap_html")
        studio1.openSim2RealRequested.emit()
        assert shown_sims == ["/tmp/demo.ndjson"]
        assert opened_examples == ["rat_ncap_html"]
        assert s2r_calls == [True]
    finally:
        studio1.close()
        win.close()


def test_bundled_mouse_mujoco_assets_are_discovered_automatically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    from annolid.services.simulation_studio import (
        discover_default_blender_asset_dir,
        inspect_blender_asset_dir,
    )
    from annolid.simulation import default_bundled_mouse_mujoco_asset_dir

    bundled = default_bundled_mouse_mujoco_asset_dir()
    assert bundled is not None and bundled.is_dir()
    info = inspect_blender_asset_dir(bundled)
    assert info["ready"] is True
    assert info["has_skin"] is True
    assert set(info["fur_textures"]) == {"agouti", "c57bl6", "balbc"}
    assert {
        "ear_L",
        "ear_R",
        "eye_L",
        "eye_R",
        "forepaw_L",
        "forepaw_R",
        "hindpaw_L",
        "hindpaw_R",
        "rhinarium",
    }.issubset(set(info["organ_meshes"]))

    # Even with an empty cwd/HOME and no repo output/ folder, discovery falls back to bundled assets.
    monkeypatch.setattr(
        "annolid.services.simulation_studio.default_repo_root",
        lambda: tmp_path / "no_repo_checkout",
    )
    discovered = discover_default_blender_asset_dir()
    assert discovered == bundled.resolve()


def test_simulation_studio_background_digital_twin_pack_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ANNOLID_DIGITAL_TWIN_CACHE_DIR", str(tmp_path / "dt_cache"))
    app = _get_qapp()

    from annolid.gui.widgets.simulation_studio_dialog import SimulationStudioDialog

    fake_pack_dir = tmp_path / "downloaded_highres_pack"
    fake_pack_dir.mkdir()
    (fake_pack_dir / "mouse_digital_twin_agouti.glb").write_bytes(b"glb")

    calls: list[str] = []

    def _fake_ensure_pack(
        pack_id: str,
        *,
        progress_callback=None,
        log_callback=None,
        cancel_event=None,
        **_kwargs,
    ) -> Path:
        _ = cancel_event
        calls.append(pack_id)
        if log_callback:
            log_callback(f"Downloading {pack_id} in background...")
        if progress_callback:
            progress_callback(45, "Downloading mock pack...")
            progress_callback(100, "Verified mock pack.")
        return fake_pack_dir

    dlg = SimulationStudioDialog(
        initial_output_dir=tmp_path / "runs",
        ensure_pack_fn=_fake_ensure_pack,
        auto_probe_external=False,
    )
    try:
        assert dlg.auto_download_assets_box.isChecked() is True
        assert dlg.build_mouse_request_from_ui().auto_download_assets is True

        dlg._on_download_digital_twin_pack_clicked("mouse_blender_studio")
        assert _pump_until(
            app,
            lambda: dlg._worker is None and len(calls) == 1,
            timeout_sec=5.0,
        )
        assert calls == ["mouse_blender_studio"]
        assert dlg.progress_bar.value() == 100
        assert str(fake_pack_dir) in dlg.log_text.toPlainText()
    finally:
        dlg.close()


def test_simulation_studio_defers_external_probe_and_controller_rejects_behavior_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    app = _get_qapp()
    from qtpy import QtWidgets

    from annolid.gui.controllers.simulation_viewer_controller import (
        SimulationViewerController,
    )
    from annolid.gui.widgets.simulation_studio_dialog import SimulationStudioDialog

    # 1. Passing flybody_status_fn with auto_probe_external=True must still defer
    #    probing off __init__ (no UI-thread freeze during construction).
    probe_calls: list[int] = []

    def _slow_probe():
        probe_calls.append(1)
        return {"ready": True, "repo_root": str(tmp_path)}

    dlg = SimulationStudioDialog(
        initial_output_dir=tmp_path / "runs",
        flybody_status_fn=_slow_probe,
        auto_probe_external=True,
    )
    try:
        assert probe_calls == []
        assert "All 8 Assays" in dlg.task_list.item(dlg.task_list.count() - 1).text()
        dlg.show()
        assert _pump_until(
            app,
            lambda: len(probe_calls) == 1 and not dlg._probe_in_flight,
            timeout_sec=5.0,
        )
        assert dlg.flybody_badge.text() == "FlyBody: Ready"
    finally:
        dlg.close()

    # 2. History table tolerates None / malformed numeric metrics without crashing
    reports_dir = tmp_path / "bad_runs" / "reports"
    reports_dir.mkdir(parents=True)
    (reports_dir / "open_field_agouti_report.json").write_text(
        json.dumps(
            {
                "metadata": {"task": "open_field", "strain": "agouti", "seed": None},
                "metrics": {
                    "task": "open_field",
                    "duration_sec": None,
                    "total_distance_m": None,
                    "peak_speed_mps": None,
                    "center_time_pct": None,
                },
                "ethogram_bouts": [
                    {
                        "subject": "mouse",
                        "behavior": "walk",
                        "start_sec": None,
                        "stop_sec": 2.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    dlg2 = SimulationStudioDialog(
        initial_output_dir=tmp_path / "bad_runs",
        auto_probe_external=False,
    )
    try:
        assert dlg2.history_table.rowCount() == 1
    finally:
        dlg2.close()

    # 3. SimulationViewerController rejects path-traversal behavior strings
    started: list[str] = []

    class _DummyWin(QtWidgets.QMainWindow):
        def _start_live_flybody_behavior_example(self, *, behavior: str, label: str):
            started.append(behavior)

    win = _DummyWin()
    ctrl = SimulationViewerController(win)
    try:
        ctrl.handle_flybody_viewer_command("start", "../../etc/passwd")
        assert started == []
        ctrl.handle_flybody_viewer_command("start", "escape")
        assert started == ["escape_takeoff"]
        dummy_mgr = SimpleNamespace(
            show_simulation_in_viewer=lambda *a, **k: None,
            update_simulation_in_viewer=lambda *a, **k: None,
        )
        assert (
            ctrl.start_live_flybody_process(
                dummy_mgr,
                behavior="../evil",
                label="FlyBody",
                pick_runtime_fn=lambda: (None, {}),
            )
            is False
        )
    finally:
        win.close()


def test_simulation_viewer_controller_async_status_dialogs_and_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    monkeypatch.setenv("HOME", str(tmp_path))
    app = _get_qapp()
    from qtpy import QtWidgets

    from annolid.gui.controllers.simulation_viewer_controller import (
        SimulationViewerController,
    )

    main_tid = threading.get_ident()
    fly_probe_tids: list[int] = []
    rat_probe_tids: list[int] = []
    seen_texts: dict[str, str] = {}

    class _HostWin(QtWidgets.QMainWindow):
        def _flybody_runtime_summary_lines(self):
            fly_probe_tids.append(threading.get_ident())
            return [
                f"Repo: {tmp_path}/flybody",
                "Python: /usr/bin/python [ready]",
            ], True

    monkeypatch.setattr(
        "annolid.gui.rat_ncap_support.summarize_rat_ncap_status",
        lambda: (
            rat_probe_tids.append(threading.get_ident())
            or {
                "repo_root": str(tmp_path / "rat-ncap"),
                "rat_xml_path": None,
                "mujoco_rat_ready": False,
                "ready": True,
                "candidates": [
                    {
                        "python": "/usr/bin/python",
                        "ready": True,
                        "mujoco_available": False,
                    }
                ],
            }
        ),
    )

    def _fake_exec(dlg: QtWidgets.QDialog) -> int:
        # Probe must NOT have run synchronously before dialog.exec_() starts!
        title = dlg.windowTitle()
        if "FlyBody" in title:
            assert fly_probe_tids == []
            assert _pump_until(app, lambda: len(fly_probe_tids) == 1, timeout_sec=5.0)
            edits = dlg.findChildren(QtWidgets.QPlainTextEdit)
            assert _pump_until(
                app,
                lambda: bool(edits and "flybody" in edits[0].toPlainText()),
                timeout_sec=5.0,
            )
            seen_texts["flybody"] = edits[0].toPlainText()
            # Trigger Refresh button and verify a second background probe runs in-place
            refresh_btns = [
                b
                for b in dlg.findChildren(QtWidgets.QPushButton)
                if b.text() == "Refresh"
            ]
            assert len(refresh_btns) == 1
            refresh_btns[0].click()
            assert _pump_until(app, lambda: len(fly_probe_tids) == 2, timeout_sec=5.0)
            assert _pump_until(
                app, lambda: refresh_btns[0].isEnabled(), timeout_sec=5.0
            )
        elif "Rat NCAP" in title:
            assert rat_probe_tids == []
            assert _pump_until(app, lambda: len(rat_probe_tids) == 1, timeout_sec=5.0)
            edits = dlg.findChildren(QtWidgets.QPlainTextEdit)
            assert _pump_until(
                app,
                lambda: bool(edits and "rat-ncap" in edits[0].toPlainText()),
                timeout_sec=5.0,
            )
            seen_texts["rat_ncap"] = edits[0].toPlainText()
        dlg.done(QtWidgets.QDialog.Rejected)
        return QtWidgets.QDialog.Rejected

    monkeypatch.setattr(QtWidgets.QDialog, "exec_", _fake_exec)

    win = _HostWin()
    ctrl = SimulationViewerController(win)
    try:
        ctrl.show_flybody_status_dialog()
        assert len(fly_probe_tids) == 2
        assert all(tid != main_tid for tid in fly_probe_tids)
        assert "flybody" in seen_texts["flybody"]

        ctrl.show_rat_ncap_status_dialog()
        assert len(rat_probe_tids) == 1
        assert rat_probe_tids[0] != main_tid
        assert "rat-ncap" in seen_texts["rat_ncap"]

        # Tracked worker + shutdown drains active threads cleanly
        gate = threading.Event()
        finished_vals: list[str] = []
        ctrl._start_tracked_worker(
            lambda: (gate.wait(timeout=0.5), "ok")[1],
            finished_vals.append,
        )
        assert len(ctrl._controller_workers()) >= 1
        gate.set()
        ctrl.shutdown()
        assert ctrl._controller_workers() == []
    finally:
        ctrl.shutdown()
        win.close()
