"""Behavioral tests for MenuController mixins and ThreeJS TIFF/Zarr payload mixins."""

from __future__ import annotations


import base64

import json

import logging

import os


import sys


import types

from pathlib import Path

from types import SimpleNamespace

from typing import Any

import numpy as np

import pytest

from qtpy import QtCore, QtWidgets

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

os.environ.setdefault("ANNOLID_DISABLE_BOT_AUTOSTART", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _fake_module(name: str, **attrs: Any) -> types.ModuleType:
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    return mod


class _MenuHostWindow(QtWidgets.QMainWindow):
    def __init__(self, tmp_path: Path) -> None:
        super().__init__()
        self.here = REPO_ROOT / "annolid" / "gui"
        self.settings = QtCore.QSettings(
            str(tmp_path / "wave8a_menu.ini"), QtCore.QSettings.IniFormat
        )
        self.actions = SimpleNamespace(
            editMenu=(),
            menu=(),
            keepPrevMode=QtWidgets.QAction("Keep Prev", self),
            displayZonesAllFrames=QtWidgets.QAction("Zones All", self),
        )
        self.actions.keepPrevMode.setCheckable(True)
        self.actions.displayZonesAllFrames.setCheckable(True)
        self.menus = SimpleNamespace(
            edit=QtWidgets.QMenu("&Edit", self),
            labelList=QtWidgets.QMenu("Labels", self),
            recent=QtWidgets.QMenu("Open &Recent", self),
        )
        self._config: dict[str, Any] = {"keep_prev": True, "shortcuts": {}}
        self._display_zones_on_all_frames = False
        self._viewer_stack = QtWidgets.QStackedWidget(self)
        self.active_views: list[str] = []
        self.bot_opened = 0
        self.opened_examples: list[str] = []
        self.canvas_calls: list[tuple[str, Any]] = []
        self.canvas = SimpleNamespace(
            setShowOccludedKeypoints=lambda flag: self.canvas_calls.append(
                ("occluded", flag)
            ),
            showOccludedKeypoints=lambda: False,
            setShowPoseTrails=lambda flag: self.canvas_calls.append(("trails", flag)),
            showPoseTrails=lambda: True,
            setInstanceFocusMode=lambda mode: self.canvas_calls.append(("focus", mode)),
            instanceFocusMode=lambda: "selected_only",
        )
        self.recentFiles: list[str] = []
        self.loaded_files: list[str] = []
        self._memory_manager_dialog = None
        self._agent_workspace_onboarding_dialog = None
        self._agent_capabilities_dialog = None

    def _set_active_view(self, view: str) -> None:
        self.active_views.append(view)

    def open_annolid_bot_dock(self) -> None:
        self.bot_opened += 1

    def open_threejs_example(self, key: str) -> None:
        self.opened_examples.append(key)

    def loadFile(self, path: str) -> None:  # noqa: N802
        self.loaded_files.append(path)

    def __getattr__(self, name: str) -> Any:
        # Provide callable stubs for main-window action slots during spec construction.
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *_a, **_kw: None


def test_menu_mixins_specs_pose_threejs_and_view_toggles(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _ = qapp
    monkeypatch.setenv("HOME", str(tmp_path))

    from annolid.gui.controllers.menu import MenuController
    from annolid.utils.logger import logger as annolid_logger

    window = _MenuHostWindow(tmp_path)
    try:
        controller = MenuController(window)
        profile_specs = controller._settings_profile_action_specs()
        view_specs = controller._view_analysis_file_action_specs(profile_specs)
        ai_specs = controller._ai_and_workflow_action_specs(profile_specs)

        combined_names = [spec["name"] for spec in [*view_specs, *ai_specs]]
        assert len(combined_names) == 136
        assert len(set(combined_names)) == 136
        assert {
            "open_video",
            "open_3d",
            "analysis_studio",
            "help_docs",
            "spatial_calibration",
            "blinding_manager",
            "bidirectional_verify",
            "active_motif_explorer",
            "keypoint_moseq_studio",
            "video_timing_guard",
            "open_command_palette",
            "recover_unsaved_drafts",
            "export_diagnostics_bundle",
        } <= set(s["name"] for s in view_specs)
        assert {
            "open_ai_chat",
            "fastpose_studio",
            "vlm_keypoint_draft_studio",
            "explainer_video_studio",
            "cutie_pose_id_audit",
            "mouse_body_part_studio",
            "build_brain_3d_model",
            "colab",
            "sim2real_studio",
            "stop_optical_flow",
        } <= set(s["name"] for s in ai_specs)

        # 3D actions and examples submenu
        controller._create_threejs_and_view_actions()
        assert window.threejs_examples_menu.title() == "3D Examples"
        examples = window.threejs_examples_menu.actions()
        assert window.install_flybody_action not in examples
        mouse = window.threejs_example_two_mice_action
        assert mouse not in examples
        assert mouse.text() == "Mouse Behavior Simulator"
        controller._actions.update(
            {
                spec["name"]: QtWidgets.QAction(spec["text"], window)
                for spec in [*view_specs, *ai_specs]
            }
        )
        menu = controller._build_3d_menu()
        submenus = {a.menu().title(): a.menu() for a in menu.actions() if a.menu()}
        assert list(submenus) == ["3D Examples", "Simulation", "Brain 3D"]
        assert submenus["Simulation"].actions()[0] is mouse
        assert window.install_flybody_action in submenus["Simulation"].actions()
        assert (
            window.open_simulation_3d_viewer_action in submenus["Simulation"].actions()
        )
        assert (
            controller._actions["brain_3d_hide_region_on_plane"]
            in submenus["Brain 3D"].actions()
        )
        assert controller._actions["open_3d"] in menu.actions()
        window.threejs_manager = None
        menu.aboutToShow.emit()
        assert not window.toggle_threejs_view_action.isEnabled()
        viewer = QtWidgets.QWidget(window)
        window._viewer_stack.addWidget(viewer)
        window.threejs_manager = SimpleNamespace(viewer_widget=lambda: viewer)
        window._viewer_stack.setCurrentWidget(viewer)
        menu.aboutToShow.emit()
        assert window.toggle_threejs_view_action.isEnabled()
        assert window.toggle_threejs_view_action.isChecked()
        window.toggle_threejs_view_action.trigger()
        assert window.active_views[-1] == "canvas"
        window.threejs_example_two_mice_action.trigger()
        assert window.opened_examples == ["two_mice_html"]

        # Pose/keypoint actions and instance focus radio group
        controller._create_pose_keypoint_actions()
        assert set(window.instance_focus_actions.keys()) == {
            "manual",
            "selected_only",
            "all_visible_selected_occluded",
        }
        window.instance_focus_actions["selected_only"].trigger()
        window.toggle_show_occluded_keypoints_action.trigger()
        window.toggle_pose_trails_action.trigger()
        assert ("focus", "selected_only") in window.canvas_calls
        assert ("occluded", False) in window.canvas_calls
        assert ("trails", True) in window.canvas_calls
        assert window.merge_pose_instances_action in window.actions.editMenu
        assert window.toggle_keypoint_visibility_action in window.actions.menu

        # Sync view toggle actions against canvas + window state
        controller._sync_view_toggle_actions()
        assert window.toggle_show_occluded_keypoints_action.isChecked() is False
        assert window.toggle_pose_trails_action.isChecked() is True
        assert window.instance_focus_actions["selected_only"].isChecked() is True
        assert window.actions.keepPrevMode.isChecked() is True
        assert window.actions.displayZonesAllFrames.isChecked() is False

        # Web / Three.js / PDF toggle views
        web_widget = QtWidgets.QWidget(window)
        window._viewer_stack.addWidget(web_widget)
        window.web_manager = SimpleNamespace(
            viewer_widget=lambda: web_widget,
            ensure_web_viewer=lambda: web_widget,
        )
        window._viewer_stack.setCurrentWidget(web_widget)
        assert controller._is_web_view_active() is True
        controller._toggle_web_view(False)
        assert window.active_views[-1] == "canvas"
        controller._toggle_web_view(True)
        assert window.active_views[-1] == "web"
        assert window.bot_opened == 1

        # Agent dialog launcher via real types.ModuleType stub
        shown_dialogs: list[str] = []

        class _FakeMemoryDialog:
            def __init__(self, parent: Any) -> None:
                self.parent = parent

            def show(self) -> None:
                shown_dialogs.append("show")

            def raise_(self) -> None:
                shown_dialogs.append("raise")

            def activateWindow(self) -> None:  # noqa: N802
                shown_dialogs.append("activate")

        monkeypatch.setitem(
            sys.modules,
            "annolid.gui.widgets.memory_manager_dialog",
            _fake_module(
                "annolid.gui.widgets.memory_manager_dialog",
                MemoryManagerDialog=_FakeMemoryDialog,
            ),
        )
        controller._open_memory_manager()
        assert shown_dialogs == ["show", "raise", "activate"]

        # Degraded dock / bot paths log DEBUG without silent swallow
        prev_propagate = annolid_logger.propagate
        annolid_logger.propagate = True
        try:
            with caplog.at_level(logging.DEBUG, logger="annolid"):
                monkeypatch.setattr(
                    window,
                    "open_annolid_bot_dock",
                    lambda: (_ for _ in ()).throw(RuntimeError("bot dock boom")),
                )
                controller._show_annolid_bot_dock()
        finally:
            annolid_logger.propagate = prev_propagate

        assert any(
            "Failed opening Annolid Bot dock" in rec.getMessage()
            for rec in caplog.records
        )

        # Recent file opening routes non-video files to loadFile
        sample = tmp_path / "frame_001.png"
        sample.write_bytes(b"\x89PNG")
        controller._open_recent_file_path(str(sample))
        assert window.loaded_files == [str(sample)]
    finally:
        window.close()


def test_threejs_tiff_payload_mixin_helpers_standalone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    from annolid.gui.widgets.threejs_tiff_payloads import ThreeJsTiffPayloadMixin

    # Color & ID parsing
    assert ThreeJsTiffPayloadMixin._parse_hex_color("#0f8") == [0, 255, 136, 255]
    assert ThreeJsTiffPayloadMixin._parse_hex_color("0x112233") == [17, 34, 51, 255]
    assert ThreeJsTiffPayloadMixin._parse_hex_color("xyz") is None
    assert ThreeJsTiffPayloadMixin._parse_rgb_triplet("[10, 20, 30]") == [
        10,
        20,
        30,
        255,
    ]
    assert ThreeJsTiffPayloadMixin._parse_rgb_triplet("300, 0, 0") is None
    assert (
        ThreeJsTiffPayloadMixin._extract_label_id_from_record({"structure_id": "42"})
        == 42
    )
    assert ThreeJsTiffPayloadMixin._extract_label_color_from_record(
        {"red": 12, "green": 34, "blue": 56}
    ) == [12, 34, 56, 255]

    # Filename resolution & atlas normalization
    assert ThreeJsTiffPayloadMixin._resolve_tiff_spacing_from_filename(
        Path("brain_res-25um_ch0.tif")
    ) == [25.0, 25.0, 25.0]
    assert (
        ThreeJsTiffPayloadMixin._normalize_atlas_orientation({"orientation": "PIR"})
        == "pir"
    )
    assert ThreeJsTiffPayloadMixin._normalize_atlas_resolution_zyx(
        {"resolution_um": [10, 20, 30]}
    ) == [10.0, 20.0, 30.0]
    assert ThreeJsTiffPayloadMixin._normalize_atlas_crop_bbox_zyx(
        {"crop_bbox_zyx": [1, 10, 2, 20, 3, 30]}
    ) == [1, 10, 2, 20, 3, 30]

    # World spacing recalculation updates bounds and point coordinates
    payload: dict[str, Any] = {
        "metadata": {
            "volume_grid_shape": [4, 5, 6],
            "downsample_stride": 2,
            "voxel_spacing_zyx": [1.0, 1.0, 1.0],
        },
        "frames": [{"frame_index": 0, "points": [{"x": 2.0, "y": -4.0, "z": -6.0}]}],
    }
    ThreeJsTiffPayloadMixin._apply_tiff_payload_world_spacing(
        payload, [5.0, 10.0, 20.0], source="atlas.json"
    )
    assert payload["metadata"]["voxel_spacing_xyz"] == [20.0, 10.0, 5.0]
    assert payload["metadata"]["section_step_world"] == 10.0
    assert payload["frames"][0]["points"][0] == {"x": 40.0, "y": -40.0, "z": -30.0}

    # Label defaults work standalone on ThreeJsTiffPayloadMixin
    label_defaults = ThreeJsTiffPayloadMixin._build_label_volume_render_defaults()
    assert label_defaults["preset"] == "label_ids"
    assert label_defaults["render_style"] == "raymarch"
    assert label_defaults["palette"] == "allen_labels"

    # Categorical label volume detection
    labels = np.zeros((6, 6, 6), dtype=np.uint16)
    labels[1:3, 1:3, 1:3] = 100
    labels[3:5, 3:5, 3:5] = 250
    is_lbl, mapped, lut, total, truncated = (
        ThreeJsTiffPayloadMixin._prepare_tiff_label_volume(
            sampled=labels,
            source_path=tmp_path / "atlas_labels.tif",
        )
    )
    assert is_lbl is True
    assert lut == [100, 250]
    assert total == 2
    assert truncated is False
    assert mapped.dtype == np.uint8

    # CSV + JSON ontology color override loading
    csv_table = tmp_path / "structures.csv"
    csv_table.write_text("id,color_hex_triplet\n100,AA11BB\n", encoding="utf-8")
    json_table = tmp_path / "structures.json"
    json_table.write_text(
        json.dumps([{"id": 250, "rgb_triplet": [10, 20, 30]}]), encoding="utf-8"
    )
    colors = ThreeJsTiffPayloadMixin._load_label_color_overrides(
        source_path=tmp_path / "atlas_labels.tif",
        label_ids=[100, 250],
    )
    assert colors == {"100": [170, 17, 187, 255], "250": [10, 20, 30, 255]}


def test_threejs_zarr_payload_mixin_and_manager_smoke(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _ = qapp
    monkeypatch.setenv("HOME", str(tmp_path))

    from annolid.gui.widgets.threejs_manager import ThreeJsManager
    from annolid.gui.widgets.threejs_zarr_payloads import ThreeJsZarrPayloadMixin
    from annolid.utils.logger import logger as annolid_logger

    # Profile classification & render defaults
    assert (
        ThreeJsZarrPayloadMixin._classify_zarr_render_profile(
            source_path=Path("brain_myelin.zarr"), intensity_inverted=False
        )
        == "myelin_sections"
    )
    assert (
        ThreeJsZarrPayloadMixin._classify_zarr_render_profile(
            source_path=Path("raw_scan.zarr"), intensity_inverted=False
        )
        == "cinematic"
    )
    defaults = ThreeJsZarrPayloadMixin._build_zarr_render_defaults(
        values=np.array([0.2, 0.8], dtype=np.float32),
        stride=2,
        source_path=Path("mouse_nissl.zarr"),
        intensity_inverted=True,
    )
    assert defaults["preset"] == "nissl_sections"
    assert defaults["render_style"] == "raymarch"
    assert defaults["section_emphasis"] == "nissl"

    # Signal inversion, foreground crop, histogram, and base64 grid encoding
    vol = np.ones((10, 12, 12), dtype=np.float32)
    vol[1:9, 2:10, 2:10] = 0.1
    assert ThreeJsZarrPayloadMixin._should_invert_zarr_signal(vol) is True
    inv = 1.0 - vol
    cropped, _mask, origin = ThreeJsZarrPayloadMixin._crop_zarr_foreground_volume(
        normalized=inv,
        data_mask=np.ones_like(inv, dtype=bool),
        intensity_inverted=True,
        np_module=np,
    )
    assert cropped.shape[0] <= 10
    assert len(origin) == 3

    hist = ThreeJsZarrPayloadMixin._build_zarr_histogram(inv.ravel(), bins=8)
    assert len(hist["bins"]) == 8
    assert sum(hist["counts"]) == inv.size
    grid = np.arange(8, dtype=np.uint8).reshape(2, 2, 2)
    encoded = ThreeJsZarrPayloadMixin._encode_zarr_volume_grid(grid)
    assert base64.b64decode(encoded) == grid.tobytes()

    # Axis map & spacing from attrs
    axis_map = ThreeJsZarrPayloadMixin._resolve_zarr_axis_map(
        shape=(1, 3, 8, 16, 16), axis_names=["t", "c", "z", "y", "x"]
    )
    assert axis_map == {"spatial_axes": [2, 3, 4], "channel_axis": 1}
    assert ThreeJsZarrPayloadMixin._zarr_spacing_from_attrs(
        attrs={"voxel_um": 25.0}, ndim=3
    ) == [25.0, 25.0, 25.0]

    # Broken Zarr group logs DEBUG and returns None
    class _BrokenGroup:
        def arrays(self):
            raise RuntimeError("corrupt zarr arrays")

        def groups(self):
            raise RuntimeError("corrupt zarr groups")

    prev_propagate = annolid_logger.propagate
    annolid_logger.propagate = True
    try:
        with caplog.at_level(logging.DEBUG, logger="annolid"):
            assert ThreeJsZarrPayloadMixin._select_zarr_array(_BrokenGroup()) is None
    finally:
        annolid_logger.propagate = prev_propagate

    assert any(
        "Failed iterating Zarr group arrays" in rec.getMessage()
        for rec in caplog.records
    )

    # ThreeJsManager composed orchestration smoke
    class _Win(QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.actions = SimpleNamespace(close=QtWidgets.QAction("Close", self))
            self.actions.close.setEnabled(False)
            self.views: list[str] = []
            self.flybody_cmds: list[tuple[str, str]] = []
            self.regions: list[str] = []
            self._status = SimpleNamespace(showMessage=lambda *_a, **_kw: None)

        def statusBar(self):  # noqa: N802
            return self._status

        def set_unrelated_docks_visible(self, _visible: bool) -> None:
            return None

        def _set_active_view(self, view: str) -> None:
            self.views.append(view)

        def handle_flybody_viewer_command(self, action: str, behavior: str) -> None:
            self.flybody_cmds.append((action, behavior))

        def _onBrain3DMeshRegionPicked(self, region_id: str) -> None:  # noqa: N802
            self.regions.append(region_id)

    win = _Win()
    try:
        manager = ThreeJsManager(win, QtWidgets.QStackedWidget(win))
        loaded_urls: list[str] = []
        updated_payloads: list[tuple[Path, str | None]] = []
        fake_viewer = SimpleNamespace(
            load_url=lambda url: loaded_urls.append(url),
            update_simulation_payload=lambda path, title=None: updated_payloads.append(
                (Path(path), title)
            ),
        )
        monkeypatch.setattr(manager, "ensure_threejs_viewer", lambda: fake_viewer)

        assert manager.show_url_in_viewer("http://127.0.0.1:8765/scene") is True
        assert loaded_urls == ["http://127.0.0.1:8765/scene"]
        assert win.views[-1] == "threejs"
        assert win.actions.close.isEnabled() is True

        sim_payload = tmp_path / "rollout.json"
        sim_payload.write_text(
            json.dumps({"kind": "annolid-simulation-v1", "frames": []}),
            encoding="utf-8",
        )
        assert manager.update_simulation_in_viewer(sim_payload, title="Fly") is True
        assert updated_payloads == [(sim_payload, "Fly")]

        manager._handle_flybody_viewer_command("start", "walking")
        manager._handle_region_picked("VISp|315|")
        manager.close_threejs()
        assert win.flybody_cmds == [("start", "walking")]
        assert win.regions == ["VISp|315|"]
        assert win.views[-1] == "canvas"
    finally:
        win.close()
