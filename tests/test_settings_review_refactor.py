from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from qtpy import QtCore, QtWidgets

from annolid.core.agent.update_manager import history as update_history
from annolid.gui import theme as gui_theme
from annolid.gui.controllers.dino import DinoController
from annolid.gui.controllers.menu import MenuController
from annolid.gui.managers.settings_manager import (
    SettingsManager,
    coerce_setting_bool,
    read_qsettings_json_dict,
    write_qsettings_json_dict,
)
from annolid.gui.mixins.project_workflow_mixin import ProjectWorkflowMixin
from annolid.gui.mixins.settings_timeline_mixin import SettingsTimelineMixin
from annolid.gui.mixins.viewer_tools_mixin import ViewerToolsMixin
from annolid.gui.widgets import (
    PreferencesDialog,
    SettingsProfileManagerDialog,
    settings_profile_flow as spf,
)
from annolid.gui.widgets.advanced_parameters_dialog import AdvancedParametersDialog
from annolid.gui.widgets.depth_manager import DepthManager
from annolid.gui.widgets.depth_settings_dialog import (
    DEFAULT_DEPTH_CONFIG,
    DepthSettingsDialog,
)
from annolid.gui.widgets.llm_settings_dialog import LLMSettingsDialog
from annolid.gui.widgets.llm_tts_tab import apply_tts_settings_to_form, collect_tts_form
from annolid.gui.widgets.optical_flow_dialog import FlowOptionsDialog
from annolid.gui.widgets.provider_runtime_sync import apply_llm_settings_to_chat_owner
from annolid.gui.widgets.sam3_manager import Sam3Manager
from annolid.gui.widgets.sam3d_manager import Sam3DManager
from annolid.gui.widgets.sam3d_settings_dialog import (
    DEFAULT_SAM3D_CONFIG,
    Sam3DSettingsDialog,
)
from annolid.interfaces.memory.adapters import workspace as workspace_adapter_module
from annolid.interfaces.memory.adapters.settings_model import SettingsProfile
from annolid.interfaces.memory.adapters.workspace import WorkspaceMemoryAdapter
from annolid.utils import llm_settings as llm_settings_module
from annolid.utils import tts_settings as tts_settings_module

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _ensure_qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _make_settings_manager(tmp_path: Path, name: str = "test.ini") -> SettingsManager:
    mgr = SettingsManager(organization="AnnolidTest", application=name)
    mgr._qt_settings = QtCore.QSettings(
        str(tmp_path / name), QtCore.QSettings.IniFormat
    )
    return mgr


def _isolate_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    settings_dir = tmp_path / ".annolid"
    monkeypatch.setattr(llm_settings_module, "_SETTINGS_DIR", settings_dir)
    monkeypatch.setattr(
        llm_settings_module, "_SETTINGS_FILE", settings_dir / "llm_settings.json"
    )
    monkeypatch.setattr(
        llm_settings_module, "_GLOBAL_DOTENV_FILE", settings_dir / ".env"
    )
    monkeypatch.setattr(llm_settings_module, "_SESSION_CLEARED_ENV_KEYS", set())
    monkeypatch.setattr(tts_settings_module, "_SETTINGS_DIR", settings_dir)
    monkeypatch.setattr(
        tts_settings_module, "_SETTINGS_FILE", settings_dir / "tts_settings.json"
    )


# ---------------------------------------------------------------------------
# 1. SettingsManager, coercion, JSON helpers, and QByteArray export/import
# ---------------------------------------------------------------------------


def test_coerce_setting_bool_handles_variants() -> None:
    assert coerce_setting_bool(True, False) is True
    assert coerce_setting_bool(False, True) is False
    assert coerce_setting_bool("true", False) is True
    assert coerce_setting_bool("YES", False) is True
    assert coerce_setting_bool("1", False) is True
    assert coerce_setting_bool("on", False) is True
    assert coerce_setting_bool("false", True) is False
    assert coerce_setting_bool("no", True) is False
    assert coerce_setting_bool("0", True) is False
    assert coerce_setting_bool("off", True) is False
    assert coerce_setting_bool(None, True) is True
    assert coerce_setting_bool("unparseable", True) is True
    assert coerce_setting_bool("unparseable", False) is False


def test_qsettings_json_dict_round_trip_and_legacy_fallback(tmp_path: Path) -> None:
    _ensure_qapp()
    qsettings = QtCore.QSettings(str(tmp_path / "json.ini"), QtCore.QSettings.IniFormat)
    write_qsettings_json_dict(
        qsettings, "video_depth_anything", {"encoder": "vitl", "input_size": 700}
    )
    assert read_qsettings_json_dict(qsettings, "video_depth_anything") == {
        "encoder": "vitl",
        "input_size": 700,
    }

    # Legacy dict key fallback when *_json is absent or malformed
    qsettings.setValue("legacy_tool_json", "{not-json")
    qsettings.setValue("legacy_tool", {"k": "v"})
    assert read_qsettings_json_dict(qsettings, "legacy_tool") == {"k": "v"}


def test_settings_manager_export_import_preserves_qbytearray_and_reset(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    mgr = _make_settings_manager(tmp_path, "src.ini")
    raw_bytes = QtCore.QByteArray(b"\x01\x02annolid-geom\xff\x00")
    mgr.set_setting("window/geometry", raw_bytes)
    mgr.set_theme("dark")
    mgr.set_setting("app/auto_save", True)
    mgr.set_json_dict("sam3d", {"repo_path": "/opt/sam3d", "compile": True})

    export_path = tmp_path / "backup.json"
    assert mgr.export_settings(str(export_path)) is True
    exported = json.loads(export_path.read_text(encoding="utf-8"))
    assert exported["window/geometry"]["__qt_type__"] == "QByteArray"

    target = _make_settings_manager(tmp_path, "dst.ini")
    assert target.import_settings(str(export_path)) is True
    restored_geom = target.get_setting("window/geometry")
    assert isinstance(restored_geom, QtCore.QByteArray)
    assert bytes(restored_geom) == b"\x01\x02annolid-geom\xff\x00"
    assert target.get_theme() == "dark"
    assert target.get_setting("app/auto_save", False, bool) is True
    assert target.get_json_dict("sam3d") == {"repo_path": "/opt/sam3d", "compile": True}

    target.reset_to_defaults()
    assert target.get_theme() == ""
    assert target.get_setting("app/auto_save", True, bool) is False


# ---------------------------------------------------------------------------
# 2. Theme switching and System baseline restoration
# ---------------------------------------------------------------------------


def test_theme_apply_and_restore_system_style() -> None:
    app = _ensure_qapp()
    original_style = app.style().objectName() if app.style() is not None else ""
    try:
        assert gui_theme.normalize_theme_name("SYSTEM") == ""
        assert gui_theme.normalize_theme_name("Dark") == "dark"
        assert gui_theme.normalize_theme_name("unknown") == ""

        applied = gui_theme.apply_theme(app, "dark", refresh=False)
        assert applied == "dark"
        assert gui_theme.active_theme_name() == "dark"
        assert gui_theme.is_dark_theme(app) is True
        assert "QGroupBox::title" in app.styleSheet()
        dark_muted = gui_theme.semantic_color("muted")
        dark_error = gui_theme.semantic_color("error")

        gui_theme.apply_theme(app, "light", refresh=False)
        assert gui_theme.semantic_color("muted") != dark_muted
        assert gui_theme.semantic_color("error") != dark_error

        restored = gui_theme.apply_theme(app, "", refresh=False)
        assert restored == ""
        assert gui_theme.active_theme_name() == ""
        assert app.styleSheet() == ""
        if original_style:
            assert app.style().objectName().lower() == original_style.lower()
    finally:
        gui_theme.apply_theme(app, "", refresh=False)


# ---------------------------------------------------------------------------
# 3. Update history permission resilience & ProjectWorkflowMixin delegation
# ---------------------------------------------------------------------------


def test_update_history_handles_permission_error_on_exists(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    def _deny_exists(self) -> bool:
        raise PermissionError("blocked")

    monkeypatch.setattr(Path, "exists", _deny_exists)
    assert update_history.load_update_history() == []
    assert update_history.load_auto_update_state() == {}


def test_project_workflow_recent_delegates_to_settings_manager(tmp_path: Path) -> None:
    _ensure_qapp()

    class _Host(ProjectWorkflowMixin):
        def __init__(self) -> None:
            self.settings_manager = _make_settings_manager(tmp_path, "recent.ini")
            self.settings = self.settings_manager.qt_settings
            self.recentFiles = ["old.png"]
            self.maxRecent = 5
            self.menu_controller = SimpleNamespace(
                _populate_recent_menu=lambda: None,
            )
            self._status_bar = SimpleNamespace(showMessage=lambda *_a, **_k: None)

        def statusBar(self):
            return self._status_bar

        @staticmethod
        def tr(text: str) -> str:
            return text

    host = _Host()
    proj = tmp_path / "proj_a"
    proj.mkdir()
    host._record_recent_project(proj)
    assert any(entry["path"] == str(proj) for entry in host.get_recent_projects())
    assert any(
        entry["path"] == str(proj)
        for entry in host.settings_manager.get_recent_projects()
    )

    host.clear_recent_history()
    assert host.get_recent_projects() == []
    assert host.recentFiles == []


# ---------------------------------------------------------------------------
# 4. Tool dialogs & managers (Depth, SAM 3D, SAM 3, Optical Flow, DINO/PCA)
# ---------------------------------------------------------------------------


def test_depth_manager_persists_and_reloads_qsettings_and_dialog_defaults(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    qsettings = QtCore.QSettings(
        str(tmp_path / "depth.ini"), QtCore.QSettings.IniFormat
    )
    write_qsettings_json_dict(
        qsettings,
        "video_depth_anything",
        {"encoder": "vitl", "input_size": 700, "save_point_clouds": True},
    )

    window = SimpleNamespace(settings=qsettings, _config={})
    manager = DepthManager.__new__(DepthManager)
    QtCore.QObject.__init__(manager, None)
    manager.window = window

    resolved = manager.resolved_depth_config()
    assert resolved["encoder"] == "vitl"
    assert resolved["input_size"] == 700
    assert resolved["save_point_clouds"] is True

    dialog = DepthSettingsDialog(
        config={
            "encoder": "vitb",
            "input_size": 640,
            "save_point_clouds": False,
            "include_region_labels": True,
        }
    )
    try:
        assert dialog.include_region_chk.isEnabled() is False
        dialog.save_point_cloud_chk.setChecked(True)
        assert dialog.include_region_chk.isEnabled() is True

        dialog.reset_to_defaults()
        vals = dialog.values()
        assert vals["encoder"] == DEFAULT_DEPTH_CONFIG["encoder"]
        assert vals["input_size"] == DEFAULT_DEPTH_CONFIG["input_size"]
        assert vals["save_point_clouds"] is False
    finally:
        dialog.close()


def test_sam3d_manager_reads_persisted_qsettings_and_dialog_resets(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    qsettings = QtCore.QSettings(
        str(tmp_path / "sam3d.ini"), QtCore.QSettings.IniFormat
    )
    write_qsettings_json_dict(
        qsettings,
        "sam3d",
        {
            "repo_path": "/data/sam3d_repo",
            "checkpoint_tag": "v2",
            "compile": True,
            "seed": 7,
            "timeout_s": 900,
        },
    )

    window = SimpleNamespace(settings=qsettings, _config={})
    manager = Sam3DManager.__new__(Sam3DManager)
    QtCore.QObject.__init__(manager, None)
    manager.window = window

    cfg = manager._sam3d_client_config()
    assert cfg.repo_path == Path("/data/sam3d_repo")
    assert cfg.checkpoint_tag == "v2"
    assert cfg.compile is True
    assert cfg.seed == 7
    assert cfg.timeout_s == 900

    dialog = Sam3DSettingsDialog(config={"repo_path": "/custom", "compile": True})
    try:
        dialog.reset_to_defaults()
        vals = dialog.values()
        assert vals["checkpoint_tag"] == DEFAULT_SAM3D_CONFIG["checkpoint_tag"]
        assert vals["compile"] is False
        assert vals["seed"] == DEFAULT_SAM3D_CONFIG["seed"]
    finally:
        dialog.close()


def test_sam3_manager_atomic_persist_and_apply_runtime_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ensure_qapp()
    _isolate_home(monkeypatch, tmp_path)
    cfg_file = tmp_path / ".labelmerc"
    cfg_file.write_text("existing_key: 123\n", encoding="utf-8")

    manager = Sam3Manager.__new__(Sam3Manager)
    base_cfg: dict = {}

    manager.apply_runtime_settings(
        {
            "compile_model": True,
            "max_num_objects": 32,
            "multiplex_count": 8,
            "boundary_mask_match_iou_threshold": 0.42,
            "score_threshold_detection": 0.0,
        },
        base_cfg,
        persist=True,
    )

    assert manager.compile_model is True
    assert manager.max_num_objects == 32
    assert manager.multiplex_count == 8
    assert abs(float(manager.boundary_mask_match_iou_threshold) - 0.42) < 1e-6
    assert float(manager.score_threshold_detection) == 0.0
    assert base_cfg["sam3"]["max_num_objects"] == 32

    saved_text = cfg_file.read_text(encoding="utf-8")
    assert "existing_key: 123" in saved_text
    assert "max_num_objects: 32" in saved_text


def test_optical_flow_dialog_preserves_zero_and_resets() -> None:
    _ensure_qapp()
    dialog = FlowOptionsDialog(
        default_opacity=0,
        default_backend="raft",
        default_raft_model="large",
    )
    try:
        assert dialog.opacity_slider.value() == 0
        assert "raft" in dialog.backend_combo.currentText().lower()

        dialog.reset_to_defaults()
        dialog.accept()
        vals = dialog.values()
        assert vals is not None
        backend, raft_model, viz, opacity, *_rest = vals
        assert backend == "farneback"
        assert raft_model == "small"
        assert viz == "hsv"
        assert opacity == 70
    finally:
        dialog.close()


def test_viewer_tools_pca_settings_delegates_to_dino_controller_and_refreshes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ensure_qapp()
    delegated: list[bool] = []

    class _ViewerHost(ViewerToolsMixin):
        def ensure_dino_controller(self):
            return SimpleNamespace(open_pca_map_settings=lambda: delegated.append(True))

    ViewerToolsMixin._open_pca_map_settings(_ViewerHost())
    assert delegated == [True]

    refreshed: list[bool] = []
    qsettings = QtCore.QSettings(str(tmp_path / "dino.ini"), QtCore.QSettings.IniFormat)
    window = QtWidgets.QWidget()
    window.settings = qsettings
    window.pca_map_model = "dinov2"
    window.pca_map_alpha = 0.65
    window.pca_map_clusters = 0
    window.pca_map_action = QtWidgets.QAction(window)
    window.pca_map_action.setCheckable(True)
    window.pca_map_action.setChecked(True)
    window.canvas = SimpleNamespace(update=lambda: None)
    window.statusBar = lambda: SimpleNamespace(showMessage=lambda *_a, **_k: None)

    controller = DinoController(window)
    monkeypatch.setattr(controller, "request_pca_map", lambda: refreshed.append(True))

    def _fake_exec(dlg: QtWidgets.QDialog) -> int:
        spins = dlg.findChildren(QtWidgets.QSpinBox)
        assert spins and spins[0].maximum() == 32
        spins[0].setValue(24)
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(QtWidgets.QDialog, "exec_", _fake_exec)
    try:
        controller.open_pca_map_settings()
        assert window.pca_map_clusters == 24
        assert int(qsettings.value("pca_map/clusters")) == 24
        assert refreshed == [True]
    finally:
        window.close()


# ---------------------------------------------------------------------------
# 5. Settings Profile Flow & WorkspaceMemoryAdapter.delete_settings_profile
# ---------------------------------------------------------------------------


def test_save_settings_profile_dialog_validation_and_extraction() -> None:
    _ensure_qapp()
    dialog = spf.SaveSettingsProfileDialog(
        None,
        panel_label="Optical Flow",
        payload={"backend": "raft", "opacity": 75},
    )
    try:
        dialog._on_accept()
        assert not dialog.error_label.isHidden()
        assert "enter a profile name" in dialog.error_label.text().lower()
        assert dialog.result() != QtWidgets.QDialog.Accepted

        dialog.name_edit.setText("High Precision RAFT")
        dialog.tags_edit.setText("raft, fast , ")
        dialog.context_edit.setText("60fps arena")
        dialog._on_accept()
        assert dialog.result() == QtWidgets.QDialog.Accepted
        assert dialog.profile_name() == "High Precision RAFT"
        assert dialog.tags() == ["raft", "fast"]
        assert dialog.context() == "60fps arena"
        assert '"backend": "raft"' in dialog.preview_text.toPlainText()
    finally:
        dialog.close()


def test_apply_advanced_profile_defaults_and_sam3_runtime_sync(tmp_path: Path) -> None:
    _ensure_qapp()
    sam3_calls: list[dict] = []
    window = SimpleNamespace(
        settings=QtCore.QSettings(
            str(tmp_path / "prof.ini"), QtCore.QSettings.IniFormat
        ),
        _config={},
        tracker_runtime_config=SimpleNamespace(),
        sam3_manager=SimpleNamespace(
            apply_runtime_settings=lambda runtime, cfg, persist=False: (
                sam3_calls.append(dict(runtime)),
                cfg.setdefault("sam3", {}).update(runtime),
            )
        ),
        statusBar=lambda: SimpleNamespace(showMessage=lambda *_a, **_k: None),
    )

    # Verify canonical defaults when collecting from a fresh window
    defaults_payload = spf._collect_advanced_parameters(SimpleNamespace())
    assert float(defaults_payload["epsilon_for_polygon"]) == 2.0
    assert (
        isinstance(defaults_payload["t_max_value"], int)
        and defaults_payload["t_max_value"] == 5
    )

    profile = SettingsProfile(
        name="Clean Defaults",
        workflow="advanced_parameters",
        settings={
            "epsilon_for_polygon": 3.5,
            "t_max_value": 12,
            "tracker_runtime_config": {
                "patch_model_name": "facebook/dinov3-vitl16-pretrain-lvd1689m"
            },
            "sam3_runtime": {"max_num_objects": 24},
        },
    )
    assert spf.apply_settings_profile(window, profile) is True
    assert float(window.epsilon_for_polygon) == 3.5
    assert isinstance(window.t_max_value, int) and window.t_max_value == 12
    assert sam3_calls == [{"max_num_objects": 24}]
    assert window.patch_similarity_model == "facebook/dinov3-vitl16-pretrain-lvd1689m"
    assert (
        window.settings.value("patch_similarity/model")
        == "facebook/dinov3-vitl16-pretrain-lvd1689m"
    )


def test_settings_profile_manager_widget_filter_apply_and_delete(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ensure_qapp()
    p1 = SettingsProfile(
        id="prof-1",
        name="Fast Farneback",
        workflow="optical_flow",
        settings={"backend": "farneback", "opacity": 50},
        tags=["fast"],
    )
    p2 = SettingsProfile(
        id="prof-2",
        name="Deep Metric Depth",
        workflow="video_depth_anything",
        settings={"encoder": "vitl", "metric": True},
        tags=["3d"],
    )
    stored = [p1, p2]
    deleted_ids: list[str] = []

    class _Adapter:
        def retrieve_settings_profiles(self, workflow=None, query="", top_k=50):
            _ = top_k
            items = list(stored)
            if workflow:
                items = [p for p in items if p.workflow == workflow]
            if query:
                q = str(query).lower()
                items = [
                    p
                    for p in items
                    if q in p.name.lower() or any(q in t.lower() for t in p.tags)
                ]
            return items

        def delete_settings_profile(self, profile_id: str) -> bool:
            deleted_ids.append(profile_id)
            before = len(stored)
            stored[:] = [p for p in stored if p.id != profile_id]
            return len(stored) < before

    window = SimpleNamespace(
        settings=QtCore.QSettings(
            str(tmp_path / "mgr.ini"), QtCore.QSettings.IniFormat
        ),
        _config={},
        optical_flow_manager=SimpleNamespace(
            backend=None,
            set_backend=lambda b: None,
        ),
        statusBar=lambda: SimpleNamespace(showMessage=lambda *_a, **_k: None),
    )

    monkeypatch.setattr(spf, "_workspace_adapter", lambda _w: _Adapter())
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "question",
        lambda *_a, **_k: QtWidgets.QMessageBox.Yes,
    )

    dlg = SettingsProfileManagerDialog(window)
    try:
        mgr = dlg.manager_widget
        assert mgr.profile_list.count() == 2

        idx = mgr.workflow_combo.findData("video_depth_anything")
        mgr.workflow_combo.setCurrentIndex(idx)
        assert mgr.profile_list.count() == 1
        assert "Deep Metric Depth" in mgr.profile_list.item(0).text()
        assert "Depth" in mgr.meta_label.text()
        assert "3d" in mgr.meta_label.text()
        assert '"encoder": "vitl"' in mgr.preview_edit.toPlainText()

        mgr.apply_selected()
        assert window._config["video_depth_anything"]["encoder"] == "vitl"

        mgr.delete_selected()
        assert deleted_ids == ["prof-2"]
        assert mgr.profile_list.count() == 0
    finally:
        dlg.close()


def test_workspace_memory_adapter_delete_settings_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deleted: list[str] = []
    monkeypatch.setattr(
        workspace_adapter_module,
        "get_memory_service",
        lambda: SimpleNamespace(
            delete_memory=lambda memory_id: deleted.append(memory_id) or True
        ),
    )
    adapter = WorkspaceMemoryAdapter(workspace_id="ws-test")
    assert adapter.delete_settings_profile("prof-xyz") is True
    assert deleted == ["prof-xyz"]
    assert adapter.delete_settings_profile("   ") is False


# ---------------------------------------------------------------------------
# 6. AdvancedParametersDialog falsy-zero, presets, dependent controls, reset
# ---------------------------------------------------------------------------


def test_advanced_parameters_dialog_preserves_falsy_zeros_and_presets() -> None:
    _ensure_qapp()
    dialog = AdvancedParametersDialog(
        sam3_runtime={
            "score_threshold_detection": 0.0,
            "new_det_thresh": 0.0,
            "agent_det_thresh": 0.0,
        }
    )
    try:
        assert float(dialog.sam3_score_thresh_spinbox.value()) == 0.0
        assert float(dialog.sam3_new_det_thresh_spinbox.value()) == 0.0
        assert float(dialog.sam3_agent_det_thresh_spinbox.value()) == 0.0

        # Dependent controls
        dialog.mask_enforce_checkbox.setChecked(False)
        assert dialog.mask_enforce_radius_spinbox.isEnabled() is False
        assert dialog.mask_enforce_reject_checkbox.isEnabled() is False
        dialog.mask_enforce_checkbox.setChecked(True)
        assert dialog.mask_enforce_radius_spinbox.isEnabled() is True
        assert dialog.mask_enforce_reject_checkbox.isEnabled() is True

        dialog.sam3_explicit_reseed_checkbox.setChecked(False)
        assert dialog.sam3_boundary_mask_match_iou_spinbox.isEnabled() is False
        dialog.sam3_explicit_reseed_checkbox.setChecked(True)
        assert dialog.sam3_boundary_mask_match_iou_spinbox.isEnabled() is True

        # Selecting a preset then manually editing a tracker control marks preset as <custom>
        if dialog.tracker_preset_combo.count() > 1:
            dialog.tracker_preset_combo.setCurrentIndex(1)
            assert (
                dialog.tracker_preset_combo.currentText()
                != dialog._CUSTOM_TRACKER_PRESET
            )
            dialog.mask_enforce_checkbox.setChecked(
                not dialog.mask_enforce_checkbox.isChecked()
            )
            assert (
                dialog.tracker_preset_combo.currentText()
                == dialog._CUSTOM_TRACKER_PRESET
            )

        # Restore defaults
        dialog.reset_to_defaults()
        assert float(dialog.epsilon_spinbox.value()) == 2.0
        assert int(dialog.t_max_spinbox.value()) == 5
        assert dialog.cpu_only_checkbox.isChecked() is False
    finally:
        dialog.close()


# ---------------------------------------------------------------------------
# 7. LLMSettingsDialog, TTS tab, Box URL validation, Voice Studio cancel-safety
# ---------------------------------------------------------------------------


def test_llm_settings_dialog_box_url_validation_tts_reload_and_closing_guard(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ensure_qapp()
    _isolate_home(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "annolid.gui.widgets.llm_settings_dialog.detect_openai_codex_auth_state",
        lambda: {"authenticated": False},
    )
    warnings: list[str] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda _p, title, _msg: warnings.append(str(title)),
    )
    tts_saves: list[dict] = []
    monkeypatch.setattr(
        "annolid.gui.widgets.llm_settings_dialog.save_tts_settings",
        lambda payload: tts_saves.append(dict(payload)),
    )

    dialog = LLMSettingsDialog(None, settings=llm_settings_module.default_settings())
    try:
        # Reject non-http Box authorize URL during accept() and browser open
        dialog.box_authorize_base_url_edit.setText("file:///etc/passwd")
        assert dialog._validate_endpoint_fields() is False
        assert warnings and "Box" in warnings[-1]

        opened_urls: list[str] = []
        monkeypatch.setattr(
            "webbrowser.open", lambda url: opened_urls.append(str(url)) or True
        )
        dialog._open_box_auth_url()
        assert opened_urls == []

        # TTS engine selection enables/disables engine groups and reloads all NeuTTS fields
        apply_tts_settings_to_form(
            dialog,
            {
                "engine": "neutts",
                "neutts_model": "neutts-2e",
                "neutts_speaker": "emily",
                "neutts_emotion": "happy",
                "neutts_ref_audio_path": "/voices/mouse.wav",
                "neutts_ref_text": "Reference sample from the lab.",
                "neutts_codec_repo": "neuphonic/distill-neucodec",
                "neutts_device": "cpu",
                "neutts_speed": 1.15,
                "neutts_auto_detect_language": False,
            },
        )
        collected = collect_tts_form(dialog)
        assert collected["engine"] == "neutts"
        assert collected["neutts_model"] == "neutts-2e"
        assert collected["neutts_speaker"] == "emily"
        assert collected["neutts_emotion"] == "happy"
        assert collected["neutts_ref_audio_path"] == "/voices/mouse.wav"
        assert collected["neutts_ref_text"] == "Reference sample from the lab."
        assert collected["neutts_codec_repo"] == "neuphonic/distill-neucodec"
        assert collected["neutts_device"] == "cpu"
        assert abs(float(collected["neutts_speed"]) - 1.15) < 1e-6
        assert collected["neutts_auto_detect_language"] is False
        assert dialog._tts_neutts_group.isEnabled() is True
        assert dialog._tts_kokoro_group.isEnabled() is False

        # Voice Studio cancel must NOT prematurely save unsaved TTS edits
        class _FakeStudio:
            def __init__(self, parent=None, **_kwargs):
                _ = parent

            def exec_(self):
                return QtWidgets.QDialog.Rejected

        import annolid.gui.widgets.voice_studio_dialog as vsd

        monkeypatch.setattr(vsd, "VoiceStudioDialog", _FakeStudio)
        dialog._open_voice_studio_from_dialog()
        assert tts_saves == []

        # Closing guard prevents late Box callback from mutating widgets or showing dialogs
        info_calls: list[str] = []
        monkeypatch.setattr(
            QtWidgets.QMessageBox,
            "information",
            lambda _p, title, _msg: info_calls.append(str(title)),
        )
        dialog.box_auth_button.setEnabled(False)
        dialog._closing = True
        dialog._on_box_auth_completed({"ok": True})
        assert dialog.box_auth_button.isEnabled() is False
        assert info_calls == []
    finally:
        dialog.close()


def test_apply_llm_settings_to_chat_owner_syncs_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ensure_qapp()
    _isolate_home(monkeypatch, tmp_path)
    events: list[str] = []
    selector = QtWidgets.QComboBox()
    selector.addItem("Ollama", "ollama")
    selector.addItem("Anthropic", "anthropic")

    owner = SimpleNamespace(
        llm_settings=llm_settings_module.default_settings(),
        selected_provider="ollama",
        selected_model="old-model",
        provider_selector=selector,
        _populate_provider_selector=lambda: events.append("populate"),
        _update_model_selector=lambda: events.append("models"),
        _persist_state=lambda: events.append("persist"),
        _refresh_header_chips=lambda: events.append("chips"),
    )

    updated = llm_settings_module.default_settings()
    updated["provider"] = "anthropic"
    updated["last_models"]["anthropic"] = "claude-sonnet-4-5"

    apply_llm_settings_to_chat_owner(
        owner,
        updated,
        after_apply=lambda: events.append("after_apply"),
    )
    assert owner.selected_provider == "anthropic"
    assert owner.selected_model == "claude-sonnet-4-5"
    assert events == ["populate", "after_apply", "models", "persist", "chips"]


# ---------------------------------------------------------------------------
# 8. PreferencesDialog, SettingsTimelineMixin, and MenuController integration
# ---------------------------------------------------------------------------


def test_preferences_dialog_and_settings_timeline_mixin_end_to_end(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = _ensure_qapp()
    _isolate_home(monkeypatch, tmp_path)

    class _MainWin(SettingsTimelineMixin, QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.settings_manager = _make_settings_manager(tmp_path, "prefs.ini")
            self.settings = self.settings_manager.qt_settings
            self._config = {"auto_save": False}
            self.actions = SimpleNamespace(
                saveAuto=QtWidgets.QAction(self),
                displayZonesAllFrames=QtWidgets.QAction(self),
            )
            self.actions.saveAuto.setCheckable(True)
            self.actions.displayZonesAllFrames.setCheckable(True)
            self._theme_actions = {
                "": QtWidgets.QAction("System", self, checkable=True),
                "light": QtWidgets.QAction("Light", self, checkable=True),
                "dark": QtWidgets.QAction("Dark", self, checkable=True),
                "modern": QtWidgets.QAction("Modern", self, checkable=True),
            }
            self._agent_mode_enabled = True
            self._show_embedding_search = False
            self._show_pose_edges = True
            self._show_pose_bboxes = True
            self._save_pose_bbox = True
            self._display_zones_on_all_frames = True
            self.canvas = SimpleNamespace(
                setShowPoseEdges=lambda v: None,
                setShowPoseBBoxes=lambda v: None,
            )
            self.menu_controller = SimpleNamespace(_actions={})
            self.cache_policy = {"max_entries": 24, "max_size_gb": 8}
            self.auto_save_toggles: list[bool] = []

        def _on_auto_save_toggled(self, checked: bool) -> None:
            self.auto_save_toggles.append(bool(checked))

        def largeImageCachePolicy(self):
            return dict(self.cache_policy)

        def setLargeImageCachePolicy(self, *, max_entries: int, max_size_gb: int):
            self.cache_policy = {
                "max_entries": int(max_entries),
                "max_size_gb": int(max_size_gb),
            }
            self.settings.setValue("large_image_cache/max_entries", int(max_entries))
            self.settings.setValue("large_image_cache/max_size_gb", int(max_size_gb))

    win = _MainWin()
    try:
        dialog = PreferencesDialog(win, parent=win)
        try:
            # Change theme, auto-save, zones, and cache policy
            dark_idx = dialog.theme_combo.findData("dark")
            assert dark_idx >= 0
            dialog.theme_combo.setCurrentIndex(dark_idx)
            dialog.auto_save_checkbox.setChecked(True)
            dialog.restore_last_file_checkbox.setChecked(False)
            dialog.zones_all_frames_checkbox.setChecked(False)
            dialog.cache_max_entries_spin.setValue(48)
            dialog.cache_max_size_gb_spin.setValue(16)

            dialog.apply_changes()

            assert win.settings_manager.get_theme() == "dark"
            assert win._theme_actions["dark"].isChecked() is True
            assert win._theme_actions[""].isChecked() is False
            assert win._config["auto_save"] is True
            assert win.actions.saveAuto.isChecked() is True
            assert win._display_zones_on_all_frames is False
            assert win.cache_policy == {"max_entries": 48, "max_size_gb": 16}

            # Export and reset, then import back via Backup & Reset page
            backup_file = tmp_path / "exported_prefs.json"
            monkeypatch.setattr(
                QtWidgets.QFileDialog,
                "getSaveFileName",
                lambda *_a, **_k: (str(backup_file), "JSON Files (*.json)"),
            )
            assert dialog._export_settings() is True
            assert backup_file.exists()

            monkeypatch.setattr(
                QtWidgets.QMessageBox,
                "question",
                lambda *_a, **_k: QtWidgets.QMessageBox.Yes,
            )
            assert dialog._reset_settings_to_defaults() is True
            assert win.settings_manager.get_theme() == ""
            assert win._theme_actions[""].isChecked() is True
            assert win.cache_policy == {"max_entries": 24, "max_size_gb": 8}
            assert win.auto_save_toggles[-1] is False

            monkeypatch.setattr(
                QtWidgets.QFileDialog,
                "getOpenFileName",
                lambda *_a, **_k: (str(backup_file), "JSON Files (*.json)"),
            )
            assert dialog._import_settings() is True
            assert win.settings_manager.get_theme() == "dark"
            assert win._theme_actions["dark"].isChecked() is True
            assert win.cache_policy == {"max_entries": 48, "max_size_gb": 16}
            assert win.auto_save_toggles[-1] is True
        finally:
            dialog.close()
    finally:
        gui_theme.apply_theme(app, "", refresh=False)
        win.close()


def test_settings_timeline_mixin_open_ai_model_settings_accepts_qaction_bool_and_syncs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ensure_qapp()
    _isolate_home(monkeypatch, tmp_path)

    refreshed_widgets: list[object] = []

    class _FakeLLMDialog:
        def __init__(self, _parent, settings=None):
            self._settings = dict(settings or {})
            self.focused: list[str] = []

        def focus_tab(self, name: str):
            self.focused.append(name)

        def exec_(self):
            return QtWidgets.QDialog.Accepted

        def get_settings(self):
            out = dict(self._settings)
            out["provider"] = "openai"
            return out

    monkeypatch.setattr(
        "annolid.gui.widgets.llm_settings_dialog.LLMSettingsDialog",
        _FakeLLMDialog,
    )
    monkeypatch.setattr(
        "annolid.gui.widgets.provider_runtime_sync.refresh_runtime_llm_settings",
        lambda widget, **_k: refreshed_widgets.append(widget),
    )

    class _Win(SettingsTimelineMixin, QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.ai_chat_manager = SimpleNamespace(ai_chat_widget=object())
            self.caption_widget = object()

    win = _Win()
    try:
        # Simulate QAction.triggered(bool) passing positional False
        assert win.open_ai_model_settings(False) is True
        assert refreshed_widgets == [
            win.ai_chat_manager.ai_chat_widget,
            win.caption_widget,
        ]
    finally:
        win.close()


def test_menu_controller_settings_actions_include_preferences_ai_and_profiles() -> None:
    _ensure_qapp()

    class _Win(QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.actions = SimpleNamespace()
            self.menus = SimpleNamespace()

    win = _Win()
    ctrl = MenuController(win)
    specs = ctrl._settings_profile_action_specs()
    assert set(specs.keys()) == set(spf.WORKFLOW_LABELS.keys())
    win.close()


def test_agent_config_loader_and_label_collection_handle_permission_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ensure_qapp()
    monkeypatch.setenv("HOME", str(tmp_path))

    from annolid.core.agent.config.loader import load_config
    from annolid.gui.widgets.label_collection_dialog import LabelCollectionDialog

    def _deny_exists(self) -> bool:
        raise PermissionError("blocked")

    monkeypatch.setattr(Path, "exists", _deny_exists)

    cfg = load_config(tmp_path / "blocked" / "config.json")
    assert cfg is not None

    qsettings = QtCore.QSettings(
        str(tmp_path / "label_collect.ini"), QtCore.QSettings.IniFormat
    )
    dlg = LabelCollectionDialog(settings=qsettings)
    try:
        assert "unreadable path" in dlg.status_label.text().lower()
    finally:
        dlg.close()


def test_preferences_dialog_wraps_plain_qsettings_for_backup_and_reset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ensure_qapp()
    _isolate_home(monkeypatch, tmp_path)
    qsettings = QtCore.QSettings(
        str(tmp_path / "plain_qsettings.ini"), QtCore.QSettings.IniFormat
    )
    qsettings.setValue("ui/theme", "light")
    window = SimpleNamespace(settings=qsettings, _config={})

    dialog = PreferencesDialog(window)
    try:
        export_path = tmp_path / "plain_export.json"
        monkeypatch.setattr(
            QtWidgets.QFileDialog,
            "getSaveFileName",
            lambda *_a, **_k: (str(export_path), "JSON Files (*.json)"),
        )
        assert dialog._export_settings() is True
        assert (
            json.loads(export_path.read_text(encoding="utf-8"))["ui/theme"] == "light"
        )
    finally:
        dialog.close()
