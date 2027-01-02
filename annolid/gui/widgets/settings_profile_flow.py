from __future__ import annotations

from dataclasses import asdict, is_dataclass
import json
import logging
from typing import Callable, Optional

from qtpy import QtCore, QtWidgets

from annolid.features.dino_models import resolve_dino_model_id
from annolid.gui.managers.settings_manager import write_qsettings_json_dict
from annolid.gui.widgets.settings_ui_shared import (
    apply_status_label_tone,
    fit_dialog_geometry,
    make_hint_label,
)
from annolid.domain.memory.settings_model import SettingsProfile
from annolid.motion.optical_flow import (
    OpticalFlowPreferences,
    coerce_bool,
    normalize_optical_flow_backend,
)
from annolid.services.memory.workspace import WorkspaceMemoryAdapter

logger = logging.getLogger(__name__)

WORKFLOW_LABELS: dict[str, str] = {
    "advanced_parameters": "Advanced Parameters",
    "optical_flow": "Optical Flow",
    "video_depth_anything": "Depth",
    "sam3d": "SAM 3D",
    "patch_similarity": "Patch Similarity",
    "pca_map": "PCA Feature Map",
}


def _show_status(window, text: str, timeout_ms: int = 3500) -> None:
    try:
        status_bar = window.statusBar()
        if status_bar is not None:
            status_bar.showMessage(text, timeout_ms)
    except (AttributeError, RuntimeError, TypeError):
        logger.debug("Could not display status message %r", text, exc_info=True)


def _workspace_adapter(window) -> WorkspaceMemoryAdapter:
    workspace_id = str(getattr(window, "memory_workspace_id", "") or "default")
    return WorkspaceMemoryAdapter(workspace_id)


def _choose_profile_dialog(
    parent,
    profiles: list[SettingsProfile],
    panel_label: str,
) -> Optional[SettingsProfile]:
    if not profiles:
        QtWidgets.QMessageBox.information(
            parent,
            "No profile found",
            f"No saved settings profile found for {panel_label}.",
        )
        return None

    labels = [
        f"{idx + 1}. {profile.name} ({profile.workflow})"
        for idx, profile in enumerate(profiles)
    ]

    selected, ok = QtWidgets.QInputDialog.getItem(
        parent,
        f"Apply {panel_label} profile",
        "Choose a saved profile:",
        labels,
        0,
        False,
    )
    if not ok:
        return None
    try:
        selected_index = labels.index(str(selected))
    except ValueError:
        return None
    return profiles[selected_index]


def _persist_qsettings(window, key: str, value) -> None:
    settings = getattr(window, "settings", None)
    if isinstance(settings, QtCore.QSettings):
        settings.setValue(key, value)


def _tracker_config_payload(runtime) -> dict:
    if runtime is None:
        return {}
    if is_dataclass(runtime):
        payload = asdict(runtime)
    else:
        payload = {
            key: value
            for key, value in vars(runtime).items()
            if not str(key).startswith("_")
        }
    for transient_key in ("progress_hook", "error_hook", "analytics_hook"):
        payload.pop(transient_key, None)
    return payload


def _apply_advanced_parameters(window, profile: SettingsProfile) -> None:
    payload = dict(profile.settings or {})
    bool_keys = {
        "automatic_pause_enabled",
        "use_cpu_only",
        "save_video_with_color_mask",
        "auto_recovery_missing_instances",
        "follow_prediction_progress",
    }
    float_keys = {
        "epsilon_for_polygon",
        "videomt_mask_threshold",
        "videomt_logit_threshold",
        "videomt_seed_iou_threshold",
    }
    int_keys = {
        "t_max_value",
        "videomt_window",
        "videomt_input_height",
        "videomt_input_width",
    }

    if "optical_flow_enabled" in payload:
        enabled_val = coerce_bool(payload["optical_flow_enabled"], True)
        if getattr(window, "optical_flow_manager", None):
            window.optical_flow_manager.set_compute_optical_flow(enabled_val)
        else:
            setattr(window, "compute_optical_flow", enabled_val)
            _persist_qsettings(window, "optical_flow/compute", enabled_val)
    if "optical_flow_backend" in payload:
        backend_val = normalize_optical_flow_backend(payload["optical_flow_backend"])
        if getattr(window, "optical_flow_manager", None):
            window.optical_flow_manager.set_backend(backend_val)
        else:
            setattr(window, "optical_flow_backend", backend_val)
            _persist_qsettings(window, "optical_flow/backend", backend_val)

    for key in bool_keys:
        if key in payload:
            value = bool(payload[key])
            if key == "follow_prediction_progress":
                setattr(window, "_follow_prediction_progress", value)
            else:
                setattr(window, key, value)

    for key in float_keys:
        if key in payload and payload[key] is not None:
            setattr(window, key, float(payload[key]))

    for key in int_keys:
        if key in payload and payload[key] is not None:
            setattr(window, key, int(round(float(payload[key]))))

    tracker_cfg = payload.get("tracker_runtime_config")
    if isinstance(tracker_cfg, dict) and hasattr(window, "tracker_runtime_config"):
        for key, value in tracker_cfg.items():
            setattr(window.tracker_runtime_config, key, value)
        raw_dino = tracker_cfg.get(
            "patch_model_name", tracker_cfg.get("dinov3_model_name", "")
        )
        if str(raw_dino or "").strip():
            resolved_dino = resolve_dino_model_id(str(raw_dino))
            if resolved_dino:
                setattr(
                    window.tracker_runtime_config, "patch_model_name", resolved_dino
                )
                setattr(
                    window.tracker_runtime_config, "dinov3_model_name", resolved_dino
                )
                window.patch_similarity_model = resolved_dino
                _persist_qsettings(window, "patch_similarity/model", resolved_dino)

    if "cutie_weights_override" in payload or (
        isinstance(tracker_cfg, dict) and "cutie_weights_path" in tracker_cfg
    ):
        raw_cutie_override = payload.get(
            "cutie_weights_override",
            tracker_cfg.get("cutie_weights_path")
            if isinstance(tracker_cfg, dict)
            else None,
        )
        cleaned_override = str(raw_cutie_override or "").strip() or None
        prev_override = getattr(window, "cutie_weights_override", None)
        setattr(window, "cutie_weights_override", cleaned_override)
        if hasattr(window, "tracker_runtime_config"):
            window.tracker_runtime_config.cutie_weights_path = cleaned_override
        if cleaned_override != prev_override:
            setattr(window, "_tracking_processor_cache_key_value", None)
        _persist_qsettings(window, "cutie/weights_override", cleaned_override or "")

    sam3_runtime = payload.get("sam3_runtime")
    if isinstance(sam3_runtime, dict):
        sam3_manager = getattr(window, "sam3_manager", None)
        apply_runtime = getattr(sam3_manager, "apply_runtime_settings", None)
        if callable(apply_runtime):
            apply_runtime(sam3_runtime, window._config, persist=False)
        else:
            window._config.setdefault("sam3", {}).update(sam3_runtime)
        write_qsettings_json_dict(
            getattr(window, "settings", None), "sam3", sam3_runtime
        )


def _apply_optical_flow(window, profile: SettingsProfile) -> None:
    payload = dict(profile.settings or {})
    prefs = OpticalFlowPreferences.from_source(payload)
    manager = getattr(window, "optical_flow_manager", None)

    if manager is not None and callable(getattr(manager, "apply_preferences", None)):
        manager.apply_preferences(prefs, persist=True, refresh_overlay=True)
        return

    if manager is not None and callable(getattr(manager, "set_backend", None)):
        manager.set_backend(prefs.backend)
    prefs.apply_to_target(window)
    for key, value in prefs.qsettings_items():
        _persist_qsettings(window, key, value)
    flow_tool = getattr(manager, "optical_flow_tool", None)
    if flow_tool is not None and callable(
        getattr(flow_tool, "refresh_current_frame_overlay", None)
    ):
        flow_tool.refresh_current_frame_overlay()


def _apply_depth(window, profile: SettingsProfile) -> None:
    payload = dict(profile.settings or {})
    window._config.setdefault("video_depth_anything", {}).update(payload)
    write_qsettings_json_dict(
        getattr(window, "settings", None),
        "video_depth_anything",
        window._config["video_depth_anything"],
    )
    manager = getattr(window, "depth_manager", None)
    if manager is not None and callable(
        getattr(manager, "invalidate_overlay_cache", None)
    ):
        manager.invalidate_overlay_cache(refresh=True)


def _apply_sam3d(window, profile: SettingsProfile) -> None:
    payload = dict(profile.settings or {})
    window._config.setdefault("sam3d", {}).update(payload)
    write_qsettings_json_dict(
        getattr(window, "settings", None),
        "sam3d",
        window._config["sam3d"],
    )


def _apply_patch_similarity(window, profile: SettingsProfile) -> None:
    payload = dict(profile.settings or {})
    raw_model = payload.get("model", payload.get("patch_similarity/model", ""))
    model = resolve_dino_model_id(raw_model) if str(raw_model or "").strip() else ""
    alpha = float(payload.get("alpha", payload.get("patch_similarity/alpha", 0.55)))
    if model:
        window.patch_similarity_model = model
    window.patch_similarity_alpha = min(max(alpha, 0.05), 1.0)
    _persist_qsettings(window, "patch_similarity/model", window.patch_similarity_model)
    _persist_qsettings(window, "patch_similarity/alpha", window.patch_similarity_alpha)


def _apply_pca_map(window, profile: SettingsProfile) -> None:
    payload = dict(profile.settings or {})
    raw_model = payload.get("model", payload.get("pca_map/model", ""))
    model = resolve_dino_model_id(raw_model) if str(raw_model or "").strip() else ""
    alpha = float(payload.get("alpha", payload.get("pca_map/alpha", 0.65)))
    clusters = int(payload.get("clusters", payload.get("pca_map/clusters", 0)))
    if model:
        window.pca_map_model = model
    window.pca_map_alpha = min(max(alpha, 0.05), 1.0)
    window.pca_map_clusters = max(0, clusters)
    _persist_qsettings(window, "pca_map/model", window.pca_map_model)
    _persist_qsettings(window, "pca_map/alpha", window.pca_map_alpha)
    _persist_qsettings(window, "pca_map/clusters", window.pca_map_clusters)
    pca_action = getattr(window, "pca_map_action", None)
    if pca_action is not None and callable(getattr(pca_action, "isChecked", None)):
        if pca_action.isChecked():
            req = getattr(window, "_request_pca_map", None)
            if callable(req):
                req()


_APPLIERS: dict[str, Callable[[object, SettingsProfile], None]] = {
    "advanced_parameters": _apply_advanced_parameters,
    "optical_flow": _apply_optical_flow,
    "video_depth_anything": _apply_depth,
    "sam3d": _apply_sam3d,
    "patch_similarity": _apply_patch_similarity,
    "pca_map": _apply_pca_map,
}


def apply_settings_profile(window, profile: SettingsProfile) -> bool:
    """Apply a concrete SettingsProfile object directly to ``window``."""
    workflow = str(profile.workflow or "").strip()
    panel_label = WORKFLOW_LABELS.get(workflow, workflow)
    applier = _APPLIERS.get(workflow)
    if applier is None:
        QtWidgets.QMessageBox.warning(
            window,
            "Unsupported workflow",
            f"Profile apply is not implemented for workflow '{workflow}'.",
        )
        return False
    applier(window, profile)
    _show_status(window, f"Applied profile '{profile.name}' to {panel_label}.")
    return True


def apply_profile_for_workflow(
    window,
    workflow: str,
    panel_label: str,
) -> bool:
    adapter = _workspace_adapter(window)
    profiles = adapter.retrieve_settings_profiles(
        query="",
        top_k=100,
        workflow=workflow,
    )
    profile = _choose_profile_dialog(window, profiles, panel_label)
    if profile is None:
        return False
    applier = _APPLIERS.get(workflow)
    if applier is None:
        QtWidgets.QMessageBox.warning(
            window,
            "Unsupported workflow",
            f"Profile apply is not implemented for workflow '{workflow}'.",
        )
        return False
    applier(window, profile)
    _show_status(window, f"Applied profile '{profile.name}' to {panel_label}.")
    return True


def _collect_advanced_parameters(window) -> dict:
    tracker_cfg = _tracker_config_payload(
        getattr(window, "tracker_runtime_config", None)
    )
    sam3_manager = getattr(window, "sam3_manager", None)
    if sam3_manager is not None and callable(
        getattr(sam3_manager, "dialog_defaults", None)
    ):
        sam3_runtime = dict(
            sam3_manager.dialog_defaults(getattr(window, "_config", {}) or {}) or {}
        )
    else:
        sam3_runtime = dict((getattr(window, "_config", {}) or {}).get("sam3", {}))
    return {
        "epsilon_for_polygon": float(getattr(window, "epsilon_for_polygon", 2.0)),
        "t_max_value": int(round(float(getattr(window, "t_max_value", 5)))),
        "automatic_pause_enabled": bool(
            getattr(window, "automatic_pause_enabled", False)
        ),
        "use_cpu_only": bool(getattr(window, "use_cpu_only", False)),
        "save_video_with_color_mask": bool(
            getattr(window, "save_video_with_color_mask", False)
        ),
        "auto_recovery_missing_instances": bool(
            getattr(window, "auto_recovery_missing_instances", True)
        ),
        "follow_prediction_progress": bool(
            getattr(window, "_follow_prediction_progress", True)
        ),
        "videomt_mask_threshold": float(getattr(window, "videomt_mask_threshold", 0.5)),
        "videomt_logit_threshold": float(
            getattr(window, "videomt_logit_threshold", -2.0)
        ),
        "videomt_seed_iou_threshold": float(
            getattr(window, "videomt_seed_iou_threshold", 0.01)
        ),
        "videomt_window": int(getattr(window, "videomt_window", 8)),
        "videomt_input_height": int(getattr(window, "videomt_input_height", 0)),
        "videomt_input_width": int(getattr(window, "videomt_input_width", 0)),
        "optical_flow_enabled": bool(
            getattr(
                getattr(window, "optical_flow_manager", None),
                "compute_optical_flow",
                True,
            )
        ),
        "optical_flow_backend": str(
            getattr(
                getattr(window, "optical_flow_manager", None),
                "optical_flow_backend",
                "farneback",
            )
        ),
        "tracker_runtime_config": tracker_cfg,
        "cutie_weights_override": getattr(window, "cutie_weights_override", None),
        "sam3_runtime": sam3_runtime,
    }


def _collect_optical_flow(window) -> dict:
    return OpticalFlowPreferences.from_source(window).to_profile_dict()


def _collect_depth(window) -> dict:
    manager = getattr(window, "depth_manager", None)
    if manager is not None and callable(
        getattr(manager, "resolved_depth_config", None)
    ):
        return dict(manager.resolved_depth_config())
    return dict((getattr(window, "_config", {}) or {}).get("video_depth_anything", {}))


def _collect_sam3d(window) -> dict:
    manager = getattr(window, "sam3d_manager", None)
    if manager is not None and callable(
        getattr(manager, "resolved_sam3d_config", None)
    ):
        return dict(manager.resolved_sam3d_config())
    return dict((getattr(window, "_config", {}) or {}).get("sam3d", {}))


def _collect_patch_similarity(window) -> dict:
    return {
        "model": str(getattr(window, "patch_similarity_model", "")),
        "alpha": float(getattr(window, "patch_similarity_alpha", 0.55)),
    }


def _collect_pca_map(window) -> dict:
    return {
        "model": str(getattr(window, "pca_map_model", "")),
        "alpha": float(getattr(window, "pca_map_alpha", 0.65)),
        "clusters": int(getattr(window, "pca_map_clusters", 0)),
    }


_COLLECTORS: dict[str, Callable[[object], dict]] = {
    "advanced_parameters": _collect_advanced_parameters,
    "optical_flow": _collect_optical_flow,
    "video_depth_anything": _collect_depth,
    "sam3d": _collect_sam3d,
    "patch_similarity": _collect_patch_similarity,
    "pca_map": _collect_pca_map,
}


class SaveSettingsProfileDialog(QtWidgets.QDialog):
    """Single-form dialog for capturing a named settings profile with JSON preview."""

    def __init__(
        self,
        parent: Optional[QtWidgets.QWidget],
        *,
        panel_label: str,
        payload: dict,
        default_name: str = "",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Save {panel_label} Profile")
        self.setMinimumWidth(460)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)
        root.addWidget(
            make_hint_label(
                f"Save the current {panel_label.lower()} settings as a reusable workspace profile.",
                self,
            )
        )

        form = QtWidgets.QFormLayout()
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)

        self.name_edit = QtWidgets.QLineEdit(default_name, self)
        self.name_edit.setPlaceholderText("e.g. Rodent 30fps, High Contrast")
        form.addRow("Profile name:", self.name_edit)

        self.tags_edit = QtWidgets.QLineEdit(self)
        self.tags_edit.setPlaceholderText("Comma-separated tags (optional)")
        form.addRow("Tags:", self.tags_edit)

        self.context_edit = QtWidgets.QLineEdit(self)
        self.context_edit.setPlaceholderText(
            "Notes about camera, animal, or experiment (optional)"
        )
        form.addRow("Context:", self.context_edit)
        root.addLayout(form)

        preview_label = QtWidgets.QLabel("Captured settings preview:", self)
        root.addWidget(preview_label)

        self.preview_text = QtWidgets.QPlainTextEdit(self)
        self.preview_text.setReadOnly(True)
        self.preview_text.setMaximumHeight(160)
        self.preview_text.setPlainText(
            json.dumps(payload, indent=2, sort_keys=True, default=str)
        )
        root.addWidget(self.preview_text)

        self.error_label = QtWidgets.QLabel("", self)
        self.error_label.setWordWrap(True)
        apply_status_label_tone(self.error_label, "error", font_size_px=11)
        self.error_label.setVisible(False)
        root.addWidget(self.error_label)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel,
            parent=self,
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self.name_edit.setFocus()

    def _on_accept(self) -> None:
        if not self.profile_name():
            self.error_label.setText("Please enter a profile name.")
            self.error_label.setVisible(True)
            self.name_edit.setFocus()
            return
        self.accept()

    def profile_name(self) -> str:
        return str(self.name_edit.text() or "").strip()

    def tags(self) -> list[str]:
        return [
            part.strip()
            for part in str(self.tags_edit.text() or "").split(",")
            if part.strip()
        ]

    def context(self) -> Optional[str]:
        return str(self.context_edit.text() or "").strip() or None


def _prompt_save_profile_details(
    window,
    panel_label: str,
    payload: dict,
) -> Optional[tuple[str, list[str], Optional[str]]]:
    dialog = SaveSettingsProfileDialog(
        window if isinstance(window, QtWidgets.QWidget) else None,
        panel_label=panel_label,
        payload=payload,
    )
    if dialog.exec_() != QtWidgets.QDialog.Accepted:
        return None
    return dialog.profile_name(), dialog.tags(), dialog.context()


def save_current_profile_for_workflow(window, workflow: str, panel_label: str) -> bool:
    collector = _COLLECTORS.get(workflow)
    if collector is None:
        QtWidgets.QMessageBox.warning(
            window,
            "Unsupported workflow",
            f"Profile save is not implemented for workflow '{workflow}'.",
        )
        return False
    payload = collector(window)
    details = _prompt_save_profile_details(window, panel_label, payload)
    if details is None:
        return False
    profile_name, tags, context = details
    if not profile_name:
        QtWidgets.QMessageBox.information(
            window,
            "Profile name required",
            "Please provide a profile name.",
        )
        return False
    profile = SettingsProfile(
        name=profile_name,
        workflow=workflow,
        settings=payload,
        tags=tags,
        context=context,
    )
    adapter = _workspace_adapter(window)
    memory_id = adapter.store_settings_profile(profile)
    if not memory_id:
        QtWidgets.QMessageBox.warning(
            window,
            "Save failed",
            f"Unable to save profile '{profile_name}'.",
        )
        return False
    _show_status(window, f"Saved profile '{profile_name}' for {panel_label}.")
    return True


class SettingsProfileManagerWidget(QtWidgets.QWidget):
    """Reusable profile browser for inspecting, saving, applying, and deleting profiles."""

    profileApplied = QtCore.Signal(str, str)  # workflow, profile_name

    def __init__(
        self,
        window,
        parent: Optional[QtWidgets.QWidget] = None,
        *,
        initial_workflow: Optional[str] = None,
    ) -> None:
        super().__init__(parent)
        self._window = window
        self._profiles: list[SettingsProfile] = []

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        filter_row = QtWidgets.QHBoxLayout()
        filter_row.setContentsMargins(0, 0, 0, 0)
        filter_row.setSpacing(8)
        filter_row.addWidget(QtWidgets.QLabel("Workflow:", self))

        self.workflow_combo = QtWidgets.QComboBox(self)
        self.workflow_combo.addItem("All workflows", "")
        for wf_key, wf_label in WORKFLOW_LABELS.items():
            self.workflow_combo.addItem(wf_label, wf_key)
        if initial_workflow:
            idx = self.workflow_combo.findData(initial_workflow)
            if idx >= 0:
                self.workflow_combo.setCurrentIndex(idx)
        filter_row.addWidget(self.workflow_combo, 0)

        self.search_edit = QtWidgets.QLineEdit(self)
        self.search_edit.setPlaceholderText("Filter by name, tag, or context…")
        self.search_edit.setClearButtonEnabled(True)
        filter_row.addWidget(self.search_edit, 1)

        self.refresh_button = QtWidgets.QPushButton("Refresh", self)
        filter_row.addWidget(self.refresh_button, 0)
        root.addLayout(filter_row)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal, self)
        self.profile_list = QtWidgets.QListWidget(splitter)
        self.profile_list.setAlternatingRowColors(True)

        detail_panel = QtWidgets.QWidget(splitter)
        detail_layout = QtWidgets.QVBoxLayout(detail_panel)
        detail_layout.setContentsMargins(4, 0, 0, 0)
        detail_layout.setSpacing(6)

        self.meta_label = make_hint_label(
            "Select a profile to inspect its settings.", detail_panel
        )
        detail_layout.addWidget(self.meta_label)

        self.preview_edit = QtWidgets.QPlainTextEdit(detail_panel)
        self.preview_edit.setReadOnly(True)
        detail_layout.addWidget(self.preview_edit, 1)

        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        root.addWidget(splitter, 1)

        actions_row = QtWidgets.QHBoxLayout()
        actions_row.setContentsMargins(0, 0, 0, 0)
        actions_row.setSpacing(6)

        self.save_workflow_combo = QtWidgets.QComboBox(self)
        for wf_key, wf_label in WORKFLOW_LABELS.items():
            self.save_workflow_combo.addItem(wf_label, wf_key)
        actions_row.addWidget(self.save_workflow_combo, 0)

        self.save_button = QtWidgets.QPushButton("Save Current…", self)
        self.apply_button = QtWidgets.QPushButton("Apply Selected", self)
        self.delete_button = QtWidgets.QPushButton("Delete Selected", self)
        actions_row.addWidget(self.save_button)
        actions_row.addStretch(1)
        actions_row.addWidget(self.apply_button)
        actions_row.addWidget(self.delete_button)
        root.addLayout(actions_row)

        self.status_label = make_hint_label("", self)
        root.addWidget(self.status_label)

        self.workflow_combo.currentIndexChanged.connect(self._on_workflow_changed)
        self.search_edit.textChanged.connect(self._apply_filter_to_list)
        self.refresh_button.clicked.connect(self.refresh)
        self.profile_list.currentRowChanged.connect(self._update_selected_preview)
        self.profile_list.itemDoubleClicked.connect(lambda _item: self.apply_selected())
        self.save_button.clicked.connect(self.save_current)
        self.apply_button.clicked.connect(self.apply_selected)
        self.delete_button.clicked.connect(self.delete_selected)

        self.refresh()

    def _on_workflow_changed(self) -> None:
        wf = str(self.workflow_combo.currentData() or "")
        if wf:
            idx = self.save_workflow_combo.findData(wf)
            if idx >= 0:
                self.save_workflow_combo.setCurrentIndex(idx)
        self.refresh()

    def refresh(self) -> None:
        wf = str(self.workflow_combo.currentData() or "") or None
        try:
            adapter = _workspace_adapter(self._window)
            self._profiles = list(
                adapter.retrieve_settings_profiles(query="", top_k=200, workflow=wf)
            )
            self.status_label.setText(f"{len(self._profiles)} profile(s) loaded.")
            apply_status_label_tone(self.status_label, "muted", font_size_px=11)
        except Exception as exc:
            self._profiles = []
            self.status_label.setText(f"Unable to load profiles: {exc}")
            apply_status_label_tone(self.status_label, "warning", font_size_px=11)
        self._apply_filter_to_list()

    def _filtered_profiles(self) -> list[SettingsProfile]:
        needle = str(self.search_edit.text() or "").strip().lower()
        if not needle:
            return list(self._profiles)
        out: list[SettingsProfile] = []
        for prof in self._profiles:
            haystack = " ".join(
                [
                    str(prof.name or ""),
                    str(prof.workflow or ""),
                    WORKFLOW_LABELS.get(prof.workflow, ""),
                    " ".join(prof.tags or []),
                    str(prof.context or ""),
                ]
            ).lower()
            if needle in haystack:
                out.append(prof)
        return out

    def _apply_filter_to_list(self) -> None:
        self._visible_profiles = self._filtered_profiles()
        self.profile_list.clear()
        for prof in self._visible_profiles:
            wf_label = WORKFLOW_LABELS.get(prof.workflow, prof.workflow)
            tags_suffix = f"  [{', '.join(prof.tags)}]" if prof.tags else ""
            self.profile_list.addItem(f"{prof.name} — {wf_label}{tags_suffix}")
        if self._visible_profiles:
            self.profile_list.setCurrentRow(0)
        else:
            self._update_selected_preview(-1)

    def selected_profile(self) -> Optional[SettingsProfile]:
        row = self.profile_list.currentRow()
        visible = getattr(self, "_visible_profiles", [])
        if 0 <= row < len(visible):
            return visible[row]
        return None

    def _update_selected_preview(self, _row: int) -> None:
        prof = self.selected_profile()
        has_sel = prof is not None
        self.apply_button.setEnabled(has_sel)
        self.delete_button.setEnabled(has_sel and bool(prof.id if prof else ""))
        if prof is None:
            self.meta_label.setText("No profile selected.")
            self.preview_edit.clear()
            return
        wf_label = WORKFLOW_LABELS.get(prof.workflow, prof.workflow)
        parts = [f"Workflow: {wf_label}"]
        if prof.tags:
            parts.append(f"Tags: {', '.join(prof.tags)}")
        if prof.context:
            parts.append(f"Context: {prof.context}")
        self.meta_label.setText("  ·  ".join(parts))
        self.preview_edit.setPlainText(
            json.dumps(prof.settings or {}, indent=2, sort_keys=True, default=str)
        )

    def save_current(self) -> bool:
        wf = str(self.save_workflow_combo.currentData() or "advanced_parameters")
        panel_label = WORKFLOW_LABELS.get(wf, wf)
        ok = save_current_profile_for_workflow(self._window, wf, panel_label)
        if ok:
            self.refresh()
            self.status_label.setText(f"Saved {panel_label} profile.")
            apply_status_label_tone(self.status_label, "success", font_size_px=11)
        return ok

    def apply_selected(self) -> bool:
        prof = self.selected_profile()
        if prof is None:
            return False
        ok = apply_settings_profile(self._window, prof)
        if ok:
            self.status_label.setText(f"Applied profile '{prof.name}'.")
            apply_status_label_tone(self.status_label, "success", font_size_px=11)
            self.profileApplied.emit(prof.workflow, prof.name)
        return ok

    def delete_selected(self) -> bool:
        prof = self.selected_profile()
        if prof is None or not prof.id:
            return False
        reply = QtWidgets.QMessageBox.question(
            self,
            "Delete Settings Profile",
            f"Delete saved profile '{prof.name}'?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        if reply != QtWidgets.QMessageBox.Yes:
            return False
        adapter = _workspace_adapter(self._window)
        deleted = adapter.delete_settings_profile(prof.id)
        if deleted:
            self.refresh()
            self.status_label.setText(f"Deleted profile '{prof.name}'.")
            apply_status_label_tone(self.status_label, "muted", font_size_px=11)
        else:
            self.status_label.setText(f"Could not delete profile '{prof.name}'.")
            apply_status_label_tone(self.status_label, "warning", font_size_px=11)
        return deleted


class SettingsProfileManagerDialog(QtWidgets.QDialog):
    """Standalone modal/non-modal dialog wrapping SettingsProfileManagerWidget."""

    def __init__(
        self,
        window,
        parent: Optional[QtWidgets.QWidget] = None,
        *,
        initial_workflow: Optional[str] = None,
    ) -> None:
        super().__init__(
            parent
            if parent is not None
            else (window if isinstance(window, QtWidgets.QWidget) else None)
        )
        self.setWindowTitle("Settings Profiles")
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        self.manager_widget = SettingsProfileManagerWidget(
            window, self, initial_workflow=initial_workflow
        )
        root.addWidget(self.manager_widget, 1)

        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close, self)
        buttons.rejected.connect(self.close)
        root.addWidget(buttons)
        fit_dialog_geometry(
            self,
            default_size=(740, 520),
            min_size=(580, 420),
            max_size=(920, 680),
        )
