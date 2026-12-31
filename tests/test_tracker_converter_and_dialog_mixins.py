"""Composition and behavior contract tests for tracker, Labelme2YOLO, and dialog mixins."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ANNOLID_DISABLE_BOT_AUTOSTART", "1")


def test_dino_keypoint_tracker_composes_feature_and_refinement_mixins() -> None:
    from annolid.tracking import (
        dino_keypoint_features,
        dino_keypoint_refinement,
        dino_keypoint_tracker,
    )

    assert dino_keypoint_features.__all__ == sorted(dino_keypoint_features.__all__)
    assert dino_keypoint_refinement.__all__ == sorted(dino_keypoint_refinement.__all__)
    assert dino_keypoint_tracker.__all__ == sorted(dino_keypoint_tracker.__all__)

    tracker_cls = dino_keypoint_tracker.DinoKeypointTracker
    assert issubclass(tracker_cls, dino_keypoint_features.DinoKeypointFeatureMixin)
    assert issubclass(tracker_cls, dino_keypoint_refinement.DinoKeypointRefinementMixin)
    # Static/helper contracts stay callable on both class and mixin.
    assert callable(tracker_cls.snap_point_to_mask)
    assert callable(tracker_cls._normalize_descriptor)
    assert callable(tracker_cls._compute_procrustes_angle)
    assert (
        tracker_cls._track_pixel_flow
        is dino_keypoint_refinement.DinoKeypointRefinementMixin._track_pixel_flow
    )


def test_labelme2yolo_composes_io_and_pose_mixins_and_preserves_nested_types(
    tmp_path: Path,
) -> None:
    from annolid.annotation import (
        labelme2yolo,
        labelme2yolo_io,
        labelme2yolo_pose,
    )

    for mod in (labelme2yolo, labelme2yolo_io, labelme2yolo_pose):
        assert mod.__all__ == sorted(mod.__all__)

    cls = labelme2yolo.Labelme2YOLO
    assert issubclass(cls, labelme2yolo_io.Labelme2YoloIOMixin)
    assert issubclass(cls, labelme2yolo_pose.Labelme2YoloPoseMixin)
    assert cls._LabelmeItem is labelme2yolo_io.Labelme2YoloIOMixin._LabelmeItem
    assert cls._PoseRegion is labelme2yolo_pose.Labelme2YoloPoseMixin._PoseRegion

    # Smoke-test label scanning & label-to-id mapping via the composed class.
    sample = {
        "version": "5.0.1",
        "flags": {},
        "shapes": [
            {
                "label": "mouse_1",
                "points": [[10.0, 10.0], [50.0, 10.0], [50.0, 50.0], [10.0, 50.0]],
                "group_id": 1,
                "shape_type": "polygon",
                "flags": {},
            },
            {
                "label": "nose",
                "points": [[30.0, 20.0]],
                "group_id": 1,
                "shape_type": "point",
                "flags": {},
            },
        ],
        "imagePath": "frame_000001.png",
        "imageHeight": 100,
        "imageWidth": 100,
    }
    (tmp_path / "frame_000001.json").write_text(json.dumps(sample), encoding="utf-8")
    label_map = cls.map_label_to_id(str(tmp_path))
    assert "mouse_1" in label_map
    assert cls._yaml_scalar("simple") == "simple"
    assert cls._safe_output_stem(Path("folder/clip 01.json")) == "folder__clip_01"


def test_studio_dialogs_compose_extracted_tab_and_panel_mixins(
    qapp, tmp_path: Path, monkeypatch
) -> None:
    from annolid.gui.widgets import (
        llm_settings_dialog,
        llm_settings_provider_tabs,
        pose_workbench_dialog,
        pose_workbench_tabs,
        train_model_dialog,
        train_model_panels,
    )

    for mod in (pose_workbench_tabs, train_model_panels, llm_settings_provider_tabs):
        assert mod.__all__ == sorted(mod.__all__)

    assert issubclass(
        pose_workbench_dialog.PoseWorkbenchWidget,
        pose_workbench_tabs.PoseWorkbenchTabsMixin,
    )
    assert issubclass(
        train_model_dialog.TrainModelDialog,
        train_model_panels.TrainModelCorePanelsMixin,
    )
    assert issubclass(
        llm_settings_dialog.LLMSettingsDialog,
        llm_settings_provider_tabs.LLMSettingsProviderTabsMixin,
    )

    # Construct PoseWorkbenchWidget and TrainModelDialog headlessly to confirm tab wiring.
    pw = pose_workbench_dialog.PoseWorkbenchWidget(initial_tab="qc")
    try:
        assert pw.tabs.count() == len(pw._TAB_KEYS)
        assert pw.tabs.currentIndex() == pw._TAB_KEYS.index("qc")
    finally:
        pw.shutdown_workers(timeout_ms=100)
        pw.close()
        pw.deleteLater()

    tm = train_model_dialog.TrainModelDialog(dataset_path=str(tmp_path))
    try:
        cfg = tm.get_training_config()
        assert cfg["backend"]
        assert cfg["dataset_path"] == str(tmp_path)
    finally:
        tm.close()
        tm.deleteLater()

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(
        llm_settings_dialog,
        "detect_openai_codex_auth_state",
        lambda: {"authenticated": False, "source": "none"},
    )
    dlg = llm_settings_dialog.LLMSettingsDialog(
        settings={"provider": "ollama", "model": "qwen3.5:9b"}
    )
    try:
        assert dlg._tabs.count() >= 5
        assert "openai" in dlg._provider_widgets
        assert "anthropic" in dlg._provider_widgets
    finally:
        dlg.close()
        dlg.deleteLater()
    qapp.processEvents()
