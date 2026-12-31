"""Behavioral tests for Glitter2 behavior/NIX modules and GUI error-handling debug logs."""

from __future__ import annotations

import ast

import logging

from pathlib import Path

from types import SimpleNamespace

from typing import Any

import numpy as np

import pandas as pd

import pycocotools.mask as mask_util

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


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


def test_glitter_decomposition_all_reexports_and_loc_reduction() -> None:
    from annolid.postprocessing import glitter, glitter_behavior, glitter_nix

    behavior_exports = _assert_sorted_literal_all(
        REPO_ROOT / "annolid" / "postprocessing" / "glitter_behavior.py",
        glitter_behavior,
    )
    nix_exports = _assert_sorted_literal_all(
        REPO_ROOT / "annolid" / "postprocessing" / "glitter_nix.py",
        glitter_nix,
    )
    _assert_sorted_literal_all(
        REPO_ROOT / "annolid" / "postprocessing" / "glitter.py",
        glitter,
    )

    for symbol in behavior_exports:
        assert getattr(glitter, symbol) is getattr(glitter_behavior, symbol), (
            f"glitter.{symbol} must re-export glitter_behavior.{symbol}"
        )
    for symbol in nix_exports:
        assert getattr(glitter, symbol) is getattr(glitter_nix, symbol), (
            f"glitter.{symbol} must re-export glitter_nix.{symbol}"
        )

    private_behavior_aliases = (
        "_DEFAULT_INTERACT_OBJECT_NAMES",
        "_CAMEL_BOUNDARY_RE",
        "_ACRONYM_BOUNDARY_RE",
        "_LETTER_DIGIT_RE",
        "_DIGIT_LETTER_RE",
        "_label_tokens",
        "_has_label_token",
        "_passes_score_threshold",
        "_normalize_label_names",
        "_extend_unique",
        "_label_in_collection",
        "_load_default_keypoint_names",
        "_resolve_label_groups",
        "_normalize_interaction_class",
        "_parse_rle_mask",
        "_safe_float",
        "_safe_int",
        "_safe_label_str",
        "_unwrap_scalar",
        "_shape_to_flat_polygon",
        "_compile_zone_masks",
        "_resolve_zone_info",
        "_is_tracked_subject_label",
        "_analyze_tracked_subjects",
    )
    for sym in private_behavior_aliases:
        assert getattr(glitter, sym) is getattr(glitter_behavior, sym), (
            f"glitter.{sym} must preserve alias identity with glitter_behavior.{sym}"
        )

    private_nix_aliases = (
        "_GLITTER_FIRST_COLUMNS",
        "_sanitize_nix_channel_name",
        "_atomic_write_dataframe_csv",
        "_parse_glitter_csv_columns",
    )
    for sym in private_nix_aliases:
        assert getattr(glitter, sym) is getattr(glitter_nix, sym), (
            f"glitter.{sym} must preserve alias identity with glitter_nix.{sym}"
        )

    # Original glitter.py was ~2,348 LOC; extracted modules cut it by ~48%.
    glitter_loc = len(
        (REPO_ROOT / "annolid" / "postprocessing" / "glitter.py")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert glitter_loc < 1400, f"Expected glitter.py LOC < 1400, got {glitter_loc}"


def test_glitter_behavior_module_direct_functionality(tmp_path: Path) -> None:
    from annolid.postprocessing import glitter_behavior as gb

    # Word-token matching handles CamelCase/digits while rejecting substrings.
    assert gb.label_tokens("RightZone2") == {"right", "zone"}
    assert gb.has_label_token("wall_rearing", "rearing") is True
    assert gb.has_label_token("nonrearing", "rearing") is False
    assert gb.has_label_token("ozone", "zone") is False
    assert gb.has_label_token("upright", "right") is False
    assert gb.has_label_token("diagnose", "nose") is False
    assert gb.has_label_token("animal_nose", "nose") is True

    assert gb.normalize_interaction_class("left_interact") == "LeftInteract"
    assert gb.normalize_interaction_class("RightInteract") == "RightInteract"
    assert gb.normalize_interaction_class("mouse_1") == "mouse_1"

    assert (
        gb.is_tracked_subject_label(
            "mouse_1",
            explicit_subjects=(),
            behaviors=("grooming",),
            zones_names=("arena",),
            pure_keypoints={"tail_base"},
        )
        is True
    )
    assert (
        gb.is_tracked_subject_label(
            "wall_rearing",
            explicit_subjects=(),
            behaviors=(),
            zones_names=(),
            pure_keypoints=set(),
        )
        is False
    )

    # Zone mask compilation & BehavioralAnalyzer RLE IoU/freezing queries.
    compiled, right_box = gb.compile_zone_masks(
        [
            {
                "label": "RightChamber",
                "shape_type": "rectangle",
                "points": [[10, 0], [20, 20]],
            }
        ],
        height=20,
        width=20,
    )
    assert len(compiled) == 1
    assert compiled[0].label == "RightChamber"
    assert right_box is not None

    zone_file = tmp_path / "zones.json"
    zone_file.write_text('{"shapes": []}', encoding="utf-8")
    assert gb.resolve_zone_info(zone_file) == (zone_file, None, None)
    assert gb.resolve_zone_info("0, 0, 10, 0, 10, 10") == (
        None,
        "0, 0, 10, 0, 10, 10",
        None,
    )

    body_mask = np.zeros((20, 20), dtype=np.uint8, order="F")
    body_mask[2:14, 10:18] = 1
    nose_mask = np.zeros((20, 20), dtype=np.uint8, order="F")
    nose_mask[4:8, 12:16] = 1
    body_rle = mask_util.encode(body_mask)
    nose_rle = mask_util.encode(nose_mask)

    df = pd.DataFrame(
        [
            {
                "frame_number": 0,
                "instance_name": "mouse_1",
                "tracking_id": 1,
                "x1": 10.0,
                "y1": 2.0,
                "x2": 18.0,
                "y2": 14.0,
                "class_score": 0.9,
                "segmentation": body_rle,
            },
            {
                "frame_number": 0,
                "instance_name": "nose",
                "tracking_id": 1,
                "x1": 12.0,
                "y1": 4.0,
                "x2": 16.0,
                "y2": 8.0,
                "class_score": 0.9,
                "segmentation": nose_rle,
            },
        ]
    )
    df_motion = pd.DataFrame(
        [{"frame_number": 0, "instance_name": "mouse_1", "freezing": 1.0}]
    )

    primary, multi, primary_tids = gb.analyze_tracked_subjects(
        df,
        explicit_subjects=(),
        default_animal_names=("mouse_1",),
        behaviors=(),
        zones_names=(),
        pure_keypoints=set(),
        score_threshold=0.15,
    )
    assert primary == "mouse_1"
    assert multi == set()
    assert primary_tids == {}

    analyzer = gb.BehaviorAnalyzer(df, df_motion, "mouse_1", "left_obj", "right_obj")
    assert len(analyzer.get_bbox(0)) == 2
    assert analyzer.is_freezing(0, "mouse_1") is True
    assert analyzer.is_freezing(0, "nose") is False
    assert analyzer.animal_in_zone(body_rle, compiled[0].rle, 0.01) is True
    assert analyzer.keypoint_in_body_mask(0, "nose", "mouse_1") is True


def test_glitter_nix_module_export_and_validation_roundtrip(tmp_path: Path) -> None:
    from annolid.postprocessing import glitter_nix as gn

    assert gn.sanitize_nix_channel_name("mouse:1  test") == "mouse_1 test"
    assert gn.sanitize_nix_channel_name("   ") == "unnamed"

    exporter = gn.GlitterNixExporter(
        video_file=tmp_path / "clip.mp4",
        width=640,
        height=480,
        zone_info=None,
        df=None,
        pixels_per_meter=100,
    )
    exporter.init_frame(0.0, frame_number=0)
    exporter.record_event(0.0, "Grooming", 1)
    exporter.record_position(0.0, "animal_center", 120, 240)
    exporter.init_frame(0.033, frame_number=1)
    exporter.record_position(0.033, "animal_center", 125, 242)
    exporter.update_zone_object("novel_object", 200, 150, 25)
    exporter.add_zone_polygon("arena_left", [0.0, 0.0, 100.0, 0.0, 100.0, 100.0])

    out_csv = exporter.export(tmp_path / "out_nix.csv")
    summary = gn.validate_nix_csv(out_csv)
    assert summary["metadata"]["video_width"] == "640"
    assert summary["metadata"]["pixels_per_meter"] == "100"
    assert len(summary["timestamps"]) == 2
    assert "event:Grooming" in summary["events"]
    assert "animal_center" in summary["positions"]
    assert "novel_object" in summary["zones"]
    assert "arena_left" in summary["zones"]

    bad_csv = tmp_path / "bad_nix.csv"
    bad_csv.write_text("bad_col,value,timestamps\nfoo,bar,0.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required NIX CSV column"):
        gn.validate_nix_csv(bad_csv)


def test_triaged_gui_hotspots_log_debug_without_crashing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    from annolid.gui.mixins.file_browser_mixin import FileBrowserMixin
    from annolid.gui.mixins.navigation_workflow_mixin import NavigationWorkflowMixin
    from annolid.gui.mixins.persistence_lifecycle_mixin import PersistenceLifecycleMixin
    from annolid.gui.mixins.raster_layer_mixin import RasterLayerMixin
    from annolid.gui.mixins.window_lifecycle_mixin import WindowLifecycleMixin
    from annolid.gui.widgets.canvas import Canvas
    from annolid.utils.logger import logger as annolid_logger

    class _PersistHost(PersistenceLifecycleMixin):
        def __init__(self) -> None:
            self._config: dict[str, Any] = {}
            self.settings = SimpleNamespace(
                setValue=lambda *_a, **_kw: (_ for _ in ()).throw(
                    OSError("readonly settings")
                )
            )
            self.dirty = False

        def statusBar(self) -> Any:
            return SimpleNamespace(showMessage=lambda *_a, **_kw: None)

    class _RasterHost(RasterLayerMixin):
        def setDirty(self) -> None:
            raise RuntimeError("deleted window")

    class _FileBrowserHost(FileBrowserMixin):
        def __init__(self) -> None:
            self._dir_scan_generation = 0
            self._dir_scan_thread = None
            self._dir_scan_worker = SimpleNamespace(
                stop=lambda: (_ for _ in ()).throw(RuntimeError("worker deleted"))
            )
            self._dir_scan_bridge = None

    class _NavHost(NavigationWorkflowMixin):
        def __init__(self) -> None:
            self.video_results_folder = str(tmp_path)

        def _discover_manual_seed_frames(self, _folder: Path):
            raise RuntimeError("seed scan error")

    class _LifecycleHost(WindowLifecycleMixin):
        def __init__(self) -> None:
            self.timer = SimpleNamespace(
                stop=lambda: (_ for _ in ()).throw(RuntimeError("deleted timer")),
                deleteLater=lambda: None,
            )
            self.isPlaying = True
            self.canvas = SimpleNamespace(
                pixmap=None,
                setDepthPreviewOverlay=lambda _v: None,
            )
            self.behavior_controller = SimpleNamespace(clear=lambda: None)
            self.behavior_log_widget = SimpleNamespace(clear=lambda: None)
            self._behavior_modifier_state: dict[str, Any] = {}
            self.video_processor = None
            self.seekbar = None

        def _apply_timeline_dock_visibility(self, *, video_open: bool = False) -> None:
            _ = video_open

        def _stop_frame_loader(self) -> None:
            pass

        def _stop_prediction_folder_watcher(self) -> None:
            pass

    class _CanvasCursorStub:
        overrideCursor = Canvas.overrideCursor
        restoreCursor = Canvas.restoreCursor

        def is_text_prompt_running(self) -> bool:
            return False

        def setCursor(self, _cursor: Any) -> None:
            raise RuntimeError("deleted widget")

        def unsetCursor(self) -> None:
            raise RuntimeError("deleted widget")

    prev_propagate = annolid_logger.propagate
    annolid_logger.propagate = True
    try:
        with caplog.at_level(logging.DEBUG, logger=annolid_logger.name):
            _PersistHost()._on_auto_save_toggled(False)
            _RasterHost()._mark_raster_layers_dirty()
            _FileBrowserHost()._stop_import_dir_scan_worker()
            assert _NavHost()._collect_sorted_labeled_frames() == []
            _LifecycleHost()._closefile_reset_tracking_prediction_state()

            # Hot cursor loop must stay log-spam-free while surviving deleted widgets.
            before_count = len(caplog.records)
            stub_canvas = _CanvasCursorStub()
            stub_canvas.overrideCursor(None)
            stub_canvas.restoreCursor()
            assert len(caplog.records) == before_count
    finally:
        annolid_logger.propagate = prev_propagate

    messages = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "Failed persisting app/auto_save setting" in messages
    assert "Failed marking window dirty after raster layer change" in messages
    assert "Failed stopping directory scan worker" in messages
    assert "Failed discovering manual seed frames" in messages
    assert "Failed stopping playback timer during file close reset" in messages
