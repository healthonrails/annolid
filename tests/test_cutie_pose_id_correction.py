"""Comprehensive unit, CLI, and headless Qt tests for Cutie mask-guided pose ID correction & audit."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy import QtWidgets

from annolid.annotation.keypoint_visibility import KeypointVisibility
from annolid.annotation.pose_interop.deeplabcut import (
    read_dlc_analysis,
    write_dlc_analysis_csv,
)
from annolid.annotation.pose_interop.labelme import build_labelme_point_shape
from annolid.annotation.pose_interop.model import (
    PoseDataset,
    PoseFrame,
    PoseInstance,
    PosePoint,
)
from annolid.annotation.pose_schema import PoseSchema
from annolid.engine import cli as engine_cli
from annolid.gui.widgets.cutie_pose_id_audit_dialog import (
    CutiePoseIDAuditDialog,
    CutiePoseIDAuditWidget,
)
from annolid.gui.widgets.pose_workbench_dialog import PoseWorkbenchWidget
from annolid.postprocessing import (
    AuditDecision,
    CutiePoseIDConfig,
    correct_pose_ids_with_cutie_masks,
    load_audit_decisions,
    load_frame_overlay_preview,
    recompute_result_with_decisions,
    save_audit_decisions,
    write_cutie_pose_audit_report,
)
from annolid.postprocessing.zone_schema import build_zone_shape
from annolid.utils.annotation_store import AnnotationStore


@pytest.fixture(scope="module")
def qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _rect_poly(
    cx: float, cy: float, w: float = 40.0, h: float = 24.0
) -> List[List[float]]:
    hw, hh = w / 2.0, h / 2.0
    return [
        [cx - hw, cy - hh],
        [cx + hw, cy - hh],
        [cx + hw, cy + hh],
        [cx - hw, cy + hh],
    ]


def _cutie_mask_shape(
    label: str,
    cx: float,
    cy: float,
    *,
    w: float = 44.0,
    h: float = 28.0,
    group_id: Optional[int] = None,
    note: str = "",
) -> Dict[str, Any]:
    desc = f"motion_index: 1.0; note: {note}" if note else "motion_index: 1.0"
    other: Dict[str, Any] = {"annotation_source": "cutie_vos", "cx": cx, "cy": cy}
    if note:
        other["note"] = note
    return {
        "label": label,
        "shape_type": "polygon",
        "points": _rect_poly(cx, cy, w=w, h=h),
        "group_id": group_id,
        "flags": {},
        "description": desc,
        "other_data": other,
    }


def _mouse_kps_at(
    cx: float,
    cy: float,
    *,
    inst_label: str,
    group_id: Optional[int],
    prefixed: bool = False,
    foreign_tail_xy: Optional[Tuple[float, float]] = None,
    foreign_ear_xy: Optional[Tuple[float, float]] = None,
    occluded_kp: Optional[str] = None,
) -> List[Dict[str, Any]]:
    coords = {
        "nose": (cx + 14.0, cy),
        "left_ear": (cx + 7.0, cy - 6.0),
        "right_ear": (cx + 7.0, cy + 6.0),
        "centroid": (cx, cy),
        "tail_base": (cx - 14.0, cy),
    }
    if foreign_tail_xy is not None:
        coords["tail_base"] = foreign_tail_xy
    if foreign_ear_xy is not None:
        coords["right_ear"] = foreign_ear_xy
    shapes: List[Dict[str, Any]] = []
    for kp_name, (kx, ky) in coords.items():
        vis = (
            int(KeypointVisibility.OCCLUDED)
            if kp_name == occluded_kp
            else int(KeypointVisibility.VISIBLE)
        )
        shapes.append(
            build_labelme_point_shape(
                keypoint_label=kp_name,
                x=kx,
                y=ky,
                instance_label=inst_label,
                group_id=group_id,
                visibility=vis,
                score=0.92,
                is_predicted=True,
                prefix_with_instance=prefixed,
            )
        )
    return shapes


def _write_frame_json(
    folder: Path,
    frame_idx: int,
    shapes: List[Dict[str, Any]],
    *,
    prefix: str = "session",
) -> Path:
    path = folder / f"{prefix}_{frame_idx:09d}.json"
    payload = {
        "version": "5.0.1",
        "flags": {},
        "shapes": shapes,
        "imagePath": f"{prefix}_{frame_idx:09d}.png",
        "imageData": None,
        "imageWidth": 320,
        "imageHeight": 200,
        "otherData": {"experiment_id": "exp42"},
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _make_schema() -> PoseSchema:
    return PoseSchema(
        keypoints=["nose", "left_ear", "right_ear", "centroid", "tail_base"],
        edges=[
            ("nose", "left_ear"),
            ("nose", "right_ear"),
            ("nose", "centroid"),
            ("centroid", "tail_base"),
        ],
        instances=["mouse_1", "mouse_2"],
    )


# ---------------------------------------------------------------------------
# 1. Core Auto-Correction + Dual Storage + Preserving Non-Point Shapes
# ---------------------------------------------------------------------------


def test_colocated_cutie_masks_auto_correct_swapped_pose_ids_dual_storage(
    tmp_path: Path,
) -> None:
    """Cutie masks cleanly fix swapped pose IDs across BOTH disk JSON and AnnotationStore NDJSON."""
    ann_dir = tmp_path / "dual_session"
    ann_dir.mkdir()
    _make_schema().save(ann_dir / "pose_schema.json")

    zone_shape = build_zone_shape(
        "arena_left", [[0, 0], [160, 0], [160, 200], [0, 200]]
    )
    body_part_shape = {
        "label": "mouse_1:head",
        "shape_type": "polygon",
        "points": _rect_poly(60.0, 50.0, w=12.0, h=12.0),
        "group_id": 1,
        "flags": {"body_part": True, "parent_instance": "mouse_1"},
    }

    store = AnnotationStore(ann_dir / "dual_session_annotations.ndjson")

    # 12 frames: mouse_1 is always top lane (y=50), mouse_2 is always bottom lane (y=150).
    # Pose tracker swaps IDs starting at frame 5 onward!
    # Frames 0..5 live as disk JSONs; frames 6..11 live ONLY in AnnotationStore NDJSON.
    for f in range(12):
        x = 60.0 + 10.0 * f
        swapped = f >= 5
        shapes: List[Dict[str, Any]] = [
            _cutie_mask_shape("mouse_1", x, 50.0, group_id=1),
            _cutie_mask_shape("mouse_2", x, 150.0, group_id=2),
        ]
        if f == 0:
            shapes.append(zone_shape)
            shapes.append(body_part_shape)
        # Pose at top lane (actually mouse_1) carries wrong ID after frame 5
        shapes.extend(
            _mouse_kps_at(
                x,
                50.0,
                inst_label="mouse_2" if swapped else "mouse_1",
                group_id=2 if swapped else 1,
                prefixed=(f % 2 == 1),
            )
        )
        # Pose at bottom lane (actually mouse_2) carries wrong ID after frame 5
        shapes.extend(
            _mouse_kps_at(
                x,
                150.0,
                inst_label="mouse_1" if swapped else "mouse_2",
                group_id=1 if swapped else 2,
                prefixed=(f % 2 == 1),
            )
        )
        if f < 6:
            _write_frame_json(ann_dir, f, shapes, prefix="dual_session")
        else:
            store.put_frame(
                f,
                {
                    "version": "5.0.1",
                    "flags": {},
                    "shapes": shapes,
                    "imagePath": f"dual_session_{f:09d}.png",
                    "imageData": None,
                    "imageWidth": 320,
                    "imageHeight": 200,
                },
            )

    # Step 1: Dry-run must NOT mutate files and must report 0% review burden & 1 switch bout.
    dry = correct_pose_ids_with_cutie_masks(ann_dir, apply_changes=False)
    assert dry.dry_run is True
    assert dry.co_located is True
    assert dry.frames_aligned == 12
    assert dry.auto_verified_frames == 5
    assert dry.auto_corrected_frames == 7
    assert dry.needs_review_frames == 0
    assert dry.audit_decisions_needed == 0
    assert dry.auto_handled_pct == pytest.approx(100.0)
    assert dry.review_burden_pct == pytest.approx(0.0)
    assert dry.pose_instances_reassigned == 14  # 2 mice * 7 frames
    assert dry.id_switch_bouts_corrected == 1
    assert len(dry.switch_bout_spans) == 1
    assert dry.switch_bout_spans[0].frame_start == 5
    assert dry.switch_bout_spans[0].frame_end == 11
    assert dry.switch_bout_spans[0].key_frame == 5

    # Verify dry-run left disk JSON frame 5 untouched!
    f5_raw = json.loads(
        (ann_dir / "dual_session_000000005.json").read_text(encoding="utf-8")
    )
    top_points_before = [
        s
        for s in f5_raw["shapes"]
        if s["shape_type"] == "point" and s["points"][0][1] < 100.0
    ]
    assert all(s["instance_label"] == "mouse_2" for s in top_points_before)

    # Step 2: Apply corrections!
    applied = correct_pose_ids_with_cutie_masks(ann_dir, apply_changes=True)
    assert applied.dry_run is False
    assert applied.updated_files == 7  # frame 5 on disk + frames 6..11 in store
    assert applied.updated_shapes == 70  # 14 pose instances * 5 keypoints

    # Verify disk JSON frame 5 (prefixed convention preserved, Cutie polygon untouched, metadata preserved)
    f5_after = json.loads(
        (ann_dir / "dual_session_000000005.json").read_text(encoding="utf-8")
    )
    assert f5_after["otherData"]["experiment_id"] == "exp42"
    polys = [s for s in f5_after["shapes"] if s["shape_type"] == "polygon"]
    assert len(polys) == 2
    assert {p["label"] for p in polys} == {"mouse_1", "mouse_2"}
    top_pts = [
        s
        for s in f5_after["shapes"]
        if s["shape_type"] == "point" and s["points"][0][1] < 100.0
    ]
    bot_pts = [
        s
        for s in f5_after["shapes"]
        if s["shape_type"] == "point" and s["points"][0][1] > 100.0
    ]
    assert all(s["instance_label"] == "mouse_1" and s["group_id"] == 1 for s in top_pts)
    assert all(s["label"].startswith("mouse_1_") for s in top_pts)
    assert all(s["original_pose_id"] == "mouse_2" for s in top_pts)
    assert all(isinstance(v, bool) for s in top_pts for v in s["flags"].values())
    assert all(s["instance_label"] == "mouse_2" and s["group_id"] == 2 for s in bot_pts)
    assert all(s["label"].startswith("mouse_2_") for s in bot_pts)

    # Verify AnnotationStore frame 10 updated cleanly (plain convention preserved!)
    AnnotationStore.invalidate_cache()
    f10 = AnnotationStore(ann_dir / "dual_session_annotations.ndjson").get_frame(10)
    assert f10 is not None
    top_10 = [
        s
        for s in f10["shapes"]
        if s["shape_type"] == "point" and s["points"][0][1] < 100.0
    ]
    assert all(s["instance_label"] == "mouse_1" and s["group_id"] == 1 for s in top_10)
    assert all(not s["label"].startswith("mouse_") for s in top_10)

    # Verify frame 0 zone & body-part shapes untouched
    f0_after = json.loads(
        (ann_dir / "dual_session_000000000.json").read_text(encoding="utf-8")
    )
    assert any(s["label"] == "arena_left" for s in f0_after["shapes"])
    assert any(s["label"] == "mouse_1:head" for s in f0_after["shapes"])

    # Step 3: Idempotency — re-running after apply reports 0 reassignments & 100% auto_verified!
    rerun = correct_pose_ids_with_cutie_masks(ann_dir, apply_changes=False)
    assert rerun.auto_verified_frames == 12
    assert rerun.auto_corrected_frames == 0
    assert rerun.pose_instances_reassigned == 0


# ---------------------------------------------------------------------------
# 2. Ambiguous Overlap, Chimera Pose, Cutie Health, Flicker Stabilization
# ---------------------------------------------------------------------------


def test_audit_flags_overlap_chimera_cutie_recovery_and_flicker_compression(
    tmp_path: Path,
) -> None:
    """Only risky spans enter the human audit queue while clean frames remain auto-handled."""
    ann_dir = tmp_path / "risky_session"
    ann_dir.mkdir()

    # 30 frames total:
    # - Frames 0..7: clean separated mice (auto_verified)
    # - Frames 8..10: overlapping masks huddle (3 frames -> compressed into 1 AuditSpan!)
    # - Frames 11..15: clean (auto_verified)
    # - Frame 16: chimera pose (mouse_1 has 2 keypoints exclusively inside mouse_2's mask!)
    # - Frames 17..21: clean (auto_verified)
    # - Frame 22: Cutie recovery note on mouse_1 mask -> cutie_mask_recovery
    # - Frames 23..29: clean (auto_verified)
    for f in range(30):
        if 8 <= f <= 10:
            # Heavy overlap huddle at (120, 100) and (126, 103)
            shapes = [
                _cutie_mask_shape("mouse_1", 120.0, 100.0, w=46.0, h=30.0, group_id=1),
                _cutie_mask_shape("mouse_2", 126.0, 103.0, w=46.0, h=30.0, group_id=2),
                *_mouse_kps_at(122.0, 101.0, inst_label="track_1", group_id=1),
                *_mouse_kps_at(124.0, 102.0, inst_label="track_2", group_id=2),
            ]
        elif f == 16:
            # Separated masks, but pose 1 has 2 keypoints (tail_base + right_ear) inside mouse_2!
            shapes = [
                _cutie_mask_shape("mouse_1", 80.0, 50.0, group_id=1),
                _cutie_mask_shape("mouse_2", 80.0, 150.0, group_id=2),
                *_mouse_kps_at(
                    80.0,
                    50.0,
                    inst_label="mouse_1",
                    group_id=1,
                    foreign_tail_xy=(78.0, 150.0),
                    foreign_ear_xy=(84.0, 152.0),
                ),
                *_mouse_kps_at(80.0, 150.0, inst_label="mouse_2", group_id=2),
            ]
        elif f == 22:
            shapes = [
                _cutie_mask_shape(
                    "mouse_1",
                    80.0,
                    50.0,
                    group_id=1,
                    note="fallback_previous_mask_after_frame_sized_artifact",
                ),
                _cutie_mask_shape("mouse_2", 80.0, 150.0, group_id=2),
                *_mouse_kps_at(80.0, 50.0, inst_label="mouse_1", group_id=1),
                *_mouse_kps_at(80.0, 150.0, inst_label="mouse_2", group_id=2),
            ]
        else:
            shapes = [
                _cutie_mask_shape("mouse_1", 80.0, 50.0, group_id=1),
                _cutie_mask_shape("mouse_2", 80.0, 150.0, group_id=2),
                *_mouse_kps_at(80.0, 50.0, inst_label="mouse_1", group_id=1),
                *_mouse_kps_at(80.0, 150.0, inst_label="mouse_2", group_id=2),
            ]
        _write_frame_json(ann_dir, f, shapes)

    res = correct_pose_ids_with_cutie_masks(
        ann_dir,
        config=CutiePoseIDConfig(span_merge_gap_frames=1),
        apply_changes=False,
    )
    assert res.frames_aligned == 30
    assert res.needs_review_frames == 5  # frames 8,9,10 + 16 + 22
    assert res.auto_handled_pct == pytest.approx(25.0 / 30.0 * 100.0)
    assert res.review_burden_pct == pytest.approx(5.0 / 30.0 * 100.0)
    # 5 risky frames compressed into just 3 human audit spans!
    assert res.audit_decisions_needed == 3
    assert res.review_compression_ratio == pytest.approx(10.0)
    assert res.chimera_instances_flagged == 1

    review_spans = res.needs_review_spans
    assert len(review_spans) == 3
    # Chimera span (priority 95) should rank #1!
    assert review_spans[0].primary_issue == "chimera_pose"
    assert review_spans[0].key_frame == 16
    span_by_issue = {s.primary_issue: s for s in review_spans}
    assert "ambiguous_mask_overlap" in span_by_issue
    assert span_by_issue["ambiguous_mask_overlap"].frame_start == 8
    assert span_by_issue["ambiguous_mask_overlap"].frame_end == 10
    assert "cutie_mask_recovery" in span_by_issue
    assert span_by_issue["cutie_mask_recovery"].key_frame == 22

    # Check exact foreign_keypoints payload on frame 16
    f16_rec = next(r for r in res.frame_records if r.frame_number == 16)
    chimera_asgn = next(a for a in f16_rec.assignments if "chimera_pose" in a.issues)
    assert set(chimera_asgn.foreign_keypoints.keys()) == {"tail_base", "right_ear"}
    assert all(v == "mouse_2" for v in chimera_asgn.foreign_keypoints.values())

    # Check single-frame overlay preview captures foreign keypoints too
    ov = load_frame_overlay_preview(ann_dir, None, 16, frame_record=f16_rec)
    assert len(ov.masks) == 2
    assert len(ov.foreign_keypoints) == 2


def test_flicker_stabilization_and_cutie_mask_swap_detection(tmp_path: Path) -> None:
    """Short 1-frame low-margin A->B->A flicker is stabilized and flagged; Cutie mask swap is caught."""
    ann_dir = tmp_path / "flicker_and_swap"
    ann_dir.mkdir()

    # Frames 0..5: mouse_1 at y=50, mouse_2 at y=150
    # Frame 3: masks huddle slightly so mouse_1/mouse_2 momentarily flip with low margin (1-frame flicker)
    for f in range(7):
        if f == 3:
            # Close huddle causing a low-margin 1-frame flip of track_1 -> mouse_2
            shapes = [
                _cutie_mask_shape("mouse_1", 100.0, 96.0, w=48.0, h=30.0, group_id=1),
                _cutie_mask_shape("mouse_2", 100.0, 102.0, w=48.0, h=30.0, group_id=2),
                *_mouse_kps_at(100.0, 100.5, inst_label="track_1", group_id=1),
                *_mouse_kps_at(100.0, 97.5, inst_label="track_2", group_id=2),
            ]
        else:
            shapes = [
                _cutie_mask_shape("mouse_1", 100.0, 50.0, group_id=1),
                _cutie_mask_shape("mouse_2", 100.0, 150.0, group_id=2),
                *_mouse_kps_at(100.0, 50.0, inst_label="track_1", group_id=1),
                *_mouse_kps_at(100.0, 150.0, inst_label="track_2", group_id=2),
            ]
        _write_frame_json(ann_dir, f, shapes)

    res = correct_pose_ids_with_cutie_masks(
        ann_dir,
        config=CutiePoseIDConfig(stabilize_flicker=True, flicker_max_frames=2),
        apply_changes=False,
    )
    f3 = next(r for r in res.frame_records if r.frame_number == 3)
    assert "rapid_id_flicker" in f3.issues
    assert f3.mapping["track_1"] == "mouse_1"
    assert f3.mapping["track_2"] == "mouse_2"

    # Also test Cutie mask sudden swap suspect detection
    swap_dir = tmp_path / "cutie_swap"
    swap_dir.mkdir()
    for f in range(4):
        # Cutie masks suddenly teleport-swap between frame 1 and frame 2!
        m1_y, m2_y = (50.0, 150.0) if f < 2 else (150.0, 50.0)
        shapes = [
            _cutie_mask_shape("mouse_1", 100.0, m1_y, group_id=1),
            _cutie_mask_shape("mouse_2", 100.0, m2_y, group_id=2),
            *_mouse_kps_at(100.0, 50.0, inst_label="pose_top", group_id=1),
            *_mouse_kps_at(100.0, 150.0, inst_label="pose_bot", group_id=2),
        ]
        _write_frame_json(swap_dir, f, shapes)

    swap_res = correct_pose_ids_with_cutie_masks(swap_dir, apply_changes=False)
    f2 = next(r for r in swap_res.frame_records if r.frame_number == 2)
    assert "cutie_mask_swap_suspect" in f2.issues
    assert swap_res.needs_review_spans[0].primary_issue == "cutie_mask_swap_suspect"


# ---------------------------------------------------------------------------
# 3. Human Audit Decisions (Approve, Revert, Swap, Swap Forward, Override)
# ---------------------------------------------------------------------------


def test_human_audit_decisions_roundtrip_and_swap_forward_composition(
    tmp_path: Path,
) -> None:
    """Human audit decisions persist cleanly, compose swap-forward, and apply accurately."""
    ann_dir = tmp_path / "decisions_session"
    ann_dir.mkdir()

    # Cutie itself swapped mouse_1 <-> mouse_2 starting at frame 3!
    # Pose predictions stayed faithful (mouse_1 always y=50, mouse_2 always y=150).
    for f in range(6):
        m1_y, m2_y = (50.0, 150.0) if f < 3 else (150.0, 50.0)
        shapes = [
            _cutie_mask_shape("mouse_1", 100.0, m1_y, group_id=1),
            _cutie_mask_shape("mouse_2", 100.0, m2_y, group_id=2),
            *_mouse_kps_at(100.0, 50.0, inst_label="mouse_1", group_id=1),
            *_mouse_kps_at(100.0, 150.0, inst_label="mouse_2", group_id=2),
        ]
        _write_frame_json(ann_dir, f, shapes)

    preview = correct_pose_ids_with_cutie_masks(ann_dir, apply_changes=False)
    # Frame 3 is flagged as cutie_mask_swap_suspect
    swap_span = preview.needs_review_spans[0]
    assert swap_span.frame_start == 3

    # User verifies frame 3 and chooses Swap Forward (mouse_1 <-> mouse_2 from frame 3 onward!)
    dec = AuditDecision(
        span_id=swap_span.span_id,
        frame_start=3,
        frame_end=3,
        action="swap",
        swap_pair=("mouse_1", "mouse_2"),
        propagate_forward=True,
        note="Cutie swapped at frame 3",
    )
    dec_path = save_audit_decisions(
        [dec],
        tmp_path / "cutie_pose_id_audit_state.json",
        mask_source=ann_dir,
    )
    loaded = load_audit_decisions(dec_path)
    assert len(loaded) == 1
    assert loaded[0].action == "swap"
    assert loaded[0].propagate_forward is True
    assert loaded[0].swap_pair == ("mouse_1", "mouse_2")

    # Live in-memory recompute resolves all frames 3..5 cleanly back to mouse_1 (top) / mouse_2 (bot)!
    live = recompute_result_with_decisions(preview, loaded)
    assert live.audit_decisions_needed == 0
    for f in range(6):
        rec = next(r for r in live.frame_records if r.frame_number == f)
        assert rec.mapping["mouse_1"] == "mouse_1"
        assert rec.mapping["mouse_2"] == "mouse_2"

    # Also verify "revert" and "override" actions on a single frame
    rev_dec = AuditDecision(
        span_id="rev_f3", frame_start=3, frame_end=3, action="revert"
    )
    live_rev = recompute_result_with_decisions(preview, [rev_dec])
    f3_rev = next(r for r in live_rev.frame_records if r.frame_number == 3)
    assert f3_rev.mapping["mouse_1"] == "mouse_1"

    ov_dec = AuditDecision(
        span_id="ov_f4",
        frame_start=4,
        frame_end=4,
        action="override",
        override_mapping={"mouse_1": "alpha", "mouse_2": "beta"},
    )
    live_ov = recompute_result_with_decisions(preview, [ov_dec])
    f4_ov = next(r for r in live_ov.frame_records if r.frame_number == 4)
    assert f4_ov.mapping["mouse_1"] == "alpha"
    assert f4_ov.mapping["mouse_2"] == "beta"


# ---------------------------------------------------------------------------
# 4. Dual-Source Mode (Tracking CSV Masks + External DLC Pose CSV Export)
# ---------------------------------------------------------------------------


def test_dual_source_tracking_csv_masks_correct_dlc_pose_csv(tmp_path: Path) -> None:
    """Cutie tracking CSV masks auto-correct a separate multi-animal DeepLabCut CSV cleanly."""
    mask_csv = tmp_path / "video_tracking.csv"
    with mask_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["frame_number", "x1", "y1", "x2", "y2", "instance_name", "cx", "cy"]
        )
        for f in range(4):
            w.writerow([f, 40, 30, 100, 70, "black_mouse", 70, 50])
            w.writerow([f, 40, 130, 100, 170, "white_mouse", 70, 150])

    # Build a multi-animal DLC pose CSV where IDs swap at frame 2
    dlc_frames: List[PoseFrame] = []
    for f in range(4):
        swapped = f >= 2
        insts = [
            PoseInstance(
                instance_name="animal_B" if swapped else "animal_A",
                keypoints={
                    "nose": PosePoint(85.0, 50.0, score=0.95),
                    "centroid": PosePoint(70.0, 50.0, score=0.96),
                    "tail_base": PosePoint(55.0, 50.0, score=0.94),
                },
                track_id=1 if swapped else 0,
            ),
            PoseInstance(
                instance_name="animal_A" if swapped else "animal_B",
                keypoints={
                    "nose": PosePoint(85.0, 150.0, score=0.95),
                    "centroid": PosePoint(70.0, 150.0, score=0.96),
                    "tail_base": PosePoint(55.0, 150.0, score=0.94),
                },
                track_id=0 if swapped else 1,
            ),
        ]
        dlc_frames.append(PoseFrame(frame_index=f, instances=insts))

    raw_ds = PoseDataset(
        frames=dlc_frames,
        keypoints=["nose", "centroid", "tail_base"],
        instances=["animal_A", "animal_B"],
        multi_animal=True,
    )
    dlc_in = tmp_path / "preds_dlc.csv"
    write_dlc_analysis_csv(raw_ds, dlc_in, multi_animal=True)

    dlc_out = tmp_path / "preds_dlc_corrected.csv"
    res = correct_pose_ids_with_cutie_masks(
        mask_csv,
        dlc_in,
        apply_changes=True,
        output_path=dlc_out,
        output_format="deeplabcut-csv",
    )
    assert res.co_located is False
    assert res.frames_aligned == 4
    assert res.needs_review_frames == 0
    assert dlc_out.is_file()

    # Re-read corrected DLC CSV and verify top mouse is always black_mouse, bottom always white_mouse!
    corrected = read_dlc_analysis(dlc_out)
    assert len(corrected.frames) == 4
    for fr in corrected.frames:
        by_name = {inst.instance_name: inst for inst in fr.instances}
        assert set(by_name.keys()) == {"black_mouse", "white_mouse"}
        assert by_name["black_mouse"].keypoints["centroid"].y == pytest.approx(50.0)
        assert by_name["white_mouse"].keypoints["centroid"].y == pytest.approx(150.0)


# ---------------------------------------------------------------------------
# 5. CLI End-to-End Tests (`annolid-run correct-pose-ids`)
# ---------------------------------------------------------------------------


def test_cli_correct_pose_ids_dry_run_apply_strict_and_reports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Missing source exits cleanly with code 2
    rc_missing = engine_cli.main(["correct-pose-ids", str(tmp_path / "missing_dir")])
    assert rc_missing == 2
    assert "not found" in capsys.readouterr().err.lower()

    ann_dir = tmp_path / "cli_session"
    ann_dir.mkdir()
    for f in range(5):
        if f == 2:
            # Overlapping huddle on frame 2 -> triggers needs_review
            shapes = [
                _cutie_mask_shape("mouse_1", 100.0, 100.0, w=46.0, h=30.0, group_id=1),
                _cutie_mask_shape("mouse_2", 104.0, 102.0, w=46.0, h=30.0, group_id=2),
                *_mouse_kps_at(101.0, 101.0, inst_label="track_1", group_id=1),
                *_mouse_kps_at(103.0, 101.0, inst_label="track_2", group_id=2),
            ]
        else:
            swapped = f >= 3
            shapes = [
                _cutie_mask_shape("mouse_1", 100.0, 50.0, group_id=1),
                _cutie_mask_shape("mouse_2", 100.0, 150.0, group_id=2),
                *_mouse_kps_at(
                    100.0,
                    50.0,
                    inst_label="mouse_2" if swapped else "mouse_1",
                    group_id=2 if swapped else 1,
                ),
                *_mouse_kps_at(
                    100.0,
                    150.0,
                    inst_label="mouse_1" if swapped else "mouse_2",
                    group_id=1 if swapped else 2,
                ),
            ]
        _write_frame_json(ann_dir, f, shapes)

    report_json = tmp_path / "audit_out.json"
    review_csv = tmp_path / "review_spans.csv"

    # Strict mode returns exit code 2 while unresolved review span exists
    rc_strict = engine_cli.main(
        [
            "correct-pose-ids",
            str(ann_dir),
            "--report-out",
            str(report_json),
            "--review-csv",
            str(review_csv),
            "--strict",
            "--json",
        ]
    )
    assert rc_strict == 2
    stdout_payload = json.loads(capsys.readouterr().out)
    assert stdout_payload["dry_run"] is True
    assert stdout_payload["audit_decisions_needed"] == 1
    assert report_json.is_file()
    assert review_csv.is_file()

    # Save an approve decision for frame 2 and apply via CLI -> strict returns 0!
    span_id = stdout_payload["audit_spans"][0]["span_id"]
    dec_file = save_audit_decisions(
        [AuditDecision(span_id=span_id, frame_start=2, frame_end=2, action="approve")],
        tmp_path / "decisions.json",
    )
    rc_apply = engine_cli.main(
        [
            "correct-pose-ids",
            str(ann_dir),
            "--decisions",
            str(dec_file),
            "--apply",
            "--strict",
            "--json",
        ]
    )
    assert rc_apply == 0
    apply_payload = json.loads(capsys.readouterr().out)
    assert apply_payload["dry_run"] is False
    assert apply_payload["updated_files"] >= 2
    assert apply_payload["audit_decisions_needed"] == 0

    # Verify report export bundle helper
    artifacts = write_cutie_pose_audit_report(
        correct_pose_ids_with_cutie_masks(ann_dir, apply_changes=False),
        tmp_path / "report_bundle",
    )
    assert Path(artifacts["json"]).is_file()
    assert Path(artifacts["csv"]).is_file()


# ---------------------------------------------------------------------------
# 6. Headless Qt GUI Tests (Audit Widget, Preview Canvas, Workbench Tab 7)
# ---------------------------------------------------------------------------


def test_gui_cutie_pose_id_audit_widget_triage_preview_queue_and_workbench_tab(
    tmp_path: Path, qapp: QtWidgets.QApplication
) -> None:
    """Headless Qt end-to-end test of visual overlay preview, rapid triage, queue export, and apply."""
    ann_dir = tmp_path / "gui_session"
    ann_dir.mkdir()
    _make_schema().save(ann_dir / "pose_schema.json")

    for f in range(8):
        if f in (2, 3):
            # Ambiguous overlap on frames 2-3 -> 1 review span
            shapes = [
                _cutie_mask_shape("mouse_1", 100.0, 100.0, w=48.0, h=30.0, group_id=1),
                _cutie_mask_shape("mouse_2", 105.0, 102.0, w=48.0, h=30.0, group_id=2),
                *_mouse_kps_at(101.0, 101.0, inst_label="track_1", group_id=1),
                *_mouse_kps_at(104.0, 101.0, inst_label="track_2", group_id=2),
            ]
        else:
            swapped = f >= 4
            shapes = [
                _cutie_mask_shape("mouse_1", 100.0, 50.0, group_id=1),
                _cutie_mask_shape("mouse_2", 100.0, 150.0, group_id=2),
                *_mouse_kps_at(
                    100.0,
                    50.0,
                    inst_label="mouse_2" if swapped else "mouse_1",
                    group_id=2 if swapped else 1,
                ),
                *_mouse_kps_at(
                    100.0,
                    150.0,
                    inst_label="mouse_1" if swapped else "mouse_2",
                    group_id=1 if swapped else 2,
                ),
            ]
        _write_frame_json(ann_dir, f, shapes)

    # 1. Verify PoseWorkbenchWidget embeds Tab 7 cleanly
    wb = PoseWorkbenchWidget(initial_tab="cutie_pose_id")
    assert wb.tabs.count() == 7
    assert wb.tabs.currentIndex() == 6
    assert isinstance(wb.cutie_pose_audit_widget, CutiePoseIDAuditWidget)
    wb.shutdown_workers()
    wb.close()

    # 2. Standalone dialog + full interactive triage workflow
    dlg = CutiePoseIDAuditDialog(initial_mask_source=ann_dir)
    widget = dlg.audit_widget
    jumped_frames: List[int] = []
    queued_calls: List[Tuple[List[int], str, Dict[int, str]]] = []
    applied_events: List[Any] = []
    dlg.jumpToFrameRequested.connect(jumped_frames.append)
    dlg.queueFramesRequested.connect(
        lambda idxs, vp, reasons: queued_calls.append((idxs, vp, reasons))
    )
    dlg.correctionApplied.connect(applied_events.append)

    res = widget.run_preview(synchronous=True)
    assert res is not None
    assert res.audit_decisions_needed == 1
    assert widget.spans_table.rowCount() == 1
    assert widget.apply_btn.isEnabled() is True

    # Selecting span populates live Before/After preview canvases & allows painting without errors
    widget.spans_table.selectRow(0)
    qapp.processEvents()
    assert widget.orig_preview_canvas._preview is not None
    assert widget.corr_preview_canvas._preview is not None
    widget.orig_preview_canvas.grab()
    widget.corr_preview_canvas.grab()

    # Double-clicking emits jumpToFrameRequested for key_frame
    widget._on_span_double_clicked(0, 0)
    assert len(jumped_frames) == 1
    assert jumped_frames[0] in (2, 3)

    # Sending pending key frames to Label Queue emits only the single span key_frame
    widget.send_pending_to_queue()
    assert len(queued_calls) == 1
    assert len(queued_calls[0][0]) == 1

    # One-click Swap IDs updates decision & reduces pending decisions to 0 live!
    widget.swap_selected_span()
    qapp.processEvents()
    assert widget.effective_result is not None
    assert widget.effective_result.audit_decisions_needed == 0
    assert len(widget.decisions) == 1
    assert next(iter(widget.decisions.values())).action == "swap"

    # Switch filter to "all" to see switch spot-check bout too
    all_idx = widget.filter_combo.findData("all")
    assert all_idx >= 0
    widget.filter_combo.setCurrentIndex(all_idx)
    assert widget.spans_table.rowCount() == 2  # 1 review span + 1 switch bout

    # Apply synchronously (no modal prompt) and verify signal + files updated!
    applied = widget.run_apply(synchronous=True, confirm=False)
    assert applied is not None
    assert applied.dry_run is False
    assert applied.updated_files >= 4
    assert len(applied_events) == 1

    dlg.close()
    qapp.processEvents()


def test_three_animal_conflict_scoping_and_unmatched_ghost_pose(
    tmp_path: Path,
) -> None:
    """In a 3-animal scene, overlapping pair scopes affected_mask_ids strictly to the conflicting pair, and distant ghost poses stay unmatched."""
    ann_dir = tmp_path / "three_mice"
    ann_dir.mkdir()

    # mouse_1 is cleanly separated at (50, 40); mouse_2 and mouse_3 huddle at (220, 150) & (226, 152).
    # Plus on frame 1 a distant ghost pose appears at (50, 175) far from all Cutie masks!
    for f in range(3):
        shapes = [
            _cutie_mask_shape("mouse_1", 50.0, 40.0, w=40.0, h=24.0, group_id=1),
            _cutie_mask_shape("mouse_2", 220.0, 150.0, w=46.0, h=30.0, group_id=2),
            _cutie_mask_shape("mouse_3", 226.0, 152.0, w=46.0, h=30.0, group_id=3),
            *_mouse_kps_at(50.0, 40.0, inst_label="mouse_1", group_id=1),
            *_mouse_kps_at(222.0, 151.0, inst_label="track_2", group_id=2),
            *_mouse_kps_at(224.0, 151.0, inst_label="track_3", group_id=3),
        ]
        if f == 1:
            shapes.extend(
                _mouse_kps_at(50.0, 180.0, inst_label="ghost_99", group_id=99)
            )
        _write_frame_json(ann_dir, f, shapes)

    res = correct_pose_ids_with_cutie_masks(ann_dir, apply_changes=False)
    assert len(res.needs_review_spans) == 1
    sp = res.needs_review_spans[0]
    # Only mouse_2 and mouse_3 conflicted; mouse_1 must NOT be dragged into affected_mask_ids!
    assert "mouse_2" in sp.affected_mask_ids
    assert "mouse_3" in sp.affected_mask_ids
    assert "mouse_1" not in sp.affected_mask_ids

    f1 = next(r for r in res.frame_records if r.frame_number == 1)
    assert "pose_unmatched" in f1.issues
    ghost = next(a for a in f1.assignments if a.observed_pose_id == "ghost_99")
    assert ghost.assigned_mask_id is None
    assert "pose_unmatched" in ghost.issues


# ---------------------------------------------------------------------------
# 7. Exact COCO RLE & LabelMe Raster Mask Geometry (Concave Non-Overlapping)
# ---------------------------------------------------------------------------


def _encode_uncompressed_coco_rle(binary_mask: np.ndarray) -> Dict[str, Any]:
    h, w = binary_mask.shape
    flat = np.asfortranarray(binary_mask.astype(bool)).ravel(order="F")
    counts: List[int] = []
    cur_val = False
    run_len = 0
    for v in flat:
        bv = bool(v)
        if bv == cur_val:
            run_len += 1
        else:
            counts.append(run_len)
            cur_val = bv
            run_len = 1
    counts.append(run_len)
    return {"size": [int(h), int(w)], "counts": counts}


def test_tracking_csv_coco_rle_concave_masks_exact_containment_and_iou(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """COCO RLE masks (compressed + uncompressed) resolve concave interlocking shapes with 0.0 pixel IoU even without pycocotools/cv2."""
    from annolid.annotation.masks import binary_mask_to_coco_rle

    # L-shaped mouse_1 leaves an empty upper-right cutout [20:70, 50:110];
    # mouse_2 sits completely inside mouse_1's bounding box cutout with ZERO pixel overlap!
    m1 = np.zeros((160, 180), dtype=np.uint8)
    m1[20:110, 20:46] = 1  # vertical leg
    m1[80:110, 20:110] = 1  # horizontal leg

    m2 = np.zeros((160, 180), dtype=np.uint8)
    m2[25:65, 58:102] = 1  # nested inside cutout of m1's bbox!

    rle_m1_compressed = binary_mask_to_coco_rle(m1)
    rle_m2_uncompressed = _encode_uncompressed_coco_rle(m2)

    # Block pycocotools and cv2 to prove pure Python + NumPy RLE decoding & Moore-neighbor contour extraction!
    monkeypatch.setitem(sys.modules, "pycocotools", None)
    monkeypatch.setitem(sys.modules, "pycocotools.mask", None)
    monkeypatch.setitem(sys.modules, "cv2", None)

    mask_csv = tmp_path / "rle_tracking.csv"
    with mask_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "frame_number",
                "x1",
                "y1",
                "x2",
                "y2",
                "instance_name",
                "cx",
                "cy",
                "segmentation",
            ]
        )
        # Frame 0: compressed RLE (Python dict repr) + uncompressed RLE (JSON)
        w.writerow([0, 20, 20, 110, 110, "mouse_1", 50, 75, str(rle_m1_compressed)])
        w.writerow(
            [0, 58, 25, 102, 65, "mouse_2", 80, 45, json.dumps(rle_m2_uncompressed)]
        )
        # Frame 1: malformed RLE row falls back gracefully to bbox with warning
        w.writerow([1, 20, 20, 46, 110, "mouse_1", 33, 65, "NOT_VALID_RLE"])
        w.writerow(
            [1, 120, 20, 165, 65, "mouse_2", 142, 42, json.dumps(rle_m2_uncompressed)]
        )

    # Poses with SWAPPED IDs placed inside the actual non-overlapping L-shape vs cutout!
    pose_dir = tmp_path / "rle_poses"
    pose_dir.mkdir()
    # Frame 0: pose in L-shape (labeled wrong_2) and pose in cutout (labeled wrong_1)
    f0_shapes = [
        build_labelme_point_shape(
            keypoint_label="nose", x=33.0, y=32.0, instance_label="wrong_2", group_id=2
        ),
        build_labelme_point_shape(
            keypoint_label="centroid",
            x=33.0,
            y=88.0,
            instance_label="wrong_2",
            group_id=2,
        ),
        build_labelme_point_shape(
            keypoint_label="tail_base",
            x=92.0,
            y=95.0,
            instance_label="wrong_2",
            group_id=2,
        ),
        build_labelme_point_shape(
            keypoint_label="nose", x=80.0, y=35.0, instance_label="wrong_1", group_id=1
        ),
        build_labelme_point_shape(
            keypoint_label="centroid",
            x=80.0,
            y=45.0,
            instance_label="wrong_1",
            group_id=1,
        ),
        build_labelme_point_shape(
            keypoint_label="tail_base",
            x=80.0,
            y=55.0,
            instance_label="wrong_1",
            group_id=1,
        ),
    ]
    _write_frame_json(pose_dir, 0, f0_shapes)

    res = correct_pose_ids_with_cutie_masks(mask_csv, pose_dir, apply_changes=False)
    assert any("malformed" in w.lower() for w in res.warnings)
    f0 = next(r for r in res.frame_records if r.frame_number == 0)
    # Bbox-only mode would have flagged ambiguous_mask_overlap (bbox IoU > 0.2) and
    # placed wrong_1's keypoints inside mouse_1's bbox; exact RLE yields zero issues!
    assert f0.tier == "auto_corrected"
    assert f0.issues == ()
    assert f0.mapping == {"wrong_2": "mouse_1", "wrong_1": "mouse_2"}
    assert f0.min_containment == pytest.approx(1.0)
    assert f0.min_margin >= 0.4

    # Preview inherits exact RLE image size (180, 160) and extracts non-rect L-contour!
    ov = load_frame_overlay_preview(mask_csv, pose_dir, 0, frame_record=f0)
    assert ov.image_size == pytest.approx((180.0, 160.0))
    m1_poly = dict(ov.masks)["mouse_1"]
    assert len(m1_poly) >= 5


def test_labelme_raster_mask_shape_type_exact_containment(tmp_path: Path) -> None:
    """LabelMe shape_type=='mask' base64 raster crops use exact pixel containment & IoU."""
    from annolid.utils.annotation_compat import img_arr_to_b64

    ann_dir = tmp_path / "raster_masks"
    ann_dir.mkdir()

    # Local crop for L-shape placed at origin (20, 20)
    crop1 = np.zeros((90, 90), dtype=np.uint8)
    crop1[0:90, 0:26] = 255
    crop1[60:90, 0:90] = 255

    # Local crop for mouse_2 placed inside the cutout at origin (58, 25)
    crop2 = np.full((40, 44), 255, dtype=np.uint8)

    shapes: List[Dict[str, Any]] = [
        {
            "label": "mouse_1",
            "shape_type": "mask",
            "points": [[20.0, 20.0], [110.0, 110.0]],
            "mask": img_arr_to_b64(crop1),
            "group_id": 1,
            "flags": {},
        },
        {
            "label": "mouse_2",
            "shape_type": "mask",
            "points": [[58.0, 25.0], [102.0, 65.0]],
            "mask": img_arr_to_b64(crop2),
            "group_id": 2,
            "flags": {},
        },
        build_labelme_point_shape(
            keypoint_label="nose", x=33.0, y=32.0, instance_label="pose_b", group_id=2
        ),
        build_labelme_point_shape(
            keypoint_label="centroid",
            x=33.0,
            y=95.0,
            instance_label="pose_b",
            group_id=2,
        ),
        build_labelme_point_shape(
            keypoint_label="tail_base",
            x=92.0,
            y=95.0,
            instance_label="pose_b",
            group_id=2,
        ),
        build_labelme_point_shape(
            keypoint_label="nose", x=80.0, y=35.0, instance_label="pose_a", group_id=1
        ),
        build_labelme_point_shape(
            keypoint_label="centroid",
            x=80.0,
            y=45.0,
            instance_label="pose_a",
            group_id=1,
        ),
        build_labelme_point_shape(
            keypoint_label="tail_base",
            x=80.0,
            y=55.0,
            instance_label="pose_a",
            group_id=1,
        ),
    ]
    _write_frame_json(ann_dir, 0, shapes)

    res = correct_pose_ids_with_cutie_masks(ann_dir, apply_changes=True)
    assert res.frames_aligned == 1
    assert res.needs_review_frames == 0
    assert res.auto_corrected_frames == 1
    assert res.frame_records[0].mapping == {"pose_b": "mouse_1", "pose_a": "mouse_2"}
    assert res.frame_records[0].min_containment == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 8. Auditable & Opt-In Chimera Keypoint Rescue (Transfer, Swap, Collision)
# ---------------------------------------------------------------------------


def test_chimera_rescue_transfer_mutual_swap_and_collision_guard(
    tmp_path: Path,
) -> None:
    """Chimera rescue transfers missing keypoints, performs mutual swaps, and guards collisions across dual storage."""
    ann_dir = tmp_path / "chimera_rescue_session"
    ann_dir.mkdir()
    _make_schema().save(ann_dir / "pose_schema.json")
    store = AnnotationStore(ann_dir / "chimera_rescue_session_annotations.ndjson")

    # Frame 0 (disk JSON): Missing-on-target transfer
    # mouse_1 has tail_base + right_ear inside mouse_2; mouse_2 is MISSING tail_base & right_ear.
    f0_m1_kps = _mouse_kps_at(
        80.0,
        50.0,
        inst_label="mouse_1",
        group_id=1,
        prefixed=True,
        foreign_tail_xy=(66.0, 150.0),
        foreign_ear_xy=(87.0, 156.0),
    )
    f0_m2_kps = [
        s
        for s in _mouse_kps_at(
            80.0, 150.0, inst_label="mouse_2", group_id=2, prefixed=True
        )
        if s["display_label"] not in {"tail_base", "right_ear"}
    ]
    _write_frame_json(
        ann_dir,
        0,
        [
            _cutie_mask_shape("mouse_1", 80.0, 50.0, group_id=1),
            _cutie_mask_shape("mouse_2", 80.0, 150.0, group_id=2),
            *f0_m1_kps,
            *f0_m2_kps,
        ],
        prefix="chimera_rescue_session",
    )

    # Frame 1 (AnnotationStore NDJSON): Mutual keypoint swap
    # mouse_1 has tail_base+right_ear inside mouse_2 AND mouse_2 has tail_base+right_ear inside mouse_1!
    f1_shapes = [
        _cutie_mask_shape("mouse_1", 80.0, 50.0, group_id=1),
        _cutie_mask_shape("mouse_2", 80.0, 150.0, group_id=2),
        *_mouse_kps_at(
            80.0,
            50.0,
            inst_label="mouse_1",
            group_id=1,
            foreign_tail_xy=(66.0, 150.0),
            foreign_ear_xy=(87.0, 156.0),
        ),
        *_mouse_kps_at(
            80.0,
            150.0,
            inst_label="mouse_2",
            group_id=2,
            foreign_tail_xy=(66.0, 50.0),
            foreign_ear_xy=(87.0, 56.0),
        ),
    ]
    store.put_frame(
        1,
        {
            "version": "5.0.1",
            "flags": {},
            "shapes": f1_shapes,
            "imagePath": "chimera_rescue_session_000000001.png",
            "imageData": None,
            "imageWidth": 320,
            "imageHeight": 200,
        },
    )

    # Frame 2 (disk JSON): Collision guard
    # mouse_1 has tail_base+right_ear inside mouse_2, while mouse_2 ALREADY has valid in-mask tail_base & right_ear!
    _write_frame_json(
        ann_dir,
        2,
        [
            _cutie_mask_shape("mouse_1", 80.0, 50.0, group_id=1),
            _cutie_mask_shape("mouse_2", 80.0, 150.0, group_id=2),
            *_mouse_kps_at(
                80.0,
                50.0,
                inst_label="mouse_1",
                group_id=1,
                foreign_tail_xy=(66.0, 150.0),
                foreign_ear_xy=(87.0, 156.0),
            ),
            *_mouse_kps_at(80.0, 150.0, inst_label="mouse_2", group_id=2),
        ],
        prefix="chimera_rescue_session",
    )

    # 1. Conservative default (auto_rescue_chimeras=False): flag-only, 0 keypoints rescued.
    default_res = correct_pose_ids_with_cutie_masks(ann_dir, apply_changes=False)
    assert default_res.needs_review_frames == 3
    assert default_res.chimera_keypoints_rescued == 0

    # 2. Opt-in auto_rescue_chimeras=True + apply_changes=True
    rescued = correct_pose_ids_with_cutie_masks(
        ann_dir,
        config=CutiePoseIDConfig(auto_rescue_chimeras=True),
        apply_changes=True,
    )
    assert (
        rescued.chimera_keypoints_rescued == 6
    )  # 2 on f0 + 4 on f1 (0 on colliding f2)
    f0_rec = next(r for r in rescued.frame_records if r.frame_number == 0)
    f1_rec = next(r for r in rescued.frame_records if r.frame_number == 1)
    f2_rec = next(r for r in rescued.frame_records if r.frame_number == 2)
    assert f0_rec.tier == "auto_corrected" and f0_rec.issues == ()
    assert f1_rec.tier == "auto_corrected" and f1_rec.issues == ()
    assert f2_rec.tier == "needs_review"
    assert "chimera_rescue_collision" in f2_rec.issues

    # Verify disk JSON frame 0: transferred keypoints now belong to mouse_2 with boolean flags
    f0_after = json.loads(
        (ann_dir / "chimera_rescue_session_000000000.json").read_text(encoding="utf-8")
    )
    f0_m2_pts = [
        s
        for s in f0_after["shapes"]
        if s["shape_type"] == "point" and s["instance_label"] == "mouse_2"
    ]
    assert {s["display_label"] for s in f0_m2_pts} == {
        "nose",
        "left_ear",
        "right_ear",
        "centroid",
        "tail_base",
    }
    transferred = [s for s in f0_m2_pts if s.get("chimera_rescued_from") == "mouse_1"]
    assert len(transferred) == 2
    assert all(s["label"].startswith("mouse_2_") for s in transferred)
    assert all(isinstance(v, bool) for s in transferred for v in s["flags"].values())
    assert all(s["flags"].get("cutie_chimera_rescued") is True for s in transferred)

    # Verify AnnotationStore frame 1: mutual swap put every keypoint inside its own mouse's y-lane!
    AnnotationStore.invalidate_cache()
    f1_after = AnnotationStore(
        ann_dir / "chimera_rescue_session_annotations.ndjson"
    ).get_frame(1)
    assert f1_after is not None
    f1_m1_ys = [
        s["points"][0][1]
        for s in f1_after["shapes"]
        if s["shape_type"] == "point" and s["instance_label"] == "mouse_1"
    ]
    f1_m2_ys = [
        s["points"][0][1]
        for s in f1_after["shapes"]
        if s["shape_type"] == "point" and s["instance_label"] == "mouse_2"
    ]
    assert len(f1_m1_ys) == 5 and all(y < 100.0 for y in f1_m1_ys)
    assert len(f1_m2_ys) == 5 and all(y > 100.0 for y in f1_m2_ys)

    # Verify disk JSON frame 2: collision prevented overwriting or duplicating mouse_2's keypoints!
    f2_after = json.loads(
        (ann_dir / "chimera_rescue_session_000000002.json").read_text(encoding="utf-8")
    )
    f2_m2_pts = [
        s
        for s in f2_after["shapes"]
        if s["shape_type"] == "point" and s["instance_label"] == "mouse_2"
    ]
    assert len(f2_m2_pts) == 5  # zero duplicates!

    # Re-running after apply confirms frames 0 and 1 are now 100% auto_verified!
    rerun = correct_pose_ids_with_cutie_masks(ann_dir, apply_changes=False)
    assert rerun.auto_verified_frames == 2
    assert rerun.needs_review_frames == 1


def test_chimera_rescue_decision_cli_dlc_export_and_gui(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    qapp: QtWidgets.QApplication,
) -> None:
    """AuditDecision(action='rescue_chimera'), CLI --auto-rescue-chimeras, DLC export, and GUI button all work end-to-end."""
    # 1. External DLC CSV mutual chimera swap + CLI --auto-rescue-chimeras export
    mask_csv = tmp_path / "chimera_masks.csv"
    with mask_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["frame_number", "x1", "y1", "x2", "y2", "instance_name", "cx", "cy"]
        )
        w.writerow([0, 40, 30, 120, 70, "mouse_1", 80, 50])
        w.writerow([0, 40, 130, 120, 170, "mouse_2", 80, 150])

    raw_ds = PoseDataset(
        frames=[
            PoseFrame(
                frame_index=0,
                instances=[
                    PoseInstance(
                        instance_name="mouse_1",
                        keypoints={
                            "nose": PosePoint(95.0, 50.0, score=0.95),
                            "left_ear": PosePoint(88.0, 44.0, score=0.95),
                            "centroid": PosePoint(80.0, 50.0, score=0.95),
                            "right_ear": PosePoint(88.0, 156.0, score=0.95),
                            "tail_base": PosePoint(64.0, 150.0, score=0.95),
                        },
                        track_id=1,
                    ),
                    PoseInstance(
                        instance_name="mouse_2",
                        keypoints={
                            "nose": PosePoint(95.0, 150.0, score=0.95),
                            "left_ear": PosePoint(88.0, 144.0, score=0.95),
                            "centroid": PosePoint(80.0, 150.0, score=0.95),
                            "right_ear": PosePoint(88.0, 56.0, score=0.95),
                            "tail_base": PosePoint(64.0, 50.0, score=0.95),
                        },
                        track_id=2,
                    ),
                ],
            )
        ],
        keypoints=["nose", "left_ear", "right_ear", "centroid", "tail_base"],
        instances=["mouse_1", "mouse_2"],
        multi_animal=True,
    )
    dlc_in = tmp_path / "chimera_dlc.csv"
    dlc_out = tmp_path / "chimera_dlc_fixed.csv"
    write_dlc_analysis_csv(raw_ds, dlc_in, multi_animal=True)

    rc = engine_cli.main(
        [
            "correct-pose-ids",
            str(mask_csv),
            "--pose-source",
            str(dlc_in),
            "--output",
            str(dlc_out),
            "--output-format",
            "deeplabcut-csv",
            "--auto-rescue-chimeras",
            "--apply",
            "--strict",
            "--json",
        ]
    )
    assert rc == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["chimera_keypoints_rescued"] == 4
    assert cli_payload["audit_decisions_needed"] == 0

    fixed_ds = read_dlc_analysis(dlc_out)
    by_name = {inst.instance_name: inst for inst in fixed_ds.frames[0].instances}
    assert by_name["mouse_1"].keypoints["tail_base"].y == pytest.approx(50.0)
    assert by_name["mouse_1"].keypoints["right_ear"].y == pytest.approx(56.0)
    assert by_name["mouse_2"].keypoints["tail_base"].y == pytest.approx(150.0)
    assert by_name["mouse_2"].keypoints["right_ear"].y == pytest.approx(156.0)

    # 2. Decision persistence + headless Qt GUI Rescue Chimera button + live overlay update
    ann_dir = tmp_path / "gui_chimera"
    ann_dir.mkdir()
    _make_schema().save(ann_dir / "pose_schema.json")
    _write_frame_json(
        ann_dir,
        0,
        [
            _cutie_mask_shape("mouse_1", 80.0, 50.0, group_id=1),
            _cutie_mask_shape("mouse_2", 80.0, 150.0, group_id=2),
            *_mouse_kps_at(
                80.0,
                50.0,
                inst_label="mouse_1",
                group_id=1,
                foreign_tail_xy=(66.0, 150.0),
                foreign_ear_xy=(87.0, 156.0),
            ),
            *_mouse_kps_at(
                80.0,
                150.0,
                inst_label="mouse_2",
                group_id=2,
                foreign_tail_xy=(66.0, 50.0),
                foreign_ear_xy=(87.0, 56.0),
            ),
        ],
    )

    dec_path = save_audit_decisions(
        [
            AuditDecision(
                span_id="review_f0_0",
                frame_start=0,
                frame_end=0,
                action="rescue_chimera",
            )
        ],
        tmp_path / "rescue_decisions.json",
    )
    loaded_decs = load_audit_decisions(dec_path)
    assert loaded_decs[0].action == "rescue_chimera"

    dlg = CutiePoseIDAuditDialog(initial_mask_source=ann_dir)
    widget = dlg.audit_widget
    preview_res = widget.run_preview(synchronous=True)
    assert preview_res is not None
    assert preview_res.audit_decisions_needed == 1
    widget.spans_table.selectRow(0)
    qapp.processEvents()
    assert widget.rescue_chimera_btn.isEnabled() is True
    assert widget.corr_preview_canvas._preview is not None
    assert len(widget.corr_preview_canvas._preview.corrected_foreign_keypoints) == 4
    assert len(widget.corr_preview_canvas._preview.rescued_keypoints) == 0

    widget.rescue_chimera_selected_span()
    qapp.processEvents()
    assert widget.effective_result is not None
    assert widget.effective_result.audit_decisions_needed == 0
    assert widget.effective_result.chimera_keypoints_rescued == 4
    assert widget.corr_preview_canvas._preview is not None
    assert len(widget.corr_preview_canvas._preview.corrected_foreign_keypoints) == 0
    assert len(widget.corr_preview_canvas._preview.rescued_keypoints) == 4
    # Confirm painting both Before and After canvases with green rescue rings succeeds cleanly
    widget.orig_preview_canvas.grab()
    widget.corr_preview_canvas.grab()
    dlg.close()
    qapp.processEvents()

    # 3. Verify colliding chimera in GUI stays pending with collision badge
    coll_dir = tmp_path / "gui_chimera_collision"
    coll_dir.mkdir()
    _write_frame_json(
        coll_dir,
        0,
        [
            _cutie_mask_shape("mouse_1", 80.0, 50.0, group_id=1),
            _cutie_mask_shape("mouse_2", 80.0, 150.0, group_id=2),
            *_mouse_kps_at(
                80.0,
                50.0,
                inst_label="mouse_1",
                group_id=1,
                foreign_tail_xy=(66.0, 150.0),
                foreign_ear_xy=(87.0, 156.0),
            ),
            *_mouse_kps_at(80.0, 150.0, inst_label="mouse_2", group_id=2),
        ],
    )
    coll_dlg = CutiePoseIDAuditDialog(initial_mask_source=coll_dir)
    coll_widget = coll_dlg.audit_widget
    coll_widget.run_preview(synchronous=True)
    coll_widget.spans_table.selectRow(0)
    qapp.processEvents()
    coll_widget.rescue_chimera_selected_span()
    qapp.processEvents()
    assert coll_widget.effective_result is not None
    assert coll_widget.effective_result.audit_decisions_needed == 1
    assert coll_widget.effective_result.chimera_keypoints_rescued == 0
    assert "0 / 1" in coll_widget.decisions_counter_label.text()
    assert coll_widget.spans_table.item(0, 0).text() == "Rescue (collision)"
    coll_dlg.close()
    qapp.processEvents()


def test_fastpose_prefixed_labels_without_schema_instances_resolve_cleanly(
    tmp_path: Path,
) -> None:
    """FastPose-style prefixed labels (mouse_1_nose + group_id=1) with PoseSchema.instances=[]
    strip the dynamic instance prefix cleanly, never double-prefix (resident_mouse_1_nose),
    and preserve canonical keypoint names for collision-safe chimera rescue."""
    from annolid.annotation.pose_schema import PoseSchema
    from annolid.annotation.shape_identity import (
        parse_shape_identity,
        resolve_point_shape_identity,
    )

    schema = PoseSchema(
        keypoints=[
            "nose",
            "left_ear",
            "right_ear",
            "neck",
            "left_hip",
            "right_hip",
            "tail_base",
        ],
        edges=[("nose", "neck"), ("neck", "tail_base")],
    )
    assert schema.instances == []

    # Exact schema keypoint must NOT be split into an instance prefix
    assert (
        parse_shape_identity(
            {"label": "left_ear", "group_id": 1}, pose_schema=schema
        ).keypoint
        == "left_ear"
    )
    assert resolve_point_shape_identity(
        {"label": "left_ear", "group_id": 1}, pose_schema=schema
    ) == ("instance_1", "left_ear", 1)

    # Dynamic FastPose prefixes (mouse_1_*, track_2_*) strip longest known keypoint suffix
    assert resolve_point_shape_identity(
        {"label": "mouse_1_tail_base", "group_id": 1}, pose_schema=schema
    ) == ("mouse_1", "tail_base", 1)
    assert resolve_point_shape_identity(
        {"label": "track_12_left_ear", "group_id": 12}, pose_schema=schema
    ) == ("track_12", "left_ear", 12)

    # End-to-end Cutie Pose ID correction + chimera rescue on FastPose-formatted JSON
    mask_dir = tmp_path / "masks"
    pose_dir = tmp_path / "fastpose"
    out_dir = tmp_path / "out_rescued"
    mask_dir.mkdir()
    pose_dir.mkdir()
    schema.save(pose_dir / "pose_schema.json")

    _write_frame_json(
        mask_dir,
        0,
        [
            _cutie_mask_shape("resident", 80.0, 50.0, group_id=1),
            _cutie_mask_shape("intruder", 80.0, 150.0, group_id=2),
        ],
    )
    # FastPose shapes: no instance_label/display_label, only label="mouse_1_<kp>" + group_id.
    # Reciprocal chimera: mouse_1's tail_base & left_hip landed in intruder's mask and vice versa.
    fp_shapes = [
        {
            "label": "mouse_1_nose",
            "points": [[98.0, 50.0]],
            "group_id": 1,
            "shape_type": "point",
            "score": 0.9,
        },
        {
            "label": "mouse_1_left_ear",
            "points": [[87.0, 44.0]],
            "group_id": 1,
            "shape_type": "point",
            "score": 0.9,
        },
        {
            "label": "mouse_1_right_ear",
            "points": [[87.0, 56.0]],
            "group_id": 1,
            "shape_type": "point",
            "score": 0.9,
        },
        {
            "label": "mouse_1_neck",
            "points": [[82.0, 50.0]],
            "group_id": 1,
            "shape_type": "point",
            "score": 0.9,
        },
        {
            "label": "mouse_1_right_hip",
            "points": [[72.0, 54.0]],
            "group_id": 1,
            "shape_type": "point",
            "score": 0.9,
        },
        # Foreign keypoints on intruder
        {
            "label": "mouse_1_left_hip",
            "points": [[72.0, 146.0]],
            "group_id": 1,
            "shape_type": "point",
            "score": 0.9,
        },
        {
            "label": "mouse_1_tail_base",
            "points": [[64.0, 150.0]],
            "group_id": 1,
            "shape_type": "point",
            "score": 0.9,
        },
        # Mouse 2 on intruder with reciprocal foreign left_hip & tail_base on resident
        {
            "label": "mouse_2_nose",
            "points": [[98.0, 150.0]],
            "group_id": 2,
            "shape_type": "point",
            "score": 0.9,
        },
        {
            "label": "mouse_2_left_ear",
            "points": [[87.0, 144.0]],
            "group_id": 2,
            "shape_type": "point",
            "score": 0.9,
        },
        {
            "label": "mouse_2_right_ear",
            "points": [[87.0, 156.0]],
            "group_id": 2,
            "shape_type": "point",
            "score": 0.9,
        },
        {
            "label": "mouse_2_neck",
            "points": [[82.0, 150.0]],
            "group_id": 2,
            "shape_type": "point",
            "score": 0.9,
        },
        {
            "label": "mouse_2_right_hip",
            "points": [[72.0, 154.0]],
            "group_id": 2,
            "shape_type": "point",
            "score": 0.9,
        },
        {
            "label": "mouse_2_left_hip",
            "points": [[72.0, 46.0]],
            "group_id": 2,
            "shape_type": "point",
            "score": 0.9,
        },
        {
            "label": "mouse_2_tail_base",
            "points": [[64.0, 50.0]],
            "group_id": 2,
            "shape_type": "point",
            "score": 0.9,
        },
    ]
    _write_frame_json(pose_dir, 0, fp_shapes)

    res = correct_pose_ids_with_cutie_masks(
        mask_dir,
        pose_source=pose_dir,
        pose_schema=schema,
        output_path=out_dir,
        config=CutiePoseIDConfig(
            auto_rescue_chimeras=True, keypoint_naming_style="prefixed"
        ),
        apply_changes=True,
    )
    assert res.chimera_keypoints_rescued == 4
    out_json = next(
        p for p in sorted(out_dir.glob("*.json")) if p.name != "pose_schema.json"
    )
    out_payload = json.loads(out_json.read_text(encoding="utf-8"))
    labels = sorted(s["label"] for s in out_payload["shapes"])
    assert "resident_nose" in labels
    assert "intruder_tail_base" in labels
    assert not any("mouse_1" in lbl or "mouse_2" in lbl for lbl in labels)
    # Every rescued tail_base landed inside its own animal's mask (y=50 for resident, y=150 for intruder)
    by_lbl = {s["label"]: s["points"][0] for s in out_payload["shapes"]}
    assert by_lbl["resident_tail_base"][1] == pytest.approx(50.0)
    assert by_lbl["intruder_tail_base"][1] == pytest.approx(150.0)


def test_chimera_rescue_does_not_spawn_orphan_instance_on_unmatched_mask(
    tmp_path: Path,
) -> None:
    """Chimera rescue must hold (not spawn a 2-kp orphan skeleton) when the target mask has no matched pose."""
    ann_dir = tmp_path / "orphan_guard"
    ann_dir.mkdir()
    _make_schema().save(ann_dir / "pose_schema.json")

    # Two Cutie masks exist, but ONLY mouse_1 has a detected pose (mouse_2 is unmatched).
    # Two of mouse_1's keypoints stray inside mouse_2's mask -> chimera_pose.
    _write_frame_json(
        ann_dir,
        0,
        [
            _cutie_mask_shape("mouse_1", 80.0, 50.0, group_id=1),
            _cutie_mask_shape("mouse_2", 80.0, 150.0, group_id=2),
            *_mouse_kps_at(
                80.0,
                50.0,
                inst_label="mouse_1",
                group_id=1,
                prefixed=True,
                foreign_tail_xy=(66.0, 150.0),
                foreign_ear_xy=(87.0, 156.0),
            ),
        ],
        prefix="orphan_guard",
    )

    out_dir = tmp_path / "orphan_guard_out"
    res = correct_pose_ids_with_cutie_masks(
        ann_dir,
        output_path=out_dir,
        config=CutiePoseIDConfig(auto_rescue_chimeras=True),
        apply_changes=True,
    )
    assert res.chimera_keypoints_rescued == 0
    assert res.needs_review_frames == 1
    f0_rec = res.frame_records[0]
    assert "chimera_rescue_collision" in f0_rec.issues
    assert "chimera_pose" in f0_rec.issues

    # Output JSON must NOT contain any newly spawned mouse_2 point shapes!
    out_payload = json.loads(
        (out_dir / "orphan_guard_000000000.json").read_text(encoding="utf-8")
    )
    point_instances = {
        s.get("instance_label")
        for s in out_payload["shapes"]
        if s.get("shape_type") == "point"
    }
    assert point_instances == {"mouse_1"}


def test_cutie_mask_swap_detected_across_brief_mask_dropout(tmp_path: Path) -> None:
    """A mask swap hidden behind a 1..12-frame single-animal dropout must still fire cutie_mask_swap_suspect."""
    ann_dir = tmp_path / "dropout_swap"
    ann_dir.mkdir()
    _make_schema().save(ann_dir / "pose_schema.json")

    for f in range(12):
        if f < 4:
            shapes = [
                _cutie_mask_shape("mouse_1", 100.0, 200.0, group_id=1),
                _cutie_mask_shape("mouse_2", 260.0, 200.0, group_id=2),
                *_mouse_kps_at(
                    100.0, 200.0, inst_label="p1", group_id=1, prefixed=True
                ),
                *_mouse_kps_at(
                    260.0, 200.0, inst_label="p2", group_id=2, prefixed=True
                ),
            ]
        elif f in (4, 5, 6):
            # mouse_2 drops out while mouse_1 stays visible near x=102.
            shapes = [
                _cutie_mask_shape("mouse_1", 102.0, 200.0, group_id=1),
                *_mouse_kps_at(
                    102.0, 200.0, inst_label="p1", group_id=1, prefixed=True
                ),
            ]
        else:
            # Both reappear at f=7 with Cutie masks SWAPPED!
            shapes = [
                _cutie_mask_shape("mouse_1", 260.0, 200.0, group_id=1),
                _cutie_mask_shape("mouse_2", 102.0, 200.0, group_id=2),
                *_mouse_kps_at(
                    102.0, 200.0, inst_label="p1", group_id=1, prefixed=True
                ),
                *_mouse_kps_at(
                    260.0, 200.0, inst_label="p2", group_id=2, prefixed=True
                ),
            ]
        _write_frame_json(ann_dir, f, shapes, prefix="drop")

    res = correct_pose_ids_with_cutie_masks(ann_dir, apply_changes=False)
    swap_frames = [
        rec.frame_number
        for rec in res.frame_records
        if "cutie_mask_swap_suspect" in rec.issues
    ]
    assert swap_frames == [7]

    swap_span = next(
        sp
        for sp in res.needs_review_spans
        if "cutie_mask_swap_suspect" in sp.issue_codes
    )
    dec = AuditDecision(
        span_id=swap_span.span_id,
        frame_start=swap_span.frame_start,
        frame_end=swap_span.frame_end,
        action="swap",
        swap_pair=("mouse_1", "mouse_2"),
        propagate_forward=True,
    )
    fixed = recompute_result_with_decisions(res, [dec])
    for rec in fixed.frame_records:
        if rec.frame_number >= 7:
            by_obs = {a.observed_pose_id: a.assigned_mask_id for a in rec.assignments}
            assert by_obs == {"p1": "mouse_1", "p2": "mouse_2"}


def test_cutie_mask_swap_across_overlap_crossing_without_passthrough_false_positive(
    tmp_path: Path,
) -> None:
    """Velocity-extrapolated post-overlap check flags bounce-back swaps while ignoring clean pass-throughs."""
    # (a) Crossing with swap at overlap exit (f=6)
    swap_dir = tmp_path / "overlap_swap"
    swap_dir.mkdir()
    _make_schema().save(swap_dir / "pose_schema.json")
    for f in range(12):
        x_right = 100.0 + 20.0 * f
        x_left = 300.0 - 20.0 * f
        m1_x, m2_x = (x_right, x_left) if f < 6 else (x_left, x_right)
        _write_frame_json(
            swap_dir,
            f,
            [
                _cutie_mask_shape("mouse_1", m1_x, 200.0, group_id=1),
                _cutie_mask_shape("mouse_2", m2_x, 200.0, group_id=2),
                *_mouse_kps_at(
                    x_right, 200.0, inst_label="p1", group_id=1, prefixed=True
                ),
                *_mouse_kps_at(
                    x_left, 200.0, inst_label="p2", group_id=2, prefixed=True
                ),
            ],
            prefix="ovswap",
        )
    res_swap = correct_pose_ids_with_cutie_masks(swap_dir, apply_changes=False)
    swap_frames = [
        rec.frame_number
        for rec in res_swap.frame_records
        if "cutie_mask_swap_suspect" in rec.issues
    ]
    assert swap_frames == [6]

    # (b) Identical crossing WITHOUT swap (clean pass-through -> 0 false positives)
    clean_dir = tmp_path / "overlap_clean"
    clean_dir.mkdir()
    _make_schema().save(clean_dir / "pose_schema.json")
    for f in range(12):
        x_right = 100.0 + 20.0 * f
        x_left = 300.0 - 20.0 * f
        _write_frame_json(
            clean_dir,
            f,
            [
                _cutie_mask_shape("mouse_1", x_right, 200.0, group_id=1),
                _cutie_mask_shape("mouse_2", x_left, 200.0, group_id=2),
                *_mouse_kps_at(
                    x_right, 200.0, inst_label="p1", group_id=1, prefixed=True
                ),
                *_mouse_kps_at(
                    x_left, 200.0, inst_label="p2", group_id=2, prefixed=True
                ),
            ],
            prefix="ovclean",
        )
    res_clean = correct_pose_ids_with_cutie_masks(clean_dir, apply_changes=False)
    clean_swaps = [
        rec.frame_number
        for rec in res_clean.frame_records
        if "cutie_mask_swap_suspect" in rec.issues
    ]
    assert clean_swaps == []
