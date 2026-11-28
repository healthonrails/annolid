"""Core regression tests for SLEAP-inspired Annolid pose & annotation upgrades."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from annolid.annotation.keypoint_visibility import KeypointVisibility
from annolid.annotation.labelme2coco import _list_labelme_pairs
from annolid.annotation.labelme2yolo import Labelme2YOLO
from annolid.annotation.negative_frames import (
    NEGATIVE_FRAME_FLAG,
    discover_negative_frame_indices,
    has_non_zone_shapes,
    is_labeled_frame_payload,
    is_negative_frame_payload,
    set_negative_frame_flag,
    strip_system_frame_flags,
)
from annolid.annotation.pose_interop.model import (
    PoseDataset,
    PoseFrame,
    PoseInstance,
    PosePoint,
)
from annolid.annotation.pose_schema import PoseSchema
from annolid.data.frame_sampling import discover_labeled_frame_indices
from annolid.datasets.labelme_collection import is_labeled_labelme_json
from annolid.gui.pose_instance_merge import (
    group_pose_instance_shapes,
    merge_pose_instance_shapes,
)
from annolid.gui.widgets.labeling_progress_dashboard import (
    _stats_from_index_payload,
    analyze_labeling_project,
)
from annolid.postprocessing.pose_label_qc import (
    PoseLabelQCConfig,
    run_pose_label_qc,
    write_pose_label_qc_report,
)
from annolid.postprocessing.pose_video_renderer import (
    PoseVideoRenderConfig,
    draw_pose_frame_overlay,
    render_pose_video,
)
from annolid.utils.annotation_store import AnnotationStore
from annolid.utils.palette import (
    BASE_INSTANCE_PALETTE_RGB,
    ciede2000_distance,
    get_instance_color_bgr,
    get_instance_color_rgb,
    get_instance_palette_rgb,
)


def _mouse_schema() -> PoseSchema:
    return PoseSchema(
        version="1.0",
        keypoints=[
            "nose",
            "left_ear",
            "right_ear",
            "neck",
            "spine",
            "left_hip",
            "right_hip",
            "tail_base",
            "tail_mid",
            "tail_tip",
        ],
        edges=[
            ("nose", "left_ear"),
            ("nose", "right_ear"),
            ("nose", "neck"),
            ("neck", "spine"),
            ("spine", "left_hip"),
            ("spine", "right_hip"),
            ("spine", "tail_base"),
            ("tail_base", "tail_mid"),
            ("tail_mid", "tail_tip"),
        ],
        symmetry_pairs=[
            ("left_ear", "right_ear"),
            ("left_hip", "right_hip"),
        ],
        instances=["mouse_1", "mouse_2"],
    )


def _normal_mouse_instance(
    name: str,
    *,
    cx: float = 200.0,
    cy: float = 200.0,
    scale: float = 1.0,
    flipped_lr: bool = False,
    curled: bool = False,
    is_predicted: bool = False,
) -> PoseInstance:
    """Build a realistic top-down mouse pose (head -> tail along +x, or curled)."""
    s = float(scale)
    sign = -1.0 if flipped_lr else 1.0
    if not curled:
        coords = {
            "nose": (cx - 40 * s, cy),
            "left_ear": (cx - 28 * s, cy - 16 * s * sign),
            "right_ear": (cx - 28 * s, cy + 16 * s * sign),
            "neck": (cx - 20 * s, cy),
            "spine": (cx + 10 * s, cy),
            "left_hip": (cx + 16 * s, cy - 18 * s * sign),
            "right_hip": (cx + 16 * s, cy + 18 * s * sign),
            "tail_base": (cx + 40 * s, cy),
            "tail_mid": (cx + 68 * s, cy),
            "tail_tip": (cx + 96 * s, cy),
        }
    else:
        # C-shaped curled posture: head points down-right, hips curve back up-left.
        # Local tangent nose->neck is (+x, 0), neck->spine is (0, +y), spine->tail_base is (-x, 0).
        coords = {
            "nose": (cx - 20 * s, cy - 20 * s),
            "left_ear": (cx - 10 * s, cy - 34 * s),
            "right_ear": (cx - 10 * s, cy - 6 * s),
            "neck": (cx + 10 * s, cy - 20 * s),
            "spine": (cx + 10 * s, cy + 20 * s),
            "left_hip": (cx + 28 * s, cy + 20 * s),
            "right_hip": (cx - 8 * s, cy + 20 * s),
            "tail_base": (cx - 20 * s, cy + 20 * s),
            "tail_mid": (cx - 45 * s, cy + 15 * s),
            "tail_tip": (cx - 68 * s, cy + 8 * s),
        }
        if flipped_lr:
            # Swap left/right ears and hips on the curled pose cleanly.
            coords["left_ear"], coords["right_ear"] = (
                coords["right_ear"],
                coords["left_ear"],
            )
            coords["left_hip"], coords["right_hip"] = (
                coords["right_hip"],
                coords["left_hip"],
            )
    return PoseInstance(
        instance_name=name,
        keypoints={
            kp: PosePoint(x=float(x), y=float(y), score=0.95, visibility=2)
            for kp, (x, y) in coords.items()
        },
        is_predicted=is_predicted,
    )


def _write_dummy_png(path: Path, w: int = 120, h: int = 90) -> None:
    img = np.full((h, w, 3), 64, dtype=np.uint8)
    cv2.imwrite(str(path), img)


# ----------------------------------------------------------------------
# 1. Perceptually distinguishable CIEDE2000 palette
# ----------------------------------------------------------------------
def test_perceptual_palette_preserves_base_and_scales_distinctly() -> None:
    first_8 = get_instance_palette_rgb(8)
    assert first_8 == BASE_INSTANCE_PALETTE_RGB

    pal28 = get_instance_palette_rgb(28)
    assert len(pal28) == 28
    assert len(set(pal28)) == 28

    # Dynamic growth beyond 28 is deterministic, monotonic, and distinct.
    pal45_a = get_instance_palette_rgb(45)
    pal45_b = get_instance_palette_rgb(45)
    assert pal45_a == pal45_b
    assert pal45_a[:28] == pal28
    assert len(set(pal45_a)) == 45

    # Verify adjacent dynamic colors have meaningful CIEDE2000 perceptual separation.
    for idx in range(28, 45):
        r, g, b = get_instance_color_rgb(idx)
        assert get_instance_color_bgr(idx) == (b, g, r)
        min_de = min(ciede2000_distance((r, g, b), pal45_a[j]) for j in range(idx))
        assert min_de >= 8.0


# ----------------------------------------------------------------------
# 2. Negative frames core, discovery, YOLO/COCO export, and dashboard
# ----------------------------------------------------------------------
def test_negative_frame_helpers_and_dual_storage_discovery(tmp_path: Path) -> None:
    payload_neg = {"flags": {NEGATIVE_FRAME_FLAG: True}, "shapes": []}
    payload_conflict = {
        "flags": {NEGATIVE_FRAME_FLAG: True},
        "shapes": [
            {
                "label": "mouse",
                "shape_type": "polygon",
                "points": [[1, 1], [5, 1], [5, 5]],
            }
        ],
    }
    payload_zone_only = {
        "flags": {NEGATIVE_FRAME_FLAG: True},
        "shapes": [
            {
                "label": "arena",
                "shape_type": "polygon",
                "points": [[0, 0], [10, 0], [10, 10]],
                "flags": {"zone": True},
            }
        ],
    }

    assert is_negative_frame_payload(payload_neg) is True
    assert has_non_zone_shapes(payload_neg) is False
    assert is_labeled_frame_payload(payload_neg, include_negative=True) is True
    assert is_labeled_frame_payload(payload_neg, include_negative=False) is False

    assert has_non_zone_shapes(payload_zone_only) is False
    assert has_non_zone_shapes(payload_conflict) is True

    updated = set_negative_frame_flag({"grooming": True}, True)
    assert updated[NEGATIVE_FRAME_FLAG] is True
    assert strip_system_frame_flags(updated) == {"grooming": True}
    assert NEGATIVE_FRAME_FLAG not in set_negative_frame_flag(updated, False)

    # Dual storage: per-frame JSON (frame 2 negative, frame 5 conflict) + NDJSON store (frame 9 negative).
    vid_dir = tmp_path / "trial1"
    vid_dir.mkdir()
    (vid_dir / "trial1_000000002.json").write_text(
        json.dumps(payload_neg), encoding="utf-8"
    )
    (vid_dir / "trial1_000000005.json").write_text(
        json.dumps(payload_conflict), encoding="utf-8"
    )
    store = AnnotationStore.for_frame_path(vid_dir / "trial1_000000000.json")
    store.put_frame(
        9,
        {
            "imagePath": "trial1_000000009.png",
            "imageHeight": 90,
            "imageWidth": 120,
            "shapes": [],
            "flags": {NEGATIVE_FRAME_FLAG: True},
        },
    )

    neg_frames, conflicts = discover_negative_frame_indices(vid_dir)
    assert neg_frames == {2, 5, 9}
    assert conflicts == {5}

    labeled_with_neg = discover_labeled_frame_indices(vid_dir, include_negative=True)
    labeled_without_neg = discover_labeled_frame_indices(
        vid_dir, include_negative=False
    )
    assert labeled_with_neg == {2, 5, 9}
    assert labeled_without_neg == {5}


def test_negative_frames_in_yolo_coco_and_dashboard(tmp_path: Path) -> None:
    ds_dir = tmp_path / "dataset"
    ds_dir.mkdir()

    # Frame 0: labeled object
    img0 = ds_dir / "frame_000.png"
    _write_dummy_png(img0)
    (ds_dir / "frame_000.json").write_text(
        json.dumps(
            {
                "version": "5.0.0",
                "flags": {},
                "imagePath": "frame_000.png",
                "imageData": None,
                "imageHeight": 90,
                "imageWidth": 120,
                "shapes": [
                    {
                        "label": "mouse",
                        "shape_type": "rectangle",
                        "points": [[10.0, 10.0], [50.0, 40.0]],
                        "group_id": None,
                        "flags": {},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # Frame 1: explicit negative frame (no shapes)
    img1 = ds_dir / "frame_001.png"
    _write_dummy_png(img1)
    neg_json = ds_dir / "frame_001.json"
    neg_json.write_text(
        json.dumps(
            {
                "version": "5.0.0",
                "flags": {NEGATIVE_FRAME_FLAG: True},
                "imagePath": "frame_001.png",
                "imageData": None,
                "imageHeight": 90,
                "imageWidth": 120,
                "shapes": [],
            }
        ),
        encoding="utf-8",
    )

    # Frame 2: truly unlabeled empty json
    img2 = ds_dir / "frame_002.png"
    _write_dummy_png(img2)
    empty_json = ds_dir / "frame_002.json"
    empty_json.write_text(
        json.dumps(
            {
                "version": "5.0.0",
                "flags": {},
                "imagePath": "frame_002.png",
                "imageData": None,
                "imageHeight": 90,
                "imageWidth": 120,
                "shapes": [],
            }
        ),
        encoding="utf-8",
    )

    assert is_labeled_labelme_json(neg_json, include_negative=True) is True
    assert is_labeled_labelme_json(neg_json, include_negative=False) is False
    assert is_labeled_labelme_json(empty_json, include_negative=True) is False

    # Labelme2YOLO: must NOT invent a bogus class from frame_001, and must emit empty .txt
    converter = Labelme2YOLO(str(ds_dir))
    assert dict(converter.label_to_id_dict) == {"mouse": 0}
    yolo_objs = converter.get_yolo_objects(
        neg_json, json.loads(neg_json.read_text(encoding="utf-8")), img1
    )
    assert yolo_objs == []

    # labelme2coco pair discovery: includes frame_000 and negative frame_001, skips empty frame_002
    coco_pairs = _list_labelme_pairs(ds_dir)
    image_names = {img.name for _js, img in coco_pairs}
    assert "frame_000.png" in image_names
    assert "frame_001.png" in image_names
    assert "frame_002.png" not in image_names

    # Dashboard stats: counts frame_000 + frame_001 as labeled (1 negative).
    stats = analyze_labeling_project(project_root=ds_dir, annotation_root=ds_dir)
    assert stats.labeled_files == 2
    assert stats.negative_files == 1

    from_idx = _stats_from_index_payload(
        {
            "total_images": 3,
            "total_annotation_files": 3,
            "labeled_files": 2,
            "negative_files": 1,
            "total_shapes": 1,
            "created_files": 2,
            "edited_files": 0,
            "coverage_percent": 66.7,
        },
        project_root=ds_dir,
        annotation_root=ds_dir,
    )
    assert from_idx is not None
    assert from_idx.negative_files == 1


# ----------------------------------------------------------------------
# 3. AnnotationStore.remove_frames_outside_range
# ----------------------------------------------------------------------
def test_annotation_store_remove_frames_outside_range(tmp_path: Path) -> None:
    store = AnnotationStore.for_frame_path(tmp_path / "vid_000000000.json")
    for frame in range(10):
        store.put_frame(
            frame,
            {"imagePath": f"vid_{frame:09d}.png", "shapes": [], "flags": {}},
        )
    removed = store.remove_frames_outside_range(3, 6, protected_frames={1, 9})
    # Kept: protected {1, 9} + range {3, 4, 5, 6} -> removed {0, 2, 7, 8} = 4
    assert removed == 4
    remaining = set(store.iter_frame_numbers_fast())
    assert remaining == {1, 3, 4, 5, 6, 9}


# ----------------------------------------------------------------------
# 4. Pose Label QC engine & CLI
# ----------------------------------------------------------------------
def test_pose_label_qc_all_detectors_and_occluded_exclusion(tmp_path: Path) -> None:
    schema = _mouse_schema()
    frames: list[PoseFrame] = []

    # 8 clean normal frames (including 2 clean curled poses -> must NOT false-positive!).
    for f in range(6):
        frames.append(
            PoseFrame(
                frame_index=f,
                instances=[_normal_mouse_instance("mouse_1", cx=200 + f * 5, cy=200)],
            )
        )
    for f in (6, 7):
        frames.append(
            PoseFrame(
                frame_index=f,
                instances=[
                    _normal_mouse_instance("mouse_1", cx=220, cy=210, curled=True)
                ],
            )
        )

    # Frame 8: Curled + L/R swapped -> MUST flag lr_flip!
    frames.append(
        PoseFrame(
            frame_index=8,
            instances=[
                _normal_mouse_instance(
                    "mouse_1", cx=220, cy=210, curled=True, flipped_lr=True
                )
            ],
        )
    )

    # Frame 9: Chimera (front half on mouse A at x=100, back half on mouse B at x=500!)
    front = _normal_mouse_instance("mouse_1", cx=100, cy=200)
    back = _normal_mouse_instance("mouse_2", cx=500, cy=200)
    chimera_kps = {}
    for kp in ("nose", "left_ear", "right_ear", "neck"):
        chimera_kps[kp] = front.keypoints[kp]
    for kp in ("spine", "left_hip", "right_hip", "tail_base", "tail_mid", "tail_tip"):
        chimera_kps[kp] = back.keypoints[kp]
    frames.append(
        PoseFrame(
            frame_index=9,
            instances=[PoseInstance(instance_name="mouse_1", keypoints=chimera_kps)],
        )
    )

    # Frame 10: Complementary split (two partial instances belonging to one animal)
    full = _normal_mouse_instance("mouse_1", cx=250, cy=220)
    part_a = PoseInstance(
        instance_name="mouse_1",
        keypoints={
            k: full.keypoints[k] for k in ("nose", "left_ear", "right_ear", "neck")
        },
    )
    part_b = PoseInstance(
        instance_name="mouse_2",
        keypoints={
            k: full.keypoints[k]
            for k in ("spine", "left_hip", "right_hip", "tail_base")
        },
    )
    frames.append(PoseFrame(frame_index=10, instances=[part_a, part_b]))

    # Frame 11: Bone outlier (only tail_tip stretched wildly far away)
    bone_bad = _normal_mouse_instance("mouse_1", cx=200, cy=200)
    bone_bad.keypoints["tail_tip"] = PosePoint(
        x=480.0, y=200.0, score=0.9, visibility=2
    )
    frames.append(PoseFrame(frame_index=11, instances=[bone_bad]))

    # Frame 12: Pose extent collapse (tiny mouse 0.15x normal size)
    frames.append(
        PoseFrame(
            frame_index=12,
            instances=[_normal_mouse_instance("mouse_1", cx=200, cy=200, scale=0.15)],
        )
    )

    # Frame 13: Chain order reversal (tail_mid and tail_tip swapped -> 180 deg turn)
    chain_bad = _normal_mouse_instance("mouse_1", cx=200, cy=200)
    chain_bad.keypoints["tail_mid"], chain_bad.keypoints["tail_tip"] = (
        chain_bad.keypoints["tail_tip"],
        chain_bad.keypoints["tail_mid"],
    )
    frames.append(PoseFrame(frame_index=13, instances=[chain_bad]))

    # Frame 14: Occluded outlier point -> MUST NOT trigger bone_outlier when exclude_occluded_geometry=True!
    occ_inst = _normal_mouse_instance("mouse_1", cx=200, cy=200)
    occ_inst.keypoints["tail_tip"] = PosePoint(
        x=900.0, y=900.0, score=0.5, visibility=int(KeypointVisibility.OCCLUDED)
    )
    frames.append(PoseFrame(frame_index=14, instances=[occ_inst]))

    # Frame 15: Predicted flipped instance -> MUST be skipped when user_instances_only=True!
    frames.append(
        PoseFrame(
            frame_index=15,
            instances=[
                _normal_mouse_instance(
                    "mouse_1", cx=200, cy=200, flipped_lr=True, is_predicted=True
                )
            ],
        )
    )

    dataset = PoseDataset(
        frames=frames,
        keypoints=list(schema.keypoints),
        edges=list(schema.edges),
        symmetry_pairs=list(schema.symmetry_pairs),
        instances=["mouse_1", "mouse_2"],
    )

    cfg = PoseLabelQCConfig(
        user_instances_only=True,
        exclude_occluded_geometry=True,
        detect_chain_order=True,
        ordered_chains=(
            ("nose", "neck", "spine", "tail_base", "tail_mid", "tail_tip"),
        ),
    )
    report = run_pose_label_qc(dataset, pose_schema=schema, config=cfg)

    by_frame_type = {(fl.frame_index, fl.issue_type) for fl in report.flags}

    # Clean & curled-clean frames must NOT be flagged.
    for clean_f in range(8):
        assert all(fl.frame_index != clean_f for fl in report.flags), (
            f"Unexpected flag on clean frame {clean_f}: {report.flags}"
        )

    assert (8, "lr_flip") in by_frame_type
    assert (9, "chimera") in by_frame_type
    assert (10, "duplicate_split") in by_frame_type
    assert (11, "bone_outlier") in by_frame_type
    assert (12, "pose_extent") in by_frame_type
    assert (13, "chain_order") in by_frame_type

    # Frame 14's far-away occluded point was excluded -> no bone_outlier!
    assert (14, "bone_outlier") not in by_frame_type
    assert report.occluded_keypoints_excluded >= 1

    # Frame 15 was predicted -> skipped when user_instances_only=True!
    assert report.skipped_predicted_instances == 1
    assert (15, "lr_flip") not in by_frame_type

    # Enabling predicted instances catches frame 15.
    report_with_pred = run_pose_label_qc(
        dataset,
        pose_schema=schema,
        config=PoseLabelQCConfig(user_instances_only=False),
    )
    assert any(
        fl.frame_index == 15 and fl.issue_type == "lr_flip"
        for fl in report_with_pred.flags
    )

    # Atomic JSON + CSV report export
    artifacts = write_pose_label_qc_report(report, tmp_path / "qc_out")
    assert Path(artifacts["json"]).is_file()
    assert Path(artifacts["csv"]).is_file()
    parsed = json.loads(Path(artifacts["json"]).read_text(encoding="utf-8"))
    assert parsed["flagged_frame_count"] == len(report.flagged_frames)


def test_pose_label_qc_negative_conflict_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from annolid.engine.cli import main as cli_main

    label_dir = tmp_path / "trial_qc"
    label_dir.mkdir()
    (label_dir / "trial_qc_000000003.json").write_text(
        json.dumps(
            {
                "version": "5.0.0",
                "flags": {NEGATIVE_FRAME_FLAG: True},
                "imagePath": "trial_qc_000000003.png",
                "imageHeight": 100,
                "imageWidth": 100,
                "shapes": [
                    {
                        "label": "nose",
                        "shape_type": "point",
                        "points": [[30.0, 40.0]],
                        "flags": {},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    rc = cli_main(["pose-qc", str(label_dir), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["issue_counts"].get("negative_conflict") == 1


# ----------------------------------------------------------------------
# 5. Motion trail rendering (centroid / specific node / alpha fade / labeled-only)
# ----------------------------------------------------------------------
def test_pose_video_renderer_enhanced_trails_and_labeled_only(tmp_path: Path) -> None:
    video_path = tmp_path / "demo.mp4"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120)
    )
    assert writer.isOpened()
    for _ in range(6):
        writer.write(np.full((120, 160, 3), 40, dtype=np.uint8))
    writer.release()

    schema = PoseSchema(
        version="1.0",
        keypoints=["nose", "tail"],
        edges=[("nose", "tail")],
        instances=["m1"],
    )
    # Only frames 1, 3, 5 have poses -> labeled-only export must render exactly 3 frames.
    ds = PoseDataset(
        frames=[
            PoseFrame(
                frame_index=f,
                instances=[
                    PoseInstance(
                        instance_name="m1",
                        keypoints={
                            "nose": PosePoint(20 + f * 15, 40, 0.9, 2),
                            "tail": PosePoint(10 + f * 15, 50, 0.9, 2),
                        },
                    )
                ],
            )
            for f in (1, 3, 5)
        ],
        keypoints=["nose", "tail"],
        edges=[("nose", "tail")],
        instances=["m1"],
    )

    out_vid = tmp_path / "rendered_labeled_only.mp4"
    res = render_pose_video(
        video_path,
        ds,
        out_vid,
        pose_schema=schema,
        config=PoseVideoRenderConfig(
            trail_length=5,
            trail_node="centroid",
            trail_alpha=0.8,
            trail_alpha_fade=True,
            include_unlabeled=False,
        ),
    )
    assert res.frames_rendered == 3
    assert res.frames_with_pose == 3
    assert out_vid.is_file()

    # Direct overlay test with specific keypoint trail + 12 distinct instances.
    base_img = np.zeros((120, 160, 3), dtype=np.uint8)
    trails: dict = {}
    multi_insts = [
        PoseInstance(
            instance_name=f"m_{i}",
            keypoints={"nose": PosePoint(10 + i * 10, 30, 0.9, 2)},
        )
        for i in range(12)
    ]
    cfg = PoseVideoRenderConfig(
        trail_length=4, trail_node="nose", trail_alpha=0.65, trail_alpha_fade=True
    )
    _ = draw_pose_frame_overlay(
        base_img,
        PoseFrame(frame_index=0, instances=multi_insts),
        edges=[],
        keypoint_index={"nose": 0},
        instance_index={f"m_{i}": i for i in range(12)},
        config=cfg,
        trails=trails,
    )
    multi_insts_2 = [
        PoseInstance(
            instance_name=f"m_{i}",
            keypoints={"nose": PosePoint(14 + i * 10, 42, 0.9, 2)},
        )
        for i in range(12)
    ]
    out_frame = draw_pose_frame_overlay(
        base_img,
        PoseFrame(frame_index=1, instances=multi_insts_2),
        edges=[],
        keypoint_index={"nose": 0},
        instance_index={f"m_{i}": i for i in range(12)},
        config=cfg,
        trails=trails,
    )
    assert len(trails) == 12
    assert int(out_frame.sum()) > 0


# ----------------------------------------------------------------------
# 6. Merge partial pose instances (identity-safe!)
# ----------------------------------------------------------------------
class _DummyPoint:
    def __init__(self, x: float, y: float) -> None:
        self._x = float(x)
        self._y = float(y)

    def x(self) -> float:
        return self._x

    def y(self) -> float:
        return self._y


class _EqualDummyShape:
    """Shape whose __eq__ compares by value to test object-identity removal safety."""

    def __init__(
        self,
        label: str,
        x: float,
        y: float,
        *,
        shape_type: str = "point",
        group_id=None,
        vis: int = 2,
        flags: dict | None = None,
    ) -> None:
        self.label = label
        self.shape_type = shape_type
        self.group_id = group_id
        self.points = [_DummyPoint(x, y)]
        self.flags = dict(flags or {})
        self.other_data = {"visibility": int(vis)} if shape_type == "point" else {}
        self.point_labels = [int(vis)] if shape_type == "point" else []
        self.visible = True

    def copy(self) -> "_EqualDummyShape":
        return _EqualDummyShape(
            self.label,
            self.points[0].x(),
            self.points[0].y(),
            shape_type=self.shape_type,
            group_id=self.group_id,
            vis=int(self.other_data.get("visibility", 2)),
            flags=dict(self.flags),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _EqualDummyShape):
            return False
        return (
            self.shape_type == other.shape_type
            and self.points[0].x() == other.points[0].x()
            and self.points[0].y() == other.points[0].y()
        )


def test_merge_pose_instance_shapes_adopts_missing_replaces_occluded_and_uses_identity() -> (
    None
):
    schema = PoseSchema(
        version="1.0",
        keypoints=["nose", "left_ear", "tail_base"],
        edges=[("nose", "tail_base")],
        instances=["mouse_1", "mouse_2"],
    )
    arena = _EqualDummyShape("arena", 0, 0, shape_type="polygon", flags={"zone": True})
    s_nose = _EqualDummyShape("mouse_1_nose", 10, 10, group_id=1, vis=2)
    s_ear_occ = _EqualDummyShape("mouse_1_left_ear", 12, 12, group_id=1, vis=1)

    # Donor shares identical coordinates for nose (value-equal to s_nose!),
    # has a visible left_ear (should replace occluded survivor ear),
    # and provides missing tail_base (should be adopted and retargeted).
    d_nose_eq = _EqualDummyShape("mouse_2_nose", 10, 10, group_id=2, vis=2)
    d_ear_vis = _EqualDummyShape("mouse_2_left_ear", 15, 16, group_id=2, vis=2)
    d_tail = _EqualDummyShape("mouse_2_tail_base", 40, 20, group_id=2, vis=2)

    bystander = _EqualDummyShape("mouse_3_nose", 90, 90, group_id=3, vis=2)

    all_shapes = [arena, s_nose, s_ear_occ, d_nose_eq, d_ear_vis, d_tail, bystander]
    groups = group_pose_instance_shapes(all_shapes, pose_schema=schema)
    assert [g.instance_label for g in groups] == ["mouse_1", "mouse_2", "mouse_3"]

    res = merge_pose_instance_shapes(
        all_shapes, groups[0].shapes, groups[1].shapes, pose_schema=schema
    )
    assert res.survivor_label == "mouse_1"
    assert res.donor_label == "mouse_2"
    assert set(res.adopted_keypoints) == {"left_ear", "tail_base"}
    assert res.kept_survivor_keypoints == ("nose",)
    assert res.removed_donor_count == 1

    # Survivor nose MUST still be present (exact object s_nose), arena & bystander untouched.
    assert any(s is arena for s in res.shapes)
    assert any(s is s_nose for s in res.shapes)
    assert any(s is bystander for s in res.shapes)
    assert not any(s is s_ear_occ for s in res.shapes)

    m1_shapes = [s for s in res.shapes if s.label.startswith("mouse_1_")]
    assert {s.label for s in m1_shapes} == {
        "mouse_1_nose",
        "mouse_1_left_ear",
        "mouse_1_tail_base",
    }
    assert all(s.group_id == 1 for s in m1_shapes)
    ear_merged = next(s for s in m1_shapes if s.label == "mouse_1_left_ear")
    assert (ear_merged.points[0].x(), ear_merged.points[0].y()) == (15.0, 16.0)
    assert ear_merged.other_data["visibility"] == 2
