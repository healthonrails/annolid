from __future__ import annotations

import json
import math
import random
from itertools import permutations
from pathlib import Path

import pytest

from annolid.postprocessing.identity_governor import (
    IdentityGovernor,
    inspect_annotation_folder,
    run_identity_governor,
    validate_governor_policy,
)
from annolid.postprocessing.temporal_identity_repair import (
    _solve_global_assignment,
    run_temporal_identity_repair,
)
from annolid.postprocessing.zone_schema import build_zone_shape
from annolid.utils.annotation_store import AnnotationStore
from annolid.utils.body_part_shapes import build_body_part_shape_dict


def _rect(cx: float, cy: float, size: float = 10.0) -> list[list[float]]:
    half = size / 2.0
    return [
        [cx - half, cy - half],
        [cx + half, cy - half],
        [cx + half, cy + half],
        [cx - half, cy + half],
    ]


def _oriented_rect(
    cx: float,
    cy: float,
    width: float,
    height: float,
    angle_degrees: float,
) -> list[list[float]]:
    radians = math.radians(angle_degrees)
    cos_a = math.cos(radians)
    sin_a = math.sin(radians)
    corners = [
        (-width / 2.0, -height / 2.0),
        (width / 2.0, -height / 2.0),
        (width / 2.0, height / 2.0),
        (-width / 2.0, height / 2.0),
    ]
    return [
        [cx + x * cos_a - y * sin_a, cy + x * sin_a + y * cos_a] for x, y in corners
    ]


def _shape(label: str, track_id: int, cx: float, cy: float) -> dict:
    track_token = str(track_id)
    return {
        "label": label,
        "instance_label": label,
        "shape_type": "polygon",
        "points": _rect(cx, cy),
        "track_id": track_token,
        "tracking_id": track_token,
        "instance_id": track_token,
        "group_id": track_token,
        "flags": {
            "instance_label": label,
            "track_id": track_token,
            "tracking_id": track_token,
            "instance_id": track_token,
            "group_id": track_token,
        },
    }


def _write_frame(
    root: Path,
    frame_number: int,
    left_label: str,
    left_track: int,
    left_xy: tuple[float, float],
    right_label: str,
    right_track: int,
    right_xy: tuple[float, float],
) -> None:
    payload = {
        "version": "5.0.1",
        "shapes": [
            _shape(left_label, left_track, left_xy[0], left_xy[1]),
            _shape(right_label, right_track, right_xy[0], right_xy[1]),
        ],
        "imagePath": "",
        "imageData": None,
    }
    path = root / f"session_{frame_number:09d}.json"
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _make_test_session(tmp_path: Path) -> tuple[Path, Path]:
    annotation_dir = tmp_path / "session"
    annotation_dir.mkdir()

    # Frames 0-1: canonical identity assignment (track 1=alpha, track 2=beta).
    _write_frame(annotation_dir, 0, "alpha", 1, (15, 50), "beta", 2, (50, 50))
    _write_frame(annotation_dir, 1, "alpha", 1, (18, 50), "beta", 2, (52, 50))
    # Frames 2-3: wrestling/ambiguity region with swapped labels and IDs.
    _write_frame(annotation_dir, 2, "beta", 2, (45, 50), "alpha", 1, (47, 50))
    _write_frame(annotation_dir, 3, "beta", 2, (46, 50), "alpha", 1, (48, 50))
    # Frames 4-5: animals separate; geometric evidence is decisive.
    _write_frame(annotation_dir, 4, "beta", 2, (85, 50), "alpha", 1, (15, 50))
    _write_frame(annotation_dir, 5, "beta", 2, (88, 50), "alpha", 1, (12, 50))

    zone_path = tmp_path / "zones.json"
    zone_payload = {
        "shapes": [
            build_zone_shape(
                "left_zone",
                [[0, 0], [30, 100]],
                shape_type="rectangle",
                zone_kind="chamber",
                description="left lane",
            ),
            build_zone_shape(
                "right_zone",
                [[70, 0], [100, 100]],
                shape_type="rectangle",
                zone_kind="chamber",
                description="right lane",
            ),
        ]
    }
    zone_path.write_text(
        json.dumps(zone_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return annotation_dir, zone_path


def _policy() -> dict:
    return {
        "metric_aliases": {
            "in_left": "zone.inside.left_zone",
            "in_right": "zone.inside.right_zone",
            "dist_to_track_1": "distance.to_track.1",
            "dist_to_track_2": "distance.to_track.2",
            "nearest": "distance.nearest",
            "shape_area": "area",
        },
        "rules": [
            {
                "name": "alpha_when_right_far_from_track1",
                "assign_label": "alpha",
                "conditions": [
                    {"metric": "in_right", "op": "eq", "value": True},
                    {"metric": "dist_to_track_1", "op": "gte", "value": 50.0},
                    {"metric": "shape_area", "op": "gte", "value": 80.0},
                ],
            },
            {
                "name": "beta_when_left_far_from_track2",
                "assign_label": "beta",
                "conditions": [
                    {"metric": "in_left", "op": "eq", "value": True},
                    {"metric": "dist_to_track_2", "op": "gte", "value": 50.0},
                    {"metric": "shape_area", "op": "gte", "value": 80.0},
                ],
            },
        ],
        "ambiguity_conditions": [
            {"metric": "nearest", "op": "lte", "value": 5.0},
        ],
        "canonical_track_ids": {"alpha": "1", "beta": "2"},
    }


def _frame_shapes(annotation_dir: Path, frame_number: int) -> list[dict]:
    path = annotation_dir / f"session_{frame_number:09d}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(payload["shapes"])


def test_identity_governor_dry_run_reports_swap(tmp_path: Path):
    annotation_dir, zone_path = _make_test_session(tmp_path)
    result = run_identity_governor(
        annotation_dir=annotation_dir,
        policy=_policy(),
        zone_file=zone_path,
        apply_changes=False,
    )

    assert result.dry_run is True
    assert result.updated_files == 0
    assert result.updated_shapes == 0
    assert len(result.proposed_corrections) == 2
    assert result.report_path.exists()

    frame2 = _frame_shapes(annotation_dir, 2)
    labels = sorted(shape["instance_label"] for shape in frame2)
    assert labels == ["alpha", "beta"]
    # Dry-run must not rewrite swapped frame content.
    assert frame2[0]["track_id"] == "2"
    assert frame2[1]["track_id"] == "1"


def test_identity_governor_apply_repairs_labels_and_ids(tmp_path: Path):
    annotation_dir, zone_path = _make_test_session(tmp_path)
    result = run_identity_governor(
        annotation_dir=annotation_dir,
        policy=_policy(),
        zone_file=zone_path,
        apply_changes=True,
    )

    assert result.dry_run is False
    assert result.updated_files >= 4
    assert result.updated_shapes >= 8

    for frame_number in (2, 3, 4, 5):
        shapes = _frame_shapes(annotation_dir, frame_number)
        by_track = {str(shape["track_id"]): shape for shape in shapes}
        assert set(by_track.keys()) == {"1", "2"}
        assert by_track["1"]["instance_label"] == "alpha"
        assert by_track["2"]["instance_label"] == "beta"
        assert str(by_track["1"]["group_id"]) == "1"
        assert str(by_track["2"]["group_id"]) == "2"
        assert by_track["1"]["flags"]["instance_label"] == "alpha"
        assert by_track["2"]["flags"]["instance_label"] == "beta"


def test_identity_governor_supports_aggregate_zone_metrics(tmp_path: Path):
    annotation_dir = tmp_path / "session"
    annotation_dir.mkdir()
    for frame_number in (0, 1):
        payload = {
            "version": "5.0.1",
            "shapes": [
                _shape("beta", 1, 10 + frame_number, 50),
                _shape("alpha", 2, 80, 50),
            ],
            "imagePath": "",
            "imageData": None,
        }
        (annotation_dir / f"session_{frame_number:09d}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    zone_path = tmp_path / "zones.json"
    zone_payload = {
        "shapes": [
            build_zone_shape(
                "left_stim_chamber",
                [[0, 0], [30, 100]],
                shape_type="rectangle",
                zone_kind="chamber",
                occupant_role="stim",
                access_state="open",
            ),
            build_zone_shape(
                "connector_tube",
                [[40, 0], [60, 100]],
                shape_type="rectangle",
                zone_kind="connector_tube",
                occupant_role="neutral",
                access_state="open",
                extra_flags={"neutral_zone": True},
            ),
        ]
    }
    zone_path.write_text(
        json.dumps(zone_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    policy = {
        "metric_aliases": {
            "in_stim_chamber": "zone.inside.stim_chamber",
            "in_neutral_transit": "zone.inside.neutral_transit",
        },
        "rules": [
            {
                "name": "alpha_when_in_stim_chamber",
                "assign_label": "alpha",
                "conditions": [
                    {"metric": "in_stim_chamber", "op": "eq", "value": True},
                    {"metric": "in_neutral_transit", "op": "eq", "value": False},
                ],
                "apply_to_track_ids": ["1"],
            }
        ],
        "interesting_track_ids": ["1"],
    }

    result = run_identity_governor(
        annotation_dir=annotation_dir,
        policy=policy,
        zone_file=zone_path,
        apply_changes=False,
    )

    assert len(result.proposed_corrections) == 1
    correction = result.proposed_corrections[0]
    assert correction.track_id == "1"
    assert correction.corrected_label == "alpha"


def _label_only_shape(
    label: str,
    cx: float,
    cy: float,
    *,
    points: list[list[float]] | None = None,
    note: str = "",
) -> dict:
    payload = {
        "label": label,
        "shape_type": "polygon",
        "points": points or _rect(cx, cy),
        "description": (
            f"motion_index: 0.0; note: {note}" if note else "motion_index: 0.0"
        ),
        "annotation_source": "cutie_vos",
    }
    if note:
        payload["other_data"] = {
            "note": note,
            "annotation_source": "cutie_vos",
        }
    return {
        **payload,
    }


def _write_label_only_frame(
    root: Path,
    frame_number: int,
    left_label: str,
    left_xy: tuple[float, float],
    right_label: str,
    right_xy: tuple[float, float],
) -> None:
    payload = {
        "version": "5.0.1",
        "shapes": [
            _label_only_shape(left_label, left_xy[0], left_xy[1]),
            _label_only_shape(right_label, right_xy[0], right_xy[1]),
        ],
        "imagePath": "",
        "imageData": None,
    }
    (root / f"session_{frame_number:09d}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_label_only_shapes_frame(
    root: Path,
    frame_number: int,
    shapes: list[dict],
) -> None:
    payload = {
        "version": "5.0.1",
        "shapes": shapes,
        "imagePath": "",
        "imageData": None,
    }
    (root / f"session_{frame_number:09d}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def test_temporal_identity_repair_corrects_label_only_cutie_switch(
    tmp_path: Path,
) -> None:
    annotation_dir = tmp_path / "cutie"
    annotation_dir.mkdir()
    _write_label_only_frame(
        annotation_dir,
        0,
        "mouse_1",
        (10, 50),
        "mouse_2",
        (90, 50),
    )
    _write_label_only_frame(
        annotation_dir,
        1,
        "mouse_1",
        (20, 50),
        "mouse_2",
        (80, 50),
    )
    _write_label_only_frame(
        annotation_dir,
        2,
        "mouse_2",
        (30, 50),
        "mouse_1",
        (70, 50),
    )

    dry_run = run_temporal_identity_repair(
        annotation_dir=annotation_dir,
        expected_instance_count=2,
        max_match_distance=35,
        apply_changes=False,
    )

    assert dry_run.dry_run is True
    assert dry_run.updated_files == 0
    assert dry_run.updated_shapes == 0
    assert len(dry_run.proposed_corrections) == 2
    assert dry_run.report_path.exists()
    assert [shape["label"] for shape in _frame_shapes(annotation_dir, 2)] == [
        "mouse_2",
        "mouse_1",
    ]

    applied = run_temporal_identity_repair(
        annotation_dir=annotation_dir,
        expected_instance_count=2,
        max_match_distance=35,
        apply_changes=True,
    )

    assert applied.dry_run is False
    assert applied.updated_files == 1
    assert applied.updated_shapes == 2
    repaired = _frame_shapes(annotation_dir, 2)
    assert [shape["label"] for shape in repaired] == ["mouse_1", "mouse_2"]
    assert repaired[0]["flags"]["annolid_correction"] == (
        "temporal_identity_switch_corrected"
    )
    assert repaired[1]["flags"]["track_id"] == "mouse_2"


def test_temporal_identity_repair_handles_cutie_recovery_duplicate_ids(
    tmp_path: Path,
) -> None:
    annotation_dir = tmp_path / "cutie_recovery"
    annotation_dir.mkdir()
    _write_label_only_frame(
        annotation_dir,
        0,
        "mouse_1",
        (10, 50),
        "mouse_2",
        (90, 50),
    )
    _write_label_only_frame(
        annotation_dir,
        1,
        "mouse_1",
        (20, 50),
        "mouse_2",
        (80, 50),
    )
    _write_label_only_shapes_frame(
        annotation_dir,
        2,
        [
            _label_only_shape("mouse_2", 70, 50),
        ],
    )
    _write_label_only_shapes_frame(
        annotation_dir,
        3,
        [
            _label_only_shape(
                "mouse_2",
                40,
                50,
                note="recovered_from_nearest_previous_complete_frame",
            ),
            _label_only_shape("mouse_2", 60, 50),
        ],
    )

    result = run_temporal_identity_repair(
        annotation_dir=annotation_dir,
        expected_instance_count=2,
        max_match_distance=35,
        apply_changes=True,
    )

    assert result.updated_files == 2
    assert result.updated_shapes == 2
    frame2 = _frame_shapes(annotation_dir, 2)
    assert sorted(shape["label"] for shape in frame2) == ["mouse_1", "mouse_2"]
    filled = [shape for shape in frame2 if shape["label"] == "mouse_1"][0]
    assert filled["flags"]["annolid_correction"] == "occlusion_gap_carried"
    frame3 = _frame_shapes(annotation_dir, 3)
    assert [shape["label"] for shape in frame3] == ["mouse_1", "mouse_2"]
    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert report["quality_event_counts"]["missing_id_before_repair"] == 2
    assert report["quality_event_counts"]["duplicate_id_before_repair"] == 1
    assert report["quality_event_counts"]["cutie_recovery_note"] == 1
    assert report["problematic_prediction_frames"] == 2


def _write_oriented_label_frame(
    root: Path,
    frame_number: int,
    first_label: str,
    first_xy: tuple[float, float],
    first_angle: float,
    second_label: str,
    second_xy: tuple[float, float],
    second_angle: float,
) -> None:
    payload = {
        "version": "5.0.1",
        "shapes": [
            _label_only_shape(
                first_label,
                first_xy[0],
                first_xy[1],
                points=_oriented_rect(
                    first_xy[0],
                    first_xy[1],
                    width=8.0,
                    height=22.0,
                    angle_degrees=first_angle,
                ),
            ),
            _label_only_shape(
                second_label,
                second_xy[0],
                second_xy[1],
                points=_oriented_rect(
                    second_xy[0],
                    second_xy[1],
                    width=8.0,
                    height=22.0,
                    angle_degrees=second_angle,
                ),
            ),
        ],
        "imagePath": "",
        "imageData": None,
    }
    (root / f"session_{frame_number:09d}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def test_temporal_identity_repair_uses_velocity_during_crossing(
    tmp_path: Path,
) -> None:
    annotation_dir = tmp_path / "cutie_crossing"
    annotation_dir.mkdir()
    _write_oriented_label_frame(
        annotation_dir,
        0,
        "mouse_1",
        (10, 50),
        90,
        "mouse_2",
        (90, 50),
        0,
    )
    _write_oriented_label_frame(
        annotation_dir,
        1,
        "mouse_1",
        (40, 50),
        90,
        "mouse_2",
        (60, 50),
        0,
    )
    # Nearest-centroid matching would keep this swapped frame unchanged:
    # x=70 is closer to mouse_2's last position, but mouse_1's velocity predicts it.
    _write_oriented_label_frame(
        annotation_dir,
        2,
        "mouse_2",
        (70, 50),
        90,
        "mouse_1",
        (30, 50),
        0,
    )

    result = run_temporal_identity_repair(
        annotation_dir=annotation_dir,
        expected_instance_count=2,
        max_match_distance=45,
        apply_changes=True,
    )

    assert result.updated_files == 1
    assert result.updated_shapes == 2
    repaired = _frame_shapes(annotation_dir, 2)
    assert [shape["label"] for shape in repaired] == ["mouse_1", "mouse_2"]
    assert repaired[0]["flags"]["track_id"] == "mouse_1"
    assert repaired[1]["flags"]["track_id"] == "mouse_2"


def test_identity_governor_preserves_zero_track_ids_and_supports_label_only_shapes(
    tmp_path: Path,
) -> None:
    # 1. Integer track_id=0 / group_id=0 must not be dropped.
    zero_dir = tmp_path / "zero_ids"
    zero_dir.mkdir()
    for frame_num in (0, 1):
        payload = {
            "version": "5.0.1",
            "shapes": [
                {
                    "label": "beta",
                    "instance_label": "beta",
                    "shape_type": "polygon",
                    "points": _rect(85.0, 50.0),
                    "track_id": 0,
                    "group_id": 0,
                    "flags": {"instance_label": "beta", "track_id": 0, "group_id": 0},
                },
                {
                    "label": "alpha",
                    "instance_label": "alpha",
                    "shape_type": "polygon",
                    "points": _rect(15.0, 50.0),
                    "track_id": 1,
                    "group_id": 1,
                    "flags": {"instance_label": "alpha", "track_id": 1, "group_id": 1},
                },
            ],
            "imagePath": "",
            "imageData": None,
        }
        (zero_dir / f"session_{frame_num:09d}.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    policy = {
        "rules": [
            {
                "name": "track0_on_right_is_alpha",
                "assign_label": "alpha",
                "conditions": [
                    {"metric": "track_id", "op": "eq", "value": 0},
                    {"metric": "centroid_x", "op": "gte", "value": 70.0},
                ],
            },
            {
                "name": "track1_on_left_is_beta",
                "assign_label": "beta",
                "conditions": [
                    {"metric": "track_id", "op": "in", "value": [1]},
                    {"metric": "centroid_x", "op": "lte", "value": 30.0},
                ],
            },
        ],
        "canonical_track_ids": {"alpha": 1, "beta": 0},
    }
    res = run_identity_governor(zero_dir, policy, apply_changes=True)
    assert res.scanned_observations == 4
    assert len(res.proposed_corrections) == 2
    assert res.updated_files == 2
    shapes = _frame_shapes(zero_dir, 0)
    assert shapes[0]["label"] == "alpha"
    assert shapes[0]["group_id"] == 1
    assert isinstance(shapes[0]["group_id"], int)
    assert shapes[1]["label"] == "beta"
    assert shapes[1]["group_id"] == 0
    assert isinstance(shapes[1]["group_id"], int)

    # 2. Label-only CUTIE shapes (no track_id / group_id) are also governed cleanly.
    label_only_dir = tmp_path / "label_only"
    label_only_dir.mkdir()
    _write_label_only_frame(label_only_dir, 0, "mouse_2", (85, 50), "mouse_1", (15, 50))
    label_policy = {
        "rules": [
            {
                "name": "right_is_mouse_1",
                "assign_label": "mouse_1",
                "conditions": [{"metric": "x", "op": "gte", "value": 70.0}],
            },
            {
                "name": "left_is_mouse_2",
                "assign_label": "mouse_2",
                "conditions": [{"metric": "x", "op": "lte", "value": 30.0}],
            },
        ]
    }
    res_lo = run_identity_governor(label_only_dir, label_policy, apply_changes=True)
    assert res_lo.scanned_observations == 2
    assert [s["label"] for s in _frame_shapes(label_only_dir, 0)] == [
        "mouse_1",
        "mouse_2",
    ]


def test_identity_governor_excludes_points_and_syncs_child_group_ids(
    tmp_path: Path,
) -> None:
    session_dir = tmp_path / "with_keypoints"
    session_dir.mkdir()
    # Frame 0: animal alpha at x=15 with a nose keypoint right on top (16, 50),
    # and animal beta at x=85 with a nose keypoint (86, 50) + body-part polygon.
    # If point keypoints were ingested as observations, distance.nearest would be ~1px
    # instead of 70px and would break ambiguity / distance rules.
    payload = {
        "version": "5.0.1",
        "shapes": [
            {
                "label": "beta",
                "instance_label": "beta",
                "shape_type": "polygon",
                "points": _rect(85.0, 50.0),
                "group_id": 2,
                "flags": {"instance_label": "beta", "group_id": 2},
            },
            {
                "label": "beta_nose",
                "instance_label": "beta",
                "shape_type": "point",
                "points": [[86.0, 50.0]],
                "group_id": 2,
                "flags": {},
            },
            build_body_part_shape_dict(
                points=_rect(85.0, 50.0, size=4.0),
                parent_instance="beta",
                part_label="head",
                group_id=2,
                label_override="beta:head",
            ),
            {
                "label": "alpha",
                "instance_label": "alpha",
                "shape_type": "polygon",
                "points": _rect(15.0, 50.0),
                "group_id": 1,
                "flags": {"instance_label": "alpha", "group_id": 1},
            },
            {
                "label": "alpha_nose",
                "instance_label": "alpha",
                "shape_type": "point",
                "points": [[16.0, 50.0]],
                "group_id": 1,
                "flags": {},
            },
            build_body_part_shape_dict(
                points=_rect(15.0, 50.0, size=4.0),
                parent_instance="alpha",
                part_label="head",
                group_id=1,
                label_override="alpha:head",
            ),
        ],
        "imagePath": "",
        "imageData": None,
    }
    (session_dir / "session_000000000.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )

    policy = {
        "rules": [
            {
                "name": "alpha_right_well_separated",
                "assign_label": "alpha",
                "conditions": [
                    {"metric": "x", "op": "gte", "value": 70.0},
                    {"metric": "distance.nearest", "op": "gte", "value": 50.0},
                ],
            },
            {
                "name": "beta_left_well_separated",
                "assign_label": "beta",
                "conditions": [
                    {"metric": "x", "op": "lte", "value": 30.0},
                    {"metric": "distance.nearest", "op": "gte", "value": 50.0},
                ],
            },
        ],
        "canonical_track_ids": {"alpha": "1", "beta": "2"},
    }

    res = run_identity_governor(session_dir, policy, apply_changes=True)
    # Only the 2 whole-animal polygons are counted as observations.
    assert res.scanned_observations == 2
    assert len(res.proposed_corrections) == 2

    shapes = _frame_shapes(session_dir, 0)
    assert shapes[0]["label"] == "alpha"
    assert shapes[0]["group_id"] == 1
    assert shapes[1]["label"] == "alpha_nose"
    assert shapes[1]["group_id"] == 1
    assert shapes[2]["label"] == "alpha:head"
    assert shapes[2]["parent_instance"] == "alpha"
    assert shapes[2]["group_id"] == 1
    assert shapes[3]["label"] == "beta"
    assert shapes[3]["group_id"] == 2
    assert shapes[4]["label"] == "beta_nose"
    assert shapes[4]["group_id"] == 2
    assert shapes[5]["label"] == "beta:head"
    assert shapes[5]["parent_instance"] == "beta"
    assert shapes[5]["group_id"] == 2


def test_identity_governor_per_rule_streak_deduplication_and_conflict_free_spans(
    tmp_path: Path,
) -> None:
    session_dir = tmp_path / "streak_and_spans"
    session_dir.mkdir()

    # Track 1 is labeled "gamma" throughout frames 0..5:
    # - Frame 0: strong rule A (min_streak=1) matches "alpha" -> should NOT be blocked by weak rule B (min_streak=10)!
    # - Frames 1-2: ambiguous neutral zone
    # - Frames 3-4: strong rule C matches "beta" (should NOT backtrack across frame 0..2 claimed by "alpha")
    # - Frame 5: two duplicate track_id=2 shapes on a single frame matching a min_streak=2 rule -> must NOT pass!
    frame_specs = [
        (0, [_shape("gamma", 1, 90, 50), _shape("other", 9, 10, 50)]),
        (1, [_shape("gamma", 1, 50, 50), _shape("other", 9, 51, 50)]),
        (2, [_shape("gamma", 1, 50, 50), _shape("other", 9, 51, 50)]),
        (3, [_shape("gamma", 1, 10, 50), _shape("other", 9, 90, 50)]),
        (4, [_shape("gamma", 1, 10, 50), _shape("other", 9, 90, 50)]),
        (
            5,
            [
                _shape("gamma", 2, 95, 50),
                _shape("gamma", 2, 96, 50),
                _shape("other", 9, 10, 50),
            ],
        ),
    ]
    for fnum, shapes in frame_specs:
        (session_dir / f"session_{fnum:09d}.json").write_text(
            json.dumps({"version": "5.0.1", "shapes": shapes}), encoding="utf-8"
        )

    policy = {
        "rules": [
            {
                "name": "strong_alpha",
                "assign_label": "alpha",
                "conditions": [
                    {"metric": "x", "op": "gte", "value": 85.0},
                    {"metric": "track_id", "op": "eq", "value": "1"},
                ],
                "min_streak_frames": 1,
                "priority": 20,
            },
            {
                "name": "weak_alpha",
                "assign_label": "alpha",
                "conditions": [{"metric": "x", "op": "gte", "value": 40.0}],
                "min_streak_frames": 10,
                "priority": 1,
            },
            {
                "name": "beta_left",
                "assign_label": "beta",
                "conditions": [
                    {"metric": "x", "op": "lte", "value": 15.0},
                    {"metric": "track_id", "op": "eq", "value": "1"},
                ],
                "min_streak_frames": 2,
                "priority": 20,
            },
            {
                "name": "track2_needs_two_frames",
                "assign_label": "delta",
                "conditions": [
                    {"metric": "x", "op": "gte", "value": 90.0},
                    {"metric": "track_id", "op": "eq", "value": "2"},
                ],
                "min_streak_frames": 2,
                "priority": 20,
            },
        ],
        "ambiguity_conditions": [
            {"metric": "distance.nearest", "op": "lte", "value": 5.0}
        ],
    }

    res = run_identity_governor(session_dir, policy, apply_changes=True)
    # Track 2's 2 duplicate shapes on frame 5 are only 1 distinct frame -> no correction for track 2.
    assert all(c.track_id == "1" for c in res.proposed_corrections)
    # Track 1 has two strictly non-overlapping corrections ("alpha" then "beta").
    assert len(res.proposed_corrections) == 2
    first_c, second_c = res.proposed_corrections
    assert first_c.corrected_label == "alpha"
    assert second_c.corrected_label == "beta"
    assert first_c.frame_end < second_c.frame_start
    # Each shape in frames 0..4 was modified exactly once (5 shapes total).
    assert res.updated_shapes == 5


def test_identity_governor_geometry_speed_window_and_post_repair_conflict_audit(
    tmp_path: Path,
) -> None:
    session_dir = tmp_path / "metrics_and_conflicts"
    session_dir.mkdir()
    for fnum, (x1, x2) in enumerate([(10, 20), (12, 60), (14, 100), (16, 140)]):
        shapes = [
            {
                **_shape("mouse_a", 1, x1, 50),
                "points": _oriented_rect(
                    x1, 50, width=30.0, height=10.0, angle_degrees=0
                ),
            },
            {
                **_shape("mouse_b", 2, x2, 50),
                "points": _oriented_rect(
                    x2, 50, width=10.0, height=10.0, angle_degrees=0
                ),
            },
        ]
        (session_dir / f"session_{fnum:09d}.json").write_text(
            json.dumps({"version": "5.0.1", "shapes": shapes}), encoding="utf-8"
        )

    # Chained alias + speed/aspect_ratio metrics + max_backtrack_frames=0 + frame window [1, 2].
    # Intentionally assign both tracks to "mouse_a" to verify conflict detection.
    policy = {
        "metric_aliases": {
            "fast_step": "step_speed",
            "step_speed": "speed",
            "elongation": "aspect_ratio",
        },
        "rules": [
            {
                "name": "fast_mover_labeled_a",
                "assign_label": "mouse_a",
                "conditions": [
                    {"metric": "fast_step", "op": "gte", "value": 30.0},
                    {"metric": "width", "op": "gte", "value": 8.0},
                ],
            }
        ],
        "max_backtrack_frames": 0,
    }

    res = run_identity_governor(
        session_dir,
        policy,
        start_frame=1,
        end_frame=2,
        apply_changes=False,
    )
    assert res.scanned_files == 2
    assert len(res.proposed_corrections) == 1
    assert res.proposed_corrections[0].frame_start == 2
    assert res.proposed_corrections[0].frame_end == 2
    # Both track 1 (already mouse_a) and track 2 (proposed mouse_a) collide on frame 2!
    assert res.quality_event_counts.get("post_repair_duplicate_label") == 1
    assert any("duplicate labels" in w.lower() for w in res.warnings)


def test_validate_governor_policy_and_strict_zone_file_loading(tmp_path: Path) -> None:
    assert not validate_governor_policy({"rules": []}).is_valid

    bad_op = validate_governor_policy(
        {
            "rules": [
                {
                    "name": "typo_op",
                    "assign_label": "alpha",
                    "conditions": [{"metric": "x", "op": "ge", "value": 10}],
                }
            ]
        }
    )
    assert not bad_op.is_valid
    assert any("unsupported operator" in err.lower() for err in bad_op.errors)

    bad_in = validate_governor_policy(
        {
            "rules": [
                {
                    "name": "bad_in",
                    "assign_label": "alpha",
                    "conditions": [{"metric": "label", "op": "in", "value": "alpha"}],
                }
            ]
        }
    )
    assert not bad_in.is_valid

    cyclic = validate_governor_policy(
        {
            "metric_aliases": {"a": "b", "b": "a"},
            "rules": [
                {
                    "name": "cycle_rule",
                    "assign_label": "alpha",
                    "conditions": [{"metric": "a", "op": "gt", "value": 0}],
                }
            ],
        }
    )
    assert not cyclic.is_valid
    assert any("cycle" in err.lower() for err in cyclic.errors)

    zone_warn = validate_governor_policy(
        {
            "rules": [
                {
                    "name": "needs_zone",
                    "assign_label": "alpha",
                    "conditions": [
                        {
                            "metric": "zone.inside.missing_zone",
                            "op": "eq",
                            "value": True,
                        }
                    ],
                }
            ]
        },
        zone_file_provided=False,
    )
    assert zone_warn.is_valid
    assert any("no zone file" in w.lower() for w in zone_warn.warnings)

    # Explicit missing or corrupt zone file must raise rather than silently returning [].
    valid_policy = {
        "rules": [
            {
                "name": "r1",
                "assign_label": "alpha",
                "conditions": [{"metric": "x", "op": "gt", "value": 0}],
            }
        ]
    }
    with pytest.raises(FileNotFoundError):
        IdentityGovernor(
            tmp_path, valid_policy, zone_file=tmp_path / "does_not_exist_zones.json"
        )

    corrupt_zone = tmp_path / "corrupt_zones.json"
    corrupt_zone.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError):
        IdentityGovernor(tmp_path, valid_policy, zone_file=corrupt_zone)


def test_temporal_identity_repair_enforces_max_gap_frames_strictly(
    tmp_path: Path,
) -> None:
    session_dir = tmp_path / "gap_limit"
    session_dir.mkdir()
    _write_label_only_frame(session_dir, 0, "mouse_1", (10, 50), "mouse_2", (90, 50))
    _write_label_only_frame(session_dir, 1, "mouse_1", (15, 50), "mouse_2", (90, 50))
    # mouse_1 disappears permanently from frames 2..7; max_gap_frames=2 should fill ONLY frames 2 and 3!
    for fnum in range(2, 8):
        _write_label_only_shapes_frame(
            session_dir, fnum, [_label_only_shape("mouse_2", 90, 50)]
        )

    res = run_temporal_identity_repair(
        session_dir,
        expected_instance_count=2,
        max_gap_frames=2,
        max_match_distance=40.0,
        apply_changes=True,
    )
    assert res.stats["missing_shapes_filled"] == 2
    assert res.updated_files == 2
    # Frames 2 and 3 have filled mouse_1; frames 4..7 must NOT hallucinate mouse_1.
    assert sorted(s["label"] for s in _frame_shapes(session_dir, 2)) == [
        "mouse_1",
        "mouse_2",
    ]
    assert sorted(s["label"] for s in _frame_shapes(session_dir, 3)) == [
        "mouse_1",
        "mouse_2",
    ]
    for fnum in range(4, 8):
        assert [s["label"] for s in _frame_shapes(session_dir, fnum)] == ["mouse_2"]


def test_temporal_identity_repair_ignores_body_parts_and_far_swaps_during_gap_fill(
    tmp_path: Path,
) -> None:
    session_dir = tmp_path / "safe_next_seen"
    session_dir.mkdir()
    _write_label_only_frame(session_dir, 0, "mouse_1", (20, 50), "mouse_2", (200, 50))
    _write_label_only_frame(session_dir, 1, "mouse_1", (22, 50), "mouse_2", (200, 50))
    # Frame 2: mouse_1 is missing.
    _write_label_only_shapes_frame(
        session_dir, 2, [_label_only_shape("mouse_2", 200, 50)]
    )
    # Frame 3: mouse_1 label appears ONLY on a far-away swapped shape at x=300 and a child body part at x=250.
    # Neither should hijack frame 2's interpolation!
    _write_label_only_shapes_frame(
        session_dir,
        3,
        [
            _label_only_shape("mouse_2", 200, 50),
            _label_only_shape("mouse_1", 300, 50),
            build_body_part_shape_dict(
                points=_rect(250, 50, size=4.0),
                parent_instance="mouse_1",
                part_label="head",
                label_override="mouse_1:head",
            ),
        ],
    )

    res = run_temporal_identity_repair(
        session_dir,
        expected_instance_count=2,
        max_gap_frames=3,
        max_match_distance=30.0,
        apply_changes=True,
    )
    assert res.stats["missing_shapes_filled"] == 1
    frame2_m1 = [s for s in _frame_shapes(session_dir, 2) if s["label"] == "mouse_1"][0]
    # Must carry/predict near x=24, NOT interpolate toward x=300 or x=250!
    cx = sum(pt[0] for pt in frame2_m1["points"]) / len(frame2_m1["points"])
    assert cx == pytest.approx(24.0, abs=1.0)
    assert frame2_m1["flags"]["annolid_correction"] == "occlusion_gap_carried"


def test_temporal_identity_repair_syncs_child_body_part_polygons_and_merges_spans(
    tmp_path: Path,
) -> None:
    session_dir = tmp_path / "bp_swap_spans"
    session_dir.mkdir()
    for fnum in range(5):
        swapped = fnum >= 2
        left_lbl = "mouse_2" if swapped else "mouse_1"
        right_lbl = "mouse_1" if swapped else "mouse_2"
        left_gid = 2 if swapped else 1
        right_gid = 1 if swapped else 2
        shapes = [
            {
                "label": left_lbl,
                "instance_label": left_lbl,
                "shape_type": "polygon",
                "points": _rect(20.0 + fnum, 50.0),
                "group_id": left_gid,
                "flags": {},
            },
            build_body_part_shape_dict(
                points=_rect(20.0 + fnum, 50.0, size=4.0),
                parent_instance=left_lbl,
                part_label="head",
                group_id=left_gid,
                label_override=f"{left_lbl}:head",
            ),
            {
                "label": right_lbl,
                "instance_label": right_lbl,
                "shape_type": "polygon",
                "points": _rect(120.0 - fnum, 50.0),
                "group_id": right_gid,
                "flags": {},
            },
            build_body_part_shape_dict(
                points=_rect(120.0 - fnum, 50.0, size=4.0),
                parent_instance=right_lbl,
                part_label="head",
                group_id=right_gid,
                label_override=f"{right_lbl}:head",
            ),
        ]
        (session_dir / f"session_{fnum:09d}.json").write_text(
            json.dumps({"version": "5.0.1", "shapes": shapes}), encoding="utf-8"
        )

    res = run_temporal_identity_repair(
        session_dir,
        expected_instance_count=2,
        max_match_distance=30.0,
        apply_changes=True,
    )
    # 3 swapped frames (2, 3, 4) merge into 2 clean spans (1 per track), each with observation_count=3!
    assert len(res.proposed_corrections) == 2
    assert all(
        c.frame_start == 2 and c.frame_end == 4 and c.observation_count == 3
        for c in res.proposed_corrections
    )
    assert res.stats["id_switches_corrected"] == 6
    assert res.updated_files == 3

    repaired_f4 = _frame_shapes(session_dir, 4)
    assert repaired_f4[0]["label"] == "mouse_1"
    assert repaired_f4[0]["group_id"] == 1
    assert repaired_f4[1]["label"] == "mouse_1:head"
    assert repaired_f4[1]["parent_instance"] == "mouse_1"
    assert repaired_f4[1]["group_id"] == 1
    assert repaired_f4[2]["label"] == "mouse_2"
    assert repaired_f4[2]["group_id"] == 2
    assert repaired_f4[3]["label"] == "mouse_2:head"
    assert repaired_f4[3]["parent_instance"] == "mouse_2"
    assert repaired_f4[3]["group_id"] == 2


def test_temporal_identity_repair_prefers_clean_reference_frame_over_duplicate_frame0(
    tmp_path: Path,
) -> None:
    session_dir = tmp_path / "dup_frame0"
    session_dir.mkdir()
    # Frame 0 has duplicate mouse_1; frame 1 has clean mouse_1 and mouse_2.
    _write_label_only_frame(session_dir, 0, "mouse_1", (20, 50), "mouse_1", (80, 50))
    _write_label_only_frame(session_dir, 1, "mouse_1", (21, 50), "mouse_2", (79, 50))
    _write_label_only_frame(session_dir, 2, "mouse_2", (22, 50), "mouse_1", (78, 50))

    res = run_temporal_identity_repair(
        session_dir,
        expected_instance_count=2,
        max_match_distance=30.0,
        apply_changes=True,
    )
    repaired_f2 = _frame_shapes(session_dir, 2)
    # Must preserve real labels mouse_1 / mouse_2 instead of synthesizing track_1 / track_2.
    assert [s["label"] for s in repaired_f2] == ["mouse_1", "mouse_2"]
    assert res.stats["temporal_reference_instances"] == 2


def test_solve_global_assignment_hungarian_is_exact_and_scales_past_16() -> None:
    rng = random.Random(42)

    def _bruteforce(matrix: list[list[float | None]]) -> tuple[int, float]:
        t_cnt = len(matrix)
        s_cnt = len(matrix[0]) if matrix else 0
        best_count = 0
        best_cost = 0.0
        cols = list(range(s_cnt))
        for k in range(1, min(t_cnt, s_cnt) + 1):
            for chosen_rows in permutations(range(t_cnt), k):
                if list(chosen_rows) != sorted(chosen_rows):
                    continue
                for chosen_cols in permutations(cols, k):
                    total = 0.0
                    valid = True
                    for r, c in zip(chosen_rows, chosen_cols):
                        val = matrix[r][c]
                        if val is None:
                            valid = False
                            break
                        total += val
                    if valid and (
                        k > best_count or (k == best_count and total < best_cost)
                    ):
                        best_count = k
                        best_cost = total
        return best_count, best_cost

    for _ in range(25):
        rows = rng.randint(2, 5)
        cols = rng.randint(2, 5)
        mat: list[list[float | None]] = [
            [
                None if rng.random() < 0.35 else round(rng.uniform(0.0, 3.0), 3)
                for _ in range(cols)
            ]
            for _ in range(rows)
        ]
        assigned = _solve_global_assignment(mat)
        assigned_cost = sum(float(mat[r][c]) for r, c in assigned)
        bf_count, bf_cost = _bruteforce(mat)
        assert len(assigned) == bf_count
        assert assigned_cost == pytest.approx(bf_cost, abs=1e-6)

    # 24x24 anti-greedy case where greedy picks (0, 1) and leaves row 1 unmatched,
    # whereas Hungarian achieves full cardinality 24 with optimal total cost!
    n = 24
    anti_greedy: list[list[float | None]] = [[None] * n for _ in range(n)]
    for i in range(n):
        anti_greedy[i][i] = 1.0
        if i + 1 < n:
            anti_greedy[i][i + 1] = 0.1
    # Row n-1 can ONLY match column n-1 -> optimal matching must use diagonal (cost = 24.0, count = 24).
    sol = _solve_global_assignment(anti_greedy)
    assert len(sol) == n
    assert sol == [(i, i) for i in range(n)]


def test_inspect_annotation_folder_combines_disk_json_and_store(tmp_path: Path) -> None:
    session_dir = tmp_path / "inspect_session"
    session_dir.mkdir()
    _write_frame(session_dir, 0, "alpha", 1, (15, 50), "beta", 2, (85, 50))
    store = AnnotationStore(session_dir / "inspect_session_annotations.ndjson")
    store.append_frame(
        {
            "frame": 1,
            "shapes": [
                _shape("alpha", 1, 16, 50),
                _shape("beta", 2, 84, 50),
                build_body_part_shape_dict(
                    points=_rect(16, 50, size=3.0),
                    parent_instance="alpha",
                    part_label="head",
                ),
                {
                    "label": "alpha_nose",
                    "shape_type": "point",
                    "points": [[17, 50]],
                    "flags": {},
                },
            ],
        }
    )
    zone_path = session_dir / "inspect_session_zones.json"
    zone_path.write_text(
        json.dumps(
            {
                "shapes": [
                    build_zone_shape(
                        "arena", [[0, 0], [100, 100]], shape_type="rectangle"
                    )
                ]
            }
        ),
        encoding="utf-8",
    )

    summary = inspect_annotation_folder(session_dir)
    assert summary.frame_count == 2
    assert summary.disk_json_frames == 1
    assert summary.store_frames == 1
    assert summary.min_frame == 0
    assert summary.max_frame == 1
    assert summary.estimated_instance_count == 2
    assert summary.label_counts == {"alpha": 2, "beta": 2}
    assert summary.has_body_parts is True
    assert summary.has_keypoints is True
    assert summary.discovered_zone_files == (zone_path.resolve(),)


def test_non_frame_json_artifacts_do_not_shadow_store_or_inflate_counts(
    tmp_path: Path,
) -> None:
    from annolid.postprocessing._identity_common import has_annotation_frames

    # Folder containing only non-frame JSON artifacts (even with trailing digits) is NOT a frame folder.
    artifacts_only = tmp_path / "artifacts_only"
    artifacts_only.mkdir()
    (artifacts_only / "zones_1.json").write_text(
        json.dumps(
            {
                "shapes": [
                    build_zone_shape(
                        "left_zone", [[0, 0], [30, 100]], shape_type="rectangle"
                    )
                ]
            }
        ),
        encoding="utf-8",
    )
    (artifacts_only / "report_20261130.json").write_text(
        json.dumps({"mode": "governor", "corrections": []}), encoding="utf-8"
    )
    (artifacts_only / "policy_2.json").write_text(
        json.dumps({"rules": []}), encoding="utf-8"
    )
    assert has_annotation_frames(artifacts_only) is False

    # Same artifacts alongside an AnnotationStore + duplicate frame 0 disk JSON must NOT shadow frame 1.
    mixed = tmp_path / "mixed_session"
    mixed.mkdir()
    (mixed / "zones_1.json").write_text(
        json.dumps(
            {
                "shapes": [
                    build_zone_shape(
                        "left_zone", [[0, 0], [30, 100]], shape_type="rectangle"
                    )
                ]
            }
        ),
        encoding="utf-8",
    )
    (mixed / "report_20261130.json").write_text(
        json.dumps({"mode": "temporal_identity_repair", "corrections": []}),
        encoding="utf-8",
    )
    # Duplicate disk files for frame 0: canonical <dir>_000000000.json must win over legacy 000000000.json.
    (mixed / "000000000.json").write_text(
        json.dumps(
            {
                "version": "5.0.1",
                "shapes": [_label_only_shape("wrong_legacy", 10, 50)],
                "imagePath": "",
            }
        ),
        encoding="utf-8",
    )
    (mixed / "mixed_session_000000000.json").write_text(
        json.dumps(
            {
                "version": "5.0.1",
                "shapes": [
                    _label_only_shape("mouse_1", 10, 50),
                    _label_only_shape("mouse_2", 90, 50),
                ],
                "imagePath": "",
            }
        ),
        encoding="utf-8",
    )
    store = AnnotationStore(mixed / "mixed_session_annotations.ndjson")
    store.append_frame(
        {
            "frame": 1,
            "shapes": [
                _label_only_shape("mouse_2", 12, 50),
                _label_only_shape("mouse_1", 88, 50),
            ],
            "imagePath": "mixed_session_000000001.jpg",
        }
    )

    res = run_temporal_identity_repair(
        mixed, expected_instance_count=2, max_match_distance=30.0, apply_changes=True
    )
    assert res.scanned_files == 2
    assert res.updated_files == 1
    repaired_f1 = store.get_frame(1)
    assert [s["label"] for s in repaired_f1["shapes"]] == ["mouse_1", "mouse_2"]


def test_temporal_duplicate_parent_recovery_disambiguates_child_shapes_spatially(
    tmp_path: Path,
) -> None:
    session_dir = tmp_path / "dup_parent_children"
    session_dir.mkdir()
    for fnum in (0, 1):
        shapes = [
            _label_only_shape("mouse_1", 20 + fnum, 50),
            {
                "label": "mouse_1_nose",
                "instance_label": "mouse_1",
                "shape_type": "point",
                "points": [[21 + fnum, 50]],
                "flags": {},
            },
            build_body_part_shape_dict(
                points=_rect(20 + fnum, 50, size=4.0),
                parent_instance="mouse_1",
                part_label="head",
                label_override="mouse_1:head",
            ),
            _label_only_shape("mouse_2", 120 - fnum, 50),
            {
                "label": "mouse_2_nose",
                "instance_label": "mouse_2",
                "shape_type": "point",
                "points": [[121 - fnum, 50]],
                "flags": {},
            },
            build_body_part_shape_dict(
                points=_rect(120 - fnum, 50, size=4.0),
                parent_instance="mouse_2",
                part_label="head",
                label_override="mouse_2:head",
            ),
        ]
        _write_label_only_shapes_frame(session_dir, fnum, shapes)

    # Frame 2: CUTIE recovery erroneously labels BOTH animals (and their child shapes) as mouse_2!
    _write_label_only_shapes_frame(
        session_dir,
        2,
        [
            _label_only_shape("mouse_2", 22, 50, note="recovered"),
            {
                "label": "mouse_2_nose",
                "instance_label": "mouse_2",
                "shape_type": "point",
                "points": [[23, 50]],
                "flags": {},
            },
            build_body_part_shape_dict(
                points=_rect(22, 50, size=4.0),
                parent_instance="mouse_2",
                part_label="head",
                label_override="mouse_2:head",
            ),
            _label_only_shape("mouse_2", 118, 50),
            {
                "label": "mouse_2_nose",
                "instance_label": "mouse_2",
                "shape_type": "point",
                "points": [[119, 50]],
                "flags": {},
            },
            build_body_part_shape_dict(
                points=_rect(118, 50, size=4.0),
                parent_instance="mouse_2",
                part_label="head",
                label_override="mouse_2:head",
            ),
        ],
    )

    res = run_temporal_identity_repair(
        session_dir,
        expected_instance_count=2,
        max_match_distance=30.0,
        apply_changes=True,
    )
    assert res.updated_files == 1
    f2 = _frame_shapes(session_dir, 2)
    # Left animal & its children became mouse_1; right animal & its children stayed mouse_2!
    assert f2[0]["label"] == "mouse_1"
    assert f2[1]["label"] == "mouse_1_nose"
    assert f2[2]["label"] == "mouse_1:head"
    assert f2[2]["parent_instance"] == "mouse_1"
    assert f2[3]["label"] == "mouse_2"
    assert f2[4]["label"] == "mouse_2_nose"
    assert f2[5]["label"] == "mouse_2:head"
    assert f2[5]["parent_instance"] == "mouse_2"


def test_identity_governor_generic_label_split_and_contradicting_duplicate_guard(
    tmp_path: Path,
) -> None:
    session_dir = tmp_path / "generic_split"
    session_dir.mkdir()
    # Frame 0: two distinct tracks share generic label "mouse" and split into alpha / beta.
    (session_dir / "session_000000000.json").write_text(
        json.dumps(
            {
                "version": "5.0.1",
                "shapes": [
                    {
                        "label": "mouse",
                        "instance_label": "mouse",
                        "shape_type": "polygon",
                        "points": _rect(85.0, 50.0),
                        "group_id": 1,
                        "flags": {"instance_label": "mouse", "group_id": 1},
                    },
                    build_body_part_shape_dict(
                        points=_rect(85.0, 50.0, size=4.0),
                        parent_instance="mouse",
                        part_label="head",
                        group_id=1,
                        label_override="mouse:head",
                    ),
                    {
                        "label": "mouse",
                        "instance_label": "mouse",
                        "shape_type": "polygon",
                        "points": _rect(15.0, 50.0),
                        "group_id": 2,
                        "flags": {"instance_label": "mouse", "group_id": 2},
                    },
                    build_body_part_shape_dict(
                        points=_rect(15.0, 50.0, size=4.0),
                        parent_instance="mouse",
                        part_label="head",
                        group_id=2,
                        label_override="mouse:head",
                    ),
                ],
                "imagePath": "",
            }
        ),
        encoding="utf-8",
    )
    # Frame 1: duplicate track_id=1 where one shape is in right (evidence alpha) and the
    # other is in left (contradicting evidence beta, observed beta) -> left shape must NOT be clobbered!
    (session_dir / "session_000000001.json").write_text(
        json.dumps(
            {
                "version": "5.0.1",
                "shapes": [
                    _shape("beta", 1, 85.0, 50.0),
                    _shape("beta", 1, 15.0, 50.0),
                ],
                "imagePath": "",
            }
        ),
        encoding="utf-8",
    )

    policy = {
        "rules": [
            {
                "name": "right_is_alpha",
                "assign_label": "alpha",
                "conditions": [{"metric": "x", "op": "gte", "value": 70.0}],
            },
            {
                "name": "left_is_beta",
                "assign_label": "beta",
                "conditions": [{"metric": "x", "op": "lte", "value": 30.0}],
            },
        ],
        "canonical_track_ids": {"alpha": "1", "beta": "2"},
    }
    res = run_identity_governor(session_dir, policy, apply_changes=True)
    assert res.updated_files == 2

    f0 = _frame_shapes(session_dir, 0)
    assert f0[0]["label"] == "alpha"
    assert f0[1]["label"] == "alpha:head"
    assert f0[1]["parent_instance"] == "alpha"
    assert f0[1]["group_id"] == 1
    assert f0[2]["label"] == "beta"
    assert f0[3]["label"] == "beta:head"
    assert f0[3]["parent_instance"] == "beta"
    assert f0[3]["group_id"] == 2

    f1 = _frame_shapes(session_dir, 1)
    assert f1[0]["label"] == "alpha"
    assert f1[1]["label"] == "beta"


def test_temporal_repair_skips_duplicate_fill_when_unmatched_shape_retains_id(
    tmp_path: Path,
) -> None:
    session_dir = tmp_path / "no_dup_fill"
    session_dir.mkdir()
    _write_label_only_frame(session_dir, 0, "mouse_1", (20, 50), "mouse_2", (100, 50))
    # Frame 1: mouse_1 jumps 25px (> max_match_distance=15) while mouse_2 is mislabeled mouse_1.
    # mouse_2 at x=100 matches and becomes mouse_2; unmatched shape at x=45 still carries mouse_1,
    # so gap-fill must NOT append a second duplicate mouse_1 shape!
    _write_label_only_frame(session_dir, 1, "mouse_1", (45, 50), "mouse_1", (100, 50))

    res = run_temporal_identity_repair(
        session_dir,
        expected_instance_count=2,
        max_gap_frames=3,
        max_match_distance=15.0,
        apply_changes=True,
    )
    assert res.stats["missing_shapes_filled"] == 0
    f1 = _frame_shapes(session_dir, 1)
    assert len(f1) == 2
    assert [s["label"] for s in f1] == ["mouse_1", "mouse_2"]


def test_frame_bounds_sentinel_and_empty_string_paths(tmp_path: Path) -> None:
    session_dir = tmp_path / "bounds_and_empty"
    session_dir.mkdir()
    _write_frame(session_dir, 0, "beta", 2, (85, 50), "alpha", 1, (15, 50))
    _write_frame(session_dir, 1, "beta", 2, (85, 50), "alpha", 1, (15, 50))

    policy = {
        "rules": [
            {
                "name": "alpha_right",
                "assign_label": "alpha",
                "conditions": [{"metric": "x", "op": "gte", "value": 70.0}],
            }
        ]
    }
    # end_frame=-1 means through last frame; empty-string zone_file / report_path fall back safely.
    res = run_identity_governor(
        session_dir,
        policy,
        zone_file="   ",
        report_path="",
        start_frame=0,
        end_frame=-1,
        apply_changes=False,
    )
    assert res.scanned_files == 2
    assert res.report_path == (session_dir / "identity_governor_report.json").resolve()

    with pytest.raises(ValueError):
        run_identity_governor(session_dir, policy, start_frame=-1)
    with pytest.raises(ValueError):
        run_identity_governor(session_dir, policy, end_frame=-2)
    with pytest.raises(ValueError):
        run_temporal_identity_repair(session_dir, start_frame=-1)
    with pytest.raises(ValueError):
        run_temporal_identity_repair(session_dir, end_frame=-2)

    # Temporal start_frame=1 should only scan frames >= 1.
    t_res = run_temporal_identity_repair(
        session_dir, start_frame=1, end_frame=-1, report_path="", apply_changes=False
    )
    assert t_res.scanned_files == 1
    assert (
        t_res.report_path
        == (session_dir / "temporal_identity_repair_report.json").resolve()
    )
