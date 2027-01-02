"""Regression tests for annotation subsystem hardening, correctness, and performance."""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest
from PIL import Image


# ---------------------------------------------------------------------------
# Wave 1A: Keypoint visibility, flags, shape I/O, identity, batch relabel, constraints
# ---------------------------------------------------------------------------


def test_keypoint_visibility_missing_zero_beats_boolean_false_and_clears_stale_other_data() -> (
    None
):
    from annolid.annotation.keypoint_visibility import (
        KeypointVisibility,
        keypoint_visibility_from_shape_object,
        normalize_visibility,
        set_keypoint_visibility_on_shape_object,
        visibility_from_labelme_shape,
    )

    assert normalize_visibility(np.bool_(True)) == int(KeypointVisibility.VISIBLE)
    assert normalize_visibility(np.bool_(False)) == int(KeypointVisibility.OCCLUDED)
    assert normalize_visibility(np.int64(0)) == int(KeypointVisibility.MISSING)

    # Numeric kp_visibility=0 in other_data must win over boolean kp_visible=False in flags
    shape_dict = {
        "label": "nose",
        "shape_type": "point",
        "points": [[10.0, 20.0]],
        "flags": {"kp_visible": False},
        "other_data": {"kp_visibility": 0},
    }
    assert visibility_from_labelme_shape(shape_dict) == int(KeypointVisibility.MISSING)

    shape_obj = SimpleNamespace(
        flags={"kp_visible": False},
        other_data={"kp_visibility": 0, "visibility": 0},
    )
    assert keypoint_visibility_from_shape_object(shape_obj) == int(
        KeypointVisibility.MISSING
    )
    set_keypoint_visibility_on_shape_object(shape_obj, KeypointVisibility.VISIBLE)
    assert keypoint_visibility_from_shape_object(shape_obj) == int(
        KeypointVisibility.VISIBLE
    )
    assert "visibility" not in shape_obj.other_data


def test_labelme_flags_np_bool_and_float_non_coercion_and_overwrite() -> None:
    from annolid.utils.labelme_flags import (
        sanitize_labelme_flags_with_meta,
        sanitize_labelme_shape_dict,
    )

    bools, moved = sanitize_labelme_flags_with_meta(
        {
            "ok": np.bool_(True),
            "confidence_zero": 0.0,
            "confidence_one": 1.0,
            "zone_kind": "chamber",
        }
    )
    assert bools == {"ok": True}
    assert moved["confidence_zero"] == 0.0
    assert moved["confidence_one"] == 1.0
    assert moved["zone_kind"] == "chamber"

    # Updated non-bool flag must overwrite stale top-level shape metadata entry
    shape = {
        "label": "zone_1",
        "flags": {"zone_kind": "doorway", "zone": True},
        "zone_kind": "chamber",
    }
    sanitized = sanitize_labelme_shape_dict(shape)
    assert sanitized["flags"] == {"zone": True}
    assert sanitized["zone_kind"] == "doorway"


def test_shape_io_bytes_mask_and_flatten_other_data() -> None:
    from annolid.annotation.shape_io import serialize_shape

    buf = io.BytesIO()
    Image.fromarray(np.ones((4, 4), dtype=np.uint8) * 255).save(buf, format="PNG")
    raw_png = buf.getvalue()

    serialized = serialize_shape(
        {
            "label": "mouse",
            "shape_type": "mask",
            "points": [[0.0, 0.0], [4.0, 4.0]],
            "mask": raw_png,
            "flags": {"predicted": True},
            "other_data": {"track_id": 7, "score": 0.91},
        }
    )
    assert isinstance(serialized["mask"], str)
    assert base64.b64decode(serialized["mask"]) == raw_png
    assert serialized["track_id"] == 7
    assert serialized["score"] == 0.91
    assert "other_data" not in serialized


def test_shape_identity_other_data_fallback_and_group_id_bool_rejection() -> None:
    from annolid.annotation.shape_identity import parse_shape_identity

    ident = parse_shape_identity(
        {
            "label": "nose",
            "group_id": True,
            "other_data": {"instance_label": "mouse_a", "display_label": "nose"},
        }
    )
    assert ident.group_id is None
    assert ident.instance == "mouse_a"
    assert ident.keypoint == "nose"


def test_batch_relabel_symlink_escape_guard_and_dual_storage_precedence(
    tmp_path: Path,
) -> None:
    from annolid.annotation.batch_relabel import collect_label_counts, run_batch_relabel
    from annolid.utils.annotation_store import AnnotationStore

    root = tmp_path / "project"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()

    secret_json = outside / "secret.json"
    secret_json.write_text(
        json.dumps({"shapes": [{"label": "old_lbl", "points": [[1, 1]]}]}),
        encoding="utf-8",
    )
    link_json = root / "link.json"
    try:
        link_json.symlink_to(secret_json)
    except OSError:
        pytest.skip("symlinks unavailable in this environment")

    # Frame 0 has a manual disk JSON shadowing NDJSON frame 0; frame 1 lives only in NDJSON.
    frame0_json = root / f"{root.name}_000000000.json"
    frame0_json.write_text(
        json.dumps(
            {
                "imagePath": f"{root.name}_000000000.png",
                "shapes": [
                    {
                        "label": "old_lbl",
                        "shape_type": "point",
                        "points": [[5.0, 5.0]],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    store = AnnotationStore(root / f"{root.name}_annotations.ndjson")
    store.put_frame(
        0,
        {
            "imagePath": f"{root.name}_000000000.png",
            "shapes": [
                {
                    "label": "old_lbl",
                    "shape_type": "point",
                    "points": [[5.0, 5.0]],
                }
            ],
        },
    )
    store.put_frame(
        1,
        {
            "imagePath": f"{root.name}_000000001.png",
            "shapes": [
                {
                    "label": "old_lbl",
                    "shape_type": "point",
                    "points": [[8.0, 8.0]],
                }
            ],
        },
    )

    counts = collect_label_counts(root=root)
    assert counts == {"old_lbl": 2}

    res = run_batch_relabel(
        root=root,
        old_label="old_lbl",
        new_label="new_lbl",
        dry_run=False,
        backup=False,
    )
    assert res.json_files_updated == 1
    assert res.records_updated == 1
    assert res.shapes_renamed == 2
    # Symlink target outside root must NOT be modified
    assert (
        json.loads(secret_json.read_text(encoding="utf-8"))["shapes"][0]["label"]
        == "old_lbl"
    )
    # Authoritative manual JSON (frame 0) and non-shadowed NDJSON (frame 1) updated
    assert (
        json.loads(frame0_json.read_text(encoding="utf-8"))["shapes"][0]["label"]
        == "new_lbl"
    )
    assert store.get_frame(1)["shapes"][0]["label"] == "new_lbl"
    # Shadowed NDJSON frame 0 was skipped per disk-overrides-NDJSON precedence
    assert store.get_frame(0)["shapes"][0]["label"] == "old_lbl"


def test_polygon_constraints_multi_same_class_parents_and_shared_id_reset() -> None:
    from annolid.annotation.polygon_constraints import (
        resolve_polygon_shape_conflicts,
    )

    # Two distinct same-class parents (mouse group 1 & mouse group 2) with overlapping parts
    shapes = [
        SimpleNamespace(
            label="mouse",
            group_id=1,
            shape_type="polygon",
            points=[[0.0, 0.0], [40.0, 0.0], [40.0, 40.0], [0.0, 40.0]],
            flags={},
            other_data={},
        ),
        SimpleNamespace(
            label="mouse",
            group_id=2,
            shape_type="polygon",
            points=[[100.0, 0.0], [140.0, 0.0], [140.0, 40.0], [100.0, 40.0]],
            flags={},
            other_data={},
        ),
        SimpleNamespace(
            label="mouse:head",
            group_id=1,
            shape_type="polygon",
            points=[[5.0, 5.0], [50.0, 5.0], [50.0, 25.0], [5.0, 25.0]],
            flags={"is_body_part": True},
            other_data={"parent_instance": "mouse", "part_label": "head"},
            shared_vertex_ids=["v1", "v2", "v3", "v4"],
            shared_edge_ids=["e1", "e2", "e3", "e4"],
        ),
        SimpleNamespace(
            label="mouse:head",
            group_id=2,
            shape_type="polygon",
            points=[[105.0, 5.0], [150.0, 5.0], [150.0, 25.0], [105.0, 25.0]],
            flags={"is_body_part": True},
            other_data={"parent_instance": "mouse", "part_label": "head"},
            shared_vertex_ids=["v5", "v6", "v7", "v8"],
            shared_edge_ids=["e5", "e6", "e7", "e8"],
        ),
    ]
    res = resolve_polygon_shape_conflicts(shapes)
    heads = [s for s in res.shapes if s.label == "mouse:head"]
    assert len(heads) == 2
    assert len(res.adjusted_shape_indices) >= 2
    # Clipped part polygons must have stale shared IDs cleared
    for h in heads:
        assert all(v == "" for v in h.shared_vertex_ids)
        assert all(e == "" for e in h.shared_edge_ids)
        xs = [p[0] for p in h.points]
        if h.group_id == 1:
            assert max(xs) <= 40.5
        else:
            assert max(xs) <= 140.5


# ---------------------------------------------------------------------------
# Wave 1B: Keypoints, polygons, masks, detections_writer, label_processor,
#          fix_shapes, events/timestamps, pose_schema, SVG I/O
# ---------------------------------------------------------------------------


def test_keypoints_merge_track_id_and_image_overwrite_guard(tmp_path: Path) -> None:
    from annolid.annotation.keypoints import merge_shapes, save_labels

    # Identical-label shapes with different track_ids must not deduplicate
    s1 = {
        "label": "mouse",
        "shape_type": "point",
        "points": [[10, 10]],
        "track_id": 1,
    }
    s2 = {
        "label": "mouse",
        "shape_type": "point",
        "points": [[10, 10]],
        "track_id": 2,
    }
    merged = merge_shapes([s1], [s2])
    assert len(merged) == 2

    # save_labels must refuse to overwrite a source image file
    img_path = tmp_path / "frame_000000001.png"
    img_path.write_bytes(b"\x89PNG\r\n\x1a\n")
    with pytest.raises(ValueError, match="Refusing to overwrite image"):
        save_labels(
            str(img_path),
            str(img_path),
            [],
            10,
            10,
            persist_json=True,
        )


def test_polygons_degenerate_nan_and_closed_resample_and_dtype_preserve() -> None:
    from annolid.annotation.polygons import (
        polygon_features,
        polygon_iou,
        resample_polygon,
        simplify_polygons,
    )

    assert polygon_iou([], [(0, 0), (1, 0), (1, 1)]) == 0.0
    assert (
        polygon_iou([(0, float("nan")), (1, 0), (1, 1)], [(0, 0), (1, 0), (1, 1)])
        == 0.0
    )
    feats = polygon_features([(0, 0), (1, 1)])
    assert feats["area"] == 0.0 and feats["perimeter"] == 0.0

    sq = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    resampled = resample_polygon(sq, 8)
    assert len(resampled) == 8
    # Closed contour resampling must cover the closing edge back toward (0, 0)
    assert any(p[0] < 1e-6 and p[1] > 1.0 for p in resampled)

    poly_f64 = np.array(
        [[0.0, 0.0], [5.0, 0.01], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]],
        dtype=np.float64,
    )
    simplified = simplify_polygons([poly_f64])
    assert simplified[0].dtype == np.float64
    assert len(simplified[0]) == 4


def test_masks_float_probability_threshold_and_uncompressed_rle() -> None:
    from annolid.annotation.masks import (
        binary_mask_to_coco_rle,
        mask_area,
        mask_to_polygons,
    )

    prob_mask = np.zeros((20, 20), dtype=np.float32)
    prob_mask[4:12, 4:12] = 0.75
    polys = mask_to_polygons(prob_mask)
    assert len(polys) >= 1

    rle = binary_mask_to_coco_rle(prob_mask)
    assert mask_area(rle) == 64

    # Uncompressed COCO RLE list counts must decode cleanly
    uncompressed = {"size": [4, 4], "counts": [5, 2, 9]}
    assert mask_area(uncompressed) == 2


def test_detections_writer_non_finite_sanitization_and_negative_frame_guard(
    tmp_path: Path,
) -> None:
    from annolid.annotation.detections_writer import DetectionsWriter

    out_dir = tmp_path / "dets_out"
    with DetectionsWriter(out_dir, ndjson_filename="predictions.ndjson") as writer:
        with pytest.raises(ValueError, match="non-negative"):
            writer.write(-1, (10, 10), [])
        writer.write(
            0,
            (10, 10),
            [
                {
                    "label": "mouse",
                    "shape_type": "point",
                    "points": [[1.0, 2.0]],
                    "score": float("nan"),
                    42: "int_key",
                }
            ],
        )

    row = json.loads(
        (out_dir / "predictions.ndjson").read_text(encoding="utf-8").strip()
    )
    assert row["shapes"][0]["score"] is None
    assert row["shapes"][0]["42"] == "int_key"


def test_label_processor_null_shapes_and_short_rect_guard(tmp_path: Path) -> None:
    from annolid.annotation.label_processor import LabelProcessor

    bad_json = tmp_path / "sample.json"
    bad_json.write_text(
        json.dumps(
            {
                "imageHeight": None,
                "imageWidth": None,
                "shapes": [
                    None,
                    {"label": None, "points": [[1, 1]], "shape_type": "point"},
                    {"label": "box", "points": [[1, 1]], "shape_type": "rectangle"},
                    {
                        "label": "good",
                        "points": [[0, 0], [10, 0], [10, 10]],
                        "shape_type": "polygon",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    proc = LabelProcessor(str(bad_json))
    filtered = proc.filter_shapes(proc.data.get("shapes"))
    assert any(s.get("label") == "good" for s in filtered)
    annotations = proc.convert_shapes_to_annotations()
    assert not any(a.get("type") == "box" for a in annotations)
    assert any(a.get("type") == "mask" for a in annotations)


def test_fix_shapes_opt_in_include_stores_normalizes_ndjson_image_path(
    tmp_path: Path,
) -> None:
    from annolid.annotation.fix_shapes import fix_image_path
    from annolid.utils.annotation_store import AnnotationStore

    clip_dir = tmp_path / "clip"
    clip_dir.mkdir()
    store = AnnotationStore(clip_dir / "clip_annotations.ndjson")
    store.put_frame(
        0,
        {
            "imagePath": r"D:\recordings\clip\clip_000000000.png",
            "shapes": [],
        },
    )
    assert fix_image_path(clip_dir, include_stores=False) == 0
    assert fix_image_path(clip_dir, include_stores=True) == 1
    assert store.get_frame(0)["imagePath"] == "clip_000000000.png"


def test_events_bare_str_participants_and_timestamps_non_finite_guard() -> None:
    from annolid.annotation.events import Event
    from annolid.annotation.timestamps import (
        convert_frame_number_to_time,
        convert_time_to_frame_number,
        convert_timestamp_to_seconds,
    )

    ev = Event(
        name="grooming",
        start_time=1.0,
        end_time=2.0,
        participants="mouse_1",  # type: ignore[arg-type]
    )
    assert ev.participants == ["mouse_1"]
    assert ev.is_valid()
    bad_ev = Event(
        name="grooming",
        start_time=float("nan"),
        end_time=2.0,
    )
    assert not bad_ev.is_valid()

    assert convert_frame_number_to_time(10, 0.0) == "00:00:00.000"
    assert convert_frame_number_to_time(float("nan"), 30.0) == "00:00:00.000"
    with pytest.raises(ValueError):
        convert_time_to_frame_number("00:00:10", float("nan"))
    with pytest.raises(ValueError):
        convert_timestamp_to_seconds("00:00:nan")


def test_pose_schema_bare_str_rejection_and_per_instance_flip_idx_and_prefix_normalize() -> (
    None
):
    from annolid.annotation.pose_schema import PoseSchema

    # Bare string must not explode into character list ['n', 'o', 's', 'e']
    parsed_bad = PoseSchema.from_dict({"keypoints": "nose"})
    assert parsed_bad.keypoints == []
    assert PoseSchema(keypoints="nose").validate()  # type: ignore[arg-type]

    schema = PoseSchema(
        keypoints=["nose", "left_ear", "right_ear"],
        instances=["mouse_1", "mouse_2"],
        flip_idx=[0, 2, 1],
    )
    expanded = schema.compute_flip_idx(
        [
            "mouse_1_nose",
            "mouse_1_left_ear",
            "mouse_1_right_ear",
            "mouse_2_nose",
            "mouse_2_left_ear",
            "mouse_2_right_ear",
        ]
    )
    assert expanded == [0, 2, 1, 3, 5, 4]

    # Prefix normalization must preserve underscores in multi-word keypoint names
    prefixed = PoseSchema(
        keypoints=[
            "mouse_1_tail_base",
            "mouse_1_nose",
            "mouse_2_tail_base",
            "mouse_2_nose",
        ],
        instances=["mouse_1", "mouse_2"],
        keypoint_descriptions={"mouse_1_tail_base": "base of tail"},
    )
    prefixed.normalize_prefixed_keypoints()
    assert prefixed.keypoints == ["tail_base", "nose"]
    assert prefixed.keypoint_descriptions == {"tail_base": "base of tail"}


def test_svg_import_deep_nesting_iterative_arc_skew_and_export_text_control_chars(
    tmp_path: Path,
) -> None:
    from annolid.gui.overlay import OverlayDocument, VectorShape
    from annolid.io.vector.svg_export import (
        export_overlay_document_labelme,
        export_overlay_document_svg,
    )
    from annolid.io.vector.svg_import import import_svg_string

    # Arc + skewX transform must parse cleanly
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">'
        '<g transform="skewX(15)">'
        '<path d="M 10 10 A 20 20 0 0 1 50 10 Z" id="arc_shape"/>'
        "</g></svg>"
    )
    imported = import_svg_string(svg)
    assert len(imported.shapes) == 1
    assert len(imported.shapes[0].points) >= 4

    # Deeply nested groups beyond limit must fail cleanly with ValueError, not RecursionError
    deep_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg">'
        + "<g>" * 300
        + '<rect x="0" y="0" width="10" height="10"/>'
        + "</g>" * 300
        + "</svg>"
    )
    with pytest.raises(ValueError, match="nesting depth"):
        import_svg_string(deep_svg)

    # Text overlay exports to LabelMe as "point" and strips XML control chars in SVG
    doc = OverlayDocument(
        source_path=str(tmp_path / "img.png"),
        shapes=[
            VectorShape(
                id="t1",
                kind="text",
                label="note\x00\x0b",
                text="hello\x07world",
                points=[(12.0, 34.0)],
            )
        ],
    )
    lm_path = export_overlay_document_labelme(doc, tmp_path / "out_lm.json")
    lm_payload = json.loads(lm_path.read_text(encoding="utf-8"))
    assert len(lm_payload["shapes"]) == 1
    assert lm_payload["shapes"][0]["shape_type"] == "point"

    svg_path = export_overlay_document_svg(doc, tmp_path / "out.svg")
    svg_out = svg_path.read_text(encoding="utf-8")
    assert "\x00" not in svg_out
    assert "\x07" not in svg_out


# ---------------------------------------------------------------------------
# Wave 1C: Utils & Pose Interop
# ---------------------------------------------------------------------------


def test_zone_shapes_explicit_non_zone_short_circuit_and_shape_object() -> None:
    from annolid.utils.zone_shapes import is_zone_shape_payload

    non_zone = SimpleNamespace(
        label="center_zone_mouse",
        flags={"semantic_type": "animal"},
        other_data={},
    )
    assert not is_zone_shape_payload(non_zone)

    true_zone = SimpleNamespace(
        label="arena",
        flags={},
        other_data={"semantic_type": "zone"},
    )
    assert is_zone_shape_payload(true_zone)


def test_annotation_compat_rgb_mask_and_contiguous_ins_id_and_lblsave_bounds(
    tmp_path: Path,
) -> None:
    from annolid.utils.annotation_compat import lblsave, shapes_to_label

    rgb_mask = np.zeros((10, 10, 3), dtype=np.uint8)
    rgb_mask[2:6, 2:6, 2] = 255  # Only blue channel set!
    shapes = [
        {
            "label": "unknown_cls",
            "shape_type": "polygon",
            "points": [[0, 0], [3, 0], [3, 3]],
        },
        {
            "label": "mouse",
            "shape_type": "mask",
            "points": [[0, 0], [10, 10]],
            "mask": rgb_mask,
        },
    ]
    cls, ins = shapes_to_label((10, 10), shapes, {"mouse": 1})
    assert int((cls == 1).sum()) == 16
    # Unknown label must not burn ins_id=1
    assert set(np.unique(ins).tolist()) == {0, 1}

    with pytest.raises(ValueError, match="\\[0, 255\\]"):
        lblsave(str(tmp_path / "bad.png"), np.array([[300]], dtype=np.int32))


def test_shapes_utils_flow_nan_and_empty_bboxes_and_subpixel_grid() -> None:
    from annolid.utils.shapes import (
        extract_flow_points_in_mask,
        masks_to_bboxes,
        sample_grid_in_polygon,
    )

    empty_masks = np.zeros((2, 10, 10), dtype=bool)
    bboxes = masks_to_bboxes(empty_masks)
    assert bboxes.shape == (0, 4)

    mask = np.ones((8, 8), dtype=np.uint8)
    flow = np.full((8, 8, 2), np.nan, dtype=np.float32)
    flow[3, 4] = [2.0, 1.0]
    pts = extract_flow_points_in_mask(mask, flow, num_points=4)
    assert pts.shape == (1, 2)
    assert extract_flow_points_in_mask(mask, flow, num_points=0).shape == (0, 2)

    subpixel = [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)]
    grid = sample_grid_in_polygon(subpixel, grid_size=0.2)
    assert grid.ndim == 2 and grid.shape[1] == 2 and len(grid) > 0


def test_pose_interop_quoted_csv_detect_and_labelme_json_alias(tmp_path: Path) -> None:
    from annolid.annotation.pose_interop.converters import normalize_pose_format
    from annolid.annotation.pose_interop.model import detect_pose_source_format

    assert normalize_pose_format("labelme_json") == "labelme_json"
    assert normalize_pose_format("labelme-json") == "labelme_json"

    csv_path = tmp_path / "dlc.csv"
    csv_path.write_text(
        '"scorer","annolid","annolid"\n'
        '"individual","mouse1","mouse1"\n'
        '"bodyparts","nose","nose"\n'
        '"coords","x","y"\n'
        "0,10.0,20.0\n",
        encoding="utf-8",
    )
    assert detect_pose_source_format(csv_path) == "deeplabcut_csv"


def test_pose_interop_flat_multi_video_labelme_dir_and_mapped_schema(
    tmp_path: Path,
) -> None:
    from annolid.annotation.pose_interop.labelme import (
        read_pose_from_labelme_dir,
        write_pose_to_labelme_dir,
    )
    from annolid.annotation.pose_schema import PoseSchema

    lm_dir = tmp_path / "multi_vid"
    lm_dir.mkdir()
    for vprefix, xval in (("video0", 10.0), ("video1", 90.0)):
        (lm_dir / f"{vprefix}_000000005.json").write_text(
            json.dumps(
                {
                    "imagePath": f"{vprefix}_000000005.png",
                    "imageWidth": 100,
                    "imageHeight": 100,
                    "shapes": [
                        {
                            "label": "Nose",
                            "shape_type": "point",
                            "points": [[xval, 25.0]],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

    ds = read_pose_from_labelme_dir(lm_dir)
    assert len(ds.frames) == 2
    assert {f.video_index for f in ds.frames} == {0, 1}
    assert {f.video_name for f in ds.frames} == {"video0", "video1"}

    # Writing with user_schema remapping "Nose" -> "nose" must reflect in summary & pose_schema.json
    out_dir = tmp_path / "remapped"
    user_schema = PoseSchema(keypoints=["nose"])
    summary = write_pose_to_labelme_dir(
        ds, out_dir, pose_schema_override=user_schema, write_pose_schema=True
    )
    assert summary["keypoints"] == ["nose"]
    saved_schema = PoseSchema.load(out_dir / "pose_schema.json")
    assert saved_schema.keypoints == ["nose"]


def test_pose_interop_tracking_csv_disjoint_vos_parts_and_coco_metadata(
    tmp_path: Path,
) -> None:
    from annolid.annotation.pose_interop.labelme_coco_csv import (
        read_pose_from_coco_json,
        read_pose_from_tracking_csv,
        write_pose_to_coco_json,
    )

    csv_path = tmp_path / "single_mouse_tracking.csv"
    csv_path.write_text(
        "frame_number,x1,y1,x2,y2,cx,cy,instance_name,class_score,segmentation,tracking_id\n"
        "0,10,10,10,10,10,10,mouse:nose,0.9,,1\n"
        "0,20,20,20,20,20,20,mouse:tail,0.8,,2\n",
        encoding="utf-8",
    )
    ds = read_pose_from_tracking_csv(csv_path)
    # Disjoint body parts with distinct VOS tracking IDs must stay one animal
    assert len(ds.frames) == 1
    assert len(ds.frames[0].instances) == 1
    assert set(ds.frames[0].instances[0].keypoints.keys()) == {"nose", "tail"}

    # COCO roundtrip preserves explicit frame_index, video_index, instance_name
    ds.frames[0].frame_index = 42
    ds.frames[0].video_index = 3
    coco_out = tmp_path / "pose_coco.json"
    write_pose_to_coco_json(ds, coco_out)
    reloaded = read_pose_from_coco_json(coco_out)
    assert reloaded.frames[0].frame_index == 42
    assert reloaded.frames[0].video_index == 3
    assert reloaded.frames[0].instances[0].instance_name == "mouse"


def test_nwb_movement_multi_video_guard_and_vectorized_calibration(
    tmp_path: Path,
) -> None:
    from annolid.annotation.pose_interop.model import (
        PoseDataset,
        PoseFrame,
        PoseInstance,
        PosePoint,
    )
    from annolid.annotation.pose_interop.nwb_movement import (
        MovementNWBExportError,
        build_movement_arrays,
        export_pose_to_movement,
    )

    f0 = PoseFrame(
        frame_index=0,
        video_index=0,
        instances=[PoseInstance("mouse", {"nose": PosePoint(10.0, 20.0, 0.9)})],
    )
    f1 = PoseFrame(
        frame_index=0,
        video_index=1,
        instances=[PoseInstance("mouse", {"nose": PosePoint(30.0, 40.0, 0.8)})],
    )
    multi_ds = PoseDataset(frames=[f0, f1], keypoints=["nose"], instances=["mouse"])
    with pytest.raises(MovementNWBExportError, match="multi-video"):
        build_movement_arrays(multi_ds)

    single_ds = PoseDataset(frames=[f0], keypoints=["nose"], instances=["mouse"])
    bundle = build_movement_arrays(single_ds, px_per_cm=10.0)
    assert math.isclose(float(bundle["position"][0, 0, 0, 0]), 1.0, rel_tol=1e-6)
    assert math.isclose(float(bundle["position"][0, 1, 0, 0]), 2.0, rel_tol=1e-6)

    out_npz = tmp_path / "poses.npz"
    res = export_pose_to_movement(single_ds, out_npz, px_per_cm=10.0)
    assert Path(res["output_path"]).is_file()


# ---------------------------------------------------------------------------
# Wave 2: AnnotationStore, annotation_ops, annotation_snapshots
# ---------------------------------------------------------------------------


def test_annotation_store_codec_truncated_line_unicode_digit_and_bool_rejection() -> (
    None
):
    from annolid.utils.annotation_store_codec import (
        AnnotationStoreError,
        encode_frame_record,
        frame_number_from_path,
        frame_number_from_raw_bytes,
        frame_number_from_raw_line,
        legacy_frame_for_index,
        normalize_put_record,
        normalize_update_records,
    )

    # Truncated JSON line must NOT return a frame number
    assert frame_number_from_raw_line('{"frame": 5, "shapes": [') is None
    assert frame_number_from_raw_bytes(b'{"frame": 5, "shapes": [') is None
    # Non-integer float frame must NOT match integer regex
    assert frame_number_from_raw_line('{"frame": 5.5, "shapes": []}') is None
    # Valid compact line still matches without JSON decode
    assert frame_number_from_raw_bytes(b'{"frame":5,"shapes":[]}\n') == 5

    # Unicode superscript digit must not crash frame_number_from_path
    assert frame_number_from_path("clip_²³.json") is None
    assert frame_number_from_path("clip_000000012.json") == 12

    # Bool frame must be rejected
    with pytest.raises(AnnotationStoreError):
        encode_frame_record({"frame": True, "shapes": []})
    with pytest.raises(AnnotationStoreError):
        normalize_put_record(True, {"shapes": []})  # type: ignore[arg-type]
    with pytest.raises(AnnotationStoreError):
        normalize_update_records({False: {"shapes": []}})  # type: ignore[dict-item]

    # O(log S) bisect legacy mapping matches reference linear scan
    seeds = {0, 2, 5, 6, 10}
    non_seeds = [f for f in range(25) if f not in seeds]
    for idx in range(15):
        assert legacy_frame_for_index(idx, manual_seeds=seeds) == non_seeds[idx]


def test_annotation_store_compact_and_fast_read_recover_from_corrupt_tail(
    tmp_path: Path,
) -> None:
    from annolid.utils.annotation_store import (
        AnnotationStore,
        iter_dual_source_frame_records,
    )

    clip_dir = tmp_path / "clip"
    clip_dir.mkdir()
    store_path = clip_dir / "clip_annotations.ndjson"
    store = AnnotationStore(store_path)
    store.put_frame(
        0, {"imagePath": "clip_000000000.png", "shapes": [{"label": "good"}]}
    )
    store.put_frame(1, {"imagePath": "clip_000000001.png", "shapes": [{"label": "ok"}]})
    # Append a corrupt line with matching outer braces for frame 0
    with store_path.open("ab") as fh:
        fh.write(b'{"frame":0, CORRUPT_PAYLOAD}\n')
    AnnotationStore.invalidate_cache(store_path)

    # get_frame_fast must fall back and recover the last valid record for frame 0
    rec0 = store.get_frame_fast(0)
    assert rec0 is not None
    assert rec0["shapes"][0]["label"] == "good"

    # compact() must keep the valid earlier record for frame 0 instead of dropping it
    store.compact(min_redundant_lines=1)
    assert store.get_frame(0)["shapes"][0]["label"] == "good"
    assert store.get_frame(1)["shapes"][0]["label"] == "ok"

    # Non-annotation metadata JSON with numeric stem must not shadow NDJSON frame 0
    (clip_dir / "metrics_000000000.json").write_text(
        json.dumps({"loss": 0.12}), encoding="utf-8"
    )
    yielded_frames = {
        fnum
        for _vp, fnum, payload, _sp in iter_dual_source_frame_records(clip_dir)
        if "shapes" in payload
    }
    assert 0 in yielded_frames


def test_annotation_ops_min_redundant_mixed_diff_and_union_merge(
    tmp_path: Path,
) -> None:
    from annolid.services.annotation_ops import (
        diff_annotation_runs,
        merge_annotation_runs,
        salvage_and_compact_store,
    )
    from annolid.utils.annotation_store import AnnotationStore

    # salvage_and_compact_store must respect min_redundant_lines even when sort_by_frame=True
    store_path = tmp_path / "s_annotations.ndjson"
    store = AnnotationStore(store_path)
    store.put_frame(0, {"shapes": []})
    store.put_frame(0, {"shapes": [{"label": "a"}]})  # 1 redundant line
    res = salvage_and_compact_store(
        store_path, sort_by_frame=True, min_redundant_lines=5, backup=False
    )
    assert res.rewritten is False

    # Mixed polygon + rectangle under the same label must include bbox agreement too
    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    run_a.mkdir()
    run_b.mkdir()
    shapes_a = [
        {
            "label": "obj",
            "shape_type": "polygon",
            "points": [[0, 0], [10, 0], [10, 10], [0, 10]],
        },
        {
            "label": "obj",
            "shape_type": "rectangle",
            "points": [[50, 50], [60, 60]],
        },
    ]
    shapes_b = [
        {
            "label": "obj",
            "shape_type": "polygon",
            "points": [[0, 0], [10, 0], [10, 10], [0, 10]],
        },
        {
            "label": "obj",
            "shape_type": "rectangle",
            "points": [[90, 90], [100, 100]],  # 0 IoU mismatch!
        },
    ]
    AnnotationStore(run_a / "run_a_annotations.ndjson").put_frame(
        0, {"shapes": shapes_a, "flags": {"a_flag": True}, "otherData": {"k_a": 1}}
    )
    AnnotationStore(run_b / "run_b_annotations.ndjson").put_frame(
        0, {"shapes": shapes_b, "flags": {"b_flag": True}, "otherData": {"k_b": 2}}
    )
    diff = diff_annotation_runs(run_a, run_b, iou_threshold=0.5)
    assert diff.summary["divergent_frames"] == 1

    # Union merge must preserve frame flags/otherData and distinguish shapes with different flags
    merged_out = tmp_path / "merged_json"
    merge_res = merge_annotation_runs(
        run_a, run_b, merged_out, strategy="union", output_format="json", backup=False
    )
    assert merge_res.frames_written == 1
    out_payload = json.loads(
        (merged_out / "merged_json_000000000.json").read_text(encoding="utf-8")
    )
    assert out_payload["flags"] == {"a_flag": True, "b_flag": True}
    assert out_payload["k_a"] == 1
    assert out_payload["k_b"] == 2


def test_annotation_snapshots_stub_inclusion_and_casefold_collision_rejection(
    tmp_path: Path,
) -> None:
    from annolid.services.annotation_snapshots import (
        SNAPSHOT_MANIFEST_NAME,
        create_annotation_snapshot,
        restore_annotation_snapshot,
    )
    from annolid.utils.annotation_store import AnnotationStore

    proj = tmp_path / "proj"
    proj.mkdir()
    store = AnnotationStore(proj / "proj_annotations.ndjson")
    rec = {"frame": 0, "imagePath": "proj_000000000.png", "shapes": []}
    store.append_frame(rec)
    stub = proj / "proj_000000000.json"
    store.write_stub(stub, 0, rec)

    zip_path = tmp_path / "snap.zip"
    snap = create_annotation_snapshot(proj, zip_path)
    assert snap.ndjson_count == 1
    assert snap.json_count == 1  # Stub JSON included!

    restored_dir = tmp_path / "restored"
    rest = restore_annotation_snapshot(zip_path, restored_dir)
    assert rest.files_restored == 2
    assert (restored_dir / "proj_000000000.json").is_file()

    # Craft a snapshot with case-colliding manifest entries -> must be rejected
    bad_zip = tmp_path / "bad_case.zip"
    import hashlib

    raw_a = b'{"shapes": []}'
    sha_a = hashlib.sha256(raw_a).hexdigest()
    manifest = {
        "schema_version": 1,
        "files": [
            {
                "path": "Frame.json",
                "kind": "labelme_json",
                "size_bytes": len(raw_a),
                "sha256": sha_a,
            },
            {
                "path": "frame.json",
                "kind": "labelme_json",
                "size_bytes": len(raw_a),
                "sha256": sha_a,
            },
        ],
    }
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr(SNAPSHOT_MANIFEST_NAME, json.dumps(manifest))
        zf.writestr("Frame.json", raw_a)
        zf.writestr("frame.json", raw_a)

    with pytest.raises(ValueError, match="Case-colliding"):
        restore_annotation_snapshot(bad_zip, tmp_path / "out_bad")


# ---------------------------------------------------------------------------
# Wave 3: GUI Annotation Layer
# ---------------------------------------------------------------------------


def test_materialize_label_shapes_preserves_closed_linestrip_and_fast_bbox_qpointf() -> (
    None
):
    from qtpy import QtCore
    from annolid.gui.annotation_shape_loader import (
        build_fast_tracking_bbox_shape,
        materialize_label_shapes,
    )

    loaded = materialize_label_shapes(
        [
            {
                "label": "loop",
                "shape_type": "linestrip",
                "points": [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 0.0]],
            }
        ]
    )
    assert len(loaded) == 1
    assert len(loaded[0].points) == 4
    assert not loaded[0].isClosed()

    assert (
        build_fast_tracking_bbox_shape({"x1": 0, "y1": 0, "x2": float("inf"), "y2": 10})
        is None
    )
    rect = build_fast_tracking_bbox_shape(
        {
            "x1": 1,
            "y1": 2,
            "x2": 10,
            "y2": 20,
            "instance_name": "mouse",
            "tracking_id": 3,
        }
    )
    assert rect is not None
    assert all(isinstance(p, QtCore.QPointF) for p in rect.points)
    assert rect.label == "mouse_3"


def test_gui_shape_contains_point_3d_mask_and_nan_and_shared_locked_guard() -> None:
    from qtpy import QtCore
    from annolid.gui.shape import Shape
    from annolid.gui.shared_vertices import SharedTopologyRegistry

    mask_3d = np.zeros((10, 10, 3), dtype=np.uint8)
    mask_3d[2:5, 2:5, 1] = 255
    s_mask = Shape(label="m", shape_type="mask", mask=mask_3d)
    s_mask.points = [QtCore.QPointF(0.0, 0.0), QtCore.QPointF(10.0, 10.0)]
    assert s_mask.containsPoint(QtCore.QPointF(3.0, 3.0)) is True
    assert s_mask.containsPoint(QtCore.QPointF(float("nan"), 3.0)) is False

    # Locked peer polygon must NOT be mutated by shared vertex/edge edits
    p1 = Shape(label="a", shape_type="polygon")
    p1.points = [QtCore.QPointF(0, 0), QtCore.QPointF(10, 0), QtCore.QPointF(10, 10)]
    p1.shared_vertex_ids = ["v0", "v1", "v2"]
    p1.close()

    p2 = Shape(label="b", shape_type="polygon", locked=True)
    p2.points = [QtCore.QPointF(10, 0), QtCore.QPointF(20, 0), QtCore.QPointF(10, 10)]
    p2.shared_vertex_ids = ["v1", "v3", "v2"]
    p2.close()

    reg = SharedTopologyRegistry.from_shapes([p1, p2])
    reg.translate_shapes([p1], QtCore.QPointF(5.0, 0.0))
    # p1 moved, locked p2 stayed at original coordinates
    assert p1.points[1].x() == pytest.approx(15.0)
    assert p2.points[0].x() == pytest.approx(10.0)


def test_polygon_tools_multi_polygon_single_sided_inference_and_nan_resample() -> None:
    from qtpy import QtCore
    from annolid.gui.polygon_tools import (
        _resample_closed_polygon,
        infer_polygon_shapes_between_pages,
    )
    from annolid.gui.shape import Shape

    # NaN point in resample must not produce NaNs
    arr = _resample_closed_polygon(
        [
            QtCore.QPointF(0, 0),
            QtCore.QPointF(float("nan"), 5),
            QtCore.QPointF(10, 0),
            QtCore.QPointF(10, 10),
        ],
        6,
    )
    assert np.all(np.isfinite(arr))

    # Two polygons with the same label on only one neighboring page must BOTH infer
    s1 = Shape(label="cell", shape_type="polygon")
    s1.points = [QtCore.QPointF(0, 0), QtCore.QPointF(5, 0), QtCore.QPointF(5, 5)]
    s1.close()
    s2 = Shape(label="cell", shape_type="polygon")
    s2.points = [QtCore.QPointF(20, 20), QtCore.QPointF(25, 20), QtCore.QPointF(25, 25)]
    s2.close()

    inferred = infer_polygon_shapes_between_pages(
        [s1, s2], [], target_page=1, previous_page=0, next_page=None
    )
    assert len(inferred) == 2


def test_label_file_save_base64_str_and_annotation_service_deepcopy_yolo(
    tmp_path: Path,
) -> None:
    from annolid.gui.label_file import LabelFile
    from annolid.gui.services.annotation_service import AnnotationService

    buf = io.BytesIO()
    Image.new("RGB", (12, 8), color=(255, 0, 0)).save(buf, format="PNG")
    b64_str = base64.b64encode(buf.getvalue()).decode("ascii")

    lf = LabelFile()
    out_json = tmp_path / "img.json"
    lf.save(
        str(out_json),
        shapes=[],
        imagePath="img.png",
        imageHeight=None,
        imageWidth=None,
        imageData=b64_str,
    )
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["imageWidth"] == 12
    assert saved["imageHeight"] == 8
    assert saved["imageData"] == b64_str

    svc = AnnotationService()
    a1 = {"shapes": [{"label": "a", "points": [[0, 0]], "shape_type": "point"}]}
    a2 = {"shapes": [{"label": "b", "points": [[1, 1]], "shape_type": "point"}]}
    merged = svc.merge_annotations([a1, a2])
    assert len(merged["shapes"]) == 2
    assert len(a1["shapes"]) == 1  # Original input must not be mutated

    # Reversed rectangle corners must still produce positive YOLO width/height
    yolo = svc._labelme_to_yolo(
        {
            "imageWidth": 100,
            "imageHeight": 50,
            "shapes": [
                {
                    "label": "obj",
                    "shape_type": "rectangle",
                    "points": [[60, 40], [20, 10]],
                }
            ],
        }
    )
    assert len(yolo) == 1
    parts = [float(x) for x in yolo[0].split()]
    assert parts[3] > 0.0 and parts[4] > 0.0


def test_gui_label_dialog_zone_string_flags_and_zone_clone_locked_qt(
    qapp,
) -> None:
    from qtpy import QtCore, QtWidgets
    from annolid.gui.mixins.annotation_zone_overlay_mixin import (
        AnnotationZoneOverlayMixin,
    )
    from annolid.gui.shape import Shape
    from annolid.gui.widgets.label_dialog import AnnolidLabelDialog

    _ = qapp
    parent = QtWidgets.QWidget()
    dlg = AnnolidLabelDialog(parent=parent)
    try:
        # Mock exec_ to auto-accept without blocking
        dlg.exec_ = lambda: QtWidgets.QDialog.Accepted  # type: ignore[method-assign]
        text, flags, _gid, _desc = dlg.popUp(
            text="chamber_north",
            flags={"semantic_type": "zone", "verified": True},  # type: ignore[arg-type]
            show_flags=False,
        )
        assert text == "chamber_north"
        assert flags.get("zone") is True
        assert flags.get("verified") is True  # Preserved even when show_flags=False!

        # Cloned zone shapes preserve locked, other_data, and closed polygon state
        z = Shape(
            label="zone_1",
            shape_type="polygon",
            flags={"zone": True, "semantic_type": "zone"},
            locked=True,
        )
        z.points = [QtCore.QPointF(0, 0), QtCore.QPointF(10, 0), QtCore.QPointF(10, 10)]
        z.other_data = {"custom_meta": 123}
        z.close()
        clones = AnnotationZoneOverlayMixin._clone_zone_shapes([z])
        assert len(clones) == 1
        assert clones[0].is_locked() is True
        assert clones[0].other_data.get("custom_meta") == 123
        assert clones[0].isClosed() is True
    finally:
        dlg.close()
        parent.close()


def test_nwb_live_roundtrip_and_multi_rate_disparate_clocks_pynwb(
    tmp_path: Path,
) -> None:
    from datetime import datetime, timezone

    pynwb = pytest.importorskip("pynwb")
    ndx_pose = pytest.importorskip("ndx_pose")

    from annolid.annotation.pose_interop.model import (
        PoseDataset,
        PoseFrame,
        PoseInstance,
        PosePoint,
    )
    from annolid.annotation.pose_interop.nwb_movement import (
        export_pose_to_nwb,
        import_pose_and_intervals_from_nwb,
    )

    # Part A: Real end-to-end export_pose_to_nwb -> import_pose_and_intervals_from_nwb
    events_csv = tmp_path / "events.csv"
    events_csv.write_text(
        "Time,Subject,Behavior,Status\n"
        "0.0,mouse_a,grooming,START\n"
        "0.5,mouse_a,grooming,STOP\n",
        encoding="utf-8",
    )
    ds_src = PoseDataset(
        keypoints=["nose", "tail"],
        edges=[("nose", "tail")],
        instances=["mouse_a", "mouse_b"],
        frames=[
            PoseFrame(
                frame_index=0,
                instances=[
                    PoseInstance(
                        "mouse_a",
                        {
                            "nose": PosePoint(10.0, 20.0, 0.9),
                            "tail": PosePoint(30.0, 40.0, 0.8),
                        },
                    ),
                    PoseInstance(
                        "mouse_b",
                        {
                            "nose": PosePoint(50.0, 60.0, 0.7),
                            "tail": PosePoint(70.0, 80.0, 0.6),
                        },
                    ),
                ],
            )
        ],
    )
    roundtrip_nwb = tmp_path / "roundtrip.nwb"
    res = export_pose_to_nwb(
        ds_src,
        roundtrip_nwb,
        fps=20.0,
        px_per_cm=10.0,
        behavior_events_csv=events_csv,
    )
    assert Path(res["output_path"]).is_file()
    ds_rt, ivs_rt = import_pose_and_intervals_from_nwb(roundtrip_nwb)
    assert ds_rt.instances == ["mouse_a", "mouse_b"]
    assert ds_rt.keypoints == ["nose", "tail"]
    assert ds_rt.edges == [("nose", "tail")]
    assert len(ds_rt.frames) == 1
    by_name = {inst.instance_name: inst for inst in ds_rt.frames[0].instances}
    assert by_name["mouse_a"].keypoints["nose"].x == pytest.approx(1.0)
    assert by_name["mouse_b"].keypoints["tail"].y == pytest.approx(8.0)
    assert len(ivs_rt) == 1
    assert ivs_rt[0]["behavior"] == "grooming"

    # Part B: Disparate clocks (rate+starting_time vs explicit timestamps with
    # float jitter across rounding boundaries) + NaN/blank TimeIntervals cells.
    nwbfile = pynwb.NWBFile(
        session_description="multi-rate disparate clock test",
        identifier="multi_rate_test",
        session_start_time=datetime.now(timezone.utc),
    )
    mod = nwbfile.create_processing_module(name="behavior", description="pose")
    skel_a = ndx_pose.Skeleton(
        name="mouse_a_skel",
        nodes=["nose"],
        edges=np.zeros((0, 2), dtype=np.uint8),
    )
    skel_b = ndx_pose.Skeleton(
        name="mouse_b_skel",
        nodes=["nose"],
        edges=np.zeros((0, 2), dtype=np.uint8),
    )
    mod.add(ndx_pose.Skeletons(name="Skeletons", skeletons=[skel_a, skel_b]))

    pe_a = ndx_pose.PoseEstimation(
        name="PoseEstimation_mouse_a",
        skeleton=skel_a,
        pose_estimation_series=[
            ndx_pose.PoseEstimationSeries(
                name="nose",
                data=np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float64),
                reference_frame="arena",
                starting_time=0.0,
                rate=10.0,  # 0.0, 0.1, 0.2
                confidence=np.array([0.9, 0.8, 0.7], dtype=np.float64),
            )
        ],
    )
    pe_b = ndx_pose.PoseEstimation(
        name="PoseEstimation_mouse_b",
        skeleton=skel_b,
        pose_estimation_series=[
            ndx_pose.PoseEstimationSeries(
                name="nose",
                data=np.array(
                    [[11.0, 12.0], [13.0, 14.0], [15.0, 16.0]], dtype=np.float64
                ),
                reference_frame="arena",
                timestamps=np.array([0.1 + 1e-9, 0.2 - 5e-10, 0.3], dtype=np.float64),
                confidence=np.array([0.95, 0.85, 0.75], dtype=np.float64),
            )
        ],
    )
    mod.add(pe_a)
    mod.add(pe_b)

    ti = pynwb.epoch.TimeIntervals(name="ethogram", description="events")
    ti.add_column(name="subject", description="subject")
    ti.add_column(name="behavior", description="behavior")
    ti.add_row(start_time=0.0, stop_time=0.2, subject="nan", behavior="")
    ti.add_row(start_time=0.2, stop_time=0.3, subject="mouse_b", behavior="rearing")
    mod.add(ti)

    disparate_nwb = tmp_path / "disparate.nwb"
    with pynwb.NWBHDF5IO(str(disparate_nwb), "w") as io_fh:
        io_fh.write(nwbfile)

    ds_multi, ivs_multi = import_pose_and_intervals_from_nwb(disparate_nwb)
    times = ds_multi.metadata.get("time_s") or []
    assert len(times) == 4
    assert times == pytest.approx([0.0, 0.1, 0.2, 0.3], abs=1e-6)
    assert len(ds_multi.frames) == 4

    # Frame 0 (t=0.0): only mouse_a; Frames 1-2 (t=0.1, 0.2): both; Frame 3 (t=0.3): only mouse_b
    f0_map = {i.instance_name: i for i in ds_multi.frames[0].instances}
    f1_map = {i.instance_name: i for i in ds_multi.frames[1].instances}
    f2_map = {i.instance_name: i for i in ds_multi.frames[2].instances}
    f3_map = {i.instance_name: i for i in ds_multi.frames[3].instances}
    assert set(f0_map) == {"mouse_a"}
    assert set(f1_map) == {"mouse_a", "mouse_b"}
    assert set(f2_map) == {"mouse_a", "mouse_b"}
    assert set(f3_map) == {"mouse_b"}
    assert f1_map["mouse_a"].keypoints["nose"].x == pytest.approx(3.0)
    assert f1_map["mouse_b"].keypoints["nose"].x == pytest.approx(11.0)
    assert f2_map["mouse_a"].keypoints["nose"].x == pytest.approx(5.0)
    assert f2_map["mouse_b"].keypoints["nose"].x == pytest.approx(13.0)
    assert f3_map["mouse_b"].keypoints["nose"].x == pytest.approx(15.0)

    assert len(ivs_multi) == 2
    assert ivs_multi[0]["subject"] == "Subject 1"
    assert ivs_multi[0]["behavior"] == "event"
    assert ivs_multi[1]["subject"] == "mouse_b"
    assert ivs_multi[1]["behavior"] == "rearing"


@pytest.mark.parametrize("sort_by_frame", [False, True])
def test_annotation_store_compact_inline_validation_and_corrupt_tail_both_modes(
    tmp_path: Path, sort_by_frame: bool
) -> None:
    from annolid.utils.annotation_store import AnnotationStore

    # 1. Healthy store compacts in single write pass and preserves cached records
    healthy_path = tmp_path / f"healthy_{int(sort_by_frame)}_annotations.ndjson"
    healthy = AnnotationStore(healthy_path)
    healthy.put_frame(2, {"shapes": [{"label": "old2"}]})
    healthy.put_frame(0, {"shapes": [{"label": "v0"}]})
    healthy.put_frame(2, {"shapes": [{"label": "new2"}]})
    _ = healthy.iter_records()  # Populate full records cache
    removed = healthy.compact(min_redundant_lines=1, sort_by_frame=sort_by_frame)
    assert removed == 1
    assert healthy.get_frame_fast(0)["shapes"][0]["label"] == "v0"
    assert healthy.get_frame_fast(2)["shapes"][0]["label"] == "new2"
    raw_lines = [
        json.loads(line)
        for line in healthy_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if sort_by_frame:
        assert [r["frame"] for r in raw_lines] == [0, 2]

    # 2. Corrupt tail on frame 0 (has valid earlier row) + corrupt-only frame 2
    corrupt_path = tmp_path / f"corrupt_{int(sort_by_frame)}_annotations.ndjson"
    corrupt = AnnotationStore(corrupt_path)
    corrupt.put_frame(0, {"shapes": [{"label": "good_v0"}]})
    corrupt.put_frame(1, {"shapes": [{"label": "good_v1"}]})
    _ = corrupt.iter_records()  # Populate cache before tail corruption
    with corrupt_path.open("ab") as fh:
        fh.write(b'{"frame":0, CORRUPT_TAIL}\n')
        fh.write(b'{"frame":2, CORRUPT_ONLY_FRAME}\n')

    removed_corrupt = corrupt.compact(
        min_redundant_lines=1, sort_by_frame=sort_by_frame
    )
    assert removed_corrupt >= 2
    assert corrupt.get_frame_fast(0)["shapes"][0]["label"] == "good_v0"
    assert corrupt.get_frame_fast(1)["shapes"][0]["label"] == "good_v1"
    assert corrupt.get_frame_fast(2) is None
    reloaded = corrupt.iter_records()
    assert sorted(reloaded.keys()) == [0, 1]
    assert reloaded[0]["shapes"][0]["label"] == "good_v0"


def test_gui_annotation_dialogs_lifecycle_stale_finish_cancel_reopen_and_ghost_cache(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qtpy import QtGui
    from annolid.gui.widgets.annotation_diff_dialog import AnnotationDiffDialog
    from annolid.gui.widgets.annotation_storage_tools_dialog import (
        AnnotationStorageToolsDialog,
    )
    from annolid.gui.widgets.batch_relabel_dialog import BatchRelabelDialog
    from annolid.services.annotation_ops import AnnotationDiffReport, FrameDiffSummary

    _ = qapp

    class _StubTaskManager:
        def __init__(self) -> None:
            self.counter = 0
            self.submitted: list[dict] = []
            self.cancelled: list[str] = []

        def submit(self, title, worker, **kwargs) -> str:
            self.counter += 1
            tid = f"task-{self.counter}"
            self.submitted.append({"id": tid, "title": title, "kwargs": kwargs})
            return tid

        def cancel(self, task_id: str) -> None:
            self.cancelled.append(task_id)

        def shutdown(self, wait_ms: int = 1000) -> None:
            pass

    # 1. BatchRelabelDialog: stale finish guard + cancelled status + owned close/reopen
    stub_relabel = _StubTaskManager()
    relabel_dlg = BatchRelabelDialog(
        initial_root=tmp_path,
        task_manager=stub_relabel,  # type: ignore[arg-type]
    )
    try:
        relabel_dlg.old_label_edit.setText("a")
        relabel_dlg.new_label_edit.setText("b")
        tid = relabel_dlg.start_relabel(dry_run=True)
        assert tid == "task-1"
        assert not relabel_dlg.preview_btn.isEnabled()
        on_finished = stub_relabel.submitted[-1]["kwargs"]["on_finished"]
        # Stale finish event must be ignored
        on_finished(SimpleNamespace(task_id="stale-999", status="cancelled"))
        assert relabel_dlg._active_task_id == "task-1"
        assert not relabel_dlg.preview_btn.isEnabled()
        # Matching cancel event must clear active task, set status, and re-enable controls
        on_finished(SimpleNamespace(task_id="task-1", status="cancelled"))
        assert relabel_dlg._active_task_id is None
        assert relabel_dlg.preview_btn.isEnabled()
        assert "cancelled" in relabel_dlg.status_label.text().lower()
    finally:
        relabel_dlg.close()

    owned_relabel = BatchRelabelDialog(initial_root=tmp_path)
    try:
        first_mgr = owned_relabel._task_manager
        owned_relabel.done(0)
        assert owned_relabel._manager_shutdown is True
        owned_relabel.showEvent(QtGui.QShowEvent())
        assert owned_relabel._closed is False
        assert owned_relabel._manager_shutdown is False
        assert owned_relabel._task_manager is not first_mgr
    finally:
        owned_relabel.close()

    # 2. AnnotationDiffDialog: ghost cache + shapes_b==0 short-circuit + stale finish + reopen
    stub_diff = _StubTaskManager()
    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    run_a.mkdir()
    run_b.mkdir()
    diff_dlg = AnnotationDiffDialog(
        initial_run_a=run_a,
        initial_run_b=run_b,
        task_manager=stub_diff,  # type: ignore[arg-type]
    )
    try:
        diff_dlg._last_report = AnnotationDiffReport(
            run_a=str(run_a),
            run_b=str(run_b),
            iou_threshold=0.5,
            summary={"frames_in_a": 2, "frames_in_b": 1},
            per_label=[],
            top_divergent_frames=[
                FrameDiffSummary(
                    frame=0,
                    status="only_in_a",
                    shapes_a=1,
                    shapes_b=0,
                    mean_bbox_iou=None,
                    mean_mask_iou=None,
                    mean_keypoint_distance_px=None,
                    mean_keypoint_oks=None,
                    missing_labels=["mouse"],
                    extra_labels=[],
                    divergence_score=1.0,
                ),
                FrameDiffSummary(
                    frame=1,
                    status="divergent",
                    shapes_a=1,
                    shapes_b=1,
                    mean_bbox_iou=0.2,
                    mean_mask_iou=None,
                    mean_keypoint_distance_px=None,
                    mean_keypoint_oks=None,
                    missing_labels=[],
                    extra_labels=[],
                    divergence_score=0.8,
                ),
            ],
        )
        load_calls: list[int] = []

        def _fake_load(path, frame, labels=None):
            load_calls.append(int(frame))
            return [{"label": "mouse", "points": [[1.0, 2.0]]}]

        monkeypatch.setattr(
            "annolid.gui.widgets.annotation_diff_dialog.load_run_frame_shapes",
            _fake_load,
        )
        # Frame 0 has shapes_b == 0 -> short-circuits without hitting disk
        assert diff_dlg._load_ghost_shapes_for_frame(0) == []
        assert load_calls == []
        # Frame 1 loads once and serves cached defensive copies on repeat lookups
        first = diff_dlg._load_ghost_shapes_for_frame(1)
        first[0]["label"] = "mutated"
        second = diff_dlg._load_ghost_shapes_for_frame(1)
        assert load_calls == [1]
        assert second[0]["label"] == "mouse"

        tid = diff_dlg.start_diff()
        assert tid == "task-1"
        on_finished = stub_diff.submitted[-1]["kwargs"]["on_finished"]
        on_finished(SimpleNamespace(task_id="old-task", status="cancelled"))
        assert diff_dlg._active_task_id == "task-1"
        on_finished(SimpleNamespace(task_id="task-1", status="cancelled"))
        assert diff_dlg._active_task_id is None
        assert diff_dlg.compare_btn.isEnabled()
        assert "cancelled" in diff_dlg.summary_label.text().lower()
    finally:
        diff_dlg.close()

    owned_diff = AnnotationDiffDialog(initial_run_a=run_a, initial_run_b=run_b)
    try:
        first_mgr = owned_diff._task_manager
        owned_diff.done(0)
        assert owned_diff._manager_shutdown is True
        owned_diff.showEvent(QtGui.QShowEvent())
        assert owned_diff._manager_shutdown is False
        assert owned_diff._task_manager is not first_mgr
    finally:
        owned_diff.close()

    # 3. AnnotationStorageToolsDialog: stale finish guard + cancelled status + owned reopen
    stub_tools = _StubTaskManager()
    tools_dlg = AnnotationStorageToolsDialog(
        initial_path=tmp_path,
        task_manager=stub_tools,  # type: ignore[arg-type]
    )
    try:
        tools_dlg._active_task_id = "task-active"
        tools_dlg._set_running_state(True)
        tools_dlg._handle_task_finished(
            SimpleNamespace(task_id="task-stale", status="cancelled"),
            label="Sync",
        )
        assert tools_dlg._active_task_id == "task-active"
        assert not tools_dlg.sync_preview_btn.isEnabled()
        tools_dlg._handle_task_finished(
            SimpleNamespace(task_id="task-active", status="cancelled"),
            label="Sync",
        )
        assert tools_dlg._active_task_id is None
        assert tools_dlg.sync_preview_btn.isEnabled()
        assert "cancelled" in tools_dlg.status_label.text().lower()
    finally:
        tools_dlg.close()

    owned_tools = AnnotationStorageToolsDialog(initial_path=tmp_path)
    try:
        first_mgr = owned_tools._task_manager
        owned_tools.done(0)
        assert owned_tools._manager_shutdown is True
        owned_tools.showEvent(QtGui.QShowEvent())
        assert owned_tools._manager_shutdown is False
        assert owned_tools._task_manager is not first_mgr
    finally:
        owned_tools.close()
