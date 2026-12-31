"""Regression tests for tracking identity repair, zone analytics, dataset boundaries, and IO converters."""

from __future__ import annotations

import asyncio
import csv
import json
import os
from pathlib import Path
import pandas as pd
from PIL import Image
from annolid.annotation.labelme2csv import convert_json_to_csv
from annolid.core.agent.tools.dataset import AnnolidDatasetPrepareTool
from annolid.datasets.importers.deeplabcut_training_data import (
    DeepLabCutTrainingImportConfig,
    import_deeplabcut_training_data,
)
from annolid.postprocessing.zone_analysis_engine import GenericZoneEngine
from annolid.postprocessing.zone_schema import build_zone_shape, load_zone_shapes
import math
import subprocess
import warnings
import cv2
import numpy as np
from annolid.annotation.batch_relabel import _write_json_atomic
from annolid.data.videos import extract_frames, key_frames
from annolid.datasets.builders.label_index_yolo import build_yolo_from_label_index
from annolid.gui.workers import FrameExtractorWorker, PredictionWorker, TrackAllWorker
from annolid.postprocessing.identity_governor import run_identity_governor
from annolid.postprocessing.temporal_identity_repair import run_temporal_identity_repair
from annolid.postprocessing.video_timestamp_annotator import (
    annotate_csv,
    extract_frame_timestamps,
    match_video_for_csv,
)
from annolid.utils.annotation_store import AnnotationStore, load_labelme_json


def _write_labelme_pair(root: Path, stem: str = "frame_0001") -> None:
    root.mkdir(parents=True, exist_ok=True)
    img_path = root / f"{stem}.png"
    Image.new("RGB", (64, 64), color=(20, 30, 40)).save(img_path)
    payload = {
        "version": "5.0.0",
        "flags": {},
        "shapes": [
            {
                "label": "mouse_nose",
                "points": [[20.0, 25.0]],
                "group_id": 1,
                "shape_type": "point",
                "flags": {"instance_label": "mouse", "display_label": "nose"},
            },
            {
                "label": "mouse",
                "points": [[10.0, 10.0], [40.0, 10.0], [40.0, 40.0], [10.0, 40.0]],
                "group_id": 1,
                "shape_type": "polygon",
                "flags": {},
            },
        ],
        "imagePath": img_path.name,
        "imageData": None,
        "imageHeight": 64,
        "imageWidth": 64,
    }
    (root / f"{stem}.json").write_text(json.dumps(payload), encoding="utf-8")


def _write_coco_minimal(root: Path) -> None:
    ann_dir = root / "annotations"
    img_dir = root / "images"
    ann_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=(10, 10, 10)).save(img_dir / "img1.png")
    coco = {
        "images": [{"id": 1, "file_name": "img1.png", "width": 64, "height": 64}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [10, 10, 20, 20],
                "area": 400,
                "iscrowd": 0,
            }
        ],
        "categories": [{"id": 1, "name": "mouse"}],
    }
    (ann_dir / "instances_train.json").write_text(json.dumps(coco), encoding="utf-8")
    (ann_dir / "instances_val.json").write_text(json.dumps(coco), encoding="utf-8")


def test_dataset_prepare_enforces_workspace_write_boundary_on_read_only_roots(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    readonly_labelme = tmp_path / "readonly_labelme"
    _write_labelme_pair(readonly_labelme / "train", "frame_0001")
    _write_labelme_pair(readonly_labelme / "val", "frame_0002")
    before_files = sorted(
        p.relative_to(readonly_labelme) for p in readonly_labelme.rglob("*")
    )

    tool = AnnolidDatasetPrepareTool(
        allowed_dir=workspace,
        allowed_read_roots=[readonly_labelme],
    )

    # Without output_dir inside workspace, mutating a read-only external root is blocked.
    denied_spec = json.loads(
        asyncio.run(
            tool.execute(
                dataset_folder=str(readonly_labelme),
                mode="labelme_spec",
                allow_mutation=True,
            )
        )
    )
    assert denied_spec["ok"] is False
    assert (
        sorted(p.relative_to(readonly_labelme) for p in readonly_labelme.rglob("*"))
        == before_files
    )

    # With output_dir inside workspace, spec + YOLO export succeed without touching readonly_labelme.
    allowed_spec = json.loads(
        asyncio.run(
            tool.execute(
                dataset_folder=str(readonly_labelme),
                mode="labelme_spec",
                output_dir=str(workspace / "spec_out"),
                allow_mutation=True,
            )
        )
    )
    assert allowed_spec["ok"] is True
    assert Path(allowed_spec["result"]["spec_path"]).is_relative_to(workspace.resolve())

    yolo_export = json.loads(
        asyncio.run(
            tool.execute(
                dataset_folder=str(readonly_labelme),
                mode="yolo_from_labelme",
                output_dir=str(workspace / "yolo_out"),
                task="segmentation",
                allow_mutation=True,
            )
        )
    )
    assert yolo_export["ok"] is True
    assert Path(yolo_export["result"]["index_file"]).is_relative_to(workspace.resolve())
    assert Path(yolo_export["result"]["dataset_dir"]).is_relative_to(
        workspace.resolve()
    )
    assert (
        sorted(p.relative_to(readonly_labelme) for p in readonly_labelme.rglob("*"))
        == before_files
    )

    # COCO default spec path on read-only root is also blocked unless output_dir is inside workspace.
    readonly_coco = tmp_path / "readonly_coco"
    _write_coco_minimal(readonly_coco)
    coco_tool = AnnolidDatasetPrepareTool(
        allowed_dir=workspace,
        allowed_read_roots=[readonly_coco],
    )
    denied_coco = json.loads(
        asyncio.run(
            coco_tool.execute(
                dataset_folder=str(readonly_coco),
                mode="coco_spec",
                allow_mutation=True,
            )
        )
    )
    assert denied_coco["ok"] is False
    assert not (readonly_coco / "coco_spec.yaml").exists()


def test_deeplabcut_import_blocks_auxiliary_and_csv_path_escapes(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_img = outside / "secret_frame.png"
    Image.new("RGB", (64, 64), color=(1, 2, 3)).save(outside_img)

    dlc_root = workspace / "dlc_proj"
    seg_dir = dlc_root / "labeled-data" / "vid1"
    seg_dir.mkdir(parents=True)
    csv_text = "\n".join(
        [
            "scorer, test_scorer, test_scorer",
            "bodyparts, nose, nose",
            "coords, x, y",
            f"{outside_img}, 12.0, 15.0",
        ]
    )
    (seg_dir / "CollectedData_test.csv").write_text(csv_text, encoding="utf-8")

    # Direct importer rejects image paths resolving outside source_dir / labeled_data_root.
    summary = import_deeplabcut_training_data(
        DeepLabCutTrainingImportConfig(source_dir=dlc_root),
        write_pose_schema=False,
    )
    assert summary["json_written"] == 0
    assert not outside_img.with_suffix(".json").exists()

    # Agent tool blocks pose_schema_out and index_file outside workspace.
    tool = AnnolidDatasetPrepareTool(allowed_dir=workspace)
    escaped_schema = json.loads(
        asyncio.run(
            tool.execute(
                dataset_folder=str(dlc_root),
                mode="deeplabcut_import",
                pose_schema_out=str(outside / "pose_schema.json"),
                allow_mutation=True,
            )
        )
    )
    assert escaped_schema["ok"] is False
    assert not (outside / "pose_schema.json").exists()

    escaped_index = json.loads(
        asyncio.run(
            tool.execute(
                dataset_folder=str(dlc_root),
                mode="deeplabcut_import",
                index_file=str(outside / "label_index.jsonl"),
                allow_mutation=True,
            )
        )
    )
    assert escaped_index["ok"] is False
    assert not (outside / "label_index.jsonl").exists()


def test_zone_engine_caps_overlapping_barrier_and_aggregate_counts_and_supports_nested_points() -> (
    None
):
    zone_data = {
        "shapes": [
            build_zone_shape(
                "outer_chamber",
                [[0, 0], [100, 100]],
                shape_type="rectangle",
                zone_kind="chamber",
                occupant_role="stim",
            ),
            build_zone_shape(
                "inner_chamber",
                [[20, 20], [60, 60]],
                shape_type="rectangle",
                zone_kind="chamber",
                occupant_role="stim",
            ),
            build_zone_shape(
                "mesh_north",
                [[0, 0], [100, 15]],
                shape_type="rectangle",
                zone_kind="barrier_edge",
            ),
            build_zone_shape(
                "mesh_west",
                [[0, 0], [15, 100]],
                shape_type="rectangle",
                zone_kind="barrier_edge",
            ),
        ]
    }
    specs = load_zone_shapes(zone_data)
    engine = GenericZoneEngine(specs, fps=10)
    df_cols = pd.DataFrame(
        [
            {
                "frame_number": 0,
                "instance_name": "mouse",
                "cx": 5.0,
                "cy": 5.0,
                "outer_chamber": 1,
                "inner_chamber": 1,
                "mesh_north": 1,
                "mesh_west": 1,
            },
            {
                "frame_number": 1,
                "instance_name": "mouse",
                "cx": 5.0,
                "cy": 5.0,
                "outer_chamber": 1,
                "inner_chamber": 1,
                "mesh_north": 1,
                "mesh_west": 1,
            },
        ]
    )
    res_cols = engine.analyze_instance(df_cols, "mouse")
    assert res_cols.frame_count == 2
    assert res_cols.barrier_adjacent_frames == 2
    assert res_cols.aggregate_occupancy_frames["all_chambers"] == 2
    assert res_cols.aggregate_occupancy_frames["stim_chambers"] == 2
    assert res_cols.aggregate_entry_counts["all_chambers"] == 1
    assert res_cols.aggregate_entry_counts["stim_chambers"] == 1

    # Opt-in coordinate multi-zone mode preserves enclosing chamber across nested sub-zone visit.
    nested_engine = GenericZoneEngine(
        specs,
        fps=10,
        allow_overlapping_point_zones=True,
    )
    df_xy = pd.DataFrame(
        [
            {"frame_number": 0, "instance_name": "mouse", "cx": 80.0, "cy": 80.0},
            {"frame_number": 1, "instance_name": "mouse", "cx": 40.0, "cy": 40.0},
            {"frame_number": 2, "instance_name": "mouse", "cx": 80.0, "cy": 80.0},
        ]
    )
    res_xy = nested_engine.analyze_instance(df_xy, "mouse")
    assert res_xy.occupancy_frames["outer_chamber"] == 3
    assert res_xy.entry_counts["outer_chamber"] == 1
    assert res_xy.occupancy_frames["inner_chamber"] == 1
    assert res_xy.entry_counts["inner_chamber"] == 1


def test_convert_json_to_csv_exports_circle_shapes_with_true_center(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "session"
    folder.mkdir()
    zone_payload = {
        "shapes": [
            build_zone_shape(
                "arena_left",
                [[0, 0], [60, 100]],
                shape_type="rectangle",
                zone_kind="chamber",
            )
        ]
    }
    (tmp_path / "session_zones.json").write_text(
        json.dumps(zone_payload),
        encoding="utf-8",
    )

    frame_json = {
        "version": "5.0.0",
        "flags": {},
        "shapes": [
            {
                "label": "arena_dish",
                "points": [[50.0, 40.0], [60.0, 40.0]],
                "group_id": 2,
                "shape_type": "circle",
                "flags": {},
            }
        ],
        "imagePath": "session_000000000.jpg",
        "imageData": None,
        "imageHeight": 100,
        "imageWidth": 100,
    }
    (folder / "session_000000000.json").write_text(
        json.dumps(frame_json),
        encoding="utf-8",
    )

    tracking_csv = tmp_path / "session_tracking.csv"
    tracked_csv = tmp_path / "session_tracked.csv"
    out = convert_json_to_csv(
        str(folder),
        csv_file=str(tracking_csv),
        tracked_csv_file=str(tracked_csv),
    )
    assert out == str(tracking_csv)

    with tracking_csv.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    row = rows[0]
    assert row["instance_name"] == "arena_dish"
    assert int(row["tracking_id"]) == 2
    assert float(row["cx"]) == 50.0
    assert float(row["cy"]) == 40.0
    assert row["segmentation"] != ""
    assert float(row["x1"]) <= 41.0
    assert float(row["x2"]) >= 59.0

    with tracked_csv.open(newline="", encoding="utf-8") as fh:
        tracked_rows = list(csv.DictReader(fh))
    assert len(tracked_rows) == 1
    trow = tracked_rows[0]
    assert trow["instance_name"] == "arena_dish"
    assert float(trow["cx"]) == 50.0
    assert float(trow["cy"]) == 40.0
    assert int(trow["arena_left"]) == 1


def test_headless_qpa_defaults_to_offscreen_and_keeps_docks_compact() -> None:
    from qtpy import QtWidgets
    from annolid.gui.widgets.embedding_search_widget import EmbeddingSearchWidget
    from annolid.gui.widgets.video_manager import VideoManagerWidget

    assert os.environ.get("QT_QPA_PLATFORM") == "offscreen"
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    _ = app
    vm = VideoManagerWidget()
    es = EmbeddingSearchWidget()
    assert vm.minimumSizeHint().width() <= 295
    assert es.minimumSizeHint().width() <= 315


def _rect_pts(cx: float, cy: float, size: float = 10.0) -> list[list[float]]:
    half = size / 2.0
    return [
        [cx - half, cy - half],
        [cx + half, cy - half],
        [cx + half, cy + half],
        [cx - half, cy + half],
    ]


def _whole_animal_shape(label: str, group_id: int, cx: float, cy: float) -> dict:
    return {
        "label": label,
        "instance_label": label,
        "shape_type": "polygon",
        "points": _rect_pts(cx, cy),
        "group_id": int(group_id),
        "flags": {
            "instance_label": label,
            "group_id": int(group_id),
        },
    }


def _nose_part_shape(parent: str, group_id: int, x: float, y: float) -> dict:
    return {
        "label": f"{parent}:nose",
        "parent_instance": parent,
        "instance_label": parent,
        "shape_type": "polygon",
        "points": _rect_pts(x, y, size=3.0),
        "group_id": int(group_id),
        "flags": {
            "semantic_type": "body_part",
            "parent_instance": parent,
            "body_part": "nose",
            "instance_label": parent,
        },
    }


def _write_synthetic_video(
    path: Path, bgr_color: tuple[int, int, int], n_frames: int = 6
) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (64, 48))
    assert writer.isOpened()
    try:
        for idx in range(n_frames):
            frame = np.zeros((48, 64, 3), dtype=np.uint8)
            frame[:, :] = bgr_color
            frame[10 : 10 + (idx % 5) + 4, 10:20] = (255, 255, 255)
            writer.write(frame)
    finally:
        writer.release()


def test_identity_governor_repairs_annotation_store_preserves_int_group_id_and_swaps_child_parts(
    tmp_path: Path,
) -> None:
    session_dir = tmp_path / "session"
    session_dir.mkdir()

    # Frame 0 is a manual seed JSON (canonical: alpha on right x=85, beta on left x=15);
    # frames 1-2 live exclusively in AnnotationStore with swapped labels & group_ids.
    seed_payload = {
        "version": "5.0.1",
        "shapes": [
            _whole_animal_shape("alpha", 1, 85.0, 50.0),
            _nose_part_shape("alpha", 1, 86.0, 50.0),
            _whole_animal_shape("beta", 2, 15.0, 50.0),
            _nose_part_shape("beta", 2, 16.0, 50.0),
        ],
        "imagePath": "session_000000000.jpg",
        "imageData": None,
        "imageHeight": 100,
        "imageWidth": 100,
    }
    _write_json_atomic(session_dir / "session_000000000.json", seed_payload)

    store = AnnotationStore(session_dir / "session_annotations.ndjson")
    for frame_idx in (1, 2):
        # Swapped labels & group_ids in AnnotationStore (beta placed on right where alpha belongs, alpha on left).
        store.append_frame(
            {
                "frame": frame_idx,
                "version": "annolid",
                "shapes": [
                    _whole_animal_shape("beta", 2, 85.0, 50.0),
                    _nose_part_shape("beta", 2, 86.0, 50.0),
                    _whole_animal_shape("alpha", 1, 15.0, 50.0),
                    _nose_part_shape("alpha", 1, 16.0, 50.0),
                ],
                "imagePath": f"session_{frame_idx:09d}.jpg",
                "imageHeight": 100,
                "imageWidth": 100,
            }
        )

    zone_path = tmp_path / "zones.json"
    zone_path.write_text(
        json.dumps(
            {
                "shapes": [
                    build_zone_shape(
                        "left_lane",
                        [[0, 0], [30, 100]],
                        shape_type="rectangle",
                        zone_kind="chamber",
                    ),
                    build_zone_shape(
                        "right_lane",
                        [[70, 0], [100, 100]],
                        shape_type="rectangle",
                        zone_kind="chamber",
                    ),
                ]
            }
        ),
        encoding="utf-8",
    )

    policy = {
        "rules": [
            {
                "name": "alpha_on_right",
                "assign_label": "alpha",
                "conditions": [
                    {"metric": "zone.inside.right_lane", "op": "eq", "value": True}
                ],
            },
            {
                "name": "beta_on_left",
                "assign_label": "beta",
                "conditions": [
                    {"metric": "zone.inside.left_lane", "op": "eq", "value": True}
                ],
            },
        ],
        "canonical_track_ids": {"alpha": "1", "beta": "2"},
    }

    res = run_identity_governor(
        annotation_dir=session_dir,
        policy=policy,
        zone_file=zone_path,
        apply_changes=True,
    )
    assert res.scanned_files == 3
    assert res.updated_files == 2
    assert not (session_dir / "session_000000001.json").exists()

    repaired_f1 = load_labelme_json(session_dir / "session_000000001.json")
    shapes_f1 = repaired_f1["shapes"]
    # Shape 0 was at x=85 (right_lane) -> repaired to alpha with int group_id == 1
    assert shapes_f1[0]["label"] == "alpha"
    assert shapes_f1[0]["group_id"] == 1
    assert isinstance(shapes_f1[0]["group_id"], int)
    # Child body parts swapped simultaneously without colliding!
    assert shapes_f1[1]["label"] == "alpha:nose"
    assert shapes_f1[1]["parent_instance"] == "alpha"
    assert shapes_f1[3]["label"] == "beta:nose"
    assert shapes_f1[3]["parent_instance"] == "beta"


def test_temporal_identity_repair_updates_annotation_store_records_atomically(
    tmp_path: Path,
) -> None:
    session_dir = tmp_path / "cutie_session"
    session_dir.mkdir()
    store = AnnotationStore(session_dir / "cutie_session_annotations.ndjson")

    # Frame 0: alpha at (20, 50), beta at (80, 50)
    store.append_frame(
        {
            "frame": 0,
            "version": "annolid",
            "shapes": [
                {
                    "label": "alpha",
                    "shape_type": "polygon",
                    "points": _rect_pts(20.0, 50.0),
                },
                {
                    "label": "beta",
                    "shape_type": "polygon",
                    "points": _rect_pts(80.0, 50.0),
                },
            ],
            "imagePath": "cutie_session_000000000.jpg",
        }
    )
    # Frame 1: swapped labels at nearby locations (22, 50) and (78, 50)
    store.append_frame(
        {
            "frame": 1,
            "version": "annolid",
            "shapes": [
                {
                    "label": "beta",
                    "shape_type": "polygon",
                    "points": _rect_pts(22.0, 50.0),
                },
                {
                    "label": "alpha",
                    "shape_type": "polygon",
                    "points": _rect_pts(78.0, 50.0),
                },
            ],
            "imagePath": "cutie_session_000000001.jpg",
        }
    )

    result = run_temporal_identity_repair(
        session_dir,
        expected_instance_count=2,
        max_match_distance=40.0,
        apply_changes=True,
    )
    assert result.scanned_files == 2
    assert result.updated_files == 1
    assert not (session_dir / "cutie_session_000000001.json").exists()

    repaired = load_labelme_json(session_dir / "cutie_session_000000001.json")
    assert [s["label"] for s in repaired["shapes"]] == ["alpha", "beta"]


def test_key_frames_preserves_rgb_colors_and_extract_frames_skips_headless_highgui(
    tmp_path: Path,
    monkeypatch,
) -> None:
    video_path = tmp_path / "red_clip.avi"
    # Pure red in OpenCV BGR = (0, 0, 255)
    _write_synthetic_video(video_path, bgr_color=(0, 0, 255), n_frames=5)

    monkeypatch.setattr("annolid.data.videos.get_keyframe_timestamps", lambda _p: [])
    monkeypatch.setattr(
        cv2,
        "waitKey",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("cv2.waitKey must not run when show_flow=False")
        ),
    )

    kf_dir = key_frames(str(video_path), out_dir=tmp_path / "kf_out")
    saved_pngs = sorted(kf_dir.glob("*.png"))
    assert saved_pngs
    with Image.open(saved_pngs[0]) as img:
        rgb_arr = np.asarray(img.convert("RGB"))
    # Corner pixel (0, 0) must remain red (R > 180, B < 60), not swapped to blue.
    r_val, _g_val, b_val = (int(v) for v in rgb_arr[0, 0])
    assert r_val > 180
    assert b_val < 60

    # extract_frames(..., algo='keyframes') returns after key_frames without falling through
    events = list(
        extract_frames(
            str(video_path),
            num_frames=2,
            out_dir=str(tmp_path / "ef_kf"),
            algo="keyframes",
            show_flow=False,
            prediction=False,
        )
    )
    assert len(events) == 1
    assert events[0][0] == 100

    # extract_frames(..., algo='random', show_flow=False) also never touches cv2.waitKey
    flowless_events = list(
        extract_frames(
            str(video_path),
            num_frames=2,
            out_dir=str(tmp_path / "ef_rand"),
            algo="random",
            show_flow=False,
            prediction=False,
        )
    )
    assert flowless_events[-1][0] == 100


def test_frame_extractor_worker_is_linear_and_track_all_worker_forwards_stop(
    tmp_path: Path,
    monkeypatch,
) -> None:
    vid_dir = tmp_path / "videos"
    vid_dir.mkdir()
    v1 = vid_dir / "a.avi"
    v2 = vid_dir / "b.mkv"
    v3_unselected = vid_dir / "c_ignore.avi"
    for vp in (v1, v2, v3_unselected):
        vp.write_bytes(b"stub")

    extracted_calls: list[str] = []
    monkeypatch.setattr(
        "annolid.gui.workers.extract_frames_from_video",
        lambda video_path, output_folder, num_frames=5: extracted_calls.append(
            Path(video_path).name
        )
        or [],
    )
    fe_worker = FrameExtractorWorker(
        [str(v1), str(v2)],
        output_folder=str(tmp_path / "extracted"),
        num_frames=3,
    )
    fe_worker.run()
    assert extracted_calls == ["a.avi", "b.mkv"]

    # TrackAllWorker initializes logger before validation, accepts .mkv, and forwards stop()
    ta_worker = TrackAllWorker([str(v2), str(tmp_path / "nonexistent.mp4")])
    assert ta_worker.video_paths == [str(v2)]
    pred_worker = PredictionWorker()
    ta_worker._active_pred_worker = pred_worker
    assert not pred_worker.is_stopped()
    ta_worker.stop()
    assert pred_worker.is_stopped()


def test_video_timestamp_annotator_prefix_matching_zero_pts_and_nan_safety(
    tmp_path: Path,
    monkeypatch,
) -> None:
    v1 = tmp_path / "trial_1.mp4"
    v10 = tmp_path / "trial_10.mp4"
    csv10 = tmp_path / "trial_10_tracked.csv"
    assert match_video_for_csv(csv10, [v1, v10]) == v10

    fake_ffprobe_json = json.dumps(
        {
            "frames": [
                {"pts_time": 0.0},
                {"pts_time": None, "pkt_pts_time": None},
                {"pts_time": "0.250"},
            ]
        }
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess(
            args=["ffprobe"], returncode=0, stdout=fake_ffprobe_json, stderr=""
        ),
    )
    monkeypatch.setattr(
        "annolid.postprocessing.video_timestamp_annotator.run_gap_analysis_for_video",
        lambda _vp: True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ts = extract_frame_timestamps(v10)
    assert len(ts) == 3
    assert ts[0] == 0.0
    assert math.isnan(ts[1])
    assert ts[2] == 0.25

    pd.DataFrame(
        [
            {"frame_number": 0, "instance_name": "mouse", "cx": 1.0, "cy": 2.0},
            {
                "frame_number": float("nan"),
                "instance_name": "mouse",
                "cx": 1.0,
                "cy": 2.0,
            },
            {"frame_number": 2, "instance_name": "mouse", "cx": 3.0, "cy": 4.0},
        ]
    ).to_csv(csv10, index=False)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        annotate_csv(csv10, v10)
    annotated = pd.read_csv(csv10)
    assert annotated.loc[0, "real_timestamp_sec"] == 0.0
    assert pd.isna(annotated.loc[1, "real_timestamp_sec"])
    assert annotated.loc[2, "real_timestamp_sec"] == 0.25


def test_build_yolo_from_label_index_applies_exif_transpose_and_leaves_no_orphan_png(
    tmp_path: Path,
) -> None:
    ds_dir = tmp_path / "raw_ds"
    ds_dir.mkdir()

    # Raw 40x80 JPEG with EXIF Orientation=6 (90 CW -> transposed display size is 80x40)
    jpg_path = ds_dir / "rotated.jpg"
    raw_img = Image.new("RGB", (40, 80), color=(40, 90, 140))
    exif = raw_img.getexif()
    exif[274] = 6  # 0x0112 Orientation = Rotate 90 CW
    raw_img.save(jpg_path, exif=exif)

    valid_json = ds_dir / "rotated.json"
    valid_json.write_text(
        json.dumps(
            {
                "version": "5.0.0",
                "flags": {},
                "shapes": [
                    {
                        "label": "mouse",
                        "shape_type": "polygon",
                        "points": [
                            [10.0, 5.0],
                            [70.0, 5.0],
                            [70.0, 35.0],
                            [10.0, 35.0],
                        ],
                    }
                ],
                "imagePath": "rotated.jpg",
                "imageData": None,
                "imageHeight": 40,
                "imageWidth": 80,
            }
        ),
        encoding="utf-8",
    )

    corrupt_img = ds_dir / "corrupt.jpg"
    Image.new("RGB", (32, 32), color=(10, 10, 10)).save(corrupt_img)
    corrupt_json = ds_dir / "corrupt.json"
    corrupt_json.write_text("{not valid json", encoding="utf-8")

    index_file = ds_dir / "label_index.jsonl"
    index_file.write_text(
        "\n".join(
            [
                json.dumps({"image_path": str(jpg_path), "json_path": str(valid_json)}),
                json.dumps(
                    {"image_path": str(corrupt_img), "json_path": str(corrupt_json)}
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Note: is_labeled_labelme_json skips unreadable JSONs; test list-JSON payload too so
    # iter_indexed_pairs yields it if shapes-check is bypassed with include_empty=True.
    list_json = ds_dir / "list_payload.json"
    list_img = ds_dir / "list_payload.jpg"
    Image.new("RGB", (32, 32), color=(10, 10, 10)).save(list_img)
    list_json.write_text("[]", encoding="utf-8")
    with index_file.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps({"image_path": str(list_img), "json_path": str(list_json)})
            + "\n"
        )

    summary = build_yolo_from_label_index(
        index_file=index_file,
        output_dir=tmp_path / "yolo_out",
        dataset_name="YOLO_exif",
        val_size=0.0,
        test_size=0.0,
        task="segmentation",
        include_empty=True,
        keep_staging=True,
    )
    assert summary["status"] == "ok"
    staging_dir = Path(str(summary["staging_dir"]))
    staged_pngs = list(staging_dir.glob("*.png"))
    assert len(staged_pngs) == 1
    assert "rotated__" in staged_pngs[0].name
    with Image.open(staged_pngs[0]) as staged_im:
        assert staged_im.size == (80, 40)
