from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image
import pytest
import yaml


def _write_rgb_png(path: Path, size: tuple[int, int] = (64, 48)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=(120, 140, 160))
    img.save(path)
    return path


def _write_labelme_pair(
    directory: Path,
    stem: str,
    *,
    shapes: List[Dict[str, Any]] | None = None,
    image_ext: str = ".png",
    flags: Dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    img_path = _write_rgb_png(directory / f"{stem}{image_ext}")
    payload: Dict[str, Any] = {
        "version": "5.0.1",
        "flags": flags or {},
        "shapes": shapes
        if shapes is not None
        else [
            {
                "label": "mouse",
                "points": [[10.0, 10.0], [40.0, 10.0], [40.0, 35.0], [10.0, 35.0]],
                "group_id": 1,
                "shape_type": "polygon",
                "flags": {},
            }
        ],
        "imagePath": img_path.name,
        "imageData": None,
        "imageHeight": 48,
        "imageWidth": 64,
    }
    json_path = directory / f"{stem}.json"
    json_path.write_text(json.dumps(payload), encoding="utf-8")
    return json_path, img_path


# ---------------------------------------------------------------------------
# 1. COCO dataset utilities & YOLO prep single-parse / consistency fixes
# ---------------------------------------------------------------------------


def test_coco_unsorted_categories_and_unknown_category_id_skipped(
    tmp_path: Path,
) -> None:
    from annolid.datasets.coco import (
        load_coco_category_id_map,
        load_coco_class_names,
        materialize_coco_spec_as_yolo,
    )

    img_dir = tmp_path / "images"
    _write_rgb_png(img_dir / "img0.png")
    _write_rgb_png(img_dir / "img1.png")

    coco_payload = {
        "images": [
            {"id": 1, "file_name": "img0.png", "width": 64, "height": 48},
            {"id": 2, "file_name": "img1.png", "width": 64, "height": 48},
        ],
        # Intentionally unsorted category IDs: 10 before 2
        "categories": [
            {"id": 10, "name": "mouse"},
            {"id": 2, "name": "arena"},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 10, "bbox": [10, 10, 20, 15]},
            {"id": 2, "image_id": 1, "category_id": 999, "bbox": [5, 5, 10, 10]},
            {"id": 3, "image_id": 2, "category_id": 2, "bbox": [8, 8, 30, 20]},
        ],
    }
    ann_path = tmp_path / "annotations_train.json"
    ann_path.write_text(json.dumps(coco_payload), encoding="utf-8")

    # Categories must be consistently sorted by int(id): 2 -> 0 ("arena"), 10 -> 1 ("mouse")
    assert load_coco_class_names(ann_path) == ["arena", "mouse"]
    assert load_coco_category_id_map(ann_path) == {2: 0, 10: 1}

    val_ann_path = tmp_path / "annotations_val.json"
    val_ann_path.write_text(
        json.dumps(
            {
                "images": [],
                "categories": [
                    {"id": 10, "name": "mouse"},
                    {"id": 2, "name": "arena"},
                ],
                "annotations": [],
            }
        ),
        encoding="utf-8",
    )

    spec_path = tmp_path / "coco_spec.yaml"
    spec_path.write_text(
        yaml.safe_dump(
            {
                "format": "coco",
                "path": str(tmp_path),
                "image_root": "images",
                "train": "annotations_train.json",
                "val": "annotations_val.json",
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "yolo_out"
    data_yaml = materialize_coco_spec_as_yolo(
        config_path=spec_path,
        output_dir=out_dir,
        expected_task="detect",
    )
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    assert cfg["names"] == ["arena", "mouse"]

    # img0 (id=1) had category_id=10 (mouse -> class 1) and unknown category_id=999 (must be skipped!)
    lbl0 = (out_dir / "labels" / "train" / "img0__1.txt").read_text(encoding="utf-8")
    lines0 = [ln.strip() for ln in lbl0.splitlines() if ln.strip()]
    assert len(lines0) == 1
    assert lines0[0].startswith("1 ")

    # img1 (id=2) had category_id=2 (arena -> class 0)
    lbl1 = (out_dir / "labels" / "train" / "img1__2.txt").read_text(encoding="utf-8")
    lines1 = [ln.strip() for ln in lbl1.splitlines() if ln.strip()]
    assert len(lines1) == 1
    assert lines1[0].startswith("0 ")


def test_coco_keypoint_meta_finds_non_first_keypoint_category(tmp_path: Path) -> None:
    from annolid.datasets.coco import load_coco_keypoint_meta

    ann_path = tmp_path / "person_keypoints.json"
    ann_path.write_text(
        json.dumps(
            {
                "images": [],
                "annotations": [],
                "categories": [
                    {"id": 1, "name": "arena"},
                    {
                        "id": 2,
                        "name": "mouse",
                        "keypoints": ["nose", "ear_l", "ear_r"],
                        "skeleton": [[1, 2], [1, 3]],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    meta = load_coco_keypoint_meta(ann_path)
    assert meta["keypoint_names"] == ["nose", "ear_l", "ear_r"]
    assert meta["skeleton"] == [[1, 2], [1, 3]]


def test_coco_single_image_train_only_sets_valid_val_path_and_single_parse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import annolid.datasets.coco as coco_mod
    import annolid.yolo.dataset_prep as prep_mod
    from annolid.yolo.dataset_prep import inspect_yolo_dataset

    img_dir = tmp_path / "images"
    _write_rgb_png(img_dir / "only.png")
    ann_path = tmp_path / "train.json"
    ann_path.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "only.png", "width": 64, "height": 48}
                ],
                "categories": [{"id": 1, "name": "mouse"}],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [5, 5, 20, 20]}
                ],
            }
        ),
        encoding="utf-8",
    )
    spec_path = tmp_path / "coco_spec.yaml"
    spec_path.write_text(
        yaml.safe_dump(
            {
                "format": "coco",
                "path": str(tmp_path),
                "image_root": "images",
                "train": "train.json",
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    real_load = coco_mod.load_coco_json
    parse_calls: List[Path] = []

    def counting_load(path: Path) -> Dict[str, Any]:
        parse_calls.append(Path(path).resolve())
        return real_load(path)

    monkeypatch.setattr(coco_mod, "load_coco_json", counting_load)
    monkeypatch.setattr(prep_mod, "load_coco_json", counting_load)

    # inspect_yolo_dataset should parse train.json exactly once
    summary = inspect_yolo_dataset(spec_path)
    assert summary.format_kind == "coco"
    assert list(summary.class_names) == ["mouse"]
    assert len(parse_calls) == 1

    # materialize_coco_spec_as_yolo should parse train.json at most once
    parse_calls.clear()
    out_dir = tmp_path / "yolo_single"
    data_yaml = coco_mod.materialize_coco_spec_as_yolo(
        config_path=spec_path,
        output_dir=out_dir,
        expected_task="detect",
    )
    assert len(parse_calls) == 1
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    assert cfg["val"] == "images/train"


def test_coco_merge_multi_segment_vectorized() -> None:
    from annolid.datasets.coco import _merge_multi_segment

    seg_a = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    seg_b = [(12.0, 0.0), (22.0, 0.0), (22.0, 10.0), (12.0, 10.0)]
    seg_c = [(24.0, 0.0), (34.0, 0.0), (34.0, 10.0), (24.0, 10.0)]

    merged_one = _merge_multi_segment([seg_a])
    assert merged_one == seg_a

    merged_three = _merge_multi_segment([seg_a, seg_b, seg_c])
    assert len(merged_three) >= 12
    assert all(len(pt) == 2 for pt in merged_three)
    # Closest bridge between seg_a (x=10) and seg_b (x=12) must appear consecutively
    xs = [pt[0] for pt in merged_three]
    assert any(
        abs(xs[i] - 10.0) < 1e-6 and abs(xs[i + 1] - 12.0) < 1e-6
        for i in range(len(xs) - 1)
    )


# ---------------------------------------------------------------------------
# 2. LabelMe collection, path traversal guard, relative spec paths, builders
# ---------------------------------------------------------------------------


def test_labelme_collection_filters_metadata_and_case_insensitive_sidecars(
    tmp_path: Path,
) -> None:
    from annolid.datasets.labelme_collection import (
        collect_labelme_pair,
        index_labelme_dataset,
        is_non_labelme_json,
        iter_labelme_json_files,
        resolve_image_path,
    )

    assert is_non_labelme_json(Path("project.annolid.json")) is True
    assert is_non_labelme_json(Path("pose_schema.json")) is True
    assert is_non_labelme_json(Path("instances_train.json")) is True
    assert is_non_labelme_json(Path("clip.subjects.json")) is True
    assert is_non_labelme_json(Path("frame_0001.json")) is False

    # Uppercase .JPG and .webp sidecar resolution
    jpg_img = _write_rgb_png(tmp_path / "upper_case.JPG")
    jpg_json = tmp_path / "upper_case.json"
    jpg_json.write_text(
        json.dumps(
            {
                "shapes": [{"label": "mouse", "points": [[1, 1], [5, 5]]}],
                "imagePath": "nonexistent.png",
            }
        ),
        encoding="utf-8",
    )
    resolved_jpg = resolve_image_path(jpg_json)
    assert resolved_jpg is not None
    assert resolved_jpg.name.lower() == jpg_img.name.lower()

    webp_img = _write_rgb_png(tmp_path / "modern_frame.webp")
    webp_json = tmp_path / "modern_frame.json"
    webp_json.write_text(
        json.dumps(
            {
                "shapes": [{"label": "mouse", "points": [[1, 1], [5, 5]]}],
                "imagePath": webp_img.name,
            }
        ),
        encoding="utf-8",
    )
    assert resolve_image_path(webp_json) == webp_img

    # Metadata JSON is skipped by iter_labelme_json_files
    (tmp_path / "project.annolid.json").write_text("{}", encoding="utf-8")
    (tmp_path / "pose_schema.json").write_text("{}", encoding="utf-8")
    found_names = {p.name for p in iter_labelme_json_files(tmp_path)}
    assert "project.annolid.json" not in found_names
    assert "pose_schema.json" not in found_names
    assert "upper_case.json" in found_names
    assert "modern_frame.json" in found_names

    # Path traversal in collect_labelme_pair(group=...) must raise ValueError
    dest_root = tmp_path / "collected"
    with pytest.raises(ValueError):
        collect_labelme_pair(webp_json, dest_root, group="../escape")
    with pytest.raises(ValueError):
        collect_labelme_pair(webp_json, dest_root, group="/tmp/escape")

    # Buffered indexing + deduplication on second run
    index_file = tmp_path / "index" / "dataset.jsonl"
    first_stats = index_labelme_dataset([tmp_path], index_file=index_file)
    assert first_stats["appended"] == 2
    second_stats = index_labelme_dataset([tmp_path], index_file=index_file)
    assert second_stats["appended"] == 0
    lines = [
        ln for ln in index_file.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(lines) == 2


def test_build_labelme_spec_writes_true_dataset_relative_posix_paths(
    tmp_path: Path,
) -> None:
    from annolid.datasets.labelme_collection import build_labelme_spec

    split_dir = tmp_path / "custom" / "splits"
    split_dir.mkdir(parents=True)
    train_idx = split_dir / "labelme_train.jsonl"
    val_idx = split_dir / "labelme_val.jsonl"
    train_idx.write_text("", encoding="utf-8")
    val_idx.write_text("", encoding="utf-8")

    spec_path = build_labelme_spec(
        dataset_root=tmp_path,
        train_index=train_idx,
        val_index=val_idx,
        test_index=None,
        keypoint_names=["nose"],
        output_yaml=tmp_path / "labelme_spec.yaml",
    )
    payload = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    assert payload["train"] == "custom/splits/labelme_train.jsonl"
    assert payload["val"] == "custom/splits/labelme_val.jsonl"


def test_labelme2yolo_explicit_output_dir_and_pose_behavior_safety(
    tmp_path: Path,
) -> None:
    from annolid.annotation.labelme2yolo import Labelme2YOLO
    from annolid.datasets.builders.pose_behavior_dataset import (
        build_pose_behavior_dataset,
    )

    src_dir = tmp_path / "source_labels"
    _write_labelme_pair(src_dir, "frame_0001")
    _write_labelme_pair(src_dir, "frame_0002")

    # 1. Labelme2YOLO with explicit output_dir must NOT pollute source_dir
    out_dir = tmp_path / "exported_yolo"
    conv = Labelme2YOLO(str(src_dir), output_dir=out_dir)
    conv.convert(val_size=0.5, test_size=0.0)
    assert not (src_dir / "YOLO_dataset").exists()
    data_yaml = out_dir / "data.yaml"
    assert data_yaml.is_file()
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    assert cfg["path"] == "."

    # 2. build_pose_behavior_dataset must refuse output_dir == source_dir or parent
    with pytest.raises(ValueError):
        build_pose_behavior_dataset(src_dir, output_dir=src_dir)
    with pytest.raises(ValueError):
        build_pose_behavior_dataset(src_dir, output_dir=tmp_path)
    # Source files must remain intact
    assert (src_dir / "frame_0001.json").is_file()
    assert (src_dir / "frame_0002.json").is_file()

    # 3. Valid build_pose_behavior_dataset writes directly into target output_dir
    pb_out = tmp_path / "pb_out"
    summary = build_pose_behavior_dataset(
        src_dir,
        output_dir=pb_out,
        val_size=0.5,
        test_size=0.0,
    )
    assert (pb_out / "data.yaml").is_file()
    assert (pb_out / "dataset_summary.json").is_file()
    assert summary["dataset_root"] == str(pb_out.resolve())
    assert not (src_dir / "pose_behavior_dataset").exists()


def test_build_yolo_from_label_index_single_parse_and_clean_yaml(
    tmp_path: Path,
) -> None:
    from annolid.datasets.builders.label_index_yolo import build_yolo_from_label_index
    from annolid.datasets.labelme_collection import write_labelme_index

    src_dir = tmp_path / "src"
    p1 = _write_labelme_pair(src_dir, "f1")
    p2 = _write_labelme_pair(src_dir, "f2")
    index_file = tmp_path / "index.jsonl"
    write_labelme_index([p1, p2], index_file=index_file)

    out_dir = tmp_path / "yolo_from_index"
    result = build_yolo_from_label_index(
        index_file=index_file,
        output_dir=out_dir,
        val_size=0.5,
        test_size=0.0,
        overwrite=True,
    )
    assert result["status"] == "ok"
    data_yaml = Path(str(result["dataset_dir"])) / "data.yaml"
    assert data_yaml.is_file()
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    assert cfg["path"] == "."


# ---------------------------------------------------------------------------
# 3. Agent dataset inspection tool (single-pass + FastPose recommendations)
# ---------------------------------------------------------------------------


def test_agent_inspect_dataset_folder_single_pass_and_fastpose_recommendation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import annolid.core.agent.tools.dataset as ds_tool_mod
    from annolid.utils.annotation_store import load_labelme_json as real_load

    point_shapes = [
        {
            "label": "nose",
            "points": [[20.0, 20.0]],
            "group_id": 1,
            "shape_type": "point",
            "flags": {},
        },
        {
            "label": "tail",
            "points": [[40.0, 20.0]],
            "group_id": 1,
            "shape_type": "point",
            "flags": {},
        },
    ]
    _write_labelme_pair(tmp_path, "kp_01", shapes=point_shapes)
    _write_labelme_pair(tmp_path, "kp_02", shapes=point_shapes)

    calls: List[Path] = []

    def spy_load(path: Path) -> Any:
        calls.append(Path(path).resolve())
        return real_load(path)

    monkeypatch.setattr(ds_tool_mod, "load_labelme_json", spy_load)

    result = ds_tool_mod.inspect_dataset_folder(tmp_path)
    assert result["labelme"]["json_files"] == 2
    assert result["labelme"]["labeled_pairs"] == 2
    assert result["labelme"]["shape_type_counts"].get("point") == 4
    # Single pass: each JSON file should be parsed exactly once
    assert len(calls) == 2
    rec_models = {row["model"] for row in result["recommended_models"]}
    assert "fast_pose" in rec_models


# ---------------------------------------------------------------------------
# 4. Video clip & video frame dataset utilities
# ---------------------------------------------------------------------------


def test_video_clips_find_gaps_and_atomic_split_and_mp4_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pd = pytest.importorskip("pandas")
    import annolid.datasets.video_clips as vc
    from annolid.domain.datasets import Config, FilePaths, ProcessingConfig

    # Multi-behavior interleaved & overlapping events
    df = pd.DataFrame(
        [
            {"Recording time": 15.0, "Behavior": "groom", "Event": "state start"},
            {"Recording time": 2.0, "Behavior": "rear", "Event": "state start"},
            {"Recording time": 5.0, "Behavior": "rear", "Event": "state stop"},
            {"Recording time": 4.0, "Behavior": "sniff", "Event": "state start"},
            {"Recording time": 8.0, "Behavior": "sniff", "Event": "state stop"},
            {"Recording time": 18.0, "Behavior": "groom", "Event": "state stop"},
            # Unmatched start without stop at 25.0
            {"Recording time": 25.0, "Behavior": "dig", "Event": "state start"},
        ]
    )
    gaps = vc.find_gaps(df, video_duration=30.0, gap_duration=2.0)
    assert gaps == [(0.0, 2.0), (8.0, 15.0), (18.0, 25.0), (25.0, 30.0)]

    # Atomic stratified split with source-video grouping (zero leakage)
    entries = [
        vc.create_annotation_entry(
            "groom", "vidA_groom_0.00-2.00.mp4", source_video="vidA"
        ),
        vc.create_annotation_entry(
            "rear", "vidA_rear_3.00-5.00.mp4", source_video="vidA"
        ),
        vc.create_annotation_entry(
            "groom", "vidB_groom_0.00-2.00.mp4", source_video="vidB"
        ),
        vc.create_annotation_entry(
            "rear", "vidB_rear_3.00-5.00.mp4", source_video="vidB"
        ),
    ]
    train_jsonl = tmp_path / "splits" / "train.jsonl"
    test_jsonl = tmp_path / "splits" / "test.jsonl"
    vc.stratified_interleaved_split_and_save_annotations(
        entries,
        str(train_jsonl),
        str(test_jsonl),
        train_ratio=0.5,
        seed=42,
    )
    train_rows = [
        json.loads(ln)
        for ln in train_jsonl.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    test_rows = [
        json.loads(ln)
        for ln in test_jsonl.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(train_rows) == 2 and len(test_rows) == 2
    train_vids = {row["videos"][0].split("_")[0] for row in train_rows}
    test_vids = {row["videos"][0].split("_")[0] for row in test_rows}
    assert train_vids.isdisjoint(test_vids)

    # process_dataset discovers .mp4 videos (not only .mpg)
    base = tmp_path / "raw_videos"
    sub = base / "session1"
    sub.mkdir(parents=True)
    csv_file = sub / "trial1.csv"
    csv_file.write_text("Recording time,Behavior,Event\n", encoding="utf-8")
    mp4_file = sub / "trial1.mp4"
    mp4_file.write_bytes(b"fake-mp4")

    seen_pairs: List[tuple[str, str]] = []

    def fake_process_video_file(csv_p: str, vid_p: str, *, config=None):
        seen_pairs.append((csv_p, vid_p))
        return [vc.create_annotation_entry("groom", vid_p, source_video="trial1")]

    monkeypatch.setattr(vc, "process_video_file", fake_process_video_file)
    cfg = Config(
        file_paths=FilePaths(
            base_folder=str(base),
            output_video_folder=str(tmp_path / "clips"),
            train_jsonl_path=str(tmp_path / "out_train.jsonl"),
            test_jsonl_path=str(tmp_path / "out_test.jsonl"),
        ),
        processing=ProcessingConfig(train_split_ratio=0.8),
    )
    vc.process_dataset(config=cfg)
    assert seen_pairs == [(str(csv_file), str(mp4_file))]


def test_video_frame_dataset_close_is_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    cv2 = pytest.importorskip("cv2")
    from annolid.datasets.video_dataset import VideoFrameDataset

    released: List[bool] = []

    class DummyCap:
        def isOpened(self) -> bool:
            return True

        def release(self) -> None:
            released.append(True)

    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: DummyCap())
    ds = VideoFrameDataset("dummy.mp4", device="cpu")
    frames = [np.zeros((4, 4, 3), dtype=np.uint8)]
    raw_tensors, stacked = ds.transform_frame(frames, lambda t: t * 2.0)
    assert len(raw_tensors) == 1
    assert torch.is_inference_mode_enabled() is False
    assert stacked.shape == (1, 4, 4, 3)

    ds.close()
    ds.close()
    assert released == [True]
    assert ds.cap is None


# ---------------------------------------------------------------------------
# 5. GUI: DatasetExportWizard, ConvertCOODialog, YOLOConverterWidget
# ---------------------------------------------------------------------------


def _ensure_qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("ANNOLID_DISABLE_BOT_AUTOSTART", "1")
    from qtpy import QtWidgets

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def test_dataset_export_wizard_ndjson_detection_path_guards_and_cards(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    from qtpy import QtWidgets

    from annolid.gui.widgets.dataset_wizard import DatasetExportWizard
    from annolid.utils.annotation_store import AnnotationStore

    # 1. NDJSON-only AnnotationStore directory with frame image must be detected and pass isComplete()
    ndjson_dir = tmp_path / "ndjson_only"
    ndjson_dir.mkdir()
    _write_rgb_png(ndjson_dir / "frame_000000.png")
    store = AnnotationStore(ndjson_dir / "clip_annotations.ndjson")
    store.put_frame(
        0,
        {
            "version": "5.0.1",
            "flags": {},
            "shapes": [
                {
                    "label": "mouse_a",
                    "points": [[5, 5], [20, 5], [20, 20], [5, 20]],
                    "shape_type": "polygon",
                }
            ],
            "imagePath": "frame_000000.png",
            "imageHeight": 48,
            "imageWidth": 64,
        },
    )

    wizard = DatasetExportWizard(source_dir=str(ndjson_dir))
    try:
        # macOS Qt6 guard: transparent BackgroundPixmap must be non-null
        assert not wizard.pixmap(QtWidgets.QWizard.BackgroundPixmap).isNull()

        page1 = wizard.select_annotations_page
        assert page1.isComplete() is True
        assert page1.get_annotation_count() == 1
        assert page1.has_ndjson_stores() is True
        assert "mouse_a" in page1.get_detected_labels()

        # Clickable format cards switch format selection
        page2 = wizard.select_format_page
        assert page2.get_format() == "yolo"
        page2._format_cards[1][0].clicked.emit()
        assert page2.get_format() == "coco"
        page2._format_cards[2][0].clicked.emit()
        assert page2.get_format() == "jsonl"

        # ConfigureSplitPage blocks output == source and output == source.parent live
        page3 = wizard.configure_split_page
        page3.initializePage()
        assert page3.isComplete() is True
        assert page3.get_config()["include_empty"] is False

        page3.output_edit.setText(str(ndjson_dir))
        assert page3.isComplete() is False
        assert "same as source" in page3.output_warning.text().lower()

        page3.output_edit.setText(str(tmp_path))
        assert page3.isComplete() is False
        assert "parent" in page3.output_warning.text().lower()

        # auto_output_check toggles dataset subfolder suffix cleanly
        sibling_base = tmp_path / "exports"
        page3.auto_output_check.setChecked(False)
        page3.output_edit.setText(str(sibling_base))
        page3.auto_output_check.setChecked(True)
        assert Path(page3.output_edit.text()).name == f"{ndjson_dir.name}_dataset"
        page3.auto_output_check.setChecked(False)
        assert Path(page3.output_edit.text()) == sibling_base
    finally:
        wizard.close()


def test_export_worker_yolo_coco_jsonl_correctness_and_error_propagation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qapp()
    from annolid.gui.widgets.dataset_wizard import ExportWorker

    src_dir = tmp_path / "src_proj"
    _write_labelme_pair(src_dir, "frame_0001")
    _write_labelme_pair(src_dir, "frame_0002")
    _write_labelme_pair(src_dir, "frame_empty", shapes=[])
    (src_dir / "project.annolid.json").write_text("{}", encoding="utf-8")

    # 1. YOLO export writes directly to output/YOLO_dataset without touching source_dir
    yolo_out = tmp_path / "yolo_export"
    results: List[tuple[bool, str]] = []
    worker_yolo = ExportWorker(
        src_dir,
        True,
        "yolo",
        {
            "train_split": 0.5,
            "val_split": 0.5,
            "test_split": 0.0,
            "output_dir": str(yolo_out),
            "include_visibility": True,
        },
    )
    worker_yolo.export_finished.connect(lambda ok, msg: results.append((ok, msg)))
    worker_yolo.run()
    assert results and results[-1][0] is True
    assert not (src_dir / "YOLO_dataset").exists()
    data_yaml = yolo_out / "YOLO_dataset" / "data.yaml"
    assert data_yaml.is_file()
    assert yaml.safe_load(data_yaml.read_text(encoding="utf-8"))["path"] == "."

    # 2. JSONL export skips metadata, respects include_empty, and does not duplicate on re-run
    jsonl_out = tmp_path / "jsonl_export"
    results.clear()
    worker_jsonl = ExportWorker(
        src_dir,
        True,
        "jsonl",
        {
            "train_split": 0.8,
            "val_split": 0.1,
            "test_split": 0.1,
            "output_dir": str(jsonl_out),
            "include_empty": False,
        },
    )
    worker_jsonl.export_finished.connect(lambda ok, msg: results.append((ok, msg)))
    worker_jsonl.run()
    assert results[-1][0] is True
    idx_file = jsonl_out / "dataset_index.jsonl"
    lines_run1 = [
        ln for ln in idx_file.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(lines_run1) == 2

    # Re-running to same folder must overwrite atomically (still 2 lines, not 4)
    worker_jsonl.run()
    lines_run2 = [
        ln for ln in idx_file.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(lines_run2) == 2

    # With include_empty=True, empty frame is also indexed
    worker_jsonl_all = ExportWorker(
        src_dir,
        True,
        "jsonl",
        {
            "train_split": 0.8,
            "val_split": 0.1,
            "test_split": 0.1,
            "output_dir": str(jsonl_out),
            "include_empty": True,
        },
    )
    worker_jsonl_all.run()
    lines_all = [
        ln for ln in idx_file.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(lines_all) == 3

    # 3. COCO export guards train=0, val=0 (no ZeroDivisionError) and propagates errors
    from annolid.annotation import labelme2coco

    seen_splits: List[float] = []

    def fake_coco_fail(*args, **kwargs):
        seen_splits.append(float(kwargs["train_valid_split"]))
        raise RuntimeError("boom-coco")
        yield  # pragma: no cover

    monkeypatch.setattr(labelme2coco, "convert", fake_coco_fail)
    coco_out = tmp_path / "coco_export"
    results.clear()
    worker_coco = ExportWorker(
        src_dir,
        True,
        "coco",
        {
            "train_split": 0.0,
            "val_split": 0.0,
            "test_split": 1.0,
            "output_dir": str(coco_out),
        },
    )
    worker_coco.export_finished.connect(lambda ok, msg: results.append((ok, msg)))
    worker_coco.run()
    assert seen_splits == [0.8]
    assert results and results[-1][0] is False
    assert "boom-coco" in results[-1][1]

    # 4. Empty source fails cleanly instead of pretending success
    empty_dir = tmp_path / "empty_src"
    empty_dir.mkdir()
    results.clear()
    worker_empty = ExportWorker(
        empty_dir,
        True,
        "yolo",
        {
            "train_split": 0.8,
            "val_split": 0.2,
            "test_split": 0.0,
            "output_dir": str(tmp_path / "empty_out"),
        },
    )
    worker_empty.export_finished.connect(lambda ok, msg: results.append((ok, msg)))
    worker_empty.run()
    assert results and results[-1][0] is False


def test_convert_coco_dialog_caches_scan_skips_metadata_and_blocks_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qapp()
    from qtpy import QtWidgets

    from annolid.gui.widgets.convert_coco_dialog import ConvertCOODialog

    src_dir = tmp_path / "coco_src"
    _write_labelme_pair(src_dir, "f1")
    _write_labelme_pair(src_dir, "f2")
    (src_dir / "project.annolid.json").write_text("{}", encoding="utf-8")
    (src_dir / "pose_schema.json").write_text(
        json.dumps({"keypoints": ["nose"], "edges": []}), encoding="utf-8"
    )

    dlg = ConvertCOODialog(annotation_dir=str(src_dir))
    try:
        assert (
            "Detected 2 LabelMe JSON files, 2 valid JSON+image pairs"
            in dlg.summary_label.text()
        )

        # Spy on _count_valid_pairs: dragging slider or toggling mode must hit cache
        scan_calls: List[Path] = []
        orig_count = dlg._count_valid_pairs

        def spy_count(path: Path) -> tuple[int, int]:
            scan_calls.append(path)
            return orig_count(path)

        monkeypatch.setattr(dlg, "_count_valid_pairs", spy_count)
        dlg.train_slider.setValue(80)
        dlg.train_slider.setValue(60)
        dlg.mode_combo.setCurrentIndex(1)
        assert scan_calls == []

        # Conflict check rejects output_dir == annotation_dir
        warnings: List[str] = []
        monkeypatch.setattr(
            QtWidgets.QMessageBox,
            "warning",
            lambda _parent, title, text: warnings.append(f"{title}: {text}"),
        )
        dlg.out_dir_edit.setText(str(src_dir))
        dlg.accept()
        assert warnings and "same as the annotation directory" in warnings[-1]
        assert dlg.result() != QtWidgets.QDialog.Accepted
    finally:
        dlg.close()


def test_yolo_converter_widget_error_never_shows_success_and_validates_splits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qapp()
    from qtpy import QtWidgets

    from annolid.gui.widgets.convert_labelme2yolo import YOLOConverterWidget

    src_dir = tmp_path / "yolo_src"
    src_dir.mkdir()

    warnings: List[str] = []
    infos: List[str] = []
    criticals: List[str] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda _p, title, text: warnings.append(f"{title}: {text}"),
    )
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        lambda _p, title, text: infos.append(f"{title}: {text}"),
    )
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "critical",
        lambda _p, title, text: criticals.append(f"{title}: {text}"),
    )

    dlg = YOLOConverterWidget()
    try:
        dlg.json_dir_input.setText(str(src_dir))

        # 1. Reject val_size + test_size >= 1.0
        dlg.val_size_input.setText("0.6")
        dlg.test_size_input.setText("0.5")
        dlg.run_conversion()
        assert warnings and "less than 1.0" in warnings[-1]
        assert dlg.worker is None

        # 2. Reject output_dir == json_dir
        warnings.clear()
        dlg.val_size_input.setText("0.1")
        dlg.test_size_input.setText("0.1")
        dlg.output_dir_input.setText(str(src_dir))
        dlg.run_conversion()
        assert warnings and "same as or a parent" in warnings[-1]
        assert dlg.worker is None

        # 3. Error completion calls on_conversion_error ONLY (never Success dialog)
        dlg.convert_button.setEnabled(False)
        dlg._on_conversion_done(False, "disk full")
        assert criticals and "disk full" in criticals[-1]
        assert infos == []
        assert dlg.convert_button.isEnabled() is True
        assert "disk full" in dlg.message_label.text()
    finally:
        dlg.close()


def test_labelme2coco_annotation_store_dual_storage_and_recursive_collision_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("pycocotools")
    import annolid.annotation.labelme2coco as l2c
    from annolid.utils.annotation_store import AnnotationStore

    src_dir = tmp_path / "dual_coco_src"
    src_dir.mkdir()

    # Manual seed disk JSON for frame 0 ("seed_mouse")
    _write_labelme_pair(
        src_dir,
        "clip_000000000",
        shapes=[
            {
                "label": "seed_mouse",
                "points": [[5, 5], [25, 5], [25, 25], [5, 25]],
                "shape_type": "polygon",
                "group_id": 1,
                "flags": {},
            }
        ],
    )
    # NDJSON store has BOTH stale frame 0 (must be overridden by disk seed!) and frame 1 ("store_mouse")
    img1 = _write_rgb_png(src_dir / "clip_000000001.png")
    store = AnnotationStore(src_dir / "clip_annotations.ndjson")
    store.put_frame(
        0,
        {
            "version": "5.0.1",
            "flags": {},
            "shapes": [
                {
                    "label": "stale_mouse",
                    "points": [[5, 5], [25, 5], [25, 25], [5, 25]],
                    "shape_type": "polygon",
                }
            ],
            "imagePath": "clip_000000000.png",
            "imageHeight": 48,
            "imageWidth": 64,
        },
    )
    store.put_frame(
        1,
        {
            "version": "5.0.1",
            "flags": {},
            "shapes": [
                {
                    "label": "store_mouse",
                    "points": [[10, 10], [35, 10], [35, 30], [10, 30]],
                    "shape_type": "polygon",
                }
            ],
            "imagePath": img1.name,
            "imageHeight": 48,
            "imageWidth": 64,
        },
    )

    # Nested subdirectories with identical stem "frame_000001"
    _write_labelme_pair(src_dir / "sub_a", "frame_000001")
    _write_labelme_pair(src_dir / "sub_b", "frame_000001")

    # Verify single-pass JSON parsing on disk JSON files
    real_load = l2c.load_labelme_json
    parse_calls: List[Path] = []

    def spy_load(path: Any) -> Any:
        parse_calls.append(Path(path).resolve())
        return real_load(path)

    monkeypatch.setattr(l2c, "load_labelme_json", spy_load)

    out_dir = tmp_path / "coco_dual_out"
    list(
        l2c.convert(
            str(src_dir),
            str(out_dir),
            labels_file=None,
            train_valid_split=0.5,
            recursive=True,
        )
    )

    # 3 disk JSON files -> each parsed exactly ONCE
    assert len(parse_calls) == 3

    train_coco = json.loads(
        (out_dir / "train" / "annotations.json").read_text(encoding="utf-8")
    )
    valid_coco = json.loads(
        (out_dir / "valid" / "annotations.json").read_text(encoding="utf-8")
    )
    all_images = train_coco["images"] + valid_coco["images"]
    assert len(all_images) == 4
    # Distinct output file_names across both sub_a and sub_b (zero collision overwrite)
    all_names = [Path(img["file_name"]).name for img in all_images]
    assert len(set(all_names)) == 4

    cat_names = {cat["name"] for cat in train_coco["categories"]}
    assert "seed_mouse" in cat_names
    assert "store_mouse" in cat_names
    assert "stale_mouse" not in cat_names


def test_labelme2yolo_multi_store_and_recursive_ndjson_export(tmp_path: Path) -> None:
    from annolid.annotation.labelme2yolo import Labelme2YOLO
    from annolid.utils.annotation_store import AnnotationStore

    proj_dir = tmp_path / "project_root"
    proj_dir.mkdir()

    # Manual seed disk JSON for frame 0
    _write_labelme_pair(proj_dir, "clip_000000000")

    # Differently-named top-level store (clip != project_root) with frame 0 (duplicate) and frame 1 (new)
    img1 = _write_rgb_png(proj_dir / "clip_000000001.png")
    top_store = AnnotationStore(proj_dir / "clip_annotations.ndjson")
    for fno, img_name in ((0, "clip_000000000.png"), (1, img1.name)):
        top_store.put_frame(
            fno,
            {
                "version": "5.0.1",
                "flags": {},
                "shapes": [
                    {
                        "label": "mouse",
                        "points": [[8, 8], [30, 8], [30, 30], [8, 30]],
                        "shape_type": "polygon",
                    }
                ],
                "imagePath": img_name,
                "imageHeight": 48,
                "imageWidth": 64,
            },
        )

    # Nested subdirectory store with frame 2
    sub_dir = proj_dir / "session_b"
    sub_dir.mkdir()
    img2 = _write_rgb_png(sub_dir / "sub_000000002.png")
    sub_store = AnnotationStore(sub_dir / "sub_annotations.ndjson")
    sub_store.put_frame(
        2,
        {
            "version": "5.0.1",
            "flags": {},
            "shapes": [
                {
                    "label": "mouse",
                    "points": [[12, 12], [40, 12], [40, 32], [12, 32]],
                    "shape_type": "polygon",
                }
            ],
            "imagePath": img2.name,
            "imageHeight": 48,
            "imageWidth": 64,
        },
    )

    out_dir = tmp_path / "yolo_multi_store_out"
    conv = Labelme2YOLO(str(proj_dir), recursive=True, output_dir=out_dir)
    conv.convert(val_size=0.33, test_size=0.0)

    assert (out_dir / "data.yaml").is_file()
    exported_imgs = sorted((out_dir / "images").rglob("*.png"))
    exported_lbls = sorted((out_dir / "labels").rglob("*.txt"))
    # Frame 0 (deduplicated) + frame 1 (top store) + frame 2 (nested store) = 3 total
    assert len(exported_imgs) == 3
    assert len(exported_lbls) == 3


def test_convert_coco_dialog_and_wizard_dual_storage_deduplication(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    from qtpy import QtWidgets

    from annolid.gui.widgets.convert_coco_dialog import ConvertCOODialog
    from annolid.gui.widgets.dataset_wizard import DatasetExportWizard, ExportWorker
    from annolid.utils.annotation_store import AnnotationStore

    # 1. Mixed folder: frame 0 in both JSON and NDJSON + frame 1 in NDJSON only => total 2 (not 3)
    mixed_dir = tmp_path / "mixed_dual"
    _write_labelme_pair(mixed_dir, "clip_000000000")
    img1 = _write_rgb_png(mixed_dir / "clip_000000001.png")
    store = AnnotationStore(mixed_dir / "clip_annotations.ndjson")
    for fno, img_name in ((0, "clip_000000000.png"), (1, img1.name)):
        store.put_frame(
            fno,
            {
                "version": "5.0.1",
                "flags": {},
                "shapes": [
                    {
                        "label": "mouse",
                        "points": [[6, 6], [28, 6], [28, 28], [6, 28]],
                        "shape_type": "polygon",
                    }
                ],
                "imagePath": img_name,
                "imageHeight": 48,
                "imageWidth": 64,
            },
        )

    coco_dlg = ConvertCOODialog(annotation_dir=str(mixed_dir))
    try:
        assert (
            "1 valid JSON+image pairs + 1 AnnotationStore frame(s)"
            in coco_dlg.summary_label.text()
        )
        coco_dlg.accept()
        assert coco_dlg.result() == QtWidgets.QDialog.Accepted
    finally:
        coco_dlg.close()

    wiz = DatasetExportWizard(source_dir=str(mixed_dir))
    try:
        assert wiz.select_annotations_page.get_annotation_count() == 2
        assert wiz.select_annotations_page.isComplete() is True
    finally:
        wiz.close()

    # 2. NDJSON-only folder with images passes ConvertCOODialog.accept() and reports clear JSONL-index error
    ndjson_only = tmp_path / "ndjson_exportable"
    ndjson_only.mkdir()
    img_only = _write_rgb_png(ndjson_only / "rec_000000000.png")
    only_store = AnnotationStore(ndjson_only / "rec_annotations.ndjson")
    only_store.put_frame(
        0,
        {
            "version": "5.0.1",
            "flags": {},
            "shapes": [
                {
                    "label": "mouse",
                    "points": [[6, 6], [28, 6], [28, 28], [6, 28]],
                    "shape_type": "polygon",
                }
            ],
            "imagePath": img_only.name,
            "imageHeight": 48,
            "imageWidth": 64,
        },
    )

    coco_ndjson_dlg = ConvertCOODialog(annotation_dir=str(ndjson_only))
    try:
        coco_ndjson_dlg.accept()
        assert coco_ndjson_dlg.result() == QtWidgets.QDialog.Accepted
    finally:
        coco_ndjson_dlg.close()

    jsonl_results: List[tuple[bool, str]] = []
    jsonl_worker = ExportWorker(
        ndjson_only,
        True,
        "jsonl",
        {
            "train_split": 0.8,
            "val_split": 0.1,
            "test_split": 0.1,
            "output_dir": str(tmp_path / "jsonl_ndjson_out"),
        },
    )
    jsonl_worker.export_finished.connect(
        lambda ok, msg: jsonl_results.append((ok, msg))
    )
    jsonl_worker.run()
    assert jsonl_results and jsonl_results[-1][0] is False
    assert "AnnotationStore" in jsonl_results[-1][1]

    # 3. NDJSON-only folder WITHOUT image files or imageData is flagged missing_image (not complete)
    missing_dir = tmp_path / "ndjson_missing_img"
    missing_dir.mkdir()
    missing_store = AnnotationStore(missing_dir / "ghost_annotations.ndjson")
    missing_store.put_frame(
        0,
        {
            "version": "5.0.1",
            "flags": {},
            "shapes": [
                {
                    "label": "mouse",
                    "points": [[6, 6], [28, 6], [28, 28], [6, 28]],
                    "shape_type": "polygon",
                }
            ],
            "imagePath": "nonexistent.png",
            "imageHeight": 48,
            "imageWidth": 64,
        },
    )
    wiz_missing = DatasetExportWizard(source_dir=str(missing_dir))
    try:
        assert wiz_missing.select_annotations_page.isComplete() is False
        assert (
            wiz_missing.select_annotations_page.audit_widget.items[0]["status"]
            == "missing_image"
        )
    finally:
        wiz_missing.close()


def test_dataset_export_wizard_theme_switches_and_card_style_reentrancy() -> None:
    app = _ensure_qapp()
    from qtpy import QtCore, QtGui

    from annolid.gui.theme import active_theme_name, apply_theme
    from annolid.gui.widgets.dataset_wizard import DatasetExportWizard

    previous_theme = active_theme_name()
    wizard = None
    try:
        # Constructing DatasetExportWizard under an active app stylesheet previously
        # recursed infinitely between _FormatCard.refresh_style() and changeEvent().
        apply_theme(app, "dark", refresh=False)
        wizard = DatasetExportWizard()
        wizard.show()
        app.processEvents()

        cards = [card for card, _radio in wizard.select_format_page._format_cards]
        assert "#172334" in cards[0].styleSheet()
        assert "#151B23" in cards[1].styleSheet()

        # Re-sending StyleChange/PaletteChange must not recurse or crash.
        QtCore.QCoreApplication.sendEvent(
            cards[0], QtCore.QEvent(QtCore.QEvent.StyleChange)
        )
        QtCore.QCoreApplication.sendEvent(
            cards[0], QtCore.QEvent(QtCore.QEvent.PaletteChange)
        )

        # Clicking another format card updates selection styling cleanly under dark theme.
        cards[1].clicked.emit()
        app.processEvents()
        assert "#151B23" in cards[0].styleSheet()
        assert "#172334" in cards[1].styleSheet()

        # Live theme transitions while open must update card styling without crashing
        # when QApplication switches style/stylesheet underneath QWizard + QTableWidget.
        apply_theme(app, "light", refresh=True)
        app.processEvents()
        assert "#FFFFFF" in cards[0].styleSheet()
        assert "#EFF6FF" in cards[1].styleSheet()

        apply_theme(app, "modern", refresh=True)
        app.processEvents()
        assert "#151B23" in cards[0].styleSheet()
        assert "#172334" in cards[1].styleSheet()

        # In system theme, switching page palette dark -> light must not get stuck on
        # the card's previously applied dark stylesheet background.
        apply_theme(app, "", refresh=True)
        dark_pal = QtGui.QPalette()
        dark_pal.setColor(QtGui.QPalette.Window, QtGui.QColor("#121418"))
        wizard.select_format_page.setPalette(dark_pal)
        app.processEvents()
        assert "#151B23" in cards[0].styleSheet()
        assert "#172334" in cards[1].styleSheet()

        light_pal = QtGui.QPalette()
        light_pal.setColor(QtGui.QPalette.Window, QtGui.QColor("#ffffff"))
        wizard.select_format_page.setPalette(light_pal)
        app.processEvents()
        assert "#FFFFFF" in cards[0].styleSheet()
        assert "#EFF6FF" in cards[1].styleSheet()
    finally:
        if wizard is not None:
            wizard.close()
        apply_theme(app, previous_theme, refresh=False)
