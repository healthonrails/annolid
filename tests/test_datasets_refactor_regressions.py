"""Regression tests covering dataset review, security, correctness, and optimization fixes."""

from __future__ import annotations

import asyncio
import json
import math
import os
import pickle
from pathlib import Path

import numpy as np
from PIL import Image
import pytest


def _write_png(
    path: Path,
    size: tuple[int, int] = (40, 30),
    color: tuple[int, int, int] = (10, 20, 30),
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path, format="PNG")
    return path


def _write_labelme(
    root: Path,
    stem: str,
    *,
    shapes: list[dict] | None = None,
    size: tuple[int, int] = (40, 30),
    flags: dict | None = None,
) -> tuple[Path, Path]:
    img = _write_png(root / f"{stem}.png", size=size)
    payload = {
        "version": "5.5.0",
        "flags": dict(flags or {}),
        "shapes": list(shapes)
        if shapes is not None
        else [
            {
                "label": "mouse",
                "shape_type": "polygon",
                "points": [[4, 4], [20, 4], [20, 20], [4, 20]],
                "group_id": 1,
            }
        ],
        "imagePath": img.name,
        "imageData": None,
        "imageHeight": size[1],
        "imageWidth": size[0],
    }
    js = root / f"{stem}.json"
    js.write_text(json.dumps(payload), encoding="utf-8")
    return js, img


def _ensure_qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("ANNOLID_DISABLE_BOT_AUTOSTART", "1")
    from qtpy import QtWidgets

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


# ---------------------------------------------------------------------------
# 1. Shared _utils, EXIF probing, balanced group split, path sanitization
# ---------------------------------------------------------------------------


def test_shared_dataset_utils_exif_size_group_split_and_path_guards(
    tmp_path: Path,
) -> None:
    from annolid.datasets._utils import (
        balanced_group_split_keys,
        probe_image_size,
        sanitize_filename_component,
        validate_relative_path,
    )

    # EXIF orientation 6 (90 deg rotation) swaps (60, 40) -> (40, 60)
    jpg_path = tmp_path / "rotated.jpg"
    im = Image.new("RGB", (60, 40), color=(255, 0, 0))
    exif = im.getexif()
    exif[274] = 6  # Orientation = Rotate 90 CW
    im.save(jpg_path, format="JPEG", exif=exif.tobytes())
    assert probe_image_size(jpg_path) == (40, 60)

    # Balanced group split never inverts train/val or empties train
    counts = {"g0": 50, "g1": 10, "g2": 10, "g3": 10, "g4": 10, "g5": 10}
    train_g, val_g, test_g = balanced_group_split_keys(counts, val_size=0.2, seed=0)
    assert train_g and val_g and not test_g
    assert set(train_g).isdisjoint(set(val_g))
    assert set(train_g) | set(val_g) == set(counts.keys())
    train_total = sum(counts[k] for k in train_g)
    val_total = sum(counts[k] for k in val_g)
    assert train_total > val_total

    # Path validation & filename sanitization
    with pytest.raises(ValueError):
        validate_relative_path("../escape.jsonl")
    with pytest.raises(ValueError):
        validate_relative_path("C:\\evil\\file.jsonl")
    assert sanitize_filename_component("../../bad/clip (1)") == "bad_clip_1"


# ---------------------------------------------------------------------------
# 2. DLC HDF5 safe h5py reader (no pd.read_hdf pickle deserialization)
# ---------------------------------------------------------------------------


def test_dlc_read_hdf5_uses_safe_h5py_without_pd_read_hdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h5py = pytest.importorskip("h5py")
    import pandas as pd

    from annolid.annotation.pose_interop.deeplabcut import read_dlc_raw_dataframe

    h5_path = tmp_path / "safe_dlc.h5"
    str_dt = h5py.string_dtype(encoding="utf-8")
    with h5py.File(h5_path, "w") as hf:
        grp = hf.create_group("df_with_missing")
        grp.attrs["pandas_type"] = "frame"
        grp.attrs["pandas_version"] = "0.15.2"
        grp.attrs["axis0_nlevels"] = 3
        grp.create_dataset(
            "axis0_level0", data=np.array(["annolid"], dtype=object), dtype=str_dt
        )
        grp.create_dataset(
            "axis0_level1", data=np.array(["nose"], dtype=object), dtype=str_dt
        )
        grp.create_dataset(
            "axis0_level2",
            data=np.array(["x", "y", "likelihood"], dtype=object),
            dtype=str_dt,
        )
        grp.create_dataset("axis0_label0", data=np.array([0, 0, 0], dtype=np.int8))
        grp.create_dataset("axis0_label1", data=np.array([0, 0, 0], dtype=np.int8))
        grp.create_dataset("axis0_label2", data=np.array([0, 1, 2], dtype=np.int8))
        grp.create_dataset("axis1", data=np.array([0, 1], dtype=np.int64))
        grp.attrs["block0_items_nlevels"] = 3
        grp.create_dataset(
            "block0_items_level0",
            data=np.array(["annolid"], dtype=object),
            dtype=str_dt,
        )
        grp.create_dataset(
            "block0_items_level1", data=np.array(["nose"], dtype=object), dtype=str_dt
        )
        grp.create_dataset(
            "block0_items_level2",
            data=np.array(["x", "y", "likelihood"], dtype=object),
            dtype=str_dt,
        )
        grp.create_dataset(
            "block0_items_label0", data=np.array([0, 0, 0], dtype=np.int8)
        )
        grp.create_dataset(
            "block0_items_label1", data=np.array([0, 0, 0], dtype=np.int8)
        )
        grp.create_dataset(
            "block0_items_label2", data=np.array([0, 1, 2], dtype=np.int8)
        )
        grp.create_dataset(
            "block0_values",
            data=np.array([[10.5, 20.5, 0.99], [15.0, 25.0, 0.95]], dtype=np.float64),
        )

    def _forbid_read_hdf(*_a, **_kw):
        raise AssertionError("pd.read_hdf must NOT be invoked on untrusted .h5 files")

    monkeypatch.setattr(pd, "read_hdf", _forbid_read_hdf)
    df = read_dlc_raw_dataframe(h5_path)
    assert df.shape == (2, 3)
    assert float(df.iloc[0, 0]) == pytest.approx(10.5)
    assert float(df.iloc[1, 2]) == pytest.approx(0.95)


# ---------------------------------------------------------------------------
# 3. LabelMe collection split inference & stats cache / clamping
# ---------------------------------------------------------------------------


def test_labelme_collection_multi_root_split_and_stats_clamping(
    tmp_path: Path,
) -> None:
    from annolid.datasets.label_index_stats import build_stats_from_label_index
    from annolid.datasets.labelme_collection import (
        index_labelme_dataset,
        infer_split_pairs_from_sources,
    )

    # Single folder named test_experiment must NOT falsely trigger pre-split test-only mode
    single = tmp_path / "test_experiment"
    p0 = _write_labelme(single, "f0")
    p1 = _write_labelme(single, "f1")
    assert infer_split_pairs_from_sources([p0, p1], sources=[single]) is None

    # Explicit multi-root sources=[data/train, data/val] SHOULD infer splits cleanly
    tr_dir = tmp_path / "data" / "train"
    va_dir = tmp_path / "data" / "val"
    tr_pair = _write_labelme(tr_dir, "f0")
    va_pair = _write_labelme(va_dir, "f1")
    inferred = infer_split_pairs_from_sources(
        [tr_pair, va_pair], sources=[tr_dir, va_dir]
    )
    assert inferred is not None
    assert len(inferred["train"]) == 1
    assert len(inferred["val"]) == 1

    # Persisted negative_frame & label_counts + coverage <= 100%
    idx_dir = tmp_path / "idx_ds"
    _write_labelme(idx_dir, "pos0")
    _write_labelme(idx_dir, "neg0", shapes=[], flags={"negative_frame": True})
    idx_file = idx_dir / "index.jsonl"
    index_labelme_dataset([idx_dir], index_file=idx_file, recursive=False)
    recs = [
        json.loads(line)
        for line in idx_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(recs) == 2
    assert any(r.get("negative_frame") is True for r in recs)
    assert any(r.get("label_counts", {}).get("mouse") == 1 for r in recs)

    stats = build_stats_from_label_index(index_file=idx_file, project_root=idx_dir)
    assert float(stats["coverage_percent"]) <= 100.0
    assert ["mouse", 1] in stats["top_labels"]
    assert int(stats["negative_files"]) == 1


# ---------------------------------------------------------------------------
# 4. Dataset split multi-camera preservation & audit leakage/symlink checks
# ---------------------------------------------------------------------------


def test_dataset_split_preserves_multicamera_frames_and_ndjson(
    tmp_path: Path,
) -> None:
    from annolid.services.dataset_split import split_dataset_by_group
    from annolid.utils.annotation_store import AnnotationStore

    src = tmp_path / "multicam"
    _write_labelme(src / "session1" / "camA", "0001")
    _write_labelme(src / "session1" / "camB", "0001")
    # Also add an AnnotationStore-only frame in session2
    s2 = src / "session2"
    img_s2 = _write_png(s2 / "session2_000000005.png")
    store = AnnotationStore(s2 / "session2_annotations.ndjson")
    store.put_frame(
        5,
        {
            "frame": 5,
            "imagePath": img_s2.name,
            "imageHeight": 30,
            "imageWidth": 40,
            "shapes": [
                {
                    "label": "mouse",
                    "shape_type": "polygon",
                    "points": [[2, 2], [10, 2], [10, 10], [2, 10]],
                }
            ],
        },
    )

    out = tmp_path / "split_out"
    res = split_dataset_by_group(
        src,
        out,
        val_ratio=0.5,
        test_ratio=0.0,
        link_mode="copy",
        seed=0,
    )
    assert res.total_images == 3
    exported_jsons = [p for p in out.rglob("*.json") if p.name != "split_manifest.json"]
    assert len(exported_jsons) == 3
    # Verify the NDJSON-exported JSON has valid LabelMe top-level structure
    ndjson_exports = [p for p in exported_jsons if "000000005" in p.name]
    assert len(ndjson_exports) == 1
    payload = json.loads(ndjson_exports[0].read_text(encoding="utf-8"))
    assert "shapes" in payload and "version" in payload and "imagePath" in payload


def test_dataset_audit_detects_nested_split_leakage_and_duplicate_coco_ids(
    tmp_path: Path,
) -> None:
    from annolid.services.dataset_audit import audit_dataset_for_training

    # 1. Nested YOLO split leakage (images/train/session1/f0.png vs images/val/session1/f1.png)
    yolo = tmp_path / "yolo_leak"
    _write_png(yolo / "images" / "train" / "session1" / "f0.png")
    _write_png(yolo / "images" / "val" / "session1" / "f1.png")
    (yolo / "labels" / "train" / "session1").mkdir(parents=True)
    (yolo / "labels" / "val" / "session1").mkdir(parents=True)
    (yolo / "labels" / "train" / "session1" / "f0.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )
    (yolo / "labels" / "val" / "session1" / "f1.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )
    (yolo / "data.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: mouse\n",
        encoding="utf-8",
    )
    audit_res = audit_dataset_for_training(yolo)
    assert audit_res is not None
    _summary, issues = audit_res
    leak_codes = [str(issue.get("code", "")) for issue in issues]
    assert any("leak" in code for code in leak_codes)

    # 2. Duplicate COCO image_id warning
    coco = tmp_path / "coco_dup"
    _write_png(coco / "a.png")
    _write_png(coco / "b.png")
    (coco / "annotations.json").write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "a.png", "width": 40, "height": 30},
                    {"id": 1, "file_name": "b.png", "width": 40, "height": 30},
                ],
                "categories": [{"id": 1, "name": "mouse"}],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 5, 5]}
                ],
            }
        ),
        encoding="utf-8",
    )
    coco_res = audit_dataset_for_training(coco)
    assert coco_res is not None
    _coco_summary, coco_issues = coco_res
    assert any("duplicate" in str(issue.get("code", "")) for issue in coco_issues)


# ---------------------------------------------------------------------------
# 5. yolo/dataset_prep absolute glob & DINO-KPSeg cache/pickle/flip fixes
# ---------------------------------------------------------------------------


def test_yolo_count_dataset_images_handles_absolute_glob_and_single_file(
    tmp_path: Path,
) -> None:
    from annolid.yolo.dataset_prep import count_dataset_images

    img1 = _write_png(tmp_path / "frame1.png")
    _write_png(tmp_path / "frame2.png")
    (tmp_path / "notes.txt").write_text("not an image", encoding="utf-8")

    # Absolute glob pattern (previously raised NotImplementedError on Python 3.14)
    assert count_dataset_images(str(tmp_path / "*.png"), root_dir=tmp_path) == 2
    assert count_dataset_images(str(img1), root_dir=tmp_path) == 1


def test_dino_kpseg_pad_collate_picklable_and_flip_idx_none_safe() -> None:
    from functools import partial

    from annolid.segmentation.dino_kpseg.augmentations import (
        DinoKPSEGAugmentConfig,
        _apply_pose_augmentations,
    )
    from annolid.segmentation.dino_kpseg.data_setup import pad_collate

    # Partial pad_collate must be picklable for spawn DataLoader workers
    fn = partial(pad_collate, pad_value=0.0)
    assert pickle.loads(pickle.dumps(fn)).keywords == {"pad_value": 0.0}

    # flip_idx=None must safely skip horizontal flipping even with hflip_prob=1.0
    cfg = DinoKPSEGAugmentConfig(
        enabled=True,
        hflip_prob=1.0,
        degrees=0.0,
        scale=0.0,
        translate=0.0,
        brightness=0.0,
        contrast=0.0,
        saturation=0.0,
    )
    img = Image.new("RGB", (32, 32), color=(50, 60, 70))
    pts = np.array([[5.0, 10.0, 2.0]], dtype=np.float32)
    _out_img, out_insts = _apply_pose_augmentations(
        img,
        [pts],
        cfg=cfg,
        flip_idx=None,
        rng=np.random.default_rng(0),
    )
    assert float(out_insts[0][0, 0]) == pytest.approx(5.0)
    assert float(out_insts[0][0, 1]) == pytest.approx(10.0)


# ---------------------------------------------------------------------------
# 6. FastPose dataset underscored anatomical keypoints & group splitting
# ---------------------------------------------------------------------------


def test_pose_dataset_preserves_underscored_keypoints_and_group_splits(
    tmp_path: Path,
) -> None:
    from annolid.pose.dataset import (
        PoseSample,
        _parse_point_shapes_record,
        split_pose_samples,
    )

    rec = {
        "shapes": [
            {
                "label": "left_ear",
                "shape_type": "point",
                "points": [[10.0, 12.0]],
                "group_id": 1,
            },
            {
                "label": "right_hip",
                "shape_type": "point",
                "points": [[20.0, 18.0]],
                "group_id": 1,
            },
            {
                "label": "tail_base",
                "shape_type": "point",
                "points": [[28.0, 22.0]],
                "group_id": 1,
            },
        ]
    }
    instances, discovered = _parse_point_shapes_record(rec)
    assert discovered == ["left_ear", "right_hip", "tail_base"]
    assert len(instances) == 1
    assert set(instances[0].keypoints.keys()) == {"left_ear", "right_hip", "tail_base"}

    samples = []
    for sess in ("sessA", "sessB", "sessC"):
        for idx in range(3):
            img_p = _write_png(tmp_path / sess / f"frame_{idx:03d}.png")
            samples.append(
                PoseSample(
                    image_path=img_p,
                    frame_index=idx,
                    keypoints_xyv=np.array([[[10.0, 12.0, 2.0]]], dtype=np.float32),
                    source_group=sess,
                )
            )
    train_s, val_s = split_pose_samples(samples, val_fraction=0.34, seed=0)
    train_groups = {s.source_group for s in train_s}
    val_groups = {s.source_group for s in val_s}
    assert train_groups and val_groups
    assert train_groups.isdisjoint(val_groups)


# ---------------------------------------------------------------------------
# 7. Converters: sanitize strict equality, negative_frames, labelme2coco,
#    coco2yolo, mot2coco, davis_dataset_converter, polygon_utils/features,
#    labelme2binarymasks
# ---------------------------------------------------------------------------


def test_sanitize_labelme_strict_bool_vs_int_and_negative_frames(
    tmp_path: Path,
) -> None:
    from annolid.annotation.negative_frames import (
        is_labeled_frame_payload,
        is_negative_frame_payload,
    )
    from annolid.annotation.sanitize_labelme_json import sanitize_path
    from annolid.postprocessing.zone_schema import build_zone_shape

    # flags={negative_frame: 0, custom_bool: 1} must be detected as changed when
    # sanitized to bool False/True (0 == False and 1 == True in Python, so strict
    # type comparison is required!).
    js = tmp_path / "bool_flag.json"
    js.write_text(
        json.dumps(
            {
                "version": "5.5.0",
                "flags": {"negative_frame": 0, "custom_bool": 1},
                "shapes": [
                    {
                        "label": "mouse",
                        "shape_type": "point",
                        "points": [[5, 5]],
                        "group_id": 1,
                        "flags": {"kp_visible": True},
                    }
                ],
                "imagePath": "x.png",
            }
        ),
        encoding="utf-8",
    )
    changed_count = sanitize_path(js, recursive=False)
    assert changed_count == 1
    cleaned = json.loads(js.read_text(encoding="utf-8"))
    assert cleaned["flags"]["negative_frame"] is False
    assert type(cleaned["flags"]["negative_frame"]) is bool
    assert cleaned["flags"]["custom_bool"] is True
    assert type(cleaned["flags"]["custom_bool"]) is bool

    # Zone-only frame is NOT a labeled frame; NaN negative_frame flag is False
    zone_only = {"shapes": [build_zone_shape("arena", [[0, 0], [10, 0], [10, 10]])]}
    assert is_labeled_frame_payload(zone_only) is False
    assert (
        is_negative_frame_payload({"flags": {"negative_frame": float("nan")}}) is False
    )


def test_labelme2coco_merges_single_ungrouped_poly_with_keypoints_and_guards_overlap(
    tmp_path: Path,
) -> None:
    pytest.importorskip("pycocotools.mask")
    from annolid.annotation import labelme2coco

    src = tmp_path / "lm_src"
    _write_labelme(
        src,
        "f0",
        shapes=[
            {
                "label": "mouse",
                "shape_type": "polygon",
                "points": [[5, 5], [30, 5], [30, 25], [5, 25]],
                "group_id": None,
            },
            {
                "label": "nose",
                "shape_type": "point",
                "points": [[12, 10]],
                "group_id": None,
            },
            {
                "label": "tail",
                "shape_type": "point",
                "points": [[25, 20]],
                "group_id": None,
            },
        ],
    )
    with pytest.raises(ValueError, match="Refusing to write COCO output"):
        list(labelme2coco.convert(str(src), str(src), labels_file=None))

    out = tmp_path / "coco_out"
    list(
        labelme2coco.convert(
            str(src),
            str(out),
            labels_file=None,
            train_valid_split=1.0,
            output_mode="keypoints",
        )
    )
    train = json.loads((out / "train" / "annotations.json").read_text(encoding="utf-8"))
    # Single ungrouped polygon + ungrouped keypoints merged into 1 annotation!
    assert len(train["annotations"]) == 1
    assert train["annotations"][0]["num_keypoints"] == 2
    assert train["annotations"][0]["area"] > 0

    # Also test group_by_source=True across 2 video folders
    grp_src = tmp_path / "lm_grp"
    for sess in ("vidA", "vidB"):
        for i in range(2):
            _write_labelme(grp_src / sess, f"{sess}_{i:04d}")
    grp_out = tmp_path / "coco_grp_out"
    list(
        labelme2coco.convert(
            str(grp_src),
            str(grp_out),
            labels_file=None,
            train_valid_split=0.5,
            recursive=True,
            group_by_source=True,
            seed=0,
        )
    )
    tr_imgs = {
        img["file_name"].split("/")[-1].split("__")[0]
        for img in json.loads(
            (grp_out / "train" / "annotations.json").read_text(encoding="utf-8")
        )["images"]
    }
    va_imgs = {
        img["file_name"].split("/")[-1].split("__")[0]
        for img in json.loads(
            (grp_out / "valid" / "annotations.json").read_text(encoding="utf-8")
        )["images"]
    }
    assert tr_imgs and va_imgs
    assert tr_imgs.isdisjoint(va_imgs)


def test_coco2yolo_validates_before_deleting_and_supports_dict_names(
    tmp_path: Path,
) -> None:
    from annolid.annotation.coco2yolo import create_dataset

    out = tmp_path / "yolo_existing"
    sentinel_dir = out / "train" / "images"
    sentinel_dir.mkdir(parents=True)
    sentinel_file = sentinel_dir / "keep_me.png"
    sentinel_file.write_bytes(b"existing")
    (out / "data.yaml").write_text(
        "path: .\nnames:\n  0: rat\n  1: mouse\n", encoding="utf-8"
    )

    # Corrupt JSON must raise BEFORE wiping existing split directory
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        create_dataset(str(bad_json), str(out), dataset_type="train")
    assert sentinel_file.is_file()

    # Dict-format existing names preserves class index alignment (mouse stays class 1)
    src = tmp_path / "coco_src"
    _write_png(src / "img0.png", size=(40, 30))
    good_json = src / "ann.json"
    good_json.write_text(
        json.dumps(
            {
                "images": [
                    {"id": "1", "file_name": "img0.png", "width": 40, "height": 30}
                ],
                "categories": [{"id": 7, "name": "mouse"}],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 7, "bbox": [5, 5, 10, 10]}
                ],
            }
        ),
        encoding="utf-8",
    )
    names = create_dataset(str(good_json), str(out), dataset_type="train")
    assert names == ["rat", "mouse"]
    lbl = (out / "train" / "labels" / "img0.txt").read_text(encoding="utf-8").strip()
    assert lbl.startswith("1 ")


def test_mot2coco_headerless_row0_conf0_numeric_sort_and_image_probe(
    tmp_path: Path,
) -> None:
    from annolid.annotation.mot2coco import mot_to_coco

    img_dir = tmp_path / "img1"
    _write_png(img_dir / "000002.png", size=(80, 60))
    _write_png(img_dir / "000010.png", size=(80, 60))
    mot = tmp_path / "gt.txt"
    # Headerless MOT-17 with frame 10 before frame 2, plus a conf=0 ignore row
    mot.write_text(
        "10,7,5,6,20,15,1,1,1\n2,3,1,2,10,12,1,1,1\n2,9,1,2,10,12,0,1,1\n",
        encoding="utf-8",
    )
    coco = mot_to_coco(mot, img_dir)
    assert [img["file_name"] for img in coco["images"]] == [
        "000002.png",
        "000010.png",
    ]
    assert coco["images"][0]["width"] == 80
    assert coco["images"][0]["height"] == 60
    # Row 0 preserved and conf=0 row excluded -> 2 annotations with track_id
    assert len(coco["annotations"]) == 2
    assert {a["track_id"] for a in coco["annotations"]} == {3, 7}


def test_davis_converter_handles_jpg_glob_metachars_single_video_and_overlap_guard(
    tmp_path: Path,
) -> None:
    from annolid.annotation.davis_dataset_converter import convert_to_davis_format

    in_dir = tmp_path / "input"
    clip_dir = in_dir / "clip[1]"
    clip_dir.mkdir(parents=True)
    Image.new("RGB", (32, 24), (120, 80, 40)).save(
        clip_dir / "clip_00001.jpg", format="JPEG"
    )
    Image.new("L", (32, 24), 1).save(clip_dir / "clip_00001_mask.png", format="PNG")

    # Overlapping output inside input must be refused
    with pytest.raises(ValueError, match="overlapping"):
        convert_to_davis_format(str(in_dir), str(in_dir / "DAVIS_out"))

    out_dir = tmp_path / "davis_out"
    convert_to_davis_format(str(in_dir), str(out_dir), trainval_ratio=0.8, seed=0)
    # Single video with trainval_ratio=0.8 must stay in trainval (not empty trainval!)
    assert (
        out_dir
        / "DAVIS"
        / "2017"
        / "trainval"
        / "JPEGImages"
        / "24p"
        / "clip_1"
        / "00001.jpg"
    ).is_file()


def test_polygon_utils_features_and_binary_masks_edge_cases(tmp_path: Path) -> None:
    from annolid.annotation.labelme2binarymasks import LabelMeProcessor
    from annolid.datasets.polygon_features import create_dataset as create_poly_features
    from annolid.datasets.polygon_utils import resample_polygon
    from annolid.postprocessing.zone_schema import build_zone_shape

    # Resample empty polygon must not produce aliased row objects
    empty_pts = resample_polygon([], num_points=4, fill_value=0.0)
    empty_pts[0][0] = 99.0
    assert empty_pts[1][0] == 0.0

    # Missing animal in frame 1 must emit NaN distance instead of phantom (0, 0) jump
    poly_root = tmp_path / "poly_feat_root"
    vid_dir = poly_root / "clip1"
    vid_dir.mkdir(parents=True)
    (vid_dir / "clip1_000000000.json").write_text(
        json.dumps(
            {
                "imageHeight": 100,
                "imageWidth": 100,
                "flags": {"sniffing": True},
                "shapes": [
                    {
                        "label": "a",
                        "shape_type": "polygon",
                        "points": [[10, 10], [20, 10], [20, 20], [10, 20]],
                    },
                    {
                        "label": "b",
                        "shape_type": "polygon",
                        "points": [[50, 10], [60, 10], [60, 20], [50, 20]],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (vid_dir / "clip1_000000001.json").write_text(
        json.dumps(
            {
                "imageHeight": 100,
                "imageWidth": 100,
                "flags": {"sniffing": True},
                "shapes": [
                    {
                        "label": "a",
                        "shape_type": "polygon",
                        "points": [[12, 10], [22, 10], [22, 20], [12, 20]],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    feats = create_poly_features(poly_root, num_points=4)
    assert len(feats) == 2
    dist_col = [c for c in feats.columns if "distance" in c][0]
    assert math.isnan(float(feats[dist_col].iloc[1]))

    # LabelMeProcessor skips zone shapes, defaults missing shape_type, guards NaN points
    js = tmp_path / "masks.json"
    js.write_text(
        json.dumps(
            {
                "imageHeight": 20,
                "imageWidth": 20,
                "shapes": [
                    build_zone_shape("arena", [[0, 0], [19, 0], [19, 19], [0, 19]]),
                    {
                        "label": "mouse",
                        "points": [[2, 2], [12, 2], [12, 12], [2, 12]],
                    },
                    {
                        "label": "bad_nan",
                        "shape_type": "polygon",
                        "points": [[float("nan"), 1], [5, 5], [1, 5]],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    proc = LabelMeProcessor(str(js))
    masks = proc.get_all_masks()
    assert [lbl for _m, lbl in masks] == ["mouse", "bad_nan"]
    assert int(masks[0][0].sum()) > 50
    assert int(masks[1][0].sum()) == 0


# ---------------------------------------------------------------------------
# 8. Agent tools allowed_read_roots-only enforcement & sandbox extract-frames
# ---------------------------------------------------------------------------


def test_agent_dataset_tools_enforce_read_roots_without_allowed_dir_and_sandbox_extract_frames(
    tmp_path: Path,
) -> None:
    from annolid.core.agent.tools.annolid_run import AnnolidRunTool
    from annolid.core.agent.tools.dataset import AnnolidDatasetInspectTool

    allowed_read = tmp_path / "readonly_data"
    outside = tmp_path / "outside_secret"
    allowed_read.mkdir()
    outside.mkdir()
    secret_yaml = outside / "secret.yaml"
    secret_yaml.write_text("names: [secret]\n", encoding="utf-8")
    (allowed_read / "data.yaml").symlink_to(secret_yaml)

    # Even with allowed_dir=None, allowed_read_roots must block symlink escapes!
    inspect_tool = AnnolidDatasetInspectTool(
        allowed_dir=None,
        allowed_read_roots=[allowed_read],
    )
    resp = json.loads(
        asyncio.run(inspect_tool.execute(dataset_folder=str(allowed_read)))
    )
    assert resp["ok"] is False
    assert "outside allowed roots" in resp["error"]

    # AnnolidRunTool must block extract-frames without -o writing into read-only root
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    ro_video = allowed_read / "clip.mp4"
    ro_video.write_bytes(b"fake")
    run_tool = AnnolidRunTool(
        allowed_dir=workspace,
        allowed_read_roots=[allowed_read],
    )
    with pytest.raises(PermissionError):
        run_tool._validate_argv_paths(
            ["extract-frames", str(ro_video)],
            working_dir=workspace,
            allow_mutation=True,
        )
    # With explicit -o inside workspace, it passes validation
    run_tool._validate_argv_paths(
        ["extract-frames", str(ro_video), "-o", str(workspace / "frames")],
        working_dir=workspace,
        allow_mutation=True,
    )
    # --annotation-dir outside allowed_read_roots is blocked
    with pytest.raises(PermissionError):
        run_tool._validate_argv_paths(
            [
                "extract-frames",
                str(ro_video),
                "-o",
                str(workspace / "frames"),
                "--annotation-dir",
                str(outside),
            ],
            working_dir=workspace,
            allow_mutation=True,
        )


# ---------------------------------------------------------------------------
# 9. GUI dialogs stale auto-fill refresh, overlap guard & controller cleanup
# ---------------------------------------------------------------------------


def test_gui_dataset_dialogs_autofill_refresh_overlap_guard_and_controller_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qapp()
    from qtpy import QtWidgets

    from annolid.gui.controllers.export_workflow_controller import (
        ExportWorkflowController,
    )
    from annolid.gui.widgets.convert_coco2labelme_dialog import (
        ConvertCOCO2LabelMeDialog,
    )
    from annolid.gui.widgets.convert_coco_dialog import ConvertCOODialog

    dir_a = tmp_path / "proj_a"
    dir_b = tmp_path / "proj_b"
    _write_labelme(dir_a, "f0")
    _write_labelme(dir_b, "f0")
    (dir_a / "pose_schema.json").write_text(
        json.dumps({"keypoints": ["nose"], "edges": []}), encoding="utf-8"
    )

    coco_dlg = ConvertCOODialog(annotation_dir=str(dir_a))
    try:
        assert coco_dlg.out_dir_edit.text().endswith("proj_a_coco_dataset")
        assert coco_dlg.pose_schema_edit.text().endswith("pose_schema.json")
        # Switching to dir_b (without pose_schema.json) refreshes auto-filled paths!
        coco_dlg.anno_dir_edit.setText(str(dir_b))
        assert coco_dlg.out_dir_edit.text().endswith("proj_b_coco_dataset")
        assert coco_dlg.pose_schema_edit.text() == ""
        # Manual edit is preserved when switching back
        custom_out = str(tmp_path / "my_custom_out")
        coco_dlg.out_dir_edit.setText(custom_out)
        coco_dlg.anno_dir_edit.setText(str(dir_a))
        assert coco_dlg.out_dir_edit.text() == custom_out
    finally:
        coco_dlg.close()

    # ConvertCOCO2LabelMeDialog blocks output_dir == annotations_dir
    warnings: list[str] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda _p, title, text: warnings.append(f"{title}: {text}"),
    )
    c2l = ConvertCOCO2LabelMeDialog()
    try:
        c2l.annotations_edit.setText(str(dir_a))
        c2l.output_edit.setText(str(dir_a))
        c2l._accept()
        assert warnings and "same as or a parent" in warnings[-1]
        assert c2l.config is None
    finally:
        c2l.close()

    # ExportWorkflowController.cleanup() handles dummy active workers cleanly
    class _DummyWorker:
        def __init__(self):
            self.cancelled = False

        def cancel(self):
            self.cancelled = True

    class _DummyBridge:
        def __init__(self):
            self.deactivated = False

        def deactivate(self):
            self.deactivated = True

    win = QtWidgets.QMainWindow()
    try:
        ctrl = ExportWorkflowController(win)
        w = _DummyWorker()
        b = _DummyBridge()
        win._qc_export_worker = w
        win._qc_export_bridge = b
        win._qc_export_thread = None
        ctrl.cleanup()
        assert w.cancelled is True
        assert b.deactivated is True
        assert win._qc_export_worker is None
        assert win._qc_export_bridge is None
    finally:
        win.close()


def test_gui_interactive_debounce_recursive_coco_mode_and_cancel_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qapp()
    import base64
    import io
    import threading

    from qtpy import QtWidgets

    from annolid.annotation import labelme2coco
    from annolid.gui.widgets.convert_coco_dialog import ConvertCOODialog
    from annolid.gui.widgets.convert_labelme2csv_dialog import LabelmeJsonToCsvDialog
    from annolid.gui.widgets.convert_labelme2yolo import (
        YOLOConverterWidget,
        YOLOConverterWorker,
    )
    from annolid.gui.widgets.dataset_wizard import DatasetExportWizard, ExportWorker
    from annolid.utils.annotation_store import AnnotationStore

    # 1. DatasetExportWizard focus-debounced typing + editingFinished flush (no redundant rescan)
    src = tmp_path / "wiz_src"
    _write_labelme(src, "f0")
    _write_labelme(src, "f1", shapes=[])
    (src / "pose_schema.json").write_text(
        json.dumps({"keypoints": ["nose"], "edges": []}), encoding="utf-8"
    )

    wiz = DatasetExportWizard()
    try:
        page1 = wiz.select_annotations_page
        scan_calls: list[str] = []
        orig_scan = page1._scan_annotations

        def _spy_scan() -> None:
            scan_calls.append(page1.source_edit.text())
            orig_scan()

        monkeypatch.setattr(page1, "_scan_annotations", _spy_scan)
        monkeypatch.setattr(page1.source_edit, "hasFocus", lambda: True)

        page1.source_edit.setText(str(src))
        assert page1._scan_debounce_timer.isActive() is True
        assert scan_calls == []  # Debounced while user is focused & typing

        # editingFinished flushes immediately once
        page1._flush_debounced_scan()
        assert page1._scan_debounce_timer.isActive() is False
        assert len(scan_calls) == 1
        # Empty non-negative frame f1 is NOT counted as a valid labeled pair
        assert page1.get_annotation_count() == 1

        # Subsequent focus-out without pending edit must NOT trigger another full scan
        page1._flush_debounced_scan()
        assert len(scan_calls) == 1

        # Explicit COCO mode="segmentation" overrides auto-detected pose_schema.json!
        page3 = wiz.configure_split_page
        page3.initializePage()
        assert page3.pose_schema_edit.text().endswith("pose_schema.json")
        seg_idx = page3.coco_mode_combo.findData("segmentation")
        assert seg_idx >= 0
        page3.coco_mode_combo.setCurrentIndex(seg_idx)
        page3.include_empty_check.setChecked(True)
        cfg = page3.get_config()
        assert cfg["output_mode"] == "segmentation"
        assert cfg["include_empty"] is True
    finally:
        wiz.close()

    # Verify ExportWorker._export_coco honors output_mode="segmentation" + include_empty=True
    seen_coco_kwargs: dict[str, object] = {}

    def _fake_coco_convert(*args, **kwargs):
        seen_coco_kwargs.update(kwargs)
        out_p = Path(
            kwargs.get("output_annotated_dir")
            if "output_annotated_dir" in kwargs
            else args[1]
        )
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "annotations_train.json").write_text("{}", encoding="utf-8")
        yield 100, str(src / "f0.json")

    monkeypatch.setattr(labelme2coco, "convert", _fake_coco_convert)
    worker = ExportWorker(
        src,
        True,
        "coco",
        {
            "train_split": 0.8,
            "val_split": 0.2,
            "test_split": 0.0,
            "output_dir": str(tmp_path / "coco_override_out"),
            "pose_schema": str(src / "pose_schema.json"),
            "output_mode": "segmentation",
            "include_empty": True,
            "group_by_source": True,
            "seed": 7,
        },
    )
    finished: list[tuple[bool, str]] = []
    worker.export_finished.connect(lambda ok, msg: finished.append((ok, msg)))
    worker.run()
    assert finished and finished[-1][0] is True
    assert seen_coco_kwargs["output_mode"] == "segmentation"
    assert seen_coco_kwargs["include_empty"] is True
    assert seen_coco_kwargs["group_by_source"] is True
    assert seen_coco_kwargs["seed"] == 7

    # 2. ConvertCOODialog recursive dual-storage deduplicates same-dir imageData frames
    #    without colliding across subdirectories
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (10, 20, 30)).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    rec_root = tmp_path / "rec_coco"
    for sub in ("subA", "subB"):
        sub_dir = rec_root / sub
        sub_dir.mkdir(parents=True)
        (sub_dir / f"{sub}_000000000.json").write_text(
            json.dumps(
                {
                    "version": "5.5.0",
                    "imagePath": "missing_on_disk.png",
                    "imageData": b64,
                    "imageHeight": 16,
                    "imageWidth": 16,
                    "shapes": [
                        {
                            "label": "mouse",
                            "shape_type": "polygon",
                            "points": [[1, 1], [10, 1], [10, 10], [1, 10]],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        st = AnnotationStore(sub_dir / f"{sub}_annotations.ndjson")
        # Frame 0 duplicates disk JSON (must be deduplicated); frame 1 is store-only
        for fno in (0, 1):
            st.put_frame(
                fno,
                {
                    "frame": fno,
                    "imagePath": f"missing_{fno}.png",
                    "imageData": b64,
                    "imageHeight": 16,
                    "imageWidth": 16,
                    "shapes": [
                        {
                            "label": "mouse",
                            "shape_type": "polygon",
                            "points": [[1, 1], [10, 1], [10, 10], [1, 10]],
                        }
                    ],
                },
            )

    coco_dlg = ConvertCOODialog(annotation_dir=str(rec_root))
    try:
        coco_dlg.recursive_check.setChecked(True)
        total_json, valid_pairs, valid_store, ndjson_n = coco_dlg._get_cached_counts(
            rec_root
        )
        assert (total_json, valid_pairs, valid_store, ndjson_n) == (2, 2, 2, 2)
    finally:
        coco_dlg.close()

    # 3. YOLOConverterWidget: non-cancelled error containing "cancelled" still shows error
    criticals: list[str] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "critical",
        lambda _p, title, text: criticals.append(f"{title}: {text}"),
    )
    yolo_dlg = YOLOConverterWidget()
    try:
        fake_w = YOLOConverterWorker(str(src), 0.1, 0.1)
        fake_w.was_cancelled = False
        yolo_dlg.worker = fake_w
        yolo_dlg._on_conversion_done(False, "upstream request cancelled by server")
        assert criticals and "upstream request cancelled by server" in criticals[-1]

        # Switching JSON folder clears stale auto-detected pose_schema_input
        no_pose_dir = tmp_path / "no_pose"
        no_pose_dir.mkdir()
        yolo_dlg.json_dir_input.setText(str(src))
        yolo_dlg._auto_detect_pose_schema()
        assert yolo_dlg.pose_schema_input.text().endswith("pose_schema.json")
        yolo_dlg.json_dir_input.setText(str(no_pose_dir))
        yolo_dlg._auto_detect_pose_schema()
        assert yolo_dlg.pose_schema_input.text() == ""
    finally:
        yolo_dlg.close()

    # 4. LabelmeJsonToCsvDialog: select_folder refreshes auto-zone & reject() sets stop_event
    csv_a = tmp_path / "csv_a"
    csv_b = tmp_path / "csv_b"
    csv_a.mkdir()
    csv_b.mkdir()
    zone_a = tmp_path / "csv_a_zones.json"
    zone_a.write_text(json.dumps({"shapes": []}), encoding="utf-8")

    picked = iter([str(csv_a), str(csv_b)])
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getExistingDirectory",
        lambda *a, **k: next(picked),
    )
    csv_dlg = LabelmeJsonToCsvDialog()
    try:
        csv_dlg.select_folder()
        assert csv_dlg.zone_file_path_edit.text() == str(zone_a)
        csv_dlg.select_folder()
        assert csv_dlg.zone_file_path_edit.text() == ""

        ev = threading.Event()
        csv_dlg._stop_event = ev
        csv_dlg.reject()
        assert ev.is_set() is True
    finally:
        csv_dlg.close()


def test_yolo_training_manager_reprepares_coco_on_task_switch_and_cleans_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qapp()
    from qtpy import QtWidgets

    from annolid.gui.yolo_training_manager import YOLOTrainingManager

    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError(f"Unexpected warning: {a}")
        ),
    )
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "critical",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError(f"Unexpected critical: {a}")
        ),
    )

    coco_root = tmp_path / "coco_seg_detect"
    img_dir = coco_root / "images"
    ann_dir = coco_root / "annotations"
    _write_png(img_dir / "t0.png", size=(32, 24))
    _write_png(img_dir / "v0.png", size=(32, 24))
    ann_dir.mkdir(parents=True)
    for split, fn in (("train", "t0.png"), ("val", "v0.png")):
        (ann_dir / f"instances_{split}.json").write_text(
            json.dumps(
                {
                    "images": [{"id": 1, "file_name": fn, "width": 32, "height": 24}],
                    "categories": [{"id": 1, "name": "mouse"}],
                    "annotations": [
                        {
                            "id": 1,
                            "image_id": 1,
                            "category_id": 1,
                            "bbox": [4, 4, 12, 10],
                            "segmentation": [[4, 4, 16, 4, 16, 14, 4, 14]],
                            "area": 120,
                            "iscrowd": 0,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

    win = QtWidgets.QMainWindow()
    mgr = YOLOTrainingManager(win)
    try:
        # Prepare first with expected_task=None (auto-materializes COCO seg)
        cfg1 = mgr.prepare_data_config(str(coco_root), expected_task=None)
        assert cfg1 is not None
        first_dirs = list(mgr._temp_dataset_dirs)
        assert first_dirs and all(d.exists() for d in first_dirs)

        # Resolving for explicit task="detect" must invalidate & re-prepare
        cfg2 = mgr._resolve_config_for_task(cfg1, expected_task="detect")
        assert cfg2 is not None
        assert Path(cfg2).resolve() != Path(cfg1).resolve()
        # Superseded staging directory was cleaned up!
        assert all(not d.exists() for d in first_dirs)
        # Newly materialized labels are 5-token detection boxes (not segmentation polygons)
        lbl_files = list(Path(cfg2).parent.rglob("*.txt"))
        assert lbl_files
        assert len(lbl_files[0].read_text(encoding="utf-8").strip().split()) == 5
    finally:
        mgr.cleanup()
        win.close()


def test_dino_kpseg_feature_cache_dir_aligned_and_cli_convert_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    import sys

    from annolid.engine.cli import _build_root_parser
    from annolid.segmentation.dino_kpseg.data_setup import build_feature_cache_dir

    # Feature cache dir helper is deterministic across tuple vs list layers
    base = tmp_path / "cache"
    d1 = build_feature_cache_dir(
        model_name="dinov3_vits16",
        short_side=512,
        layers=(-1,),
        feature_merge="concat",
        cache_root=base,
    )
    d2 = build_feature_cache_dir(
        model_name="dinov3_vits16",
        short_side=512,
        layers=[-1],  # type: ignore[arg-type]
        feature_merge="concat",
        cache_root=base,
    )
    assert d1 is not None and d1 == d2

    # Exercise precompute_features(cache_dir=None) end-to-end with a stub extractor
    # and isolated HOME so cache_root=None path and cache-file creation are verified.
    torch = pytest.importorskip("torch")
    from annolid.segmentation.dino_kpseg import data as dk_data_mod
    from annolid.segmentation.dino_kpseg import dataset_tools as dt_mod

    monkeypatch.setenv("HOME", str(tmp_path / "fake_home"))

    class _StubExtractor:
        patch_size = 16

        def extract(self, _pil, return_type: str = "torch"):
            del return_type
            return torch.zeros((8, 2, 2), dtype=torch.float32)

    monkeypatch.setattr(dk_data_mod, "build_extractor", lambda **_kw: _StubExtractor())
    fixture_spec = Path("tests/fixtures/dino_kpseg_coco_tiny/coco_spec.yaml").resolve()
    pre_summary = dt_mod.precompute_features(
        data_yaml=fixture_spec,
        model_name="dinov3_vits16",
        short_side=64,
        layers=(-1,),
        split="val",
        cache_dir=None,
        feature_merge="concat",
    )
    expected_cache = build_feature_cache_dir(
        model_name="dinov3_vits16",
        short_side=64,
        layers=(-1,),
        feature_merge="concat",
    )
    assert expected_cache is not None
    assert Path(str(pre_summary["cache_dir"])).resolve() == expected_cache.resolve()
    assert list(expected_cache.glob("*.pt"))

    # CLI index-to-yolo exposes new task=detect, kpt-dims, group-by-source, no-overwrite flags
    parser = _build_root_parser()
    ns = parser.parse_args(
        [
            "index-to-yolo",
            "--index-file",
            str(tmp_path / "idx.jsonl"),
            "--output-dir",
            str(tmp_path / "out"),
            "--task",
            "detect",
            "--no-visibility",
            "--group-by-source",
            "--seed",
            "42",
            "--no-overwrite",
        ]
    )
    assert ns.task == "detect"
    assert ns.no_visibility is True
    assert ns.group_by_source is True
    assert ns.seed == 42
    assert ns.no_overwrite is True

    # convert_dataset.py refuses overwriting non-empty output_dir unless --overwrite is passed
    script = Path(
        "annolid/core/agent/skills/dataset-convert/scripts/convert_dataset.py"
    ).resolve()
    fixture_spec = Path("tests/fixtures/dino_kpseg_coco_tiny/coco_spec.yaml").resolve()
    non_empty = tmp_path / "occupied_out"
    non_empty.mkdir()
    (non_empty / "existing.txt").write_text("keep", encoding="utf-8")

    proc_fail = subprocess.run(
        [
            sys.executable,
            str(script),
            "coco-spec-to-yolo",
            "--spec-yaml",
            str(fixture_spec),
            "--output-dir",
            str(non_empty),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_fail.returncode != 0
    assert (non_empty / "existing.txt").is_file()

    proc_ok = subprocess.run(
        [
            sys.executable,
            str(script),
            "coco-spec-to-yolo",
            "--spec-yaml",
            str(fixture_spec),
            "--output-dir",
            str(non_empty),
            "--overwrite",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc_ok.stdout)
    assert payload["ok"] is True
    assert Path(payload["data_yaml"]).is_file()
