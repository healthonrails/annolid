from __future__ import annotations

import base64
import builtins
import csv
import io
import json
import os
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import yaml


def _make_png(path: Path, size: tuple[int, int] = (64, 48), color=(10, 20, 30)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path)
    return path


def _make_png_b64(size: tuple[int, int] = (24, 18), color=(40, 50, 60)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _encode_labelme_mask_b64(mask_patch: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray((mask_patch.astype(np.uint8) > 0).astype(np.uint8) * 255).save(
        buf, format="PNG"
    )
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ---------------------------------------------------------------------------
# 1. masks.py
# ---------------------------------------------------------------------------


def test_mask_iou_dicts_and_stringified_rles() -> None:
    pytest.importorskip("pycocotools.mask")
    from annolid.annotation.masks import binary_mask_to_coco_rle, mask_iou

    m1 = np.zeros((20, 20), dtype=np.uint8)
    m1[2:12, 2:12] = 1  # area 100
    m2 = np.zeros((20, 20), dtype=np.uint8)
    m2[2:12, 7:17] = 1  # area 100, intersection 50, union 150 -> IoU = 1/3
    m3 = np.zeros((20, 20), dtype=np.uint8)
    m3[14:19, 14:19] = 1  # disjoint

    r1 = binary_mask_to_coco_rle(m1)
    r2 = binary_mask_to_coco_rle(m2)
    r3 = binary_mask_to_coco_rle(m3)

    assert mask_iou(r1, r1) == pytest.approx(1.0)
    assert mask_iou(r1, r2) == pytest.approx(50.0 / 150.0)
    assert mask_iou(r1, r3) == pytest.approx(0.0)
    # Stringified RLE dicts also work without failing.
    assert mask_iou(str(r1), str(r2)) == pytest.approx(50.0 / 150.0)
    assert mask_iou(r1, str(r1)) == pytest.approx(1.0)


def test_calculate_mask_centroid_squeezes_3d_decoded_mask_without_scipy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("pycocotools.mask")
    from annolid.annotation.masks import (
        binary_mask_to_coco_rle,
        calculate_mask_centroid,
    )

    mask = np.zeros((30, 40), dtype=np.uint8)
    mask[10:21, 15:26] = 1  # center at x=20, y=15
    rle = binary_mask_to_coco_rle(mask)

    real_import = builtins.__import__

    def _block_scipy(name, *args, **kwargs):
        if name == "scipy" or name.startswith("scipy."):
            raise ImportError("blocked scipy for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_scipy)

    # List-wrapped RLE decodes to (H, W, 1); stringified RLE also works cleanly.
    assert calculate_mask_centroid([rle]) == (20, 15)
    assert calculate_mask_centroid(str(rle)) == (20, 15)
    assert calculate_mask_centroid(rle) == (20, 15)


# ---------------------------------------------------------------------------
# 2. coco2labelme.py
# ---------------------------------------------------------------------------


def test_coco2labelme_resolve_image_path_confinement_and_backslashes(
    tmp_path: Path,
) -> None:
    from annolid.annotation.coco2labelme import _resolve_image_path

    outside = tmp_path / "outside"
    outside.mkdir()
    secret = _make_png(outside / "secret.png")

    ds_root = tmp_path / "project" / "dataset"
    ann_dir = ds_root / "annotations"
    img_dir = ds_root / "images"
    ann_dir.mkdir(parents=True)
    img = _make_png(img_dir / "sub" / "frame_01.png")
    coco_json = ann_dir / "train.json"
    coco_json.write_text("{}", encoding="utf-8")

    # Windows backslash relative path resolves cleanly.
    resolved = _resolve_image_path(
        r"images\sub\frame_01.png",
        coco_json_path=coco_json,
        images_dir=None,
    )
    assert resolved == img.resolve()

    # Absolute path outside allowed roots must raise ValueError.
    with pytest.raises(ValueError, match="Unsafe COCO image file_name"):
        _resolve_image_path(
            str(secret),
            coco_json_path=coco_json,
            images_dir=img_dir,
        )

    # Windows drive path must raise ValueError on POSIX.
    with pytest.raises(ValueError, match="Unsafe COCO image file_name"):
        _resolve_image_path(
            r"C:\Windows\secret.png",
            coco_json_path=coco_json,
            images_dir=img_dir,
        )

    # Parent traversal must raise ValueError.
    with pytest.raises(ValueError, match="Unsafe COCO image file_name"):
        _resolve_image_path(
            "../../../outside/secret.png",
            coco_json_path=coco_json,
            images_dir=img_dir,
        )

    # Symlink escaping allowed root must raise ValueError.
    escape_link = img_dir / "escape.png"
    escape_link.symlink_to(secret)
    with pytest.raises(ValueError, match="Unsafe COCO image file_name"):
        _resolve_image_path(
            "escape.png",
            coco_json_path=coco_json,
            images_dir=img_dir,
        )


def test_coco2labelme_dir_namespaces_overlapping_ids_and_boolean_flags(
    tmp_path: Path,
) -> None:
    from annolid.annotation.coco2labelme import (
        _keypoint_shapes,
        convert_coco_annotations_dir_to_labelme_dataset,
    )

    # 1. Keypoint flags must be boolean-only (no integer kp_visibility in flags).
    kps = _keypoint_shapes(
        [10.0, 20.0, 1, 30.0, 40.0, 2],
        keypoint_names=["nose", "tail"],
        group_id=1,
    )
    assert len(kps) == 2
    for shape in kps:
        assert "kp_visibility" in shape
        assert "kp_visibility" not in shape["flags"]
        assert all(isinstance(v, bool) for v in shape["flags"].values())
    assert kps[0]["kp_visibility"] == 1
    assert kps[0]["flags"] == {"kp_visible": False}
    assert kps[1]["kp_visibility"] == 2
    assert kps[1]["flags"] == {"kp_visible": True}

    # 2. Separate COCO files with overlapping image_id=1 and identical file_name stem
    # must NOT overwrite or mispair images and JSONs.
    ann_root = tmp_path / "anns"
    split_a = ann_root / "split_a"
    split_b = ann_root / "split_b"
    _make_png(split_a / "frame.png", size=(32, 24), color=(200, 10, 10))
    _make_png(split_b / "frame.png", size=(32, 24), color=(10, 10, 200))

    for split_dir, label in ((split_a, "mouse_a"), (split_b, "mouse_b")):
        (split_dir / "annotations.json").write_text(
            json.dumps(
                {
                    "images": [
                        {"id": 1, "file_name": "frame.png", "width": 32, "height": 24}
                    ],
                    "categories": [{"id": 1, "name": label}],
                    "annotations": [
                        {
                            "id": 1,
                            "image_id": 1,
                            "category_id": 1,
                            "bbox": [2, 2, 10, 10],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

    out_dir = tmp_path / "merged_labelme"
    summary = convert_coco_annotations_dir_to_labelme_dataset(
        ann_root,
        output_dir=out_dir,
        images_dir=None,
        recursive=True,
        link_mode="copy",
    )
    assert summary["converted_images"] == 2
    pngs = sorted(out_dir.rglob("*.png"))
    jsons = sorted(out_dir.rglob("*.json"))
    assert len(pngs) == 2
    assert len(jsons) == 2

    paired_info = {}
    for png in pngs:
        payload = json.loads(png.with_suffix(".json").read_text(encoding="utf-8"))
        assert payload["imagePath"] == png.name
        label = payload["shapes"][0]["label"]
        with Image.open(png) as im:
            pixel = im.getpixel((0, 0))
        paired_info[label] = pixel
    assert paired_info == {"mouse_a": (200, 10, 10), "mouse_b": (10, 10, 200)}


# ---------------------------------------------------------------------------
# 3. pose_interop (prefix sanitization, DLC security/multi-video/H5,
#    same-class group_id slots, SLEAP sparse video remap, NWB/movement)
# ---------------------------------------------------------------------------


def test_pose_interop_filename_prefix_sanitization_and_confinement(
    tmp_path: Path,
) -> None:
    pytest.importorskip("h5py")
    from annolid.annotation.pose_interop import (
        PoseDataset,
        PoseFrame,
        PoseInstance,
        PosePoint,
        import_pose_to_labelme,
        write_sleap_slp,
    )
    from annolid.annotation.pose_interop.sleap import (
        SleapH5Reader,
        extract_sleap_zip_frames,
    )

    img = _make_png(tmp_path / "src_img.png", size=(32, 24))
    ds = PoseDataset(
        frames=[
            PoseFrame(
                frame_index=0,
                image_path=img.name,
                source_image_path=str(img),
                image_width=32,
                image_height=24,
                instances=[
                    PoseInstance(
                        instance_name="mouse",
                        track_id=0,
                        keypoints={"nose": PosePoint(5.0, 6.0)},
                    )
                ],
            )
        ],
        keypoints=["nose"],
        instances=["mouse"],
    )
    pkg_slp = tmp_path / "session.pkg.slp"
    write_sleap_slp(ds, pkg_slp, embed_images=True)

    # Spaces/punctuation prefix produces matching sanitized PNG & JSON stems.
    out_spaces = tmp_path / "out_spaces"
    summary = import_pose_to_labelme(
        pkg_slp,
        out_spaces,
        save_frames=True,
        filename_prefix="my clip (1)",
    )
    assert summary["frames_extracted"] == 1
    assert (out_spaces / "my_clip_1_000000000.png").is_file()
    assert (out_spaces / "my_clip_1_000000000.json").is_file()
    payload = json.loads(
        (out_spaces / "my_clip_1_000000000.json").read_text(encoding="utf-8")
    )
    assert payload["imagePath"] == "my_clip_1_000000000.png"

    # Path traversal prefix is sanitized and confined inside out_dir.
    out_trav = tmp_path / "nested" / "out_trav"
    import_pose_to_labelme(
        pkg_slp,
        out_trav,
        save_frames=True,
        filename_prefix="../../evil",
    )
    assert (out_trav / "evil_000000000.png").is_file()
    assert (out_trav / "evil_000000000.json").is_file()
    assert not (tmp_path / "evil_000000000.png").exists()
    assert not (tmp_path / "nested" / "evil_000000000.png").exists()

    # Direct reader & zip extractor calls also sanitize & confine prefixes.
    out_direct = tmp_path / "direct"
    with SleapH5Reader(pkg_slp) as reader:
        mapping = reader.save_embedded_frames(
            out_direct, video_index=0, name_prefix="../../bad/prefix"
        )
    assert mapping == {0: "prefix_000000000.png"}
    assert (out_direct / "prefix_000000000.png").is_file()

    zip_slp = tmp_path / "zipped.slp"
    with zipfile.ZipFile(zip_slp, "w") as zf:
        zf.write(pkg_slp, arcname="inner.pkg.slp")
    out_zip = tmp_path / "out_zip"
    ds_zip = ds
    ds_zip.metadata["zip_embedded_h5_member"] = "inner.pkg.slp"
    img_map, _wh = extract_sleap_zip_frames(
        zip_slp, ds_zip, out_zip, filename_prefix="../../zip escape"
    )
    assert img_map[(0, 0)] == "zip_escape_000000000.png"
    assert (out_zip / "zip_escape_000000000.png").is_file()


def test_dlc_training_sanitization_multivideo_namespacing_and_read_confinement(
    tmp_path: Path,
) -> None:
    from annolid.annotation.pose_interop import (
        PoseDataset,
        PoseFrame,
        PoseInstance,
        PosePoint,
    )
    from annolid.annotation.pose_interop.deeplabcut import (
        read_dlc_training_project,
        write_dlc_training_project,
    )

    img0 = _make_png(tmp_path / "v0_img.png", size=(32, 24), color=(100, 0, 0))
    img1 = _make_png(tmp_path / "v1_img.png", size=(32, 24), color=(0, 0, 100))

    ds = PoseDataset(
        frames=[
            PoseFrame(
                frame_index=0,
                video_index=0,
                video_name="cam_a",
                image_path="",
                source_image_path=str(img0),
                instances=[
                    PoseInstance(
                        instance_name="mouse",
                        keypoints={"nose": PosePoint(10.0, 12.0)},
                    )
                ],
            ),
            PoseFrame(
                frame_index=0,
                video_index=1,
                video_name="cam_b",
                image_path="",
                source_image_path=str(img1),
                instances=[
                    PoseInstance(
                        instance_name="mouse",
                        keypoints={"nose": PosePoint(20.0, 22.0)},
                    )
                ],
            ),
        ],
        keypoints=["nose"],
        instances=["mouse"],
    )

    proj_dir = tmp_path / "dlc_out"
    res = write_dlc_training_project(
        ds,
        proj_dir,
        scorer="../../bad_scorer",
        video_name="../../bad_video",
        copy_images=True,
        write_h5=True,
    )
    csv_path = Path(res["collected_data_csv"]).resolve()
    assert csv_path.is_relative_to(proj_dir.resolve())
    assert csv_path.name == "CollectedData_bad_scorer.csv"
    assert csv_path.parent.name == "bad_video"
    # Multi-video frames must not collide on img000000.png.
    assert res["images_copied"] == 2
    labeled_pngs = sorted(csv_path.parent.glob("*.png"))
    assert len(labeled_pngs) == 2
    assert {p.name for p in labeled_pngs} == {
        "cam_a_img000000.png",
        "cam_b_img000000.png",
    }

    # read_dlc_training_project must not read images outside the project root.
    secret = _make_png(tmp_path / "outside_secret.png", size=(50, 50))
    evil_proj = tmp_path / "evil_proj"
    evil_vid = evil_proj / "labeled-data" / "vid1"
    evil_vid.mkdir(parents=True)
    (evil_vid / "CollectedData_alice.csv").write_text(
        "\n".join(
            [
                "scorer,alice,alice",
                "bodyparts,nose,nose",
                "coords,x,y",
                f"../../../{secret.name},10.0,20.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    ds_read = read_dlc_training_project(evil_proj)
    assert len(ds_read.frames) == 1
    assert ds_read.frames[0].source_image_path is None
    assert ds_read.frames[0].image_width is None


def test_dlc_h5_multiblock_multiindex_and_string_items(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    from annolid.annotation.pose_interop.deeplabcut import _read_pandas_hdf5_via_h5py

    str_dt = h5py.string_dtype(encoding="utf-8")

    # Case 1: Multi-block fixed HDF5 with MultiIndex block{b}_items_level*
    h5_multi = tmp_path / "multiblock_multiindex.h5"
    col_tuples = [
        ("s", "nose", "x"),
        ("s", "nose", "y"),
        ("s", "tail", "x"),
        ("s", "tail", "y"),
    ]

    def _write_multi_axis(grp, prefix: str, tuples: list[tuple[str, ...]]) -> None:
        nlevels = len(tuples[0])
        grp.attrs[f"{prefix}_nlevels"] = nlevels
        for lvl in range(nlevels):
            uniq: list[str] = []
            codes: list[int] = []
            for t in tuples:
                if t[lvl] not in uniq:
                    uniq.append(t[lvl])
                codes.append(uniq.index(t[lvl]))
            grp.create_dataset(
                f"{prefix}_level{lvl}", data=np.array(uniq, dtype=object), dtype=str_dt
            )
            grp.create_dataset(
                f"{prefix}_label{lvl}", data=np.array(codes, dtype=np.int64)
            )

    with h5py.File(h5_multi, "w") as h5:
        grp = h5.create_group("df_with_missing")
        _write_multi_axis(grp, "axis0", col_tuples)
        grp.create_dataset("axis1", data=np.array([0, 1], dtype=np.int64))
        grp.attrs["nblocks"] = 2
        # Block 0 holds columns 0 and 2 (nose.x, tail.x)
        _write_multi_axis(grp, "block0_items", [col_tuples[0], col_tuples[2]])
        grp.create_dataset(
            "block0_values",
            data=np.array([[10.0, 30.0], [11.0, 31.0]], dtype=np.float64),
        )
        # Block 1 holds columns 1 and 3 (nose.y, tail.y)
        _write_multi_axis(grp, "block1_items", [col_tuples[1], col_tuples[3]])
        grp.create_dataset(
            "block1_values",
            data=np.array([[20.0, 40.0], [21.0, 41.0]], dtype=np.float64),
        )

    df_multi = _read_pandas_hdf5_via_h5py(h5_multi)
    assert df_multi.loc[0, ("s", "nose", "x")] == pytest.approx(10.0)
    assert df_multi.loc[0, ("s", "nose", "y")] == pytest.approx(20.0)
    assert df_multi.loc[0, ("s", "tail", "x")] == pytest.approx(30.0)
    assert df_multi.loc[0, ("s", "tail", "y")] == pytest.approx(40.0)
    assert df_multi.loc[1, ("s", "tail", "y")] == pytest.approx(41.0)

    # Case 2: Multi-block fixed HDF5 with string label block{b}_items
    h5_str = tmp_path / "multiblock_strings.h5"
    with h5py.File(h5_str, "w") as h5:
        grp = h5.create_group("df_with_missing")
        grp.create_dataset(
            "axis0", data=np.array(["a", "b", "c", "d"], dtype=object), dtype=str_dt
        )
        grp.create_dataset("axis1", data=np.array([0, 1], dtype=np.int64))
        grp.attrs["nblocks"] = 2
        grp.create_dataset(
            "block0_items", data=np.array(["c", "a"], dtype=object), dtype=str_dt
        )
        grp.create_dataset(
            "block0_values", data=np.array([[3.0, 1.0], [30.0, 10.0]], dtype=np.float64)
        )
        grp.create_dataset(
            "block1_items", data=np.array(["d", "b"], dtype=object), dtype=str_dt
        )
        grp.create_dataset(
            "block1_values", data=np.array([[4.0, 2.0], [40.0, 20.0]], dtype=np.float64)
        )

    df_str = _read_pandas_hdf5_via_h5py(h5_str)
    assert list(df_str.iloc[0]) == pytest.approx([1.0, 2.0, 3.0, 4.0])
    assert list(df_str.iloc[1]) == pytest.approx([10.0, 20.0, 30.0, 40.0])


def test_same_class_multi_animal_group_id_slots_across_all_exporters(
    tmp_path: Path,
) -> None:
    pytest.importorskip("h5py")
    from annolid.annotation.pose_interop import (
        PoseDataset,
        PoseFrame,
        PoseInstance,
        PosePoint,
        read_pose_dataset,
        write_dlc_analysis_csv,
        write_dlc_analysis_h5,
        write_dlc_training_project,
        write_sleap_analysis_h5,
        write_sleap_slp,
    )
    from annolid.annotation.pose_interop.nwb_movement import (
        build_movement_arrays,
        build_nwb_pose_spec,
    )

    # 1. LabelMe directory with two same-class "mouse" animals (group_id=1 and 2)
    lm_dir = tmp_path / "same_class_lm"
    lm_dir.mkdir()
    (lm_dir / "000000000.json").write_text(
        json.dumps(
            {
                "version": "5.5.0",
                "imagePath": "000000000.png",
                "imageWidth": 200,
                "imageHeight": 200,
                "shapes": [
                    {
                        "label": "nose",
                        "instance_label": "mouse",
                        "display_label": "nose",
                        "group_id": 1,
                        "shape_type": "point",
                        "points": [[10.0, 20.0]],
                        "flags": {"kp_visible": True},
                    },
                    {
                        "label": "nose",
                        "instance_label": "mouse",
                        "display_label": "nose",
                        "group_id": 2,
                        "shape_type": "point",
                        "points": [[110.0, 120.0]],
                        "flags": {"kp_visible": True},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    ds_lm = read_pose_dataset(lm_dir)
    assert ds_lm.resolved_instances() == ["mouse_1", "mouse_2"]
    assert ds_lm.is_multi_animal() is True

    # 2. Directly constructed PoseDataset with colliding instance_name="mouse" + track_id 1 & 2
    ds = PoseDataset(
        frames=[
            PoseFrame(
                frame_index=0,
                instances=[
                    PoseInstance(
                        instance_name="mouse",
                        track_id=1,
                        keypoints={"nose": PosePoint(10.0, 20.0, score=0.9)},
                    ),
                    PoseInstance(
                        instance_name="mouse",
                        track_id=2,
                        keypoints={"nose": PosePoint(110.0, 120.0, score=0.8)},
                    ),
                ],
            )
        ],
        keypoints=["nose"],
        instances=["mouse"],
    )
    assert ds.resolved_instances() == ["mouse_1", "mouse_2"]

    # DLC CSV
    dlc_csv = write_dlc_analysis_csv(ds, tmp_path / "same_cls_dlc.csv")
    re_csv = read_pose_dataset(dlc_csv)
    assert re_csv.resolved_instances() == ["mouse_1", "mouse_2"]
    csv_by_i = {i.instance_name: i for i in re_csv.frames[0].instances}
    assert csv_by_i["mouse_1"].keypoints["nose"].x == pytest.approx(10.0)
    assert csv_by_i["mouse_2"].keypoints["nose"].x == pytest.approx(110.0)

    # DLC H5
    dlc_h5 = write_dlc_analysis_h5(ds, tmp_path / "same_cls_dlc.h5")
    re_h5 = read_pose_dataset(dlc_h5)
    assert re_h5.resolved_instances() == ["mouse_1", "mouse_2"]

    # DLC Training Project
    dlc_proj = write_dlc_training_project(ds, tmp_path / "same_cls_proj")
    assert dlc_proj["instances"] == ["mouse_1", "mouse_2"]

    # SLEAP Analysis H5
    slp_h5 = write_sleap_analysis_h5(ds, tmp_path / "same_cls.analysis.h5")
    re_slp_h5 = read_pose_dataset(slp_h5)
    assert re_slp_h5.resolved_instances() == ["mouse_1", "mouse_2"]
    assert len(re_slp_h5.frames[0].instances) == 2

    # SLEAP .slp
    slp_path = write_sleap_slp(ds, tmp_path / "same_cls.slp")
    re_slp = read_pose_dataset(slp_path)
    assert re_slp.resolved_instances() == ["mouse_1", "mouse_2"]
    assert len(re_slp.frames[0].instances) == 2

    # Movement & NWB
    mov = build_movement_arrays(ds)
    assert mov["coords"]["individuals"] == ["mouse_1", "mouse_2"]
    assert mov["position"][0, 0, 0, 0] == pytest.approx(10.0)
    assert mov["position"][0, 0, 0, 1] == pytest.approx(110.0)
    spec = build_nwb_pose_spec(ds)
    assert spec["individuals"] == ["mouse_1", "mouse_2"]

    # 3. Single instance with track_id must NOT gain a suffix
    ds_single = PoseDataset(
        frames=[
            PoseFrame(
                frame_index=0,
                instances=[
                    PoseInstance(
                        instance_name="mouse",
                        track_id=1,
                        keypoints={"nose": PosePoint(5.0, 6.0)},
                    )
                ],
            )
        ],
        keypoints=["nose"],
    )
    assert ds_single.resolved_instances() == ["mouse"]

    # 4. Centroids mode: same-class explicit multi-animal polygons disambiguate,
    #    while single-animal disjoint VOS body-part polygons stay single-animal
    #    even when different body parts appear on different frames.
    same_cls_poly = tmp_path / "same_class_polygons"
    same_cls_poly.mkdir()
    (same_cls_poly / "000000000.json").write_text(
        json.dumps(
            {
                "version": "5.5.0",
                "imagePath": "000000000.png",
                "imageWidth": 200,
                "imageHeight": 200,
                "shapes": [
                    {
                        "label": "mouse",
                        "instance_label": "mouse",
                        "group_id": 1,
                        "shape_type": "polygon",
                        "points": [[0, 0], [10, 0], [10, 10], [0, 10]],
                    },
                    {
                        "label": "mouse",
                        "instance_label": "mouse",
                        "group_id": 2,
                        "shape_type": "polygon",
                        "points": [[100, 100], [120, 100], [120, 120], [100, 120]],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    ds_poly_multi = read_pose_dataset(same_cls_poly)
    assert ds_poly_multi.is_multi_animal() is True
    assert ds_poly_multi.resolved_instances() == ["mouse_1", "mouse_2"]

    vos_parts_dir = tmp_path / "single_animal_vos_parts"
    vos_parts_dir.mkdir()
    (vos_parts_dir / "000000000.json").write_text(
        json.dumps(
            {
                "version": "5.5.0",
                "imagePath": "000000000.png",
                "imageWidth": 200,
                "imageHeight": 200,
                "shapes": [
                    {
                        "label": "nose",
                        "group_id": 1,
                        "shape_type": "polygon",
                        "points": [[10, 10], [20, 10], [20, 20], [10, 20]],
                    },
                    {
                        "label": "left_ear",
                        "group_id": 2,
                        "shape_type": "polygon",
                        "points": [[30, 10], [40, 10], [40, 20], [30, 20]],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (vos_parts_dir / "000000001.json").write_text(
        json.dumps(
            {
                "version": "5.5.0",
                "imagePath": "000000001.png",
                "imageWidth": 200,
                "imageHeight": 200,
                "shapes": [
                    {
                        "label": "left_ear",
                        "group_id": 2,
                        "shape_type": "polygon",
                        "points": [[32, 12], [42, 12], [42, 22], [32, 22]],
                    },
                    {
                        "label": "tail_base",
                        "group_id": 3,
                        "shape_type": "polygon",
                        "points": [[90, 90], [100, 90], [100, 100], [90, 100]],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    ds_vos_parts = read_pose_dataset(vos_parts_dir)
    assert ds_vos_parts.is_multi_animal() is False
    assert ds_vos_parts.resolved_instances() == ["mouse"]
    assert ds_vos_parts.resolved_keypoints() == ["nose", "left_ear", "tail_base"]


def test_sleap_write_slp_remaps_sparse_video_indices(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    from annolid.annotation.pose_interop import (
        PoseDataset,
        PoseFrame,
        PoseInstance,
        PosePoint,
        read_pose_dataset,
        write_sleap_slp,
    )
    from annolid.annotation.pose_interop.sleap import SleapH5Reader

    img_a = _make_png(tmp_path / "a.png", size=(32, 24), color=(10, 20, 30))
    img_b = _make_png(tmp_path / "b.png", size=(40, 30), color=(30, 20, 10))
    ds = PoseDataset(
        frames=[
            PoseFrame(
                frame_index=4,
                video_index=2,
                video_name="cam2",
                source_image_path=str(img_a),
                image_width=32,
                image_height=24,
                instances=[
                    PoseInstance(
                        instance_name="m1",
                        track_id=0,
                        keypoints={"nose": PosePoint(3.0, 4.0)},
                    )
                ],
            ),
            PoseFrame(
                frame_index=9,
                video_index=5,
                video_name="cam5",
                source_image_path=str(img_b),
                image_width=40,
                image_height=30,
                instances=[
                    PoseInstance(
                        instance_name="m1",
                        track_id=0,
                        keypoints={"nose": PosePoint(7.0, 8.0)},
                    )
                ],
            ),
        ],
        keypoints=["nose"],
        instances=["m1"],
        video_paths={2: "cam2.mp4", 5: "cam5.mp4"},
    )
    slp_out = tmp_path / "sparse_vids.pkg.slp"
    write_sleap_slp(ds, slp_out, embed_images=True)

    with h5py.File(slp_out, "r") as h5:
        assert list(h5["frames"]["video"][:]) == [0, 1]
        assert len(h5["videos_json"]) == 2
        assert "video0" in h5 and "video1" in h5
        assert "video2" not in h5 and "video5" not in h5

    with SleapH5Reader(slp_out) as reader:
        assert reader.used_video_indices() == [0, 1]
        assert reader.has_embedded_frames(0) is True
        assert reader.has_embedded_frames(1) is True
        assert reader.video_filename(0) == "cam2.mp4"
        assert reader.video_filename(1) == "cam5.mp4"

    re_ds = read_pose_dataset(slp_out)
    assert [(f.video_index, f.frame_index) for f in re_ds.frames] == [(0, 4), (1, 9)]


def test_nwb_movement_resolved_axes_and_sparse_frames_roundtrip() -> None:
    from annolid.annotation.pose_interop import (
        PoseDataset,
        PoseFrame,
        PoseInstance,
        PosePoint,
    )
    from annolid.annotation.pose_interop.nwb_movement import (
        build_movement_arrays,
        build_nwb_pose_spec,
        nwb_pose_spec_to_dataset,
    )

    # Partially populated schema: only declares nose & mouse_1, but frames also have tail & mouse_2
    ds = PoseDataset(
        frames=[
            PoseFrame(
                frame_index=0,
                instances=[
                    PoseInstance(
                        instance_name="mouse_1",
                        keypoints={
                            "nose": PosePoint(10.0, 20.0, score=0.9),
                            "tail": PosePoint(30.0, 40.0, score=0.8),
                        },
                    ),
                    PoseInstance(
                        instance_name="mouse_2",
                        keypoints={"nose": PosePoint(50.0, 60.0, score=0.7)},
                    ),
                ],
            ),
            PoseFrame(
                frame_index=12,
                instances=[
                    PoseInstance(
                        instance_name="mouse_1",
                        keypoints={"nose": PosePoint(15.0, 25.0, score=0.95)},
                    )
                ],
            ),
        ],
        keypoints=["nose"],
        instances=["mouse_1"],
    )

    mov = build_movement_arrays(ds)
    assert mov["coords"]["keypoints"] == ["nose", "tail"]
    assert mov["coords"]["individuals"] == ["mouse_1", "mouse_2"]

    spec = build_nwb_pose_spec(ds, fps=30.0)
    assert spec["frames"] == [0, 12]
    assert spec["skeleton"]["nodes"] == ["nose", "tail"]
    assert spec["individuals"] == ["mouse_1", "mouse_2"]

    rt_ds, _ = nwb_pose_spec_to_dataset(spec)
    assert [f.frame_index for f in rt_ds.frames] == [0, 12]
    assert rt_ds.keypoints == ["nose", "tail"]
    assert rt_ds.instances == ["mouse_1", "mouse_2"]


# ---------------------------------------------------------------------------
# 4. label_index_yolo.py
# ---------------------------------------------------------------------------


def test_label_index_yolo_security_dedupe_and_pose_schema(tmp_path: Path) -> None:
    from annolid.annotation.pose_schema import PoseSchema
    from annolid.datasets.builders.label_index_yolo import build_yolo_from_label_index

    src = tmp_path / "src"
    src.mkdir()
    img = _make_png(src / "clip_000000000.png", size=(100, 80))
    js = src / "clip_000000000.json"
    js.write_text(
        json.dumps(
            {
                "version": "5.5.0",
                "imagePath": img.name,
                "imageWidth": 100,
                "imageHeight": 80,
                "shapes": [
                    {
                        "label": "mouse",
                        "shape_type": "polygon",
                        "points": [[10, 10], [60, 10], [60, 60], [10, 60]],
                        "flags": {},
                    },
                    {
                        "label": "nose",
                        "shape_type": "point",
                        "points": [[20, 20]],
                        "flags": {},
                    },
                    {
                        "label": "right_ear",
                        "shape_type": "point",
                        "points": [[30, 25]],
                        "flags": {},
                    },
                    {
                        "label": "left_ear",
                        "shape_type": "point",
                        "points": [[30, 15]],
                        "flags": {},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    # Canonical PoseSchema with non-alphabetical order + symmetry
    PoseSchema(
        keypoints=["left_ear", "right_ear", "nose"],
        edges=[("nose", "left_ear"), ("nose", "right_ear")],
        symmetry_pairs=[("left_ear", "right_ear")],
    ).save(src / "pose_schema.json")

    # Append-only index with an older stale record followed by the latest record for the same json_path
    index_file = tmp_path / "annolid_dataset.jsonl"
    index_file.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "record_version": 1,
                        "image_path": str(src / "deleted_old.png"),
                        "json_path": str(js.resolve()),
                    }
                ),
                json.dumps(
                    {
                        "record_version": 1,
                        "image_path": str(img.resolve()),
                        "json_path": str(js.resolve()),
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    victim = tmp_path / "victim"
    victim.mkdir()
    sentinel = victim / "keep.txt"
    sentinel.write_text("safe", encoding="utf-8")

    # Path traversal in dataset_name must raise BEFORE touching sibling victim dir
    with pytest.raises(ValueError, match="Invalid dataset_name"):
        build_yolo_from_label_index(
            index_file=index_file,
            output_dir=out_dir,
            dataset_name="../victim",
            overwrite=True,
        )
    assert sentinel.exists()

    with pytest.raises(ValueError, match="Invalid dataset_name"):
        build_yolo_from_label_index(
            index_file=index_file,
            output_dir=out_dir,
            dataset_name="nested/ds",
            overwrite=True,
        )

    # Valid build deduplicates to 1 pair and preserves PoseSchema order + flip_idx
    summary = build_yolo_from_label_index(
        index_file=index_file,
        output_dir=out_dir,
        dataset_name="yolo_pose",
        val_size=0.0,
        test_size=0.0,
        link_mode="copy",
        overwrite=True,
    )
    assert summary["status"] == "ok"
    assert summary["pairs_ok"] == 1
    assert summary["records_total"] == 1
    data_yaml = yaml.safe_load(
        (Path(summary["dataset_dir"]) / "data.yaml").read_text(encoding="utf-8")
    )
    assert data_yaml["kpt_labels"] == {0: "left_ear", 1: "right_ear", 2: "nose"}
    assert data_yaml["flip_idx"] == [1, 0, 2]


# ---------------------------------------------------------------------------
# 5. labelme2yolo.py
# ---------------------------------------------------------------------------


def test_labelme2yolo_mask_spatial_assignment_recursive_and_seg_shapes(
    tmp_path: Path,
) -> None:
    pytest.importorskip("pycocotools.mask")
    from annolid.annotation.labelme2yolo import Labelme2YOLO

    # 1. SAM/Cutie mask shapes participate in spatial keypoint assignment
    mask_pose_dir = tmp_path / "mask_pose"
    mask_pose_dir.mkdir()
    _make_png(mask_pose_dir / "f0.png", size=(100, 100))
    patch_full = np.ones((30, 30), dtype=np.uint8)
    mask_b64 = _encode_labelme_mask_b64(patch_full)
    (mask_pose_dir / "f0.json").write_text(
        json.dumps(
            {
                "version": "5.5.0",
                "imagePath": "f0.png",
                "imageWidth": 100,
                "imageHeight": 100,
                "shapes": [
                    {
                        "label": "mouse_a",
                        "shape_type": "mask",
                        "points": [[10, 10], [40, 40]],
                        "mask": mask_b64,
                        "flags": {},
                    },
                    {
                        "label": "mouse_b",
                        "shape_type": "mask",
                        "points": [[60, 60], [90, 90]],
                        "mask": mask_b64,
                        "flags": {},
                    },
                    {
                        "label": "nose",
                        "shape_type": "point",
                        "points": [[25, 25]],
                        "flags": {},
                    },
                    {
                        "label": "nose",
                        "shape_type": "point",
                        "points": [[75, 75]],
                        "flags": {},
                    },
                    # Non-dict and point-zone shape must be ignored safely
                    "not-a-dict",
                    {
                        "label": "zone_pt",
                        "shape_type": "point",
                        "points": [[5, 5]],
                        "flags": {"semantic_type": "zone"},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    # Nested subdir should be ignored when recursive=False
    sub = mask_pose_dir / "nested"
    sub.mkdir()
    _make_png(sub / "f1.png", size=(100, 100))
    (sub / "f1.json").write_text(
        json.dumps(
            {
                "version": "5.5.0",
                "imagePath": "f1.png",
                "imageWidth": 100,
                "imageHeight": 100,
                "shapes": [
                    {
                        "label": "ignored_sub_class",
                        "shape_type": "polygon",
                        "points": [[5, 5], [20, 5], [20, 20]],
                    },
                    {
                        "label": "ignored_sub_kp",
                        "shape_type": "point",
                        "points": [[10, 10]],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    conv = Labelme2YOLO(str(mask_pose_dir), recursive=False)
    assert "ignored_sub_class" not in conv.label_to_id_dict
    assert "ignored_sub_kp" not in conv.keypoint_labels_order
    assert "zone_pt" not in conv.keypoint_labels_order
    conv.convert(val_size=0.0, test_size=0.0)
    txt_lines = (
        (mask_pose_dir / "YOLO_dataset" / "labels" / "train" / "f0.txt")
        .read_text(encoding="utf-8")
        .strip()
        .splitlines()
    )
    assert len(txt_lines) == 2
    by_cls = {int(ln.split()[0]): list(map(float, ln.split()[1:])) for ln in txt_lines}
    assert by_cls[conv.label_to_id_dict["mouse_a"]][4:6] == pytest.approx([0.25, 0.25])
    assert by_cls[conv.label_to_id_dict["mouse_b"]][4:6] == pytest.approx([0.75, 0.75])

    # 2. Segmentation mode: circle emits polygon vertices (>4 floats) and empty mask is skipped
    seg_dir = tmp_path / "seg_shapes"
    seg_dir.mkdir()
    _make_png(seg_dir / "s0.png", size=(100, 100))
    empty_mask_b64 = _encode_labelme_mask_b64(np.zeros((20, 20), dtype=np.uint8))
    (seg_dir / "s0.json").write_text(
        json.dumps(
            {
                "version": "5.5.0",
                "imagePath": "s0.png",
                "imageWidth": 100,
                "imageHeight": 100,
                "shapes": [
                    {
                        "label": "dish",
                        "shape_type": "circle",
                        "points": [[50, 50], [70, 50]],
                        "flags": {},
                    },
                    {
                        "label": "empty_obj",
                        "shape_type": "mask",
                        "points": [[10, 10], [30, 30]],
                        "mask": empty_mask_b64,
                        "flags": {},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    conv_seg = Labelme2YOLO(str(seg_dir))
    conv_seg.convert(val_size=0.0, test_size=0.0)
    seg_lines = (
        (seg_dir / "YOLO_dataset" / "labels" / "train" / "s0.txt")
        .read_text(encoding="utf-8")
        .strip()
        .splitlines()
    )
    # Only the circle should be emitted (empty mask skipped); circle must be polygon (> 8 floats)
    assert len(seg_lines) == 1
    tokens = seg_lines[0].split()
    assert len(tokens) == 1 + 32 * 2

    # 3. Pose keypoint order finalized BEFORE writing first .txt when second frame adds keypoint
    kpt_dir = tmp_path / "kpt_consistency"
    kpt_dir.mkdir()
    _make_png(kpt_dir / "a_000.png", size=(100, 100))
    _make_png(kpt_dir / "b_001.png", size=(100, 100))
    (kpt_dir / "pose_schema.json").write_text(
        json.dumps(
            {
                "version": "1.0",
                "keypoints": ["nose"],
                "instances": ["mouse"],
                "instance_separator": "_",
            }
        ),
        encoding="utf-8",
    )
    (kpt_dir / "a_000.json").write_text(
        json.dumps(
            {
                "imagePath": "a_000.png",
                "imageWidth": 100,
                "imageHeight": 100,
                "shapes": [
                    {"label": "mouse_nose", "shape_type": "point", "points": [[20, 20]]}
                ],
            }
        ),
        encoding="utf-8",
    )
    (kpt_dir / "b_001.json").write_text(
        json.dumps(
            {
                "imagePath": "b_001.png",
                "imageWidth": 100,
                "imageHeight": 100,
                "shapes": [
                    {
                        "label": "mouse_nose",
                        "shape_type": "point",
                        "points": [[20, 20]],
                    },
                    {
                        "label": "mouse_tail",
                        "shape_type": "point",
                        "points": [[80, 80]],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    conv_kpt = Labelme2YOLO(str(kpt_dir))
    conv_kpt.convert(val_size=0.0, test_size=0.0)
    a_tokens = (
        (kpt_dir / "YOLO_dataset" / "labels" / "train" / "a_000.txt")
        .read_text(encoding="utf-8")
        .strip()
        .split()
    )
    b_tokens = (
        (kpt_dir / "YOLO_dataset" / "labels" / "train" / "b_001.txt")
        .read_text(encoding="utf-8")
        .strip()
        .split()
    )
    data_yaml = yaml.safe_load(
        (kpt_dir / "YOLO_dataset" / "data.yaml").read_text(encoding="utf-8")
    )
    assert data_yaml["kpt_shape"] == [2, 2]
    assert len(a_tokens) == len(b_tokens) == 1 + 4 + 2 * 2


# ---------------------------------------------------------------------------
# 6. labelme_collection.py & datasets/coco.py
# ---------------------------------------------------------------------------


def test_collect_labelme_pair_materializes_stub_and_windows_paths(
    tmp_path: Path,
) -> None:
    from annolid.datasets.coco import materialize_coco_spec_as_yolo
    from annolid.datasets.labelme_collection import (
        collect_labelme_pair,
        resolve_image_path,
    )
    from annolid.utils.annotation_store import AnnotationStore

    # 1. Stub JSON materialized on collect_labelme_pair with imagePath=dest_image.name
    clip_dir = tmp_path / "clip"
    clip_dir.mkdir()
    img_path = _make_png(clip_dir / "clip_000000000.png", size=(32, 24))
    stub_json = clip_dir / "clip_000000000.json"

    store = AnnotationStore.for_frame_path(stub_json)
    record = {
        "frame": 0,
        "version": "5.5.0",
        "imagePath": r"C:\old_machine\clip_000000000.png",
        "imageHeight": 24,
        "imageWidth": 32,
        "flags": {},
        "shapes": [
            {
                "label": "mouse",
                "shape_type": "polygon",
                "points": [[2, 2], [20, 2], [20, 20], [2, 20]],
                "flags": {},
            }
        ],
    }
    store.append_frame(record)
    store.write_stub(stub_json, 0, record)

    raw_stub = json.loads(stub_json.read_text(encoding="utf-8"))
    assert "annotation_store" in raw_stub and "shapes" not in raw_stub

    # Windows backslash path resolves in resolve_image_path
    win_json = clip_dir / "win_only.json"
    win_json.write_text(
        json.dumps(
            {
                "imagePath": r"sub\nested.png",
                "shapes": [{"label": "m", "points": [[1, 1]]}],
            }
        ),
        encoding="utf-8",
    )
    win_img = _make_png(clip_dir / "sub" / "nested.png")
    assert resolve_image_path(win_json) == win_img

    dest_root = tmp_path / "collected"
    pair = collect_labelme_pair(stub_json, dest_root, mode="copy")
    assert pair is not None
    collected_payload = json.loads(pair.dest_json.read_text(encoding="utf-8"))
    assert "annotation_store" not in collected_payload
    assert len(collected_payload["shapes"]) == 1
    assert collected_payload["imagePath"] == pair.dest_image.name
    assert img_path.exists()

    # 2. datasets/coco.py normalizes Windows backslash before Path(file_name).stem
    coco_root = tmp_path / "coco_win"
    _make_png(coco_root / "images" / "cam1" / "frame01.png", size=(32, 24))
    (coco_root / "train.json").write_text(
        json.dumps(
            {
                "images": [
                    {
                        "id": 7,
                        "file_name": r"cam1\frame01.png",
                        "width": 32,
                        "height": 24,
                    }
                ],
                "categories": [{"id": 1, "name": "mouse"}],
                "annotations": [
                    {"id": 1, "image_id": 7, "category_id": 1, "bbox": [2, 2, 10, 10]}
                ],
            }
        ),
        encoding="utf-8",
    )
    spec = coco_root / "spec.yaml"
    spec.write_text(
        yaml.safe_dump(
            {
                "format": "coco",
                "path": str(coco_root),
                "image_root": "images",
                "train": "train.json",
            }
        ),
        encoding="utf-8",
    )
    yolo_yaml = materialize_coco_spec_as_yolo(
        config_path=spec, output_dir=tmp_path / "coco_yolo_win", expected_task="detect"
    )
    label_files = list((yolo_yaml.parent / "labels" / "train").glob("*.txt"))
    assert [p.name for p in label_files] == ["frame01__7.txt"]


# ---------------------------------------------------------------------------
# 7. labelme2csv.py
# ---------------------------------------------------------------------------


def test_labelme2csv_frame_dedupe_underscore_free_and_empty_rewrite(
    tmp_path: Path,
) -> None:
    from annolid.annotation.labelme2csv import convert_json_to_csv
    from annolid.utils.annotation_store import AnnotationStore

    folder = tmp_path / "session"
    folder.mkdir()

    # Disk JSON uses underscore-free name `img0000.json` for frame 0
    disk_f0 = folder / "img0000.json"
    disk_f0.write_text(
        json.dumps(
            {
                "imageHeight": 100,
                "imageWidth": 100,
                "shapes": [
                    {
                        "label": "disk_mouse",
                        "shape_type": "rectangle",
                        "points": [[10, 10], [30, 30]],
                        "group_id": 1,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # NDJSON store ALSO has frame 0 (should be superseded by disk JSON) plus frame 1
    store = AnnotationStore.for_frame_path(folder / "session_000000000.json")
    store.append_frame(
        {
            "frame": 0,
            "imageHeight": 100,
            "imageWidth": 100,
            "shapes": [
                {
                    "label": "store_stale_mouse",
                    "shape_type": "rectangle",
                    "points": [[50, 50], [70, 70]],
                    "group_id": 1,
                }
            ],
        }
    )
    store.append_frame(
        {
            "frame": 1,
            "imageHeight": 100,
            "imageWidth": 100,
            "shapes": [
                {
                    "label": "store_mouse_f1",
                    "shape_type": "rectangle",
                    "points": [[20, 20], [40, 40]],
                    "group_id": 1,
                }
            ],
        }
    )

    out_csv = tmp_path / "out_tracking.csv"
    tracked_csv = tmp_path / "out_tracked.csv"
    convert_json_to_csv(
        str(folder), csv_file=str(out_csv), tracked_csv_file=str(tracked_csv), fps=30.0
    )

    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [(r["frame_number"], r["instance_name"]) for r in rows] == [
        ("0", "disk_mouse"),
        ("1", "store_mouse_f1"),
    ]

    with tracked_csv.open("r", encoding="utf-8", newline="") as fh:
        trows = list(csv.DictReader(fh))
    assert len(trows) == 2

    # Now delete all shapes so 0 rows remain and bump mtime > tracked_csv -> must rewrite header-only!
    empty_dir = tmp_path / "empty_rewrite"
    empty_dir.mkdir()
    e_json = empty_dir / "img0001.json"
    e_json.write_text(
        json.dumps(
            {
                "imageHeight": 100,
                "imageWidth": 100,
                "shapes": [
                    {
                        "label": "mouse",
                        "shape_type": "rectangle",
                        "points": [[1, 1], [10, 10]],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    e_tracked = tmp_path / "empty_tracked.csv"
    convert_json_to_csv(
        str(empty_dir),
        csv_file=str(tmp_path / "empty_tracking.csv"),
        tracked_csv_file=str(e_tracked),
        fps=30.0,
    )
    with e_tracked.open("r", encoding="utf-8", newline="") as fh:
        assert len(list(csv.DictReader(fh))) == 1

    # Overwrite JSON with empty shapes and force newer mtime
    e_json.write_text(
        json.dumps({"imageHeight": 100, "imageWidth": 100, "shapes": []}),
        encoding="utf-8",
    )
    future_t = time.time() + 10.0
    os.utime(e_json, (future_t, future_t))
    convert_json_to_csv(
        str(empty_dir),
        csv_file=str(tmp_path / "empty_tracking.csv"),
        tracked_csv_file=str(e_tracked),
        fps=30.0,
    )
    with e_tracked.open("r", encoding="utf-8", newline="") as fh:
        all_lines = list(csv.reader(fh))
    assert len(all_lines) == 1  # header only, stale row cleared!
    assert all_lines[0][:2] == ["frame_number", "instance_name"]


# ---------------------------------------------------------------------------
# 8. labelme2coco.py
# ---------------------------------------------------------------------------


def test_labelme2coco_mask_keypoints_and_root_prefixed_copies(tmp_path: Path) -> None:
    pytest.importorskip("pycocotools.mask")
    from annolid.annotation import labelme2coco

    src = tmp_path / "lm_src"
    src.mkdir()
    mask_patch = np.ones((40, 50), dtype=np.uint8)
    mask_b64 = _encode_labelme_mask_b64(mask_patch)

    for stem in ("f0", "f1"):
        _make_png(src / f"{stem}.png", size=(100, 80))
        (src / f"{stem}.json").write_text(
            json.dumps(
                {
                    "version": "5.5.0",
                    "imagePath": f"{stem}.png",
                    "imageWidth": 100,
                    "imageHeight": 80,
                    "shapes": [
                        {
                            "label": "mouse",
                            "shape_type": "mask",
                            "points": [[10, 10], [60, 50]],
                            "mask": mask_b64,
                            "group_id": 1,
                        },
                        {
                            "label": "nose",
                            "shape_type": "point",
                            "points": [[20, 20]],
                            "group_id": 1,
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )

    out = tmp_path / "coco_out"
    list(
        labelme2coco.convert(
            str(src),
            str(out),
            labels_file=None,
            train_valid_split=0.5,
            output_mode="keypoints",
        )
    )

    sub_train = json.loads(
        (out / "train" / "annotations.json").read_text(encoding="utf-8")
    )
    sub_valid = json.loads(
        (out / "valid" / "annotations.json").read_text(encoding="utf-8")
    )
    root_train = json.loads(
        (out / "annotations_train.json").read_text(encoding="utf-8")
    )
    root_valid = json.loads(
        (out / "annotations_valid.json").read_text(encoding="utf-8")
    )

    # Subdir copies remain relative to train/ and valid/
    assert sub_train["images"][0]["file_name"].startswith("JPEGImages/")
    assert sub_valid["images"][0]["file_name"].startswith("JPEGImages/")
    # Root copies are prefixed with train/ and valid/ and resolve to real images on disk
    assert root_train["images"][0]["file_name"].startswith("train/JPEGImages/")
    assert root_valid["images"][0]["file_name"].startswith("valid/JPEGImages/")
    assert (out / root_train["images"][0]["file_name"]).is_file()
    assert (out / root_valid["images"][0]["file_name"]).is_file()

    # Mask was decoded (real ~50x40 area >> tiny keypoint-only box)
    ann = sub_train["annotations"][0]
    assert ann["area"] >= 1500.0
    assert ann["num_keypoints"] == 1
    assert ann["segmentation"]


# ---------------------------------------------------------------------------
# 9. coco2yolo.py
# ---------------------------------------------------------------------------


def test_coco2yolo_uncompressed_rle_cat0_collisions_and_yaml(tmp_path: Path) -> None:
    pytest.importorskip("pycocotools.mask")
    from annolid.annotation.coco2yolo import create_dataset

    coco_dir = tmp_path / "coco"
    _make_png(coco_dir / "cam1" / "frame.png", size=(40, 30), color=(255, 0, 0))
    _make_png(coco_dir / "cam2" / "frame.png", size=(40, 30), color=(0, 0, 255))

    # Build uncompressed COCO RLE for a 10x10 square inside 30x40
    mask = np.zeros((30, 40), dtype=np.uint8)
    mask[5:15, 10:20] = 1
    flat = mask.flatten(order="F")
    counts: list[int] = []
    cur = 0
    run = 0
    for px in flat:
        if int(px) == cur:
            run += 1
        else:
            counts.append(run)
            cur = int(px)
            run = 1
    counts.append(run)
    uncompressed_rle = {"size": [30, 40], "counts": counts}

    ann_path = coco_dir / "annotations.json"
    ann_path.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "cam1/frame.png", "width": 40, "height": 30},
                    {"id": 2, "file_name": "cam2/frame.png", "width": 40, "height": 30},
                ],
                # Valid category_id == 0 named "mouse: A" must be preserved!
                "categories": [
                    {"id": 0, "name": "mouse: A"},
                    {"id": 1, "name": "rat"},
                ],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 0,
                        "bbox": [10, 5, 10, 10],
                        "segmentation": uncompressed_rle,
                    },
                    {
                        "id": 2,
                        "image_id": 2,
                        "category_id": 1,
                        "bbox": [5, 5, 10, 10],
                        "segmentation": [[5, 5, 15, 5, 15, 15, 5, 15]],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "yolo_out"
    names = create_dataset(str(ann_path), str(out_dir), is_segmentation=True)
    assert names == ["mouse: A", "rat"]

    # data.yaml must parse cleanly via yaml.safe_load even with ": " in class name
    parsed_yaml = yaml.safe_load((out_dir / "data.yaml").read_text(encoding="utf-8"))
    assert parsed_yaml["nc"] == 2
    assert parsed_yaml["names"] == ["mouse: A", "rat"]

    # Colliding basenames across cam1/ and cam2/ must not overwrite each other
    out_imgs = sorted((out_dir / "train" / "images").glob("*.png"))
    out_lbls = sorted((out_dir / "train" / "labels").glob("*.txt"))
    assert len(out_imgs) == 2
    assert len(out_lbls) == 2
    lbl_by_name = {
        p.stem: p.read_text(encoding="utf-8").strip().split() for p in out_lbls
    }
    assert lbl_by_name["cam1_frame"][0] == "0"
    assert len(lbl_by_name["cam1_frame"]) >= 7  # decoded uncompressed RLE polygon
    assert lbl_by_name["cam2_frame"][0] == "1"

    # Explicit background category with id=0 is excluded
    bg_ann = coco_dir / "bg_annotations.json"
    bg_ann.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "cam1/frame.png", "width": 40, "height": 30}
                ],
                "categories": [
                    {"id": 0, "name": "_background_"},
                    {"id": 1, "name": "mouse"},
                ],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 0, "bbox": [1, 1, 5, 5]},
                    {"id": 2, "image_id": 1, "category_id": 1, "bbox": [5, 5, 10, 10]},
                ],
            }
        ),
        encoding="utf-8",
    )
    bg_out = tmp_path / "yolo_bg"
    bg_names = create_dataset(str(bg_ann), str(bg_out), is_segmentation=False)
    assert bg_names == ["mouse"]
    bg_lines = (
        (bg_out / "train" / "labels" / "frame.txt")
        .read_text(encoding="utf-8")
        .strip()
        .splitlines()
    )
    assert len(bg_lines) == 1
    assert bg_lines[0].startswith("0 ")


# ---------------------------------------------------------------------------
# 10. annotation_store.py
# ---------------------------------------------------------------------------


def test_annotation_store_cached_records_snapshot_is_thread_safe(
    tmp_path: Path,
) -> None:
    from annolid.utils.annotation_store import AnnotationStore

    store_path = tmp_path / "clip_annotations.ndjson"
    store = AnnotationStore(store_path)
    for i in range(5):
        store.append_frame({"frame": i, "shapes": [{"label": f"mouse_{i}"}]})

    # Warm full records cache
    loaded = store.iter_records()
    assert len(loaded) == 5

    snap = store._cached_records_or_empty()
    assert len(snap) == 5
    snap[9999] = {"frame": 9999, "shapes": []}
    assert 9999 not in store._cached_records_or_empty()

    errors: list[BaseException] = []
    stop = threading.Event()

    def _writer() -> None:
        try:
            for idx in range(5, 80):
                store.append_frame(
                    {"frame": idx, "shapes": [{"label": "target_needle"}]}
                )
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)
        finally:
            stop.set()

    def _reader() -> None:
        try:
            while not stop.is_set():
                store.scan_records_containing_bytes([b"target_needle"])
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t_w = threading.Thread(target=_writer)
    t_r = threading.Thread(target=_reader)
    t_r.start()
    t_w.start()
    t_w.join()
    t_r.join()
    assert errors == []


# ---------------------------------------------------------------------------
# 11. keypoints.py & fix_shapes.py
# ---------------------------------------------------------------------------


def test_keypoints_save_labels_preserves_otherdata_caption_imagedata(
    tmp_path: Path,
) -> None:
    from annolid.annotation.keypoints import save_labels
    from annolid.gui.shape import Shape
    from annolid.utils.annotation_store import AnnotationStore

    img_b64 = _make_png_b64(size=(32, 24))

    # Case 1: Frame-numbered JSON merged into AnnotationStore + persisted JSON
    frame_json = tmp_path / f"{tmp_path.name}_000000000.json"
    frame_json.write_text(
        json.dumps(
            {
                "version": "5.5.0",
                "flags": {},
                "imagePath": "frame0.png",
                "imageHeight": 24,
                "imageWidth": 32,
                "caption": "grooming bout",
                "imageData": img_b64,
                "custom_meta": {"trial": 42},
                "shapes": [
                    {
                        "label": "existing_poly",
                        "shape_type": "polygon",
                        "points": [[1, 1], [10, 1], [10, 10]],
                        "flags": {},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    pt = Shape(label="nose", shape_type="point", flags={})
    pt.points = [[5.0, 5.0]]
    save_labels(
        filename=str(frame_json),
        imagePath="frame0.png",
        label_list=[pt],
        height=24,
        width=32,
        persist_json=True,
        merge_existing=True,
    )
    saved_frame = json.loads(frame_json.read_text(encoding="utf-8"))
    assert saved_frame["caption"] == "grooming bout"
    assert saved_frame["imageData"] == img_b64
    assert saved_frame["custom_meta"] == {"trial": 42}

    store_rec = AnnotationStore.for_frame_path(frame_json).get_frame(0)
    assert store_rec is not None
    assert store_rec["caption"] == "grooming bout"
    assert store_rec["imageData"] == img_b64
    assert store_rec["otherData"]["custom_meta"] == {"trial": 42}

    # Case 2: Non-frame fallback JSON (no trailing digits)
    non_frame = tmp_path / "sample.json"
    non_frame.write_text(
        json.dumps(
            {
                "version": "5.5.0",
                "flags": {},
                "imagePath": "sample.png",
                "imageHeight": 24,
                "imageWidth": 32,
                "caption": "static sample",
                "imageData": img_b64,
                "experiment_id": "exp_99",
                "shapes": [],
            }
        ),
        encoding="utf-8",
    )
    save_labels(
        filename=str(non_frame),
        imagePath="sample.png",
        label_list=[pt],
        height=24,
        width=32,
        merge_existing=True,
    )
    saved_nf = json.loads(non_frame.read_text(encoding="utf-8"))
    assert saved_nf["caption"] == "static sample"
    assert saved_nf["imageData"] == img_b64
    assert saved_nf["experiment_id"] == "exp_99"
    assert any(s["label"] == "nose" for s in saved_nf["shapes"])


def test_fix_shapes_normalizes_windows_paths_and_preserves_stubs(
    tmp_path: Path,
) -> None:
    from annolid.annotation.fix_shapes import fix_image_path
    from annolid.utils.annotation_store import AnnotationStore

    anno_dir = tmp_path / "clip"
    anno_dir.mkdir()

    win_json = anno_dir / "frame_0001.json"
    win_json.write_text(
        json.dumps({"imagePath": r"C:\Users\lab\data\frame_0001.png", "shapes": []}),
        encoding="utf-8",
    )

    # Create a real AnnotationStore stub file
    stub_json = anno_dir / "clip_000000000.json"
    store = AnnotationStore.for_frame_path(stub_json)
    rec = {
        "frame": 0,
        "imagePath": r"C:\Users\lab\clip_000000000.png",
        "imageHeight": 20,
        "imageWidth": 20,
        "shapes": [{"label": "m", "points": [[1, 1], [5, 1], [5, 5]]}],
    }
    store.append_frame(rec)
    store.write_stub(stub_json, 0, rec)
    stub_before = stub_json.read_text(encoding="utf-8")

    updated = fix_image_path(anno_dir)
    assert updated == 1
    assert (
        json.loads(win_json.read_text(encoding="utf-8"))["imagePath"]
        == "frame_0001.png"
    )
    # Stub file must remain untouched!
    assert stub_json.read_text(encoding="utf-8") == stub_before


# ---------------------------------------------------------------------------
# 12. svg_import.py & svg_export.py
# ---------------------------------------------------------------------------


def test_svg_import_multi_subpath_split_and_truncated_path_guard() -> None:
    from annolid.io.vector.svg_import import (
        flatten_svg_path,
        flatten_svg_subpaths,
        import_svg_string,
    )

    svg_text = """
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
      <path id="islands" d="M 0 0 L 10 0 L 10 10 Z M 50 50 L 60 50 L 60 60 Z" />
      <path id="mixed" d="M 0 0 L 10 0 m 20 20 l 10 0 l 0 10 z" />
    </svg>
    """
    doc = import_svg_string(svg_text)
    islands = [s for s in doc.shapes if s.label == "islands"]
    assert len(islands) == 2
    assert [s.id for s in islands] == ["islands_1", "islands_2"]
    assert all(s.kind == "polygon" for s in islands)
    # First polygon stays near (0..10), second near (50..60) — no cross-bridge!
    assert max(x for x, _ in islands[0].points) <= 10.0
    assert min(x for x, _ in islands[1].points) >= 50.0

    mixed = [s for s in doc.shapes if s.label == "mixed"]
    assert len(mixed) == 2
    assert mixed[0].kind == "polyline"
    assert mixed[1].kind == "polygon"

    # Relative m after open path (current=(10,0) -> (30,20))
    subpaths = flatten_svg_subpaths("M 0 0 L 10 0 m 20 20 l 10 0 l 0 10 z")
    assert len(subpaths) == 2
    assert subpaths[1][0] == (30.0, 20.0)

    # Truncated / malformed SVG paths raise ValueError instead of IndexError
    for bad_d in ("M 10", "M 0 0 L 5", "M 0 0 C 1 2 3", "M 0 0 L 10 Z"):
        with pytest.raises(ValueError):
            flatten_svg_path(bad_d)


def test_svg_export_labelme_top_level_overlay_and_locked(tmp_path: Path) -> None:
    from annolid.gui.label_file import LabelFile
    from annolid.gui.overlay import OverlayDocument, OverlayTransform, VectorShape
    from annolid.io.vector.svg_export import export_overlay_document_labelme

    doc = OverlayDocument(
        source_path="/tmp/atlas.svg",
        source_kind="svg",
        layer_name="atlas_layer",
        transform=OverlayTransform(tx=4.0, ty=5.0),
        shapes=[
            VectorShape(
                id="s_locked",
                kind="polygon",
                points=[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)],
                label="locked_region",
                locked=True,
            ),
            VectorShape(
                id="s_open",
                kind="polygon",
                points=[(20.0, 20.0), (30.0, 20.0), (30.0, 30.0)],
                label="open_region",
                locked=False,
            ),
        ],
    )
    out = export_overlay_document_labelme(doc, tmp_path / "overlay.labelme.json")
    payload = json.loads(out.read_text(encoding="utf-8"))

    # Top-level "overlay" key AND backward-compatible "otherData.overlay"
    assert payload["overlay"]["source_path"] == "/tmp/atlas.svg"
    assert payload["overlay"]["transform"]["tx"] == 4.0
    assert payload["otherData"]["overlay"]["transform"]["tx"] == 4.0

    # "locked": True serialized when locked, omitted when unlocked
    assert payload["shapes"][0]["locked"] is True
    assert "locked" not in payload["shapes"][1]

    # LabelFile.load exposes top-level "overlay" directly under otherData["overlay"]
    lf = LabelFile(str(out))
    assert lf.otherData["overlay"]["source_path"] == "/tmp/atlas.svg"
    assert lf.shapes[0]["locked"] is True
    assert lf.shapes[1]["locked"] is False
