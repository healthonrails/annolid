from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from annolid.utils.annotation_store import (
    AnnotationStore,
    AnnotationStoreError,
)


# ---------------------------------------------------------------------------
# 1. AnnotationStore fixes
# ---------------------------------------------------------------------------


def test_annotation_store_no_deadlock_between_flush_and_mutators(
    tmp_path: Path,
) -> None:
    store_path = tmp_path / "clip" / "clip_annotations.ndjson"
    store = AnnotationStore(store_path)
    store.put_frames({i: {"shapes": [{"label": f"init_{i}"}]} for i in range(10)})

    errors: list[BaseException] = []
    stop = threading.Event()

    def _buffered_writer() -> None:
        try:
            with store.buffered_writer(
                flush_every=4, flush_interval_s=0.01, auto_compact=False
            ):
                for idx in range(40):
                    store.put_frame(
                        idx % 15,
                        {"shapes": [{"label": f"buf_{idx}"}]},
                    )
                    if idx % 3 == 0:
                        AnnotationStore.flush_active_buffers(store_path)
        except BaseException as exc:
            errors.append(exc)
        finally:
            stop.set()

    def _mutators() -> None:
        try:
            step = 0
            while not stop.is_set() and step < 25:
                step += 1
                try:
                    store.update_frames({0: {"shapes": [{"label": f"upd_{step}"}]}})
                except AnnotationStoreError:
                    pass
                store.compact(min_redundant_lines=1)
                store.remove_frames_after(100)
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_buffered_writer)
    t2 = threading.Thread(target=_mutators)
    t1.start()
    t2.start()
    t1.join(timeout=15.0)
    t2.join(timeout=15.0)

    assert not t1.is_alive(), "Buffered writer deadlocked!"
    assert not t2.is_alive(), "Store mutator thread deadlocked!"
    assert errors == []


def test_annotation_store_ensure_metadata_does_not_flush_when_flag_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_path = tmp_path / "clip" / "clip_annotations.ndjson"
    store = AnnotationStore(store_path)
    store.put_frame(0, {"shapes": [{"label": "a"}]})

    flush_calls = {"count": 0}
    orig_flush = AnnotationStore._flush_active_buffers_for_path

    def _tracking_flush(cls, path: Path) -> int:
        flush_calls["count"] += 1
        return orig_flush(path)

    monkeypatch.setattr(
        AnnotationStore,
        "_flush_active_buffers_for_path",
        classmethod(_tracking_flush),
    )

    with store._store_write_lock():
        store._ensure_explicit_frame_metadata(_flush_buffers=False)
    assert flush_calls["count"] == 0


def test_annotation_store_get_frames_fast_preserves_buffered_on_legacy_frameless(
    tmp_path: Path,
) -> None:
    store_dir = tmp_path / "legacy"
    store_dir.mkdir()
    store_path = store_dir / "legacy_annotations.ndjson"
    # Legacy frameless row (maps to frame 0).
    store_path.write_text(
        json.dumps({"shapes": [{"label": "legacy_zero"}], "imageHeight": 10}) + "\n",
        encoding="utf-8",
    )
    AnnotationStore.invalidate_cache(store_path)
    store = AnnotationStore(store_path)

    with store.buffered_writer(
        flush_every=100, flush_interval_s=60.0, auto_compact=False
    ):
        store.put_frame(5, {"shapes": [{"label": "buffered_five"}]})
        fetched = store.get_frames_fast([0, 5])
        assert set(fetched.keys()) == {0, 5}
        assert fetched[0]["shapes"][0]["label"] == "legacy_zero"
        assert fetched[5]["shapes"][0]["label"] == "buffered_five"


def test_annotation_store_scan_records_containing_bytes_enforces_needles_without_predicate(
    tmp_path: Path,
) -> None:
    # 1. Warm cache + active buffer path
    store_path = tmp_path / "scan" / "scan_annotations.ndjson"
    store = AnnotationStore(store_path)
    store.put_frames(
        {
            0: {"shapes": [{"label": "alpha"}], "flags": {}},
            1: {"shapes": [{"label": "target_token"}], "flags": {}},
        }
    )
    # Warm full cache.
    assert len(store.iter_records()) == 2
    warm_hits = store.scan_records_containing_bytes((b"target_token",))
    assert set(warm_hits.keys()) == {1}

    # Active buffer clears needle from frame 1 and adds needle to frame 2.
    with store.buffered_writer(
        flush_every=100, flush_interval_s=60.0, auto_compact=False
    ):
        store.put_frame(1, {"shapes": [{"label": "cleared"}], "flags": {}})
        store.put_frame(2, {"shapes": [{"label": "target_token"}], "flags": {}})
        store.put_frame(3, {"shapes": [{"label": "other"}], "flags": {}})
        buffered_hits = store.scan_records_containing_bytes((b"target_token",))
        assert set(buffered_hits.keys()) == {2}

    # 2. Non-existent store on disk with only active buffers.
    mem_store = AnnotationStore(tmp_path / "memonly" / "memonly_annotations.ndjson")
    with mem_store.buffered_writer(
        flush_every=100, flush_interval_s=60.0, auto_compact=False
    ):
        mem_store.put_frame(10, {"shapes": [{"label": "needle_yes"}]})
        mem_store.put_frame(11, {"shapes": [{"label": "unrelated"}]})
        mem_hits = mem_store.scan_records_containing_bytes((b"needle_yes",))
        assert set(mem_hits.keys()) == {10}

    # 3. Legacy frameless store path.
    legacy_dir = tmp_path / "legacy_scan"
    legacy_dir.mkdir()
    legacy_path = legacy_dir / "legacy_scan_annotations.ndjson"
    legacy_path.write_text(
        "\n".join(
            [
                json.dumps({"shapes": [{"label": "no_match"}]}),
                json.dumps({"shapes": [{"label": "legacy_needle"}]}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    AnnotationStore.invalidate_cache(legacy_path)
    legacy_store = AnnotationStore(legacy_path)
    legacy_hits = legacy_store.scan_records_containing_bytes((b"legacy_needle",))
    assert set(legacy_hits.keys()) == {1}


def test_annotation_store_remove_frames_matching_cleans_tmp_and_raises_on_write_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_dir = tmp_path / "prune_err"
    store_dir.mkdir()
    store_path = store_dir / "prune_err_annotations.ndjson"
    store = AnnotationStore(store_path)
    store.put_frames({i: {"shapes": [{"label": f"f{i}"}]} for i in range(4)})
    original_bytes = store_path.read_bytes()

    real_ntf = __import__("tempfile").NamedTemporaryFile

    class _FailingWriter:
        def __init__(self, wrapped):
            self._wrapped = wrapped
            self.name = wrapped.name

        def __enter__(self):
            self._wrapped.__enter__()
            return self

        def __exit__(self, *exc):
            return self._wrapped.__exit__(*exc)

        def write(self, _data):
            raise OSError("Simulated ENOSPC")

        def flush(self):
            return None

        def fileno(self):
            return self._wrapped.fileno()

    monkeypatch.setattr(
        "annolid.utils.annotation_store.tempfile.NamedTemporaryFile",
        lambda *args, **kwargs: _FailingWriter(real_ntf(*args, **kwargs)),
    )

    with pytest.raises(AnnotationStoreError, match="ENOSPC"):
        store.remove_frames_after(1)

    assert list(store_dir.glob("*.tmp")) == []
    assert store_path.read_bytes() == original_bytes


def test_annotation_store_write_session_close_retains_buffers_on_flush_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_path = tmp_path / "sess_err" / "sess_err_annotations.ndjson"
    store = AnnotationStore(store_path)

    orig_write = AnnotationStore._write_encoded_frames_to_disk
    should_fail = {"flag": True}

    def _flaky_write(self, entries):
        if should_fail["flag"]:
            raise OSError("Simulated transient disk failure")
        return orig_write(self, entries)

    monkeypatch.setattr(AnnotationStore, "_write_encoded_frames_to_disk", _flaky_write)

    session = store.buffered_writer(
        flush_every=100, flush_interval_s=60.0, auto_compact=False
    )
    with pytest.raises(OSError, match="transient disk failure"):
        with session:
            store.put_frame(7, {"shapes": [{"label": "keep_me"}]})

    # Unflushed buffer must still be retained and visible to reads & retry.
    assert session.buffered_count == 1
    assert store.get_frame_fast(7)["shapes"][0]["label"] == "keep_me"

    # Once disk recovers, retrying flush persists the data and cleans up session state.
    should_fail["flag"] = False
    flushed = session.flush()
    assert flushed == 1
    assert session.buffered_count == 0
    assert AnnotationStore._active_buffers_for_path(store_path) == []
    assert store.get_frame(7)["shapes"][0]["label"] == "keep_me"


def test_annotation_store_migration_in_memory_rechecks_stat_and_deletion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_dir = tmp_path / "mig_mem"
    store_dir.mkdir()
    store_path = store_dir / "mig_mem_annotations.ndjson"
    store_path.write_text(
        json.dumps({"shapes": [{"label": "v1_frameless"}]}) + "\n",
        encoding="utf-8",
    )
    AnnotationStore.invalidate_cache(store_path)
    store = AnnotationStore(store_path)

    deny = {"flag": True}
    orig_atomic = store._write_lines_atomically

    def _maybe_deny(lines):
        if deny["flag"]:
            raise PermissionError("locked")
        return orig_atomic(lines)

    monkeypatch.setattr(store, "_write_lines_atomically", _maybe_deny)

    first = store.get_frame(0)
    assert first is not None and first["shapes"][0]["label"] == "v1_frameless"
    assert store.has_cached_index() is True

    # Externally replace file with updated explicit-frame content.
    deny["flag"] = False
    replacement = tmp_path / "replacement.ndjson"
    replacement.write_text(
        json.dumps({"frame": 0, "shapes": [{"label": "v2_replaced_on_disk"}]}) + "\n",
        encoding="utf-8",
    )
    replacement.replace(store_path)

    assert store.has_cached_index() is False
    updated = store.get_frame(0)
    assert (
        updated is not None and updated["shapes"][0]["label"] == "v2_replaced_on_disk"
    )

    # Delete store completely — must NOT keep serving stale in-memory cache.
    store_path.unlink()
    assert store.get_frame(0) is None
    assert store.iter_records() == {}


# ---------------------------------------------------------------------------
# 2. Keypoints save_labels / to_labelme
# ---------------------------------------------------------------------------


def test_save_labels_protects_non_png_image_and_respects_merge_existing(
    tmp_path: Path,
) -> None:
    from annolid.annotation.keypoints import save_labels
    from annolid.gui.shape import Shape

    jpg_dir = tmp_path / "my.png.dataset"
    jpg_dir.mkdir()
    jpg_path = jpg_dir / "sample.jpg"
    jpg_bytes = b"\xff\xd8\xff\xe0fake-jpeg-bytes"
    jpg_path.write_bytes(jpg_bytes)

    s1 = Shape(label="old_pt", shape_type="point", flags={})
    s1.addPoint((1.0, 2.0))
    s2 = Shape(label="new_pt", shape_type="point", flags={})
    s2.addPoint((3.0, 4.0))

    # Passing the image path itself as output JSON must fail without touching the image.
    with pytest.raises(ValueError, match="Refusing to overwrite image file"):
        save_labels(str(jpg_path), str(jpg_path), [s1], 10, 10)
    assert jpg_path.read_bytes() == jpg_bytes

    # Relative imagePath matching filename must also be rejected.
    with pytest.raises(ValueError, match="Refusing to overwrite image file"):
        save_labels(str(jpg_path), jpg_path.name, [s1], 10, 10)
    assert jpg_path.read_bytes() == jpg_bytes

    # Non-frame filename (`frame_number is None`) respects merge_existing=False.
    json_out = jpg_dir / "sample.json"
    save_labels(str(json_out), jpg_path.name, [s1], 10, 10, merge_existing=False)
    save_labels(str(json_out), jpg_path.name, [s2], 10, 10, merge_existing=False)
    loaded = json.loads(json_out.read_text(encoding="utf-8"))
    assert [sh["label"] for sh in loaded["shapes"]] == ["new_pt"]
    assert jpg_path.read_bytes() == jpg_bytes


def test_to_labelme_single_animal_preserves_jpeg_and_writes_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cv2
    import pandas as pd
    from annolid.annotation.keypoints import to_labelme

    img_path = tmp_path / "frame_a.jpg"
    img = np.full((16, 20, 3), 120, dtype=np.uint8)
    assert cv2.imwrite(str(img_path), img)
    orig_bytes = img_path.read_bytes()

    cols = pd.MultiIndex.from_tuples(
        [("scorer1", "nose", "x"), ("scorer1", "nose", "y")]
    )
    df = pd.DataFrame([[5.0, 6.0]], index=["frame_a.jpg"], columns=cols)
    monkeypatch.setattr(pd, "read_hdf", lambda *_args, **_kwargs: df)

    to_labelme(str(tmp_path), "dummy.h5", multiple_animals=False)

    assert img_path.read_bytes() == orig_bytes
    json_path = tmp_path / "frame_a.json"
    assert json_path.is_file()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert [s["label"] for s in payload["shapes"]] == ["nose"]


# ---------------------------------------------------------------------------
# 3. _install_file samefile + labelme_collection / coco / label_index_yolo
# ---------------------------------------------------------------------------


def test_install_file_samefile_preserves_source_across_all_dataset_modules(
    tmp_path: Path,
) -> None:
    from annolid.datasets.builders.label_index_yolo import (
        _install_file as idx_install,
    )
    from annolid.datasets.coco import _install_file as coco_install
    from annolid.datasets.labelme_collection import _install_file as lm_install

    sample = tmp_path / "important.png"
    payload = b"precious-user-image-data"
    sample.write_bytes(payload)

    lm_install(sample, sample, mode="copy", overwrite=True)
    assert sample.read_bytes() == payload

    coco_install(sample, sample, mode="hardlink")
    assert sample.read_bytes() == payload

    idx_install(sample, sample, mode="copy")
    assert sample.read_bytes() == payload


def test_labelme_collection_write_index_overwrites_and_split_keeps_train_nonempty(
    tmp_path: Path,
) -> None:
    from annolid.datasets.labelme_collection import (
        iter_label_index_records,
        split_labelme_pairs,
        write_labelme_index,
    )

    pairs_run1: list[tuple[Path, Path]] = []
    for grp in ("g1", "g2"):
        gdir = tmp_path / grp
        gdir.mkdir()
        for i in range(3):
            img = gdir / f"f{i}.png"
            js = gdir / f"f{i}.json"
            img.write_bytes(b"img")
            js.write_text(
                json.dumps(
                    {
                        "shapes": [
                            {"label": "m", "points": [[0, 0]], "shape_type": "point"}
                        ],
                        "imagePath": img.name,
                    }
                ),
                encoding="utf-8",
            )
            pairs_run1.append((js, img))

    # Re-running write_labelme_index overwrites instead of appending duplicates.
    index_file = tmp_path / "split.jsonl"
    write_labelme_index(pairs_run1[:2], index_file=index_file, source="run1")
    write_labelme_index(pairs_run1[2:3], index_file=index_file, source="run2")
    records = list(iter_label_index_records(index_file))
    assert len(records) == 1
    assert records[0]["source"] == "run2"

    # 1-group dataset must never leave train empty.
    one_group = split_labelme_pairs(
        pairs_run1[:3], val_size=0.3, test_size=0.2, seed=0, group_by="parent"
    )
    assert len(one_group["train"]) == 3
    assert one_group["val"] == []
    assert one_group["test"] == []

    # 2-group dataset with val+test must still reserve train first.
    two_groups = split_labelme_pairs(
        pairs_run1, val_size=0.3, test_size=0.3, seed=0, group_by="parent"
    )
    assert len(two_groups["train"]) == 3
    assert len(two_groups["val"]) + len(two_groups["test"]) == 3


def test_coco_rejects_absolute_and_traversal_file_names(tmp_path: Path) -> None:
    from annolid.datasets.coco import _resolve_coco_image_path

    root = tmp_path / "dataset"
    root.mkdir()
    outside = tmp_path / "secret.png"
    outside.write_bytes(b"secret")

    for bad_name in (
        str(outside),
        "../secret.png",
        "..\\secret.png",
        "images/../../secret.png",
        "C:\\Windows\\secret.png",
    ):
        with pytest.raises(ValueError, match="Unsafe COCO image file_name"):
            _resolve_coco_image_path(
                file_name=bad_name,
                root_path=root,
                image_root=root,
            )


def test_label_index_yolo_cancel_and_overwrite_false(tmp_path: Path) -> None:
    from annolid.datasets.builders.label_index_yolo import build_yolo_from_label_index

    src = tmp_path / "src"
    src.mkdir()
    img = src / "clip_000000000.png"
    js = src / "clip_000000000.json"
    img.write_bytes(b"png")
    js.write_text(
        json.dumps(
            {
                "version": "5.5.0",
                "flags": {},
                "shapes": [
                    {
                        "label": "animal",
                        "points": [[0, 0], [5, 0], [5, 5]],
                        "shape_type": "polygon",
                        "flags": {},
                    }
                ],
                "imagePath": img.name,
                "imageHeight": 10,
                "imageWidth": 10,
            }
        ),
        encoding="utf-8",
    )
    index_file = tmp_path / "index.jsonl"
    index_file.write_text(
        json.dumps({"image_path": str(img), "json_path": str(js)}) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    existing_ds = out_dir / "ds"
    existing_ds.mkdir(parents=True)
    sentinel = existing_ds / "keep.txt"
    sentinel.write_text("existing-dataset", encoding="utf-8")

    # 1. stop_event set -> returns cancelled and does NOT touch existing dataset_dir.
    stop_evt = threading.Event()
    stop_evt.set()
    res = build_yolo_from_label_index(
        index_file=index_file,
        output_dir=out_dir,
        dataset_name="ds",
        overwrite=True,
        stop_event=stop_evt,
    )
    assert res["status"] == "cancelled"
    assert res["stopped"] is True
    assert sentinel.read_text(encoding="utf-8") == "existing-dataset"

    # 2. overwrite=False with existing dataset_dir -> raises FileExistsError, no nesting.
    with pytest.raises(FileExistsError):
        build_yolo_from_label_index(
            index_file=index_file,
            output_dir=out_dir,
            dataset_name="ds",
            overwrite=False,
        )
    assert sentinel.read_text(encoding="utf-8") == "existing-dataset"
    assert not (existing_ds / "ds").exists()


# ---------------------------------------------------------------------------
# 4. coco2yolo.py
# ---------------------------------------------------------------------------


def test_coco2yolo_defaults_to_detection_and_blocks_traversal(tmp_path: Path) -> None:
    from annolid.annotation.coco2yolo import create_dataset

    ds_dir = tmp_path / "coco"
    ds_dir.mkdir()
    img_path = ds_dir / "img1.png"
    img_path.write_bytes(b"png")
    ann_path = ds_dir / "annotations.json"
    ann_path.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "img1.png", "width": 100, "height": 50}
                ],
                "categories": [{"id": 1, "name": "mouse"}],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 10]}
                ],
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "yolo_out"
    names = create_dataset(str(ann_path), str(out_dir))
    assert names == ["mouse"]
    txt = (
        (out_dir / "train" / "labels" / "img1.txt").read_text(encoding="utf-8").strip()
    )
    assert txt != ""
    parts = txt.split()
    assert parts[0] == "0"
    assert len(parts) == 5

    # Path traversal must be rejected before copying.
    (tmp_path / "secret.png").write_bytes(b"secret")
    bad_ann = ds_dir / "bad.json"
    bad_ann.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "../secret.png", "width": 100, "height": 50}
                ],
                "categories": [{"id": 1, "name": "mouse"}],
                "annotations": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsafe COCO image file_name"):
        create_dataset(str(bad_ann), str(tmp_path / "yolo_bad"))


# ---------------------------------------------------------------------------
# 5. labelme2yolo.py & pose_behavior_dataset.py
# ---------------------------------------------------------------------------


def test_labelme2yolo_scale_points_handles_none_visibility(tmp_path: Path) -> None:
    from annolid.annotation.labelme2yolo import Labelme2YOLO

    converter = Labelme2YOLO(str(tmp_path), include_visibility=True)
    converter.label_to_id_dict["mouse"] = 0
    shape = {
        "label": "mouse",
        "shape_type": "point",
        "points": [[25.0, 50.0]],
        "flags": {},
    }
    cls_id, coords = converter.scale_points(
        shape, 100, 100, output_fromat="pose", include_visibility=True
    )
    assert cls_id == 0
    assert coords[-1] == 2  # defaults None visibility to VISIBLE (2)


def test_build_pose_behavior_dataset_works_with_class_map_and_schema(
    tmp_path: Path,
) -> None:
    from annolid.datasets.builders.pose_behavior_dataset import (
        build_pose_behavior_dataset,
    )

    src = tmp_path / "ann"
    src.mkdir()
    img = src / "clip_000000000.png"
    js = src / "clip_000000000.json"
    img.write_bytes(b"png")
    js.write_text(
        json.dumps(
            {
                "version": "5.5.0",
                "flags": {},
                "shapes": [
                    {
                        "label": "mouse",
                        "shape_type": "polygon",
                        "points": [[0, 0], [10, 0], [10, 10]],
                        "flags": {},
                    }
                ],
                "imagePath": img.name,
                "imageHeight": 20,
                "imageWidth": 20,
            }
        ),
        encoding="utf-8",
    )
    cmap = tmp_path / "class_map.json"
    cmap.write_text(json.dumps({"mouse": 0}), encoding="utf-8")

    summary = build_pose_behavior_dataset(
        src,
        output_dir=tmp_path / "built",
        class_map_path=cmap,
        val_size=0.0,
        test_size=0.0,
    )
    assert summary["splits"]["train"] == 1
    assert summary["class_counts"]["mouse"] == 1
    assert (tmp_path / "built" / "dataset_summary.json").is_file()


# ---------------------------------------------------------------------------
# 6 & 7. Vector document_import.py & svg_import.py
# ---------------------------------------------------------------------------


def test_document_import_polygon_contains_point_handles_downward_edges() -> None:
    from annolid.io.vector.document_import import _polygon_contains_point

    # Diamond with both upward and downward sloped edges on both winding orders.
    ccw = [(10.0, 0.0), (20.0, 10.0), (10.0, 20.0), (0.0, 10.0)]
    cw = list(reversed(ccw))

    for poly in (ccw, cw):
        assert _polygon_contains_point(poly, 10.0, 10.0) is True
        assert _polygon_contains_point(poly, 14.0, 10.0) is True
        assert _polygon_contains_point(poly, 6.0, 10.0) is True
        assert _polygon_contains_point(poly, 1.0, 1.0) is False
        assert _polygon_contains_point(poly, 19.0, 19.0) is False
        assert _polygon_contains_point(poly, 19.0, 1.0) is False
        assert _polygon_contains_point(poly, 1.0, 19.0) is False


def test_svg_flatten_path_rejects_trailing_numbers_after_z() -> None:
    from annolid.io.vector.svg_import import flatten_svg_path

    with pytest.raises(ValueError, match="Invalid SVG path data"):
        flatten_svg_path("M 0 0 L 10 0 L 10 10 Z 5 5")

    # Multiple subpaths separated by explicit M commands after Z still work.
    pts = flatten_svg_path("M 0 0 L 10 0 L 10 10 Z M 20 20 L 30 20 Z")
    assert len(pts) >= 4


# ---------------------------------------------------------------------------
# 8. tifffile_backend.py
# ---------------------------------------------------------------------------


def test_tifffile_backend_normalized_level_shape_for_planar_rgb() -> None:
    from annolid.io.large_image.tifffile_backend import TiffFileBackend

    planar_cyx = SimpleNamespace(shape=(3, 64, 96), axes="CYX", levels=[])
    assert TiffFileBackend._normalized_level_shape(planar_cyx) == (96, 64)

    planar_syx = SimpleNamespace(shape=(4, 50, 80), axes="SYX", levels=[])
    assert TiffFileBackend._normalized_level_shape(planar_syx) == (80, 50)

    ome_tcyx = SimpleNamespace(shape=(2, 3, 64, 96), axes="TCYX", levels=[])
    assert TiffFileBackend._normalized_level_shape(ome_tcyx) == (96, 64)

    planar_no_axes = SimpleNamespace(shape=(3, 64, 96), axes="", levels=[])
    assert TiffFileBackend._normalized_level_shape(planar_no_axes) == (96, 64)


# ---------------------------------------------------------------------------
# 9. seek_proxy.py
# ---------------------------------------------------------------------------


def test_seek_proxy_prune_gop_plumbing_sync_cache_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import annolid.core.media.seek_proxy as sp

    # 1. Valid proxy whose video stem contains `.tmp.` must NOT be swept.
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    valid_with_tmp = cache_dir / "clip.tmp.final_0123456789abcdef01234567.mp4"
    stale_orphan = cache_dir / "clip_0123456789abcdef01234567.tmp.1234.5678.mp4"
    valid_with_tmp.write_bytes(b"valid-proxy")
    stale_orphan.write_bytes(b"orphan")
    old_ts = time.time() - 7200.0
    os.utime(valid_with_tmp, (old_ts, old_ts))
    os.utime(stale_orphan, (old_ts, old_ts))
    sp._prune_seek_proxy_cache(cache_dir, stale_tmp_age_sec=60.0)
    assert valid_with_tmp.exists()
    assert not stale_orphan.exists()

    # 2. Transient TimeoutExpired/OSError must NOT poison _PASSTHROUGH_SYNC_ARGS_CACHE.
    sp._PASSTHROUGH_SYNC_ARGS_CACHE.clear()
    calls = {"n": 0}

    def _flaky_help(cmd, *_a, **_kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise subprocess.TimeoutExpired(cmd, 5.0)
        return subprocess.CompletedProcess(
            cmd, 0, stdout="  -fps_mode  passthrough", stderr=""
        )

    monkeypatch.setattr(sp.subprocess, "run", _flaky_help)
    assert sp._resolve_passthrough_sync_args("/fake/ffmpeg_transient") == ()
    assert sp._resolve_passthrough_sync_args("/fake/ffmpeg_transient") == (
        "-fps_mode",
        "passthrough",
    )

    # 3. resolve_cached_seek_proxy plumbs `gop` and `max_allowed_gop`.
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    expected_path = sp.seek_proxy_cache_path(video, gop=120, cache_dir=cache_dir)
    assert expected_path is not None
    expected_path.write_bytes(b"cached")
    verify_kwargs: list[dict[str, object]] = []

    def _fake_verify(path, **kwargs):
        verify_kwargs.append({"path": path, **kwargs})
        return True

    monkeypatch.setattr(sp, "verify_seek_proxy", _fake_verify)
    monkeypatch.setenv("ANNOLID_SPARSE_KEYFRAME_SEEK_PROXY", "1")
    hit = sp.resolve_cached_seek_proxy(
        video, expected_frames=1000, gop=120, cache_dir=cache_dir
    )
    assert hit == expected_path
    assert verify_kwargs[-1]["max_allowed_gop"] == 240

    # 4. build_seek_proxy adds `-map 0:v:0`, terminates proc & unlinks tmp on unexpected error.
    captured_cmds: list[list[str]] = []
    terminated = {"flag": False}

    class _FakeProc:
        def __init__(self, cmd):
            captured_cmds.append(list(cmd))
            self.stdout = None
            self.stderr = None
            self.returncode = None
            self._alive = True
            Path(cmd[-1]).write_bytes(b"partial-tmp")

        def poll(self):
            return None if self._alive else 0

        def terminate(self):
            terminated["flag"] = True
            self._alive = False

        def wait(self, timeout=None):
            _ = timeout
            self._alive = False
            return 0

        def kill(self):
            self._alive = False

    monkeypatch.setattr(sp, "resolve_cached_seek_proxy", lambda *_a, **_kw: None)
    monkeypatch.setattr(sp, "_resolve_passthrough_sync_args", lambda _b: ())
    monkeypatch.setattr(
        sp,
        "_proxy_encoder_candidates",
        lambda *_a, **_kw: [("libx264", ["-c:v", "libx264"])],
    )
    monkeypatch.setattr(sp.subprocess, "Popen", lambda cmd, **_kw: _FakeProc(cmd))
    monkeypatch.setattr(
        sp.time, "sleep", lambda _s: (_ for _ in ()).throw(RuntimeError("boom"))
    )

    with pytest.raises(RuntimeError, match="boom"):
        sp.build_seek_proxy(
            video,
            expected_frames=100,
            cache_dir=cache_dir,
            ffmpeg_binary="/fake/ffmpeg",
        )
    assert captured_cmds and "-map" in captured_cmds[0] and "0:v:0" in captured_cmds[0]
    assert terminated["flag"] is True
    assert [p for p in cache_dir.iterdir() if sp._TMP_PROXY_RE.search(p.name)] == []


# ---------------------------------------------------------------------------
# 10. utils/videos.py & core/media/video.py
# ---------------------------------------------------------------------------


@pytest.mark.skipif(os.name == "nt", reason="POSIX select/non-blocking pipe test")
def test_utils_videos_posix_nonblocking_cancel_and_eof_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import annolid.utils.videos as videos_mod

    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()
    (in_dir / "clip.mp4").write_bytes(b"fake")

    monkeypatch.setattr(videos_mod, "get_video_fps", lambda _p: 30.0)
    monkeypatch.setattr(videos_mod, "_probe_video_duration_ms", lambda _p: 10000)
    monkeypatch.setattr(videos_mod, "_resolve_ffmpeg_binary", lambda: "ffmpeg")
    monkeypatch.setenv("ANNOLID_FFMPEG_CANCEL_POLL_INTERVAL", "0.02")

    # Spawn a real Python child that closes stderr (EOF), writes partial stdout
    # WITHOUT a newline, and sleeps — old code spun at 100% CPU or blocked in readline().
    child_code = (
        "import sys, time; "
        "sys.stderr.close(); "
        "sys.stdout.write('partial_no_newline'); "
        "sys.stdout.flush(); "
        "time.sleep(15)"
    )
    real_popen = subprocess.Popen
    created_procs: list[subprocess.Popen[str]] = []

    def _spawn_child(_cmd, **kwargs):
        proc = real_popen([sys.executable, "-c", child_code], **kwargs)
        created_procs.append(proc)
        return proc

    monkeypatch.setattr(videos_mod.subprocess, "Popen", _spawn_child)

    start_ts = time.perf_counter()

    def _cancel_soon() -> bool:
        return (time.perf_counter() - start_ts) >= 0.08

    with pytest.raises(RuntimeError, match="cancelled"):
        videos_mod.compress_and_rescale_video(
            str(in_dir),
            str(out_dir),
            scale_factor=0.5,
            fps=15.0,
            cancel_callback=_cancel_soon,
        )

    elapsed = time.perf_counter() - start_ts
    assert elapsed < 3.0, f"Cancel blocked for {elapsed:.2f}s"
    assert len(created_procs) == 1
    proc = created_procs[0]
    assert proc.poll() is not None
    assert proc.stdout is not None and proc.stdout.closed
    assert proc.stderr is not None and proc.stderr.closed


def test_core_video_cancelled_cursor_first_frame_copy_and_fps_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import annolid.core.media.video as video_mod
    from annolid.core.media.video import (
        CV2Video,
        FrameLoadCancelled,
        get_video_fps,
        read_capture_frame_bgr,
    )

    # 1. After cap.grab drifts and falls back to explicit seek, cancellation must
    # report current_frame=None instead of stale expected_next.
    class _DriftingCap:
        def __init__(self) -> None:
            self.pos = 10

        def grab(self) -> bool:
            self.pos += 2  # causes drift mismatch
            return True

        def get(self, prop: int) -> float:
            if prop == video_mod.cv2.CAP_PROP_POS_FRAMES:
                return float(self.pos)
            return 0.0

        def set(self, prop: int, value: float) -> bool:
            if prop == video_mod.cv2.CAP_PROP_POS_FRAMES:
                self.pos = int(value)
            return True

        def read(self):
            return False, None

    cap = _DriftingCap()
    cancel_flag = {"now": False}

    def _cancel_on_fallback() -> bool:
        if cap.pos != 10:
            cancel_flag["now"] = True
        return cancel_flag["now"]

    with pytest.raises(FrameLoadCancelled) as exc_info:
        read_capture_frame_bgr(
            cap,
            13,
            expected_next=10,
            max_forward_grab_skip=16,
            should_cancel=_cancel_on_fallback,
        )
    assert exc_info.value.current_frame is None

    # 2. CV2Video.get_first_frame() returns a copy, not internal cache reference.
    v = CV2Video.__new__(CV2Video)
    v._lock = threading.RLock()
    v._cache_first_frame = True
    v._first_frame = np.full((4, 4, 3), 42, dtype=np.uint8)
    first_copy = v.get_first_frame()
    first_copy[:] = 0
    assert int(v._first_frame[0, 0, 0]) == 42

    # 3. get_video_fps() releases VideoCapture in finally even when cap.get() raises.
    released = {"flag": False}

    class _BrokenCap:
        def isOpened(self) -> bool:
            return True

        def get(self, _prop: int):
            raise RuntimeError("broken decoder")

        def release(self) -> None:
            released["flag"] = True

    monkeypatch.setattr(
        video_mod.subprocess,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(FileNotFoundError()),
    )
    monkeypatch.setattr(video_mod.cv2, "VideoCapture", lambda _p: _BrokenCap())
    assert get_video_fps("dummy.mp4") is None
    assert released["flag"] is True


# ---------------------------------------------------------------------------
# 11. polygon_features.py & polygon_utils.py
# ---------------------------------------------------------------------------


def test_polygon_perimeter_and_resample_close_contour() -> None:
    from annolid.datasets.polygon_utils import polygon_perimeter, resample_polygon

    square = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]
    assert polygon_perimeter(square) == pytest.approx(40.0)

    # Already-closed polygon must give the same perimeter.
    closed_square = square + [[0.0, 0.0]]
    assert polygon_perimeter(closed_square) == pytest.approx(40.0)

    # 4-point resample of a square yields the 4 corners cleanly.
    resampled4 = resample_polygon(square, 4)
    assert resampled4 == [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]

    # 8-point resample includes midpoint (0, 5) on the closing edge (0,10)->(0,0).
    resampled8 = resample_polygon(square, 8)
    assert len(resampled8) == 8
    assert resampled8[-1] == pytest.approx([0.0, 5.0])


def test_polygon_features_normalize_preserves_inter_animal_spatial_features(
    tmp_path: Path,
) -> None:
    from annolid.datasets.polygon_features import create_dataset

    vid_dir = tmp_path / "video_1"
    vid_dir.mkdir()
    for frame_idx, offset in ((0, 0.0), (1, 10.0)):
        payload = {
            "flags": {"chase": True},
            "shapes": [
                {
                    "label": "intruder",
                    "shape_type": "polygon",
                    "points": [
                        [offset, 0.0],
                        [offset + 10.0, 0.0],
                        [offset + 10.0, 6.0],
                        [offset, 6.0],
                    ],
                },
                {
                    "label": "resident",
                    "shape_type": "polygon",
                    "points": [
                        [100.0, 0.0],
                        [110.0, 0.0],
                        [110.0, 6.0],
                        [100.0, 6.0],
                    ],
                },
            ],
        }
        (vid_dir / f"video_1_{frame_idx:09d}.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    df_raw = create_dataset(tmp_path, num_points=4, normalize=False)
    df_norm = create_dataset(tmp_path, num_points=4, normalize=True)

    assert len(df_norm) == 2
    assert df_norm.loc[0, "inter_animal_distance"] == pytest.approx(100.0)
    assert df_norm.loc[1, "inter_animal_distance"] == pytest.approx(90.0)
    assert df_norm.loc[1, "relative_velocity"] == pytest.approx(10.0)
    assert df_norm.loc[0, "facing_angle"] == pytest.approx(
        df_raw.loc[0, "facing_angle"]
    )
    assert df_norm.loc[0, "facing_angle"] > 0.0

    # Meanwhile vertex features ARE centered around (0, 0) when normalize=True.
    pts = np.asarray(df_norm.loc[0, "intruder_features"], dtype=float).reshape(-1, 2)
    assert np.mean(pts, axis=0) == pytest.approx([0.0, 0.0], abs=1e-6)


# ---------------------------------------------------------------------------
# 12. negative_frames, batch_relabel, tracking_csv, behavior_csv, pose_interop
# ---------------------------------------------------------------------------


def test_negative_frames_disk_json_overrides_stale_store_negative_flag(
    tmp_path: Path,
) -> None:
    from annolid.annotation.negative_frames import discover_negative_frame_indices

    ann_dir = tmp_path / "vid"
    ann_dir.mkdir()
    store = AnnotationStore(ann_dir / "vid_annotations.ndjson")
    store.put_frames(
        {
            5: {"flags": {"negative_frame": True}, "shapes": []},
            6: {"flags": {"negative_frame": True}, "shapes": []},
        }
    )
    # Manual disk JSON for frame 5 clears negative_frame and adds a mouse polygon.
    (ann_dir / "vid_000000005.json").write_text(
        json.dumps(
            {
                "flags": {},
                "shapes": [
                    {
                        "label": "mouse",
                        "shape_type": "polygon",
                        "points": [[0, 0], [5, 0], [5, 5]],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    negatives, conflicts = discover_negative_frame_indices(ann_dir)
    assert negatives == {6}
    assert conflicts == set()


def test_batch_relabel_uses_annotation_store_flushed_deduped_and_disk_override(
    tmp_path: Path,
) -> None:
    from annolid.annotation.batch_relabel import collect_label_counts, run_batch_relabel

    ann_dir = tmp_path / "clip"
    ann_dir.mkdir()
    store = AnnotationStore(ann_dir / "clip_annotations.ndjson")
    # Frame 1: superseded "old_lbl" replaced by "keep_lbl" (append-only duplicate).
    store.put_frame(1, {"shapes": [{"label": "old_lbl", "points": [[0, 0]]}]})
    store.put_frame(1, {"shapes": [{"label": "keep_lbl", "points": [[0, 0]]}]})
    # Frame 2: shadowed by manual disk JSON ("disk_lbl").
    store.put_frame(2, {"shapes": [{"label": "old_lbl", "points": [[0, 0]]}]})
    (ann_dir / "clip_000000002.json").write_text(
        json.dumps(
            {
                "shapes": [
                    {"label": "disk_lbl", "points": [[0, 0]], "shape_type": "point"}
                ]
            }
        ),
        encoding="utf-8",
    )

    # Frame 3: still buffered in an active write session.
    with store.buffered_writer(
        flush_every=100, flush_interval_s=60.0, auto_compact=False
    ):
        store.put_frame(3, {"shapes": [{"label": "old_lbl", "points": [[1, 1]]}]})

        counts = collect_label_counts(root=ann_dir)
        assert counts == {"keep_lbl": 1, "disk_lbl": 1, "old_lbl": 1}

        preview = run_batch_relabel(
            root=ann_dir, old_label="old_lbl", new_label="new_lbl", dry_run=True
        )
        assert preview.shapes_renamed == 1
        assert preview.records_updated == 1
        # Dry run must not mutate cached AnnotationStore record!
        assert store.get_frame(3)["shapes"][0]["label"] == "old_lbl"

        applied = run_batch_relabel(
            root=ann_dir, old_label="old_lbl", new_label="new_lbl", dry_run=False
        )
        assert applied.shapes_renamed == 1
        assert applied.records_updated == 1

    assert store.get_frame(3)["shapes"][0]["label"] == "new_lbl"
    # Shadowed frame 2 on disk remains untouched ("disk_lbl").
    disk_payload = json.loads(
        (ann_dir / "clip_000000002.json").read_text(encoding="utf-8")
    )
    assert disk_payload["shapes"][0]["label"] == "disk_lbl"


def test_tracking_and_behavior_csv_validate_before_overwriting_existing_file(
    tmp_path: Path,
) -> None:
    from annolid.core.io.behavior_csv import behavior_events_to_csv
    from annolid.core.io.tracking_csv import tracks_to_labelme_csv
    from annolid.core.types.behavior import BehaviorEvent
    from annolid.core.types.frame import FrameRef
    from annolid.core.types.geometry import PolygonGeometry
    from annolid.core.types.tracking import Track, TrackObservation

    track_csv = tmp_path / "tracks.csv"
    track_csv.write_text("original-tracking-content\n", encoding="utf-8")
    bad_track = Track(
        track_id="1",
        label="mouse",
        observations=[
            TrackObservation(
                frame=FrameRef(frame_index=0, timestamp_sec=0.0, video_name="v"),
                geometry=PolygonGeometry(
                    "polygon", ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0))
                ),
                score=0.9,
                label="mouse",
            )
        ],
    )
    with pytest.raises(ValueError, match="bbox geometry"):
        tracks_to_labelme_csv([bad_track], track_csv)
    assert track_csv.read_text(encoding="utf-8") == "original-tracking-content\n"

    beh_csv = tmp_path / "behavior.csv"
    beh_csv.write_text("original-behavior-content\n", encoding="utf-8")
    bad_event = BehaviorEvent(
        frame=FrameRef(frame_index=0, timestamp_sec=math.nan, video_name="v"),
        behavior="sniff",
        event="start",
    )
    with pytest.raises(ValueError, match="finite"):
        behavior_events_to_csv([bad_event], beh_csv)
    assert beh_csv.read_text(encoding="utf-8") == "original-behavior-content\n"


def test_pose_interop_write_labelme_sanitizes_video_name_path_traversal(
    tmp_path: Path,
) -> None:
    from annolid.annotation.pose_interop.labelme import write_pose_to_labelme_dir
    from annolid.annotation.pose_interop.model import (
        PoseDataset,
        PoseFrame,
        PoseInstance,
        PosePoint,
    )

    def _inst() -> PoseInstance:
        return PoseInstance(
            instance_name="mouse",
            keypoints={"nose": PosePoint(x=10.0, y=20.0, score=0.9, visibility=2)},
        )

    dataset = PoseDataset(
        frames=[
            PoseFrame(
                frame_index=0,
                instances=[_inst()],
                video_index=0,
                video_name="../../escape_posix",
            ),
            PoseFrame(
                frame_index=1,
                instances=[_inst()],
                video_index=1,
                video_name="..\\..\\escape_win",
            ),
            PoseFrame(
                frame_index=2,
                instances=[_inst()],
                video_index=2,
                video_name="../..",
            ),
        ]
    )

    out_dir = tmp_path / "nested" / "out"
    res = write_pose_to_labelme_dir(dataset, out_dir, write_pose_schema=False)
    assert res["json_written"] == 3

    written_names = sorted(p.name for p in out_dir.glob("*.json"))
    assert len(written_names) == 3
    assert all(
        "/" not in name and "\\" not in name and ".." not in name
        for name in written_names
    )
    # Nothing leaked outside out_dir!
    assert list(tmp_path.glob("*.json")) == []
    assert list((tmp_path / "nested").glob("*.json")) == []
