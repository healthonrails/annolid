"""Wave 2D regression tests: architecture layer boundaries, large-image I/O,
utils/files, and annotation pipeline P2 fixes."""

from __future__ import annotations

import ast
import csv
import json
import os
import subprocess
import sys
import textwrap
import time
import types
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from PIL import Image


# ---------------------------------------------------------------------------
# 1. Architecture layer boundary fixes
# ---------------------------------------------------------------------------


def test_behavior_agent_artifact_store_layer_direction_and_alias(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    infra_path = (
        repo_root
        / "annolid"
        / "infrastructure"
        / "artifact_store"
        / "behavior_agent_store.py"
    )
    tree = ast.parse(infra_path.read_text(encoding="utf-8"), filename=str(infra_path))
    forbidden_prefixes = ("annolid.services", "annolid.interfaces", "annolid.gui")
    offenders: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith(forbidden_prefixes):
                offenders.append(f"{node.lineno}:{node.module}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(forbidden_prefixes):
                    offenders.append(f"{node.lineno}:{alias.name}")
    assert offenders == [], (
        f"Infrastructure store must not import upper layers: {offenders}"
    )

    from annolid.domain.behavior_agent import AnalysisRun, Episode, TaskPlan
    from annolid.infrastructure.artifact_store.behavior_agent_store import (
        BehaviorAgentArtifactStore as InfraStore,
        BehaviorAgentStoreAdapter,
    )
    from annolid.services.behavior_agent.artifact_store import (
        BehaviorAgentArtifactStore as ServiceStore,
    )

    assert ServiceStore is InfraStore
    assert issubclass(BehaviorAgentStoreAdapter, InfraStore)

    adapter = BehaviorAgentStoreAdapter(tmp_path)
    manifest = adapter.write_run(
        analysis_run=AnalysisRun(
            run_id="run_wave2d",
            episode_id="ep1",
            status="completed",
            model_policy="local",
        ),
        episode=Episode(episode_id="ep1", video_path="clip.mp4"),
        task_plan=TaskPlan(assay_type="open_field"),
        track_artifacts=[],
        behavior_segments=[],
        memory_records=[],
    )
    assert manifest.is_file()


def test_large_image_and_svg_export_import_without_qt_or_gui() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    svg_export_path = repo_root / "annolid" / "io" / "vector" / "svg_export.py"
    tree = ast.parse(
        svg_export_path.read_text(encoding="utf-8"), filename=str(svg_export_path)
    )
    # Only TYPE_CHECKING-guarded imports from annolid.gui are permitted.
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
            "annolid.gui"
        ):
            raise AssertionError(
                f"Top-level runtime import from annolid.gui in svg_export.py:{node.lineno}"
            )

    probe = textwrap.dedent(
        """
        import importlib
        import importlib.abc
        import sys

        BLOCKED = {"qtpy", "PySide6", "PyQt5", "PyQt6", "annolid.gui"}

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                for prefix in BLOCKED:
                    if fullname == prefix or fullname.startswith(prefix + "."):
                        raise ModuleNotFoundError(f"Blocked: {fullname}", name=fullname)
                return None

        sys.meta_path.insert(0, Blocker())
        for mod in (
            "annolid.io.large_image",
            "annolid.io.large_image.base",
            "annolid.io.large_image.common",
            "annolid.io.large_image.cache",
            "annolid.io.large_image.registry",
            "annolid.io.large_image.tifffile_backend",
            "annolid.io.large_image.openslide_backend",
            "annolid.io.large_image.vips_backend",
            "annolid.io.vector.svg_export",
        ):
            importlib.import_module(mod)
        print("QT_FREE_IO_OK")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "QT_FREE_IO_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Large-image backends & cache fixes
# ---------------------------------------------------------------------------


def test_unopened_backend_capabilities_and_usability_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.io.large_image.openslide_backend import OpenSlideBackend
    from annolid.io.large_image.registry import _backend_usability_report
    from annolid.io.large_image.tifffile_backend import TiffFileBackend
    from annolid.io.large_image.vips_backend import VipsBackend

    os_caps = OpenSlideBackend().capabilities()
    vips_caps = VipsBackend().capabilities()
    tiff_caps = TiffFileBackend().capabilities()

    assert os_caps.supports_pyramids is True
    assert vips_caps.supports_pyramids is True
    assert vips_caps.supports_cache_optimization is True
    assert tiff_caps.supports_pages is True
    assert tiff_caps.supports_pyramids is True
    assert tiff_caps.supports_label_stack is True
    assert tiff_caps.supports_metadata_axes is True

    monkeypatch.setattr(OpenSlideBackend, "can_handle", lambda self, p: True)
    monkeypatch.setattr(VipsBackend, "can_handle", lambda self, p: True)
    monkeypatch.setattr(TiffFileBackend, "can_handle", lambda self, p: True)

    report = _backend_usability_report(tmp_path / "dummy.tif")
    assert report["openslide"]["capabilities"].supports_pyramids is True
    assert report["pyvips"]["capabilities"].supports_pyramids is True
    assert report["tifffile"]["capabilities"].supports_pages is True
    assert report["tifffile"]["capabilities"].supports_pyramids is True


def test_tifffile_backend_closes_memmap_and_load_tiff_closes_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tifffile = pytest.importorskip("tifffile")
    from annolid.io.large_image.tifffile_backend import (
        TiffFileBackend,
        load_tiff_with_tifffile,
    )

    tif_path = tmp_path / "memmap_sample.tif"
    tifffile.imwrite(tif_path, np.arange(32 * 48, dtype=np.uint8).reshape(32, 48))

    backend = TiffFileBackend(tif_path)
    arr = backend._memmap_level_array(level=0)
    assert arr is not None
    raw_arr = backend._raw_level_memmap_cache.get(0)
    handles = TiffFileBackend._collect_memmap_handles([arr, raw_arr])
    assert handles, "Expected an underlying mmap handle for uncompressed TIFF memmap"
    mmap_handle = handles[0]
    assert not mmap_handle.closed

    del arr, raw_arr, handles
    backend.close()
    assert mmap_handle.closed

    close_calls = {"count": 0}
    orig_close = TiffFileBackend.close

    def _tracking_close(self) -> None:
        close_calls["count"] += 1
        orig_close(self)

    monkeypatch.setattr(TiffFileBackend, "close", _tracking_close)
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qtpy import QtWidgets

    _ = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    result = load_tiff_with_tifffile(tif_path, max_preview_size=32)
    assert not result.qimage.isNull()
    assert close_calls["count"] >= 1


def test_large_image_cache_caps_stem_length_and_sweeps_stale_tmp_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.io.large_image import cache as cache_mod

    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    monkeypatch.setattr(cache_mod, "large_image_cache_root", lambda: cache_root)

    long_name = ("a" * 180) + ".tif"
    src = tmp_path / long_name
    src.write_bytes(b"fake-tiff")
    cached_path = cache_mod.optimized_large_image_cache_path(src)
    # 100-char stem + '_' + 12-char hash + '.pyramidal.tif' (14) = 127 chars.
    assert len(cached_path.name) <= 140

    stale_tmp = cache_root / ".old_image.pyramidal.tif.abc123.tmp.tif"
    fresh_tmp = cache_root / ".active_image.pyramidal.tif.xyz999.tmp.tif"
    stale_tmp.write_bytes(b"partial")
    fresh_tmp.write_bytes(b"in-progress")
    old_ts = time.time() - 7200.0
    os.utime(stale_tmp, (old_ts, old_ts))

    removed = cache_mod.prune_large_image_caches(stale_tmp_age_seconds=60.0)
    assert stale_tmp in removed
    assert not stale_tmp.exists()
    assert fresh_tmp.exists()

    cache_mod.clear_all_large_image_caches()
    assert not fresh_tmp.exists()


def test_openslide_and_vips_clip_negative_origin_regions_consistently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.io.large_image.openslide_backend import OpenSlideBackend
    from annolid.io.large_image.vips_backend import VipsBackend

    slide_path = tmp_path / "slide.svs"
    slide_path.write_bytes(b"fake")
    os_calls: list[tuple[tuple[int, int], int, tuple[int, int]]] = []

    class _FakeSlide:
        dimensions = (100, 80)
        level_count = 1
        level_dimensions = [(100, 80)]
        level_downsamples = [1.0]

        def __init__(self, _p: str) -> None:
            pass

        def read_region(self, loc, level, size):
            os_calls.append((tuple(loc), int(level), tuple(size)))
            return Image.new("RGBA", size, (1, 2, 3, 255))

        def close(self) -> None:
            pass

    monkeypatch.setitem(
        sys.modules, "openslide", types.SimpleNamespace(OpenSlide=_FakeSlide)
    )
    with OpenSlideBackend(slide_path) as os_backend:
        partial = os_backend.read_region(-10, -5, 30, 20, level=0)
        assert partial.shape == (15, 20, 4)
        assert os_calls[-1] == ((0, 0), 0, (20, 15))

        calls_before = len(os_calls)
        offscreen = os_backend.read_region(-50, -40, 20, 20, level=0)
        assert offscreen.shape == (0, 0, 4)
        assert len(os_calls) == calls_before

    vips_crops: list[tuple[int, int, int, int]] = []

    class _FakeCrop:
        def __init__(self, w: int, h: int) -> None:
            self._w = w
            self._h = h

        def numpy(self) -> np.ndarray:
            return np.zeros((self._h, self._w, 3), dtype=np.uint8)

    class _FakeVipsImg:
        width = 100
        height = 80
        bands = 3
        format = "uchar"

        def get_typeof(self, _key: str) -> int:
            return 0

        def crop(self, x: int, y: int, w: int, h: int):
            vips_crops.append((x, y, w, h))
            return _FakeCrop(w, h)

    class _FakeVipsImageClass:
        @staticmethod
        def new_from_file(_path: str, **_kwargs):
            return _FakeVipsImg()

    monkeypatch.setitem(
        sys.modules, "pyvips", types.SimpleNamespace(Image=_FakeVipsImageClass)
    )
    with VipsBackend(slide_path) as vips_backend:
        partial_v = vips_backend.read_region(-10, -5, 30, 20, level=0)
        assert partial_v.shape == (15, 20, 3)
        assert vips_crops[-1] == (0, 0, 20, 15)

        crops_before = len(vips_crops)
        offscreen_v = vips_backend.read_region(-50, -40, 20, 20, level=0)
        assert offscreen_v.shape == (0, 0, 3)
        assert len(vips_crops) == crops_before


# ---------------------------------------------------------------------------
# 3. annolid/utils/files.py P2 fixes
# ---------------------------------------------------------------------------


def test_files_future_mask_union_counts_gif_merge_csv_and_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import imageio
    import pandas as pd
    import requests

    from annolid.utils import files as file_utils
    from annolid.utils.annotation_store import AnnotationStore

    # 1. get_future_frame_from_mask globs *_mask.png
    mask_dir = tmp_path / "masks"
    mask_dir.mkdir()
    for frame in (1, 5, 12):
        (mask_dir / f"clip_{frame:09d}_mask.png").write_bytes(b"png")
    assert file_utils.get_future_frame_from_mask(str(mask_dir), 1) == 5
    assert file_utils.get_future_frame_from_mask(str(mask_dir), 5) == 12
    assert file_utils.get_future_frame_from_mask(str(mask_dir), 12) is None

    # 2. count_json_files unions disk + AnnotationStore, while
    # find_manual_labeled_json_files keeps authoritative manual PNG+JSON seeds
    # separate from auto-tracked store frames (falling back only when store-only).
    clip_dir = tmp_path / "clip"
    clip_dir.mkdir()
    (clip_dir / "clip_000000000.png").write_bytes(b"png")
    (clip_dir / "clip_000000000.json").write_text(
        json.dumps({"imagePath": "clip_000000000.png", "shapes": []}),
        encoding="utf-8",
    )
    store = AnnotationStore.for_frame_path(clip_dir / "clip_000000000.json")
    store.put_frames(
        {
            0: {"shapes": []},
            1: {"shapes": []},
            2: {"shapes": []},
            3: {"shapes": []},
        }
    )
    assert file_utils.count_json_files(str(clip_dir)) == 4
    assert file_utils.find_manual_labeled_json_files(str(clip_dir)) == [
        "clip_000000000.json"
    ]
    store_only_dir = tmp_path / "store_only"
    store_only_dir.mkdir()
    store_only = AnnotationStore.for_frame_path(
        store_only_dir / "store_only_000000000.json"
    )
    store_only.put_frames({1: {"shapes": []}, 2: {"shapes": []}})
    assert file_utils.find_manual_labeled_json_files(str(store_only_dir)) == [
        "store_only_000000001.json",
        "store_only_000000002.json",
    ]

    # 3. create_gif converts BGR -> RGB properly
    gif_src = tmp_path / "gif_frames"
    gif_src.mkdir()
    # OpenCV BGR pure blue = (255, 0, 0), pure red = (0, 0, 255)
    blue_bgr = np.zeros((16, 16, 3), dtype=np.uint8)
    blue_bgr[:, :] = (255, 0, 0)
    red_bgr = np.zeros((16, 16, 3), dtype=np.uint8)
    red_bgr[:, :] = (0, 0, 255)
    assert cv2.imwrite(str(gif_src / "0001.png"), blue_bgr)
    assert cv2.imwrite(str(gif_src / "0002.png"), red_bgr)

    gif_out = tmp_path / "out.gif"
    file_utils.create_gif(
        str(gif_src),
        str(gif_out),
        suffix="png",
        show_height=16,
        show_width=16,
        show_fps=5,
    )
    frames = imageio.mimread(gif_out)
    assert len(frames) == 2
    # Frame 0 should be RGB blue (low R, high B); Frame 1 should be RGB red (high R, low B).
    assert int(frames[0][8, 8, 0]) < 15 and int(frames[0][8, 8, 2]) > 240
    assert int(frames[1][8, 8, 0]) > 240 and int(frames[1][8, 8, 2]) < 15

    # 4. merge_annotation_folders handles 'png' in directory names & updates imagePath
    png_root = tmp_path / "png_dataset"
    sub = png_root / "vid_png_1"
    sub.mkdir(parents=True)
    img_with_space = sub / "my frame 01.png"
    json_with_space = sub / "my frame 01.json"
    img_with_space.write_bytes(b"pngdata")
    json_with_space.write_text(
        json.dumps({"imagePath": "my frame 01.png", "shapes": []}),
        encoding="utf-8",
    )
    merged_dir = tmp_path / "merged"
    file_utils.merge_annotation_folders(
        anno_dir=str(png_root), img_pattern="*/*.png", dest_dir=str(merged_dir)
    )
    assert (merged_dir / "my_frame_01.png").is_file()
    copied_json = merged_dir / "my_frame_01.json"
    assert copied_json.is_file()
    assert (
        json.loads(copied_json.read_text(encoding="utf-8"))["imagePath"]
        == "my_frame_01.png"
    )

    # 5. create_tracking_csv_file deduplicates overlapping keys without IndexingError
    csv_out = tmp_path / "tracking.csv"
    pd.DataFrame(
        {
            "frame_number": [0, 0, 1],
            "instance_name": ["mouse_1", "mouse_1", "mouse_1"],
            "cx": [10.0, 20.0, 30.0],
            "cy": [10.0, 20.0, 30.0],
            "motion_index": [0.5, 0.9, 0.2],
        }
    ).to_csv(csv_out, index=False)
    monkeypatch.setattr(
        "annolid.postprocessing.video_timestamp_annotator.annotate_csv",
        lambda *_args, **_kwargs: None,
    )
    file_utils.create_tracking_csv_file(
        frame_numbers=[0, 0],
        instance_names=["mouse_1", "mouse_1"],
        cx_values=[50.0, 51.0],
        cy_values=[60.0, 61.0],
        motion_indices=[0.3, 0.31],
        output_file=str(csv_out),
        video_path=str(tmp_path / "clip.mp4"),
        fps=30,
    )
    updated_df = pd.read_csv(csv_out)
    assert sorted(updated_df["frame_number"].tolist()) == [0, 1]
    f0 = updated_df[updated_df["frame_number"] == 0].iloc[0]
    assert float(f0["cx"]) == pytest.approx(50.0)

    # 6. download_file validates scheme, enforces max_bytes, writes atomically, raises on HTTP != 200
    with pytest.raises(ValueError, match="Unsupported download URL"):
        file_utils.download_file("ftp://example.com/file.bin", tmp_path / "bad.bin")

    class _FakeResp:
        def __init__(self, status_code: int, chunks: list[bytes], headers=None) -> None:
            self.status_code = status_code
            self._chunks = chunks
            self.headers = headers or {}
            self.closed = False

        def iter_content(self, chunk_size: int = 65536):
            del chunk_size
            yield from self._chunks

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(
        requests, "get", lambda *a, **kw: _FakeResp(404, [b"not found"])
    )
    missing_dst = tmp_path / "missing.bin"
    with pytest.raises(RuntimeError, match="HTTP 404"):
        file_utils.download_file("https://example.com/missing.bin", missing_dst)
    assert not missing_dst.exists()

    monkeypatch.setattr(
        requests,
        "get",
        lambda *a, **kw: _FakeResp(200, [b"123456", b"789012"]),
    )
    capped_dst = tmp_path / "capped.bin"
    with pytest.raises(ValueError, match="exceeded maximum"):
        file_utils.download_file("https://example.com/big.bin", capped_dst, max_bytes=8)
    assert not capped_dst.exists()
    assert list(tmp_path.glob(".capped.bin.*.tmp")) == []

    monkeypatch.setattr(
        requests,
        "get",
        lambda *a, **kw: _FakeResp(200, [b"hello ", b"world"]),
    )
    ok_dst = tmp_path / "sub" / "ok.bin"
    file_utils.download_file("https://example.com/ok.bin", ok_dst, max_bytes=64)
    assert ok_dst.read_bytes() == b"hello world"


# ---------------------------------------------------------------------------
# 4. Annotation modules P2 fixes
# ---------------------------------------------------------------------------


def test_labelme2csv_mtime_regeneration_path_normalization_and_tracked_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.annotation import labelme2csv

    folder = tmp_path / "session"
    folder.mkdir()
    frame0 = folder / "session_000000000.json"

    def _write_frame(x: float) -> None:
        frame0.write_text(
            json.dumps(
                {
                    "version": "5.5.0",
                    "flags": {},
                    "imagePath": "session_000000000.png",
                    "imageHeight": 100,
                    "imageWidth": 100,
                    "shapes": [
                        {
                            "label": "mouse_1",
                            "shape_type": "rectangle",
                            "points": [[x, 10.0], [x + 20.0, 30.0]],
                            "group_id": 1,
                            "flags": {},
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

    _write_frame(10.0)

    # Path object & trailing slash both produce sibling <parent>/session_tracking.csv
    out_from_path = labelme2csv.convert_json_to_csv(folder)
    expected_default = tmp_path / "session_tracking.csv"
    assert Path(out_from_path) == expected_default
    assert expected_default.is_file()
    assert not (folder / "_tracking.csv").exists()

    out_from_slash = labelme2csv.convert_json_to_csv(str(folder) + os.sep)
    assert Path(out_from_slash) == expected_default

    # Non-existent parent directory is created automatically by _temporary_sibling
    nested_csv = tmp_path / "nested" / "dir" / "out.csv"
    nested_tracked = tmp_path / "nested" / "dir" / "tracked.csv"
    labelme2csv.convert_json_to_csv(
        folder,
        csv_file=str(nested_csv),
        tracked_csv_file=str(nested_tracked),
    )
    rows_v1 = list(csv.DictReader(nested_csv.open(encoding="utf-8")))
    assert float(rows_v1[0]["x1"]) == pytest.approx(10.0)

    # Editing JSON with newer mtime must invalidate stale CSV & tracked CSV
    _write_frame(42.0)
    future_ns = nested_csv.stat().st_mtime_ns + 5_000_000_000
    os.utime(frame0, ns=(future_ns, future_ns))

    labelme2csv.convert_json_to_csv(
        folder,
        csv_file=str(nested_csv),
        tracked_csv_file=str(nested_tracked),
    )
    rows_v2 = list(csv.DictReader(nested_csv.open(encoding="utf-8")))
    tracked_v2 = list(csv.DictReader(nested_tracked.open(encoding="utf-8")))
    assert float(rows_v2[0]["x1"]) == pytest.approx(42.0)
    assert float(tracked_v2[0]["cx"]) == pytest.approx(52.0)

    # OSError when replacing tracked CSV must propagate instead of being swallowed
    orig_replace = labelme2csv.os.replace

    def _fail_tracked_replace(src, dst):
        if Path(dst) == nested_tracked:
            raise OSError("disk full on tracked csv")
        return orig_replace(src, dst)

    _write_frame(55.0)
    future_ns2 = future_ns + 5_000_000_000
    os.utime(frame0, ns=(future_ns2, future_ns2))
    monkeypatch.setattr(labelme2csv.os, "replace", _fail_tracked_replace)
    with pytest.raises(OSError, match="disk full on tracked csv"):
        labelme2csv.convert_json_to_csv(
            folder,
            csv_file=str(nested_csv),
            tracked_csv_file=str(nested_tracked),
        )


def test_shape_io_serialize_shape_normalizes_dict_masks_and_group_id() -> None:
    from annolid.annotation.shape_io import deserialize_shape_record, serialize_shape

    raw_dict = {
        "label": "mouse",
        "shape_type": "mask",
        "points": [
            [np.float32(2.0), np.float32(3.0)],
            [np.float32(6.0), np.float32(7.0)],
        ],
        "group_id": True,
        "mask": np.ones((4, 4), dtype=bool),
        "flags": {},
    }
    serialized = serialize_shape(raw_dict)
    # Must serialize cleanly via json.dumps without ndarray TypeError
    dumped = json.dumps(serialized)
    assert isinstance(serialized["mask"], str)
    assert serialized["group_id"] is None
    assert serialized["points"] == [[2.0, 3.0], [6.0, 7.0]]

    reloaded = deserialize_shape_record(json.loads(dumped))
    assert reloaded["mask"].shape == (4, 4)
    assert reloaded["mask"].all()

    int_gid = serialize_shape(
        {"label": "a", "points": [[1, 2]], "group_id": np.int64(9)}
    )
    assert int_gid["group_id"] == 9
    assert type(int_gid["group_id"]) is int


def test_labelme2coco_data_yaml_safe_dump_handles_special_chars(
    tmp_path: Path,
) -> None:
    from annolid.annotation import labelme2coco

    in_dir = tmp_path / "exp'1: special"
    in_dir.mkdir()
    img = in_dir / "f0.png"
    Image.new("RGB", (64, 64), (10, 20, 30)).save(img)
    (in_dir / "f0.json").write_text(
        json.dumps(
            {
                "version": "5.5.0",
                "flags": {},
                "imagePath": img.name,
                "imageData": None,
                "imageHeight": 64,
                "imageWidth": 64,
                "shapes": [
                    {
                        "label": "mouse's: body",
                        "shape_type": "polygon",
                        "points": [[5, 5], [30, 5], [30, 30], [5, 30]],
                        "group_id": 1,
                        "flags": {},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "coco_out"
    list(labelme2coco.convert(str(in_dir), str(out_dir), labels_file=None))

    parsed = yaml.safe_load((out_dir / "data.yaml").read_text(encoding="utf-8"))
    assert parsed["DATASET"]["name"] == "exp'1: special"
    assert parsed["DATASET"]["class_names"] == ["mouse's: body"]


def test_coco2labelme_disambiguates_colliding_basenames(tmp_path: Path) -> None:
    from annolid.annotation.coco2labelme import convert_coco_json_to_labelme

    img_root = tmp_path / "imgs"
    (img_root / "cam1").mkdir(parents=True)
    (img_root / "cam2").mkdir(parents=True)
    Image.new("RGB", (40, 40), (1, 2, 3)).save(img_root / "cam1" / "frame_001.png")
    Image.new("RGB", (40, 40), (4, 5, 6)).save(img_root / "cam2" / "frame_001.png")

    coco_path = tmp_path / "coco.json"
    coco_path.write_text(
        json.dumps(
            {
                "images": [
                    {
                        "id": 1,
                        "file_name": "cam1/frame_001.png",
                        "width": 40,
                        "height": 40,
                    },
                    {
                        "id": 2,
                        "file_name": "cam2/frame_001.png",
                        "width": 40,
                        "height": 40,
                    },
                ],
                "categories": [
                    {"id": 1, "name": "mouse_a"},
                    {"id": 2, "name": "mouse_b"},
                ],
                "annotations": [
                    {"id": 10, "image_id": 1, "category_id": 1, "bbox": [2, 2, 10, 10]},
                    {"id": 11, "image_id": 2, "category_id": 2, "bbox": [5, 5, 10, 10]},
                ],
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_json_only"
    summary = convert_coco_json_to_labelme(
        coco_path,
        output_dir=out_dir,
        images_dir=img_root,
        save_json_with_image=False,
    )
    assert summary["converted_images"] == 2
    out_jsons = sorted(out_dir.glob("*.json"))
    assert len(out_jsons) == 2
    labels = {
        json.loads(p.read_text(encoding="utf-8"))["shapes"][0]["label"]
        for p in out_jsons
    }
    assert labels == {"mouse_a", "mouse_b"}


def test_sanitize_labelme_json_skips_non_labelme_files(tmp_path: Path) -> None:
    from annolid.annotation.sanitize_labelme_json import sanitize_path

    config_json = tmp_path / "config.json"
    coco_json = tmp_path / "annotations.json"
    labelme_json = tmp_path / "frame_0001.json"

    config_text = '{"threshold": 0.5}\n'
    coco_text = '{"images": [], "annotations": []}\n'
    config_json.write_text(config_text, encoding="utf-8")
    coco_json.write_text(coco_text, encoding="utf-8")
    labelme_json.write_text(
        json.dumps(
            {
                "imagePath": "frame_0001.png",
                "flags": {"score": 0.9, "ok": True},
                "shapes": [
                    {
                        "label": "mouse",
                        "points": [[1, 2]],
                        "shape_type": "point",
                        "flags": {"score": 0.8},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    modified = sanitize_path(tmp_path)
    assert modified == 1
    assert config_json.read_text(encoding="utf-8") == config_text
    assert coco_json.read_text(encoding="utf-8") == coco_text
    sanitized = json.loads(labelme_json.read_text(encoding="utf-8"))
    assert sanitized["flags"] == {"ok": True}
    assert sanitized["annolid_flags_meta"] == {"score": 0.9}
    assert sanitized["shapes"][0]["flags"] == {}
    assert sanitized["shapes"][0]["score"] == 0.8


def test_label_processor_uses_zone_detection_and_preserves_ozone() -> None:
    from annolid.annotation.label_processor import LabelProcessor

    shapes = [
        {"label": "ozone", "shape_type": "polygon", "points": [[0, 0], [5, 0], [5, 5]]},
        {"label": "mouse", "shape_type": "polygon", "points": [[1, 1], [6, 1], [6, 6]]},
        {
            "label": "zone_1",
            "shape_type": "polygon",
            "points": [[0, 0], [10, 0], [10, 10]],
        },
        {
            "label": "arena_left",
            "semantic_type": "zone",
            "shape_type": "rectangle",
            "points": [[0, 0], [10, 10]],
        },
        {
            "label": "chamber",
            "flags": {"zone": True},
            "shape_type": "rectangle",
            "points": [[0, 0], [10, 10]],
        },
    ]
    kept = LabelProcessor.filter_shapes(shapes)
    assert [shape["label"] for shape in kept] == ["ozone", "mouse"]


def test_detections_writer_defers_truncation_and_forwards_frame_other_data(
    tmp_path: Path,
) -> None:
    from annolid.annotation.detections_writer import DetectionsWriter
    from annolid.gui.shape import Shape
    from annolid.utils.annotation_store import AnnotationStore

    ndjson_path = tmp_path / "predictions.ndjson"
    ndjson_path.write_text('{"frame_number":99}\n', encoding="utf-8")

    # Constructing & closing without writes (or with empty shapes) must NOT wipe existing file.
    with DetectionsWriter(tmp_path) as writer:
        writer.write(0, (32, 32, 3), [])
    assert ndjson_path.read_text(encoding="utf-8") == '{"frame_number":99}\n'

    # First real write replaces predictions.ndjson and forwards frame_other_data to store.
    pt = Shape(label="nose", shape_type="point", flags={})
    pt.points = [[5.0, 6.0]]
    with DetectionsWriter(tmp_path) as writer:
        writer.write(
            0,
            (32, 32, 3),
            [pt],
            frame_other_data={"camera_id": "top", "gain": np.float32(1.5)},
        )

    lines = ndjson_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["frame_number"] == 0

    store = AnnotationStore.for_frame_path(tmp_path / "000000000.json")
    rec = store.get_frame(0)
    assert rec is not None
    assert rec["otherData"]["camera_id"] == "top"
    assert rec["otherData"]["gain"] == pytest.approx(1.5)


def test_pose_schema_atomic_save_dlc_unique_tmp_and_converters_recursive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.annotation.pose_interop import converters, deeplabcut
    from annolid.annotation.pose_schema import PoseSchema

    # 1. PoseSchema.save writes atomically for JSON and YAML
    schema = PoseSchema(keypoints=["nose", "tail"], edges=[("nose", "tail")])
    json_out = schema.save(tmp_path / "pose_schema.json")
    yaml_out = schema.save(tmp_path / "pose_schema.yaml")
    assert PoseSchema.load(json_out).keypoints == ["nose", "tail"]
    assert PoseSchema.load(yaml_out).edges == [("nose", "tail")]
    assert list(tmp_path.glob("*.tmp")) == []

    # 2. _write_pandas_fixed_hdf5 uses NamedTemporaryFile (unique tmp path, not fixed .name.tmp)
    pytest.importorskip("h5py")
    import pandas as pd

    used_tmp_names: list[str] = []
    orig_ntf = deeplabcut.tempfile.NamedTemporaryFile

    def _recording_ntf(*args, **kwargs):
        fh = orig_ntf(*args, **kwargs)
        used_tmp_names.append(Path(fh.name).name)
        return fh

    monkeypatch.setattr(deeplabcut.tempfile, "NamedTemporaryFile", _recording_ntf)
    h5_out = tmp_path / "sample.h5"
    df = pd.DataFrame(
        [[1.0, 2.0]],
        index=[0],
        columns=pd.MultiIndex.from_tuples([("s", "nose", "x"), ("s", "nose", "y")]),
    )
    deeplabcut._write_pandas_fixed_hdf5(df, h5_out)
    assert h5_out.is_file()
    assert used_tmp_names and used_tmp_names[0] != ".sample.h5.tmp"

    # 3. read_pose_dataset honors explicit recursive=False for deeplabcut_training
    dlc_proj = tmp_path / "dlc_proj"
    nested_dir = dlc_proj / "labeled-data" / "vid1"
    nested_dir.mkdir(parents=True)
    (nested_dir / "CollectedData_alice.csv").write_text(
        "\n".join(
            [
                "scorer,alice,alice",
                "bodyparts,nose,nose",
                "coords,x,y",
                "labeled-data/vid1/img001.png,10.0,20.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError):
        converters.read_pose_dataset(
            dlc_proj, source_format="deeplabcut_training", recursive=False
        )
    ds_default = converters.read_pose_dataset(
        dlc_proj, source_format="deeplabcut_training"
    )
    assert len(ds_default.frames) == 1


def test_davis_converters_reencode_png_to_real_jpeg_and_use_removesuffix(
    tmp_path: Path,
) -> None:
    from annolid.annotation import davis_dataset_converter
    from annolid.datasets import DAVIS_2017_format

    src_root = tmp_path / "input"
    vid_dir = src_root / "mouse_mask_clip"
    vid_dir.mkdir(parents=True)

    # Filename itself contains "_mask" in the prefix as well as the "_mask.png" suffix!
    frame_png = vid_dir / "mouse_mask_000000001.png"
    mask_png = vid_dir / "mouse_mask_000000001_mask.png"
    Image.new("RGBA", (32, 24), (200, 100, 50, 255)).save(frame_png, format="PNG")
    Image.new("L", (32, 24), 1).save(mask_png, format="PNG")

    out1 = tmp_path / "out_ann"
    davis_dataset_converter.convert_to_davis_format(
        str(src_root), str(out1), trainval_ratio=1.0
    )
    jpg1 = (
        out1
        / "DAVIS"
        / "2017"
        / "trainval"
        / "JPEGImages"
        / "24p"
        / "mouse_mask_clip"
        / "000000001.jpg"
    )
    assert jpg1.is_file()
    assert jpg1.read_bytes()[:3] == b"\xff\xd8\xff"
    with Image.open(jpg1) as im1:
        assert im1.format == "JPEG"
        assert im1.size == (32, 24)

    out2 = tmp_path / "out_ds"
    DAVIS_2017_format.convert_to_davis_format(str(src_root), str(out2))
    jpg2 = out2 / "JPEGImages" / "24p" / "mouse_mask_clip" / "000000001.jpg"
    assert jpg2.is_file()
    assert jpg2.read_bytes()[:3] == b"\xff\xd8\xff"
    with Image.open(jpg2) as im2:
        assert im2.format == "JPEG"
        assert im2.size == (32, 24)
