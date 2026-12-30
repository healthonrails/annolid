"""Regression tests for legacy module refactoring and Python 3.10+ modernization."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import MagicMock

import cv2
import numpy as np
from PIL import Image
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ANNOLID_DISABLE_BOT_AUTOSTART", "1")


# ---------------------------------------------------------------------------
# 1. ThreadSafeLRUCache & BboxCache
# ---------------------------------------------------------------------------


def test_thread_safe_lru_cache_validation_and_eviction() -> None:
    from annolid.utils.lru_cache import ThreadSafeLRUCache

    with pytest.raises(ValueError, match="max_size"):
        ThreadSafeLRUCache(max_size=0)
    with pytest.raises(ValueError, match="max_size"):
        ThreadSafeLRUCache(max_size=-3)

    cache: ThreadSafeLRUCache[str, int] = ThreadSafeLRUCache(max_size=2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert len(cache) == 2
    assert "a" in cache
    assert cache.get("a") == 1  # refreshes "a" so "b" is LRU
    cache.put("c", 3)

    assert cache.contains("a")
    assert not cache.contains("b")
    assert cache.contains("c")
    cache.clear()
    assert len(cache) == 0


def test_bbox_cache_enforces_lru_key_eviction_and_recency() -> None:
    from annolid.utils.lru_cache import BboxCache

    cache = BboxCache(max_size=2)
    cache.add_bbox("m1", (0, 0, 10, 10))
    cache.add_bbox("m1", (1, 1, 11, 11))
    cache.add_bbox("m1", (2, 2, 12, 12))
    assert cache.get_bboxes("m1") == [(1, 1, 11, 11), (2, 2, 12, 12)]

    cache.add_bbox("m2", (5, 5, 15, 15))
    # Touch m1 so m2 becomes the least recently used key.
    assert cache.get_most_recent_bbox("m1") == (2, 2, 12, 12)
    cache.add_bbox("m3", (8, 8, 18, 18))

    assert cache.contains_key("m1")
    assert not cache.contains_key("m2")
    assert cache.contains_key("m3")
    assert cache.get_bboxes("missing") == []
    assert cache.get_most_recent_bbox("missing") is None


# ---------------------------------------------------------------------------
# 2. GMC tracker modernization & file handle lifecycle
# ---------------------------------------------------------------------------


def test_gmc_file_alias_lifecycle_and_eof_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.tracker.gmc import GMC

    gmc_dir = tmp_path / "tracker" / "GMC_files" / "MOTChallenge"
    gmc_dir.mkdir(parents=True)
    gmc_file = gmc_dir / "GMC-SEQ01.txt"
    gmc_file.write_text(
        "0\t1.0\t0.1\t2.5\t-0.1\t1.0\t-3.5\n"
        "bad_short_line\n"
        "1\tnot\ta\tnumber\t0\t0\t0\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="verbose"):
        GMC(method="file", verbose=None)

    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    with GMC(method="files", verbose=("SEQ01-FRCNN", False)) as gmc:
        assert gmc.method == "file"
        assert gmc.gmcFile is not None
        raw_handle = gmc.gmcFile

        h1 = gmc.apply(frame)
        np.testing.assert_allclose(h1, [[1.0, 0.1, 2.5], [-0.1, 1.0, -3.5]])

        # Malformed short line -> safe identity fallback
        np.testing.assert_allclose(gmc.apply(frame), np.eye(2, 3))
        # Non-numeric line -> safe identity fallback
        np.testing.assert_allclose(gmc.apply(frame), np.eye(2, 3))
        # EOF -> safe identity fallback (no IndexError)
        np.testing.assert_allclose(gmc.apply(frame), np.eye(2, 3))

    assert raw_handle.closed
    assert GMC.applyFeaures is GMC.applyFeatures


# ---------------------------------------------------------------------------
# 3. DeepSORT / Detection / Extractor edge cases
# ---------------------------------------------------------------------------


def test_detection_zero_height_and_deepsort_empty_crop_safety() -> None:
    from annolid.tracker.deep_sort import DeepSort
    from annolid.tracker.features.feature_extractor import Extractor
    from annolid.tracker.track import Detection

    det = Detection([10.0, 20.0, 30.0, 0.0], 0.9, [1.0, 0.0])
    xyah = det.to_xyah()
    assert np.all(np.isfinite(xyah))
    assert xyah[2] == 0.0

    # Degenerate zero-area boxes must never crash _get_features or _preprocess.
    ds = DeepSort.__new__(DeepSort)
    ds.height, ds.width = 64, 64
    captured_crops: list[np.ndarray] = []

    def _fake_extractor(crops: list[np.ndarray]) -> np.ndarray:
        captured_crops.extend(crops)
        return np.zeros((len(crops), 4), dtype=np.float32)

    ds.extractor = _fake_extractor
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    feats = ds._get_features(np.array([[100.0, 100.0, 0.0, 0.0]]), img)
    assert feats.shape == (1, 4)
    assert len(captured_crops) == 1
    assert captured_crops[0].size > 0

    ext = Extractor.__new__(Extractor)
    ext.size = (64, 128)
    import torchvision.transforms as transforms

    ext.norm = transforms.ToTensor()
    batch = ext._preprocess([np.empty((0, 0, 3), dtype=np.uint8)])
    assert tuple(batch.shape) == (1, 3, 128, 64)


# ---------------------------------------------------------------------------
# 4. VideoFrameDataset deduplication & motion/main reuse
# ---------------------------------------------------------------------------


def test_video_frame_dataset_rgb_and_motion_main_reuse(tmp_path: Path) -> None:
    from annolid.datasets.video_dataset import VideoFrameDataset
    from annolid.motion.main import VideoFrameDataset as MotionVideoFrameDataset

    assert issubclass(MotionVideoFrameDataset, VideoFrameDataset)

    video_path = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (16, 16)
    )
    try:
        # Write 3 distinct BGR frames (pure blue, pure green, pure red).
        f0 = np.zeros((16, 16, 3), dtype=np.uint8)
        f0[:, :, 0] = 250  # B
        f1 = np.zeros((16, 16, 3), dtype=np.uint8)
        f1[:, :, 1] = 250  # G
        f2 = np.zeros((16, 16, 3), dtype=np.uint8)
        f2[:, :, 2] = 250  # R
        for fr in (f0, f1, f2):
            writer.write(fr)
    finally:
        writer.release()

    with VideoFrameDataset(video_path) as ds:
        assert ds.fps(None) == 0
        assert ds.frame_width(None) == 0
        assert ds.frame_height(None) == 0
        pairs = list(ds)
        assert len(pairs) == 2

    with MotionVideoFrameDataset(video_path) as rgb_ds:
        rgb_pairs = list(rgb_ds)
        assert len(rgb_pairs) == 2
        # In RGB order, the first frame (originally pure blue in BGR) has R < B.
        first_rgb = rgb_pairs[0][0]
        assert int(first_rgb[..., 2].mean()) > int(first_rgb[..., 0].mean())


# ---------------------------------------------------------------------------
# 5. figures.py 1x1 grid, handle/figure cleanup, and lean import
# ---------------------------------------------------------------------------


def test_create_figure_from_images_1x1_grid_and_no_figure_leak(
    tmp_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    from annolid.utils.figures import create_figure_from_images

    img_dir = tmp_path / "frames"
    img_dir.mkdir()
    Image.fromarray(np.full((16, 16, 3), 120, dtype=np.uint8)).save(
        img_dir / "frame_0007.png"
    )
    out_file = tmp_path / "out" / "single_panel.png"

    saved = create_figure_from_images(
        img_dir, rows=1, cols=1, output_file=out_file, dpi=72, show=False
    )
    assert saved == out_file
    assert out_file.is_file()
    assert plt.get_fignums() == []

    with pytest.raises(ValueError, match="rows and cols"):
        create_figure_from_images(img_dir, rows=0, cols=1)
    with pytest.raises(ValueError, match="dpi"):
        create_figure_from_images(img_dir, rows=1, cols=1, dpi=0)
    with pytest.raises(FileNotFoundError):
        create_figure_from_images(tmp_path / "does_not_exist")


def test_figures_module_does_not_eagerly_import_matplotlib() -> None:
    probe = (
        "import sys; import annolid.utils.figures; "
        "assert 'matplotlib' not in sys.modules, 'matplotlib eagerly imported'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 6. shapes.py degenerate polygon guard
# ---------------------------------------------------------------------------


def test_sample_grid_in_polygon_degenerate_and_invalid_grid_size() -> None:
    from annolid.utils.shapes import sample_grid_in_polygon

    # Collinear points produce a zero-area bounding box; must not ZeroDivisionError.
    pts = sample_grid_in_polygon([(5, 5), (5, 10), (5, 15)])
    assert pts.shape == (0, 2)

    with pytest.raises(ValueError, match="grid_size"):
        sample_grid_in_polygon([(0, 0), (10, 0), (10, 10), (0, 10)], grid_size=0)


# ---------------------------------------------------------------------------
# 7. LabelFile open validation & image handle closure
# ---------------------------------------------------------------------------


def test_label_file_open_rejects_invalid_mode_and_loads_image_cleanly(
    tmp_path: Path,
) -> None:
    from annolid.gui.label_file import LabelFile, open as label_file_open

    with pytest.raises(ValueError, match="Unsupported mode"):
        with label_file_open(tmp_path / "bad.json", "x"):
            pass

    img_path = tmp_path / "sample.png"
    Image.fromarray(np.zeros((12, 12, 3), dtype=np.uint8)).save(img_path)
    data = LabelFile.load_image_file(str(img_path))
    assert isinstance(data, bytes) and len(data) > 0
    assert LabelFile.load_image_file(str(tmp_path / "missing.png")) is None


# ---------------------------------------------------------------------------
# 8. TrackDialog & CanvasScreenshotWidget GUI regressions
# ---------------------------------------------------------------------------


def test_track_dialog_single_radio_group_and_cancel_preserves_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qtpy import QtWidgets

    from annolid.gui.widgets.track_dialog import TrackDialog

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    dlg = TrackDialog()
    try:
        # Must not duplicate radio widgets or shadow slider attributes.
        assert isinstance(dlg.slider, QtWidgets.QSlider)
        assert isinstance(dlg.top_k_slider, QtWidgets.QSlider)
        assert len(dlg.findChildren(QtWidgets.QRadioButton)) == 2

        dlg.trained_model = "/existing/model.pth"
        dlg.inputModelFileLineEdit.setText("/existing/model.pth")
        dlg.video_folder = "/existing/videos"
        dlg.inputVideoFileLineEdit.setText("/existing/videos")
        dlg.config_file = "/existing/config.yaml"
        dlg.inputFileLineEdit.setText("/existing/config.yaml")
        dlg.out_dir = "/existing/out"
        dlg.outFileDirEdit.setText("/existing/out")

        # Simulate user clicking Cancel in every file dialog (Qt returns "").
        monkeypatch.setattr(
            QtWidgets.QFileDialog,
            "getOpenFileName",
            lambda *a, **kw: ("", ""),
        )
        monkeypatch.setattr(
            QtWidgets.QFileDialog,
            "getExistingDirectory",
            lambda *a, **kw: "",
        )
        dlg.onInputModelFileButtonClicked()
        dlg.onInputVideoFolderButtonClicked()
        dlg.onInputFileButtonClicked()
        dlg.onOutDirButtonClicked()

        assert dlg.trained_model == "/existing/model.pth"
        assert dlg.inputModelFileLineEdit.text() == "/existing/model.pth"
        assert dlg.video_folder == "/existing/videos"
        assert dlg.config_file == "/existing/config.yaml"
        assert dlg.out_dir == "/existing/out"
    finally:
        dlg.close()


def test_canvas_screenshot_widget_null_pixmap_none_here_and_save_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qtpy import QtGui, QtWidgets

    from annolid.gui.widgets.screen_shot import CanvasScreenshotWidget

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    info_msgs: list[tuple[str, str]] = []
    warn_msgs: list[tuple[str, str]] = []
    monkeypatch.setattr(
        CanvasScreenshotWidget,
        "_show_message_box",
        lambda self, title, msg: info_msgs.append((title, msg)),
    )
    monkeypatch.setattr(
        CanvasScreenshotWidget,
        "_show_warning_box",
        lambda self, title, msg: warn_msgs.append((title, msg)),
    )

    # 1. Null QPixmap must be detected via .isNull()
    null_canvas = MagicMock()
    null_canvas.grab.return_value = QtGui.QPixmap()
    widget = CanvasScreenshotWidget(canvas=null_canvas, here=None)
    assert widget._get_default_screenshot_filename().endswith("annolid_canvas.png")
    assert widget.save_canvas_screenshot() is False
    assert info_msgs[-1][0] == "No Canvas Content"

    # 2. Failed save() must warn and return False
    fake_pixmap = MagicMock()
    fake_pixmap.isNull.return_value = False
    fake_pixmap.save.return_value = False
    canvas = MagicMock()
    canvas.grab.return_value = fake_pixmap
    widget2 = CanvasScreenshotWidget(canvas=canvas, here=tmp_path / "app.py")
    monkeypatch.setattr(
        widget2, "_get_save_file_path", lambda _default: str(tmp_path / "out.png")
    )
    assert widget2.save_canvas_screenshot() is False
    assert warn_msgs[-1][0] == "Save Failed"


# ---------------------------------------------------------------------------
# 9. data/videos.py test_cmd timeout, transform.load_image, annotation/events
# ---------------------------------------------------------------------------


def test_data_videos_test_cmd_enforces_timeout() -> None:
    from annolid.data.videos import test_cmd

    ok, err = test_cmd(
        [sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.2
    )
    assert ok is False
    assert isinstance(err, subprocess.TimeoutExpired)


def test_postprocessing_transform_load_image_validation(tmp_path: Path) -> None:
    from annolid.postprocessing.transform import load_image

    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "missing.png")

    bad_file = tmp_path / "corrupt.png"
    bad_file.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="Failed to decode"):
        load_image(bad_file)


def test_annotation_event_roundtrip_and_defensive_copy() -> None:
    from annolid.annotation.events import Event

    participants = ["mouse_1", "mouse_2"]
    ev = Event(
        name="grooming",
        start_time=1.5,
        end_time=4.0,
        color="#ff0000",
        participants=participants,
    )
    participants.append("mutated")
    assert ev.participants == ["mouse_1", "mouse_2"]
    assert ev.duration() == pytest.approx(2.5)
    assert ev.is_valid() is True

    d = ev.to_dict()
    d["participants"].append("mutated_again")
    assert ev.participants == ["mouse_1", "mouse_2"]
    assert Event.from_dict(ev.to_dict()) == ev

    invalid_ev = Event(name="bad", start_time=5.0, end_time=2.0)
    assert invalid_ev.is_valid() is False


def test_augmentation_end_to_end_without_imgaug(tmp_path: Path) -> None:
    import json

    from annolid.data.augmentation import Augmentation

    # Empty dataset returns empty set without crashing.
    empty_dir = tmp_path / "empty_ds"
    empty_dir.mkdir()
    assert Augmentation(empty_dir).augment() == set()

    # Imbalanced dataset: rare_mouse (1) vs common_a (3) and common_b (3) -> median 3.0.
    ds_dir = tmp_path / "frames_ds"
    ds_dir.mkdir()

    def _write_frame(stem: str, labels: list[str]) -> Path:
        img_path = ds_dir / f"{stem}.png"
        Image.fromarray(np.full((24, 24, 3), 100, dtype=np.uint8)).save(img_path)
        json_path = ds_dir / f"{stem}.json"
        record = {
            "version": "5.0.0",
            "flags": {},
            "imagePath": img_path.name,
            "imageData": None,
            "imageHeight": 24,
            "imageWidth": 24,
            "shapes": [
                {
                    "label": lbl,
                    "points": [[2.0, 2.0], [10.0, 2.0], [10.0, 10.0]],
                    "shape_type": "polygon",
                }
                for lbl in labels
            ],
        }
        json_path.write_text(json.dumps(record), encoding="utf-8")
        return json_path

    _write_frame("f0", ["common_a", "common_b"])
    _write_frame("f1", ["common_a", "common_b"])
    rare_json = _write_frame("f2", ["common_a", "common_b", "rare_mouse"])

    assert (
        Augmentation._resolve_image_path(rare_json, {"imagePath": "f2.png"})
        == ds_dir / "f2.png"
    )
    assert Augmentation._resolve_image_path(rare_json, {}) == ds_dir / "f2.jpg"

    aug = Augmentation(ds_dir, seed=42)
    augmented_sources = aug.augment()
    assert augmented_sources == {rare_json}

    aug_dir = tmp_path / "frames_ds_aug"
    assert aug_dir.is_dir()
    aug_jsons = sorted(aug_dir.glob("*.json"))
    aug_jpgs = sorted(aug_dir.glob("*.jpg"))
    # median=3, rare_mouse count=1 -> 2 augmented samples generated
    assert len(aug_jsons) == 2
    assert len(aug_jpgs) == 2
    for jf, imgf in zip(aug_jsons, aug_jpgs):
        payload = json.loads(jf.read_text(encoding="utf-8"))
        assert payload["imagePath"] == imgf.name
        assert payload["imageData"] is None
        assert len(payload["shapes"]) == 3
        with Image.open(imgf) as im:
            assert im.size == (24, 24)
