"""Regression tests for Annolid depth I/O, utilities, downloader, engine, and GUI."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import threading
from types import SimpleNamespace
import warnings

import cv2
import numpy as np
import pytest
from qtpy import QtCore, QtGui, QtWidgets

from annolid.utils.cancellation import InferenceCancelledError
from annolid.utils.depth_io import (
    build_depth_record,
    colorize_depth_map,
    decode_depth_png_b64,
    decode_depth_record,
    depth_finite_stats,
    encode_depth_png_b64,
    quantize_depth_u16,
)


def _ensure_qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _write_synthetic_video(
    path: Path,
    *,
    num_frames: int = 6,
    width: int = 32,
    height: int = 24,
    fps: float = 30.0,
) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), f"Failed to open VideoWriter for {path}"
    try:
        for idx in range(num_frames):
            frame = np.full((height, width, 3), idx * 30 % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return path


# ---------------------------------------------------------------------------
# 1. Lean shared depth_io codec & visualization
# ---------------------------------------------------------------------------


def test_depth_io_roundtrip_nonfinite_stats_and_error_guards() -> None:
    depth = np.array(
        [[1.0, 2.5, np.nan], [4.0, np.inf, 9.0]],
        dtype=np.float32,
    )
    record = build_depth_record("clip.mp4", 7, depth, 2, 3)
    assert record["frame_index"] == 7
    assert record["video_name"] == "clip.mp4"
    assert record["otherData"]["depth_map"]["dtype"] == "uint16"

    decoded = decode_depth_record(record)
    assert decoded.shape == (2, 3)
    assert decoded.dtype == np.float32
    assert float(decoded[0, 0]) == pytest.approx(1.0, abs=1e-3)
    assert float(decoded[0, 1]) == pytest.approx(2.5, abs=1e-3)
    assert float(decoded[1, 2]) == pytest.approx(9.0, abs=1e-3)

    # uint8 PNG records also decode cleanly using 255.0 normalization.
    u8_b64 = encode_depth_png_b64(np.array([[0, 255]], dtype=np.uint8))
    u8_dec = decode_depth_record(
        {
            "otherData": {
                "depth_map": {
                    "image_data": u8_b64,
                    "scale": {"min": 2.0, "max": 6.0},
                }
            }
        }
    )
    assert np.allclose(u8_dec, np.array([[2.0, 6.0]], dtype=np.float32))

    # All-NaN stats emit no warnings and return finite zeros.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stats = depth_finite_stats(np.full((4, 4), np.nan, dtype=np.float32))
    assert stats == {"min": 0.0, "max": 0.0, "mean": 0.0}
    assert caught == []

    # Colorize supports both grayscale RGB/RGBA and Inferno RGB/RGBA.
    gray_rgba, lo, hi = colorize_depth_map(depth, grayscale=True, alpha=200)
    assert gray_rgba.shape == (2, 3, 4)
    assert int(gray_rgba[0, 0, 3]) == 200
    assert np.array_equal(gray_rgba[..., 0], gray_rgba[..., 1])
    assert np.array_equal(gray_rgba[..., 1], gray_rgba[..., 2])
    assert hi > lo

    # Corrupt payloads raise clean ValueError.
    with pytest.raises(ValueError):
        decode_depth_png_b64("%%%not-base64%%%")
    with pytest.raises(ValueError):
        decode_depth_png_b64(base64.b64encode(b"not-a-png").decode("ascii"))
    with pytest.raises(ValueError):
        decode_depth_record({"otherData": {"depth_map": {"image_data": ""}}})
    with pytest.raises(ValueError):
        decode_depth_record(
            {
                "otherData": {
                    "depth_map": {
                        "image_data": u8_b64,
                        "scale": {"min": float("nan"), "max": 1.0},
                    }
                }
            }
        )

    # Constant depth quantizes without NaN/Inf.
    q, qmin, qmax = quantize_depth_u16(np.full((3, 3), 5.0, dtype=np.float32))
    assert q.dtype == np.uint16
    assert np.isfinite(qmin) and np.isfinite(qmax) and qmax > qmin


# ---------------------------------------------------------------------------
# 2. depth/utils/util.py & dc_utils.py
# ---------------------------------------------------------------------------


def test_depth_util_ignores_nonfinite_even_where_mask_is_zero() -> None:
    from annolid.depth.utils import util

    pred = np.array([[1.0, 2.0, np.nan], [3.0, 4.0, np.inf]], dtype=np.float32)
    target = 2.0 * pred + 3.0
    target[0, 2] = np.nan
    target[1, 2] = -np.inf
    mask = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float32)

    scale, shift = util.compute_scale_and_shift(pred, target, mask)
    assert scale == pytest.approx(2.0, abs=1e-5)
    assert shift == pytest.approx(3.0, abs=1e-5)

    scale_only = util.compute_scale(pred, 3.0 * pred, mask)
    assert scale_only == pytest.approx(3.0, abs=1e-4)

    # Empty / all-masked inputs degrade cleanly.
    assert util.compute_scale_and_shift(pred, target, np.zeros_like(mask)) == (1.0, 0.0)
    assert util.compute_scale(pred, target, np.zeros_like(mask)) == 0.0

    # Integer frames interpolate cleanly in float32 without uint8 wraparound.
    blended = util.get_interpolate_frames(
        [np.array([0, 200], dtype=np.uint8), np.array([0, 200], dtype=np.uint8)],
        [np.array([100, 250], dtype=np.uint8), np.array([100, 250], dtype=np.uint8)],
    )
    assert blended[0].dtype == np.float32
    assert blended[0].tolist() == pytest.approx([0.0, 200.0])
    assert blended[1].tolist() == pytest.approx([100.0, 250.0])


def test_dc_utils_guards_unreadable_empty_decord_and_atomic_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.depth.utils import dc_utils

    # OpenCV path raises FileNotFoundError on missing video.
    monkeypatch.setattr(dc_utils, "DECORD_AVAILABLE", False)
    with pytest.raises(FileNotFoundError, match="Unable to open video"):
        dc_utils.read_video_frames(tmp_path / "missing.mp4", process_length=5)

    # OpenCV path downscales with INTER_AREA and strides cleanly.
    vid_path = _write_synthetic_video(
        tmp_path / "sample.mp4", num_frames=6, width=40, height=30, fps=30.0
    )
    frames, eff_fps = dc_utils.read_video_frames(
        vid_path, process_length=10, target_fps=15.0, max_res=20
    )
    assert frames.ndim == 4 and frames.shape[0] == 3
    assert frames.shape[1] <= 20 and frames.shape[2] <= 20
    assert frames.shape[1] % 2 == 0 and frames.shape[2] % 2 == 0
    assert eff_fps == pytest.approx(15.0)

    # Decord 0-frame video returns empty array instead of IndexError.
    class _EmptyDecordReader:
        def __init__(self, *_a, **_k) -> None:
            pass

        def __len__(self) -> int:
            return 0

        def get_avg_fps(self) -> float:
            return 25.0

    monkeypatch.setattr(dc_utils, "DECORD_AVAILABLE", True)
    monkeypatch.setattr(dc_utils, "VideoReader", _EmptyDecordReader, raising=False)
    monkeypatch.setattr(dc_utils, "cpu", lambda _i: None, raising=False)
    empty_frames, decord_fps = dc_utils.read_video_frames(vid_path, process_length=5)
    assert empty_frames.shape == (0, 0, 0, 3)
    assert decord_fps == pytest.approx(25.0)

    # save_video rejects empty sequences.
    with pytest.raises(ValueError, match="empty frame sequence"):
        dc_utils.save_video(np.zeros((0, 8, 8), dtype=np.float32), tmp_path / "e.mp4")

    # save_video cleans up partial temp file on mid-encode failure.
    out_fail = tmp_path / "broken.mp4"

    class _FailingWriter:
        def __init__(self, path: str) -> None:
            self._path = Path(path)
            self._path.write_bytes(b"partial-mp4")

        def append_data(self, _frame: np.ndarray) -> None:
            raise OSError("disk full")

        def close(self) -> None:
            pass

    monkeypatch.setattr(
        dc_utils.imageio,
        "get_writer",
        lambda path, **_k: _FailingWriter(path),
    )
    with pytest.raises(OSError, match="disk full"):
        dc_utils.save_video(
            np.ones((2, 8, 8), dtype=np.float32),
            out_fail,
            fps=10,
            is_depths=True,
        )
    assert not out_fail.exists()
    assert list(tmp_path.glob(".broken.*.tmp.mp4")) == []


# ---------------------------------------------------------------------------
# 3. download_weights.py lazy import, 0-byte recovery, and cancellation
# ---------------------------------------------------------------------------


def test_download_weights_lazy_import_zero_byte_redownload_and_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import importlib

    download_weights = importlib.import_module("annolid.depth.download_weights")

    # CLI --list works without touching huggingface_hub.
    monkeypatch.setattr(
        download_weights,
        "_import_hf_hub_download",
        lambda: (_ for _ in ()).throw(AssertionError("should not import hf_hub")),
    )
    assert download_weights.main(["--list"]) == 0
    assert "video_depth_anything_vits" in capsys.readouterr().out

    # 0-byte checkpoint is treated as missing and re-downloaded; modern hf_hub
    # signature without local_dir_use_symlinks is handled cleanly.
    stale_zero = tmp_path / "video_depth_anything_vits.pth"
    stale_zero.write_bytes(b"")
    calls: list[dict] = []

    def _fake_hf_download(
        *,
        repo_id: str,
        filename: str,
        local_dir: str,
        repo_type: str,
        revision: str,
        cache_dir,
    ) -> str:
        calls.append({"repo_id": repo_id, "filename": filename})
        downloaded = Path(local_dir) / filename
        downloaded.write_bytes(b"checkpoint-bytes")
        return str(downloaded)

    monkeypatch.setattr(
        download_weights, "_import_hf_hub_download", lambda: _fake_hf_download
    )
    download_weights.ensure_checkpoints(["video_depth_anything_vits"], dest=tmp_path)
    assert len(calls) == 1
    assert stale_zero.read_bytes() == b"checkpoint-bytes"

    # Existing non-empty checkpoint is skipped.
    download_weights.ensure_checkpoints(["video_depth_anything_vits"], dest=tmp_path)
    assert len(calls) == 1

    # Cancelled stop_event aborts before downloading.
    stop_evt = threading.Event()
    stop_evt.set()
    with pytest.raises(InferenceCancelledError):
        download_weights.ensure_checkpoints(
            ["video_depth_anything_vitb"], dest=tmp_path, stop_event=stop_evt
        )


# ---------------------------------------------------------------------------
# 4. depth/run.py validation, inference_mode, cancellation, batch & regions
# ---------------------------------------------------------------------------


def test_depth_run_early_validation_device_inference_mode_and_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    from annolid.depth import run as depth_run

    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"stub-video")
    out_dir = tmp_path / "out"

    # Invalid encoder / input_size / focal_length must fail BEFORE checkpoint download.
    monkeypatch.setattr(
        depth_run,
        "ensure_checkpoints",
        lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("ensure_checkpoints must not run before validation")
        ),
    )
    with pytest.raises(ValueError, match="Unknown encoder"):
        depth_run.run_video_depth_anything(str(video_path), str(out_dir), encoder="bad")
    with pytest.raises(ValueError, match="input_size"):
        depth_run.run_video_depth_anything(str(video_path), str(out_dir), input_size=0)
    with pytest.raises(ValueError, match="focal_length"):
        depth_run.run_video_depth_anything(
            str(video_path),
            str(out_dir),
            save_point_cloud_ply=True,
            focal_length_x=-5.0,
        )

    monkeypatch.setattr(depth_run, "ensure_checkpoints", lambda *_a, **_k: None)

    # Verify inference_mode(), explicit device="cpu", all-NaN stats, and atomic NPZ.
    seen_inference_mode: list[bool] = []
    seen_devices: list[str] = []
    preview_payloads: list[dict] = []

    class _StreamingModel:
        def infer_video_depth_one(self, frame, *, device, **_kw):
            seen_inference_mode.append(torch.is_inference_mode_enabled())
            seen_devices.append(str(device))
            h, w = frame.shape[:2]
            if len(seen_devices) == 1:
                return np.full((h, w), np.nan, dtype=np.float32)
            return np.linspace(1.0, 4.0, h * w, dtype=np.float32).reshape(h, w)

    def _fake_iter(_path, **_kw):
        frames = [np.full((6, 8, 3), i * 10, dtype=np.uint8) for i in range(2)]
        return iter(frames), 20.0, [0, 2]

    monkeypatch.setattr(depth_run, "_iterate_frames", _fake_iter)
    monkeypatch.setattr(depth_run, "_load_model", lambda *_a, **_k: _StreamingModel())

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = depth_run.run_video_depth_anything(
            str(video_path),
            str(out_dir),
            streaming=True,
            device="cpu",
            save_npz=True,
            save_depth_frames=True,
            preview_callback=preview_payloads.append,
        )
    assert caught == []
    assert seen_inference_mode == [True, True]
    assert seen_devices == ["cpu", "cpu"]
    assert preview_payloads[0]["depth_stats"]["mean"] == 0.0
    assert Path(res["npz"][0]).is_file()
    loaded_npz = np.load(res["npz"][0])
    assert loaded_npz["depths"].shape == (2, 6, 8)
    assert len(res["depth_frames"]) == 2

    # Cooperative stop_event cancels mid-stream and leaves no temp/partial NDJSON.
    cancel_dir = tmp_path / "cancelled"
    stop_evt = threading.Event()
    calls = 0

    class _CancelModel:
        def infer_video_depth_one(self, frame, **_kw):
            nonlocal calls
            calls += 1
            if calls == 1:
                stop_evt.set()
            return np.ones(frame.shape[:2], dtype=np.float32)

    monkeypatch.setattr(depth_run, "_load_model", lambda *_a, **_k: _CancelModel())
    with pytest.raises(InferenceCancelledError):
        depth_run.run_video_depth_anything(
            str(video_path),
            str(cancel_dir),
            streaming=True,
            device="cpu",
            stop_event=stop_evt,
        )
    assert calls == 1
    assert not (cancel_dir / "depth.ndjson").exists()
    assert list(cancel_dir.glob(".depth.*.tmp")) == []


def test_depth_run_batch_empty_guard_and_region_rasterization_caching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    from annolid.depth import run as depth_run

    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"stub-video")
    out_dir = tmp_path / "batch_out"

    monkeypatch.setattr(depth_run, "ensure_checkpoints", lambda *_a, **_k: None)
    monkeypatch.setattr(
        depth_run,
        "_load_model",
        lambda *_a, **_k: SimpleNamespace(infer_video_depth=lambda **_kw: (None, 30.0)),
    )
    monkeypatch.setattr(
        depth_run,
        "_load_frames",
        lambda *_a, **_k: (np.zeros((0, 0, 0, 3), dtype=np.uint8), 30.0, []),
    )
    with pytest.raises(RuntimeError, match="No frames were loaded"):
        depth_run.run_video_depth_anything(
            str(video_path), str(out_dir), streaming=False, device="cpu"
        )

    # Region rasterization: first-shape-wins, circle support, NaN-point guard.
    shapes = [
        {
            "label": "first_rect",
            "shape_type": "rectangle",
            "points": [[0, 0], [5, 5]],
        },
        {
            "label": "second_overlap",
            "shape_type": "rectangle",
            "points": [[2, 2], [9, 9]],
        },
        {
            "label": "circle_region",
            "shape_type": "circle",
            "points": [[15, 15], [18, 15]],
        },
        {
            "label": "bad_nan",
            "shape_type": "polygon",
            "points": [[float("nan"), 0], [1, 1], [0, 2]],
        },
    ]
    labels = depth_run._rasterize_shape_labels(shapes, 20, 20, 20, 20).reshape(20, 20)
    assert labels[3, 3] == "first_rect"
    assert labels[7, 7] == "second_overlap"
    assert labels[15, 15] == "circle_region"
    assert labels[19, 0] == ""

    # Cached AnnotationStore is resolved once across multiple frames.
    tracking_dir = tmp_path / "clip"
    tracking_dir.mkdir()
    store_inits = 0

    class _FakeStore:
        def get_frame(self, idx: int):
            return {
                "imageWidth": 4,
                "imageHeight": 4,
                "shapes": [
                    {
                        "label": f"animal_{idx}",
                        "shape_type": "rectangle",
                        "points": [[0, 0], [3, 3]],
                    }
                ],
            }

    def _counting_for_frame_path(_fp):
        nonlocal store_inits
        store_inits += 1
        return _FakeStore()

    monkeypatch.setattr(
        depth_run.AnnotationStore,
        "for_frame_path",
        staticmethod(_counting_for_frame_path),
    )

    class _BatchModel:
        def infer_video_depth(self, frames, **_kw):
            assert torch.is_inference_mode_enabled() is True
            return np.ones((frames.shape[0], 4, 4), dtype=np.float32), 24.0

    monkeypatch.setattr(depth_run, "_load_model", lambda *_a, **_k: _BatchModel())
    monkeypatch.setattr(
        depth_run,
        "_load_frames",
        lambda *_a, **_k: (np.zeros((3, 4, 4, 3), dtype=np.uint8), 24.0, [0, 1, 2]),
    )
    res = depth_run.run_video_depth_anything(
        str(video_path),
        str(out_dir),
        streaming=False,
        device="cpu",
        save_point_clouds=True,
        include_region_labels=True,
    )
    assert store_inits == 1
    assert len(res["point_cloud_csv"]) == 3
    csv_text = Path(res["point_cloud_csv"][1]).read_text(encoding="utf-8")
    assert "animal_1" in csv_text


# ---------------------------------------------------------------------------
# 5. DepthSettingsDialog & DepthManager GUI improvements
# ---------------------------------------------------------------------------


def test_depth_settings_dialog_exposes_new_controls_and_dependent_states() -> None:
    _ensure_qapp()
    from annolid.gui.widgets.depth_settings_dialog import (
        DEFAULT_DEPTH_CONFIG,
        DepthSettingsDialog,
    )

    dialog = DepthSettingsDialog(
        config={
            "encoder": "vitb",
            "device": "cpu",
            "save_point_clouds": False,
            "save_point_cloud_ply": True,
            "save_npz": True,
            "save_exr": True,
            "show_preview": False,
            "focal_length_x": 512.5,
            "focal_length_y": 520.0,
            "output_dir": "/tmp/custom_depth",
        }
    )
    try:
        # PLY enabled -> focal lengths enabled, CSV region labels still disabled.
        assert dialog.include_region_chk.isEnabled() is False
        assert dialog.focal_length_x_spin.isEnabled() is True
        assert dialog.focal_length_y_spin.isEnabled() is True

        vals = dialog.values()
        assert vals["device"] == "cpu"
        assert vals["save_point_cloud_ply"] is True
        assert vals["save_npz"] is True
        assert vals["save_exr"] is True
        assert vals["show_preview"] is False
        assert vals["focal_length_x"] == pytest.approx(512.5)
        assert vals["focal_length_y"] == pytest.approx(520.0)
        assert vals["output_dir"] == "/tmp/custom_depth"

        dialog.reset_to_defaults()
        reset_vals = dialog.values()
        for key, expected in DEFAULT_DEPTH_CONFIG.items():
            assert reset_vals[key] == expected
        assert dialog.focal_length_x_spin.isEnabled() is False
    finally:
        dialog.close()


def test_depth_manager_grayscale_custom_output_dir_corrupt_record_and_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qapp()
    from annolid.gui.widgets.depth_manager import DepthManager

    video_a = tmp_path / "video_a.mp4"
    video_a.write_bytes(b"a")
    video_b = tmp_path / "video_b.mp4"
    video_b.write_bytes(b"b")

    custom_dir = tmp_path / "custom_depth_out"
    custom_dir.mkdir()
    rec_a = build_depth_record(
        video_a.name,
        0,
        np.linspace(0.0, 5.0, 64, dtype=np.float32).reshape(8, 8),
        8,
        8,
    )
    (custom_dir / "depth.ndjson").write_text(json.dumps(rec_a) + "\n", encoding="utf-8")

    class _CanvasStub:
        def __init__(self) -> None:
            self.pixmap = QtGui.QPixmap(8, 8)
            self.pixmap.fill(QtCore.Qt.black)
            self.last_overlay = None

        def setDepthPreviewOverlay(self, overlay) -> None:
            self.last_overlay = overlay

    class _WindowStub(QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.video_file = str(video_a)
            self.filename = ""
            self.frame_number = 0
            self.canvas = _CanvasStub()
            self.settings = None
            self._config = {
                "video_depth_anything": {
                    "output_dir": str(custom_dir),
                    "grayscale": False,
                }
            }
            self.messages: list[str] = []

        def statusBar(self):
            return SimpleNamespace(
                showMessage=lambda msg, *_a, **_k: self.messages.append(str(msg))
            )

    window = _WindowStub()
    dm = DepthManager(window)

    # Custom output_dir resolves when video_name matches, not for a different video.
    assert dm.resolve_depth_ndjson_path() == (custom_dir / "depth.ndjson").resolve()
    window.video_file = str(video_b)
    assert dm.resolve_depth_ndjson_path() == video_b.parent / "video_b" / "depth.ndjson"

    # Switch back to video_a, index and render inferno vs grayscale overlays.
    window.video_file = str(video_a)
    dm.load_depth_ndjson_records()
    dm.update_overlay_for_frame(0)
    ov_color = window.canvas.last_overlay.copy()
    assert ov_color is not None and ov_color.shape == (8, 8, 4)
    assert not np.array_equal(ov_color[..., 0], ov_color[..., 2])

    window._config["video_depth_anything"]["grayscale"] = True
    dm.invalidate_overlay_cache(refresh=True)
    ov_gray = window.canvas.last_overlay.copy()
    assert np.array_equal(ov_gray[..., 0], ov_gray[..., 1])
    assert np.array_equal(ov_gray[..., 1], ov_gray[..., 2])

    # Corrupt depth record returns None instead of crashing frame scrub.
    assert (
        dm._load_depth_overlay_from_record(
            {"otherData": {"depth_map": {"image_data": "!!!corrupt!!!"}}}
        )
        is None
    )

    # Cancellation via InferenceCancelledError restores canvas without critical popup.
    critical_calls: list[str] = []
    restored: list[bool] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "critical",
        lambda *_a, **_k: critical_calls.append("critical"),
    )
    monkeypatch.setattr(dm, "_restore_canvas_frame", lambda: restored.append(True))
    dm._depth_preview_active = True
    dm._handle_video_depth_finished(
        InferenceCancelledError("cancelled"),
        output_dir=str(custom_dir),
        worker_thread=None,
    )
    assert critical_calls == []
    assert restored == [True]
    assert any("cancelled" in m.lower() for m in window.messages)

    # Completion after user switched to a different video does NOT clobber current canvas.
    reload_calls: list[bool] = []
    info_calls: list[bool] = []
    monkeypatch.setattr(
        dm, "load_depth_ndjson_records", lambda: reload_calls.append(True)
    )
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        lambda *_a, **_k: info_calls.append(True),
    )
    dm._active_video_file = video_a.resolve()
    window.video_file = str(video_b)
    dm._handle_video_depth_finished(
        {"depth_ndjson": [str(custom_dir / "depth.ndjson")]},
        output_dir=str(custom_dir),
        worker_thread=None,
    )
    assert reload_calls == []
    assert info_calls == [True]


def test_depth_manager_forwards_new_kwargs_stop_prompt_profile_and_close_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qapp()
    import annolid.depth as depth_pkg
    from annolid.gui.mixins.window_lifecycle_mixin import WindowLifecycleMixin
    from annolid.gui.widgets.depth_manager import DepthManager
    from annolid.gui.widgets.settings_profile_flow import (
        SettingsProfile,
        _apply_depth,
    )

    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"v")
    captured_kwargs: dict[str, object] = {}

    class _FakeWorker(QtCore.QObject):
        progress_signal = QtCore.Signal(int)
        preview_signal = QtCore.Signal(object)
        finished_signal = QtCore.Signal(object)

        def __init__(self, fn, *args, **kwargs) -> None:
            super().__init__()
            self._fn = fn
            self._args = args
            self._kwargs = dict(kwargs)
            captured_kwargs.update(kwargs)

        def run(self) -> None:
            pass

        def request_stop(self) -> None:
            pass

    class _FakeThread(QtCore.QThread):
        def __init__(self) -> None:
            super().__init__()
            self._running = False

        def start(self, *_a, **_k) -> None:
            self._running = True

        def isRunning(self) -> bool:
            return self._running

    class _WindowStub(QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.video_file = str(video_path)
            self.filename = ""
            self.frame_number = 0
            self.canvas = None
            self.settings = None
            self._config = {
                "video_depth_anything": {
                    "encoder": "vitb",
                    "device": "cpu",
                    "save_point_clouds": True,
                    "save_point_cloud_ply": True,
                    "focal_length_x": 600.0,
                    "focal_length_y": 610.0,
                    "show_preview": False,
                }
            }

        def statusBar(self):
            return SimpleNamespace(showMessage=lambda *_a, **_k: None)

    monkeypatch.setattr("annolid.gui.widgets.depth_manager.FlexibleWorker", _FakeWorker)
    monkeypatch.setattr(
        "annolid.gui.widgets.depth_manager.configure_worker_thread_stack",
        lambda _t: _FakeThread(),
    )
    monkeypatch.setattr(
        "annolid.gui.widgets.depth_manager.anchor_thread", lambda *_a, **_k: None
    )
    monkeypatch.setattr(
        depth_pkg, "run_video_depth_anything", lambda *_a, **_k: {}, raising=False
    )

    window = _WindowStub()
    dm = DepthManager(window)
    window.depth_manager = dm
    dm.run_video_depth_anything()

    assert captured_kwargs["encoder"] == "vitb"
    assert captured_kwargs["device"] == "cpu"
    assert captured_kwargs["save_point_cloud_ply"] is True
    assert captured_kwargs["focal_length_x"] == pytest.approx(600.0)
    assert captured_kwargs["focal_length_y"] == pytest.approx(610.0)

    # Re-invoking while running offers Stop confirmation and invokes stop() on Yes.
    stop_calls: list[bool] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "question",
        lambda *_a, **_k: QtWidgets.QMessageBox.Yes,
    )
    monkeypatch.setattr(dm, "stop", lambda *_a, **_k: stop_calls.append(True))
    dm.run_video_depth_anything()
    assert stop_calls == [True]

    # _apply_depth invalidates overlay cache and refreshes.
    invalidated: list[bool] = []
    monkeypatch.setattr(
        dm,
        "invalidate_overlay_cache",
        lambda *, refresh=False: invalidated.append(bool(refresh)),
    )
    _apply_depth(
        window,
        SettingsProfile(
            name="gray",
            workflow="video_depth_anything",
            settings={"grayscale": True},
        ),
    )
    assert invalidated == [True]

    # WindowLifecycleMixin.closeEvent stops active depth_manager cleanly.
    close_stops: list[tuple[int, bool]] = []

    class _CloseHost(WindowLifecycleMixin, QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.dirty = False
            self.settings = SimpleNamespace(setValue=lambda *_a, **_k: None)
            self.depth_manager = SimpleNamespace(
                stop=lambda timeout_ms=3000, restore_canvas=True: close_stops.append(
                    (timeout_ms, restore_canvas)
                )
            )

        def clean_up(self) -> None:
            pass

    host = _CloseHost()
    host.closeEvent(QtGui.QCloseEvent())
    assert close_stops == [(2000, False)]


def test_odd_dimension_libx264_encoding_zero_byte_guard_exr_and_shape_alignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    from annolid.depth import run as depth_run
    from annolid.depth.utils import dc_utils
    from annolid.utils.depth_io import pad_frame_to_even

    # pad_frame_to_even is zero-copy for even shapes and pads odd shapes by 1 px.
    even_arr = np.zeros((16, 18, 3), dtype=np.uint8)
    assert pad_frame_to_even(even_arr) is even_arr
    odd_arr = np.arange(15 * 17, dtype=np.uint8).reshape(15, 17)
    padded_2d = pad_frame_to_even(odd_arr)
    assert padded_2d.shape == (16, 18)
    assert np.array_equal(padded_2d[:15, :17], odd_arr)

    # Real FFmpeg libx264 save_video succeeds with non-zero readable MP4 on odd (15x17) depths!
    odd_depths = np.stack(
        [
            np.linspace(0.5, 5.0, 15 * 17, dtype=np.float32).reshape(15, 17),
            np.linspace(1.0, 6.0, 15 * 17, dtype=np.float32).reshape(15, 17),
        ]
    )
    out_mp4 = tmp_path / "odd_depth.mp4"
    dc_utils.save_video(odd_depths, out_mp4, fps=10, is_depths=True, grayscale=False)
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0
    cap = cv2.VideoCapture(str(out_mp4))
    try:
        assert cap.isOpened()
        ok, frame = cap.read()
        assert ok and frame is not None
        assert frame.shape[:2] == (16, 18)
    finally:
        cap.release()

    # Streaming run_video_depth_anything also produces valid non-zero MP4 on odd frames
    # and handles depth/frame shape mismatch cleanly for depth.ndjson & point clouds!
    video_path = tmp_path / "odd_clip.mp4"
    video_path.write_bytes(b"stub")
    out_dir = tmp_path / "odd_stream_out"

    class _OddModel:
        def infer_video_depth_one(self, frame, **_kw):
            # Return depth map with slightly different odd size than RGBA input frame.
            return np.linspace(1.0, 3.0, 15 * 17, dtype=np.float32).reshape(15, 17)

    monkeypatch.setattr(depth_run, "ensure_checkpoints", lambda *_a, **_k: None)
    monkeypatch.setattr(depth_run, "_load_model", lambda *_a, **_k: _OddModel())
    monkeypatch.setattr(
        depth_run,
        "_iterate_frames",
        lambda *_a, **_k: (
            iter([np.full((13, 19, 4), 128, dtype=np.uint8) for _ in range(2)]),
            10.0,
            [0, 1],
        ),
    )
    res = depth_run.run_video_depth_anything(
        str(video_path),
        str(out_dir),
        streaming=True,
        device="cpu",
        save_depth_video=True,
        save_point_clouds=True,
        save_point_cloud_ply=True,
    )
    vis_mp4 = Path(res["depth_visualization"][0])
    assert vis_mp4.is_file() and vis_mp4.stat().st_size > 0
    assert Path(res["point_cloud_csv"][0]).is_file()
    assert Path(res["point_cloud_ply"][0]).is_file()
    rec = json.loads(
        Path(res["depth_ndjson"][0]).read_text(encoding="utf-8").splitlines()[0]
    )
    assert decode_depth_record(rec).shape == (15, 17)

    # Zero-byte encoder output raises RuntimeError instead of promoting a corrupt MP4.
    class _ZeroByteWriter:
        def __init__(self, path: str) -> None:
            Path(path).write_bytes(b"")

        def append_data(self, _frame: np.ndarray) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(
        dc_utils.imageio, "get_writer", lambda path, **_k: _ZeroByteWriter(path)
    )
    zero_mp4 = tmp_path / "zero.mp4"
    with pytest.raises(RuntimeError, match="wrote 0 bytes"):
        dc_utils.save_video(odd_depths, zero_mp4, fps=10, is_depths=True)
    assert not zero_mp4.exists()
    assert list(tmp_path.glob(".zero.*.tmp.mp4")) == []

    # _write_depth_exr_frame writes atomically, recreates header on shape change,
    # and cleans temp file on write error.
    created_headers: list[tuple[int, int]] = []
    written_payloads: list[int] = []

    class _FakeHeader(dict):
        def __init__(self, width: int, height: int) -> None:
            super().__init__()
            created_headers.append((width, height))
            self["dataWindow"] = SimpleNamespace(
                min=SimpleNamespace(x=0, y=0),
                max=SimpleNamespace(x=width - 1, y=height - 1),
            )

    fail_next = {"flag": False}

    class _FakeOutputFile:
        def __init__(self, path: str, _header) -> None:
            self._path = Path(path)

        def writePixels(self, pixels: dict[str, bytes]) -> None:
            if fail_next["flag"]:
                self._path.write_bytes(b"partial-exr")
                raise OSError("exr write failed")
            written_payloads.append(len(pixels["Z"]))
            self._path.write_bytes(pixels["Z"])

        def close(self) -> None:
            pass

    fake_openexr = SimpleNamespace(Header=_FakeHeader, OutputFile=_FakeOutputFile)
    fake_imath = SimpleNamespace(
        Channel=lambda pt: pt,
        PixelType=SimpleNamespace(FLOAT="FLOAT", __call__=lambda *a: "FLOAT"),
    )
    fake_imath.PixelType = type(
        "_PT", (), {"FLOAT": "FLOAT", "__init__": lambda self, v: None}
    )

    exr_dir = tmp_path / "exr_frames"
    non_contig = np.arange(24, dtype=np.float32).reshape(4, 6)[:, ::2]  # (4, 3)
    hdr = depth_run._write_depth_exr_frame(
        non_contig,
        exr_dir / "f0.exr",
        openexr_mod=fake_openexr,
        imath_mod=fake_imath,
    )
    assert (exr_dir / "f0.exr").is_file()
    assert written_payloads == [4 * 3 * 4]
    # Changing shape forces a new header instead of reusing mismatched dimensions.
    hdr = depth_run._write_depth_exr_frame(
        np.ones((5, 7), dtype=np.float32),
        exr_dir / "f1.exr",
        openexr_mod=fake_openexr,
        imath_mod=fake_imath,
        exr_header=hdr,
    )
    assert created_headers == [(3, 4), (7, 5)]
    assert (exr_dir / "f1.exr").is_file()

    fail_next["flag"] = True
    with pytest.raises(OSError, match="exr write failed"):
        depth_run._write_depth_exr_frame(
            np.ones((5, 7), dtype=np.float32),
            exr_dir / "f2.exr",
            openexr_mod=fake_openexr,
            imath_mod=fake_imath,
            exr_header=hdr,
        )
    assert not (exr_dir / "f2.exr").exists()
    assert list(exr_dir.glob(".f2.*.tmp.exr")) == []


def test_depth_manager_restore_canvas_frame_live_video_and_cached_image_fallbacks() -> (
    None
):
    _ensure_qapp()
    from annolid.gui.widgets.depth_manager import DepthManager

    # 1. Synthetic non-disk filename + active video_loader -> calls set_frame_number.
    reloaded_frames: list[int] = []
    win_live = SimpleNamespace(
        filename="/nonexistent/clip_000000005.png",
        frame_number=5,
        video_loader=object(),
        canvas=SimpleNamespace(loadPixmap=lambda *_a, **_k: None),
        set_frame_number=lambda idx: reloaded_frames.append(int(idx)),
    )
    dm_live = DepthManager.__new__(DepthManager)
    QtCore.QObject.__init__(dm_live, None)
    dm_live.window = win_live
    dm_live._restore_canvas_frame()
    assert reloaded_frames == [5]

    # 2. Synthetic non-disk filename without video_loader -> restores cached window.image.
    loaded_pixmaps: list[QtGui.QPixmap] = []
    predicted: list[tuple] = []
    cached = QtGui.QImage(12, 10, QtGui.QImage.Format_RGB888)
    cached.fill(QtGui.QColor(10, 20, 30))
    win_cached = SimpleNamespace(
        filename="/nonexistent/clip_000000002.png",
        frame_number=2,
        video_loader=None,
        image=cached,
        canvas=SimpleNamespace(
            loadPixmap=lambda pm, clear_shapes=False: loaded_pixmaps.append(pm)
        ),
        loadPredictShapes=lambda fn, path: predicted.append((fn, path)),
    )
    dm_cached = DepthManager.__new__(DepthManager)
    QtCore.QObject.__init__(dm_cached, None)
    dm_cached.window = win_cached
    dm_cached._restore_canvas_frame()
    assert len(loaded_pixmaps) == 1 and not loaded_pixmaps[0].isNull()
    assert predicted == [(2, "/nonexistent/clip_000000002.png")]
