"""Comprehensive regression and feature tests for Annolid's optical-flow stack."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd
import pytest

from annolid.motion import (
    farneback_torch,
    flow_ops,
    flow_runner,
    flow_viz,
    optical_flow,
)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _write_moving_circle_video(
    path: Path,
    *,
    num_frames: int = 8,
    width: int = 64,
    height: int = 48,
    dx_per_frame: int = 3,
) -> Path:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (width, height),
    )
    assert writer.isOpened()
    try:
        for i in range(num_frames):
            frame = np.full((height, width, 3), 20, dtype=np.uint8)
            cv2.circle(
                frame, (14 + i * dx_per_frame, height // 2), 8, (230, 170, 50), -1
            )
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_lean_imports_for_optical_flow_ops_and_kinematics() -> None:
    """New flow_ops, DIS backend, flow_viz legend, and kinematics_stats stay lean."""
    code = """
import sys

BLOCKED = {
    "torch",
    "torchvision",
    "pandas",
    "matplotlib",
    "scipy",
    "sklearn",
    "skimage",
    "pycocotools",
}

class _Blocker:
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".")[0]
        if root in BLOCKED:
            raise ModuleNotFoundError(f"Blocked optional extra: {fullname}")
        return None

sys.meta_path.insert(0, _Blocker())

import annolid.motion as m
import annolid.motion.flow_ops as flow_ops
import annolid.motion.flow_viz as fv
import annolid.postprocessing.kinematics_stats as ks

assert m.read_flo is flow_ops.read_flo
assert m.write_flo is flow_ops.write_flo
assert m.warp_image_with_flow is flow_ops.warp_image_with_flow
assert m.compute_fb_consistency is flow_ops.compute_fb_consistency
assert m.summarize_mask_optical_flow is flow_ops.summarize_mask_optical_flow
assert m.make_colorwheel_legend is fv.make_colorwheel_legend
assert hasattr(ks, "analyze_kinematics")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean import failed:\n{proc.stderr}"


def test_dis_optical_flow_backend_and_normalization() -> None:
    assert "dis" in optical_flow.OPTICAL_FLOW_BACKENDS
    assert optical_flow.normalize_optical_flow_backend("dis") == "dis"
    assert optical_flow.normalize_optical_flow_backend("dis_ultrafast") == "dis"
    assert optical_flow.normalize_optical_flow_backend("dis (opencv fast)") == "dis"
    assert optical_flow.optical_flow_backend_combo_index("dis") == 3
    assert optical_flow.resolve_dis_preset("dis_ultrafast") == "ultrafast"
    assert optical_flow.resolve_dis_preset("dis_medium") == "medium"
    assert optical_flow.resolve_dis_preset("dis") == "fast"

    rng = np.random.default_rng(123)
    prev = rng.integers(0, 255, size=(64, 80, 3), dtype=np.uint8)
    curr = np.roll(prev, 3, axis=1)

    flow = optical_flow.compute_optical_flow_field(
        prev, curr, backend="dis", dis_preset="fast"
    )
    assert flow.shape == (64, 80, 2)
    assert flow.dtype == np.float32
    assert np.isfinite(flow).all()
    # Center pixels shifted +3 in x.
    assert float(np.median(flow[12:-12, 12:-12, 0])) > 1.5
    assert abs(float(np.median(flow[12:-12, 12:-12, 1]))) < 1.0

    # Also supports uint16 inputs cleanly through to_uint8_grayscale.
    prev_u16 = (prev[..., 0].astype(np.uint16)) * 257
    curr_u16 = (curr[..., 0].astype(np.uint16)) * 257
    flow_u16 = optical_flow.compute_optical_flow_field(
        prev_u16, curr_u16, backend="dis_ultrafast"
    )
    assert flow_u16.shape == (64, 80, 2)
    assert np.isfinite(flow_u16).all()


def test_optical_flow_dtype_nan_angle_wrap_empty_and_mask_guards() -> None:
    # 1. 2D bool / int64 / float16 / NaN frames do not crash or zero-out flow.
    rng = np.random.default_rng(5)
    base = rng.uniform(0.0, 255.0, size=(32, 40)).astype(np.float32)
    shifted = np.roll(base, 2, axis=1)
    base_nan = base.copy()
    base_nan[0, 0] = np.nan

    flow_nan = optical_flow.compute_optical_flow_field(
        base_nan, shifted, prefer_cuda=False, use_umat=False
    )
    assert np.isfinite(flow_nan).all()
    assert float(np.median(flow_nan[6:-6, 6:-6, 0])) > 0.5

    for dtype in (np.bool_, np.float16, np.int64):
        f0 = (base > 128).astype(dtype) if dtype is np.bool_ else base.astype(dtype)
        f1 = (
            (shifted > 128).astype(dtype)
            if dtype is np.bool_
            else shifted.astype(dtype)
        )
        out = optical_flow.compute_optical_flow_field(
            f0, f1, scale=0.5, prefer_cuda=False, use_umat=False
        )
        assert out.shape == (32, 40, 2)
        assert np.isfinite(out).all()

    # 2. Negative angles wrap modulo 360° in flow_polar_to_hsv_bgr and flow_to_color.
    mag = np.full((8, 8), 5.0, dtype=np.float32)
    neg_bgr = optical_flow.flow_polar_to_hsv_bgr(
        mag, np.full((8, 8), -math.pi / 2.0, dtype=np.float32), angle_in_degrees=False
    )
    pos_bgr = optical_flow.flow_polar_to_hsv_bgr(
        mag,
        np.full((8, 8), 1.5 * math.pi, dtype=np.float32),
        angle_in_degrees=False,
    )
    np.testing.assert_array_equal(neg_bgr, pos_bgr)

    # 3. Empty flow maps never crash flow_hsv_to_bgr or flow_to_color.
    empty_flow = np.empty((0, 0, 2), dtype=np.float32)
    assert optical_flow.flow_hsv_to_bgr(
        optical_flow.flow_to_hsv_map(empty_flow)
    ).shape == (
        0,
        0,
        3,
    )
    assert flow_runner.flow_to_color(empty_flow).shape == (0, 0, 3)

    # 4. compute_mask_motion_index ignores negative (-1) and NaN mask values consistently.
    mag_map = np.full((10, 10), 4.0, dtype=np.float32)
    mag_map[:5, :] = 0.0
    mask_signed = np.full((10, 10), -1.0, dtype=np.float32)
    mask_signed[0, 0] = np.nan
    mask_signed[6:9, 2:6] = 1.0
    assert optical_flow.compute_mask_motion_index(
        mag_map, mask_signed
    ) == pytest.approx(4.0)

    # 5. _compute_effective_scale rejects NaN/Inf and clamps >1.0.
    with pytest.raises(ValueError):
        optical_flow._compute_effective_scale(64, 64, float("nan"), None)
    assert optical_flow._compute_effective_scale(64, 64, 2.5, None) == 1.0


def test_farneback_torch_even_winsize_parity_nan_sigma_and_max_mag() -> None:
    rng = np.random.default_rng(42)
    a = rng.integers(0, 255, size=(48, 64), dtype=np.uint8)
    b = np.roll(a, 2, axis=1)

    for ws in (2, 4, 14):
        f_cv = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 1, ws, 3, 5, 1.1, 0)
        f_t = farneback_torch.calc_optical_flow_farneback_torch(
            a, b, 0.5, 1, ws, 3, 5, 1.1, 0, device="cpu"
        )
        assert float(np.max(np.abs(f_cv - f_t))) < 5e-3

    # Single NaN input pixel does not contaminate the entire frame.
    a_f = a.astype(np.float32)
    a_f[0, 0] = np.nan
    f_nan = farneback_torch.calc_optical_flow_farneback_torch(
        a_f, b.astype(np.float32), device="cpu"
    )
    assert np.isfinite(f_nan).all()
    assert float(np.median(f_nan[8:-8, 8:-8, 0])) > 0.5

    # Degenerate tiny poly_sigma raises ValueError instead of ZeroDivisionError.
    with pytest.raises(ValueError, match="poly_sigma"):
        farneback_torch.farneback_prepare_gaussian(
            5, 0.001, device=farneback_torch.torch.device("cpu")
        )

    # Negative max_magnitude raises ValueError instead of flipping vector directions.
    with pytest.raises(ValueError, match="max_magnitude"):
        farneback_torch.calc_optical_flow_farneback_torch(
            a, b, device="cpu", max_magnitude=-2.0
        )


def test_flow_ops_flo_io_warping_fb_consistency_and_mask_summary(
    tmp_path: Path,
) -> None:
    # 1. Middlebury .flo atomic write & read roundtrip + safety guards.
    flow = np.zeros((24, 32, 2), dtype=np.float32)
    flow[..., 0] = 2.5
    flow[..., 1] = -1.25
    flo_path = tmp_path / "sample.flo"
    flow_ops.write_flo(flo_path, flow)
    loaded = flow_ops.read_flo(flo_path)
    np.testing.assert_allclose(loaded, flow, atol=1e-6)
    with pytest.raises(ValueError, match="max_bytes"):
        flow_ops.read_flo(flo_path, max_bytes=32)

    # 2. Backward warping recovers frame 0 from frame 1 shifted by (+3, +2).
    img0 = np.zeros((32, 40, 3), dtype=np.uint8)
    img0[10:20, 12:22] = (50, 180, 240)
    img1 = np.zeros_like(img0)
    img1[12:22, 15:25] = (50, 180, 240)
    fwd = np.zeros((32, 40, 2), dtype=np.float32)
    fwd[..., 0] = 3.0
    fwd[..., 1] = 2.0
    warped, valid = flow_ops.warp_image_with_flow(img1, fwd, return_valid_mask=True)
    assert valid[15, 17]
    np.testing.assert_array_equal(warped[10:20, 12:22], img0[10:20, 12:22])

    # Instance mask warping preserves integer labels without interpolation artifacts.
    mask1 = np.zeros((32, 40), dtype=np.int32)
    mask1[12:22, 15:25] = 7
    warped_mask = flow_ops.warp_mask_with_flow(mask1, fwd)
    assert set(np.unique(warped_mask)).issubset({0, 7})
    assert int(warped_mask[15, 17]) == 7

    # 3. Forward-backward consistency identifies consistent vs occluded regions.
    bwd = np.zeros_like(fwd)
    bwd[..., 0] = -3.0
    bwd[..., 1] = -2.0
    # Corrupt one patch to simulate occlusion inconsistency.
    bwd[12:18, 15:21, 0] = 10.0
    fb = flow_ops.compute_fb_consistency(fwd, bwd)
    assert fb["valid_mask"][2, 2]
    assert fb["occlusion_mask"][12, 14]
    assert fb["out_of_bounds_mask"][0, 39]

    # 4. Rich per-mask optical flow summary + directional coherence.
    roi = np.zeros((32, 40), dtype=bool)
    roi[4:12, 4:12] = True
    summary = flow_ops.summarize_mask_optical_flow(
        fwd, roi, occlusion_mask=fb["occlusion_mask"]
    )
    assert summary["pixel_count"] == 64
    assert summary["valid_pixel_count"] == 64
    assert summary["mean_dx"] == pytest.approx(3.0, abs=1e-5)
    assert summary["mean_dy"] == pytest.approx(2.0, abs=1e-5)
    assert summary["directional_coherence"] == pytest.approx(1.0, abs=1e-5)


def test_flow_viz_overflow_and_colorwheel_legend_and_runner_video_export(
    tmp_path: Path,
) -> None:
    # Overflow / NaN clip_flow guard.
    huge = np.full((8, 8, 2), 1e38, dtype=np.float32)
    img_huge = flow_viz.flow_to_image(huge, clip_flow=float("nan"))
    assert img_huge.shape == (8, 8, 3)
    assert not np.all(img_huge == 255)

    # Legend rendering in both colorwheel and HSV modes (RGB and RGBA).
    leg_cw = flow_viz.make_colorwheel_legend(64, mode="colorwheel", as_rgba=True)
    leg_hsv = flow_viz.make_colorwheel_legend(64, mode="hsv", as_rgba=False)
    assert leg_cw.shape == (64, 64, 4)
    assert int(leg_cw[0, 0, 3]) == 0
    assert int(leg_cw[32, 32, 3]) == 255
    assert leg_hsv.shape == (64, 64, 3)

    # flow_runner DIS backend + NDJSON p95 scale + overlay video export + NDJSON ROI bridge.
    vid = _write_moving_circle_video(tmp_path / "clip.mp4", num_frames=6)
    ndjson_path = tmp_path / "clip_flow.ndjson"
    out_mp4 = tmp_path / "clip_flow_viz.mp4"
    flow_runner.process_video_flow(
        str(vid),
        backend="dis",
        dis_preset="ultrafast",
        save_ndjson=str(ndjson_path),
        save_video=str(out_mp4),
        video_mode="side_by_side",
        visualization="colorwheel",
        draw_legend=True,
    )
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0
    cap = cv2.VideoCapture(str(out_mp4))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 128
    cap.release()

    lines = ndjson_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 5
    rec0 = json.loads(lines[0])
    assert "p95" in rec0["otherData"]["flow_mag_raw"]["scale"]

    mask = np.ones((48, 64), dtype=bool)
    roi_stats = flow_ops.compute_mask_motion_from_flow_ndjson(
        ndjson_path, {1: {"mouse": mask}, 2: {"mouse": mask}}
    )
    assert set(roi_stats.keys()) == {1, 2}
    assert roi_stats[1]["mouse"]["mean_magnitude"] > 0.0

    # float16 encode saturates >65504 instead of turning into inf -> 0.0.
    big = np.full((8, 8), 100000.0, dtype=np.float32)
    enc = flow_runner.encode_flow_array(big, quantize=False)
    dec = flow_runner.decode_flow_component(enc, 8, 8)
    assert dec is not None
    assert float(dec.min()) > 60000.0
    # Unknown dtype is rejected explicitly.
    assert (
        flow_runner.decode_flow_component({"dtype": "bogus", "values": [[1]]}, 1, 1)
        is None
    )


def test_draw_flow_rgba_noncontiguous_and_small_image() -> None:
    from annolid.utils.draw import draw_flow

    rgba = np.zeros((32, 32, 4), dtype=np.uint8)
    flow = np.zeros((32, 32, 2), dtype=np.float32)
    flow[..., 0] = 6.0
    # Default 3-tuple quiver must still have opaque alpha on RGBA canvas.
    out = draw_flow(rgba, flow, step=16, draw_arrowheads=True)
    assert out.shape == (32, 32, 4)
    # Arrow shaft pixels away from base dot have non-zero alpha.
    assert int(out[8, 12, 3]) == 255

    # Non-contiguous slice with in_place=True succeeds and writes back.
    big = np.zeros((64, 64, 3), dtype=np.uint8)
    view = big[::2, ::2]
    res = draw_flow(view, flow, step=16, in_place=True)
    assert res is view
    assert int(view.sum()) > 0

    # Tiny image smaller than step/2 still renders center vector.
    tiny = np.zeros((6, 6, 3), dtype=np.uint8)
    tiny_flow = np.full((6, 6, 2), 2.0, dtype=np.float32)
    tiny_out = draw_flow(tiny, tiny_flow, step=16)
    assert int(tiny_out.sum()) > 0


def test_frame_sampling_end_frame_minus_one_and_gmc_sparse_flow_mask(
    tmp_path: Path,
) -> None:
    from annolid.data.frame_sampling import (
        select_flow_frame_indices,
        select_uniform_frame_indices,
    )
    from annolid.tracker.gmc import GMC

    assert select_uniform_frame_indices(10, 4, start_frame=0, end_frame=-1) == [
        0,
        3,
        6,
        9,
    ]
    vid = _write_moving_circle_video(tmp_path / "sample.mp4", num_frames=10)
    selected, scores = select_flow_frame_indices(
        vid, num_frames=3, end_frame=-1, min_frame_gap=1, backend="dis"
    )
    assert len(selected) == 3
    assert len(scores) >= 3

    # GMC sparseOptFlow handles uint16/float64 and ignores moving foreground detections.
    rng = np.random.default_rng(9)
    bg = rng.integers(30, 220, size=(96, 128), dtype=np.uint8)
    f0 = bg.copy()
    f1 = bg.copy()
    # Large moving foreground box inside [20:70, 30:90] while background is static.
    f0[20:70, 30:80] = rng.integers(0, 255, size=(50, 50), dtype=np.uint8)
    f1[20:70, 40:90] = f0[20:70, 30:80]
    gmc = GMC(method="sparseOptFlow", downscale=1)
    gmc.apply(f0.astype(np.uint16) * 257, detections=[[28, 18, 82, 72]])
    warp = gmc.apply(f1.astype(np.uint16) * 257, detections=[[38, 18, 92, 72]])
    assert warp.dtype == np.float64
    # Static background must yield near-zero camera translation.
    assert abs(float(warp[0, 2])) < 1.0
    assert abs(float(warp[1, 2])) < 1.0

    # ECC returns float64 consistently.
    gmc_ecc = GMC(method="ecc", downscale=2)
    w_ecc0 = gmc_ecc.apply(f0.astype(np.float64))
    assert w_ecc0.dtype == np.float64

    # Path traversal in GMC file sequence name is rejected.
    with pytest.raises(ValueError, match="Unsafe GMC sequence name"):
        GMC(method="file", verbose=("../etc/passwd", False))


def test_labelme2csv_polygon_features_and_classifier_motion_ablation(
    tmp_path: Path,
) -> None:
    from annolid.annotation.labelme2csv import _extract_shape_motion_index
    from annolid.behavior.models.polygon_frame_classifier import (
        PolygonFeatureConfig,
        PolygonFrameDataset,
        _make_loss,
    )
    from annolid.datasets.polygon_features import resolve_motion_indices
    import torch

    # _extract_shape_motion_index handles scientific +exp, NaN, bool, empty string.
    assert _extract_shape_motion_index(
        {"motion_index": "", "description": "motion_index: 1.5e+02"}
    ) == pytest.approx(150.0)
    assert _extract_shape_motion_index({"motion_index": float("nan")}) == -1
    assert _extract_shape_motion_index({"motion_index": True}) == -1

    # resolve_motion_indices sanitizes NaN and -1 sentinels to 0.0.
    df_track = pd.DataFrame(
        [
            {
                "frame_number": 5,
                "instance_name": "intruder",
                "motion_index": float("nan"),
            },
            {"frame_number": 5, "instance_name": "resident", "motion_index": -1.0},
        ]
    )
    assert resolve_motion_indices(df_track, 5, "v.mp4") == (0.0, 0.0)

    # compute_motion_index=False MUST NOT leak intruder/resident motion_index into features!
    base_rows = [
        {
            "video": "v1",
            "frame": "v1_000000000.json",
            "label": "idle",
            "intruder_features": "[0,0,10,0,10,10,0,10]",
            "resident_features": "[20,0,30,0,30,10,20,10]",
            "intruder_area": 100.0,
            "resident_area": 100.0,
            "intruder_centroid": "[5.0, 5.0]",
            "resident_centroid": "[25.0, 5.0]",
            "intruder_perimeter": 40.0,
            "resident_perimeter": 40.0,
            "intruder_motion_index": 1.0,
            "resident_motion_index": 1.0,
            "inter_animal_distance": 20.0,
            "relative_velocity": 0.0,
            "facing_angle": 0.0,
        }
    ]
    df_a = pd.DataFrame(base_rows)
    df_b = df_a.copy()
    df_b["intruder_motion_index"] = 999.0
    csv_a = tmp_path / "poly_a.csv"
    csv_b = tmp_path / "poly_b.csv"
    df_a.to_csv(csv_a, index=False)
    df_b.to_csv(csv_b, index=False)

    cfg_no_motion = PolygonFeatureConfig(
        compute_motion_index=False, compute_dynamic_features=False
    )
    ds_a = PolygonFrameDataset(
        csv_a, cfg_no_motion, window_size=1, label_to_index={"idle": 0}
    )
    ds_b = PolygonFrameDataset(
        csv_b, cfg_no_motion, window_size=1, label_to_index={"idle": 0}
    )
    np.testing.assert_array_equal(ds_a.video_features["v1"], ds_b.video_features["v1"])

    # FocalLoss and LabelSmoothingCrossEntropy work with class_weights=None.
    logits = torch.randn(4, 3)
    targets = torch.tensor([0, 1, 2, 1], dtype=torch.long)
    focal = _make_loss("focal", None, focal_gamma=2.0, label_smoothing=0.0)
    smooth = _make_loss("cross_entropy", None, focal_gamma=2.0, label_smoothing=0.1)
    assert torch.isfinite(focal(logits, targets))
    assert torch.isfinite(smooth(logits, targets))


def test_gui_optical_flow_preview_indexer_stop_reload_and_tracking_worker(
    tmp_path: Path,
) -> None:
    from qtpy import QtCore, QtWidgets

    from annolid.gui.widgets.optical_flow_dialog import FlowOptionsDialog
    from annolid.gui.widgets.optical_flow_manager import OpticalFlowManager
    from annolid.gui.widgets.optical_flow_tool import OpticalFlowTool
    from annolid.jobs.tracking_worker import TrackingWorker

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    _ = app

    # 1. TrackingWorker._select_device() uses self.global_config (previously crashed with AttributeError).
    tw = TrackingWorker(processing_jobs=[], global_config={"use_cpu_only": True})
    assert str(tw.device) == "cpu"

    # 2. FlowOptionsDialog handles DIS backend (disables Farneback + RAFT groups).
    dlg = FlowOptionsDialog(default_backend="dis")
    assert dlg._backend_value() == "dis"
    assert dlg.farneback_group.isEnabled() is False
    assert dlg.raft_combo.isEnabled() is False

    # 3. OpticalFlowManager.reload_settings(reset_missing=True) resets to fresh defaults.
    ini_path = str(tmp_path / "reset_test.ini")

    class _CanvasStub:
        def __init__(self) -> None:
            self.last_overlay = None

        def setFlowPreviewOverlay(self, ov) -> None:
            self.last_overlay = ov

    class _WinStub(QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.settings = QtCore.QSettings(ini_path, QtCore.QSettings.IniFormat)
            self.canvas = _CanvasStub()
            self.frame_number = 1
            self.dirty = True
            self.seek_calls: list[int] = []

        def set_frame_number(self, idx: int) -> None:
            self.seek_calls.append(idx)

    win = _WinStub()
    mgr = OpticalFlowManager(win)
    mgr.set_backend("raft")
    mgr.set_compute_optical_flow(False)
    assert mgr.optical_flow_backend == "raft"
    assert mgr.compute_optical_flow is False

    win.settings.clear()
    win.settings.sync()
    mgr.reload_settings(reset_missing=True)
    assert mgr.optical_flow_backend == "farneback"
    assert mgr.compute_optical_flow is True
    assert win.optical_flow_backend == "farneback"

    # 4. Fast NDJSON indexer rejects truncated corrupt lines and uses p95 scale.
    ndjson_path = tmp_path / "truncated_flow.ndjson"
    flow = np.full((16, 16, 2), 2.0, dtype=np.float32)
    flow[0, 0] = [50.0, 0.0]  # single huge outlier pixel
    good_rec = flow_runner._build_flow_record("v.mp4", 1, flow, 16, 16)
    truncated_line = '{"version": "OpticalFlow", "frame_index": 2, "otherData": {"flow_dx_raw": {"data": "abc'
    ndjson_path.write_text(
        json.dumps(good_rec) + "\n" + truncated_line + "\n", encoding="utf-8"
    )
    resolved_p, offsets, global_mag, bad_lines = OpticalFlowTool.index_flow_ndjson_file(
        ndjson_path
    )
    assert resolved_p == ndjson_path
    assert set(offsets.keys()) == {1}
    assert bad_lines == 1
    # Must reflect p95 (~2.83), NOT single-pixel outlier max (50.0).
    assert global_mag is not None and global_mag < 5.0

    # 5. Live preview preserves overlay across frame reload, respects dirty=True, and stop() resets _live_running.
    tool = mgr.optical_flow_tool
    tool._live_running = True
    tool._live_run_opacity = 80
    win.flow_opacity = 40
    ov = np.full((16, 16, 4), 200, dtype=np.uint8)
    tool._on_preview({"overlay": ov, "frame_index": 3, "mean_flow": {"magnitude": 1.5}})
    assert win.seek_calls == []  # dirty=True avoided modal unsaved-changes prompt
    assert win.canvas.last_overlay is not None
    # Dynamic opacity rescale (80% -> 40% halves alpha ~200 -> ~100).
    assert int(win.canvas.last_overlay[0, 0, 3]) == pytest.approx(100, abs=2)

    # Async frame load clearing canvas is restored by update_overlay_for_frame(3).
    win.canvas.last_overlay = None
    tool.update_overlay_for_frame(3)
    assert win.canvas.last_overlay is not None

    tool.stop()
    assert tool.is_live_running() is False


def test_freezing_kinematics_morphology_and_frame_files_fixes(tmp_path: Path) -> None:
    from annolid.core.media.timing import FrameTimestamps
    from annolid.postprocessing.freezing_analyzer import (
        FreezingAnalyzer,
        summarize_freezing_bouts,
    )
    from annolid.postprocessing.freezing_event_analyzer import FreezingEventAnalyzer
    from annolid.postprocessing.kinematics_stats import (
        analyze_kinematics,
        write_kinematics_report_bundle,
    )
    from annolid.services.morphology_state_discovery import (
        _extract_frame_number,
        _smooth_state_sequence,
        load_entity_observations_from_source,
    )
    from annolid.utils.files import create_tracking_csv_file, get_freezing_results
    from annolid.utils.frame_files import (
        find_most_recent_file,
        get_frame_number_from_json,
        is_duplicate,
        remove_custom_duplicates,
    )

    # 1. FreezingAnalyzer deep=True preserves sub-pixel flow and reorders (dy, dx) -> (dx, dy).
    import torch

    class _SubpixelDeformModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(self, src: torch.Tensor, _tgt: torch.Tensor):
            h, w = src.shape[-2:]
            flow = torch.zeros((1, 2, h, w), dtype=torch.float32)
            flow[:, 0] = 0.25  # dy
            flow[:, 1] = 0.40  # dx
            return src, flow

    fa = FreezingAnalyzer(tmp_path / "dummy.mp4", None)
    fa.motion_model = _SubpixelDeformModel()
    frame = np.zeros((16, 20), dtype=np.uint8)
    deep_flow = fa.motion(frame, frame, deep=True, device="cpu")
    assert deep_flow[8, 8, 0] == pytest.approx(0.40, abs=1e-5)  # dx
    assert deep_flow[8, 8, 1] == pytest.approx(0.25, abs=1e-5)  # dy

    # 2. summarize_freezing_bouts handles inf frame_number, duplicate timestamp_s, missing frame_number.
    bad_df = pd.DataFrame(
        {
            "frame_number": [0, 1, 2, float("inf")],
            "instance_name": ["m1"] * 4,
            "freezing": [1, 1, 1, 1],
            "timestamp_s": [0.0, 0.0, 0.0, 0.0],
        }
    )
    summary = summarize_freezing_bouts(
        bad_df, fps=float("inf"), min_bout_duration_s=0.05
    )
    assert summary["total_bouts"] == 1
    assert 0.0 <= summary["instances"]["m1"]["freezing_pct"] <= 100.0
    assert summarize_freezing_bouts(pd.DataFrame({"freezing": [1]})) == {
        "instances": {},
        "total_bouts": 0,
    }

    # 3. FreezingEventAnalyzer recognizes timestamp_s, numeric instance_name, and filters inf.
    fe_df = pd.DataFrame(
        {
            "instance_name": [1, 1, 1, 1],
            "frame_number": [0, 1, 2, float("inf")],
            "motion_index": [0.01, 0.02, 0.01, 0.01],
            "timestamp_s": [0.0, 0.1, 0.2, 0.3],
        }
    )
    fe_out = FreezingEventAnalyzer(
        fe_df, instance_name="1", threshold=0.1, min_duration=3
    ).analyze()
    assert len(fe_out) == 1
    assert fe_out.iloc[0]["start_time"] == pytest.approx(0.0)
    assert fe_out.iloc[0]["end_time"] == pytest.approx(0.2)

    # 4. kinematics_stats: VFR step_dt does not credit tracking gaps as freezing & writes headers on empty CSVs.
    kin_csv = tmp_path / "kin.csv"
    rows = []
    # Stationary frames 0..4, then a 100-frame tracking gap, then stationary frames 105..109.
    for f in list(range(0, 5)) + list(range(105, 110)):
        rows.append(
            {"frame_number": f, "instance_name": "mouse", "cx": 50.0, "cy": 50.0}
        )
    # Also include an inf coordinate row to verify sanitization.
    rows.append(
        {"frame_number": 200, "instance_name": "mouse", "cx": float("inf"), "cy": 50.0}
    )
    pd.DataFrame(rows).to_csv(kin_csv, index=False)

    ts_frames = np.arange(0, 120, dtype=np.int64)
    ts_secs = ts_frames.astype(np.float64) * 0.1  # 10 fps -> 100-frame gap is 10s
    vfr_ts = FrameTimestamps(
        frame_indices=ts_frames, timestamps_s=ts_secs, source_format="test"
    )
    rep = analyze_kinematics(
        kin_csv, fps=10.0, timestamps=vfr_ts, min_freeze_duration_s=0.3
    )
    # 10 observed frames at 0.1s each = 1.0s max (must NOT include the 10s occlusion gap!).
    assert rep.instances[0].freezing_seconds <= 1.2
    bundle_dir = tmp_path / "kin_bundle"
    artifacts = write_kinematics_report_bundle(
        rep, bundle_dir, include_plots=False, timestamps=vfr_ts
    )
    # Empty pairwise CSV still has valid header and loads cleanly with pd.read_csv.
    pw_df = pd.read_csv(artifacts["pairwise_csv"])
    assert "instance_a" in pw_df.columns

    # 5. morphology_state_discovery: zones.json doesn't overwrite frame 2, .jp2 parses frame 5, motion_index propagates.
    assert _extract_frame_number("frame_0005.jp2") == 5
    short_smoothed = _smooth_state_sequence(
        np.array([0, 1, 0, 0, 0], dtype=np.int64),
        np.array([0, 1, 2, 3, 4], dtype=np.int64),
        min_dwell_frames=3,
    )
    assert short_smoothed.tolist() == [0, 0, 0, 0, 0]

    ann_dir = tmp_path / "morph_dir"
    ann_dir.mkdir()
    (ann_dir / "clip_000000002.json").write_text(
        json.dumps(
            {
                "imagePath": "clip_000000002.png",
                "shapes": [
                    {
                        "label": "mouse",
                        "shape_type": "polygon",
                        "points": [[0, 0], [10, 0], [10, 10], [0, 10]],
                        "motion_index": 2.5,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (ann_dir / "trial_2_zones.json").write_text(
        json.dumps(
            {
                "shapes": [
                    {
                        "label": "arena_zone",
                        "shape_type": "polygon",
                        "points": [[0, 0], [100, 0], [100, 100], [0, 100]],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    obs = load_entity_observations_from_source(ann_dir)
    assert "mouse" in obs and len(obs["mouse"]) == 1
    assert obs["mouse"][0].optical_flow_magnitude == pytest.approx(2.5)

    # 6. frame_files & files utilities fixes.
    assert get_frame_number_from_json(Path("/tmp/v1.0/clip_000000007.json")) == 7
    assert is_duplicate(
        {"cx": 10.0, "cy": 20.0, "motion_index": float("nan")},
        {"cx": 10.0, "cy": 20.0, "motion_index": float("nan")},
        tol_motion=0.0,
    )
    dup_df = pd.DataFrame(
        [
            {"cx": 10.0, "cy": 20.0, "motion_index": 1.0},
            {"cx": 10.5, "cy": 20.0, "motion_index": 1.0},
        ],
        index=[0, 0],  # duplicate DataFrame index labels
    )
    assert len(remove_custom_duplicates(dup_df)) == 1

    store_dir = tmp_path / "store_only"
    store_dir.mkdir()
    (store_dir / "store_only_annotations.ndjson").write_text(
        '{"frame": 3, "shapes": []}\n', encoding="utf-8"
    )
    assert find_most_recent_file(str(store_dir), file_ext=".png") is None
    assert find_most_recent_file(str(store_dir), file_ext=".json") is not None

    # create_tracking_csv_file handles int64 vs str instance_name and video_path=None.
    csv_out = tmp_path / "track_merge.csv"
    pd.DataFrame(
        [
            {
                "frame_number": 0,
                "instance_name": 1,
                "cx": 5.0,
                "cy": 6.0,
                "motion_index": 0.2,
            }
        ]
    ).to_csv(csv_out, index=False)
    create_tracking_csv_file(
        [1], ["1"], [7.0], [8.0], [0.5], str(csv_out), None, fps=30
    )
    merged_df = pd.read_csv(csv_out)
    assert len(merged_df) == 2

    # get_freezing_results avoids trial_1 matching trial_10 and phoenix.csv.
    res_dir = tmp_path / "res"
    res_dir.mkdir()
    for fname in (
        "trial_1_motion.csv",
        "trial_10_motion.csv",
        "trial_1_phoenix.csv",
        "trial_1_results.mp4",
    ):
        (res_dir / fname).write_text("", encoding="utf-8")
    assert get_freezing_results(str(res_dir), "trial_1") == [
        "trial_1_motion.csv",
        "trial_1_results.mp4",
    ]


def test_residual_risks_cli_gui_controls_zero_copy_index_visualizer_and_training(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from qtpy import QtWidgets

    from annolid.behavior.training.polygon_frame_training import (
        _collect_cli_overrides,
        _parse_args,
    )
    from annolid.data.videos import extract_frames
    from annolid.engine.cli import main as cli_main
    from annolid.gui.widgets.optical_flow_dialog import FlowOptionsDialog
    from annolid.gui.widgets.optical_flow_tool import OpticalFlowTool
    from annolid.tracker.track_visualizer import (
        PointTrackVisualizer,
        _normalize_visibility,
    )

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    _ = app

    # 1. annolid-run optical-flow CLI subcommand end-to-end with DIS + CSV + NDJSON + JSON stdout.
    vid = _write_moving_circle_video(tmp_path / "cli_clip.mp4", num_frames=5)
    csv_out = tmp_path / "cli_stats.csv"
    ndjson_out = tmp_path / "cli_flow.ndjson"
    vid_out = tmp_path / "cli_viz.mp4"
    rc = cli_main(
        [
            "optical-flow",
            str(vid),
            "--backend",
            "dis",
            "--dis-preset",
            "ultrafast",
            "--csv",
            str(csv_out),
            "--ndjson",
            str(ndjson_out),
            "--save-video",
            str(vid_out),
            "--viz",
            "colorwheel",
            "--legend",
            "--json",
        ]
    )
    assert rc == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["backend"] == "dis"
    assert cli_payload["indexed_frames"] == 4
    assert csv_out.is_file() and ndjson_out.is_file() and vid_out.is_file()

    # 2. Zero-copy worker index_out matches file byte offsets directly & legend stamps RGBA overlay.
    index_out: dict[str, object] = {}
    ndjson_inline = tmp_path / "inline_flow.ndjson"
    flow_runner.process_video_flow(
        str(vid),
        backend="dis",
        save_ndjson=str(ndjson_inline),
        index_out=index_out,
    )
    assert index_out["path"] == ndjson_inline
    assert set(index_out["offsets"].keys()) == {1, 2, 3, 4}
    assert index_out["global_mag_max"] is not None

    flow = np.full((64, 64, 2), 2.0, dtype=np.float32)
    ov_no_leg = flow_runner.render_flow_overlay(
        flow, visualization="colorwheel", as_rgba=True, draw_legend=False
    )
    ov_leg = flow_runner.render_flow_overlay(
        flow, visualization="colorwheel", as_rgba=True, draw_legend=True
    )
    assert not np.array_equal(ov_no_leg, ov_leg)

    # 3. FlowOptionsDialog exposes DIS preset, CSV export, and colorwheel legend while keeping 13-tuple values().
    dlg = FlowOptionsDialog(
        default_backend="dis",
        default_viz="colorwheel",
        default_dis_preset="medium",
        default_export_csv=True,
        default_show_legend=True,
    )
    assert dlg.dis_preset_combo.isEnabled() is True
    assert dlg.show_legend_checkbox.isEnabled() is True
    dlg.accept()
    prefs = dlg.preferences()
    assert prefs is not None
    assert prefs.dis_preset == "medium"
    assert prefs.export_csv is True
    assert prefs.show_legend is True
    assert len(dlg.values()) == 13

    # OpticalFlowTool._on_worker_finished consumes precomputed index_out without rescanning disk.
    class _CanvasStub:
        def __init__(self) -> None:
            self.last_overlay = None

        def setFlowPreviewOverlay(self, ov) -> None:
            self.last_overlay = ov

    class _WinStub(QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.canvas = _CanvasStub()
            self.frame_number = 1

    w = _WinStub()
    tool = OpticalFlowTool(w)
    tool._active_ndjson_path = ndjson_inline
    tool._live_run_index_out = dict(index_out)
    orig_load = tool._load_records_from_path
    rescan_called = {"n": 0}

    def _fail_rescan(_p):
        rescan_called["n"] += 1
        return orig_load(_p)

    tool._load_records_from_path = _fail_rescan  # type: ignore[method-assign]
    orig_info = QtWidgets.QMessageBox.information
    QtWidgets.QMessageBox.information = staticmethod(lambda *_a, **_k: None)  # type: ignore[assignment]
    try:
        tool._on_worker_finished("ok")
    finally:
        QtWidgets.QMessageBox.information = orig_info  # type: ignore[assignment]
    assert rescan_called["n"] == 0
    assert tool.has_overlay_for_frame(1) is True
    assert w.canvas.last_overlay is not None

    # 4. PointTrackVisualizer: pad_value > 0 drops (0, 0) sentinels without phantom corner tracks,
    #    _normalize_visibility handles (B>1, T, 1), and dropout frames don't draw streaks to (0, 0).
    vis_b = _normalize_visibility(
        np.ones((2, 4, 1), dtype=bool), num_frames=4, num_points=1
    )
    assert vis_b is not None and vis_b.shape == (4, 1)

    frames = np.zeros((3, 32, 32, 3), dtype=np.uint8)
    tracks = np.zeros((3, 1, 2), dtype=np.float32)
    tracks[0, 0] = [16.0, 16.0]
    tracks[1, 0] = [0.0, 0.0]  # dropped out!
    tracks[2, 0] = [0.0, 0.0]
    viz = PointTrackVisualizer(pad_value=10, tracks_leave_trace=2, show_first_frame=0)
    rendered = viz.visualize(frames, tracks, save_video=False)
    # Corner pixel (10, 10) where padded (0, 0) would have been shifted MUST remain black (background),
    # not drawn with a phantom track dot or dropout streak.
    assert rendered.shape == (3, 52, 52, 3)
    assert tuple(int(v) for v in rendered[2, 10, 10]) == (0, 0, 0)

    # 5. videos.extract_frames handles missing video cleanly without crashing.
    list(
        extract_frames(
            str(tmp_path / "missing.mp4"),
            out_dir=str(tmp_path / "out"),
            num_frames=2,
            algo="flow",
            show_flow=True,
        )
    )

    # 6. polygon_frame_training._collect_cli_overrides honors explicit flags equal to parser default.
    raw = ["--num_epochs", "30", "--batch_size", "64"]
    parsed, p = _parse_args(raw)
    overrides = _collect_cli_overrides(parsed, p, raw_argv=raw)
    assert overrides["num_epochs"] == 30
    assert overrides["batch_size"] == 64
