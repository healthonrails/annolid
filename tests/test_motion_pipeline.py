"""Focused regression tests for motion, optical-flow, and freezing refactors."""

from __future__ import annotations

import base64
import gzip
import json
import os
from pathlib import Path
import sys
from unittest.mock import MagicMock

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pycocotools.mask as mask_util
import pytest
from qtpy import QtCore, QtWidgets

import annolid.motion as motion_pkg
from annolid.motion import deformation, flow_runner, optical_flow
from annolid.motion.farneback_torch import (
    calc_optical_flow_farneback_torch,
    farneback_prepare_gaussian,
)
from annolid.gui.widgets.optical_flow_dialog import FlowOptionsDialog
from annolid.gui.widgets.optical_flow_manager import OpticalFlowManager
import annolid.gui.widgets.optical_flow_tool as optical_flow_tool_mod
from annolid.gui.widgets.optical_flow_tool import FlowRunSettings, OpticalFlowTool
from annolid.postprocessing import motion_analysis
from annolid.postprocessing.freezing_analyzer import FreezingAnalyzer
from annolid.postprocessing.freezing_event_analyzer import FreezingEventAnalyzer
from annolid.postprocessing.motion_analyzer import analyze_motion_index

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _ensure_qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _write_synthetic_video(
    path: Path,
    *,
    num_frames: int = 5,
    width: int = 64,
    height: int = 48,
    static: bool = False,
) -> Path:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (width, height),
    )
    assert writer.isOpened()
    try:
        for idx in range(num_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            cx = 20 if static else (16 + idx * 4)
            cv2.circle(frame, (cx, 24), 8, (240, 180, 60), -1)
            writer.write(frame)
    finally:
        writer.release()
    return path


def _make_rle(height: int, width: int, x1: int, y1: int, x2: int, y2: int) -> str:
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y1:y2, x1:x2] = 1
    return str(mask_util.encode(np.asfortranarray(mask)))


# ---------------------------------------------------------------------------
# 1. Core optical-flow engine (farneback_torch, optical_flow, deformation)
# ---------------------------------------------------------------------------


def test_farneback_torch_matches_opencv_pyramid_min_size_cap() -> None:
    """Torch Farneback matches OpenCV's min_size=32 pyramid stopping rule."""
    rng = np.random.default_rng(0)
    for height, width, dx, dy, levels in (
        (128, 160, 12.0, -9.0, 3),
        (128, 160, 12.0, -9.0, 4),
        (48, 64, 4.0, -2.0, 1),
    ):
        base = np.zeros((height, width), np.float32)
        base[rng.integers(0, height, 300), rng.integers(0, width, 300)] = 255.0
        k = cv2.getGaussianKernel(9, 1.5)
        base = cv2.sepFilter2D(base, -1, k, k)
        nxt = cv2.warpAffine(
            base,
            np.float32([[1, 0, dx], [0, 1, dy]]),
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )

        f_cv = cv2.calcOpticalFlowFarneback(
            base, nxt, None, 0.5, levels, 15, 3, 5, 1.1, 0
        )
        f_th = calc_optical_flow_farneback_torch(
            base, nxt, 0.5, levels, 15, 3, 5, 1.1, 0, device="cpu"
        )
        epe = np.linalg.norm(f_th[5:-5, 5:-5] - f_cv[5:-5, 5:-5], axis=2)
        assert float(epe.mean()) < 1e-3
        assert float(epe.max()) < 1e-2

    import torch

    with pytest.raises(ValueError, match="poly_n"):
        farneback_prepare_gaussian(0, 1.1, torch.device("cpu"))
    with pytest.raises(ValueError, match="positive spatial"):
        calc_optical_flow_farneback_torch(
            np.zeros((0, 16), dtype=np.uint8),
            np.zeros((0, 16), dtype=np.uint8),
            device="cpu",
        )


def test_optical_flow_constant_magnitude_hsv_mask_motion_and_lazy_exports() -> None:
    # Constant non-zero motion must map to 255 (not 0) in flow_to_hsv_map channel 1.
    const_flow = np.zeros((16, 20, 2), dtype=np.float32)
    const_flow[..., 0] = 3.0
    const_flow[..., 1] = 4.0
    hsv_map = optical_flow.flow_to_hsv_map(const_flow)
    assert np.all(hsv_map[..., 1] == 255.0)
    np.testing.assert_allclose(hsv_map[..., 2], 5.0, atol=1e-5)

    # Zero flow stays 0 in channel 1.
    zero_hsv = optical_flow.flow_to_hsv_map(np.zeros((8, 8, 2), dtype=np.float32))
    assert np.all(zero_hsv[..., 1] == 0.0)

    # compute_mask_motion_index handles (H, W, 2) flow, mismatched mask sizes, and NaNs.
    const_flow[0, 0] = [np.nan, np.inf]
    small_mask = np.zeros((8, 10), dtype=np.uint8)
    small_mask[2:6, 3:8] = 255
    idx_val = optical_flow.compute_mask_motion_index(const_flow, small_mask)
    assert idx_val == pytest.approx(5.0, rel=1e-4)
    assert (
        optical_flow.compute_mask_motion_index(
            const_flow, np.zeros((16, 20), dtype=bool)
        )
        == 0.0
    )

    # Parameter validation on compute_optical_flow_field.
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="farneback_pyr_scale"):
        optical_flow.compute_optical_flow_field(
            frame, frame.copy(), farneback_pyr_scale=1.0
        )
    with pytest.raises(ValueError, match="farneback_levels"):
        optical_flow.compute_optical_flow_field(frame, frame.copy(), farneback_levels=0)

    # Lazy package-level exports resolve cleanly.
    assert motion_pkg.compute_optical_flow is optical_flow.compute_optical_flow
    assert (
        motion_pkg.compute_mask_motion_index is optical_flow.compute_mask_motion_index
    )
    assert motion_pkg.process_video_flow is flow_runner.process_video_flow

    # deformation device resolver accepts "auto" and honors explicit "cpu".
    assert deformation._resolve_deformation_device("cpu").type == "cpu"
    assert deformation._resolve_deformation_device("auto").type in {
        "cuda",
        "mps",
        "cpu",
    }


# ---------------------------------------------------------------------------
# 2. flow_runner frame ranges, bounded gzip decode, and static scaling
# ---------------------------------------------------------------------------


def test_flow_runner_frame_range_header_csv_bounded_decode_and_static_intro(
    tmp_path: Path,
) -> None:
    video_path = _write_synthetic_video(tmp_path / "clip.mp4", num_frames=6)
    csv_path = tmp_path / "range.csv"
    ndjson_path = tmp_path / "range.ndjson"

    flow_runner.main(
        [
            "--video",
            str(video_path),
            "--start-frame",
            "1",
            "--end-frame",
            "3",
            "--farneback-winsize",
            "11",
            "--csv",
            str(csv_path),
            "--ndjson",
            str(ndjson_path),
        ]
    )
    records = [
        json.loads(line)
        for line in ndjson_path.read_text(encoding="utf-8").strip().splitlines()
    ]
    assert [r["frame_index"] for r in records] == [2, 3]
    df_stats = pd.read_csv(csv_path)
    assert df_stats["frame"].tolist() == [2, 3]

    # Single-frame clip still writes a clean header-only CSV.
    one_frame_vid = _write_synthetic_video(tmp_path / "one.mp4", num_frames=1)
    one_csv = tmp_path / "one.csv"
    flow_runner.process_video_flow(str(one_frame_vid), save_csv=str(one_csv))
    assert one_csv.is_file()
    assert list(pd.read_csv(one_csv).columns) == [
        "frame",
        "mean_dx",
        "mean_dy",
        "mean_magnitude",
    ]

    # Bounded gzip decode rejects payloads exceeding shape byte size; supports float32.
    arr_f32 = np.full((8, 10), 2.25, dtype=np.float32)
    comp_f32 = {
        "dtype": "float32",
        "shape": [8, 10],
        "compressed": True,
        "data": base64.b64encode(gzip.compress(arr_f32.tobytes())).decode("ascii"),
    }
    decoded_f32 = flow_runner.decode_flow_component(comp_f32, 8, 10)
    assert decoded_f32 is not None
    np.testing.assert_allclose(decoded_f32, 2.25, atol=1e-6)

    oversized_comp = {
        "dtype": "uint16",
        "shape": [4, 4],  # expects 32 bytes
        "scale": {"min": 0.0, "max": 1.0},
        "compressed": True,
        "data": base64.b64encode(gzip.compress(b"\x00" * 1024)).decode("ascii"),
    }
    assert flow_runner.decode_flow_component(oversized_comp, 4, 4) is None

    inverted_scale = {
        "dtype": "uint16",
        "shape": [4, 4],
        "scale": {"min": 5.0, "max": 1.0},
        "compressed": True,
        "data": base64.b64encode(gzip.compress(b"\x00" * 32)).decode("ascii"),
    }
    assert flow_runner.decode_flow_component(inverted_scale, 4, 4) is None

    # Static clip with fade_static=True keeps overlay transparent (no noise bloom).
    static_vid = _write_synthetic_video(
        tmp_path / "static.mp4", num_frames=4, static=True
    )
    previews: list[dict] = []
    flow_runner.process_video_flow(
        str(static_vid),
        visualization="hsv",
        stable_hsv=True,
        preview_as_rgba=True,
        fade_static=True,
        preview_callback=previews.append,
    )
    assert len(previews) == 3
    for item in previews:
        assert int(item["overlay"][..., 3].max()) < 5


# ---------------------------------------------------------------------------
# 3. GUI OpticalFlowManager, OpticalFlowTool, FlowOptionsDialog
# ---------------------------------------------------------------------------


def test_gui_optical_flow_persistence_stale_guard_cpu_only_and_dialog_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qapp()
    ini_path = str(tmp_path / "flow_settings.ini")

    class _CanvasStub:
        def __init__(self) -> None:
            self.last_overlay = None

        def setFlowPreviewOverlay(self, overlay) -> None:
            self.last_overlay = overlay

    class _WindowStub(QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.settings = QtCore.QSettings(ini_path, QtCore.QSettings.IniFormat)
            self.canvas = _CanvasStub()
            self.frame_number = 1
            self.use_cpu_only = True
            self.optical_flow_scale = 0.5
            self.optical_flow_max_dim = 320

    # 1. set_backend and set_compute_optical_flow persist and restore across restarts.
    win1 = _WindowStub()
    mgr1 = OpticalFlowManager(win1)
    assert mgr1.compute_optical_flow is True
    mgr1.set_compute_optical_flow(False)
    mgr1.set_backend("raft")
    win1.settings.sync()

    win2 = _WindowStub()
    mgr2 = OpticalFlowManager(win2)
    assert mgr2.compute_optical_flow is False
    assert mgr2.optical_flow_backend == "raft"
    assert win2.compute_optical_flow is False
    assert win2.optical_flow_backend == "raft"

    # 2. OpticalFlowTool honors use_cpu_only, scale, max_dim, and drops stale run callbacks.
    captured_worker_kwargs: dict = {}

    class _FakeSignal:
        def connect(self, *_args, **_kwargs) -> None:
            return None

        def emit(self, *_args, **_kwargs) -> None:
            return None

    class _CapturingWorker:
        def __init__(self, _fn, *_args, **kwargs) -> None:
            self._kwargs = kwargs
            captured_worker_kwargs.update(kwargs)
            self.progress_signal = _FakeSignal()
            self.preview_signal = _FakeSignal()
            self.finished_signal = _FakeSignal()

        def moveToThread(self, _thread) -> None:
            return None

        def run(self) -> None:
            return None

        def request_stop(self) -> None:
            return None

        def deleteLater(self) -> None:
            return None

    class _NoopThread:
        def __init__(self, _parent=None) -> None:
            self.started = _FakeSignal()
            self.finished = _FakeSignal()
            self._running = False

        def start(self) -> None:
            self._running = True

        def isRunning(self) -> bool:
            return self._running

        def quit(self) -> None:
            self._running = False

        def wait(self, _ms: int = 0) -> None:
            return None

        def deleteLater(self) -> None:
            return None

        @staticmethod
        def currentThread():
            return None

    monkeypatch.setattr(optical_flow_tool_mod, "FlexibleWorker", _CapturingWorker)
    monkeypatch.setattr(optical_flow_tool_mod.QtCore, "QThread", _NoopThread)

    stale_ndjson = tmp_path / "old_video_flow.ndjson"
    rec = flow_runner._build_flow_record(
        "old.mp4", 1, np.full((16, 16, 2), 2.0, dtype=np.float32), 16, 16
    )
    stale_ndjson.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    tool = OpticalFlowTool(win2, manager=mgr2)
    tool._start_worker(
        FlowRunSettings(video_path="/tmp/old.mp4", ndjson_path=str(stale_ndjson))
    )
    assert captured_worker_kwargs["torch_device"] == "cpu"
    assert captured_worker_kwargs["scale"] == pytest.approx(0.5)
    assert captured_worker_kwargs["max_dim"] == 320

    # Enqueue a preview from the running worker, then clear() as if switching videos.
    assert tool._worker is not None
    tool._worker._kwargs["preview_callback"](
        {"overlay": np.full((8, 8, 4), 120, dtype=np.uint8), "frame_index": 1}
    )
    tool.clear()

    # Late queued preview & finished events from the cleared worker must be ignored!
    tool._on_preview(None)
    assert win2.canvas.last_overlay is None

    popups: list = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "information", lambda *a, **k: popups.append(a)
    )
    tool._on_worker_finished("ok")
    assert popups == []
    assert not tool.has_overlay_for_frame(1)

    # 3. Robust global_mag_max resists single-frame outlier spikes on >=5 frames.
    spike_ndjson = tmp_path / "spike_flow.ndjson"
    lines = []
    for fidx in range(1, 10):
        mag_val = 2.0
        flow_f = np.full((12, 12, 2), mag_val, dtype=np.float32)
        if fidx == 5:
            flow_f[0, 0] = [300.0, 400.0]  # single 500px glitch pixel
        lines.append(
            json.dumps(flow_runner._build_flow_record("v.mp4", fidx, flow_f, 12, 12))
        )
    spike_ndjson.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tool._load_records_from_path(spike_ndjson)
    assert tool._global_mag_max is not None
    # Typical magnitude is sqrt(8) ~= 2.83; lower p95 across 9 frames completely ignores the 500px spike.
    assert tool._global_mag_max < 10.0

    # 4. FlowOptionsDialog shows legacy-parameter warning hint for farneback_torch.
    dlg = FlowOptionsDialog(
        default_backend="farneback_torch", default_winsize=1, default_poly_n=3
    )
    try:
        assert not dlg.farneback_hint_label.isHidden()
        assert "OpenCV Farneback" in dlg.farneback_hint_label.text()
        dlg.winsize_spin.setValue(15)
        dlg.poly_n_spin.setValue(5)
        assert dlg.farneback_hint_label.isHidden()
    finally:
        dlg.close()


# ---------------------------------------------------------------------------
# 4. motion_analysis.py (df_to_center_loc, calculate_object_motion, velocity)
# ---------------------------------------------------------------------------


def test_motion_analysis_center_loc_object_motion_velocity_and_plots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. df_to_center_loc keeps per-instance (cx, cy) paired accurately across >1 instances.
    df_tracks = pd.DataFrame(
        [
            {"frame_number": 2, "instance_name": "mouse_b", "cx": 200.0, "cy": 20.0},
            {"frame_number": 0, "instance_name": "mouse_a", "cx": 10.0, "cy": 1.0},
            {"frame_number": 0, "instance_name": "mouse_b", "cx": 100.0, "cy": 10.0},
            {"frame_number": 2, "instance_name": "mouse_a", "cx": 30.0, "cy": 3.0},
        ]
    )
    center_loc, labels = motion_analysis.df_to_center_loc(df_tracks, return_labels=True)
    assert labels == ["mouse_a", "mouse_b"]
    assert center_loc.shape == (2, 2, 2)
    np.testing.assert_allclose(center_loc[0, 0], [10.0, 1.0])
    np.testing.assert_allclose(center_loc[0, 1], [100.0, 10.0])
    np.testing.assert_allclose(center_loc[1, 0], [30.0, 3.0])
    np.testing.assert_allclose(center_loc[1, 1], [200.0, 20.0])

    # 2. calculate_object_motion: frame-gap dt, box-center invariance, duplicate skipping, atomic CSV.
    df_boxes = pd.DataFrame(
        [
            # Frame 0 -> Frame 10 (gap of 10 frames at 10 fps = 1.0 s), center moves (10, 10) -> (20, 10):
            # distance = 10 px, true speed = 10 px/s (NOT 100 px/s!).
            {
                "frame_number": 0,
                "instance_name": "m1",
                "x1": 5.0,
                "y1": 5.0,
                "x2": 15.0,
                "y2": 15.0,
            },
            # Duplicate frame 0 must be deduplicated cleanly.
            {
                "frame_number": 0,
                "instance_name": "m1",
                "x1": 5.0,
                "y1": 5.0,
                "x2": 15.0,
                "y2": 15.0,
            },
            {
                "frame_number": 10,
                "instance_name": "m1",
                "x1": 15.0,
                "y1": 5.0,
                "x2": 25.0,
                "y2": 15.0,
            },
            # Pure symmetric dilation around center (20, 10) -> center distance == 0.0!
            {
                "frame_number": 11,
                "instance_name": "m1",
                "x1": 10.0,
                "y1": 0.0,
                "x2": 30.0,
                "y2": 20.0,
            },
        ]
    )
    in_csv = tmp_path / "boxes.csv"
    out_csv = tmp_path / "nested" / "speed.csv"
    df_boxes.to_csv(in_csv, index=False)

    records = motion_analysis.calculate_object_motion(
        in_csv, fps=10.0, save_path=out_csv
    )
    assert len(records) == 2
    assert records[0]["frame_start"] == 0
    assert records[0]["frame_end"] == 10
    assert records[0]["distance"] == pytest.approx(10.0)
    assert records[0]["speed"] == pytest.approx(10.0)
    assert records[1]["distance"] == pytest.approx(0.0)
    assert records[1]["speed"] == pytest.approx(0.0)
    assert out_csv.is_file()
    assert len(pd.read_csv(out_csv)) == 2
    assert not list(out_csv.parent.glob("*.tmp"))

    with pytest.raises(ValueError, match="fps"):
        motion_analysis.calculate_object_motion(in_csv, fps=0.0)

    # 3. calculate_smoothed_velocity: short tracks, gaps, NaNs, fps, and NumPy fallback.
    short_pts = np.array([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0]])
    v_short = motion_analysis.calculate_smoothed_velocity(short_pts, win=25, fps=10.0)
    np.testing.assert_allclose(v_short, [20.0, 20.0, 20.0])

    # Non-contiguous frame gap splits smoothing so jump across gap does not smear velocity!
    gapped_pts = np.array(
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [100.0, 0.0], [101.0, 0.0], [102.0, 0.0]]
    )
    gapped_frames = np.array([0, 1, 2, 50, 51, 52])
    v_gap = motion_analysis.calculate_smoothed_velocity(
        gapped_pts, win=5, frames=gapped_frames
    )
    np.testing.assert_allclose(v_gap, np.ones(6), atol=1e-6)

    # Pure-NumPy fallback matches SciPy Savitzky-Golay derivative when scipy is blocked.
    lin_pts = np.column_stack([np.arange(8, dtype=np.float64), np.arange(8) * 2.0])
    v_scipy = motion_analysis.calculate_smoothed_velocity(lin_pts, win=5, poly=3)
    monkeypatch.setitem(sys.modules, "scipy.signal", None)
    v_numpy = motion_analysis.calculate_smoothed_velocity(lin_pts, win=5, poly=3)
    np.testing.assert_allclose(v_numpy, v_scipy, atol=1e-6)

    # 4. Headless plotting helpers return figures cleanly without errors.
    figs = motion_analysis.plot_center_locations(center_loc, labels=labels)
    assert len(figs) == 2
    f_track = motion_analysis.plot_center_tracks_and_velocities(
        center_loc, np.ones((2, 2))
    )
    f_cov = motion_analysis.plot_covariance(np.arange(10.0), np.arange(10.0))
    f_vel = motion_analysis.plot_center_velocities(center_loc, np.ones((2, 2)))
    for fig in [*figs, f_track, f_cov, f_vel]:
        plt.close(fig)


# ---------------------------------------------------------------------------
# 5. motion_analyzer.py, freezing_analyzer.py, freezing_event_analyzer.py
# ---------------------------------------------------------------------------


def test_motion_analyzer_all_resting_inf_and_missing_columns(tmp_path: Path) -> None:
    # Resting-only CSV with tiny 0.004 values + inf row: no NaN% states and no bogus outliers.
    csv_path = tmp_path / "resting_only.csv"
    pd.DataFrame(
        [
            {"frame_number": 0, "instance_name": "m1", "motion_index": 0.0},
            {"frame_number": 1, "instance_name": "m1", "motion_index": 0.002},
            {"frame_number": 2, "instance_name": "m1", "motion_index": 0.004},
            {"frame_number": 3, "instance_name": "m1", "motion_index": float("inf")},
        ]
    ).to_csv(csv_path, index=False)

    open_before = len(plt.get_fignums())
    res = analyze_motion_index(str(csv_path), str(tmp_path))
    assert res is not None
    assert len(plt.get_fignums()) == open_before
    assert res["total_frames"] == 3
    assert res["state_distribution"]["Resting"] == pytest.approx(100.0)
    assert res["state_distribution"]["Moderate Activity"] == pytest.approx(0.0)
    assert res["state_distribution"]["High Activity"] == pytest.approx(0.0)
    assert res["recommendations"].empty
    assert Path(res["output_path"]).is_file()

    # Missing required column returns None gracefully.
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame([{"frame_number": 0}]).to_csv(bad_csv, index=False)
    assert analyze_motion_index(str(bad_csv), str(tmp_path)) is None


def test_freezing_analyzer_absence_reset_sparse_skip_mismatch_and_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Create 6-frame video:
    # frames 0..1: identical static (Mouse freezing -> status=1)
    # frames 2..3: Mouse absent -> optical flow skipped AND status resets to 0
    # frames 4..5: bright moving circle inside Mouse mask -> high motion -> NOT freezing!
    video_path = tmp_path / "absence.mp4"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48)
    )
    assert writer.isOpened()
    try:
        static_frame = np.full((48, 64, 3), 60, dtype=np.uint8)
        for _ in range(4):
            writer.write(static_frame)
        f4 = np.zeros((48, 64, 3), dtype=np.uint8)
        cv2.circle(f4, (24, 24), 10, (255, 255, 255), -1)
        f5 = np.zeros((48, 64, 3), dtype=np.uint8)
        cv2.circle(f5, (32, 24), 10, (255, 255, 255), -1)
        writer.write(f4)
        writer.write(f5)
    finally:
        writer.release()

    # Deliberately encode RLE at half resolution (24x32) to verify shape-mismatch safety,
    # and pre-populate stale motion_index/freezing columns to verify clean re-run merge.
    half_rle = _make_rle(24, 32, 4, 4, 20, 20)
    csv_path = tmp_path / "tracks.csv"
    pd.DataFrame(
        [
            {
                "frame_number": f,
                "instance_name": "Mouse",
                "x1": 8,
                "y1": 8,
                "x2": 40,
                "y2": 40,
                "segmentation": half_rle,
                "motion_index": 999.0,
                "freezing": 1,
            }
            for f in (0, 1, 4, 5)
        ]
    ).to_csv(csv_path, index=False)

    analyzer = FreezingAnalyzer(
        str(video_path), str(csv_path), iou_threshold=0.9, motion_threshold=0.2
    )
    orig_motion = analyzer.motion
    motion_calls = 0

    def _counting_motion(*args, **kwargs):
        nonlocal motion_calls
        motion_calls += 1
        return orig_motion(*args, **kwargs)

    monkeypatch.setattr(analyzer, "motion", _counting_motion)
    df_out = analyzer.run(write_video=False)

    # Flow only ran on pairs (0->1) and (4->5), skipping empty intermediate pairs!
    assert motion_calls == 2
    # No _x/_y suffix pollution from pre-existing motion_index/freezing columns!
    assert "motion_index" in df_out.columns
    assert "motion_index_x" not in df_out.columns
    assert "freezing_x" not in df_out.columns

    row_f0 = df_out[df_out["frame_number"] == 0].iloc[0]
    row_f4 = df_out[df_out["frame_number"] == 4].iloc[0]
    assert int(row_f0["freezing"]) == 1
    assert float(row_f4["motion_index"]) > 0.2
    assert int(row_f4["freezing"]) == 0


def test_freezing_event_analyzer_string_timestamps_dataframe_and_fps(
    tmp_path: Path,
) -> None:
    df = pd.DataFrame(
        [
            {
                "frame_number": 95,
                "instance_name": "mouse_1",
                "motion_index": 0.05,
                "timestamps": "9.5",
            },
            {
                "frame_number": 96,
                "instance_name": "mouse_1",
                "motion_index": 0.05,
                "timestamps": "9.6",
            },
            {
                "frame_number": 97,
                "instance_name": "mouse_1",
                "motion_index": 0.05,
                "timestamps": "10.0",
            },
        ]
    )
    summary = FreezingEventAnalyzer(
        df, "mouse_1", threshold=0.5, min_duration=3
    ).analyze()
    assert len(summary) == 1
    # Must preserve temporal order ("9.5" -> "10.0"), NOT lexicographical ("10.0" -> "9.6")!
    assert summary.iloc[0]["start_time"] == "9.5"
    assert summary.iloc[0]["end_time"] == "10.0"

    # Optional fps computes numeric timestamps when no timestamp column exists.
    df_no_ts = df.drop(columns=["timestamps"])
    summary_fps = FreezingEventAnalyzer(
        df_no_ts, "mouse_1", threshold=0.5, min_duration=3, fps=10.0
    ).analyze()
    assert summary_fps.iloc[0]["start_time"] == pytest.approx(9.5)
    assert summary_fps.iloc[0]["end_time"] == pytest.approx(9.7)

    # CLI main writes atomically into nested directories.
    in_csv = tmp_path / "events_in.csv"
    df.to_csv(in_csv, index=False)
    out_csv = tmp_path / "sub" / "freezing_out.csv"
    from annolid.postprocessing.freezing_event_analyzer import main as freezing_main

    freezing_main(str(in_csv), "mouse_1", str(out_csv), threshold=0.5, min_duration=3)
    assert out_csv.is_file()
    assert not list(out_csv.parent.glob("*.tmp"))


# ---------------------------------------------------------------------------
# 6. Motion-based video frame extraction (videos.py & frame_sampling.py)
# ---------------------------------------------------------------------------


def test_videos_flow_extraction_scores_opposite_motion_and_caches_mog2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.data import videos

    video_path = _write_synthetic_video(tmp_path / "sym.mp4", num_frames=4)
    out_dir = tmp_path / "frames_out"

    # Symmetric opposite flow field: left half moves +5, right half moves -5.
    # Signed sum is 0, whereas true motion magnitude sum is strictly positive!
    sym_flow = np.zeros((48, 64, 2), dtype=np.float32)
    sym_flow[:, :32, 0] = 5.0
    sym_flow[:, 32:, 0] = -5.0

    apply_calls = 0

    class _FakeSubtractor:
        def apply(self, frame):
            nonlocal apply_calls
            apply_calls += 1
            return np.full(frame.shape[:2], 255, dtype=np.uint8)

    monkeypatch.setattr(
        videos.cv2, "createBackgroundSubtractorMOG2", lambda: _FakeSubtractor()
    )
    monkeypatch.setattr(
        videos.cv2,
        "calcOpticalFlowFarneback",
        lambda *_a, **_k: sym_flow,
    )
    # Prevent MaskRCNN import during prediction=True path while forcing legacy MOG2 flow path.
    monkeypatch.setitem(sys.modules, "annolid.segmentation.maskrcnn", MagicMock())

    events = list(
        videos.extract_frames(
            str(video_path),
            num_frames=3,
            out_dir=str(out_dir),
            algo="flow",
            show_flow=False,
            prediction=True,
        )
    )
    # 4 frames -> MOG2 applied exactly once per frame (4 times, NOT 2*(N-1)=6 times!).
    assert apply_calls == 4
    # Progress message reports positive motion energy (not 0 from signed cancellation!).
    flow_msgs = [msg for _pct, msg in events if "diff to prev frame is" in msg]
    assert flow_msgs
    assert all(int(msg.rsplit(" ", 1)[-1].rstrip(".")) > 0 for msg in flow_msgs)


# ---------------------------------------------------------------------------
# 7. Residual-risk hardening tests (accelerator fallback, atomicity, live race)
# ---------------------------------------------------------------------------


def test_accelerator_failure_cache_cleanup_and_deep_cpu_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    import annolid.motion.farneback_torch as ft
    import annolid.motion.raft_wrapper as rw
    import annolid.postprocessing.freezing_analyzer as fa_mod

    # 1. Direct Torch Farneback non-CPU failure clears accelerator cache before re-raising.
    cleaned_ft: list[str] = []
    monkeypatch.setattr(
        ft, "resolve_torch_optical_flow_device", lambda _d=None: torch.device("cuda:0")
    )
    monkeypatch.setattr(
        ft,
        "farneback_prepare_gaussian",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("synthetic CUDA OOM")),
    )
    monkeypatch.setattr(
        ft,
        "clear_device_cache",
        lambda **kwargs: cleaned_ft.append(str(kwargs.get("device"))),
    )
    frame = np.zeros((32, 32), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="synthetic CUDA OOM"):
        ft.calc_optical_flow_farneback_torch(frame, frame.copy(), device="cuda:0")
    assert cleaned_ft == ["cuda:0"]

    # 2. Direct compute_raft_flow non-CPU failure clears accelerator cache before re-raising.
    cleaned_raft: list[str] = []

    class _FailingCudaRaft:
        def __init__(self) -> None:
            self.device = torch.device("cuda:0")

        def __call__(self, _a, _b):
            raise RuntimeError("synthetic RAFT CUDA OOM")

    monkeypatch.setattr(rw, "get_raft_model", lambda **_k: _FailingCudaRaft())
    monkeypatch.setattr(
        rw,
        "clear_device_cache",
        lambda **kwargs: cleaned_raft.append(str(kwargs.get("device"))),
    )
    t_img = torch.zeros((1, 3, 16, 16), dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="synthetic RAFT CUDA OOM"):
        rw.compute_raft_flow(t_img, t_img, device="cuda:0")
    assert cleaned_raft == ["cuda:0"]

    # 3. FreezingAnalyzer.motion(deep=True) falls back cleanly to CPU on accelerator failure.
    cleaned_fa: list[str] = []
    monkeypatch.setattr(
        fa_mod,
        "clear_device_cache",
        lambda **kwargs: cleaned_fa.append(str(kwargs.get("device"))),
    )

    class _FakeAcceleratorModel:
        def __init__(self) -> None:
            self._device = torch.device("mps")
            self.moved_to: list[str] = []

        def parameters(self):
            yield type("_Param", (), {"device": self._device})()

        def to(self, target):
            self._device = torch.device(target)
            self.moved_to.append(str(self._device))
            return self

        def __call__(self, moving, _fixed):
            if self._device.type != "cpu":
                raise RuntimeError("synthetic MPS grid_sample error")
            b, _, h, w = moving.shape
            return moving, torch.full((b, 2, h, w), 2.0, dtype=torch.float32)

    vid = _write_synthetic_video(tmp_path / "deep_fb.mp4", num_frames=2)
    analyzer = FreezingAnalyzer(str(vid), None)
    fake_model = _FakeAcceleratorModel()
    analyzer.motion_model = fake_model

    # Intercept .to("mps") on input tensors so the test runs without real MPS hardware.
    orig_tensor_to = torch.Tensor.to

    def _safe_tensor_to(self_t, *args, **kwargs):
        if args and isinstance(args[0], torch.device) and args[0].type == "mps":
            return self_t
        return orig_tensor_to(self_t, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", _safe_tensor_to)
    flow_out = analyzer.motion(frame, frame.copy(), deep=True)
    assert flow_out.shape == (32, 32, 2)
    np.testing.assert_allclose(flow_out, 2.0)
    assert fake_model.moved_to == ["cpu"]
    assert cleaned_fa == ["mps"]
    assert any("retrying on CPU" in w for w in analyzer.warnings)


def test_freezing_analyzer_empty_motion_dtypes_and_atomic_video_export(
    tmp_path: Path,
) -> None:
    vid = _write_synthetic_video(tmp_path / "atomic_vid.mp4", num_frames=4)
    # Non-consecutive frames (0 and 3 only): zero consecutive overlaps -> empty df_motion.
    csv_path = tmp_path / "sparse_tracks.csv"
    pd.DataFrame(
        [
            {
                "frame_number": 0,
                "instance_name": "Mouse",
                "x1": 5,
                "y1": 5,
                "x2": 20,
                "y2": 20,
            },
            {
                "frame_number": 3,
                "instance_name": "Mouse",
                "x1": 5,
                "y1": 5,
                "x2": 20,
                "y2": 20,
            },
        ]
    ).to_csv(csv_path, index=False)

    analyzer = FreezingAnalyzer(str(vid), str(csv_path))
    df_empty = analyzer.run(write_video=False)
    assert len(df_empty) == 2
    assert pd.api.types.is_float_dtype(df_empty["motion_index"])
    assert pd.api.types.is_float_dtype(df_empty["mask_iou"])
    assert pd.api.types.is_float_dtype(df_empty["freezing"])

    # Pre-existing results video must survive a cancelled run untouched, with no stray temp files.
    target_vid = tmp_path / "atomic_vid_results.mp4"
    sentinel_bytes = b"previous-completed-video"
    target_vid.write_bytes(sentinel_bytes)

    analyzer.run(write_video=True, cancel_check=lambda: True)
    assert target_vid.read_bytes() == sentinel_bytes
    assert analyzer.last_motion_video_path is None
    assert not list(tmp_path.glob(".atomic_vid_results.*.mp4"))

    # Clean run atomically replaces target video and cleans up temp files.
    analyzer.run(write_video=True)
    assert analyzer.last_motion_video_path == target_vid
    assert target_vid.is_file()
    assert target_vid.read_bytes() != sentinel_bytes
    assert not list(tmp_path.glob(".atomic_vid_results.*.mp4"))


def test_optical_flow_tool_live_running_skips_stale_ndjson_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qapp()

    class _CanvasStub:
        def __init__(self) -> None:
            self.last_overlay = "live_frame"

        def setFlowPreviewOverlay(self, overlay) -> None:
            self.last_overlay = overlay

    class _WindowStub(QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.canvas = _CanvasStub()
            self.frame_number = 1

    ndjson_path = tmp_path / "live_guard_flow.ndjson"
    rec = flow_runner._build_flow_record(
        "clip.mp4", 1, np.full((16, 16, 2), 2.0, dtype=np.float32), 16, 16
    )
    ndjson_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    window = _WindowStub()
    tool = OpticalFlowTool(window)
    tool._load_records_from_path(ndjson_path)
    tool._live_running = True

    monkeypatch.setattr(
        tool,
        "_decoded_flow_for_frame",
        lambda _idx: (_ for _ in ()).throw(
            AssertionError("Must not decode stale NDJSON while live run is active")
        ),
    )
    tool.update_overlay_for_frame(1)
    assert window.canvas.last_overlay == "live_frame"


def test_calculate_object_motion_position_source_modes() -> None:
    df = pd.DataFrame(
        [
            {
                "frame_number": 0,
                "instance_name": "m1",
                "x1": 10.0,
                "y1": 10.0,
                "x2": 20.0,
                "y2": 20.0,
                "cx": 12.0,
                "cy": 15.0,
            },
            {
                "frame_number": 1,
                "instance_name": "m1",
                "x1": 5.0,
                "y1": 5.0,
                "x2": 25.0,
                "y2": 25.0,
                "cx": 18.0,
                "cy": 15.0,
            },
        ]
    )
    # box_center stays at (15, 15) -> 0 px; centroid moves 12 -> 18 (6 px); top_left moves (10,10) -> (5,5) (sqrt(50)).
    res_center = motion_analysis.calculate_object_motion(
        df, fps=10.0, position_source="box_center"
    )
    res_centroid = motion_analysis.calculate_object_motion(
        df, fps=10.0, position_source="centroid"
    )
    res_tl = motion_analysis.calculate_object_motion(
        df, fps=10.0, position_source="top_left"
    )
    assert res_center[0]["distance"] == pytest.approx(0.0)
    assert res_centroid[0]["distance"] == pytest.approx(6.0)
    assert res_tl[0]["distance"] == pytest.approx(np.hypot(5.0, 5.0))

    with pytest.raises(ValueError, match="position_source"):
        motion_analysis.calculate_object_motion(df, fps=10.0, position_source="invalid")
