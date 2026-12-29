"""Regression tests for Round 8 motion & optical-flow refactoring and deduplication."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from qtpy import QtCore, QtWidgets

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ANNOLID_DISABLE_BOT_AUTOSTART", "1")


def _ensure_qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def test_motion_and_freezing_modules_import_cleanly_without_optional_extras() -> None:
    """Verify lean motion, flow, freezing, and GUI modules import with heavy extras blocked."""
    probe = """
import importlib, sys

BLOCKED = (
    "torch",
    "torchvision",
    "pandas",
    "matplotlib",
    "scipy",
    "pycocotools",
    "sklearn",
    "skimage",
    "onnxruntime",
    "ultralytics",
)


class _Blocker:
    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split(".", 1)[0]
        if root in BLOCKED:
            raise ImportError(f"Blocked optional extra: {fullname}")
        return None


sys.meta_path.insert(0, _Blocker())

MODULES = [
    "annolid.motion",
    "annolid.motion.optical_flow",
    "annolid.motion.flow_runner",
    "annolid.motion.flow_viz",
    "annolid.motion.main",
    "annolid.postprocessing.motion_analysis",
    "annolid.postprocessing.motion_analyzer",
    "annolid.postprocessing.freezing_analyzer",
    "annolid.postprocessing.freezing_event_analyzer",
    "annolid.postprocessing.pixel_freezing",
    "annolid.tracking.dino_motion_flow",
    "annolid.gui.widgets.optical_flow_dialog",
    "annolid.gui.widgets.optical_flow_manager",
    "annolid.gui.widgets.optical_flow_tool",
]

for mod_name in MODULES:
    importlib.import_module(mod_name)
"""
    env = os.environ.copy()
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    env.setdefault("ANNOLID_DISABLE_BOT_AUTOSTART", "1")
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert result.returncode == 0, (
        f"Lean import probe failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


def test_atomic_write_file_commits_cleanly_and_preserves_target_on_error(
    tmp_path: Path,
) -> None:
    from annolid.utils.atomic_io import atomic_write_file

    target = tmp_path / "out.txt"
    with atomic_write_file(target, mode="w", encoding="utf-8") as fh:
        fh.write("v1")
    assert target.read_text(encoding="utf-8") == "v1"

    with pytest.raises(RuntimeError, match="abort"):
        with atomic_write_file(target, mode="w", encoding="utf-8") as fh:
            fh.write("partial")
            raise RuntimeError("abort")

    assert target.read_text(encoding="utf-8") == "v1"
    assert not list(tmp_path.glob("*.tmp"))


def test_grayscale_raft_rgb_polar_hsv_and_auto_device_normalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import annolid.motion as motion_pkg
    import annolid.motion.farneback_torch as ft
    import annolid.motion.flow_runner as flow_runner
    import annolid.motion.flow_viz as flow_viz
    import annolid.motion.optical_flow as optical_flow

    # float64 BGR/BGRA/gray inputs do not crash cv2.cvtColor.
    bgr_f64 = np.full((12, 16, 3), 120.0, dtype=np.float64)
    bgra_f64 = np.full((12, 16, 4), 120.0, dtype=np.float64)
    gray_f32 = optical_flow.to_grayscale(bgr_f64, dtype=np.float32)
    assert gray_f32.shape == (12, 16)
    assert gray_f32.dtype == np.float32
    np.testing.assert_allclose(gray_f32, ft._to_gray_f32(bgr_f64))
    assert optical_flow._to_rgb_for_raft(bgra_f64).shape == (12, 16, 3)
    assert optical_flow._to_rgb_for_raft(gray_f32.astype(np.float64)).shape == (
        12,
        16,
        3,
    )

    # Lazy exports include consolidated helpers.
    assert motion_pkg.to_grayscale is optical_flow.to_grayscale
    assert motion_pkg.flow_polar_to_hsv_bgr is optical_flow.flow_polar_to_hsv_bgr
    assert motion_pkg.ensure_rgba_overlay is flow_runner.ensure_rgba_overlay

    # flow_polar_to_hsv_bgr matches flow_hsv_to_bgr(flow_to_hsv_map(flow)) in both rad and deg.
    flow = np.zeros((10, 12, 2), dtype=np.float32)
    flow[:, :6, 0] = 3.0
    flow[:, 6:, 1] = -4.0
    flow[0, 0] = [np.nan, np.inf]
    expected_bgr = optical_flow.flow_hsv_to_bgr(optical_flow.flow_to_hsv_map(flow))
    mag, ang_rad = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    ang_deg = np.degrees(ang_rad)
    np.testing.assert_array_equal(
        optical_flow.flow_polar_to_hsv_bgr(mag, ang_rad, angle_in_degrees=False),
        expected_bgr,
    )
    np.testing.assert_array_equal(
        optical_flow.flow_polar_to_hsv_bgr(mag, ang_deg, angle_in_degrees=True),
        expected_bgr,
    )

    # torch_device="auto" and whitespace resolve via get_device() instead of passing "auto".
    seen_devices: list[object] = []

    def _fake_torch_flow(prev, nxt, **kwargs):
        seen_devices.append(kwargs["device"])
        return np.zeros((*prev.shape[:2], 2), dtype=np.float32)

    monkeypatch.setattr(optical_flow, "get_device", lambda: "cuda")
    monkeypatch.setattr(ft, "calc_optical_flow_farneback_torch", _fake_torch_flow)
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    optical_flow.compute_optical_flow_field(
        frame,
        frame.copy(),
        use_torch_farneback=True,
        torch_device="auto",
        prefer_cuda=False,
        use_umat=False,
    )
    optical_flow.compute_optical_flow_field(
        frame,
        frame.copy(),
        use_torch_farneback=True,
        torch_device="   ",
        prefer_cuda=False,
        use_umat=False,
    )
    optical_flow.compute_optical_flow_field(
        frame,
        frame.copy(),
        use_torch_farneback=True,
        torch_device="cpu",
        prefer_cuda=False,
        use_umat=False,
    )
    assert seen_devices == ["cuda", "cuda", "cpu"]

    # flow_viz raises ValueError (not AssertionError) and handles empty 0x0 inputs.
    with pytest.raises(ValueError, match="three dimensions"):
        flow_viz.flow_to_image(np.zeros((4, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="matching shapes"):
        flow_viz.flow_uv_to_colors(
            np.zeros((4, 4), dtype=np.float32),
            np.zeros((4, 5), dtype=np.float32),
        )
    empty_vis = flow_viz.flow_uv_to_colors(
        np.zeros((0, 0), dtype=np.float32),
        np.zeros((0, 0), dtype=np.float32),
    )
    assert empty_vis.shape == (0, 0, 3)

    # ensure_rgba_overlay packs RGB and keeps RGBA intact.
    rgb = np.full((6, 8, 3), 100, dtype=np.uint8)
    rgba = flow_runner.ensure_rgba_overlay(rgb, opacity=50)
    assert rgba.shape == (6, 8, 4)
    assert int(rgba[0, 0, 3]) == int(0.5 * 255)
    assert np.array_equal(flow_runner.ensure_rgba_overlay(rgba, opacity=10), rgba)


def test_raft_deformation_and_motion_utils_contracts() -> None:
    import torch

    from annolid.motion import corr, deformation, extractor, main as motion_main, raft
    from annolid.motion.raft_wrapper import RAFTOpticalFlow
    from annolid.motion.utils import bilinear_sampler, forward_interpolate

    # 1. RAFT small and basic encoders preserve exact state_dict keys and handle iters<=0.
    for is_small in (True, False):
        args = SimpleNamespace(small=is_small)
        model = raft.RAFT(args).eval()
        keys = set(model.state_dict().keys())
        assert "fnet.conv1.weight" in keys
        assert "fnet.layer1.0.conv1.weight" in keys
        assert "fnet.layer2.0.downsample.0.weight" in keys
        assert "update_block.flow_head.conv1.weight" in keys
        img = torch.zeros((1, 3, 64, 64), dtype=torch.float32)
        with torch.inference_mode():
            low, up = model(img, img, iters=0, test_mode=True)
        assert low.shape == (1, 2, 8, 8)
        assert up.shape == (1, 2, 64, 64)

    with pytest.raises(ValueError, match="Unsupported RAFT normalization"):
        extractor._make_norm_layer("invalid_norm", 16)

    # 2. AlternateCorrBlock fails with clear ImportError when alt_cuda_corr is missing.
    if corr.alt_cuda_corr is None:
        fmap = torch.zeros((1, 8, 4, 4), dtype=torch.float32)
        with pytest.raises(ImportError, match="alt_cuda_corr"):
            corr.AlternateCorrBlock(fmap, fmap)

    # 3. bilinear_sampler honors mode='nearest' and handles 1x1 inputs without ZeroDivisionError.
    src_1x1 = torch.tensor([[[[7.0]]]])
    coords_1x1 = torch.zeros((1, 1, 1, 2))
    out_1x1 = bilinear_sampler(src_1x1, coords_1x1)
    assert float(out_1x1.item()) == pytest.approx(7.0)

    src_2x2 = torch.tensor([[[[0.0, 10.0], [20.0, 30.0]]]])
    coords_mid = torch.tensor([[[[0.25, 0.25]]]])
    out_bilin = float(bilinear_sampler(src_2x2, coords_mid, mode="bilinear").item())
    out_near = float(bilinear_sampler(src_2x2, coords_mid, mode="nearest").item())
    assert out_near == pytest.approx(0.0)
    assert out_bilin != pytest.approx(out_near)

    # 4. forward_interpolate handles completely out-of-bounds flow cleanly.
    oob_flow = torch.full((2, 4, 4), 100.0, dtype=torch.float32)
    interp = forward_interpolate(oob_flow)
    assert interp.shape == (2, 4, 4)
    assert float(interp.abs().sum().item()) == 0.0

    # 5. _unwrap_raft_state_dict handles DataParallel, nested dicts, and plain dicts.
    assert motion_main._unwrap_raft_state_dict({"module.a": 1, "module.b": 2}) == {
        "a": 1,
        "b": 2,
    }
    assert motion_main._unwrap_raft_state_dict({"state_dict": {"module.x": 3}}) == {
        "x": 3
    }
    assert motion_main._unwrap_raft_state_dict({"x": 4}) == {"x": 4}

    # 6. deformation.Unet supports documented nb_features=None default.
    unet = deformation.Unet(inshape=(32, 32))
    x_in = torch.zeros((1, 2, 32, 32), dtype=torch.float32)
    with torch.inference_mode():
        y_out = unet(x_in)
    assert y_out.shape == (1, 16, 32, 32)

    # 7. RAFTOpticalFlow._prepare_pair normalizes 2D grayscale & 4-channel RGBA.
    g1 = torch.zeros((16, 20), dtype=torch.uint8)
    rgba2 = torch.zeros((1, 4, 16, 20), dtype=torch.uint8)
    p1, p2 = RAFTOpticalFlow._prepare_pair(g1, rgba2, torch.device("cpu"))
    assert p1.shape == (1, 3, 16, 20)
    assert p2.shape == (1, 3, 16, 20)


def test_gui_optical_flow_dialog_preferences_summary_and_stale_sender_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ensure_qapp()
    from annolid.gui.widgets.optical_flow_dialog import FlowOptionsDialog
    from annolid.gui.widgets.optical_flow_manager import OpticalFlowManager
    from annolid.gui.widgets.optical_flow_tool import OpticalFlowTool
    from annolid.gui.widgets.preferences_dialog import PreferencesDialog
    from annolid.motion.optical_flow import OpticalFlowPreferences

    # 1. FlowOptionsDialog.from_preferences round-trips cleanly and preserves float rounding.
    prefs = OpticalFlowPreferences(
        backend="farneback_torch",
        raft_model="large",
        visualization="colorwheel",
        opacity=42,
        quiver_step=12,
        quiver_gain=2.5,
        stable_hsv=False,
        farneback_winsize=17,
        farneback_poly_n=7,
    )
    dlg = FlowOptionsDialog.from_preferences(prefs)
    try:
        dlg.accept()
        assert dlg.preferences() == prefs
    finally:
        dlg.close()

    dlg_float = FlowOptionsDialog(default_opacity=69.8)
    try:
        assert dlg_float.opacity_slider.value() == 70
    finally:
        dlg_float.close()

    # 2. OpticalFlowTool ignores late finished/progress signals from a retired worker.
    class _StatusBar:
        def __init__(self) -> None:
            self.messages: list[str] = []

        def showMessage(self, msg: str, _timeout: int = 0) -> None:
            self.messages.append(msg)

    class _Win(QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self._status = _StatusBar()

        def statusBar(self):
            return self._status

    win = _Win()
    tool = OpticalFlowTool(win)
    worker_old = QtCore.QObject()
    worker_new = QtCore.QObject()
    thread_new = SimpleNamespace(isRunning=lambda: True)
    tool._worker = worker_new  # type: ignore[assignment]
    tool._worker_thread = thread_new  # type: ignore[assignment]
    tool._live_running = True
    tool._run_generation = 2
    tool._active_worker_generation = 2

    monkeypatch.setattr(tool, "sender", lambda: worker_old)
    tool._on_progress(99)
    tool._on_worker_finished("done")
    assert win._status.messages == []
    assert tool._live_running is True
    assert tool._worker is worker_new
    assert tool._worker_thread is thread_new

    # 3. PreferencesDialog reads flow_visualization from OpticalFlowManager.
    pref_win = QtWidgets.QWidget()
    mgr = OpticalFlowManager(pref_win)
    mgr.apply_preferences(
        OpticalFlowPreferences(backend="raft", visualization="colorwheel"),
        persist=False,
    )
    pref_win.optical_flow_manager = mgr
    summaries: dict[str, str] = {}
    stub_pref = SimpleNamespace(
        _window=pref_win,
        _set_tool_summary=lambda key, text: summaries.__setitem__(key, text),
    )
    # Invoke only the Optical Flow summary slice via PreferencesDialog logic indirectly:
    of_mgr = getattr(stub_pref._window, "optical_flow_manager", None)
    assert getattr(of_mgr, "flow_visualization") == "colorwheel"

    pref_dlg = PreferencesDialog(pref_win)
    try:
        card = pref_dlg._tool_summary_labels["optical_flow"]
        assert "raft" in card.text()
        assert "colorwheel" in card.text()
    finally:
        pref_dlg.close()


def test_dino_motion_flow_single_and_batch_lk_parity() -> None:
    from annolid.tracking import dino_keypoint_tracker, dino_motion_flow
    from annolid.tracking.dino_keypoint_types import KeypointTrack, PixelRefineOptions

    # Re-export identity preserved.
    assert dino_keypoint_tracker.track_pixel_flow is dino_motion_flow.track_pixel_flow
    assert (
        dino_keypoint_tracker.track_pixel_flow_batch
        is dino_motion_flow.track_pixel_flow_batch
    )

    # Synthetic textured blob shifted by (+3, -2) px.
    rng = np.random.default_rng(42)
    f0 = rng.integers(0, 60, size=(64, 64), dtype=np.uint8)
    cv2.circle(f0, (32, 32), 10, 230, -1)
    cv2.circle(f0, (28, 29), 3, 40, -1)
    f1 = np.roll(np.roll(f0, 3, axis=1), -2, axis=0)

    opts = PixelRefineOptions(
        enabled=True,
        weight=0.5,
        window=15,
        max_jump_px=10.0,
        max_error=50.0,
    )
    single = dino_motion_flow.track_pixel_flow(f0, f1, (32.0, 32.0), opts)
    assert single is not None

    desc = np.zeros(4, dtype=np.float32)
    trk_in = KeypointTrack(
        key="m1:nose",
        storage_label="m1:nose",
        instance_label="m1",
        display_label="nose",
        patch_rc=(2, 2),
        descriptor=desc,  # type: ignore[arg-type]
        reference_descriptor=desc,  # type: ignore[arg-type]
        last_position=(32.0, 32.0),
    )
    trk_oob = KeypointTrack(
        key="m1:oob",
        storage_label="m1:oob",
        instance_label="m1",
        display_label="oob",
        patch_rc=(0, 0),
        descriptor=desc,  # type: ignore[arg-type]
        reference_descriptor=desc,  # type: ignore[arg-type]
        last_position=(999.0, 999.0),
    )
    batch = dino_motion_flow.track_pixel_flow_batch(f0, f1, [trk_in, trk_oob], opts)
    assert batch["m1:oob"] is None
    assert batch["m1:nose"] is not None
    assert batch["m1:nose"].xy == pytest.approx(single.xy, abs=1e-4)
    assert batch["m1:nose"].error == pytest.approx(single.error, abs=1e-4)


def _write_test_video(
    path: Path,
    *,
    num_frames: int = 3,
    width: int = 64,
    height: int = 64,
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
            cv2.circle(frame, (20 + idx * 4, 32), 8, (220, 180, 60), -1)
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_residual_risk_fixes_caches_atomic_ndjson_headless_raft_and_bgr_deep(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from annolid.gui.widgets.optical_flow_tool import OpticalFlowTool
    import annolid.motion.deformation as deformation
    import annolid.motion.farneback_torch as ft
    import annolid.motion.flow_runner as flow_runner
    import annolid.motion.main as motion_main
    import annolid.motion.raft as raft_mod
    from annolid.postprocessing.freezing_analyzer import FreezingAnalyzer
    from annolid.utils.safe_torch_load import unwrap_state_dict

    # 1. clear_farneback_torch_caches evicts target device selectively & runs on failure.
    ft.clear_farneback_torch_caches()
    ft._get_border_scale(16, 16, torch.device("cpu"))
    fake_cuda_key = ("cuda", 0, 16, 16)
    ft._BORDER_SCALE_CACHE[fake_cuda_key] = torch.ones((16, 16))
    ft.clear_farneback_torch_caches("cuda:0")
    assert fake_cuda_key not in ft._BORDER_SCALE_CACHE
    assert ("cpu", -1, 16, 16) in ft._BORDER_SCALE_CACHE
    ft.clear_farneback_torch_caches()
    assert len(ft._BORDER_SCALE_CACHE) == 0

    events: list[str] = []
    monkeypatch.setattr(
        ft,
        "resolve_torch_optical_flow_device",
        lambda _d=None: torch.device("cuda:0"),
    )
    monkeypatch.setattr(
        ft,
        "farneback_prepare_gaussian",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("synthetic OOM")),
    )
    monkeypatch.setattr(
        ft,
        "clear_farneback_torch_caches",
        lambda dev=None: events.append(f"evict:{dev}"),
    )
    monkeypatch.setattr(
        ft,
        "clear_device_cache",
        lambda **kwargs: events.append(f"clear:{kwargs.get('device')}"),
    )
    zero_f = np.zeros((32, 32), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="synthetic OOM"):
        ft.calc_optical_flow_farneback_torch(zero_f, zero_f.copy(), device="cuda:0")
    assert events == ["evict:cuda:0", "clear:cuda:0"]

    # 2. flow_runner NDJSON via ExitStack + atomic_write_file preserves existing file on error.
    vid = _write_test_video(tmp_path / "clip.mp4", num_frames=4)
    ndjson_path = tmp_path / "existing_flow.ndjson"
    ndjson_path.write_text('{"frame_index": 0}\n', encoding="utf-8")

    def _boom(_payload: dict) -> None:
        raise RuntimeError("preview callback crashed")

    with pytest.raises(RuntimeError, match="preview callback crashed"):
        flow_runner.process_video_flow(
            str(vid),
            save_ndjson=str(ndjson_path),
            preview_callback=_boom,
        )
    assert ndjson_path.read_text(encoding="utf-8") == '{"frame_index": 0}\n'
    assert not list(tmp_path.glob("*.tmp"))

    # 3. unwrap_state_dict + deformation.build_model loads DataParallel ('module.') checkpoints.
    fp = deformation.FramePredNet((32, 32), [32, 32, 32, 32], [32, 32, 32, 32, 32, 16])
    dp_state = {f"module.{k}": v for k, v in fp.state_dict().items()}
    assert set(unwrap_state_dict({"state_dict": dp_state}).keys()) == set(
        fp.state_dict().keys()
    )
    deform_ckpt = tmp_path / "deform_dp.pt"
    torch.save({"state_dict": dp_state}, deform_ckpt)
    loaded_fp = deformation.build_model(
        vol_shape=(32, 32),
        pretrained_model=str(deform_ckpt),
        device="cpu",
    )
    assert loaded_fp is not None

    # 4. annolid.motion.main runs headlessly (--no-display + --output_video) with zero cv2.imshow.
    raft_args = SimpleNamespace(small=True)
    raft_model = raft_mod.RAFT(raft_args).eval()
    raft_ckpt = tmp_path / "raft_small_dp.pth"
    torch.save(
        {f"module.{k}": v for k, v in raft_model.state_dict().items()},
        raft_ckpt,
    )
    out_vid = tmp_path / "raft_out.mp4"
    monkeypatch.setattr(
        motion_main.cv2,
        "imshow",
        lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("cv2.imshow must not be called with --no-display")
        ),
    )
    motion_main.main(
        [
            "--video_path",
            str(vid),
            "--model",
            str(raft_ckpt),
            "--small",
            "--device",
            "cpu",
            "--iters",
            "1",
            "--max_frames",
            "1",
            "--no-display",
            "--output_video",
            str(out_vid),
        ]
    )
    assert out_vid.is_file()
    assert out_vid.stat().st_size > 0
    assert not list(tmp_path.glob(".raft_out*.mp4"))

    # 5. OpticalFlowTool ignores late signal from older generation even when _worker is None.
    _ensure_qapp()
    win = QtWidgets.QWidget()
    tool = OpticalFlowTool(win)
    old_worker = QtCore.QObject()
    old_worker._annolid_run_generation = 1  # type: ignore[attr-defined]
    tool._run_generation = 2
    tool._worker = None
    popups: list[object] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        lambda *a, **k: popups.append(a),
    )
    monkeypatch.setattr(tool, "sender", lambda: old_worker)
    tool._active_ndjson_path = ndjson_path
    tool._on_worker_finished("done")
    assert popups == []
    assert tool._active_ndjson_path == ndjson_path

    # 6. FreezingAnalyzer.motion(deep=True) accepts 3-channel BGR inputs cleanly.
    analyzer = FreezingAnalyzer(str(vid), None)
    analyzer.motion_model = loaded_fp
    bgr0 = np.zeros((32, 32, 3), dtype=np.uint8)
    bgr1 = np.full((32, 32, 3), 10, dtype=np.uint8)
    deep_flow = analyzer.motion(bgr0, bgr1, deep=True, device="cpu")
    assert deep_flow.shape == (32, 32, 2)
    assert np.isfinite(deep_flow).all()
