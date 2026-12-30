"""Offline deterministic regression tests for RAFT and motion optical-flow refactoring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
import torch


def _write_clip(path: Path, *, num_frames: int = 6, w: int = 64, h: int = 48) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    assert writer.isOpened()
    try:
        for i in range(num_frames):
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            cv2.circle(frame, (12 + i * 4, h // 2), 6, (220, 150, 80), -1)
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_raft_wrapper_small_sizes_weights_path_updates_and_eval_mode(
    tmp_path: Path,
) -> None:
    from annolid.motion.raft_wrapper import RAFTOpticalFlow

    with pytest.raises(ValueError, match="num_flow_updates"):
        RAFTOpticalFlow(
            model_type="small", device="cpu", pretrained=False, num_flow_updates=0
        )

    # Real torchvision raft_small with pretrained=False (offline, zero network)
    raft = RAFTOpticalFlow(
        model_type="small",
        device="cpu",
        pretrained=False,
        num_flow_updates=2,
    )

    # Previously crashed with ValueError on any frame < 128px (e.g. 16x16, 48x64, 100x100)!
    for h, w in ((16, 16), (48, 64), (100, 100), (130, 128)):
        img1 = torch.randint(0, 256, (1, 3, h, w), dtype=torch.uint8)
        img2 = torch.randint(0, 256, (1, 3, h, w), dtype=torch.uint8)
        # Accidentally flipping to train mode must be corrected by forward()
        raft.model.train()
        flow = raft(img1, img2, num_flow_updates=1)
        assert not raft.model.training
        assert flow.shape == (1, 2, h, w)
        assert torch.isfinite(flow).all()

    # Local weights_path supports DataParallel 'module.' prefix without network downloads
    ckpt_path = tmp_path / "local_raft_small.pth"
    torch.save(
        {"state_dict": {f"module.{k}": v for k, v in raft.model.state_dict().items()}},
        ckpt_path,
    )
    loaded = RAFTOpticalFlow(
        model_type="small",
        device="cpu",
        weights_path=ckpt_path,
        num_flow_updates=2,
    )
    probe = torch.zeros((1, 3, 32, 32), dtype=torch.uint8)
    flow_loaded = loaded(probe, probe)
    assert flow_loaded.shape == (1, 2, 32, 32)
    assert torch.isfinite(flow_loaded).all()


def test_raft_wrapper_prepare_pair_mixed_dtype_nan_and_uint16(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from annolid.motion import optical_flow
    import annolid.motion.raft_wrapper as rw

    # 1. Mixed (float32 in [0, 1] + uint8 in [0, 255]) must NOT crush float32 by 1/255
    img_f1 = torch.full((1, 3, 16, 16), 0.5, dtype=torch.float32)
    img_u8 = torch.full((1, 3, 16, 16), 128, dtype=torch.uint8)
    p1, p2 = rw.RAFTOpticalFlow._prepare_pair(img_f1, img_u8, torch.device("cpu"))
    assert p1.dtype == torch.float32 and p2.dtype == torch.float32
    assert float(p1.mean().item()) == pytest.approx(0.5, abs=1e-4)
    assert float(p2.mean().item()) == pytest.approx(128.0 / 255.0, abs=1e-4)

    # 2. NaN/Inf in [0, 255] float tensor is sanitized without breaking rescaling
    img_nan = torch.full((1, 3, 16, 16), 127.5, dtype=torch.float32)
    img_nan[0, 0, 0, 0] = float("nan")
    img_nan[0, 0, 0, 1] = float("inf")
    s1, s2 = rw.RAFTOpticalFlow._prepare_pair(img_nan, img_u8, torch.device("cpu"))
    assert torch.isfinite(s1).all() and torch.isfinite(s2).all()
    assert float(s1.min().item()) >= 0.0 and float(s1.max().item()) <= 1.0
    assert float(s1[0, 0, 1, 1].item()) == pytest.approx(0.5, abs=1e-3)

    # 3. 16-bit scientific uint16 frames work cleanly through compute_optical_flow_raft
    seen: list[tuple[torch.dtype, float, Any]] = []

    def _fake_compute_raft_flow(
        t1: torch.Tensor,
        t2: torch.Tensor,
        model_type: str = "small",
        device: Any = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        del t2, model_type, device
        seen.append((t1.dtype, float(t1.max().item()), kwargs.get("num_flow_updates")))
        return torch.zeros((1, 2, t1.shape[-2], t1.shape[-1]), dtype=torch.float32)

    monkeypatch.setattr(rw, "compute_raft_flow", _fake_compute_raft_flow)

    u16_frame = np.full((32, 40), 32768, dtype=np.uint16)
    flow = optical_flow.compute_optical_flow_raft(
        u16_frame, u16_frame.copy(), num_flow_updates=4
    )
    assert flow.shape == (32, 40, 2)
    assert seen == [(torch.float32, pytest.approx(32768.0 / 65535.0, abs=1e-4), 4)]


def test_flow_runner_raft_per_video_circuit_breaker_and_cli_iters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.motion import flow_runner, optical_flow

    vid = _write_clip(tmp_path / "clip.mp4", num_frames=6)
    raft_attempts = 0

    def _offline_raft(*_args: Any, **_kwargs: Any) -> np.ndarray:
        nonlocal raft_attempts
        raft_attempts += 1
        raise RuntimeError("offline network error")

    monkeypatch.setattr(optical_flow, "compute_optical_flow_raft", _offline_raft)

    csv_path = tmp_path / "stats.csv"
    flow_runner.process_video_flow(
        str(vid),
        backend="raft",
        save_csv=str(csv_path),
        raft_iters=3,
    )
    # 5 frame pairs processed, but RAFT failure only attempted ONCE per video run!
    assert raft_attempts == 1
    lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 6  # header + 5 pairs

    # Fresh run gets a fresh circuit-breaker state (no global poisoning across runs)
    flow_runner.process_video_flow(str(vid), backend="raft")
    assert raft_attempts == 2

    # CLI parses --raft-iters cleanly
    parsed = flow_runner._parse_args(
        ["--video", str(vid), "--backend", "raft", "--raft-iters", "6"]
    )
    assert parsed.raft_iters == 6

    # Nonexistent video raises RuntimeError cleanly
    with pytest.raises(RuntimeError, match="Cannot open video"):
        flow_runner.process_video_flow(str(tmp_path / "missing.mp4"))


def test_native_princeton_raft_small_dims_non_mutating_args_upsample_and_utils(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.motion import corr, deformation, main as motion_main, raft
    from annolid.motion.utils import InputPadder, coords_grid, forward_interpolate

    # 1. RAFT accepts None, dict, and frozen dataclass without mutating caller inputs
    @dataclass(frozen=True)
    class _FrozenArgs:
        small: bool = True

    m_none = raft.RAFT().eval()
    m_dict = raft.RAFT({"small": True, "corr_levels": 3, "corr_radius": 2}).eval()
    m_frozen = raft.RAFT(_FrozenArgs()).eval()
    assert m_none.args.small is False
    assert m_dict.args.corr_levels == 3 and m_dict.args.corr_radius == 2
    assert m_frozen.args.small is True

    # 2. Native RAFT + CorrBlock handles small dims < 64px (16x16, 32x32, 16x64) without crashing
    for h, w in ((16, 16), (32, 32), (48, 48), (16, 64)):
        x = torch.zeros((1, 3, h, w), dtype=torch.float32)
        with torch.inference_mode():
            low, up = m_frozen(x, x, iters=1, test_mode=True)
        assert low.shape == (1, 2, h // 8, w // 8)
        assert up.shape == (1, 2, h, w)
        assert torch.isfinite(up).all()

    # 3. upsample=False skips upsampling and returns low-res flow
    x32 = torch.zeros((1, 3, 32, 32), dtype=torch.float32)
    with torch.inference_mode():
        preds_low = m_frozen(x32, x32, iters=2, upsample=False, test_mode=False)
    assert len(preds_low) == 2
    assert preds_low[-1].shape == (1, 2, 4, 4)

    # 4. Input validation catches invalid shapes clearly
    with pytest.raises(ValueError, match="divisible by 8"):
        m_frozen(
            torch.zeros((1, 3, 30, 30)),
            torch.zeros((1, 3, 30, 30)),
        )
    with pytest.raises(ValueError, match="3-channel"):
        m_frozen(
            torch.zeros((1, 1, 32, 32)),
            torch.zeros((1, 1, 32, 32)),
        )

    # 5. AlternateCorrBlock pyramid length check when alt_cuda_corr is mocked
    monkeypatch.setattr(corr, "alt_cuda_corr", SimpleNamespace(), raising=False)
    alt = corr.AlternateCorrBlock(
        torch.zeros((1, 8, 16, 16)), torch.zeros((1, 8, 16, 16)), num_levels=4
    )
    assert len(alt.pyramid) == 4  # previously built 5 (off-by-one)

    # 6. InputPadder supports min_size and rejects non-positive dimensions
    padder = InputPadder((1, 3, 45, 70), mode="sintel", min_size=128)
    padded = padder.pad(torch.zeros((1, 3, 45, 70)))[0]
    assert padded.shape == (1, 3, 128, 128)
    assert padder.unpad(padded).shape == (1, 3, 45, 70)
    with pytest.raises(ValueError, match="positive spatial"):
        InputPadder((1, 3, 0, 16))

    # 7. forward_interpolate preserves (0, 0), handles NaN, and works without scipy
    flo = torch.zeros((2, 4, 4), dtype=torch.float32)
    flo[0, 0, 0] = 0.0  # lands exactly at x1=0, y1=0
    flo[0, 1, 1] = float("nan")
    flo[0, 2, 2] = 0.5
    monkeypatch.setitem(sys.modules, "scipy", None)
    interp = forward_interpolate(flo)
    assert interp.shape == (2, 4, 4)
    assert torch.isfinite(interp).all()
    assert float(interp[0, 2, 2].item()) == pytest.approx(0.5)

    # 8. coords_grid honors dtype
    cg = coords_grid(1, 4, 5, dtype=torch.float16)
    assert cg.dtype == torch.float16 and cg.shape == (1, 2, 4, 5)

    # 9. motion/main.py auto-detects small vs basic checkpoint and parses CLI cleanly
    assert motion_main._infer_is_small_from_state_dict(m_frozen.state_dict()) is True
    assert motion_main._infer_is_small_from_state_dict(m_none.state_dict()) is False
    cli_args = motion_main.get_args_parser().parse_args(
        ["--video_path", "demo.mp4", "--no-display", "--iters", "4"]
    )
    assert cli_args.iters == 4 and cli_args.no_display is True

    # Auto-detect small checkpoint even when --small flag is omitted!
    vid = _write_clip(tmp_path / "mini.mp4", num_frames=3, w=32, h=24)
    small_ckpt = tmp_path / "small_auto.pth"
    torch.save(m_frozen.state_dict(), small_ckpt)
    motion_main.main(
        [
            "--video_path",
            str(vid),
            "--model",
            str(small_ckpt),
            "--device",
            "cpu",
            "--iters",
            "1",
            "--max_frames",
            "1",
            "--no-display",
        ]
    )

    # 10. deformation.Unet raises ValueError on invalid ndims & motion lazy exports work
    with pytest.raises(ValueError, match="ndims"):
        deformation.Unet(inshape=(8, 8, 8, 8))

    import annolid.motion as motion_pkg

    assert "RAFTOpticalFlow" in motion_pkg.__all__
    assert "compute_raft_flow" in motion_pkg.__all__
    assert callable(motion_pkg.compute_optical_flow_raft)


def test_raft_residual_risks_posinf_mps_dtype_voronoi_and_raft_iters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.motion import (
        corr,
        extractor,
        main as motion_main,
        optical_flow,
        raft,
        raft_wrapper as rw,
    )
    from annolid.motion.utils import forward_interpolate

    # 1. [0, 1] float tensor with a single +inf pixel must NOT trigger /255 rescaling!
    unit_with_inf = torch.full((1, 3, 16, 16), 0.5, dtype=torch.float32)
    unit_with_inf[0, 0, 0, 0] = float("inf")
    unit_with_inf[0, 0, 0, 1] = float("nan")
    sanitized = rw.RAFTOpticalFlow._to_unit_float(unit_with_inf)
    assert torch.isfinite(sanitized).all()
    assert float(sanitized[0, 0, 0, 0].item()) == pytest.approx(1.0)
    assert float(sanitized[0, 0, 0, 1].item()) == pytest.approx(0.0)
    assert float(sanitized[0, 0, 2, 2].item()) == pytest.approx(0.5, abs=1e-5)

    # 2. MPS dtype pre-cast prevents float64 / uint16 host->MPS crash
    mps_dev = torch.device("mps")
    f64 = torch.full((1, 3, 8, 8), 0.5, dtype=torch.float64)
    cast_f64 = rw.RAFTOpticalFlow._prepare_dtype_for_device(f64, mps_dev)
    assert cast_f64.dtype == torch.float32
    if hasattr(torch, "uint16"):
        u16 = torch.full((1, 3, 8, 8), 65535, dtype=torch.uint16)
        cast_u16 = rw.RAFTOpticalFlow._prepare_dtype_for_device(u16, mps_dev)
        assert cast_u16.dtype == torch.float32
        assert float(cast_u16.mean().item()) == pytest.approx(1.0)

    # 3. Missing weights_path fails fast with FileNotFoundError
    with pytest.raises(FileNotFoundError, match="RAFT weights checkpoint not found"):
        rw.RAFTOpticalFlow(
            model_type="small",
            device="cpu",
            weights_path=tmp_path / "does_not_exist.pth",
        )

    # 4. Native RAFT sanitizes NaN inputs and validates flow_init shape
    model = raft.RAFT({"small": True}).eval()
    img_nan = torch.zeros((1, 3, 32, 32), dtype=torch.float32)
    img_nan[0, 0, 0, 0] = float("nan")
    with torch.inference_mode():
        _low, up = model(img_nan, torch.zeros_like(img_nan), iters=1, test_mode=True)
    assert torch.isfinite(up).all()
    with pytest.raises(ValueError, match="flow_init shape"):
        model(
            torch.zeros((1, 3, 32, 32)),
            torch.zeros((1, 3, 32, 32)),
            flow_init=torch.zeros((1, 2, 2, 2)),
        )

    # 5. AlternateCorrBlock handles small 2x2 feature maps cleanly & extractor splits uneven lists
    monkeypatch.setattr(corr, "alt_cuda_corr", SimpleNamespace(), raising=False)
    alt_small = corr.AlternateCorrBlock(
        torch.zeros((1, 8, 2, 2)), torch.zeros((1, 8, 2, 2)), num_levels=4
    )
    assert len(alt_small.pyramid) == 4
    assert alt_small._level_scales == [(1.0, 1.0), (2.0, 2.0), (2.0, 2.0), (2.0, 2.0)]

    enc = extractor.SmallEncoder(output_dim=16, norm_fn="none").eval()
    with torch.inference_mode():
        outs = enc([torch.zeros((1, 3, 32, 32)), torch.zeros((2, 3, 32, 32))])
    assert len(outs) == 2 and outs[0].shape[0] == 1 and outs[1].shape[0] == 2

    # 6. Scipy-free forward_interpolate uses full Voronoi nearest-neighbor (zero holes)
    monkeypatch.setitem(sys.modules, "scipy", None)
    shift_flow = torch.zeros((2, 5, 5), dtype=torch.float32)
    shift_flow[0, :, :] = 2.0  # shifts every pixel right by 2 -> cols 0,1 uncovered
    interp = forward_interpolate(shift_flow)
    assert interp.shape == (2, 5, 5)
    # Every pixel, including uncovered left columns, gets nearest-neighbor value 2.0
    np.testing.assert_allclose(interp[0].numpy(), 2.0)

    # 7. motion/main.py fails fast on missing video_path
    with pytest.raises(FileNotFoundError, match="Video file not found"):
        motion_main.main(["--video_path", str(tmp_path / "no_such_video.mp4")])

    # 8. optical_flow settings thread optical_flow_raft_iters -> raft_iters
    settings = optical_flow.optical_flow_settings_from({"optical_flow_raft_iters": "8"})
    assert settings["optical_flow_raft_iters"] == 8
    kwargs = optical_flow.optical_flow_compute_kwargs(settings)
    assert kwargs["raft_iters"] == 8
    assert "raft_iters" not in optical_flow.optical_flow_compute_kwargs({})
