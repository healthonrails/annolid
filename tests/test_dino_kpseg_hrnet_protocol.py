from __future__ import annotations

import math

import pytest

from annolid.segmentation.dino_kpseg.eval import default_oks_sigmas, oks_from_error
from annolid.segmentation.dino_kpseg.train import _resolve_hrnet_protocol_params


def test_resolve_hrnet_protocol_defaults_for_conv_head() -> None:
    lr, epochs, freeze_bn = _resolve_hrnet_protocol_params(
        head_type_norm="conv",
        num_train_images=256,
        requested_lr=3e-4,
        requested_epochs=120,
        freeze_bn=None,
    )
    assert lr == pytest.approx(5e-4)
    assert epochs == 210
    assert freeze_bn is False


def test_resolve_hrnet_protocol_small_data_enables_freeze_bn_and_lower_lr() -> None:
    lr, epochs, freeze_bn = _resolve_hrnet_protocol_params(
        head_type_norm="conv",
        num_train_images=32,
        requested_lr=5e-4,
        requested_epochs=210,
        freeze_bn=None,
    )
    assert freeze_bn is True
    assert lr == pytest.approx(5e-5)
    assert epochs == 210


def test_default_oks_sigmas_prefers_nose_value() -> None:
    sigmas = default_oks_sigmas(
        kpt_count=3,
        keypoint_names=["nose_tip", "left_ear", "right_ear"],
    )
    assert sigmas[0] == pytest.approx(0.026)
    assert sigmas[1] == pytest.approx(0.067)
    assert sigmas[2] == pytest.approx(0.067)


def test_oks_from_error_matches_formula() -> None:
    value = oks_from_error(error_px=10.0, scale_px=100.0, sigma=0.067)
    expected = math.exp(-(10.0**2) / (2.0 * (100.0**2) * ((2.0 * 0.067) ** 2)))
    assert value == pytest.approx(expected)


def test_hrnet_lr_scheduler_scales_milestones_for_short_runs() -> None:
    import torch

    from annolid.segmentation.dino_kpseg.schedules import build_lr_scheduler

    param = torch.nn.Parameter(torch.zeros(1))
    opt_210 = torch.optim.AdamW([param], lr=5e-4)
    sched_210, name_210, _warmup_210, decay_210, _ = build_lr_scheduler(
        opt_210,
        head_type_norm="conv",
        cos_lr=False,
        base_lr=5e-4,
        epochs=210,
        warmup_epochs=0,
        flat_epoch=0,
        lr_final_frac=0.01,
    )
    assert sched_210 is not None
    assert name_210 == "multistep_170_200_gamma0.1"
    assert decay_210 == 170

    opt_40 = torch.optim.AdamW([param], lr=5e-4)
    sched_40, name_40, _warmup_40, decay_40, _ = build_lr_scheduler(
        opt_40,
        head_type_norm="conv",
        cos_lr=False,
        base_lr=5e-4,
        epochs=40,
        warmup_epochs=0,
        flat_epoch=0,
        lr_final_frac=0.01,
    )
    assert sched_40 is not None
    assert list(sched_40.milestones.keys()) == [32, 38]
    assert name_40 == "multistep_32_38_gamma0.1"
    assert decay_40 == 32


def test_dino_kpseg_hrnet_head_handles_odd_spatial_grids_cleanly() -> None:
    import torch

    from annolid.segmentation.dino_kpseg.model import DinoKPSEGHRNetHead

    head = DinoKPSEGHRNetHead(in_dim=16, hidden_dim=16, num_parts=4).eval()
    x = torch.randn(1, 16, 15, 21)
    with torch.inference_mode():
        out = head(x)
    assert out.shape == (1, 4, 15, 21)
    assert torch.isfinite(out).all()
