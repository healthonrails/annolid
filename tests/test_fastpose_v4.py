"""Tests for Annolid FastPose v4 accuracy, reparameterization, distillation, and edge-speed upgrades."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from annolid.annotation.pose_schema import PoseSchema
from annolid.pose.dataset import (
    PoseSample,
    draw_gaussian_2d,
    letterbox_and_normalize_batch_rgb,
    normalize_rgb_to_chw,
)
from annolid.pose.export import (
    SINGLE_COMPACT_OUTPUT_NAMES,
    onnx_metadata_path_for,
    quantize_fastpose_onnx_int8,
)
from annolid.pose.hrnet import decode_heatmaps_dark_np
from annolid.pose.model import (
    FastPoseConfig,
    FastPoseNet,
    TrueRepConv3x3,
)
from annolid.pose.predictor import (
    FastPosePredictor,
    _dark_subpixel_offset,
    _dark_subpixel_offset_logits,
    _decode_multi_np,
    _decode_single_np,
)
from annolid.pose.trainer import FastPoseTrainConfig, train_fastpose

_HAS_ONNX = importlib.util.find_spec("onnx") is not None
_HAS_ONNXRUNTIME = importlib.util.find_spec("onnxruntime") is not None
_HAS_ONNX_STACK = _HAS_ONNX and _HAS_ONNXRUNTIME


def test_lut_normalization_and_mipmap_batch_parity() -> None:
    rng = np.random.default_rng(7)
    img_u8 = rng.integers(0, 256, size=(64, 80, 3), dtype=np.uint8)
    chw_lut = normalize_rgb_to_chw(img_u8, preprocess_mode="standard")

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    chw_ref = np.transpose((img_u8.astype(np.float32) / 255.0 - mean) / std, (2, 0, 1))
    assert chw_lut.shape == (3, 64, 80)
    assert chw_lut.dtype == np.float32
    assert float(np.max(np.abs(chw_lut - chw_ref))) < 1e-6

    # Non-uint8 float input falls back cleanly to exact arithmetic.
    chw_f32 = normalize_rgb_to_chw(
        img_u8.astype(np.float32), preprocess_mode="standard"
    )
    assert float(np.max(np.abs(chw_f32 - chw_ref))) < 1e-6

    # CLAHE modes still work cleanly through the LUT path.
    chw_clahe = normalize_rgb_to_chw(img_u8, preprocess_mode="clahe_blend")
    assert chw_clahe.shape == (3, 64, 80)
    assert np.all(np.isfinite(chw_clahe))

    # Mipmap pyrDown + INTER_LINEAR + LUT batched letterbox handles >2x downscale and upscale.
    big = rng.integers(20, 230, size=(570, 1024, 3), dtype=np.uint8)
    small = rng.integers(20, 230, size=(80, 100, 3), dtype=np.uint8)
    batch, metas = letterbox_and_normalize_batch_rgb([big, small], (192, 320))
    assert batch.shape == (2, 3, 192, 320)
    assert batch.dtype == np.float32
    assert len(metas) == 2
    assert np.all(np.isfinite(batch))
    # Top padded row on letterboxed 570x1024->192x320 must equal normalized pad value 114.
    pad_expected = (114.0 / 255.0 - mean) / std
    assert np.allclose(batch[0, :, 0, 0], pad_expected, atol=1e-5)


@pytest.mark.parametrize("mode", ["single", "multi"])
@pytest.mark.parametrize("head_act", ["silu", "relu"])
@pytest.mark.parametrize("compact_heads", [False, True])
def test_true_rep_conv3x3_and_v4_model_fusion_exact_equivalence(
    mode: str, head_act: str, compact_heads: bool
) -> None:
    torch.manual_seed(11)
    # 1. Standalone TrueRepConv3x3 fusion (3x3 + 1x1 + Identity BN -> ONE 3x3 Conv2d).
    blk = TrueRepConv3x3(16, 16, act_type=head_act, use_identity=True).train()
    _ = blk(torch.randn(2, 16, 16, 16))
    blk.eval()
    x_blk = torch.randn(2, 16, 16, 16)
    with torch.inference_mode():
        y_pre = blk(x_blk)
        blk.fuse()
        y_post = blk(x_blk)
    assert blk.fused_conv is not None and blk.bn_id is None
    assert float((y_pre - y_post).abs().max().item()) < 1e-4

    # 2. Full FastPoseNet v4 fusion across modes, activations, and compact heads.
    cfg = FastPoseConfig(
        num_keypoints=5,
        mode=mode,
        variant="nano",
        input_size=(128, 128),
        keypoint_names=("nose", "left_ear", "right_ear", "neck", "tail_base"),
        skeleton_edges=((0, 3), (3, 4)),
        symmetry_pairs=((1, 2),),
        backbone="shufflenet_v2",
        pretrained=False,
        kp_stride=2 if mode == "single" else 4,
        use_sppf=(mode == "multi"),
        kp_offset_max=1.55,
        predict_scale=(mode == "multi"),
        subpixel_mode="dark",
        head_act=head_act,
        use_repvgg_heads=True,
        compact_heads=compact_heads,
    )
    model = FastPoseNet(cfg).train()
    _ = model(torch.randn(2, 3, 128, 128))
    model.eval()

    x = torch.randn(2, 3, 128, 128)
    with torch.inference_mode():
        out_pre = {k: v.clone() for k, v in model(x).items()}
        model.fuse_for_inference()
        out_post = model(x)

    if mode == "single" and compact_heads:
        assert "coords_dsnt" not in out_post
        assert tuple(sorted(out_post.keys())) == tuple(
            sorted(SINGLE_COMPACT_OUTPUT_NAMES)
        )
    assert not any(
        isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)) for m in model.modules()
    )
    for k in out_pre:
        max_abs = float((out_pre[k] - out_post[k]).abs().max().item())
        max_mag = max(1.0, float(out_pre[k].abs().max().item()))
        assert max_abs / max_mag < 1e-4

    # 3. Legacy v2/v3 config dicts without v4 fields default cleanly.
    legacy_cfg = FastPoseConfig.from_dict(
        {"num_keypoints": 4, "mode": "multi", "variant": "nano", "backbone": "repres"}
    )
    assert legacy_cfg.head_act == "silu"
    assert legacy_cfg.use_repvgg_heads is False
    assert legacy_cfg.compact_heads is False


def test_v4_decoders_logit_dark_rescore_lever_arm_and_single_simcc() -> None:
    # 1. Logit-space DARK offset matches probability-space DARK to <1e-3 grid cells.
    hm = np.zeros((32, 32), dtype=np.float32)
    cx_t, cy_t = 15.33, 12.68
    ix, iy = int(round(cx_t)), int(round(cy_t))
    draw_gaussian_2d(hm, cx_t, cy_t, sigma=1.6, unbiased=True)
    p = np.clip(hm * 0.92, 1e-5, 1.0 - 1e-5)
    z = np.log(p / (1.0 - p))
    dx_p, dy_p = _dark_subpixel_offset(p, ix, iy, hk=32, wk=32)
    dx_z, dy_z = _dark_subpixel_offset_logits(z, ix, iy, hk=32, wk=32)
    assert abs(dx_p - dx_z) < 1e-3 and abs(dy_p - dy_z) < 1e-3
    assert abs((ix + dx_z) - cx_t) < 2e-2 and abs((iy + dy_z) - cy_t) < 2e-2

    # 2. Vectorized top-down DARK decoder recovers exact continuous coordinates.
    hm_td = np.zeros((1, 2, 64, 64), dtype=np.float32)
    draw_gaussian_2d(hm_td[0, 0], 20.25, 31.75, sigma=2.0, unbiased=True)
    draw_gaussian_2d(hm_td[0, 1], 40.60, 14.20, sigma=2.0, unbiased=True)
    coords_td, scores_td = decode_heatmaps_dark_np(
        hm_td, input_hw=(256, 256), use_dark=True
    )
    s = 255.0 / 63.0
    assert abs(float(coords_td[0, 0, 0]) - 20.25 * s) < 0.05
    assert abs(float(coords_td[0, 0, 1]) - 31.75 * s) < 0.05
    assert float(scores_td[0, 0]) > 0.99

    # 3. Single-animal v4 DARK + peak-constrained SimCC resists spurious distant 1D peaks.
    hm_s = np.full((1, 1, 64, 64), -8.0, dtype=np.float32)
    hm_g = np.zeros((64, 64), dtype=np.float32)
    # True keypoint at input pixel (49.6, 73.2) -> stride-2 grid (24.3, 36.1)
    draw_gaussian_2d(hm_g, 24.3, 36.1, sigma=1.8, unbiased=True)
    p_s = np.clip(hm_g * 0.95, 1e-5, 1.0 - 1e-5)
    hm_s[0, 0] = np.log(p_s / (1.0 - p_s))
    xs = np.arange(128, dtype=np.float32) + 0.5
    ys = np.arange(128, dtype=np.float32) + 0.5
    sx = -0.5 * ((xs - 49.6) / 2.5) ** 2
    sy = -0.5 * ((ys - 73.2) / 2.5) ** 2
    # Inject a HUGE spurious 1D peak 50px away (global argmax would jump there!)
    sx[100] = 20.0
    sy[10] = 20.0
    outs_s = {
        "hm_logits": hm_s,
        "simcc_x": sx[None, None],
        "simcc_y": sy[None, None],
        "vis_logits": np.array([[4.0]], dtype=np.float32),
    }
    dec_s = _decode_single_np(outs_s, input_hw=(128, 128), subpixel_mode="dark")[0]
    assert len(dec_s) == 1
    assert abs(dec_s[0][0] - 49.6) < 0.4
    assert abs(dec_s[0][1] - 73.2) < 0.4

    # 4. Multi-animal v4 decoder: empty frame returns [], Pose-Quality Rescoring & Lever-Arm snap work.
    empty_outs = {
        "center_logits": np.full((1, 1, 32, 32), -8.0, dtype=np.float32),
        "center_offsets": np.zeros((1, 4, 32, 32), dtype=np.float32),
        "center_kp_vis": np.full((1, 2, 32, 32), -4.0, dtype=np.float32),
        "kp_logits": np.full((1, 2, 32, 32), -8.0, dtype=np.float32),
        "kp_offsets": np.zeros((1, 4, 32, 32), dtype=np.float32),
    }
    assert _decode_multi_np(empty_outs, input_hw=(128, 128)) == [[]]

    # Lever-arm snap: distal keypoint 40px from center with 12px rough error (exceeds base_r=8.0)
    # gets snapped when lever_arm_beta=0.25 expands radius to 8 + 0.25*40 = 18px!
    c_z = np.full((1, 1, 32, 32), -8.0, dtype=np.float32)
    c_off = np.zeros((1, 4, 32, 32), dtype=np.float32)
    c_vis = np.full((1, 2, 32, 32), 4.0, dtype=np.float32)
    k_z = np.full((1, 2, 32, 32), -8.0, dtype=np.float32)
    k_off = np.zeros((1, 4, 32, 32), dtype=np.float32)
    c_sc = np.full((1, 2, 32, 32), 5.0, dtype=np.float32)  # 20px scale -> base_r=8.0px
    c_z[0, 0, 16, 16] = 3.0  # center at (66, 66)
    c_off[0, 0, 16, 16] = 10.0  # rough kp0 at x=(16+10+0.5)*4 = 106 (lever arm = 40px!)
    k_z[0, 0, 16, 29] = 3.0  # true kp0 peak at x=(29.5)*4 = 118 (12px from rough!)
    c_off[0, 2, 16, 16] = 0.0  # kp1 at center
    k_z[0, 1, 16, 16] = 3.0
    m_outs = {
        "center_logits": c_z,
        "center_offsets": c_off,
        "center_kp_vis": c_vis,
        "kp_logits": k_z,
        "kp_offsets": k_off,
        "center_scale": c_sc,
    }
    dec_lever = _decode_multi_np(
        m_outs,
        input_hw=(128, 128),
        subpixel_mode="dark",
        adaptive_snap=True,
        lever_arm_beta=0.25,
    )[0]
    dec_nolever = _decode_multi_np(
        m_outs,
        input_hw=(128, 128),
        subpixel_mode="dark",
        adaptive_snap=True,
        lever_arm_beta=0.0,
    )[0]
    assert len(dec_lever) == 1 and len(dec_nolever) == 1
    # With lever arm, kp0 snaps to x=118; without lever arm, it falls back to rough x=106!
    assert abs(dec_lever[0]["keypoints"][0][0] - 118.0) < 1.5
    assert abs(dec_nolever[0]["keypoints"][0][0] - 106.0) < 1.5


def test_v4_single_and_multi_distillation_training_and_onnx_int8(
    tmp_path: Path,
) -> None:
    schema = PoseSchema(
        version="1.0",
        keypoints=["nose", "left_ear", "right_ear", "neck", "tail_base"],
        edges=[("nose", "neck"), ("neck", "tail_base")],
        symmetry_pairs=[("left_ear", "right_ear")],
    )
    samples = [
        PoseSample(
            image_path=None,
            frame_index=i,
            keypoints_xyv=np.array(
                [
                    [
                        [44.0 + i * 2, 40.0, 2.0],
                        [38.0 + i * 2, 48.0, 2.0],
                        [50.0 + i * 2, 48.0, 2.0],
                        [44.0 + i * 2, 54.0, 2.0],
                        [44.0 + i * 2, 84.0, 2.0],
                    ]
                ],
                dtype=np.float32,
            ),
            image_rgb=np.full((128, 128, 3), 90 + i * 12, dtype=np.uint8),
        )
        for i in range(4)
    ]

    # 1. Single-animal v4 compact RepVGG ReLU + conflict-free v4 loss + ONNX + INT8
    res_s = train_fastpose(
        None,
        tmp_path / "v4_single",
        config=FastPoseTrainConfig(
            variant="nano",
            backbone="shufflenet_v2",
            pretrained=False,
            mode="single",
            input_size=(128, 128),
            kp_stride=2,
            use_sppf=False,
            epochs=2,
            batch_size=2,
            device="cpu",
            export_onnx=_HAS_ONNX_STACK,
            subpixel_mode="dark",
            unbiased_gaussian=True,
            head_act="relu",
            use_repvgg_heads=True,
            compact_heads=True,
            single_v4_loss=True,
            adaptive_ema=True,
            select_best_on_val=False,
        ),
        pose_schema=schema,
        train_samples=samples,
        val_samples=[],
    )
    assert res_s.best_checkpoint.is_file()
    pred_s_pt = FastPosePredictor(
        res_s.best_checkpoint, backend="torch", device="cpu", score_threshold=0.0
    )
    out_s_pt = pred_s_pt.predict_image(samples[0].image_rgb)
    assert len(out_s_pt) == 1

    if _HAS_ONNX_STACK and res_s.onnx_path is not None:
        pred_s_ort = FastPosePredictor(
            res_s.onnx_path, backend="onnx", device="cpu", score_threshold=0.0
        )
        assert pred_s_ort._ort_output_names == SINGLE_COMPACT_OUTPUT_NAMES
        out_s_ort = pred_s_ort.predict_image(samples[0].image_rgb)
        assert len(out_s_ort) == 1
        for kp in schema.keypoints:
            assert (
                abs(out_s_pt[0].keypoints[kp].x - out_s_ort[0].keypoints[kp].x) < 1e-1
            )
            assert (
                abs(out_s_pt[0].keypoints[kp].y - out_s_ort[0].keypoints[kp].y) < 1e-1
            )

        int8_s = quantize_fastpose_onnx_int8(
            res_s.onnx_path,
            calibration_images_rgb=[
                s.image_rgb for s in samples if s.image_rgb is not None
            ],
            exclude_heads_only=True,
            preprocess_graph=True,
        )
        assert int8_s.is_file()
        assert onnx_metadata_path_for(int8_s).is_file()

    # 2. Multi-animal teacher (128x128) -> cross-resolution student (160x160) UDP Flip-TTA DWPose/CWD KD!
    res_t = train_fastpose(
        None,
        tmp_path / "v4_teacher",
        config=FastPoseTrainConfig(
            variant="nano",
            backbone="repres",
            mode="multi",
            input_size=(128, 128),
            kp_stride=4,
            use_sppf=False,
            epochs=1,
            batch_size=2,
            device="cpu",
            export_onnx=False,
            kp_offset_max=1.55,
            predict_scale=True,
            subpixel_mode="dark",
            unbiased_gaussian=True,
            center_mode="anatomical_centroid",
            scale_normalized_loss=True,
            oks_weight=1.0,
            scale_weight=0.25,
            select_best_on_val=False,
        ),
        pose_schema=schema,
        train_samples=samples,
        val_samples=[],
    )
    res_kd = train_fastpose(
        None,
        tmp_path / "v4_student_kd",
        config=FastPoseTrainConfig(
            variant="nano",
            backbone="shufflenet_v2",
            pretrained=False,
            mode="multi",
            input_size=(160, 160),  # cross-resolution KD!
            kp_stride=4,
            use_sppf=False,
            epochs=2,
            batch_size=2,
            device="cpu",
            export_onnx=_HAS_ONNX_STACK,
            kp_offset_max=1.55,
            predict_scale=True,
            subpixel_mode="dark",
            unbiased_gaussian=True,
            center_mode="anatomical_centroid",
            scale_normalized_loss=True,
            oks_weight=1.0,
            scale_weight=0.25,
            use_repvgg_heads=True,
            adaptive_ema=True,
            teacher_weights=str(res_t.best_checkpoint),
            distill_weight=0.5,
            distill_flip_tta=True,
            distill_cwd_weight=1.5,
            select_best_on_val=False,
        ),
        pose_schema=schema,
        train_samples=samples,
        val_samples=[],
    )
    assert res_kd.best_checkpoint.is_file()
    pred_kd = FastPosePredictor(
        res_kd.onnx_path
        if (_HAS_ONNX_STACK and res_kd.onnx_path)
        else res_kd.best_checkpoint,
        backend="onnx" if (_HAS_ONNX_STACK and res_kd.onnx_path) else "torch",
        device="cpu",
        center_threshold=0.0,
    )
    assert isinstance(pred_kd.predict_image(samples[0].image_rgb), list)


def test_shift_x_left_torch_cancels_udp_flip_bias() -> None:
    """Verify _shift_x_left_torch shifts flipped stride-4 peaks LEFT (canceling +1/s_x bias)."""
    from annolid.pose.losses import _shift_x_left_torch

    w_in, stride = 320, 4
    w_g = w_in // stride
    x_true_px = 121.7
    xs = torch.arange(w_g, dtype=torch.float32) * stride
    # After horizontal flip x'=(W-1)-x and reversing grid index g -> (w_g-1)-g,
    # the reversed grid samples at (W - stride) - g*stride, placing the flipped peak
    # at x_true_px + (stride - 1) -> shifted right by +1/stride grid cell (+1.0 px).
    # More concretely, peak on reversed grid sits at g_rev = (x_true_px + 1.0) / stride:
    g_true = x_true_px / float(stride)
    g_rev = g_true + 1.0 / float(stride)
    sigma = 1.5
    hm_rev = torch.exp(-0.5 * ((xs / stride - g_rev) / sigma) ** 2)[None, None, None, :]
    hm_aligned = _shift_x_left_torch(hm_rev, delta=1.0 / float(stride))

    # Measure centroid around peak before and after left-shift alignment.
    g_grid = torch.arange(w_g, dtype=torch.float32)
    mask = (g_grid - round(g_true)).abs() <= 4
    mu_rev = float(
        (hm_rev[0, 0, 0, mask] * g_grid[mask]).sum() / hm_rev[0, 0, 0, mask].sum()
    )
    mu_aligned = float(
        (hm_aligned[0, 0, 0, mask] * g_grid[mask]).sum()
        / hm_aligned[0, 0, 0, mask].sum()
    )
    err_before_px = abs(mu_rev - g_true) * stride
    err_after_px = abs(mu_aligned - g_true) * stride
    assert err_before_px > 0.8
    assert err_after_px < 0.15


def test_decode_multi_v3_legacy_base_snap_radius() -> None:
    """lever_arm_beta=0.0 restores exact v3 0.38/30.0 adaptive base snap radius."""
    h_in, w_in, hk, wk = 192, 320, 48, 80
    c_z = np.full((1, 1, hk, wk), -12.0, dtype=np.float32)
    c_z[0, 0, 24, 20] = 6.0  # center at ((20 + 0.5) * 4, (24 + 0.5) * 4) = (82, 98) px
    c_off = np.zeros((1, 2, hk, wk), dtype=np.float32)
    c_off[0, 0, 24, 20] = 3.5  # rough kp at (96.0, 98.0) px (14.0 px from center)
    c_vis = np.full((1, 1, hk, wk), 4.0, dtype=np.float32)
    # inst_s_px = 50 px -> v3 base_r = 0.38*50 = 19.0 px, v4 base_r = 0.34*50 = 17.0 px
    c_scale = np.full((1, 2, hk, wk), 50.0 / 4.0, dtype=np.float32)
    kp_z = np.full((1, 1, hk, wk), -12.0, dtype=np.float32)
    # Peak at ((28 + 0.5) * 4, 98.0) = (114.0, 98.0) px -> exact d_px = 18.0 px
    # Strictly inside v3 radius (19.0 px) and outside v4 base radius (17.0 px)!
    kp_z[0, 0, 24, 28] = 6.0
    kp_off = np.zeros((1, 2, hk, wk), dtype=np.float32)
    outs = {
        "center_logits": c_z,
        "center_offsets": c_off,
        "center_kp_vis": c_vis,
        "center_scale": c_scale,
        "kp_logits": kp_z,
        "kp_offsets": kp_off,
    }
    dec_v3 = _decode_multi_np(
        outs,
        input_hw=(h_in, w_in),
        subpixel_mode="dark",
        adaptive_snap=True,
        lever_arm_beta=0.0,
        subpixel_center=False,
        rescore_alpha=1.0,
    )[0]
    assert abs(dec_v3[0]["keypoints"][0][0] - 114.0) < 1.5
    # With tiny positive lever_arm_beta, v4 base_r = 17.0 + 1e-6*14 < 18.0 -> stays at rough 96.0 px
    dec_v4_base = _decode_multi_np(
        outs,
        input_hw=(h_in, w_in),
        subpixel_mode="dark",
        adaptive_snap=True,
        lever_arm_beta=1e-6,
        subpixel_center=False,
        rescore_alpha=1.0,
    )[0]
    assert abs(dec_v4_base[0]["keypoints"][0][0] - 96.0) < 1.5


def test_letterbox_and_normalize_batch_rgb_handles_grayscale_and_rgba() -> None:
    """Fused v4 preprocessing safely accepts 2D grayscale and 4-channel RGBA frames."""
    gray = np.full((120, 200), 128, dtype=np.uint8)
    rgba = np.full((120, 200, 4), 128, dtype=np.uint8)
    rgba[:, :, 3] = 255
    rgb = np.full((120, 200, 3), 128, dtype=np.uint8)

    batch, metas = letterbox_and_normalize_batch_rgb([gray, rgba, rgb], (64, 96))
    assert batch.shape == (3, 3, 64, 96)
    assert len(metas) == 3
    assert np.allclose(batch[0], batch[2], atol=1e-5)
    assert np.allclose(batch[1], batch[2], atol=1e-5)


@pytest.mark.skipif(not _HAS_ONNX_STACK, reason="onnx + onnxruntime required")
def test_single_animal_exclude_heads_only_no_midhead_pingpong(tmp_path: Path) -> None:
    """exclude_heads_only excludes single-animal ReduceMax/Resize between hm_head and simcc Add."""
    import onnx
    from annolid.pose.export import _collect_output_head_nodes, export_fastpose_onnx

    cfg = FastPoseConfig(
        num_keypoints=4,
        mode="single",
        backbone="shufflenet_v2",
        pretrained=False,
        input_size=(128, 128),
        kp_stride=2,
        head_act="relu",
        use_repvgg_heads=True,
        compact_heads=True,
    )
    net = FastPoseNet(cfg).eval()
    ckpt = tmp_path / "single_compact.pt"
    torch.save({"config": cfg.to_dict(), "model_state": net.state_dict()}, ckpt)
    onnx_p = export_fastpose_onnx(ckpt, tmp_path / "single_compact.onnx")

    excluded = set(_collect_output_head_nodes(onnx_p))
    graph = onnx.load(str(onnx_p)).graph
    # Every ReduceMax consuming hm_logits and every Resize consuming that ReduceMax
    # must be excluded in FP32 so hm_logits -> hm_x_up/hm_y_up -> simcc_x/y never ping-pongs.
    rmax_nodes = [
        n for n in graph.node if n.op_type == "ReduceMax" and "hm_logits" in n.input
    ]
    assert len(rmax_nodes) == 2
    rmax_outs = {o for n in rmax_nodes for o in n.output}
    resize_nodes = [
        n
        for n in graph.node
        if n.op_type == "Resize" and any(inp in rmax_outs for inp in n.input)
    ]
    assert len(resize_nodes) == 2
    for node in [*rmax_nodes, *resize_nodes]:
        assert node.name in excluded, (
            f"Mid-head op {node.name} left unexcluded (causes FP32->INT8->FP32 ping-pong)"
        )


def test_qat_hooks_do_not_fake_quant_unfused_repvgg_branches_separately() -> None:
    """_FastPoseQATHooks must not attach separate activation observers to TrueRepConv3x3 bn1/bn3/bn_id."""
    from annolid.pose.qat import _FastPoseQATHooks

    cfg = FastPoseConfig(
        num_keypoints=5,
        mode="multi",
        backbone="shufflenet_v2",
        pretrained=False,
        input_size=(128, 128),
        kp_stride=4,
        predict_scale=True,
        use_repvgg_heads=True,
    )
    net = FastPoseNet(cfg)
    hooks = _FastPoseQATHooks(net)
    try:
        leaked = [
            k
            for k in hooks.observers
            if k.endswith((".bn1", ".bn3", ".bn_id", ".conv1.out", ".conv3.out"))
            and ("fpn_smooth" in k or "tower" in k or "refine" in k)
        ]
        assert not leaked, (
            f"Separate branch observers attached inside TrueRepConv3x3: {leaked}"
        )
    finally:
        hooks.remove()


def test_norm_lut_immutable_and_border_padding_exact() -> None:
    """_NORM_LUT must be read-only and border-only padding must match reference fill."""
    from annolid.pose.dataset import _NORM_LUT, _PAD_NORM

    assert not _NORM_LUT.flags.writeable
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(570, 1024, 3), dtype=np.uint8)
    batch, metas = letterbox_and_normalize_batch_rgb([img], (192, 320))
    scale, x0, y0 = metas[0]
    assert int(y0) > 0 and int(x0) == 0
    # Top and bottom letterbox bars must equal _PAD_NORM exactly
    assert np.all(batch[0, :, : int(y0), :] == _PAD_NORM)
    assert np.all(batch[0, :, 192 - int(y0) :, :] == _PAD_NORM)


@pytest.mark.skipif(not _HAS_ONNX_STACK, reason="onnx + onnxruntime required")
def test_ort_coreml_provider_failure_falls_back_to_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit ort_provider='coreml' falls back gracefully to CPUExecutionProvider on QDQ error."""
    import onnxruntime as ort
    from annolid.pose.export import export_fastpose_onnx

    cfg = FastPoseConfig(
        num_keypoints=3,
        mode="single",
        backbone="shufflenet_v2",
        pretrained=False,
        input_size=(96, 96),
        compact_heads=True,
    )
    net = FastPoseNet(cfg).eval()
    ckpt = tmp_path / "m.pt"
    torch.save({"config": cfg.to_dict(), "model_state": net.state_dict()}, ckpt)
    onnx_p = export_fastpose_onnx(ckpt, tmp_path / "m.onnx")

    real_sess = ort.InferenceSession
    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"],
    )

    def _mock_sess(path_or_bytes, sess_options=None, providers=None, **kw):
        if providers and "CoreMLExecutionProvider" in providers:
            raise RuntimeError("SaveModel Saving the CoreML model failed")
        return real_sess(
            path_or_bytes, sess_options=sess_options, providers=providers, **kw
        )

    monkeypatch.setattr(ort, "InferenceSession", _mock_sess)
    with pytest.warns(RuntimeWarning, match="falling back to CPUExecutionProvider"):
        pred = FastPosePredictor(
            onnx_p, backend="onnx", device="auto", ort_provider="coreml"
        )
    assert "CPUExecutionProvider" in pred.active_providers


def test_pose_dataset_to_calms_array_chains_splintered_tracklets() -> None:
    """_pose_dataset_to_calms_array must chain splintered track_3+ detections instead of freezing."""
    from annolid.annotation.keypoint_visibility import KeypointVisibility
    from annolid.annotation.pose_interop.model import (
        PoseDataset,
        PoseFrame,
        PoseInstance,
        PosePoint,
    )
    from scripts.run_fastpose_v3_downstream_suite import _pose_dataset_to_calms_array

    kps = ["nose", "neck"]
    frames = []
    for t in range(10):
        # Mouse A stays on track_1 near x=50; Mouse B is on track_2 for t=0..3 then splinters to track_3 for t=4..9 moving x=200+10*t
        inst_a = PoseInstance(
            instance_name="track_1",
            track_id=1,
            keypoints={
                "nose": PosePoint(
                    x=50.0, y=50.0, visibility=int(KeypointVisibility.VISIBLE)
                ),
                "neck": PosePoint(
                    x=55.0, y=50.0, visibility=int(KeypointVisibility.VISIBLE)
                ),
            },
        )
        b_tid = 2 if t < 4 else 3
        bx = 200.0 + 10.0 * t
        inst_b = PoseInstance(
            instance_name=f"track_{b_tid}",
            track_id=b_tid,
            keypoints={
                "nose": PosePoint(
                    x=bx, y=150.0, visibility=int(KeypointVisibility.VISIBLE)
                ),
                "neck": PosePoint(
                    x=bx + 5.0, y=150.0, visibility=int(KeypointVisibility.VISIBLE)
                ),
            },
        )
        frames.append(PoseFrame(frame_index=t, instances=[inst_a, inst_b]))
    # Add a third splinter track_4 on frames 10..11 so top2 globally are track_1 (12f) and track_3 (6f) while track_2 (4f) & track_4 (2f) are non-top2!
    for t in (10, 11):
        frames.append(
            PoseFrame(
                frame_index=t,
                instances=[
                    PoseInstance(
                        instance_name="track_1",
                        track_id=1,
                        keypoints={
                            "nose": PosePoint(
                                x=50.0,
                                y=50.0,
                                visibility=int(KeypointVisibility.VISIBLE),
                            ),
                            "neck": PosePoint(
                                x=55.0,
                                y=50.0,
                                visibility=int(KeypointVisibility.VISIBLE),
                            ),
                        },
                    ),
                    PoseInstance(
                        instance_name="track_4",
                        track_id=4,
                        keypoints={
                            "nose": PosePoint(
                                x=200.0 + 10.0 * t,
                                y=150.0,
                                visibility=int(KeypointVisibility.VISIBLE),
                            ),
                            "neck": PosePoint(
                                x=205.0 + 10.0 * t,
                                y=150.0,
                                visibility=int(KeypointVisibility.VISIBLE),
                            ),
                        },
                    ),
                ],
            )
        )
    ds = PoseDataset(
        frames=frames, keypoints=kps, edges=[], symmetry_pairs=[], multi_animal=True
    )
    arr = _pose_dataset_to_calms_array(ds, 12, kps)
    # Identify which slot holds Mouse B (~200..310) vs Mouse A (50)
    b_slot = 0 if arr[5, 0, 0, 0] > 100.0 else 1
    for t in range(12):
        assert abs(float(arr[t, b_slot, 0, 0]) - (200.0 + 10.0 * t)) < 1e-3, (
            f"Frame {t} dropped/froze splintered Mouse B tracklet: got {arr[t, b_slot, 0, 0]}"
        )

    # Second stress case (T=30):
    # - Mouse A splinters once (track_1 for t=0..14, track_2 for t=15..29 -> top2 globally!),
    # - Mouse B splinters twice (track_3 for t=0..9 with a 1-frame miss at t=5 + 1-frame ghost track_99,
    #   track_4 for t=10..19, track_5 for t=20..29).
    frames30 = []
    for t in range(30):
        a_tid = 1 if t < 15 else 2
        insts_t = [
            PoseInstance(
                instance_name=f"track_{a_tid}",
                track_id=a_tid,
                keypoints={
                    "nose": PosePoint(
                        x=40.0, y=40.0, visibility=int(KeypointVisibility.VISIBLE)
                    ),
                    "neck": PosePoint(
                        x=45.0, y=40.0, visibility=int(KeypointVisibility.VISIBLE)
                    ),
                },
            )
        ]
        if t == 5:
            # 1-frame missed detection on track_3 accompanied by a spurious ghost blip near Mouse A
            insts_t.append(
                PoseInstance(
                    instance_name="track_99",
                    track_id=99,
                    keypoints={
                        "nose": PosePoint(
                            x=42.0, y=42.0, visibility=int(KeypointVisibility.VISIBLE)
                        ),
                        "neck": PosePoint(
                            x=47.0, y=42.0, visibility=int(KeypointVisibility.VISIBLE)
                        ),
                    },
                )
            )
        else:
            b_tid30 = 3 if t < 10 else (4 if t < 20 else 5)
            bx30 = 300.0 + 2.0 * t
            insts_t.append(
                PoseInstance(
                    instance_name=f"track_{b_tid30}",
                    track_id=b_tid30,
                    keypoints={
                        "nose": PosePoint(
                            x=bx30, y=240.0, visibility=int(KeypointVisibility.VISIBLE)
                        ),
                        "neck": PosePoint(
                            x=bx30 + 5.0,
                            y=240.0,
                            visibility=int(KeypointVisibility.VISIBLE),
                        ),
                    },
                )
            )
        frames30.append(PoseFrame(frame_index=t, instances=insts_t))
    ds30 = PoseDataset(
        frames=frames30, keypoints=kps, edges=[], symmetry_pairs=[], multi_animal=True
    )
    arr30 = _pose_dataset_to_calms_array(ds30, 30, kps)
    a_slot30 = 0 if arr30[0, 0, 0, 0] < 100.0 else 1
    b_slot30 = 1 - a_slot30
    assert np.allclose(arr30[:, a_slot30, 0, 0], 40.0, atol=1e-3)
    assert np.allclose(arr30[:, b_slot30, 0, 0], 300.0 + 2.0 * np.arange(30), atol=1e-3)
