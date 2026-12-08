"""Regression tests for Annolid FastPose research milestones (Re-ID, CLAHE/Aug, QAT)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pytest
import torch

from annolid.annotation.keypoint_visibility import KeypointVisibility
from annolid.annotation.pose_interop.model import (
    PoseDataset,
    PoseFrame,
    PoseInstance,
    PosePoint,
)
from annolid.annotation.pose_schema import PoseSchema
from annolid.pose.dataset import (
    PoseAugmentConfig,
    PoseSample,
    adapt_augment_config_for_samples,
    augment_pose_sample,
    normalize_rgb_to_chw,
    preprocess_rgb_for_fastpose,
)
from annolid.pose.export import quantize_fastpose_onnx_int8
from annolid.pose.model import FastPoseConfig, FastPoseNet
from annolid.pose.predictor import FastPosePredictor
from annolid.pose.qat import (
    FastPoseQATConfig,
    apply_cross_layer_equalization,
    finetune_fastpose_qat,
)
from annolid.pose.temporal import (
    APPEARANCE_FEATURE_DIM,
    extract_pose_appearance_features,
    link_pose_tracks_hungarian,
    pose_appearance_distance,
)
from annolid.pose.trainer import FastPoseTrainConfig, train_fastpose

_HAS_ONNX = importlib.util.find_spec("onnx") is not None
_HAS_ONNXRUNTIME = importlib.util.find_spec("onnxruntime") is not None
_HAS_ONNX_STACK = _HAS_ONNX and _HAS_ONNXRUNTIME

_EDGES = (
    ("nose", "neck"),
    ("neck", "left_hip"),
    ("neck", "right_hip"),
    ("neck", "tail_base"),
)


def _make_mouse_inst(
    cx: float,
    cy: float,
    *,
    name: str = "mouse",
    track_id: Optional[int] = None,
) -> PoseInstance:
    pts = {
        "nose": PosePoint(cx + 18.0, cy, 1.0, int(KeypointVisibility.VISIBLE)),
        "neck": PosePoint(cx + 6.0, cy, 1.0, int(KeypointVisibility.VISIBLE)),
        "left_hip": PosePoint(cx - 8.0, cy - 8.0, 1.0, int(KeypointVisibility.VISIBLE)),
        "right_hip": PosePoint(
            cx - 8.0, cy + 8.0, 1.0, int(KeypointVisibility.VISIBLE)
        ),
        "tail_base": PosePoint(cx - 18.0, cy, 1.0, int(KeypointVisibility.VISIBLE)),
    }
    return PoseInstance(
        instance_name=name,
        keypoints=pts,
        track_id=track_id,
        score=0.95,
        is_predicted=True,
    )


def _render_two_mice_frame(
    pos_a: Optional[Tuple[float, float]],
    pos_b: Optional[Tuple[float, float]],
    *,
    color_a: Tuple[int, int, int] = (28, 28, 28),
    color_b: Tuple[int, int, int] = (232, 232, 232),
    bg_val: int = 128,
    hw: Tuple[int, int] = (240, 320),
) -> np.ndarray:
    img = np.full((hw[0], hw[1], 3), bg_val, dtype=np.uint8)
    if pos_a is not None:
        cv2.ellipse(
            img,
            (int(round(pos_a[0])), int(round(pos_a[1]))),
            (22, 13),
            0.0,
            0.0,
            360.0,
            color_a,
            -1,
        )
    if pos_b is not None:
        cv2.ellipse(
            img,
            (int(round(pos_b[0])), int(round(pos_b[1]))),
            (22, 13),
            0.0,
            0.0,
            360.0,
            color_b,
            -1,
        )
    return img


# ---------------------------------------------------------------------------
# Milestone A: Mask-Free Appearance-Guided Multi-Animal Pose Re-ID
# ---------------------------------------------------------------------------


def test_pose_appearance_features_discriminates_coats_and_excludes_huddle_partner() -> (
    None
):
    # Well-separated black vs white mice on gray IR bedding.
    img_sep = _render_two_mice_frame((90.0, 120.0), (230.0, 120.0))
    inst_dark = _make_mouse_inst(90.0, 120.0, name="dark")
    inst_white = _make_mouse_inst(230.0, 120.0, name="white")
    feats_sep = extract_pose_appearance_features(
        img_sep, [inst_dark, inst_white], edges=_EDGES
    )
    assert len(feats_sep) == 2
    assert feats_sep[0] is not None and feats_sep[0].shape == (APPEARANCE_FEATURE_DIM,)
    assert feats_sep[1] is not None and feats_sep[1].shape == (APPEARANCE_FEATURE_DIM,)

    d_cross = pose_appearance_distance(feats_sep[0], feats_sep[1])
    assert d_cross > 0.45

    # Close huddle (30px apart): Voronoi partner exclusion must keep black vs white distinct.
    img_hud = _render_two_mice_frame((145.0, 120.0), (175.0, 120.0))
    feats_hud = extract_pose_appearance_features(
        img_hud,
        [_make_mouse_inst(145.0, 120.0), _make_mouse_inst(175.0, 120.0)],
        edges=_EDGES,
    )
    assert pose_appearance_distance(feats_hud[0], feats_sep[0]) < 0.25
    assert pose_appearance_distance(feats_hud[1], feats_sep[1]) < 0.25
    assert pose_appearance_distance(feats_hud[0], feats_hud[1]) > 0.35


def test_maskfree_reid_survives_long_occlusion_and_crossing_without_fragmentation() -> (
    None
):
    frames: List[PoseFrame] = []
    embs: Dict[int, List[Optional[np.ndarray]]] = {}
    gt_dark_xy: Dict[int, Tuple[float, float]] = {}
    gt_white_xy: Dict[int, Tuple[float, float]] = {}

    for f in range(60):
        # Dark mouse moves smoothly left->right; white mouse crosses & disappears for 24 frames.
        dx = 60.0 + 3.0 * f
        dy = 120.0
        gt_dark_xy[f] = (dx, dy)

        if 20 <= f < 44:
            # 24-frame disappearance (> max_missing_frames=15) + teleport across arena!
            wx, wy = None, None
        elif f < 20:
            wx, wy = 240.0 - 4.0 * f, 120.0 + (f - 10) * 1.5
        else:
            wx, wy = 70.0 + 2.0 * (f - 44), 195.0

        pos_b = (wx, wy) if wx is not None and wy is not None else None
        if pos_b is not None:
            gt_white_xy[f] = pos_b

        img = _render_two_mice_frame((dx, dy), pos_b)
        insts: List[PoseInstance] = [_make_mouse_inst(dx, dy, name="det_a")]
        if pos_b is not None:
            insts.append(_make_mouse_inst(pos_b[0], pos_b[1], name="det_b"))
        # Alternate raw detection order every frame to simulate unlinked per-frame predictions.
        if f % 2 == 1 and len(insts) == 2:
            insts = [insts[1], insts[0]]

        embs[f] = extract_pose_appearance_features(img, insts, edges=_EDGES)
        frames.append(
            PoseFrame(
                frame_index=f,
                instances=insts,
                image_width=320,
                image_height=240,
            )
        )

    raw_ds = PoseDataset(
        frames=frames,
        keypoints=["nose", "neck", "left_hip", "right_hip", "tail_base"],
        edges=list(_EDGES),
        multi_animal=True,
    )
    motion_ds = link_pose_tracks_hungarian(raw_ds, max_missing_frames=15)
    reid_ds = link_pose_tracks_hungarian(
        raw_ds, max_missing_frames=15, frame_embeddings=embs, max_animals=2
    )

    motion_tids = {inst.track_id for fr in motion_ds.frames for inst in fr.instances}
    reid_tids = {inst.track_id for fr in reid_ds.frames for inst in fr.instances}

    # Motion-only MUST fragment after the 24-frame occlusion; Mask-Free Re-ID keeps 2 IDs.
    assert len(motion_tids) >= 3
    assert len(reid_tids) == 2

    # Verify zero identity swaps on dark and white trajectories after reappearance.
    dark_tids = set()
    white_tids = set()
    for fr in reid_ds.frames:
        f = int(fr.frame_index)
        for inst in fr.instances:
            cx = float(inst.keypoints["neck"].x)
            cy = float(inst.keypoints["neck"].y)
            d_dark = np.hypot(cx - (gt_dark_xy[f][0] + 6.0), cy - gt_dark_xy[f][1])
            if f in gt_white_xy:
                d_white = np.hypot(
                    cx - (gt_white_xy[f][0] + 6.0), cy - gt_white_xy[f][1]
                )
                if d_dark < d_white:
                    dark_tids.add(inst.track_id)
                else:
                    white_tids.add(inst.track_id)
            else:
                dark_tids.add(inst.track_id)
    assert len(dark_tids) == 1
    assert len(white_tids) == 1
    assert dark_tids != white_tids


def test_maskfree_reid_identical_coat_gates_off_appearance_cleanly() -> None:
    frames: List[PoseFrame] = []
    embs: Dict[int, List[Optional[np.ndarray]]] = {}
    for f in range(25):
        p1 = (60.0 + 4.0 * f, 80.0)
        p2 = (60.0 + 4.0 * f, 180.0)
        # Both mice have identical dark coat color.
        img = _render_two_mice_frame(p1, p2, color_a=(32, 32, 32), color_b=(34, 34, 34))
        insts = [_make_mouse_inst(*p1), _make_mouse_inst(*p2)]
        if f % 2 == 1:
            insts = [insts[1], insts[0]]
        embs[f] = extract_pose_appearance_features(img, insts, edges=_EDGES)
        frames.append(
            PoseFrame(frame_index=f, instances=insts, image_width=320, image_height=240)
        )

    ds = PoseDataset(
        frames=frames,
        keypoints=["nose", "neck", "left_hip", "right_hip", "tail_base"],
        edges=list(_EDGES),
        multi_animal=True,
    )
    linked = link_pose_tracks_hungarian(ds, frame_embeddings=embs, max_animals=2)
    top_tids = set()
    bot_tids = set()
    for fr in linked.frames:
        for inst in fr.instances:
            if float(inst.keypoints["neck"].y) < 130.0:
                top_tids.add(inst.track_id)
            else:
                bot_tids.add(inst.track_id)
    assert len(top_tids) == 1 and len(bot_tids) == 1 and top_tids != bot_tids


def test_maskfree_reid_fisher_snr_ignores_arena_lighting_gradient() -> None:
    """Identical animals under strong left-to-right arena lighting gradient must not swap."""
    frames: List[PoseFrame] = []
    embs: Dict[int, List[Optional[np.ndarray]]] = {}
    # Horizontal illumination vignette: left side dark (~60), right side bright (~215).
    x_grad = np.linspace(0.35, 1.0, 320, dtype=np.float32)[None, :, None]
    for f in range(40):
        # Identical animals start on opposite ends of the lighting gradient and trade sides!
        p1 = (50.0 + 5.5 * f, 85.0)
        p2 = (270.0 - 5.5 * f, 165.0)
        base = _render_two_mice_frame(
            p1, p2, color_a=(160, 160, 160), color_b=(160, 160, 160), bg_val=120
        )
        img = np.clip(base.astype(np.float32) * x_grad, 0, 255).astype(np.uint8)
        insts = [_make_mouse_inst(*p1), _make_mouse_inst(*p2)]
        if f % 2 == 1:
            insts = [insts[1], insts[0]]
        embs[f] = extract_pose_appearance_features(img, insts, edges=_EDGES)
        frames.append(
            PoseFrame(frame_index=f, instances=insts, image_width=320, image_height=240)
        )

    ds = PoseDataset(
        frames=frames,
        keypoints=["nose", "neck", "left_hip", "right_hip", "tail_base"],
        edges=list(_EDGES),
        multi_animal=True,
    )
    linked = link_pose_tracks_hungarian(ds, frame_embeddings=embs, max_animals=2)
    top_tids = set()
    bot_tids = set()
    for fr in linked.frames:
        for inst in fr.instances:
            if float(inst.keypoints["neck"].y) < 125.0:
                top_tids.add(inst.track_id)
            else:
                bot_tids.add(inst.track_id)
    assert len(top_tids) == 1 and len(bot_tids) == 1 and top_tids != bot_tids


# ---------------------------------------------------------------------------
# Milestone B: Coat-Contrast Adaptive Preprocessing & Curled-Posture Aug
# ---------------------------------------------------------------------------


def test_preprocess_rgb_for_fastpose_modes_and_contrast_preservation() -> None:
    # Realistic low-contrast IR arena: textured bright bedding (180..202), dark mouse (35),
    # and washed-out white mouse (214..232) with subtle ear contours (204).
    rng = np.random.default_rng(7)
    bg = rng.integers(184, 200, size=(240, 320), dtype=np.uint8)
    img_ir = np.repeat(bg[:, :, None], 3, axis=2)
    cv2.ellipse(img_ir, (80, 120), (22, 13), 0.0, 0.0, 360.0, (35, 35, 35), -1)
    cv2.ellipse(img_ir, (240, 120), (22, 13), 0.0, 0.0, 360.0, (224, 224, 224), -1)
    cv2.circle(img_ir, (252, 114), 4, (206, 206, 206), -1)
    cv2.circle(img_ir, (252, 126), 4, (206, 206, 206), -1)

    out_std = preprocess_rgb_for_fastpose(img_ir, mode="standard")
    assert out_std is img_ir

    out_clahe = preprocess_rgb_for_fastpose(img_ir, mode="clahe")
    out_blend = preprocess_rgb_for_fastpose(img_ir, mode="clahe_blend")
    assert out_clahe.shape == img_ir.shape and out_clahe.dtype == np.uint8
    assert out_blend.shape == img_ir.shape and out_blend.dtype == np.uint8

    # Local gradient energy around the washed-out white mouse must increase under CLAHE-blend.
    roi_raw = img_ir[100:140, 210:270, 0].astype(np.float32)
    roi_bld = out_blend[100:140, 210:270, 0].astype(np.float32)
    raw_grad = float(np.abs(np.diff(roi_raw, axis=1)).mean())
    bld_grad = float(np.abs(np.diff(roi_bld, axis=1)).mean())
    assert bld_grad > raw_grad * 1.15
    # Global black-vs-white polarity remains strongly preserved.
    assert float(out_blend[120, 240, 0]) - float(out_blend[120, 80, 0]) > 100.0

    # Color RGB path also works cleanly.
    img_rgb = img_ir.copy()
    img_rgb[:, :, 0] = np.clip(img_rgb[:, :, 0].astype(np.int32) - 10, 0, 255).astype(
        np.uint8
    )
    out_rgb_blend = preprocess_rgb_for_fastpose(img_rgb, mode="clahe_blend")
    assert out_rgb_blend.shape == img_rgb.shape and out_rgb_blend.dtype == np.uint8

    with pytest.raises(ValueError, match="Unsupported preprocess_mode"):
        preprocess_rgb_for_fastpose(img_ir, mode="invalid_mode")

    # normalize_rgb_to_chw changes output when preprocess_mode="clahe_blend".
    t_std = normalize_rgb_to_chw(img_ir, preprocess_mode="standard")
    t_bld = normalize_rgb_to_chw(img_ir, preprocess_mode="clahe_blend")
    assert t_std.shape == t_bld.shape == (3, 240, 320)
    assert not np.allclose(t_std, t_bld)


def test_anisotropic_scale_and_local_contrast_augmentation_preserves_chirality() -> (
    None
):
    img = _render_two_mice_frame((160.0, 120.0), None)
    # Single mouse facing +x: nose=(190,120), left_ear=(170,105), right_ear=(170,135).
    kps = np.array(
        [[[190.0, 120.0, 2.0], [170.0, 105.0, 2.0], [170.0, 135.0, 2.0]]],
        dtype=np.float32,
    )
    cfg = PoseAugmentConfig(
        hflip_prob=0.0,
        vflip_prob=0.0,
        rotation_deg=45.0,
        translate_frac=0.0,
        anisotropic_scale_jitter=0.25,
        local_contrast_prob=1.0,
    )
    # Cross product sign (nose->left_ear x nose->right_ear) must stay strictly positive
    # because positive anisotropic scaling (sx>0, sy>0) + rotation has det > 0.
    rng = np.random.default_rng(123)
    for _ in range(12):
        aug_img, aug_kps = augment_pose_sample(
            img, kps, cfg=cfg, symmetry_pairs=((1, 2),), rng=rng
        )
        assert aug_img.shape == img.shape
        if np.all(aug_kps[0, :, 2] > 0):
            v_l = aug_kps[0, 1, :2] - aug_kps[0, 0, :2]
            v_r = aug_kps[0, 2, :2] - aug_kps[0, 0, :2]
            cross = float(v_l[0] * v_r[1] - v_l[1] * v_r[0])
            assert (
                cross < 0.0
            )  # image y-down: left is -y, right is +y -> cross < 0 preserved

    # adapt_augment_config_for_samples propagates new fields cleanly.
    samples = [
        PoseSample(
            image_path=None,
            frame_index=i,
            keypoints_xyv=kps.copy(),
            image_rgb=img,
        )
        for i in range(12)
    ]
    adapted = adapt_augment_config_for_samples(samples, cfg, symmetry_pairs=((1, 2),))
    assert adapted.anisotropic_scale_jitter == pytest.approx(0.25)
    assert adapted.local_contrast_prob == pytest.approx(1.0)


@pytest.mark.skipif(not _HAS_ONNX_STACK, reason="onnx/onnxruntime not installed")
def test_preprocess_mode_checkpoint_and_onnx_roundtrip_parity(tmp_path: Path) -> None:
    # Legacy dict without preprocess_mode defaults cleanly to "standard".
    legacy_cfg = FastPoseConfig.from_dict(
        {"num_keypoints": 4, "mode": "single", "input_size": [64, 64]}
    )
    assert legacy_cfg.preprocess_mode == "standard"

    schema = PoseSchema(
        version="1.0",
        keypoints=["nose", "neck", "left_hip", "tail_base"],
        edges=[("nose", "neck"), ("neck", "tail_base")],
    )
    samples: List[PoseSample] = []
    for i in range(6):
        cx, cy = 40.0 + 4.0 * i, 48.0
        img = _render_two_mice_frame((cx, cy), None, hw=(96, 128))
        kps = np.array(
            [
                [
                    [cx + 12.0, cy, 2.0],
                    [cx + 4.0, cy, 2.0],
                    [cx - 4.0, cy - 6.0, 2.0],
                    [cx - 12.0, cy, 2.0],
                ]
            ],
            dtype=np.float32,
        )
        samples.append(
            PoseSample(image_path=None, frame_index=i, keypoints_xyv=kps, image_rgb=img)
        )

    res = train_fastpose(
        None,
        tmp_path / "run_clahe",
        config=FastPoseTrainConfig(
            variant="nano",
            backbone="repres",
            pretrained=False,
            mode="single",
            input_size=(64, 64),
            epochs=1,
            batch_size=4,
            device="cpu",
            export_onnx=True,
            preprocess_mode="clahe_blend",
        ),
        pose_schema=schema,
        train_samples=samples[:4],
        val_samples=samples[4:],
    )
    assert res.config.preprocess_mode == "clahe_blend"
    assert res.onnx_path is not None and res.onnx_path.is_file()

    pred_pt = FastPosePredictor(res.best_checkpoint, backend="torch", device="cpu")
    pred_ox = FastPosePredictor(
        res.onnx_path, backend="onnx", device="cpu", ort_provider="cpu"
    )
    assert pred_pt.preprocess_mode == "clahe_blend"
    assert pred_ox.preprocess_mode == "clahe_blend"

    # PyTorch and ONNX must agree closely on the exact same preprocessed test frame.
    test_img = samples[5].image_rgb
    assert test_img is not None
    inst_pt = pred_pt.predict_batch_rgb([test_img])[0]
    inst_ox = pred_ox.predict_batch_rgb([test_img])[0]
    assert len(inst_pt) == len(inst_ox)
    if inst_pt:
        for kn in inst_pt[0].keypoints:
            if kn in inst_ox[0].keypoints:
                assert (
                    abs(inst_pt[0].keypoints[kn].x - inst_ox[0].keypoints[kn].x) < 1.5
                )
                assert (
                    abs(inst_pt[0].keypoints[kn].y - inst_ox[0].keypoints[kn].y) < 1.5
                )

    # Calibration + exclude_heads_only preserve sidecar preprocess_mode.
    q_heads = quantize_fastpose_onnx_int8(
        res.onnx_path,
        tmp_path / "best_minmax_heads.onnx",
        calibration_images_rgb=[
            s.image_rgb for s in samples if s.image_rgb is not None
        ],
        exclude_heads_only=True,
        calibration_method="minmax",
    )
    pred_q = FastPosePredictor(
        q_heads, backend="onnx", device="cpu", ort_provider="cpu"
    )
    assert pred_q.preprocess_mode == "clahe_blend"
    _ = pred_q.predict_batch_rgb([test_img])

    with pytest.raises(ValueError, match="Unsupported calibration_method"):
        quantize_fastpose_onnx_int8(
            res.onnx_path,
            tmp_path / "bad.onnx",
            calibration_images_rgb=[test_img],
            calibration_method="unknown_algo",
        )


# ---------------------------------------------------------------------------
# Milestone C: MobileNetV3-Small Activation-Bounded STE QAT & A8W8 Export
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_ONNX_STACK, reason="onnx/onnxruntime not installed")
def test_fastpose_qat_tames_outlier_activations_and_exports_a8w8(
    tmp_path: Path,
) -> None:
    torch.manual_seed(42)
    cfg = FastPoseConfig(
        num_keypoints=4,
        mode="single",
        variant="nano",
        input_size=(64, 64),
        keypoint_names=("nose", "neck", "hip", "tail"),
        skeleton_edges=((0, 1), (1, 2), (2, 3)),
        backbone="mobilenet_v3_small",
        pretrained=False,
    )
    schema = PoseSchema(
        version="1.0",
        keypoints=list(cfg.keypoint_names),
        edges=[("nose", "neck"), ("neck", "hip"), ("hip", "tail")],
    )
    model = FastPoseNet(cfg).eval()
    # Inject a synthetic extreme stem BN scale outlier (simulating ImageNet MV3 [-91, +96] spike).
    with torch.no_grad():
        for name, mod in model.named_modules():
            if name.startswith("encoder.s2_block") and isinstance(
                mod, torch.nn.BatchNorm2d
            ):
                mod.weight.data[0] = 65.0
                break
    ckpt_p = tmp_path / "mv3_outlier.pt"
    torch.save(
        {
            "format": "annolid_fastpose_v1",
            "config": cfg.to_dict(),
            "schema": schema.to_dict(),
            "model_state": model.state_dict(),
        },
        ckpt_p,
    )

    samples: List[PoseSample] = []
    for i in range(6):
        cx, cy = 32.0 + 2.0 * i, 32.0
        img = _render_two_mice_frame((cx, cy), None, hw=(64, 64))
        kps = np.array(
            [
                [
                    [cx + 10.0, cy, 2.0],
                    [cx + 3.0, cy, 2.0],
                    [cx - 3.0, cy, 2.0],
                    [cx - 10.0, cy, 2.0],
                ]
            ],
            dtype=np.float32,
        )
        samples.append(
            PoseSample(image_path=None, frame_index=i, keypoints_xyv=kps, image_rgb=img)
        )

    qat_res = finetune_fastpose_qat(
        ckpt_p,
        tmp_path / "qat_out",
        train_samples=samples[:4],
        val_samples=samples[4:],
        calibration_images_rgb=[
            s.image_rgb for s in samples if s.image_rgb is not None
        ],
        config=FastPoseQATConfig(
            epochs=3,
            batch_size=4,
            lr=3.0e-3,
            device="cpu",
            seed=42,
            act_clip_bound=6.0,
            act_range_weight=0.2,
            kd_weight=0.1,
            freeze_bn_last_epochs=1,
            exclude_heads_only_onnx=True,
        ),
    )

    assert qat_res.max_hidden_act_before > 15.0
    assert qat_res.max_hidden_act_after < qat_res.max_hidden_act_before
    assert qat_res.best_checkpoint.is_file()
    assert qat_res.fp32_onnx_path is not None and qat_res.fp32_onnx_path.is_file()
    assert (
        qat_res.int8_a8w8_onnx_path is not None
        and qat_res.int8_a8w8_onnx_path.is_file()
    )

    # Exported QAT A8W8 ONNX loads and executes cleanly on CPU.
    pred_a8 = FastPosePredictor(
        qat_res.int8_a8w8_onnx_path, backend="onnx", device="cpu", ort_provider="cpu"
    )
    out = pred_a8.predict_batch_rgb([samples[0].image_rgb])  # type: ignore[list-item]
    assert len(out) == 1


def test_apply_cross_layer_equalization_collapses_stem_spike_in_zero_epochs() -> None:
    torch.manual_seed(7)
    cfg = FastPoseConfig(
        num_keypoints=4,
        mode="single",
        variant="nano",
        input_size=(64, 64),
        keypoint_names=("nose", "neck", "hip", "tail"),
        skeleton_edges=((0, 1), (1, 2), (2, 3)),
        backbone="mobilenet_v3_small",
        pretrained=False,
    )
    model = FastPoseNet(cfg).eval()
    with torch.no_grad():
        for name, mod in model.named_modules():
            if name.startswith("encoder.s2_block") and isinstance(
                mod, torch.nn.BatchNorm2d
            ):
                mod.weight.data[0] = 80.0
                break
    x = torch.randn(4, 3, 64, 64)
    stats = apply_cross_layer_equalization(model, x, target_peak=5.5)
    assert stats["scaled_layers"] >= 1
    assert stats["before_max"] > 40.0
    assert stats["after_max"] < stats["before_max"] * 0.5


@pytest.mark.skipif(not _HAS_ONNX_STACK, reason="onnx/onnxruntime not installed")
def test_fastpose_cli_train_predict_reid_and_quantize_pose_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json
    from annolid.engine.cli import main as cli_main

    # Build tiny 6-frame LabelMe pose dataset + 8-frame test video.
    ds_dir = tmp_path / "ds"
    ds_dir.mkdir(parents=True, exist_ok=True)
    schema = PoseSchema(
        version="1.0",
        keypoints=["nose", "neck", "left_hip", "right_hip", "tail_base"],
        edges=list(_EDGES),
        symmetry_pairs=[("left_hip", "right_hip")],
    )
    schema.save(ds_dir / "pose_schema.json")
    for i in range(6):
        img = _render_two_mice_frame(
            (44.0 + 3.0 * i, 48.0), (88.0 - 2.0 * i, 78.0), hw=(128, 128)
        )
        img_name = f"frame_{i:04d}.png"
        cv2.imwrite(str(ds_dir / img_name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        shapes = []
        for m_idx, (cx, cy) in enumerate(
            [(44.0 + 3.0 * i, 48.0), (88.0 - 2.0 * i, 78.0)], start=1
        ):
            inst = _make_mouse_inst(cx, cy, name=f"mouse_{m_idx}", track_id=m_idx)
            for kn, pt in inst.keypoints.items():
                shapes.append(
                    {
                        "label": f"mouse_{m_idx}_{kn}",
                        "points": [[float(pt.x), float(pt.y)]],
                        "group_id": m_idx,
                        "shape_type": "point",
                        "flags": {"kp_visible": True},
                    }
                )
        (ds_dir / f"frame_{i:04d}.json").write_text(
            json.dumps(
                {
                    "version": "5.0.0",
                    "flags": {},
                    "shapes": shapes,
                    "imagePath": img_name,
                    "imageData": None,
                    "imageHeight": 128,
                    "imageWidth": 128,
                }
            ),
            encoding="utf-8",
        )

    # 1. CLI train fast_pose with --preprocess-mode clahe_blend + curled-posture aug flags.
    run_dir = tmp_path / "run_cli"
    rc = cli_main(
        [
            "train",
            "fast_pose",
            "--data",
            str(ds_dir),
            "--output",
            str(run_dir),
            "--backbone",
            "repres",
            "--variant",
            "nano",
            "--input-size",
            "64",
            "--epochs",
            "1",
            "--batch",
            "4",
            "--device",
            "cpu",
            "--preprocess-mode",
            "clahe_blend",
            "--anisotropic-scale-jitter",
            "0.15",
            "--local-contrast-prob",
            "0.25",
            "--json",
        ]
    )
    assert rc == 0
    tr_out = json.loads(capsys.readouterr().out)
    assert tr_out["config"]["preprocess_mode"] == "clahe_blend"
    ckpt_p = Path(tr_out["best_checkpoint"])
    onnx_p = Path(tr_out["onnx_path"])
    assert ckpt_p.is_file() and onnx_p.is_file()

    # 2. CLI quantize-pose (static PTQ + exclude-heads-only).
    q_onnx = tmp_path / "best_int8_cli.onnx"
    rc = cli_main(
        [
            "quantize-pose",
            str(onnx_p),
            "--calib-data",
            str(ds_dir),
            "--output",
            str(q_onnx),
            "--exclude-heads-only",
            "--calibration-method",
            "minmax",
            "--json",
        ]
    )
    assert rc == 0
    q_out = json.loads(capsys.readouterr().out)
    assert q_out["mode"] == "ptq"
    assert Path(q_out["quantized_onnx"]).is_file()

    # 3. CLI quantize-pose (CLE + 1-epoch STE QAT from .pt).
    qat_dir = tmp_path / "qat_cli"
    rc = cli_main(
        [
            "quantize-pose",
            str(ckpt_p),
            "--data",
            str(ds_dir),
            "--output",
            str(qat_dir),
            "--qat-epochs",
            "1",
            "--batch-size",
            "4",
            "--device",
            "cpu",
            "--json",
        ]
    )
    assert rc == 0
    qat_out = json.loads(capsys.readouterr().out)
    assert qat_out["mode"] == "cle_qat"
    assert Path(qat_out["int8_a8w8_onnx_path"]).is_file()

    # 4. CLI predict fast_pose on a short video with --temporal-smooth --appearance-reid --max-animals 2.
    vid_p = tmp_path / "clip.mp4"
    vw = cv2.VideoWriter(str(vid_p), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (128, 128))
    for i in range(6):
        img = _render_two_mice_frame(
            (44.0 + 3.0 * i, 48.0), (88.0 - 2.0 * i, 78.0), hw=(128, 128)
        )
        vw.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    vw.release()
    pred_dir = tmp_path / "preds_cli"
    rc = cli_main(
        [
            "predict",
            "fast_pose",
            "--weights",
            str(q_onnx),
            "--input",
            str(vid_p),
            "--out",
            str(pred_dir),
            "--backend",
            "onnx",
            "--device",
            "cpu",
            "--temporal-smooth",
            "--appearance-reid",
            "--max-animals",
            "2",
            "--json",
        ]
    )
    assert rc == 0
    pr_out = json.loads(capsys.readouterr().out)
    assert pr_out["appearance_reid"] is True
    assert pr_out["max_animals"] == 2
    assert pr_out["frames_processed"] == 6
