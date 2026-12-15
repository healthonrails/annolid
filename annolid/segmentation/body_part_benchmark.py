"""Publication-grade body-part segmentation benchmark suite.

Compares zero-shot 3D Mouse Atlas registration (``ANTs SyN+``), compact
atlas-warping neural networks (``MousePartMorphNet v2``, PyTorch & pure ONNX
Runtime), hybrid registration+network fusion, and standard supervised
body-part segmentation training (ROI U-Net trained from scratch at matched
and higher capacity, plus 1-frame seeded prototype propagation) across:

1. **Multi-Scenario Independent 3D Benchmark** (e.g. Annolid's 9-scenario
   Three.js murine benchmark with pixel-exact 3D mesh ground truth).
2. **Label-Efficiency Scaling** ($N \\in \\{0, 5, 10, 25, 50, 200, \\dots\\}$ labeled
   instances with strict clip/scenario-disjoint train/val splits).
3. **Out-of-Distribution (OOD) Domain Shift** (trained on top-down daylight,
   tested zero-shot on IR night, ventral glass, curled grooming, oblique
   rearing, wire-bar occlusion, and same-strain C57 huddling).
4. **Downstream 7-Keypoint Pose Decoding & Topological Guarantees**
   (normalized pose MAE/p50/PCK, containment/overlap violations, head-tail
   polarity accuracy, and diffeomorphic Jacobian folding rate).
5. **Component Ablations & Accuracy-Speed-Size Pareto Frontier**.

Provides bootstrap 95% confidence intervals, paired Wilcoxon signed-rank tests
with Holm-Bonferroni correction, exact McNemar tests, Markdown/LaTeX tables,
and camera-ready vector PDF + 300-DPI PNG publication figures.

All ``torch``, ``scipy``, and ``matplotlib`` imports are deferred so lean
``annolid[gui]`` installs remain completely unaffected.
"""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from annolid.segmentation.ants_registration import (
    ANTsMouseAtlasRegistrar,
    ANTsRegistrationConfig,
    _build_square_mapping,
    _crop_mask_to_square_area_preserving,
    _crop_to_square,
    _fill_uncovered_work_probs,
    _square_to_crop,
    render_deformation_grid_rgb,
)
from annolid.segmentation.body_parts import (
    BodyPartSegmentationConfig,
    InstanceBodyPartSegmenter,
)
from annolid.segmentation.body_parts_geometry import (
    _InstanceCrop,
    _prepare_instance_crop,
)
from annolid.segmentation.mouse_3d_atlas import (
    MOUSE_PART_COLORS_RGB,
)
from annolid.utils.atomic_io import atomic_write_json

from annolid.segmentation.body_part_benchmark_metrics import (
    COARSE3_FG_PARTS,
    IN_DOMAIN_SCENARIOS,
    OOD_SCENARIOS,
    SEMANTIC_FG_PARTS,
    BodyPartEvalSample,
    InstanceEvalRecord,
    MethodBenchmarkSummary,
    bootstrap_ci,
    compute_binary_j_and_f,
    compute_failure_detection_auroc,
    compute_foreground_entropy_uncertainty,
    compute_pairwise_significance,
    compute_selective_miou_curve,
    evaluate_method_on_samples,
    evaluate_single_instance_prediction,
    fuse_body_part_posteriors_bayesian,
    generate_synthetic_benchmark_samples,
    holm_bonferroni_adjust,
    load_dataset_v3_bodypart_crops,
    load_threejs_two_mice_eval_suite,
    mcnemar_exact_p,
    normalize_camera_view_hint,
    paired_wilcoxon_p,
    semantic5_to_coarse3,
    summarize_instance_records,
)
from annolid.segmentation.body_part_benchmark_plots import (
    format_benchmark_latex_tables,
    format_benchmark_markdown_tables,
    generate_publication_figures,
    render_semantic_map_overlay,
    write_body_part_benchmark_artifacts,
)

# ---------------------------------------------------------------------------
# Standard Supervised Body-Part Segmentation Baseline (ROI U-Net from Scratch)
# ---------------------------------------------------------------------------


def _build_supervised_roi_unet(
    in_channels: int = 4,
    num_classes: int = 6,
    channels: Tuple[int, int, int, int] = (24, 48, 96, 160),
) -> Any:
    """Standard supervised ROI body-part segmentation U-Net (RGB + mask -> part logits).

    Represents conventional supervised body-part segmentation training from scratch
    without any 3D anatomical atlas prior, canonical pose alignment, or SVF warping.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def _gn(c: int) -> nn.GroupNorm:
        for g in (8, 4, 2, 1):
            if c % g == 0:
                return nn.GroupNorm(g, c)
        return nn.GroupNorm(1, c)

    class _ConvBlock(nn.Module):
        def __init__(self, ci: int, co: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(ci, co, kernel_size=3, padding=1, bias=False),
                _gn(co),
                nn.SiLU(inplace=True),
                nn.Conv2d(co, co, kernel_size=3, padding=1, bias=False),
                _gn(co),
                nn.SiLU(inplace=True),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    class _SupervisedROIUNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            c1, c2, c3, c4 = channels
            self.e1 = _ConvBlock(in_channels, c1)
            self.e2 = _ConvBlock(c1, c2)
            self.e3 = _ConvBlock(c2, c3)
            self.bot = _ConvBlock(c3, c4)
            self.d3 = _ConvBlock(c4 + c3, c3)
            self.d2 = _ConvBlock(c3 + c2, c2)
            self.d1 = _ConvBlock(c2 + c1, c1)
            self.head = nn.Conv2d(c1, num_classes, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            s1 = self.e1(x)
            s2 = self.e2(F.max_pool2d(s1, 2))
            s3 = self.e3(F.max_pool2d(s2, 2))
            b = self.bot(F.max_pool2d(s3, 2))
            u3 = self.d3(
                torch.cat(
                    [
                        F.interpolate(
                            b, size=s3.shape[-2:], mode="bilinear", align_corners=False
                        ),
                        s3,
                    ],
                    dim=1,
                )
            )
            u2 = self.d2(
                torch.cat(
                    [
                        F.interpolate(
                            u3, size=s2.shape[-2:], mode="bilinear", align_corners=False
                        ),
                        s2,
                    ],
                    dim=1,
                )
            )
            u1 = self.d1(
                torch.cat(
                    [
                        F.interpolate(
                            u2, size=s1.shape[-2:], mode="bilinear", align_corners=False
                        ),
                        s1,
                    ],
                    dim=1,
                )
            )
            return self.head(u1)

    return _SupervisedROIUNet()


class SupervisedROIUNetPredictor:
    """Inference wrapper for a trained standard supervised ROI U-Net baseline."""

    def __init__(
        self,
        model: Any,
        *,
        input_size: int = 96,
        device: str = "cpu",
        train_seconds: float = 0.0,
        num_parameters: int = 0,
        model_size_kb: float = 0.0,
    ) -> None:
        self.model = model
        self.input_size = int(input_size)
        self.device = str(device)
        self.train_seconds = float(train_seconds)
        self.num_parameters = int(num_parameters)
        self.model_size_kb = float(model_size_kb)

    def predict_probs(self, rgb: np.ndarray, inst_mask: np.ndarray) -> np.ndarray:
        """Predict 5-class semantic probabilities ``(5, H, W)`` clamped to ``inst_mask``."""
        import torch
        import torch.nn.functional as F

        S = self.input_size
        mask_b = np.asarray(inst_mask, dtype=bool)
        H, W = mask_b.shape
        mapping = _build_square_mapping(mask_b, square_size=S, pad_ratio=0.22)
        sq_m = _crop_mask_to_square_area_preserving(mask_b, mapping, threshold=0.15)
        sq_rgb = (
            _crop_to_square(
                rgb, mapping, interpolation=cv2.INTER_LINEAR, border_value=0
            ).astype(np.float32)
            / 255.0
        )

        x_np = np.concatenate(
            [sq_rgb.transpose(2, 0, 1), sq_m.astype(np.float32)[None, :, :]], axis=0
        ).astype(np.float32)
        x_t = torch.from_numpy(x_np[None, ...]).to(self.device)
        with torch.inference_mode():
            logits = self.model(x_t)
            probs = F.softmax(logits, dim=1)[0].detach().cpu().numpy()

        fg_sq = probs[1:]  # (5, S, S)
        out = np.zeros((fg_sq.shape[0], H, W), dtype=np.float32)
        for k in range(fg_sq.shape[0]):
            out[k] = _square_to_crop(
                fg_sq[k], mapping, interpolation=cv2.INTER_LINEAR, border_value=0.0
            )
        return _fill_uncovered_work_probs(out, mask_b)


def train_supervised_roi_unet_baseline(
    train_samples: Sequence[BodyPartEvalSample],
    *,
    val_samples: Optional[Sequence[BodyPartEvalSample]] = None,
    input_size: int = 96,
    channels: Tuple[int, int, int, int] = (24, 48, 96, 160),
    epochs: int = 24,
    batch_size: int = 16,
    learning_rate: float = 2.0e-3,
    device: Optional[str] = None,
    seed: int = 42,
    use_domain_aug: bool = False,
    select_best_on_val: bool = True,
) -> SupervisedROIUNetPredictor:
    """Train a standard supervised ROI U-Net body-part segmentation model from scratch."""
    import torch
    import torch.nn.functional as F

    from annolid.segmentation.mouse_part_network import resolve_morph_device
    from annolid.segmentation.mouse_part_network_training import (
        _augment_photometric_domain,
    )

    t0 = time.perf_counter()
    dev = resolve_morph_device(device)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    rng = np.random.default_rng(int(seed))

    S = int(input_size)
    copies = max(1, min(14, int(math.ceil(64.0 / max(1, len(train_samples))))))

    def _pack_sample(
        s: BodyPartEvalSample, *, augment: bool
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        mapping = _build_square_mapping(s.inst_mask, square_size=S, pad_ratio=0.22)
        sq_m = _crop_mask_to_square_area_preserving(
            s.inst_mask, mapping, threshold=0.15
        )
        sq_p = _crop_to_square(
            s.gt_semantic.astype(np.uint8),
            mapping,
            interpolation=cv2.INTER_NEAREST,
            border_value=0,
        ).astype(np.uint8)
        sq_p[~sq_m] = 0
        added_sp = sq_m & (sq_p == 0)
        if np.any(added_sp) and np.any(sq_p > 0):
            inv_sp = (sq_p == 0).astype(np.uint8)
            _d, near_sp = cv2.distanceTransformWithLabels(
                inv_sp, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
            )
            pys, pxs = np.nonzero(inv_sp == 0)
            if pys.size > 0:
                idx_sp = np.clip(near_sp[added_sp] - 1, 0, pys.size - 1)
                sq_p[added_sp] = sq_p[pys[idx_sp], pxs[idx_sp]]
        sq_rgb = _crop_to_square(
            s.rgb, mapping, interpolation=cv2.INTER_LINEAR, border_value=0
        ).astype(np.uint8)

        if augment:
            ang = float(rng.uniform(-180.0, 180.0))
            ctr = (0.5 * (S - 1), 0.5 * (S - 1))
            mat = cv2.getRotationMatrix2D(ctr, ang, float(rng.uniform(0.88, 1.12)))
            sq_m = (
                cv2.warpAffine(
                    sq_m.astype(np.uint8),
                    mat,
                    (S, S),
                    flags=cv2.INTER_NEAREST,
                    borderValue=0,
                )
                > 0
            )
            sq_p = cv2.warpAffine(
                sq_p, mat, (S, S), flags=cv2.INTER_NEAREST, borderValue=0
            )
            sq_rgb = cv2.warpAffine(
                sq_rgb, mat, (S, S), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0)
            )
            if float(rng.random()) < 0.5:
                sq_m = np.fliplr(sq_m).copy()
                sq_p = np.fliplr(sq_p).copy()
                sq_rgb = np.fliplr(sq_rgb).copy()
            if use_domain_aug:
                sq_rgb = _augment_photometric_domain(sq_rgb, rng)
            else:
                alpha = float(rng.uniform(0.90, 1.10))
                sq_rgb = np.clip(sq_rgb.astype(np.float32) * alpha, 0, 255).astype(
                    np.uint8
                )

        sq_p = np.where(sq_m, sq_p, 0).astype(np.int64)
        x = np.concatenate(
            [
                sq_rgb.astype(np.float32).transpose(2, 0, 1) / 255.0,
                sq_m.astype(np.float32)[None, :, :],
            ],
            axis=0,
        ).astype(np.float32)
        return x, sq_p, sq_m.astype(np.float32)

    tx, ty, tm = [], [], []
    for s in train_samples:
        for r_i in range(copies):
            x, y, m = _pack_sample(s, augment=(r_i > 0 or copies == 1))
            tx.append(x)
            ty.append(y)
            tm.append(m)

    vsrc = val_samples if val_samples else train_samples
    vx, vy, vm = [], [], []
    for s in vsrc:
        x, y, m = _pack_sample(s, augment=False)
        vx.append(x)
        vy.append(y)
        vm.append(m)

    tx_t = torch.from_numpy(np.stack(tx))
    ty_t = torch.from_numpy(np.stack(ty))
    tm_t = torch.from_numpy(np.stack(tm))
    vx_t = torch.from_numpy(np.stack(vx))
    vy_t = torch.from_numpy(np.stack(vy))
    vm_t = torch.from_numpy(np.stack(vm))

    model = _build_supervised_roi_unet(
        in_channels=4, num_classes=6, channels=channels
    ).to(dev)
    n_params = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(
        model.parameters(), lr=float(learning_rate), weight_decay=1e-4
    )
    ep_tot = max(1, int(epochs))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=ep_tot, eta_min=float(learning_rate) * 0.05
    )
    cls_w = torch.tensor(
        [0.35, 1.35, 2.80, 2.90, 1.00, 2.30], device=dev, dtype=torch.float32
    )
    bs = max(2, min(int(batch_size), tx_t.shape[0]))
    best_dice = -1.0
    best_sd: Optional[Dict[str, Any]] = None

    for _ep in range(ep_tot):
        model.train()
        perm = torch.randperm(tx_t.shape[0])
        for st in range(0, tx_t.shape[0], bs):
            ib = perm[st : st + bs]
            xb, yb, mb = tx_t[ib].to(dev), ty_t[ib].to(dev), tm_t[ib].to(dev)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss_ce = F.cross_entropy(logits, yb, weight=cls_w)
            probs = F.softmax(logits, dim=1)
            oh = F.one_hot(yb.clamp(0, 5), 6).permute(0, 3, 1, 2).float()
            fg_p = probs[:, 1:] * mb.unsqueeze(1)
            fg_t = oh[:, 1:] * mb.unsqueeze(1)
            inter = (fg_p * fg_t).sum(dim=(0, 2, 3))
            denom = fg_p.sum(dim=(0, 2, 3)) + fg_t.sum(dim=(0, 2, 3))
            loss_dice = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()
            loss = loss_ce + 1.15 * loss_dice
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.inference_mode():
            v_dices = []
            for st in range(0, vx_t.shape[0], bs):
                xb = vx_t[st : st + bs].to(dev)
                yb = vy_t[st : st + bs].to(dev)
                mb = vm_t[st : st + bs].to(dev)
                probs = F.softmax(model(xb), dim=1)
                oh = F.one_hot(yb.clamp(0, 5), 6).permute(0, 3, 1, 2).float()
                fg_p = probs[:, 1:] * mb.unsqueeze(1)
                fg_t = oh[:, 1:] * mb.unsqueeze(1)
                inter = (fg_p * fg_t).sum(dim=(0, 2, 3))
                denom = fg_p.sum(dim=(0, 2, 3)) + fg_t.sum(dim=(0, 2, 3))
                v_dices.append(
                    float(((2.0 * inter + 1.0) / (denom + 1.0)).mean().item())
                )
            vd = float(np.mean(v_dices)) if v_dices else 0.0
            if vd > best_dice:
                best_dice = vd
                best_sd = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }

    if best_sd is not None and bool(select_best_on_val):
        model.load_state_dict(best_sd, strict=True)
    model.eval()
    return SupervisedROIUNetPredictor(
        model,
        input_size=S,
        device=dev,
        train_seconds=time.perf_counter() - t0,
        num_parameters=n_params,
        model_size_kb=round((n_params * 2.0) / 1024.0, 2),
    )


# ---------------------------------------------------------------------------
# Prediction Adapters for All Benchmarked Methods
# ---------------------------------------------------------------------------


def make_ants_syn_predictor(
    *,
    use_camera_view_hint: bool = True,
    work_size: int = 80,
    syn_iterations: Tuple[int, int] = (14, 10),
    enable_syn: bool = True,
    bridge_occluded_islands: bool = True,
    enable_rgb_syn: bool = True,
    refine_anatomy_topology: bool = True,
    use_velocity: bool = True,
) -> Tuple[
    Callable[[BodyPartEvalSample], Tuple[np.ndarray, float]], Callable[[], None]
]:
    """Build stateful ``(predict_fn, reset_fn)`` for ANTs 3D-Atlas SyN / ablations."""
    reg_by_view: Dict[str, ANTsMouseAtlasRegistrar] = {}

    def _get_reg(view: str) -> ANTsMouseAtlasRegistrar:
        v = view if use_camera_view_hint else "auto"
        if v not in reg_by_view:
            reg_by_view[v] = ANTsMouseAtlasRegistrar(
                ANTsRegistrationConfig(
                    camera_view=v,
                    granularity="semantic",
                    work_size=work_size,
                    syn_iterations=syn_iterations,
                    enable_syn=enable_syn,
                    bridge_occluded_islands=bridge_occluded_islands,
                    enable_rgb_syn=enable_rgb_syn,
                    refine_anatomy_topology=refine_anatomy_topology,
                )
            )
        return reg_by_view[v]

    def _reset() -> None:
        for reg in reg_by_view.values():
            reg.reset_temporal_state()

    def _predict(sample: BodyPartEvalSample) -> Tuple[np.ndarray, float]:
        reg = _get_reg(sample.camera_view)
        out = reg.register_instance(
            sample.rgb,
            sample.inst_mask,
            instance_label=sample.instance_id,
            velocity_xy=sample.velocity_xy if use_velocity else None,
        )
        H, W = sample.inst_mask.shape
        if out is None:
            return np.zeros((H, W), dtype=np.uint8), 0.0
        crop, res = out
        cx0, cy0, cx1, cy1 = crop.crop_bbox
        ch, cw = cy1 - cy0, cx1 - cx0
        probs = np.stack(
            [
                cv2.resize(
                    res.work_part_probs[k], (cw, ch), interpolation=cv2.INTER_LINEAR
                )
                for k in range(res.work_part_probs.shape[0])
            ],
            axis=0,
        )
        pred_full = np.zeros((H, W), dtype=np.uint8)
        pred_full[cy0:cy1, cx0:cx1] = np.where(
            crop.crop_mask, np.argmax(probs, axis=0) + 1, 0
        ).astype(np.uint8)
        unc = compute_foreground_entropy_uncertainty(
            res.work_part_probs, crop.work_mask
        )
        unc = float(
            np.clip(0.55 * unc + 0.45 * (1.0 - float(res.metrics.dice_final)), 0.0, 1.0)
        )
        return pred_full, float(res.metrics.folded_pixel_ratio), unc

    return _predict, _reset


def make_morph_net_predictor(
    predictor: Any,
    *,
    use_velocity: bool = True,
    use_camera_view_hint: bool = True,
) -> Tuple[
    Callable[[BodyPartEvalSample], Tuple[np.ndarray, float, float]], Callable[[], None]
]:
    """Build stateful ``(predict_fn, reset_fn)`` for a PyTorch or ONNX MorphNet."""

    def _reset() -> None:
        predictor.reset_temporal_state()

    def _predict(sample: BodyPartEvalSample) -> Tuple[np.ndarray, float, float]:
        out = predictor.predict_instance(
            sample.rgb,
            sample.inst_mask,
            instance_label=sample.instance_id,
            velocity_xy=sample.velocity_xy if use_velocity else None,
            camera_view=sample.camera_view if use_camera_view_hint else None,
        )
        H, W = sample.inst_mask.shape
        if out is None:
            return np.zeros((H, W), dtype=np.uint8), 0.0, 0.0
        crop, res = out
        cx0, cy0, cx1, cy1 = crop.crop_bbox
        ch, cw = cy1 - cy0, cx1 - cx0
        probs = np.stack(
            [
                cv2.resize(
                    res.work_part_probs[k], (cw, ch), interpolation=cv2.INTER_LINEAR
                )
                for k in range(res.work_part_probs.shape[0])
            ],
            axis=0,
        )
        pred_full = np.zeros((H, W), dtype=np.uint8)
        pred_full[cy0:cy1, cx0:cx1] = np.where(
            crop.crop_mask, np.argmax(probs, axis=0) + 1, 0
        ).astype(np.uint8)
        unc = compute_foreground_entropy_uncertainty(
            res.work_part_probs, crop.work_mask
        )
        return pred_full, float(res.metrics.folded_pixel_ratio), unc

    return _predict, _reset


def make_hybrid_predictor(
    morph_predictor: Any,
    *,
    work_size: int = 80,
    syn_iterations: Tuple[int, int] = (14, 10),
    nn_weight: float = 0.55,
    fusion_mode: str = "bayesian_entropy",
) -> Tuple[
    Callable[[BodyPartEvalSample], Tuple[np.ndarray, float, float]], Callable[[], None]
]:
    """Fuse ``MousePartMorphNet`` and ``ANTs SyN+`` posteriors (Bayesian entropy or linear)."""
    reg_by_view: Dict[str, ANTsMouseAtlasRegistrar] = {}

    def _get_reg(view: str) -> ANTsMouseAtlasRegistrar:
        if view not in reg_by_view:
            reg_by_view[view] = ANTsMouseAtlasRegistrar(
                ANTsRegistrationConfig(
                    camera_view=view,
                    granularity="semantic",
                    work_size=work_size,
                    syn_iterations=syn_iterations,
                )
            )
        return reg_by_view[view]

    def _reset() -> None:
        morph_predictor.reset_temporal_state()
        for r in reg_by_view.values():
            r.reset_temporal_state()

    def _predict(sample: BodyPartEvalSample) -> Tuple[np.ndarray, float, float]:
        crop: Optional[_InstanceCrop] = _prepare_instance_crop(
            sample.rgb,
            sample.inst_mask,
            crop_size=224,
            padding_ratio=0.12,
        )
        H, W = sample.inst_mask.shape
        if crop is None:
            return np.zeros((H, W), dtype=np.uint8), 0.0, 0.0
        vel_work = (
            (
                float(sample.velocity_xy[0]) * crop.scale_x,
                float(sample.velocity_xy[1]) * crop.scale_y,
            )
            if sample.velocity_xy is not None
            else None
        )
        reg = _get_reg(sample.camera_view)
        syn_res = reg.register_crop(
            crop, instance_label=sample.instance_id, velocity_xy=vel_work
        )
        nn_res = morph_predictor.predict_crop(
            crop,
            instance_label=sample.instance_id,
            velocity_xy=vel_work,
            camera_view=sample.camera_view,
        )
        fmode = str(fusion_mode).strip().lower()
        if fmode in {"bayesian_entropy", "bayesian_moe"}:
            fused, unc = fuse_body_part_posteriors_bayesian(
                nn_res.work_part_probs,
                syn_res.work_part_probs,
                crop.work_mask,
                pool_mode="moe",
            )
        elif fmode == "bayesian_log_opinion":
            fused, unc = fuse_body_part_posteriors_bayesian(
                nn_res.work_part_probs,
                syn_res.work_part_probs,
                crop.work_mask,
                beta=1.25,
                pool_mode="log_opinion",
            )
        else:
            fused = (
                float(nn_weight) * nn_res.work_part_probs
                + (1.0 - float(nn_weight)) * syn_res.work_part_probs
            ).astype(np.float32)
            unc = compute_foreground_entropy_uncertainty(fused, crop.work_mask)
        cx0, cy0, cx1, cy1 = crop.crop_bbox
        ch, cw = cy1 - cy0, cx1 - cx0
        probs = np.stack(
            [
                cv2.resize(fused[k], (cw, ch), interpolation=cv2.INTER_LINEAR)
                for k in range(fused.shape[0])
            ],
            axis=0,
        )
        pred_full = np.zeros((H, W), dtype=np.uint8)
        pred_full[cy0:cy1, cx0:cx1] = np.where(
            crop.crop_mask, np.argmax(probs, axis=0) + 1, 0
        ).astype(np.uint8)
        comb_fold = max(
            float(syn_res.metrics.folded_pixel_ratio),
            float(nn_res.metrics.folded_pixel_ratio),
        )
        return pred_full, comb_fold, unc

    return _predict, _reset


def make_unsupervised_baseline_predictor() -> Tuple[
    Callable[[BodyPartEvalSample], Tuple[np.ndarray, float]], Callable[[], None]
]:
    """Existing Annolid unsupervised PCA/geodesic 3-part baseline (mapped to semantic IDs)."""
    seg = InstanceBodyPartSegmenter(
        BodyPartSegmentationConfig(
            mode="unsupervised",
            feature_backend="fast",
            num_parts=3,
            part_names=("head", "torso", "tail"),
            partition_full_instance=True,
        )
    )
    name_to_sem = {"head": 1, "torso": 4, "tail": 5}

    def _reset() -> None:
        seg.reset_temporal_state()

    def _predict(sample: BodyPartEvalSample) -> Tuple[np.ndarray, float]:
        preds = seg.segment_instance(sample.rgb, sample.instance_id, sample.inst_mask)
        H, W = sample.inst_mask.shape
        out = np.zeros((H, W), dtype=np.uint8)
        for pname, pr in preds.items():
            sid = name_to_sem.get(str(pname).lower(), 4)
            out[pr.to_full_mask(H, W)] = sid
        return out, 0.0

    return _predict, _reset


def make_seeded_1frame_predictor(
    samples: Sequence[BodyPartEvalSample],
) -> Tuple[
    Callable[[BodyPartEvalSample], Tuple[np.ndarray, float]], Callable[[], None]
]:
    """Annolid 1-frame seeded prototype propagation (1 labeled frame per scenario)."""
    # Index the earliest frame per scenario as the manual seed frame
    seed_by_sc_inst: Dict[Tuple[str, str], BodyPartEvalSample] = {}
    for s in samples:
        key = (s.scenario, s.instance_id)
        if key not in seed_by_sc_inst:
            seed_by_sc_inst[key] = s

    seg_by_sc: Dict[str, InstanceBodyPartSegmenter] = {}

    def _get_seg(sc: str) -> InstanceBodyPartSegmenter:
        if sc not in seg_by_sc:
            seg = InstanceBodyPartSegmenter(
                BodyPartSegmentationConfig(
                    mode="seeded",
                    feature_backend="fast",
                    partition_full_instance=True,
                    share_seed_across_instances=True,
                )
            )
            # Fit the first frame's instances as seeds
            for (s_sc, inst_id), seed_s in seed_by_sc_inst.items():
                if s_sc != sc:
                    continue
                seed_parts = {
                    pname: (seed_s.gt_semantic == idx)
                    for idx, pname in enumerate(SEMANTIC_FG_PARTS, start=1)
                    if np.any(seed_s.gt_semantic == idx)
                }
                if seed_parts:
                    seg.fit_seed_frame(
                        seed_s.rgb, {inst_id: seed_s.inst_mask}, {inst_id: seed_parts}
                    )
            seg_by_sc[sc] = seg
        return seg_by_sc[sc]

    name_to_sem = {nm: idx for idx, nm in enumerate(SEMANTIC_FG_PARTS, start=1)}

    def _reset() -> None:
        pass

    def _predict(sample: BodyPartEvalSample) -> Tuple[np.ndarray, float]:
        seg = _get_seg(sample.scenario)
        preds = seg.segment_instance(sample.rgb, sample.instance_id, sample.inst_mask)
        H, W = sample.inst_mask.shape
        out = np.zeros((H, W), dtype=np.uint8)
        for pname, pr in preds.items():
            sid = name_to_sem.get(str(pname).lower())
            if sid is not None:
                out[pr.to_full_mask(H, W)] = sid
        return out, 0.0

    return _predict, _reset


def _ood_summary_row(
    summary: MethodBenchmarkSummary,
    short_name: str,
) -> Dict[str, Any]:
    in_vals = [
        summary.per_scenario_sem5[sc]
        for sc in IN_DOMAIN_SCENARIOS
        if sc in summary.per_scenario_sem5
    ]
    ood_vals = [
        summary.per_scenario_sem5[sc]
        for sc in OOD_SCENARIOS
        if sc in summary.per_scenario_sem5
    ]
    return {
        "method_id": summary.method_id,
        "display_name": summary.display_name,
        "short_name": short_name,
        "in_domain_sem5": round(float(np.mean(in_vals)) if in_vals else 0.0, 4),
        "ood_macro_sem5": round(float(np.mean(ood_vals)) if ood_vals else 0.0, 4),
        "per_scenario_sem5": {
            k: round(float(v), 4) for k, v in summary.per_scenario_sem5.items()
        },
    }


def _make_unet_eval_predictor(
    model: SupervisedROIUNetPredictor,
) -> Callable[[BodyPartEvalSample], Tuple[np.ndarray, float, float]]:
    def _predict(sample: BodyPartEvalSample) -> Tuple[np.ndarray, float, float]:
        pr = model.predict_probs(sample.rgb, sample.inst_mask)
        unc = compute_foreground_entropy_uncertainty(pr, sample.inst_mask)
        return (
            np.where(sample.inst_mask, np.argmax(pr, axis=0) + 1, 0).astype(np.uint8),
            0.0,
            unc,
        )

    return _predict


def _load_benchmark_datasets(
    *,
    threejs_dir: Optional[str | Path],
    train_dataset_dir: Optional[str | Path],
    seed: int,
    quick: bool,
) -> Tuple[
    List[BodyPartEvalSample],
    str,
    List[BodyPartEvalSample],
    List[BodyPartEvalSample],
]:
    threejs_p = Path(threejs_dir).expanduser().resolve() if threejs_dir else None
    if threejs_p is not None and threejs_p.is_dir():
        frame_step = 3 if quick else 1
        eval_samples = load_threejs_two_mice_eval_suite(
            threejs_p, frame_step=frame_step
        )
        eval_summary = (
            f"Three.js 9-scenario 3D mesh benchmark ({len(eval_samples)} instances, "
            f"frame_step={frame_step})"
        )
    else:
        eval_samples = generate_synthetic_benchmark_samples(
            num_per_scenario=4 if quick else 8, seed=seed
        )
        eval_summary = f"Synthetic cross-view fallback ({len(eval_samples)} instances)"

    train_p = (
        Path(train_dataset_dir).expanduser().resolve() if train_dataset_dir else None
    )
    if train_p is not None and train_p.is_dir():
        max_tr = 60 if quick else 240
        max_va = 24 if quick else 96
        train_pool = load_dataset_v3_bodypart_crops(
            train_p, split="train", max_samples=max_tr, seed=seed
        )
        indomain_val_pool = load_dataset_v3_bodypart_crops(
            train_p, split="val", max_samples=max_va, seed=seed + 1
        )
    else:
        train_pool = generate_synthetic_benchmark_samples(
            num_per_scenario=10 if quick else 16, seed=seed + 100
        )
        indomain_val_pool = generate_synthetic_benchmark_samples(
            num_per_scenario=4 if quick else 8, seed=seed + 200
        )

    return eval_samples, eval_summary, train_pool, indomain_val_pool


def _run_exp1_zero_shot_and_ablations(
    eval_samples: Sequence[BodyPartEvalSample],
    *,
    log_fn: Callable[[str], None],
) -> Dict[str, Any]:
    log_fn("[Exp 1/5] Running zero-shot anatomical methods & ANTs SyN+ ablations...")
    pred_unsup, rst_unsup = make_unsupervised_baseline_predictor()
    res_unsup = evaluate_method_on_samples(
        eval_samples,
        pred_unsup,
        method_id="unsupervised_pca",
        display_name="Unsupervised PCA/Geodesic (0-shot)",
        family="zero_shot_reg",
        backend="numpy_cv2",
        reset_between_scenarios=rst_unsup,
    )

    pred_rigid, rst_rigid = make_ants_syn_predictor(
        enable_syn=False,
        bridge_occluded_islands=False,
        enable_rgb_syn=False,
        refine_anatomy_topology=False,
        use_velocity=False,
    )
    res_rigid = evaluate_method_on_samples(
        eval_samples,
        pred_rigid,
        method_id="ants_rigid_only",
        display_name="ANTs 3D-Atlas Rigid Only (no SyN)",
        family="ablation",
        backend="numpy_cv2",
        reset_between_scenarios=rst_rigid,
    )

    pred_syn_v1, rst_syn_v1 = make_ants_syn_predictor(
        enable_syn=True,
        bridge_occluded_islands=False,
        enable_rgb_syn=False,
        refine_anatomy_topology=False,
        use_velocity=False,
    )
    res_syn_v1 = evaluate_method_on_samples(
        eval_samples,
        pred_syn_v1,
        method_id="ants_syn_v1",
        display_name="ANTs 3D-Atlas SyN (Mask+SDF only)",
        family="ablation",
        backend="numpy_cv2",
        reset_between_scenarios=rst_syn_v1,
    )

    pred_syn_bridge, rst_syn_bridge = make_ants_syn_predictor(
        enable_syn=True,
        bridge_occluded_islands=True,
        enable_rgb_syn=False,
        refine_anatomy_topology=False,
        use_velocity=False,
    )
    res_syn_bridge = evaluate_method_on_samples(
        eval_samples,
        pred_syn_bridge,
        method_id="ants_syn_bridge",
        display_name="ANTs SyN (+ Occlusion Bridge)",
        family="ablation",
        backend="numpy_cv2",
        reset_between_scenarios=rst_syn_bridge,
    )

    pred_syn_rgb, rst_syn_rgb = make_ants_syn_predictor(
        enable_syn=True,
        bridge_occluded_islands=True,
        enable_rgb_syn=True,
        refine_anatomy_topology=False,
        use_velocity=False,
    )
    res_syn_rgb = evaluate_method_on_samples(
        eval_samples,
        pred_syn_rgb,
        method_id="ants_syn_rgb",
        display_name="ANTs SyN (+ Bridge + RGB Saliency)",
        family="ablation",
        backend="numpy_cv2",
        reset_between_scenarios=rst_syn_rgb,
    )

    pred_syn_plus, rst_syn_plus = make_ants_syn_predictor(
        enable_syn=True,
        bridge_occluded_islands=True,
        enable_rgb_syn=True,
        refine_anatomy_topology=True,
        use_velocity=True,
    )
    res_syn_plus = evaluate_method_on_samples(
        eval_samples,
        pred_syn_plus,
        method_id="ants_syn_plus",
        display_name="ANTs 3D-Atlas SyN+ (Ours, 0-shot)",
        family="zero_shot_reg",
        backend="numpy_cv2",
        reset_between_scenarios=rst_syn_plus,
    )
    log_fn(
        f"  ANTs SyN+: sem5={res_syn_plus.sem5_miou:.3f}, c3={res_syn_plus.coarse3_miou:.3f}, "
        f"J&F={res_syn_plus.davis_jf:.3f}, pol={res_syn_plus.polarity_accuracy:.1%}, "
        f"{res_syn_plus.ms_per_instance:.1f} ms/inst"
    )

    pred_seeded, rst_seeded = make_seeded_1frame_predictor(eval_samples)
    n_seed_insts = len({(s.scenario, s.instance_id) for s in eval_samples})
    res_seeded = evaluate_method_on_samples(
        eval_samples,
        pred_seeded,
        method_id="seeded_1frame",
        display_name="Annolid 1-Frame Seeded Prop.",
        family="seeded",
        num_labeled_instances=n_seed_insts,
        backend="numpy_cv2",
        reset_between_scenarios=rst_seeded,
    )
    return {
        "res_unsup": res_unsup,
        "res_rigid": res_rigid,
        "res_syn_v1": res_syn_v1,
        "res_syn_bridge": res_syn_bridge,
        "res_syn_rgb": res_syn_rgb,
        "res_syn_plus": res_syn_plus,
        "pred_syn_plus": pred_syn_plus,
        "rst_syn_plus": rst_syn_plus,
        "res_seeded": res_seeded,
    }


def _run_exp2_morphnet_and_hybrid_ablations(
    eval_samples: Sequence[BodyPartEvalSample],
    train_pool: Sequence[BodyPartEvalSample],
    *,
    ckpt_dir: Path,
    syn_train_n: int,
    syn_val_n: int,
    syn_epochs: int,
    device: str,
    seed: int,
    quick: bool,
    log_fn: Callable[[str], None],
) -> Dict[str, Any]:
    from annolid.segmentation.mouse_part_network import (
        MorphNetTrainConfig,
        MousePartMorphNetConfig,
        MousePartMorphNetPredictor,
        generate_synthetic_morph_dataset,
        train_mouse_part_morph_net,
        verify_morph_net_onnx_parity,
    )

    log_fn(
        "[Exp 2/5] Training zero-shot DiffeoMorphNet-v3 (Synthetic, Ablations, Distilled, ONNX)..."
    )
    cfg_bal = MousePartMorphNetConfig.from_preset(
        "balanced", granularity="semantic", camera_view="auto"
    )
    shared_syn_data = generate_synthetic_morph_dataset(
        cfg_bal,
        num_train_samples=syn_train_n,
        num_val_samples=syn_val_n,
        rgb_dropout_prob=0.40,
        include_tail_prob=0.68,
        seed=seed,
    )
    ckpt_zs = ckpt_dir / "morphnet_v3_zs.pt"
    onnx_zs = ckpt_dir / "morphnet_v3_zs.onnx"
    rep_zs = train_mouse_part_morph_net(
        MorphNetTrainConfig(
            model_config=cfg_bal,
            num_train_samples=syn_train_n,
            num_val_samples=syn_val_n,
            epochs=syn_epochs,
            batch_size=16,
            learning_rate=3.2e-3,
            device=device,
            seed=seed,
            precomputed_synthetic_data=shared_syn_data,
            save_path=ckpt_zs,
            export_onnx_path=onnx_zs,
        )
    )
    pred_morph_pt_obj = MousePartMorphNetPredictor.from_checkpoint(
        ckpt_zs, device=device
    )
    onnx_parity: Optional[float] = rep_zs.onnx_max_abs_diff
    res_morph_ort: Optional[MethodBenchmarkSummary] = None
    if onnx_zs.is_file():
        try:
            if onnx_parity is None:
                onnx_parity = verify_morph_net_onnx_parity(
                    pred_morph_pt_obj.model, onnx_zs
                )
            pred_morph_ort_obj = MousePartMorphNetPredictor.from_checkpoint(
                onnx_zs, device=device
            )
            p_mort, r_mort = make_morph_net_predictor(pred_morph_ort_obj)
            res_morph_ort = evaluate_method_on_samples(
                eval_samples,
                p_mort,
                method_id="morphnet_v3_zs_onnx",
                display_name="MorphNet-v3 (0-shot, ONNX)",
                family="zero_shot_net",
                num_labeled_instances=0,
                num_parameters=rep_zs.param_count,
                model_size_kb=round(onnx_zs.stat().st_size / 1024.0, 2),
                train_seconds=rep_zs.elapsed_sec,
                backend="onnxruntime",
                reset_between_scenarios=r_mort,
            )
        except Exception:
            onnx_parity = None
            res_morph_ort = None

    p_mzs, r_mzs = make_morph_net_predictor(pred_morph_pt_obj)
    res_morph_zs = evaluate_method_on_samples(
        eval_samples,
        p_mzs,
        method_id="morphnet_v3_zs",
        display_name="MorphNet-v3 (0-shot Syn, PT)",
        family="zero_shot_net",
        num_labeled_instances=0,
        num_parameters=rep_zs.param_count,
        model_size_kb=rep_zs.checkpoint_size_kb,
        train_seconds=rep_zs.elapsed_sec,
        backend="torch",
        reset_between_scenarios=r_mzs,
    )
    if res_morph_ort is not None and onnx_parity is not None:
        log_fn(
            f"  MorphNet-v3 0-shot: sem5={res_morph_zs.sem5_miou:.3f}, ONNX={res_morph_ort.sem5_miou:.3f}, "
            f"fold={100.0 * res_morph_zs.mean_folded_ratio:.3f}% "
            f"(FP32 parity={onnx_parity:.2e}, PT={res_morph_zs.ms_per_instance:.1f}ms, ORT={res_morph_ort.ms_per_instance:.1f}ms)"
        )
    else:
        log_fn(
            f"  MorphNet-v3 0-shot: sem5={res_morph_zs.sem5_miou:.3f}, "
            f"fold={100.0 * res_morph_zs.mean_folded_ratio:.3f}%, PT={res_morph_zs.ms_per_instance:.1f}ms"
        )

    # Controlled architectural ablations on IDENTICAL synthetic 3D atlas dataset
    cfg_v2_abl = MousePartMorphNetConfig.from_preset(
        "balanced", granularity="semantic", camera_view="auto"
    )
    cfg_v2_abl.smooth_svf = False
    cfg_v2_abl.use_polarity_head = False
    ckpt_v2_abl = ckpt_dir / "morphnet_v2_nosmooth_nocov.pt"
    rep_v2_abl = train_mouse_part_morph_net(
        MorphNetTrainConfig(
            model_config=cfg_v2_abl,
            num_train_samples=syn_train_n,
            num_val_samples=syn_val_n,
            epochs=syn_epochs,
            batch_size=16,
            learning_rate=3.2e-3,
            smoothness_loss_weight=0.02,
            jacobian_loss_weight=0.0,
            polarity_loss_weight=0.0,
            device=device,
            seed=seed,
            precomputed_synthetic_data=shared_syn_data,
            save_path=ckpt_v2_abl,
        )
    )
    p_v2a, r_v2a = make_morph_net_predictor(
        MousePartMorphNetPredictor.from_checkpoint(ckpt_v2_abl, device=device)
    )
    res_morph_v2_abl = evaluate_method_on_samples(
        eval_samples,
        p_v2a,
        method_id="morphnet_v2_no_diffeo_cov",
        display_name="MorphNet Ablation: v2 (No Gauss-SVF/Jac/COV)",
        family="ablation",
        num_parameters=rep_v2_abl.param_count,
        model_size_kb=rep_v2_abl.checkpoint_size_kb,
        train_seconds=rep_v2_abl.elapsed_sec,
        backend="torch",
        reset_between_scenarios=r_v2a,
    )
    log_fn(
        f"  Ablation v2 (no Gauss-SVF/Jac/COV): sem5={res_morph_v2_abl.sem5_miou:.3f}, "
        f"fold={100.0 * res_morph_v2_abl.mean_folded_ratio:.3f}%"
    )

    cfg_svf = MousePartMorphNetConfig.from_preset(
        "balanced", granularity="semantic", camera_view="auto"
    )
    cfg_svf.head_mode = "svf_only"
    ckpt_svf = ckpt_dir / "morphnet_v3_svf_only.pt"
    rep_svf = train_mouse_part_morph_net(
        MorphNetTrainConfig(
            model_config=cfg_svf,
            num_train_samples=syn_train_n,
            num_val_samples=syn_val_n,
            epochs=syn_epochs,
            batch_size=16,
            learning_rate=3.2e-3,
            device=device,
            seed=seed,
            precomputed_synthetic_data=shared_syn_data,
            save_path=ckpt_svf,
        )
    )
    p_svf, r_svf = make_morph_net_predictor(
        MousePartMorphNetPredictor.from_checkpoint(ckpt_svf, device=device)
    )
    res_morph_svf = evaluate_method_on_samples(
        eval_samples,
        p_svf,
        method_id="morphnet_svf_only",
        display_name="MorphNet-v3 Ablation: Pure Diffeo SVF Only",
        family="ablation",
        num_parameters=rep_svf.param_count,
        model_size_kb=rep_svf.checkpoint_size_kb,
        train_seconds=rep_svf.elapsed_sec,
        backend="torch",
        reset_between_scenarios=r_svf,
    )
    log_fn(
        f"  Ablation Pure Diffeo SVF: sem5={res_morph_svf.sem5_miou:.3f}, "
        f"fold={100.0 * res_morph_svf.mean_folded_ratio:.3f}%"
    )

    cfg_dir = MousePartMorphNetConfig.from_preset(
        "balanced", granularity="semantic", camera_view="auto"
    )
    cfg_dir.head_mode = "direct_only"
    ckpt_dir_only = ckpt_dir / "morphnet_v3_direct_only.pt"
    rep_dir = train_mouse_part_morph_net(
        MorphNetTrainConfig(
            model_config=cfg_dir,
            num_train_samples=syn_train_n,
            num_val_samples=syn_val_n,
            epochs=syn_epochs,
            batch_size=16,
            learning_rate=3.2e-3,
            device=device,
            seed=seed,
            silhouette_loss_weight=0.0,
            smoothness_loss_weight=0.0,
            jacobian_loss_weight=0.0,
            precomputed_synthetic_data=shared_syn_data,
            save_path=ckpt_dir_only,
        )
    )
    p_dir, r_dir = make_morph_net_predictor(
        MousePartMorphNetPredictor.from_checkpoint(ckpt_dir_only, device=device)
    )
    res_morph_dir = evaluate_method_on_samples(
        eval_samples,
        p_dir,
        method_id="morphnet_direct_only",
        display_name="MorphNet-v3 Ablation: Direct Head Only (no SVF)",
        family="ablation",
        num_parameters=rep_dir.param_count,
        model_size_kb=rep_dir.checkpoint_size_kb,
        train_seconds=rep_dir.elapsed_sec,
        backend="torch",
        reset_between_scenarios=r_dir,
    )
    log_fn(f"  Ablation Direct Head Only: sem5={res_morph_dir.sem5_miou:.3f}")

    # Zero-shot MorphNet-v3 distilled with ANTs SyN+ on UNLABELED target-domain masks
    n_unlab = min(len(train_pool), 16 if quick else 36)
    unlabeled_cutie = [(s.rgb, s.inst_mask) for s in train_pool[:n_unlab]]
    ckpt_distill = ckpt_dir / "morphnet_v3_distilled.pt"
    rep_distill = train_mouse_part_morph_net(
        MorphNetTrainConfig(
            model_config=cfg_bal,
            num_train_samples=syn_train_n,
            num_val_samples=syn_val_n,
            epochs=syn_epochs,
            batch_size=16,
            learning_rate=3.2e-3,
            device=device,
            seed=seed + 1,
            precomputed_synthetic_data=shared_syn_data,
            cutie_adaptation_crops=unlabeled_cutie,
            save_path=ckpt_distill,
        )
    )
    pred_distill_obj = MousePartMorphNetPredictor.from_checkpoint(
        ckpt_distill, device=device
    )
    p_dist, r_dist = make_morph_net_predictor(pred_distill_obj)
    res_morph_distill = evaluate_method_on_samples(
        eval_samples,
        p_dist,
        method_id="morphnet_v3_distilled",
        display_name="MorphNet-v3 (0-shot + Unlabeled SyN+ Distill)",
        family="zero_shot_net",
        num_labeled_instances=0,
        num_parameters=rep_distill.param_count,
        model_size_kb=rep_distill.checkpoint_size_kb,
        train_seconds=rep_distill.elapsed_sec,
        backend="torch",
        reset_between_scenarios=r_dist,
    )

    # Hybrid Ablations: Naive Linear Blend vs. Geometric Log-Opinion vs. Entropy-Gated Bayesian MoE
    p_hyb_lin, r_hyb_lin = make_hybrid_predictor(pred_distill_obj, fusion_mode="linear")
    res_hybrid_linear = evaluate_method_on_samples(
        eval_samples,
        p_hyb_lin,
        method_id="atlas_hybrid_linear_zs",
        display_name="Hybrid Ablation: Linear Blend (0.55/0.45, 0-shot)",
        family="ablation",
        num_labeled_instances=0,
        num_parameters=rep_distill.param_count,
        model_size_kb=rep_distill.checkpoint_size_kb,
        train_seconds=rep_distill.elapsed_sec,
        backend="hybrid",
        reset_between_scenarios=r_hyb_lin,
    )

    p_hyb_log, r_hyb_log = make_hybrid_predictor(
        pred_distill_obj, fusion_mode="bayesian_log_opinion"
    )
    res_hybrid_logop = evaluate_method_on_samples(
        eval_samples,
        p_hyb_log,
        method_id="atlas_hybrid_logop_zs",
        display_name="Hybrid Ablation: Log-Opinion Pool (0-shot)",
        family="ablation",
        num_labeled_instances=0,
        num_parameters=rep_distill.param_count,
        model_size_kb=rep_distill.checkpoint_size_kb,
        train_seconds=rep_distill.elapsed_sec,
        backend="hybrid",
        reset_between_scenarios=r_hyb_log,
    )

    p_hyb, r_hyb = make_hybrid_predictor(pred_distill_obj, fusion_mode="bayesian_moe")
    res_hybrid_zs = evaluate_method_on_samples(
        eval_samples,
        p_hyb,
        method_id="atlas_hybrid_zs",
        display_name="MorphAtlas Hybrid Bayesian (0-shot, Ours)",
        family="hybrid",
        num_labeled_instances=0,
        num_parameters=rep_distill.param_count,
        model_size_kb=rep_distill.checkpoint_size_kb,
        train_seconds=rep_distill.elapsed_sec,
        backend="hybrid",
        reset_between_scenarios=r_hyb,
    )
    log_fn(
        f"  Distilled MorphNet-v3: sem5={res_morph_distill.sem5_miou:.3f}, fold={100.0 * res_morph_distill.mean_folded_ratio:.3f}% | "
        f"Hybrid Linear={res_hybrid_linear.sem5_miou:.3f} vs LogOp={res_hybrid_logop.sem5_miou:.3f} vs "
        f"BayesianMoE={res_hybrid_zs.sem5_miou:.3f} "
        f"(c3={res_hybrid_zs.coarse3_miou:.3f}, AUROC={res_hybrid_zs.failure_detection_auroc})"
    )
    return {
        "ckpt_zs": ckpt_zs,
        "onnx_parity": onnx_parity,
        "res_morph_ort": res_morph_ort,
        "res_morph_zs": res_morph_zs,
        "p_mzs": p_mzs,
        "r_mzs": r_mzs,
        "res_morph_v2_abl": res_morph_v2_abl,
        "res_morph_svf": res_morph_svf,
        "res_morph_dir": res_morph_dir,
        "res_morph_distill": res_morph_distill,
        "res_hybrid_linear": res_hybrid_linear,
        "res_hybrid_logop": res_hybrid_logop,
        "res_hybrid_zs": res_hybrid_zs,
        "p_hyb": p_hyb,
    }


def _run_exp3_label_efficiency_scaling(
    eval_samples: Sequence[BodyPartEvalSample],
    train_pool: Sequence[BodyPartEvalSample],
    indomain_val_pool: Sequence[BodyPartEvalSample],
    *,
    budget_list: Sequence[int],
    ckpt_zs: Path,
    res_morph_zs: MethodBenchmarkSummary,
    pred_syn_plus: Callable[[BodyPartEvalSample], Tuple[np.ndarray, float, float]],
    rst_syn_plus: Callable[[], None],
    p_mzs: Callable[[BodyPartEvalSample], Tuple[np.ndarray, float, float]],
    r_mzs: Callable[[], None],
    ckpt_dir: Path,
    ft_epochs: int,
    unet_epochs: int,
    device: str,
    seed: int,
    log_fn: Callable[[str], None],
) -> Tuple[
    List[Dict[str, Any]],
    Dict[str, MethodBenchmarkSummary],
    Dict[str, Any],
    List[Dict[str, Any]],
]:
    from annolid.segmentation.mouse_part_network import (
        MousePartMorphNetPredictor,
        fine_tune_mouse_part_morph_net,
    )

    def _to_tuples(
        samples: Sequence[BodyPartEvalSample],
    ) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        return [(s.rgb, s.inst_mask, s.gt_semantic) for s in samples]

    log_fn(f"[Exp 3/5] Running Label-Efficiency scaling across N={budget_list}...")
    label_efficiency_rows: List[Dict[str, Any]] = [
        {
            **res_morph_zs.to_dict(),
            "series": "MorphNet-v3 (3D Atlas Pretrained + Replay FT)",
        }
    ]
    saved_models_for_main: Dict[str, MethodBenchmarkSummary] = {}
    saved_predictors_for_qual: Dict[str, Any] = {}
    indomain_val_comparison: List[Dict[str, Any]] = []
    val_tuples = _to_tuples(indomain_val_pool)

    for n_budget in budget_list:
        sub_tr = train_pool[: min(int(n_budget), len(train_pool))]
        n_actual = len(sub_tr)
        tr_tuples = _to_tuples(sub_tr)

        # Proportional multi-view 3D-atlas replay + elastic anchor prevents OOD forgetting!
        replay_n = max(32, int(round(0.40 * float(n_actual))))
        ft_model, ft_rep = fine_tune_mouse_part_morph_net(
            tr_tuples,
            val_samples=val_tuples,
            base_checkpoint=ckpt_zs,
            epochs=ft_epochs,
            batch_size=16,
            learning_rate=1.5e-3,
            atlas_replay_samples=replay_n,
            anchor_weight=1.0e-3,
            device=device,
            seed=seed + n_actual,
            save_path=ckpt_dir / f"morphnet_v3_ft_n{n_actual}.pt",
        )
        ft_pred = MousePartMorphNetPredictor(ft_model, device=device)
        p_ft, r_ft = make_morph_net_predictor(ft_pred)
        res_ft = evaluate_method_on_samples(
            eval_samples,
            p_ft,
            method_id=f"morphnet_v3_ft_n{n_actual}",
            display_name=f"MorphNet-v3 (Atlas+Replay, N={n_actual})",
            family="hybrid",
            num_labeled_instances=n_actual,
            num_parameters=ft_rep.param_count,
            model_size_kb=ft_rep.checkpoint_size_kb,
            train_seconds=ft_rep.elapsed_sec,
            backend="torch",
            reset_between_scenarios=r_ft,
        )
        label_efficiency_rows.append(
            {
                **res_ft.to_dict(),
                "series": "MorphNet-v3 (3D Atlas Pretrained + Replay FT)",
            }
        )

        unet_sm = train_supervised_roi_unet_baseline(
            sub_tr,
            val_samples=indomain_val_pool,
            input_size=64,
            channels=(16, 32, 48, 80),
            epochs=unet_epochs,
            batch_size=16,
            learning_rate=2.5e-3,
            device=device,
            seed=seed + n_actual,
            use_domain_aug=False,
        )
        pred_unet_sm = _make_unet_eval_predictor(unet_sm)
        res_unet_sm = evaluate_method_on_samples(
            eval_samples,
            pred_unet_sm,
            method_id=f"sup_unet_small_n{n_actual}",
            display_name=f"Supervised ROI U-Net (Matched ~200K, N={n_actual})",
            family="supervised",
            num_labeled_instances=n_actual,
            num_parameters=unet_sm.num_parameters,
            model_size_kb=unet_sm.model_size_kb,
            train_seconds=unet_sm.train_seconds,
            backend="torch",
        )
        label_efficiency_rows.append(
            {
                **res_unet_sm.to_dict(),
                "series": "Supervised ROI U-Net (Matched ~200K, Scratch)",
            }
        )

        unet_lg = train_supervised_roi_unet_baseline(
            sub_tr,
            val_samples=indomain_val_pool,
            input_size=64,
            channels=(28, 56, 112, 224),
            epochs=unet_epochs,
            batch_size=16,
            learning_rate=2.0e-3,
            device=device,
            seed=seed + 1000 + n_actual,
            use_domain_aug=False,
        )
        pred_unet_lg = _make_unet_eval_predictor(unet_lg)
        res_unet_lg = evaluate_method_on_samples(
            eval_samples,
            pred_unet_lg,
            method_id=f"sup_unet_large_n{n_actual}",
            display_name=f"Supervised ROI U-Net (Large ~1.2M, N={n_actual})",
            family="supervised",
            num_labeled_instances=n_actual,
            num_parameters=unet_lg.num_parameters,
            model_size_kb=unet_lg.model_size_kb,
            train_seconds=unet_lg.train_seconds,
            backend="torch",
        )
        label_efficiency_rows.append(
            {
                **res_unet_lg.to_dict(),
                "series": "Supervised ROI U-Net (Large ~1.2M, Scratch)",
            }
        )

        log_fn(
            f"  N={n_actual:3d}: MorphNet-v3(FT)={res_ft.sem5_miou:.3f} (fold={100.0 * res_ft.mean_folded_ratio:.2f}%) vs "
            f"SupUNet-200K={res_unet_sm.sem5_miou:.3f} vs SupUNet-1.2M={res_unet_lg.sem5_miou:.3f}"
        )

        if n_actual == 25:
            saved_models_for_main["morph_ft_25"] = res_ft
            saved_models_for_main["unet_sm_25"] = res_unet_sm
            saved_predictors_for_qual["morph_ft_25"] = p_ft
            saved_predictors_for_qual["unet_sm_25"] = pred_unet_sm

        if n_budget == budget_list[-1]:
            unet_lg_aug = train_supervised_roi_unet_baseline(
                sub_tr,
                val_samples=indomain_val_pool,
                input_size=64,
                channels=(28, 56, 112, 224),
                epochs=unet_epochs,
                batch_size=16,
                learning_rate=2.0e-3,
                device=device,
                seed=seed + 2000 + n_actual,
                use_domain_aug=True,
            )
            pred_unet_lg_aug = _make_unet_eval_predictor(unet_lg_aug)
            res_unet_lg_aug = evaluate_method_on_samples(
                eval_samples,
                pred_unet_lg_aug,
                method_id=f"sup_unet_large_aug_n{n_actual}",
                display_name=f"Supervised ROI U-Net (1.2M + Domain Aug, N={n_actual})",
                family="supervised",
                num_labeled_instances=n_actual,
                num_parameters=unet_lg_aug.num_parameters,
                model_size_kb=unet_lg_aug.model_size_kb,
                train_seconds=unet_lg_aug.train_seconds,
                backend="torch",
            )
            log_fn(
                f"  N={n_actual:3d} Strong Control: SupUNet-1.2M+DomainAug={res_unet_lg_aug.sem5_miou:.3f}"
            )

            saved_models_for_main["morph_ft_full"] = res_ft
            saved_models_for_main["unet_sm_full"] = res_unet_sm
            saved_models_for_main["unet_lg_full"] = res_unet_lg
            saved_models_for_main["unet_lg_aug_full"] = res_unet_lg_aug
            saved_predictors_for_qual["morph_ft_full"] = p_ft
            saved_predictors_for_qual["unet_lg_full"] = pred_unet_lg
            saved_predictors_for_qual["unet_lg_aug_full"] = pred_unet_lg_aug

            # Evaluate held-out In-Domain validation split (`dataset_v3_bodyparts/val`)
            for tag_v, disp_v, fn_v, rst_v in (
                (
                    "ants_syn_plus",
                    "ANTs 3D-Atlas SyN+ (0-shot)",
                    pred_syn_plus,
                    rst_syn_plus,
                ),
                ("morphnet_v3_zs", "MorphNet-v3 (0-shot)", p_mzs, r_mzs),
                (
                    "morphnet_v3_ft_full",
                    f"MorphNet-v3 (Atlas+Replay, N={n_actual})",
                    p_ft,
                    r_ft,
                ),
                (
                    "sup_unet_small_full",
                    f"Supervised U-Net 200K (N={n_actual})",
                    pred_unet_sm,
                    None,
                ),
                (
                    "sup_unet_large_full",
                    f"Supervised U-Net 1.2M (N={n_actual})",
                    pred_unet_lg,
                    None,
                ),
                (
                    "sup_unet_large_aug_full",
                    f"Supervised U-Net 1.2M+Aug (N={n_actual})",
                    pred_unet_lg_aug,
                    None,
                ),
            ):
                rv = evaluate_method_on_samples(
                    indomain_val_pool,
                    fn_v,
                    method_id=tag_v,
                    display_name=disp_v,
                    family="indomain_val",
                    num_labeled_instances=0 if "0-shot" in disp_v else n_actual,
                    reset_between_scenarios=rst_v,
                )
                indomain_val_comparison.append(rv.to_dict())

    return (
        label_efficiency_rows,
        saved_models_for_main,
        saved_predictors_for_qual,
        indomain_val_comparison,
    )


def _build_exp4_comparison_and_ood(
    exp1: Mapping[str, Any],
    exp2: Mapping[str, Any],
    saved_models_for_main: Mapping[str, MethodBenchmarkSummary],
    *,
    log_fn: Callable[[str], None],
) -> Tuple[
    List[MethodBenchmarkSummary],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[MethodBenchmarkSummary],
]:
    log_fn("[Exp 4/5] Computing statistical significance tests & OOD breakdown...")
    main_summaries: List[MethodBenchmarkSummary] = [
        exp1["res_unsup"],
        exp1["res_syn_plus"],
        exp2["res_morph_zs"],
    ]
    if exp2["res_morph_ort"] is not None:
        main_summaries.append(exp2["res_morph_ort"])
    main_summaries.extend(
        [exp2["res_morph_distill"], exp2["res_hybrid_zs"], exp1["res_seeded"]]
    )

    seen_main_ids = {s.method_id for s in main_summaries}
    for key in (
        "unet_sm_25",
        "morph_ft_25",
        "unet_sm_full",
        "unet_lg_full",
        "unet_lg_aug_full",
        "morph_ft_full",
    ):
        cand = saved_models_for_main.get(key)
        if cand is not None and cand.method_id not in seen_main_ids:
            main_summaries.append(cand)
            seen_main_ids.add(cand.method_id)

    sig_vs_ants = compute_pairwise_significance(
        main_summaries, reference_method_id="ants_syn_plus", metric="sem5_miou"
    )
    sig_vs_hybrid = compute_pairwise_significance(
        main_summaries, reference_method_id="atlas_hybrid_zs", metric="sem5_miou"
    )

    ood_rows = [
        _ood_summary_row(exp1["res_syn_plus"], "ANTs SyN+ (0-shot)"),
        _ood_summary_row(exp2["res_morph_zs"], "MorphNet-v3 (0-shot)"),
        _ood_summary_row(exp2["res_hybrid_zs"], "Hybrid Bayesian (0-shot)"),
    ]
    seen_ood_ids = {r["method_id"] for r in ood_rows}
    for key, label_fn in (
        ("unet_sm_25", lambda s: f"Sup U-Net (N={s.num_labeled_instances})"),
        ("morph_ft_25", lambda s: f"MorphNet-v3 (N={s.num_labeled_instances})"),
        ("unet_lg_full", lambda s: f"Sup U-Net 1.2M (N={s.num_labeled_instances})"),
        ("unet_lg_aug_full", lambda s: f"Sup 1.2M+Aug (N={s.num_labeled_instances})"),
        ("morph_ft_full", lambda s: f"MorphNet-v3 (N={s.num_labeled_instances})"),
    ):
        cand = saved_models_for_main.get(key)
        if cand is not None and cand.method_id not in seen_ood_ids:
            ood_rows.append(_ood_summary_row(cand, label_fn(cand)))
            seen_ood_ids.add(cand.method_id)

    ablation_summaries = [
        exp1["res_rigid"],
        exp1["res_syn_v1"],
        exp1["res_syn_bridge"],
        exp1["res_syn_rgb"],
        exp1["res_syn_plus"],
        exp2["res_morph_v2_abl"],
        exp2["res_morph_svf"],
        exp2["res_morph_dir"],
        exp2["res_morph_zs"],
        exp2["res_morph_distill"],
        exp2["res_hybrid_logop"],
        exp2["res_hybrid_linear"],
        exp2["res_hybrid_zs"],
    ]
    return main_summaries, sig_vs_ants, sig_vs_hybrid, ood_rows, ablation_summaries


def _build_exp5_qualitative_rows(
    eval_samples: Sequence[BodyPartEvalSample],
    *,
    pred_syn_plus: Callable[[BodyPartEvalSample], Tuple[np.ndarray, float, float]],
    p_mzs: Callable[[BodyPartEvalSample], Tuple[np.ndarray, float, float]],
    p_hyb: Callable[[BodyPartEvalSample], Tuple[np.ndarray, float, float]],
    saved_models_for_main: Mapping[str, MethodBenchmarkSummary],
    saved_predictors_for_qual: Mapping[str, Any],
    log_fn: Callable[[str], None],
) -> List[Dict[str, Any]]:
    log_fn("[Exp 5/5] Rendering qualitative panels & publication figures...")
    qual_rows: List[Dict[str, Any]] = []
    qual_targets = (
        ("arena_explore", "Arena Top"),
        ("curled_grooming", "Curled"),
        ("rearing_oblique", "Rearing"),
        ("ir_night_explore", "IR Night"),
        ("wire_bar_occluded", "Wire-Bar"),
        ("ventral_glass_gait", "Ventral"),
    )
    for sc_name, sc_label in qual_targets:
        cands = [s for s in eval_samples if s.scenario == sc_name]
        if not cands:
            continue
        s = cands[len(cands) // 2]
        reg_vis = ANTsMouseAtlasRegistrar(
            ANTsRegistrationConfig(
                camera_view=s.camera_view, granularity="semantic", work_size=80
            )
        )
        out_r = reg_vis.register_instance(s.rgb, s.inst_mask, velocity_xy=s.velocity_xy)
        syn_grid = (
            render_deformation_grid_rgb(
                out_r[1].displacement_xy,
                out_r[1].jacobian_det,
                out_r[1].square_fixed_mask,
                out_size=160,
            )
            if out_r is not None
            else np.zeros((160, 160, 3), dtype=np.uint8)
        )
        p_syn = pred_syn_plus(s)[0]
        p_m0 = p_mzs(s)[0]
        p_hyb_img = p_hyb(s)[0]
        panels: Dict[str, np.ndarray] = {
            "Input + Mask": render_semantic_map_overlay(
                s.rgb, s.inst_mask, np.zeros_like(s.gt_semantic), out_size=160
            ),
            "3D Mesh GT": render_semantic_map_overlay(
                s.rgb, s.inst_mask, s.gt_semantic, out_size=160
            ),
            "ANTs SyN+ (0-shot)": render_semantic_map_overlay(
                s.rgb, s.inst_mask, p_syn, out_size=160
            ),
            "SyN+ Warp & det(J)": syn_grid,
            "MorphNet-v3 (0-shot)": render_semantic_map_overlay(
                s.rgb, s.inst_mask, p_m0, out_size=160
            ),
            "Hybrid Bayes (0-shot)": render_semantic_map_overlay(
                s.rgb, s.inst_mask, p_hyb_img, out_size=160
            ),
        }
        if "unet_lg_aug_full" in saved_predictors_for_qual:
            pu = saved_predictors_for_qual["unet_lg_aug_full"](s)[0]
            n_lbl_u = saved_models_for_main["unet_lg_aug_full"].num_labeled_instances
            panels[f"Sup 1.2M+Aug (N={n_lbl_u})"] = render_semantic_map_overlay(
                s.rgb, s.inst_mask, pu, out_size=160
            )
        elif "unet_sm_25" in saved_predictors_for_qual:
            pu = saved_predictors_for_qual["unet_sm_25"](s)[0]
            panels["Sup U-Net (N=25)"] = render_semantic_map_overlay(
                s.rgb, s.inst_mask, pu, out_size=160
            )
        if "morph_ft_full" in saved_predictors_for_qual:
            pf = saved_predictors_for_qual["morph_ft_full"](s)[0]
            n_lbl_m = saved_models_for_main["morph_ft_full"].num_labeled_instances
            panels[f"MorphNet-v3 (N={n_lbl_m})"] = render_semantic_map_overlay(
                s.rgb, s.inst_mask, pf, out_size=160
            )
        elif "morph_ft_25" in saved_predictors_for_qual:
            pf = saved_predictors_for_qual["morph_ft_25"](s)[0]
            panels["MorphNet-v3 (N=25)"] = render_semantic_map_overlay(
                s.rgb, s.inst_mask, pf, out_size=160
            )
        qual_rows.append({"label": sc_label, "scenario": sc_name, "panels": panels})
    return qual_rows


def run_body_part_paper_benchmark(
    *,
    threejs_dir: Optional[str | Path] = None,
    train_dataset_dir: Optional[str | Path] = None,
    output_dir: str | Path = "output/mouse_3d_body_part_paper_benchmark",
    device: str = "cpu",
    seed: int = 42,
    quick: bool = False,
    budgets: Optional[Sequence[int]] = None,
    render_figures: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run the reproducible 5-experiment publication benchmark suite.

    Compares zero-shot 3D Mouse Atlas registration (``ANTs SyN+``), compact
    ``MousePartMorphNet v2`` (PyTorch & ONNX Runtime, 0-shot, unlabeled SyN+
    distilled, and few-shot fine-tuned), Annolid 1-frame seeded propagation,
    unsupervised PCA/geodesic segmentation, and standard supervised ROI U-Nets
    trained from scratch (Matched ~200K, Large ~1.2M, and Large + Domain Aug).
    """

    def _log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    t_start = time.perf_counter()
    out_dir = Path(output_dir).expanduser().resolve()
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    eval_samples, eval_summary, train_pool, indomain_val_pool = (
        _load_benchmark_datasets(
            threejs_dir=threejs_dir,
            train_dataset_dir=train_dataset_dir,
            seed=seed,
            quick=quick,
        )
    )
    _log(f"[Benchmark] Eval suite: {eval_summary}")
    _log(
        f"[Benchmark] Supervised pool: {len(train_pool)} train / "
        f"{len(indomain_val_pool)} in-domain val instances (disjoint from 9-scenario test)"
    )

    syn_train_n = 80 if quick else 256
    syn_val_n = 24 if quick else 48
    syn_epochs = 4 if quick else 18
    ft_epochs = 5 if quick else 16
    unet_epochs = 5 if quick else 16
    budget_list = tuple(
        int(b)
        for b in (
            budgets
            if budgets is not None
            else ((5, 25) if quick else (5, 10, 25, 50, 200))
        )
    )

    exp1 = _run_exp1_zero_shot_and_ablations(eval_samples, log_fn=_log)
    exp2 = _run_exp2_morphnet_and_hybrid_ablations(
        eval_samples,
        train_pool,
        ckpt_dir=ckpt_dir,
        syn_train_n=syn_train_n,
        syn_val_n=syn_val_n,
        syn_epochs=syn_epochs,
        device=device,
        seed=seed,
        quick=quick,
        log_fn=_log,
    )
    (
        label_efficiency_rows,
        saved_models_for_main,
        saved_predictors_for_qual,
        indomain_val_comparison,
    ) = _run_exp3_label_efficiency_scaling(
        eval_samples,
        train_pool,
        indomain_val_pool,
        budget_list=budget_list,
        ckpt_zs=exp2["ckpt_zs"],
        res_morph_zs=exp2["res_morph_zs"],
        pred_syn_plus=exp1["pred_syn_plus"],
        rst_syn_plus=exp1["rst_syn_plus"],
        p_mzs=exp2["p_mzs"],
        r_mzs=exp2["r_mzs"],
        ckpt_dir=ckpt_dir,
        ft_epochs=ft_epochs,
        unet_epochs=unet_epochs,
        device=device,
        seed=seed,
        log_fn=_log,
    )
    main_summaries, sig_vs_ants, sig_vs_hybrid, ood_rows, ablation_summaries = (
        _build_exp4_comparison_and_ood(exp1, exp2, saved_models_for_main, log_fn=_log)
    )
    qual_rows = (
        _build_exp5_qualitative_rows(
            eval_samples,
            pred_syn_plus=exp1["pred_syn_plus"],
            p_mzs=exp2["p_mzs"],
            p_hyb=exp2["p_hyb"],
            saved_models_for_main=saved_models_for_main,
            saved_predictors_for_qual=saved_predictors_for_qual,
            log_fn=_log,
        )
        if render_figures
        else []
    )

    onnx_parity = exp2["onnx_parity"]
    report: Dict[str, Any] = {
        "schema_version": 2,
        "device": device,
        "seed": int(seed),
        "quick_mode": bool(quick),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "eval_suite_summary": eval_summary,
        "onnx_max_abs_logit_diff": round(float(onnx_parity), 8)
        if onnx_parity is not None
        else None,
        "main_comparison": [s.to_dict() for s in main_summaries],
        "significance_tests": sig_vs_hybrid,
        "significance_vs_ants": sig_vs_ants,
        "label_efficiency": label_efficiency_rows,
        "ood_generalization": ood_rows,
        "ablations": [s.to_dict() for s in ablation_summaries],
        "indomain_val_comparison": indomain_val_comparison,
    }
    artifacts = write_body_part_benchmark_artifacts(report, out_dir)
    figures = (
        generate_publication_figures(report, out_dir, qualitative_rows=qual_rows)
        if render_figures
        else {}
    )
    report["artifacts"] = artifacts
    report["figures"] = figures
    report["elapsed_sec"] = round(time.perf_counter() - t_start, 2)
    atomic_write_json(
        out_dir / "benchmark_results.json", report, indent=2, ensure_ascii=False
    )
    _log(f"[Benchmark] Complete in {report['elapsed_sec']:.1f}s -> {out_dir}")
    for k, v in {**artifacts, **figures}.items():
        _log(f"  {k}: {v}")
    return report


__all__ = [
    "BodyPartEvalSample",
    "COARSE3_FG_PARTS",
    "IN_DOMAIN_SCENARIOS",
    "InstanceEvalRecord",
    "MOUSE_PART_COLORS_RGB",
    "MethodBenchmarkSummary",
    "OOD_SCENARIOS",
    "SEMANTIC_FG_PARTS",
    "SupervisedROIUNetPredictor",
    "bootstrap_ci",
    "compute_binary_j_and_f",
    "compute_failure_detection_auroc",
    "compute_foreground_entropy_uncertainty",
    "compute_pairwise_significance",
    "compute_selective_miou_curve",
    "evaluate_method_on_samples",
    "evaluate_single_instance_prediction",
    "format_benchmark_latex_tables",
    "format_benchmark_markdown_tables",
    "fuse_body_part_posteriors_bayesian",
    "generate_publication_figures",
    "generate_synthetic_benchmark_samples",
    "holm_bonferroni_adjust",
    "load_dataset_v3_bodypart_crops",
    "load_threejs_two_mice_eval_suite",
    "make_ants_syn_predictor",
    "make_hybrid_predictor",
    "make_morph_net_predictor",
    "make_seeded_1frame_predictor",
    "make_unsupervised_baseline_predictor",
    "mcnemar_exact_p",
    "normalize_camera_view_hint",
    "paired_wilcoxon_p",
    "render_deformation_grid_rgb",
    "render_semantic_map_overlay",
    "run_body_part_paper_benchmark",
    "semantic5_to_coarse3",
    "summarize_instance_records",
    "train_supervised_roi_unet_baseline",
    "write_body_part_benchmark_artifacts",
]
