"""Appearance prototypes, feature probes, multi-mode body-part scorers, and
guided-filter / Potts probability refinement helpers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from annolid.segmentation.body_parts_geometry import (
    InstanceCrop,
    _clean_part_components,
    _compute_crop_edge_strength,
    _l2_normalize_channels,
    _l2_normalize_vec,
    compute_masked_geodesic_distances,
)
from annolid.segmentation.body_parts_pose import (
    BodyFramePose,
    _build_keypoint_guided_seed_geometry,
)
from annolid.utils.body_part_shapes import infer_part_from_keypoint_name

if TYPE_CHECKING:
    from annolid.segmentation.body_parts import BodyPartSegmentationConfig

__all__ = [
    "BodyPartPrototype",
    "FAST_CHROMA_STRUCT_WEIGHTS",
    "TemporalInstanceState",
    "UNASSIGNED_PART",
    "_FAST_CHROMA_STRUCT_WEIGHTS",
    "_TemporalInstanceState",
    "_UNASSIGNED_PART",
    "_apply_area_guardrail_and_disjoint_assignment",
    "_build_prototype_from_mask",
    "_default_unsupervised_part_names",
    "_extract_fast_crop_features",
    "_fit_ridge_seed_probe",
    "_foreground_lab_l_mean",
    "_merge_posture_archetypes",
    "_merge_prototype_lists",
    "_postprocess_dino_crop_tensor",
    "_potts_smooth_probabilities",
    "_project_temporal_prior",
    "_prototype_pixel_similarity",
    "_score_keypoint_guided_parts",
    "_score_seeded_parts",
    "_score_unsupervised_parts",
    "_select_diverse_prototypes",
    "apply_area_guardrail_and_disjoint_assignment",
    "build_prototype_from_mask",
    "default_unsupervised_part_names",
    "extract_fast_crop_features",
    "fit_ridge_seed_probe",
    "foreground_lab_l_mean",
    "guided_filter_probabilities",
    "merge_posture_archetypes",
    "merge_prototype_lists",
    "postprocess_dino_crop_tensor",
    "potts_smooth_probabilities",
    "project_temporal_prior",
    "prototype_pixel_similarity",
    "score_keypoint_guided_parts",
    "score_seeded_parts",
    "score_unsupervised_parts",
    "select_diverse_prototypes",
]

UNASSIGNED_PART = "__unassigned__"

FAST_CHROMA_STRUCT_WEIGHTS = np.array(
    [0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0],
    dtype=np.float32,
)


@dataclass(slots=True)
class BodyPartPrototype:
    """Seed-anchored + EMA appearance and canonical body-frame statistics for one part."""

    part_label: str
    seed_prototypes: np.ndarray  # (P, C), L2-normalized
    working_prototype: np.ndarray  # (C,), L2-normalized
    mean_u: float
    std_u: float
    mean_v: float
    std_v: float
    mean_thickness: float
    std_thickness: float
    seed_area_ratio: float
    is_unassigned: bool = False
    coat_l_mean: float = 128.0
    inherited_cross_instance: bool = False
    working_adapted: bool = False
    seed_aspect_ratio: float = 1.8
    seed_tortuosity: float = 1.0
    posture_archetypes: Tuple[
        Tuple[float, float, float, float, float, float, float], ...
    ] = ()


@dataclass(slots=True)
class TemporalInstanceState:
    pose: BodyFramePose
    part_labels: Tuple[str, ...]
    work_probs: np.ndarray  # (K, work_h, work_w)
    u_grid: np.ndarray
    v_grid: np.ndarray


def foreground_lab_l_mean(work_rgb: np.ndarray, work_mask: np.ndarray) -> float:
    """Return mean CIE Lab L channel [0..255] inside ``work_mask``."""
    mask_bool = np.asarray(work_mask, dtype=bool)
    if not np.any(mask_bool):
        return 128.0
    lab_l = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2LAB)[:, :, 0]
    return float(lab_l[mask_bool].mean())


def prototype_pixel_similarity(
    proto: BodyPartPrototype,
    flat_feats: np.ndarray,
    *,
    work_l_mean: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Compute ``(seed_sim, work_sim, cross_albedo)`` over ``flat_feats`` ``(C, N)``."""
    cross_albedo = (
        work_l_mean is not None
        and abs(float(work_l_mean) - float(proto.coat_l_mean)) > 40.0
        and flat_feats.shape[0] == 11
        and proto.seed_prototypes.shape[-1] == 11
    )
    if not cross_albedo:
        seed_sim = np.max(proto.seed_prototypes @ flat_feats, axis=0)
        work_sim = proto.working_prototype @ flat_feats
        return seed_sim, work_sim, False

    w = FAST_CHROMA_STRUCT_WEIGHTS
    p_seed = proto.seed_prototypes * w[None, :]
    p_seed_norm = np.linalg.norm(p_seed, axis=1, keepdims=True)
    p_seed = np.where(p_seed_norm > 1e-6, p_seed / np.maximum(p_seed_norm, 1e-6), 0.0)

    f_sub = flat_feats * w[:, None]
    f_norm = np.linalg.norm(f_sub, axis=0, keepdims=True)
    f_sub = np.where(f_norm > 1e-6, f_sub / np.maximum(f_norm, 1e-6), 0.0)
    seed_sim = np.max(p_seed @ f_sub, axis=0)

    if proto.working_adapted:
        work_sim = proto.working_prototype @ flat_feats
    else:
        p_work = _l2_normalize_vec(proto.working_prototype * w)
        work_sim = p_work @ f_sub
    return seed_sim, work_sim, True


def extract_fast_crop_features(
    work_rgb: np.ndarray,
    work_mask: np.ndarray,
) -> np.ndarray:
    """Extract fast illumination-normalized multi-scale Lab + gradient features ``(C, H, W)``."""
    lab = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    mask_bool = np.asarray(work_mask, dtype=bool)
    if np.any(mask_bool):
        l_vals = lab[:, :, 0][mask_bool]
        l_mean = float(l_vals.mean())
        l_std = max(12.0, float(l_vals.std()))
        a_center = float(np.median(lab[:, :, 1][mask_bool]))
        b_center = float(np.median(lab[:, :, 2][mask_bool]))
    else:
        l_mean = 128.0
        l_std = 32.0
        a_center = 128.0
        b_center = 128.0

    l_norm = (lab[:, :, 0] - l_mean) / l_std
    a_norm = (lab[:, :, 1] - a_center) / 20.0
    b_norm = (lab[:, :, 2] - b_center) / 20.0
    base = np.stack([l_norm, a_norm, b_norm], axis=-1)  # (H, W, 3)

    smooth_fine = cv2.GaussianBlur(base, (0, 0), sigmaX=1.4, sigmaY=1.4)
    smooth_coarse = cv2.GaussianBlur(base, (0, 0), sigmaX=3.5, sigmaY=3.5)

    gx = cv2.Sobel(l_norm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(l_norm, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    if np.any(mask_bool):
        g_scale = max(0.25, float(np.percentile(grad_mag[mask_bool], 90)))
    else:
        g_scale = 1.0
    grad_norm = np.clip(grad_mag / g_scale, 0.0, 2.0)
    local_detail = np.linalg.norm(smooth_fine - smooth_coarse, axis=-1)

    stacked = np.concatenate(
        [
            base,
            smooth_fine,
            0.75 * smooth_coarse,
            0.45 * grad_norm[..., None],
            0.45 * local_detail[..., None],
        ],
        axis=-1,
    )  # (H, W, 11)
    chw = np.transpose(stacked, (2, 0, 1)).astype(np.float32, copy=False)
    if np.any(mask_bool):
        fg_mean = chw[:, mask_bool].mean(axis=1, keepdims=True)[:, :, None]
        chw = chw - 0.25 * fg_mean
    return _l2_normalize_channels(chw)


def postprocess_dino_crop_tensor(
    raw_feats: Any,
    crop: InstanceCrop,
    *,
    feature_backend: str,
) -> np.ndarray:
    """Normalize, upsample, and optionally fuse DINOv3 crop features with fast features."""
    import torch

    wh, ww = crop.work_mask.shape
    if isinstance(raw_feats, torch.Tensor):
        feat_np = raw_feats.detach().cpu().float().numpy()
    else:
        feat_np = np.asarray(raw_feats, dtype=np.float32)
    if feat_np.ndim == 4:
        feat_np = feat_np[-2:].mean(axis=0) if feat_np.shape[0] >= 2 else feat_np[0]
    if feat_np.ndim != 3:
        raise ValueError(
            f"Expected 3D or 4D feature tensor ([L,] C, gh, gw), received {feat_np.shape}."
        )
    C, gh, gw = feat_np.shape
    grid_mask = (
        cv2.resize(
            crop.work_mask.astype(np.uint8),
            (gw, gh),
            interpolation=cv2.INTER_NEAREST,
        )
        > 0
    )
    if np.any(grid_mask):
        fg_mean = feat_np[:, grid_mask].mean(axis=1, keepdims=True)[:, :, None]
    else:
        fg_mean = feat_np.mean(axis=(1, 2), keepdims=True)
    debiased = _l2_normalize_channels(feat_np - 0.35 * fg_mean)
    if (gh, gw) != (wh, ww):
        hwc = np.transpose(debiased, (1, 2, 0))
        if C <= 512:
            up_hwc = cv2.resize(hwc, (ww, wh), interpolation=cv2.INTER_LINEAR)
            if up_hwc.ndim == 2:
                up_hwc = up_hwc[:, :, None]
        else:
            chunks = [
                cv2.resize(
                    hwc[:, :, i : i + 256],
                    (ww, wh),
                    interpolation=cv2.INTER_LINEAR,
                )
                for i in range(0, C, 256)
            ]
            up_hwc = np.concatenate(
                [c[:, :, None] if c.ndim == 2 else c for c in chunks], axis=-1
            )
        dino_feats = _l2_normalize_channels(np.transpose(up_hwc, (2, 0, 1)))
    else:
        dino_feats = debiased

    if feature_backend == "dino":
        return dino_feats

    fast_feats = extract_fast_crop_features(crop.work_rgb, crop.work_mask)
    fused = np.concatenate([0.82 * dino_feats, 0.58 * fast_feats], axis=0)
    return _l2_normalize_channels(fused)


def guided_filter_probabilities(
    guide_rgb: np.ndarray,
    probs: np.ndarray,
    domain_mask: np.ndarray,
    *,
    radius: int = 4,
    eps: float = 1e-3,
) -> np.ndarray:
    """Edge-preserving O(1) guided image filter on multi-part probabilities ``(K, H, W)``."""
    K, H, W = probs.shape
    if K == 0 or radius <= 0 or H < 4 or W < 4:
        return probs.copy()
    ksize = (2 * int(radius) + 1, 2 * int(radius) + 1)
    guide = cv2.cvtColor(guide_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    mean_i = cv2.boxFilter(guide, cv2.CV_32F, ksize, borderType=cv2.BORDER_REPLICATE)
    corr_i = cv2.boxFilter(
        guide * guide, cv2.CV_32F, ksize, borderType=cv2.BORDER_REPLICATE
    )
    var_i = np.maximum(0.0, corr_i - mean_i * mean_i)

    refined = np.zeros_like(probs, dtype=np.float32)
    for k in range(K):
        p = probs[k].astype(np.float32, copy=False)
        mean_p = cv2.boxFilter(p, cv2.CV_32F, ksize, borderType=cv2.BORDER_REPLICATE)
        corr_ip = cv2.boxFilter(
            guide * p, cv2.CV_32F, ksize, borderType=cv2.BORDER_REPLICATE
        )
        cov_ip = corr_ip - mean_i * mean_p
        a = cov_ip / (var_i + float(eps))
        b = mean_p - a * mean_i
        mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize, borderType=cv2.BORDER_REPLICATE)
        mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize, borderType=cv2.BORDER_REPLICATE)
        refined[k] = np.clip(mean_a * guide + mean_b, 0.0, 1.0)

    mask_bool = np.asarray(domain_mask, dtype=bool)
    refined[:, ~mask_bool] = 0.0
    denom = np.sum(refined, axis=0, keepdims=True)
    valid = (denom > 1e-6) & mask_bool[None, :, :]
    out = np.where(valid, refined / np.maximum(denom, 1e-6), probs)
    out[:, ~mask_bool] = 0.0
    return out.astype(np.float32, copy=False)


def select_diverse_prototypes(
    fg_features: np.ndarray,
    max_prototypes: int = 4,
) -> np.ndarray:
    """Deterministically select up to ``max_prototypes`` diverse L2-normalized prototypes."""
    # fg_features: (C, N), L2-normalized columns.
    C, N = fg_features.shape
    if N == 0:
        return np.zeros((1, C), dtype=np.float32)
    mean_proto = _l2_normalize_vec(fg_features.mean(axis=1))
    if N <= 4 or max_prototypes <= 1:
        return mean_proto[None, :]

    chosen: List[np.ndarray] = [mean_proto]
    min_dist = 1.0 - (mean_proto @ fg_features)  # cosine distance (N,)
    for _ in range(max_prototypes - 1):
        idx = int(np.argmax(min_dist))
        if float(min_dist[idx]) < 0.08:
            break
        cand = _l2_normalize_vec(fg_features[:, idx])
        # Refine prototype as mean of its local neighborhood for noise robustness.
        sims = cand @ fg_features
        top_mask = sims >= max(0.75, float(np.percentile(sims, 80)))
        if np.any(top_mask):
            cand = _l2_normalize_vec(fg_features[:, top_mask].mean(axis=1))
        chosen.append(cand)
        min_dist = np.minimum(min_dist, 1.0 - (cand @ fg_features))
    return np.stack(chosen, axis=0).astype(np.float32, copy=False)


def potts_smooth_probabilities(
    guide_rgb: np.ndarray,
    probs: np.ndarray,
    domain_mask: np.ndarray,
    part_labels: Sequence[str],
    *,
    iterations: int = 2,
    weight: float = 0.25,
) -> np.ndarray:
    """Contrast-sensitive multi-label Potts smoothing with anatomical head-tail non-adjacency."""
    K, H, W = probs.shape
    if K < 2 or iterations <= 0 or weight <= 0.0 or H < 3 or W < 3:
        return probs
    mask_bool = np.asarray(domain_mask, dtype=bool)
    gray = cv2.cvtColor(guide_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    wx = np.exp(-18.0 * np.square(gray[:, 1:] - gray[:, :-1])).astype(np.float32)
    wy = np.exp(-18.0 * np.square(gray[1:, :] - gray[:-1, :])).astype(np.float32)
    mx_pair = (mask_bool[:, 1:] & mask_bool[:, :-1]).astype(np.float32)
    my_pair = (mask_bool[1:, :] & mask_bool[:-1, :]).astype(np.float32)
    wx *= mx_pair
    wy *= my_pair

    # Build compatibility matrices:
    # 1. Repulsion (-0.65) between incompatible head <-> tail neighbors when torso exists.
    # 2. Same-label attraction (+0.35) only among axial trunk/head classes inside deep,
    #    ambiguous interior pixels so torso never erodes minority limbs/tail/wings!
    coarse_roles = [
        ""
        if lbl == UNASSIGNED_PART
        else infer_part_from_keypoint_name(lbl, granularity="coarse")
        for lbl in part_labels
    ]
    has_torso_role = "torso" in coarse_roles
    repel = np.zeros((K, K), dtype=np.float32)
    same_axial = np.zeros((K, K), dtype=np.float32)
    for i in range(K):
        if coarse_roles[i] in {"head", "torso"}:
            same_axial[i, i] = 0.35
        if has_torso_role:
            for j in range(K):
                if (coarse_roles[i] == "head" and coarse_roles[j] == "tail") or (
                    coarse_roles[i] == "tail" and coarse_roles[j] == "head"
                ):
                    repel[i, j] = -0.65

    edt_dom = cv2.distanceTransform(mask_bool.astype(np.uint8), cv2.DIST_L2, 5)
    thick_gate = np.clip((edt_dom - 5.0) / 3.0, 0.0, 1.0).astype(np.float32)
    sorted_p = np.sort(probs, axis=0)
    margin = sorted_p[-1] - sorted_p[-2]
    ambig_gate = np.clip((0.22 - margin) / 0.22, 0.0, 1.0).astype(np.float32)
    axial_gate = thick_gate * ambig_gate

    cur = np.clip(probs.astype(np.float32, copy=True), 1e-6, 1.0)
    log_unary = np.log(cur)
    for _ in range(int(iterations)):
        msg = np.zeros_like(cur)
        msg[:, :, 1:] += cur[:, :, :-1] * wx[None, :, :]
        msg[:, :, :-1] += cur[:, :, 1:] * wx[None, :, :]
        msg[:, 1:, :] += cur[:, :-1, :] * wy[None, :, :]
        msg[:, :-1, :] += cur[:, 1:, :] * wy[None, :, :]
        repel_term = np.tensordot(repel, msg, axes=([1], [0]))
        axial_term = np.tensordot(same_axial, msg, axes=([1], [0]))
        logits = log_unary + float(weight) * (
            repel_term + axial_gate[None, :, :] * axial_term
        )
        logits -= np.max(logits, axis=0, keepdims=True)
        exp_l = np.exp(np.clip(logits, -20.0, 0.0))
        exp_l[:, ~mask_bool] = 0.0
        denom = np.sum(exp_l, axis=0, keepdims=True)
        cur = np.where(denom > 1e-8, exp_l / np.maximum(denom, 1e-8), cur)
    cur[:, ~mask_bool] = 0.0
    return cur.astype(np.float32, copy=False)


def merge_posture_archetypes(
    existing: Sequence[Tuple[float, float, float, float, float, float, float]],
    incoming: Sequence[Tuple[float, float, float, float, float, float, float]],
    max_slots: int = 4,
) -> Tuple[Tuple[float, float, float, float, float, float, float], ...]:
    """Maintain up to ``max_slots`` distinct posture-indexed spatial priors."""
    slots = list(existing)
    for cand in incoming:
        c_ar, c_tr = cand[0], cand[1]
        matched_i = -1
        best_d2 = 1e9
        for i, sl in enumerate(slots):
            d2 = ((c_ar - sl[0]) / 0.45) ** 2 + ((c_tr - sl[1]) / 0.20) ** 2
            if d2 < best_d2:
                best_d2 = d2
                matched_i = i
        if matched_i >= 0 and best_d2 < 1.0:
            prev_s = slots[matched_i]
            slots[matched_i] = tuple(  # type: ignore[assignment]
                0.5 * (prev_s[k] + cand[k]) for k in range(7)
            )
        elif len(slots) < max_slots:
            slots.append(cand)
        elif matched_i >= 0:
            slots[matched_i] = cand
    return tuple(slots)


def fit_ridge_seed_probe(
    feats: np.ndarray,
    pose: BodyFramePose,
    work_mask: np.ndarray,
    part_labels: Sequence[str],
    seed_mask_by_label: Mapping[str, np.ndarray],
) -> Optional[np.ndarray]:
    """Fit closed-form L2-regularized linear probe ``W`` ``(K, C+4)`` over seed pixels."""
    K = len(part_labels)
    if K < 2:
        return None
    fg = np.asarray(work_mask, dtype=bool)
    n_fg = int(np.count_nonzero(fg))
    if n_fg < 12:
        return None
    f_fg = feats[:, fg]  # (C, N)
    u_fg = (0.35 * pose.u_map[fg])[None, :]
    v_fg = (0.25 * pose.v_map[fg])[None, :]
    t_fg = (0.35 * pose.thickness_map[fg])[None, :]
    bias_fg = np.full((1, n_fg), 0.25, dtype=np.float32)
    X = np.concatenate([f_fg, u_fg, v_fg, t_fg, bias_fg], axis=0).astype(
        np.float64, copy=False
    )  # (D, N)
    Y = np.full((n_fg, K), -1.0 / float(max(1, K - 1)), dtype=np.float64)
    labeled_any = False
    for k, pname in enumerate(part_labels):
        pm = seed_mask_by_label.get(pname)
        if pm is None:
            continue
        sel = pm[fg]
        if np.any(sel):
            Y[sel, :] = -1.0 / float(max(1, K - 1))
            Y[sel, k] = 1.0
            labeled_any = True
    if not labeled_any:
        return None
    D = X.shape[0]
    lam = max(1.0, 0.22 * float(n_fg))
    gram = X @ X.T + lam * np.eye(D, dtype=np.float64)
    rhs = X @ Y  # (D, K)
    try:
        W_t = np.linalg.solve(gram, rhs)  # (D, K)
    except np.linalg.LinAlgError:
        return None
    return W_t.T.astype(np.float32)  # (K, D)


def build_prototype_from_mask(
    *,
    part_label: str,
    part_work_mask: np.ndarray,
    instance_work_mask: np.ndarray,
    features: np.ndarray,
    pose: BodyFramePose,
    is_unassigned: bool = False,
    coat_l_mean: float = 128.0,
) -> Optional[BodyPartPrototype]:
    pmask = np.asarray(part_work_mask, dtype=bool) & np.asarray(
        instance_work_mask, dtype=bool
    )
    inst_area = max(1, int(np.count_nonzero(instance_work_mask)))
    part_area = int(np.count_nonzero(pmask))
    if part_area == 0:
        return None

    fg_feats = features[:, pmask]  # (C, N)
    seed_protos = select_diverse_prototypes(
        fg_feats, max_prototypes=5 if is_unassigned else 4
    )
    working = _l2_normalize_vec(fg_feats.mean(axis=1))
    u_vals = pose.u_map[pmask]
    v_vals = pose.v_map[pmask]
    t_vals = pose.thickness_map[pmask]
    mu = float(u_vals.mean())
    su = max(0.16, float(u_vals.std()) + 0.08)
    mv = float(v_vals.mean())
    sv = max(0.20, float(v_vals.std()) + 0.10)
    mt = float(t_vals.mean())
    st = max(0.15, float(t_vals.std()) + 0.08)
    arch = (float(pose.aspect_ratio), float(pose.tortuosity), mu, su, mv, sv, mt)
    return BodyPartPrototype(
        part_label=part_label,
        seed_prototypes=seed_protos,
        working_prototype=working,
        mean_u=mu,
        std_u=su,
        mean_v=mv,
        std_v=sv,
        mean_thickness=mt,
        std_thickness=st,
        seed_area_ratio=float(part_area) / float(inst_area),
        is_unassigned=is_unassigned,
        coat_l_mean=float(coat_l_mean),
        inherited_cross_instance=False,
        working_adapted=True,
        seed_aspect_ratio=float(pose.aspect_ratio),
        seed_tortuosity=float(pose.tortuosity),
        posture_archetypes=(arch,),
    )


def merge_prototype_lists(
    existing: Sequence[BodyPartPrototype],
    incoming: Sequence[BodyPartPrototype],
) -> List[BodyPartPrototype]:
    if not existing:
        return list(incoming)
    by_name: Dict[str, BodyPartPrototype] = {p.part_label: p for p in existing}
    for inc in incoming:
        prev = by_name.get(inc.part_label)
        if prev is None:
            by_name[inc.part_label] = inc
            continue
        combined_seeds = np.concatenate(
            [prev.seed_prototypes, inc.seed_prototypes], axis=0
        )
        if combined_seeds.shape[0] > 6:
            combined_seeds = select_diverse_prototypes(combined_seeds.T, 6)
        merged_archs = merge_posture_archetypes(
            prev.posture_archetypes, inc.posture_archetypes
        )
        by_name[inc.part_label] = BodyPartPrototype(
            part_label=inc.part_label,
            seed_prototypes=combined_seeds,
            working_prototype=inc.working_prototype,
            mean_u=0.5 * (prev.mean_u + inc.mean_u),
            std_u=0.5 * (prev.std_u + inc.std_u),
            mean_v=0.5 * (prev.mean_v + inc.mean_v),
            std_v=0.5 * (prev.std_v + inc.std_v),
            mean_thickness=0.5 * (prev.mean_thickness + inc.mean_thickness),
            std_thickness=0.5 * (prev.std_thickness + inc.std_thickness),
            seed_area_ratio=0.5 * (prev.seed_area_ratio + inc.seed_area_ratio),
            is_unassigned=prev.is_unassigned or inc.is_unassigned,
            coat_l_mean=0.5 * (prev.coat_l_mean + inc.coat_l_mean),
            inherited_cross_instance=prev.inherited_cross_instance
            and inc.inherited_cross_instance,
            working_adapted=prev.working_adapted or inc.working_adapted,
            seed_aspect_ratio=0.5 * (prev.seed_aspect_ratio + inc.seed_aspect_ratio),
            seed_tortuosity=0.5 * (prev.seed_tortuosity + inc.seed_tortuosity),
            posture_archetypes=merged_archs,
        )
    return list(by_name.values())


def project_temporal_prior(
    prev_state: Optional[TemporalInstanceState],
    part_labels: Sequence[str],
    pose: BodyFramePose,
    work_mask: np.ndarray,
    *,
    temporal_prior_weight: float,
) -> Optional[np.ndarray]:
    if prev_state is None or temporal_prior_weight <= 0.0:
        return None
    if tuple(part_labels) != prev_state.part_labels:
        return None

    p_pose = prev_state.pose
    K = len(part_labels)
    wh, ww = work_mask.shape
    warped = np.zeros((K, wh, ww), dtype=np.float32)

    # On curved/coiled postures (C-turn, U-turn), project via intrinsic 1D geodesic u profile
    # so temporal probability mass bends smoothly along the spine instead of clipping outside.
    if pose.tortuosity > 1.20 or p_pose.tortuosity > 1.20:
        prev_fg = np.sum(prev_state.work_probs, axis=0) > 1e-4
        if not np.any(prev_fg):
            return None
        prev_u = prev_state.u_grid[prev_fg]
        bins = np.linspace(-0.95, 0.95, 17)
        centers = 0.5 * (bins[:-1] + bins[1:])
        cur_u_fg = pose.u_map[work_mask]
        for k in range(K):
            p_vals = prev_state.work_probs[k][prev_fg]
            prof = np.zeros(len(centers), dtype=np.float32)
            valid_b = np.zeros(len(centers), dtype=bool)
            for b_idx in range(len(centers)):
                in_bin = (prev_u >= bins[b_idx]) & (prev_u <= bins[b_idx + 1])
                if np.any(in_bin):
                    prof[b_idx] = float(p_vals[in_bin].mean())
                    valid_b[b_idx] = True
            if not np.any(valid_b):
                continue
            interp_fg = np.interp(cur_u_fg, centers[valid_b], prof[valid_b]).astype(
                np.float32
            )
            warped[k][work_mask] = interp_fg
        return warped

    # Warp previous probabilities into current canonical (u, v) coordinates via affine map!
    u_cur = pose.u_map
    v_cur = pose.v_map
    map_x = (
        p_pose.centroid_x
        + p_pose.axial_vec[0] * (u_cur * p_pose.axial_scale)
        + p_pose.lateral_vec[0] * (v_cur * p_pose.lateral_scale)
    ).astype(np.float32)
    map_y = (
        p_pose.centroid_y
        + p_pose.axial_vec[1] * (u_cur * p_pose.axial_scale)
        + p_pose.lateral_vec[1] * (v_cur * p_pose.lateral_scale)
    ).astype(np.float32)

    for k in range(K):
        warped[k] = cv2.remap(
            prev_state.work_probs[k],
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
    warped[:, ~work_mask] = 0.0
    return warped


def default_unsupervised_part_names(
    k: int, part_names: Sequence[str] = ()
) -> List[str]:
    if len(part_names) == k:
        return list(part_names)
    if k == 2:
        return ["anterior", "posterior"]
    if k == 3:
        return ["head", "torso", "tail"]
    if k == 4:
        return ["head", "anterior_torso", "posterior_torso", "tail"]
    return [f"part_{idx + 1}" for idx in range(k)]


def score_seeded_parts(
    inst_label: str,
    crop: InstanceCrop,
    feats: np.ndarray,
    pose: BodyFramePose,
    kps_work: Mapping[str, Tuple[float, float]],
    *,
    config: BodyPartSegmentationConfig,
    instance_prototypes: Dict[str, List[BodyPartPrototype]],
    shared_prototypes: Sequence[BodyPartPrototype],
    instance_ridge_probes: Mapping[str, Tuple[Tuple[str, ...], np.ndarray, float]],
    temporal_states: Mapping[str, TemporalInstanceState],
) -> Tuple[List[str], np.ndarray, Optional[List[BodyPartPrototype]]]:
    protos = instance_prototypes.get(inst_label)
    if not protos and config.share_seed_across_instances:
        protos = [
            BodyPartPrototype(
                part_label=p.part_label,
                seed_prototypes=p.seed_prototypes.copy(),
                working_prototype=p.working_prototype.copy(),
                mean_u=p.mean_u,
                std_u=p.std_u,
                mean_v=p.mean_v,
                std_v=p.std_v,
                mean_thickness=p.mean_thickness,
                std_thickness=p.std_thickness,
                seed_area_ratio=p.seed_area_ratio,
                is_unassigned=p.is_unassigned,
                coat_l_mean=p.coat_l_mean,
                inherited_cross_instance=True,
                working_adapted=False,
                seed_aspect_ratio=p.seed_aspect_ratio,
                seed_tortuosity=p.seed_tortuosity,
                posture_archetypes=p.posture_archetypes,
            )
            for p in shared_prototypes
        ]
        instance_prototypes[inst_label] = protos
    if not protos:
        return [], np.zeros((0, *crop.work_mask.shape), dtype=np.float32), None

    wh, ww = crop.work_mask.shape
    K = len(protos)
    part_labels = [p.part_label for p in protos]
    flat_feats = feats.reshape(feats.shape[0], -1)  # (C, H*W)
    work_l_mean = foreground_lab_l_mean(crop.work_rgb, crop.work_mask)
    real_proto_t = [p.mean_thickness for p in protos if not p.is_unassigned]
    has_thin_proto = (
        bool(real_proto_t)
        and min(real_proto_t) < 0.23
        and (max(real_proto_t) - min(real_proto_t)) > 0.14
    )
    fg_u_vals = pose.u_map[crop.work_mask]
    has_thin_tail_proto = any(
        not p.is_unassigned
        and p.mean_thickness < 0.20
        and p.mean_u < -0.25
        and infer_part_from_keypoint_name(p.part_label, granularity="coarse") == "tail"
        for p in protos
    )
    sec_width: Optional[np.ndarray] = None
    if has_thin_tail_proto:
        sec_r = max(2, int(round(0.08 * min(wh, ww))))
        sec_width = cv2.dilate(
            pose.thickness_map,
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * sec_r + 1, 2 * sec_r + 1)
            ),
        )
    target_has_thin_tail = False
    if not has_thin_proto and fg_u_vals.size >= 16:
        raw_t_s = pose.thickness_map[crop.work_mask]
        neg_pole_s = fg_u_vals <= float(np.percentile(fg_u_vals, 18))
        pos_pole_s = fg_u_vals >= float(np.percentile(fg_u_vals, 82))
        if np.any(neg_pole_s) and np.any(pos_pole_s):
            target_has_thin_tail = (
                float(raw_t_s[neg_pole_s].mean()) < 0.20
                and float(raw_t_s[pos_pole_s].mean() - raw_t_s[neg_pole_s].mean())
                > 0.14
            )

    logits = np.zeros((K, wh, ww), dtype=np.float32)
    for idx, proto in enumerate(protos):
        seed_sim_1d, work_sim_1d, is_cross = prototype_pixel_similarity(
            proto, flat_feats, work_l_mean=work_l_mean
        )
        seed_sim = seed_sim_1d.reshape(wh, ww)
        work_sim = work_sim_1d.reshape(wh, ww)
        if is_cross and proto.working_adapted:
            app_score = 0.45 * seed_sim + 0.55 * work_sim
        else:
            app_score = 0.72 * seed_sim + 0.28 * work_sim

        # Select nearest posture-indexed spatial archetype when multi-view seeds exist.
        if len(proto.posture_archetypes) >= 2:
            best_arch = min(
                proto.posture_archetypes,
                key=lambda a: ((pose.aspect_ratio - a[0]) / 0.75) ** 2
                + ((pose.tortuosity - a[1]) / 0.30) ** 2,
            )
            ref_ar, _ref_tr, base_mu, base_su, base_mv, base_sv, base_mt = best_arch
        else:
            ref_ar = proto.seed_aspect_ratio
            base_mu = proto.mean_u
            base_su = proto.std_u
            base_mv = proto.mean_v
            base_sv = proto.std_v
            base_mt = proto.mean_thickness

        eff_mean_u = base_mu
        eff_std_u = base_su
        ar_ratio = pose.aspect_ratio / max(1.0, ref_ar)
        if target_has_thin_tail:
            ar_ratio = max(ar_ratio, 1.85)
        if (
            not proto.is_unassigned
            and ar_ratio > 1.25
            and base_mu > 0.15
            and infer_part_from_keypoint_name(proto.part_label, granularity="coarse")
            == "head"
        ):
            stretch = min(2.2, ar_ratio)
            eff_mean_u = 1.0 - (1.0 - base_mu) / stretch
            eff_std_u = max(0.16, base_su / stretch)

        du = (pose.u_map - eff_mean_u) / max(eff_std_u, 0.14)
        dv = (pose.v_map - base_mv) / max(base_sv, 0.18)
        dt = (pose.thickness_map - base_mt) / max(proto.std_thickness, 0.15)
        thick_w = (0.65 if is_cross else 0.35) if has_thin_proto else 0.12
        canon_score = -0.5 * (du * du + 0.75 * dv * dv + thick_w * dt * dt)
        if not proto.is_unassigned and sec_width is not None and has_thin_tail_proto:
            p_coarse = infer_part_from_keypoint_name(
                proto.part_label, granularity="coarse"
            )
            if p_coarse == "tail" and base_mt < 0.20:
                over_sec = np.maximum(0.0, sec_width - (base_mt + 0.16))
                canon_score = canon_score - 2.6 * (over_sec / 0.18) ** 2
            elif p_coarse == "torso" and base_mt > 0.30:
                caudal_gate = np.clip(-pose.u_map / 0.25, 0.0, 1.0)
                under_sec = np.maximum(0.0, (base_mt - 0.14) - sec_width)
                canon_score = canon_score - 3.0 * caudal_gate * (under_sec / 0.15) ** 2
        # Mildly relax canonical spatial penalty for catch-all unassigned remainder.
        canon_mult = 0.35 if proto.is_unassigned else (1.35 if is_cross else 1.0)
        app_mult = 2.1 if (is_cross and not proto.working_adapted) else 3.2

        logits[idx] = (
            config.appearance_weight * app_mult * app_score
            + config.canonical_prior_weight * canon_mult * canon_score
        )

    # Optional closed-form ridge seed probe boost on matching-albedo, comparable-posture crops!
    if config.use_ridge_seed_probe and config.ridge_probe_weight > 0.0:
        probe_entry = instance_ridge_probes.get(inst_label)
        if probe_entry is not None:
            p_labels, w_ridge, p_l_mean = probe_entry
            ref_ar0 = protos[0].seed_aspect_ratio
            if (
                p_labels == tuple(part_labels)
                and w_ridge.shape[1] == feats.shape[0] + 4
                and abs(float(work_l_mean) - float(p_l_mean)) <= 35.0
                and 0.65 * ref_ar0 <= pose.aspect_ratio <= 1.60 * ref_ar0
            ):
                n_pix = wh * ww
                x_all = np.concatenate(
                    [
                        flat_feats,
                        (0.35 * pose.u_map.reshape(1, n_pix)),
                        (0.25 * pose.v_map.reshape(1, n_pix)),
                        (0.35 * pose.thickness_map.reshape(1, n_pix)),
                        np.full((1, n_pix), 0.25, dtype=np.float32),
                    ],
                    axis=0,
                )
                ridge_scores = (w_ridge @ x_all).reshape(K, wh, ww)
                logits += config.ridge_probe_weight * ridge_scores

    # Optional keypoint geodesic boost if keypoints exist and match seeded part names!
    if kps_work and config.keypoint_boost_weight > 0.0:
        kp_seeds_by_part: Dict[str, np.ndarray] = {}
        for kp_name, (kx, ky) in kps_work.items():
            mapped = config.keypoint_part_map.get(
                kp_name.strip().lower()
            ) or infer_part_from_keypoint_name(
                kp_name, granularity=config.keypoint_granularity
            )
            matched_label = next(
                (
                    pl
                    for pl in part_labels
                    if pl != UNASSIGNED_PART
                    and (
                        pl.lower() == mapped.lower()
                        or mapped.lower() in pl.lower()
                        or pl.lower() in mapped.lower()
                    )
                ),
                None,
            )
            if matched_label is None:
                continue
            sm = kp_seeds_by_part.setdefault(
                matched_label, np.zeros((wh, ww), dtype=bool)
            )
            cv2.circle(sm.view(np.uint8), (int(round(kx)), int(round(ky))), 2, 1, -1)
            sm &= crop.work_mask
        if kp_seeds_by_part:
            matched_names = list(kp_seeds_by_part.keys())
            edge_map = _compute_crop_edge_strength(crop.work_rgb, crop.work_mask)
            g_dists = compute_masked_geodesic_distances(
                [kp_seeds_by_part[n] for n in matched_names],
                crop.work_mask,
                edge_strength=edge_map,
                edge_weight=config.geodesic_edge_weight,
                bridge_occluder_gaps=True,
            )
            scale_len = max(6.0, 0.65 * pose.axial_scale)
            for m_idx, m_name in enumerate(matched_names):
                p_idx = part_labels.index(m_name)
                d_norm = np.where(
                    np.isfinite(g_dists[m_idx]),
                    g_dists[m_idx] / scale_len,
                    3.0,
                )
                logits[p_idx] += config.keypoint_boost_weight * np.exp(-0.8 * d_norm)

    temp_prior = project_temporal_prior(
        temporal_states.get(inst_label),
        part_labels,
        pose,
        crop.work_mask,
        temporal_prior_weight=config.temporal_prior_weight,
    )
    if temp_prior is not None:
        logits += config.temporal_prior_weight * 1.8 * temp_prior

    # Softmax across candidate parts strictly inside work_mask.
    logits_shifted = logits - np.max(logits, axis=0, keepdims=True)
    exp_l = np.exp(np.clip(logits_shifted, -20.0, 0.0))
    exp_l[:, ~crop.work_mask] = 0.0
    denom = np.sum(exp_l, axis=0, keepdims=True)
    probs = np.where(denom > 1e-8, exp_l / np.maximum(denom, 1e-8), 0.0).astype(
        np.float32
    )
    return part_labels, probs, protos


def score_keypoint_guided_parts(
    inst_label: str,
    crop: InstanceCrop,
    feats: np.ndarray,
    pose: BodyFramePose,
    kps_work: Mapping[str, Tuple[float, float]],
    *,
    config: BodyPartSegmentationConfig,
    temporal_states: Mapping[str, TemporalInstanceState],
    skeleton_edges: Optional[Sequence[Tuple[str, str]]] = None,
) -> Tuple[List[str], np.ndarray]:
    wh, ww = crop.work_mask.shape
    geom = _build_keypoint_guided_seed_geometry(
        crop.work_mask,
        pose,
        kps_work,
        keypoint_part_map=config.keypoint_part_map,
        keypoint_granularity=config.keypoint_granularity,
        skeleton_edges=skeleton_edges,
    )
    if geom is None:
        return [], np.zeros((0, wh, ww), dtype=np.float32)

    part_labels = geom.part_labels
    grouped_pts = geom.grouped_pts
    seed_masks = geom.seed_masks
    local_width = geom.local_width
    limb_width = geom.limb_width
    radius = geom.radius
    cran_depth = geom.cran_depth
    neck_raw_pts = geom.neck_raw_pts
    cervical_plane = geom.cervical_plane
    has_torso = geom.has_torso
    has_head = geom.has_head

    edge_map = _compute_crop_edge_strength(crop.work_rgb, crop.work_mask)
    geo_dists = compute_masked_geodesic_distances(
        seed_masks,
        crop.work_mask,
        edge_strength=edge_map,
        edge_weight=config.geodesic_edge_weight,
        bridge_occluder_gaps=True,
    )

    # Combine masked geodesic proximity + local seed appearance affinity + appendage thickness barrier!
    K = len(part_labels)
    flat_feats = feats.reshape(feats.shape[0], -1)
    scale_len = max(5.0, 0.45 * (pose.axial_scale + pose.lateral_scale))
    logits = np.zeros((K, wh, ww), dtype=np.float32)

    trunk_seed_t = 0.0
    if has_torso:
        torso_idx = part_labels.index("torso")
        torso_sm = seed_masks[torso_idx]
        trunk_seed_t = float(local_width[torso_sm].mean()) if np.any(torso_sm) else 0.75

    grid_yy: Optional[np.ndarray] = None
    grid_xx: Optional[np.ndarray] = None
    if has_head and has_torso and neck_raw_pts:
        grid_yy, grid_xx = np.indices((wh, ww), dtype=np.float32)

    for idx, sm in enumerate(seed_masks):
        pname = part_labels[idx]
        p_low = pname.lower()
        is_limb = p_low == "limbs" or "limb" in p_low
        is_tail = p_low == "tail" or p_low.endswith("_tail")

        d_slice = geo_dists[idx]
        # Fallback Euclidean distance only for disconnected foreground mask islands!
        unreachable = crop.work_mask & ~np.isfinite(d_slice)
        if np.any(unreachable):
            pts = grouped_pts[pname]
            u_ys, u_xs = np.nonzero(unreachable)
            min_euc = np.min(
                np.stack(
                    [np.hypot(u_xs - px, u_ys - py) for px, py in pts],
                    axis=0,
                ),
                axis=0,
            )
            d_slice = d_slice.copy()
            d_slice[unreachable] = min_euc * 1.35

        if np.any(sm):
            loc_proto = _l2_normalize_vec(feats[:, sm].mean(axis=1))
            app_sim = (loc_proto @ flat_feats).reshape(wh, ww)
            part_seed_t_raw = float(pose.thickness_map[sm].mean())
        else:
            app_sim = np.zeros((wh, ww), dtype=np.float32)
            part_seed_t_raw = 0.20

        part_scale = (
            max(3.5, 0.36 * scale_len)
            if (is_limb and (has_torso or has_head))
            else scale_len
        )
        geo_score = -d_slice / part_scale

        score = 2.4 * geo_score + 0.85 * config.appearance_weight * app_sim
        if has_torso and is_limb and (trunk_seed_t - part_seed_t_raw) > 0.14:
            t_cap = min(0.35, part_seed_t_raw + 0.14)
            excess_t = np.maximum(0.0, limb_width - t_cap)
            score = (
                score - 4.4 * (trunk_seed_t - part_seed_t_raw) * (excess_t / 0.15) ** 2
            )
        elif has_torso and is_tail and (trunk_seed_t - part_seed_t_raw) > 0.16:
            t_cap = min(0.36, part_seed_t_raw + 0.15)
            excess_t = np.maximum(0.0, limb_width - t_cap)
            score = (
                score - 4.5 * (trunk_seed_t - part_seed_t_raw) * (excess_t / 0.16) ** 2
            )
        elif (
            pname == "head"
            and grid_xx is not None
            and grid_yy is not None
            and grouped_pts.get("head")
        ):
            r_head = max(3.0 * float(radius), 1.30 * cran_depth)
            min_d_head = np.min(
                np.stack(
                    [
                        np.hypot(grid_xx - hx, grid_yy - hy)
                        for hx, hy in grouped_pts["head"]
                    ],
                    axis=0,
                ),
                axis=0,
            )
            over_d = np.maximum(0.0, min_d_head - r_head)
            thick_gate = np.clip((local_width - 0.32) / 0.16, 0.0, 1.0)
            score = score - 3.2 * thick_gate * (over_d / max(4.0, 0.30 * r_head)) ** 2
            if cervical_plane is not None:
                sx_c, sy_c, ux_c, uy_c, d_ns_c = cervical_plane
                max_head_caudal = max(
                    0.0,
                    max(
                        (hx - sx_c) * ux_c + (hy - sy_c) * uy_c
                        for hx, hy in grouped_pts["head"]
                    ),
                )
                caudal_past = (grid_xx - sx_c) * ux_c + (grid_yy - sy_c) * uy_c
                caudal_over = np.maximum(
                    0.0, caudal_past - (max_head_caudal + 0.04 * d_ns_c)
                )
                score = score - 4.0 * (caudal_over / max(2.5, 0.16 * d_ns_c)) ** 2
        logits[idx] = score

    temp_prior = project_temporal_prior(
        temporal_states.get(inst_label),
        part_labels,
        pose,
        crop.work_mask,
        temporal_prior_weight=config.temporal_prior_weight,
    )
    if temp_prior is not None:
        logits += config.temporal_prior_weight * 1.4 * temp_prior

    logits[:, ~crop.work_mask] = -1e6
    logits_shifted = logits - np.max(logits, axis=0, keepdims=True)
    exp_l = np.exp(np.clip(logits_shifted, -20.0, 0.0))
    exp_l[:, ~crop.work_mask] = 0.0
    denom = np.sum(exp_l, axis=0, keepdims=True)
    probs = np.where(denom > 1e-8, exp_l / np.maximum(denom, 1e-8), 0.0).astype(
        np.float32
    )
    return part_labels, probs


def score_unsupervised_parts(
    inst_label: str,
    crop: InstanceCrop,
    feats: np.ndarray,
    pose: BodyFramePose,
    *,
    config: BodyPartSegmentationConfig,
    unsupervised_prototypes: Dict[str, List[BodyPartPrototype]],
    temporal_states: Mapping[str, TemporalInstanceState],
) -> Tuple[List[str], np.ndarray]:
    wh, ww = crop.work_mask.shape
    K = config.num_parts
    part_labels = default_unsupervised_part_names(K, config.part_names)
    existing_protos = unsupervised_prototypes.get(inst_label)

    if not existing_protos:
        # Deterministic initialization along canonical axial coordinate u (descending: head -> tail).
        fg_u = pose.u_map[crop.work_mask]
        quantiles = np.linspace(100.0, 0.0, K + 1)
        bounds = np.percentile(fg_u, quantiles)
        init_masks: List[np.ndarray] = []
        for idx in range(K):
            hi = bounds[idx]
            lo = bounds[idx + 1]
            if idx == K - 1:
                pm = crop.work_mask & (pose.u_map <= hi) & (pose.u_map >= lo - 1e-5)
            else:
                pm = crop.work_mask & (pose.u_map <= hi + 1e-5) & (pose.u_map > lo)
            init_masks.append(pm)

        # 3 deterministic EM-like appearance + canonical refinement iterations.
        flat_feats = feats.reshape(feats.shape[0], -1)
        cur_masks = init_masks
        for _ in range(3):
            iter_logits = np.full((K, wh, ww), -1e6, dtype=np.float32)
            for idx in range(K):
                pm = cur_masks[idx]
                if not np.any(pm):
                    continue
                proto = _l2_normalize_vec(feats[:, pm].mean(axis=1))
                sim = (proto @ flat_feats).reshape(wh, ww)
                mu_u = float(pose.u_map[pm].mean())
                sd_u = max(0.18, float(pose.u_map[pm].std()) + 0.08)
                mu_t = float(pose.thickness_map[pm].mean())
                sd_t = max(0.18, float(pose.thickness_map[pm].std()) + 0.08)
                canon = -0.5 * (
                    ((pose.u_map - mu_u) / sd_u) ** 2
                    + 0.35 * ((pose.thickness_map - mu_t) / sd_t) ** 2
                )
                iter_logits[idx] = 1.8 * sim + 1.1 * canon
            best_k = np.argmax(iter_logits, axis=0)
            cur_masks = [crop.work_mask & (best_k == idx) for idx in range(K)]

        built: List[BodyPartPrototype] = []
        for pname, pm in zip(part_labels, cur_masks):
            p_obj = build_prototype_from_mask(
                part_label=pname,
                part_work_mask=pm,
                instance_work_mask=crop.work_mask,
                features=feats,
                pose=pose,
            )
            if p_obj is not None:
                built.append(p_obj)
        if built:
            unsupervised_prototypes[inst_label] = built
            existing_protos = built

    if not existing_protos:
        return [], np.zeros((0, wh, ww), dtype=np.float32)

    part_labels = [p.part_label for p in existing_protos]
    flat_feats = feats.reshape(feats.shape[0], -1)
    K_eff = len(existing_protos)
    logits = np.zeros((K_eff, wh, ww), dtype=np.float32)
    for idx, proto in enumerate(existing_protos):
        sim = 0.65 * np.max(proto.seed_prototypes @ flat_feats, axis=0).reshape(
            wh, ww
        ) + 0.35 * (proto.working_prototype @ flat_feats).reshape(wh, ww)
        du = (pose.u_map - proto.mean_u) / max(proto.std_u, 0.16)
        dt = (pose.thickness_map - proto.mean_thickness) / max(
            proto.std_thickness, 0.16
        )
        logits[idx] = 2.0 * sim - 0.55 * (du * du + 0.35 * dt * dt)

    temp_prior = project_temporal_prior(
        temporal_states.get(inst_label),
        part_labels,
        pose,
        crop.work_mask,
        temporal_prior_weight=config.temporal_prior_weight,
    )
    if temp_prior is not None:
        logits += config.temporal_prior_weight * 1.5 * temp_prior

    logits[:, ~crop.work_mask] = -1e6
    logits_shifted = logits - np.max(logits, axis=0, keepdims=True)
    exp_l = np.exp(np.clip(logits_shifted, -20.0, 0.0))
    exp_l[:, ~crop.work_mask] = 0.0
    denom = np.sum(exp_l, axis=0, keepdims=True)
    probs = np.where(denom > 1e-8, exp_l / np.maximum(denom, 1e-8), 0.0).astype(
        np.float32
    )
    return part_labels, probs


def apply_area_guardrail_and_disjoint_assignment(
    part_labels: Sequence[str],
    crop_probs: np.ndarray,
    crop_rgb: np.ndarray,
    crop_mask: np.ndarray,
    prototypes: Optional[Sequence[BodyPartPrototype]],
    *,
    config: BodyPartSegmentationConfig,
    full_partition: bool,
    crf_refiner: Optional[Any] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """Convert probability maps on ``(crop_h, crop_w)`` into mutually exclusive masks inside ``crop_mask``."""
    K, _ch, _cw = crop_probs.shape
    if K == 0 or not np.any(crop_mask):
        return {}, {}

    probs = crop_probs.copy()
    if config.boundary_refine:
        probs = guided_filter_probabilities(
            crop_rgb,
            probs,
            crop_mask,
            radius=config.guided_radius,
            eps=config.guided_eps,
        )
    if config.potts_refine and K >= 2:
        probs = potts_smooth_probabilities(
            crop_rgb,
            probs,
            crop_mask,
            part_labels,
            iterations=config.potts_iterations,
            weight=config.potts_weight,
        )

    inst_area = int(np.count_nonzero(crop_mask))
    winners = np.argmax(probs, axis=0)
    part_masks: Dict[str, np.ndarray] = {}
    confidences: Dict[str, float] = {}

    proto_by_name = (
        {p.part_label: p for p in prototypes} if prototypes is not None else {}
    )
    unassigned_idx = (
        part_labels.index(UNASSIGNED_PART) if UNASSIGNED_PART in part_labels else -1
    )

    # Optional per-part CRF boundary snap on tight crop, re-arbitrated via score competition.
    if crf_refiner is not None:
        for k, pname in enumerate(part_labels):
            if pname == UNASSIGNED_PART:
                continue
            raw_m = crop_mask & (winners == k)
            if not np.any(raw_m):
                continue
            refined_m = (
                crf_refiner.refine(crop_rgb, raw_m, score_map=probs[k]) & crop_mask
            )
            probs[k] = np.where(refined_m, np.maximum(probs[k], 0.55), probs[k] * 0.75)
        winners = np.argmax(probs, axis=0)

    # Relative area-growth guardrail when unassigned channel exists (partial-part mode).
    if unassigned_idx >= 0 and proto_by_name:
        for k, pname in enumerate(part_labels):
            if k == unassigned_idx:
                continue
            proto = proto_by_name.get(pname)
            if proto is None:
                continue
            max_allowed = max(
                config.min_part_area_px * 2,
                int(
                    round(
                        proto.seed_area_ratio * config.max_part_area_growth * inst_area
                    )
                ),
            )
            claimed = crop_mask & (winners == k)
            cur_area = int(np.count_nonzero(claimed))
            if cur_area > max_allowed:
                margin = probs[k] - probs[unassigned_idx]
                vals = margin[claimed]
                keep_thresh = float(
                    np.percentile(
                        vals,
                        100.0 * (1.0 - float(max_allowed) / float(cur_area)),
                    )
                )
                demote = claimed & (margin < keep_thresh)
                winners[demote] = unassigned_idx

    # Remove tiny speckles and absorb holes if full_partition=True.
    min_area = min(config.min_part_area_px, max(1, inst_area // 6))
    assigned_union = np.zeros_like(crop_mask, dtype=bool)
    real_indices = [
        idx for idx, name in enumerate(part_labels) if name != UNASSIGNED_PART
    ]
    for k in real_indices:
        pname = part_labels[k]
        raw_m = crop_mask & (winners == k)
        cleaned = _clean_part_components(raw_m, probs[k], min_area_px=min_area)
        cleaned &= crop_mask & ~assigned_union
        if np.any(cleaned):
            part_masks[pname] = cleaned
            assigned_union |= cleaned

    if full_partition and real_indices:
        leftover = crop_mask & ~assigned_union
        if np.any(leftover):
            real_probs = probs[real_indices]
            best_sub = np.argmax(real_probs, axis=0)
            for sub_i, k in enumerate(real_indices):
                pname = part_labels[k]
                extra = leftover & (best_sub == sub_i)
                if np.any(extra):
                    part_masks[pname] = (
                        (part_masks[pname] | extra) if pname in part_masks else extra
                    )

    for k in real_indices:
        pname = part_labels[k]
        pm = part_masks.get(pname)
        if pm is not None and np.any(pm):
            confidences[pname] = float(np.clip(np.mean(probs[k][pm]), 0.0, 1.0))

    return part_masks, confidences


# Private aliases for backward compatibility with body_parts.py re-exports.
_UNASSIGNED_PART = UNASSIGNED_PART
_FAST_CHROMA_STRUCT_WEIGHTS = FAST_CHROMA_STRUCT_WEIGHTS
_TemporalInstanceState = TemporalInstanceState
_foreground_lab_l_mean = foreground_lab_l_mean
_prototype_pixel_similarity = prototype_pixel_similarity
_extract_fast_crop_features = extract_fast_crop_features
_postprocess_dino_crop_tensor = postprocess_dino_crop_tensor
_select_diverse_prototypes = select_diverse_prototypes
_potts_smooth_probabilities = potts_smooth_probabilities
_merge_posture_archetypes = merge_posture_archetypes
_fit_ridge_seed_probe = fit_ridge_seed_probe
_build_prototype_from_mask = build_prototype_from_mask
_merge_prototype_lists = merge_prototype_lists
_project_temporal_prior = project_temporal_prior
_default_unsupervised_part_names = default_unsupervised_part_names
_score_seeded_parts = score_seeded_parts
_score_keypoint_guided_parts = score_keypoint_guided_parts
_score_unsupervised_parts = score_unsupervised_parts
_apply_area_guardrail_and_disjoint_assignment = (
    apply_area_guardrail_and_disjoint_assignment
)
