"""Active Digital Twin Synthesis (ADTS) & Bidirectional Temporal Polarity Lock.

Zero-label closed-loop simulator steering for sim-to-real animal body-part
segmentation:
1. Extract zero-label silhouette morphology & photometric contrast descriptors
   from unlabeled real-video masks paired with calibrated Active-QC entropy.
2. Diagnose high-entropy failure regimes (curled grooming, seated face-wash,
   close social huddle, 3-mouse identical crowding, bright-coat low contrast,
   wall rearing, sharp turning) without reading any human ground-truth labels.
3. Synthesize a strictly iso-budget Digital Twin v4 dataset plan allocating a
   fixed synthetic frame budget toward the diagnosed failure regimes while
   maintaining a diversity floor against catastrophic forgetting.
4. Provide bidirectional uncertainty-weighted temporal polarity locking for
   continuous real videos to resolve single-frame curled/compact ambiguity.

Pure NumPy + OpenCV + stdlib so lean ``annolid[gui]`` installs remain unaffected.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Optional, Sequence

import cv2
import numpy as np

from .models import SimDatasetConfig

ADTS_REGIME_SCENARIOS: tuple[str, ...] = (
    "curled_groom",
    "face_wash_groom",
    "social_huddle",
    "trimouse_identical_huddle",
    "bright_bedding_groom",
    "wall_rear_explore",
    "sharp_turn_pivot",
    "arena_explore",
)


@dataclass
class UnlabeledInstanceObservation:
    """Zero-label descriptor of one real-video mouse instance + Active-QC entropy."""

    entropy: float
    compactness: float = 0.5
    aspect_ratio: float = 1.8
    min_partner_distance_norm: float = 4.0
    fg_luminance: float = 100.0
    bg_luminance: float = 150.0
    fg_bg_contrast: float = 0.30
    border_proximity: float = 0.0
    area_ratio: float = 0.025
    subject_count: int = 2
    frame_index: int = 0
    track_id: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ActiveTwinDiagnosis:
    """Zero-label failure regime distribution mined from unlabeled real footage."""

    total_instances: int
    flagged_instances: int
    mean_entropy: float
    p80_entropy: float
    regime_weights: dict[str, float] = field(default_factory=dict)
    recommended_coat_pair: str = "default"
    recommended_subject_count: int = 2
    bright_coat_failure_rate: float = 0.0
    curled_failure_rate: float = 0.0
    huddle_failure_rate: float = 0.0
    rationale: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_mask_2d(mask: np.ndarray, *, name: str = "mask") -> np.ndarray:
    """Validate and coerce a 2D (or singleton-channel 3D) boolean mask."""
    arr = np.asarray(mask)
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = arr[:, :, 0]
        elif arr.shape[0] == 1:
            arr = arr[0, :, :]
        else:
            raise ValueError(
                f"{name} must be 2D or have a single channel, got shape {arr.shape}."
            )
    elif arr.ndim != 2:
        raise ValueError(f"{name} must be 2D, got {arr.ndim}D shape {arr.shape}.")
    return np.asarray(arr, dtype=bool)


def _finite_or(value: float, default: float) -> float:
    try:
        val = float(value)
    except (TypeError, ValueError):
        return float(default)
    return val if math.isfinite(val) else float(default)


def _image_to_gray_float(image_bgr: np.ndarray) -> Optional[np.ndarray]:
    """Convert any 2D or 3D image (uint8/uint16/float32/float64) to float64 grayscale."""
    arr = np.asarray(image_bgr)
    if arr.ndim == 2:
        return arr.astype(np.float64, copy=False)
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            return arr[:, :, 0].astype(np.float64, copy=False)
        if arr.shape[2] >= 3:
            b = arr[:, :, 0].astype(np.float64, copy=False)
            g = arr[:, :, 1].astype(np.float64, copy=False)
            r = arr[:, :, 2].astype(np.float64, copy=False)
            return 0.114 * b + 0.587 * g + 0.299 * r
    return None


def extract_unlabeled_silhouette_features(
    mask: np.ndarray,
    image_bgr: Optional[np.ndarray] = None,
    other_masks: Sequence[np.ndarray] = (),
) -> dict[str, float]:
    """Compute zero-label morphology & photometry cues for one tracked mask."""
    m = _normalize_mask_2d(mask, name="mask")
    h, w = m.shape
    area = int(np.count_nonzero(m))
    valid_other_masks: list[np.ndarray] = []
    for om in other_masks:
        om_b = _normalize_mask_2d(om, name="other_mask")
        if om_b.shape != (h, w):
            continue
        if int(np.count_nonzero(om_b)) >= 8:
            valid_other_masks.append(om_b)

    if area < 8:
        return {
            "compactness": 1.0,
            "aspect_ratio": 1.0,
            "min_partner_distance_norm": 10.0,
            "fg_luminance": 128.0,
            "bg_luminance": 128.0,
            "fg_bg_contrast": 0.0,
            "border_proximity": 0.0,
            "area_ratio": 0.0,
            "subject_count": 1 + len(valid_other_masks),
        }

    m_u8 = m.astype(np.uint8)
    contours, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perim = float(sum(cv2.arcLength(c, True) for c in contours))
    compactness = float(
        np.clip((4.0 * math.pi * float(area)) / max(perim * perim, 1.0), 0.0, 1.0)
    )

    ys, xs = np.nonzero(m)
    cy = float(np.mean(ys))
    cx = float(np.mean(xs))
    dx = xs.astype(np.float64) - cx
    dy = ys.astype(np.float64) - cy
    cov = np.array(
        [
            [float(np.mean(dx * dx)), float(np.mean(dx * dy))],
            [float(np.mean(dx * dy)), float(np.mean(dy * dy))],
        ],
        dtype=np.float64,
    )
    eigvals = np.linalg.eigvalsh(cov)
    lam_min = max(float(eigvals[0]), 1e-3)
    lam_max = max(float(eigvals[1]), lam_min)
    aspect_ratio = float(math.sqrt(lam_max / lam_min))
    body_len_px = max(12.0, 4.0 * math.sqrt(lam_max))

    min_partner_norm = 10.0
    for om_b in valid_other_masks:
        oys, oxs = np.nonzero(om_b)
        dist = math.hypot(float(np.mean(oxs)) - cx, float(np.mean(oys)) - cy)
        min_partner_norm = min(min_partner_norm, dist / body_len_px)

    x0, x1 = int(np.min(xs)), int(np.max(xs))
    y0, y1 = int(np.min(ys)), int(np.max(ys))
    margin_x = max(4.0, 0.08 * float(w))
    margin_y = max(4.0, 0.08 * float(h))
    border_dist = min(float(x0), float(w - 1 - x1), float(y0), float(h - 1 - y1))
    border_margin = min(margin_x, margin_y)
    border_proximity = float(
        np.clip(1.0 - border_dist / max(border_margin, 1.0), 0.0, 1.0)
    )

    fg_luma = 128.0
    bg_luma = 128.0
    fg_bg_contrast = 0.30
    if image_bgr is not None and np.asarray(image_bgr).shape[:2] == (h, w):
        gray = _image_to_gray_float(np.asarray(image_bgr))
        if gray is not None:
            fg_vals = gray[m]
            fg_vals = fg_vals[np.isfinite(fg_vals)]
            if fg_vals.size > 0:
                fg_luma = float(np.mean(fg_vals))
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            ring = (cv2.dilate(m_u8, k, iterations=1) > 0) & (~m)
            bg_vals = gray[ring] if np.any(ring) else gray[~m]
            bg_vals = bg_vals[np.isfinite(bg_vals)]
            if bg_vals.size > 0:
                bg_luma = float(np.mean(bg_vals))
            else:
                bg_luma = fg_luma
            fg_bg_contrast = float(np.clip(abs(fg_luma - bg_luma) / 255.0, 0.0, 1.0))

    return {
        "compactness": compactness,
        "aspect_ratio": aspect_ratio,
        "min_partner_distance_norm": float(min_partner_norm),
        "fg_luminance": fg_luma,
        "bg_luminance": bg_luma,
        "fg_bg_contrast": fg_bg_contrast,
        "border_proximity": border_proximity,
        "area_ratio": float(area) / float(max(1, h * w)),
        "subject_count": 1 + len(valid_other_masks),
    }


def _sigmoid_ramp(x: float, lo: float, hi: float) -> float:
    if not (math.isfinite(x) and math.isfinite(lo) and math.isfinite(hi)):
        return 0.0
    if hi <= lo:
        return 1.0 if x >= hi else 0.0
    t = max(0.0, min(1.0, (x - lo) / (hi - lo)))
    return t * t * (3.0 - 2.0 * t)


def diagnose_unlabeled_failure_regimes(
    observations: Sequence[UnlabeledInstanceObservation],
    *,
    entropy_threshold: float = 0.18,
    adaptive_top_fraction: float = 0.20,
) -> ActiveTwinDiagnosis:
    """Mine high-entropy failure regimes purely from unlabeled real observations."""
    obs_list = list(observations)
    if not obs_list:
        uniform = {k: 1.0 / len(ADTS_REGIME_SCENARIOS) for k in ADTS_REGIME_SCENARIOS}
        return ActiveTwinDiagnosis(
            total_instances=0,
            flagged_instances=0,
            mean_entropy=0.0,
            p80_entropy=0.0,
            regime_weights=uniform,
            rationale=[
                "No unlabeled observations supplied; using uniform regime prior."
            ],
        )

    entropies = np.array(
        [
            float(np.clip(o.entropy, 0.0, 1.0)) if math.isfinite(o.entropy) else 0.0
            for o in obs_list
        ],
        dtype=np.float64,
    )
    top_frac = float(np.clip(_finite_or(adaptive_top_fraction, 0.20), 0.05, 0.50))
    ent_thresh = float(np.clip(_finite_or(entropy_threshold, 0.18), 0.02, 0.85))
    mean_ent = float(np.mean(entropies))
    p80_ent = float(np.percentile(entropies, 100.0 * (1.0 - top_frac)))
    # Combine absolute floor with top-quantile Active-QC operating point so well-calibrated
    # heads with lower mean entropy still flag their hardest tail for targeted synthesis.
    tau = float(
        np.clip(
            min(ent_thresh, p80_ent) if p80_ent > 0.02 else ent_thresh,
            0.02,
            0.85,
        )
    )
    flagged_mask = entropies >= tau
    flagged_count = int(np.count_nonzero(flagged_mask))

    raw_scores: dict[str, float] = {k: 0.0 for k in ADTS_REGIME_SCENARIOS}
    bright_fail = 0
    bright_total = 0
    curled_fail = 0
    curled_total = 0
    huddle_fail = 0
    huddle_total = 0
    dark_low_cnt = 0
    bright_low_cnt = 0
    subject_counts: list[int] = []

    for obs, ent in zip(obs_list, entropies.tolist()):
        subject_counts.append(max(1, min(6, int(_finite_or(obs.subject_count, 2)))))
        # Excess entropy above threshold concentrates synthesis on hard regimes
        # while retaining mild sensitivity to all instances.
        weight = max(0.0, ent - tau) * 3.5 + 0.20 * ent
        is_flagged = ent >= tau

        compactness = _finite_or(obs.compactness, 0.5)
        aspect_ratio = _finite_or(obs.aspect_ratio, 1.8)
        min_partner_dist = _finite_or(obs.min_partner_distance_norm, 4.0)
        fg_luma = _finite_or(obs.fg_luminance, 100.0)
        fg_bg_contrast = _finite_or(obs.fg_bg_contrast, 0.30)
        border_prox = _finite_or(obs.border_proximity, 0.0)

        compact_score = max(
            _sigmoid_ramp(compactness, 0.48, 0.78),
            1.0 - _sigmoid_ramp(aspect_ratio, 1.25, 1.75),
        )
        huddle_score = 1.0 - _sigmoid_ramp(min_partner_dist, 0.55, 1.45)
        bright_low = _sigmoid_ramp(fg_luma, 145.0, 195.0) * (
            1.0 - _sigmoid_ramp(fg_bg_contrast, 0.08, 0.32)
        )
        dark_low = (1.0 - _sigmoid_ramp(fg_luma, 50.0, 95.0)) * (
            1.0 - _sigmoid_ramp(fg_bg_contrast, 0.08, 0.30)
        )
        wall_rear = _sigmoid_ramp(border_prox, 0.35, 0.85) * (
            0.35 + 0.65 * compact_score
        )
        turn_score = (
            _sigmoid_ramp(aspect_ratio, 1.35, 1.85)
            * (1.0 - _sigmoid_ramp(aspect_ratio, 2.05, 2.85))
            * (1.0 - 0.5 * huddle_score)
        )

        if fg_luma >= 145.0:
            bright_total += 1
            if is_flagged:
                bright_fail += 1
        if bright_low > 0.35 and is_flagged:
            bright_low_cnt += 1
        if dark_low > 0.35 and is_flagged:
            dark_low_cnt += 1
        if compact_score >= 0.45:
            curled_total += 1
            if is_flagged:
                curled_fail += 1
        if huddle_score >= 0.45:
            huddle_total += 1
            if is_flagged:
                huddle_fail += 1

        raw_scores["curled_groom"] += weight * compact_score * (1.0 - 0.45 * wall_rear)
        raw_scores["face_wash_groom"] += (
            weight * compact_score * 0.75 * (0.5 + 0.5 * (1.0 - huddle_score))
        )
        if obs.subject_count >= 3:
            raw_scores["trimouse_identical_huddle"] += weight * (
                0.45 + 0.85 * huddle_score
            )
            raw_scores["social_huddle"] += weight * 0.30 * huddle_score
        else:
            raw_scores["social_huddle"] += weight * huddle_score
        raw_scores["bright_bedding_groom"] += (
            weight * bright_low * (0.55 + 0.45 * compact_score)
        )
        raw_scores["wall_rear_explore"] += weight * wall_rear
        raw_scores["sharp_turn_pivot"] += weight * turn_score
        raw_scores["arena_explore"] += weight * 0.22

    total_mass = sum(raw_scores.values())
    if total_mass <= 1e-9:
        weights = {k: 1.0 / len(ADTS_REGIME_SCENARIOS) for k in ADTS_REGIME_SCENARIOS}
    else:
        weights = {k: float(v / total_mass) for k, v in raw_scores.items()}

    median_subjects = int(round(float(np.median(subject_counts))))
    median_subjects = max(1, min(4, median_subjects))

    # Infer whether flagged failures skew toward white-on-bright, dark-on-dark, or mixed coats.
    rec_coat = "default"
    rationale: list[str] = []
    if bright_low_cnt > max(2, dark_low_cnt * 1.5) and bright_fail >= max(
        2, int(0.35 * max(1, flagged_count))
    ):
        rec_coat = "balbc_pair"
        rationale.append(
            f"High-entropy bright-coat contrast failures ({bright_low_cnt} instances) -> emphasize bright-coat twins."
        )
    elif dark_low_cnt > max(2, bright_low_cnt * 1.5) and bright_total == 0:
        rec_coat = "c57_pair"
        rationale.append(
            f"High-entropy identical dark-coat failures ({dark_low_cnt} instances) -> match identical dark C57 twins."
        )

    top_regimes = sorted(weights.items(), key=lambda kv: kv[1], reverse=True)[:3]
    rationale.append(
        "Top entropy-weighted regimes: "
        + ", ".join(f"{name}={val:.2f}" for name, val in top_regimes)
    )

    return ActiveTwinDiagnosis(
        total_instances=len(obs_list),
        flagged_instances=flagged_count,
        mean_entropy=mean_ent,
        p80_entropy=p80_ent,
        regime_weights=weights,
        recommended_coat_pair=rec_coat,
        recommended_subject_count=median_subjects,
        bright_coat_failure_rate=float(bright_fail / max(1, bright_total)),
        curled_failure_rate=float(curled_fail / max(1, curled_total)),
        huddle_failure_rate=float(huddle_fail / max(1, huddle_total)),
        rationale=rationale,
    )


def build_adts_dataset_plan(
    diagnosis: ActiveTwinDiagnosis,
    base_config: SimDatasetConfig,
    *,
    total_frames: int,
    diversity_floor: float = 0.20,
    min_frames_per_scenario: int = 4,
    allowed_scenarios: Optional[Sequence[str]] = None,
) -> list[SimDatasetConfig]:
    """Allocate an exact iso-budget ``total_frames`` plan across ADTS Digital Twin scenarios.

    Returns a deterministic list of ``SimDatasetConfig`` specs whose total frame
    count ``sum(c.frames_per_scenario * len(c.scenarios))`` equals ``total_frames``.
    """
    budget = int(total_frames)
    if budget <= 0:
        raise ValueError(f"total_frames must be positive, got {total_frames}.")
    if allowed_scenarios is None:
        candidates = list(ADTS_REGIME_SCENARIOS)
    else:
        candidates = [str(sc) for sc in allowed_scenarios if str(sc).strip()]
        if not candidates:
            raise ValueError("allowed_scenarios must contain at least one scenario.")
    if (
        diagnosis.recommended_subject_count < 3
        and "trimouse_identical_huddle" in candidates
        and allowed_scenarios is None
    ):
        candidates = [c for c in candidates if c != "trimouse_identical_huddle"]
    if not candidates:
        candidates = ["arena_explore"]

    # Blend diagnosed failure weights with uniform diversity floor so no regime collapses.
    floor = float(np.clip(_finite_or(diversity_floor, 0.20), 0.0, 1.0))
    raw_w = np.array(
        [
            max(0.0, _finite_or(diagnosis.regime_weights.get(sc, 0.0), 0.0))
            for sc in candidates
        ],
        dtype=np.float64,
    )
    weight_sum = float(np.sum(raw_w))
    if not math.isfinite(weight_sum) or weight_sum <= 1e-9:
        norm_w = np.full(len(candidates), 1.0 / len(candidates), dtype=np.float64)
    else:
        norm_w = raw_w / weight_sum
    uniform_w = np.full(len(candidates), 1.0 / len(candidates), dtype=np.float64)
    blended_w = (1.0 - floor) * norm_w + floor * uniform_w
    blended_w = blended_w / float(np.sum(blended_w))

    # Drop lowest-weight scenarios if budget cannot support min_frames_per_scenario for all.
    min_f = max(1, int(min_frames_per_scenario))
    effective_min = min(min_f, budget)
    max_active = max(1, budget // effective_min)
    if len(candidates) > max_active:
        keep_idx = np.argsort(-blended_w)[:max_active]
        keep_idx = sorted(int(i) for i in keep_idx)
        candidates = [candidates[i] for i in keep_idx]
        blended_w = blended_w[keep_idx]
        blended_w = blended_w / float(np.sum(blended_w))

    # Largest-remainder integer allocation guaranteeing exact sum == budget and
    # counts[i] >= effective_min for every active scenario.
    exact = blended_w * float(budget)
    counts = np.maximum(np.floor(exact).astype(int), effective_min)
    diff = budget - int(np.sum(counts))
    while diff > 0:
        deficits = exact - counts.astype(np.float64)
        order = np.argsort(-deficits)
        for idx in order[:diff]:
            counts[int(idx)] += 1
        diff = budget - int(np.sum(counts))
    while diff < 0:
        excess = counts.astype(np.float64) - exact
        order = np.argsort(-excess)
        progressed = False
        for idx in order:
            if diff >= 0:
                break
            if counts[int(idx)] > effective_min:
                counts[int(idx)] -= 1
                diff += 1
                progressed = True
        if not progressed:
            break

    plan: list[SimDatasetConfig] = []
    base_dict = base_config.to_dict()
    for s_idx, (scenario, n_frames) in enumerate(zip(candidates, counts.tolist())):
        if n_frames <= 0:
            continue
        spec_dict = dict(base_dict)
        spec_dict["scenarios"] = [scenario]
        spec_dict["frames_per_scenario"] = int(n_frames)
        spec_dict["seed"] = int(base_config.seed) + s_idx * 131
        spec_dict["coat_mode"] = str(base_config.coat_mode or "gaussian")
        if scenario == "trimouse_identical_huddle":
            spec_dict["mouse_subject_count"] = max(
                3, int(diagnosis.recommended_subject_count)
            )
            if diagnosis.recommended_coat_pair in {
                "c57_pair",
                "balbc_pair",
                "agouti_pair",
            }:
                spec_dict["coat_pair"] = diagnosis.recommended_coat_pair
            elif spec_dict.get("coat_pair") == "default":
                spec_dict["coat_pair"] = "c57_pair"
        elif scenario == "bright_bedding_groom":
            spec_dict["coat_pair"] = (
                "balbc_pair"
                if diagnosis.recommended_coat_pair == "balbc_pair"
                else spec_dict.get("coat_pair", "default")
            )
        elif diagnosis.recommended_coat_pair != "default":
            # Mix recommended hard coat pair on even-indexed high-priority batches.
            if s_idx % 2 == 0:
                spec_dict["coat_pair"] = diagnosis.recommended_coat_pair
        plan.append(SimDatasetConfig.from_dict(spec_dict))

    return plan


def _estimate_part_heading(
    probs: np.ndarray,
    mask: np.ndarray,
    *,
    anterior_classes: Sequence[int] = (1, 2, 3),
    posterior_classes: Sequence[int] = (5,),
    torso_class: int = 4,
) -> Optional[np.ndarray]:
    """Return unit 2D heading vector (dx, dy) from posterior/torso toward anterior parts."""
    m = _normalize_mask_2d(mask, name="mask")
    probs_arr = np.asarray(probs, dtype=np.float64)
    if probs_arr.ndim != 3 or probs_arr.shape[1:] != m.shape:
        raise ValueError(
            f"probs must have shape (C, {m.shape[0]}, {m.shape[1]}), got {probs_arr.shape}."
        )
    if int(np.count_nonzero(m)) < 12:
        return None
    h, w = m.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    clean_probs = np.maximum(
        np.nan_to_num(probs_arr, nan=0.0, posinf=0.0, neginf=0.0), 0.0
    )

    ant_w = np.zeros((h, w), dtype=np.float64)
    for c in anterior_classes:
        if 0 <= c < clean_probs.shape[0]:
            ant_w += clean_probs[c]
    ant_w = np.where(m, ant_w, 0.0)

    post_w = np.zeros((h, w), dtype=np.float64)
    for c in posterior_classes:
        if 0 <= c < clean_probs.shape[0]:
            post_w += clean_probs[c]
    post_w = np.where(m, post_w, 0.0)

    ant_mass = float(np.sum(ant_w))
    if not math.isfinite(ant_mass) or ant_mass < 1e-3:
        return None
    ant_x = float(np.sum(xx * ant_w) / ant_mass)
    ant_y = float(np.sum(yy * ant_w) / ant_mass)

    post_mass = float(np.sum(post_w))
    if math.isfinite(post_mass) and post_mass >= 1.5:
        ref_x = float(np.sum(xx * post_w) / post_mass)
        ref_y = float(np.sum(yy * post_w) / post_mass)
    elif 0 <= torso_class < clean_probs.shape[0]:
        tw = np.where(m, clean_probs[torso_class], 0.0)
        t_mass = float(np.sum(tw))
        if not math.isfinite(t_mass) or t_mass < 1e-3:
            ref_x = float(np.mean(xx[m]))
            ref_y = float(np.mean(yy[m]))
        else:
            ref_x = float(np.sum(xx * tw) / t_mass)
            ref_y = float(np.sum(yy * tw) / t_mass)
    else:
        ref_x = float(np.mean(xx[m]))
        ref_y = float(np.mean(yy[m]))

    vec = np.array([ant_x - ref_x, ant_y - ref_y], dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm < 1.5:
        return None
    unit = vec / norm
    if not np.all(np.isfinite(unit)):
        return None
    return unit


def apply_bidirectional_temporal_polarity_lock(
    part_probs_seq: Sequence[np.ndarray],
    masks_seq: Sequence[np.ndarray],
    entropies_seq: Sequence[float],
    *,
    anchor_entropy_max: float = 0.16,
    uncertain_entropy_min: float = 0.18,
    max_temporal_gap: int = 15,
    decay_frames: float = 5.0,
    flip_cos_threshold: float = -0.25,
    anterior_classes: Sequence[int] = (1, 2, 3),
    posterior_classes: Sequence[int] = (5,),
    torso_class: int = 4,
) -> dict[str, Any]:
    """Resolve curled/compact single-frame polarity flips via bidirectional temporal anchors.

    Each entry in ``part_probs_seq`` has shape ``(C, H, W)`` (channel 0 = background,
    channels 1..C-1 = semantic parts) aligned with boolean ``masks_seq[t]`` of shape ``(H, W)``.
    Low-entropy anchor frames vote bidirectionally (past + future within ``max_temporal_gap``)
    to lock anterior–posterior heading on high-entropy uncertain frames while strictly
    preserving parent-mask containment (0 px leakage) and probability simplex normalization.
    """
    n = len(part_probs_seq)
    if n == 0 or len(masks_seq) != n or len(entropies_seq) != n:
        raise ValueError(
            "part_probs_seq, masks_seq, and entropies_seq must have equal non-zero length."
        )

    ent = np.asarray(entropies_seq, dtype=np.float64)
    norm_masks = [_normalize_mask_2d(m, name="masks_seq") for m in masks_seq]
    headings: list[Optional[np.ndarray]] = [
        _estimate_part_heading(
            part_probs_seq[t],
            norm_masks[t],
            anterior_classes=anterior_classes,
            posterior_classes=posterior_classes,
            torso_class=torso_class,
        )
        for t in range(n)
    ]

    anchor_max = _finite_or(anchor_entropy_max, 0.16)
    uncertain_min = _finite_or(uncertain_entropy_min, 0.18)
    anchor_indices = [
        t
        for t in range(n)
        if headings[t] is not None
        and math.isfinite(float(ent[t]))
        and float(ent[t]) <= anchor_max
    ]

    refined: list[np.ndarray] = [
        np.asarray(p, dtype=np.float32).copy() for p in part_probs_seq
    ]
    corrected_indices: list[int] = []
    locked_headings: list[Optional[np.ndarray]] = list(headings)

    if not anchor_indices:
        return {
            "part_probs_seq": refined,
            "headings": locked_headings,
            "corrected_indices": corrected_indices,
            "anchor_count": 0,
        }

    tau_decay = max(1.0, _finite_or(decay_frames, 5.0))
    for t in range(n):
        if not math.isfinite(float(ent[t])) or float(ent[t]) < uncertain_min:
            continue
        cur_h = headings[t]
        mask_t = norm_masks[t]
        if int(np.count_nonzero(mask_t)) < 12:
            continue

        # Aggregate exponentially decayed, inverse-entropy-weighted bidirectional votes.
        vote = np.zeros(2, dtype=np.float64)
        total_w = 0.0
        for a_idx in anchor_indices:
            gap = abs(a_idx - t)
            if gap == 0 or gap > int(max_temporal_gap):
                continue
            w_t = math.exp(-float(gap) / tau_decay) / max(
                0.04, float(ent[a_idx]) + 0.04
            )
            vote += w_t * headings[a_idx]  # type: ignore[operator]
            total_w += w_t
        vote_norm = float(np.linalg.norm(vote))
        if (
            not math.isfinite(vote_norm)
            or total_w <= 1e-6
            or vote_norm < 0.25 * total_w
        ):
            continue
        ref_h = vote / vote_norm

        needs_fix = cur_h is None or float(np.dot(cur_h, ref_h)) < float(
            flip_cos_threshold
        )
        if not needs_fix:
            continue

        # Reflect anterior/posterior probabilities across the mask centroid perpendicular
        # to ref_h strictly inside mask_t, then re-normalize onto the probability simplex.
        p_t = np.maximum(
            np.nan_to_num(refined[t], nan=0.0, posinf=0.0, neginf=0.0), 0.0
        ).astype(np.float32, copy=False)
        h_img, w_img = mask_t.shape
        ys, xs = np.nonzero(mask_t)
        cy = float(np.mean(ys))
        cx = float(np.mean(xs))
        # Map every foreground pixel (x, y) to its 180-degree rotated partner around (cx, cy).
        rx = np.rint(2.0 * cx - xs).astype(np.int32)
        ry = np.rint(2.0 * cy - ys).astype(np.int32)
        in_bounds = (rx >= 0) & (rx < w_img) & (ry >= 0) & (ry < h_img)
        flipped = p_t.copy()
        valid_src = np.zeros(xs.shape[0], dtype=bool)
        valid_src[in_bounds] = mask_t[ry[in_bounds], rx[in_bounds]]
        if np.any(valid_src):
            flipped[:, ys[valid_src], xs[valid_src]] = p_t[
                :, ry[valid_src], rx[valid_src]
            ]

        # Mild directional spatial prior along ref_h to disambiguate near-symmetric balls.
        proj = (xs.astype(np.float64) - cx) * ref_h[0] + (
            ys.astype(np.float64) - cy
        ) * ref_h[1]
        span = max(6.0, float(np.percentile(np.abs(proj), 95.0)))
        s_norm = np.clip(proj / span, -1.0, 1.0)
        ant_boost = (1.0 + 0.35 * s_norm).astype(np.float32)
        post_boost = (1.0 - 0.35 * s_norm).astype(np.float32)
        for c in anterior_classes:
            if 0 <= c < flipped.shape[0]:
                flipped[c, ys, xs] *= np.clip(ant_boost, 0.35, 1.65)
        for c in posterior_classes:
            if 0 <= c < flipped.shape[0]:
                flipped[c, ys, xs] *= np.clip(post_boost, 0.35, 1.65)

        # Enforce strict containment (0 px outside mask) and valid simplex inside mask.
        flipped[:, ~mask_t] = 0.0
        if flipped.shape[0] > 1:
            flipped[0, ~mask_t] = 1.0
            flipped[0, mask_t] = 0.0
            fg_vals = flipped[1:, ys, xs]
            fg_sum = np.sum(fg_vals, axis=0)
            zero_fg = fg_sum <= 1e-6
            if np.any(zero_fg):
                if 1 <= torso_class < flipped.shape[0]:
                    fg_vals[:, zero_fg] = 0.0
                    fg_vals[torso_class - 1, zero_fg] = 1.0
                else:
                    fg_vals[:, zero_fg] = 1.0 / float(flipped.shape[0] - 1)
                fg_sum = np.sum(fg_vals, axis=0)
            flipped[1:, ys, xs] = fg_vals / fg_sum[None, :]
        else:
            flipped[0, mask_t] = 1.0

        new_h = _estimate_part_heading(
            flipped,
            mask_t,
            anterior_classes=anterior_classes,
            posterior_classes=posterior_classes,
            torso_class=torso_class,
        )
        min_accept = 0.0 if cur_h is None else float(np.dot(cur_h, ref_h)) + 0.15
        if new_h is not None and float(np.dot(new_h, ref_h)) > min_accept:
            refined[t] = flipped
            locked_headings[t] = new_h
            corrected_indices.append(t)

    return {
        "part_probs_seq": refined,
        "headings": locked_headings,
        "corrected_indices": corrected_indices,
        "anchor_count": len(anchor_indices),
    }


def summarize_adts_plan(plan: Sequence[SimDatasetConfig]) -> dict[str, Any]:
    """Return a concise JSON-serializable summary of an ADTS synthesis schedule."""
    per_scenario: dict[str, int] = {}
    total = 0
    for cfg in plan:
        for sc in cfg.scenarios:
            n_f = int(cfg.frames_per_scenario)
            per_scenario[sc] = per_scenario.get(sc, 0) + n_f
            total += n_f
    return {
        "total_frames": total,
        "num_batches": len(plan),
        "frames_by_scenario": per_scenario,
        "coat_pairs": sorted({str(c.coat_pair) for c in plan}),
        "coat_modes": sorted({str(c.coat_mode) for c in plan}),
    }
