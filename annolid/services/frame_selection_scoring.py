"""Pure candidate-pool filtering, diversity scoring, and reason formatting for frame selection."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

__all__ = [
    "_build_diversity_selected_items",
    "_compute_quality_keep_mask",
    "_filter_candidate_pool",
    "_format_selection_reason",
    "_normalize_0_1",
    "_run_diversity_algorithm",
]


def _compute_quality_keep_mask(
    sharpness: np.ndarray,
    luma: np.ndarray,
    *,
    min_keep: int,
) -> np.ndarray:
    """Filter severely blurred or nearly black frames while preserving at least ``min_keep``."""
    n = int(sharpness.shape[0])
    if n == 0 or n <= min_keep:
        return np.ones((n,), dtype=bool)
    sharp_clean = np.nan_to_num(
        np.asarray(sharpness, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    )
    luma_clean = np.nan_to_num(
        np.asarray(luma, dtype=np.float32), nan=0.0, posinf=255.0, neginf=0.0
    )
    med_sharp = float(np.median(sharp_clean)) if n > 0 else 0.0
    sharp_floor = max(4.0, 0.22 * med_sharp) if med_sharp > 12.0 else 0.0
    keep = (sharp_clean >= sharp_floor) & (luma_clean >= 8.0)
    if int(np.sum(keep)) >= min_keep:
        return keep
    # Safety fallback: keep the sharpest min_keep frames.
    order = np.argsort(-sharp_clean)
    fallback = np.zeros((n,), dtype=bool)
    fallback[order[:min_keep]] = True
    return fallback


def _normalize_0_1(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values.astype(np.float32, copy=False)
    clean = np.nan_to_num(
        np.asarray(values, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    )
    vmin = float(np.min(clean))
    vmax = float(np.max(clean))
    if vmax - vmin <= 1e-6:
        return np.zeros_like(clean, dtype=np.float32)
    return ((clean - vmin) / (vmax - vmin)).astype(np.float32, copy=False)


def _format_selection_reason(
    *,
    role: str,
    cluster_id: Optional[int],
    diversity_score: float,
    novelty_score: float,
    motion_score: float,
    relevance_score: Optional[float],
) -> str:
    parts: List[str] = []
    if role == "boundary":
        parts.append("Start anchor (VOS seed)")
    elif role == "representative":
        if cluster_id is not None:
            parts.append(f"Cluster #{int(cluster_id) + 1} medoid")
        else:
            parts.append("Representative state")
    elif role == "diverse_extreme":
        parts.append("Novel / rare state")
    elif role == "motion_peak":
        parts.append("High motion peak")
    elif role == "uniform":
        parts.append("Uniform interval")
    elif role == "random":
        parts.append("Random sample")
    elif role == "keyframe":
        parts.append("Video keyframe")
    else:
        parts.append(role)

    if relevance_score is not None:
        parts.append(f"match={relevance_score:.2f}")
    if diversity_score > 0.0:
        parts.append(f"div={diversity_score:.2f}")
    elif novelty_score > 0.0:
        parts.append(f"nov={novelty_score:.2f}")
    if motion_score >= 0.70:
        parts.append("high motion")
    return " · ".join(parts)


def _filter_candidate_pool(
    *,
    cand_indices: List[int],
    feat_matrix: np.ndarray,
    labeled_in_range: set[int],
    cfg: Any,
    k_target: int,
    sharpness_all: Optional[np.ndarray],
    luma_all: Optional[np.ndarray],
    relevance_scores_all: Optional[np.ndarray],
) -> Tuple[
    Optional[np.ndarray],
    np.ndarray,
    List[int],
    np.ndarray,
    Optional[np.ndarray],
    int,
    int,
]:
    total_candidates = len(cand_indices)
    cand_arr = np.asarray(cand_indices, dtype=np.int64)

    # Separate already-labeled seeds from unlabeled candidate pool.
    labeled_mask = np.asarray(
        [int(f) in labeled_in_range for f in cand_indices], dtype=bool
    )
    seed_features: Optional[np.ndarray] = None
    if cfg.seed_from_labeled and labeled_in_range:
        seed_rows: set[int] = set(int(r) for r in np.where(labeled_mask)[0].tolist())
        # For strided embedding indices where a labeled frame may fall between sampled
        # indices, map nearby labeled frames to their nearest candidate within stride/2.
        if len(cand_arr) > 1 and len(seed_rows) < len(labeled_in_range):
            order = np.argsort(cand_arr)
            sorted_cands = cand_arr[order]
            diffs = np.diff(sorted_cands)
            pos_diffs = diffs[diffs > 0]
            approx_step = (
                int(max(1, round(float(np.median(pos_diffs)))))
                if pos_diffs.size > 0
                else 1
            )
            tol = max(1, approx_step // 2)
            lf_arr = np.asarray(sorted(labeled_in_range), dtype=np.int64)
            right_idx = np.clip(
                np.searchsorted(sorted_cands, lf_arr), 0, len(sorted_cands) - 1
            )
            left_idx = np.clip(right_idx - 1, 0, len(sorted_cands) - 1)
            right_dist = np.abs(sorted_cands[right_idx] - lf_arr)
            left_dist = np.abs(sorted_cands[left_idx] - lf_arr)
            use_left = left_dist <= right_dist
            nearest_sorted = np.where(use_left, left_idx, right_idx)
            nearest_dist = np.where(use_left, left_dist, right_dist)
            within = nearest_sorted[nearest_dist <= tol]
            if within.size > 0:
                seed_rows.update(int(order[pos]) for pos in within.tolist())
        if seed_rows:
            seed_features = feat_matrix[sorted(seed_rows)]

    keep_mask = np.ones((total_candidates,), dtype=bool)
    excluded_labeled_count = 0
    if cfg.exclude_labeled and np.any(labeled_mask):
        unlabeled_count = int(np.sum(~labeled_mask))
        if unlabeled_count > 0:
            keep_mask &= ~labeled_mask
            excluded_labeled_count = int(np.sum(labeled_mask))

    filtered_blur_count = 0
    if (
        cfg.filter_blur
        and sharpness_all is not None
        and luma_all is not None
        and int(np.sum(keep_mask)) > k_target
    ):
        active_rows = np.where(keep_mask)[0]
        q_mask = _compute_quality_keep_mask(
            sharpness_all[active_rows],
            luma_all[active_rows],
            min_keep=min(len(active_rows), max(k_target, 1)),
        )
        filtered_blur_count = int(len(active_rows) - int(np.sum(q_mask)))
        new_keep = np.zeros_like(keep_mask)
        new_keep[active_rows[q_mask]] = True
        keep_mask = new_keep

    pool_rows = np.where(keep_mask)[0]
    pool_indices = [int(cand_arr[r]) for r in pool_rows.tolist()]
    pool_features = feat_matrix[pool_rows]
    pool_rel = (
        relevance_scores_all[pool_rows] if relevance_scores_all is not None else None
    )

    # When a text focus prompt is supplied, narrow candidate pool to top matching quantile
    # before running diversity clustering so picks are both relevant AND visually diverse.
    if pool_rel is not None and len(pool_indices) > max(k_target * 3, 12):
        keep_n = min(len(pool_indices), max(k_target * 4, len(pool_indices) // 3))
        top_rel_order = np.argsort(-pool_rel)[:keep_n]
        top_rel_sorted = np.sort(top_rel_order)
        pool_rows = pool_rows[top_rel_sorted]
        pool_indices = [int(cand_arr[r]) for r in pool_rows.tolist()]
        pool_features = feat_matrix[pool_rows]
        pool_rel = relevance_scores_all[pool_rows]

    return (
        seed_features,
        pool_rows,
        pool_indices,
        pool_features,
        pool_rel,
        excluded_labeled_count,
        filtered_blur_count,
    )


def _run_diversity_algorithm(
    *,
    algo_norm: str,
    pool_features: np.ndarray,
    pool_indices: List[int],
    k_eff: int,
    seed_features: Optional[np.ndarray],
    eff_min_gap: int,
    rep_ratio: float,
    include_boundaries: bool,
    pool_rel: Optional[np.ndarray],
    rel_weight: float,
    seed: int,
    kmeans_fn: Callable[..., Any],
    farthest_fn: Callable[..., Any],
    hybrid_fn: Callable[..., Any],
) -> Tuple[List[int], Dict[int, str], Optional[np.ndarray]]:
    role_by_local: Dict[int, str] = {}
    cluster_labels: Optional[np.ndarray] = None
    if algo_norm == "kmeans":
        chosen_local, cluster_labels, _centroids = kmeans_fn(
            pool_features,
            k_eff,
            frame_indices=pool_indices,
            min_frame_gap=eff_min_gap,
            seed=seed,
        )
        role_by_local = {r: "representative" for r in chosen_local}
        if include_boundaries and 0 not in set(chosen_local) and len(pool_indices) > 0:
            if len(chosen_local) >= k_eff and chosen_local:
                chosen_local = sorted([0] + chosen_local[:-1])
            else:
                chosen_local = sorted([0] + chosen_local)
            role_by_local[0] = "boundary"
    elif algo_norm == "farthest":
        chosen_local = sorted(
            farthest_fn(
                pool_features,
                k_eff,
                frame_indices=pool_indices,
                seed_features=seed_features,
                min_frame_gap=eff_min_gap,
                relevance_scores=pool_rel,
                relevance_weight=rel_weight,
            )
        )
        role_by_local = {r: "diverse_extreme" for r in chosen_local}
        if include_boundaries and 0 not in set(chosen_local) and len(pool_indices) > 0:
            if len(chosen_local) >= k_eff and chosen_local:
                chosen_local = sorted([0] + chosen_local[:-1])
            else:
                chosen_local = sorted([0] + chosen_local)
            role_by_local[0] = "boundary"
    else:  # hybrid
        chosen_local, role_by_local, cluster_labels = hybrid_fn(
            pool_features,
            k_eff,
            frame_indices=pool_indices,
            seed_features=seed_features,
            min_frame_gap=eff_min_gap,
            representative_ratio=rep_ratio,
            include_start_boundary=include_boundaries,
            relevance_scores=pool_rel,
            relevance_weight=rel_weight,
            seed=seed,
        )
    return chosen_local, role_by_local, cluster_labels


def _build_diversity_selected_items(
    *,
    item_cls: Any,
    chosen_local: List[int],
    pool_rows: np.ndarray,
    pool_indices: List[int],
    pool_features: np.ndarray,
    pool_rel: Optional[np.ndarray],
    seed_features: Optional[np.ndarray],
    role_by_local: Dict[int, str],
    cluster_labels: Optional[np.ndarray],
    motion_all: Optional[np.ndarray],
    sharpness_all: Optional[np.ndarray],
    total_candidates: int,
    fps: float,
    labeled_frames: set[int],
) -> List[Any]:
    motion_norm_all = (
        _normalize_0_1(motion_all)
        if motion_all is not None
        else np.zeros((total_candidates,), dtype=np.float32)
    )
    sharp_norm_all = (
        _normalize_0_1(sharpness_all)
        if sharpness_all is not None
        else np.ones((total_candidates,), dtype=np.float32)
    )

    chosen_feats = (
        pool_features[chosen_local]
        if chosen_local
        else np.zeros((0, pool_features.shape[1]), dtype=np.float32)
    )
    pairwise_dist: Optional[np.ndarray] = None
    if chosen_feats.shape[0] > 1:
        pairwise_dist = np.clip(1.0 - (chosen_feats @ chosen_feats.T), 0.0, 2.0)
        np.fill_diagonal(pairwise_dist, np.inf)

    global_centroid = np.mean(pool_features, axis=0)
    gc_norm = float(np.linalg.norm(global_centroid))
    if gc_norm > 1e-8:
        global_centroid = global_centroid / gc_norm

    items: List[Any] = []
    for pos_in_chosen, local_row in enumerate(chosen_local):
        orig_row = int(pool_rows[local_row])
        fidx = int(pool_indices[local_row])
        vec = pool_features[local_row]
        div_score = (
            float(np.min(pairwise_dist[pos_in_chosen]))
            if pairwise_dist is not None
            else 0.0
        )
        if seed_features is not None and seed_features.shape[0] > 0:
            nov_score = float(np.min(1.0 - (seed_features @ vec)))
        else:
            nov_score = float(max(0.0, 1.0 - float(vec @ global_centroid)))
        m_score = float(motion_norm_all[orig_row])
        s_score = float(sharp_norm_all[orig_row])
        rel_val = float(pool_rel[local_row]) if pool_rel is not None else None
        role = role_by_local.get(local_row, "representative")
        cid = (
            int(cluster_labels[local_row])
            if cluster_labels is not None and local_row < len(cluster_labels)
            else None
        )
        reason = _format_selection_reason(
            role=role,
            cluster_id=cid if role == "representative" else None,
            diversity_score=div_score,
            novelty_score=nov_score,
            motion_score=m_score,
            relevance_score=rel_val,
        )
        items.append(
            item_cls(
                frame_index=fidx,
                timestamp_sec=(float(fidx) / fps) if fps > 0.0 else None,
                cluster_id=cid,
                diversity_score=div_score,
                novelty_score=nov_score,
                motion_score=m_score,
                sharpness_score=s_score,
                relevance_score=rel_val,
                selection_role=role,
                already_labeled=(fidx in labeled_frames),
                reason=reason,
            )
        )
    return items
