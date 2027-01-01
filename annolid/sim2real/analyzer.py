from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any, Iterable, Optional, Sequence

import cv2
import numpy as np

from .models import (
    SimDatasetConfig,
    VideoEnvironmentProfile,
    _atomic_write_json,
    get_mouse_pose_schema_spec,
)

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
)
VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg"}
)

_EXPECTED_MOUSE_AREA_BY_CAMERA: dict[str, float] = {
    "top": 0.022,
    "top-close": 0.046,
    "home-cage-top": 0.024,
    "oblique": 0.024,
    "oblique-close": 0.045,
    "bottom-up": 0.042,
}


def _compute_lightweight_frame_descriptors(
    frames_bgr: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute zero-ML-dependency foreground+appearance+edge descriptors, sharpness, and motion scores.

    Used by diverse sampling so sampled user frames span distinct animal postures,
    arena positions, and illumination states while avoiding motion-blurred frames.
    """
    n = len(frames_bgr)
    if n == 0:
        return (
            np.zeros((0, 1), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )

    thumbs_bgr: list[np.ndarray] = []
    thumbs_gray: list[np.ndarray] = []
    sharpness = np.zeros((n,), dtype=np.float32)

    for i, frame in enumerate(frames_bgr):
        gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sharpness[i] = float(cv2.Laplacian(gray_full, cv2.CV_64F).var())
        small_bgr = cv2.resize(frame, (48, 36), interpolation=cv2.INTER_AREA)
        thumbs_bgr.append(small_bgr)
        thumbs_gray.append(cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY))

    bg_gray = np.median(np.stack(thumbs_gray, axis=0), axis=0).astype(np.float32)
    motion = np.zeros((n,), dtype=np.float32)
    feats: list[np.ndarray] = []

    for i, (tbgr, tgray) in enumerate(zip(thumbs_bgr, thumbs_gray)):
        g_f = tgray.astype(np.float32)
        fg_diff = np.abs(g_f - bg_gray)
        fg_grid = cv2.resize(fg_diff, (8, 6), interpolation=cv2.INTER_AREA).ravel()
        fg_norm = fg_grid / max(1.0, float(np.max(fg_grid)))

        lab = cv2.cvtColor(tbgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_grid = cv2.resize(lab, (4, 3), interpolation=cv2.INTER_AREA).ravel() / 255.0

        gx = cv2.Sobel(g_f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g_f, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)
        edge_grid = cv2.resize(mag, (6, 4), interpolation=cv2.INTER_AREA).ravel()
        edge_norm = edge_grid / max(1.0, float(np.max(edge_grid)))

        if i > 0:
            motion[i] = float(
                np.mean(np.abs(g_f - thumbs_gray[i - 1].astype(np.float32)))
            )
        elif n > 1:
            motion[i] = float(np.mean(np.abs(g_f - thumbs_gray[1].astype(np.float32))))

        # Weight foreground spatial distribution higher so posture/location diversity dominates.
        feats.append(
            np.concatenate(
                [fg_norm * 1.6, lab_grid * 0.8, edge_norm * 1.0], axis=0
            ).astype(np.float32)
        )

    mat = np.stack(feats, axis=0)
    mean = mat.mean(axis=0, keepdims=True)
    std = np.maximum(mat.std(axis=0, keepdims=True), 1e-4)
    mat = (mat - mean) / std
    norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-6)
    mat = mat / norms
    return mat, sharpness, motion


def _select_diverse_pool_indices(
    features: np.ndarray,
    sharpness: np.ndarray,
    *,
    num_select: int,
    seed: int = 42,
) -> tuple[list[int], dict[int, str]]:
    """Select sharp, diverse frames via deterministic K-Means medoids + Farthest-Point Coreset."""
    n = int(features.shape[0])
    target = max(1, min(int(num_select), n))
    if target >= n:
        return list(range(n)), {i: "representative" for i in range(n)}

    # Drop the blurriest 15% candidates when enough frames exist.
    eligible = np.arange(n, dtype=int)
    if n >= max(target + 4, int(round(target * 1.35))):
        blur_cut = float(np.percentile(sharpness, 15.0))
        sharp_mask = sharpness >= blur_cut
        if int(np.count_nonzero(sharp_mask)) >= target:
            eligible = np.nonzero(sharp_mask)[0]

    sub = features[eligible]
    m = len(eligible)
    if m <= target:
        chosen = sorted(eligible.tolist())
        return chosen, {idx: "representative" for idx in chosen}

    n_rep = max(1, min(target, int(round(target * 0.60))))
    rng = np.random.default_rng(int(seed))

    # Deterministic K-Means++ initialization + Lloyd iterations on cosine-normalized descriptors.
    centers_local: list[int] = [int(np.argmax(sharpness[eligible]))]
    min_d2 = np.sum((sub - sub[centers_local[0]]) ** 2, axis=1)
    for _ in range(1, n_rep):
        next_local = int(np.argmax(min_d2))
        centers_local.append(next_local)
        d2 = np.sum((sub - sub[next_local]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)

    centroids = sub[centers_local].copy()
    labels = np.zeros((m,), dtype=int)
    for _ in range(8):
        dists = np.sum((sub[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for k in range(n_rep):
            members = np.nonzero(labels == k)[0]
            if len(members) > 0:
                c = sub[members].mean(axis=0)
                c_norm = float(np.linalg.norm(c))
                centroids[k] = c / max(c_norm, 1e-6)
            else:
                centroids[k] = sub[int(rng.integers(0, m))]

    selected_local: list[int] = []
    roles: dict[int, str] = {}
    used_local: set[int] = set()
    for k in range(n_rep):
        members = np.nonzero(labels == k)[0]
        if len(members) == 0:
            continue
        d_c = np.sum((sub[members] - centroids[k]) ** 2, axis=1)
        best_local = int(members[int(np.argmin(d_c))])
        if best_local not in used_local:
            used_local.add(best_local)
            selected_local.append(best_local)
            roles[int(eligible[best_local])] = "representative"

    # Fill remaining budget with farthest-point coreset for rare/extreme postures (rearing, grooming, corners).
    if selected_local:
        min_dist = np.min(
            np.sum((sub[:, None, :] - sub[selected_local][None, :, :]) ** 2, axis=2),
            axis=1,
        )
    else:
        min_dist = np.ones((m,), dtype=np.float32)

    while len(selected_local) < target:
        min_dist_masked = min_dist.copy()
        for u in used_local:
            min_dist_masked[u] = -1.0
        far_local = int(np.argmax(min_dist_masked))
        if far_local in used_local:
            break
        used_local.add(far_local)
        selected_local.append(far_local)
        roles[int(eligible[far_local])] = "diverse_outlier"
        d_new = np.sum((sub - sub[far_local]) ** 2, axis=1)
        min_dist = np.minimum(min_dist, d_new)

    chosen = sorted(int(eligible[i]) for i in selected_local)
    return chosen, roles


def _sample_frames_with_metadata(
    source_path: Path,
    max_samples: int = 24,
    *,
    strategy: str = "diverse",
    seed: int = 42,
) -> tuple[list[np.ndarray], list[dict[str, Any]], dict[str, float]]:
    """Sample frames from a video or image directory using diverse coreset or uniform sampling."""
    sampling_mode = str(strategy or "diverse").strip().lower()
    if sampling_mode not in {"diverse", "uniform"}:
        sampling_mode = "diverse"

    if source_path.is_dir():
        img_paths = sorted(
            p
            for p in source_path.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not img_paths:
            raise ValueError(f"No image files found in directory: {source_path}")
        pool_limit = (
            min(len(img_paths), max(max_samples * 4, 72))
            if sampling_mode == "diverse"
            else max_samples
        )
        pick_indices = (
            np.linspace(
                0, len(img_paths) - 1, num=max(1, pool_limit), dtype=int
            ).tolist()
            if len(img_paths) > pool_limit
            else list(range(len(img_paths)))
        )
        pool_frames: list[np.ndarray] = []
        pool_indices: list[int] = []
        seen_img_idx: set[int] = set()
        for orig_idx in pick_indices:
            if orig_idx in seen_img_idx:
                continue
            seen_img_idx.add(orig_idx)
            img = cv2.imread(str(img_paths[orig_idx]), cv2.IMREAD_COLOR)
            if img is not None:
                pool_frames.append(img)
                pool_indices.append(int(orig_idx))
        if not pool_frames:
            raise ValueError(f"Failed to decode images in directory: {source_path}")
        h, w = pool_frames[0].shape[:2]
        feats, sharp, motion = _compute_lightweight_frame_descriptors(pool_frames)
        if sampling_mode == "diverse" and len(pool_frames) > max_samples:
            chosen_pos, roles = _select_diverse_pool_indices(
                feats, sharp, num_select=max_samples, seed=seed
            )
        else:
            chosen_pos = list(range(min(len(pool_frames), max_samples)))
            roles = {pos: "uniform" for pos in chosen_pos}

        frames = [pool_frames[pos] for pos in chosen_pos]
        records = [
            {
                "source_video": str(source_path),
                "frame_index": int(pool_indices[pos]),
                "timestamp_sec": round(float(pool_indices[pos]) / 10.0, 3),
                "sharpness_score": round(float(sharp[pos]), 2),
                "motion_score": round(float(motion[pos]), 3),
                "selection_role": roles.get(pos, sampling_mode),
            }
            for pos in chosen_pos
        ]
        return (
            frames,
            records,
            {
                "width": float(w),
                "height": float(h),
                "fps": 10.0,
                "total_frames": float(len(img_paths)),
            },
        )

    if not source_path.is_file():
        raise FileNotFoundError(f"Example video/image source not found: {source_path}")

    if source_path.suffix.lower() in IMAGE_EXTENSIONS:
        img = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Unable to read image file: {source_path}")
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sharp_val = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        return (
            [img],
            [
                {
                    "source_video": str(source_path),
                    "frame_index": 0,
                    "timestamp_sec": 0.0,
                    "sharpness_score": round(sharp_val, 2),
                    "motion_score": 0.0,
                    "selection_role": "single_image",
                }
            ],
            {
                "width": float(w),
                "height": float(h),
                "fps": 1.0,
                "total_frames": 1.0,
            },
        )

    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video file: {source_path}")
    try:
        from annolid.utils.video_probe import probe_capture_metadata

        meta = probe_capture_metadata(
            cap, source_path, default_fps=30.0, min_valid_fps=0.1, cv2_module=cv2
        )
        total = meta.frame_count
        fps = meta.fps
        width = meta.width
        height = meta.height

        pool_target = (
            max(max_samples * 4, 72)
            if sampling_mode == "diverse"
            else max(1, max_samples)
        )
        pool_frames = []
        pool_indices = []
        if total > 0:
            n_pick = min(max(1, pool_target), total)
            indices = np.linspace(0, max(0, total - 1), num=n_pick, dtype=int)
            seen: set[int] = set()
            for idx in indices.tolist():
                if idx in seen:
                    continue
                seen.add(idx)
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if ok and frame is not None:
                    pool_frames.append(frame)
                    pool_indices.append(int(idx))
        if not pool_frames:
            # Fallback sequential read for containers with unknown frame count.
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            read_count = 0
            while len(pool_frames) < pool_target and read_count < pool_target * 10:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if read_count % 2 == 0:
                    pool_frames.append(frame)
                    pool_indices.append(int(read_count))
                read_count += 1
            if total <= 0:
                total = max(len(pool_frames), read_count)
        if not pool_frames:
            raise ValueError(f"No readable frames decoded from video: {source_path}")
        if width <= 0 or height <= 0:
            height, width = pool_frames[0].shape[:2]

        feats, sharp, motion = _compute_lightweight_frame_descriptors(pool_frames)
        if sampling_mode == "diverse" and len(pool_frames) > max_samples:
            chosen_pos, roles = _select_diverse_pool_indices(
                feats, sharp, num_select=max_samples, seed=seed
            )
        else:
            if len(pool_frames) > max_samples:
                chosen_pos = np.linspace(
                    0, len(pool_frames) - 1, num=max(1, max_samples), dtype=int
                ).tolist()
            else:
                chosen_pos = list(range(len(pool_frames)))
            roles = {pos: "uniform" for pos in chosen_pos}

        frames = [pool_frames[pos] for pos in chosen_pos]
        records = [
            {
                "source_video": str(source_path),
                "frame_index": int(pool_indices[pos]),
                "timestamp_sec": round(float(pool_indices[pos]) / float(fps), 3),
                "sharpness_score": round(float(sharp[pos]), 2),
                "motion_score": round(float(motion[pos]), 3),
                "selection_role": roles.get(pos, sampling_mode),
            }
            for pos in chosen_pos
        ]
        return (
            frames,
            records,
            {
                "width": float(width),
                "height": float(height),
                "fps": float(fps),
                "total_frames": float(max(total, len(frames))),
            },
        )
    finally:
        cap.release()


def _sample_frames_from_source(
    source_path: Path, max_samples: int = 24, *, strategy: str = "diverse"
) -> tuple[list[np.ndarray], dict[str, float]]:
    """Sample representative BGR frames from a video file or directory of images."""
    frames, _records, meta = _sample_frames_with_metadata(
        source_path, max_samples=max_samples, strategy=strategy
    )
    return frames, meta


def _estimate_noise_sigma(gray: np.ndarray) -> float:
    """Robust MAD noise estimate using a 3x3 high-pass Laplacian kernel (Immerkaer 1996)."""
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    conv = cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, kernel)
    sigma = float(np.median(np.abs(conv))) * math.sqrt(math.pi / 2.0) / (6.0 * 0.6745)
    return max(0.0, min(40.0, sigma))


def _estimate_vignette_strength(gray: np.ndarray) -> float:
    """Estimate radial illumination dropoff between image center and corners in [0, 1]."""
    h, w = gray.shape[:2]
    if h < 16 or w < 16:
        return 0.0
    cy0, cy1 = int(h * 0.30), int(h * 0.70)
    cx0, cx1 = int(w * 0.30), int(w * 0.70)
    center_mean = float(np.mean(gray[cy0:cy1, cx0:cx1]))
    ch, cw = max(4, h // 8), max(4, w // 8)
    corners = np.concatenate(
        [
            gray[:ch, :cw].ravel(),
            gray[:ch, -cw:].ravel(),
            gray[-ch:, :cw].ravel(),
            gray[-ch:, -cw:].ravel(),
        ]
    )
    corner_mean = float(np.mean(corners))
    if center_mean <= 1.0:
        return 0.0
    dropoff = max(0.0, (center_mean - corner_mean) / max(center_mean, 1.0))
    return round(min(1.0, dropoff), 4)


def _detect_circular_arena(bg_gray: np.ndarray) -> bool:
    """Detect prominent circular arena enclosure via Hough circles."""
    h, w = bg_gray.shape[:2]
    min_dim = min(h, w)
    if min_dim < 48:
        return False
    blurred = cv2.GaussianBlur(bg_gray, (5, 5), 1.2)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min_dim * 0.4,
        param1=90,
        param2=42,
        minRadius=int(min_dim * 0.28),
        maxRadius=int(min_dim * 0.52),
    )
    if circles is None:
        return False
    circles_arr = np.asarray(circles, dtype=np.float32)
    if circles_arr.size < 3 or circles_arr.shape[-1] != 3:
        return False
    cx, cy, r = [float(v) for v in circles_arr.reshape(-1, 3)[0]]
    near_center = abs(cx - w * 0.5) < w * 0.18 and abs(cy - h * 0.5) < h * 0.18
    return bool(near_center and r >= min_dim * 0.28)


def _detect_light_dark_box(bg_gray: np.ndarray) -> bool:
    """Detect split light/dark two-compartment box along horizontal or vertical axis."""
    h, w = bg_gray.shape[:2]
    if h < 24 or w < 24:
        return False
    left = float(np.mean(bg_gray[:, : w // 2]))
    right = float(np.mean(bg_gray[:, w // 2 :]))
    top = float(np.mean(bg_gray[: h // 2, :]))
    bottom = float(np.mean(bg_gray[h // 2 :, :]))
    split_h = abs(left - right)
    split_v = abs(top - bottom)
    # Require one side to be genuinely dark (<65) and the other bright (>135)
    if split_h > 75.0 and min(left, right) < 65.0 and max(left, right) > 135.0:
        return True
    if split_v > 75.0 and min(top, bottom) < 65.0 and max(top, bottom) > 135.0:
        return True
    return False


def _detect_wire_bars(bg_gray: np.ndarray) -> bool:
    """Detect repeating parallel high-contrast overhead wire-bar occluders."""
    h, w = bg_gray.shape[:2]
    if h < 48 or w < 48:
        return False
    # Contrast-normalize before Canny so dark IR wire-bar lids are detected reliably.
    norm = cv2.normalize(bg_gray, None, 0, 255, cv2.NORM_MINMAX)
    edges = cv2.Canny(norm, 50, 140)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=max(40, int(min(h, w) * 0.35)),
        minLineLength=int(min(h, w) * 0.45),
        maxLineGap=12,
    )
    if lines is None:
        return False
    lines_arr = np.asarray(lines, dtype=np.float32)
    if lines_arr.size < 4 or lines_arr.shape[-1] != 4:
        return False
    horiz_ys: list[float] = []
    vert_xs: list[float] = []
    for line in lines_arr.reshape(-1, 4):
        x1, y1, x2, y2 = [float(v) for v in line]
        dx, dy = abs(x2 - x1), abs(y2 - y1)
        if dx > dy * 6.0:
            horiz_ys.append(0.5 * (y1 + y2))
        elif dy > dx * 6.0:
            vert_xs.append(0.5 * (x1 + x2))

    def _has_periodic_bars(coords: list[float], span: float) -> bool:
        if len(coords) < 5:
            return False
        coords_sorted = sorted(coords)
        merged: list[float] = [coords_sorted[0]]
        for c in coords_sorted[1:]:
            if c - merged[-1] > max(6.0, span * 0.03):
                merged.append(c)
        if len(merged) < 5:
            return False
        gaps = np.diff(merged)
        med = float(np.median(gaps))
        if med <= 0:
            return False
        cv_gap = float(np.std(gaps) / med)
        return cv_gap < 0.35

    return _has_periodic_bars(horiz_ys, float(h)) or _has_periodic_bars(
        vert_xs, float(w)
    )


def _analyze_foreground_subjects(
    frames_bgr: Sequence[np.ndarray], bg_bgr: np.ndarray
) -> dict[str, float]:
    """Estimate subject count, footprint, aspect ratio, motion activity, and luminance from frame diffs."""
    h, w = bg_bgr.shape[:2]
    frame_area = float(max(1, h * w))
    bg_gray = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    blob_counts: list[int] = []
    blob_area_ratios: list[float] = []
    blob_lumas: list[float] = []
    blob_aspects: list[float] = []
    fg_deltas: list[float] = []
    prev_mask_bool: Optional[np.ndarray] = None

    min_blob_px = max(12, int(frame_area * 0.00025))
    max_blob_px = int(frame_area * 0.45)

    for frame in frames_bgr:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        diff = np.abs(gray - bg_gray)
        thr = max(16.0, float(np.percentile(diff, 96.5)) * 0.55)
        mask = (diff >= thr).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask_bool = mask > 0
        if prev_mask_bool is not None:
            union = int(np.count_nonzero(mask_bool | prev_mask_bool))
            if union > 0:
                inter = int(np.count_nonzero(mask_bool & prev_mask_bool))
                fg_deltas.append(1.0 - (inter / float(union)))
        prev_mask_bool = mask_bool

        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
        candidates: list[tuple[int, int]] = []
        for lbl_idx in range(1, n_labels):
            area = int(stats[lbl_idx, cv2.CC_STAT_AREA])
            if min_blob_px <= area <= max_blob_px:
                candidates.append((area, lbl_idx))
        if candidates:
            # Drop tiny fragmented limb/reflection specks (< 15% of largest moving blob)
            max_area = max(a for a, _ in candidates)
            area_floor = max(min_blob_px, int(max_area * 0.15))
            kept = [(a, idx) for a, idx in candidates if a >= area_floor]
            blob_counts.append(len(kept))
            for area, lbl_idx in kept:
                blob_area_ratios.append(area / frame_area)
                blob_lumas.append(float(np.mean(gray[labels == lbl_idx])))
                bw = float(max(1, int(stats[lbl_idx, cv2.CC_STAT_WIDTH])))
                bh = float(max(1, int(stats[lbl_idx, cv2.CC_STAT_HEIGHT])))
                blob_aspects.append(max(bw, bh) / max(1.0, min(bw, bh)))

    est_count = int(round(float(np.median(blob_counts)))) if blob_counts else 1
    est_count = max(1, min(12, est_count))
    med_area = float(np.median(blob_area_ratios)) if blob_area_ratios else 0.025
    luma_mean = float(np.mean(blob_lumas)) if blob_lumas else 85.0
    luma_spread = float(np.std(blob_lumas)) if len(blob_lumas) >= 2 else 0.0
    med_aspect = float(np.median(blob_aspects)) if blob_aspects else 1.6
    motion_score = float(np.median(fg_deltas)) if fg_deltas else 0.35
    return {
        "subject_count": float(est_count),
        "median_area_ratio": med_area,
        "subject_luma_mean": luma_mean,
        "subject_luma_spread": luma_spread,
        "subject_aspect_ratio": med_aspect,
        "motion_score": motion_score,
    }


def _measure_frames_photometry(resized: Sequence[np.ndarray]) -> dict[str, Any]:
    """Compute color, luminance, grayscale/IR, sharpness, blur, noise, and vignette stats."""
    lab_means: list[np.ndarray] = []
    lab_stds: list[np.ndarray] = []
    rgb_means: list[np.ndarray] = []
    rgb_stds: list[np.ndarray] = []
    sats: list[float] = []
    lumas: list[float] = []
    luma_stds: list[float] = []
    sharpnesses: list[float] = []
    noises: list[float] = []
    vignettes: list[float] = []
    channel_diffs: list[float] = []

    for frame in resized:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        rgb_f = rgb.astype(np.float32)
        rgb_means.append(rgb_f.reshape(-1, 3).mean(axis=0))
        rgb_stds.append(rgb_f.reshape(-1, 3).std(axis=0))
        lab_means.append(lab.reshape(-1, 3).mean(axis=0))
        lab_stds.append(lab.reshape(-1, 3).std(axis=0))
        sats.append(float(np.mean(hsv[:, :, 1])))
        lumas.append(float(np.mean(gray)))
        luma_stds.append(float(np.std(gray)))
        sharpnesses.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
        noises.append(_estimate_noise_sigma(gray))
        vignettes.append(_estimate_vignette_strength(gray))
        ch_diff = (
            np.mean(np.abs(rgb_f[:, :, 0] - rgb_f[:, :, 1]))
            + np.mean(np.abs(rgb_f[:, :, 1] - rgb_f[:, :, 2]))
        ) * 0.5
        channel_diffs.append(float(ch_diff))

    mean_luma = float(np.mean(lumas))
    std_luma = float(np.mean(luma_stds))
    mean_sat = float(np.mean(sats))
    mean_ch_diff = float(np.mean(channel_diffs))
    mean_sharpness = float(np.mean(sharpnesses))
    mean_noise = float(np.mean(noises))
    mean_vignette = float(np.mean(vignettes))
    rgb_mean_vec = np.mean(rgb_means, axis=0)
    rgb_std_vec = np.mean(rgb_stds, axis=0)
    lab_mean_vec = np.mean(lab_means, axis=0)
    lab_std_vec = np.mean(lab_stds, axis=0)

    # Robust monochrome/IR check: tolerates YUV420 chroma quantization drift on dark MP4s
    # where Lab a/b channels remain tightly centered near neutral 128 with near-zero std.
    lab_chroma_offset = max(
        abs(float(lab_mean_vec[1]) - 128.0), abs(float(lab_mean_vec[2]) - 128.0)
    )
    lab_chroma_std = max(float(lab_std_vec[1]), float(lab_std_vec[2]))
    is_grayscale = bool(
        mean_sat < 14.0
        or mean_ch_diff < 4.5
        or (lab_chroma_offset < 5.0 and lab_chroma_std < 3.0)
    )

    if mean_sharpness < 25.0:
        est_blur = 1.6
    elif mean_sharpness < 60.0:
        est_blur = 0.9
    elif mean_sharpness < 120.0:
        est_blur = 0.4
    else:
        est_blur = 0.0

    return {
        "is_grayscale": is_grayscale,
        "mean_luminance": round(mean_luma, 2),
        "std_luminance": round(std_luma, 2),
        "mean_saturation": round(mean_sat, 2),
        "lab_mean": [round(float(x), 2) for x in lab_mean_vec.tolist()],
        "lab_std": [round(float(x), 2) for x in lab_std_vec.tolist()],
        "rgb_mean": [round(float(x), 2) for x in rgb_mean_vec.tolist()],
        "rgb_std": [round(float(x), 2) for x in rgb_std_vec.tolist()],
        "sharpness_laplacian_var": round(mean_sharpness, 2),
        "estimated_blur_sigma": round(est_blur, 3),
        "estimated_noise_sigma": round(mean_noise, 3),
        "vignette_strength": round(mean_vignette, 4),
    }


def _estimate_mouse_body_scale(median_area_ratio: float, camera_view: str) -> float:
    """Calibrate 3D mouse `body_scale` in [0.75, 1.35] from measured footprint vs camera view."""
    expected = _EXPECTED_MOUSE_AREA_BY_CAMERA.get(str(camera_view), 0.032)
    if median_area_ratio <= 1e-5 or expected <= 1e-5:
        return 1.0
    raw = math.sqrt(float(median_area_ratio) / float(expected))
    damped = 1.0 + 0.65 * (raw - 1.0)
    return round(float(np.clip(damped, 0.75, 1.35)), 3)


def _save_sample_montage(
    frames_bgr: Sequence[np.ndarray], output_path: Path, max_tiles: int = 4
) -> str:
    if not frames_bgr:
        return ""
    indices = np.linspace(
        0, len(frames_bgr) - 1, num=min(max_tiles, len(frames_bgr)), dtype=int
    )
    tiles: list[np.ndarray] = []
    target_w, target_h = 320, 240
    for idx in indices.tolist():
        tile = cv2.resize(
            frames_bgr[idx], (target_w, target_h), interpolation=cv2.INTER_AREA
        )
        cv2.putText(
            tile,
            f"Sample {len(tiles) + 1}",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        tiles.append(tile)
    if len(tiles) == 1:
        montage = tiles[0]
    elif len(tiles) == 2:
        montage = np.concatenate(tiles, axis=1)
    else:
        while len(tiles) < 4:
            tiles.append(np.zeros_like(tiles[0]))
        top = np.concatenate(tiles[:2], axis=1)
        bot = np.concatenate(tiles[2:4], axis=1)
        montage = np.concatenate([top, bot], axis=0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), montage)
    return str(output_path)


def _collect_video_samples_and_backgrounds(
    resolved_paths: Sequence[Path],
    *,
    max_samples_per_video: int,
    sampling_mode: str,
    seed: int,
) -> tuple[
    list[np.ndarray],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[np.ndarray],
    list[dict[str, float]],
    int,
    int,
    float,
    int,
]:
    """Sample each input video/folder and compute per-video median backgrounds and stats."""
    all_frames: list[np.ndarray] = []
    all_sample_records: list[dict[str, Any]] = []
    per_video_entries: list[dict[str, Any]] = []
    per_video_backgrounds_full: list[np.ndarray] = []
    per_video_fg_stats: list[dict[str, float]] = []
    ref_width = 0
    ref_height = 0
    ref_fps = 30.0
    total_frames_sum = 0

    for idx, src in enumerate(resolved_paths):
        frames, sample_recs, meta = _sample_frames_with_metadata(
            src,
            max_samples=max_samples_per_video,
            strategy=sampling_mode,
            seed=int(seed) + idx * 31,
        )
        vid_w = int(meta["width"])
        vid_h = int(meta["height"])
        vid_fps = float(meta["fps"])
        if idx == 0:
            ref_width = vid_w
            ref_height = vid_h
            ref_fps = vid_fps
        total_frames_sum += int(meta["total_frames"])

        # Compute clean per-video median background & photometry before resizing across videos.
        vid_an_w = min(vid_w, 480)
        vid_an_h = max(16, int(round(vid_h * (vid_an_w / max(1, vid_w)))))
        vid_resized = [
            cv2.resize(f, (vid_an_w, vid_an_h), interpolation=cv2.INTER_AREA)
            for f in frames
        ]
        vid_bg_small = np.median(np.stack(vid_resized, axis=0), axis=0).astype(np.uint8)
        vid_bg_full = cv2.resize(
            vid_bg_small, (ref_width, ref_height), interpolation=cv2.INTER_LINEAR
        )
        per_video_backgrounds_full.append(vid_bg_full)

        vid_photo = _measure_frames_photometry(vid_resized)
        vid_fg = _analyze_foreground_subjects(vid_resized, vid_bg_small)
        per_video_fg_stats.append(vid_fg)
        per_video_entries.append(
            {
                "video_index": idx,
                "video_path": str(src),
                "width": vid_w,
                "height": vid_h,
                "fps": round(vid_fps, 2),
                "total_frames": int(meta["total_frames"]),
                "sampled_frames": len(frames),
                "estimated_subject_count": int(vid_fg["subject_count"]),
                "median_subject_area_ratio": round(
                    float(vid_fg["median_area_ratio"]), 5
                ),
                **vid_photo,
                "reference_background_path": "",
            }
        )

        for f, srec in zip(frames, sample_recs):
            if f.shape[1] != ref_width or f.shape[0] != ref_height:
                f = cv2.resize(f, (ref_width, ref_height), interpolation=cv2.INTER_AREA)
            all_frames.append(f)
            all_sample_records.append(
                {
                    **srec,
                    "video_index": idx,
                    "sample_id": len(all_sample_records),
                }
            )

    return (
        all_frames,
        all_sample_records,
        per_video_entries,
        per_video_backgrounds_full,
        per_video_fg_stats,
        ref_width,
        ref_height,
        ref_fps,
        total_frames_sum,
    )


def _infer_species_profile(
    resolved_paths: Sequence[Path],
    *,
    species_hint: str,
    med_area: float,
    mean_luma: float,
    rationale: dict[str, str],
) -> tuple[str, float]:
    """Infer simulation species and confidence from hint, filenames, and footprint."""
    hint = str(species_hint or "auto").strip().lower()
    if hint in {"mouse", "rat", "fly"}:
        rationale["species"] = f"Explicitly set by user (`{hint}`)."
        return hint, 1.0

    # Tiny dark subjects on bright/circular arena strongly suggest Drosophila / fly assays.
    joined_names = " ".join(p.name.lower() for p in resolved_paths)
    name_tokens = set(re.findall(r"[a-z0-9]+", joined_names))

    def _has_cue(
        exact_tokens: tuple[str, ...], substrings: tuple[str, ...] = ()
    ) -> bool:
        return bool(name_tokens.intersection(exact_tokens)) or any(
            sub in joined_names for sub in substrings
        )

    if _has_cue(("fly", "flies", "wing", "wings", "flybody"), ("drosoph",)):
        rationale["species"] = "Matched fly/Drosophila cue in example filename."
        return "fly", 0.92
    if _has_cue(
        ("rat", "rats", "longevans", "wistar", "sprague"),
        ("long_evans", "rat_ncap"),
    ):
        rationale["species"] = "Matched rat/Long-Evans cue in example filename."
        return "rat", 0.92
    if _has_cue(("mouse", "mice", "rodent", "calms", "ventral"), ("calms",)):
        rationale["species"] = "Matched mouse/rodent cue in example filename."
        return "mouse", 0.92
    if med_area < 0.0045 and mean_luma > 135.0:
        rationale["species"] = (
            f"Small subject footprint ({med_area:.4f} of frame) on bright arena "
            f"(luminance {mean_luma:.1f}) suggests fly/insect assay."
        )
        return "fly", 0.72

    rationale["species"] = (
        f"Subject footprint ({med_area:.4f} of frame) aligns with rodent/mouse assay."
    )
    return "mouse", 0.68


def _infer_lighting_preset(
    *,
    is_grayscale: bool,
    mean_luma: float,
    mean_sat: float,
    rgb_mean_vec: np.ndarray,
    rationale: dict[str, str],
) -> str:
    """Infer simulation lighting preset from photometric measurements."""
    if is_grayscale:
        if mean_luma < 85.0:
            rationale["lighting"] = (
                f"Low-luminance monochrome footage (mean={mean_luma:.1f}, sat={mean_sat:.1f}) -> `ir_night`."
            )
            return "ir_night"
        rationale["lighting"] = (
            f"Monochrome/grayscale footage (mean={mean_luma:.1f}, sat={mean_sat:.1f}) -> `calms_gray`."
        )
        return "calms_gray"

    warm_bias = float(rgb_mean_vec[0] - rgb_mean_vec[2])
    if mean_luma < 92.0 and warm_bias > 12.0:
        rationale["lighting"] = (
            f"Dim warm illumination (mean={mean_luma:.1f}, R-B={warm_bias:.1f}) -> `dim_warm`."
        )
        return "dim_warm"
    if mean_luma < 65.0:
        rationale["lighting"] = (
            f"Very dark lighting (mean={mean_luma:.1f}) -> `ir_night`."
        )
        return "ir_night"
    rationale["lighting"] = (
        f"Standard color illumination (mean={mean_luma:.1f}, sat={mean_sat:.1f}) -> `default`."
    )
    return "default"


def _infer_fly_scene_profile(
    *,
    joined_names: str,
    bg_gray: np.ndarray,
    med_area: float,
    rationale: dict[str, str],
) -> tuple[str, str, str, str, list[str], float]:
    """Infer fly arena, camera view, coat, headstage, scenarios, and body scale."""
    tokens = set(re.findall(r"[a-z0-9]+", joined_names))
    arena = "circular_open_field" if _detect_circular_arena(bg_gray) else "open_field"
    if tokens.intersection({"side", "lateral", "sideview"}):
        camera_view = "walker/side"
        rationale["camera_view"] = (
            "Filename indicates lateral/side recording -> `walker/side`."
        )
    elif tokens.intersection({"back", "rear", "posterior"}):
        camera_view = "walker/back"
        rationale["camera_view"] = "Filename indicates rear view -> `walker/back`."
    elif med_area > 0.04:
        camera_view = "walker/hero"
        rationale["camera_view"] = (
            f"Large close-up fly footprint ({med_area:.3f}) -> `walker/hero`."
        )
    else:
        camera_view = "walker/track1"
        rationale["camera_view"] = (
            f"Arena/tracking fly footprint ({med_area:.4f}) -> `walker/track1`."
        )
    if tokens.intersection({"flight", "takeoff", "flying"}):
        scenarios = ["escape_takeoff", "flight_imitation"]
    elif tokens.intersection({"groom", "grooming"}):
        scenarios = ["grooming", "walk_imitation"]
    else:
        scenarios = ["walk_imitation", "forage_walk", "grooming"]
    rationale["arena"] = f"Inferred `{arena}` fly arena geometry."
    return arena, camera_view, "default", "none", scenarios, 1.0


def _infer_rat_scene_profile(
    *,
    joined_names: str,
    bg_gray: np.ndarray,
    subj_luma: float,
    subj_spread: float,
    rationale: dict[str, str],
) -> tuple[str, str, str, str, list[str], float]:
    """Infer rat arena, camera view, coat, headstage, scenarios, and body scale."""
    tokens = set(re.findall(r"[a-z0-9]+", joined_names))
    if tokens.intersection({"bumpy", "terrain"}):
        arena = "bumpy_terrain"
        rationale["arena"] = "Bumpy terrain cue detected -> `bumpy_terrain`."
    elif tokens.intersection({"treadmill", "belt"}):
        arena = "treadmill"
        rationale["arena"] = "Treadmill cue detected -> `treadmill`."
    elif tokens.intersection({"plus", "epm"}) or "elevated_plus" in joined_names:
        arena = "elevated_plus_maze"
        rationale["arena"] = "Elevated plus maze cue detected -> `elevated_plus_maze`."
    elif _detect_circular_arena(bg_gray):
        arena = "circular_open_field"
        rationale["arena"] = (
            "Detected circular arena boundary -> `circular_open_field`."
        )
    else:
        arena = "open_field"
        rationale["arena"] = "Rectangular arena profile -> `open_field`."

    if tokens.intersection({"ventral", "bottom"}):
        camera_view = "ventral"
        rationale["camera_view"] = "Ventral gait cue -> `ventral`."
    elif tokens.intersection({"side", "lateral", "right", "sideview"}):
        camera_view = "track_right"
        rationale["camera_view"] = "Lateral/side view cue -> `track_right`."
    elif tokens.intersection({"front", "frontal"}):
        camera_view = "track_front"
        rationale["camera_view"] = "Frontal view cue -> `track_front`."
    elif tokens.intersection({"top", "overhead", "topdown"}):
        camera_view = "track_top"
        rationale["camera_view"] = "Overhead camera cue -> `track_top`."
    else:
        camera_view = "oblique"
        rationale["camera_view"] = "Default 3D rat locomotion perspective -> `oblique`."

    if tokens.intersection({"cinnamon", "brown"}):
        coat_pair = "cinnamon"
        rationale["coat_pair"] = "Cinnamon coat cue -> `cinnamon`."
    elif tokens.intersection({"gray", "grey"}):
        coat_pair = "gray"
        rationale["coat_pair"] = "Gray coat cue -> `gray`."
    elif subj_luma > 135.0 and subj_spread < 24.0:
        coat_pair = "gray"
        rationale["coat_pair"] = (
            f"Lighter uniform subject luminance ({subj_luma:.1f}) -> `gray`."
        )
    else:
        coat_pair = "black_hooded"
        rationale["coat_pair"] = "Default Long-Evans hooded rat coat -> `black_hooded`."

    if arena == "bumpy_terrain":
        scenarios = ["bumpy_terrain", "trot", "walk"]
    elif tokens.intersection({"bound", "bounding", "gallop", "galloping"}):
        scenarios = ["bound", "gait_transition", "trot"]
    elif tokens.intersection({"ablation", "ablated", "v0"}) or "ablat" in joined_names:
        scenarios = ["v0_ablation_bound", "trot"]
    else:
        scenarios = ["trot", "walk", "gait_transition"]
    return arena, camera_view, coat_pair, "none", scenarios, 1.0


def _infer_mouse_scene_profile(
    *,
    joined_names: str,
    bg_gray: np.ndarray,
    has_wire_bars: bool,
    med_area: float,
    subj_luma: float,
    subj_spread: float,
    lighting: str,
    est_count: int,
    motion_activity: str,
    rationale: dict[str, str],
) -> tuple[str, str, str, str, list[str], float]:
    """Infer mouse arena, camera view, coat, headstage, scenarios, and body scale."""
    scene_tokens = set(re.findall(r"[a-z0-9]+", joined_names))
    if (
        scene_tokens.intersection({"home", "cage", "homecage"})
        or "home_cage" in joined_names
        or has_wire_bars
    ):
        arena = "home_cage"
        rationale["arena"] = "Home-cage / wire-bar cues detected -> `home_cage`."
    elif scene_tokens.intersection({"plus", "epm"}) or "elevated_plus" in joined_names:
        arena = "elevated_plus_maze"
        rationale["arena"] = "Elevated plus maze cue detected -> `elevated_plus_maze`."
    elif "y_maze" in joined_names or "ymaze" in scene_tokens:
        arena = "y_maze"
        rationale["arena"] = "Y-maze cue detected -> `y_maze`."
    elif "t_maze" in joined_names or "tmaze" in scene_tokens:
        arena = "t_maze"
        rationale["arena"] = "T-maze cue detected -> `t_maze`."
    elif "three_chamber" in joined_names:
        arena = "three_chamber"
        rationale["arena"] = "Three-chamber cue detected -> `three_chamber`."
    elif "barnes" in scene_tokens:
        arena = "barnes_maze"
        rationale["arena"] = "Barnes maze cue detected -> `barnes_maze`."
    elif scene_tokens.intersection({"novel", "object"}):
        arena = "novel_object"
        rationale["arena"] = "Novel-object cue detected -> `novel_object`."
    elif _detect_light_dark_box(bg_gray):
        arena = "light_dark_box"
        rationale["arena"] = (
            "Detected strong split dark/bright compartments -> `light_dark_box`."
        )
    elif _detect_circular_arena(bg_gray):
        arena = "circular_open_field"
        rationale["arena"] = (
            "Detected circular enclosure boundary -> `circular_open_field`."
        )
    else:
        arena = "open_field"
        rationale["arena"] = "Rectangular arena profile -> `open_field`."

    if (
        scene_tokens.intersection({"ventral", "bottom", "gait"})
        or "bottom_up" in joined_names
    ):
        camera_view = "bottom-up"
        rationale["camera_view"] = "Ventral/bottom-up gait cue -> `bottom-up`."
    elif (
        scene_tokens.intersection({"oblique", "rear", "rearing", "side", "sideview"})
        or "side_view" in joined_names
    ):
        camera_view = "oblique-close" if med_area > 0.03 else "oblique"
        rationale["camera_view"] = f"Oblique/rearing cue -> `{camera_view}`."
    elif arena == "home_cage":
        camera_view = "home-cage-top"
        rationale["camera_view"] = (
            "Matched home-cage overhead camera -> `home-cage-top`."
        )
    elif med_area > 0.035:
        camera_view = "top-close"
        rationale["camera_view"] = (
            f"Larger subject footprint ({med_area:.3f}) -> `top-close`."
        )
    else:
        camera_view = "top"
        rationale["camera_view"] = (
            f"Wider arena framing (footprint {med_area:.3f}) -> `top`."
        )

    est_body_scale = _estimate_mouse_body_scale(med_area, camera_view)
    rationale["body_scale"] = (
        f"Calibrated 3D mouse `body_scale={est_body_scale:.2f}` from measured footprint "
        f"({med_area:.4f}) for `{camera_view}` framing."
    )

    if subj_spread > 32.0:
        coat_pair = "default"
        rationale["coat_pair"] = (
            f"Bimodal subject brightness (spread={subj_spread:.1f}) -> mixed black+white (`default`)."
        )
    elif subj_luma < 72.0:
        coat_pair = "c57_pair"
        rationale["coat_pair"] = (
            f"Dark subject luminance (mean={subj_luma:.1f}) -> `c57_pair` (C57BL/6)."
        )
    elif subj_luma > 165.0:
        coat_pair = "balbc_pair"
        rationale["coat_pair"] = (
            f"Bright subject luminance (mean={subj_luma:.1f}) -> `balbc_pair` (BALB/c)."
        )
    else:
        coat_pair = "default"
        rationale["coat_pair"] = (
            f"Mid-tone subject luminance (mean={subj_luma:.1f}) -> `default` (mixed strains)."
        )

    headstage = (
        "resident"
        if any(
            k in joined_names for k in ("miniscope", "headstage", "implant", "fiber")
        )
        else "none"
    )
    if camera_view == "bottom-up":
        scenarios = ["ventral_gait", "arena_explore"]
    elif lighting == "calms_gray" or arena == "home_cage":
        scenarios = ["calms_resident_intruder", "social_huddle", "curled_groom"]
        if motion_activity == "low":
            scenarios.append("calms_corner_huddle")
    elif camera_view.startswith("oblique"):
        scenarios = ["rearing_social", "arena_explore", "social_huddle"]
    elif est_count == 1:
        scenarios = ["arena_explore", "curled_groom", "rearing_social"]
    elif motion_activity == "low":
        scenarios = ["social_huddle", "curled_groom", "arena_explore"]
    else:
        scenarios = ["arena_explore", "social_huddle", "curled_groom"]
    return arena, camera_view, coat_pair, headstage, scenarios, est_body_scale


def _write_analysis_artifacts(
    output_dir: Optional[str | Path],
    *,
    resolved_paths: Sequence[Path],
    bg_full: np.ndarray,
    per_video_backgrounds_full: Sequence[np.ndarray],
    per_video_entries: list[dict[str, Any]],
    all_frames: Sequence[np.ndarray],
    all_sample_records: Sequence[dict[str, Any]],
    sampling_mode: str,
    save_sampled_frames: bool,
) -> tuple[str, list[str], str, str, str]:
    """Write reference backgrounds, sample montage, and sampled frame manifest."""
    ref_bg_path = ""
    ref_bg_paths: list[str] = []
    montage_path = ""
    sampled_dir_str = ""
    sampled_manifest_str = ""

    if output_dir is None:
        return (
            ref_bg_path,
            ref_bg_paths,
            montage_path,
            sampled_dir_str,
            sampled_manifest_str,
        )

    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    bg_file = out / "reference_background.png"
    cv2.imwrite(str(bg_file), bg_full)
    ref_bg_path = str(bg_file)

    for v_idx, v_bg in enumerate(per_video_backgrounds_full):
        if v_idx == 0:
            v_bg_file = bg_file
        else:
            v_bg_file = out / f"reference_background_v{v_idx + 1:02d}.png"
            cv2.imwrite(str(v_bg_file), v_bg)
        ref_bg_paths.append(str(v_bg_file))
        per_video_entries[v_idx]["reference_background_path"] = str(v_bg_file)

    montage_path = _save_sample_montage(
        all_frames, out / "example_samples.png", max_tiles=4
    )

    if save_sampled_frames and all_frames:
        sampled_dir = out / "sampled_frames"
        sampled_dir.mkdir(parents=True, exist_ok=True)
        manifest_items: list[dict[str, Any]] = []
        for frame_img, srec in zip(all_frames, all_sample_records):
            v_i = int(srec["video_index"])
            f_i = int(srec["frame_index"])
            s_id = int(srec["sample_id"])
            fname = f"v{v_i + 1:02d}_f{f_i:06d}_s{s_id:03d}.jpg"
            fpath = sampled_dir / fname
            cv2.imwrite(str(fpath), frame_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            manifest_items.append(
                {
                    **srec,
                    "saved_path": str(fpath),
                }
            )
        manifest_path = out / "sampled_frames_manifest.json"
        _atomic_write_json(
            manifest_path,
            {
                "schema_version": 1,
                "sampling_strategy": sampling_mode,
                "example_videos": [str(p) for p in resolved_paths],
                "num_sampled": len(manifest_items),
                "frames": manifest_items,
            },
        )
        sampled_dir_str = str(sampled_dir)
        sampled_manifest_str = str(manifest_path)

    return (
        ref_bg_path,
        ref_bg_paths,
        montage_path,
        sampled_dir_str,
        sampled_manifest_str,
    )


def analyze_example_videos(
    video_paths: Iterable[str | Path],
    *,
    species_hint: str = "auto",
    output_dir: Optional[str | Path] = None,
    max_samples_per_video: int = 24,
    sampling_strategy: str = "diverse",
    save_sampled_frames: bool = True,
    seed: int = 42,
) -> VideoEnvironmentProfile:
    """Sample real user videos/image folders and infer matching 3D simulation settings."""
    resolved_paths = [Path(p).expanduser().resolve() for p in video_paths]
    if not resolved_paths:
        raise ValueError("Provide at least one example video or image directory.")

    sampling_mode = str(sampling_strategy or "diverse").strip().lower()
    if sampling_mode not in {"diverse", "uniform"}:
        sampling_mode = "diverse"

    (
        all_frames,
        all_sample_records,
        per_video_entries,
        per_video_backgrounds_full,
        per_video_fg_stats,
        ref_width,
        ref_height,
        ref_fps,
        total_frames_sum,
    ) = _collect_video_samples_and_backgrounds(
        resolved_paths,
        max_samples_per_video=max_samples_per_video,
        sampling_mode=sampling_mode,
        seed=seed,
    )

    # Downscale analysis stack for combined photometry stats & primary background.
    analysis_w = min(ref_width, 480)
    analysis_h = max(16, int(round(ref_height * (analysis_w / max(1, ref_width)))))
    resized = [
        cv2.resize(f, (analysis_w, analysis_h), interpolation=cv2.INTER_AREA)
        for f in all_frames
    ]
    # Primary reference background comes from video 0's clean per-video median so
    # multi-video analysis never produces a ghosted cross-arena average background.
    bg_full = per_video_backgrounds_full[0]
    bg_small = cv2.resize(
        bg_full, (analysis_w, analysis_h), interpolation=cv2.INTER_AREA
    )

    photo_stats = _measure_frames_photometry(resized)
    mean_luma = float(photo_stats["mean_luminance"])
    std_luma = float(photo_stats["std_luminance"])
    mean_sat = float(photo_stats["mean_saturation"])
    mean_sharpness = float(photo_stats["sharpness_laplacian_var"])
    est_blur = float(photo_stats["estimated_blur_sigma"])
    mean_noise = float(photo_stats["estimated_noise_sigma"])
    mean_vignette = float(photo_stats["vignette_strength"])
    rgb_mean_vec = np.asarray(photo_stats["rgb_mean"], dtype=np.float32)
    rgb_std_vec = np.asarray(photo_stats["rgb_std"], dtype=np.float32)
    lab_mean_vec = np.asarray(photo_stats["lab_mean"], dtype=np.float32)
    lab_std_vec = np.asarray(photo_stats["lab_std"], dtype=np.float32)
    is_grayscale = bool(photo_stats["is_grayscale"])

    bg_gray = cv2.cvtColor(bg_small, cv2.COLOR_BGR2GRAY)
    est_count = int(
        round(float(np.median([s["subject_count"] for s in per_video_fg_stats])))
    )
    est_count = max(1, min(12, est_count))
    med_area = float(np.median([s["median_area_ratio"] for s in per_video_fg_stats]))
    subj_luma = float(np.mean([s["subject_luma_mean"] for s in per_video_fg_stats]))
    subj_spread = float(np.max([s["subject_luma_spread"] for s in per_video_fg_stats]))
    med_aspect = float(
        np.median([s["subject_aspect_ratio"] for s in per_video_fg_stats])
    )
    motion_score = float(np.median([s["motion_score"] for s in per_video_fg_stats]))
    if motion_score < 0.22:
        motion_activity = "low"
    elif motion_score > 0.52:
        motion_activity = "high"
    else:
        motion_activity = "medium"

    rationale: dict[str, str] = {
        "sampling": (
            f"Sampled {len(all_frames)} frame(s) across {len(resolved_paths)} source(s) "
            f"using `{sampling_mode}` strategy (motion_activity={motion_activity})."
        )
    }

    species, species_conf = _infer_species_profile(
        resolved_paths,
        species_hint=species_hint,
        med_area=med_area,
        mean_luma=mean_luma,
        rationale=rationale,
    )
    lighting = _infer_lighting_preset(
        is_grayscale=is_grayscale,
        mean_luma=mean_luma,
        mean_sat=mean_sat,
        rgb_mean_vec=rgb_mean_vec,
        rationale=rationale,
    )

    joined_names = " ".join(p.name.lower() for p in resolved_paths)
    has_wire_bars = _detect_wire_bars(bg_gray)
    occluder = "wire_bars" if has_wire_bars else "none"
    rationale["occluder"] = (
        "Detected periodic high-contrast linear bars -> `wire_bars`."
        if has_wire_bars
        else "No periodic wire-bar occluder detected -> `none`."
    )

    if species == "fly":
        arena, camera_view, coat_pair, headstage, scenarios, est_body_scale = (
            _infer_fly_scene_profile(
                joined_names=joined_names,
                bg_gray=bg_gray,
                med_area=med_area,
                rationale=rationale,
            )
        )
    elif species == "rat":
        arena, camera_view, coat_pair, headstage, scenarios, est_body_scale = (
            _infer_rat_scene_profile(
                joined_names=joined_names,
                bg_gray=bg_gray,
                subj_luma=subj_luma,
                subj_spread=subj_spread,
                rationale=rationale,
            )
        )
    else:
        arena, camera_view, coat_pair, headstage, scenarios, est_body_scale = (
            _infer_mouse_scene_profile(
                joined_names=joined_names,
                bg_gray=bg_gray,
                has_wire_bars=has_wire_bars,
                med_area=med_area,
                subj_luma=subj_luma,
                subj_spread=subj_spread,
                lighting=lighting,
                est_count=est_count,
                motion_activity=motion_activity,
                rationale=rationale,
            )
        )

    (
        ref_bg_path,
        ref_bg_paths,
        montage_path,
        sampled_dir_str,
        sampled_manifest_str,
    ) = _write_analysis_artifacts(
        output_dir,
        resolved_paths=resolved_paths,
        bg_full=bg_full,
        per_video_backgrounds_full=per_video_backgrounds_full,
        per_video_entries=per_video_entries,
        all_frames=all_frames,
        all_sample_records=all_sample_records,
        sampling_mode=sampling_mode,
        save_sampled_frames=save_sampled_frames,
    )

    return VideoEnvironmentProfile(
        example_videos=[str(p) for p in resolved_paths],
        species=species,
        species_confidence=round(species_conf, 3),
        width=ref_width,
        height=ref_height,
        fps=round(ref_fps, 2),
        total_frames=total_frames_sum,
        sampled_frames=len(all_frames),
        is_grayscale=is_grayscale,
        mean_luminance=round(mean_luma, 2),
        std_luminance=round(std_luma, 2),
        mean_saturation=round(mean_sat, 2),
        lab_mean=[round(float(x), 2) for x in lab_mean_vec.tolist()],
        lab_std=[round(float(x), 2) for x in lab_std_vec.tolist()],
        rgb_mean=[round(float(x), 2) for x in rgb_mean_vec.tolist()],
        rgb_std=[round(float(x), 2) for x in rgb_std_vec.tolist()],
        sharpness_laplacian_var=round(mean_sharpness, 2),
        estimated_blur_sigma=round(est_blur, 3),
        estimated_noise_sigma=round(mean_noise, 3),
        vignette_strength=round(mean_vignette, 4),
        estimated_subject_count=est_count,
        median_subject_area_ratio=round(med_area, 5),
        subject_luminance_mean=round(subj_luma, 2),
        subject_luminance_spread=round(subj_spread, 2),
        recommended_arena=arena,
        recommended_camera_view=camera_view,
        recommended_lighting=lighting,
        recommended_coat_pair=coat_pair,
        recommended_occluder=occluder,
        recommended_headstage=headstage,
        recommended_scenarios=scenarios,
        reference_background_path=ref_bg_path,
        reference_backgrounds=ref_bg_paths,
        sample_montage_path=montage_path,
        sampled_frames_dir=sampled_dir_str,
        sampled_frames_manifest_path=sampled_manifest_str,
        sampling_strategy=sampling_mode,
        estimated_body_scale=est_body_scale,
        estimated_motion_activity=motion_activity,
        subject_aspect_ratio=round(med_aspect, 3),
        per_video_profiles=per_video_entries,
        match_rationale=rationale,
    )


def build_default_sim_config(
    profile: VideoEnvironmentProfile,
    *,
    task: str = "yolo_seg",
    export_level: str = "instances",
    pose_schema: str = "mouse13",
    frames_per_scenario: int = 24,
    seed: int = 42,
    export_coco: Optional[bool] = None,
    mouse_subject_count: Optional[int] = None,
    mouse_body_scale: Optional[float] = None,
) -> SimDatasetConfig:
    """Create an initial SimDatasetConfig aligned to an analyzed VideoEnvironmentProfile."""
    # Cap simulation capture size to reasonable bounds while preserving aspect ratio.
    target_w = min(max(320, int(profile.width)), 960)
    aspect = float(profile.height) / float(max(1, profile.width))
    target_h = max(240, int(round(target_w * aspect)))
    # Ensure even dimensions for H.264/MP4V video encoding.
    target_w += target_w % 2
    target_h += target_h % 2

    norm_task = str(task or "yolo_seg").strip().lower()
    norm_schema = str(get_mouse_pose_schema_spec(pose_schema)["name"])
    resolved_mouse_count = (
        max(1, min(6, int(mouse_subject_count)))
        if mouse_subject_count is not None
        else max(1, min(6, int(profile.estimated_subject_count)))
    )
    resolved_body_scale = (
        round(float(np.clip(float(mouse_body_scale), 0.75, 1.35)), 3)
        if mouse_body_scale is not None
        else round(float(np.clip(float(profile.estimated_body_scale), 0.75, 1.35)), 3)
    )
    should_export_coco = (
        bool(export_coco) if export_coco is not None else bool(norm_task == "yolo_pose")
    )

    return SimDatasetConfig(
        species=profile.species,
        task=norm_task,
        export_level=export_level,
        pose_schema=norm_schema,
        arena=profile.recommended_arena,
        camera_view=profile.recommended_camera_view,
        lighting=profile.recommended_lighting,
        coat_pair=profile.recommended_coat_pair,
        occluder=profile.recommended_occluder,
        headstage=profile.recommended_headstage,
        mouse_subject_count=resolved_mouse_count,
        mouse_body_scale=resolved_body_scale,
        scenarios=list(profile.recommended_scenarios),
        frames_per_scenario=max(6, int(frames_per_scenario)),
        width=target_w,
        height=target_h,
        fps=8,
        seed=int(seed),
        match_example_photometry=True,
        photometry_strength=0.75,
        composite_on_real_background=bool(
            profile.species == "fly" and bool(profile.reference_background_path)
        ),
        domain_randomization=0.25,
        export_coco=should_export_coco,
        fly_subject_count=max(1, min(6, int(profile.estimated_subject_count))),
        rat_coat=(
            profile.recommended_coat_pair
            if profile.species == "rat"
            and profile.recommended_coat_pair in {"black_hooded", "cinnamon", "gray"}
            else "black_hooded"
        ),
        rat_terrain_bump_cm=2.2
        if profile.recommended_arena == "bumpy_terrain"
        else 0.0,
    )
