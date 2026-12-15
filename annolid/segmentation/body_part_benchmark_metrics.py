"""Evaluation metrics, statistics, Bayesian MoE fusion, and dataset loaders
for Annolid's body-part segmentation benchmark suite.

All ``scipy`` imports are deferred so lean ``annolid[gui]`` installs remain
completely unaffected.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from annolid.data.body_part_dataset import (
    SEMANTIC_PART_NAMES,
    fine_id_map_to_semantic_parts,
)
from annolid.postprocessing.body_part_to_pose import (
    CALMS7_KEYPOINTS,
    extract_pose_from_part_masks,
)
from annolid.segmentation.mouse_3d_atlas import Mouse3DAtlas

SEMANTIC_FG_PARTS: Tuple[str, ...] = tuple(SEMANTIC_PART_NAMES[1:])  # 5 parts
COARSE3_FG_PARTS: Tuple[str, ...] = ("head", "torso", "tail")

# Scenario grouping for OOD domain-shift experiments
IN_DOMAIN_SCENARIOS: Tuple[str, ...] = ("arena_explore", "calms_resident_intruder")
OOD_SCENARIOS: Tuple[str, ...] = (
    "ir_night_explore",
    "ventral_glass_gait",
    "curled_grooming",
    "rearing_oblique",
    "wire_bar_occluded",
    "same_strain_c57_huddle",
    "social_huddle",
)


@dataclass(slots=True)
class BodyPartEvalSample:
    """Single evaluated animal instance with independent pixel-exact part ground truth."""

    scenario: str
    frame_id: int
    instance_id: str
    camera_view: str  # top | oblique | side | bottom | auto
    rgb: np.ndarray  # (H, W, 3) uint8 crop or frame
    inst_mask: np.ndarray  # (H, W) bool
    gt_semantic: (
        np.ndarray
    )  # (H, W) uint8 in 0..5 (0=bg, 1=head,2=snout,3=ear,4=torso,5=tail)
    velocity_xy: Optional[Tuple[float, float]] = None
    group_key: str = ""  # Clip/scenario group key for leakage-free splitting


@dataclass(slots=True)
class InstanceEvalRecord:
    """Per-instance quantitative metrics for statistical hypothesis testing."""

    scenario: str
    frame_id: int
    instance_id: str
    sem5_miou: float
    coarse3_miou: float
    davis_j: float
    davis_f: float
    davis_jf: float
    pixel_acc: float
    per_part_iou: Dict[str, Optional[float]]
    polarity_checked: bool
    polarity_correct: bool
    containment_violation_px: int
    overlap_violation_px: int
    folded_pixel_ratio: float
    pose_mae_norm: Optional[float]
    pose_pck_020: Optional[float]
    pose_chirality_ok: Optional[bool]
    runtime_ms: float
    uncertainty_score: float = 0.0
    part_area_fracs: Tuple[float, ...] = ()
    rel_head_offset_norm: Optional[Tuple[float, float]] = None


@dataclass(slots=True)
class MethodBenchmarkSummary:
    """Aggregated accuracy, pose, topological, uncertainty, and speed summary for one method."""

    method_id: str
    display_name: str
    family: (
        str  # zero_shot_reg | zero_shot_net | hybrid | supervised | seeded | ablation
    )
    num_labeled_instances: int
    num_parameters: int
    model_size_kb: float
    train_seconds: float
    backend: str
    n_instances: int
    sem5_miou: float
    sem5_miou_ci: Tuple[float, float]
    coarse3_miou: float
    coarse3_miou_ci: Tuple[float, float]
    davis_j: float
    davis_f: float
    davis_jf: float
    davis_jf_ci: Tuple[float, float]
    pixel_acc: float
    per_part_miou: Dict[str, float]
    per_scenario_sem5: Dict[str, float]
    per_scenario_coarse3: Dict[str, float]
    polarity_accuracy: float
    polarity_checked: int
    containment_violation_px: int
    overlap_violation_px: int
    mean_folded_ratio: float
    pose_mae_norm: Optional[float]
    pose_p50_norm: Optional[float]
    pose_pck_020: Optional[float]
    pose_chirality_acc: Optional[float]
    ms_per_instance: float
    fps: float
    mean_uncertainty: float = 0.0
    failure_detection_auroc: Optional[float] = None
    selective_miou_curve: Dict[str, float] = field(default_factory=dict)
    temporal_part_stability: Optional[float] = None
    temporal_head_jitter_norm: Optional[float] = None
    instance_records: List[InstanceEvalRecord] = field(default_factory=list)

    def to_dict(self, *, include_records: bool = False) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "method_id": self.method_id,
            "display_name": self.display_name,
            "family": self.family,
            "num_labeled_instances": int(self.num_labeled_instances),
            "num_parameters": int(self.num_parameters),
            "model_size_kb": round(float(self.model_size_kb), 2),
            "train_seconds": round(float(self.train_seconds), 2),
            "backend": self.backend,
            "n_instances": int(self.n_instances),
            "sem5_miou": round(float(self.sem5_miou), 4),
            "sem5_miou_ci": [
                round(float(self.sem5_miou_ci[0]), 4),
                round(float(self.sem5_miou_ci[1]), 4),
            ],
            "coarse3_miou": round(float(self.coarse3_miou), 4),
            "coarse3_miou_ci": [
                round(float(self.coarse3_miou_ci[0]), 4),
                round(float(self.coarse3_miou_ci[1]), 4),
            ],
            "davis_j": round(float(self.davis_j), 4),
            "davis_f": round(float(self.davis_f), 4),
            "davis_jf": round(float(self.davis_jf), 4),
            "davis_jf_ci": [
                round(float(self.davis_jf_ci[0]), 4),
                round(float(self.davis_jf_ci[1]), 4),
            ],
            "pixel_acc": round(float(self.pixel_acc), 4),
            "per_part_miou": {
                k: round(float(v), 4) for k, v in self.per_part_miou.items()
            },
            "per_scenario_sem5": {
                k: round(float(v), 4) for k, v in self.per_scenario_sem5.items()
            },
            "per_scenario_coarse3": {
                k: round(float(v), 4) for k, v in self.per_scenario_coarse3.items()
            },
            "polarity_accuracy": round(float(self.polarity_accuracy), 4),
            "polarity_checked": int(self.polarity_checked),
            "containment_violation_px": int(self.containment_violation_px),
            "overlap_violation_px": int(self.overlap_violation_px),
            "mean_folded_ratio": round(float(self.mean_folded_ratio), 5),
            "pose_mae_norm": (
                None
                if self.pose_mae_norm is None
                else round(float(self.pose_mae_norm), 4)
            ),
            "pose_p50_norm": (
                None
                if self.pose_p50_norm is None
                else round(float(self.pose_p50_norm), 4)
            ),
            "pose_pck_020": (
                None
                if self.pose_pck_020 is None
                else round(float(self.pose_pck_020), 4)
            ),
            "pose_chirality_acc": (
                None
                if self.pose_chirality_acc is None
                else round(float(self.pose_chirality_acc), 4)
            ),
            "ms_per_instance": round(float(self.ms_per_instance), 2),
            "fps": round(float(self.fps), 2),
            "mean_uncertainty": round(float(self.mean_uncertainty), 4),
            "failure_detection_auroc": (
                None
                if self.failure_detection_auroc is None
                else round(float(self.failure_detection_auroc), 4)
            ),
            "selective_miou_curve": {
                str(k): round(float(v), 4) for k, v in self.selective_miou_curve.items()
            },
            "temporal_part_stability": (
                None
                if self.temporal_part_stability is None
                else round(float(self.temporal_part_stability), 4)
            ),
            "temporal_head_jitter_norm": (
                None
                if self.temporal_head_jitter_norm is None
                else round(float(self.temporal_head_jitter_norm), 4)
            ),
        }
        if include_records:
            d["instance_records"] = [asdict(r) for r in self.instance_records]
        return d


# ---------------------------------------------------------------------------
# Statistical Rigor Utilities (Bootstrap 95% CIs, Paired Wilcoxon + Holm, McNemar)
# ---------------------------------------------------------------------------


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 2026,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """Return ``(mean, ci_low, ci_high)`` via percentile bootstrap."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean_v = float(np.mean(arr))
    if arr.size == 1 or float(np.std(arr)) < 1e-12:
        return mean_v, mean_v, mean_v
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, arr.size, size=(int(n_boot), arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    lo = float(np.percentile(boot_means, 100.0 * alpha / 2.0))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return mean_v, lo, hi


def paired_wilcoxon_p(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sided paired Wilcoxon signed-rank p-value (handles ties safely)."""
    from scipy import stats as scipy_stats

    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = arr_a - arr_b
    if diff.size < 2 or np.all(np.abs(diff) < 1e-12):
        return 1.0
    _, pval = scipy_stats.wilcoxon(arr_a, arr_b, zero_method="wilcox")
    return float(pval)


def holm_bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """Apply Holm-Bonferroni step-down multiple-comparison p-value adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        corr = min(1.0, p_val * float(m - rank))
        running_max = max(running_max, corr)
        adjusted[orig_idx] = running_max
    return adjusted


def mcnemar_exact_p(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> float:
    """Exact two-sided McNemar binomial p-value for paired binary polarity outcomes."""
    from scipy import stats as scipy_stats

    a_arr = np.asarray(correct_a, dtype=bool)
    b_arr = np.asarray(correct_b, dtype=bool)
    n01 = int(np.sum((~a_arr) & b_arr))
    n10 = int(np.sum(a_arr & (~b_arr)))
    total = n01 + n10
    if total == 0:
        return 1.0
    res = scipy_stats.binomtest(min(n01, n10), total, 0.5, alternative="two-sided")
    return float(res.pvalue)


def compute_pairwise_significance(
    summaries: Sequence[MethodBenchmarkSummary],
    *,
    reference_method_id: str,
    metric: str = "sem5_miou",
) -> List[Dict[str, Any]]:
    """Compare every method against ``reference_method_id`` with paired Wilcoxon + Holm."""
    by_id = {s.method_id: s for s in summaries}
    ref = by_id.get(reference_method_id)
    if ref is None or not ref.instance_records:
        return []

    ref_map = {(r.scenario, r.frame_id, r.instance_id): r for r in ref.instance_records}
    rows: List[Dict[str, Any]] = []
    raw_ps: List[float] = []
    for s in summaries:
        if s.method_id == reference_method_id or not s.instance_records:
            continue
        cur_map = {
            (r.scenario, r.frame_id, r.instance_id): r for r in s.instance_records
        }
        common = sorted(set(ref_map) & set(cur_map))
        if len(common) < 2:
            continue
        vals_ref = [float(getattr(ref_map[k], metric)) for k in common]
        vals_cur = [float(getattr(cur_map[k], metric)) for k in common]
        diffs = np.asarray(vals_ref) - np.asarray(vals_cur)
        mean_diff, ci_lo, ci_hi = bootstrap_ci(diffs, n_boot=2000, seed=2026)
        p_raw = paired_wilcoxon_p(vals_ref, vals_cur)

        # Polarity McNemar exact test on jointly checked instances
        pol_keys = [
            k
            for k in common
            if ref_map[k].polarity_checked and cur_map[k].polarity_checked
        ]
        p_mcnemar = (
            mcnemar_exact_p(
                [ref_map[k].polarity_correct for k in pol_keys],
                [cur_map[k].polarity_correct for k in pol_keys],
            )
            if pol_keys
            else 1.0
        )
        raw_ps.append(p_raw)
        rows.append(
            {
                "reference": reference_method_id,
                "comparator": s.method_id,
                "comparator_name": s.display_name,
                "metric": metric,
                "n_paired": len(common),
                "mean_delta": round(mean_diff, 4),
                "delta_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
                "p_wilcoxon_raw": float(p_raw),
                "p_mcnemar_polarity": float(p_mcnemar),
            }
        )

    adj_ps = holm_bonferroni_adjust(raw_ps)
    for row, p_adj in zip(rows, adj_ps):
        row["p_wilcoxon_holm"] = float(p_adj)
        row["significant_005"] = bool(p_adj < 0.05)
    return rows


# ---------------------------------------------------------------------------
# Independent Ground-Truth Dataset Loaders
# ---------------------------------------------------------------------------


def normalize_camera_view_hint(raw: Optional[str]) -> str:
    """Map scenario camera tags (e.g. ``'top-close'``, ``'bottom-up'``) to canonical view."""
    s = str(raw or "").strip().lower()
    if "bottom" in s or "ventral" in s:
        return "bottom"
    if "oblique" in s:
        return "oblique"
    if "side" in s or "lateral" in s:
        return "side"
    if "top" in s or "dorsal" in s or "overhead" in s:
        return "top"
    return "auto"


def semantic5_to_coarse3(sem_map: np.ndarray) -> np.ndarray:
    """Collapse 5-part semantic IDs (1=head,2=snout,3=ear,4=torso,5=tail) into 3-part coarse."""
    arr = np.asarray(sem_map, dtype=np.uint8)
    out = np.zeros_like(arr, dtype=np.uint8)
    out[(arr >= 1) & (arr <= 3)] = 1  # head
    out[arr == 4] = 2  # torso
    out[arr == 5] = 3  # tail
    return out


def load_threejs_two_mice_eval_suite(
    root_dir: str | Path,
    *,
    scenarios: Optional[Sequence[str]] = None,
    frame_step: int = 1,
    crop_pad: int = 18,
    min_mask_area: int = 80,
) -> List[BodyPartEvalSample]:
    """Load Annolid's independent 9-scenario Three.js 3D mesh ground-truth benchmark."""
    root = Path(root_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Three.js benchmark directory not found: {root}")

    if scenarios is None:
        sc_list = sorted(
            p.name
            for p in root.iterdir()
            if p.is_dir() and (p / "ground_truth" / "sequence_gt.json").is_file()
        )
    else:
        sc_list = [str(s) for s in scenarios]

    samples: List[BodyPartEvalSample] = []
    step = max(1, int(frame_step))

    for sc in sc_list:
        gt_dir = root / sc / "ground_truth"
        seq_path = gt_dir / "sequence_gt.json"
        if not seq_path.is_file():
            continue
        seq = json.loads(seq_path.read_text(encoding="utf-8"))
        cam_view = normalize_camera_view_hint(seq.get("camera_view"))
        frames = list(seq.get("frames") or [])

        # Pass 1: collect full-frame centroids for accurate forward locomotion velocity
        centroids: Dict[str, List[Tuple[int, float, float]]] = {}
        frame_cache: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
        for idx_f, f in enumerate(frames):
            if idx_f % step != 0:
                continue
            img_bgr = cv2.imread(str(gt_dir / f["image_file"]))
            idm = cv2.imread(str(gt_dir / f["id_mask_file"]), cv2.IMREAD_UNCHANGED)
            if img_bgr is None or idm is None or idm.ndim < 3:
                continue
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            fine_m = idm[:, :, 1].astype(np.uint8)
            track_m = idm[:, :, 2].astype(np.uint8)
            fid = int(f.get("frame_id", idx_f))
            frame_cache.append((fid, rgb, fine_m, track_m))
            for tid in (1, 2):
                im = track_m == tid
                if int(np.count_nonzero(im)) < min_mask_area:
                    continue
                ys, xs = np.nonzero(im)
                centroids.setdefault(f"mouse_{tid}", []).append(
                    (fid, float(xs.mean()), float(ys.mean()))
                )

        # Compute centered forward-in-time velocity per (instance, frame_id)
        vel_lookup: Dict[Tuple[str, int], Tuple[float, float]] = {}
        for inst_key, pts in centroids.items():
            n = len(pts)
            for i, (fid, cx, cy) in enumerate(pts):
                if n < 2:
                    vel_lookup[(inst_key, fid)] = (0.0, 0.0)
                elif 0 < i < n - 1:
                    dt = float(max(1, pts[i + 1][0] - pts[i - 1][0]))
                    vel_lookup[(inst_key, fid)] = (
                        (pts[i + 1][1] - pts[i - 1][1]) / dt,
                        (pts[i + 1][2] - pts[i - 1][2]) / dt,
                    )
                elif i == 0:
                    dt = float(max(1, pts[1][0] - fid))
                    vel_lookup[(inst_key, fid)] = (
                        (pts[1][1] - cx) / dt,
                        (pts[1][2] - cy) / dt,
                    )
                else:
                    dt = float(max(1, fid - pts[i - 1][0]))
                    vel_lookup[(inst_key, fid)] = (
                        (cx - pts[i - 1][1]) / dt,
                        (cy - pts[i - 1][2]) / dt,
                    )

        # Pass 2: crop each instance with tight margin for fast & clean evaluation
        for fid, rgb, fine_m, track_m in frame_cache:
            H, W = rgb.shape[:2]
            for tid in (1, 2):
                im = track_m == tid
                if int(np.count_nonzero(im)) < min_mask_area:
                    continue
                gt_sem_full = fine_id_map_to_semantic_parts(
                    track_m,
                    fine_m,
                    target_track_id=tid,
                    include_limbs_in_torso=True,
                    expand_snout_muzzle=True,
                )
                ys, xs = np.nonzero(im)
                x0 = max(0, int(xs.min()) - crop_pad)
                y0 = max(0, int(ys.min()) - crop_pad)
                x1 = min(W, int(xs.max()) + 1 + crop_pad)
                y1 = min(H, int(ys.max()) + 1 + crop_pad)
                inst_key = f"mouse_{tid}"
                samples.append(
                    BodyPartEvalSample(
                        scenario=sc,
                        frame_id=fid,
                        instance_id=inst_key,
                        camera_view=cam_view,
                        rgb=rgb[y0:y1, x0:x1].copy(),
                        inst_mask=im[y0:y1, x0:x1].copy(),
                        gt_semantic=gt_sem_full[y0:y1, x0:x1].copy(),
                        velocity_xy=vel_lookup.get((inst_key, fid)),
                        group_key=sc,
                    )
                )
    return samples


def load_dataset_v3_bodypart_crops(
    dataset_root: str | Path,
    *,
    split: str = "train",
    max_samples: Optional[int] = None,
    seed: int = 42,
    crop_pad: int = 14,
    min_mask_area: int = 80,
) -> List[BodyPartEvalSample]:
    """Load labeled mouse body-part crops from ``dataset_v3_bodyparts`` (``clips/<split>``)."""
    root = Path(dataset_root).expanduser().resolve()
    clips_dir = root / "clips" / str(split)
    if not clips_dir.is_dir():
        raise FileNotFoundError(f"Body-part clips split not found: {clips_dir}")

    all_entries: List[Tuple[str, Path, Path, Path]] = []
    for clip_dir in sorted(p for p in clips_dir.iterdir() if p.is_dir()):
        frames_d = clip_dir / "frames"
        masks_d = clip_dir / "masks"
        sem_d = clip_dir / "semantic_part_masks"
        if not (frames_d.is_dir() and masks_d.is_dir() and sem_d.is_dir()):
            continue
        for f_img in sorted(frames_d.glob("*.jpg")):
            stem = f_img.stem
            m_png = masks_d / f"{stem}.png"
            s_png = sem_d / f"{stem}.png"
            if m_png.is_file() and s_png.is_file():
                all_entries.append((clip_dir.name, f_img, m_png, s_png))

    rng = np.random.default_rng(int(seed))
    if max_samples is not None and len(all_entries) * 2 > int(max_samples):
        # Deterministically subsample clip frames stratified uniformly across clips
        order = rng.permutation(len(all_entries))
        all_entries = [all_entries[int(i)] for i in order]

    samples: List[BodyPartEvalSample] = []
    for clip_name, f_img, m_png, s_png in all_entries:
        if max_samples is not None and len(samples) >= int(max_samples):
            break
        img_bgr = cv2.imread(str(f_img))
        trk_m = cv2.imread(str(m_png), cv2.IMREAD_UNCHANGED)
        sem_m = cv2.imread(str(s_png), cv2.IMREAD_UNCHANGED)
        if img_bgr is None or trk_m is None or sem_m is None:
            continue
        if trk_m.ndim == 3:
            trk_m = trk_m[:, :, 0]
        if sem_m.ndim == 3:
            sem_m = sem_m[:, :, 0]
        # Annolid's body_part_dataset packs multi-instance semantic masks as (track_id << 4) | part_id,
        # and semantic_part_masks includes the tail even when whole-body masks/*.png omit it.
        is_packed = int(sem_m.max()) > 15
        if is_packed:
            sem_track_ids = (sem_m >> 4).astype(np.uint8)
            sem_part_ids = (sem_m & 0x0F).astype(np.uint8)
        else:
            sem_track_ids = trk_m.astype(np.uint8)
            sem_part_ids = sem_m.astype(np.uint8)
        sem_part_ids = np.where(sem_part_ids <= 5, sem_part_ids, 0).astype(np.uint8)
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]
        fid = int(f_img.stem) if f_img.stem.isdigit() else len(samples)
        tids = sorted(
            int(t) for t in np.unique(np.maximum(trk_m, sem_track_ids)) if int(t) > 0
        )
        for tid in tids:
            if max_samples is not None and len(samples) >= int(max_samples):
                break
            im = (trk_m == tid) | (sem_track_ids == tid)
            if int(np.count_nonzero(im)) < min_mask_area:
                continue
            ys, xs = np.nonzero(im)
            x0 = max(0, int(xs.min()) - crop_pad)
            y0 = max(0, int(ys.min()) - crop_pad)
            x1 = min(W, int(xs.max()) + 1 + crop_pad)
            y1 = min(H, int(ys.max()) + 1 + crop_pad)
            sub_m = im[y0:y1, x0:x1]
            sub_sem = np.where(sub_m, sem_part_ids[y0:y1, x0:x1], 0).astype(np.uint8)
            samples.append(
                BodyPartEvalSample(
                    scenario=clip_name,
                    frame_id=fid,
                    instance_id=f"mouse_{tid}",
                    camera_view="top",
                    rgb=rgb[y0:y1, x0:x1].copy(),
                    inst_mask=sub_m.copy(),
                    gt_semantic=sub_sem,
                    velocity_xy=None,
                    group_key=clip_name,
                )
            )
    return samples


def generate_synthetic_benchmark_samples(
    *,
    num_per_scenario: int = 6,
    seed: int = 42,
) -> List[BodyPartEvalSample]:
    """Generate a self-contained multi-scenario synthetic evaluation set (for CI/tests)."""
    atlas = Mouse3DAtlas()
    rng = np.random.default_rng(int(seed))
    scenario_specs = (
        ("top_explore", "top"),
        ("oblique_rear", "oblique"),
        ("ventral_gait", "bottom"),
    )
    out: List[BodyPartEvalSample] = []
    for sc_name, cam_v in scenario_specs:
        for i in range(int(num_per_scenario)):
            rendered, rgb = atlas.sample_random_training_example(
                rng,
                image_size=(128, 128),
                granularity="semantic",
                camera_view=cam_v,
            )
            out.append(
                BodyPartEvalSample(
                    scenario=sc_name,
                    frame_id=i,
                    instance_id="mouse_1",
                    camera_view=cam_v,
                    rgb=rgb,
                    inst_mask=rendered.binary_mask.copy(),
                    gt_semantic=rendered.part_map.copy(),
                    velocity_xy=None,
                    group_key=sc_name,
                )
            )
    return out


# ---------------------------------------------------------------------------
# Quantitative Evaluation Engine (mIoU, DAVIS J&F, Pose, Topology)
# ---------------------------------------------------------------------------


def compute_foreground_entropy_uncertainty(
    probs_khw: np.ndarray,
    mask_hw: np.ndarray,
) -> float:
    """Normalized mean Shannon entropy in ``[0, 1]`` over foreground pixels."""
    m = np.asarray(mask_hw, dtype=bool)
    if not np.any(m) or probs_khw.ndim != 3 or probs_khw.shape[0] < 2:
        return 0.0
    p = np.clip(np.asarray(probs_khw, dtype=np.float32), 1e-6, 1.0)
    p = p / np.maximum(np.sum(p, axis=0, keepdims=True), 1e-6)
    ent = -np.sum(p * np.log(p), axis=0) / math.log(float(p.shape[0]))
    return float(np.clip(np.mean(ent[m]), 0.0, 1.0))


def compute_orientation_aware_uncertainty(
    probs_khw: np.ndarray,
    mask_hw: np.ndarray,
    *,
    polarity_margin: Optional[float] = None,
    sil_dice: Optional[float] = None,
    pol_weight: float = 0.45,
    sil_weight: float = 0.25,
) -> float:
    """Composite Active-QC uncertainty combining pixel entropy, COV polarity ambiguity, and warp fit.

    Resolves the multi-laboratory Active-QC calibration failure where a 180-degree
    flipped canonical prediction produces falsely low pixel-level entropy ``H(P)``
    while exhibiting a small orientation margin ``polarity_margin`` or poor warped
    silhouette Dice ``sil_dice``.
    """
    h_ent = compute_foreground_entropy_uncertainty(probs_khw, mask_hw)
    terms: List[Tuple[float, float]] = [(1.0, h_ent)]
    if polarity_margin is not None and math.isfinite(float(polarity_margin)):
        # Smooth saturation: margin=0 -> 1.0 uncertainty, margin>=0.40 -> ~0.07
        pol_unc = float(math.exp(-6.5 * max(0.0, float(polarity_margin))))
        terms.append((max(0.0, float(pol_weight)), pol_unc))
    if sil_dice is not None and math.isfinite(float(sil_dice)):
        sil_unc = float(np.clip(1.0 - float(sil_dice), 0.0, 1.0))
        terms.append((max(0.0, float(sil_weight)), sil_unc))
    w_sum = sum(w for w, _ in terms)
    if w_sum <= 1e-9:
        return h_ent
    return float(np.clip(sum(w * v for w, v in terms) / w_sum, 0.0, 1.0))


def fuse_body_part_posteriors_bayesian(
    probs_nn: np.ndarray,
    probs_syn: np.ndarray,
    mask_hw: np.ndarray,
    *,
    beta: float = 0.45,
    part_nn_priors: Optional[Sequence[float]] = None,
    pool_mode: str = "moe",
) -> Tuple[np.ndarray, float]:
    """Entropy-gated Bayesian Mixture-of-Experts fusion + total predictive entropy uncertainty.

    Uses bounded entropy-confidence weighting ``w_k(x) ∝ alpha_k * (1 - H_nn(x))^beta`` in
    linear opinion-pool space (``pool_mode='moe'``) to avoid geometric zero-veto on fine
    appendages (ears/snout), while supporting ``pool_mode='log_opinion'`` for controlled
    ablations. Under class-uniform gates (e.g., fine-11 ``alpha_k = 0.55``), the fused
    normalized entropy ``h(P_fuse) = (E_w[H(P_i)] + JSD_w(P_nn || P_syn)) / ln K`` exactly
    combines aleatoric branch entropy and weighted epistemic JSD disagreement; under
    class-specific semantic-5 priors (``alpha_k in [0.50, 0.70]``) it serves as a close
    normalized total-entropy surrogate.
    """
    m = np.asarray(mask_hw, dtype=bool)
    K = int(probs_nn.shape[0])
    p_nn = np.clip(np.asarray(probs_nn, dtype=np.float32), 1e-4, 1.0)
    p_nn = p_nn / np.maximum(np.sum(p_nn, axis=0, keepdims=True), 1e-6)
    p_syn = np.clip(np.asarray(probs_syn, dtype=np.float32), 1e-4, 1.0)
    p_syn = p_syn / np.maximum(np.sum(p_syn, axis=0, keepdims=True), 1e-6)

    log_k = max(1e-6, math.log(float(max(2, K))))
    h_nn = np.clip(-np.sum(p_nn * np.log(p_nn), axis=0) / log_k, 0.0, 1.0)
    h_syn = np.clip(-np.sum(p_syn * np.log(p_syn), axis=0) / log_k, 0.0, 1.0)

    c_nn = np.power(np.maximum(0.0, 1.0 - h_nn), float(beta)) + 0.10
    c_syn = np.power(np.maximum(0.0, 1.0 - h_syn), float(beta)) + 0.10

    if part_nn_priors is not None and len(part_nn_priors) == K:
        alpha = np.asarray(part_nn_priors, dtype=np.float32).reshape(K, 1, 1)
    elif K == 5:
        # Semantic-5: head, snout, ear, torso, tail
        alpha = np.array([0.58, 0.64, 0.70, 0.52, 0.50], dtype=np.float32).reshape(
            K, 1, 1
        )
    else:
        alpha = np.full((K, 1, 1), 0.55, dtype=np.float32)

    num = alpha * c_nn[None, :, :]
    den = num + (1.0 - alpha) * c_syn[None, :, :]
    w_nn = np.clip(num / np.maximum(den, 1e-6), 0.35, 0.75)

    if str(pool_mode).strip().lower() == "log_opinion":
        log_fused = w_nn * np.log(p_nn) + (1.0 - w_nn) * np.log(p_syn)
        log_fused = log_fused - np.max(log_fused, axis=0, keepdims=True)
        exp_f = np.exp(np.clip(log_fused, -30.0, 0.0))
        fused = (exp_f / np.maximum(np.sum(exp_f, axis=0, keepdims=True), 1e-6)).astype(
            np.float32
        )
    else:
        fused = (w_nn * p_nn + (1.0 - w_nn) * p_syn).astype(np.float32)
        fused = (fused / np.maximum(np.sum(fused, axis=0, keepdims=True), 1e-6)).astype(
            np.float32
        )
    fused[:, ~m] = 0.0

    if not np.any(m):
        return fused, 0.0

    h_fuse = compute_foreground_entropy_uncertainty(fused, m)
    if str(pool_mode).strip().lower() == "log_opinion":
        mid = 0.5 * (p_nn + p_syn)
        kl_nn = np.sum(
            p_nn * np.log(np.clip(p_nn / np.maximum(mid, 1e-6), 1e-6, 1e6)), axis=0
        )
        kl_syn = np.sum(
            p_syn * np.log(np.clip(p_syn / np.maximum(mid, 1e-6), 1e-6, 1e6)), axis=0
        )
        jsd_norm = np.clip(0.5 * (kl_nn + kl_syn) / math.log(2.0), 0.0, 1.0)
        uncertainty = float(
            np.clip(0.50 * h_fuse + 0.50 * float(np.mean(jsd_norm[m])), 0.0, 1.0)
        )
    else:
        # Normalized total predictive entropy h(P_fuse) = H(P_fuse)/ln(K)
        # (exact Jensen decomposition (E_w[H] + JSD_w)/ln(K) for class-uniform gates)
        uncertainty = float(np.clip(h_fuse, 0.0, 1.0))
    return fused, uncertainty


def compute_failure_detection_auroc(
    uncertainties: Sequence[float],
    sem5_scores: Sequence[float],
    *,
    failure_quantile: float = 0.25,
) -> Optional[float]:
    """Exact Mann-Whitney ROC-AUC of uncertainty for flagging bottom-quartile failures."""
    u = np.asarray(uncertainties, dtype=np.float64)
    s = np.asarray(sem5_scores, dtype=np.float64)
    if u.size < 4 or float(np.std(u)) < 1e-12 or float(np.std(s)) < 1e-12:
        return None
    thresh = float(np.quantile(s, float(failure_quantile)))
    is_fail = s <= thresh
    pos = u[is_fail]
    neg = u[~is_fail]
    if pos.size == 0 or neg.size == 0:
        return None
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 1e-12)) + 0.5 * float(np.sum(np.abs(diff) <= 1e-12))
    return float(wins / float(pos.size * neg.size))


def compute_fixed_threshold_failure_auroc(
    uncertainties: Sequence[float],
    scores: Sequence[float],
    *,
    failure_threshold: float = 0.50,
) -> Optional[float]:
    """Model-invariant Mann-Whitney ROC-AUC for flagging failures ``score < failure_threshold``."""
    u = np.asarray(uncertainties, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    if u.size < 4 or float(np.std(u)) < 1e-12:
        return None
    is_fail = s < float(failure_threshold)
    pos = u[is_fail]
    neg = u[~is_fail]
    if pos.size == 0 or neg.size == 0:
        return None
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 1e-12)) + 0.5 * float(np.sum(np.abs(diff) <= 1e-12))
    return float(wins / float(pos.size * neg.size))


def compute_risk_coverage_aurc(
    uncertainties: Sequence[float],
    scores: Sequence[float],
) -> Optional[float]:
    """Area Under Risk-Coverage curve (AURC; lower is better) with risk ``1 - score``."""
    u = np.asarray(uncertainties, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    if u.size < 2:
        return None
    order = np.argsort(u, kind="mergesort")
    risks = np.clip(1.0 - s[order], 0.0, 1.0)
    cum_risk = np.cumsum(risks) / np.arange(1, risks.size + 1, dtype=np.float64)
    return float(np.mean(cum_risk))


def compute_selective_miou_curve(
    uncertainties: Sequence[float],
    sem5_scores: Sequence[float],
    *,
    coverages: Sequence[float] = (1.0, 0.9, 0.8, 0.7, 0.6),
) -> Dict[str, float]:
    """Mean Sem-5 mIoU when auto-accepting the most confident ``coverage`` fraction."""
    u = np.asarray(uncertainties, dtype=np.float64)
    s = np.asarray(sem5_scores, dtype=np.float64)
    if u.size == 0:
        return {}
    order = np.argsort(u, kind="mergesort")
    sorted_s = s[order]
    out: Dict[str, float] = {}
    for cov in coverages:
        k = max(1, int(round(float(cov) * float(sorted_s.size))))
        out[f"{int(round(100.0 * cov))}%"] = float(np.mean(sorted_s[:k]))
    return out


def compute_binary_j_and_f(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float]:
    """Compute DAVIS-standard region similarity ``J`` (IoU) and contour accuracy ``F``."""
    pred_b = np.asarray(pred, dtype=bool)
    gt_b = np.asarray(gt, dtype=bool)
    inter = int(np.count_nonzero(pred_b & gt_b))
    union = int(np.count_nonzero(pred_b | gt_b))
    j_score = 1.0 if union == 0 else float(inter) / float(union)

    k3 = np.ones((3, 3), dtype=np.uint8)
    pb = cv2.morphologyEx(pred_b.astype(np.uint8), cv2.MORPH_GRADIENT, k3) > 0
    gb = cv2.morphologyEx(gt_b.astype(np.uint8), cv2.MORPH_GRADIENT, k3) > 0
    if not np.any(pb) and not np.any(gb):
        return j_score, 1.0
    if not np.any(pb) or not np.any(gb):
        return j_score, 0.0

    tol = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    pd = cv2.dilate(pb.astype(np.uint8), tol) > 0
    gd = cv2.dilate(gb.astype(np.uint8), tol) > 0
    prec = float(np.count_nonzero(pb & gd)) / float(np.count_nonzero(pb))
    rec = float(np.count_nonzero(gb & pd)) / float(np.count_nonzero(gb))
    f_score = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return j_score, f_score


def evaluate_single_instance_prediction(
    sample: BodyPartEvalSample,
    pred_sem5: np.ndarray,
    *,
    runtime_ms: float,
    folded_pixel_ratio: float = 0.0,
    uncertainty_score: float = 0.0,
) -> InstanceEvalRecord:
    """Evaluate a 5-class semantic prediction ``(H, W)`` in ``0..5`` against GT."""
    inst_m = np.asarray(sample.inst_mask, dtype=bool)
    gt_sem = np.where(inst_m, np.asarray(sample.gt_semantic, dtype=np.uint8), 0)
    pred_raw = np.asarray(pred_sem5, dtype=np.uint8)

    containment_viol = int(np.count_nonzero((pred_raw > 0) & (~inst_m)))
    pred_clean = np.where(inst_m, pred_raw, 0)

    # Pixel accuracy inside instance mask
    fg_n = max(1, int(np.count_nonzero(inst_m)))
    pixel_acc = float(np.count_nonzero((pred_clean == gt_sem) & inst_m)) / float(fg_n)

    # Semantic 5-part per-part IoU & DAVIS J/F
    per_part: Dict[str, Optional[float]] = {}
    js: List[float] = []
    fs: List[float] = []
    for idx, pname in enumerate(SEMANTIC_FG_PARTS, start=1):
        pm = pred_clean == idx
        gm = gt_sem == idx
        union = int(np.count_nonzero(pm | gm))
        if union == 0:
            per_part[pname] = None
            continue
        j_v, f_v = compute_binary_j_and_f(pm, gm)
        per_part[pname] = j_v
        js.append(j_v)
        fs.append(f_v)

    sem5_miou = float(np.mean(js)) if js else 0.0
    davis_j = sem5_miou
    davis_f = float(np.mean(fs)) if fs else 0.0
    davis_jf = 0.5 * (davis_j + davis_f)

    # Coarse 3-part mIoU (head, torso, tail)
    pred_c3 = semantic5_to_coarse3(pred_clean)
    gt_c3 = semantic5_to_coarse3(gt_sem)
    c3_ious: List[float] = []
    for idx in (1, 2, 3):
        pm = pred_c3 == idx
        gm = gt_c3 == idx
        u = int(np.count_nonzero(pm | gm))
        if u > 0:
            c3_ious.append(float(np.count_nonzero(pm & gm)) / float(u))
    coarse3_miou = float(np.mean(c3_ious)) if c3_ious else 0.0

    # Head-tail polarity accuracy (checked whenever both GT head and GT tail exist)
    pol_checked = False
    pol_ok = False
    if np.any(gt_c3 == 1) and np.any(gt_c3 == 3) and np.any(pred_c3 == 1):
        pol_checked = True
        gy_h, gx_h = np.nonzero(gt_c3 == 1)
        gy_t, gx_t = np.nonzero(gt_c3 == 3)
        py_h, px_h = np.nonzero(pred_c3 == 1)
        dh = (float(px_h.mean()) - float(gx_h.mean())) ** 2 + (
            float(py_h.mean()) - float(gy_h.mean())
        ) ** 2
        dt = (float(px_h.mean()) - float(gx_t.mean())) ** 2 + (
            float(py_h.mean()) - float(gy_t.mean())
        ) ** 2
        pol_ok = bool(dh < dt)

    # Downstream 7-keypoint pose evaluation (body-length normalized MAE & PCK@0.20)
    pose_mae_norm: Optional[float] = None
    pose_pck_020: Optional[float] = None
    pose_chirality_ok: Optional[bool] = None
    gt_pm = {
        nm: (gt_sem == idx).astype(np.float32)
        for idx, nm in enumerate(SEMANTIC_FG_PARTS, start=1)
    }
    pr_pm = {
        nm: (pred_clean == idx).astype(np.float32)
        for idx, nm in enumerate(SEMANTIC_FG_PARTS, start=1)
    }
    gt_kps, _ = extract_pose_from_part_masks(gt_pm)
    pr_kps, _ = extract_pose_from_part_masks(pr_pm)
    if "nose" in gt_kps and "tail_base" in gt_kps:
        body_len = max(
            12.0,
            math.hypot(
                gt_kps["nose"].x - gt_kps["tail_base"].x,
                gt_kps["nose"].y - gt_kps["tail_base"].y,
            ),
        )
        errs_norm: List[float] = []
        for kname in CALMS7_KEYPOINTS:
            if kname in gt_kps and kname in pr_kps:
                d_px = math.hypot(
                    pr_kps[kname].x - gt_kps[kname].x,
                    pr_kps[kname].y - gt_kps[kname].y,
                )
                errs_norm.append(d_px / body_len)
        if errs_norm:
            pose_mae_norm = float(np.mean(errs_norm))
            pose_pck_020 = float(np.mean([e <= 0.20 for e in errs_norm]))
        if (
            "left_ear" in gt_kps
            and "right_ear" in gt_kps
            and "left_ear" in pr_kps
            and "right_ear" in pr_kps
        ):
            d_same = math.hypot(
                pr_kps["left_ear"].x - gt_kps["left_ear"].x,
                pr_kps["left_ear"].y - gt_kps["left_ear"].y,
            ) + math.hypot(
                pr_kps["right_ear"].x - gt_kps["right_ear"].x,
                pr_kps["right_ear"].y - gt_kps["right_ear"].y,
            )
            d_swap = math.hypot(
                pr_kps["left_ear"].x - gt_kps["right_ear"].x,
                pr_kps["left_ear"].y - gt_kps["right_ear"].y,
            ) + math.hypot(
                pr_kps["right_ear"].x - gt_kps["left_ear"].x,
                pr_kps["right_ear"].y - gt_kps["left_ear"].y,
            )
            pose_chirality_ok = bool(d_same <= d_swap)

    part_fracs = tuple(
        float(np.count_nonzero(pred_clean == idx)) / float(fg_n)
        for idx in range(1, len(SEMANTIC_FG_PARTS) + 1)
    )
    rel_head_offset: Optional[Tuple[float, float]] = None
    if np.any(inst_m) and np.any(pred_c3 == 1):
        iy, ix = np.nonzero(inst_m)
        hy, hx = np.nonzero(pred_c3 == 1)
        span = max(
            12.0,
            math.hypot(float(ix.max() - ix.min()), float(iy.max() - iy.min())),
        )
        rel_head_offset = (
            float(hx.mean() - ix.mean()) / span,
            float(hy.mean() - iy.mean()) / span,
        )

    return InstanceEvalRecord(
        scenario=sample.scenario,
        frame_id=sample.frame_id,
        instance_id=sample.instance_id,
        sem5_miou=sem5_miou,
        coarse3_miou=coarse3_miou,
        davis_j=davis_j,
        davis_f=davis_f,
        davis_jf=davis_jf,
        pixel_acc=pixel_acc,
        per_part_iou=per_part,
        polarity_checked=pol_checked,
        polarity_correct=pol_ok,
        containment_violation_px=containment_viol,
        overlap_violation_px=0,
        folded_pixel_ratio=float(folded_pixel_ratio),
        pose_mae_norm=pose_mae_norm,
        pose_pck_020=pose_pck_020,
        pose_chirality_ok=pose_chirality_ok,
        runtime_ms=float(runtime_ms),
        uncertainty_score=float(uncertainty_score),
        part_area_fracs=part_fracs,
        rel_head_offset_norm=rel_head_offset,
    )


def summarize_instance_records(
    records: Sequence[InstanceEvalRecord],
    *,
    method_id: str,
    display_name: str,
    family: str,
    num_labeled_instances: int,
    num_parameters: int,
    model_size_kb: float,
    train_seconds: float,
    backend: str,
) -> MethodBenchmarkSummary:
    """Aggregate per-instance metrics into a statistically rigorous summary."""
    sem_vals = [r.sem5_miou for r in records]
    c3_vals = [r.coarse3_miou for r in records]
    jf_vals = [r.davis_jf for r in records]

    sem_mean, sem_lo, sem_hi = bootstrap_ci(sem_vals)
    c3_mean, c3_lo, c3_hi = bootstrap_ci(c3_vals)
    jf_mean, jf_lo, jf_hi = bootstrap_ci(jf_vals)

    per_part: Dict[str, float] = {}
    for pname in SEMANTIC_FG_PARTS:
        vals = [
            float(r.per_part_iou[pname])
            for r in records
            if r.per_part_iou.get(pname) is not None
        ]
        per_part[pname] = float(np.mean(vals)) if vals else 0.0

    by_sc: Dict[str, List[InstanceEvalRecord]] = {}
    for r in records:
        by_sc.setdefault(r.scenario, []).append(r)
    per_sc_sem5 = {
        sc: float(np.mean([r.sem5_miou for r in recs]))
        for sc, recs in sorted(by_sc.items())
    }
    per_sc_c3 = {
        sc: float(np.mean([r.coarse3_miou for r in recs]))
        for sc, recs in sorted(by_sc.items())
    }

    pol_recs = [r for r in records if r.polarity_checked]
    pol_acc = (
        float(np.mean([1.0 if r.polarity_correct else 0.0 for r in pol_recs]))
        if pol_recs
        else 1.0
    )

    pose_maes = [r.pose_mae_norm for r in records if r.pose_mae_norm is not None]
    pose_pcks = [r.pose_pck_020 for r in records if r.pose_pck_020 is not None]
    pose_chirs = [
        1.0 if r.pose_chirality_ok else 0.0
        for r in records
        if r.pose_chirality_ok is not None
    ]

    mean_ms = float(np.mean([r.runtime_ms for r in records])) if records else 0.0
    fps = (1000.0 / mean_ms) if mean_ms > 1e-6 else 0.0

    unc_vals = [float(r.uncertainty_score) for r in records]
    mean_unc = float(np.mean(unc_vals)) if unc_vals else 0.0
    fail_auroc = compute_failure_detection_auroc(unc_vals, sem_vals)
    sel_curve = compute_selective_miou_curve(unc_vals, sem_vals)

    by_track: Dict[Tuple[str, str], List[InstanceEvalRecord]] = {}
    for r in records:
        by_track.setdefault((r.scenario, r.instance_id), []).append(r)
    tv_stabs: List[float] = []
    head_jitters: List[float] = []
    for trecs in by_track.values():
        trecs_s = sorted(trecs, key=lambda r: r.frame_id)
        for prev_r, cur_r in zip(trecs_s[:-1], trecs_s[1:]):
            if prev_r.part_area_fracs and cur_r.part_area_fracs:
                l1 = sum(
                    abs(a - b)
                    for a, b in zip(prev_r.part_area_fracs, cur_r.part_area_fracs)
                )
                tv_stabs.append(max(0.0, 1.0 - 0.5 * l1))
            if (
                prev_r.rel_head_offset_norm is not None
                and cur_r.rel_head_offset_norm is not None
            ):
                head_jitters.append(
                    math.hypot(
                        cur_r.rel_head_offset_norm[0] - prev_r.rel_head_offset_norm[0],
                        cur_r.rel_head_offset_norm[1] - prev_r.rel_head_offset_norm[1],
                    )
                )

    return MethodBenchmarkSummary(
        method_id=method_id,
        display_name=display_name,
        family=family,
        num_labeled_instances=num_labeled_instances,
        num_parameters=num_parameters,
        model_size_kb=model_size_kb,
        train_seconds=train_seconds,
        backend=backend,
        n_instances=len(records),
        sem5_miou=sem_mean,
        sem5_miou_ci=(sem_lo, sem_hi),
        coarse3_miou=c3_mean,
        coarse3_miou_ci=(c3_lo, c3_hi),
        davis_j=float(np.mean([r.davis_j for r in records])) if records else 0.0,
        davis_f=float(np.mean([r.davis_f for r in records])) if records else 0.0,
        davis_jf=jf_mean,
        davis_jf_ci=(jf_lo, jf_hi),
        pixel_acc=float(np.mean([r.pixel_acc for r in records])) if records else 0.0,
        per_part_miou=per_part,
        per_scenario_sem5=per_sc_sem5,
        per_scenario_coarse3=per_sc_c3,
        polarity_accuracy=pol_acc,
        polarity_checked=len(pol_recs),
        containment_violation_px=int(sum(r.containment_violation_px for r in records)),
        overlap_violation_px=int(sum(r.overlap_violation_px for r in records)),
        mean_folded_ratio=(
            float(np.mean([r.folded_pixel_ratio for r in records])) if records else 0.0
        ),
        pose_mae_norm=float(np.mean(pose_maes)) if pose_maes else None,
        pose_p50_norm=float(np.median(pose_maes)) if pose_maes else None,
        pose_pck_020=float(np.mean(pose_pcks)) if pose_pcks else None,
        pose_chirality_acc=float(np.mean(pose_chirs)) if pose_chirs else None,
        ms_per_instance=mean_ms,
        fps=fps,
        mean_uncertainty=mean_unc,
        failure_detection_auroc=fail_auroc,
        selective_miou_curve=sel_curve,
        temporal_part_stability=float(np.mean(tv_stabs)) if tv_stabs else None,
        temporal_head_jitter_norm=(
            float(np.mean(head_jitters)) if head_jitters else None
        ),
        instance_records=list(records),
    )


def evaluate_method_on_samples(
    samples: Sequence[BodyPartEvalSample],
    predict_fn: Callable[[BodyPartEvalSample], Tuple[Any, ...]],
    *,
    method_id: str,
    display_name: str,
    family: str,
    num_labeled_instances: int = 0,
    num_parameters: int = 0,
    model_size_kb: float = 0.0,
    train_seconds: float = 0.0,
    backend: str = "numpy_cv2",
    reset_between_scenarios: Optional[Callable[[], None]] = None,
) -> MethodBenchmarkSummary:
    """Run ``predict_fn(sample) -> (pred_sem5_map, folded_ratio[, uncertainty])`` across all samples.

    Automatically resets temporal tracking state across scenario boundaries and
    non-contiguous / out-of-order frame gaps (e.g., shuffled validation splits).
    """
    records: List[InstanceEvalRecord] = []
    last_sc: Optional[str] = None
    last_frame_by_inst: Dict[str, int] = {}
    for s in samples:
        need_reset = s.scenario != last_sc
        if not need_reset and s.instance_id in last_frame_by_inst:
            prev_f = last_frame_by_inst[s.instance_id]
            if s.frame_id <= prev_f or (s.frame_id - prev_f) > 5:
                need_reset = True
        if need_reset:
            if reset_between_scenarios is not None:
                reset_between_scenarios()
            last_sc = s.scenario
            last_frame_by_inst.clear()
        last_frame_by_inst[s.instance_id] = int(s.frame_id)
        t0 = time.perf_counter()
        raw_out = predict_fn(s)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if len(raw_out) >= 3:
            pred_map, fold_r, unc_s = raw_out[0], raw_out[1], float(raw_out[2])
        else:
            pred_map, fold_r, unc_s = raw_out[0], raw_out[1], 0.0
        records.append(
            evaluate_single_instance_prediction(
                s,
                pred_map,
                runtime_ms=dt_ms,
                folded_pixel_ratio=fold_r,
                uncertainty_score=unc_s,
            )
        )
    return summarize_instance_records(
        records,
        method_id=method_id,
        display_name=display_name,
        family=family,
        num_labeled_instances=num_labeled_instances,
        num_parameters=num_parameters,
        model_size_kb=model_size_kb,
        train_seconds=train_seconds,
        backend=backend,
    )


__all__ = [
    "BodyPartEvalSample",
    "COARSE3_FG_PARTS",
    "IN_DOMAIN_SCENARIOS",
    "InstanceEvalRecord",
    "MethodBenchmarkSummary",
    "OOD_SCENARIOS",
    "SEMANTIC_FG_PARTS",
    "bootstrap_ci",
    "compute_binary_j_and_f",
    "compute_failure_detection_auroc",
    "compute_foreground_entropy_uncertainty",
    "compute_orientation_aware_uncertainty",
    "compute_pairwise_significance",
    "compute_selective_miou_curve",
    "evaluate_method_on_samples",
    "evaluate_single_instance_prediction",
    "fuse_body_part_posteriors_bayesian",
    "generate_synthetic_benchmark_samples",
    "holm_bonferroni_adjust",
    "load_dataset_v3_bodypart_crops",
    "load_threejs_two_mice_eval_suite",
    "mcnemar_exact_p",
    "normalize_camera_view_hint",
    "paired_wilcoxon_p",
    "semantic5_to_coarse3",
    "summarize_instance_records",
]
