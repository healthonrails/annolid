"""Keypoint-MoSeq results extraction, syllable trajectories, dendrograms, transitions, stats, and exports.

Builds Keypoint-MoSeq-compatible outputs (``results.h5``, ``results/*.csv``, ``moseq_df.csv``,
``stats_df.csv``, ``syllable_info.json``, ``index.csv``), onset-aligned egocentric trajectory
profiles, hierarchical similarity dendrograms, Markov transition graphs (including group
differences), cohort statistical comparisons with BH-FDR adjustment, video grid movies,
BORIS/Annolid event promotion, and standalone HTML5/SVG reports — without requiring SciPy,
scikit-learn, or Matplotlib.
"""

from __future__ import annotations

from collections import defaultdict
import csv
from dataclasses import dataclass, field
import html as html_mod
import io
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from annolid.behavior.active_motif_workbench import suggest_nbo_terms
from annolid.behavior.keypoint_moseq import (
    AlignedRecording,
    KeypointMoSeqConfig,
    MoSeqFitResult,
)
from annolid.behavior.stats import (
    benjamini_hochberg,
    dispersion,
    dunn_posthoc,
    kruskal_wallis_exact,
    mann_whitney_u_exact,
    one_way_anova_exact,
    tukey_kramer_posthoc,
    welch_t_test,
)
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

logger = logging.getLogger(__name__)

__all__ = [
    "DendrogramMerge",
    "MoSeqProjectResults",
    "MoSeqRecordingResult",
    "SyllableBout",
    "SyllableDendrogram",
    "SyllableGroupComparisonRow",
    "SyllableLabelInfo",
    "SyllableStatsRow",
    "SyllableTrajectoryProfile",
    "SyllableTransitionSummary",
    "auto_suggest_syllable_names",
    "build_moseq_df_rows",
    "build_moseq_results",
    "compare_syllable_groups",
    "compute_syllable_dendrogram",
    "compute_syllable_stats",
    "compute_syllable_trajectories",
    "compute_syllable_transitions",
    "extract_syllable_bouts",
    "generate_syllable_grid_movies",
    "load_external_kpms_results",
    "merge_syllables_in_results",
    "promote_syllables_to_events_csv",
    "render_dendrogram_svg",
    "render_keypoint_moseq_html_report",
    "render_transition_graph_svg",
    "sanitize_recording_stem",
    "save_results_bundle",
    "save_syllable_info_json",
]


def sanitize_recording_stem(
    name: str,
    used: Optional[set[str]] = None,
) -> str:
    """Return a path-safe, collision-free single-segment filename stem for a recording."""
    raw = str(name or "").replace("\\", "/").replace("..", "_")
    cleaned = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in raw)
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    stem = cleaned.strip("_.") or "recording"
    if used is None:
        return stem
    candidate = stem
    suffix = 2
    while candidate in used:
        candidate = f"{stem}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


_SYLLABLE_PALETTE: Tuple[str, ...] = (
    "#2563eb",
    "#16a34a",
    "#ea580c",
    "#9333ea",
    "#0891b2",
    "#dc2626",
    "#ca8a04",
    "#db2777",
    "#4f46e5",
    "#0d9488",
    "#65a30d",
    "#d97706",
    "#0284c7",
    "#7c3aed",
    "#e11d48",
    "#059669",
)


def syllable_hex_color(syllable_id: int) -> str:
    return _SYLLABLE_PALETTE[abs(int(syllable_id)) % len(_SYLLABLE_PALETTE)]


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass
class SyllableLabelInfo:
    """Human-readable name, description, and NBO ontology metadata for one syllable."""

    syllable: int
    name: str = ""
    description: str = ""
    nbo_id: str = ""
    nbo_label: str = ""
    merge_group: str = ""

    def display_name(self) -> str:
        clean = str(self.name or "").strip()
        return clean if clean else f"Syllable {int(self.syllable)}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "syllable": int(self.syllable),
            "name": str(self.name or ""),
            "description": str(self.description or ""),
            "nbo_id": str(self.nbo_id or ""),
            "nbo_label": str(self.nbo_label or ""),
            "merge_group": str(self.merge_group or ""),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SyllableLabelInfo":
        return cls(
            syllable=int(data["syllable"]),
            name=str(data.get("name") or ""),
            description=str(data.get("description") or ""),
            nbo_id=str(data.get("nbo_id") or ""),
            nbo_label=str(data.get("nbo_label") or ""),
            merge_group=str(data.get("merge_group") or ""),
        )


@dataclass(frozen=True)
class SyllableBout:
    """Contiguous syllable bout occurrence within a recording."""

    recording: str
    group: str
    syllable: int
    start_idx: int
    end_idx: int
    start_frame: int
    end_frame: int
    start_time_s: float
    end_time_s: float
    duration_s: float
    mean_velocity: float
    mean_angular_velocity: float

    @property
    def frame_count(self) -> int:
        return int(self.end_idx - self.start_idx + 1)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "recording": self.recording,
            "group": self.group,
            "syllable": int(self.syllable),
            "start_frame": int(self.start_frame),
            "end_frame": int(self.end_frame),
            "start_time_s": round(float(self.start_time_s), 4),
            "end_time_s": round(float(self.end_time_s), 4),
            "duration_s": round(float(self.duration_s), 4),
            "frame_count": int(self.frame_count),
            "mean_velocity": round(float(self.mean_velocity), 4),
            "mean_angular_velocity": round(float(self.mean_angular_velocity), 4),
        }


@dataclass
class MoSeqRecordingResult:
    """Per-recording parsed syllable sequence, latent pose, centroid, heading, and kinematics."""

    name: str
    group: str
    fps: float
    frames: np.ndarray  # (T,)
    syllable: np.ndarray  # (T,) int64
    latent_state: np.ndarray  # (T, d)
    centroid: np.ndarray  # (T, D)
    heading: np.ndarray  # (T,)
    linear_velocity: np.ndarray  # (T,)
    angular_velocity: np.ndarray  # (T,)
    ego_coords: Optional[np.ndarray] = None  # (T, K, D)
    denoised_ego_coords: Optional[np.ndarray] = None  # (T, K, D)
    outlier_fraction: float = 0.0
    source_path: Optional[str] = None
    video_path: Optional[str] = None


@dataclass
class MoSeqProjectResults:
    """Full Keypoint-MoSeq project result bundle across one or more recordings."""

    bodyparts: Tuple[str, ...]
    skeleton: Tuple[Tuple[str, str], ...]
    recordings: Dict[str, MoSeqRecordingResult]
    syllable_labels: Dict[int, SyllableLabelInfo] = field(default_factory=dict)
    fps: float = 30.0
    model_name: str = "model"
    engine: str = "native"

    def all_syllables(self) -> List[int]:
        counts: Dict[int, int] = defaultdict(int)
        for rec in self.recordings.values():
            if rec.syllable.size == 0:
                continue
            vals, cnts = np.unique(rec.syllable, return_counts=True)
            for v, c in zip(vals.tolist(), cnts.tolist()):
                counts[int(v)] += int(c)
        return sorted(counts.keys(), key=lambda s: (-counts[s], s))

    def display_label(self, syllable_id: int) -> str:
        info = self.syllable_labels.get(int(syllable_id))
        return (
            info.display_name() if info is not None else f"Syllable {int(syllable_id)}"
        )

    def total_frames(self) -> int:
        return sum(int(rec.syllable.size) for rec in self.recordings.values())

    def groups(self) -> List[str]:
        return sorted({rec.group for rec in self.recordings.values()})


@dataclass(frozen=True)
class SyllableStatsRow:
    """Per-syllable (pooled or per-recording) frequency, duration, and kinematic summary."""

    scope: str  # "__all__" or recording name
    group: str
    syllable: int
    label: str
    frames: int
    frequency: float
    bout_count: int
    mean_duration_s: float
    median_duration_s: float
    iqr_duration_s: float
    mean_velocity: float
    mean_abs_angular_velocity: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scope": self.scope,
            "group": self.group,
            "syllable": int(self.syllable),
            "label": self.label,
            "frames": int(self.frames),
            "frequency": round(float(self.frequency), 6),
            "bout_count": int(self.bout_count),
            "mean_duration_s": round(float(self.mean_duration_s), 4),
            "median_duration_s": round(float(self.median_duration_s), 4),
            "iqr_duration_s": round(float(self.iqr_duration_s), 4),
            "mean_velocity": round(float(self.mean_velocity), 4),
            "mean_abs_angular_velocity": round(
                float(self.mean_abs_angular_velocity), 4
            ),
        }


@dataclass
class SyllableTrajectoryProfile:
    """Median onset-aligned egocentric trajectory profile for a single syllable."""

    syllable: int
    label: str
    pre_frames: int
    post_frames: int
    bout_count: int
    median_pose: np.ndarray  # (T_win, K, 2) aligned to onset centroid & heading
    centroid_path: np.ndarray  # (T_win, 2) onset-aligned centroid trajectory
    bodyparts: Tuple[str, ...]
    skeleton: Tuple[Tuple[str, str], ...]
    feature_vector: (
        np.ndarray
    )  # flattened normalized descriptor for dendrogram clustering


@dataclass(frozen=True)
class DendrogramMerge:
    """Single merge step in agglomerative hierarchical clustering."""

    cluster_id: int
    left: int
    right: int
    distance: float
    count: int


@dataclass
class SyllableDendrogram:
    """Hierarchical similarity dendrogram over syllable onset trajectories."""

    syllables: Tuple[int, ...]
    labels: Tuple[str, ...]
    metric: str
    linkage: str
    distance_matrix: np.ndarray  # (M, M)
    merges: Tuple[DendrogramMerge, ...]
    leaf_order: Tuple[int, ...]  # indices into `syllables`
    ordered_syllables: Tuple[int, ...]

    def cut_clusters(self, threshold: float) -> Dict[int, int]:
        """Assign each syllable ID to a cluster ID by cutting the tree at ``threshold``."""
        m = len(self.syllables)
        if m == 0:
            return {}
        parent = list(range(m + len(self.merges)))
        for merge in self.merges:
            if merge.distance <= float(threshold):
                parent[merge.left] = merge.cluster_id
                parent[merge.right] = merge.cluster_id

        def _find(x: int) -> int:
            while parent[x] != x:
                x = parent[x]
            return x

        root_to_cid: Dict[int, int] = {}
        out: Dict[int, int] = {}
        for idx, syl in enumerate(self.syllables):
            r = _find(idx)
            if r not in root_to_cid:
                root_to_cid[r] = len(root_to_cid) + 1
            out[int(syl)] = root_to_cid[r]
        return out


@dataclass
class SyllableTransitionSummary:
    """Bigram Markov transition matrices (counts, probabilities, entropy, group diffs)."""

    syllables: Tuple[int, ...]
    labels: Tuple[str, ...]
    counts: np.ndarray  # (M, M)
    probabilities: np.ndarray  # (M, M)
    usage: np.ndarray  # (M,)
    entropy_bits: float
    by_group_probs: Dict[str, np.ndarray] = field(default_factory=dict)
    group_diff_probs: Dict[str, np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True)
class SyllableGroupComparisonRow:
    """Statistical comparison of one syllable's metric across experimental groups."""

    syllable: int
    label: str
    metric: str  # "frequency" or "median_duration_s" or "mean_velocity"
    group_a: str
    group_b: str
    mean_a: float
    mean_b: float
    sd_a: float
    sd_b: float
    log2_fc: float
    cohens_d: float
    test_name: str
    statistic: float
    p_value: float
    q_value_bh: float
    significant: bool
    comparison_type: str = "pairwise"  # "pairwise" (2 groups) or "omnibus" (3+ groups)
    groups: Tuple[str, ...] = ()
    group_means: Dict[str, float] = field(default_factory=dict)
    group_sds: Dict[str, float] = field(default_factory=dict)
    posthoc: Tuple[Dict[str, Any], ...] = ()

    def comparison_label(self) -> str:
        if self.groups:
            return " vs ".join(self.groups)
        return f"{self.group_a} vs {self.group_b}"

    def to_dict(self) -> Dict[str, Any]:
        is_omnibus = self.comparison_type == "omnibus" or len(self.groups) >= 3
        resolved_groups = (
            list(self.groups) if self.groups else [self.group_a, self.group_b]
        )
        return {
            "syllable": int(self.syllable),
            "label": self.label,
            "metric": self.metric,
            "comparison_type": "omnibus" if is_omnibus else "pairwise",
            "comparison": " vs ".join(resolved_groups),
            "groups": resolved_groups,
            "group_a": self.group_a,
            "group_b": self.group_b,
            "mean_a": None if is_omnibus else round(float(self.mean_a), 6),
            "mean_b": None if is_omnibus else round(float(self.mean_b), 6),
            "sd_a": None if is_omnibus else round(float(self.sd_a), 6),
            "sd_b": None if is_omnibus else round(float(self.sd_b), 6),
            "log2_fc": None if is_omnibus else round(float(self.log2_fc), 4),
            "cohens_d": None if is_omnibus else round(float(self.cohens_d), 4),
            "group_means": {g: round(float(v), 6) for g, v in self.group_means.items()},
            "group_sds": {g: round(float(v), 6) for g, v in self.group_sds.items()},
            "posthoc": [dict(row) for row in self.posthoc],
            "test_name": self.test_name,
            "statistic": round(float(self.statistic), 4),
            "p_value": round(float(self.p_value), 6),
            "q_value_bh": round(float(self.q_value_bh), 6),
            "significant": bool(self.significant),
        }


# ---------------------------------------------------------------------------
# Results Assembly, Bouts, Dataframes & Stats
# ---------------------------------------------------------------------------


def build_moseq_results(
    aligned_recordings: Sequence[AlignedRecording],
    fit_result: MoSeqFitResult,
    *,
    config: Optional[KeypointMoSeqConfig] = None,
    model_name: str = "model",
    engine: str = "native",
) -> MoSeqProjectResults:
    """Assemble ``MoSeqProjectResults`` from aligned recordings and a fitted/applied model."""
    cfg = config or fit_result.model.config
    use_bps = (
        aligned_recordings[0].use_bodyparts
        if aligned_recordings
        else cfg.resolved_use_bodyparts()
    )
    use_set = set(use_bps)
    skeleton = tuple(
        (a, b) for a, b in cfg.skeleton if a in use_set and b in use_set and a != b
    )

    rec_map: Dict[str, MoSeqRecordingResult] = {}
    for rec in aligned_recordings:
        seq = np.asarray(fit_result.syllables[rec.name], dtype=np.int64)
        lat = np.asarray(fit_result.latent_states[rec.name], dtype=np.float64)
        den = fit_result.denoised_ego_coords.get(rec.name)
        ow = fit_result.outlier_weights.get(rec.name)
        out_frac = (
            float(np.mean(ow < 0.25))
            if ow is not None and ow.size > 0
            else float(np.mean(rec.outlier_mask))
        )
        rec_map[rec.name] = MoSeqRecordingResult(
            name=rec.name,
            group=rec.group,
            fps=rec.fps,
            frames=rec.frames.copy(),
            syllable=seq,
            latent_state=lat,
            centroid=rec.centroid.copy(),
            heading=rec.heading.copy(),
            linear_velocity=rec.linear_velocity.copy(),
            angular_velocity=rec.angular_velocity.copy(),
            ego_coords=rec.ego_coords.copy(),
            denoised_ego_coords=None
            if den is None
            else np.asarray(den, dtype=np.float64),
            outlier_fraction=out_frac,
            source_path=rec.source_path,
            video_path=rec.video_path,
        )

    fps = aligned_recordings[0].fps if aligned_recordings else cfg.fps
    return MoSeqProjectResults(
        bodyparts=tuple(use_bps),
        skeleton=skeleton,
        recordings=rec_map,
        fps=float(fps),
        model_name=str(model_name or "model"),
        engine=str(engine or "native"),
    )


def extract_syllable_bouts(
    results: MoSeqProjectResults,
    *,
    min_bout_frames: int = 1,
) -> List[SyllableBout]:
    """Segment contiguous syllable bouts across all recordings (splitting on frame gaps > 2)."""
    bouts: List[SyllableBout] = []
    min_len = max(1, int(min_bout_frames))
    for rec in results.recordings.values():
        seq = rec.syllable
        n = int(seq.size)
        if n == 0:
            continue
        fps = max(1.0, float(rec.fps or results.fps or 30.0))
        start = 0
        for i in range(1, n + 1):
            is_break = (
                i == n
                or int(seq[i]) != int(seq[start])
                or int(rec.frames[i] - rec.frames[i - 1]) > 2
            )
            if is_break:
                hi = i - 1
                if (hi - start + 1) >= min_len:
                    sf = int(rec.frames[start])
                    ef = int(rec.frames[hi])
                    t0 = sf / fps
                    t1 = (ef + 1) / fps
                    bouts.append(
                        SyllableBout(
                            recording=rec.name,
                            group=rec.group,
                            syllable=int(seq[start]),
                            start_idx=start,
                            end_idx=hi,
                            start_frame=sf,
                            end_frame=ef,
                            start_time_s=t0,
                            end_time_s=t1,
                            duration_s=max(0.0, t1 - t0),
                            mean_velocity=float(
                                np.mean(rec.linear_velocity[start : hi + 1])
                            ),
                            mean_angular_velocity=float(
                                np.mean(rec.angular_velocity[start : hi + 1])
                            ),
                        )
                    )
                start = i
    return bouts


def build_moseq_df_rows(results: MoSeqProjectResults) -> List[Dict[str, Any]]:
    """Build frame-level ``moseq_df`` rows matching Keypoint-MoSeq ``compute_moseq_df``."""
    has_3d = any(
        rec.centroid.ndim == 2 and rec.centroid.shape[1] >= 3
        for rec in results.recordings.values()
    )
    rows: List[Dict[str, Any]] = []
    for rec in results.recordings.values():
        fps = max(1.0, float(rec.fps or results.fps or 30.0))
        bout_id = 0
        prev_syl: Optional[int] = None
        prev_frame: Optional[int] = None
        rec_has_z = rec.centroid.ndim == 2 and rec.centroid.shape[1] >= 3
        for i in range(int(rec.syllable.size)):
            syl = int(rec.syllable[i])
            fr = int(rec.frames[i])
            onset = (
                prev_syl is None
                or syl != prev_syl
                or (prev_frame is not None and (fr - prev_frame) > 2)
            )
            if onset:
                bout_id += 1
            prev_syl = syl
            prev_frame = fr
            row: Dict[str, Any] = {
                "name": rec.name,
                "group": rec.group,
                "frame": fr,
                "time_s": round(fr / fps, 4),
                "syllable": syl,
                "syllable_label": results.display_label(syl),
                "onset": int(onset),
                "bout_id": bout_id,
                "centroid_x": round(float(rec.centroid[i, 0]), 4),
                "centroid_y": round(float(rec.centroid[i, 1]), 4),
            }
            if has_3d:
                row["centroid_z"] = (
                    round(float(rec.centroid[i, 2]), 4) if rec_has_z else 0.0
                )
            row["heading"] = round(float(rec.heading[i]), 5)
            row["velocity_px_s"] = round(float(rec.linear_velocity[i]), 4)
            row["angular_velocity_rad_s"] = round(float(rec.angular_velocity[i]), 5)
            rows.append(row)
    return rows


def compute_syllable_stats(
    results: MoSeqProjectResults,
    *,
    min_frequency: float = 0.0,
    per_recording: bool = False,
) -> List[SyllableStatsRow]:
    """Compute pooled or per-recording ``stats_df`` usage, duration, and velocity rows."""
    bouts = extract_syllable_bouts(results)
    total_frames = max(1, results.total_frames())
    all_syls = results.all_syllables()

    # Determine pooled eligible syllables above min_frequency
    pooled_counts: Dict[int, int] = defaultdict(int)
    for rec in results.recordings.values():
        vals, cnts = np.unique(rec.syllable, return_counts=True)
        for v, c in zip(vals.tolist(), cnts.tolist()):
            pooled_counts[int(v)] += int(c)

    kept_syls = [
        s
        for s in all_syls
        if (pooled_counts[s] / float(total_frames)) >= float(min_frequency)
    ]
    if not kept_syls:
        kept_syls = all_syls

    rows: List[SyllableStatsRow] = []

    def _make_row(
        scope: str,
        group: str,
        syl: int,
        rec_subset: Sequence[MoSeqRecordingResult],
        bout_subset: Sequence[SyllableBout],
    ) -> SyllableStatsRow:
        denom = max(1, sum(int(r.syllable.size) for r in rec_subset))
        fr_cnt = 0
        vel_vals: List[np.ndarray] = []
        ang_vals: List[np.ndarray] = []
        for r in rec_subset:
            mask = r.syllable == syl
            c = int(np.sum(mask))
            fr_cnt += c
            if c > 0:
                vel_vals.append(r.linear_velocity[mask])
                ang_vals.append(np.abs(r.angular_velocity[mask]))
        durs = [b.duration_s for b in bout_subset if b.syllable == syl]
        mean_d, _sd, _sem, med_d, iqr_d = (
            dispersion(durs) if durs else (0.0, 0.0, 0.0, 0.0, 0.0)
        )
        mean_v = float(np.mean(np.concatenate(vel_vals))) if vel_vals else 0.0
        mean_av = float(np.mean(np.concatenate(ang_vals))) if ang_vals else 0.0
        return SyllableStatsRow(
            scope=scope,
            group=group,
            syllable=int(syl),
            label=results.display_label(syl),
            frames=fr_cnt,
            frequency=fr_cnt / float(denom),
            bout_count=len(durs),
            mean_duration_s=mean_d,
            median_duration_s=med_d,
            iqr_duration_s=iqr_d,
            mean_velocity=mean_v,
            mean_abs_angular_velocity=mean_av,
        )

    if per_recording:
        bouts_by_rec: Dict[str, List[SyllableBout]] = defaultdict(list)
        for b in bouts:
            bouts_by_rec[b.recording].append(b)
        for rec in results.recordings.values():
            for syl in kept_syls:
                rows.append(
                    _make_row(
                        rec.name, rec.group, syl, [rec], bouts_by_rec.get(rec.name, ())
                    )
                )
    else:
        all_recs = list(results.recordings.values())
        for syl in kept_syls:
            rows.append(_make_row("__all__", "all", syl, all_recs, bouts))
    return rows


# ---------------------------------------------------------------------------
# Onset-Aligned Egocentric Trajectory Profiles
# ---------------------------------------------------------------------------


def compute_syllable_trajectories(
    results: MoSeqProjectResults,
    *,
    pre_frames: int = 5,
    post_frames: int = 15,
    min_frequency: float = 0.0,
    max_bouts_per_syllable: int = 60,
) -> Dict[int, SyllableTrajectoryProfile]:
    """Compute onset-aligned median skeleton and centroid trajectories for each syllable."""
    pre = max(1, int(pre_frames))
    post = max(2, int(post_frames))
    win_len = pre + post + 1

    pooled = compute_syllable_stats(
        results, min_frequency=min_frequency, per_recording=False
    )
    kept_syls = [r.syllable for r in pooled]
    bouts = extract_syllable_bouts(results)
    bouts_by_syl: Dict[int, List[SyllableBout]] = defaultdict(list)
    for b in bouts:
        if b.syllable in kept_syls:
            bouts_by_syl[b.syllable].append(b)

    profiles: Dict[int, SyllableTrajectoryProfile] = {}
    n_kps = len(results.bodyparts)

    for syl in kept_syls:
        syl_bouts = sorted(
            bouts_by_syl.get(syl, ()),
            key=lambda b: -b.frame_count,
        )[: max(1, int(max_bouts_per_syllable))]

        pose_samples: List[np.ndarray] = []
        centroid_samples: List[np.ndarray] = []
        for b in syl_bouts:
            rec = results.recordings.get(b.recording)
            if rec is None:
                continue
            t0 = int(b.start_idx)
            t_len = int(rec.syllable.size)
            seg_lo = t0
            while (
                seg_lo > max(0, t0 - pre)
                and int(rec.frames[seg_lo] - rec.frames[seg_lo - 1]) <= 2
            ):
                seg_lo -= 1
            seg_hi = t0
            while (
                seg_hi < min(t_len - 1, t0 + post)
                and int(rec.frames[seg_hi + 1] - rec.frames[seg_hi]) <= 2
            ):
                seg_hi += 1
            idx_win = np.clip(np.arange(t0 - pre, t0 + post + 1), seg_lo, seg_hi)

            # Align centroid trajectory to onset centroid & onset heading
            c0 = rec.centroid[t0, :2]
            h0 = float(rec.heading[t0])
            cos0, sin0 = math.cos(h0), math.sin(h0)

            dc = rec.centroid[idx_win, :2] - c0[None, :]
            c_rot = np.empty_like(dc)
            c_rot[:, 0] = dc[:, 0] * cos0 + dc[:, 1] * sin0
            c_rot[:, 1] = -dc[:, 0] * sin0 + dc[:, 1] * cos0
            centroid_samples.append(c_rot)

            ego_src = (
                rec.denoised_ego_coords
                if rec.denoised_ego_coords is not None
                else rec.ego_coords
            )
            if ego_src is not None and ego_src.shape[1] == n_kps:
                # Re-express egocentric skeleton at each window frame in the onset frame's reference
                dh = rec.heading[idx_win] - h0
                ch = np.cos(dh)
                sh = np.sin(dh)
                e_win = ego_src[idx_win, :, :2]  # (W, K, 2)
                rot_pose = np.empty_like(e_win)
                rot_pose[:, :, 0] = (
                    e_win[:, :, 0] * ch[:, None]
                    - e_win[:, :, 1] * sh[:, None]
                    + c_rot[:, None, 0]
                )
                rot_pose[:, :, 1] = (
                    e_win[:, :, 0] * sh[:, None]
                    + e_win[:, :, 1] * ch[:, None]
                    + c_rot[:, None, 1]
                )
                pose_samples.append(rot_pose)

        if centroid_samples:
            med_centroid = np.median(np.stack(centroid_samples, axis=0), axis=0)
        else:
            med_centroid = np.zeros((win_len, 2), dtype=np.float64)

        if pose_samples:
            med_pose = np.median(np.stack(pose_samples, axis=0), axis=0)
        else:
            med_pose = np.zeros((win_len, max(1, n_kps), 2), dtype=np.float64)

        # Descriptor vector combining normalized pose evolution and onset displacement
        feat = np.concatenate([med_pose.ravel(), med_centroid.ravel()])
        profiles[int(syl)] = SyllableTrajectoryProfile(
            syllable=int(syl),
            label=results.display_label(syl),
            pre_frames=pre,
            post_frames=post,
            bout_count=len(syl_bouts),
            median_pose=med_pose,
            centroid_path=med_centroid,
            bodyparts=results.bodyparts,
            skeleton=results.skeleton,
            feature_vector=feat,
        )

    return profiles


# ---------------------------------------------------------------------------
# Pure-NumPy Syllable Similarity Dendrogram
# ---------------------------------------------------------------------------


def _pairwise_distance_matrix(vectors: np.ndarray, metric: str) -> np.ndarray:
    m = vectors.shape[0]
    dist = np.zeros((m, m), dtype=np.float64)
    met = str(metric or "cosine").strip().lower()
    for i in range(m):
        for j in range(i + 1, m):
            a, b = vectors[i], vectors[j]
            if met == "euclidean":
                d = float(np.linalg.norm(a - b))
            elif met == "correlation":
                ac = a - float(np.mean(a))
                bc = b - float(np.mean(b))
                denom = float(np.linalg.norm(ac) * np.linalg.norm(bc))
                d = 1.0 - (float(np.dot(ac, bc)) / denom) if denom > 1e-12 else 0.0
                d = max(0.0, min(2.0, d))
            else:
                denom = float(np.linalg.norm(a) * np.linalg.norm(b))
                d = 1.0 - (float(np.dot(a, b)) / denom) if denom > 1e-12 else 0.0
                d = max(0.0, min(2.0, d))
            dist[i, j] = d
            dist[j, i] = d
    return dist


def compute_syllable_dendrogram(
    profiles: Mapping[int, SyllableTrajectoryProfile],
    *,
    metric: str = "cosine",
    linkage: str = "average",
) -> SyllableDendrogram:
    """Hierarchical agglomerative clustering over syllable trajectories (pure NumPy)."""
    syls = tuple(sorted(profiles.keys()))
    labels = tuple(profiles[s].label for s in syls)
    m = len(syls)
    link = str(linkage or "average").strip().lower()
    # Ward linkage minimizes Euclidean within-cluster variance by definition.
    eff_metric = (
        "euclidean" if link == "ward" else str(metric or "cosine").strip().lower()
    )
    if m == 0:
        return SyllableDendrogram(
            syllables=(),
            labels=(),
            metric=eff_metric,
            linkage=link,
            distance_matrix=np.zeros((0, 0), dtype=np.float64),
            merges=(),
            leaf_order=(),
            ordered_syllables=(),
        )
    if m == 1:
        return SyllableDendrogram(
            syllables=syls,
            labels=labels,
            metric=eff_metric,
            linkage=link,
            distance_matrix=np.zeros((1, 1), dtype=np.float64),
            merges=(),
            leaf_order=(0,),
            ordered_syllables=syls,
        )

    vecs = np.stack([profiles[s].feature_vector for s in syls], axis=0)
    dist_mat = _pairwise_distance_matrix(vecs, eff_metric)

    # Track active clusters: id -> list of leaf indices
    active: Dict[int, List[int]] = {i: [i] for i in range(m)}
    merges: List[DendrogramMerge] = []
    children: Dict[int, Tuple[int, int]] = {}
    next_cid = m

    def _cluster_dist(leaves_a: Sequence[int], leaves_b: Sequence[int]) -> float:
        sub = dist_mat[np.ix_(leaves_a, leaves_b)]
        if link == "single":
            return float(np.min(sub))
        if link == "complete":
            return float(np.max(sub))
        if link == "ward":
            va = np.mean(vecs[list(leaves_a)], axis=0)
            vb = np.mean(vecs[list(leaves_b)], axis=0)
            na, nb = float(len(leaves_a)), float(len(leaves_b))
            return math.sqrt(
                (2.0 * na * nb / (na + nb)) * float(np.sum((va - vb) ** 2))
            )
        return float(np.mean(sub))

    while len(active) > 1:
        ids = sorted(active.keys())
        best_pair = (ids[0], ids[1])
        best_d = float("inf")
        for idx_a in range(len(ids)):
            for idx_b in range(idx_a + 1, len(ids)):
                ca, cb = ids[idx_a], ids[idx_b]
                d = _cluster_dist(active[ca], active[cb])
                if d < best_d:
                    best_d = d
                    best_pair = (ca, cb)
        ca, cb = best_pair
        merged_leaves = active.pop(ca) + active.pop(cb)
        active[next_cid] = merged_leaves
        children[next_cid] = (ca, cb)
        merges.append(
            DendrogramMerge(
                cluster_id=next_cid,
                left=ca,
                right=cb,
                distance=max(0.0, float(best_d)),
                count=len(merged_leaves),
            )
        )
        next_cid += 1

    # DFS traversal for clean non-crossing leaf order
    root_id = next_cid - 1
    order: List[int] = []

    def _dfs(node: int) -> None:
        if node < m:
            order.append(node)
            return
        left, right = children[node]
        _dfs(left)
        _dfs(right)

    _dfs(root_id)
    return SyllableDendrogram(
        syllables=syls,
        labels=labels,
        metric=eff_metric,
        linkage=link,
        distance_matrix=dist_mat,
        merges=tuple(merges),
        leaf_order=tuple(order),
        ordered_syllables=tuple(syls[i] for i in order),
    )


# ---------------------------------------------------------------------------
# Syllable Transition Matrix & Group Comparisons
# ---------------------------------------------------------------------------


def compute_syllable_transitions(
    results: MoSeqProjectResults,
    *,
    min_frequency: float = 0.0,
    exclude_self: bool = True,
) -> SyllableTransitionSummary:
    """Compute bigram syllable transition probabilities, entropy rate, and group diffs."""
    pooled = compute_syllable_stats(
        results, min_frequency=min_frequency, per_recording=False
    )
    syls = tuple(r.syllable for r in pooled)
    labels = tuple(r.label for r in pooled)
    usage = np.asarray([r.frequency for r in pooled], dtype=np.float64)
    m = len(syls)
    idx_of = {s: i for i, s in enumerate(syls)}

    bouts = extract_syllable_bouts(results)
    bouts_by_rec: Dict[str, List[SyllableBout]] = defaultdict(list)
    for b in bouts:
        bouts_by_rec[b.recording].append(b)

    def _matrix_for_recs(
        recs: Sequence[MoSeqRecordingResult],
    ) -> Tuple[np.ndarray, np.ndarray]:
        cnt = np.zeros((m, m), dtype=np.float64)
        for rec in recs:
            seq = bouts_by_rec.get(rec.name, ())
            for prev_b, next_b in zip(seq[:-1], seq[1:]):
                if (next_b.start_frame - prev_b.end_frame) > 2:
                    continue
                if prev_b.syllable not in idx_of or next_b.syllable not in idx_of:
                    continue
                i, j = idx_of[prev_b.syllable], idx_of[next_b.syllable]
                if exclude_self and i == j:
                    continue
                cnt[i, j] += 1.0
        row_s = np.sum(cnt, axis=1, keepdims=True)
        probs = np.divide(cnt, np.where(row_s > 0.0, row_s, 1.0))
        return cnt, probs

    all_recs = list(results.recordings.values())
    counts, probs = _matrix_for_recs(all_recs)

    # Entropy rate across observed transitions
    ent = 0.0
    tot_tr = float(np.sum(counts))
    if tot_tr > 0.0:
        row_s = np.sum(counts, axis=1)
        for i in range(m):
            wi = float(row_s[i]) / tot_tr
            if wi <= 0.0:
                continue
            for j in range(m):
                pij = float(probs[i, j])
                if pij > 1e-12:
                    ent -= wi * pij * math.log2(pij)

    by_group: Dict[str, np.ndarray] = {}
    groups = results.groups()
    for grp in groups:
        grp_recs = [r for r in all_recs if r.group == grp]
        _, g_probs = _matrix_for_recs(grp_recs)
        by_group[grp] = g_probs

    diffs: Dict[str, np.ndarray] = {}
    if len(groups) >= 2:
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                ga, gb = groups[i], groups[j]
                diffs[f"{gb} - {ga}"] = by_group[gb] - by_group[ga]

    return SyllableTransitionSummary(
        syllables=syls,
        labels=labels,
        counts=counts,
        probabilities=probs,
        usage=usage,
        entropy_bits=ent,
        by_group_probs=by_group,
        group_diff_probs=diffs,
    )


def compare_syllable_groups(
    results: MoSeqProjectResults,
    *,
    metric: str = "frequency",
    min_frequency: float = 0.0,
    nonparametric: bool = True,
    alpha: float = 0.05,
) -> List[SyllableGroupComparisonRow]:
    """Compare per-recording syllable metrics across groups with BH-FDR correction."""
    groups = results.groups()
    if len(groups) < 2:
        return []

    per_rec_stats = compute_syllable_stats(
        results, min_frequency=min_frequency, per_recording=True
    )
    by_syl_grp: Dict[int, Dict[str, List[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    labels: Dict[int, str] = {}

    for row in per_rec_stats:
        labels[row.syllable] = row.label
        if metric != "frequency" and (row.bout_count <= 0 or row.frames <= 0):
            # Do not impute synthetic 0.0 duration/velocity for recordings
            # where the syllable never occurred.
            continue
        val = (
            row.frequency
            if metric == "frequency"
            else row.median_duration_s
            if metric == "median_duration_s"
            else row.mean_velocity
        )
        by_syl_grp[row.syllable][row.group].append(float(val))

    raw_rows: List[Dict[str, Any]] = []
    groups_tuple = tuple(groups)
    for syl in sorted(by_syl_grp.keys()):
        g_map = by_syl_grp[syl]
        all_arrs = [np.asarray(g_map.get(g, ()), dtype=np.float64) for g in groups]
        group_means = {
            g: (float(np.mean(arr)) if arr.size else 0.0)
            for g, arr in zip(groups, all_arrs)
        }
        group_sds = {
            g: (float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0)
            for g, arr in zip(groups, all_arrs)
        }

        if len(groups) == 2:
            ga, gb = groups[0], groups[1]
            arr_a, arr_b = all_arrs[0], all_arrs[1]
            mean_a, mean_b = group_means[ga], group_means[gb]
            sd_a, sd_b = group_sds[ga], group_sds[gb]
            pooled_sd = math.sqrt(0.5 * (sd_a * sd_a + sd_b * sd_b))
            cohens_d = (mean_b - mean_a) / pooled_sd if pooled_sd > 1e-12 else 0.0
            eps = 1e-5
            log2_fc = math.log2((max(0.0, mean_b) + eps) / (max(0.0, mean_a) + eps))
            if nonparametric:
                stat, p_val = mann_whitney_u_exact(arr_a, arr_b)
                test_name = "Mann-Whitney U"
            else:
                stat, p_val = welch_t_test(arr_a, arr_b)
                test_name = "Welch t-test"
            comparison_type = "pairwise"
            posthoc_rows: Tuple[Dict[str, Any], ...] = ()
        else:
            ga = groups[0]
            gb = " vs ".join(groups[1:])
            mean_a = 0.0
            mean_b = 0.0
            sd_a = 0.0
            sd_b = 0.0
            log2_fc = 0.0
            cohens_d = 0.0
            if nonparametric:
                stat, p_val = kruskal_wallis_exact(all_arrs)
                test_name = "Kruskal-Wallis H"
                ph = dunn_posthoc(all_arrs, groups, p_adjust="holm")
            else:
                stat, p_val = one_way_anova_exact(all_arrs)
                test_name = "One-way ANOVA"
                ph = tukey_kramer_posthoc(all_arrs, groups)
            comparison_type = "omnibus"
            posthoc_rows = tuple(item.to_dict() for item in ph)

        raw_rows.append(
            {
                "syllable": syl,
                "label": labels.get(syl, f"Syllable {syl}"),
                "group_a": ga,
                "group_b": gb,
                "mean_a": mean_a,
                "mean_b": mean_b,
                "sd_a": sd_a,
                "sd_b": sd_b,
                "log2_fc": log2_fc,
                "cohens_d": cohens_d,
                "test_name": test_name,
                "statistic": stat,
                "p_value": p_val,
                "comparison_type": comparison_type,
                "groups": groups_tuple,
                "group_means": group_means,
                "group_sds": group_sds,
                "posthoc": posthoc_rows,
            }
        )

    q_vals = benjamini_hochberg([r["p_value"] for r in raw_rows])
    out: List[SyllableGroupComparisonRow] = []
    for r, q in zip(raw_rows, q_vals):
        out.append(
            SyllableGroupComparisonRow(
                syllable=r["syllable"],
                label=r["label"],
                metric=metric,
                group_a=r["group_a"],
                group_b=r["group_b"],
                mean_a=r["mean_a"],
                mean_b=r["mean_b"],
                sd_a=r["sd_a"],
                sd_b=r["sd_b"],
                log2_fc=r["log2_fc"],
                cohens_d=r["cohens_d"],
                test_name=r["test_name"],
                statistic=r["statistic"],
                p_value=r["p_value"],
                q_value_bh=q,
                significant=bool(q <= float(alpha)),
                comparison_type=r["comparison_type"],
                groups=r["groups"],
                group_means=r["group_means"],
                group_sds=r["group_sds"],
                posthoc=r["posthoc"],
            )
        )
    out.sort(key=lambda r: (r.q_value_bh, r.p_value, r.syllable))
    return out


# ---------------------------------------------------------------------------
# Syllable Merging, NBO Naming, Ethogram Promotion & Grid Movies
# ---------------------------------------------------------------------------


def merge_syllables_in_results(
    results: MoSeqProjectResults,
    merge_map: Mapping[int, int],
) -> MoSeqProjectResults:
    """Remap/merge syllable IDs according to ``{old_id: target_id}`` and return a new copy."""
    clean_map = {int(k): int(v) for k, v in merge_map.items()}
    new_recs: Dict[str, MoSeqRecordingResult] = {}
    for name, rec in results.recordings.items():
        orig = rec.syllable
        seq = orig.copy()
        for old_id, target_id in clean_map.items():
            seq[orig == old_id] = target_id
        new_recs[name] = MoSeqRecordingResult(
            name=rec.name,
            group=rec.group,
            fps=rec.fps,
            frames=rec.frames.copy(),
            syllable=seq,
            latent_state=rec.latent_state.copy(),
            centroid=rec.centroid.copy(),
            heading=rec.heading.copy(),
            linear_velocity=rec.linear_velocity.copy(),
            angular_velocity=rec.angular_velocity.copy(),
            ego_coords=None if rec.ego_coords is None else rec.ego_coords.copy(),
            denoised_ego_coords=(
                None
                if rec.denoised_ego_coords is None
                else rec.denoised_ego_coords.copy()
            ),
            outlier_fraction=rec.outlier_fraction,
            source_path=rec.source_path,
            video_path=rec.video_path,
        )

    new_labels = {
        k: SyllableLabelInfo.from_dict(v.to_dict())
        for k, v in results.syllable_labels.items()
        if k not in clean_map or clean_map[k] == k
    }
    return MoSeqProjectResults(
        bodyparts=results.bodyparts,
        skeleton=results.skeleton,
        recordings=new_recs,
        syllable_labels=new_labels,
        fps=results.fps,
        model_name=results.model_name,
        engine=results.engine,
    )


def auto_suggest_syllable_names(
    results: MoSeqProjectResults,
    *,
    min_frequency: float = 0.0,
) -> Dict[int, SyllableLabelInfo]:
    """Propose kinematic + Neuro Behavior Ontology (NBO) candidate labels for syllables."""
    stats = compute_syllable_stats(
        results, min_frequency=min_frequency, per_recording=False
    )
    if not stats:
        return {}
    vels = [s.mean_velocity for s in stats]
    ang_vels = [s.mean_abs_angular_velocity for s in stats]
    v_med = float(np.median(vels)) if vels else 0.0
    v_q25 = float(np.quantile(vels, 0.25)) if vels else 0.0
    v_q75 = float(np.quantile(vels, 0.75)) if vels else 0.0
    a_q75 = float(np.quantile(ang_vels, 0.75)) if ang_vels else 0.0

    # Also inspect signed angular velocity to separate left vs right turns
    bouts = extract_syllable_bouts(results)
    signed_ang: Dict[int, List[float]] = defaultdict(list)
    for b in bouts:
        signed_ang[b.syllable].append(b.mean_angular_velocity)

    suggested: Dict[int, SyllableLabelInfo] = {}
    for row in stats:
        syl = row.syllable
        mean_signed_a = float(np.mean(signed_ang.get(syl, [0.0])))
        if (
            row.mean_velocity <= max(5.0, v_q25 * 0.65)
            and row.mean_abs_angular_velocity <= 0.4
        ):
            if row.median_duration_s >= 0.7:
                hint_key = "resting"
                label = f"pause_rest_{syl}"
            else:
                hint_key = "grooming"
                label = f"stationary_groom_{syl}"
        elif row.mean_abs_angular_velocity >= max(1.0, a_q75):
            direction = "left_turn" if mean_signed_a >= 0.0 else "right_turn"
            hint_key = "locomotion"
            label = f"{direction}_{syl}"
        elif row.mean_velocity >= max(20.0, v_q75):
            hint_key = "locomotion"
            label = f"fast_locomotion_{syl}"
        elif row.mean_velocity >= max(8.0, v_med):
            hint_key = "locomotion"
            label = f"walk_explore_{syl}"
        else:
            hint_key = "sniffing"
            label = f"sniff_investigate_{syl}"

        matches = suggest_nbo_terms(hint_key, limit=1)
        nbo_id = matches[0].nbo_id if matches else ""
        nbo_label = matches[0].label if matches else ""
        existing = results.syllable_labels.get(syl)
        suggested[syl] = SyllableLabelInfo(
            syllable=syl,
            name=(existing.name if existing and existing.name.strip() else label),
            description=(
                existing.description
                if existing and existing.description.strip()
                else f"v={row.mean_velocity:.1f} px/s, |w|={row.mean_abs_angular_velocity:.2f} rad/s, med={row.median_duration_s * 1000:.0f} ms"
            ),
            nbo_id=nbo_id,
            nbo_label=nbo_label,
            merge_group=existing.merge_group if existing else "",
        )
    return suggested


def promote_syllables_to_events_csv(
    results: MoSeqProjectResults,
    output_csv: str | Path,
    *,
    recording_name: Optional[str] = None,
    min_bout_frames: int = 2,
) -> Path:
    """Export discovered/named syllables as a standard Annolid/BORIS state-events CSV."""
    dst = Path(output_csv).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    bouts = extract_syllable_bouts(results, min_bout_frames=min_bout_frames)
    if recording_name:
        bouts = [b for b in bouts if b.recording == recording_name]

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["time", "subject", "behavior", "status", "comment"])
    for b in bouts:
        beh = results.display_label(b.syllable)
        info = results.syllable_labels.get(b.syllable)
        nbo_tag = f";nbo={info.nbo_id}" if (info and info.nbo_id) else ""
        comment = f"syllable={b.syllable};group={b.group}{nbo_tag}"
        writer.writerow([f"{b.start_time_s:.4f}", b.recording, beh, "START", comment])
        writer.writerow([f"{b.end_time_s:.4f}", b.recording, beh, "STOP", comment])
    atomic_write_text(dst, buf.getvalue(), encoding="utf-8")
    return dst


def generate_syllable_grid_movies(
    results: MoSeqProjectResults,
    output_dir: str | Path,
    *,
    syllables: Optional[Sequence[int]] = None,
    grid_rows: int = 2,
    grid_cols: int = 3,
    pre_frames: int = 8,
    post_frames: int = 22,
    crop_size: int = 160,
    overlay_skeleton: bool = True,
) -> Dict[int, str]:
    """Generate multi-instance MP4 grid movies (centered on animal centroid) per syllable."""
    import cv2

    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    n_tiles = max(1, int(grid_rows) * int(grid_cols))
    pre = max(1, int(pre_frames))
    post = max(2, int(post_frames))
    win_len = pre + post + 1
    tile = max(64, int(crop_size))
    half = tile // 2

    target_syls = (
        list(syllables) if syllables is not None else results.all_syllables()[:12]
    )
    bouts = extract_syllable_bouts(results)
    bouts_by_syl: Dict[int, List[SyllableBout]] = defaultdict(list)
    for b in bouts:
        rec = results.recordings.get(b.recording)
        if rec is not None and rec.video_path and Path(rec.video_path).is_file():
            bouts_by_syl[b.syllable].append(b)

    written: Dict[int, str] = {}
    caps: Dict[str, Any] = {}
    cap_pos: Dict[str, Optional[int]] = {}
    try:
        for syl in target_syls:
            candidates = sorted(
                bouts_by_syl.get(int(syl), ()), key=lambda b: -b.frame_count
            )
            chosen: List[SyllableBout] = []
            for cand in candidates:
                # Avoid picking overlapping bouts in the same recording
                if any(
                    c.recording == cand.recording
                    and abs(c.start_frame - cand.start_frame) < win_len
                    for c in chosen
                ):
                    continue
                chosen.append(cand)
                if len(chosen) >= n_tiles:
                    break
            if not chosen:
                continue

            # Pre-load cropped clips with sequential video decoding (one VideoCapture per video)
            clips: List[List[np.ndarray]] = []
            fps = max(5.0, float(results.fps or 30.0))
            for b in chosen:
                rec = results.recordings[b.recording]
                fps = max(5.0, float(rec.fps or fps))
                vkey = str(rec.video_path)
                cap = caps.get(vkey)
                if cap is None:
                    cap = cv2.VideoCapture(vkey)
                    caps[vkey] = cap
                    cap_pos[vkey] = None
                frames_bgr: List[np.ndarray] = []
                t_len = int(rec.syllable.size)
                last_fr_num: Optional[int] = None
                last_img: Optional[np.ndarray] = None
                for offset in range(-pre, post + 1):
                    idx = max(0, min(t_len - 1, b.start_idx + offset))
                    fr_num = max(0, int(rec.frames[idx]))
                    if fr_num == last_fr_num and last_img is not None:
                        img = last_img
                        ok = True
                    else:
                        cur = cap_pos.get(vkey)
                        if cur == fr_num:
                            ok, img = cap.read()
                            cap_pos[vkey] = fr_num + 1 if ok else None
                        elif cur is not None and 0 < (fr_num - cur) <= 4:
                            for _ in range(fr_num - cur):
                                cap.grab()
                            ok, img = cap.read()
                            cap_pos[vkey] = fr_num + 1 if ok else None
                        else:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, fr_num)
                            ok, img = cap.read()
                            cap_pos[vkey] = fr_num + 1 if ok else None
                        if ok and img is not None:
                            last_fr_num = fr_num
                            last_img = img
                    if not ok or img is None:
                        patch = np.zeros((tile, tile, 3), dtype=np.uint8)
                    else:
                        cx = int(round(float(rec.centroid[idx, 0])))
                        cy = int(round(float(rec.centroid[idx, 1])))
                        h_img, w_img = img.shape[:2]
                        x0, y0 = cx - half, cy - half
                        patch = np.zeros((tile, tile, 3), dtype=np.uint8)
                        sx0, sy0 = max(0, x0), max(0, y0)
                        sx1, sy1 = min(w_img, x0 + tile), min(h_img, y0 + tile)
                        if sx1 > sx0 and sy1 > sy0:
                            dx0, dy0 = sx0 - x0, sy0 - y0
                            patch[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = (
                                img[sy0:sy1, sx0:sx1]
                            )
                        if overlay_skeleton and rec.ego_coords is not None:
                            h_rad = float(rec.heading[idx])
                            ch, sh = math.cos(h_rad), math.sin(h_rad)
                            ego_xy = rec.ego_coords[idx, :, :2]
                            pts_px: Dict[str, Tuple[int, int]] = {}
                            for kp_i, kp_name in enumerate(results.bodyparts):
                                rx = ego_xy[kp_i, 0] * ch - ego_xy[kp_i, 1] * sh
                                ry = ego_xy[kp_i, 0] * sh + ego_xy[kp_i, 1] * ch
                                px = int(round(half + rx))
                                py = int(round(half + ry))
                                pts_px[kp_name] = (px, py)
                            for a, b_kp in results.skeleton:
                                if a in pts_px and b_kp in pts_px:
                                    cv2.line(
                                        patch,
                                        pts_px[a],
                                        pts_px[b_kp],
                                        (56, 189, 248),
                                        1,
                                    )
                            for pt in pts_px.values():
                                cv2.circle(patch, pt, 2, (245, 158, 11), -1)
                    # Draw onset indicator dot when inside active bout
                    if 0 <= offset < b.frame_count:
                        cv2.circle(patch, (12, 12), 5, (34, 197, 94), -1)
                    frames_bgr.append(patch)
                clips.append(frames_bgr)

            grid_w = int(grid_cols) * tile
            grid_h = int(grid_rows) * tile
            out_mp4 = out_root / f"syllable_{int(syl):02d}.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_mp4), fourcc, fps, (grid_w, grid_h))
            try:
                for f_i in range(win_len):
                    canvas = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)
                    for c_i, clip in enumerate(clips):
                        r, c = divmod(c_i, int(grid_cols))
                        if r < int(grid_rows):
                            canvas[
                                r * tile : (r + 1) * tile, c * tile : (c + 1) * tile
                            ] = clip[f_i]
                    writer.write(canvas)
            finally:
                writer.release()
            if out_mp4.is_file():
                written[int(syl)] = str(out_mp4)
    finally:
        for cap in caps.values():
            cap.release()
    return written


# ---------------------------------------------------------------------------
# Standalone SVG & HTML5 Reporting + Official Keypoint-MoSeq File Interop
# ---------------------------------------------------------------------------


def render_dendrogram_svg(
    dendrogram: SyllableDendrogram,
    *,
    width: int = 720,
    height: int = 320,
) -> str:
    """Render a deterministic standalone SVG similarity dendrogram."""
    m = len(dendrogram.syllables)
    if m < 2 or not dendrogram.merges:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="120">'
            f'<rect width="100%" height="100%" fill="#0f172a" rx="8"/>'
            f'<text x="{width // 2}" y="64" fill="#94a3b8" font-size="13" text-anchor="middle">'
            f"At least 2 syllables are required to plot a similarity dendrogram.</text></svg>"
        )

    pad_l, pad_r, pad_t, pad_b = 56, 24, 28, 72
    plot_w = max(120, width - pad_l - pad_r)
    plot_h = max(80, height - pad_t - pad_b)

    x_pos: Dict[int, float] = {}
    y_pos: Dict[int, float] = {}
    for rank, leaf_idx in enumerate(dendrogram.leaf_order):
        x_pos[leaf_idx] = pad_l + ((rank + 0.5) / float(m)) * plot_w
        y_pos[leaf_idx] = pad_t + plot_h

    max_d = max((mg.distance for mg in dendrogram.merges), default=1.0)
    max_d = max(1e-6, max_d)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="8"/>',
        f'<text x="{pad_l}" y="18" fill="#e2e8f0" font-size="12" font-weight="600">'
        f"Syllable Similarity Dendrogram ({html_mod.escape(dendrogram.metric)} / "
        f"{html_mod.escape(dendrogram.linkage)})</text>",
    ]

    # Y-axis ticks
    for frac in (0.0, 0.5, 1.0):
        yy = pad_t + (1.0 - frac) * plot_h
        val = frac * max_d
        parts.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" '
            f'stroke="#1e293b" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" fill="#94a3b8" font-size="10" '
            f'text-anchor="end">{val:.2f}</text>'
        )

    for mg in dendrogram.merges:
        xl, yl = x_pos[mg.left], y_pos[mg.left]
        xr, yr = x_pos[mg.right], y_pos[mg.right]
        ym = pad_t + (1.0 - (mg.distance / max_d)) * plot_h
        x_pos[mg.cluster_id] = 0.5 * (xl + xr)
        y_pos[mg.cluster_id] = ym
        parts.append(
            f'<path d="M {xl:.1f} {yl:.1f} L {xl:.1f} {ym:.1f} L {xr:.1f} {ym:.1f} L {xr:.1f} {yr:.1f}" '
            f'fill="none" stroke="#38bdf8" stroke-width="1.8"/>'
        )

    for leaf_idx in dendrogram.leaf_order:
        syl = dendrogram.syllables[leaf_idx]
        lbl = dendrogram.labels[leaf_idx]
        lx = x_pos[leaf_idx]
        ly = pad_t + plot_h
        col = syllable_hex_color(syl)
        parts.append(f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="4.5" fill="{col}"/>')
        parts.append(
            f'<text x="{lx:.1f}" y="{ly + 14:.1f}" fill="#e2e8f0" font-size="10" '
            f'text-anchor="end" transform="rotate(-35 {lx:.1f} {ly + 14:.1f})">'
            f"{html_mod.escape(lbl)}</text>"
        )

    parts.append("</svg>")
    return "\n".join(parts)


def render_transition_graph_svg(
    transitions: SyllableTransitionSummary,
    *,
    min_prob: float = 0.08,
    width: int = 560,
    height: int = 420,
) -> str:
    """Render a circular directed syllable transition graph SVG."""
    m = len(transitions.syllables)
    if m == 0:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="120">'
            f'<rect width="100%" height="100%" fill="#0f172a" rx="8"/>'
            f'<text x="{width // 2}" y="64" fill="#94a3b8" font-size="13" text-anchor="middle">'
            f"No syllable transitions available.</text></svg>"
        )

    cx, cy = width * 0.5, height * 0.52
    radius = min(width, height) * 0.34
    coords = [
        (
            cx + radius * math.cos(2.0 * math.pi * i / float(m) - math.pi * 0.5),
            cy + radius * math.sin(2.0 * math.pi * i / float(m) - math.pi * 0.5),
        )
        for i in range(m)
    ]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<defs><marker id="kpmsArrow" viewBox="0 0 10 10" refX="8" refY="5" '
        'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#94a3b8"/></marker></defs>',
        '<rect width="100%" height="100%" fill="#0f172a" rx="8"/>',
        f'<text x="16" y="22" fill="#e2e8f0" font-size="12" font-weight="600">'
        f"Syllable Transition Graph (Entropy: {transitions.entropy_bits:.2f} bits)</text>",
    ]

    # Directed curved edges
    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            p = float(transitions.probabilities[i, j])
            if p < float(min_prob):
                continue
            x1, y1 = coords[i]
            x2, y2 = coords[j]
            mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            dx, dy = x2 - x1, y2 - y1
            dist = max(1.0, math.hypot(dx, dy))
            # Curve outward slightly to separate bidirectional arrows
            ctrl_x = mx - (dy / dist) * 18.0
            ctrl_y = my + (dx / dist) * 18.0
            sw = 1.0 + 4.5 * min(1.0, p)
            op = 0.35 + 0.6 * min(1.0, p)
            parts.append(
                f'<path d="M {x1:.1f} {y1:.1f} Q {ctrl_x:.1f} {ctrl_y:.1f} {x2:.1f} {y2:.1f}" '
                f'fill="none" stroke="#38bdf8" stroke-opacity="{op:.2f}" '
                f'stroke-width="{sw:.2f}" marker-end="url(#kpmsArrow)"/>'
            )

    max_u = max(
        1e-6, float(np.max(transitions.usage)) if transitions.usage.size else 1.0
    )
    for i, (syl, lbl) in enumerate(zip(transitions.syllables, transitions.labels)):
        x, y = coords[i]
        u = float(transitions.usage[i]) if i < transitions.usage.size else 0.0
        nr = 10.0 + 14.0 * math.sqrt(max(0.0, u / max_u))
        col = syllable_hex_color(syl)
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{nr:.1f}" fill="{col}" '
            f'stroke="#f8fafc" stroke-width="1.5"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{y + 4:.1f}" fill="#ffffff" font-size="10" '
            f'font-weight="700" text-anchor="middle">{syl}</text>'
        )
        # Outer label
        ox = cx + (radius + nr + 18.0) * math.cos(
            2.0 * math.pi * i / float(m) - math.pi * 0.5
        )
        oy = cy + (radius + nr + 18.0) * math.sin(
            2.0 * math.pi * i / float(m) - math.pi * 0.5
        )
        parts.append(
            f'<text x="{ox:.1f}" y="{oy + 3:.1f}" fill="#cbd5e1" font-size="10" '
            f'text-anchor="middle">{html_mod.escape(lbl)}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def render_keypoint_moseq_html_report(
    results: MoSeqProjectResults,
    *,
    stats_rows: Sequence[SyllableStatsRow],
    dendrogram: SyllableDendrogram,
    transitions: SyllableTransitionSummary,
    comparisons: Sequence[SyllableGroupComparisonRow] = (),
) -> str:
    """Build a self-contained HTML5/SVG Keypoint-MoSeq analysis report."""
    dend_svg = render_dendrogram_svg(dendrogram)
    trans_svg = render_transition_graph_svg(transitions)
    total_frames = results.total_frames()
    n_recs = len(results.recordings)
    n_syls = len(stats_rows)
    groups_str = ", ".join(results.groups())

    stat_trs = "\n".join(
        f"<tr><td>{r.syllable}</td><td>{html_mod.escape(r.label)}</td>"
        f"<td>{r.frequency * 100:.2f}%</td><td>{r.bout_count}</td>"
        f"<td>{r.median_duration_s * 1000:.0f} ms</td>"
        f"<td>{r.mean_velocity:.1f} px/s</td>"
        f"<td>{r.mean_abs_angular_velocity:.2f} rad/s</td></tr>"
        for r in stats_rows
    )

    comp_section = ""
    if comparisons:
        has_omnibus = any(
            c.comparison_type == "omnibus" or len(c.groups) >= 3 for c in comparisons
        )
        if has_omnibus:
            omni_trs: List[str] = []
            posthoc_trs: List[str] = []
            for c in comparisons:
                comp_lbl = html_mod.escape(c.comparison_label())
                if c.group_means:
                    means_summary = ", ".join(
                        f"{html_mod.escape(g)}: {c.group_means[g]:.4f}"
                        f" ± {c.group_sds.get(g, 0.0):.4f}"
                        for g in (c.groups or tuple(c.group_means.keys()))
                        if g in c.group_means
                    )
                else:
                    means_summary = "—"
                omni_trs.append(
                    f"<tr><td>{c.syllable}</td><td>{html_mod.escape(c.label)}</td>"
                    f"<td>{comp_lbl}</td><td>{means_summary}</td>"
                    f"<td>{html_mod.escape(c.test_name)}</td>"
                    f"<td>{c.statistic:.4f}</td>"
                    f"<td>{c.p_value:.4g}</td><td>{c.q_value_bh:.4g}</td>"
                    f"<td>{'<strong>*</strong>' if c.significant else 'ns'}</td></tr>"
                )
                for ph in c.posthoc:
                    p_adj = float(ph.get("p_adj", 1.0))
                    eff = ph.get("effect_size")
                    eff_txt = f"{float(eff):+.2f}" if eff is not None else "—"
                    posthoc_trs.append(
                        f"<tr><td>{c.syllable}</td><td>{html_mod.escape(c.label)}</td>"
                        f"<td>{html_mod.escape(str(ph.get('group_a', '')))} vs "
                        f"{html_mod.escape(str(ph.get('group_b', '')))}</td>"
                        f"<td>{html_mod.escape(str(ph.get('test', '')))}</td>"
                        f"<td>{float(ph.get('diff', 0.0)):+.4f}</td>"
                        f"<td>{float(ph.get('stat', 0.0)):.4f}</td>"
                        f"<td>{float(ph.get('p_raw', 1.0)):.4g}</td>"
                        f"<td>{p_adj:.4g}</td>"
                        f"<td>{eff_txt}</td>"
                        f"<td>{'<strong>*</strong>' if p_adj < 0.05 else 'ns'}</td></tr>"
                    )
            posthoc_html = ""
            if posthoc_trs:
                posthoc_html = f"""
        <h3>Post-Hoc Pairwise Contrasts</h3>
        <table>
          <thead><tr><th>ID</th><th>Label</th><th>Contrast</th><th>Test</th><th>Diff</th>
          <th>Stat</th><th>p (raw)</th><th>p (adj)</th><th>Effect</th><th>Sig</th></tr></thead>
          <tbody>{"".join(posthoc_trs)}</tbody>
        </table>
        """
            comp_section = f"""
        <h2>Cohort Group Comparisons (Omnibus)</h2>
        <table>
          <thead><tr><th>ID</th><th>Label</th><th>Groups</th><th>Group Means (± SD)</th>
          <th>Test</th><th>Stat</th><th>p</th><th>BH q</th><th>Sig</th></tr></thead>
          <tbody>{"".join(omni_trs)}</tbody>
        </table>
        {posthoc_html}
        """
        else:
            comp_trs = "\n".join(
                f"<tr><td>{c.syllable}</td><td>{html_mod.escape(c.label)}</td>"
                f"<td>{html_mod.escape(c.group_a)} vs {html_mod.escape(c.group_b)}</td>"
                f"<td>{c.mean_a:.4f}</td><td>{c.mean_b:.4f}</td>"
                f"<td>{c.log2_fc:+.2f}</td><td>{c.cohens_d:+.2f}</td>"
                f"<td>{html_mod.escape(c.test_name)}</td>"
                f"<td>{c.p_value:.4g}</td><td>{c.q_value_bh:.4g}</td>"
                f"<td>{'<strong>*</strong>' if c.significant else 'ns'}</td></tr>"
                for c in comparisons
            )
            comp_section = f"""
        <h2>Cohort Group Comparisons</h2>
        <table>
          <thead><tr><th>ID</th><th>Label</th><th>Comparison</th><th>Mean A</th><th>Mean B</th>
          <th>log2FC</th><th>Cohen d</th><th>Test</th><th>p</th><th>BH q</th><th>Sig</th></tr></thead>
          <tbody>{comp_trs}</tbody>
        </table>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Annolid Keypoint-MoSeq Report — {html_mod.escape(results.model_name)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: #0b1120; color: #e2e8f0; margin: 24px auto; max-width: 1120px; padding: 0 20px; }}
  h1, h2 {{ color: #f8fafc; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 16px 0 24px; }}
  .kpi {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; }}
  .kpi .t {{ font-size: 12px; color: #94a3b8; }}
  .kpi .v {{ font-size: 22px; font-weight: 700; color: #38bdf8; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 12px 0 24px; background: #111827; }}
  th, td {{ border: 1px solid #1f2937; padding: 8px 10px; text-align: left; font-size: 13px; }}
  th {{ background: #1e293b; color: #cbd5e1; }}
  .viz-grid {{ display: grid; grid-template-columns: 1fr; gap: 18px; margin: 16px 0; }}
</style>
</head>
<body>
  <h1>Keypoint-MoSeq Behavioral Syllable Report</h1>
  <p>Model: <strong>{html_mod.escape(results.model_name)}</strong> |
     Engine: <strong>{html_mod.escape(results.engine)}</strong> |
     Groups: <strong>{html_mod.escape(groups_str)}</strong></p>
  <div class="kpi-grid">
    <div class="kpi"><div class="t">Recordings</div><div class="v">{n_recs}</div></div>
    <div class="kpi"><div class="t">Total Frames</div><div class="v">{total_frames:,}</div></div>
    <div class="kpi"><div class="t">Discovered Syllables</div><div class="v">{n_syls}</div></div>
    <div class="kpi"><div class="t">Transition Entropy</div><div class="v">{transitions.entropy_bits:.2f} bits</div></div>
  </div>
  <h2>Syllable Summary</h2>
  <table>
    <thead><tr><th>ID</th><th>Label</th><th>Usage</th><th>Bouts</th><th>Median Duration</th>
    <th>Mean Speed</th><th>Mean |Ang Vel|</th></tr></thead>
    <tbody>{stat_trs}</tbody>
  </table>
  <div class="viz-grid">
    <div>{dend_svg}</div>
    <div>{trans_svg}</div>
  </div>
  {comp_section}
</body>
</html>
"""


def save_syllable_info_json(
    results: MoSeqProjectResults,
    path: str | Path,
) -> Path:
    """Atomically write ``syllable_info.json`` with syllable names, descriptions, and NBO metadata."""
    info_path = Path(path).expanduser().resolve()
    info_payload = {
        "schema": "annolid_keypoint_moseq_syllable_info/v1",
        "model_name": results.model_name,
        "engine": results.engine,
        "bodyparts": list(results.bodyparts),
        "skeleton": [[a, b] for a, b in results.skeleton],
        "syllables": {
            str(k): v.to_dict() for k, v in sorted(results.syllable_labels.items())
        },
    }
    atomic_write_json(info_path, info_payload)
    return info_path


def save_results_bundle(
    results: MoSeqProjectResults,
    output_dir: str | Path,
    *,
    config: Optional[KeypointMoSeqConfig] = None,
    min_frequency: float = 0.005,
    write_h5: bool = True,
) -> Dict[str, str]:
    """Save Keypoint-MoSeq standard CSVs, optional ``results.h5``, stats, SVGs, and HTML report."""
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    artifacts: Dict[str, str] = {}

    if config is not None:
        cfg_path = config.save_yaml(out / "config.yml")
        artifacts["config_yml"] = str(cfg_path)

    # 1. index.csv (official Keypoint-MoSeq group assignment manifest)
    idx_buf = io.StringIO()
    idx_w = csv.writer(idx_buf)
    idx_w.writerow(["name", "group", "fps", "source_path", "video_path"])
    for rec in results.recordings.values():
        idx_w.writerow(
            [
                rec.name,
                rec.group,
                f"{rec.fps:.4f}",
                rec.source_path or "",
                rec.video_path or "",
            ]
        )
    index_csv = out / "index.csv"
    atomic_write_text(index_csv, idx_buf.getvalue(), encoding="utf-8")
    artifacts["index_csv"] = str(index_csv)

    # 2. Per-recording CSVs in results/ (compatible with kpms.save_results_as_csv)
    res_dir = out / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    used_csv_stems: set[str] = set()
    for rec in results.recordings.values():
        safe_name = sanitize_recording_stem(rec.name, used_csv_stems)
        csv_path = res_dir / f"{safe_name}.csv"
        d_lat = rec.latent_state.shape[1] if rec.latent_state.ndim == 2 else 0
        has_z = rec.centroid.ndim == 2 and rec.centroid.shape[1] >= 3
        header = ["frame", "syllable", "centroid_x", "centroid_y"]
        if has_z:
            header.append("centroid_z")
        header.append("heading")
        header.extend(f"latent_state_{i}" for i in range(d_lat))
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(header)
        for i in range(int(rec.syllable.size)):
            row: List[Any] = [
                int(rec.frames[i]),
                int(rec.syllable[i]),
                f"{float(rec.centroid[i, 0]):.4f}",
                f"{float(rec.centroid[i, 1]):.4f}",
            ]
            if has_z:
                row.append(f"{float(rec.centroid[i, 2]):.4f}")
            row.append(f"{float(rec.heading[i]):.6f}")
            row.extend(f"{float(rec.latent_state[i, j]):.6f}" for j in range(d_lat))
            w.writerow(row)
        atomic_write_text(csv_path, buf.getvalue(), encoding="utf-8")
    artifacts["results_csv_dir"] = str(res_dir)

    # 3. Optional official Keypoint-MoSeq results.h5 (lazy h5py)
    if write_h5:
        try:
            import h5py

            h5_path = out / "results.h5"
            used_h5_groups: set[str] = set()
            with h5py.File(str(h5_path), "w") as hf:
                for rec in results.recordings.values():
                    h5_key = sanitize_recording_stem(rec.name, used_h5_groups)
                    grp = hf.create_group(h5_key)
                    grp.attrs["recording_name"] = str(rec.name)
                    grp.create_dataset("syllable", data=rec.syllable.astype(np.int64))
                    grp.create_dataset(
                        "latent_state", data=rec.latent_state.astype(np.float64)
                    )
                    grp.create_dataset("centroid", data=rec.centroid.astype(np.float64))
                    grp.create_dataset("heading", data=rec.heading.astype(np.float64))
            artifacts["results_h5"] = str(h5_path)
        except ImportError:
            logger.debug("h5py unavailable; skipping optional results.h5 export")

    # 4. moseq_df.csv
    moseq_rows = build_moseq_df_rows(results)
    if moseq_rows:
        m_buf = io.StringIO()
        m_w = csv.DictWriter(m_buf, fieldnames=list(moseq_rows[0].keys()))
        m_w.writeheader()
        m_w.writerows(moseq_rows)
        moseq_csv = out / "moseq_df.csv"
        atomic_write_text(moseq_csv, m_buf.getvalue(), encoding="utf-8")
        artifacts["moseq_df_csv"] = str(moseq_csv)

    # 5. stats_df.csv (per-recording + pooled)
    pooled_stats = compute_syllable_stats(
        results, min_frequency=min_frequency, per_recording=False
    )
    per_rec_stats = compute_syllable_stats(
        results, min_frequency=min_frequency, per_recording=True
    )
    all_stats = [*pooled_stats, *per_rec_stats]
    if all_stats:
        s_buf = io.StringIO()
        s_w = csv.DictWriter(s_buf, fieldnames=list(all_stats[0].to_dict().keys()))
        s_w.writeheader()
        for r in all_stats:
            s_w.writerow(r.to_dict())
        stats_csv = out / "stats_df.csv"
        atomic_write_text(stats_csv, s_buf.getvalue(), encoding="utf-8")
        artifacts["stats_df_csv"] = str(stats_csv)

    # 6. syllable_info.json
    info_path = save_syllable_info_json(results, out / "syllable_info.json")
    artifacts["syllable_info_json"] = str(info_path)

    # 7. Trajectories, Dendrogram, Transition Graph, Group Stats, and HTML Report
    profiles = compute_syllable_trajectories(results, min_frequency=min_frequency)
    dendrogram = compute_syllable_dendrogram(profiles)
    transitions = compute_syllable_transitions(results, min_frequency=min_frequency)
    comparisons = compare_syllable_groups(results, min_frequency=min_frequency)

    dend_svg_path = out / "similarity_dendrogram.svg"
    atomic_write_text(
        dend_svg_path, render_dendrogram_svg(dendrogram), encoding="utf-8"
    )
    artifacts["dendrogram_svg"] = str(dend_svg_path)

    trans_svg_path = out / "transition_graph.svg"
    atomic_write_text(
        trans_svg_path, render_transition_graph_svg(transitions), encoding="utf-8"
    )
    artifacts["transition_graph_svg"] = str(trans_svg_path)

    if comparisons:
        c_buf = io.StringIO()
        c_w = csv.DictWriter(c_buf, fieldnames=list(comparisons[0].to_dict().keys()))
        c_w.writeheader()
        for c in comparisons:
            c_w.writerow(c.to_dict())
        comp_csv = out / "group_comparisons.csv"
        atomic_write_text(comp_csv, c_buf.getvalue(), encoding="utf-8")
        artifacts["group_comparisons_csv"] = str(comp_csv)

    html_report = render_keypoint_moseq_html_report(
        results,
        stats_rows=pooled_stats,
        dendrogram=dendrogram,
        transitions=transitions,
        comparisons=comparisons,
    )
    html_path = out / "keypoint_moseq_report.html"
    atomic_write_text(html_path, html_report, encoding="utf-8")
    artifacts["html_report"] = str(html_path)
    return artifacts


def load_external_kpms_results(
    project_or_results_path: str | Path,
    *,
    fps: float = 30.0,
) -> Tuple[MoSeqProjectResults, Optional[KeypointMoSeqConfig]]:
    """Import an existing Keypoint-MoSeq directory, ``results.h5``, or ``results/*.csv``."""
    target = Path(project_or_results_path).expanduser().resolve()
    search_dir = target if target.is_dir() else target.parent

    # Discover config.yml
    cfg: Optional[KeypointMoSeqConfig] = None
    for cand_dir in (search_dir, search_dir.parent):
        cfg_file = cand_dir / "config.yml"
        if cfg_file.is_file():
            cfg = KeypointMoSeqConfig.load_yaml(cfg_file)
            fps = float(cfg.fps or fps)
            break

    # Discover index.csv group metadata
    group_map: Dict[str, str] = {}
    video_map: Dict[str, str] = {}
    fps_map: Dict[str, float] = {}
    for cand_dir in (search_dir, search_dir.parent):
        idx_file = cand_dir / "index.csv"
        if idx_file.is_file():
            with idx_file.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    rname = str(row.get("name") or row.get("recording") or "").strip()
                    if not rname:
                        continue
                    group_val = str(row.get("group") or "default").strip() or "default"
                    safe_rname = sanitize_recording_stem(rname)
                    group_map[rname] = group_val
                    group_map.setdefault(safe_rname, group_val)
                    if row.get("video_path"):
                        v_val = str(row["video_path"]).strip()
                        video_map[rname] = v_val
                        video_map.setdefault(safe_rname, v_val)
                    if row.get("fps"):
                        try:
                            f_val = float(row["fps"])
                            fps_map[rname] = f_val
                            fps_map.setdefault(safe_rname, f_val)
                        except ValueError:
                            logger.debug(
                                "Ignoring non-numeric fps in index.csv for %s", rname
                            )
            break

    # Discover syllable_info.json if present
    syl_labels: Dict[int, SyllableLabelInfo] = {}
    info_file = search_dir / "syllable_info.json"
    if info_file.is_file():
        raw_info = json.loads(info_file.read_text(encoding="utf-8"))
        for k, v in (raw_info.get("syllables") or {}).items():
            if isinstance(v, Mapping):
                syl_labels[int(k)] = SyllableLabelInfo.from_dict(v)

    rec_map: Dict[str, MoSeqRecordingResult] = {}

    # Priority 1: HDF5 results.h5
    h5_file: Optional[Path] = None
    if target.is_file() and target.suffix.lower() in (".h5", ".hdf5"):
        h5_file = target
    elif (search_dir / "results.h5").is_file():
        h5_file = search_dir / "results.h5"

    def _compute_kinematics(
        cent_arr: np.ndarray,
        head_arr: np.ndarray,
        frames_arr: np.ndarray,
        rec_fps: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        t_n = int(head_arr.size)
        lin_v = np.zeros((t_n,), dtype=np.float64)
        ang_v = np.zeros((t_n,), dtype=np.float64)
        if t_n > 1:
            df = np.diff(frames_arr).astype(np.float64)
            valid_step = (df > 0.0) & (df <= 2.0)
            dt = np.where(valid_step, df / max(1.0, rec_fps), 1.0)
            disp = np.linalg.norm(np.diff(cent_arr, axis=0), axis=1)
            lin_v[1:] = np.where(valid_step, disp / dt, 0.0)
            lin_v[0] = lin_v[1]
            # Unwrap only within contiguous segments so gaps don't distort phase
            dhead = np.angle(np.exp(1j * np.diff(head_arr)))
            ang_v[1:] = np.where(valid_step, dhead / dt, 0.0)
            ang_v[0] = ang_v[1]
        return lin_v, ang_v

    if h5_file is not None:
        try:
            import h5py
        except ImportError as exc:
            raise ImportError(
                "Importing Keypoint-MoSeq HDF5 results.h5 requires optional 'h5py'. "
                "Alternatively import the 'results/' CSV folder."
            ) from exc

        with h5py.File(str(h5_file), "r") as hf:
            for h5_key in hf.keys():
                grp = hf[h5_key]
                if not hasattr(grp, "keys") or "syllable" not in grp:
                    logger.debug("Skipping non-recording HDF5 entry: %s", h5_key)
                    continue
                rec_name = str(grp.attrs.get("recording_name") or h5_key)
                syl_arr = np.asarray(grp["syllable"][:], dtype=np.int64).ravel()
                t_len = int(syl_arr.size)
                if t_len == 0:
                    logger.debug("Skipping empty HDF5 recording: %s", rec_name)
                    continue
                if "latent_state" in grp:
                    lat_raw = np.asarray(grp["latent_state"][:], dtype=np.float64)
                    if lat_raw.ndim == 1:
                        lat_raw = lat_raw[:, None]
                    if lat_raw.shape[0] != t_len:
                        t_len = min(t_len, int(lat_raw.shape[0]))
                    lat = np.nan_to_num(
                        lat_raw[:t_len], nan=0.0, posinf=0.0, neginf=0.0
                    )
                else:
                    lat = np.zeros((t_len, 2), dtype=np.float64)
                if "centroid" in grp:
                    cent_raw = np.asarray(grp["centroid"][:], dtype=np.float64)
                    if cent_raw.ndim == 1:
                        cent_raw = np.stack([cent_raw, np.zeros_like(cent_raw)], axis=1)
                    if cent_raw.shape[1] < 2:
                        cent_raw = np.pad(
                            cent_raw, ((0, 0), (0, 2 - cent_raw.shape[1]))
                        )
                    if cent_raw.shape[0] != t_len:
                        t_len = min(t_len, int(cent_raw.shape[0]))
                    cent = np.nan_to_num(
                        cent_raw[:t_len], nan=0.0, posinf=0.0, neginf=0.0
                    )
                else:
                    cent = np.zeros((t_len, 2), dtype=np.float64)
                if "heading" in grp:
                    head_raw = np.asarray(grp["heading"][:], dtype=np.float64).ravel()
                    if head_raw.shape[0] != t_len:
                        t_len = min(t_len, int(head_raw.shape[0]))
                    head = np.nan_to_num(
                        head_raw[:t_len], nan=0.0, posinf=0.0, neginf=0.0
                    )
                else:
                    head = np.zeros((t_len,), dtype=np.float64)
                syl_arr = syl_arr[:t_len]
                lat = lat[:t_len]
                cent = cent[:t_len]
                head = head[:t_len]
                frames_arr = np.arange(t_len, dtype=np.int64)
                rec_fps = fps_map.get(rec_name, fps_map.get(h5_key, float(fps or 30.0)))
                lin_v, ang_v = _compute_kinematics(cent, head, frames_arr, rec_fps)
                rec_map[rec_name] = MoSeqRecordingResult(
                    name=rec_name,
                    group=group_map.get(rec_name, group_map.get(h5_key, "default")),
                    fps=rec_fps,
                    frames=frames_arr,
                    syllable=syl_arr,
                    latent_state=lat,
                    centroid=cent,
                    heading=head,
                    linear_velocity=lin_v,
                    angular_velocity=ang_v,
                    video_path=video_map.get(rec_name, video_map.get(h5_key)),
                )

    # Priority 2: CSV results/ directory or single recording CSV
    if not rec_map:
        csv_files: List[Path] = []
        if target.is_file() and target.suffix.lower() == ".csv":
            csv_files = [target]
        elif (search_dir / "results").is_dir():
            csv_files = sorted((search_dir / "results").glob("*.csv"))
        else:
            csv_files = sorted(
                p
                for p in search_dir.glob("*.csv")
                if p.name
                not in (
                    "index.csv",
                    "moseq_df.csv",
                    "stats_df.csv",
                    "group_comparisons.csv",
                )
            )

        def _safe_float(val: Any) -> float:
            try:
                f = float(val)
                return f if math.isfinite(f) else 0.0
            except (TypeError, ValueError):
                return 0.0

        for csv_p in csv_files:
            with csv_p.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                rows = list(reader)
            if not rows or "syllable" not in rows[0]:
                continue
            rname = csv_p.stem
            t_len = len(rows)
            lat_cols = [c for c in rows[0].keys() if c and c.startswith("latent_state")]
            has_z = ("centroid_z" in rows[0]) or ("centroid z" in rows[0])
            frames = np.asarray(
                [int(_safe_float(r.get("frame", i))) for i, r in enumerate(rows)],
                dtype=np.int64,
            )
            syls = np.asarray(
                [int(_safe_float(r.get("syllable", 0))) for r in rows], dtype=np.int64
            )
            if has_z:
                cent = np.asarray(
                    [
                        [
                            _safe_float(r.get("centroid_x", r.get("centroid x", 0.0))),
                            _safe_float(r.get("centroid_y", r.get("centroid y", 0.0))),
                            _safe_float(r.get("centroid_z", r.get("centroid z", 0.0))),
                        ]
                        for r in rows
                    ],
                    dtype=np.float64,
                )
            else:
                cent = np.asarray(
                    [
                        [
                            _safe_float(r.get("centroid_x", r.get("centroid x", 0.0))),
                            _safe_float(r.get("centroid_y", r.get("centroid y", 0.0))),
                        ]
                        for r in rows
                    ],
                    dtype=np.float64,
                )
            head = np.asarray(
                [_safe_float(r.get("heading", 0.0)) for r in rows], dtype=np.float64
            )
            lat = (
                np.asarray(
                    [[_safe_float(r.get(c, 0.0)) for c in lat_cols] for r in rows],
                    dtype=np.float64,
                )
                if lat_cols
                else np.zeros((t_len, 2), dtype=np.float64)
            )
            rec_fps = fps_map.get(rname, float(fps or 30.0))
            lin_v, ang_v = _compute_kinematics(cent, head, frames, rec_fps)
            rec_map[rname] = MoSeqRecordingResult(
                name=rname,
                group=group_map.get(rname, "default"),
                fps=rec_fps,
                frames=frames,
                syllable=syls,
                latent_state=lat,
                centroid=cent,
                heading=head,
                linear_velocity=lin_v,
                angular_velocity=ang_v,
                video_path=video_map.get(rname),
            )

    if not rec_map:
        raise ValueError(
            f"No Keypoint-MoSeq results (.h5 or results/*.csv) found in {project_or_results_path}"
        )

    bps = cfg.resolved_use_bodyparts() if cfg is not None else ()
    skel = cfg.skeleton if cfg is not None else ()
    res = MoSeqProjectResults(
        bodyparts=bps,
        skeleton=skel,
        recordings=rec_map,
        syllable_labels=syl_labels,
        fps=float(fps or 30.0),
        model_name=search_dir.name,
        engine="external_kpms",
    )
    return res, cfg
