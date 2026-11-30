"""Pose Label Quality Control (QC) detector suite.

Inspects pose annotations (or predictions) from any Annolid-supported source
(LabelMe directory / AnnotationStore, SLEAP ``.slp`` / ``.analysis.h5``,
DeepLabCut CSV/H5, COCO keypoints JSON, or Annolid tracking CSV) to surface
common manual labeling and prediction mistakes before training:

1. **Left / right swapped** (``lr_flip``): spine-relative local-tangent
   chirality test over bilateral symmetry pairs (handles curled/curved poses).
2. **Mixed animal parts / chimera** (``chimera``): instances whose skeleton
   splits across an anomalously stretched bridge bone spanning two animals.
3. **Duplicate or split instance** (``duplicate_split``): overlapping duplicate
   instances or complementary partial instances belonging to one animal.
4. **Stretched or collapsed bone** (``bone_outlier``): robust median/MAD bone
   length outliers relative to the dataset's anatomy.
5. **Unusually large or small animal** (``pose_extent``): robust median/MAD
   instance bounding-extent outliers.
6. **Out-of-order keypoint chain** (``chain_order``): sharp turning-angle
   reversals or self-intersections along ordered chains (e.g., spine or tail).
7. **Negative frame conflict** (``negative_conflict``): frames explicitly
   marked ``negative_frame=True`` that still contain non-zone shapes.

Design invariants:
- Pure Python + NumPy only (lean ``annolid[gui]`` safe).
- Occluded keypoints (``visibility == OCCLUDED``) are excluded from geometric
  checks by default so imprecise occluded coordinates do not trigger false
  positives while visibility counts are preserved.
- Manual user instances are checked by default (``user_instances_only=True``),
  with opt-in inspection of predicted instances.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
import csv
from dataclasses import dataclass, field
import io
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from annolid.annotation.keypoint_visibility import KeypointVisibility
from annolid.annotation.negative_frames import discover_negative_frame_indices
from annolid.annotation.pose_interop.model import (
    PoseDataset,
    PoseFrame,
    PoseInstance,
)
from annolid.annotation.pose_schema import PoseSchema, find_pose_schema_in_dir
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

__all__ = [
    "ISSUE_LABELS",
    "DETECTOR_HELP",
    "PoseLabelQCConfig",
    "PoseLabelQCFlag",
    "PoseLabelQCReport",
    "run_pose_label_qc",
    "format_pose_label_qc_table",
    "write_pose_label_qc_report",
]

ISSUE_LABELS: Dict[str, str] = {
    "lr_flip": "Left / right swapped",
    "chimera": "Mixed animal parts (chimera)",
    "duplicate_split": "Duplicate or split instance",
    "bone_outlier": "Stretched or collapsed bone",
    "pose_extent": "Unusually large or small animal",
    "chain_order": "Out-of-order keypoint chain",
    "negative_conflict": "Negative frame still has shapes",
}

DETECTOR_HELP: Dict[str, str] = {
    "lr_flip": (
        "Checks bilateral left/right pairs against the local midline tangent "
        "so curled animals are not falsely flagged."
    ),
    "chimera": (
        "Flags an instance whose skeleton splits across an anomalously long "
        "bridge bone, indicating keypoints were mixed across two animals."
    ),
    "duplicate_split": (
        "Flags two instances on the same frame that heavily overlap (duplicate) "
        "or form complementary halves of the same animal (split instance)."
    ),
    "bone_outlier": (
        "Flags skeleton bones whose length deviates strongly from the dataset "
        "median length (robust MAD + ratio bounds)."
    ),
    "pose_extent": (
        "Flags instances whose overall spatial span is much smaller or larger "
        "than the dataset median animal size."
    ),
    "chain_order": (
        "Flags sharp >135 deg reversals or self-intersections along ordered "
        "anatomical chains such as spine or tail keypoints."
    ),
    "negative_conflict": (
        "Flags frames marked as Negative (Background) frames that still contain "
        "non-zone annotation shapes."
    ),
}

_ANTERIOR_HINTS: Tuple[str, ...] = (
    "nose",
    "snout",
    "beak",
    "mouth",
    "head",
    "forehead",
    "crown",
    "neck",
    "thorax",
    "shoulder",
    "upper_back",
    "mid_back",
    "center_back",
    "back",
    "spine",
    "centroid",
    "body",
    "abdomen",
    "pelvis",
    "rump",
    "root_tail",
    "tail_base",
    "tail_root",
    "tail_mid",
    "tail_middle",
    "mid_tail",
    "tail_tip",
    "tip_tail",
)


@dataclass(frozen=True)
class PoseLabelQCConfig:
    """Configuration for pose label quality-control checks."""

    user_instances_only: bool = True
    exclude_occluded_geometry: bool = True

    detect_lr_flip: bool = True
    lr_flip_min_fraction: float = 0.6
    lr_flip_min_cross: float = 0.15

    detect_chimera: bool = True
    chimera_bridge_ratio: float = 2.6
    chimera_min_bridge_px: float = 20.0

    detect_duplicate_split: bool = True
    duplicate_score_threshold: float = 0.55

    detect_bone_outliers: bool = True
    bone_mad_threshold: float = 4.0
    bone_ratio_bounds: Tuple[float, float] = (0.35, 2.2)

    detect_pose_extent: bool = True
    extent_mad_threshold: float = 4.0
    extent_ratio_bounds: Tuple[float, float] = (0.45, 2.1)

    detect_chain_order: bool = False
    ordered_chains: Tuple[Tuple[str, ...], ...] = ()
    chain_turn_angle_deg: float = 135.0

    detect_negative_conflicts: bool = True


@dataclass(frozen=True)
class PoseLabelQCFlag:
    """A single flagged quality-control issue on a frame / instance."""

    frame_index: int
    instance_name: str
    issue_type: str
    issue_label: str
    score: float
    details: str
    keypoints: Tuple[str, ...] = ()
    related_instance: Optional[str] = None
    image_path: Optional[str] = None
    video_index: int = 0

    @property
    def review_key(self) -> Tuple[int, str, str, str, int]:
        """Stable identity key used to persist 'Reviewed' state across filters."""
        return (
            int(self.frame_index),
            str(self.instance_name),
            str(self.issue_type),
            str(self.related_instance or ""),
            int(self.video_index),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_index": int(self.frame_index),
            "video_index": int(self.video_index),
            "instance_name": self.instance_name,
            "issue_type": self.issue_type,
            "issue_label": self.issue_label,
            "score": round(float(self.score), 4),
            "details": self.details,
            "keypoints": list(self.keypoints),
            "related_instance": self.related_instance,
            "image_path": self.image_path,
        }


@dataclass(frozen=True)
class PoseLabelQCReport:
    """Complete result of a pose label quality-control scan."""

    source: str
    frames_scanned: int
    instances_scanned: int
    skipped_predicted_instances: int
    occluded_keypoints_excluded: int
    keypoints: Tuple[str, ...]
    edges: Tuple[Tuple[str, str], ...]
    symmetry_pairs: Tuple[Tuple[str, str], ...]
    ordered_chains: Tuple[Tuple[str, ...], ...]
    flags: Tuple[PoseLabelQCFlag, ...] = ()
    issue_counts: Dict[str, int] = field(default_factory=dict)
    warnings: Tuple[str, ...] = ()

    @property
    def flagged_frames(self) -> List[int]:
        return sorted({int(flag.frame_index) for flag in self.flags})

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "frames_scanned": int(self.frames_scanned),
            "instances_scanned": int(self.instances_scanned),
            "skipped_predicted_instances": int(self.skipped_predicted_instances),
            "occluded_keypoints_excluded": int(self.occluded_keypoints_excluded),
            "keypoints": list(self.keypoints),
            "edges": [[a, b] for a, b in self.edges],
            "symmetry_pairs": [[a, b] for a, b in self.symmetry_pairs],
            "ordered_chains": [list(chain) for chain in self.ordered_chains],
            "issue_counts": {k: int(v) for k, v in self.issue_counts.items()},
            "flagged_frame_count": len(self.flagged_frames),
            "flagged_frames": self.flagged_frames,
            "warnings": list(self.warnings),
            "flags": [flag.to_dict() for flag in self.flags],
        }


def _usable_points(
    inst: PoseInstance,
    *,
    exclude_occluded: bool,
) -> Tuple[Dict[str, Tuple[float, float]], int]:
    """Return ``({kp: (x, y)}, occluded_excluded_count)`` for one instance."""
    pts: Dict[str, Tuple[float, float]] = {}
    occluded_excluded = 0
    for kp_name, pt in inst.keypoints.items():
        if pt is None or not pt.is_valid:
            continue
        vis = int(pt.visibility)
        if vis <= int(KeypointVisibility.MISSING):
            continue
        if exclude_occluded and vis == int(KeypointVisibility.OCCLUDED):
            occluded_excluded += 1
            continue
        pts[str(kp_name)] = (float(pt.x), float(pt.y))
    return pts, occluded_excluded


def _robust_median_mad(values: Sequence[float]) -> Tuple[float, float]:
    """Return ``(median, scaled_mad)`` for a non-empty sequence of finite floats."""
    arr = np.asarray(values, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med))) * 1.4826
    return med, mad


def _edge_key(a: str, b: str) -> Tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _anterior_rank(kp_name: str) -> Tuple[int, str]:
    low = str(kp_name or "").strip().lower()
    for idx, token in enumerate(_ANTERIOR_HINTS):
        if low == token or token in low:
            return (idx, low)
    return (len(_ANTERIOR_HINTS), low)


def _infer_midline_order(
    keypoints: Sequence[str],
    edges: Sequence[Tuple[str, str]],
    symmetry_pairs: Sequence[Tuple[str, str]],
) -> List[str]:
    """Return midline (non-symmetric) keypoints ordered anterior-to-posterior."""
    sym_nodes: Set[str] = set()
    for left, right in symmetry_pairs:
        sym_nodes.add(left)
        sym_nodes.add(right)
    midline = [kp for kp in keypoints if kp not in sym_nodes]
    if len(midline) <= 1:
        return midline

    mid_set = set(midline)
    adj: Dict[str, List[str]] = defaultdict(list)
    for a, b in edges:
        if a in mid_set and b in mid_set and a != b:
            adj[a].append(b)
            adj[b].append(a)

    # Try longest simple path in the midline subgraph (typically spine -> tail).
    best_path: List[str] = []

    def _dfs(node: str, visited: Set[str], path: List[str]) -> None:
        nonlocal best_path
        if len(path) > len(best_path):
            best_path = list(path)
        for nxt in adj.get(node, ()):
            if nxt not in visited:
                visited.add(nxt)
                path.append(nxt)
                _dfs(nxt, visited, path)
                path.pop()
                visited.remove(nxt)

    # Only run DFS when midline graph is reasonably small; otherwise BFS tree diameter.
    if len(midline) <= 20 and adj:
        starts = [n for n in midline if len(adj.get(n, ())) <= 1] or list(midline)
        for start in starts:
            _dfs(start, {start}, [start])

    if len(best_path) >= 2:
        # Orient path so anterior-most node comes first.
        if _anterior_rank(best_path[0]) > _anterior_rank(best_path[-1]):
            best_path.reverse()
        # Append any disconnected midline nodes by anatomical rank.
        rest = sorted(
            (n for n in midline if n not in set(best_path)),
            key=_anterior_rank,
        )
        return best_path + rest

    return sorted(midline, key=_anterior_rank)


def _normalize_chains(
    ordered_chains: Sequence[Sequence[str]],
    *,
    midline_order: Sequence[str],
    edges: Sequence[Tuple[str, str]],
    auto_infer: bool,
) -> Tuple[Tuple[str, ...], ...]:
    cleaned: List[Tuple[str, ...]] = []
    for chain in ordered_chains:
        nodes = tuple(str(n).strip() for n in chain if str(n).strip())
        if len(nodes) >= 3:
            cleaned.append(nodes)
    if cleaned:
        return tuple(cleaned)
    if not auto_infer:
        return ()

    # Auto-infer contiguous midline chain of length >= 3 along edges.
    if len(midline_order) >= 3:
        edge_set = {_edge_key(a, b) for a, b in edges}
        contiguous: List[str] = [midline_order[0]]
        for node in midline_order[1:]:
            if _edge_key(contiguous[-1], node) in edge_set:
                contiguous.append(node)
            else:
                if len(contiguous) >= 3:
                    cleaned.append(tuple(contiguous))
                contiguous = [node]
        if len(contiguous) >= 3:
            cleaned.append(tuple(contiguous))
        if not cleaned:
            cleaned.append(tuple(midline_order))
    return tuple(cleaned)


def _segment_point_distance_sq(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> float:
    dx = bx - ax
    dy = by - ay
    len2 = dx * dx + dy * dy
    if len2 <= 1e-12:
        return (px - ax) ** 2 + (py - ay) ** 2
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / len2))
    qx = ax + t * dx
    qy = ay + t * dy
    return (px - qx) ** 2 + (py - qy) ** 2


def _local_midline_tangent(
    mid_x: float,
    mid_y: float,
    pts: Mapping[str, Tuple[float, float]],
    midline_order: Sequence[str],
    pair_midpoints: Sequence[Tuple[float, float]],
) -> Optional[Tuple[float, float]]:
    """Return unit tangent pointing anterior->posterior near ``(mid_x, mid_y)``."""
    present_mid = [pts[kp] for kp in midline_order if kp in pts]
    if len(present_mid) >= 2:
        best_d2 = float("inf")
        best_vec: Optional[Tuple[float, float]] = None
        for idx in range(len(present_mid) - 1):
            ax, ay = present_mid[idx]
            bx, by = present_mid[idx + 1]
            vx = bx - ax
            vy = by - ay
            norm = math.hypot(vx, vy)
            if norm < 1e-3:
                continue
            d2 = _segment_point_distance_sq(mid_x, mid_y, ax, ay, bx, by)
            if d2 < best_d2:
                best_d2 = d2
                best_vec = (vx / norm, vy / norm)
        if best_vec is not None:
            return best_vec

    # Fallback when fewer than 2 midline nodes are visible: use first->last pair midpoints.
    if len(pair_midpoints) >= 2:
        ax, ay = pair_midpoints[0]
        bx, by = pair_midpoints[-1]
        vx = bx - ax
        vy = by - ay
        norm = math.hypot(vx, vy)
        if norm >= 1e-3:
            return (vx / norm, vy / norm)
    return None


def _bbox_for_points(
    pts: Mapping[str, Tuple[float, float]],
    *,
    pad: float = 0.0,
) -> Optional[Tuple[float, float, float, float]]:
    if not pts:
        return None
    xs = [p[0] for p in pts.values()]
    ys = [p[1] for p in pts.values()]
    return (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)


def _bbox_iou(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-12 else 0.0


def _segments_intersect(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    q1: Tuple[float, float],
    q2: Tuple[float, float],
) -> bool:
    """Return True when closed segments p1-p2 and q1-q2 strictly cross."""

    def _orient(
        a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]
    ) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    o1 = _orient(p1, p2, q1)
    o2 = _orient(p1, p2, q2)
    o3 = _orient(q1, q2, p1)
    o4 = _orient(q1, q2, p2)
    eps = 1e-6
    return ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and (
        (o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)
    )


def _instance_extent(pts: Mapping[str, Tuple[float, float]]) -> Optional[float]:
    if len(pts) < 3:
        return None
    xs = [p[0] for p in pts.values()]
    ys = [p[1] for p in pts.values()]
    return float(math.hypot(max(xs) - min(xs), max(ys) - min(ys)))


def _connected_components(
    nodes: Iterable[str],
    edges: Iterable[Tuple[str, str]],
) -> List[Set[str]]:
    node_set = set(nodes)
    adj: Dict[str, Set[str]] = {n: set() for n in node_set}
    for a, b in edges:
        if a in node_set and b in node_set and a != b:
            adj[a].add(b)
            adj[b].add(a)
    visited: Set[str] = set()
    comps: List[Set[str]] = []
    for node in node_set:
        if node in visited:
            continue
        comp: Set[str] = set()
        queue: deque[str] = deque([node])
        visited.add(node)
        while queue:
            cur = queue.popleft()
            comp.add(cur)
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        comps.append(comp)
    return comps


def run_pose_label_qc(
    source: str | Path | PoseDataset,
    *,
    source_format: str = "auto",
    pose_schema: Optional[PoseSchema | str | Path] = None,
    config: Optional[PoseLabelQCConfig] = None,
) -> PoseLabelQCReport:
    """Run pose label quality-control checks and return a structured report."""
    cfg = config or PoseLabelQCConfig()
    warnings: List[str] = []

    if isinstance(source, PoseDataset):
        dataset = source
        source_label = "<PoseDataset>"
        source_path: Optional[Path] = None
    else:
        from annolid.annotation.pose_interop.converters import read_pose_dataset

        source_path = Path(source).expanduser().resolve()
        source_label = str(source_path)
        dataset = read_pose_dataset(
            source_path,
            source_format=source_format,
            pose_schema=pose_schema,
        )

    if isinstance(pose_schema, PoseSchema):
        schema = pose_schema
    elif pose_schema is not None:
        schema = PoseSchema.load(pose_schema)
    elif source_path is not None:
        found = find_pose_schema_in_dir(source_path, search_parent=True)
        schema = (
            PoseSchema.load(found)
            if found is not None
            else dataset.to_pose_schema(preset="auto")
        )
    else:
        schema = dataset.to_pose_schema(preset="auto")

    keypoints = tuple(schema.keypoints or dataset.resolved_keypoints())
    edges = tuple(schema.base_edges() or dataset.edges)
    symmetry_pairs = tuple(
        schema.symmetry_pairs
        or dataset.symmetry_pairs
        or PoseSchema.infer_symmetry_pairs(keypoints)
    )
    midline_order = _infer_midline_order(keypoints, edges, symmetry_pairs)
    ordered_chains = _normalize_chains(
        cfg.ordered_chains,
        midline_order=midline_order,
        edges=edges,
        auto_infer=bool(cfg.detect_chain_order),
    )

    # Collect per-frame usable instances after user/predicted filtering.
    @dataclass
    class _Obs:
        frame: PoseFrame
        inst: PoseInstance
        inst_name: str
        pts: Dict[str, Tuple[float, float]]

    observations: List[_Obs] = []
    by_frame: Dict[Tuple[int, int], List[_Obs]] = defaultdict(list)
    skipped_predicted = 0
    occluded_excluded_total = 0

    for frame in dataset.frames:
        vid_idx = int(getattr(frame, "video_index", 0) or 0)
        for idx, inst in enumerate(frame.instances):
            if cfg.user_instances_only and bool(inst.is_predicted):
                skipped_predicted += 1
                continue
            pts, occ_count = _usable_points(
                inst, exclude_occluded=bool(cfg.exclude_occluded_geometry)
            )
            occluded_excluded_total += occ_count
            if not pts:
                continue
            inst_name = str(inst.instance_name or f"instance_{idx}")
            obs = _Obs(frame=frame, inst=inst, inst_name=inst_name, pts=pts)
            observations.append(obs)
            by_frame[(vid_idx, int(frame.frame_index))].append(obs)

    if cfg.user_instances_only and skipped_predicted > 0 and not observations:
        warnings.append(
            f"All {skipped_predicted} instance(s) are marked as predicted; "
            "disable 'user_instances_only' to run QC on predictions."
        )

    # Precompute dataset-level bone length & pose extent statistics.
    edge_lengths: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    all_bone_lengths: List[float] = []
    extents: List[float] = []
    obs_extents: Dict[int, float] = {}

    for obs_idx, obs in enumerate(observations):
        for a, b in edges:
            pa = obs.pts.get(a)
            pb = obs.pts.get(b)
            if pa is None or pb is None:
                continue
            dist = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
            edge_lengths[_edge_key(a, b)].append(dist)
            all_bone_lengths.append(dist)
        ext = _instance_extent(obs.pts)
        if ext is not None and ext > 1e-6:
            extents.append(ext)
            obs_extents[obs_idx] = ext

    edge_stats: Dict[Tuple[str, str], Tuple[float, float]] = {}
    edge_log_stats: Dict[Tuple[str, str], Tuple[float, float]] = {}
    for ek, vals in edge_lengths.items():
        if len(vals) >= 3:
            edge_stats[ek] = _robust_median_mad(vals)
            edge_log_stats[ek] = _robust_median_mad(
                [math.log(max(float(v), 1e-3)) for v in vals]
            )
    global_bone_med = float(np.median(all_bone_lengths)) if all_bone_lengths else 0.0
    extent_stats = _robust_median_mad(extents) if len(extents) >= 3 else None
    extent_log_stats = (
        _robust_median_mad([math.log(max(float(v), 1e-3)) for v in extents])
        if len(extents) >= 3
        else None
    )

    flags: List[PoseLabelQCFlag] = []

    # ------------------------------------------------------------------
    # 1. Left / right swapped (spine-relative local tangent chirality)
    # ------------------------------------------------------------------
    if cfg.detect_lr_flip and symmetry_pairs and observations:
        # Order symmetry pairs anterior->posterior by midpoint rank for fallback axis.
        ordered_sym_pairs = sorted(
            symmetry_pairs,
            key=lambda pair: (_anterior_rank(pair[0]), _anterior_rank(pair[1])),
        )
        per_obs_crosses: List[Dict[Tuple[str, str], float]] = []
        pair_sign_votes: Dict[Tuple[str, str], List[float]] = defaultdict(list)

        for obs in observations:
            pair_mids: List[Tuple[float, float]] = []
            for left_kp, right_kp in ordered_sym_pairs:
                pl = obs.pts.get(left_kp)
                pr = obs.pts.get(right_kp)
                if pl is not None and pr is not None:
                    pair_mids.append((0.5 * (pl[0] + pr[0]), 0.5 * (pl[1] + pr[1])))

            obs_cross: Dict[Tuple[str, str], float] = {}
            for pair in ordered_sym_pairs:
                left_kp, right_kp = pair
                pl = obs.pts.get(left_kp)
                pr = obs.pts.get(right_kp)
                if pl is None or pr is None:
                    continue
                lr_x = pr[0] - pl[0]
                lr_y = pr[1] - pl[1]
                lr_len = math.hypot(lr_x, lr_y)
                if lr_len < 1e-3:
                    continue
                mid_x = 0.5 * (pl[0] + pr[0])
                mid_y = 0.5 * (pl[1] + pr[1])
                tangent = _local_midline_tangent(
                    mid_x, mid_y, obs.pts, midline_order, pair_mids
                )
                if tangent is None:
                    continue
                cross_norm = (tangent[0] * lr_y - tangent[1] * lr_x) / lr_len
                if abs(cross_norm) < float(cfg.lr_flip_min_cross):
                    continue
                obs_cross[pair] = cross_norm
                pair_sign_votes[pair].append(1.0 if cross_norm >= 0.0 else -1.0)
            per_obs_crosses.append(obs_cross)

        # Determine dataset consensus sign per pair (requiring >= 3 votes or global consensus).
        global_votes = [v for votes in pair_sign_votes.values() for v in votes]
        global_sign = (
            (1.0 if sum(global_votes) >= 0.0 else -1.0)
            if len(global_votes) >= 3
            else 0.0
        )
        pair_consensus: Dict[Tuple[str, str], float] = {}
        for pair, votes in pair_sign_votes.items():
            if len(votes) >= 3:
                total = sum(votes)
                if abs(total) > 0.0:
                    pair_consensus[pair] = 1.0 if total > 0.0 else -1.0
            elif global_sign != 0.0:
                pair_consensus[pair] = global_sign

        for obs, obs_cross in zip(observations, per_obs_crosses):
            evaluated: List[Tuple[Tuple[str, str], float, bool]] = []
            for pair, val in obs_cross.items():
                expected = pair_consensus.get(pair)
                if expected is None:
                    continue
                flipped = (val * expected) < 0.0
                evaluated.append((pair, val, flipped))
            if not evaluated:
                continue
            flipped_items = [item for item in evaluated if item[2]]
            frac = float(len(flipped_items)) / float(len(evaluated))
            if frac >= float(cfg.lr_flip_min_fraction):
                mean_strength = float(np.mean([abs(item[1]) for item in flipped_items]))
                score = round(frac * min(1.0, mean_strength / 0.5) * 10.0, 4)
                pair_desc = ", ".join(
                    f"{left_kp}<->{right_kp}"
                    for (left_kp, right_kp), _, _ in flipped_items
                )
                kps = tuple(kp for pair, _, _ in flipped_items for kp in pair)
                flags.append(
                    PoseLabelQCFlag(
                        frame_index=int(obs.frame.frame_index),
                        instance_name=obs.inst_name,
                        issue_type="lr_flip",
                        issue_label=ISSUE_LABELS["lr_flip"],
                        score=score,
                        details=(
                            f"{len(flipped_items)}/{len(evaluated)} bilateral pair(s) "
                            f"inverted relative to spine ({pair_desc})."
                        ),
                        keypoints=kps,
                        image_path=obs.frame.image_path or None,
                        video_index=int(getattr(obs.frame, "video_index", 0) or 0),
                    )
                )

    # ------------------------------------------------------------------
    # 2. Mixed animal parts (chimera)
    # ------------------------------------------------------------------
    chimera_flagged: Set[Tuple[int, int, str]] = set()
    if cfg.detect_chimera and edges and observations:
        for obs in observations:
            obs_vid = int(getattr(obs.frame, "video_index", 0) or 0)
            present_edges: List[Tuple[str, str, float, float]] = []
            for a, b in edges:
                pa = obs.pts.get(a)
                pb = obs.pts.get(b)
                if pa is None or pb is None:
                    continue
                dist = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
                ek = _edge_key(a, b)
                ref = edge_stats[ek][0] if ek in edge_stats else global_bone_med
                if ref > 1e-3:
                    present_edges.append((a, b, dist, dist / ref))
            if len(present_edges) < 2:
                continue

            normal_edges: List[Tuple[str, str]] = []
            bridge_edges: List[Tuple[str, str, float, float]] = []
            for a, b, dist, ratio in present_edges:
                if ratio >= float(cfg.chimera_bridge_ratio) and dist >= float(
                    cfg.chimera_min_bridge_px
                ):
                    bridge_edges.append((a, b, dist, ratio))
                else:
                    normal_edges.append((a, b))

            if not bridge_edges:
                continue

            # Only consider nodes participating in the instance's present skeleton edges.
            edge_nodes = {n for a, b, _, _ in present_edges for n in (a, b)}
            comps_full = _connected_components(
                edge_nodes, [(a, b) for a, b, _, _ in present_edges]
            )
            comps_cut = _connected_components(edge_nodes, normal_edges)
            if len(comps_cut) <= len(comps_full):
                continue

            # Require >= 2 multi-keypoint clusters (true split across two animals),
            # OR a detached node that lies close to another instance on the same frame.
            multi_node_comps = [c for c in comps_cut if len(c) >= 2]
            other_obs = [
                o
                for o in by_frame.get((obs_vid, int(obs.frame.frame_index)), ())
                if o is not obs
            ]
            near_other = False
            if len(multi_node_comps) < 2 and other_obs:
                largest = max(comps_cut, key=len)
                largest_xy = np.asarray([obs.pts[n] for n in largest], dtype=np.float64)
                largest_centroid = largest_xy.mean(axis=0)
                for comp in comps_cut:
                    if comp is largest:
                        continue
                    c_xy = np.asarray([obs.pts[n] for n in comp], dtype=np.float64)
                    c_center = c_xy.mean(axis=0)
                    own_dist = float(np.linalg.norm(c_center - largest_centroid))
                    for other in other_obs:
                        other_xy = np.asarray(
                            list(other.pts.values()), dtype=np.float64
                        )
                        if other_xy.size == 0:
                            continue
                        other_dist = float(
                            np.min(np.linalg.norm(other_xy - c_center, axis=1))
                        )
                        if other_dist < 0.65 * own_dist:
                            near_other = True
                            break
                    if near_other:
                        break

            if len(multi_node_comps) >= 2 or near_other:
                worst = max(bridge_edges, key=lambda item: item[3])
                chimera_flagged.add(
                    (obs_vid, int(obs.frame.frame_index), obs.inst_name)
                )
                flags.append(
                    PoseLabelQCFlag(
                        frame_index=int(obs.frame.frame_index),
                        instance_name=obs.inst_name,
                        issue_type="chimera",
                        issue_label=ISSUE_LABELS["chimera"],
                        score=round(float(worst[3]), 4),
                        details=(
                            f"Skeleton splits into {len(comps_cut)} spatial groups across "
                            f"stretched bridge {worst[0]}–{worst[1]} "
                            f"({worst[2]:.1f}px, {worst[3]:.1f}x median)."
                        ),
                        keypoints=(worst[0], worst[1]),
                        image_path=obs.frame.image_path or None,
                        video_index=obs_vid,
                    )
                )

    # ------------------------------------------------------------------
    # 3. Duplicate or split instance (frame-level pairwise)
    # ------------------------------------------------------------------
    if cfg.detect_duplicate_split and observations:
        med_scale = (
            extent_stats[0]
            if extent_stats is not None and extent_stats[0] > 10.0
            else max(global_bone_med * 2.0, 40.0)
        )
        pad = max(6.0, 0.06 * med_scale)
        total_kp = max(1, len(keypoints))

        for (vid_idx, frame_idx), frame_obs in sorted(by_frame.items()):
            if len(frame_obs) < 2:
                continue
            for i in range(len(frame_obs)):
                for j in range(i + 1, len(frame_obs)):
                    oa = frame_obs[i]
                    ob = frame_obs[j]
                    keys_a = set(oa.pts.keys())
                    keys_b = set(ob.pts.keys())
                    shared = keys_a & keys_b
                    union = keys_a | keys_b

                    box_a = _bbox_for_points(oa.pts, pad=pad)
                    box_b = _bbox_for_points(ob.pts, pad=pad)
                    iou = (
                        _bbox_iou(box_a, box_b)
                        if (box_a is not None and box_b is not None)
                        else 0.0
                    )

                    # Case A: Duplicate overlapping instances sharing keypoints.
                    dup_score = 0.0
                    dup_detail = ""
                    if len(shared) >= 2:
                        dists = [
                            math.hypot(
                                oa.pts[k][0] - ob.pts[k][0],
                                oa.pts[k][1] - ob.pts[k][1],
                            )
                            for k in shared
                        ]
                        mean_d = float(np.mean(dists))
                        rel_d = mean_d / max(med_scale, 1.0)
                        shared_frac = float(len(shared)) / float(
                            max(1, min(len(keys_a), len(keys_b)))
                        )
                        if rel_d <= 0.25 and shared_frac >= 0.5:
                            prox = max(0.0, 1.0 - rel_d / 0.25)
                            dup_score = 0.5 * prox + 0.35 * shared_frac + 0.15 * iou
                            dup_detail = (
                                f"Overlaps {ob.inst_name} ({len(shared)} shared keypoints, "
                                f"mean offset {mean_d:.1f}px, box IoU {iou:.2f})."
                            )

                    # Case B: Complementary partial split of a single animal.
                    split_score = 0.0
                    split_detail = ""
                    if (
                        len(shared) <= 1
                        and len(union) > max(len(keys_a), len(keys_b))
                        and len(keys_a) < 0.85 * total_kp
                        and len(keys_b) < 0.85 * total_kp
                    ):
                        matched_cross_bones = 0
                        best_cross_fit = 0.0
                        for a, b in edges:
                            ek = _edge_key(a, b)
                            ref = (
                                edge_stats[ek][0]
                                if ek in edge_stats
                                else global_bone_med
                            )
                            if ref <= 1e-3:
                                continue
                            pair_pts = None
                            if (
                                a in keys_a
                                and b in keys_b
                                and a not in keys_b
                                and b not in keys_a
                            ):
                                pair_pts = (oa.pts[a], ob.pts[b])
                            elif (
                                b in keys_a
                                and a in keys_b
                                and b not in keys_b
                                and a not in keys_a
                            ):
                                pair_pts = (oa.pts[b], ob.pts[a])
                            if pair_pts is None:
                                continue
                            cdist = math.hypot(
                                pair_pts[1][0] - pair_pts[0][0],
                                pair_pts[1][1] - pair_pts[0][1],
                            )
                            ratio = cdist / ref
                            if 0.25 <= ratio <= 1.6:
                                matched_cross_bones += 1
                                fit = max(0.0, 1.0 - abs(ratio - 1.0) / 0.9)
                                best_cross_fit = max(best_cross_fit, fit)

                        if matched_cross_bones >= 1 or iou >= 0.25:
                            comp_bonus = 1.0 - (
                                float(len(shared)) / float(max(1, len(union)))
                            )
                            bone_term = (
                                0.55 + 0.25 * best_cross_fit
                                if matched_cross_bones >= 1
                                else 0.0
                            )
                            split_score = min(
                                1.0,
                                max(
                                    bone_term + 0.2 * min(1.0, iou * 2.0),
                                    0.45 * comp_bonus + 0.55 * iou,
                                ),
                            )
                            split_detail = (
                                f"Partial instance complementary to {ob.inst_name} "
                                f"({len(keys_a)}+{len(keys_b)} keypoints, "
                                f"{matched_cross_bones} bridging bone(s), box IoU {iou:.2f})."
                            )

                    best_score = max(dup_score, split_score)
                    if best_score >= float(cfg.duplicate_score_threshold):
                        detail = (
                            dup_detail if dup_score >= split_score else split_detail
                        )
                        flags.append(
                            PoseLabelQCFlag(
                                frame_index=int(frame_idx),
                                instance_name=oa.inst_name,
                                issue_type="duplicate_split",
                                issue_label=ISSUE_LABELS["duplicate_split"],
                                score=round(float(best_score * 10.0), 4),
                                details=detail,
                                keypoints=tuple(sorted(shared))
                                if dup_score >= split_score
                                else (),
                                related_instance=ob.inst_name,
                                image_path=oa.frame.image_path or None,
                                video_index=int(vid_idx),
                            )
                        )

    # ------------------------------------------------------------------
    # 4. Stretched or collapsed bone (robust median / MAD + ratio bounds)
    # ------------------------------------------------------------------
    if cfg.detect_bone_outliers and edges and edge_stats:
        lo_ratio, hi_ratio = cfg.bone_ratio_bounds
        for obs in observations:
            obs_vid = int(getattr(obs.frame, "video_index", 0) or 0)
            if (obs_vid, int(obs.frame.frame_index), obs.inst_name) in chimera_flagged:
                # Already flagged with a more specific chimera diagnosis.
                continue
            bad_bones: List[Tuple[float, str, str, float, float, float]] = []
            for a, b in edges:
                pa = obs.pts.get(a)
                pb = obs.pts.get(b)
                if pa is None or pb is None:
                    continue
                ek = _edge_key(a, b)
                if ek not in edge_stats:
                    continue
                med, _mad = edge_stats[ek]
                if med <= 1e-3:
                    continue
                dist = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
                ratio = dist / med
                log_med, log_mad = edge_log_stats[ek]
                log_scale = max(log_mad, 0.12)
                z = abs(math.log(max(dist, 1e-3)) - log_med) / log_scale
                if (
                    z >= float(cfg.bone_mad_threshold)
                    and (ratio <= lo_ratio or ratio >= hi_ratio)
                ) or (ratio >= hi_ratio * 1.35 or ratio <= lo_ratio * 0.6):
                    bad_bones.append((z, a, b, dist, med, ratio))
            if bad_bones:
                bad_bones.sort(key=lambda item: item[0], reverse=True)
                top = bad_bones[0]
                kind = "stretched" if top[5] >= 1.0 else "collapsed"
                extra = (
                    f" (+{len(bad_bones) - 1} more bone(s))"
                    if len(bad_bones) > 1
                    else ""
                )
                flags.append(
                    PoseLabelQCFlag(
                        frame_index=int(obs.frame.frame_index),
                        instance_name=obs.inst_name,
                        issue_type="bone_outlier",
                        issue_label=ISSUE_LABELS["bone_outlier"],
                        score=round(float(top[0]), 4),
                        details=(
                            f"Bone {top[1]}–{top[2]} is {kind}: "
                            f"{top[3]:.1f}px vs median {top[4]:.1f}px "
                            f"({top[5]:.2f}x, z={top[0]:.1f}){extra}."
                        ),
                        keypoints=tuple(
                            dict.fromkeys(
                                kp for _, a, b, _, _, _ in bad_bones for kp in (a, b)
                            )
                        ),
                        image_path=obs.frame.image_path or None,
                        video_index=obs_vid,
                    )
                )

    # ------------------------------------------------------------------
    # 5. Unusually large or small animal (pose extent log-space MAD outlier)
    # ------------------------------------------------------------------
    if (
        cfg.detect_pose_extent
        and extent_stats is not None
        and extent_log_stats is not None
    ):
        med_ext, _mad_ext = extent_stats
        log_med_ext, log_mad_ext = extent_log_stats
        lo_ext, hi_ext = cfg.extent_ratio_bounds
        if med_ext > 1e-3:
            log_ext_scale = max(log_mad_ext, 0.12)
            for obs_idx, obs in enumerate(observations):
                ext = obs_extents.get(obs_idx)
                if ext is None:
                    continue
                ratio = ext / med_ext
                z = abs(math.log(max(ext, 1e-3)) - log_med_ext) / log_ext_scale
                if (
                    z >= float(cfg.extent_mad_threshold)
                    and (ratio <= lo_ext or ratio >= hi_ext)
                ) or (ratio <= lo_ext * 0.55 or ratio >= hi_ext * 1.6):
                    desc = "unusually large" if ratio > 1.0 else "unusually small"
                    flags.append(
                        PoseLabelQCFlag(
                            frame_index=int(obs.frame.frame_index),
                            instance_name=obs.inst_name,
                            issue_type="pose_extent",
                            issue_label=ISSUE_LABELS["pose_extent"],
                            score=round(float(z), 4),
                            details=(
                                f"Pose span is {desc}: {ext:.1f}px vs median "
                                f"{med_ext:.1f}px ({ratio:.2f}x, z={z:.1f})."
                            ),
                            image_path=obs.frame.image_path or None,
                            video_index=int(getattr(obs.frame, "video_index", 0) or 0),
                        )
                    )

    # ------------------------------------------------------------------
    # 6. Out-of-order keypoint chain (turning-angle reversal / crossing)
    # ------------------------------------------------------------------
    if (cfg.detect_chain_order or cfg.ordered_chains) and ordered_chains:
        angle_thresh = float(cfg.chain_turn_angle_deg)
        for obs in observations:
            worst_angle = 0.0
            worst_reason = ""
            worst_kps: Tuple[str, ...] = ()
            for chain in ordered_chains:
                present = [(kp, obs.pts[kp]) for kp in chain if kp in obs.pts]
                if len(present) < 3:
                    continue
                # Turning angles at interior joints.
                for idx in range(len(present) - 2):
                    kp0, p0 = present[idx]
                    kp1, p1 = present[idx + 1]
                    kp2, p2 = present[idx + 2]
                    v1 = (p1[0] - p0[0], p1[1] - p0[1])
                    v2 = (p2[0] - p1[0], p2[1] - p1[1])
                    n1 = math.hypot(*v1)
                    n2 = math.hypot(*v2)
                    if n1 < 2.0 or n2 < 2.0:
                        continue
                    cos_a = max(
                        -1.0,
                        min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)),
                    )
                    turn_deg = math.degrees(math.acos(cos_a))
                    if turn_deg >= angle_thresh and turn_deg > worst_angle:
                        worst_angle = turn_deg
                        worst_reason = (
                            f"Sharp {turn_deg:.0f} deg reversal along "
                            f"{kp0} -> {kp1} -> {kp2}."
                        )
                        worst_kps = (kp0, kp1, kp2)

                # Non-adjacent segment crossing check.
                if len(present) >= 4:
                    for i in range(len(present) - 1):
                        for j in range(i + 2, len(present) - 1):
                            if _segments_intersect(
                                present[i][1],
                                present[i + 1][1],
                                present[j][1],
                                present[j + 1][1],
                            ):
                                if worst_angle < 180.0:
                                    worst_angle = 180.0
                                    worst_reason = (
                                        f"Self-intersecting chain segments "
                                        f"{present[i][0]}-{present[i + 1][0]} and "
                                        f"{present[j][0]}-{present[j + 1][0]}."
                                    )
                                    worst_kps = (
                                        present[i][0],
                                        present[i + 1][0],
                                        present[j][0],
                                        present[j + 1][0],
                                    )
            if worst_reason:
                flags.append(
                    PoseLabelQCFlag(
                        frame_index=int(obs.frame.frame_index),
                        instance_name=obs.inst_name,
                        issue_type="chain_order",
                        issue_label=ISSUE_LABELS["chain_order"],
                        score=round(float(worst_angle / 18.0), 4),
                        details=worst_reason,
                        keypoints=worst_kps,
                        image_path=obs.frame.image_path or None,
                        video_index=int(getattr(obs.frame, "video_index", 0) or 0),
                    )
                )

    # ------------------------------------------------------------------
    # 7. Negative frame conflict (negative_frame=True + non-zone shapes)
    # ------------------------------------------------------------------
    if (
        cfg.detect_negative_conflicts
        and source_path is not None
        and source_path.is_dir()
    ):
        try:
            _neg_frames, conflict_frames = discover_negative_frame_indices(source_path)
        except Exception:
            conflict_frames = set()
        for f_idx in sorted(conflict_frames):
            flags.append(
                PoseLabelQCFlag(
                    frame_index=int(f_idx),
                    instance_name="<frame>",
                    issue_type="negative_conflict",
                    issue_label=ISSUE_LABELS["negative_conflict"],
                    score=10.0,
                    details=(
                        "Frame is marked as Negative (Background) but still "
                        "contains non-zone annotation shapes."
                    ),
                )
            )

    # Sort deterministically: highest score first, then frame_index, then issue_type.
    flags.sort(
        key=lambda fl: (
            -float(fl.score),
            int(fl.frame_index),
            str(fl.issue_type),
            str(fl.instance_name),
        )
    )
    counts = dict(Counter(fl.issue_type for fl in flags))

    return PoseLabelQCReport(
        source=source_label,
        frames_scanned=len(dataset.frames),
        instances_scanned=len(observations),
        skipped_predicted_instances=skipped_predicted,
        occluded_keypoints_excluded=occluded_excluded_total,
        keypoints=keypoints,
        edges=edges,
        symmetry_pairs=symmetry_pairs,
        ordered_chains=ordered_chains,
        flags=tuple(flags),
        issue_counts=counts,
        warnings=tuple(warnings),
    )


def format_pose_label_qc_table(report: PoseLabelQCReport, *, max_rows: int = 25) -> str:
    """Format a concise human-readable terminal summary of a QC report."""
    lines = [
        f"Pose Label QC: {report.source}",
        (
            f"  Scanned {report.frames_scanned} frame(s), "
            f"{report.instances_scanned} instance(s) "
            f"(skipped predicted: {report.skipped_predicted_instances}, "
            f"occluded excluded from geometry: {report.occluded_keypoints_excluded})"
        ),
        (
            f"  Flagged: {len(report.flags)} issue(s) across "
            f"{len(report.flagged_frames)} frame(s)"
        ),
    ]
    if report.issue_counts:
        summary_parts = [
            f"{ISSUE_LABELS.get(k, k)}: {v}"
            for k, v in sorted(report.issue_counts.items())
        ]
        lines.append("  Breakdown: " + " | ".join(summary_parts))
    for warn in report.warnings:
        lines.append(f"  Warning: {warn}")
    if report.flags:
        lines.append("")
        lines.append(
            f"{'Frame':>8}  {'Instance':<16}  {'Score':>6}  {'Issue':<28}  Details"
        )
        lines.append("-" * 96)
        for fl in report.flags[: max(1, int(max_rows))]:
            lines.append(
                f"{fl.frame_index:>8}  {fl.instance_name[:16]:<16}  "
                f"{fl.score:>6.2f}  {fl.issue_label[:28]:<28}  {fl.details}"
            )
        if len(report.flags) > max_rows:
            lines.append(f"  ... and {len(report.flags) - max_rows} more issue(s).")
    return "\n".join(lines)


def write_pose_label_qc_report(
    report: PoseLabelQCReport,
    output_dir: str | Path,
) -> Dict[str, str]:
    """Write ``pose_label_qc.json`` and ``pose_label_qc.csv`` atomically."""
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "pose_label_qc.json"
    csv_path = out_dir / "pose_label_qc.csv"

    atomic_write_json(json_path, report.to_dict(), indent=2, ensure_ascii=False)

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "frame_index",
            "instance_name",
            "issue_type",
            "issue_label",
            "score",
            "keypoints",
            "related_instance",
            "details",
            "image_path",
        ]
    )
    for fl in report.flags:
        writer.writerow(
            [
                int(fl.frame_index),
                fl.instance_name,
                fl.issue_type,
                fl.issue_label,
                f"{float(fl.score):.4f}",
                ";".join(fl.keypoints),
                fl.related_instance or "",
                fl.details,
                fl.image_path or "",
            ]
        )
    atomic_write_text(csv_path, buf.getvalue())
    return {"json": str(json_path), "csv": str(csv_path)}
