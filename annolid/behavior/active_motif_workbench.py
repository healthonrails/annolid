"""Explainable active-learning behavior workbench, unsupervised motif explorer, and NBO mapping.

Synthesizes SimBA-style explainable spatiotemporal classifiers, A-SOiD active-learning
uncertainty bout querying, Keypoint-MoSeq/LISBET-style unsupervised behavioral motif
discovery, and Neuro Behavior Ontology (NBO) standardization — all in pure Python + NumPy
so lean ``annolid[gui]`` installs run fast on CPU without requiring ``scikit-learn`` or PyTorch.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from annolid.core.media.timing import FrameTimestamps, load_frame_timestamps_csv
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

__all__ = [
    "NBO_BEHAVIOR_ONTOLOGY",
    "NBOTerm",
    "SpatiotemporalFeatureTable",
    "UncertainBoutCandidate",
    "MotifBout",
    "MotifDiscoveryReport",
    "ExplainableBehaviorClassifier",
    "ActiveClassifierReport",
    "suggest_nbo_terms",
    "attach_nbo_annotations",
    "extract_spatiotemporal_features",
    "train_active_behavior_classifier",
    "query_uncertain_bouts",
    "discover_behavioral_motifs",
    "discover_motifs_from_embeddings",
    "promote_motifs_to_events_csv",
    "write_motif_discovery_report",
]


# ---------------------------------------------------------------------------
# 1. Neuro Behavior Ontology (NBO) Registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NBOTerm:
    """Standardized Neuro Behavior Ontology term for cross-lab ethogram interoperability."""

    nbo_id: str
    label: str
    category: str
    synonyms: Tuple[str, ...] = ()
    definition: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "nbo_id": self.nbo_id,
            "label": self.label,
            "category": self.category,
            "synonyms": list(self.synonyms),
            "definition": self.definition,
        }


NBO_BEHAVIOR_ONTOLOGY: Dict[str, NBOTerm] = {
    "grooming": NBOTerm(
        nbo_id="NBO:0000017",
        label="grooming behavior",
        category="maintenance",
        synonyms=("self_grooming", "self-grooming", "face_washing", "licking_fur"),
        definition="Cleaning and care of the body surface by licking, scratching, or wiping.",
    ),
    "freezing": NBOTerm(
        nbo_id="NBO:0000370",
        label="freezing behavior",
        category="defensive",
        synonyms=("immobility", "fear_freezing", "arrest", "tonic_immobility"),
        definition="Complete cessation of somatic movement except respiratory motion.",
    ),
    "rearing": NBOTerm(
        nbo_id="NBO:0000374",
        label="rearing behavior",
        category="exploratory",
        synonyms=("rear", "supported_rearing", "unsupported_rearing", "upright"),
        definition="Standing upright on hindlimbs with forepaws elevated off the arena floor.",
    ),
    "locomotion": NBOTerm(
        nbo_id="NBO:0000006",
        label="locomotory behavior",
        category="motor",
        synonyms=("walking", "running", "moving", "ambulation", "exploration"),
        definition="Self-propelled translation of the body through space.",
    ),
    "sniffing": NBOTerm(
        nbo_id="NBO:0000342",
        label="sniffing behavior",
        category="exploratory",
        synonyms=("olfactory_investigation", "nose_poke", "object_sniffing"),
        definition="Active olfactory sampling directed toward an object, floor, or conspecific.",
    ),
    "social_investigation": NBOTerm(
        nbo_id="NBO:0000547",
        label="social investigation behavior",
        category="social",
        synonyms=(
            "social_sniffing",
            "nose_to_nose",
            "anogenital_sniffing",
            "body_sniffing",
            "allogrooming",
        ),
        definition="Directed sensory inspection of a conspecific animal.",
    ),
    "attack": NBOTerm(
        nbo_id="NBO:0000012",
        label="aggressive behavior",
        category="agonistic",
        synonyms=("aggression", "biting", "fighting", "boxing", "lunge"),
        definition="Agonistic physical confrontation directed toward a conspecific.",
    ),
    "chasing": NBOTerm(
        nbo_id="NBO:0000549",
        label="chasing behavior",
        category="agonistic",
        synonyms=("chase", "pursuit", "following"),
        definition="Rapid directed locomotion in pursuit of a retreating conspecific.",
    ),
    "mounting": NBOTerm(
        nbo_id="NBO:0000112",
        label="mounting behavior",
        category="reproductive",
        synonyms=("mount", "mating", "copulation"),
        definition="Climbing onto the dorsal aspect of a conspecific.",
    ),
    "huddling": NBOTerm(
        nbo_id="NBO:0000552",
        label="huddling behavior",
        category="social",
        synonyms=("huddle", "side_by_side", "social_resting", "contact_rest"),
        definition="Sustained quiet physical body contact between conspecifics.",
    ),
    "digging": NBOTerm(
        nbo_id="NBO:0000028",
        label="digging behavior",
        category="maintenance",
        synonyms=("burrowing", "marble_burying", "bedding_dig"),
        definition="Displacing substrate or bedding using forepaws or snout.",
    ),
    "nesting": NBOTerm(
        nbo_id="NBO:0000033",
        label="nest building behavior",
        category="maintenance",
        synonyms=("nest_building", "shredding"),
        definition="Gathering and arranging material to form a shelter or nest.",
    ),
    "resting": NBOTerm(
        nbo_id="NBO:0000004",
        label="resting behavior",
        category="state",
        synonyms=("rest", "sleeping", "quiescence", "inactive"),
        definition="Prolonged low-activity postural state distinct from fear freezing.",
    ),
    "eating": NBOTerm(
        nbo_id="NBO:0000024",
        label="eating behavior",
        category="ingestive",
        synonyms=("feeding", "foraging", "chewing"),
        definition="Ingestion of solid food.",
    ),
    "drinking": NBOTerm(
        nbo_id="NBO:0000023",
        label="drinking behavior",
        category="ingestive",
        synonyms=("licking_spout", "water_intake"),
        definition="Ingestion of liquid.",
    ),
    "stretch_attend": NBOTerm(
        nbo_id="NBO:0000559",
        label="stretch-attend posture",
        category="risk_assessment",
        synonyms=("sap", "stretch_attend_posture", "head_dip", "head_dipping"),
        definition="Elongated forward body posture used in approach-avoidance risk assessment.",
    ),
    "escape": NBOTerm(
        nbo_id="NBO:0000015",
        label="escape behavior",
        category="defensive",
        synonyms=("flight", "flee", "retreat", "darting", "jumping"),
        definition="Rapid locomotion away from an aversive stimulus or aggressor.",
    ),
}


def suggest_nbo_terms(query: str, *, limit: int = 5) -> List[NBOTerm]:
    """Autocomplete / fuzzy-lookup Neuro Behavior Ontology terms for an ethogram label."""
    q = str(query or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not q:
        return list(NBO_BEHAVIOR_ONTOLOGY.values())[: max(1, int(limit))]

    scored: List[Tuple[int, str, NBOTerm]] = []
    for key, term in NBO_BEHAVIOR_ONTOLOGY.items():
        if q == key or q == term.nbo_id.lower() or q in term.synonyms:
            scored.append((0, key, term))
        elif key.startswith(q) or any(s.startswith(q) for s in term.synonyms):
            scored.append((1, key, term))
        elif (
            q in key
            or q in term.label.lower().replace(" ", "_")
            or any(q in s for s in term.synonyms)
            or q in term.category.lower()
        ):
            scored.append((2, key, term))
    scored.sort(key=lambda item: (item[0], item[1]))
    return [t for _, _, t in scored[: max(1, int(limit))]]


def attach_nbo_annotations(
    behaviors: Sequence[str],
) -> Dict[str, Optional[Dict[str, Any]]]:
    """Map user ethogram behavior labels to their best-matching NBO term (or ``None``)."""
    mapped: Dict[str, Optional[Dict[str, Any]]] = {}
    for raw in behaviors:
        label = str(raw or "").strip()
        if not label:
            continue
        matches = suggest_nbo_terms(label, limit=1)
        mapped[label] = matches[0].to_dict() if matches else None
    return mapped


# ---------------------------------------------------------------------------
# 2. Unified Spatiotemporal Feature Builder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpatiotemporalFeatureTable:
    """Interpretable frame-aligned kinematic, morphological, and social features."""

    subject: str
    source_group: str
    fps: float
    frames: np.ndarray  # shape (T,), int64
    timestamps_s: np.ndarray  # shape (T,), float64
    feature_names: Tuple[str, ...]
    matrix: np.ndarray  # shape (T, F), float64

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "subject": self.subject,
            "source_group": self.source_group,
            "fps": float(self.fps),
            "n_frames": int(self.frames.size),
            "n_features": len(self.feature_names),
            "feature_names": list(self.feature_names),
        }


def _safe_float(raw: Any, default: float = float("nan")) -> float:
    try:
        v = float(raw)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _rolling_window_stats(
    series: np.ndarray,
    frames: np.ndarray,
    win_frames: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute centered rolling mean, std, and max without bleeding across large frame gaps."""
    n = series.size
    w = max(1, int(win_frames))
    half = w // 2
    mean_out = np.empty(n, dtype=np.float64)
    std_out = np.empty(n, dtype=np.float64)
    max_out = np.empty(n, dtype=np.float64)
    max_gap = max(2, w)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        # Restrict window to locally contiguous frames around i
        f_i = int(frames[i])
        seg = [
            series[j]
            for j in range(lo, hi)
            if abs(int(frames[j]) - f_i) <= max_gap and math.isfinite(float(series[j]))
        ]
        if not seg:
            mean_out[i] = 0.0
            std_out[i] = 0.0
            max_out[i] = 0.0
        else:
            arr = np.asarray(seg, dtype=np.float64)
            mean_out[i] = float(np.mean(arr))
            std_out[i] = float(np.std(arr))
            max_out[i] = float(np.max(arr))
    return mean_out, std_out, max_out


def extract_spatiotemporal_features(
    tracking_csv: Path | str,
    *,
    subject: Optional[str] = None,
    fps: float = 30.0,
    px_per_cm: Optional[float] = None,
    timestamps: FrameTimestamps | Path | str | None = None,
    window_seconds: Sequence[float] = (0.2, 0.5, 1.0),
    source_group: Optional[str] = None,
    zone_file: Path | str | None = None,
    pose_dataset: Any = None,
) -> SpatiotemporalFeatureTable:
    """Build interpretable kinematic, shape, social, zone-distance, and pose-angle features."""
    src = Path(tracking_csv).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Tracking CSV not found: {src}")

    ts_obj: Optional[FrameTimestamps] = None
    if isinstance(timestamps, FrameTimestamps):
        ts_obj = timestamps
    elif timestamps is not None:
        ts_obj = load_frame_timestamps_csv(timestamps)

    per_inst: Dict[str, Dict[int, Dict[str, float]]] = {}
    with src.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            inst = str(
                row.get("instance_name")
                or row.get("track_id")
                or row.get("subject")
                or ""
            ).strip()
            if not inst:
                continue
            fr_raw = row.get("frame_number") or row.get("frame")
            if fr_raw is None or str(fr_raw).strip() == "":
                continue
            try:
                fr = int(float(fr_raw))
            except (TypeError, ValueError):
                continue
            cx = _safe_float(row.get("cx"))
            cy = _safe_float(row.get("cy"))
            x1 = _safe_float(row.get("x1"))
            y1 = _safe_float(row.get("y1"))
            x2 = _safe_float(row.get("x2"))
            y2 = _safe_float(row.get("y2"))
            if not math.isfinite(cx) and math.isfinite(x1) and math.isfinite(x2):
                cx = 0.5 * (x1 + x2)
            if not math.isfinite(cy) and math.isfinite(y1) and math.isfinite(y2):
                cy = 0.5 * (y1 + y2)
            if not (math.isfinite(cx) and math.isfinite(cy)):
                continue
            w = (
                max(1e-6, abs(x2 - x1))
                if (math.isfinite(x1) and math.isfinite(x2))
                else 1.0
            )
            h = (
                max(1e-6, abs(y2 - y1))
                if (math.isfinite(y1) and math.isfinite(y2))
                else 1.0
            )
            area = _safe_float(row.get("area"), default=w * h)
            if not math.isfinite(area) or area <= 0.0:
                area = w * h
            per_inst.setdefault(inst, {})[fr] = {
                "cx": cx,
                "cy": cy,
                "w": w,
                "h": h,
                "area": area,
            }

    if not per_inst:
        raise ValueError(f"No valid tracked rows found in {src}")

    if subject is not None and subject in per_inst:
        target_subj = subject
    elif subject is not None:
        raise ValueError(
            f"Subject '{subject}' not found in {src}. Available: {sorted(per_inst)}"
        )
    else:
        target_subj = max(per_inst.keys(), key=lambda k: len(per_inst[k]))

    subj_map = per_inst[target_subj]
    frames_sorted = sorted(subj_map.keys())
    n = len(frames_sorted)
    frames_arr = np.asarray(frames_sorted, dtype=np.int64)
    fps_val = float(fps) if float(fps) > 0 else 30.0
    if ts_obj is not None:
        times_s = ts_obj.time_for_frames(frames_arr, fallback_fps=fps_val)
    else:
        times_s = frames_arr.astype(np.float64) / fps_val

    scale = (
        1.0 / float(px_per_cm)
        if (px_per_cm is not None and float(px_per_cm) > 0)
        else 1.0
    )
    cx_arr = np.asarray(
        [subj_map[f]["cx"] * scale for f in frames_sorted], dtype=np.float64
    )
    cy_arr = np.asarray(
        [subj_map[f]["cy"] * scale for f in frames_sorted], dtype=np.float64
    )
    w_arr = np.asarray(
        [subj_map[f]["w"] * scale for f in frames_sorted], dtype=np.float64
    )
    h_arr = np.asarray(
        [subj_map[f]["h"] * scale for f in frames_sorted], dtype=np.float64
    )
    area_arr = np.asarray(
        [subj_map[f]["area"] * (scale * scale) for f in frames_sorted], dtype=np.float64
    )

    elongation = np.maximum(w_arr, h_arr) / np.maximum(1e-6, np.minimum(w_arr, h_arr))
    log_area = np.log1p(np.maximum(0.0, area_arr))

    speed = np.zeros(n, dtype=np.float64)
    accel = np.zeros(n, dtype=np.float64)
    ang_vel = np.zeros(n, dtype=np.float64)
    area_rate = np.zeros(n, dtype=np.float64)
    heading = np.zeros(n, dtype=np.float64)

    for i in range(1, n):
        df = int(frames_arr[i] - frames_arr[i - 1])
        dt = float(times_s[i] - times_s[i - 1])
        if df <= 0 or dt <= 1e-9 or df > max(3, int(round(fps_val * 0.5))):
            # Non-contiguous gap: do not compute distorted cross-gap derivative
            continue
        dx = float(cx_arr[i] - cx_arr[i - 1])
        dy = float(cy_arr[i] - cy_arr[i - 1])
        dist = math.hypot(dx, dy)
        speed[i] = dist / dt
        heading[i] = math.atan2(dy, dx) if dist > 1e-6 else heading[i - 1]
        area_rate[i] = (log_area[i] - log_area[i - 1]) / dt
        if i >= 2 and int(frames_arr[i - 1] - frames_arr[i - 2]) <= max(
            3, int(round(fps_val * 0.5))
        ):
            accel[i] = (speed[i] - speed[i - 1]) / dt
            dtheta = (heading[i] - heading[i - 1] + math.pi) % (2.0 * math.pi) - math.pi
            ang_vel[i] = abs(dtheta) / dt

    # Optional multi-animal social features
    partners = [k for k in sorted(per_inst.keys()) if k != target_subj]
    nearest_dist = np.full(n, 0.0, dtype=np.float64)
    approach_vel = np.zeros(n, dtype=np.float64)
    has_social = bool(partners)
    if has_social:
        raw_dist = np.full(n, float("nan"), dtype=np.float64)
        for i, f in enumerate(frames_sorted):
            best = float("inf")
            for p_name in partners:
                p_row = per_inst[p_name].get(f)
                if p_row is None:
                    continue
                d = math.hypot(
                    cx_arr[i] - p_row["cx"] * scale,
                    cy_arr[i] - p_row["cy"] * scale,
                )
                if d < best:
                    best = d
            if math.isfinite(best):
                raw_dist[i] = best
        finite_d = raw_dist[np.isfinite(raw_dist)]
        fill_d = float(np.median(finite_d)) if finite_d.size else 0.0
        nearest_dist = np.where(np.isfinite(raw_dist), raw_dist, fill_d)
        for i in range(1, n):
            dt = float(times_s[i] - times_s[i - 1])
            if dt > 1e-9 and int(frames_arr[i] - frames_arr[i - 1]) <= 3:
                # Positive approach_vel means closing distance toward partner
                approach_vel[i] = (nearest_dist[i - 1] - nearest_dist[i]) / dt

    base_feats: List[Tuple[str, np.ndarray]] = [
        ("speed", speed),
        ("acceleration", accel),
        ("angular_velocity", ang_vel),
        ("log_area", log_area),
        ("elongation", elongation),
        ("area_change_rate", area_rate),
    ]
    if has_social:
        base_feats.extend(
            [
                ("nearest_partner_dist", nearest_dist),
                ("approach_velocity", approach_vel),
            ]
        )

    # Optional zone distance & occupancy features from a LabelMe zone JSON file
    if zone_file is not None:
        z_path = Path(zone_file).expanduser().resolve()
        if z_path.is_file():
            import json as _json
            import re as _re

            from annolid.postprocessing.zone_schema import (
                ZoneShapeSpec,
                zone_shape_covers_points_xy,
                zone_shape_distances_to_points_xy,
            )

            z_payload = _json.loads(z_path.read_text(encoding="utf-8"))
            raw_shapes = (
                z_payload.get("shapes")
                if isinstance(z_payload, Mapping)
                else (z_payload if isinstance(z_payload, list) else [])
            )
            raw_cx = np.asarray(
                [subj_map[f]["cx"] for f in frames_sorted], dtype=np.float64
            )
            raw_cy = np.asarray(
                [subj_map[f]["cy"] for f in frames_sorted], dtype=np.float64
            )
            seen_slugs: Dict[str, int] = {}
            for sh in raw_shapes or []:
                if not isinstance(sh, Mapping):
                    continue
                spec = ZoneShapeSpec.from_shape_dict(sh)
                if not spec.label or not spec.points:
                    continue
                slug = (
                    _re.sub(r"[^a-z0-9]+", "_", spec.label.lower()).strip("_") or "zone"
                )
                count = seen_slugs.get(slug, 0)
                seen_slugs[slug] = count + 1
                if count > 0:
                    slug = f"{slug}_{count + 1}"
                dists = zone_shape_distances_to_points_xy(spec, raw_cx, raw_cy) * scale
                dists = np.nan_to_num(dists, nan=0.0, posinf=0.0, neginf=0.0)
                inside = zone_shape_covers_points_xy(spec, raw_cx, raw_cy).astype(
                    np.float64
                )
                base_feats.append((f"zone_dist_{slug}", dists))
                base_feats.append((f"in_zone_{slug}", inside))

    # Optional pose-keypoint geometry features (body length, head-neck-tail angle, nose offset)
    pose_roll_targets: List[Tuple[str, np.ndarray]] = []
    if pose_dataset is not None and hasattr(pose_dataset, "frames"):
        frame_pose_map: Dict[int, Dict[str, Tuple[float, float]]] = {}
        for pframe in getattr(pose_dataset, "frames", ()) or ():
            f_idx = int(getattr(pframe, "frame_index", -1))
            insts = list(getattr(pframe, "instances", ()) or ())
            chosen = None
            for inst in insts:
                inst_lbl = str(
                    getattr(inst, "instance_name", None)
                    or getattr(inst, "name", "")
                    or ""
                ).strip()
                if inst_lbl == target_subj:
                    chosen = inst
                    break
            if chosen is None and insts:
                chosen = insts[0]
            if chosen is None:
                continue
            pts_map: Dict[str, Tuple[float, float]] = {}
            kp_dict = getattr(chosen, "keypoints", None)
            if isinstance(kp_dict, Mapping):
                for kp_name, pt in kp_dict.items():
                    pname = str(kp_name or "").strip().lower()
                    if not pname or pt is None:
                        continue
                    if hasattr(pt, "is_valid") and not pt.is_valid:
                        continue
                    px = _safe_float(getattr(pt, "x", float("nan")))
                    py = _safe_float(getattr(pt, "y", float("nan")))
                    if math.isfinite(px) and math.isfinite(py):
                        pts_map[pname] = (px * scale, py * scale)
            else:
                for pt in getattr(chosen, "points", ()) or ():
                    pname = str(getattr(pt, "name", "") or "").strip().lower()
                    px = _safe_float(getattr(pt, "x", float("nan")))
                    py = _safe_float(getattr(pt, "y", float("nan")))
                    if pname and math.isfinite(px) and math.isfinite(py):
                        pts_map[pname] = (px * scale, py * scale)
            if pts_map:
                frame_pose_map[f_idx] = pts_map

        if frame_pose_map:
            body_len = np.full(n, float("nan"), dtype=np.float64)
            head_bend = np.full(n, float("nan"), dtype=np.float64)
            nose_offset = np.full(n, float("nan"), dtype=np.float64)

            def _pick_kp(
                pts: Mapping[str, Tuple[float, float]], keys: Sequence[str]
            ) -> Optional[Tuple[float, float]]:
                for cand in keys:
                    if cand in pts:
                        return pts[cand]
                for cand in keys:
                    for k, val in pts.items():
                        if cand in k:
                            return val
                return None

            for i, f_idx in enumerate(frames_sorted):
                pts = frame_pose_map.get(f_idx)
                if not pts:
                    continue
                nose = _pick_kp(pts, ("nose", "snout", "head"))
                neck = _pick_kp(pts, ("neck", "body_center", "center", "spine", "mid"))
                tail = _pick_kp(pts, ("tail_base", "tailbase", "tail", "rear", "hip"))
                if nose is not None:
                    nose_offset[i] = math.hypot(
                        nose[0] - cx_arr[i], nose[1] - cy_arr[i]
                    )
                if nose is not None and tail is not None:
                    body_len[i] = math.hypot(nose[0] - tail[0], nose[1] - tail[1])
                if nose is not None and neck is not None and tail is not None:
                    v1x, v1y = nose[0] - neck[0], nose[1] - neck[1]
                    v2x, v2y = tail[0] - neck[0], tail[1] - neck[1]
                    n1 = math.hypot(v1x, v1y)
                    n2 = math.hypot(v2x, v2y)
                    if n1 > 1e-6 and n2 > 1e-6:
                        cos_a = max(
                            -1.0,
                            min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)),
                        )
                        # Bending deviation from straight line (pi -> 0 rad bend)
                        head_bend[i] = math.pi - math.acos(cos_a)

            for fname, arr in (
                ("pose_body_length", body_len),
                ("pose_head_bend_rad", head_bend),
                ("pose_nose_offset", nose_offset),
            ):
                fin = arr[np.isfinite(arr)]
                if fin.size > 0:
                    filled = np.where(np.isfinite(arr), arr, float(np.median(fin)))
                    base_feats.append((fname, filled))
                    if fname in {"pose_body_length", "pose_head_bend_rad"}:
                        pose_roll_targets.append((fname, filled))

    feat_names: List[str] = [name for name, _ in base_feats]
    feat_cols: List[np.ndarray] = [arr for _, arr in base_feats]

    # Rolling temporal context features (SimBA-style multi-scale windows)
    roll_targets = [
        ("speed", speed),
        ("angular_velocity", ang_vel),
        ("elongation", elongation),
    ]
    if has_social:
        roll_targets.append(("nearest_partner_dist", nearest_dist))
    roll_targets.extend(pose_roll_targets)

    for win_s in window_seconds:
        ws = float(win_s)
        if ws <= 0.0:
            continue
        win_f = max(2, int(round(ws * fps_val)))
        tag = f"{ws:g}s"
        for fname, series in roll_targets:
            rmean, rstd, rmax = _rolling_window_stats(series, frames_arr, win_f)
            feat_names.extend(
                [
                    f"{fname}_mean_{tag}",
                    f"{fname}_std_{tag}",
                    f"{fname}_max_{tag}",
                ]
            )
            feat_cols.extend([rmean, rstd, rmax])

    mat = np.column_stack(feat_cols).astype(np.float64)
    mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    return SpatiotemporalFeatureTable(
        subject=target_subj,
        source_group=source_group or src.stem,
        fps=fps_val,
        frames=frames_arr,
        timestamps_s=times_s,
        feature_names=tuple(feat_names),
        matrix=mat,
    )


# ---------------------------------------------------------------------------
# 3. Explainable Active-Learning Classifier (Pure NumPy Boosted Stumps)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _DecisionStump:
    feature_idx: int
    threshold: float
    left_val: float
    right_val: float
    gain: float


class ExplainableBehaviorClassifier:
    """CPU-fast One-vs-Rest gradient-boosted decision-stump ensemble with local explanations."""

    def __init__(
        self,
        *,
        feature_names: Sequence[str],
        classes: Sequence[str],
        n_estimators: int = 25,
        learning_rate: float = 0.25,
        n_thresholds: int = 12,
    ) -> None:
        self.feature_names = tuple(str(f) for f in feature_names)
        self.classes = tuple(str(c) for c in classes)
        self.n_estimators = max(1, int(n_estimators))
        self.learning_rate = float(learning_rate)
        self.n_thresholds = max(3, int(n_thresholds))
        self._init_scores: Dict[str, float] = {}
        self._stumps: Dict[str, List[_DecisionStump]] = {}
        self._feature_importances: Dict[str, Dict[str, float]] = {}

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        from annolid.utils.numerics import stable_sigmoid

        return stable_sigmoid(z, clip_range=(-30.0, 30.0))

    def _fit_binary(
        self, X: np.ndarray, y_bin: np.ndarray
    ) -> Tuple[float, List[_DecisionStump], np.ndarray]:
        n, d = X.shape
        pos_rate = float(np.clip(np.mean(y_bin), 1e-4, 1.0 - 1e-4))
        init_score = math.log(pos_rate / (1.0 - pos_rate))
        f_scores = np.full(n, init_score, dtype=np.float64)

        # Precompute midpoint candidate thresholds between distinct feature values
        qs = np.linspace(0.05, 0.95, self.n_thresholds + 1)
        cand_thresh: List[np.ndarray] = []
        for j in range(d):
            col = X[:, j]
            uniq = np.unique(col)
            if uniq.size <= 1 or float(uniq[-1] - uniq[0]) <= 1e-12:
                cand_thresh.append(np.empty(0, dtype=np.float64))
            elif uniq.size <= self.n_thresholds + 2:
                cand_thresh.append(0.5 * (uniq[:-1] + uniq[1:]))
            else:
                q_vals = np.unique(np.quantile(uniq, qs))
                if q_vals.size >= 2:
                    cand_thresh.append(0.5 * (q_vals[:-1] + q_vals[1:]))
                else:
                    cand_thresh.append(0.5 * (uniq[:-1] + uniq[1:]))

        stumps: List[_DecisionStump] = []
        feat_gain = np.zeros(d, dtype=np.float64)
        lam = 1.0

        for _ in range(self.n_estimators):
            p = self._sigmoid(f_scores)
            # Negative gradient & Hessian for log-loss
            g = y_bin - p
            h = np.maximum(1e-4, p * (1.0 - p))
            total_g = float(np.sum(g))
            total_h = float(np.sum(h))
            base_obj = (total_g * total_g) / (total_h + lam)

            best_gain = -1.0
            best_stump: Optional[_DecisionStump] = None

            for j in range(d):
                thresholds = cand_thresh[j]
                if thresholds.size == 0:
                    continue
                col = X[:, j]
                for thr in thresholds:
                    left = col <= thr
                    g_l = float(np.sum(g[left]))
                    h_l = float(np.sum(h[left]))
                    g_r = total_g - g_l
                    h_r = total_h - h_l
                    if h_l <= 1e-6 or h_r <= 1e-6:
                        continue
                    gain = (
                        (g_l * g_l) / (h_l + lam) + (g_r * g_r) / (h_r + lam) - base_obj
                    )
                    if gain > best_gain:
                        best_gain = gain
                        best_stump = _DecisionStump(
                            feature_idx=j,
                            threshold=float(thr),
                            left_val=g_l / (h_l + lam),
                            right_val=g_r / (h_r + lam),
                            gain=max(0.0, float(gain)),
                        )

            if best_stump is None or best_gain <= 1e-9:
                break
            stumps.append(best_stump)
            feat_gain[best_stump.feature_idx] += best_stump.gain
            step = np.where(
                X[:, best_stump.feature_idx] <= best_stump.threshold,
                best_stump.left_val,
                best_stump.right_val,
            )
            f_scores += self.learning_rate * step

        total_gain = float(np.sum(feat_gain))
        if total_gain > 0.0:
            feat_gain = feat_gain / total_gain
        return init_score, stumps, feat_gain

    def fit(self, X: np.ndarray, y: Sequence[str]) -> "ExplainableBehaviorClassifier":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray([str(v) for v in y], dtype=object)
        if X_arr.ndim != 2 or X_arr.shape[0] != y_arr.size:
            raise ValueError("X must have shape (N, F) matching len(y).")
        if X_arr.shape[1] != len(self.feature_names):
            raise ValueError("X feature dimension does not match feature_names.")

        self._init_scores = {}
        self._stumps = {}
        self._feature_importances = {}
        for cls in self.classes:
            y_bin = (y_arr == cls).astype(np.float64)
            init_s, stumps, gains = self._fit_binary(X_arr, y_bin)
            self._init_scores[cls] = init_s
            self._stumps[cls] = stumps
            self._feature_importances[cls] = {
                self.feature_names[j]: round(float(gains[j]), 6)
                for j in range(len(self.feature_names))
                if gains[j] > 0.0
            }
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        n = X_arr.shape[0]
        k = len(self.classes)
        logits = np.zeros((n, k), dtype=np.float64)
        for c_idx, cls in enumerate(self.classes):
            score = np.full(n, self._init_scores.get(cls, 0.0), dtype=np.float64)
            for st in self._stumps.get(cls, ()):
                score += self.learning_rate * np.where(
                    X_arr[:, st.feature_idx] <= st.threshold,
                    st.left_val,
                    st.right_val,
                )
            logits[:, c_idx] = score
        # Softmax across one-vs-rest class margins
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(np.clip(shifted, -30.0, 30.0))
        denom = np.maximum(1e-12, np.sum(exps, axis=1, keepdims=True))
        return exps / denom

    def predict(self, X: np.ndarray) -> List[str]:
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        return [self.classes[int(i)] for i in idx]

    def feature_importances(self) -> Dict[str, Dict[str, float]]:
        return {
            cls: dict(sorted(imp.items(), key=lambda kv: kv[1], reverse=True))
            for cls, imp in self._feature_importances.items()
        }

    def explain_frame(
        self, x_row: np.ndarray, *, target_class: Optional[str] = None, top_k: int = 5
    ) -> Dict[str, Any]:
        """Return exact additive stump feature attributions (SHAP-like log-odds contributions)."""
        x_vec = np.asarray(x_row, dtype=np.float64).reshape(1, -1)
        probs = self.predict_proba(x_vec)[0]
        pred_idx = int(np.argmax(probs))
        cls = target_class if (target_class in self._stumps) else self.classes[pred_idx]
        contrib: Dict[str, float] = {}
        for st in self._stumps.get(cls, ()):
            fname = self.feature_names[st.feature_idx]
            val = (
                st.left_val
                if float(x_vec[0, st.feature_idx]) <= st.threshold
                else st.right_val
            )
            contrib[fname] = contrib.get(fname, 0.0) + self.learning_rate * float(val)
        ranked = sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)[
            : max(1, top_k)
        ]
        return {
            "predicted_class": self.classes[pred_idx],
            "explained_class": cls,
            "class_probabilities": {
                self.classes[i]: round(float(probs[i]), 6)
                for i in range(len(self.classes))
            },
            "base_log_odds": round(float(self._init_scores.get(cls, 0.0)), 6),
            "top_feature_contributions": [
                {"feature": f, "contribution": round(float(v), 6)} for f, v in ranked
            ],
        }


@dataclass(frozen=True)
class UncertainBoutCandidate:
    """High-uncertainty contiguous bout queued for A-SOiD human rapid-triage labeling."""

    start_frame: int
    end_frame: int
    start_time_s: float
    end_time_s: float
    mean_entropy: float
    min_margin: float
    top_class: str
    runner_up_class: str
    frame_count: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start_frame": int(self.start_frame),
            "end_frame": int(self.end_frame),
            "start_time_s": round(float(self.start_time_s), 4),
            "end_time_s": round(float(self.end_time_s), 4),
            "mean_entropy": round(float(self.mean_entropy), 6),
            "min_margin": round(float(self.min_margin), 6),
            "top_class": self.top_class,
            "runner_up_class": self.runner_up_class,
            "frame_count": int(self.frame_count),
        }


@dataclass
class ActiveClassifierReport:
    """Trained explainable classifier plus source-group CV metrics and NBO metadata."""

    classifier: ExplainableBehaviorClassifier
    classes: Tuple[str, ...]
    cv_macro_f1: float
    cv_accuracy: float
    cv_folds: int
    split_mode: str
    feature_importances: Dict[str, Dict[str, float]]
    nbo_annotations: Dict[str, Optional[Dict[str, Any]]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "annolid_active_behavior_classifier/v1",
            "classes": list(self.classes),
            "cv_macro_f1": round(float(self.cv_macro_f1), 6),
            "cv_accuracy": round(float(self.cv_accuracy), 6),
            "cv_folds": int(self.cv_folds),
            "split_mode": self.split_mode,
            "feature_importances": self.feature_importances,
            "nbo_annotations": self.nbo_annotations,
        }


def _macro_f1(
    y_true: Sequence[str], y_pred: Sequence[str], classes: Sequence[str]
) -> float:
    f1s: List[float] = []
    for cls in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        denom = 2 * tp + fp + fn
        if denom > 0:
            f1s.append((2.0 * tp) / float(denom))
    return float(np.mean(f1s)) if f1s else 0.0


def train_active_behavior_classifier(
    X: np.ndarray,
    y: Sequence[str],
    *,
    feature_names: Sequence[str],
    source_groups: Optional[Sequence[str]] = None,
    n_estimators: int = 25,
    learning_rate: float = 0.25,
) -> ActiveClassifierReport:
    """Train explainable classifier with strict ``source_group``-grouped cross-validation."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_list = [str(v).strip() for v in y]
    classes = tuple(sorted(set(y_list)))
    if len(classes) < 2:
        raise ValueError(
            "At least 2 distinct behavior classes are required for training."
        )

    groups = (
        [str(g) for g in source_groups]
        if source_groups is not None
        else ["single_session"] * len(y_list)
    )
    unique_groups = sorted(set(groups))

    y_true_cv: List[str] = []
    y_pred_cv: List[str] = []
    executed_folds = 0
    if len(unique_groups) >= 2:
        split_mode = "source_group_leave_one_out"
        for held_out in unique_groups:
            val_mask = np.asarray([g == held_out for g in groups], dtype=bool)
            tr_mask = ~val_mask
            if not np.any(tr_mask) or not np.any(val_mask):
                continue
            tr_y = [y_list[i] for i in range(len(y_list)) if tr_mask[i]]
            if len(set(tr_y)) < 2:
                continue
            fold_clf = ExplainableBehaviorClassifier(
                feature_names=feature_names,
                classes=classes,
                n_estimators=n_estimators,
                learning_rate=learning_rate,
            ).fit(X_arr[tr_mask], tr_y)
            preds = fold_clf.predict(X_arr[val_mask])
            y_true_cv.extend(y_list[i] for i in range(len(y_list)) if val_mask[i])
            y_pred_cv.extend(preds)
            executed_folds += 1
        cv_folds = executed_folds
    else:
        # Single-session fallback: contiguous temporal block 3-fold split (never random frame shuffle)
        split_mode = "contiguous_temporal_blocks"
        n = len(y_list)
        n_blocks = min(3, max(2, n // 10))
        block_size = max(1, n // n_blocks)
        for b in range(n_blocks):
            lo = b * block_size
            hi = n if b == n_blocks - 1 else (b + 1) * block_size
            val_mask = np.zeros(n, dtype=bool)
            val_mask[lo:hi] = True
            tr_mask = ~val_mask
            tr_y = [y_list[i] for i in range(n) if tr_mask[i]]
            if len(set(tr_y)) < 2 or not np.any(val_mask):
                continue
            fold_clf = ExplainableBehaviorClassifier(
                feature_names=feature_names,
                classes=classes,
                n_estimators=n_estimators,
                learning_rate=learning_rate,
            ).fit(X_arr[tr_mask], tr_y)
            y_true_cv.extend(y_list[i] for i in range(n) if val_mask[i])
            y_pred_cv.extend(fold_clf.predict(X_arr[val_mask]))
            executed_folds += 1
        cv_folds = executed_folds

    final_clf = ExplainableBehaviorClassifier(
        feature_names=feature_names,
        classes=classes,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
    ).fit(X_arr, y_list)

    if y_true_cv:
        cv_acc = sum(1 for a, b in zip(y_true_cv, y_pred_cv) if a == b) / float(
            len(y_true_cv)
        )
        cv_f1 = _macro_f1(y_true_cv, y_pred_cv, classes)
    else:
        split_mode = "in_sample_fallback"
        cv_folds = 0
        preds_all = final_clf.predict(X_arr)
        cv_acc = sum(1 for a, b in zip(y_list, preds_all) if a == b) / float(
            len(y_list)
        )
        cv_f1 = _macro_f1(y_list, preds_all, classes)

    return ActiveClassifierReport(
        classifier=final_clf,
        classes=classes,
        cv_macro_f1=cv_f1,
        cv_accuracy=cv_acc,
        cv_folds=cv_folds,
        split_mode=split_mode,
        feature_importances=final_clf.feature_importances(),
        nbo_annotations=attach_nbo_annotations(classes),
    )


def query_uncertain_bouts(
    classifier: ExplainableBehaviorClassifier,
    table: SpatiotemporalFeatureTable,
    *,
    top_k: int = 15,
    entropy_quantile: float = 0.75,
    merge_gap_frames: int = 5,
    min_bout_frames: int = 2,
    max_bout_frames: int = 30,
    exclude_frames: Optional[Sequence[int]] = None,
) -> List[UncertainBoutCandidate]:
    """A-SOiD active-learning bout sampler ranking compact uncertain clip windows."""
    probs = classifier.predict_proba(table.matrix)
    n, k = probs.shape
    if n == 0 or k < 2:
        return []
    safe_p = np.clip(probs, 1e-12, 1.0)
    entropy = -np.sum(safe_p * np.log(safe_p), axis=1) / math.log(float(k))
    sorted_p = np.sort(probs, axis=1)
    margin = sorted_p[:, -1] - sorted_p[:, -2]

    eligible = np.ones(n, dtype=bool)
    if exclude_frames:
        excl_set = {int(f) for f in exclude_frames}
        unlabeled = np.asarray(
            [int(f) not in excl_set for f in table.frames.tolist()], dtype=bool
        )
        if np.any(unlabeled):
            eligible = unlabeled

    elig_entropy = entropy[eligible]
    thr = float(np.quantile(elig_entropy, float(np.clip(entropy_quantile, 0.0, 0.99))))
    flagged = np.where(eligible & (entropy >= max(1e-6, thr)))[0]
    if flagged.size == 0:
        return []

    max_len = max(int(min_bout_frames), int(max_bout_frames))
    spans: List[Tuple[int, int]] = []
    start_i = int(flagged[0])
    prev_i = int(flagged[0])
    for idx in flagged[1:]:
        idx_int = int(idx)
        same_span = (
            int(table.frames[idx_int] - table.frames[prev_i])
            <= max(1, int(merge_gap_frames))
            and (idx_int - start_i + 1) <= max_len
        )
        if same_span:
            prev_i = idx_int
        else:
            spans.append((start_i, prev_i))
            start_i = idx_int
            prev_i = idx_int
    spans.append((start_i, prev_i))

    candidates: List[UncertainBoutCandidate] = []
    for lo, hi in spans:
        cnt = hi - lo + 1
        if cnt < max(1, int(min_bout_frames)):
            continue
        mean_probs = np.mean(probs[lo : hi + 1], axis=0)
        order = np.argsort(mean_probs)[::-1]
        candidates.append(
            UncertainBoutCandidate(
                start_frame=int(table.frames[lo]),
                end_frame=int(table.frames[hi]),
                start_time_s=float(table.timestamps_s[lo]),
                end_time_s=float(table.timestamps_s[hi]),
                mean_entropy=float(np.mean(entropy[lo : hi + 1])),
                min_margin=float(np.min(margin[lo : hi + 1])),
                top_class=classifier.classes[int(order[0])],
                runner_up_class=classifier.classes[int(order[1])],
                frame_count=cnt,
            )
        )

    candidates.sort(key=lambda c: (-c.mean_entropy, c.min_margin, c.start_frame))
    return candidates[: max(1, int(top_k))]


# ---------------------------------------------------------------------------
# 4. Unsupervised Behavioral Motif Discovery (PCA + K-Means++ + Markov)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MotifBout:
    """Contiguous behavioral syllable/motif occurrence."""

    motif_id: str
    start_frame: int
    end_frame: int
    start_time_s: float
    end_time_s: float
    duration_s: float
    centroid_distance: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "motif_id": self.motif_id,
            "start_frame": int(self.start_frame),
            "end_frame": int(self.end_frame),
            "start_time_s": round(float(self.start_time_s), 4),
            "end_time_s": round(float(self.end_time_s), 4),
            "duration_s": round(float(self.duration_s), 4),
            "centroid_distance": round(float(self.centroid_distance), 6),
        }


@dataclass
class MotifDiscoveryReport:
    """Unsupervised syllable discovery summary (embedding, bouts, Markov transitions)."""

    subject: str
    n_motifs: int
    motif_labels: Tuple[str, ...]
    frame_motifs: List[str]
    embedding_2d: np.ndarray  # shape (T, 2)
    pca_explained_variance_ratio: Tuple[float, ...]
    bouts: List[MotifBout]
    exemplars_by_motif: Dict[str, List[MotifBout]]
    usage_fraction: Dict[str, float]
    transition_matrix: List[List[float]]
    transition_entropy_bits: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "annolid_unsupervised_motif_report/v1",
            "subject": self.subject,
            "n_motifs": int(self.n_motifs),
            "motif_labels": list(self.motif_labels),
            "pca_explained_variance_ratio": [
                round(float(v), 6) for v in self.pca_explained_variance_ratio
            ],
            "usage_fraction": {
                k: round(float(v), 6) for k, v in self.usage_fraction.items()
            },
            "transition_entropy_bits": round(float(self.transition_entropy_bits), 6),
            "transition_matrix": [
                [round(float(v), 6) for v in row] for row in self.transition_matrix
            ],
            "bout_count": len(self.bouts),
            "exemplars_by_motif": {
                k: [b.to_dict() for b in bs]
                for k, bs in self.exemplars_by_motif.items()
            },
        }


def _kmeans_pp(
    X: np.ndarray, k: int, *, seed: int = 42, max_iter: int = 50
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    n = X.shape[0]
    k_eff = max(1, min(int(k), n))
    centers = np.empty((k_eff, X.shape[1]), dtype=np.float64)
    first_idx = int(rng.integers(0, n))
    centers[0] = X[first_idx]
    for c in range(1, k_eff):
        dists = np.min(
            np.sum((X[:, None, :] - centers[None, :c, :]) ** 2, axis=2), axis=1
        )
        total = float(np.sum(dists))
        if total <= 1e-12:
            centers[c] = X[int(rng.integers(0, n))]
        else:
            probs = dists / total
            centers[c] = X[int(rng.choice(n, p=probs))]

    labels = np.zeros(n, dtype=np.int64)
    for _ in range(max_iter):
        sq_dists = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(sq_dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k_eff):
            members = X[labels == c]
            if members.shape[0] > 0:
                centers[c] = np.mean(members, axis=0)
    final_dists = np.sqrt(np.sum((X - centers[labels]) ** 2, axis=1))
    return labels, centers, final_dists


def discover_behavioral_motifs(
    table: SpatiotemporalFeatureTable,
    *,
    n_motifs: int = 6,
    n_pca_components: int = 6,
    min_bout_frames: int = 2,
    seed: int = 42,
    exemplars_per_motif: int = 3,
) -> MotifDiscoveryReport:
    """Cluster standardized spatiotemporal features into discrete behavioral motifs."""
    X = table.matrix
    n, d = X.shape
    if n < 2:
        raise ValueError("At least 2 frames are required for motif discovery.")

    mean_v = np.mean(X, axis=0, keepdims=True)
    std_v = np.std(X, axis=0, keepdims=True)
    std_v = np.where(std_v > 1e-9, std_v, 1.0)
    Z = (X - mean_v) / std_v

    u, s, _vt = np.linalg.svd(Z, full_matrices=False)
    eigvals = (s * s) / max(1.0, float(n - 1))
    tot_var = float(np.sum(eigvals))
    var_ratio = eigvals / tot_var if tot_var > 1e-12 else np.zeros_like(eigvals)

    n_comp = max(1, min(int(n_pca_components), u.shape[1]))
    Z_pca = u[:, :n_comp] * s[:n_comp]
    if Z_pca.shape[1] >= 2:
        emb_2d = Z_pca[:, :2].copy()
    else:
        emb_2d = np.column_stack([Z_pca[:, 0], np.zeros(n, dtype=np.float64)])

    k_eff = max(2, min(int(n_motifs), n))
    raw_labels, _centers, dists = _kmeans_pp(Z_pca, k_eff, seed=seed)

    # Order motifs by descending frame frequency for deterministic labeling
    counts = np.bincount(raw_labels, minlength=k_eff)
    order = np.argsort(-counts)
    remap = {int(old): idx for idx, old in enumerate(order)}
    ordered_idx = np.asarray([remap[int(c)] for c in raw_labels], dtype=np.int64)
    motif_names = tuple(f"Motif_{i + 1:02d}" for i in range(k_eff))
    frame_motifs = [motif_names[int(i)] for i in ordered_idx]

    # Segment contiguous bouts (splitting on frame gaps > 2)
    bouts: List[MotifBout] = []
    start = 0
    for i in range(1, n + 1):
        is_break = (
            i == n
            or ordered_idx[i] != ordered_idx[start]
            or int(table.frames[i] - table.frames[i - 1]) > 2
        )
        if is_break:
            hi = i - 1
            if (hi - start + 1) >= max(1, int(min_bout_frames)):
                t0 = float(table.timestamps_s[start])
                t1 = float(table.timestamps_s[hi]) + (1.0 / max(1.0, table.fps))
                bouts.append(
                    MotifBout(
                        motif_id=motif_names[int(ordered_idx[start])],
                        start_frame=int(table.frames[start]),
                        end_frame=int(table.frames[hi]),
                        start_time_s=t0,
                        end_time_s=t1,
                        duration_s=max(0.0, t1 - t0),
                        centroid_distance=float(np.mean(dists[start : hi + 1])),
                    )
                )
            start = i

    exemplars: Dict[str, List[MotifBout]] = {m: [] for m in motif_names}
    for m in motif_names:
        m_bouts = sorted(
            [b for b in bouts if b.motif_id == m],
            key=lambda b: (b.centroid_distance, -b.duration_s),
        )
        exemplars[m] = m_bouts[: max(1, int(exemplars_per_motif))]

    usage = {motif_names[i]: float(np.mean(ordered_idx == i)) for i in range(k_eff)}

    # First-order Markov transition matrix between consecutive bouts
    trans_counts = np.zeros((k_eff, k_eff), dtype=np.float64)
    idx_of = {m: i for i, m in enumerate(motif_names)}
    for b_prev, b_next in zip(bouts[:-1], bouts[1:]):
        trans_counts[idx_of[b_prev.motif_id], idx_of[b_next.motif_id]] += 1.0
    row_sums = np.sum(trans_counts, axis=1, keepdims=True)
    trans_probs = np.divide(
        trans_counts,
        np.where(row_sums > 0.0, row_sums, 1.0),
    )

    # Entropy rate across observed transitions
    ent = 0.0
    total_tr = float(np.sum(trans_counts))
    if total_tr > 0.0:
        for i in range(k_eff):
            w_i = float(row_sums[i, 0]) / total_tr
            if w_i <= 0.0:
                continue
            for j in range(k_eff):
                p_ij = float(trans_probs[i, j])
                if p_ij > 1e-12:
                    ent -= w_i * p_ij * math.log2(p_ij)

    return MotifDiscoveryReport(
        subject=table.subject,
        n_motifs=k_eff,
        motif_labels=motif_names,
        frame_motifs=frame_motifs,
        embedding_2d=emb_2d,
        pca_explained_variance_ratio=tuple(float(v) for v in var_ratio[:n_comp]),
        bouts=bouts,
        exemplars_by_motif=exemplars,
        usage_fraction=usage,
        transition_matrix=[[float(v) for v in row] for row in trans_probs],
        transition_entropy_bits=ent,
    )


def discover_motifs_from_embeddings(
    embeddings: np.ndarray,
    *,
    frames: Optional[Sequence[int]] = None,
    timestamps_s: Optional[Sequence[float]] = None,
    subject: str = "Subject 1",
    fps: float = 30.0,
    n_motifs: int = 6,
    n_pca_components: int = 6,
    min_bout_frames: int = 2,
    seed: int = 42,
) -> MotifDiscoveryReport:
    """Discover behavioral motifs directly from arbitrary ``(T, D)`` embeddings (e.g. EmbeddingGemma 2)."""
    emb = np.asarray(embeddings, dtype=np.float64)
    if emb.ndim != 2 or emb.shape[0] < 2 or emb.shape[1] < 1:
        raise ValueError("embeddings must have shape (T, D) with T >= 2 and D >= 1.")
    n, d = emb.shape
    fps_val = float(fps) if float(fps) > 0.0 else 30.0
    f_arr = (
        np.asarray(frames, dtype=np.int64)
        if frames is not None and len(frames) == n
        else np.arange(n, dtype=np.int64)
    )
    t_arr = (
        np.asarray(timestamps_s, dtype=np.float64)
        if timestamps_s is not None and len(timestamps_s) == n
        else f_arr.astype(np.float64) / fps_val
    )
    table = SpatiotemporalFeatureTable(
        subject=subject,
        source_group="embeddings",
        fps=fps_val,
        frames=f_arr,
        timestamps_s=t_arr,
        feature_names=tuple(f"emb_{i}" for i in range(d)),
        matrix=np.nan_to_num(emb, nan=0.0, posinf=0.0, neginf=0.0),
    )
    return discover_behavioral_motifs(
        table,
        n_motifs=n_motifs,
        n_pca_components=n_pca_components,
        min_bout_frames=min_bout_frames,
        seed=seed,
    )


def promote_motifs_to_events_csv(
    report: MotifDiscoveryReport,
    output_csv: Path | str,
    *,
    name_map: Optional[Mapping[str, str]] = None,
) -> Path:
    """Export discovered/renamed motifs as a standard Annolid/BORIS state-events CSV."""
    dst = Path(output_csv).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    rename = dict(name_map or {})
    import csv
    import io

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["time", "subject", "behavior", "status", "comment"])
    for b in report.bouts:
        beh = str(rename.get(b.motif_id, b.motif_id)).strip()
        if not beh:
            continue
        writer.writerow(
            [
                f"{b.start_time_s:.4f}",
                report.subject,
                beh,
                "START",
                f"motif={b.motif_id}",
            ]
        )
        writer.writerow(
            [f"{b.end_time_s:.4f}", report.subject, beh, "STOP", f"motif={b.motif_id}"]
        )
    atomic_write_text(dst, buf.getvalue())
    return dst


def write_motif_discovery_report(
    report: MotifDiscoveryReport,
    output_dir: Path | str,
    *,
    name_map: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "motif_discovery.json"
    events_path = out / "motif_events.csv"
    atomic_write_json(json_path, report.to_dict())
    promote_motifs_to_events_csv(report, events_path, name_map=name_map)
    return {
        "json": str(json_path),
        "events_csv": str(events_path),
    }
