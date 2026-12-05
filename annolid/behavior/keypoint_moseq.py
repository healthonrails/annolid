"""Native Keypoint-MoSeq engine: egocentric alignment, PCA, kappa scan, AR-HMM, and Student-t SLDS.

Implements the Keypoint-MoSeq probabilistic behavioral parsing pipeline (Weinreb et al.,
*Nature Methods* 2024) in pure Python + NumPy so lean ``annolid[gui]`` and frozen desktop
bundles run fast on CPU without requiring JAX, SciPy, or scikit-learn, while maintaining
full ``config.yml`` / CSV / optional HDF5 interoperability with the official
``keypoint-moseq`` package.

Core pipeline stages:
1. Multi-source pose ingestion (LabelMe, AnnotationStore, SLEAP, DeepLabCut, COCO, Tracking CSV)
2. Confidence-error noise calibration and MAD-based outlier flagging
3. Anterior-posterior egocentric alignment (centroid, heading, linear & angular velocity)
4. Egocentric posture PCA (SVD scree variance, recommended ``latent_dim``, eigenpose modes)
5. Sticky HDP-HMM AR-HMM fitting & logarithmic ``kappa`` scan for target syllable duration
6. Full Keypoint-MoSeq Student-t Switching Linear Dynamical System (SLDS) refinement with
   information-form Kalman/RTS smoothing to decouple tracking jitter from true behavior
7. Usage-based syllable reindexing, JSON checkpoint persistence, and inference on new recordings
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
from pathlib import Path
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import yaml

from annolid.annotation.pose_interop.converters import read_pose_dataset
from annolid.annotation.pose_interop.model import PoseDataset
from annolid.annotation.pose_schema import (
    PoseSchema,
    find_pose_schema_in_dir,
    infer_pose_skeleton_edges,
)
from annolid.behavior.keypoint_moseq_slds import (
    ar_log_emissions as _ar_log_emissions,
    build_lag_matrix_segmented as _build_lag_matrix_segmented,
    forward_backward_segmented as _forward_backward_segmented,
    kalman_rts_smooth_pose_segmented as _kalman_rts_smooth_pose_segmented,
    kmeans_pp_init as _kmeans_pp_init,
    m_step_ar_parameters as _m_step_ar_parameters,
    m_step_sticky_hdp_transitions as _m_step_sticky_hdp_transitions,
    median_bout_duration_frames as _median_bout_duration_frames,
    split_contiguous_segments as _split_contiguous_segments,
    viterbi_decode_segmented as _viterbi_decode_segmented,
)
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

logger = logging.getLogger(__name__)

__all__ = [
    "AlignedRecording",
    "KappaScanPoint",
    "KappaScanReport",
    "KeypointMoSeqConfig",
    "KeypointMoSeqModel",
    "KeypointPCAModel",
    "KeypointRecording",
    "MoSeqFitHistoryPoint",
    "MoSeqFitResult",
    "NoiseCalibrationResult",
    "align_egocentric",
    "apply_moseq_model",
    "calibrate_noise_from_pairs",
    "calibrate_noise_from_pose_datasets",
    "clean_keypoint_outliers",
    "compute_pc_pose_modes",
    "fit_arhmm",
    "fit_full_moseq",
    "fit_keypoint_pca",
    "infer_anterior_posterior_bodyparts",
    "load_recording_from_pose_dataset",
    "load_recordings_from_sources",
    "run_kappa_scan",
]

ProgressCallback = Callable[[int, int, Dict[str, float]], None]

_ANTERIOR_KEYWORDS: Tuple[str, ...] = (
    "nose",
    "snout",
    "head",
    "ear",
    "eye",
    "neck",
    "forehead",
    "mouth",
    "beak",
    "antenna",
    "anterior",
    "front",
)

_POSTERIOR_KEYWORDS: Tuple[str, ...] = (
    "tail_base",
    "tailbase",
    "root_tail",
    "tail",
    "pelvis",
    "hip",
    "rump",
    "hind",
    "posterior",
    "abdomen",
    "lower_back",
    "back",
    "spine_rear",
    "spine2",
    "spine3",
)


def infer_anterior_posterior_bodyparts(
    bodyparts: Sequence[str],
) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Heuristically split ``bodyparts`` into ``(anterior, posterior)`` orientation anchors."""
    clean = [str(bp).strip() for bp in bodyparts if str(bp).strip()]
    if len(clean) < 2:
        return tuple(clean[:1]), tuple(clean[-1:])

    ant: List[str] = []
    post: List[str] = []
    for bp in clean:
        low = bp.lower()
        if any(tok in low for tok in _ANTERIOR_KEYWORDS):
            ant.append(bp)
        elif any(tok in low for tok in _POSTERIOR_KEYWORDS):
            post.append(bp)

    # Prefer non-tip tail_base over distal tail tips when available
    if len(post) > 1:
        non_tip = [
            bp for bp in post if "tip" not in bp.lower() and "end" not in bp.lower()
        ]
        if non_tip:
            post = non_tip

    if not ant:
        ant = [clean[0]]
    if not post:
        candidates = [bp for bp in reversed(clean) if bp not in ant]
        post = [candidates[0]] if candidates else [clean[-1]]
    return tuple(ant[:3]), tuple(post[:3])


# ---------------------------------------------------------------------------
# Configuration & Recording Data Structures
# ---------------------------------------------------------------------------


@dataclass
class KeypointMoSeqConfig:
    """Keypoint-MoSeq project and hyperparameter configuration (``config.yml`` compatible)."""

    bodyparts: Tuple[str, ...] = ()
    use_bodyparts: Tuple[str, ...] = ()
    anterior_bodyparts: Tuple[str, ...] = ()
    posterior_bodyparts: Tuple[str, ...] = ()
    skeleton: Tuple[Tuple[str, str], ...] = ()
    fps: float = 30.0
    conf_threshold: float = 0.5
    error_slope: float = -0.5
    error_intercept: float = 1.0
    outlier_scale_factor: float = 6.0
    latent_dim: int = 8
    nlags: int = 3
    num_states: int = 30
    kappa: float = 1e4
    alpha: float = 5.7
    gamma: float = 1000.0
    s0_scale: float = 0.01
    k0_scale: float = 10.0
    student_t_nu: float = 5.0
    ar_iters: int = 35
    full_iters: int = 50
    min_frequency: float = 0.005
    include_velocity_channels: bool = False
    seed: int = 42

    def resolved_use_bodyparts(self) -> Tuple[str, ...]:
        if self.use_bodyparts:
            return tuple(self.use_bodyparts)
        return tuple(self.bodyparts)

    def validate(self) -> None:
        use_bps = self.resolved_use_bodyparts()
        if len(use_bps) < 2:
            raise ValueError("Keypoint-MoSeq requires at least 2 active bodyparts.")
        use_set = set(use_bps)
        ant = [bp for bp in self.anterior_bodyparts if bp in use_set]
        post = [bp for bp in self.posterior_bodyparts if bp in use_set]
        if not ant or not post:
            inferred_ant, inferred_post = infer_anterior_posterior_bodyparts(use_bps)
            self.anterior_bodyparts = tuple(ant) if ant else inferred_ant
            self.posterior_bodyparts = tuple(post) if post else inferred_post
        if self.fps <= 0.0:
            self.fps = 30.0
        self.latent_dim = max(1, int(self.latent_dim))
        self.nlags = max(1, min(6, int(self.nlags)))
        self.num_states = max(2, min(100, int(self.num_states)))
        self.kappa = max(0.0, float(self.kappa))
        self.student_t_nu = max(1.0, float(self.student_t_nu))

    def to_yaml_dict(self) -> Dict[str, Any]:
        use_bps = list(self.resolved_use_bodyparts())
        all_bps = list(self.bodyparts) if self.bodyparts else list(use_bps)
        return {
            "bodyparts": all_bps,
            "use_bodyparts": use_bps,
            "anterior_bodyparts": list(self.anterior_bodyparts),
            "posterior_bodyparts": list(self.posterior_bodyparts),
            "skeleton": [[a, b] for a, b in self.skeleton],
            "fps": float(self.fps),
            "conf_threshold": float(self.conf_threshold),
            "outlier_scale_factor": float(self.outlier_scale_factor),
            "error_prior": {
                "slope": float(self.error_slope),
                "intercept": float(self.error_intercept),
            },
            "ar_hypparams": {
                "latent_dim": int(self.latent_dim),
                "nlags": int(self.nlags),
                "S_0_scale": float(self.s0_scale),
                "K_0_scale": float(self.k0_scale),
            },
            "trans_hypparams": {
                "num_states": int(self.num_states),
                "gamma": float(self.gamma),
                "alpha": float(self.alpha),
                "kappa": float(self.kappa),
            },
            "obs_hypparams": {
                "nu_sigma": float(self.student_t_nu),
            },
            "fitting": {
                "ar_iters": int(self.ar_iters),
                "full_iters": int(self.full_iters),
                "min_frequency": float(self.min_frequency),
                "include_velocity_channels": bool(self.include_velocity_channels),
                "seed": int(self.seed),
            },
        }

    @classmethod
    def from_yaml_dict(cls, raw: Mapping[str, Any]) -> "KeypointMoSeqConfig":
        ar = (
            raw.get("ar_hypparams")
            if isinstance(raw.get("ar_hypparams"), Mapping)
            else {}
        )
        tr = (
            raw.get("trans_hypparams")
            if isinstance(raw.get("trans_hypparams"), Mapping)
            else {}
        )
        obs = (
            raw.get("obs_hypparams")
            if isinstance(raw.get("obs_hypparams"), Mapping)
            else {}
        )
        err = (
            raw.get("error_prior")
            if isinstance(raw.get("error_prior"), Mapping)
            else {}
        )
        fit = raw.get("fitting") if isinstance(raw.get("fitting"), Mapping) else {}

        bodyparts = tuple(
            str(b).strip() for b in (raw.get("bodyparts") or ()) if str(b).strip()
        )
        use_bps = tuple(
            str(b).strip()
            for b in (raw.get("use_bodyparts") or bodyparts)
            if str(b).strip()
        )
        ant = tuple(
            str(b).strip()
            for b in (raw.get("anterior_bodyparts") or ())
            if str(b).strip()
        )
        post = tuple(
            str(b).strip()
            for b in (raw.get("posterior_bodyparts") or ())
            if str(b).strip()
        )
        skel: List[Tuple[str, str]] = []
        for edge in raw.get("skeleton") or ():
            if isinstance(edge, (list, tuple)) and len(edge) >= 2:
                a, b = str(edge[0]).strip(), str(edge[1]).strip()
                if a and b and a != b:
                    skel.append((a, b))

        return cls(
            bodyparts=bodyparts or use_bps,
            use_bodyparts=use_bps,
            anterior_bodyparts=ant,
            posterior_bodyparts=post,
            skeleton=tuple(skel),
            fps=float(raw.get("fps", 30.0) or 30.0),
            conf_threshold=float(raw.get("conf_threshold", 0.5)),
            error_slope=float(err.get("slope", raw.get("error_slope", -0.5))),
            error_intercept=float(
                err.get("intercept", raw.get("error_intercept", 1.0))
            ),
            outlier_scale_factor=float(raw.get("outlier_scale_factor", 6.0)),
            latent_dim=int(ar.get("latent_dim", raw.get("latent_dim", 8))),
            nlags=int(ar.get("nlags", raw.get("nlags", 3))),
            num_states=int(tr.get("num_states", raw.get("num_states", 30))),
            kappa=float(tr.get("kappa", raw.get("kappa", 1e4))),
            alpha=float(tr.get("alpha", raw.get("alpha", 5.7))),
            gamma=float(tr.get("gamma", raw.get("gamma", 1000.0))),
            s0_scale=float(ar.get("S_0_scale", 0.01)),
            k0_scale=float(ar.get("K_0_scale", 10.0)),
            student_t_nu=float(obs.get("nu_sigma", raw.get("student_t_nu", 5.0))),
            ar_iters=int(fit.get("ar_iters", 35)),
            full_iters=int(fit.get("full_iters", 50)),
            min_frequency=float(fit.get("min_frequency", 0.005)),
            include_velocity_channels=bool(fit.get("include_velocity_channels", False)),
            seed=int(fit.get("seed", 42)),
        )

    def save_yaml(self, path: str | Path) -> Path:
        dst = Path(path).expanduser().resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)
        text = yaml.safe_dump(self.to_yaml_dict(), sort_keys=False)
        atomic_write_text(dst, text, encoding="utf-8")
        return dst

    @classmethod
    def load_yaml(cls, path: str | Path) -> "KeypointMoSeqConfig":
        src = Path(path).expanduser().resolve()
        loaded = yaml.safe_load(src.read_text(encoding="utf-8"))
        if not isinstance(loaded, Mapping):
            raise ValueError(f"Invalid Keypoint-MoSeq config YAML: {src}")
        return cls.from_yaml_dict(loaded)


@dataclass
class KeypointRecording:
    """Single continuous animal keypoint trajectory ready for Keypoint-MoSeq modeling."""

    name: str
    bodyparts: Tuple[str, ...]
    coordinates: np.ndarray  # shape (T, K, D), D in {2, 3}, NaN for missing
    confidences: np.ndarray  # shape (T, K), float64 in [0, 1]
    frames: np.ndarray  # shape (T,), int64
    fps: float = 30.0
    group: str = "default"
    source_path: Optional[str] = None
    video_path: Optional[str] = None
    instance_name: str = ""
    skeleton: Tuple[Tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        self.coordinates = np.asarray(self.coordinates, dtype=np.float64)
        self.confidences = np.asarray(self.confidences, dtype=np.float64)
        self.frames = np.asarray(self.frames, dtype=np.int64)
        if self.coordinates.ndim != 3 or self.coordinates.shape[2] not in (2, 3):
            raise ValueError(
                f"coordinates must have shape (T, K, 2|3); got {self.coordinates.shape}"
            )
        t_len, n_kps, _ = self.coordinates.shape
        if self.confidences.shape != (t_len, n_kps):
            raise ValueError(
                f"confidences shape {self.confidences.shape} does not match {(t_len, n_kps)}"
            )
        if self.frames.shape != (t_len,):
            raise ValueError(
                f"frames shape {self.frames.shape} does not match {(t_len,)}"
            )
        if len(self.bodyparts) != n_kps:
            raise ValueError(
                f"bodyparts length {len(self.bodyparts)} does not match K={n_kps}"
            )

    @property
    def num_frames(self) -> int:
        return int(self.coordinates.shape[0])

    @property
    def num_dims(self) -> int:
        return int(self.coordinates.shape[2])


@dataclass
class NoiseCalibrationResult:
    """Regression fit relating pose network confidence to pixel localization error."""

    slope: float
    intercept: float
    r_squared: float
    suggested_conf_threshold: float
    n_points: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "slope": round(float(self.slope), 6),
            "intercept": round(float(self.intercept), 6),
            "r_squared": round(float(self.r_squared), 6),
            "suggested_conf_threshold": round(float(self.suggested_conf_threshold), 4),
            "n_points": int(self.n_points),
        }


@dataclass
class AlignedRecording:
    """Egocentric-aligned coordinates, observation weights, and whole-body kinematics."""

    name: str
    group: str
    fps: float
    frames: np.ndarray  # (T,)
    use_bodyparts: Tuple[str, ...]
    ego_coords: np.ndarray  # (T, K_use, D)
    obs_weights: np.ndarray  # (T, K_use) in [0, 1]
    outlier_mask: np.ndarray  # (T, K_use) bool
    centroid: np.ndarray  # (T, D)
    heading: np.ndarray  # (T,) radians in [-pi, pi]
    linear_velocity: np.ndarray  # (T,) px/s
    angular_velocity: np.ndarray  # (T,) rad/s
    raw_coords: np.ndarray  # (T, K_use, D)
    raw_confidences: np.ndarray  # (T, K_use)
    source_path: Optional[str] = None
    video_path: Optional[str] = None

    def flattened_ego(self) -> np.ndarray:
        t_len, n_kps, n_dims = self.ego_coords.shape
        return self.ego_coords.reshape(t_len, n_kps * n_dims)


# ---------------------------------------------------------------------------
# Multi-Source Ingestion
# ---------------------------------------------------------------------------


def load_recording_from_pose_dataset(
    dataset: PoseDataset,
    *,
    recording_name: str = "recording",
    group: str = "default",
    fps: float = 30.0,
    source_path: Optional[str] = None,
    video_path: Optional[str] = None,
    split_instances: bool = True,
) -> List[KeypointRecording]:
    """Convert an Annolid ``PoseDataset`` into one or more ``KeypointRecording`` tracks."""
    bodyparts = tuple(
        str(bp).strip()
        for bp in (
            dataset.resolved_keypoints()
            if hasattr(dataset, "resolved_keypoints")
            else dataset.keypoints
        )
        if str(bp).strip()
    )
    if len(bodyparts) < 2:
        raise ValueError(
            f"Pose dataset '{recording_name}' has fewer than 2 keypoints ({len(bodyparts)})."
        )
    kp_to_idx = {bp: idx for idx, bp in enumerate(bodyparts)}
    edges = tuple(
        (str(a), str(b))
        for a, b in (dataset.edges or infer_pose_skeleton_edges(bodyparts))
        if a in kp_to_idx and b in kp_to_idx and a != b
    )

    frame_map: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray]]] = {}
    for frame in sorted(dataset.frames, key=lambda f: int(f.frame_index)):
        f_idx = int(frame.frame_index)
        for inst_i, inst in enumerate(frame.instances):
            inst_key = str(inst.instance_name or "").strip() or (
                f"instance_{inst.track_id}"
                if inst.track_id is not None
                else f"animal_{inst_i + 1}"
            )
            if not split_instances:
                inst_key = "pooled"
            coords = np.full((len(bodyparts), 2), np.nan, dtype=np.float64)
            confs = np.zeros((len(bodyparts),), dtype=np.float64)
            for kp_name, pt in inst.keypoints.items():
                idx = kp_to_idx.get(str(kp_name).strip())
                if idx is None:
                    continue
                if math.isfinite(pt.x) and math.isfinite(pt.y):
                    coords[idx, 0] = float(pt.x)
                    coords[idx, 1] = float(pt.y)
                    sc = 1.0 if pt.score is None else float(pt.score)
                    confs[idx] = max(0.0, min(1.0, sc)) if math.isfinite(sc) else 1.0
            per_inst = frame_map.setdefault(inst_key, {})
            if f_idx not in per_inst:
                per_inst[f_idx] = (coords, confs)
            else:
                # Keep the observation with more valid keypoints on duplicate frame
                prev_c, _ = per_inst[f_idx]
                if int(np.sum(np.isfinite(coords[:, 0]))) > int(
                    np.sum(np.isfinite(prev_c[:, 0]))
                ):
                    per_inst[f_idx] = (coords, confs)

    if not frame_map:
        raise ValueError(f"Pose dataset '{recording_name}' contains no pose instances.")

    multi = len(frame_map) > 1
    out: List[KeypointRecording] = []
    for inst_key in sorted(frame_map.keys()):
        f_dict = frame_map[inst_key]
        sorted_frames = sorted(f_dict.keys())
        if len(sorted_frames) < 4:
            continue
        f_min, f_max = sorted_frames[0], sorted_frames[-1]
        # Build dense contiguous timeline if gaps are modest; otherwise keep observed indices
        span = f_max - f_min + 1
        if span <= max(len(sorted_frames) * 3, len(sorted_frames) + 50):
            timeline = np.arange(f_min, f_max + 1, dtype=np.int64)
            coords_arr = np.full(
                (timeline.size, len(bodyparts), 2), np.nan, dtype=np.float64
            )
            confs_arr = np.zeros((timeline.size, len(bodyparts)), dtype=np.float64)
            for f_idx, (c_mat, cf_vec) in f_dict.items():
                pos = f_idx - f_min
                coords_arr[pos] = c_mat
                confs_arr[pos] = cf_vec
        else:
            timeline = np.asarray(sorted_frames, dtype=np.int64)
            coords_arr = np.stack([f_dict[f][0] for f in sorted_frames], axis=0)
            confs_arr = np.stack([f_dict[f][1] for f in sorted_frames], axis=0)

        rec_name = f"{recording_name}__{inst_key}" if multi else recording_name
        ds_vpath = None
        if isinstance(getattr(dataset, "video_paths", None), Mapping):
            ds_vpath = dataset.video_paths.get(0) or next(
                iter(dataset.video_paths.values()), None
            )
        out.append(
            KeypointRecording(
                name=rec_name,
                bodyparts=bodyparts,
                coordinates=coords_arr,
                confidences=confs_arr,
                frames=timeline,
                fps=float(fps) if float(fps) > 0.0 else 30.0,
                group=str(group or "default"),
                source_path=source_path,
                video_path=video_path or ds_vpath,
                instance_name=inst_key,
                skeleton=edges,
            )
        )

    if not out:
        raise ValueError(
            f"Pose dataset '{recording_name}' has no animal tracks with >= 4 frames."
        )
    return out


def load_recordings_from_sources(
    sources: Sequence[Mapping[str, Any] | str | Path],
    *,
    pose_schema: Optional[PoseSchema | str | Path] = None,
    default_fps: float = 30.0,
    split_instances: bool = True,
) -> List[KeypointRecording]:
    """Load multiple Annolid/SLEAP/DLC/COCO/LabelMe pose sources into ``KeypointRecording`` objects."""
    recordings: List[KeypointRecording] = []
    used_names: set[str] = set()

    for idx, entry in enumerate(sources):
        if isinstance(entry, Mapping):
            src = Path(str(entry["source"])).expanduser().resolve()
            group = str(entry.get("group") or "default").strip() or "default"
            fps = float(entry.get("fps") or default_fps or 30.0)
            vpath = str(entry.get("video_path") or "").strip() or None
            base_name = str(entry.get("name") or "").strip() or src.stem
            schema_arg = entry.get("pose_schema") or pose_schema
        else:
            src = Path(entry).expanduser().resolve()
            group = "default"
            fps = float(default_fps or 30.0)
            vpath = None
            base_name = src.stem
            schema_arg = pose_schema

        if schema_arg is None and src.is_dir():
            found = find_pose_schema_in_dir(src)
            if found is not None:
                schema_arg = found
        elif schema_arg is None and src.is_file():
            found = find_pose_schema_in_dir(src.parent)
            if found is not None:
                schema_arg = found

        dataset = read_pose_dataset(
            src,
            pose_schema=schema_arg,
            video_path=vpath,
        )
        recs = load_recording_from_pose_dataset(
            dataset,
            recording_name=base_name or f"recording_{idx + 1}",
            group=group,
            fps=fps,
            source_path=str(src),
            video_path=vpath,
            split_instances=split_instances,
        )
        for rec in recs:
            unique_name = rec.name
            suffix = 2
            while unique_name in used_names:
                unique_name = f"{rec.name}_{suffix}"
                suffix += 1
            rec.name = unique_name
            used_names.add(unique_name)
            recordings.append(rec)

    if not recordings:
        raise ValueError("No valid keypoint recordings could be loaded.")
    return recordings


# ---------------------------------------------------------------------------
# Noise Calibration, Outlier Flagging, and Egocentric Alignment
# ---------------------------------------------------------------------------


def calibrate_noise_from_pairs(
    confidences: Sequence[float] | np.ndarray,
    errors_px: Sequence[float] | np.ndarray,
    *,
    target_error_px: float = 8.0,
) -> NoiseCalibrationResult:
    """Fit ``log10(error) = slope * log10(conf) + intercept`` (Keypoint-MoSeq noise calibration)."""
    c_arr = np.asarray(confidences, dtype=np.float64).ravel()
    e_arr = np.asarray(errors_px, dtype=np.float64).ravel()
    if c_arr.size != e_arr.size or c_arr.size < 2:
        raise ValueError("At least 2 matched (confidence, error) samples are required.")

    valid = np.isfinite(c_arr) & np.isfinite(e_arr) & (c_arr > 1e-6) & (e_arr > 1e-6)
    if int(np.sum(valid)) < 2:
        raise ValueError("Insufficient positive finite (confidence, error) samples.")

    x = np.log10(np.clip(c_arr[valid], 1e-6, 1.0))
    y = np.log10(np.clip(e_arr[valid], 1e-6, 1e6))
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    x_var = float(np.sum((x - x_mean) ** 2))
    if x_var <= 1e-12:
        slope = -0.5
        intercept = y_mean - slope * x_mean
        r2 = 0.0
    else:
        slope = float(np.sum((x - x_mean) * (y - y_mean)) / x_var)
        intercept = y_mean - slope * x_mean
        y_hat = slope * x + intercept
        ss_tot = float(np.sum((y - y_mean) ** 2))
        ss_res = float(np.sum((y - y_hat) ** 2))
        r2 = max(0.0, 1.0 - (ss_res / ss_tot)) if ss_tot > 1e-12 else 0.0

    # Solve target_error_px = 10^(slope * log10(conf_thr) + intercept)
    if slope < -1e-4:
        log_thr = (math.log10(max(0.5, float(target_error_px))) - intercept) / slope
        suggested = float(np.clip(10.0**log_thr, 0.1, 0.9))
    else:
        suggested = 0.5

    return NoiseCalibrationResult(
        slope=slope,
        intercept=intercept,
        r_squared=r2,
        suggested_conf_threshold=suggested,
        n_points=int(np.sum(valid)),
    )


def calibrate_noise_from_pose_datasets(
    gt_source: str | Path,
    pred_source: str | Path,
    *,
    target_error_px: float = 8.0,
) -> NoiseCalibrationResult:
    """Calibrate confidence-vs-error prior directly from ground-truth and predicted pose sources."""
    gt_ds = read_pose_dataset(gt_source)
    pred_ds = read_pose_dataset(pred_source)

    gt_by_frame = {int(f.frame_index): f for f in gt_ds.frames}
    confs: List[float] = []
    errs: List[float] = []
    for pf in pred_ds.frames:
        gf = gt_by_frame.get(int(pf.frame_index))
        if gf is None or not gf.instances or not pf.instances:
            continue
        gt_by_name = {inst.instance_name: inst for inst in gf.instances}
        for p_idx, p_inst in enumerate(pf.instances):
            g_inst = gt_by_name.get(p_inst.instance_name)
            if g_inst is None and p_idx < len(gf.instances):
                g_inst = gf.instances[p_idx]
            if g_inst is None:
                continue
            for kp_name, p_pt in p_inst.keypoints.items():
                g_pt = g_inst.keypoints.get(kp_name)
                if g_pt is None or not (p_pt.is_valid and g_pt.is_valid):
                    continue
                sc = p_pt.score
                if sc is None or not math.isfinite(float(sc)) or float(sc) <= 1e-6:
                    continue
                err = math.hypot(
                    float(p_pt.x) - float(g_pt.x), float(p_pt.y) - float(g_pt.y)
                )
                if math.isfinite(err) and err > 1e-6:
                    confs.append(float(sc))
                    errs.append(err)

    return calibrate_noise_from_pairs(confs, errs, target_error_px=target_error_px)


def _interp_1d_nan(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).copy()
    valid = np.isfinite(arr)
    if not np.any(valid):
        return np.zeros_like(arr)
    if np.all(valid):
        return arr
    idx = np.arange(arr.size, dtype=np.float64)
    return np.interp(idx, idx[valid], arr[valid])


def clean_keypoint_outliers(
    coordinates: np.ndarray,
    confidences: np.ndarray,
    *,
    conf_threshold: float = 0.5,
    outlier_scale_factor: float = 6.0,
    error_slope: float = -0.5,
    error_intercept: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flag low-confidence / MAD-spike keypoints and return ``(interp_coords, weights, outlier_mask)``."""
    coords = np.asarray(coordinates, dtype=np.float64)
    confs = np.asarray(confidences, dtype=np.float64)
    t_len, n_kps, n_dims = coords.shape

    finite_mask = np.all(np.isfinite(coords), axis=2)
    low_conf_mask = (~np.isfinite(confs)) | (confs < float(conf_threshold))
    outlier_mask = (~finite_mask) | low_conf_mask

    # Single-frame / brief-glitch jump detection via MAD of step lengths
    if t_len >= 5 and float(outlier_scale_factor) > 0.0:
        for k in range(n_kps):
            pts = coords[:, k, :]
            ok = ~outlier_mask[:, k]
            if int(np.sum(ok)) < 5:
                continue
            diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            pair_ok = ok[:-1] & ok[1:] & np.isfinite(diffs)
            if int(np.sum(pair_ok)) < 4:
                continue
            valid_d = diffs[pair_ok]
            med = float(np.median(valid_d))
            mad = float(np.median(np.abs(valid_d - med))) * 1.4826
            thresh = max(8.0, med + float(outlier_scale_factor) * max(mad, 1.0))

            # Flag spikes that deviate far from the local 5-frame median position
            for t in range(t_len):
                if not ok[t]:
                    continue
                lo = max(0, t - 2)
                hi = min(t_len, t + 3)
                neigh_idx = [j for j in range(lo, hi) if j != t and ok[j]]
                if len(neigh_idx) < 2:
                    continue
                ref = np.median(pts[neigh_idx], axis=0)
                if float(np.linalg.norm(pts[t] - ref)) > thresh:
                    outlier_mask[t, k] = True

    # Interpolate flagged coordinates for smooth initialization while assigning low weights
    cleaned = coords.copy()
    for k in range(n_kps):
        bad = outlier_mask[:, k]
        for d in range(n_dims):
            col = cleaned[:, k, d].copy()
            col[bad] = np.nan
            cleaned[:, k, d] = _interp_1d_nan(col)

    safe_conf = np.clip(np.nan_to_num(confs, nan=0.5), 1e-3, 1.0)
    if math.isfinite(float(error_slope)) and float(error_slope) < -1e-4:
        # Calibrated inverse-variance precision weight: w ∝ pred_err(conf)^(-2) = (conf^slope)^(-2)
        log_err = np.clip(
            float(error_slope) * np.log10(safe_conf) + float(error_intercept), -3.0, 3.0
        )
        ref_log_err = float(error_intercept)  # predicted log10(error) at conf = 1.0
        rel_inv_var = np.power(10.0, -2.0 * (log_err - ref_log_err))
        base_weights = np.clip(rel_inv_var, 0.05, 1.0)
    else:
        base_weights = np.clip(safe_conf, 0.1, 1.0)

    weights = np.where(outlier_mask, 0.02, base_weights)
    return cleaned, weights.astype(np.float64), outlier_mask


def align_egocentric(
    recording: KeypointRecording,
    config: KeypointMoSeqConfig,
    *,
    strict_bodyparts: bool = False,
) -> AlignedRecording:
    """Center and rotate keypoint coordinates into the animal's egocentric frame."""
    config.validate()
    bp_to_idx = {bp: idx for idx, bp in enumerate(recording.bodyparts)}
    required_bps = config.resolved_use_bodyparts()
    if strict_bodyparts:
        missing = [bp for bp in required_bps if bp not in bp_to_idx]
        if missing:
            raise ValueError(
                f"Recording '{recording.name}' is missing required model bodypart(s): "
                f"{', '.join(missing)}"
            )
    use_bps = tuple(bp for bp in required_bps if bp in bp_to_idx)
    if len(use_bps) < 2:
        raise ValueError(
            f"Recording '{recording.name}' matches fewer than 2 configured use_bodyparts."
        )
    use_idx = [bp_to_idx[bp] for bp in use_bps]
    use_map = {bp: i for i, bp in enumerate(use_bps)}

    raw_coords = recording.coordinates[:, use_idx, :]
    raw_confs = recording.confidences[:, use_idx]
    cleaned, obs_weights, outlier_mask = clean_keypoint_outliers(
        raw_coords,
        raw_confs,
        conf_threshold=config.conf_threshold,
        outlier_scale_factor=config.outlier_scale_factor,
        error_slope=config.error_slope,
        error_intercept=config.error_intercept,
    )

    t_len, n_kps, n_dims = cleaned.shape
    w_sum = np.maximum(1e-6, np.sum(obs_weights, axis=1, keepdims=True))
    centroid = np.sum(cleaned * obs_weights[:, :, None], axis=1) / w_sum  # (T, D)

    ant_idx = [use_map[bp] for bp in config.anterior_bodyparts if bp in use_map]
    post_idx = [use_map[bp] for bp in config.posterior_bodyparts if bp in use_map]
    if not ant_idx or not post_idx:
        ant_names, post_names = infer_anterior_posterior_bodyparts(use_bps)
        ant_idx = [use_map[bp] for bp in ant_names if bp in use_map] or [0]
        post_idx = [use_map[bp] for bp in post_names if bp in use_map] or [n_kps - 1]

    ant_xy = np.mean(cleaned[:, ant_idx, :2], axis=1)
    post_xy = np.mean(cleaned[:, post_idx, :2], axis=1)
    vec = ant_xy - post_xy
    norms = np.linalg.norm(vec, axis=1)
    heading = np.full((t_len,), np.nan, dtype=np.float64)
    good_h = norms > 1e-4
    heading[good_h] = np.arctan2(vec[good_h, 1], vec[good_h, 0])

    if not np.any(good_h):
        heading = np.zeros((t_len,), dtype=np.float64)
    else:
        # Interpolate circularly via cos/sin
        cos_h = _interp_1d_nan(np.where(good_h, np.cos(heading), np.nan))
        sin_h = _interp_1d_nan(np.where(good_h, np.sin(heading), np.nan))
        heading = np.arctan2(sin_h, cos_h)

    centered = cleaned - centroid[:, None, :]
    cos_t = np.cos(heading)
    sin_t = np.sin(heading)
    ego = centered.copy()
    ego[:, :, 0] = (
        centered[:, :, 0] * cos_t[:, None] + centered[:, :, 1] * sin_t[:, None]
    )
    ego[:, :, 1] = (
        -centered[:, :, 0] * sin_t[:, None] + centered[:, :, 1] * cos_t[:, None]
    )

    # Whole-body linear & angular velocities using frame spacing
    fps = float(recording.fps or config.fps or 30.0)
    dt_frames = np.diff(recording.frames.astype(np.float64))
    dt_frames = np.where(dt_frames > 0.0, dt_frames, 1.0)
    dt_s = dt_frames / max(1.0, fps)

    step_xy = np.linalg.norm(np.diff(centroid[:, :2], axis=0), axis=1)
    lin_vel = np.zeros((t_len,), dtype=np.float64)
    if t_len > 1:
        lin_vel[1:] = step_xy / dt_s
        lin_vel[0] = lin_vel[1]

    unwrapped = np.unwrap(heading)
    ang_vel = np.zeros((t_len,), dtype=np.float64)
    if t_len > 1:
        ang_vel[1:] = np.diff(unwrapped) / dt_s
        ang_vel[0] = ang_vel[1]

    return AlignedRecording(
        name=recording.name,
        group=recording.group,
        fps=fps,
        frames=recording.frames.copy(),
        use_bodyparts=use_bps,
        ego_coords=ego,
        obs_weights=obs_weights,
        outlier_mask=outlier_mask,
        centroid=centroid,
        heading=heading,
        linear_velocity=lin_vel,
        angular_velocity=ang_vel,
        raw_coords=raw_coords,
        raw_confidences=raw_confs,
        source_path=recording.source_path,
        video_path=recording.video_path,
    )


# ---------------------------------------------------------------------------
# PCA on Egocentric Coordinates
# ---------------------------------------------------------------------------


@dataclass
class KeypointPCAModel:
    """SVD PCA model on centered egocentric keypoint coordinates."""

    use_bodyparts: Tuple[str, ...]
    num_dims: int
    mean: np.ndarray  # (K*D,)
    components: np.ndarray  # (C, K*D) rows are unit PC vectors
    explained_variance: np.ndarray  # (C,)
    explained_variance_ratio: np.ndarray  # (C,)
    cumulative_variance_ratio: np.ndarray  # (C,)
    recommended_latent_dim: int

    def transform(
        self, ego_flat: np.ndarray, *, n_components: Optional[int] = None
    ) -> np.ndarray:
        arr = np.asarray(ego_flat, dtype=np.float64)
        k = (
            self.components.shape[0]
            if n_components is None
            else max(1, min(int(n_components), self.components.shape[0]))
        )
        return (arr - self.mean[None, :]) @ self.components[:k].T

    def inverse_transform(self, latent: np.ndarray) -> np.ndarray:
        z = np.asarray(latent, dtype=np.float64)
        k = min(z.shape[1], self.components.shape[0])
        return self.mean[None, :] + z[:, :k] @ self.components[:k]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "annolid_keypoint_moseq_pca/v1",
            "use_bodyparts": list(self.use_bodyparts),
            "num_dims": int(self.num_dims),
            "mean": [float(v) for v in self.mean.tolist()],
            "components": [[float(v) for v in row] for row in self.components.tolist()],
            "explained_variance": [float(v) for v in self.explained_variance.tolist()],
            "explained_variance_ratio": [
                float(v) for v in self.explained_variance_ratio.tolist()
            ],
            "cumulative_variance_ratio": [
                float(v) for v in self.cumulative_variance_ratio.tolist()
            ],
            "recommended_latent_dim": int(self.recommended_latent_dim),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "KeypointPCAModel":
        return cls(
            use_bodyparts=tuple(str(b) for b in data["use_bodyparts"]),
            num_dims=int(data.get("num_dims", 2)),
            mean=np.asarray(data["mean"], dtype=np.float64),
            components=np.asarray(data["components"], dtype=np.float64),
            explained_variance=np.asarray(data["explained_variance"], dtype=np.float64),
            explained_variance_ratio=np.asarray(
                data["explained_variance_ratio"], dtype=np.float64
            ),
            cumulative_variance_ratio=np.asarray(
                data["cumulative_variance_ratio"], dtype=np.float64
            ),
            recommended_latent_dim=int(data["recommended_latent_dim"]),
        )

    def save_json(self, path: str | Path) -> Path:
        dst = Path(path).expanduser().resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(dst, self.to_dict())
        return dst

    @classmethod
    def load_json(cls, path: str | Path) -> "KeypointPCAModel":
        import json

        src = Path(path).expanduser().resolve()
        return cls.from_dict(json.loads(src.read_text(encoding="utf-8")))


def fit_keypoint_pca(
    aligned_recordings: Sequence[AlignedRecording],
    *,
    variance_threshold: float = 0.90,
) -> KeypointPCAModel:
    """Fit SVD PCA across all aligned egocentric keypoint frames."""
    if not aligned_recordings:
        raise ValueError("At least one aligned recording is required to fit PCA.")
    use_bps = aligned_recordings[0].use_bodyparts
    n_dims = int(aligned_recordings[0].ego_coords.shape[2])
    stacked = np.concatenate(
        [rec.flattened_ego() for rec in aligned_recordings], axis=0
    )
    if stacked.shape[0] < 3:
        raise ValueError("At least 3 frames are required to fit PCA.")

    mean_vec = np.mean(stacked, axis=0)
    centered = stacked - mean_vec[None, :]
    _u, s, vt = np.linalg.svd(centered, full_matrices=False)
    eigvals = (s * s) / max(1.0, float(stacked.shape[0] - 1))
    total_var = float(np.sum(eigvals))
    if total_var <= 1e-12:
        var_ratio = np.zeros_like(eigvals)
        var_ratio[0] = 1.0
    else:
        var_ratio = eigvals / total_var
    cum_ratio = np.cumsum(var_ratio)

    # Keep non-trivial PCs (up to 2*K - 3 theoretical egocentric DOF, at least 2)
    max_comp = min(vt.shape[0], max(2, stacked.shape[1]))
    hits = np.where(cum_ratio[:max_comp] >= float(variance_threshold))[0]
    rec_dim = int(hits[0] + 1) if hits.size > 0 else max_comp
    rec_dim = max(2, min(rec_dim, min(10, max_comp)))

    return KeypointPCAModel(
        use_bodyparts=use_bps,
        num_dims=n_dims,
        mean=mean_vec,
        components=vt[:max_comp].copy(),
        explained_variance=eigvals[:max_comp].copy(),
        explained_variance_ratio=var_ratio[:max_comp].copy(),
        cumulative_variance_ratio=cum_ratio[:max_comp].copy(),
        recommended_latent_dim=rec_dim,
    )


def compute_pc_pose_modes(
    pca: KeypointPCAModel,
    pc_index: int = 0,
    *,
    sigma_scale: float = 2.0,
) -> Dict[str, np.ndarray]:
    """Return ``mean``, ``plus``, and ``minus`` egocentric skeletons ``(K, D)`` for a PC."""
    n_kps = len(pca.use_bodyparts)
    n_dims = int(pca.num_dims)
    idx = max(0, min(int(pc_index), pca.components.shape[0] - 1))
    std = math.sqrt(max(1e-9, float(pca.explained_variance[idx])))
    delta = float(sigma_scale) * std * pca.components[idx]
    mean_pose = pca.mean.reshape(n_kps, n_dims)
    plus_pose = (pca.mean + delta).reshape(n_kps, n_dims)
    minus_pose = (pca.mean - delta).reshape(n_kps, n_dims)
    return {
        "mean": mean_pose,
        "plus": plus_pose,
        "minus": minus_pose,
    }


# ---------------------------------------------------------------------------
# Sticky AR-HMM + Full Student-t SLDS Core Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MoSeqFitHistoryPoint:
    """Single iteration telemetry record during AR-HMM or Full SLDS fitting."""

    stage: str  # "ar_hmm" or "full_slds"
    iteration: int
    log_likelihood: float
    active_states: int
    median_duration_frames: float
    mean_outlier_weight: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "iteration": int(self.iteration),
            "log_likelihood": round(float(self.log_likelihood), 4),
            "active_states": int(self.active_states),
            "median_duration_frames": round(float(self.median_duration_frames), 3),
            "mean_outlier_weight": round(float(self.mean_outlier_weight), 4),
        }


@dataclass
class KeypointMoSeqModel:
    """Fitted Sticky AR-HMM / Student-t SLDS Keypoint-MoSeq model checkpoint."""

    config: KeypointMoSeqConfig
    pca: KeypointPCAModel
    latent_dim: int
    nlags: int
    num_states: int
    ar_weights: np.ndarray  # (K, L*d + 1, d)
    ar_covs: np.ndarray  # (K, d, d)
    init_probs: np.ndarray  # (K,)
    trans_probs: np.ndarray  # (K, K)
    beta_weights: np.ndarray  # (K,)
    obs_sigma2: np.ndarray  # (K_use,) per-keypoint baseline variance
    active_state_ids: Tuple[int, ...] = ()
    aux_mean: Optional[np.ndarray] = None  # optional velocity channel normalization
    aux_std: Optional[np.ndarray] = None
    stage: str = "full_slds"

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "schema": "annolid_keypoint_moseq_model/v1",
            "stage": self.stage,
            "config": self.config.to_yaml_dict(),
            "pca": self.pca.to_dict(),
            "latent_dim": int(self.latent_dim),
            "nlags": int(self.nlags),
            "num_states": int(self.num_states),
            "ar_weights": self.ar_weights.tolist(),
            "ar_covs": self.ar_covs.tolist(),
            "init_probs": self.init_probs.tolist(),
            "trans_probs": self.trans_probs.tolist(),
            "beta_weights": self.beta_weights.tolist(),
            "obs_sigma2": self.obs_sigma2.tolist(),
            "active_state_ids": [int(i) for i in self.active_state_ids],
        }
        if self.aux_mean is not None and self.aux_std is not None:
            payload["aux_mean"] = self.aux_mean.tolist()
            payload["aux_std"] = self.aux_std.tolist()
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "KeypointMoSeqModel":
        aux_mean = (
            np.asarray(data["aux_mean"], dtype=np.float64)
            if data.get("aux_mean") is not None
            else None
        )
        aux_std = (
            np.asarray(data["aux_std"], dtype=np.float64)
            if data.get("aux_std") is not None
            else None
        )
        return cls(
            config=KeypointMoSeqConfig.from_yaml_dict(data["config"]),
            pca=KeypointPCAModel.from_dict(data["pca"]),
            latent_dim=int(data["latent_dim"]),
            nlags=int(data["nlags"]),
            num_states=int(data["num_states"]),
            ar_weights=np.asarray(data["ar_weights"], dtype=np.float64),
            ar_covs=np.asarray(data["ar_covs"], dtype=np.float64),
            init_probs=np.asarray(data["init_probs"], dtype=np.float64),
            trans_probs=np.asarray(data["trans_probs"], dtype=np.float64),
            beta_weights=np.asarray(data["beta_weights"], dtype=np.float64),
            obs_sigma2=np.asarray(data["obs_sigma2"], dtype=np.float64),
            active_state_ids=tuple(int(i) for i in data.get("active_state_ids", ())),
            aux_mean=aux_mean,
            aux_std=aux_std,
            stage=str(data.get("stage", "full_slds")),
        )

    def save_json(self, path: str | Path) -> Path:
        dst = Path(path).expanduser().resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(dst, self.to_dict())
        return dst

    @classmethod
    def load_json(cls, path: str | Path) -> "KeypointMoSeqModel":
        import json

        src = Path(path).expanduser().resolve()
        return cls.from_dict(json.loads(src.read_text(encoding="utf-8")))


@dataclass
class MoSeqFitResult:
    """Output bundle from AR-HMM / Full SLDS fitting or model application."""

    model: KeypointMoSeqModel
    syllables: Dict[str, np.ndarray]  # rec_name -> (T,) int64
    latent_states: Dict[str, np.ndarray]  # rec_name -> (T, d_pose) float64
    denoised_ego_coords: Dict[str, np.ndarray]  # rec_name -> (T, K_use, D) float64
    outlier_weights: Dict[str, np.ndarray]  # rec_name -> (T, K_use) float64
    history: List[MoSeqFitHistoryPoint] = field(default_factory=list)
    cancelled: bool = False


@dataclass(frozen=True)
class KappaScanPoint:
    """Summary of one candidate ``kappa`` tested during a Kappa Scan."""

    kappa: float
    log10_kappa: float
    median_duration_frames: float
    median_duration_ms: float
    mean_duration_ms: float
    active_states: int
    log_likelihood: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kappa": float(self.kappa),
            "log10_kappa": round(float(self.log10_kappa), 4),
            "median_duration_frames": round(float(self.median_duration_frames), 3),
            "median_duration_ms": round(float(self.median_duration_ms), 2),
            "mean_duration_ms": round(float(self.mean_duration_ms), 2),
            "active_states": int(self.active_states),
            "log_likelihood": round(float(self.log_likelihood), 4),
        }


@dataclass
class KappaScanReport:
    """Results of a logarithmic ``kappa`` sweep with recommended target-duration ``kappa``."""

    target_duration_ms: float
    fps: float
    points: Tuple[KappaScanPoint, ...]
    recommended_kappa: float
    cancelled: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "annolid_keypoint_moseq_kappa_scan/v1",
            "target_duration_ms": float(self.target_duration_ms),
            "fps": float(self.fps),
            "recommended_kappa": float(self.recommended_kappa),
            "cancelled": bool(self.cancelled),
            "points": [p.to_dict() for p in self.points],
        }


# ---------------------------------------------------------------------------
# Feature Extraction & Usage Reindexing Helpers
# ---------------------------------------------------------------------------


def _ensure_recording_matches_pca(
    rec: AlignedRecording, pca: KeypointPCAModel
) -> AlignedRecording:
    """Validate and (if needed) reorder bodyparts of ``rec`` to match ``pca.use_bodyparts``."""
    if int(rec.ego_coords.shape[2]) != int(pca.num_dims):
        raise ValueError(
            f"Recording '{rec.name}' has {rec.ego_coords.shape[2]}D coordinates, "
            f"but model PCA expects {pca.num_dims}D."
        )
    if tuple(rec.use_bodyparts) == tuple(pca.use_bodyparts):
        return rec
    rec_map = {bp: idx for idx, bp in enumerate(rec.use_bodyparts)}
    missing = [bp for bp in pca.use_bodyparts if bp not in rec_map]
    if missing:
        raise ValueError(
            f"Recording '{rec.name}' is missing required PCA bodypart(s): {', '.join(missing)}"
        )
    order = [rec_map[bp] for bp in pca.use_bodyparts]
    return AlignedRecording(
        name=rec.name,
        group=rec.group,
        fps=rec.fps,
        frames=rec.frames,
        use_bodyparts=tuple(pca.use_bodyparts),
        ego_coords=rec.ego_coords[:, order, :],
        obs_weights=rec.obs_weights[:, order],
        outlier_mask=rec.outlier_mask[:, order],
        centroid=rec.centroid,
        heading=rec.heading,
        linear_velocity=rec.linear_velocity,
        angular_velocity=rec.angular_velocity,
        raw_coords=rec.raw_coords[:, order, :],
        raw_confidences=rec.raw_confidences[:, order],
        source_path=rec.source_path,
        video_path=rec.video_path,
    )


def _extract_feature_sequences(
    aligned_recordings: Sequence[AlignedRecording],
    pca: KeypointPCAModel,
    *,
    latent_dim: int,
    include_velocity_channels: bool = False,
    aux_mean: Optional[np.ndarray] = None,
    aux_std: Optional[np.ndarray] = None,
) -> Tuple[List[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    checked = [_ensure_recording_matches_pca(rec, pca) for rec in aligned_recordings]
    pose_seqs = [
        pca.transform(rec.flattened_ego(), n_components=latent_dim) for rec in checked
    ]
    if not include_velocity_channels:
        return pose_seqs, None, None

    aux_raw = [
        np.column_stack([rec.linear_velocity, rec.angular_velocity]) for rec in checked
    ]
    if aux_mean is None or aux_std is None:
        stacked = np.concatenate(aux_raw, axis=0)
        aux_mean = np.mean(stacked, axis=0)
        aux_std = np.std(stacked, axis=0)
        aux_std = np.where(aux_std > 1e-6, aux_std, 1.0)
        pose_scale = float(math.sqrt(max(1e-4, float(pca.explained_variance[0]))))
        aux_std = aux_std / max(1e-3, 0.5 * pose_scale)

    combined = [
        np.concatenate([p, (a - aux_mean[None, :]) / aux_std[None, :]], axis=1)
        for p, a in zip(pose_seqs, aux_raw)
    ]
    return combined, aux_mean, aux_std


def _reindex_model_and_sequences(
    model: KeypointMoSeqModel,
    syllables: Dict[str, np.ndarray],
) -> Tuple[KeypointMoSeqModel, Dict[str, np.ndarray]]:
    """Reorder syllable IDs ``0, 1, 2, ...`` by descending total frame usage."""
    k_states = model.num_states
    counts = np.zeros((k_states,), dtype=np.int64)
    for seq in syllables.values():
        if seq.size > 0:
            counts += np.bincount(seq, minlength=k_states)[:k_states]

    order = np.argsort(-counts, kind="stable")
    inv_map = np.empty((k_states,), dtype=np.int64)
    for new_i, old_i in enumerate(order):
        inv_map[int(old_i)] = int(new_i)

    reindexed_model = KeypointMoSeqModel(
        config=model.config,
        pca=model.pca,
        latent_dim=model.latent_dim,
        nlags=model.nlags,
        num_states=k_states,
        ar_weights=model.ar_weights[order],
        ar_covs=model.ar_covs[order],
        init_probs=model.init_probs[order],
        trans_probs=model.trans_probs[np.ix_(order, order)],
        beta_weights=model.beta_weights[order],
        obs_sigma2=model.obs_sigma2.copy(),
        active_state_ids=tuple(
            int(new_i) for new_i, old_i in enumerate(order) if int(counts[old_i]) > 0
        ),
        aux_mean=None if model.aux_mean is None else model.aux_mean.copy(),
        aux_std=None if model.aux_std is None else model.aux_std.copy(),
        stage=model.stage,
    )
    reindexed_seqs = {name: inv_map[seq] for name, seq in syllables.items()}
    return reindexed_model, reindexed_seqs


# ---------------------------------------------------------------------------
# Public Modeling Entrypoints
# ---------------------------------------------------------------------------


def fit_arhmm(
    aligned_recordings: Sequence[AlignedRecording],
    pca: KeypointPCAModel,
    config: KeypointMoSeqConfig,
    *,
    num_iters: Optional[int] = None,
    reindex: bool = True,
    progress_callback: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> MoSeqFitResult:
    """Fit Stage-1 Sticky AR-HMM directly on egocentric PCA latent trajectories."""
    config.validate()
    d_pose = max(1, min(int(config.latent_dim), pca.components.shape[0]))
    nlags = max(1, int(config.nlags))
    n_iters = max(1, int(config.ar_iters if num_iters is None else num_iters))

    xs, aux_mean, aux_std = _extract_feature_sequences(
        aligned_recordings,
        pca,
        latent_dim=d_pose,
        include_velocity_channels=config.include_velocity_channels,
    )
    d_total = xs[0].shape[1]
    total_frames = sum(x.shape[0] for x in xs)
    k_states = max(2, min(int(config.num_states), max(2, total_frames // 8)))

    phis = [
        _build_lag_matrix_segmented(x, rec.frames, nlags)
        for rec, x in zip(aligned_recordings, xs)
    ]
    frames_map = {rec.name: rec.frames for rec in aligned_recordings}
    all_x = np.concatenate(xs, axis=0)
    prior_cov = np.cov(all_x.T) if all_x.shape[0] > d_total else np.eye(d_total)
    if np.ndim(prior_cov) == 0:
        prior_cov = np.array([[float(prior_cov)]], dtype=np.float64)
    prior_cov = 0.5 * (prior_cov + prior_cov.T) + 1e-3 * np.eye(d_total)

    # Initialize clusters using standardized pose + within-segment first difference
    vel_feats = []
    for rec, x in zip(aligned_recordings, xs):
        dx = np.zeros_like(x)
        for lo, hi in _split_contiguous_segments(rec.frames):
            if hi - lo > 1:
                dx[lo + 1 : hi] = x[lo + 1 : hi] - x[lo : hi - 1]
        vel_feats.append(np.concatenate([x, 2.0 * dx], axis=1))
    init_feat = np.concatenate(vel_feats, axis=0)
    init_std = np.std(init_feat, axis=0, keepdims=True)
    init_std = np.where(init_std > 1e-6, init_std, 1.0)
    init_labels_flat = _kmeans_pp_init(
        (init_feat - np.mean(init_feat, axis=0, keepdims=True)) / init_std,
        k_states,
        seed=config.seed,
    )

    gammas: List[np.ndarray] = []
    offset = 0
    for x in xs:
        lbl = init_labels_flat[offset : offset + x.shape[0]]
        offset += x.shape[0]
        g = np.full((x.shape[0], k_states), 0.05 / float(k_states), dtype=np.float64)
        g[np.arange(x.shape[0]), lbl] += 0.95
        g /= np.sum(g, axis=1, keepdims=True)
        gammas.append(g)

    ar_weights, ar_covs = _m_step_ar_parameters(
        xs,
        phis,
        gammas,
        prior_cov=prior_cov,
        s0_scale=config.s0_scale,
        k0_scale=config.k0_scale,
    )
    init_probs = np.full((k_states,), 1.0 / float(k_states), dtype=np.float64)
    beta_weights = init_probs.copy()
    stay_mass = float(config.kappa) + float(config.alpha) / float(k_states)
    off_mass = float(config.alpha) / float(k_states)
    trans_probs = np.full((k_states, k_states), off_mass, dtype=np.float64)
    trans_probs[np.diag_indices(k_states)] = stay_mass
    trans_probs /= np.sum(trans_probs, axis=1, keepdims=True)

    history: List[MoSeqFitHistoryPoint] = []
    cancelled = False
    syllables: Dict[str, np.ndarray] = {}

    for it in range(1, n_iters + 1):
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break

        new_gammas: List[np.ndarray] = []
        xi_sums: List[np.ndarray] = []
        init_gamma_sums: List[np.ndarray] = []
        total_ll = 0.0
        for rec, x, phi in zip(aligned_recordings, xs, phis):
            log_emit = _ar_log_emissions(x, phi, ar_weights, ar_covs)
            g, xi, init_g, ll = _forward_backward_segmented(
                log_emit, rec.frames, init_probs, trans_probs
            )
            new_gammas.append(g)
            xi_sums.append(xi)
            init_gamma_sums.append(init_g)
            total_ll += ll
            syllables[rec.name] = _viterbi_decode_segmented(
                log_emit, rec.frames, init_probs, trans_probs
            )

        gammas = new_gammas
        ar_weights, ar_covs = _m_step_ar_parameters(
            xs,
            phis,
            gammas,
            prior_cov=prior_cov,
            s0_scale=config.s0_scale,
            k0_scale=config.k0_scale,
        )
        init_probs, trans_probs, beta_weights = _m_step_sticky_hdp_transitions(
            gammas,
            xi_sums,
            init_gamma_sums,
            alpha=config.alpha,
            gamma_conc=config.gamma,
            kappa=config.kappa,
        )

        active_set = {
            int(s) for seq in syllables.values() for s in np.unique(seq).tolist()
        }
        med_dur = _median_bout_duration_frames(syllables, frames_map)
        pt = MoSeqFitHistoryPoint(
            stage="ar_hmm",
            iteration=it,
            log_likelihood=total_ll / max(1, total_frames),
            active_states=len(active_set),
            median_duration_frames=med_dur,
        )
        history.append(pt)
        if progress_callback is not None:
            progress_callback(
                it,
                n_iters,
                {
                    "log_likelihood": pt.log_likelihood,
                    "active_states": float(pt.active_states),
                    "median_duration_frames": pt.median_duration_frames,
                },
            )

    # Compute baseline observation noise per keypoint
    n_kps = len(pca.use_bodyparts)
    n_dims = int(pca.num_dims)
    sq_errs: List[np.ndarray] = []
    denoised_ego: Dict[str, np.ndarray] = {}
    latent_pose_map: Dict[str, np.ndarray] = {}
    outlier_weight_map: Dict[str, np.ndarray] = {}

    for rec, x in zip(aligned_recordings, xs):
        x_pose = x[:, :d_pose]
        latent_pose_map[rec.name] = x_pose
        recon = pca.inverse_transform(x_pose).reshape(rec.ego_coords.shape)
        denoised_ego[rec.name] = recon
        outlier_weight_map[rec.name] = rec.obs_weights.copy()
        diff2 = np.sum((rec.ego_coords - recon) ** 2, axis=2) / float(n_dims)
        sq_errs.append(diff2)

    stacked_err = np.concatenate(sq_errs, axis=0)
    obs_sigma2 = np.maximum(0.25, np.median(stacked_err, axis=0))
    if obs_sigma2.shape != (n_kps,):
        obs_sigma2 = np.ones((n_kps,), dtype=np.float64)

    model = KeypointMoSeqModel(
        config=config,
        pca=pca,
        latent_dim=d_pose,
        nlags=nlags,
        num_states=k_states,
        ar_weights=ar_weights,
        ar_covs=ar_covs,
        init_probs=init_probs,
        trans_probs=trans_probs,
        beta_weights=beta_weights,
        obs_sigma2=obs_sigma2,
        active_state_ids=tuple(
            sorted(
                {int(s) for seq in syllables.values() for s in np.unique(seq).tolist()}
            )
        ),
        aux_mean=aux_mean,
        aux_std=aux_std,
        stage="ar_hmm",
    )

    if reindex and syllables:
        model, syllables = _reindex_model_and_sequences(model, syllables)

    return MoSeqFitResult(
        model=model,
        syllables=syllables,
        latent_states=latent_pose_map,
        denoised_ego_coords=denoised_ego,
        outlier_weights=outlier_weight_map,
        history=history,
        cancelled=cancelled,
    )


def fit_full_moseq(
    aligned_recordings: Sequence[AlignedRecording],
    pca: KeypointPCAModel,
    config: KeypointMoSeqConfig,
    *,
    ar_result: Optional[MoSeqFitResult] = None,
    ar_iters: Optional[int] = None,
    full_iters: Optional[int] = None,
    reindex: bool = True,
    progress_callback: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> MoSeqFitResult:
    """Fit full 2-stage Keypoint-MoSeq (Stage 1 AR-HMM + Stage 2 Student-t SLDS smoothing)."""
    config.validate()
    n_ar = max(1, int(config.ar_iters if ar_iters is None else ar_iters))
    n_full = max(1, int(config.full_iters if full_iters is None else full_iters))
    total_steps = (0 if ar_result is not None else n_ar) + n_full

    if ar_result is None:

        def _ar_cb(cur: int, _tot: int, metrics: Dict[str, float]) -> None:
            if progress_callback is not None:
                progress_callback(cur, total_steps, metrics)

        ar_result = fit_arhmm(
            aligned_recordings,
            pca,
            config,
            num_iters=n_ar,
            reindex=False,
            progress_callback=_ar_cb,
            cancel_event=cancel_event,
        )
        if ar_result.cancelled:
            if reindex and ar_result.syllables:
                m, s = _reindex_model_and_sequences(
                    ar_result.model, ar_result.syllables
                )
                ar_result.model = m
                ar_result.syllables = s
            return ar_result

    model = ar_result.model
    d_pose = model.latent_dim
    nlags = model.nlags
    k_states = model.num_states
    n_kps = len(pca.use_bodyparts)
    n_dims = int(pca.num_dims)
    nu = float(config.student_t_nu)
    pca_basis = pca.components[:d_pose].T  # (K*D, d_pose)

    # Extract current feature sequences
    xs_full, aux_mean, aux_std = _extract_feature_sequences(
        aligned_recordings,
        pca,
        latent_dim=d_pose,
        include_velocity_channels=config.include_velocity_channels,
        aux_mean=model.aux_mean,
        aux_std=model.aux_std,
    )
    xs_pose = [ar_result.latent_states[rec.name].copy() for rec in aligned_recordings]
    aux_blocks = [
        x[:, d_pose:].copy() if x.shape[1] > d_pose else np.empty((x.shape[0], 0))
        for x in xs_full
    ]

    all_x = np.concatenate(xs_full, axis=0)
    d_total = all_x.shape[1]
    prior_cov = np.cov(all_x.T) if all_x.shape[0] > d_total else np.eye(d_total)
    if np.ndim(prior_cov) == 0:
        prior_cov = np.array([[float(prior_cov)]], dtype=np.float64)
    prior_cov = 0.5 * (prior_cov + prior_cov.T) + 1e-3 * np.eye(d_total)

    ar_weights = model.ar_weights.copy()
    ar_covs = model.ar_covs.copy()
    init_probs = model.init_probs.copy()
    trans_probs = model.trans_probs.copy()
    beta_weights = model.beta_weights.copy()
    obs_sigma2 = model.obs_sigma2.copy()

    syllables = {k: v.copy() for k, v in ar_result.syllables.items()}
    outlier_weights = {rec.name: rec.obs_weights.copy() for rec in aligned_recordings}
    history = list(ar_result.history)
    total_frames = sum(rec.frames.size for rec in aligned_recordings)
    step_offset = 0 if len(history) == 0 else len(history)
    cancelled = False

    for it in range(1, n_full + 1):
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break

        # 2a. Update per-frame, per-keypoint Student-t precision weights & baseline sigma2
        weighted_sq_err = np.zeros((n_kps,), dtype=np.float64)
        weight_totals = np.zeros((n_kps,), dtype=np.float64)
        prec_flats: List[np.ndarray] = []
        mean_u_acc: List[float] = []

        for idx, rec in enumerate(aligned_recordings):
            x_pose = xs_pose[idx]
            recon_flat = pca.inverse_transform(x_pose)  # (T, K*D)
            recon_3d = recon_flat.reshape(rec.ego_coords.shape)
            err2 = np.sum((rec.ego_coords - recon_3d) ** 2, axis=2)  # (T, K)

            # Student-t expected precision scale u_{t,k} = (nu + D) / (nu + err2 / sigma2)
            denom = nu + err2 / np.maximum(0.25, obs_sigma2[None, :])
            u_tk = (nu + float(n_dims)) / np.maximum(1e-6, denom)
            u_tk = np.clip(u_tk, 1e-3, 4.0)
            eff_w = np.clip(rec.obs_weights * u_tk, 1e-4, 4.0)
            outlier_weights[rec.name] = eff_w
            mean_u_acc.append(float(np.mean(np.minimum(1.0, u_tk))))

            weighted_sq_err += np.sum(eff_w * err2, axis=0)
            weight_totals += np.sum(eff_w, axis=0) * float(n_dims)

            prec_kp = eff_w / np.maximum(0.25, obs_sigma2[None, :])  # (T, K)
            prec_flat = np.repeat(prec_kp, n_dims, axis=1)  # (T, K*D)
            prec_flats.append(prec_flat)

        obs_sigma2 = np.maximum(0.25, weighted_sq_err / np.maximum(1.0, weight_totals))

        # 2b. Information-form Kalman / RTS smoother for continuous latent pose x_t
        ar_weights_pose = ar_weights[:, :, :d_pose]
        # Extract pose-only lag slices from AR weights when velocity channels are present
        if d_total > d_pose:
            pose_weight_slices = np.zeros(
                (k_states, nlags * d_pose + 1, d_pose), dtype=np.float64
            )
            for lag in range(nlags):
                pose_weight_slices[:, lag * d_pose : (lag + 1) * d_pose, :] = (
                    ar_weights[:, lag * d_total : lag * d_total + d_pose, :d_pose]
                )
            pose_weight_slices[:, -1, :] = ar_weights[:, -1, :d_pose]
            ar_covs_pose = ar_covs[:, :d_pose, :d_pose]
        else:
            pose_weight_slices = ar_weights_pose
            ar_covs_pose = ar_covs

        new_xs_pose: List[np.ndarray] = []
        new_xs_full: List[np.ndarray] = []
        for idx, rec in enumerate(aligned_recordings):
            sm_pose = _kalman_rts_smooth_pose_segmented(
                ego_flat=rec.flattened_ego(),
                obs_precision_flat=prec_flats[idx],
                states=syllables[rec.name],
                frames=rec.frames,
                pca_mean=pca.mean,
                pca_basis=pca_basis,
                ar_weights_pose=pose_weight_slices,
                ar_covs_pose=ar_covs_pose,
                x_prev=xs_pose[idx],
                nlags=nlags,
            )
            new_xs_pose.append(sm_pose)
            if aux_blocks[idx].shape[1] > 0:
                new_xs_full.append(np.concatenate([sm_pose, aux_blocks[idx]], axis=1))
            else:
                new_xs_full.append(sm_pose)

        xs_pose = new_xs_pose
        xs_full = new_xs_full

        # 2c. Discrete syllable E-step + AR & Sticky HDP-HMM M-step on denoised trajectories
        phis = [
            _build_lag_matrix_segmented(x, rec.frames, nlags)
            for rec, x in zip(aligned_recordings, xs_full)
        ]
        frames_map = {rec.name: rec.frames for rec in aligned_recordings}
        gammas: List[np.ndarray] = []
        xi_sums: List[np.ndarray] = []
        init_gamma_sums: List[np.ndarray] = []
        total_ll = 0.0
        for rec, x, phi in zip(aligned_recordings, xs_full, phis):
            log_emit = _ar_log_emissions(x, phi, ar_weights, ar_covs)
            g, xi, init_g, ll = _forward_backward_segmented(
                log_emit, rec.frames, init_probs, trans_probs
            )
            gammas.append(g)
            xi_sums.append(xi)
            init_gamma_sums.append(init_g)
            total_ll += ll
            syllables[rec.name] = _viterbi_decode_segmented(
                log_emit, rec.frames, init_probs, trans_probs
            )

        ar_weights, ar_covs = _m_step_ar_parameters(
            xs_full,
            phis,
            gammas,
            prior_cov=prior_cov,
            s0_scale=config.s0_scale,
            k0_scale=config.k0_scale,
        )
        init_probs, trans_probs, beta_weights = _m_step_sticky_hdp_transitions(
            gammas,
            xi_sums,
            init_gamma_sums,
            alpha=config.alpha,
            gamma_conc=config.gamma,
            kappa=config.kappa,
        )

        active_set = {
            int(s) for seq in syllables.values() for s in np.unique(seq).tolist()
        }
        med_dur = _median_bout_duration_frames(syllables, frames_map)
        mean_u = float(np.mean(mean_u_acc)) if mean_u_acc else 1.0
        pt = MoSeqFitHistoryPoint(
            stage="full_slds",
            iteration=step_offset + it,
            log_likelihood=total_ll / max(1, total_frames),
            active_states=len(active_set),
            median_duration_frames=med_dur,
            mean_outlier_weight=mean_u,
        )
        history.append(pt)
        if progress_callback is not None:
            progress_callback(
                step_offset + it,
                max(total_steps, step_offset + n_full),
                {
                    "log_likelihood": pt.log_likelihood,
                    "active_states": float(pt.active_states),
                    "median_duration_frames": pt.median_duration_frames,
                    "mean_outlier_weight": pt.mean_outlier_weight,
                },
            )

    latent_pose_map: Dict[str, np.ndarray] = {}
    denoised_ego: Dict[str, np.ndarray] = {}
    for idx, rec in enumerate(aligned_recordings):
        latent_pose_map[rec.name] = xs_pose[idx]
        denoised_ego[rec.name] = pca.inverse_transform(xs_pose[idx]).reshape(
            rec.ego_coords.shape
        )

    final_model = KeypointMoSeqModel(
        config=config,
        pca=pca,
        latent_dim=d_pose,
        nlags=nlags,
        num_states=k_states,
        ar_weights=ar_weights,
        ar_covs=ar_covs,
        init_probs=init_probs,
        trans_probs=trans_probs,
        beta_weights=beta_weights,
        obs_sigma2=obs_sigma2,
        active_state_ids=tuple(
            sorted(
                {int(s) for seq in syllables.values() for s in np.unique(seq).tolist()}
            )
        ),
        aux_mean=aux_mean,
        aux_std=aux_std,
        stage="full_slds",
    )

    if reindex and syllables:
        final_model, syllables = _reindex_model_and_sequences(final_model, syllables)

    return MoSeqFitResult(
        model=final_model,
        syllables=syllables,
        latent_states=latent_pose_map,
        denoised_ego_coords=denoised_ego,
        outlier_weights=outlier_weights,
        history=history,
        cancelled=cancelled,
    )


def apply_moseq_model(
    model: KeypointMoSeqModel,
    aligned_recordings: Sequence[AlignedRecording],
    *,
    num_refine_iters: int = 4,
    progress_callback: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> MoSeqFitResult:
    """Apply a frozen fitted Keypoint-MoSeq model to new recordings (consistent syllable IDs)."""
    d_pose = model.latent_dim
    nlags = model.nlags
    n_dims = int(model.pca.num_dims)
    nu = float(model.config.student_t_nu)
    pca_basis = model.pca.components[:d_pose].T

    checked_recs = [
        _ensure_recording_matches_pca(rec, model.pca) for rec in aligned_recordings
    ]
    xs_full, _, _ = _extract_feature_sequences(
        checked_recs,
        model.pca,
        latent_dim=d_pose,
        include_velocity_channels=model.config.include_velocity_channels,
        aux_mean=model.aux_mean,
        aux_std=model.aux_std,
    )
    xs_pose = [x[:, :d_pose].copy() for x in xs_full]
    aux_blocks = [
        x[:, d_pose:].copy() if x.shape[1] > d_pose else np.empty((x.shape[0], 0))
        for x in xs_full
    ]
    d_total = xs_full[0].shape[1]

    if d_total > d_pose:
        pose_weight_slices = np.zeros(
            (model.num_states, nlags * d_pose + 1, d_pose), dtype=np.float64
        )
        for lag in range(nlags):
            pose_weight_slices[:, lag * d_pose : (lag + 1) * d_pose, :] = (
                model.ar_weights[:, lag * d_total : lag * d_total + d_pose, :d_pose]
            )
        pose_weight_slices[:, -1, :] = model.ar_weights[:, -1, :d_pose]
        ar_covs_pose = model.ar_covs[:, :d_pose, :d_pose]
    else:
        pose_weight_slices = model.ar_weights
        ar_covs_pose = model.ar_covs

    syllables: Dict[str, np.ndarray] = {}
    outlier_weights: Dict[str, np.ndarray] = {}
    iters = max(1, int(num_refine_iters))
    cancelled = False

    # Initial Viterbi decode on PCA latent states (split cleanly across frame gaps)
    for idx, rec in enumerate(checked_recs):
        phi = _build_lag_matrix_segmented(xs_full[idx], rec.frames, nlags)
        log_emit = _ar_log_emissions(xs_full[idx], phi, model.ar_weights, model.ar_covs)
        syllables[rec.name] = _viterbi_decode_segmented(
            log_emit, rec.frames, model.init_probs, model.trans_probs
        )
        outlier_weights[rec.name] = rec.obs_weights.copy()

    # Alternate Student-t Kalman smoothing and Viterbi decoding with frozen parameters
    for it in range(1, iters + 1):
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break
        for idx, rec in enumerate(checked_recs):
            recon_3d = model.pca.inverse_transform(xs_pose[idx]).reshape(
                rec.ego_coords.shape
            )
            err2 = np.sum((rec.ego_coords - recon_3d) ** 2, axis=2)
            denom = nu + err2 / np.maximum(0.25, model.obs_sigma2[None, :])
            u_tk = np.clip((nu + float(n_dims)) / np.maximum(1e-6, denom), 1e-3, 4.0)
            eff_w = np.clip(rec.obs_weights * u_tk, 1e-4, 4.0)
            outlier_weights[rec.name] = eff_w
            prec_flat = np.repeat(
                eff_w / np.maximum(0.25, model.obs_sigma2[None, :]), n_dims, axis=1
            )
            sm_pose = _kalman_rts_smooth_pose_segmented(
                ego_flat=rec.flattened_ego(),
                obs_precision_flat=prec_flat,
                states=syllables[rec.name],
                frames=rec.frames,
                pca_mean=model.pca.mean,
                pca_basis=pca_basis,
                ar_weights_pose=pose_weight_slices,
                ar_covs_pose=ar_covs_pose,
                x_prev=xs_pose[idx],
                nlags=nlags,
            )
            xs_pose[idx] = sm_pose
            xs_full[idx] = (
                np.concatenate([sm_pose, aux_blocks[idx]], axis=1)
                if aux_blocks[idx].shape[1] > 0
                else sm_pose
            )
            phi = _build_lag_matrix_segmented(xs_full[idx], rec.frames, nlags)
            log_emit = _ar_log_emissions(
                xs_full[idx], phi, model.ar_weights, model.ar_covs
            )
            syllables[rec.name] = _viterbi_decode_segmented(
                log_emit, rec.frames, model.init_probs, model.trans_probs
            )
        if progress_callback is not None:
            progress_callback(it, iters, {"refine_iter": float(it)})

    latent_pose_map = {rec.name: xs_pose[idx] for idx, rec in enumerate(checked_recs)}
    denoised_ego = {
        rec.name: model.pca.inverse_transform(xs_pose[idx]).reshape(
            rec.ego_coords.shape
        )
        for idx, rec in enumerate(checked_recs)
    }
    return MoSeqFitResult(
        model=model,
        syllables=syllables,
        latent_states=latent_pose_map,
        denoised_ego_coords=denoised_ego,
        outlier_weights=outlier_weights,
        cancelled=cancelled,
    )


def run_kappa_scan(
    aligned_recordings: Sequence[AlignedRecording],
    pca: KeypointPCAModel,
    config: KeypointMoSeqConfig,
    *,
    kappa_values: Optional[Sequence[float]] = None,
    min_log10_kappa: float = 1.0,
    max_log10_kappa: float = 7.0,
    num_steps: int = 7,
    target_duration_ms: float = 400.0,
    scan_iters: int = 18,
    progress_callback: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> KappaScanReport:
    """Sweep ``kappa`` logarithmically to match a target median syllable duration (ms)."""
    config.validate()
    fps = float(aligned_recordings[0].fps if aligned_recordings else config.fps or 30.0)
    if kappa_values is not None and len(kappa_values) > 0:
        grid = [max(1e-3, float(k)) for k in kappa_values]
    else:
        n_pts = max(2, int(num_steps))
        grid = [
            float(10.0**exponent)
            for exponent in np.linspace(
                float(min_log10_kappa), float(max_log10_kappa), n_pts
            )
        ]

    points: List[KappaScanPoint] = []
    cancelled = False
    for idx, k_val in enumerate(grid, start=1):
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break
        trial_cfg = KeypointMoSeqConfig.from_yaml_dict(config.to_yaml_dict())
        trial_cfg.kappa = float(k_val)
        trial_cfg.ar_iters = max(4, int(scan_iters))

        res = fit_arhmm(
            aligned_recordings,
            pca,
            trial_cfg,
            num_iters=trial_cfg.ar_iters,
            reindex=True,
            cancel_event=cancel_event,
        )
        if res.cancelled:
            cancelled = True
            break

        frames_map = {rec.name: rec.frames for rec in aligned_recordings}
        durations: List[int] = []
        for rname, seq in res.syllables.items():
            f_arr = frames_map.get(rname)
            start = 0
            for i in range(1, seq.size + 1):
                gap_break = (
                    f_arr is not None
                    and i < seq.size
                    and int(f_arr[i] - f_arr[i - 1]) > 2
                )
                if i == seq.size or seq[i] != seq[start] or gap_break:
                    durations.append(i - start)
                    start = i
        med_f = float(np.median(durations)) if durations else 0.0
        mean_f = float(np.mean(durations)) if durations else 0.0
        med_ms = (med_f / max(1.0, fps)) * 1000.0
        mean_ms = (mean_f / max(1.0, fps)) * 1000.0
        active_cnt = len(res.model.active_state_ids)
        last_ll = res.history[-1].log_likelihood if res.history else 0.0

        pt = KappaScanPoint(
            kappa=float(k_val),
            log10_kappa=math.log10(max(1e-12, float(k_val))),
            median_duration_frames=med_f,
            median_duration_ms=med_ms,
            mean_duration_ms=mean_ms,
            active_states=active_cnt,
            log_likelihood=last_ll,
        )
        points.append(pt)
        if progress_callback is not None:
            progress_callback(
                idx,
                len(grid),
                {
                    "log10_kappa": pt.log10_kappa,
                    "median_duration_ms": pt.median_duration_ms,
                    "active_states": float(pt.active_states),
                },
            )

    if points:
        # Prefer points with at least 2 active syllables when matching target duration
        multi_state = [p for p in points if p.active_states >= 2]
        pool = multi_state if multi_state else points
        best = min(
            pool,
            key=lambda p: (
                abs(p.median_duration_ms - float(target_duration_ms)),
                -p.active_states,
            ),
        )
        recommended = best.kappa
    else:
        recommended = float(config.kappa)

    return KappaScanReport(
        target_duration_ms=float(target_duration_ms),
        fps=fps,
        points=tuple(points),
        recommended_kappa=recommended,
        cancelled=cancelled,
    )
