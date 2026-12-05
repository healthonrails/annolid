"""Application service facade for Keypoint-MoSeq workflows across GUI, CLI, and scripts.

Provides a clean, lean-install-safe orchestration API for:
- Backend detection (built-in native NumPy SLDS + optional external ``keypoint_moseq`` JAX engine)
- Demo multi-recording synthetic mouse dataset generation (with optional MP4 clips)
- Project setup, config.yml & index.csv management, and multi-source pose ingestion
- PCA fitting, logarithmic kappa scan, 2-stage AR-HMM + Student-t SLDS training, and Apply-to-New
- Full syllable analysis, trajectory profiles, dendrograms, transitions, group stats, grid movies
- Bidirectional interoperability with official ``keypoint-moseq`` projects (DLC CSVs + ``config.yml``
  + runnable script export, and ``results.h5`` / ``results/*.csv`` import)
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import importlib.util
import io
import json
import logging
import math
from pathlib import Path
import sys
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from annolid.annotation.pose_interop.converters import export_pose_dataset
from annolid.annotation.pose_interop.deeplabcut import write_dlc_analysis_csv
from annolid.annotation.pose_interop.model import (
    PoseDataset,
    PoseFrame,
    PoseInstance,
    PosePoint,
)
from annolid.annotation.pose_schema import PoseSchema
from annolid.behavior.keypoint_moseq import (
    AlignedRecording,
    KappaScanReport,
    KeypointMoSeqConfig,
    KeypointMoSeqModel,
    KeypointPCAModel,
    KeypointRecording,
    MoSeqFitResult,
    NoiseCalibrationResult,
    ProgressCallback,
    align_egocentric,
    apply_moseq_model,
    calibrate_noise_from_pose_datasets,
    fit_arhmm,
    fit_full_moseq,
    fit_keypoint_pca,
    infer_anterior_posterior_bodyparts,
    load_recordings_from_sources,
    run_kappa_scan,
)
from annolid.behavior.keypoint_moseq_analysis import (
    MoSeqProjectResults,
    SyllableDendrogram,
    SyllableGroupComparisonRow,
    SyllableLabelInfo,
    SyllableStatsRow,
    SyllableTrajectoryProfile,
    SyllableTransitionSummary,
    auto_suggest_syllable_names,
    build_moseq_results,
    compare_syllable_groups,
    compute_syllable_dendrogram,
    compute_syllable_stats,
    compute_syllable_trajectories,
    compute_syllable_transitions,
    generate_syllable_grid_movies,
    load_external_kpms_results,
    promote_syllables_to_events_csv,
    sanitize_recording_stem,
    save_results_bundle,
    save_syllable_info_json,
)
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

logger = logging.getLogger(__name__)

__all__ = [
    "KeypointMoSeqAnalysisOutcome",
    "KeypointMoSeqBackendInfo",
    "KeypointMoSeqDemoDataset",
    "KeypointMoSeqFitOutcome",
    "KeypointMoSeqSessionBundle",
    "NoiseCalibrationResult",
    "RecordingSpec",
    "apply_keypoint_moseq_to_new",
    "calibrate_keypoint_moseq_noise",
    "detect_keypoint_moseq_backend",
    "export_to_external_kpms_project",
    "generate_keypoint_moseq_demo_dataset",
    "import_external_kpms_project",
    "load_recordings_from_index_csv",
    "realign_keypoint_moseq_bundle",
    "run_keypoint_moseq_analysis",
    "run_keypoint_moseq_cli",
    "run_keypoint_moseq_fit",
    "run_keypoint_moseq_kappa_scan",
    "run_keypoint_moseq_pca",
    "save_syllable_info_json",
    "setup_keypoint_moseq_project",
]


_ANNOLID_ONLY_KPMS_CONFIG_KEYS = frozenset(
    {"fitting", "error_prior", "outlier_scale_factor"}
)


def _kpms_clean_config_dict(
    config: KeypointMoSeqConfig,
    *,
    use_bodyparts: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Return an official ``keypoint-moseq`` config dict stripped of Annolid-only sections."""
    raw = {
        str(k): v
        for k, v in config.to_yaml_dict().items()
        if str(k) not in _ANNOLID_ONLY_KPMS_CONFIG_KEYS
    }
    bps = (
        list(use_bodyparts)
        if use_bodyparts is not None
        else list(config.resolved_use_bodyparts())
    )
    bp_set = set(bps)
    raw["bodyparts"] = bps
    raw["use_bodyparts"] = bps
    raw["anterior_bodyparts"] = [
        b for b in raw.get("anterior_bodyparts", ()) if b in bp_set
    ]
    raw["posterior_bodyparts"] = [
        b for b in raw.get("posterior_bodyparts", ()) if b in bp_set
    ]
    raw["skeleton"] = [
        [a, b]
        for a, b in raw.get("skeleton", ())
        if a in bp_set and b in bp_set and a != b
    ]
    return raw


def calibrate_keypoint_moseq_noise(
    ground_truth_source: str | Path,
    prediction_source: str | Path,
    *,
    target_error_px: float = 8.0,
) -> NoiseCalibrationResult:
    """Calibrate confidence-to-error noise prior from matched ground-truth and predicted poses."""
    return calibrate_noise_from_pose_datasets(
        ground_truth_source,
        prediction_source,
        target_error_px=target_error_px,
    )


def realign_keypoint_moseq_bundle(
    bundle: KeypointMoSeqSessionBundle,
    config: Optional[KeypointMoSeqConfig] = None,
) -> KeypointMoSeqSessionBundle:
    """Re-run egocentric alignment on ``bundle.recordings`` using the latest config and save ``config.yml``."""
    cfg = config if config is not None else bundle.config
    cfg.validate()
    aligned = [align_egocentric(r, cfg) for r in bundle.recordings]
    cfg_path = cfg.save_yaml(Path(bundle.project_dir) / "config.yml")
    bundle.config = cfg
    bundle.aligned = aligned
    bundle.config_path = str(cfg_path)
    return bundle


@dataclass(frozen=True)
class KeypointMoSeqBackendInfo:
    """Detected Keypoint-MoSeq runtime capabilities."""

    native_available: bool = True
    official_kpms_available: bool = False
    jax_available: bool = False
    h5py_available: bool = False

    def badge_text(self) -> str:
        parts = ["Engine: Native Student-t SLDS (NumPy)"]
        if self.official_kpms_available:
            parts.append("Official keypoint-moseq (JAX) detected")
        if self.h5py_available:
            parts.append("HDF5 (.h5) ready")
        return "  |  ".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "native_available": bool(self.native_available),
            "official_kpms_available": bool(self.official_kpms_available),
            "jax_available": bool(self.jax_available),
            "h5py_available": bool(self.h5py_available),
        }


def detect_keypoint_moseq_backend() -> KeypointMoSeqBackendInfo:
    """Inspect installed optional Keypoint-MoSeq / JAX / HDF5 backends without importing them."""
    return KeypointMoSeqBackendInfo(
        native_available=True,
        official_kpms_available=importlib.util.find_spec("keypoint_moseq") is not None,
        jax_available=importlib.util.find_spec("jax") is not None,
        h5py_available=importlib.util.find_spec("h5py") is not None,
    )


@dataclass(frozen=True)
class RecordingSpec:
    """User-specified recording entry (pose source + optional paired video & group)."""

    source: str
    name: str = ""
    group: str = "default"
    video_path: str = ""
    fps: float = 30.0

    def to_mapping(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "name": self.name,
            "group": self.group or "default",
            "video_path": self.video_path,
            "fps": float(self.fps or 30.0),
        }


@dataclass
class KeypointMoSeqSessionBundle:
    """Loaded Keypoint-MoSeq project state ready for PCA, kappa scan, and model fitting."""

    project_dir: str
    config: KeypointMoSeqConfig
    recordings: List[KeypointRecording]
    aligned: List[AlignedRecording]
    config_path: str
    index_csv_path: str


@dataclass
class KeypointMoSeqFitOutcome:
    """Complete output of fitting (or applying) a Keypoint-MoSeq model."""

    project_dir: str
    model_dir: str
    model_name: str
    engine: str
    config: KeypointMoSeqConfig
    pca: KeypointPCAModel
    fit_result: MoSeqFitResult
    results: MoSeqProjectResults
    checkpoint_path: str
    artifacts: Dict[str, str] = field(default_factory=dict)


@dataclass
class KeypointMoSeqAnalysisOutcome:
    """Computed trajectories, dendrogram, transitions, cohort stats, and exported artifacts."""

    stats_pooled: List[SyllableStatsRow]
    stats_per_recording: List[SyllableStatsRow]
    trajectories: Dict[int, SyllableTrajectoryProfile]
    dendrogram: SyllableDendrogram
    transitions: SyllableTransitionSummary
    comparisons: List[SyllableGroupComparisonRow]
    grid_movies: Dict[int, str] = field(default_factory=dict)
    artifacts: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class KeypointMoSeqDemoDataset:
    """Paths and specs for a generated synthetic 2-group Keypoint-MoSeq demo cohort."""

    root_dir: str
    index_csv: str
    pose_schema_json: str
    specs: Tuple[RecordingSpec, ...]


# ---------------------------------------------------------------------------
# Demo Cohort Generator (Fast 1-Click Walkthrough & Tests)
# ---------------------------------------------------------------------------


def generate_keypoint_moseq_demo_dataset(
    output_dir: str | Path,
    *,
    num_per_group: int = 3,
    frames_per_recording: int = 300,
    fps: float = 30.0,
    render_videos: bool = False,
    seed: int = 42,
) -> KeypointMoSeqDemoDataset:
    """Generate a realistic 2-group (Control vs Treatment) 8-keypoint mouse dataset with jitter."""
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    bodyparts = (
        "nose",
        "left_ear",
        "right_ear",
        "neck",
        "mid_back",
        "left_hip",
        "right_hip",
        "tail_base",
    )
    skeleton = (
        ("nose", "neck"),
        ("left_ear", "neck"),
        ("right_ear", "neck"),
        ("neck", "mid_back"),
        ("mid_back", "left_hip"),
        ("mid_back", "right_hip"),
        ("mid_back", "tail_base"),
    )
    schema = PoseSchema(
        keypoints=list(bodyparts),
        edges=list(skeleton),
        symmetry_pairs=[("left_ear", "right_ear"), ("left_hip", "right_hip")],
    )
    schema_path = out / "pose_schema.json"
    schema.save(schema_path)

    base = np.array(
        [
            [28.0, 0.0],
            [18.0, 9.0],
            [18.0, -9.0],
            [12.0, 0.0],
            [0.0, 0.0],
            [-14.0, 9.0],
            [-14.0, -9.0],
            [-24.0, 0.0],
        ],
        dtype=np.float64,
    )

    group_specs = [
        ("Control", [0.42, 0.24, 0.16, 0.18]),
        ("Treatment", [0.16, 0.12, 0.52, 0.20]),
    ]

    specs: List[RecordingSpec] = []
    idx_buf = io.StringIO()
    idx_w = csv.writer(idx_buf)
    idx_w.writerow(["name", "group", "source", "video_path", "fps"])

    width, height = 400, 400
    cv2_mod = None
    if render_videos:
        try:
            import cv2 as _cv2

            cv2_mod = _cv2
        except ImportError:
            cv2_mod = None

    rec_counter = 0
    for grp_name, probs in group_specs:
        for i in range(max(1, int(num_per_group))):
            rec_counter += 1
            rng = np.random.default_rng(int(seed) + rec_counter * 17)
            t_len = max(60, int(frames_per_recording))
            cx, cy = 200.0, 200.0
            heading = float(rng.uniform(-math.pi, math.pi))

            coords = np.zeros((t_len, len(bodyparts), 2), dtype=np.float64)
            confs = np.full((t_len, len(bodyparts)), 0.96, dtype=np.float64)
            t = 0
            while t < t_len:
                beh = int(rng.choice([0, 1, 2, 3], p=probs))
                dur = int(rng.integers(22, 46))
                for _ in range(dur):
                    if t >= t_len:
                        break
                    pose = base.copy()
                    if beh == 0:  # forward locomotion
                        spd, dth = 3.8, 0.015 * math.sin(t * 0.25)
                        pose[0, 1] += 2.6 * math.sin(t * 0.6)
                        pose[5, 0] += 3.8 * math.sin(t * 0.6)
                        pose[6, 0] -= 3.8 * math.sin(t * 0.6)
                        pose[7, 1] -= 3.2 * math.sin(t * 0.6)
                    elif beh == 1:  # left turn
                        spd, dth = 1.9, 0.13
                        pose[0, 1] += 10.5
                        pose[1, 1] += 5.5
                        pose[2, 1] += 5.0
                        pose[7, 1] += 8.0
                    elif beh == 2:  # grooming (compacted + head oscillation)
                        spd, dth = 0.12, 0.0
                        pose[0, 0] -= 10.5 + 2.8 * math.sin(t * 1.35)
                        pose[0, 1] += 3.6 * math.cos(t * 1.35)
                        pose[3, 0] -= 5.0
                        pose[7, 0] += 6.0
                    else:  # stretch-attend / rear
                        spd, dth = 0.45, -0.02
                        pose[0, 0] += 9.5
                        pose[1, 0] += 4.5
                        pose[2, 0] += 4.5
                        pose[7, 0] -= 4.5

                    # Soft arena wall bounce
                    nxt_x = cx + spd * math.cos(heading)
                    nxt_y = cy + spd * math.sin(heading)
                    if (
                        nxt_x < 60.0
                        or nxt_x > width - 60.0
                        or nxt_y < 60.0
                        or nxt_y > height - 60.0
                    ):
                        heading += 0.9
                    heading += dth
                    cx = float(
                        np.clip(cx + spd * math.cos(heading), 50.0, width - 50.0)
                    )
                    cy = float(
                        np.clip(cy + spd * math.sin(heading), 50.0, height - 50.0)
                    )

                    ch, sh = math.cos(heading), math.sin(heading)
                    rot = np.stack(
                        [
                            pose[:, 0] * ch - pose[:, 1] * sh,
                            pose[:, 0] * sh + pose[:, 1] * ch,
                        ],
                        axis=1,
                    )
                    coords[t] = (
                        rot
                        + np.array([cx, cy])
                        + rng.normal(0.0, 0.45, size=(len(bodyparts), 2))
                    )
                    t += 1

            # Inject 4% severe single-frame tracking jitter outliers
            n_spikes = max(2, t_len // 25)
            for sp_t in rng.choice(t_len, size=n_spikes, replace=False):
                sp_kp = int(rng.integers(0, len(bodyparts)))
                coords[sp_t, sp_kp] += rng.normal(0.0, 48.0, size=2)
                confs[sp_t, sp_kp] = 0.22

            rec_name = f"{grp_name.lower()}_{i + 1:02d}"
            pose_frames: List[PoseFrame] = []
            for fr in range(t_len):
                pts = {
                    bp: PosePoint(
                        x=float(coords[fr, k, 0]),
                        y=float(coords[fr, k, 1]),
                        score=float(confs[fr, k]),
                    )
                    for k, bp in enumerate(bodyparts)
                }
                pose_frames.append(
                    PoseFrame(
                        frame_index=fr,
                        image_width=width,
                        image_height=height,
                        instances=[
                            PoseInstance(instance_name="mouse_1", keypoints=pts)
                        ],
                    )
                )

            ds = PoseDataset(
                keypoints=list(bodyparts),
                edges=list(skeleton),
                frames=pose_frames,
                multi_animal=False,
            )
            csv_path = out / f"{rec_name}_dlc.csv"
            write_dlc_analysis_csv(ds, csv_path, scorer="AnnolidDemo")

            vid_path_str = ""
            if cv2_mod is not None:
                mp4_path = out / f"{rec_name}.mp4"
                fourcc = cv2_mod.VideoWriter_fourcc(*"mp4v")
                vw = cv2_mod.VideoWriter(
                    str(mp4_path), fourcc, float(fps), (width, height)
                )
                try:
                    for fr in range(t_len):
                        img = np.full((height, width, 3), 24, dtype=np.uint8)
                        cv2_mod.rectangle(
                            img, (40, 40), (width - 40, height - 40), (70, 80, 95), 2
                        )
                        pts_i = [
                            (int(round(coords[fr, k, 0])), int(round(coords[fr, k, 1])))
                            for k in range(len(bodyparts))
                        ]
                        bp_idx = {bp: k for k, bp in enumerate(bodyparts)}
                        # Draw soft mouse body ellipse around mid_back
                        cv2_mod.circle(img, pts_i[4], 16, (160, 155, 150), -1)
                        cv2_mod.circle(img, pts_i[3], 11, (175, 170, 165), -1)
                        cv2_mod.circle(img, pts_i[0], 6, (210, 195, 190), -1)
                        for a, b in skeleton:
                            cv2_mod.line(
                                img,
                                pts_i[bp_idx[a]],
                                pts_i[bp_idx[b]],
                                (56, 189, 248),
                                1,
                            )
                        vw.write(img)
                finally:
                    vw.release()
                if mp4_path.is_file():
                    vid_path_str = str(mp4_path)

            spec = RecordingSpec(
                source=str(csv_path),
                name=rec_name,
                group=grp_name,
                video_path=vid_path_str,
                fps=float(fps),
            )
            specs.append(spec)
            idx_w.writerow(
                [rec_name, grp_name, str(csv_path), vid_path_str, f"{fps:.2f}"]
            )

    index_csv = out / "index.csv"
    atomic_write_text(index_csv, idx_buf.getvalue(), encoding="utf-8")
    return KeypointMoSeqDemoDataset(
        root_dir=str(out),
        index_csv=str(index_csv),
        pose_schema_json=str(schema_path),
        specs=tuple(specs),
    )


def load_recordings_from_index_csv(index_csv: str | Path) -> List[RecordingSpec]:
    """Read a Keypoint-MoSeq / Annolid ``index.csv`` manifest into ``RecordingSpec`` rows."""
    src = Path(index_csv).expanduser().resolve()
    specs: List[RecordingSpec] = []
    with src.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            raw_src = str(row.get("source") or row.get("source_path") or "").strip()
            if not raw_src:
                continue
            p = Path(raw_src)
            if not p.is_absolute():
                p = (src.parent / p).resolve()
            v_raw = str(row.get("video_path") or row.get("video") or "").strip()
            if v_raw and not Path(v_raw).is_absolute():
                v_raw = str((src.parent / v_raw).resolve())
            try:
                fps_val = float(row.get("fps") or 30.0)
            except ValueError:
                fps_val = 30.0
            specs.append(
                RecordingSpec(
                    source=str(p),
                    name=str(row.get("name") or row.get("recording") or p.stem).strip(),
                    group=str(row.get("group") or "default").strip() or "default",
                    video_path=v_raw,
                    fps=fps_val,
                )
            )
    return specs


# ---------------------------------------------------------------------------
# Project Setup, PCA, Kappa Scan, Fitting, Apply, and Analysis
# ---------------------------------------------------------------------------


def setup_keypoint_moseq_project(
    project_dir: str | Path,
    recordings_specs: Sequence[RecordingSpec | Mapping[str, Any] | str | Path],
    *,
    config: Optional[KeypointMoSeqConfig] = None,
    pose_schema: Optional[PoseSchema | str | Path] = None,
    default_fps: float = 30.0,
    split_instances: bool = True,
) -> KeypointMoSeqSessionBundle:
    """Initialize a Keypoint-MoSeq project directory, load recordings, and save ``config.yml``."""
    proj = Path(project_dir).expanduser().resolve()
    proj.mkdir(parents=True, exist_ok=True)

    normalized_specs: List[Mapping[str, Any] | str | Path] = []
    for item in recordings_specs:
        if isinstance(item, RecordingSpec):
            normalized_specs.append(item.to_mapping())
        else:
            normalized_specs.append(item)

    recs = load_recordings_from_sources(
        normalized_specs,
        pose_schema=pose_schema,
        default_fps=default_fps,
        split_instances=split_instances,
    )

    # Intersect common bodyparts across recordings (preserving first recording order)
    common_bps = list(recs[0].bodyparts)
    for r in recs[1:]:
        r_set = set(r.bodyparts)
        common_bps = [bp for bp in common_bps if bp in r_set]
    if len(common_bps) < 2:
        raise ValueError(
            "Loaded recordings share fewer than 2 common bodyparts. "
            "Ensure all recordings use the same skeleton/bodypart names."
        )

    if config is None:
        ant, post = infer_anterior_posterior_bodyparts(common_bps)
        cfg = KeypointMoSeqConfig(
            bodyparts=tuple(common_bps),
            use_bodyparts=tuple(common_bps),
            anterior_bodyparts=ant,
            posterior_bodyparts=post,
            skeleton=recs[0].skeleton,
            fps=float(recs[0].fps or default_fps or 30.0),
        )
    else:
        cfg = KeypointMoSeqConfig.from_yaml_dict(config.to_yaml_dict())
        if not cfg.bodyparts:
            cfg.bodyparts = tuple(common_bps)
        if not cfg.use_bodyparts:
            cfg.use_bodyparts = tuple(common_bps)
        else:
            common_set = set(common_bps)
            kept = tuple(bp for bp in cfg.use_bodyparts if bp in common_set)
            if len(kept) >= 2:
                cfg.use_bodyparts = kept
        if not cfg.skeleton:
            cfg.skeleton = recs[0].skeleton
    cfg.validate()

    aligned = [align_egocentric(r, cfg) for r in recs]
    cfg_path = cfg.save_yaml(proj / "config.yml")

    idx_buf = io.StringIO()
    idx_w = csv.writer(idx_buf)
    idx_w.writerow(["name", "group", "fps", "source_path", "video_path"])
    for r in recs:
        idx_w.writerow(
            [r.name, r.group, f"{r.fps:.4f}", r.source_path or "", r.video_path or ""]
        )
    index_csv = proj / "index.csv"
    atomic_write_text(index_csv, idx_buf.getvalue(), encoding="utf-8")

    return KeypointMoSeqSessionBundle(
        project_dir=str(proj),
        config=cfg,
        recordings=recs,
        aligned=aligned,
        config_path=str(cfg_path),
        index_csv_path=str(index_csv),
    )


def run_keypoint_moseq_pca(
    bundle: KeypointMoSeqSessionBundle,
    *,
    variance_threshold: float = 0.90,
) -> KeypointPCAModel:
    """Fit egocentric PCA on a project bundle and persist ``pca/pca_model.json``."""
    pca = fit_keypoint_pca(bundle.aligned, variance_threshold=variance_threshold)
    pca.save_json(Path(bundle.project_dir) / "pca" / "pca_model.json")
    return pca


def run_keypoint_moseq_kappa_scan(
    bundle: KeypointMoSeqSessionBundle,
    pca: KeypointPCAModel,
    *,
    min_log10_kappa: float = 1.0,
    max_log10_kappa: float = 7.0,
    num_steps: int = 7,
    target_duration_ms: float = 400.0,
    scan_iters: int = 16,
    progress_callback: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> KappaScanReport:
    """Run logarithmic ``kappa`` scan and persist ``kappa_scan.json``."""
    report = run_kappa_scan(
        bundle.aligned,
        pca,
        bundle.config,
        min_log10_kappa=min_log10_kappa,
        max_log10_kappa=max_log10_kappa,
        num_steps=num_steps,
        target_duration_ms=target_duration_ms,
        scan_iters=scan_iters,
        progress_callback=progress_callback,
        cancel_event=cancel_event,
    )
    atomic_write_json(Path(bundle.project_dir) / "kappa_scan.json", report.to_dict())
    return report


def run_keypoint_moseq_fit(
    bundle: KeypointMoSeqSessionBundle,
    pca: Optional[KeypointPCAModel] = None,
    *,
    model_name: str = "model_1",
    engine: str = "native",
    fit_full: bool = True,
    reindex: bool = True,
    auto_name_syllables: bool = True,
    progress_callback: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> KeypointMoSeqFitOutcome:
    """Train Keypoint-MoSeq (Native SLDS or optional official JAX package) and write results."""
    proj = Path(bundle.project_dir).expanduser().resolve()
    safe_model = (
        "".join(
            ch if (ch.isalnum() or ch in ("-", "_")) else "_"
            for ch in str(model_name or "model_1")
        ).strip("_")
        or "model_1"
    )
    model_dir = proj / "models" / safe_model
    model_dir.mkdir(parents=True, exist_ok=True)

    active_pca = pca if pca is not None else run_keypoint_moseq_pca(bundle)
    selected_engine = str(engine or "native").strip().lower()

    if selected_engine == "kpms":
        if (
            "keypoint_moseq" not in sys.modules
            and importlib.util.find_spec("keypoint_moseq") is None
        ):
            raise RuntimeError(
                "External engine 'kpms' selected, but 'keypoint-moseq' is not installed. "
                "Install with `pip install keypoint-moseq` or use engine='native'."
            )
        return _run_official_kpms_fit(
            bundle,
            active_pca,
            model_dir=model_dir,
            model_name=safe_model,
            fit_full=fit_full,
            reindex=reindex,
            auto_name_syllables=auto_name_syllables,
        )

    if fit_full:
        fit_res = fit_full_moseq(
            bundle.aligned,
            active_pca,
            bundle.config,
            reindex=reindex,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )
    else:
        fit_res = fit_arhmm(
            bundle.aligned,
            active_pca,
            bundle.config,
            reindex=reindex,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )

    ckpt_path = fit_res.model.save_json(model_dir / "checkpoint.json")
    results = build_moseq_results(
        bundle.aligned,
        fit_res,
        config=bundle.config,
        model_name=safe_model,
        engine="native",
    )
    if auto_name_syllables:
        results.syllable_labels = auto_suggest_syllable_names(
            results, min_frequency=bundle.config.min_frequency
        )

    artifacts = save_results_bundle(
        results,
        model_dir,
        config=bundle.config,
        min_frequency=bundle.config.min_frequency,
        write_h5=True,
    )
    return KeypointMoSeqFitOutcome(
        project_dir=str(proj),
        model_dir=str(model_dir),
        model_name=safe_model,
        engine="native",
        config=bundle.config,
        pca=active_pca,
        fit_result=fit_res,
        results=results,
        checkpoint_path=str(ckpt_path),
        artifacts=artifacts,
    )


def _run_official_kpms_fit(
    bundle: KeypointMoSeqSessionBundle,
    pca: KeypointPCAModel,
    *,
    model_dir: Path,
    model_name: str,
    fit_full: bool = True,
    reindex: bool = True,
    auto_name_syllables: bool = True,
) -> KeypointMoSeqFitOutcome:
    """Optional bridge running the installed official ``keypoint_moseq`` (JAX) package."""
    import keypoint_moseq as kpms  # type: ignore[import-not-found]

    proj = Path(bundle.project_dir).expanduser().resolve()
    use_bps = (
        bundle.aligned[0].use_bodyparts
        if bundle.aligned
        else bundle.config.resolved_use_bodyparts()
    )
    coords_dict = {r.name: r.raw_coords for r in bundle.aligned}
    confs_dict = {r.name: r.raw_confidences for r in bundle.aligned}
    kpms_cfg = _kpms_clean_config_dict(bundle.config, use_bodyparts=use_bps)

    data, metadata = kpms.format_data(coords_dict, confs_dict, **kpms_cfg)
    pca_kpms = kpms.fit_pca(**data, **kpms_cfg)
    kpms.save_pca(pca_kpms, str(proj))

    model = kpms.init_model(data, pca=pca_kpms, metadata=metadata, **kpms_cfg)

    ar_iters = max(1, int(bundle.config.ar_iters))
    model, fitted_name = kpms.fit_model(
        model,
        data,
        metadata,
        str(proj),
        model_name=model_name,
        ar_only=True,
        num_iters=ar_iters,
        generate_progress_plots=False,
        **kpms_cfg,
    )
    if fit_full:
        full_iters = max(1, int(bundle.config.full_iters))
        model, fitted_name = kpms.fit_model(
            model,
            data,
            metadata,
            str(proj),
            model_name=fitted_name,
            ar_only=False,
            start_iter=ar_iters,
            num_iters=full_iters,
            generate_progress_plots=False,
            **kpms_cfg,
        )

    if reindex:
        kpms.reindex_syllables_in_checkpoint(str(proj), fitted_name)
        loaded_ckpt = kpms.load_checkpoint(str(proj), fitted_name)
        model = loaded_ckpt[0] if isinstance(loaded_ckpt, tuple) else loaded_ckpt
        if isinstance(loaded_ckpt, tuple) and len(loaded_ckpt) >= 3:
            metadata = loaded_ckpt[2]

    raw_results = kpms.extract_results(model, metadata, str(proj), fitted_name)
    kpms.save_results_as_csv(raw_results, str(proj), fitted_name)

    loaded_res, _ = load_external_kpms_results(
        proj / fitted_name, fps=bundle.config.fps
    )
    loaded_res.engine = "kpms"
    loaded_res.bodyparts = tuple(use_bps)
    loaded_res.skeleton = tuple(
        (a, b)
        for a, b in bundle.config.skeleton
        if a in set(use_bps) and b in set(use_bps)
    )
    aligned_by_name = {r.name: r for r in bundle.aligned}
    for rname, rec_res in loaded_res.recordings.items():
        al = aligned_by_name.get(rname)
        if al is not None and al.ego_coords.shape[0] == rec_res.syllable.size:
            rec_res.ego_coords = al.ego_coords.copy()
            rec_res.source_path = rec_res.source_path or al.source_path
            rec_res.video_path = rec_res.video_path or al.video_path
    if auto_name_syllables:
        loaded_res.syllable_labels = auto_suggest_syllable_names(
            loaded_res, min_frequency=bundle.config.min_frequency
        )

    artifacts = save_results_bundle(
        loaded_res,
        model_dir,
        config=bundle.config,
        min_frequency=bundle.config.min_frequency,
        write_h5=True,
    )
    dummy_fit = MoSeqFitResult(
        model=KeypointMoSeqModel(
            config=bundle.config,
            pca=pca,
            latent_dim=bundle.config.latent_dim,
            nlags=bundle.config.nlags,
            num_states=bundle.config.num_states,
            ar_weights=np.zeros((1, 1, 1)),
            ar_covs=np.ones((1, 1, 1)),
            init_probs=np.ones((1,)),
            trans_probs=np.ones((1, 1)),
            beta_weights=np.ones((1,)),
            obs_sigma2=np.ones((len(use_bps),)),
            stage="kpms",
        ),
        syllables={k: v.syllable for k, v in loaded_res.recordings.items()},
        latent_states={k: v.latent_state for k, v in loaded_res.recordings.items()},
        denoised_ego_coords={},
        outlier_weights={},
    )
    return KeypointMoSeqFitOutcome(
        project_dir=str(proj),
        model_dir=str(model_dir),
        model_name=str(fitted_name),
        engine="kpms",
        config=bundle.config,
        pca=pca,
        fit_result=dummy_fit,
        results=loaded_res,
        checkpoint_path=str(proj / fitted_name / "checkpoint.h5"),
        artifacts=artifacts,
    )


def apply_keypoint_moseq_to_new(
    checkpoint_path: str | Path,
    new_sources: Sequence[RecordingSpec | Mapping[str, Any] | str | Path],
    output_dir: str | Path,
    *,
    default_fps: float = 30.0,
    progress_callback: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> KeypointMoSeqFitOutcome:
    """Load a saved Keypoint-MoSeq checkpoint and infer matching syllables on new recordings."""
    ckpt = Path(checkpoint_path).expanduser().resolve()
    model = KeypointMoSeqModel.load_json(ckpt)
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    normalized = [
        item.to_mapping() if isinstance(item, RecordingSpec) else item
        for item in new_sources
    ]
    recs = load_recordings_from_sources(normalized, default_fps=default_fps)
    aligned = [align_egocentric(r, model.config, strict_bodyparts=True) for r in recs]

    fit_res = apply_moseq_model(
        model,
        aligned,
        progress_callback=progress_callback,
        cancel_event=cancel_event,
    )
    results = build_moseq_results(
        aligned,
        fit_res,
        config=model.config,
        model_name=ckpt.parent.name,
        engine="native_apply",
    )
    # Preserve syllable names if sibling syllable_info.json exists
    sibling_info = ckpt.parent / "syllable_info.json"
    if sibling_info.is_file():
        raw_info = json.loads(sibling_info.read_text(encoding="utf-8"))
        for k, v in (raw_info.get("syllables") or {}).items():
            if isinstance(v, Mapping):
                results.syllable_labels[int(k)] = SyllableLabelInfo.from_dict(v)

    artifacts = save_results_bundle(
        results,
        out,
        config=model.config,
        min_frequency=model.config.min_frequency,
        write_h5=True,
    )
    return KeypointMoSeqFitOutcome(
        project_dir=str(out),
        model_dir=str(out),
        model_name=ckpt.parent.name,
        engine="native_apply",
        config=model.config,
        pca=model.pca,
        fit_result=fit_res,
        results=results,
        checkpoint_path=str(ckpt),
        artifacts=artifacts,
    )


def run_keypoint_moseq_analysis(
    results: MoSeqProjectResults,
    *,
    output_dir: Optional[str | Path] = None,
    config: Optional[KeypointMoSeqConfig] = None,
    min_frequency: float = 0.005,
    pre_frames: int = 5,
    post_frames: int = 15,
    dendrogram_metric: str = "cosine",
    dendrogram_linkage: str = "average",
    comparison_metric: str = "frequency",
    nonparametric: bool = True,
    render_grid_movies: bool = False,
) -> KeypointMoSeqAnalysisOutcome:
    """Compute complete syllable stats, trajectories, dendrogram, transitions, and group stats."""
    pooled = compute_syllable_stats(
        results, min_frequency=min_frequency, per_recording=False
    )
    per_rec = compute_syllable_stats(
        results, min_frequency=min_frequency, per_recording=True
    )
    trajs = compute_syllable_trajectories(
        results,
        pre_frames=pre_frames,
        post_frames=post_frames,
        min_frequency=min_frequency,
    )
    dend = compute_syllable_dendrogram(
        trajs, metric=dendrogram_metric, linkage=dendrogram_linkage
    )
    trans = compute_syllable_transitions(results, min_frequency=min_frequency)
    comps = compare_syllable_groups(
        results,
        metric=comparison_metric,
        min_frequency=min_frequency,
        nonparametric=nonparametric,
    )

    artifacts: Dict[str, str] = {}
    grid_movies: Dict[int, str] = {}
    if output_dir is not None:
        out = Path(output_dir).expanduser().resolve()
        artifacts = save_results_bundle(
            results,
            out,
            config=config,
            min_frequency=min_frequency,
            write_h5=True,
        )
        if render_grid_movies:
            grid_movies = generate_syllable_grid_movies(
                results,
                out / "grid_movies",
                syllables=[r.syllable for r in pooled[:12]],
            )

    return KeypointMoSeqAnalysisOutcome(
        stats_pooled=pooled,
        stats_per_recording=per_rec,
        trajectories=trajs,
        dendrogram=dend,
        transitions=trans,
        comparisons=comps,
        grid_movies=grid_movies,
        artifacts=artifacts,
    )


def import_external_kpms_project(
    project_or_results_path: str | Path,
    *,
    fps: float = 30.0,
) -> Tuple[MoSeqProjectResults, Optional[KeypointMoSeqConfig]]:
    """Import an official Keypoint-MoSeq project directory, ``results.h5``, or ``results/*.csv``."""
    return load_external_kpms_results(project_or_results_path, fps=fps)


def export_to_external_kpms_project(
    sources: Sequence[RecordingSpec | Mapping[str, Any] | str | Path],
    output_dir: str | Path,
    *,
    config: Optional[KeypointMoSeqConfig] = None,
    default_fps: float = 30.0,
) -> Dict[str, str]:
    """Export Annolid pose datasets into a ready-to-run official ``keypoint-moseq`` project."""
    out = Path(output_dir).expanduser().resolve()
    data_dir = out / "dlc_keypoints"
    data_dir.mkdir(parents=True, exist_ok=True)

    bundle = setup_keypoint_moseq_project(
        out, sources, config=config, default_fps=default_fps
    )

    exported_csvs: List[str] = []
    used_stems: set[str] = set()
    for rec in bundle.recordings:
        safe_stem = sanitize_recording_stem(rec.name, used_stems)
        dst_csv = data_dir / f"{safe_stem}.csv"
        if rec.source_path and Path(rec.source_path).exists():
            try:
                export_pose_dataset(
                    rec.source_path,
                    dst_csv,
                    target_format="deeplabcut_csv",
                )
                exported_csvs.append(str(dst_csv))
                continue
            except (ValueError, OSError, KeyError) as exc:
                logger.debug(
                    "Falling back to direct DLC CSV serialization for %s: %s",
                    rec.name,
                    exc,
                )
        # Fallback: serialize directly from KeypointRecording
        frames_list = []
        for i in range(rec.num_frames):
            pts = {
                bp: PosePoint(
                    x=float(rec.coordinates[i, k, 0]),
                    y=float(rec.coordinates[i, k, 1]),
                    score=float(rec.confidences[i, k]),
                )
                for k, bp in enumerate(rec.bodyparts)
                if math.isfinite(float(rec.coordinates[i, k, 0]))
                and math.isfinite(float(rec.coordinates[i, k, 1]))
            }
            frames_list.append(
                PoseFrame(
                    frame_index=int(rec.frames[i]),
                    instances=[
                        PoseInstance(
                            instance_name=rec.instance_name or "mouse_1", keypoints=pts
                        )
                    ],
                )
            )
        ds = PoseDataset(
            keypoints=list(rec.bodyparts),
            edges=list(rec.skeleton),
            frames=frames_list,
        )
        write_dlc_analysis_csv(ds, dst_csv, scorer="Annolid")
        exported_csvs.append(str(dst_csv))

    run_script = out / "run_official_keypoint_moseq.py"
    ar_iters_val = max(1, int(bundle.config.ar_iters))
    full_iters_val = max(1, int(bundle.config.full_iters))
    script_body = f'''"""Auto-generated runner for official Keypoint-MoSeq (https://keypoint-moseq.readthedocs.io)."""

from pathlib import Path
import keypoint_moseq as kpms

project_dir = str(Path(__file__).resolve().parent)
data_dir = str(Path(project_dir) / "dlc_keypoints")

config = lambda: kpms.load_config(project_dir)
coordinates, confidences, bodyparts = kpms.load_keypoints(data_dir, "deeplabcut")
data, metadata = kpms.format_data(coordinates, confidences, **config())

pca = kpms.fit_pca(**data, **config())
kpms.save_pca(pca, project_dir)

model = kpms.init_model(data, pca=pca, metadata=metadata, **config())
model, model_name = kpms.fit_model(
    model,
    data,
    metadata,
    project_dir,
    ar_only=True,
    num_iters={ar_iters_val},
    **config(),
)
model, model_name = kpms.fit_model(
    model,
    data,
    metadata,
    project_dir,
    model_name=model_name,
    ar_only=False,
    start_iter={ar_iters_val},
    num_iters={full_iters_val},
    **config(),
)
kpms.reindex_syllables_in_checkpoint(project_dir, model_name)
model, data, metadata, _ = kpms.load_checkpoint(project_dir, model_name)
results = kpms.extract_results(model, metadata, project_dir, model_name)
kpms.save_results_as_csv(results, project_dir, model_name)
print(f"Finished Keypoint-MoSeq run: {{model_name}}")
'''
    atomic_write_text(run_script, script_body, encoding="utf-8")
    return {
        "project_dir": str(out),
        "config_yml": bundle.config_path,
        "index_csv": bundle.index_csv_path,
        "dlc_keypoints_dir": str(data_dir),
        "runner_script": str(run_script),
        "exported_count": str(len(exported_csvs)),
    }


# ---------------------------------------------------------------------------
# CLI Facade
# ---------------------------------------------------------------------------


def run_keypoint_moseq_cli(
    *,
    action: str,
    sources: Sequence[str] = (),
    index_csv: Optional[str] = None,
    output_dir: str = "./kpms_project",
    checkpoint: Optional[str] = None,
    import_path: Optional[str] = None,
    pose_schema: Optional[str] = None,
    model_name: str = "model_1",
    engine: str = "native",
    fps: float = 30.0,
    latent_dim: Optional[int] = None,
    num_states: int = 20,
    kappa: float = 1e4,
    nlags: int = 3,
    ar_iters: int = 30,
    full_iters: int = 40,
    target_duration_ms: float = 400.0,
    min_frequency: float = 0.005,
    render_grid_movies: bool = False,
    events_csv_out: Optional[str] = None,
    json_stdout: bool = False,
) -> int:
    """Shared CLI execution facade for ``annolid-run keypoint-moseq``."""
    act = str(action or "fit").strip().lower()
    out = Path(output_dir).expanduser().resolve()

    if act == "demo":
        demo = generate_keypoint_moseq_demo_dataset(out / "demo_data", fps=fps)
        specs = list(demo.specs)
        bundle = setup_keypoint_moseq_project(out, specs, default_fps=fps)
        pca = run_keypoint_moseq_pca(bundle)
        bundle.config.latent_dim = latent_dim or pca.recommended_latent_dim
        bundle.config.num_states = int(num_states)
        bundle.config.kappa = float(kappa)
        bundle.config.ar_iters = int(ar_iters)
        bundle.config.full_iters = int(full_iters)
        outcome = run_keypoint_moseq_fit(
            bundle, pca, model_name=model_name, engine=engine
        )
        payload = {
            "action": "demo",
            "demo_root": demo.root_dir,
            "model_dir": outcome.model_dir,
            "checkpoint": outcome.checkpoint_path,
            "syllables": len(outcome.results.all_syllables()),
            "artifacts": outcome.artifacts,
        }
        print(
            json.dumps(payload, indent=2)
            if json_stdout
            else f"Keypoint-MoSeq demo complete: {outcome.model_dir}"
        )
        return 0

    if act == "import-kpms":
        src = import_path or (sources[0] if sources else "")
        if not src:
            raise ValueError(
                "--import-path or positional source is required for import-kpms."
            )
        res, cfg = import_external_kpms_project(src, fps=fps)
        analysis = run_keypoint_moseq_analysis(
            res,
            output_dir=out,
            config=cfg,
            min_frequency=min_frequency,
            render_grid_movies=render_grid_movies,
        )
        if events_csv_out:
            promote_syllables_to_events_csv(res, events_csv_out)
        payload = {
            "action": "import-kpms",
            "recordings": len(res.recordings),
            "syllables": len(analysis.stats_pooled),
            "artifacts": analysis.artifacts,
        }
        print(
            json.dumps(payload, indent=2)
            if json_stdout
            else f"Imported {len(res.recordings)} recordings -> {out}"
        )
        return 0

    # Resolve recording specs from --index-csv or positional sources
    specs_in: List[RecordingSpec | str] = []
    if index_csv:
        specs_in.extend(load_recordings_from_index_csv(index_csv))
    for s in sources:
        specs_in.append(str(s))

    if act == "apply":
        if not checkpoint:
            raise ValueError("--checkpoint is required for action='apply'.")
        if not specs_in:
            raise ValueError(
                "Provide at least one recording source or --index-csv for apply."
            )
        outcome = apply_keypoint_moseq_to_new(
            checkpoint, specs_in, out, default_fps=fps
        )
        if events_csv_out:
            promote_syllables_to_events_csv(outcome.results, events_csv_out)
        payload = {
            "action": "apply",
            "recordings": len(outcome.results.recordings),
            "syllables": len(outcome.results.all_syllables()),
            "artifacts": outcome.artifacts,
        }
        print(
            json.dumps(payload, indent=2) if json_stdout else f"Applied model -> {out}"
        )
        return 0

    if not specs_in:
        raise ValueError("Provide at least one pose source or --index-csv.")

    if act == "export-kpms":
        exported = export_to_external_kpms_project(specs_in, out, default_fps=fps)
        print(
            json.dumps(exported, indent=2)
            if json_stdout
            else f"Exported KPMS project -> {out}"
        )
        return 0

    bundle = setup_keypoint_moseq_project(
        out, specs_in, pose_schema=pose_schema, default_fps=fps
    )
    pca = run_keypoint_moseq_pca(bundle)
    bundle.config.latent_dim = int(latent_dim or pca.recommended_latent_dim)
    bundle.config.num_states = int(num_states)
    bundle.config.nlags = int(nlags)
    bundle.config.kappa = float(kappa)
    bundle.config.ar_iters = int(ar_iters)
    bundle.config.full_iters = int(full_iters)
    bundle.config.min_frequency = float(min_frequency)
    bundle.config.save_yaml(Path(bundle.project_dir) / "config.yml")

    if act == "pca":
        payload = {
            "action": "pca",
            "recommended_latent_dim": pca.recommended_latent_dim,
            "explained_variance_ratio": [
                round(float(v), 5) for v in pca.explained_variance_ratio.tolist()
            ],
            "cumulative_variance_ratio": [
                round(float(v), 5) for v in pca.cumulative_variance_ratio.tolist()
            ],
        }
        print(
            json.dumps(payload, indent=2)
            if json_stdout
            else f"PCA fitted; recommended latent_dim={pca.recommended_latent_dim}"
        )
        return 0

    if act == "kappa-scan":
        kscan = run_keypoint_moseq_kappa_scan(
            bundle, pca, target_duration_ms=target_duration_ms
        )
        print(
            json.dumps(kscan.to_dict(), indent=2)
            if json_stdout
            else f"Recommended kappa={kscan.recommended_kappa:.3g}"
        )
        return 0

    outcome = run_keypoint_moseq_fit(bundle, pca, model_name=model_name, engine=engine)
    analysis = run_keypoint_moseq_analysis(
        outcome.results,
        output_dir=outcome.model_dir,
        config=bundle.config,
        min_frequency=min_frequency,
        render_grid_movies=render_grid_movies,
    )
    if events_csv_out:
        promote_syllables_to_events_csv(outcome.results, events_csv_out)
    payload = {
        "action": "fit",
        "model_dir": outcome.model_dir,
        "checkpoint": outcome.checkpoint_path,
        "recordings": len(outcome.results.recordings),
        "syllables": len(analysis.stats_pooled),
        "transition_entropy_bits": round(float(analysis.transitions.entropy_bits), 4),
        "artifacts": analysis.artifacts,
    }
    print(
        json.dumps(payload, indent=2)
        if json_stdout
        else f"Keypoint-MoSeq fit complete: {outcome.model_dir}"
    )
    return 0
