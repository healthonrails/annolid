"""Workspace profiles, guided behavioral assay recipes, and resumable batch study manager.

Pure Python + atomic JSON/NDJSON implementation supporting high-throughput behavioral
cohorts (30-120+ sessions or N-arena split videos) with zero heavy ML dependencies:

- Workspace profiles hide unrelated toolboxes (PDF, OCR, microscopy, simulation)
  for wet-lab users who want a clean Behavioral Assay or Ethogram workspace.
- Guided assay recipes pre-select standard presets, calibration checklists, and
  next actions for common rodent/ethology paradigms.
- Batch study manifests track per-session metadata (Subject, Group, Sex, Day,
  Timing OK, Seeded, Tracked, QC Warnings, Report) and support crash-safe
  resumable batch execution with 1-click QC-alert filtering.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

from annolid.core.media.timing import inspect_video_timing
from annolid.utils.atomic_io import atomic_write_json

__all__ = [
    "WORKSPACE_PROFILES",
    "ASSAY_RECIPES",
    "WorkspaceProfile",
    "AssayRecipe",
    "StudySessionRow",
    "BatchStudyManifest",
    "get_workspace_profile",
    "list_workspace_profiles",
    "list_assay_recipes",
    "discover_study_sessions",
    "refresh_study_status",
    "filter_study_sessions",
    "save_study_manifest",
    "load_study_manifest",
    "run_study_batch",
]

_VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


@dataclass(frozen=True)
class WorkspaceProfile:
    """Declarative UI visibility profile to reduce cognitive load for specific workflows."""

    key: str
    title: str
    description: str
    visible_docks: Tuple[str, ...]
    hidden_menu_groups: Tuple[str, ...]
    default_assay_profile: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "title": self.title,
            "description": self.description,
            "visible_docks": list(self.visible_docks),
            "hidden_menu_groups": list(self.hidden_menu_groups),
            "default_assay_profile": self.default_assay_profile,
        }


@dataclass(frozen=True)
class AssayRecipe:
    """Task-first guided workflow recipe for common behavioral paradigms."""

    key: str
    title: str
    workspace_profile: str
    assay_profile: Optional[str]
    zone_preset: Optional[str]
    recommended_steps: Tuple[str, ...]
    description: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "title": self.title,
            "workspace_profile": self.workspace_profile,
            "assay_profile": self.assay_profile,
            "zone_preset": self.zone_preset,
            "recommended_steps": list(self.recommended_steps),
            "description": self.description,
        }


WORKSPACE_PROFILES: Dict[str, WorkspaceProfile] = {
    "behavioral_assay": WorkspaceProfile(
        key="behavioral_assay",
        title="Behavioral Assay (OFT / EPM / NOR / Mazes)",
        description=(
            "Streamlined wet-lab workspace focused on arena calibration, standard zone "
            "presets, blinding, kinematics, and publication reports."
        ),
        visible_docks=("file_dock", "zone_dock", "label_dock", "timeline_dock"),
        hidden_menu_groups=("pdf_reader", "ocr", "microscopy", "sim2real", "3d_atlas"),
        default_assay_profile="open_field",
    ),
    "multi_animal_tracking": WorkspaceProfile(
        key="multi_animal_tracking",
        title="Multi-Animal Pose & Tracking",
        description=(
            "Focused on Cutie/SAM/YOLO tracking, bidirectional identity verification, "
            "Identity Governor swap repair, pose QC, and multi-arena batching."
        ),
        visible_docks=(
            "file_dock",
            "label_dock",
            "shape_dock",
            "timeline_dock",
            "frame_queue_dock",
        ),
        hidden_menu_groups=("pdf_reader", "ocr", "microscopy", "3d_atlas"),
        default_assay_profile="generic",
    ),
    "ethogram_multimodal": WorkspaceProfile(
        key="ethogram_multimodal",
        title="Ethogram, Photometry & USV Multimodal",
        description=(
            "Focused on BORIS ethogram coding, synchronized external physiology traces, "
            "PETH/z-score heatmaps, USV spectrogram coupling, and active-learning classifiers."
        ),
        visible_docks=(
            "file_dock",
            "timeline_dock",
            "boris_sync_dock",
            "audio_dock",
            "label_dock",
        ),
        hidden_menu_groups=("pdf_reader", "ocr", "microscopy", "sim2real"),
        default_assay_profile="generic",
    ),
    "full_research_suite": WorkspaceProfile(
        key="full_research_suite",
        title="Full Research Suite (All Tools)",
        description="Displays all Annolid menus, docks, microscopy, simulation, and developer tools.",
        visible_docks=(
            "file_dock",
            "label_dock",
            "shape_dock",
            "zone_dock",
            "timeline_dock",
            "boris_sync_dock",
            "audio_dock",
            "frame_queue_dock",
        ),
        hidden_menu_groups=(),
        default_assay_profile=None,
    ),
}

ASSAY_RECIPES: Tuple[AssayRecipe, ...] = (
    AssayRecipe(
        key="open_field_maze",
        title="Open Field / Maze Assay (OFT, EPM, Y-Maze, Light-Dark)",
        workspace_profile="behavioral_assay",
        assay_profile="open_field",
        zone_preset="open_field",
        recommended_steps=(
            "Audit video timing (CFR / hardware timestamps)",
            "Calibrate arena scale (2-point ruler or 4-corner homography)",
            "Apply standard zone preset (Open Field / EPM / Y-Maze / Light-Dark)",
            "Track subject and generate Unified Report with ARRIVE 2.0 card",
        ),
        description="Turnkey EthoVision/ANY-maze replacement with physical cm units and assay indices.",
    ),
    AssayRecipe(
        key="novel_object_social",
        title="Novel Object Recognition (NOR) / 3-Chamber Social",
        workspace_profile="behavioral_assay",
        assay_profile="three_chamber_social",
        zone_preset="three_chamber_social",
        recommended_steps=(
            "Create zero-copy blinded session manifest",
            "Calibrate arena floor homography",
            "Place 3-Chamber or NOR object interaction zones",
            "Run zone & nose-point exploration analysis and unblind at cohort stage",
        ),
        description="Computes Discrimination Index (DI), Sociability Index, and Social Novelty Index.",
    ),
    AssayRecipe(
        key="resident_intruder_social",
        title="Resident-Intruder & Group Social Hierarchy",
        workspace_profile="multi_animal_tracking",
        assay_profile="generic",
        zone_preset=None,
        recommended_steps=(
            "Seed animal identities at segment boundaries",
            "Run bidirectional Cutie tracking & triage <0.3% disagreement frames",
            "Extract directed social primitives (approach, chase, retreat, displacement)",
            "Compute Elo trajectories, David's Score, Landau's h', and social network SVGs",
        ),
        description="Identity-verified multi-animal tracking through dominance hierarchy analytics.",
    ),
    AssayRecipe(
        key="multi_arena_high_throughput",
        title="Multi-Arena High-Throughput Batch (4-8 Arenas / Camera)",
        workspace_profile="behavioral_assay",
        assay_profile="open_field",
        zone_preset="open_field",
        recommended_steps=(
            "Define virtual arena ROI grid (no video re-encoding required)",
            "Register cohort videos in Batch Study Table with Subject/Group/Sex/Day",
            "Run resumable batch tracking & split per-arena coordinates",
            "Filter QC alerts and run 2-way factorial (Genotype x Sex) cohort statistics",
        ),
        description="Scales single-camera multi-cage recordings across 30-120+ cohort videos.",
    ),
    AssayRecipe(
        key="photometry_usv_multimodal",
        title="Photometry / Electrophysiology / USV Multimodal",
        workspace_profile="ethogram_multimodal",
        assay_profile="generic",
        zone_preset=None,
        recommended_steps=(
            "Auto-align video and external TTL clocks via Sync LED ROI pulse train",
            "Score or discover behavior motifs (A-SOiD active learning / unsupervised motifs)",
            "Generate baseline z-scored PETH + circular-shift permutation CIs & USV coupling",
            "Export DANDI-ready NWB (ndx-pose + TimeIntervals) or movement NetCDF dataset",
        ),
        description="Links behavior bouts to fiber photometry, TTLs, and ultrasonic vocalizations.",
    ),
)


def get_workspace_profile(key: str) -> WorkspaceProfile:
    norm = str(key or "").strip().lower()
    if norm in WORKSPACE_PROFILES:
        return WORKSPACE_PROFILES[norm]
    raise KeyError(
        f"Unknown workspace profile '{key}'. Choose one of: {sorted(WORKSPACE_PROFILES)}"
    )


def list_workspace_profiles() -> List[WorkspaceProfile]:
    return list(WORKSPACE_PROFILES.values())


def list_assay_recipes() -> List[AssayRecipe]:
    return list(ASSAY_RECIPES)


@dataclass
class StudySessionRow:
    """Single video or virtual-arena row in a resumable batch study manifest."""

    session_id: str
    video_path: str
    arena_id: str = ""
    subject: str = ""
    group: str = "ungrouped"
    sex: str = ""
    day: str = ""
    timing_status: str = "unchecked"  # unchecked | ok | vfr_warning | error
    seeded: bool = False
    tracked: bool = False
    qc_warnings: int = 0
    qc_notes: str = ""
    report_path: str = ""
    status: str = "pending"  # pending | completed | failed | skipped
    last_error: str = ""
    updated_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "StudySessionRow":
        return cls(
            session_id=str(payload.get("session_id") or "").strip(),
            video_path=str(payload.get("video_path") or "").strip(),
            arena_id=str(payload.get("arena_id") or "").strip(),
            subject=str(payload.get("subject") or "").strip(),
            group=str(payload.get("group") or "ungrouped").strip() or "ungrouped",
            sex=str(payload.get("sex") or "").strip(),
            day=str(payload.get("day") or "").strip(),
            timing_status=str(payload.get("timing_status") or "unchecked").strip(),
            seeded=bool(payload.get("seeded", False)),
            tracked=bool(payload.get("tracked", False)),
            qc_warnings=int(payload.get("qc_warnings", 0) or 0),
            qc_notes=str(payload.get("qc_notes") or "").strip(),
            report_path=str(payload.get("report_path") or "").strip(),
            status=str(payload.get("status") or "pending").strip(),
            last_error=str(payload.get("last_error") or "").strip(),
            updated_at=str(payload.get("updated_at") or "").strip(),
            metadata=dict(payload.get("metadata") or {}),
        )


@dataclass
class BatchStudyManifest:
    """Crash-safe cohort study table coordinating multi-video / multi-arena execution."""

    study_name: str
    workspace_profile: str = "behavioral_assay"
    recipe_key: str = "open_field_maze"
    root_dir: str = ""
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    sessions: List[StudySessionRow] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "annolid_batch_study_manifest/v1",
            "study_name": self.study_name,
            "workspace_profile": self.workspace_profile,
            "recipe_key": self.recipe_key,
            "root_dir": self.root_dir,
            "created_at": self.created_at,
            "summary": self.summary_counts(),
            "sessions": [s.to_dict() for s in self.sessions],
        }

    def summary_counts(self) -> Dict[str, int]:
        total = len(self.sessions)
        return {
            "total": total,
            "pending": sum(1 for s in self.sessions if s.status == "pending"),
            "completed": sum(1 for s in self.sessions if s.status == "completed"),
            "failed": sum(1 for s in self.sessions if s.status == "failed"),
            "seeded": sum(1 for s in self.sessions if s.seeded),
            "tracked": sum(1 for s in self.sessions if s.tracked),
            "qc_alert_sessions": sum(
                1
                for s in self.sessions
                if s.qc_warnings > 0
                or s.timing_status in {"vfr_warning", "error"}
                or s.status == "failed"
            ),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BatchStudyManifest":
        return cls(
            study_name=str(payload.get("study_name") or "Untitled Study").strip(),
            workspace_profile=str(
                payload.get("workspace_profile") or "behavioral_assay"
            ).strip(),
            recipe_key=str(payload.get("recipe_key") or "open_field_maze").strip(),
            root_dir=str(payload.get("root_dir") or "").strip(),
            created_at=str(
                payload.get("created_at") or datetime.now(timezone.utc).isoformat()
            ),
            sessions=[
                StudySessionRow.from_dict(item)
                for item in (payload.get("sessions") or [])
                if isinstance(item, Mapping)
            ],
        )


def _has_seed_annotations(video_path: Path) -> bool:
    ann_dir = video_path.with_suffix("")
    if not ann_dir.is_dir():
        return False
    if any(ann_dir.glob("*_annotations.ndjson")):
        return True
    for jp in ann_dir.glob("*.json"):
        if not jp.name.endswith("_zones.json") and not jp.name.endswith(
            "_tracking_stats.json"
        ):
            return True
    return False


def _find_tracking_csv(video_path: Path, arena_id: str = "") -> Optional[Path]:
    stem = video_path.stem
    candidates: List[Path] = []
    if arena_id:
        candidates.extend(
            [
                video_path.parent / f"{stem}_{arena_id}_tracking.csv",
                video_path.parent / f"{stem}_{arena_id}.csv",
            ]
        )
    candidates.extend(
        [
            video_path.parent / f"{stem}_tracking.csv",
            video_path.parent / f"{stem}_tracked.csv",
        ]
    )
    for c in candidates:
        if c.is_file():
            return c
    return None


def _find_report_html(video_path: Path, arena_id: str = "") -> Optional[Path]:
    stem = f"{video_path.stem}_{arena_id}" if arena_id else video_path.stem
    for cand in (
        video_path.parent / f"{stem}_report" / "report.html",
        video_path.parent / f"{stem}_analysis_report" / "report.html",
        video_path.parent / f"{stem}_report.html",
    ):
        if cand.is_file():
            return cand
    return None


def discover_study_sessions(
    root_dir: Path | str,
    *,
    study_name: Optional[str] = None,
    workspace_profile: str = "behavioral_assay",
    recipe_key: str = "open_field_maze",
    arena_ids: Optional[Sequence[str]] = None,
    recursive: bool = True,
) -> BatchStudyManifest:
    """Scan a directory of cohort videos into a new ``BatchStudyManifest``."""
    root = Path(root_dir).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Study directory not found: {root}")
    iterator: Iterable[Path] = root.rglob("*") if recursive else root.glob("*")
    videos = sorted(
        p
        for p in iterator
        if p.is_file()
        and p.suffix.lower() in _VIDEO_SUFFIXES
        and not p.name.startswith(".")
    )
    from collections import Counter

    stem_counts = Counter(v.stem for v in videos)
    clean_arenas = [str(a).strip() for a in (arena_ids or ()) if str(a).strip()]
    rows: List[StudySessionRow] = []
    for vid in videos:
        if stem_counts[vid.stem] > 1:
            try:
                rel_parts = vid.relative_to(root).with_suffix("").parts
                base_id = "__".join(rel_parts)
            except ValueError:
                base_id = vid.stem
        else:
            base_id = vid.stem
        if clean_arenas:
            for arena in clean_arenas:
                rows.append(
                    StudySessionRow(
                        session_id=f"{base_id}__{arena}",
                        video_path=str(vid),
                        arena_id=arena,
                        subject=f"{base_id}_{arena}",
                    )
                )
        else:
            rows.append(
                StudySessionRow(
                    session_id=base_id,
                    video_path=str(vid),
                    subject=base_id,
                )
            )
    manifest = BatchStudyManifest(
        study_name=study_name or root.name,
        workspace_profile=workspace_profile,
        recipe_key=recipe_key,
        root_dir=str(root),
        sessions=rows,
    )
    return refresh_study_status(manifest, probe_timing=False)


def refresh_study_status(
    manifest: BatchStudyManifest,
    *,
    probe_timing: bool = False,
) -> BatchStudyManifest:
    """Inspect disk artifacts (seeds, tracking CSVs, reports, optional VFR timing) for every row."""
    now = datetime.now(timezone.utc).isoformat()
    for row in manifest.sessions:
        vpath = Path(row.video_path)
        warnings_count = 0
        notes: List[str] = []
        if not vpath.is_file():
            row.timing_status = "error"
            warnings_count += 1
            notes.append("video missing")
        else:
            row.seeded = _has_seed_annotations(vpath)
            trk = _find_tracking_csv(vpath, row.arena_id)
            row.tracked = trk is not None
            rep = _find_report_html(vpath, row.arena_id)
            if rep is not None:
                row.report_path = str(rep)
            if probe_timing:
                try:
                    t_rep = inspect_video_timing(vpath, max_packets=600)
                    gap_count = len(t_rep.dropped_frame_gaps)
                    if t_rep.is_vfr or gap_count > 0:
                        row.timing_status = "vfr_warning"
                        warnings_count += 1
                        notes.append(f"VFR/gaps={gap_count}")
                    else:
                        row.timing_status = "ok"
                except Exception as exc:
                    row.timing_status = "error"
                    warnings_count += 1
                    notes.append(f"timing error: {exc}")
        if row.status == "failed" and row.last_error:
            warnings_count += 1
            notes.append(row.last_error)
        row.qc_warnings = max(
            warnings_count, int(row.metadata.get("qc_warnings", 0) or 0)
        )
        if notes:
            row.qc_notes = "; ".join(notes)
        row.updated_at = now
    return manifest


def filter_study_sessions(
    manifest: BatchStudyManifest,
    *,
    qc_alerts_only: bool = False,
    group: Optional[str] = None,
    status: Optional[str] = None,
) -> List[StudySessionRow]:
    """Filter study rows by QC alert state, experimental group, or execution status."""
    out: List[StudySessionRow] = []
    grp_filter = str(group or "").strip().lower()
    st_filter = str(status or "").strip().lower()
    for row in manifest.sessions:
        if qc_alerts_only:
            has_alert = (
                row.qc_warnings > 0
                or row.timing_status in {"vfr_warning", "error"}
                or row.status == "failed"
            )
            if not has_alert:
                continue
        if grp_filter and row.group.strip().lower() != grp_filter:
            continue
        if st_filter and row.status.strip().lower() != st_filter:
            continue
        out.append(row)
    return out


def save_study_manifest(
    manifest: BatchStudyManifest,
    output_path: Path | str,
) -> Path:
    dst = Path(output_path).expanduser().resolve()
    atomic_write_json(dst, manifest.to_dict())
    return dst


def load_study_manifest(manifest_path: Path | str) -> BatchStudyManifest:
    src = Path(manifest_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Study manifest not found: {src}")
    payload = json.loads(src.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"Invalid study manifest JSON object: {src}")
    return BatchStudyManifest.from_dict(payload)


def run_study_batch(
    manifest_path: Path | str,
    *,
    session_runner: Callable[[StudySessionRow], Mapping[str, Any] | None],
    resume: bool = True,
    retry_failed: bool = False,
) -> BatchStudyManifest:
    """Execute a resumable study batch with crash-safe checkpointing after each session."""
    mpath = Path(manifest_path).expanduser().resolve()
    manifest = load_study_manifest(mpath)
    for row in manifest.sessions:
        if resume and row.status == "completed":
            continue
        if resume and row.status == "failed" and not retry_failed:
            continue
        try:
            res = session_runner(row) or {}
            row.status = "completed"
            row.last_error = ""
            if "tracked" in res:
                row.tracked = bool(res["tracked"])
            if res.get("report_path"):
                row.report_path = str(res["report_path"])
            if "qc_warnings" in res:
                row.qc_warnings = int(res["qc_warnings"] or 0)
                row.metadata["qc_warnings"] = row.qc_warnings
            if "qc_notes" in res:
                row.qc_notes = str(res["qc_notes"] or "")
        except Exception as exc:
            row.status = "failed"
            row.last_error = str(exc)
            row.qc_warnings = max(1, row.qc_warnings)
            row.qc_notes = str(exc)
        row.updated_at = datetime.now(timezone.utc).isoformat()
        save_study_manifest(manifest, mpath)
    return manifest
