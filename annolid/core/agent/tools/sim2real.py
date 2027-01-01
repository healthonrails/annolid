from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import importlib.util
import json
import logging
import os
from pathlib import Path
import re
import threading
import time
import uuid
from typing import Any, Callable, ClassVar, Sequence

from annolid.utils.atomic_io import atomic_write_json

from .common import (
    _is_within_root,
    _normalize_allowed_read_roots,
    _resolve_read_path,
    _resolve_write_path,
)
from .function_base import FunctionTool

logger = logging.getLogger(__name__)

_VIDEO_EXTENSIONS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"})
_GOAL_PRESETS: dict[str, dict[str, Any]] = {
    "pose": {
        "task": "yolo_pose",
        "export_level": "instances",
        "pose_schema": "mouse13",
    },
    "body_parts": {
        "task": "yolo_seg",
        "export_level": "semantic_parts",
    },
    "fine_body_parts": {
        "task": "yolo_seg",
        "export_level": "fine_parts",
    },
    "hierarchical_body_parts": {
        "task": "yolo_seg",
        "export_level": "hierarchical_parts",
    },
    "instances": {
        "task": "yolo_seg",
        "export_level": "instances",
    },
}


def _slugify_project_name(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(raw or "").strip().lower()).strip(
        "_-"
    )
    return cleaned[:48] or "sim2real_project"


def _is_fallback_renderer(renderer: Any) -> bool:
    return "fallback" in str(renderer or "").strip().lower()


def _safe_find_spec(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, OSError, ValueError):
        return False


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _validate_job_id(job_id: str) -> str:
    jid = str(job_id or "").strip()
    if (
        not jid
        or "/" in jid
        or "\\" in jid
        or ".." in jid
        or not _SAFE_JOB_ID_RE.match(jid)
    ):
        raise ValueError(f"Invalid Sim-to-Real job_id: {job_id!r}")
    return jid


def _job_record_path(project_dir: str | Path, job_id: str) -> Path:
    safe_jid = _validate_job_id(job_id)
    jobs_dir = (Path(project_dir).expanduser().resolve() / "sim2real_jobs").resolve()
    candidate = (jobs_dir / f"{safe_jid}.json").resolve()
    if candidate.parent != jobs_dir:
        raise ValueError(f"Invalid Sim-to-Real job_id path: {job_id!r}")
    return candidate


@dataclass
class _Sim2RealBackgroundJob:
    job_id: str
    action: str
    project_dir: str
    created_at: float
    pid: int = field(default_factory=os.getpid)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    status: str = "running"
    progress_pct: int = 0
    stage: str = "Starting…"
    logs: list[str] = field(default_factory=list)
    result: Any = None
    error: str = ""
    ended_at: float | None = None
    thread: threading.Thread | None = None

    def snapshot(self, *, tail_lines: int = 40) -> dict[str, Any]:
        tail = max(1, min(400, int(tail_lines or 40)))
        payload: dict[str, Any] = {
            "job_id": self.job_id,
            "action": self.action,
            "project_dir": self.project_dir,
            "pid": int(self.pid),
            "status": self.status,
            "progress_pct": int(self.progress_pct),
            "stage": self.stage,
            "created_at": self.created_at,
            "ended_at": self.ended_at,
            "log_line_count": len(self.logs),
            "recent_logs": self.logs[-tail:],
        }
        if self.error:
            payload["error"] = self.error
        if self.result is not None:
            payload["result"] = self.result
        return payload


class Sim2RealJobManager:
    """Thread-safe registry for long-running Sim-to-Real bot jobs with atomic disk persistence."""

    def __init__(self, *, max_log_lines: int = 400, max_jobs: int = 64) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, _Sim2RealBackgroundJob] = {}
        self._max_log_lines = max(50, int(max_log_lines))
        self._max_jobs = max(8, int(max_jobs))

    @staticmethod
    def _persist_snapshot(snapshot: dict[str, Any]) -> None:
        proj = str(snapshot.get("project_dir") or "").strip()
        jid = str(snapshot.get("job_id") or "").strip()
        if not proj or not jid:
            return
        try:
            atomic_write_json(_job_record_path(proj, jid), snapshot)
        except (OSError, TypeError, ValueError):
            # Persistence is best-effort; never fail an active training run on telemetry write.
            logger.debug(
                "Failed to persist Sim2Real job snapshot for %s",
                jid,
                exc_info=True,
            )

    @staticmethod
    def _normalize_persisted_record(
        raw: dict[str, Any], *, tail_lines: int = 40
    ) -> dict[str, Any]:
        record = dict(raw)
        logs = record.get("recent_logs")
        if isinstance(logs, list):
            tail = max(1, min(400, int(tail_lines or 40)))
            record["recent_logs"] = logs[-tail:]
        status = str(record.get("status") or "").strip().lower()
        pid = int(record.get("pid") or 0)
        if status in {"running", "cancelling"} and pid != os.getpid():
            if not _is_pid_alive(pid):
                record["status"] = "interrupted"
                record["stage"] = "Interrupted (previous process exited)"
                if not record.get("error"):
                    record["error"] = (
                        f"Process {pid} exited before job completion. "
                        "Inspect sim2real_state.json or restart the step."
                    )
        record["persisted_only"] = True
        return record

    def _load_persisted_for_project(
        self, project_dir: str, *, tail_lines: int = 40
    ) -> list[dict[str, Any]]:
        jobs_dir = Path(project_dir).expanduser().resolve() / "sim2real_jobs"
        if not jobs_dir.is_dir():
            return []
        loaded: list[dict[str, Any]] = []
        for path in sorted(jobs_dir.glob("s2r_*.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(raw, dict) or not raw.get("job_id"):
                continue
            loaded.append(self._normalize_persisted_record(raw, tail_lines=tail_lines))
        return loaded

    def start(
        self,
        *,
        action: str,
        project_dir: str,
        runner: Callable[
            [
                Callable[[str], None],
                Callable[[int, str], None],
                threading.Event,
            ],
            Any,
        ],
    ) -> dict[str, Any]:
        canonical_proj = str(Path(project_dir).expanduser().resolve())
        with self._lock:
            for existing in self._jobs.values():
                if existing.project_dir == canonical_proj and existing.status in {
                    "running",
                    "cancelling",
                }:
                    raise RuntimeError(
                        f"A Sim-to-Real background job ({existing.job_id}, action={existing.action}) "
                        f"is already {existing.status} for {canonical_proj}. "
                        f"Poll it via action='job_status' or cancel it via action='cancel_job' first."
                    )

            job_id = f"s2r_{uuid.uuid4().hex[:10]}"
            job = _Sim2RealBackgroundJob(
                job_id=job_id,
                action=action,
                project_dir=canonical_proj,
                created_at=time.time(),
            )
            self._prune_locked()
            self._jobs[job_id] = job
            initial_snap = job.snapshot(tail_lines=40)
            self._persist_snapshot(initial_snap)

        def _log_cb(line: str) -> None:
            text = str(line or "").strip()
            if not text:
                return
            with self._lock:
                job.logs.append(text)
                if len(job.logs) > self._max_log_lines:
                    del job.logs[: len(job.logs) - self._max_log_lines]

        def _progress_cb(pct: int, label: str) -> None:
            with self._lock:
                new_pct = max(0, min(100, int(pct)))
                new_stage = str(label or "").strip()
                changed = (new_pct != job.progress_pct) or (
                    bool(new_stage) and new_stage != job.stage
                )
                job.progress_pct = new_pct
                if new_stage:
                    job.stage = new_stage
                if changed:
                    # Persist inside lock so disk writes remain strictly ordered
                    # and cannot overwrite a later terminal snapshot.
                    self._persist_snapshot(job.snapshot(tail_lines=60))

        def _worker() -> None:
            try:
                res = runner(_log_cb, _progress_cb, job.cancel_event)
                with self._lock:
                    if job.cancel_event.is_set() and job.status != "completed":
                        job.status = "cancelled"
                        job.stage = "Cancelled"
                    else:
                        job.status = "completed"
                        job.progress_pct = 100
                        job.stage = "Completed"
                    job.result = res
                    job.ended_at = time.time()
                    # Persist before releasing lock so any caller observing the
                    # terminal status also sees the terminal record on disk.
                    self._persist_snapshot(job.snapshot(tail_lines=100))
            except InterruptedError as exc:
                with self._lock:
                    job.status = "cancelled"
                    job.stage = "Cancelled"
                    job.error = str(exc)
                    job.ended_at = time.time()
                    self._persist_snapshot(job.snapshot(tail_lines=100))
            except Exception as exc:
                with self._lock:
                    job.status = "cancelled" if job.cancel_event.is_set() else "failed"
                    job.stage = "Cancelled" if job.cancel_event.is_set() else "Failed"
                    job.error = str(exc)
                    job.ended_at = time.time()
                    self._persist_snapshot(job.snapshot(tail_lines=100))

        thread = threading.Thread(
            target=_worker,
            name=f"annolid-sim2real-{job_id}",
            daemon=True,
        )
        job.thread = thread
        thread.start()
        return {
            "ok": True,
            "background": True,
            "job_id": job_id,
            "action": action,
            "project_dir": canonical_proj,
            "status": "running",
            "poll_hint": (
                f"Check progress with sim2real_workflow(action='job_status', job_id='{job_id}') "
                f"or cancel with sim2real_workflow(action='cancel_job', job_id='{job_id}')."
            ),
        }

    def _prune_locked(self) -> None:
        if len(self._jobs) < self._max_jobs:
            return
        finished = sorted(
            (
                j
                for j in self._jobs.values()
                if j.status not in {"running", "cancelling"}
            ),
            key=lambda j: float(j.ended_at or j.created_at),
        )
        while len(self._jobs) >= self._max_jobs and finished:
            oldest = finished.pop(0)
            self._jobs.pop(oldest.job_id, None)

    def get(
        self,
        job_id: str,
        *,
        project_dir: str | None = None,
        tail_lines: int = 40,
    ) -> dict[str, Any] | None:
        jid = str(job_id or "").strip()
        if jid:
            jid = _validate_job_id(jid)
        with self._lock:
            job = self._jobs.get(jid)
            if job is not None:
                return job.snapshot(tail_lines=tail_lines)
        if project_dir and jid:
            rec_path = _job_record_path(project_dir, jid)
            if rec_path.is_file():
                try:
                    raw = json.loads(rec_path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        return self._normalize_persisted_record(
                            raw, tail_lines=tail_lines
                        )
                except Exception:
                    return None
        return None

    def latest_for_project(
        self, project_dir: str, *, tail_lines: int = 20
    ) -> dict[str, Any] | None:
        target = str(Path(project_dir).expanduser().resolve())
        with self._lock:
            matches = [j for j in self._jobs.values() if j.project_dir == target]
            if matches:
                latest = max(matches, key=lambda j: float(j.created_at))
                return latest.snapshot(tail_lines=tail_lines)
        persisted = self._load_persisted_for_project(target, tail_lines=tail_lines)
        if not persisted:
            return None
        return max(persisted, key=lambda r: float(r.get("created_at") or 0.0))

    def list_jobs(
        self,
        *,
        project_dir: str | None = None,
        allowed_dir: Path | None = None,
        tail_lines: int = 10,
    ) -> list[dict[str, Any]]:
        target = (
            str(Path(project_dir).expanduser().resolve())
            if str(project_dir or "").strip()
            else ""
        )
        by_id: dict[str, dict[str, Any]] = {}
        with self._lock:
            for j in self._jobs.values():
                if target and j.project_dir != target:
                    continue
                if allowed_dir is not None and not _is_within_root(
                    Path(j.project_dir), allowed_dir
                ):
                    continue
                by_id[j.job_id] = j.snapshot(tail_lines=tail_lines)
        if target:
            for rec in self._load_persisted_for_project(target, tail_lines=tail_lines):
                jid = str(rec.get("job_id") or "")
                if jid and jid not in by_id:
                    if allowed_dir is not None and not _is_within_root(
                        Path(str(rec.get("project_dir") or target)), allowed_dir
                    ):
                        continue
                    by_id[jid] = rec
        return sorted(
            by_id.values(),
            key=lambda r: float(r.get("created_at") or 0.0),
            reverse=True,
        )

    def cancel(self, job_id: str, *, allowed_dir: Path | None = None) -> dict[str, Any]:
        jid = str(job_id or "").strip()
        with self._lock:
            job = self._jobs.get(jid)
            if job is None:
                return {"ok": False, "error": f"Unknown job_id: {jid}"}
            if allowed_dir is not None and not _is_within_root(
                Path(job.project_dir), allowed_dir
            ):
                raise PermissionError(
                    f"Job {jid} belongs to a project outside the allowed workspace."
                )
            if job.status != "running":
                return {
                    "ok": False,
                    "job_id": jid,
                    "status": job.status,
                    "error": f"Job {jid} is already {job.status}.",
                }
            job.cancel_event.set()
            job.status = "cancelling"
            job.stage = "Cancelling…"
            self._persist_snapshot(job.snapshot(tail_lines=60))
            return {
                "ok": True,
                "job_id": jid,
                "project_dir": job.project_dir,
                "status": "cancelling",
            }


_DEFAULT_SIM2REAL_JOB_MANAGER = Sim2RealJobManager()


def get_sim2real_job_manager() -> Sim2RealJobManager:
    return _DEFAULT_SIM2REAL_JOB_MANAGER


class Sim2RealTool(FunctionTool):
    """Run Annolid's end-to-end Sim-to-Real workflow for sampling user videos, 3D simulation, and model training."""

    _ACTIONS: ClassVar[set[str]] = {
        "preflight",
        "run_pipeline",
        "sample",
        "analyze",
        "generate",
        "iterate",
        "evaluate",
        "apply_recommendation",
        "report",
        "status",
        "job_status",
        "list_jobs",
        "cancel_job",
    }
    _BACKGROUND_CAPABLE_ACTIONS = frozenset(
        {"run_pipeline", "generate", "iterate", "evaluate"}
    )

    def __init__(
        self,
        *,
        allowed_dir: Path | None = None,
        allowed_read_roots: Sequence[str | Path] | None = None,
        default_accelerator: str = "T4",
        default_colab_backend: str = "auto",
        default_videos_provider: Callable[[], Sequence[str]] | None = None,
        job_manager: Sim2RealJobManager | None = None,
    ) -> None:
        self._allowed_dir = (
            Path(allowed_dir).expanduser().resolve()
            if allowed_dir is not None
            else None
        )
        self._allowed_read_roots = _normalize_allowed_read_roots(
            self._allowed_dir, allowed_read_roots
        )
        self._default_accelerator = (
            str(default_accelerator or "T4").strip().upper() or "T4"
        )
        self._default_colab_backend = (
            str(default_colab_backend or "auto").strip().lower() or "auto"
        )
        self._default_videos_provider = default_videos_provider
        self._job_manager = job_manager or get_sim2real_job_manager()

    @property
    def name(self) -> str:
        return "sim2real_workflow"

    @property
    def description(self) -> str:
        return (
            "Sample user videos, match recording environments to Annolid's 3D Mouse, Rat, or FlyBody "
            "simulation, generate environment-matched synthetic datasets for anatomical body parts "
            "(parts, semantic_parts, fine_parts, hierarchical_parts) or pose estimation "
            "(mouse13, calms7, topdown6 keypoints), and train/fine-tune/evaluate models "
            "(yolo, dino_kpseg, keypoint_rcnn) locally or on Google Colab. "
            "Use action='preflight' to verify 3D renderer and GPU readiness, action='run_pipeline' "
            "for a one-shot end-to-end workflow, and background=true for non-blocking long runs "
            "(monitored via job_status/list_jobs/cancel_job)."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": sorted(self._ACTIONS),
                    "description": (
                        "Workflow step: 'preflight' (check 3D renderer, local training, and Colab readiness), "
                        "'run_pipeline' (one-shot sample -> 3D simulate -> optional train/eval/report), "
                        "'sample'/'analyze' (sample user videos and match 3D environment), 'generate' (create 3D synthetic dataset), "
                        "'iterate' (closed-loop generate->train->eval), 'evaluate', 'apply_recommendation', 'report', 'status', "
                        "or background job controls ('job_status', 'list_jobs', 'cancel_job')."
                    ),
                },
                "project_dir": {
                    "type": "string",
                    "description": (
                        "Writable project directory storing sampled frames, profile, datasets, iterations, and reports. "
                        "Optional for preflight/run_pipeline/sample/analyze (auto-created inside workspace when omitted) and job actions."
                    ),
                },
                "goal": {
                    "type": "string",
                    "enum": [
                        "auto",
                        "pose",
                        "body_parts",
                        "fine_body_parts",
                        "hierarchical_body_parts",
                        "instances",
                    ],
                    "description": (
                        "High-level modeling goal preset: 'pose' (YOLO-Pose/COCO keypoints), "
                        "'body_parts' (5 semantic anatomical parts: head/snout/ear/torso/tail), "
                        "'fine_body_parts' (11 fine mouse parts), 'hierarchical_body_parts' (mouse + 5 semantic parts), "
                        "or 'instances' (whole-animal segmentation)."
                    ),
                },
                "example_videos": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of user video paths or image directories to sample and match.",
                },
                "video_dir": {
                    "type": "string",
                    "description": "Directory of user videos to auto-discover and sample (used if example_videos is omitted).",
                },
                "max_videos": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 50,
                    "description": "Maximum number of videos to discover from video_dir (default 12).",
                },
                "species": {
                    "type": "string",
                    "enum": ["auto", "mouse", "rat", "fly"],
                },
                "task": {
                    "type": "string",
                    "enum": ["yolo_seg", "yolo_pose", "yolo_detect"],
                },
                "export_level": {
                    "type": "string",
                    "enum": [
                        "instances",
                        "parts",
                        "semantic_parts",
                        "fine_parts",
                        "hierarchical_parts",
                    ],
                },
                "pose_schema": {
                    "type": "string",
                    "enum": ["mouse13", "calms7", "topdown6"],
                },
                "sampling_strategy": {
                    "type": "string",
                    "enum": ["diverse", "uniform"],
                },
                "samples_per_video": {
                    "type": "integer",
                    "minimum": 4,
                    "maximum": 120,
                },
                "mouse_subject_count": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 6,
                },
                "mouse_body_scale": {
                    "type": "number",
                    "minimum": 0.75,
                    "maximum": 1.35,
                },
                "arena": {"type": "string"},
                "camera_view": {"type": "string"},
                "lighting": {"type": "string"},
                "coat_pair": {"type": "string"},
                "occluder": {"type": "string"},
                "headstage": {"type": "string"},
                "scenarios": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "frames_per_scenario": {
                    "type": "integer",
                    "minimum": 4,
                    "maximum": 200,
                },
                "width": {"type": "integer", "minimum": 128, "maximum": 2560},
                "height": {"type": "integer", "minimum": 128, "maximum": 2560},
                "seed": {"type": "integer"},
                "photometry_strength": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0,
                },
                "domain_randomization": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0,
                },
                "composite_on_real_background": {"type": "boolean"},
                "export_coco": {"type": "boolean"},
                "real_labeled_dir": {
                    "type": "string",
                    "description": "Optional LabelMe folder of real labeled frames to mix into the synthetic dataset.",
                },
                "ground_truth_labelme_dir": {
                    "type": "string",
                    "description": "Optional LabelMe ground-truth folder for supervised OKS/PCK/IoU evaluation.",
                },
                "output_dir": {
                    "type": "string",
                    "description": "Optional custom output directory for generated datasets or reports.",
                },
                "train": {
                    "type": "boolean",
                    "description": "For action='run_pipeline': whether to train & evaluate after generating the 3D dataset (default true).",
                },
                "model": {
                    "type": "string",
                    "enum": ["yolo", "dino_kpseg", "keypoint_rcnn"],
                },
                "iterations": {"type": "integer", "minimum": 1, "maximum": 10},
                "train_backend": {"type": "string", "enum": ["colab", "local"]},
                "colab_backend": {
                    "type": "string",
                    "enum": ["auto", "cli", "api", "notebook"],
                },
                "accelerator": {"type": "string"},
                "high_mem": {"type": "boolean"},
                "session_name": {"type": "string"},
                "epochs": {"type": "integer", "minimum": 1},
                "imgsz": {"type": "integer", "minimum": 64},
                "batch": {"type": "integer", "minimum": 1},
                "weights": {"type": "string"},
                "conf": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "eval_max_frames": {"type": "integer", "minimum": 4, "maximum": 200},
                "target_score": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "auto_apply_recommendations": {"type": "boolean"},
                "keep_runtime": {"type": "boolean"},
                "allow_fallback": {"type": "boolean"},
                "background": {
                    "type": "boolean",
                    "description": (
                        "Run long-running actions (run_pipeline, generate, iterate, evaluate) in the background "
                        "and return a job_id immediately for polling via action='job_status'."
                    ),
                },
                "job_id": {
                    "type": "string",
                    "description": "Background job ID for action='job_status' or action='cancel_job'.",
                },
                "tail_lines": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 400,
                    "description": "Recent log line count to include in job_status/list_jobs.",
                },
            },
            "required": ["action"],
        }

    def _check_read(self, raw_path: str) -> str:
        return str(
            _resolve_read_path(
                raw_path,
                allowed_dir=self._allowed_dir,
                allowed_read_roots=self._allowed_read_roots,
            )
        )

    def _check_write(self, raw_path: str) -> str:
        return str(_resolve_write_path(raw_path, allowed_dir=self._allowed_dir))

    def _check_job_scope(self, job_snapshot: dict[str, Any]) -> None:
        if self._allowed_dir is None:
            return
        proj = str(job_snapshot.get("project_dir") or "").strip()
        if not proj or not _is_within_root(Path(proj), self._allowed_dir):
            raise PermissionError(
                f"Job {job_snapshot.get('job_id', '')} belongs to a project outside the allowed workspace."
            )

    def _resolve_weights_arg(self, raw_weights: Any) -> str | None:
        if not raw_weights:
            return None
        weights_str = str(raw_weights).strip()
        if not weights_str:
            return None
        expanded_weights = Path(weights_str).expanduser()
        if (
            weights_str.startswith(("~", "/", "\\", "."))
            or "/" in weights_str
            or "\\" in weights_str
            or expanded_weights.exists()
        ):
            return self._check_read(str(expanded_weights))
        return weights_str

    def _discover_videos_in_dir(
        self, raw_dir: str, *, max_videos: int = 12
    ) -> list[str]:
        resolved_dir = Path(self._check_read(raw_dir))
        if not resolved_dir.is_dir():
            raise ValueError(f"`video_dir` is not a directory: {raw_dir}")
        discovered: list[str] = []
        cap = max(1, min(50, int(max_videos or 12)))
        for child in sorted(resolved_dir.iterdir(), key=lambda p: p.name.lower()):
            if not child.is_file():
                continue
            if child.suffix.lower() not in _VIDEO_EXTENSIONS:
                continue
            # Validate every child individually so symlinks cannot escape read roots.
            discovered.append(self._check_read(str(child)))
            if len(discovered) >= cap:
                break
        if not discovered:
            raise ValueError(
                f"No video files ({', '.join(sorted(_VIDEO_EXTENSIONS))}) found in `video_dir`: {resolved_dir}"
            )
        return discovered

    def _resolve_input_videos(
        self,
        kwargs: dict[str, Any],
        *,
        existing_videos: Sequence[str] = (),
    ) -> tuple[list[str], str]:
        raw_videos = kwargs.get("example_videos") or []
        if isinstance(raw_videos, str):
            raw_videos = [raw_videos]
        cleaned = [str(v).strip() for v in raw_videos if str(v).strip()]
        if cleaned:
            return [self._check_read(v) for v in cleaned], "example_videos"

        video_dir = str(kwargs.get("video_dir") or "").strip()
        if video_dir:
            return (
                self._discover_videos_in_dir(
                    video_dir, max_videos=int(kwargs.get("max_videos") or 12)
                ),
                "video_dir",
            )

        if self._default_videos_provider is not None:
            try:
                active = list(self._default_videos_provider() or [])
            except Exception:
                active = []
            active_clean = [str(v).strip() for v in active if str(v).strip()]
            if active_clean:
                return [self._check_read(v) for v in active_clean], "active_gui_video"

        persisted = [str(v).strip() for v in existing_videos if str(v).strip()]
        if persisted:
            return [self._check_read(v) for v in persisted], "project_state"

        return [], "none"

    def _resolve_project_dir(
        self,
        project_dir: str | None,
        *,
        action_name: str,
        videos: Sequence[str] = (),
        goal: str = "",
        species: str = "",
    ) -> str:
        raw = str(project_dir or "").strip()
        if raw:
            return self._check_write(raw)
        if action_name not in {"run_pipeline", "sample", "analyze"}:
            raise ValueError(f"{action_name} requires `project_dir`.")
        if self._allowed_dir is None:
            raise ValueError(
                f"{action_name} requires `project_dir` when no default workspace is configured."
            )
        stem = Path(videos[0]).stem if videos else (species or "mouse")
        goal_part = (
            _slugify_project_name(goal) if goal and goal != "auto" else "sim2real"
        )
        slug = _slugify_project_name(
            f"{stem}_{goal_part}_{time.strftime('%Y%m%d_%H%M%S')}"
        )
        auto_dir = self._allowed_dir / "sim2real_projects" / slug
        return self._check_write(str(auto_dir))

    @staticmethod
    def _resolve_goal_defaults(
        kwargs: dict[str, Any], *, action_name: str
    ) -> tuple[str, str, str, str, bool | None]:
        goal = str(kwargs.get("goal") or "auto").strip().lower()
        model = str(kwargs.get("model") or "yolo").strip().lower()
        preset = _GOAL_PRESETS.get(goal, {})

        default_species = (
            "mouse" if action_name in {"sample", "run_pipeline"} else "auto"
        )
        species = str(kwargs.get("species") or default_species).strip().lower()

        task = str(kwargs.get("task") or "").strip().lower()
        export_level = str(kwargs.get("export_level") or "").strip().lower()
        pose_schema = str(kwargs.get("pose_schema") or "").strip().lower()

        if not task:
            if model in {"dino_kpseg", "keypoint_rcnn"}:
                task = "yolo_pose"
            elif preset.get("task"):
                task = str(preset["task"])
            elif export_level in {
                "parts",
                "semantic_parts",
                "fine_parts",
                "hierarchical_parts",
            }:
                task = "yolo_seg"
            elif action_name in {"sample", "run_pipeline"}:
                task = "yolo_pose"
            else:
                task = "yolo_seg"

        if not export_level:
            export_level = str(preset.get("export_level") or "instances")
        if not pose_schema:
            pose_schema = str(preset.get("pose_schema") or "mouse13")

        export_coco: bool | None
        if "export_coco" in kwargs and kwargs["export_coco"] is not None:
            export_coco = bool(kwargs["export_coco"])
        elif model == "keypoint_rcnn":
            export_coco = True
        else:
            export_coco = None
        return species, task, export_level, pose_schema, export_coco

    def _apply_sim_config_overrides(self, cfg: Any, kwargs: dict[str, Any]) -> Any:
        for field_name in (
            "species",
            "task",
            "export_level",
            "pose_schema",
            "arena",
            "camera_view",
            "lighting",
            "coat_pair",
            "occluder",
            "headstage",
        ):
            val = kwargs.get(field_name)
            if val and str(val).strip().lower() != "auto":
                setattr(cfg, field_name, str(val).strip())
        if kwargs.get("mouse_subject_count") is not None:
            cfg.mouse_subject_count = max(1, min(6, int(kwargs["mouse_subject_count"])))
        if kwargs.get("mouse_body_scale") is not None:
            cfg.mouse_body_scale = max(
                0.75, min(1.35, float(kwargs["mouse_body_scale"]))
            )
        if kwargs.get("composite_on_real_background") is not None:
            cfg.composite_on_real_background = bool(
                kwargs["composite_on_real_background"]
            )
        if kwargs.get("export_coco") is not None:
            cfg.export_coco = bool(kwargs["export_coco"])
        if kwargs.get("scenarios"):
            cfg.scenarios = [str(s) for s in kwargs["scenarios"]]
        if kwargs.get("frames_per_scenario") is not None:
            cfg.frames_per_scenario = int(kwargs["frames_per_scenario"])
        if kwargs.get("width") is not None:
            cfg.width = int(kwargs["width"])
        if kwargs.get("height") is not None:
            cfg.height = int(kwargs["height"])
        if kwargs.get("seed") is not None:
            cfg.seed = int(kwargs["seed"])
        if kwargs.get("photometry_strength") is not None:
            cfg.photometry_strength = max(
                0.0, min(1.0, float(kwargs["photometry_strength"]))
            )
        if kwargs.get("domain_randomization") is not None:
            cfg.domain_randomization = max(
                0.0, min(1.0, float(kwargs["domain_randomization"]))
            )
        if kwargs.get("real_labeled_dir"):
            cfg.real_labeled_dir = self._check_read(str(kwargs["real_labeled_dir"]))
        if kwargs.get("allow_fallback") is not None:
            cfg.allow_fallback = bool(kwargs["allow_fallback"])
        return cfg

    def _run_preflight(self) -> dict[str, Any]:
        assets_dir = Path(__file__).resolve().parents[3] / "gui" / "assets" / "threejs"
        mouse_scene_ok = (assets_dir / "two_mice.html").is_file()
        rat_scene_ok = (assets_dir / "rat_ncap.html").is_file()
        playwright_pkg = _safe_find_spec("playwright")
        chromium_ok = False
        chromium_error = ""
        if playwright_pkg:
            try:
                from playwright.sync_api import sync_playwright

                with sync_playwright() as p:
                    exe = Path(str(p.chromium.executable_path or ""))
                    chromium_ok = exe.is_file()
                    if not chromium_ok:
                        chromium_error = (
                            "Playwright Chromium binary is not installed "
                            "(`playwright install chromium`)."
                        )
            except Exception as exc:
                chromium_ok = False
                chromium_error = str(exc)
        else:
            chromium_error = "Playwright Python package is not installed."

        mouse_3d_ready = bool(playwright_pkg and chromium_ok and mouse_scene_ok)
        rat_3d_ready = bool(playwright_pkg and chromium_ok and rat_scene_ok)
        fly_3d_ready = bool(_safe_find_spec("flybody") and _safe_find_spec("mujoco"))

        torch_ok = _safe_find_spec("torch")
        ultralytics_ok = _safe_find_spec("ultralytics")
        torchvision_ok = _safe_find_spec("torchvision")
        transformers_ok = _safe_find_spec("transformers")

        colab_ready = False
        colab_summary = "Unavailable"
        try:
            from annolid.colab.service import ColabWorkflowService

            st = ColabWorkflowService().auth_status()
            cli_ok = bool((st.get("colab_cli") or {}).get("installed"))
            oauth_ok = bool((st.get("oauth_colab") or {}).get("ready"))
            colab_ready = cli_ok or oauth_ok
            colab_summary = (
                "ready"
                if colab_ready
                else "sign-in required (`annolid-run colab auth login --method personal`)"
            )
        except Exception as exc:
            colab_summary = f"check failed: {exc}"

        active_videos: list[str] = []
        if self._default_videos_provider is not None:
            try:
                for raw in self._default_videos_provider() or []:
                    text = str(raw or "").strip()
                    if text:
                        try:
                            active_videos.append(self._check_read(text))
                        except (OSError, RuntimeError, ValueError):
                            logger.debug(
                                "Skipping unreadable default video %r during preflight",
                                text,
                                exc_info=True,
                            )
            except Exception:
                active_videos = []

        recommendations: list[str] = []
        if not mouse_3d_ready:
            recommendations.append(
                "Install Playwright Chromium (`playwright install chromium`) for true 3D Mouse/Rat rendering, "
                "or pass explicit `allow_fallback=true` only for dry-run pipeline testing."
            )
        if not colab_ready and not (torch_ok and ultralytics_ok):
            recommendations.append(
                "Sign in to Google Colab (`annolid-run colab auth login --method personal`) "
                "or install local PyTorch + Ultralytics to train models."
            )
        elif not colab_ready:
            recommendations.append(
                "Google Colab is not signed in; use `train_backend='local'` or sign in to Colab for cloud GPU training."
            )

        return {
            "ok": True,
            "workspace": str(self._allowed_dir)
            if self._allowed_dir is not None
            else "",
            "renderers": {
                "mouse_3d_ready": mouse_3d_ready,
                "rat_3d_ready": rat_3d_ready,
                "fly_3d_ready": fly_3d_ready,
                "playwright_installed": playwright_pkg,
                "chromium_ready": chromium_ok,
                "mouse_3d_issue": "" if mouse_3d_ready else chromium_error,
            },
            "training": {
                "local_yolo_ready": bool(torch_ok and ultralytics_ok),
                "local_keypoint_rcnn_ready": bool(torch_ok and torchvision_ok),
                "local_dino_kpseg_ready": bool(torch_ok and transformers_ok),
                "colab_ready": colab_ready,
                "colab_status": colab_summary,
                "recommended_train_backend": (
                    "colab"
                    if colab_ready
                    else ("local" if (torch_ok and ultralytics_ok) else "colab")
                ),
            },
            "active_gui_videos": active_videos,
            "recommendations": recommendations,
        }

    async def execute(
        self, action: str, project_dir: str | None = None, **kwargs: Any
    ) -> str:
        action_name = str(action or "").strip().lower()
        if action_name not in self._ACTIONS:
            return "Error: Unsupported action. Use one of: " + ", ".join(
                sorted(self._ACTIONS)
            )
        try:
            if action_name == "preflight":
                payload = await asyncio.to_thread(self._run_preflight)
                return json.dumps(payload, indent=2, ensure_ascii=False)

            if action_name in {"job_status", "list_jobs", "cancel_job"}:
                payload = self._execute_job_control(action_name, project_dir, kwargs)
                return json.dumps(payload, indent=2, ensure_ascii=False)

            if (
                bool(kwargs.get("background", False))
                and action_name in self._BACKGROUND_CAPABLE_ACTIONS
            ):
                payload = self._start_background_action(
                    action_name, project_dir, kwargs
                )
                return json.dumps(payload, indent=2, ensure_ascii=False)

            payload = await asyncio.to_thread(
                self._execute_sync, action_name, project_dir, kwargs
            )
            return json.dumps(payload, indent=2, ensure_ascii=False)
        except Exception as exc:
            return f"Error: sim2real_workflow '{action_name}' failed: {exc}"

    def _execute_job_control(
        self,
        action_name: str,
        project_dir: str | None,
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        tail_lines = int(kwargs.get("tail_lines") or 40)
        proj_filter = (
            self._check_write(project_dir) if str(project_dir or "").strip() else None
        )
        if action_name == "list_jobs":
            jobs = self._job_manager.list_jobs(
                project_dir=proj_filter,
                allowed_dir=self._allowed_dir,
                tail_lines=min(tail_lines, 20),
            )
            return {"ok": True, "jobs": jobs, "count": len(jobs)}

        job_id = str(kwargs.get("job_id") or "").strip()
        if action_name == "cancel_job":
            if not job_id:
                raise ValueError("cancel_job requires `job_id`.")
            return self._job_manager.cancel(job_id, allowed_dir=self._allowed_dir)

        # job_status
        snap: dict[str, Any] | None = None
        if job_id:
            snap = self._job_manager.get(
                job_id, project_dir=proj_filter, tail_lines=tail_lines
            )
            if snap is not None:
                self._check_job_scope(snap)
        elif proj_filter:
            snap = self._job_manager.latest_for_project(
                proj_filter, tail_lines=tail_lines
            )
        else:
            jobs = self._job_manager.list_jobs(
                allowed_dir=self._allowed_dir, tail_lines=tail_lines
            )
            snap = jobs[0] if jobs else None
        if snap is None:
            raise ValueError(
                f"No Sim-to-Real background job found (job_id={job_id or 'latest'})."
            )
        return {"ok": True, "job": snap}

    def _prevalidate_for_background(
        self,
        action_name: str,
        project_dir: str | None,
        kwargs: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        """Validate paths and inputs eagerly before spawning a background thread."""
        prepared = dict(kwargs)
        existing_videos: list[str] = []
        raw_proj = str(project_dir or "").strip()
        if raw_proj:
            proj_resolved = self._check_write(raw_proj)
            from annolid.sim2real.models import (
                Sim2RealProjectState,
                Sim2RealProjectStore,
            )

            state_file = Path(proj_resolved) / Sim2RealProjectStore.STATE_FILENAME
            if state_file.is_file():
                try:
                    raw_state = json.loads(state_file.read_text(encoding="utf-8"))
                except Exception:
                    raw_state = None
                if isinstance(raw_state, dict):
                    existing_videos = [
                        str(v) for v in (raw_state.get("example_videos") or [])
                    ]
                    persisted_state = Sim2RealProjectState.from_dict(raw_state)
                    self._validate_persisted_state_paths(
                        persisted_state,
                        check_weights=(action_name in {"iterate", "run_pipeline"}),
                        check_videos=(action_name in {"iterate", "evaluate"}),
                        check_artifacts=True,
                    )
        else:
            proj_resolved = ""

        if action_name == "run_pipeline":
            videos, source = self._resolve_input_videos(
                prepared, existing_videos=existing_videos
            )
            if not videos:
                raise ValueError(
                    "run_pipeline requires `example_videos`, `video_dir`, an open GUI video, "
                    "or existing videos in `project_dir`."
                )
            prepared["example_videos"] = videos
            prepared["_video_source"] = source
            if not proj_resolved:
                proj_resolved = self._resolve_project_dir(
                    None,
                    action_name=action_name,
                    videos=videos,
                    goal=str(prepared.get("goal") or ""),
                    species=str(prepared.get("species") or ""),
                )
        elif not proj_resolved:
            proj_resolved = self._resolve_project_dir(None, action_name=action_name)

        if prepared.get("real_labeled_dir"):
            prepared["real_labeled_dir"] = self._check_read(
                str(prepared["real_labeled_dir"])
            )
        if prepared.get("ground_truth_labelme_dir"):
            prepared["ground_truth_labelme_dir"] = self._check_read(
                str(prepared["ground_truth_labelme_dir"])
            )
        if prepared.get("output_dir"):
            prepared["output_dir"] = self._check_write(str(prepared["output_dir"]))
        if action_name == "evaluate":
            weights_raw = str(prepared.get("weights") or "").strip()
            if not weights_raw:
                raise ValueError("evaluate requires `weights`.")
            prepared["weights"] = self._check_read(weights_raw)
        elif prepared.get("weights"):
            prepared["weights"] = self._resolve_weights_arg(prepared.get("weights"))
        return proj_resolved, prepared

    def _start_background_action(
        self,
        action_name: str,
        project_dir: str | None,
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        proj_resolved, prepared = self._prevalidate_for_background(
            action_name, project_dir, kwargs
        )
        return self._job_manager.start(
            action=action_name,
            project_dir=proj_resolved,
            runner=lambda log_cb, prog_cb, cancel_ev: self._execute_sync(
                action_name,
                proj_resolved,
                prepared,
                log_callback=log_cb,
                progress_callback=prog_cb,
                cancel_event=cancel_ev,
            ),
        )

    def _create_workflow_service(self, proj_resolved: str) -> Any:
        from annolid.sim2real.service import Sim2RealWorkflowService

        return Sim2RealWorkflowService(
            proj_resolved,
            allowed_read_roots=self._allowed_read_roots,
        )

    def _validate_persisted_state_paths(
        self,
        state: Any,
        *,
        cfg: Any = None,
        check_weights: bool = False,
        check_videos: bool = False,
        check_artifacts: bool = True,
    ) -> None:
        if cfg is not None and getattr(cfg, "real_labeled_dir", None):
            self._check_read(str(cfg.real_labeled_dir))
        if check_weights and getattr(state, "best_weights_path", None):
            self._check_read(str(state.best_weights_path))
        if check_videos:
            for video_item in getattr(state, "example_videos", ()) or ():
                if str(video_item or "").strip():
                    self._check_read(str(video_item))
        if check_artifacts:
            profile = getattr(state, "profile", None)
            if isinstance(profile, dict):
                for key in ("reference_background_path", "sample_montage_path"):
                    val = str(profile.get(key) or "").strip()
                    if val:
                        self._check_read(val)
                for bg_item in profile.get("reference_backgrounds") or ():
                    val = str(bg_item or "").strip()
                    if val:
                        self._check_read(val)
                for pv in profile.get("per_video_profiles") or ():
                    if isinstance(pv, dict):
                        val = str(pv.get("reference_background_path") or "").strip()
                        if val:
                            self._check_read(val)
            for it in getattr(state, "iterations", ()) or ():
                if not isinstance(it, dict):
                    continue
                ds = it.get("dataset")
                if isinstance(ds, dict):
                    for img in ds.get("preview_images") or ():
                        val = str(img or "").strip()
                        if val:
                            self._check_read(val)
                ev = it.get("evaluation")
                if isinstance(ev, dict):
                    ov = str(ev.get("overlay_contact_sheet_path") or "").strip()
                    if ov:
                        self._check_read(ov)

    def _execute_sync(
        self,
        action_name: str,
        project_dir: str | None,
        kwargs: dict[str, Any],
        *,
        log_callback: Callable[[str], None] | None = None,
        progress_callback: Callable[[int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Any:
        from annolid.sim2real.models import SimDatasetConfig
        from annolid.sim2real.service import Sim2RealWorkflowService

        if action_name in {"analyze", "sample", "run_pipeline"}:
            existing_videos: list[str] = []
            if str(project_dir or "").strip():
                proj_peek = self._check_write(str(project_dir))
                state_peek = Sim2RealWorkflowService(proj_peek).load_state()
                existing_videos = list(state_peek.example_videos or [])
            videos, video_source = self._resolve_input_videos(
                kwargs, existing_videos=existing_videos
            )
            if not videos:
                raise ValueError(
                    f"{action_name} requires `example_videos`, `video_dir`, or an open GUI video."
                )
            species, task, export_level, pose_schema, export_coco = (
                self._resolve_goal_defaults(kwargs, action_name=action_name)
            )
            proj_resolved = self._resolve_project_dir(
                project_dir,
                action_name=action_name,
                videos=videos,
                goal=str(kwargs.get("goal") or ""),
                species=species,
            )
            svc = self._create_workflow_service(proj_resolved)
            if progress_callback is not None:
                progress_callback(10, f"Sampling {len(videos)} user video(s)…")
            profile, sim_cfg = svc.analyze_videos(
                videos,
                species_hint=species,
                task=task,
                export_level=export_level,
                pose_schema=pose_schema,
                frames_per_scenario=int(kwargs.get("frames_per_scenario") or 24),
                max_samples_per_video=int(kwargs.get("samples_per_video") or 24),
                sampling_strategy=str(kwargs.get("sampling_strategy") or "diverse"),
                save_sampled_frames=True,
                export_coco=export_coco,
                mouse_subject_count=(
                    int(kwargs["mouse_subject_count"])
                    if kwargs.get("mouse_subject_count") is not None
                    else None
                ),
                mouse_body_scale=(
                    float(kwargs["mouse_body_scale"])
                    if kwargs.get("mouse_body_scale") is not None
                    else None
                ),
                log_callback=log_callback,
            )
            if action_name in {"analyze", "sample"}:
                return {
                    "ok": True,
                    "project_dir": proj_resolved,
                    "video_source": kwargs.get("_video_source") or video_source,
                    "example_videos": videos,
                    "profile": profile.to_dict(),
                    "sim_config": sim_cfg.to_dict(),
                    "next_steps": [
                        f"Generate dataset: sim2real_workflow(action='generate', project_dir='{proj_resolved}')",
                        f"Train & iterate: sim2real_workflow(action='iterate', project_dir='{proj_resolved}', background=true)",
                    ],
                }

            # run_pipeline: apply any extra overrides then generate or iterate
            sim_cfg = self._apply_sim_config_overrides(sim_cfg, kwargs)
            svc.update_sim_config(sim_cfg)
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError(
                    "Sim-to-Real pipeline cancelled after video sampling."
                )

            should_train = bool(kwargs.get("train", True))
            if not should_train:
                if progress_callback is not None:
                    progress_callback(45, "Generating matched 3D simulation dataset…")
                output_dir = (
                    self._check_write(str(kwargs["output_dir"]))
                    if kwargs.get("output_dir")
                    else None
                )
                artifact = svc.generate_dataset(
                    sim_cfg,
                    output_dir=output_dir,
                    log_callback=log_callback,
                )
                return {
                    "ok": True,
                    "stage": "dataset_generated",
                    "project_dir": proj_resolved,
                    "video_source": kwargs.get("_video_source") or video_source,
                    "example_videos": videos,
                    "profile": profile.to_dict(),
                    "sim_config": sim_cfg.to_dict(),
                    "dataset": artifact.to_dict(),
                    "used_fallback_renderer": _is_fallback_renderer(artifact.renderer),
                    "next_steps": [
                        f"Train & evaluate: sim2real_workflow(action='iterate', project_dir='{proj_resolved}', model='{kwargs.get('model') or 'yolo'}', background=true)",
                        f"Inspect in GUI: gui_open_sim2real_studio(project_dir='{proj_resolved}')",
                    ],
                }

            model_name = str(kwargs.get("model") or "yolo").strip().lower()
            weights = self._resolve_weights_arg(kwargs.get("weights"))
            self._validate_persisted_state_paths(
                svc.load_state(), cfg=sim_cfg, check_weights=True, check_videos=False
            )
            gt_dir = (
                self._check_read(str(kwargs["ground_truth_labelme_dir"]))
                if kwargs.get("ground_truth_labelme_dir")
                else None
            )
            conf_val = float(kwargs["conf"]) if kwargs.get("conf") is not None else 0.25
            target_score_val = (
                float(kwargs["target_score"])
                if kwargs.get("target_score") is not None
                else 0.88
            )
            records = svc.run_loop(
                iterations=int(kwargs.get("iterations") or 2),
                auto_apply_recommendations=bool(
                    kwargs.get("auto_apply_recommendations", True)
                ),
                sim_config=sim_cfg,
                train_backend=str(kwargs.get("train_backend") or "colab"),
                colab_backend=str(
                    kwargs.get("colab_backend") or self._default_colab_backend
                ),
                accelerator=str(kwargs.get("accelerator") or self._default_accelerator),
                high_mem=bool(kwargs.get("high_mem", False)),
                session_name=(
                    str(kwargs["session_name"]).strip()
                    if kwargs.get("session_name")
                    else None
                ),
                keep_runtime=bool(kwargs.get("keep_runtime", False)),
                model=model_name,
                weights=weights,
                epochs=int(kwargs.get("epochs") or 20),
                imgsz=int(kwargs.get("imgsz") or 640),
                batch=(
                    int(kwargs["batch"]) if kwargs.get("batch") is not None else None
                ),
                conf=conf_val,
                eval_max_frames=int(kwargs.get("eval_max_frames") or 24),
                ground_truth_labelme_dir=gt_dir,
                target_score=target_score_val,
                log_callback=log_callback,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )
            final_state = svc.load_state()
            used_fallback = any(
                _is_fallback_renderer((r.dataset or {}).get("renderer"))
                for r in records
            )
            return {
                "ok": True,
                "stage": "trained_and_evaluated",
                "project_dir": proj_resolved,
                "video_source": kwargs.get("_video_source") or video_source,
                "example_videos": videos,
                "profile": profile.to_dict(),
                "sim_config": sim_cfg.to_dict(),
                "iterations": [r.to_dict() for r in records],
                "best_iteration": final_state.best_iteration,
                "best_score": final_state.best_score,
                "best_weights_path": final_state.best_weights_path,
                "report_paths": final_state.report_paths,
                "used_fallback_renderer": used_fallback,
            }

        proj_resolved = self._resolve_project_dir(project_dir, action_name=action_name)
        svc = self._create_workflow_service(proj_resolved)

        if action_name == "status":
            state_dict = svc.load_state().to_dict()
            latest_job = self._job_manager.latest_for_project(
                proj_resolved, tail_lines=15
            )
            if latest_job is not None:
                state_dict["latest_background_job"] = latest_job
            return state_dict

        if action_name == "generate":
            state = svc.load_state()
            cfg = (
                SimDatasetConfig.from_dict(state.current_sim_config)
                if isinstance(state.current_sim_config, dict)
                else SimDatasetConfig()
            )
            if kwargs.get("goal") and str(kwargs.get("goal")).strip().lower() != "auto":
                _, task, export_level, pose_schema, export_coco = (
                    self._resolve_goal_defaults(kwargs, action_name=action_name)
                )
                if not kwargs.get("task"):
                    cfg.task = task
                if not kwargs.get("export_level"):
                    cfg.export_level = export_level
                if not kwargs.get("pose_schema"):
                    cfg.pose_schema = pose_schema
                if export_coco is not None and "export_coco" not in kwargs:
                    cfg.export_coco = export_coco
            cfg = self._apply_sim_config_overrides(cfg, kwargs)
            self._validate_persisted_state_paths(state, cfg=cfg)
            output_dir = (
                self._check_write(str(kwargs["output_dir"]))
                if kwargs.get("output_dir")
                else None
            )
            if progress_callback is not None:
                progress_callback(25, "Generating 3D simulation dataset…")
            artifact = svc.generate_dataset(
                cfg,
                output_dir=output_dir,
                log_callback=log_callback,
            )
            return artifact.to_dict()

        if action_name == "iterate":
            state = svc.load_state()
            cfg = (
                SimDatasetConfig.from_dict(state.current_sim_config)
                if isinstance(state.current_sim_config, dict)
                else SimDatasetConfig()
            )
            if kwargs.get("goal") and str(kwargs.get("goal")).strip().lower() != "auto":
                _, task, export_level, pose_schema, export_coco = (
                    self._resolve_goal_defaults(kwargs, action_name=action_name)
                )
                if not kwargs.get("task"):
                    cfg.task = task
                if not kwargs.get("export_level"):
                    cfg.export_level = export_level
                if not kwargs.get("pose_schema"):
                    cfg.pose_schema = pose_schema
                if export_coco is not None and "export_coco" not in kwargs:
                    cfg.export_coco = export_coco
            cfg = self._apply_sim_config_overrides(cfg, kwargs)
            self._validate_persisted_state_paths(
                state, cfg=cfg, check_weights=True, check_videos=True
            )
            weights = self._resolve_weights_arg(kwargs.get("weights"))
            gt_dir = (
                self._check_read(str(kwargs["ground_truth_labelme_dir"]))
                if kwargs.get("ground_truth_labelme_dir")
                else None
            )
            records = svc.run_loop(
                iterations=int(kwargs.get("iterations") or 2),
                auto_apply_recommendations=bool(
                    kwargs.get("auto_apply_recommendations", True)
                ),
                sim_config=cfg,
                train_backend=str(kwargs.get("train_backend") or "colab"),
                colab_backend=str(
                    kwargs.get("colab_backend") or self._default_colab_backend
                ),
                accelerator=str(kwargs.get("accelerator") or self._default_accelerator),
                high_mem=bool(kwargs.get("high_mem", False)),
                session_name=(
                    str(kwargs["session_name"]).strip()
                    if kwargs.get("session_name")
                    else None
                ),
                keep_runtime=bool(kwargs.get("keep_runtime", False)),
                model=str(kwargs.get("model") or "yolo"),
                weights=weights,
                epochs=int(kwargs.get("epochs") or 20),
                imgsz=int(kwargs.get("imgsz") or 640),
                batch=(
                    int(kwargs["batch"]) if kwargs.get("batch") is not None else None
                ),
                conf=(
                    float(kwargs["conf"]) if kwargs.get("conf") is not None else 0.25
                ),
                eval_max_frames=int(kwargs.get("eval_max_frames") or 24),
                ground_truth_labelme_dir=gt_dir,
                target_score=(
                    float(kwargs["target_score"])
                    if kwargs.get("target_score") is not None
                    else 0.88
                ),
                log_callback=log_callback,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )
            final_state = svc.load_state()
            return {
                "project_dir": proj_resolved,
                "iterations": [r.to_dict() for r in records],
                "best_iteration": final_state.best_iteration,
                "best_score": final_state.best_score,
                "best_weights_path": final_state.best_weights_path,
                "report_paths": final_state.report_paths,
                "used_fallback_renderer": any(
                    _is_fallback_renderer((r.dataset or {}).get("renderer"))
                    for r in records
                ),
            }

        if action_name == "evaluate":
            state = svc.load_state()
            self._validate_persisted_state_paths(state, check_videos=True)
            weights_raw = str(kwargs.get("weights") or "").strip()
            if not weights_raw:
                raise ValueError("evaluate requires `weights`.")
            weights = self._check_read(weights_raw)
            gt_dir = (
                self._check_read(str(kwargs["ground_truth_labelme_dir"]))
                if kwargs.get("ground_truth_labelme_dir")
                else None
            )
            if progress_callback is not None:
                progress_callback(20, "Evaluating checkpoint on example videos…")
            ev = svc.evaluate_existing_weights(
                weights_path=weights,
                model=str(kwargs.get("model") or "yolo"),
                train_backend=str(kwargs.get("train_backend") or "colab"),
                colab_backend=str(
                    kwargs.get("colab_backend") or self._default_colab_backend
                ),
                accelerator=str(kwargs.get("accelerator") or self._default_accelerator),
                session_name=(
                    str(kwargs["session_name"]).strip()
                    if kwargs.get("session_name")
                    else None
                ),
                keep_runtime=bool(kwargs.get("keep_runtime", False)),
                conf=(
                    float(kwargs["conf"]) if kwargs.get("conf") is not None else 0.25
                ),
                eval_max_frames=int(kwargs.get("eval_max_frames") or 24),
                ground_truth_labelme_dir=gt_dir,
                log_callback=log_callback,
                cancel_event=cancel_event,
            )
            return ev.to_dict()

        if action_name == "apply_recommendation":
            cfg, overrides = svc.apply_latest_recommendation()
            return {
                "sim_config": cfg.to_dict(),
                "suggested_train_overrides": overrides,
            }

        if action_name == "report":
            state = svc.load_state()
            self._validate_persisted_state_paths(state, check_artifacts=True)
            output_dir = (
                self._check_write(str(kwargs["output_dir"]))
                if kwargs.get("output_dir")
                else None
            )
            return svc.write_report(output_dir=output_dir)

        raise ValueError(f"Unsupported action: {action_name}")


__all__ = [
    "Sim2RealJobManager",
    "Sim2RealTool",
    "get_sim2real_job_manager",
]
