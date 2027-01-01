"""Framework-agnostic orchestration service for the Annolid Simulation Studio GUI & CLI.

Provides runtime readiness probing, unified simulator catalog metadata, background-safe
MuJoCo mouse behavior batch execution with cooperative cancellation, mapping template
generation, saved run discovery, and isolated subprocess command builders for live
MuJoCo / Blender sessions.

All heavy/optional dependencies (``mujoco``, ``cv2``, ``imageio``) are imported lazily so
lean Annolid installs and frozen desktop bundles import this module cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from annolid.infrastructure.digital_twin_assets import (
    DigitalTwinOfflineError,
    get_cached_pack_dir,
)
from annolid.utils.coerce import safe_float, safe_int
from annolid.utils.logger import logger
from annolid.services.digital_twin_assets import (
    ensure_digital_twin_pack,
    list_digital_twin_packs,
    resolve_digital_twin_pack,
)
from annolid.simulation.mouse_mujoco import (
    MOUSE_STRAIN_PALETTES,
    SUPPORTED_MOUSE_STRAINS,
    default_bundled_mouse_mujoco_asset_dir,
    discover_blender_mujoco_meshes,
    normalize_mouse_strain,
)
from annolid.simulation.mouse_mujoco_tasks import (
    MOUSE_CONTROLLER_DISPLAY_NAMES,
    MOUSE_TASK_DESCRIPTIONS,
    SUPPORTED_MOUSE_CONTROLLERS,
    SUPPORTED_MOUSE_TASKS,
    MouseBehaviorTaskConfig,
    MouseTaskResult,
    export_ethogram_boris_csv,
    export_task_annolid_ndjson,
    export_task_report_json,
    normalize_mouse_controller,
    normalize_mouse_task,
    render_mouse_task_video,
    run_mouse_behavior_task,
)

DEFAULT_BLENDER_MUJOCO_ASSETS_REL = Path(
    "output/blender_mouse_digital_twin/mujoco_assets"
)
DEFAULT_MOUSE_SIM_OUTPUT_REL = Path("output/mujoco_mouse_behaviors")

MOUSE_CAMERA_PRESETS: Tuple[Tuple[str, str, bool], ...] = (
    ("Split-Screen (Perspective + Overhead)", "cam_iso", True),
    ("Isometric Arena View", "cam_iso", False),
    ("Overhead Arena View", "cam_overhead", False),
    ("Close-Up Tracking View", "cam_track", False),
    ("Macro Portrait View", "cam_macro", False),
)

MOUSE_STRAIN_DISPLAY_NAMES: Dict[str, str] = {
    "agouti": "Agouti (Wild-Type Brown)",
    "c57bl6": "C57BL/6J (Jet Black)",
    "balbc": "BALB/c (Albino Ruby-Eyed)",
}

MOUSE_TASK_DISPLAY_NAMES: Dict[str, str] = {
    "open_field": "Open Field Test (OFT)",
    "novel_object": "Novel Object Recognition (NOR)",
    "foraging": "Pellet Foraging",
    "elevated_plus_maze": "Elevated Plus Maze (EPM)",
    "t_maze": "T-Maze Spatial Choice (VTE)",
    "social_dyad": "Two-Mouse Social Dyad",
    "fpct_competition": "Food Pellet Competition Test (FPCT)",
    "tube_test": "Dominance Tube Test",
}

MOUSE_TASK_READOUT_HINTS: Dict[str, str] = {
    "open_field": "Thigmotaxis %, center time %, distance, rearing & grooming bouts",
    "novel_object": "Novel vs. familiar sniff time, Discrimination Index (DI)",
    "foraging": "Pellets collected (0–3), collection latencies, post-meal grooming",
    "elevated_plus_maze": "Open vs. closed arm time %, entries, edge head-dips, fall safety",
    "t_maze": "Choice-point VTE scan duration, baited arm accuracy, reward latency",
    "social_dyad": "Nose-to-nose, anogenital sniff, social proximity %, following",
    "fpct_competition": "1-DOF sliding block displacement, push durations, pellet harvest latency & winner",
    "tube_test": "Head-to-head contact latency, centerline shift, push/retreat bouts & winner",
}

FLYBODY_BEHAVIORS: Tuple[Tuple[str, str], ...] = (
    ("Walk Imitation", "walk_imitation"),
    ("Flight Imitation", "flight_imitation"),
    ("Escape Takeoff", "escape_takeoff"),
    ("Grooming", "grooming"),
)

POSE_REPLAY_BACKENDS: Tuple[Tuple[str, str], ...] = (
    ("Mouse MuJoCo (Mus musculus, 26 DOFs)", "mouse_mujoco"),
    ("FlyBody (Drosophila, MuJoCo)", "flybody"),
    ("Rat NCAP (Long-Evans Rat v2, 38 DOFs)", "rat_ncap"),
    ("Identity (Direct Pose Pass-Through)", "identity"),
)

SIMULATOR_CATALOG: Tuple[Dict[str, str], ...] = (
    {
        "id": "mouse_mujoco",
        "title": "MuJoCo Mouse Digital Twin (8 Behavior Assays)",
        "species": "Mus musculus",
        "engine": "MuJoCo 3.5 Rigid-Body + Deformable Skin",
        "summary": (
            "26-DOF physically simulated mouse (~30 g) with spinal CPG gait, "
            "paw touch & whisker sensors, 3 coat strains, optional Blender skin, "
            "and 8 closed-loop neuroscience assays."
        ),
        "action_kind": "mouse_mujoco",
    },
    {
        "id": "two_mice_html",
        "title": "Mouse Behavior Simulator (Interactive 3D Web)",
        "species": "Mus musculus",
        "engine": "Three.js WebGL",
        "summary": (
            "Real-time browser/in-app 3D mouse arena with configurable enclosures, "
            "coat pairs, multi-camera views, and live synthetic capture."
        ),
        "action_kind": "threejs_example",
    },
    {
        "id": "fly_brain_mouse_html",
        "title": "Fly-Brain Mouse (Connectome-Driven 3D)",
        "species": "Mus musculus × Drosophila connectome",
        "engine": "Spiking Connectome + Three.js",
        "summary": (
            "Drive a 3D mouse with a live spiking Drosophila connectome, "
            "dopaminergic plasticity, and interactive optogenetic stimulation."
        ),
        "action_kind": "threejs_example",
    },
    {
        "id": "rat_ncap",
        "title": "Rat NCAP (Long-Evans Rat v2)",
        "species": "Rattus norvegicus",
        "engine": "Spinal NCAP Circuit + Three.js / MuJoCo",
        "summary": (
            "38-DOF biomechanical Long-Evans rat with spinal rhythm-generator "
            "circuit, flexor-extensor muscle interfaces, gait transitions, and in-silico ablations."
        ),
        "action_kind": "rat_ncap",
    },
    {
        "id": "flybody",
        "title": "FlyBody (Drosophila Whole-Body MuJoCo)",
        "species": "Drosophila melanogaster",
        "engine": "MuJoCo / dm_control (Optional Runtime)",
        "summary": (
            "Whole-body biomechanical fruit fly supporting live walk, flight, "
            "escape, and grooming rollouts rendered in Annolid's 3D viewer."
        ),
        "action_kind": "flybody",
    },
    {
        "id": "sim2real_studio",
        "title": "Sim-to-Real Studio (3D Sim → Colab Training)",
        "species": "Mouse / Rat / Fly",
        "engine": "Synthetic Rendering + Google Colab",
        "summary": (
            "Match real example videos to 3D simulation scenes, synthesize labeled "
            "datasets, fine-tune detectors/pose models on Colab, and evaluate."
        ),
        "action_kind": "sim2real",
    },
)


def _atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(text)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def default_repo_root() -> Path:
    """Resolve the Annolid repository/package root directory."""
    return Path(__file__).resolve().parents[2]


def discover_default_blender_asset_dir(
    search_roots: Sequence[str | Path] | None = None,
) -> Optional[Path]:
    """Find an existing Blender-exported MuJoCo mouse visual asset directory if present."""
    candidates: List[Path] = []
    if search_roots:
        for root in search_roots:
            candidates.append(Path(root).expanduser())
    candidates.extend(
        [
            Path.cwd() / DEFAULT_BLENDER_MUJOCO_ASSETS_REL,
            default_repo_root() / DEFAULT_BLENDER_MUJOCO_ASSETS_REL,
            Path.home() / ".annolid" / "mujoco_mouse_assets",
        ]
    )
    cached_pack = get_cached_pack_dir("mouse_mujoco_runtime")
    if cached_pack is not None:
        candidates.append(cached_pack)
    bundled = default_bundled_mouse_mujoco_asset_dir()
    if bundled is not None:
        candidates.append(bundled)
    for cand in candidates:
        try:
            resolved = cand.expanduser().resolve()
        except OSError:
            continue
        if resolved.is_dir() and (
            (resolved / "mouse_body_skin.npz").is_file()
            or bool(discover_blender_mujoco_meshes(resolved))
        ):
            return resolved
    return None


def ensure_mouse_mujoco_assets(
    *,
    search_roots: Sequence[str | Path] | None = None,
    auto_download: bool = True,
    background: bool = False,
    cache_dir: str | Path | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
    log_callback: Callable[[str], None] | None = None,
    cancel_event: Any | None = None,
) -> Optional[Path]:
    """Return local/bundled/cached MuJoCo mouse assets, optionally downloading & verifying."""
    existing = discover_default_blender_asset_dir(search_roots=search_roots)
    if existing is not None:
        return existing
    if not auto_download:
        return None
    return resolve_digital_twin_pack(
        "mouse_mujoco_runtime",
        cache_dir=cache_dir,
        auto_download=True,
        background=background,
        prefer_bundled=True,
        progress_callback=progress_callback,
        log_callback=log_callback,
        cancel_event=cancel_event,
    )


def inspect_blender_asset_dir(asset_dir: str | Path | None) -> Dict[str, Any]:
    """Inspect a Blender MuJoCo asset directory and report skin, fur textures, and organ OBJs."""
    if not asset_dir:
        return {
            "ready": False,
            "path": None,
            "has_skin": False,
            "fur_textures": [],
            "organ_meshes": [],
            "summary": "Procedural MuJoCo geometry (no Blender skin folder set)",
        }
    root = Path(asset_dir).expanduser()
    if not root.is_dir():
        return {
            "ready": False,
            "path": str(root),
            "has_skin": False,
            "fur_textures": [],
            "organ_meshes": [],
            "summary": "Folder not found (falling back to procedural geometry)",
        }
    resolved = root.resolve()
    has_skin = (resolved / "mouse_body_skin.npz").is_file()
    fur_textures = [
        strain
        for strain in SUPPORTED_MOUSE_STRAINS
        if (resolved / f"mouse_fur_{strain}.png").is_file()
    ]
    organ_meshes = sorted(discover_blender_mujoco_meshes(resolved).keys())
    ready = has_skin or bool(organ_meshes)
    if has_skin:
        summary = (
            f"Blender Skin Ready (deformable skin + {len(fur_textures)} fur textures "
            f"+ {len(organ_meshes)} organ meshes)"
        )
    elif organ_meshes:
        summary = f"Blender Organ Meshes Ready ({len(organ_meshes)} parts)"
    else:
        summary = "No exported skin/meshes found in folder (procedural fallback)"
    return {
        "ready": ready,
        "path": str(resolved),
        "has_skin": has_skin,
        "fur_textures": fur_textures,
        "organ_meshes": organ_meshes,
        "summary": summary,
    }


def discover_blender_executable() -> Optional[str]:
    """Locate a local Blender executable if installed."""
    for cand in (
        shutil.which("blender"),
        "/Applications/Blender.app/Contents/MacOS/Blender",
        "/usr/bin/blender",
        "/usr/local/bin/blender",
    ):
        if cand and Path(cand).is_file():
            return str(cand)
    return None


def default_mouse_sim_output_dir() -> Path:
    """Return a clean default output directory for MuJoCo mouse simulation runs."""
    repo_out = default_repo_root() / DEFAULT_MOUSE_SIM_OUTPUT_REL
    if repo_out.parent.is_dir() and os.access(repo_out.parent, os.W_OK):
        return repo_out
    return Path.home() / ".annolid" / "simulations" / "mujoco_mouse_behaviors"


@dataclass
class SimulationRuntimeStatus:
    """Aggregated availability summary across Annolid simulation engines."""

    mujoco_ready: bool = False
    mujoco_version: str = ""
    blender_assets: Dict[str, Any] = field(default_factory=dict)
    blender_executable: Optional[str] = None
    rat_ncap_ready: bool = True
    rat_ncap_mujoco_ready: bool = False
    flybody_ready: bool = False
    flybody_detail: str = ""
    video_render_ready: bool = False
    digital_twin_packs: Dict[str, Dict[str, Any]] = field(default_factory=dict)


def probe_simulation_runtimes(
    *,
    mesh_dir: str | Path | None = None,
    include_external_probes: bool = True,
    force_refresh: bool = False,
    flybody_status_fn: Callable[[], Dict[str, Any]] | None = None,
) -> SimulationRuntimeStatus:
    """Probe available simulation runtimes without crashing on missing optional extras."""
    status = SimulationRuntimeStatus()

    mj_spec = importlib.util.find_spec("mujoco")
    if mj_spec is not None:
        try:
            import mujoco  # type: ignore

            status.mujoco_ready = True
            status.mujoco_version = str(getattr(mujoco, "__version__", "installed"))
        except Exception:
            status.mujoco_ready = False

    status.video_render_ready = (
        status.mujoco_ready and importlib.util.find_spec("imageio") is not None
    )

    resolved_mesh_dir = (
        Path(mesh_dir).expanduser()
        if mesh_dir
        else discover_default_blender_asset_dir()
    )
    status.blender_assets = inspect_blender_asset_dir(resolved_mesh_dir)
    status.blender_executable = discover_blender_executable()
    try:
        status.digital_twin_packs = {
            pack.pack_id: pack.to_dict() for pack in list_digital_twin_packs()
        }
    except Exception:
        status.digital_twin_packs = {}

    if include_external_probes:
        if force_refresh:
            try:
                from annolid.simulation.rat_ncap_support import (
                    clear_rat_ncap_probe_cache,
                )

                clear_rat_ncap_probe_cache()
            except (ImportError, OSError, RuntimeError) as exc:
                logger.debug(
                    "Could not clear Rat NCAP probe cache before refresh: %s", exc
                )
        try:
            from annolid.simulation.rat_ncap_support import summarize_rat_ncap_status

            rat_summary = summarize_rat_ncap_status()
            status.rat_ncap_ready = bool(rat_summary.get("ready", True))
            status.rat_ncap_mujoco_ready = bool(rat_summary.get("mujoco_rat_ready"))
        except Exception:
            status.rat_ncap_ready = True

        if callable(flybody_status_fn):
            try:
                fb_summary = flybody_status_fn()
                status.flybody_ready = bool(fb_summary.get("ready"))
                status.flybody_detail = (
                    str(fb_summary.get("repo_root") or "ready")
                    if status.flybody_ready
                    else "optional setup needed"
                )
            except Exception:
                status.flybody_ready = False
                status.flybody_detail = "optional setup needed"
        else:
            env_fb = os.environ.get("ANNOLID_FLYBODY_PATH", "").strip()
            has_fb_pkg = importlib.util.find_spec("flybody") is not None
            has_fb_dir = bool(
                env_fb
                and (
                    Path(env_fb).expanduser()
                    / "flybody"
                    / "fruitfly"
                    / "assets"
                    / "fruitfly.xml"
                ).is_file()
            )
            status.flybody_ready = has_fb_pkg or has_fb_dir
            status.flybody_detail = (
                env_fb
                if has_fb_dir
                else ("installed" if has_fb_pkg else "optional setup needed")
            )

    return status


@dataclass
class MouseSimulationStudioRequest:
    """User configuration for running one or all MuJoCo mouse behavior tasks."""

    task: str = "open_field"  # one of SUPPORTED_MOUSE_TASKS or "all"
    strain: str = "agouti"
    partner_strain: str = "balbc"
    duration_sec: float = 10.0
    control_dt: float = 0.02
    seed: int = 7
    mesh_dir: Optional[str] = None
    out_dir: str = ""
    render_video: bool = True
    camera: str = "cam_iso"
    split_overhead: bool = True
    video_width: int = 960
    video_height: int = 540
    video_fps: int = 25
    export_boris_csv: bool = True
    export_annolid_ndjson: bool = True
    export_mjcf_xml: bool = True
    auto_download_assets: bool = True
    controller_mode: str = "heuristic"


@dataclass
class MouseSimulationRunSummary:
    """Structured output record for a single completed MuJoCo mouse task run."""

    task: str
    strain: str
    partner_strain: Optional[str]
    duration_sec: float
    seed: int
    metrics: Dict[str, Any]
    ethogram_bouts: List[Dict[str, Any]]
    report_path: Optional[Path] = None
    boris_csv_path: Optional[Path] = None
    annolid_ndjson_path: Optional[Path] = None
    mjcf_xml_path: Optional[Path] = None
    video_path: Optional[Path] = None
    contact_sheet_path: Optional[Path] = None
    keyframe_paths: List[Path] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


def _check_canceled(cancel_event: Any | None) -> None:
    if cancel_event is not None and callable(getattr(cancel_event, "is_set", None)):
        if cancel_event.is_set():
            raise InterruptedError("Simulation canceled by user.")


def _run_artifact_tag(
    task: str, strain: str, controller_mode: str = "heuristic"
) -> str:
    ctrl = normalize_mouse_controller(controller_mode)
    if ctrl == "heuristic":
        return f"{task}_{strain}"
    return f"{task}_{strain}_{ctrl}"


def _export_single_task_artifacts(
    result: MouseTaskResult,
    *,
    out_dir: Path,
    request: MouseSimulationStudioRequest,
    media_paths: Sequence[Path],
) -> MouseSimulationRunSummary:
    ctrl_mode = str(
        result.metadata.get("controller_mode") or request.controller_mode or "heuristic"
    )
    tag = _run_artifact_tag(result.task, result.strain, ctrl_mode)
    report_path = export_task_report_json(
        result, out_dir / "reports" / f"{tag}_report.json"
    )
    boris_path = (
        export_ethogram_boris_csv(result, out_dir / "ethograms" / f"{tag}_boris.csv")
        if request.export_boris_csv
        else None
    )
    ndjson_path = (
        export_task_annolid_ndjson(result, out_dir / "tracks" / f"{tag}_annolid.ndjson")
        if request.export_annolid_ndjson
        else None
    )
    mjcf_path: Optional[Path] = None
    if request.export_mjcf_xml:
        mjcf_path = _atomic_write_text(
            out_dir / "mjcf" / f"{tag}.xml", result.xml + "\n"
        )

    video_path: Optional[Path] = None
    contact_sheet_path: Optional[Path] = None
    keyframe_paths: List[Path] = []
    for p in media_paths:
        if p.suffix.lower() in {".mp4", ".mov", ".avi"}:
            video_path = p
        elif p.name.endswith("_contact_sheet.png"):
            contact_sheet_path = p
        elif p.suffix.lower() == ".png":
            keyframe_paths.append(p)

    return MouseSimulationRunSummary(
        task=result.task,
        strain=result.strain,
        partner_strain=result.partner_strain,
        duration_sec=result.duration_sec,
        seed=result.seed,
        metrics=dict(result.metrics),
        ethogram_bouts=list(result.ethogram_bouts),
        report_path=report_path,
        boris_csv_path=boris_path,
        annolid_ndjson_path=ndjson_path,
        mjcf_xml_path=mjcf_path,
        video_path=video_path,
        contact_sheet_path=contact_sheet_path,
        keyframe_paths=sorted(keyframe_paths),
        metadata=dict(result.metadata),
    )


def run_mouse_mujoco_studio_batch(
    request: MouseSimulationStudioRequest,
    *,
    log_callback: Callable[[str], None] | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
    cancel_event: Any | None = None,
) -> List[MouseSimulationRunSummary]:
    """Run one or all MuJoCo mouse behavior tasks with progress, logging, and cancellation."""
    log = log_callback or (lambda _msg: None)
    prog = progress_callback or (lambda _pct, _msg: None)

    raw_task = str(request.task or "open_field").strip().lower()
    tasks = (
        list(SUPPORTED_MOUSE_TASKS)
        if raw_task == "all"
        else [normalize_mouse_task(raw_task)]
    )
    strain = normalize_mouse_strain(request.strain)
    partner_strain = normalize_mouse_strain(request.partner_strain)
    out_dir = (
        Path(request.out_dir).expanduser().resolve()
        if str(request.out_dir or "").strip()
        else default_mouse_sim_output_dir().resolve()
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    if request.mesh_dir is None:
        discovered = discover_default_blender_asset_dir()
        if discovered is None and bool(request.auto_download_assets):
            try:
                log(
                    "Local MuJoCo mouse skin assets not found; downloading verified "
                    "mouse_mujoco_runtime pack from GitHub Releases…"
                )
                discovered = ensure_digital_twin_pack(
                    "mouse_mujoco_runtime",
                    progress_callback=prog,
                    log_callback=log,
                    cancel_event=cancel_event,
                )
            except DigitalTwinOfflineError as exc:
                log(
                    f"Offline mode active ({exc}); continuing with procedural mouse geometry."
                )
                discovered = None
        mesh_dir = str(discovered) if discovered is not None else None
    elif str(request.mesh_dir).strip():
        mesh_dir = str(Path(request.mesh_dir).expanduser().resolve())
    else:
        mesh_dir = None

    total_tasks = len(tasks)
    summaries: List[MouseSimulationRunSummary] = []
    suite_index: Dict[str, Any] = {}

    log(
        f"Starting MuJoCo Mouse Studio: tasks={', '.join(tasks)} | strain={strain} "
        f"| duration={request.duration_sec:.1f}s | video={request.render_video}"
    )

    for idx, task_name in enumerate(tasks):
        _check_canceled(cancel_event)
        base_pct = int((idx / max(total_tasks, 1)) * 100)
        label = MOUSE_TASK_DISPLAY_NAMES.get(task_name, task_name)
        prog(base_pct, f"Running {label} ({idx + 1}/{total_tasks})…")
        log(f"[{idx + 1}/{total_tasks}] Running {label} (strain={strain})…")

        controller_mode = normalize_mouse_controller(request.controller_mode)
        cfg = MouseBehaviorTaskConfig(
            task=task_name,
            strain=strain,
            partner_strain=partner_strain,
            duration_sec=max(0.2, float(request.duration_sec)),
            control_dt=max(0.004, float(request.control_dt)),
            seed=int(request.seed),
            mesh_dir=mesh_dir,
            controller_mode=controller_mode,
        )

        n_steps = max(1, int(round(cfg.duration_sec / cfg.control_dt)))
        media_paths: List[Path] = []
        if request.render_video:
            tag = _run_artifact_tag(task_name, strain, controller_mode)
            result, media_paths = render_mouse_task_video(
                cfg,
                out_video=out_dir / "videos" / f"{tag}.mp4",
                keyframe_dir=out_dir / "keyframes",
                camera=request.camera,
                split_overhead=bool(request.split_overhead),
                width=int(request.video_width),
                height=int(request.video_height),
                fps=int(request.video_fps),
            )
            _check_canceled(cancel_event)
        else:
            last_pct = -1

            def _on_step(
                step_idx: int,
                _model: Any,
                _data: Any,
                _rec: Dict[str, Any],
                *,
                _idx: int = idx,
                _n_steps: int = n_steps,
                _label: str = label,
            ) -> None:
                nonlocal last_pct
                _check_canceled(cancel_event)
                sub_frac = (step_idx + 1) / float(_n_steps)
                pct = int(((_idx + sub_frac) / max(total_tasks, 1)) * 96)
                if pct != last_pct and (step_idx % max(1, _n_steps // 20) == 0):
                    last_pct = pct
                    prog(pct, f"Simulating {_label} ({int(sub_frac * 100)}%)…")

            result = run_mouse_behavior_task(cfg, frame_callback=_on_step)

        summary = _export_single_task_artifacts(
            result,
            out_dir=out_dir,
            request=request,
            media_paths=media_paths,
        )
        summaries.append(summary)
        suite_index[task_name] = {
            "metrics": summary.metrics,
            "report": str(summary.report_path) if summary.report_path else None,
            "boris_csv": str(summary.boris_csv_path)
            if summary.boris_csv_path
            else None,
            "annolid_ndjson": (
                str(summary.annolid_ndjson_path)
                if summary.annolid_ndjson_path
                else None
            ),
            "mjcf_xml": str(summary.mjcf_xml_path) if summary.mjcf_xml_path else None,
            "media": [
                str(p)
                for p in (
                    [summary.video_path] if summary.video_path is not None else []
                )
                + list(summary.keyframe_paths)
                + (
                    [summary.contact_sheet_path]
                    if summary.contact_sheet_path is not None
                    else []
                )
            ],
        }
        log(
            f"  Completed {label}: dist={summary.metrics.get('total_distance_m', 0.0):.3f}m, "
            f"bouts={summary.metrics.get('n_ethogram_bouts', 0)}"
        )

    if len(summaries) > 1:
        _atomic_write_text(
            out_dir / "behavior_suite_summary.json",
            json.dumps(suite_index, indent=2) + "\n",
        )

    prog(100, f"Completed {len(summaries)} simulation run(s).")
    log(f"Finished {len(summaries)} run(s). Outputs saved in {out_dir}")
    return summaries


def build_live_mouse_mujoco_viewer_command(
    request: MouseSimulationStudioRequest,
    *,
    python_executable: str | None = None,
) -> List[str]:
    """Build subprocess CLI command to launch interactive native MuJoCo 3D viewer safely."""
    py = str(python_executable or sys.executable)
    script = default_repo_root() / "scripts" / "run_mujoco_mouse_behavior.py"
    task = (
        "open_field"
        if str(request.task or "").strip().lower() == "all"
        else normalize_mouse_task(request.task)
    )
    cmd = [
        py,
        str(script),
        "--task",
        task,
        "--strain",
        normalize_mouse_strain(request.strain),
        "--partner-strain",
        normalize_mouse_strain(request.partner_strain),
        "--duration",
        f"{max(2.0, float(request.duration_sec)):.2f}",
        "--seed",
        str(int(request.seed)),
        "--viewer",
    ]
    if str(request.mesh_dir or "").strip():
        cmd.extend(["--mesh-dir", str(Path(request.mesh_dir).expanduser().resolve())])
    if str(request.out_dir or "").strip():
        cmd.extend(["--out-dir", str(Path(request.out_dir).expanduser().resolve())])
    return cmd


def build_blender_export_assets_command(
    out_dir: str | Path,
    *,
    blender_executable: str | None = None,
) -> List[str]:
    """Build subprocess CLI command to export Blender deformable skin + organ meshes."""
    blender = blender_executable or discover_blender_executable()
    if not blender:
        raise FileNotFoundError(
            "Blender executable not found. Install Blender or specify an existing asset folder."
        )
    script = default_repo_root() / "scripts" / "create_blender_mouse_digital_twin.py"
    target = Path(out_dir).expanduser().resolve()
    return [
        str(blender),
        "--background",
        "--python",
        str(script),
        "--",
        "--output-blend",
        "",
        "--fur-density",
        "0.0",
        "--export-mujoco-assets",
        str(target),
    ]


def _pick_existing(path: Path) -> Optional[Path]:
    return path if path.is_file() else None


def discover_simulation_runs(root_dir: str | Path) -> List[MouseSimulationRunSummary]:
    """Discover saved MuJoCo mouse simulation runs under ``root_dir`` (newest first)."""
    root = Path(root_dir).expanduser()
    if not root.is_dir():
        return []
    reports_dir = root / "reports"
    report_files: List[Path] = []
    if reports_dir.is_dir():
        report_files.extend(reports_dir.glob("*_report.json"))
    report_files.extend(p for p in root.glob("*_report.json") if p not in report_files)
    report_files.sort(
        key=lambda p: p.stat().st_mtime_ns if p.exists() else 0, reverse=True
    )

    runs: List[MouseSimulationRunSummary] = []
    for rep in report_files:
        try:
            payload = json.loads(rep.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            continue
        if not isinstance(payload, dict):
            continue
        meta = payload.get("metadata") or {}
        metrics = payload.get("metrics") or {}
        bouts = payload.get("ethogram_bouts") or []
        if not isinstance(metrics, dict):
            continue
        task = str(metrics.get("task") or meta.get("task") or "open_field")
        strain = str(meta.get("strain") or "agouti")
        partner = meta.get("partner_strain")
        tag = (
            rep.stem[: -len("_report")]
            if rep.stem.endswith("_report")
            else f"{task}_{strain}"
        )
        kf_dir = root / "keyframes"
        keyframes = sorted(kf_dir.glob(f"{tag}_kf*.png")) if kf_dir.is_dir() else []
        runs.append(
            MouseSimulationRunSummary(
                task=task,
                strain=strain,
                partner_strain=str(partner) if partner else None,
                duration_sec=safe_float(metrics.get("duration_sec"), 0.0),
                seed=safe_int(meta.get("seed"), 7),
                metrics=dict(metrics),
                ethogram_bouts=list(bouts) if isinstance(bouts, list) else [],
                report_path=rep,
                boris_csv_path=_pick_existing(root / "ethograms" / f"{tag}_boris.csv"),
                annolid_ndjson_path=_pick_existing(
                    root / "tracks" / f"{tag}_annolid.ndjson"
                ),
                mjcf_xml_path=_pick_existing(root / "mjcf" / f"{tag}.xml"),
                video_path=_pick_existing(root / "videos" / f"{tag}.mp4"),
                contact_sheet_path=_pick_existing(kf_dir / f"{tag}_contact_sheet.png"),
                keyframe_paths=keyframes,
                metadata=dict(meta) if isinstance(meta, dict) else {},
            )
        )
    return runs


def generate_mapping_template_file(
    backend: str,
    out_path: str | Path,
    *,
    keypoints: Sequence[str] | None = None,
) -> Path:
    """Atomically write a starter simulation keypoint-mapping JSON template for a backend."""
    from annolid.simulation.mapping import simulation_mapping_from_dict
    from annolid.simulation.mouse_mujoco import MOUSE_KEYPOINT_NAMES
    from annolid.simulation.templates import (
        generate_flybody_mapping_template,
        generate_mouse_mujoco_mapping_template,
        generate_rat_ncap_mapping_template,
    )

    norm = str(backend or "mouse_mujoco").strip().lower()
    if norm in {"mouse_mujoco", "mouse", "mouse-mujoco"}:
        kps = list(keypoints) if keypoints else list(MOUSE_KEYPOINT_NAMES)
        mapping = generate_mouse_mujoco_mapping_template(keypoints=kps)
    elif norm == "flybody":
        kps = (
            list(keypoints)
            if keypoints
            else [
                "head",
                "thorax",
                "abdomen",
                "left_antenna",
                "right_antenna",
                "left_front_leg_tip",
                "right_front_leg_tip",
                "left_hind_leg_tip",
                "right_hind_leg_tip",
            ]
        )
        mapping = generate_flybody_mapping_template(keypoints=kps)
    elif norm in {"rat_ncap", "rat", "rat-ncap"}:
        kps = list(keypoints) if keypoints else list(MOUSE_KEYPOINT_NAMES)
        mapping = generate_rat_ncap_mapping_template(keypoints=kps)
    else:
        kps = list(keypoints) if keypoints else list(MOUSE_KEYPOINT_NAMES)
        mapping = simulation_mapping_from_dict(
            {
                "backend": norm or "identity",
                "keypoint_to_site": {name: name for name in kps},
                "site_to_joint": {},
                "coordinate_system": {"units": "meters"},
                "metadata": {"template": norm or "identity"},
            }
        )

    payload = {
        "backend": mapping.backend,
        "keypoint_to_site": dict(mapping.keypoint_to_site),
        "site_to_joint": dict(mapping.site_to_joint),
        "coordinate_system": dict(mapping.coordinate_system),
        "metadata": dict(mapping.metadata),
    }
    target = Path(out_path).expanduser().resolve()
    return _atomic_write_text(target, json.dumps(payload, indent=2) + "\n")


def summarize_key_assay_readout(metrics: Mapping[str, Any]) -> str:
    """Format a compact 1-line neuroscience readout summary for tables and banners."""
    task = str(metrics.get("task") or "")
    if task == "open_field":
        return (
            f"Center {safe_float(metrics.get('center_time_pct'), 0.0):.1f}% | "
            f"Thigmo {safe_float(metrics.get('thigmotaxis_pct'), 0.0):.1f}% | "
            f"Rears {safe_int(metrics.get('rear_bouts'), 0)}"
        )
    if task == "novel_object":
        return (
            f"DI {safe_float(metrics.get('discrimination_index'), 0.0):+.2f} | "
            f"Novel {safe_float(metrics.get('novel_investigation_sec'), 0.0):.2f}s vs "
            f"Fam {safe_float(metrics.get('familiar_investigation_sec'), 0.0):.2f}s"
        )
    if task == "foraging":
        first_lat = metrics.get("first_pellet_latency_sec")
        first_str = "-" if first_lat is None else f"{safe_float(first_lat, 0.0):.2f}s"
        return (
            f"Pellets {safe_int(metrics.get('pellets_collected'), 0)}/"
            f"{safe_int(metrics.get('total_pellets'), 0)} | "
            f"First {first_str}"
        )
    if task == "elevated_plus_maze":
        safe = "Safe" if metrics.get("stayed_on_maze", True) else "Fell"
        return (
            f"Open {safe_float(metrics.get('open_arm_time_pct'), 0.0):.1f}% | "
            f"Head-dips {safe_int(metrics.get('head_dip_bouts'), 0)} | {safe}"
        )
    if task == "t_maze":
        arm = metrics.get("chosen_arm") or "none"
        ok = "Correct" if metrics.get("correct_choice") else "Incorrect"
        return (
            f"Arm: {arm} ({ok}) | "
            f"VTE {safe_float(metrics.get('vte_duration_sec'), 0.0):.2f}s"
        )
    if task == "social_dyad":
        return (
            f"Nose-Nose {safe_float(metrics.get('nose_to_nose_sec'), 0.0):.2f}s | "
            f"Anogenital {safe_float(metrics.get('anogenital_sniff_sec'), 0.0):.2f}s | "
            f"Prox {safe_float(metrics.get('social_proximity_pct'), 0.0):.1f}%"
        )
    if task == "fpct_competition":
        return (
            f"Winner: {metrics.get('winner', 'draw')} | "
            f"Block {safe_float(metrics.get('block_displacement_x_m'), 0.0) * 100.0:+.1f} cm | "
            f"Harvest: {'Yes' if metrics.get('pellet_harvested') else 'No'}"
        )
    if task == "tube_test":
        return (
            f"Winner: {metrics.get('winner', 'draw')} | "
            f"Push bouts {safe_int(metrics.get('push_bouts'), 0)} | "
            f"Retreat {safe_int(metrics.get('retreat_bouts'), 0)}"
        )
    return f"Dist {safe_float(metrics.get('total_distance_m'), 0.0):.2f} m"


__all__ = [
    "DEFAULT_BLENDER_MUJOCO_ASSETS_REL",
    "DEFAULT_MOUSE_SIM_OUTPUT_REL",
    "FLYBODY_BEHAVIORS",
    "MOUSE_CAMERA_PRESETS",
    "MOUSE_CONTROLLER_DISPLAY_NAMES",
    "MOUSE_STRAIN_DISPLAY_NAMES",
    "MOUSE_STRAIN_PALETTES",
    "MOUSE_TASK_DESCRIPTIONS",
    "MOUSE_TASK_DISPLAY_NAMES",
    "MOUSE_TASK_READOUT_HINTS",
    "POSE_REPLAY_BACKENDS",
    "SIMULATOR_CATALOG",
    "SUPPORTED_MOUSE_CONTROLLERS",
    "SUPPORTED_MOUSE_STRAINS",
    "SUPPORTED_MOUSE_TASKS",
    "MouseSimulationRunSummary",
    "MouseSimulationStudioRequest",
    "SimulationRuntimeStatus",
    "build_blender_export_assets_command",
    "build_live_mouse_mujoco_viewer_command",
    "default_mouse_sim_output_dir",
    "default_repo_root",
    "discover_blender_executable",
    "discover_default_blender_asset_dir",
    "discover_simulation_runs",
    "ensure_mouse_mujoco_assets",
    "generate_mapping_template_file",
    "inspect_blender_asset_dir",
    "probe_simulation_runtimes",
    "run_mouse_mujoco_studio_batch",
    "summarize_key_assay_readout",
]
