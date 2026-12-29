"""Service-layer orchestration for training-free pixel freezing, noise calibration, and classic bgsub tracking.

Shared by Annolid GUI widgets, ``annolid-run`` CLI commands, and agent tools while
staying cleanly inside Annolid's lean ``annolid[gui]`` dependency boundary.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from annolid.domain.epochs import (
    EpochSpec,
    epochs_from_behavior_events,
    parse_epoch_specs,
)
from annolid.postprocessing.pixel_freezing import (
    MultiArenaFreezingResult,
    NoiseFloorCalibration,
    PixelFreezingConfig,
    PixelFreezingResult,
    calibrate_motion_noise_floor,
    measure_multi_arena_pixel_freezing,
    measure_pixel_motion_and_freezing,
    render_noise_floor_histogram_svg,
    write_pixel_freezing_bundle,
)
from annolid.postprocessing.spatial_qc_visuals import (
    compute_median_background,
    save_image_atomically,
)
from annolid.tracker.classic_bgsub import (
    ClassicBgSubConfig,
    ClassicTrackingResult,
    preview_classic_bgsub_frames,
    run_batch_classic_bgsub,
    track_video_classic_bgsub,
    write_classic_tracking_bundle,
)
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

__all__ = [
    "discover_videos_in_directory",
    "resolve_epochs_input",
    "run_noise_floor_calibration",
    "run_pixel_freezing_service",
    "run_classic_bgsub_preview",
    "run_classic_bgsub_service",
    "extract_median_background_image",
]

_VIDEO_EXTENSIONS = frozenset(
    {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".mpg", ".mpeg", ".wmv"}
)


def discover_videos_in_directory(
    directory: Union[Path, str],
    *,
    extensions: Optional[Sequence[str]] = None,
) -> List[Path]:
    """Return sorted video paths inside ``directory`` matching allowed extensions."""
    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Expected directory of videos: {root}")
    allowed = (
        {
            ext.lower() if ext.startswith(".") else f".{ext.lower()}"
            for ext in extensions
            if str(ext).strip()
        }
        if extensions
        else _VIDEO_EXTENSIONS
    )
    return sorted(
        p for p in root.iterdir() if p.is_file() and p.suffix.lower() in allowed
    )


def resolve_epochs_input(
    epochs: Any = None,
    *,
    epoch_unit: str = "seconds",
    events_csv: Optional[Union[Path, str]] = None,
    event_behaviors: Optional[Sequence[str]] = None,
    pre_window_s: float = 0.0,
    post_window_s: float = 0.0,
    include_iti: bool = False,
) -> List[EpochSpec]:
    """Resolve named epochs from explicit spec/file or from a BORIS behavior events CSV."""
    specs: List[EpochSpec] = []
    if epochs is not None and str(epochs).strip() != "":
        specs.extend(parse_epoch_specs(epochs, default_unit=epoch_unit))
    if events_csv is not None and str(events_csv).strip() != "":
        specs.extend(
            epochs_from_behavior_events(
                events_csv,
                behavior_filter=event_behaviors,
                pre_window_s=pre_window_s,
                post_window_s=post_window_s,
                include_iti=include_iti,
            )
        )
    return specs


def extract_median_background_image(
    video_path: Union[Path, str],
    *,
    num_frames: int = 40,
    output_path: Optional[Union[Path, str]] = None,
):
    """Compute a median background BGR frame (and optionally save atomically)."""
    bg = compute_median_background(video_path, num_frames=num_frames, grayscale=False)
    if output_path is not None:
        save_image_atomically(bg, output_path)
    return bg


def run_noise_floor_calibration(
    video_path: Union[Path, str],
    *,
    num_frames: int = 100,
    sample_pixels: int = 10000,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    gaussian_sigma: float = 1.0,
    crop_box: Optional[Tuple[int, int, int, int]] = None,
    zone_file: Optional[Union[Path, str]] = None,
    downsample_scale: float = 1.0,
    percentile: float = 99.99,
    cutoff_multiplier: float = 2.0,
    output_dir: Optional[Union[Path, str]] = None,
) -> Dict[str, Any]:
    """Run empty-chamber noise-floor calibration and optionally write JSON + SVG histogram."""
    cal: NoiseFloorCalibration = calibrate_motion_noise_floor(
        video_path,
        num_frames=num_frames,
        sample_pixels=sample_pixels,
        start_frame=start_frame,
        end_frame=end_frame,
        gaussian_sigma=gaussian_sigma,
        crop_box=crop_box,
        zone_file=zone_file,
        downsample_scale=downsample_scale,
        percentile=percentile,
        cutoff_multiplier=cutoff_multiplier,
    )
    payload = cal.to_dict()
    artifacts: Dict[str, str] = {}
    if output_dir is not None:
        out_root = Path(output_dir).expanduser().resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        stem = Path(video_path).stem
        svg_path = out_root / f"{stem}_noise_floor_histogram.svg"
        json_path = out_root / f"{stem}_noise_floor_calibration.json"
        render_noise_floor_histogram_svg(cal, output_path=svg_path)
        artifacts["histogram_svg"] = str(svg_path)
        payload["artifacts"] = dict(artifacts)
        atomic_write_json(json_path, payload, indent=2)
        artifacts["calibration_json"] = str(json_path)
        payload["artifacts"] = dict(artifacts)
    return {"calibration": cal, "payload": payload, "artifacts": artifacts}


def run_pixel_freezing_service(
    source_path: Union[Path, str],
    *,
    config: Optional[PixelFreezingConfig] = None,
    zone_file: Optional[Union[Path, str]] = None,
    timestamps_csv: Optional[Union[Path, str]] = None,
    epochs: Any = None,
    epoch_unit: str = "seconds",
    events_csv: Optional[Union[Path, str]] = None,
    event_behaviors: Optional[Sequence[str]] = None,
    arenas_file: Optional[Union[Path, str]] = None,
    arena_grid: Optional[Tuple[int, int]] = None,
    output_dir: Optional[Union[Path, str]] = None,
    write_qa_video: bool = False,
    qa_start_frame: Optional[int] = None,
    qa_end_frame: Optional[int] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Run single-video, multi-arena, or folder-batch pixel-change freezing analysis."""
    src = Path(source_path).expanduser().resolve()
    cfg = config if config is not None else PixelFreezingConfig()
    epoch_specs = resolve_epochs_input(
        epochs,
        epoch_unit=epoch_unit,
        events_csv=events_csv,
        event_behaviors=event_behaviors,
    )

    # Batch directory mode
    if src.is_dir():
        videos = discover_videos_in_directory(src)
        if not videos:
            raise FileNotFoundError(f"No video files found in directory: {src}")
        out_root = (
            Path(output_dir).expanduser().resolve()
            if output_dir is not None
            else (src / "pixel_freezing_batch")
        )
        out_root.mkdir(parents=True, exist_ok=True)
        batch_rows: List[Dict[str, Any]] = []
        session_summaries: List[Dict[str, Any]] = []
        for idx, vpath in enumerate(videos):
            if cancel_check is not None and cancel_check():
                break
            if progress_callback is not None:
                progress_callback(idx, len(videos), f"Freezing batch: {vpath.name}")
            res = measure_pixel_motion_and_freezing(
                vpath,
                cfg,
                zone_file=zone_file,
                epochs=epoch_specs or None,
                cancel_check=cancel_check,
            )
            arts = write_pixel_freezing_bundle(
                res,
                out_root / vpath.stem,
                zone_file=zone_file,
                write_qa_video=write_qa_video,
                qa_start_frame=qa_start_frame,
                qa_end_frame=qa_end_frame,
            )
            summary = res.to_summary_dict()
            summary["artifacts"] = arts
            session_summaries.append(summary)
            if res.epoch_summaries:
                for er in res.epoch_summaries:
                    row = {"file": vpath.name, **er}
                    batch_rows.append(row)
            else:
                batch_rows.append(
                    {
                        "file": vpath.name,
                        "subject": res.subject_name,
                        "epoch": "all",
                        "observed_frames": res.frame_count,
                        "freezing_percent": round(res.freezing_percent, 4),
                        "freezing_seconds": round(res.freezing_seconds, 4),
                        "freezing_bout_count": len(res.bouts),
                        "mean_changed_pixels": round(res.mean_changed_pixels, 4),
                        "motion_cutoff": res.config.motion_cutoff,
                        "freeze_threshold": res.config.freeze_threshold,
                        "min_duration_frames": res.min_duration_frames_resolved,
                    }
                )

        batch_csv = out_root / "batch_pixel_freezing_summary.csv"
        if batch_rows:
            keys = list(batch_rows[0].keys())
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=keys)
            writer.writeheader()
            for r in batch_rows:
                writer.writerow(r)
            atomic_write_text(batch_csv, buf.getvalue(), encoding="utf-8")

        manifest = {
            "schema": "pixel_freezing_batch/v1",
            "output_dir": str(out_root),
            "video_count": len(session_summaries),
            "batch_summary_csv": str(batch_csv),
            "sessions": session_summaries,
        }
        manifest_json = out_root / "batch_pixel_freezing_manifest.json"
        atomic_write_json(manifest_json, manifest, indent=2)
        manifest["manifest_json"] = str(manifest_json)
        return {
            "mode": "batch",
            "payload": manifest,
            "artifacts": {
                "batch_summary_csv": str(batch_csv),
                "manifest_json": str(manifest_json),
            },
        }

    # Multi-arena single-video mode
    arenas: List[Any] = []
    if arenas_file is not None:
        from annolid.postprocessing.multi_arena import load_arena_rois_from_zone_json

        arenas = load_arena_rois_from_zone_json(arenas_file)
    elif arena_grid is not None:
        import cv2
        from annolid.postprocessing.multi_arena import grid_arena_rois

        cap = cv2.VideoCapture(str(src))
        try:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        finally:
            cap.release()
        if w > 0 and h > 0:
            arenas = grid_arena_rois(w, h, rows=arena_grid[0], cols=arena_grid[1])

    if arenas:
        ma_res: MultiArenaFreezingResult = measure_multi_arena_pixel_freezing(
            src,
            arenas,
            cfg,
            zone_file=zone_file,
            timestamps=timestamps_csv,
            epochs=epoch_specs or None,
            progress_callback=progress_callback,
            cancel_check=cancel_check,
        )
        artifacts: Dict[str, Any] = {}
        if output_dir is not None:
            out_root = Path(output_dir).expanduser().resolve()
            out_root.mkdir(parents=True, exist_ok=True)
            arena_artifacts: Dict[str, Dict[str, str]] = {}
            for a_name, a_res in ma_res.results_by_arena.items():
                arena_artifacts[a_name] = write_pixel_freezing_bundle(
                    a_res,
                    out_root / a_name,
                    prefix=f"{src.stem}_{a_name}_freezing",
                    zone_file=zone_file,
                    write_qa_video=write_qa_video,
                    qa_start_frame=qa_start_frame,
                    qa_end_frame=qa_end_frame,
                )
            summary_json = out_root / f"{src.stem}_multi_arena_freezing.json"
            payload = ma_res.to_summary_dict()
            payload["arena_artifacts"] = arena_artifacts
            atomic_write_json(summary_json, payload, indent=2)
            artifacts = {"summary_json": str(summary_json), "arenas": arena_artifacts}
            return {
                "mode": "multi_arena",
                "result": ma_res,
                "payload": payload,
                "artifacts": artifacts,
            }
        return {
            "mode": "multi_arena",
            "result": ma_res,
            "payload": ma_res.to_summary_dict(),
            "artifacts": artifacts,
        }

    # Single-video mode
    res: PixelFreezingResult = measure_pixel_motion_and_freezing(
        src,
        cfg,
        zone_file=zone_file,
        timestamps=timestamps_csv,
        epochs=epoch_specs or None,
        progress_callback=progress_callback,
        cancel_check=cancel_check,
    )
    artifacts = {}
    if output_dir is not None:
        artifacts = write_pixel_freezing_bundle(
            res,
            output_dir,
            zone_file=zone_file,
            write_qa_video=write_qa_video,
            qa_start_frame=qa_start_frame,
            qa_end_frame=qa_end_frame,
        )
    payload = res.to_summary_dict()
    if artifacts:
        payload["artifacts"] = dict(artifacts)
    return {"mode": "single", "result": res, "payload": payload, "artifacts": artifacts}


def run_classic_bgsub_preview(
    video_path: Union[Path, str],
    *,
    config: Optional[ClassicBgSubConfig] = None,
    num_examples: int = 3,
    zone_file: Optional[Union[Path, str]] = None,
) -> Dict[str, Any]:
    """Generate random-frame classic bgsub preview samples and stacked BGR grid."""
    import numpy as np

    samples = preview_classic_bgsub_frames(
        video_path,
        config,
        num_examples=int(num_examples),
        zone_file=zone_file,
    )
    grid = np.vstack([s.side_by_side_bgr for s in samples]) if samples else None
    return {"samples": samples, "grid": grid}


def run_classic_bgsub_service(
    source_path: Union[Path, str],
    *,
    config: Optional[ClassicBgSubConfig] = None,
    zone_file: Optional[Union[Path, str]] = None,
    px_per_cm: Optional[float] = None,
    calibration_file: Optional[Union[Path, str]] = None,
    timestamps_csv: Optional[Union[Path, str]] = None,
    epochs: Any = None,
    epoch_unit: str = "seconds",
    events_csv: Optional[Union[Path, str]] = None,
    event_behaviors: Optional[Sequence[str]] = None,
    output_dir: Optional[Union[Path, str]] = None,
    preview_examples: int = 0,
    write_qc_visuals: bool = True,
    write_qa_video: bool = False,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Run single-video or folder-batch training-free background-subtraction tracking."""
    src = Path(source_path).expanduser().resolve()
    cfg = config if config is not None else ClassicBgSubConfig()
    epoch_specs = resolve_epochs_input(
        epochs,
        epoch_unit=epoch_unit,
        events_csv=events_csv,
        event_behaviors=event_behaviors,
    )

    if src.is_dir():
        videos = discover_videos_in_directory(src)
        if not videos:
            raise FileNotFoundError(f"No video files found in directory: {src}")
        out_root = (
            Path(output_dir).expanduser().resolve()
            if output_dir is not None
            else (src / "classic_bgsub_batch")
        )
        manifest = run_batch_classic_bgsub(
            videos,
            cfg,
            out_root,
            zone_file=zone_file,
            px_per_cm=px_per_cm,
            calibration=calibration_file,
            epochs=epoch_specs or None,
        )
        return {
            "mode": "batch",
            "payload": manifest,
            "artifacts": {
                "batch_summary_csv": manifest["batch_summary_csv"],
                "contact_sheet_html": manifest["contact_sheet_html"],
                "manifest_json": manifest["manifest_json"],
            },
        }

    res: ClassicTrackingResult = track_video_classic_bgsub(
        src,
        cfg,
        zone_file=zone_file,
        px_per_cm=px_per_cm,
        calibration=calibration_file,
        timestamps=timestamps_csv,
        epochs=epoch_specs or None,
        progress_callback=progress_callback,
        cancel_check=cancel_check,
    )
    artifacts: Dict[str, str] = {}
    if output_dir is not None:
        out_root = Path(output_dir).expanduser().resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        artifacts = write_classic_tracking_bundle(
            res,
            out_root,
            zone_file=zone_file,
            write_qc_visuals=write_qc_visuals,
            write_qa_video=write_qa_video,
        )
        if int(preview_examples) > 0:
            preview_png = out_root / f"{src.stem}_classic_preview_grid.png"
            preview_classic_bgsub_frames(
                src,
                cfg,
                num_examples=int(preview_examples),
                zone_file=zone_file,
                output_png=preview_png,
            )
            artifacts["preview_grid_png"] = str(preview_png)

    payload = res.to_summary_dict()
    if artifacts:
        payload["artifacts"] = dict(artifacts)
    return {"mode": "single", "result": res, "payload": payload, "artifacts": artifacts}
