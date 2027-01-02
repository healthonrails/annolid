"""Service-layer entry points for dataset/pose import and export workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from annolid.services.time_budget import (
    BehaviorTimeBudgetReport,
    write_behavior_time_budget_report_csv,
)


def build_yolo_dataset_from_index(*, index_file: Path, output_dir: Path, **kwargs: Any):
    from annolid.datasets.builders.label_index_yolo import build_yolo_from_label_index

    return build_yolo_from_label_index(
        index_file=Path(index_file),
        output_dir=Path(output_dir),
        **kwargs,
    )


def export_labelme_to_yolo(
    json_file_dir: str | Path,
    *,
    output_dir: Optional[str | Path] = None,
    val_size: float = 0.2,
    test_size: float = 0.0,
    to_seg: bool = True,
    export_level: str = "instances",
    pose_schema_path: Optional[str | Path] = None,
    include_visibility: bool = True,
    recursive: bool = True,
    seed: int = 0,
    group_by_source: bool = False,
    yolo_dataset_name: str = "YOLO_dataset",
    stop_event: Any = None,
) -> Path:
    """Service-layer facade for converting a LabelMe directory to a YOLO dataset."""
    from annolid.annotation.labelme2yolo import Labelme2YOLO

    src = Path(json_file_dir).expanduser().resolve()
    out_arg: Optional[Path] = None
    if output_dir is not None and str(output_dir).strip():
        out_arg = Path(output_dir).expanduser().resolve()
        if out_arg == src or src.is_relative_to(out_arg):
            raise ValueError(
                "Output directory cannot be the same as or a parent of the source directory."
            )

    converter = Labelme2YOLO(
        str(src),
        to_seg=bool(to_seg),
        pose_schema_path=str(pose_schema_path) if pose_schema_path else None,
        include_visibility=bool(include_visibility),
        recursive=bool(recursive),
        output_dir=str(out_arg) if out_arg is not None else None,
        export_level=str(export_level or "instances"),
        yolo_dataset_name=str(yolo_dataset_name or "YOLO_dataset"),
    )
    converter.convert(
        val_size=float(val_size),
        test_size=float(test_size),
        seed=int(seed),
        group_by_source=bool(group_by_source),
        stop_event=stop_event,
    )
    if stop_event is not None and stop_event.is_set():
        raise RuntimeError("LabelMe-to-YOLO export was cancelled.")
    if callable(getattr(converter, "_dataset_output_dir", None)):
        dataset_root = Path(converter._dataset_output_dir())
    elif out_arg is not None:
        dataset_root = out_arg
    else:
        dataset_root = src / (str(yolo_dataset_name or "YOLO_dataset"))
    data_yaml = dataset_root / "data.yaml"
    if not data_yaml.is_file():
        raise RuntimeError(
            f"LabelMe-to-YOLO export did not produce data.yaml in {dataset_root}"
        )
    return data_yaml


def export_coco_to_yolo(
    json_file: str | Path,
    results_dir: str | Path,
    *,
    dataset_type: str = "train",
    class_id: Optional[int] = None,
    is_segmentation: bool | str = False,
) -> list[str]:
    """Service-layer facade for converting a COCO JSON annotation file to YOLO."""
    from annolid.annotation.coco2yolo import create_dataset

    return create_dataset(
        json_file=str(Path(json_file).expanduser()),
        results_dir=str(Path(results_dir).expanduser()),
        dataset_type=str(dataset_type or "train"),
        class_id=class_id,
        is_segmentation=is_segmentation,
    )


def import_deeplabcut_dataset(*args: Any, **kwargs: Any):
    from annolid.datasets.importers.deeplabcut_training_data import (
        import_deeplabcut_training_data,
    )

    return import_deeplabcut_training_data(*args, **kwargs)


def import_deeplabcut_analysis(*args: Any, **kwargs: Any):
    from annolid.annotation.deeplabcut2labelme import deeplabcut_to_labelme_json

    return deeplabcut_to_labelme_json(*args, **kwargs)


def import_sleap_dataset(*args: Any, **kwargs: Any):
    from annolid.annotation.sleap2labelme import convert_sleap_h5_to_labelme_summary

    return convert_sleap_h5_to_labelme_summary(*args, **kwargs)


def import_pose_dataset(*args: Any, **kwargs: Any):
    from annolid.annotation.pose_interop.converters import import_pose_to_labelme

    return import_pose_to_labelme(*args, **kwargs)


def find_deeplabcut_analysis_file(video_path: str | Path) -> Optional[Path]:
    from annolid.annotation.pose_interop.deeplabcut import (
        find_dlc_analysis_file_for_video,
    )

    return find_dlc_analysis_file_for_video(video_path)


def discover_pose_source_video(source_path: str | Path) -> Optional[Path]:
    from annolid.annotation.pose_interop.converters import (
        discover_sibling_video_for_source,
    )

    return discover_sibling_video_for_source(source_path)


def export_pose_dataset(*args: Any, **kwargs: Any):
    from annolid.annotation.pose_interop.converters import (
        export_pose_dataset as _export_pose_dataset,
    )

    return _export_pose_dataset(*args, **kwargs)


def export_labelme_json_to_csv(json_folder_path: str, **kwargs: Any):
    from annolid.annotation.labelme2csv import convert_json_to_csv

    return convert_json_to_csv(json_folder_path, **kwargs)


def export_behavior_time_budget(
    report: BehaviorTimeBudgetReport,
    output_path: Path,
    *,
    schema: Optional[object] = None,
):
    return write_behavior_time_budget_report_csv(
        report,
        Path(output_path),
        schema=schema,
    )


def default_glitter2_nix_csv_path(
    tracking_results: str | Path,
    *,
    output_dir: Optional[str | Path] = None,
) -> Path:
    """Return the default ``<stem>_nix.csv`` destination for a tracking CSV."""
    tracks_csv = Path(tracking_results)
    out_name = f"{tracks_csv.stem}_nix.csv"
    if output_dir is not None:
        return Path(output_dir) / out_name
    return tracks_csv.with_name(out_name)


def export_glitter2_nix(
    video_file: str | Path,
    tracking_results: str | Path,
    out_nix_csv_file: Optional[str | Path] = None,
    *,
    zone_info: Optional[str | Path] = None,
    overlay_mask: bool = True,
    score_threshold: Optional[float] = None,
    motion_threshold: Optional[float] = None,
    deep: bool = False,
    pretrained_model: Optional[str | Path] = None,
    subject_names: Any = None,
    behavior_names: Any = None,
    overlap_threshold: float = 0.00001,
    out_video_file: Optional[str | Path] = None,
    write_video: bool = True,
    show_window: bool = False,
    swap_left_right: bool = True,
    pixels_per_meter: float | int = 0,
    zone_y_origin: str = "top_left",
    device: Optional[str] = None,
    progress_callback: Any = None,
    cancel_check: Any = None,
):
    """Export Annolid tracking results and video into Glitter2 NIX CSV format."""
    from annolid.postprocessing.glitter import tracks2nix

    resolved_nix_csv = (
        Path(out_nix_csv_file)
        if out_nix_csv_file is not None and str(out_nix_csv_file).strip()
        else default_glitter2_nix_csv_path(tracking_results)
    )
    return tracks2nix(
        video_file=str(video_file),
        tracking_results=str(tracking_results),
        out_nix_csv_file=str(resolved_nix_csv),
        zone_info=zone_info,
        overlay_mask=overlay_mask,
        score_threshold=score_threshold,
        motion_threshold=motion_threshold,
        deep=deep,
        pretrained_model=pretrained_model,
        subject_names=subject_names,
        behavior_names=behavior_names,
        overlap_threshold=overlap_threshold,
        out_video_file=str(out_video_file) if out_video_file is not None else None,
        write_video=write_video,
        show_window=show_window,
        swap_left_right=swap_left_right,
        pixels_per_meter=pixels_per_meter,
        zone_y_origin=zone_y_origin,
        device=device,
        progress_callback=progress_callback,
        cancel_check=cancel_check,
    )


def run_glitter2_export_cli(
    *,
    video_file: str | Path,
    tracking_results: str | Path,
    output_csv: Optional[str | Path] = None,
    out_video_file: Optional[str | Path] = None,
    zone_info: Optional[str | Path] = None,
    overlay_mask: bool = True,
    score_threshold: float = 0.15,
    motion_threshold: float = 0.0,
    deep: bool = False,
    pretrained_model: Optional[str | Path] = None,
    subject_names: Optional[str] = None,
    behavior_names: Optional[str] = None,
    overlap_threshold: float = 0.00001,
    write_video: bool = True,
    swap_left_right: bool = True,
    json_stdout: bool = False,
) -> int:
    """CLI handler for ``annolid-run glitter2-export``."""
    import json

    result = export_glitter2_nix(
        video_file=video_file,
        tracking_results=tracking_results,
        out_nix_csv_file=output_csv,
        zone_info=zone_info,
        overlay_mask=overlay_mask,
        score_threshold=score_threshold,
        motion_threshold=motion_threshold,
        deep=deep,
        pretrained_model=pretrained_model,
        subject_names=subject_names,
        behavior_names=behavior_names,
        overlap_threshold=overlap_threshold,
        out_video_file=out_video_file,
        write_video=write_video,
        show_window=False,
        swap_left_right=swap_left_right,
    )
    payload = {
        "nix_csv": str(result.nix_csv_path) if result.nix_csv_path else None,
        "tracked_video": (
            str(result.tracked_video_path) if result.tracked_video_path else None
        ),
        "motion_csv": str(result.motion_csv_path) if result.motion_csv_path else None,
        "frames_processed": int(result.frames_processed),
        "total_frames": int(result.total_frames),
        "cancelled": bool(result.cancelled),
        "warnings": list(result.warnings),
    }
    if json_stdout:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Glitter2 NIX CSV: {payload['nix_csv']}")
        if payload["tracked_video"]:
            print(f"Tracked video: {payload['tracked_video']}")
        if payload["motion_csv"]:
            print(f"Motion CSV: {payload['motion_csv']}")
        print(f"Frames processed: {payload['frames_processed']}")
        for warning in payload["warnings"]:
            print(f"Warning: {warning}")
    return 0


__all__ = [
    "build_yolo_dataset_from_index",
    "default_glitter2_nix_csv_path",
    "discover_pose_source_video",
    "export_behavior_time_budget",
    "export_coco_to_yolo",
    "export_glitter2_nix",
    "export_labelme_json_to_csv",
    "export_labelme_to_yolo",
    "export_pose_dataset",
    "find_deeplabcut_analysis_file",
    "import_deeplabcut_analysis",
    "import_deeplabcut_dataset",
    "import_pose_dataset",
    "import_sleap_dataset",
    "run_glitter2_export_cli",
]
