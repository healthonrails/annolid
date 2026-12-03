import csv
import os
import re
import shutil
import tempfile
from pathlib import Path
from tqdm import tqdm
import argparse
import cv2
import numpy as np
from annolid.utils.annotation_compat import shape_to_mask
from annolid.utils.shapes import masks_to_bboxes, polygon_center
from annolid.annotation.masks import binary_mask_to_coco_rle
from annolid.annotation.timestamps import convert_frame_number_to_time
from annolid.postprocessing.zone_schema import (
    load_zone_shapes,
    zone_shape_covers_point,
)
from annolid.utils.body_part_shapes import (
    format_shape_csv_tracking_name,
    is_body_part_shape_payload,
)
from annolid.utils.zone_shapes import is_zone_shape_payload
from annolid.utils.annotation_store import (
    AnnotationStore,
    AnnotationStoreError,
    _record_to_labelme_payload,
    load_labelme_json,
)
from annolid.utils.logger import logger


def read_json_file(file_path):
    """
    Read JSON data from a file.

    Parameters:
    - file_path (str): Path to the JSON file.

    Returns:
    - dict: JSON data.
    """
    try:
        return load_labelme_json(file_path)
    except (FileNotFoundError, AnnotationStoreError, ValueError):
        return {}


def get_frame_number_from_filename(file_name):
    """
    Extract frame number from a JSON file name.

    Parameters:
    - file_name (str): JSON file name.

    Returns:
    - int: Extracted frame number.
    """
    return int(file_name.split("_")[-1].replace(".json", ""))


def _normalize_fps(value):
    try:
        fps_value = float(value)
    except (TypeError, ValueError):
        return None
    return fps_value if fps_value > 0 else None


def _find_video_for_json_folder(json_folder_path: Path):
    stem = json_folder_path.name
    parent = json_folder_path.parent
    for ext in (".mp4", ".avi", ".mov", ".mkv", ".m4v", ".mpg", ".mpeg"):
        candidate = parent / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def convert_shape_to_mask(img_shape, points, shape_type=None):
    """
    Convert shape points to a binary mask.

    Parameters:
    - img_shape (tuple): Image shape (height, width).
    - points (list): List of points.
    - shape_type (str | None): Optional LabelMe shape type (e.g. 'polygon', 'circle').

    Returns:
    - ndarray: Binary mask.
    """
    mask = shape_to_mask(
        img_shape, points, shape_type=shape_type, line_width=10, point_size=5
    )
    return mask


def _extract_frame_number_from_json_name(file_name: str) -> int | None:
    match = re.search(r"(\d+)(?=\.json$)", file_name)
    if match is None:
        return None
    try:
        return int(match.group(1))
    except (TypeError, ValueError):
        return None


def _collect_annotation_files(
    json_folder_path: Path, *, max_valid_frame: int | None = None
) -> list[str]:
    json_files = sorted(f for f in os.listdir(json_folder_path) if f.endswith(".json"))
    store = AnnotationStore.for_frame_path(
        json_folder_path / f"{json_folder_path.name}_000000000.json"
    )
    if store.store_path.exists():
        store_files = [
            f"{json_folder_path.name}_{frame:09d}.json"
            for frame in sorted(store.iter_frame_numbers_fast())
        ]
        json_files = sorted(set(json_files) | set(store_files))
    if max_valid_frame is not None:
        filtered: list[str] = []
        for name in json_files:
            frame = _extract_frame_number_from_json_name(name)
            if frame is None:
                continue
            if int(frame) > int(max_valid_frame):
                continue
            filtered.append(name)
        json_files = filtered
    return json_files


def _video_frame_count(video_path: Path | None) -> int | None:
    if video_path is None or not video_path.exists():
        return None
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()
    return frame_count if frame_count > 0 else None


def _resolve_tracked_zone_specs(
    json_folder_path: Path,
    json_files: list[str],
) -> tuple[list, list[str]]:
    zone_specs = []
    zone_columns: list[str] = []

    zone_file_candidate = (
        json_folder_path.parent / f"{json_folder_path.name}_zones.json"
    )
    if zone_file_candidate.exists():
        try:
            zone_data = read_json_file(str(zone_file_candidate))
            zone_specs = load_zone_shapes(zone_data)
        except Exception:
            zone_specs = []

    if not zone_specs:
        for file_name in json_files:
            frame_json = json_folder_path / file_name
            # Only treat explicit manual frame labels as zone sources when
            # there is a matching PNG+JSON pair.
            if not frame_json.with_suffix(".png").exists():
                continue
            try:
                payload = read_json_file(str(frame_json))
            except Exception:
                continue
            if not payload:
                continue
            specs = load_zone_shapes(payload)
            if specs:
                zone_specs = specs
                break

    seen: dict[str, int] = {}
    for spec in zone_specs:
        base = str(spec.display_label or spec.label or "zone").strip() or "zone"
        count = seen.get(base, 0) + 1
        seen[base] = count
        zone_columns.append(base if count == 1 else f"{base}_{count}")

    return zone_specs, zone_columns


def _zone_occupancy_flags(zone_specs, cx: float, cy: float) -> list[int]:
    flags: list[int] = []
    for spec in zone_specs:
        try:
            inside = zone_shape_covers_point(spec, (float(cx), float(cy)))
        except Exception:
            inside = False
        flags.append(1 if inside else 0)
    return flags


def _latest_annotation_source_mtime_ns(
    json_folder_path: Path,
    json_files: list[str] | None = None,
) -> int:
    """Return the latest mtime_ns across disk JSONs, AnnotationStore, and zone specs."""
    latest_ns = -1
    try:
        store = AnnotationStore.for_frame_path(
            json_folder_path / f"{json_folder_path.name}_000000000.json"
        )
        if store.store_path.exists():
            latest_ns = max(latest_ns, int(store.store_path.stat().st_mtime_ns))
        latest_ns = max(latest_ns, int(store.buffered_mtime_ns()))
    except OSError:
        pass

    zone_file_candidate = (
        json_folder_path.parent / f"{json_folder_path.name}_zones.json"
    )
    try:
        if zone_file_candidate.exists():
            latest_ns = max(latest_ns, int(zone_file_candidate.stat().st_mtime_ns))
    except OSError:
        pass

    if json_files is not None:
        candidates = (json_folder_path / name for name in json_files)
    else:
        candidates = json_folder_path.glob("*.json")
    for candidate in candidates:
        try:
            if candidate.exists():
                latest_ns = max(latest_ns, int(candidate.stat().st_mtime_ns))
        except OSError:
            continue
    return latest_ns


def _existing_csv_covers_all_frames(
    csv_path: Path,
    required_frames: set[int],
    *,
    json_folder_path: Path | None = None,
    json_files: list[str] | None = None,
) -> bool:
    if not csv_path.exists() or not required_frames:
        return False

    if json_folder_path is not None:
        try:
            csv_mtime_ns = int(csv_path.stat().st_mtime_ns)
        except OSError:
            return False
        source_mtime_ns = _latest_annotation_source_mtime_ns(
            json_folder_path, json_files=json_files
        )
        if source_mtime_ns > csv_mtime_ns:
            return False

    try:
        with csv_path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if not header:
                return False
            try:
                frame_idx = header.index("frame_number")
            except ValueError:
                return False
            seen_frames = set()
            for row in reader:
                if frame_idx >= len(row):
                    continue
                raw = str(row[frame_idx]).strip()
                if not raw:
                    continue
                try:
                    seen_frames.add(int(float(raw)))
                except ValueError:
                    continue
    except OSError:
        return False

    return required_frames.issubset(seen_frames)


def _temporary_sibling(path: Path) -> Path:
    """Return a unique temporary path beside ``path`` for atomic replacement."""

    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, raw_path = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    os.close(file_descriptor)
    return Path(raw_path)


def convert_json_to_csv(
    json_folder,
    csv_file=None,
    progress_callback=None,
    stop_event=None,
    tracked_csv_file=None,
    fps=None,
    force_rewrite_tracking_csv=False,
    include_tracking_output=True,
):
    """
    Convert JSON files in a folder to annolid CSV format file.

    Parameters:
    - json_folder (str): Path to the folder containing JSON files.
    - csv_file (str): Output CSV file.
    - progress_callback (function): Callback function to report progress.
    - fps (float): Frames per second used for timestamp estimation.


    Returns:
    - None
    """
    csv_header = [
        "frame_number",
        "x1",
        "y1",
        "x2",
        "y2",
        "cx",
        "cy",
        "instance_name",
        "class_score",
        "segmentation",
        "tracking_id",
    ]

    json_folder_path = Path(json_folder)
    if csv_file is None:
        csv_file = str(
            json_folder_path.parent / f"{json_folder_path.name}_tracking.csv"
        )

    def _normalize_tracking_id(value):
        if value is None:
            return 0
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, int):
            return int(value)
        if isinstance(value, float):
            try:
                if value.is_integer():
                    return int(value)
            except Exception:
                return 0
        if isinstance(value, str):
            raw = value.strip()
            if raw.isdigit():
                return int(raw)
        return 0

    def _shape_instance_name(shape, *, shape_type: str):
        if is_body_part_shape_payload(shape):
            return format_shape_csv_tracking_name(shape)
        label = shape.get("label")
        instance_label = shape.get("instance_label") or shape.get("instance_name")
        label_text = label.strip() if isinstance(label, str) and label.strip() else ""
        instance_text = (
            instance_label.strip()
            if isinstance(instance_label, str) and instance_label.strip()
            else ""
        )
        if shape_type == "point":
            if instance_text and label_text:
                return f"{instance_text}:{label_text}"
            if not instance_text and label_text:
                group_id = shape.get("group_id")
                if group_id not in (None, ""):
                    return f"{group_id}:{label_text}"
            return label_text or instance_text
        return instance_text or label_text

    def _shape_score(shape):
        for key in ("score", "class_score", "confidence"):
            value = shape.get(key)
            if value is None:
                continue
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
        return 1.0

    def _report_progress(progress):
        if progress_callback is None:
            return
        try:
            progress_callback(progress)
        except Exception:
            return

    tracked_seen = set()
    tracked_seen_frames = set()
    tracked_rows_to_append = []
    wrote_new_tracked_rows = False
    fps_value = _normalize_fps(fps)
    video_fps_checked = False

    video_path_for_bounds = _find_video_for_json_folder(json_folder_path)
    video_frame_count = _video_frame_count(video_path_for_bounds)
    max_valid_frame = (
        int(video_frame_count) - 1
        if video_frame_count and int(video_frame_count) > 0
        else None
    )
    json_files = _collect_annotation_files(
        json_folder_path, max_valid_frame=max_valid_frame
    )
    if not json_files:
        return f"No annotation files found in {json_folder}."

    source_latest_mtime_ns = _latest_annotation_source_mtime_ns(
        json_folder_path, json_files=json_files
    )

    zone_specs, zone_columns = _resolve_tracked_zone_specs(json_folder_path, json_files)
    tracked_header = [
        "frame_number",
        "instance_name",
        "cx",
        "cy",
        "motion_index",
        "timestamps",
        *zone_columns,
    ]

    tracked_path = Path(tracked_csv_file) if tracked_csv_file else None
    force_tracked_rewrite = False
    if tracked_path is not None and tracked_path.exists():
        try:
            if source_latest_mtime_ns > int(tracked_path.stat().st_mtime_ns):
                force_tracked_rewrite = True
        except OSError:
            pass
        try:
            with tracked_path.open("r", newline="", encoding="utf-8") as existing_fh:
                reader = csv.reader(existing_fh)
                existing_header = next(reader, [])
                # ``annotate_csv`` appends derived timestamp columns. Those are a
                # compatible extension of the tracked schema, not a reason to
                # discard and rebuild an otherwise complete file.
                if existing_header[: len(tracked_header)] != tracked_header:
                    force_tracked_rewrite = True
                frame_idx = (
                    existing_header.index("frame_number")
                    if "frame_number" in existing_header
                    else -1
                )
                name_idx = (
                    existing_header.index("instance_name")
                    if "instance_name" in existing_header
                    else -1
                )
                if frame_idx >= 0 and not force_tracked_rewrite:
                    for row in reader:
                        if frame_idx >= len(row):
                            continue
                        raw_frame = str(row[frame_idx]).strip()
                        if not raw_frame:
                            continue
                        try:
                            parsed_frame = int(float(raw_frame))
                        except ValueError:
                            continue
                        tracked_seen_frames.add(parsed_frame)
                        if name_idx < 0 or name_idx >= len(row):
                            continue
                        raw_name = str(row[name_idx]).strip()
                        if not raw_name:
                            continue
                        tracked_seen.add((parsed_frame, raw_name))
        except OSError:
            pass

    required_frames = {
        frame
        for frame in (_extract_frame_number_from_json_name(name) for name in json_files)
        if frame is not None
    }
    csv_path = Path(csv_file)
    csv_already_complete = _existing_csv_covers_all_frames(
        csv_path,
        required_frames,
        json_folder_path=json_folder_path,
        json_files=json_files,
    )
    missing_tracked_frames = set()
    should_collect_tracked_rows = False
    if tracked_csv_file:
        if force_tracked_rewrite:
            missing_tracked_frames = set(required_frames)
            tracked_seen.clear()
            tracked_seen_frames.clear()
        else:
            missing_tracked_frames = required_frames - tracked_seen_frames
        should_collect_tracked_rows = bool(missing_tracked_frames)
    should_write_tracking_csv = bool(include_tracking_output) and (
        bool(force_rewrite_tracking_csv) or (not csv_already_complete)
    )
    if not should_write_tracking_csv and not tracked_csv_file:
        _report_progress(100)
        return str(csv_path)
    if (
        not should_write_tracking_csv
        and tracked_csv_file
        and not should_collect_tracked_rows
    ):
        _report_progress(100)
        return str(csv_path)

    video_path = None
    if should_collect_tracked_rows:
        video_path = video_path_for_bounds

    csv_output = None
    csv_writer = None
    csv_tmp_path = None
    conversion_completed = False
    stopped = False
    try:
        if should_write_tracking_csv:
            csv_tmp_path = _temporary_sibling(csv_path)
            csv_output = csv_tmp_path.open("w", newline="", encoding="utf-8")
            csv_writer = csv.writer(csv_output)
            csv_writer.writerow(csv_header)

        # Preload deduplicated AnnotationStore records once to avoid O(N)
        # per-frame FileNotFoundError + file seek cycles on persist_json=False runs.
        store_records: dict[int, dict] = {}
        try:
            active_store = AnnotationStore.for_frame_path(
                json_folder_path / f"{json_folder_path.name}_000000000.json"
            )
            if active_store.store_path.exists():
                store_records = active_store.iter_records()
        except Exception:
            store_records = {}

        total_files = len(json_files)
        num_processed_files = 0
        for json_file in tqdm(json_files, desc="Converting JSON files", unit="files"):
            if stop_event is not None and stop_event.is_set():
                stopped = True
                break
            json_path = str(json_folder_path / json_file)
            if os.path.exists(json_path):
                data = read_json_file(json_path)
            else:
                inferred_frame = _extract_frame_number_from_json_name(json_file)
                cached_rec = (
                    store_records.get(inferred_frame)
                    if inferred_frame is not None
                    else None
                )
                if isinstance(cached_rec, dict):
                    data = _record_to_labelme_payload(cached_rec)
                else:
                    data = read_json_file(json_path)
            if not data:
                num_processed_files += 1
                progress = int((num_processed_files / total_files) * 100)
                _report_progress(progress)
                continue

            try:
                frame_number = get_frame_number_from_filename(json_file)
            except ValueError:
                # Skip metadata files that do not follow the frame naming scheme
                num_processed_files += 1
                progress = int((num_processed_files / total_files) * 100)
                _report_progress(progress)
                continue
            img_height = data.get("imageHeight")
            img_width = data.get("imageWidth")
            shapes = data.get("shapes") or []
            should_track_frame = (
                should_collect_tracked_rows and frame_number in missing_tracked_frames
            )

            if img_height is None or img_width is None:
                num_processed_files += 1
                progress = int((num_processed_files / total_files) * 100)
                _report_progress(progress)
                continue

            img_shape = (img_height, img_width)
            timestamp_value = ""
            if should_track_frame:
                if fps_value is None:
                    fps_value = _normalize_fps(
                        data.get("fps")
                        or data.get("video_fps")
                        or (data.get("flags") or {}).get("fps")
                    )
                if fps_value is None and not video_fps_checked:
                    video_fps_checked = True
                    if video_path is not None:
                        try:
                            from annolid.data.videos import get_video_fps

                            fps_value = _normalize_fps(get_video_fps(str(video_path)))
                        except Exception:
                            fps_value = None
                if fps_value is None:
                    fps_value = 29.97
                timestamp_value = convert_frame_number_to_time(frame_number, fps_value)

            for shape in shapes:
                if not isinstance(shape, dict):
                    continue
                is_zone_shape = is_zone_shape_payload(shape)
                shape_type = (shape.get("shape_type") or "").lower()
                instance_name = _shape_instance_name(shape, shape_type=shape_type)
                points = shape.get("points") or []
                if shape_type == "rectangle":
                    if len(points) < 2:
                        continue
                    a, b = points[0], points[1]
                    if (
                        not isinstance(a, (list, tuple))
                        or not isinstance(b, (list, tuple))
                        or len(a) < 2
                        or len(b) < 2
                    ):
                        continue
                    x1 = min(float(a[0]), float(b[0]))
                    y1 = min(float(a[1]), float(b[1]))
                    x2 = max(float(a[0]), float(b[0]))
                    y2 = max(float(a[1]), float(b[1]))
                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0
                    class_score = _shape_score(shape)
                    tracking_id = _normalize_tracking_id(shape.get("group_id"))
                    segmentation = ""

                    if csv_writer is not None:
                        csv_writer.writerow(
                            [
                                frame_number,
                                x1,
                                y1,
                                x2,
                                y2,
                                cx,
                                cy,
                                instance_name,
                                class_score,
                                segmentation,
                                tracking_id,
                            ]
                        )
                    if should_track_frame and instance_name and not is_zone_shape:
                        motion_index = shape.get("motion_index")
                        if motion_index is None:
                            description = shape.get("description") or ""
                            match = re.search(
                                r"motion_index\s*[:=]\s*([-0-9.eE]+)", description
                            )
                            if match:
                                try:
                                    motion_index = float(match.group(1))
                                except ValueError:
                                    motion_index = None
                        try:
                            motion_index = (
                                float(motion_index) if motion_index is not None else -1
                            )
                        except (TypeError, ValueError):
                            motion_index = -1
                        key = (frame_number, instance_name)
                        if key not in tracked_seen:
                            tracked_seen.add(key)
                            tracked_rows_to_append.append(
                                [
                                    frame_number,
                                    instance_name,
                                    cx,
                                    cy,
                                    motion_index,
                                    timestamp_value,
                                    *_zone_occupancy_flags(zone_specs, cx, cy),
                                ]
                            )

                elif shape_type == "point":
                    if not points:
                        continue
                    point = points[0]
                    if not isinstance(point, (list, tuple)) or len(point) < 2:
                        continue
                    x = float(point[0])
                    y = float(point[1])
                    class_score = _shape_score(shape)
                    tracking_id = _normalize_tracking_id(shape.get("group_id"))
                    if csv_writer is not None:
                        csv_writer.writerow(
                            [
                                frame_number,
                                x,
                                y,
                                x,
                                y,
                                x,
                                y,
                                instance_name,
                                class_score,
                                "",
                                tracking_id,
                            ]
                        )
                    if should_track_frame and instance_name and not is_zone_shape:
                        motion_index = shape.get("motion_index")
                        if motion_index is None:
                            description = shape.get("description") or ""
                            match = re.search(
                                r"motion_index\s*[:=]\s*([-0-9.eE]+)", description
                            )
                            if match:
                                try:
                                    motion_index = float(match.group(1))
                                except ValueError:
                                    motion_index = None
                        try:
                            motion_index = (
                                float(motion_index) if motion_index is not None else -1
                            )
                        except (TypeError, ValueError):
                            motion_index = -1
                        key = (frame_number, instance_name)
                        if key not in tracked_seen:
                            tracked_seen.add(key)
                            tracked_rows_to_append.append(
                                [
                                    frame_number,
                                    instance_name,
                                    x,
                                    y,
                                    motion_index,
                                    timestamp_value,
                                    *_zone_occupancy_flags(zone_specs, x, y),
                                ]
                            )

                elif shape_type == "mask" and shape.get("mask") is not None:
                    mask = shape_to_mask(
                        img_shape,
                        points,
                        shape_type="mask",
                        mask=shape.get("mask"),
                    )
                    bboxs = masks_to_bboxes(mask[None, :, :])
                    segmentation = binary_mask_to_coco_rle(mask)
                    class_score = _shape_score(shape)
                    tracking_id = _normalize_tracking_id(shape.get("group_id"))
                    if len(bboxs) > 0:
                        x1, y1, x2, y2 = bboxs[0]
                        ys, xs = np.nonzero(mask)
                        cx = float(np.mean(xs)) if len(xs) else float((x1 + x2) / 2.0)
                        cy = float(np.mean(ys)) if len(ys) else float((y1 + y2) / 2.0)
                        if csv_writer is not None:
                            csv_writer.writerow(
                                [
                                    frame_number,
                                    x1,
                                    y1,
                                    x2,
                                    y2,
                                    cx,
                                    cy,
                                    instance_name,
                                    class_score,
                                    segmentation,
                                    tracking_id,
                                ]
                            )
                        if should_track_frame and instance_name and not is_zone_shape:
                            motion_index = shape.get("motion_index")
                            if motion_index is None:
                                description = shape.get("description") or ""
                                match = re.search(
                                    r"motion_index\s*[:=]\s*([-0-9.eE]+)", description
                                )
                                if match:
                                    try:
                                        motion_index = float(match.group(1))
                                    except ValueError:
                                        motion_index = None
                            try:
                                motion_index = (
                                    float(motion_index)
                                    if motion_index is not None
                                    else -1
                                )
                            except (TypeError, ValueError):
                                motion_index = -1
                            key = (frame_number, instance_name)
                            if key not in tracked_seen:
                                tracked_seen.add(key)
                                tracked_rows_to_append.append(
                                    [
                                        frame_number,
                                        instance_name,
                                        cx,
                                        cy,
                                        motion_index,
                                        timestamp_value,
                                        *_zone_occupancy_flags(zone_specs, cx, cy),
                                    ]
                                )

                elif (shape_type == "circle" and len(points) >= 2) or len(points) > 2:
                    if shape_type == "circle" and (
                        not isinstance(points[0], (list, tuple))
                        or not isinstance(points[1], (list, tuple))
                        or len(points[0]) < 2
                        or len(points[1]) < 2
                    ):
                        continue
                    mask = convert_shape_to_mask(
                        img_shape,
                        points,
                        shape_type=shape_type or None,
                    )
                    bboxs = masks_to_bboxes(mask[None, :, :])
                    segmentation = binary_mask_to_coco_rle(mask)
                    class_score = _shape_score(shape)
                    tracking_id = _normalize_tracking_id(shape.get("group_id"))

                    if len(bboxs) > 0:
                        if shape_type == "circle":
                            cx, cy = float(points[0][0]), float(points[0][1])
                        else:
                            cx, cy = polygon_center(points)
                        x1, y1, x2, y2 = bboxs[0]
                        if csv_writer is not None:
                            csv_writer.writerow(
                                [
                                    frame_number,
                                    x1,
                                    y1,
                                    x2,
                                    y2,
                                    cx,
                                    cy,
                                    instance_name,
                                    class_score,
                                    segmentation,
                                    tracking_id,
                                ]
                            )
                        if should_track_frame and instance_name and not is_zone_shape:
                            motion_index = shape.get("motion_index")
                            if motion_index is None:
                                description = shape.get("description") or ""
                                match = re.search(
                                    r"motion_index\s*[:=]\s*([-0-9.eE]+)",
                                    description,
                                )
                                if match:
                                    try:
                                        motion_index = float(match.group(1))
                                    except ValueError:
                                        motion_index = None
                            try:
                                stored_cx = float(shape.get("cx"))
                                stored_cy = float(shape.get("cy"))
                            except (TypeError, ValueError):
                                stored_cx = cx
                                stored_cy = cy
                            try:
                                motion_index = (
                                    float(motion_index)
                                    if motion_index is not None
                                    else -1
                                )
                            except (TypeError, ValueError):
                                motion_index = -1
                            key = (frame_number, instance_name)
                            if key in tracked_seen:
                                continue
                            tracked_seen.add(key)
                            tracked_rows_to_append.append(
                                [
                                    frame_number,
                                    instance_name,
                                    stored_cx,
                                    stored_cy,
                                    motion_index,
                                    timestamp_value,
                                    *_zone_occupancy_flags(
                                        zone_specs, stored_cx, stored_cy
                                    ),
                                ]
                            )
            num_processed_files += 1
            progress = int((num_processed_files / total_files) * 100)
            _report_progress(progress)
        conversion_completed = True
    finally:
        if csv_output is not None:
            try:
                csv_output.close()
            except (OSError, ValueError):
                logger.debug(
                    "Failed closing temporary CSV output stream",
                    exc_info=True,
                )

        if csv_tmp_path is not None and (stopped or not conversion_completed):
            try:
                csv_tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    if stopped:
        return "Stopped"

    if csv_tmp_path is not None:
        try:
            os.replace(csv_tmp_path, csv_path)
        finally:
            try:
                csv_tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    if tracked_csv_file and tracked_rows_to_append:
        assert tracked_path is not None
        file_exists = (
            tracked_path.exists()
            and tracked_path.stat().st_size > 0
            and not force_tracked_rewrite
        )
        tracked_tmp_path = _temporary_sibling(tracked_path)
        try:
            if file_exists:
                shutil.copyfile(tracked_path, tracked_tmp_path)
            with tracked_tmp_path.open(
                "a" if file_exists else "w", newline="", encoding="utf-8"
            ) as tracked_output:
                tracked_writer = csv.writer(tracked_output)
                if not file_exists:
                    tracked_writer.writerow(tracked_header)
                for row in tracked_rows_to_append:
                    tracked_writer.writerow(row)
            os.replace(tracked_tmp_path, tracked_path)
            wrote_new_tracked_rows = True
        except OSError as exc:
            logger.error("Failed to save tracked CSV '%s': %s", tracked_path, exc)
            raise
        finally:
            try:
                tracked_tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    if tracked_csv_file and wrote_new_tracked_rows:
        try:
            from annolid.postprocessing.video_timestamp_annotator import (
                annotate_csv,
            )

            video_path = _find_video_for_json_folder(json_folder_path)
            if video_path is not None and video_path.exists():
                annotate_csv(Path(tracked_csv_file), video_path)
        except Exception as exc:
            logger.warning(
                "Failed to annotate video timestamps on '%s': %s",
                tracked_csv_file,
                exc,
            )

    return str(csv_path)


def main():
    """
    Main function to parse command-line arguments and execute the conversion.
    """
    parser = argparse.ArgumentParser(description="Convert JSON files to a CSV file.")
    parser.add_argument(
        "--json_folder", required=True, help="Path to the folder containing JSON files."
    )
    parser.add_argument("--csv_file", required=False, help="Output CSV file.")

    args = parser.parse_args()
    convert_json_to_csv(args.json_folder, args.csv_file)


if __name__ == "__main__":
    main()
