import base64
import os
import cv2
import numpy as np
import json
import math
from pathlib import Path

from annolid.utils.annotation_compat import __version__ as LABELME_VERSION

from annolid.gui.label_file import LabelFile
from annolid.gui.shape import Shape
from annolid.utils.annotation_store import (
    AnnotationStore,
    AnnotationStoreError,
    load_labelme_json,
)
from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.logger import logger
from annolid.utils.labelme_flags import (
    sanitize_labelme_flags_with_meta,
    sanitize_labelme_shape_dict,
)


def keypoint_to_polygon_points(center_point, radius=10, num_points=10):
    """
        Generate polygon points based on a given point and radius.

        Args:
        - center_point (list): A list containing the x and y coordinates
          of the center point, e.g., [[x, y]].
        - radius (int): The radius of the circle.
        - num_points (int, optional): The number of points to generate (default is 10).
    ˝
        Returns:
        - points (list): A list of lists containing the x and y coordinates of
          the polygon points, e.g., [[x1, y1], [x2, y2], ...].
    """
    center_x, center_y = center_point[0]
    points = []
    for i in range(num_points):
        angle = 2 * math.pi * i / num_points
        x = center_x + radius * math.cos(angle)
        y = center_y + radius * math.sin(angle)
        points.append([x, y])
    return points


def _serialize_point(point):
    if hasattr(point, "x") and hasattr(point, "y"):
        return [float(point.x()), float(point.y())]
    if isinstance(point, (list, tuple, np.ndarray)) and len(point) >= 2:
        return [float(point[0]), float(point[1])]
    raise TypeError(f"Unsupported point format: {point}")


def format_shape(shape):
    from annolid.annotation.shape_io import serialize_shape

    return serialize_shape(
        shape,
        include_manual_tag=False,
        include_point_labels=True,
        sanitize_flags=True,
    )


def load_existing_json(filename):
    if not os.path.exists(filename):
        return None
    try:
        return load_labelme_json(filename)
    except (AnnotationStoreError, json.JSONDecodeError, FileNotFoundError):
        return None


def merge_shapes(new_shapes_list, existing_shapes_list):
    """
    Merges new shapes with existing shapes.
    If a new shape has the same (label, group_id, shape_type, source, instance) identity
    as an existing shape, the existing shape is replaced by the new one.
    Otherwise, the new shape is added.

    Args:
        new_shapes_list (list): List of new shape dictionaries.
        existing_shapes_list (list): List of existing shape dictionaries.

    Returns:
        list: A list of merged shape dictionaries.
    """

    def _shape_source(shape_data) -> str:
        if not isinstance(shape_data, dict):
            return ""
        source = shape_data.get("annotation_source")
        if source is not None:
            return str(source).strip().lower()
        # Best-effort source extraction from description prefixes such as
        # "grounding_sam" or "cutie_vos_segment; ...".
        description = shape_data.get("description")
        if isinstance(description, str) and description.strip():
            token = description.split(";", 1)[0].split(":", 1)[0].strip().lower()
            if token in {"grounding_sam", "cutie_vos_segment", "cutie_vos", "sam3"}:
                return token
        return ""

    def _shape_identity(shape_data):
        if not isinstance(shape_data, dict):
            return ("", None, "", "", "", None)
        # Same-named landmarks can belong to different animals even without
        # group_id. Read both current metadata and legacy per-shape flags.
        instance_label = shape_data.get("instance_label")
        query_index = shape_data.get("query_index")
        track_id = shape_data.get("track_id")
        flags = shape_data.get("flags")
        if isinstance(flags, dict):
            if not instance_label:
                instance_label = flags.get("instance_label")
            if query_index is None:
                query_index = flags.get("query_index")
            if track_id is None:
                track_id = flags.get("track_id")
        other_data = shape_data.get("other_data") or shape_data.get("otherData")
        if isinstance(other_data, dict):
            if query_index is None:
                query_index = other_data.get("query_index")
            if track_id is None:
                track_id = other_data.get("track_id")
        norm_track_id = None
        if track_id is not None and not isinstance(track_id, (bool, np.bool_)):
            try:
                norm_track_id = int(track_id)
            except (TypeError, ValueError):
                norm_track_id = str(track_id).strip() or None
        base_identity = (
            str(shape_data.get("label", "")),
            shape_data.get("group_id"),
            str(shape_data.get("shape_type", "")),
            _shape_source(shape_data),
            str(instance_label).strip() if instance_label else "",
            norm_track_id,
        )
        if query_index is not None and not isinstance(query_index, bool):
            try:
                return (*base_identity, int(query_index))
            except (TypeError, ValueError):
                return (*base_identity, str(query_index))
        return base_identity

    def _has_stable_instance_id(shape_data) -> bool:
        if not isinstance(shape_data, dict):
            return False
        if shape_data.get("group_id") is not None:
            return True
        if shape_data.get("track_id") is not None and not isinstance(
            shape_data.get("track_id"), (bool, np.bool_)
        ):
            return True
        if (
            shape_data.get("instance_label")
            or shape_data.get("query_index") is not None
        ):
            return True
        flags = shape_data.get("flags")
        if isinstance(flags, dict) and (
            flags.get("instance_label")
            or flags.get("query_index") is not None
            or (
                flags.get("track_id") is not None
                and not isinstance(flags.get("track_id"), (bool, np.bool_))
            )
        ):
            return True
        other_data = shape_data.get("other_data") or shape_data.get("otherData")
        if isinstance(other_data, dict) and (
            other_data.get("query_index") is not None
            or (
                other_data.get("track_id") is not None
                and not isinstance(other_data.get("track_id"), (bool, np.bool_))
            )
        ):
            return True
        return False

    def _shape_points_fingerprint(shape_data) -> tuple:
        pts = shape_data.get("points") or []
        try:
            return tuple(
                (round(float(p[0]), 2), round(float(p[1]), 2))
                for p in pts
                if isinstance(p, (list, tuple)) and len(p) >= 2
            )
        except (TypeError, ValueError):
            return ()

    merged_shapes_dict = {}
    ungrouped_counts: dict[tuple, int] = {}
    for shape_data in existing_shapes_list:
        key = _shape_identity(shape_data)
        if not _has_stable_instance_id(shape_data):
            fp = _shape_points_fingerprint(shape_data)
            ungrouped_counts[key] = ungrouped_counts.get(key, 0) + 1
            key = (*key, "__ungrouped__", fp, ungrouped_counts[key])
        merged_shapes_dict[key] = shape_data

    new_ungrouped_counts: dict[tuple, int] = {}
    for new_shape_data in new_shapes_list:
        key = _shape_identity(new_shape_data)
        if not _has_stable_instance_id(new_shape_data):
            fp = _shape_points_fingerprint(new_shape_data)
            new_ungrouped_counts[key] = new_ungrouped_counts.get(key, 0) + 1
            key = (*key, "__ungrouped__", fp, new_ungrouped_counts[key])
        merged_shapes_dict[key] = new_shape_data

    # Convert the dictionary back to a list
    return list(merged_shapes_dict.values())


_STANDARD_LABELME_KEYS = frozenset(
    {
        "version",
        "imageData",
        "imagePath",
        "shapes",
        "flags",
        "imageHeight",
        "imageWidth",
        "caption",
        "frame",
        "otherData",
    }
)


def _extract_other_data(payload: dict | None) -> dict:
    """Extract extra top-level keys (and nested ``otherData``) from a LabelMe dict."""
    if not isinstance(payload, dict):
        return {}
    extra: dict = {}
    nested = payload.get("otherData")
    if isinstance(nested, dict):
        extra.update(nested)
    for key, value in payload.items():
        if key not in _STANDARD_LABELME_KEYS:
            extra[key] = value
    return extra


def _build_frame_store_record(
    *,
    frame_path: Path,
    frame_number: int,
    imagePath: str,
    shapes: list,
    height: int,
    width: int,
    imageData=None,
    otherData=None,
    save_image_to_json: bool = False,
    flags=None,
    caption=None,
    merge_existing: bool = True,
    existing_record=None,
    store_mtime_ns: int = -1,
):
    existing_json = None
    if merge_existing:
        if existing_record is None:
            existing_json = load_existing_json(str(frame_path)) or None
        else:
            # Always preserve manual PNG+JSON shapes on disk when merging, even
            # if writes to other frames advanced the shared NDJSON store mtime.
            try:
                if frame_path.exists() and frame_path.with_suffix(".png").exists():
                    existing_json = load_existing_json(str(frame_path)) or None
            except OSError:
                existing_json = None

    existing_shapes: list = []
    if existing_record:
        existing_shapes = [dict(shape) for shape in existing_record.get("shapes", [])]
    if isinstance(existing_json, dict):
        disk_shapes = [dict(shape) for shape in existing_json.get("shapes", [])]
        if existing_shapes and disk_shapes:
            existing_shapes = merge_shapes(disk_shapes, existing_shapes)
        elif disk_shapes:
            existing_shapes = disk_shapes

    resolved_flags_source = (
        flags
        if flags is not None
        else (
            existing_record.get("flags", {})
            if existing_record
            else (
                existing_json.get("flags", {})
                if isinstance(existing_json, dict)
                else {}
            )
        )
    )
    resolved_flags = dict(resolved_flags_source)
    safe_flags, flags_meta = sanitize_labelme_flags_with_meta(resolved_flags)
    resolved_flags = safe_flags
    resolved_caption = caption
    if (
        resolved_caption is None
        and isinstance(existing_json, dict)
        and existing_json.get("caption") is not None
    ):
        resolved_caption = existing_json.get("caption")
    if resolved_caption is None and existing_record:
        resolved_caption = existing_record.get("caption")

    merged_shapes = (
        merge_shapes(shapes, existing_shapes) if existing_shapes else list(shapes)
    )
    merged_shapes = [sanitize_labelme_shape_dict(s) for s in merged_shapes]

    if imageData is None and save_image_to_json:
        imageData = LabelFile.load_image_file(imagePath)

    encoded_image = None
    if imageData is not None:
        if isinstance(imageData, bytes):
            encoded_image = base64.b64encode(imageData).decode("utf-8")
        else:
            encoded_image = imageData

    base_other = dict(existing_record.get("otherData", {})) if existing_record else {}
    if isinstance(existing_json, dict):
        base_other.update(_extract_other_data(existing_json))
    if otherData:
        base_other.update(otherData)
    if flags_meta:
        existing_meta = base_other.get("annolid_flags_meta")
        if isinstance(existing_meta, dict):
            merged_meta = dict(existing_meta)
            merged_meta.update(flags_meta)
            base_other["annolid_flags_meta"] = merged_meta
        else:
            base_other["annolid_flags_meta"] = dict(flags_meta)

    record = {
        "frame": frame_number,
        "version": existing_record.get("version", LABELME_VERSION)
        if existing_record
        else (
            existing_json.get("version", LABELME_VERSION)
            if isinstance(existing_json, dict)
            else LABELME_VERSION
        ),
        "imagePath": imagePath,
        "imageHeight": height,
        "imageWidth": width,
        "shapes": merged_shapes,
        "flags": resolved_flags,
        "caption": resolved_caption,
        "otherData": base_other,
    }
    if encoded_image is not None:
        record["imageData"] = encoded_image
    elif isinstance(existing_json, dict) and existing_json.get("imageData") is not None:
        record["imageData"] = existing_json.get("imageData")
    elif existing_record and existing_record.get("imageData") is not None:
        record["imageData"] = existing_record.get("imageData")
    return record


def _write_persisted_frame_json(frame_path: Path, record: dict) -> None:
    payload = {
        "version": record.get("version") or LABELME_VERSION,
        "flags": record.get("flags", {}),
        "shapes": record.get("shapes", []),
        "imagePath": record.get("imagePath"),
        "imageHeight": record.get("imageHeight"),
        "imageWidth": record.get("imageWidth"),
    }
    if record.get("caption") is not None:
        payload["caption"] = record["caption"]
    if "imageData" in record and record["imageData"] is not None:
        payload["imageData"] = record["imageData"]
    for key, value in (record.get("otherData") or {}).items():
        payload[key] = value
    atomic_write_json(
        frame_path,
        payload,
        indent=None,
        ensure_ascii=True,
        separators=(",", ":"),
    )


def _guard_not_overwriting_image(frame_path: Path, imagePath: str) -> None:
    if not imagePath:
        return
    img_candidate = Path(str(imagePath)).expanduser()
    resolved_out = frame_path.expanduser().resolve()
    resolved_img = (
        img_candidate.resolve()
        if img_candidate.is_absolute()
        else (frame_path.parent / img_candidate).expanduser().resolve()
    )
    if resolved_out == resolved_img or (
        not img_candidate.is_absolute() and resolved_out == img_candidate.resolve()
    ):
        raise ValueError(
            f"Refusing to overwrite image file with label JSON: {frame_path}"
        )


def save_labels(
    filename,
    imagePath,
    label_list,
    height,
    width,
    imageData=None,
    otherData=None,
    save_image_to_json=False,
    flags=None,
    caption=None,
    persist_json=True,
    merge_existing=True,
    store=None,
):
    """Save a list of labeled shapes to a JSON file.

    Args:
        filename (str): JSON file name.
        imagePath (str): Image file path.
        label_list (list): List of labeled shapes.
        height (int): Image height.
        width (int): Image width.
        imageData (optional): Image data. Defaults to None.
        otherData (optional): Other data. Defaults to None.
        save_image_to_json (bool, optional):
        Whether to save image data to JSON. Defaults to False.
        persist_json (bool, optional):
        Whether to write per-frame JSON files alongside the annotation store.
        Defaults to True.
        merge_existing (bool, optional):
        Whether to merge with existing frame annotations. Defaults to True.
        store (AnnotationStore, optional):
        Optional pre-resolved AnnotationStore instance to reuse across calls.
    """
    frame_path = Path(filename)
    _guard_not_overwriting_image(frame_path, imagePath)
    # Check if a PNG file exists with the same name
    png_path = frame_path.with_suffix(".png")
    json_path = frame_path.with_suffix(".json")
    # If the frame has been manually labeled (PNG + JSON exist), avoid modifying
    # the on-disk JSON payload. Still allow writing to the annotation store
    # when persist_json=False (e.g. model predictions) so we can export results
    # without overwriting manual labels.
    if png_path.exists() and json_path.exists() and persist_json:
        logger.info(
            """A corresponding PNG file was found.
            We assume the frame has been manually labeled.
            No changes are needed for the JSON file."""
        )
        return
    frame_number = AnnotationStore.frame_number_from_path(frame_path)

    shapes = [format_shape(shape) for shape in label_list]

    # Fallback for files that do not follow frame-based naming.
    if frame_number is None:
        lf = LabelFile()
        existing_json = (load_existing_json(filename) or {}) if merge_existing else {}
        existing_shapes = existing_json.get("shapes", []) if merge_existing else []
        if flags is None:
            flags = existing_json.get("flags", {}) if merge_existing else {}
        safe_flags, flags_meta = sanitize_labelme_flags_with_meta(flags)
        merged_other = _extract_other_data(existing_json) if merge_existing else {}
        if otherData:
            merged_other.update(otherData)
        if flags_meta:
            existing_meta = merged_other.get("annolid_flags_meta")
            if isinstance(existing_meta, dict):
                updated_meta = dict(existing_meta)
                updated_meta.update(flags_meta)
                merged_other["annolid_flags_meta"] = updated_meta
            else:
                merged_other["annolid_flags_meta"] = dict(flags_meta)
        flags = safe_flags
        if caption is None and merge_existing and isinstance(existing_json, dict):
            caption = existing_json.get("caption")
        if merge_existing and existing_shapes:
            shapes = merge_shapes(shapes, existing_shapes)
        shapes = [sanitize_labelme_shape_dict(s) for s in shapes]

        if imageData is None and save_image_to_json:
            imageData = LabelFile.load_image_file(imagePath)

        preserved_encoded_image: str | None = None
        if (
            imageData is None
            and merge_existing
            and isinstance(existing_json, dict)
            and existing_json.get("imageData") is not None
        ):
            existing_img_data = existing_json.get("imageData")
            if isinstance(existing_img_data, bytes):
                imageData = existing_img_data
            elif isinstance(existing_img_data, str):
                preserved_encoded_image = existing_img_data
                try:
                    decoded_bytes = base64.b64decode(existing_img_data)
                    # Only hand decoded bytes to LabelFile.save when PIL can read dimensions;
                    # otherwise preserve the raw base64 string directly.
                    import io as _io
                    import PIL.Image as _PILImage

                    with _PILImage.open(_io.BytesIO(decoded_bytes)):
                        pass
                    imageData = decoded_bytes
                    preserved_encoded_image = None
                except Exception:
                    imageData = None

        if preserved_encoded_image is not None:
            payload = {
                "version": existing_json.get("version", LABELME_VERSION)
                if isinstance(existing_json, dict)
                else LABELME_VERSION,
                "flags": flags,
                "shapes": shapes,
                "imagePath": imagePath,
                "imageData": preserved_encoded_image,
                "imageHeight": height,
                "imageWidth": width,
                "caption": caption,
            }
            for key, value in merged_other.items():
                if key not in payload:
                    payload[key] = value
            atomic_write_json(filename, payload, indent=2, ensure_ascii=False)
            return

        lf.save(
            filename=filename,
            shapes=shapes,
            imagePath=imagePath,
            imageData=imageData,
            imageHeight=height,
            imageWidth=width,
            otherData=merged_other,
            flags=flags,
            caption=caption,
        )
        return

    active_store = (
        store if store is not None else AnnotationStore.for_frame_path(frame_path)
    )
    store_mtime_ns = -1
    if merge_existing:
        if active_store.store_path.exists():
            try:
                store_mtime_ns = int(active_store.store_path.stat().st_mtime_ns)
            except OSError:
                store_mtime_ns = -1
        store_mtime_ns = max(store_mtime_ns, active_store.buffered_mtime_ns())
    existing_record = (
        active_store.get_frame_fast(frame_number) if merge_existing else None
    )
    record = _build_frame_store_record(
        frame_path=frame_path,
        frame_number=frame_number,
        imagePath=imagePath,
        shapes=shapes,
        height=height,
        width=width,
        imageData=imageData,
        otherData=otherData,
        save_image_to_json=save_image_to_json,
        flags=flags,
        caption=caption,
        merge_existing=merge_existing,
        existing_record=existing_record,
        store_mtime_ns=store_mtime_ns,
    )

    active_store.append_frame(record)
    # Persist a full JSON payload alongside the store entry so downstream
    # consumers that load files directly continue to operate.
    if not persist_json:
        return

    _write_persisted_frame_json(frame_path, record)


def save_labels_batch(
    frame_entries,
    *,
    height: int | None = None,
    width: int | None = None,
    imagePath: str = "",
    save_image_to_json: bool = False,
    persist_json: bool = False,
    merge_existing: bool = True,
) -> int:
    """Persist a batch of tracked frames into AnnotationStore with one bulk append.

    Each item in ``frame_entries`` is a tuple ``(filename, label_list)`` or a
    dict containing ``filename`` and ``label_list`` (plus optional ``imagePath``,
    ``height``, ``width``, ``flags``, ``caption``, ``otherData``).
    """
    normalized: list[tuple[Path, int, dict]] = []
    fallback_items: list[dict] = []
    for entry in frame_entries:
        if isinstance(entry, dict):
            item = dict(entry)
        else:
            fname, labels = entry
            item = {"filename": fname, "label_list": labels}
        frame_path = Path(item["filename"])
        item_image_path = item.get("imagePath", imagePath)
        _guard_not_overwriting_image(frame_path, item_image_path)
        png_path = frame_path.with_suffix(".png")
        json_path = frame_path.with_suffix(".json")
        if persist_json and png_path.exists() and json_path.exists():
            continue
        frame_number = AnnotationStore.frame_number_from_path(frame_path)
        if frame_number is None:
            fallback_items.append(item)
            continue
        normalized.append((frame_path, int(frame_number), item))

    saved_count = 0
    for item in fallback_items:
        save_labels(
            filename=str(item["filename"]),
            imagePath=item.get("imagePath", imagePath),
            label_list=item["label_list"],
            height=item.get("height", height),
            width=item.get("width", width),
            imageData=item.get("imageData"),
            otherData=item.get("otherData"),
            save_image_to_json=save_image_to_json,
            flags=item.get("flags"),
            caption=item.get("caption"),
            persist_json=persist_json,
            merge_existing=merge_existing,
        )
        saved_count += 1

    if not normalized:
        return saved_count

    grouped: dict[Path, list[tuple[Path, int, dict]]] = {}
    for frame_path, frame_number, item in normalized:
        store_path = AnnotationStore._derive_store_path(frame_path)
        grouped.setdefault(store_path, []).append((frame_path, frame_number, item))

    for store_path, group in grouped.items():
        store = AnnotationStore(store_path)
        store_mtime_ns = -1
        existing_map: dict[int, dict] = {}
        if merge_existing:
            if store.store_path.exists():
                try:
                    store_mtime_ns = int(store.store_path.stat().st_mtime_ns)
                except OSError:
                    store_mtime_ns = -1
            store_mtime_ns = max(store_mtime_ns, store.buffered_mtime_ns())
            if store.store_path.exists() or store_mtime_ns >= 0:
                existing_map = store.get_frames_fast(
                    frame_num for _, frame_num, _ in group
                )

        records_to_append: list[dict] = []
        json_writes: list[tuple[Path, dict]] = []
        for frame_path, frame_number, item in group:
            shapes = [format_shape(shape) for shape in item["label_list"]]
            record = _build_frame_store_record(
                frame_path=frame_path,
                frame_number=frame_number,
                imagePath=item.get("imagePath", imagePath),
                shapes=shapes,
                height=item.get("height", height),
                width=item.get("width", width),
                imageData=item.get("imageData"),
                otherData=item.get("otherData"),
                save_image_to_json=save_image_to_json,
                flags=item.get("flags"),
                caption=item.get("caption"),
                merge_existing=merge_existing,
                existing_record=existing_map.get(frame_number),
                store_mtime_ns=store_mtime_ns,
            )
            existing_map[frame_number] = record
            records_to_append.append(record)
            if persist_json:
                json_writes.append((frame_path, record))

        saved_count += store.append_frames(records_to_append)
        for frame_path, record in json_writes:
            _write_persisted_frame_json(frame_path, record)

    return saved_count


def to_labelme(img_folder, anno_file, multiple_animals=True):
    """Convert keypoints format to labelme json files.

    Args:
        img_folder (path): folder where images are located
        anno_file (h5): keypoints annotation file.
        multiple_animals: labeled with multiple animals(default True)
    """
    import pandas as pd

    folder_root = Path(img_folder).expanduser().resolve()
    anno_path = (folder_root / str(anno_file)).expanduser().resolve()
    df = pd.read_hdf(str(anno_path))
    scorer = df.columns.get_level_values(0)[0]

    def _resolve_row_image(raw_imname) -> Path | None:
        if isinstance(raw_imname, tuple):
            rel_parts = [str(p) for p in raw_imname if str(p).strip()]
            rel_str = os.path.join(*rel_parts) if rel_parts else ""
        else:
            rel_str = str(raw_imname or "")
        rel_str = rel_str.strip().replace("\\", "/")
        if not rel_str:
            return None
        cand = (folder_root / rel_str).expanduser().resolve()
        if not cand.is_relative_to(folder_root):
            logger.warning("Skipping image path outside img_folder: %r", raw_imname)
            return None
        return cand

    if multiple_animals:
        individuals = list(dict.fromkeys(df.columns.get_level_values(1)))
        bodyparts = list(dict.fromkeys(df.columns.get_level_values(2)))

        for ind, imname in enumerate(df.index):
            img_resolved = _resolve_row_image(imname)
            if img_resolved is None:
                continue
            img_path = str(img_resolved)
            image = cv2.imread(img_path)
            if image is None:
                logger.warning("Failed to read image: %s", img_path)
                continue
            image_height, image_width = image.shape[:2]
            row = df.iloc[ind]
            label_list = []
            for idv in individuals:
                for b in bodyparts:
                    if (scorer, idv, b, "x") not in df.columns or (
                        scorer,
                        idv,
                        b,
                        "y",
                    ) not in df.columns:
                        continue
                    x = row[(scorer, idv, b, "x")]
                    y = row[(scorer, idv, b, "y")]
                    if np.isfinite(x) and np.isfinite(y):
                        s = Shape(label=f"{idv}_{b}", shape_type="point", flags={})
                        s.addPoint((float(x), float(y)))
                        label_list.append(s)
            output_path = str(img_resolved.with_suffix(".json"))
            _guard_not_overwriting_image(Path(output_path), img_path)
            save_labels(
                output_path,
                img_path,
                label_list,
                image_height,
                image_width,
            )
    else:
        bodyparts = list(dict.fromkeys(df.columns.get_level_values(1)))

        for ind, imname in enumerate(df.index):
            img_resolved = _resolve_row_image(imname)
            if img_resolved is None:
                continue
            img_path = str(img_resolved)
            image = cv2.imread(img_path)
            if image is None:
                logger.warning("Failed to read image: %s", img_path)
                continue
            if len(image.shape) >= 2:
                ny, nx = image.shape[:2]
            else:
                logger.warning(
                    "Unexpected image shape for %s: %s", img_path, image.shape
                )
                continue
            image_height = ny
            image_width = nx
            row = df.iloc[ind]
            label_list = []

            for b in bodyparts:
                if (scorer, b, "x") not in df.columns or (
                    scorer,
                    b,
                    "y",
                ) not in df.columns:
                    continue
                x = row[(scorer, b, "x")]
                y = row[(scorer, b, "y")]
                if np.isfinite(x) and np.isfinite(y):
                    s = Shape(label=f"{b}", shape_type="point", flags={})
                    s.addPoint((float(x), float(y)))
                    label_list.append(s)
            output_path = str(img_resolved.with_suffix(".json"))
            _guard_not_overwriting_image(Path(output_path), img_path)
            save_labels(
                output_path,
                img_path,
                label_list,
                image_height,
                image_width,
            )


def get_shapes(points, label_name, scale_factor=224 / 512):
    """
    Convert 2d points with label name to polygon shapes
    """
    shape = Shape(label=label_name, shape_type="polygon", flags={})
    pts_arr = np.asarray(points, dtype=np.float64)
    if pts_arr.ndim != 2 or pts_arr.shape[1] < 2:
        return shape
    scaled = pts_arr[:, :2] * float(scale_factor)
    for x, y in scaled:
        if math.isfinite(float(x)) and math.isfinite(float(y)) and x > 0 and y > 0:
            shape.addPoint((int(y), int(x)))
    return shape


def calc_pck(gt_keypoints, est_keypoints, threshold=0.3):
    """The PCK (Percentage of Correct Keypoints) metric is a common evaluation metric
    used to assess the accuracy of pose estimation algorithms.
    It measures the percentage of keypoints (joints) whose projection error is
    less than a certain threshold (default 0.3).
    The projection error is the Euclidean distance between
    the ground truth keypoint location and the estimated keypoint location in the image plane.

    Args:
        gt_keypoints (ndarray): ground truth keypoints (num_keypoints, 2)
        est_keypoints (ndarray): estimated keypoints
        threshold (float, optional): threshold. Defaults to 0.3.

    Returns:
        float: the PCK@threshold score
    """
    gt_arr = np.asarray(gt_keypoints, dtype=np.float64)
    est_arr = np.asarray(est_keypoints, dtype=np.float64)
    if gt_arr.shape != est_arr.shape:
        raise ValueError(
            f"gt_keypoints shape {gt_arr.shape} must match est_keypoints shape {est_arr.shape}."
        )
    if gt_arr.size == 0 or gt_arr.shape[0] == 0:
        return 0.0
    if gt_arr.ndim != 2:
        raise ValueError(f"Expected 2D keypoint arrays, got shape {gt_arr.shape}.")
    thr = float(threshold)
    if not math.isfinite(thr) or thr < 0.0:
        raise ValueError(
            f"threshold must be finite and non-negative, got {threshold!r}."
        )
    dists = np.linalg.norm(gt_arr - est_arr, axis=1)
    correct = np.isfinite(dists) & (dists < thr)
    return float(np.mean(correct))
