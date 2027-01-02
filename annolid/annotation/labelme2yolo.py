# How to use it?
# python annolid/main.py --labelme2yolo /path/to/labelme_json_folder/ --val_size 0.1 --test_size 0.1
# Refer to https://docs.ultralytics.com/datasets/pose/#dataset-yaml-format for more details.
import logging
import math
import os
import re
from pathlib import Path
import numpy as np
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union
from collections import OrderedDict
from annolid.annotation._labelme_yolo_helpers import (
    clamp_bounds_to_cxcywh,
    disambiguate_output_stem,
    polygon_shoelace_area,
    validate_yolo_dataset_name,
)
from annolid.utils.annotation_store import AnnotationStore, load_labelme_json
from annolid.annotation.pose_schema import PoseSchema
from annolid.annotation.keypoint_visibility import (
    KeypointVisibility,
    visibility_from_labelme_shape,
)
from annolid.annotation.negative_frames import (
    has_non_zone_shapes,
    is_negative_frame_payload,
)
from annolid.core.behavior.spec import DEFAULT_SCHEMA_FILENAME, load_behavior_spec
from annolid.datasets.labelme_collection import (
    normalize_split_name,
)
from annolid.utils.body_part_shapes import (
    extract_body_part_label,
    is_body_part_shape_payload,
)
from annolid.utils.zone_shapes import is_zone_shape_payload

from annolid.annotation.labelme2yolo_io import Labelme2YoloIOMixin
from annolid.annotation.labelme2yolo_pose import Labelme2YoloPoseMixin

logger = logging.getLogger(__name__)

_normalize_split_name = normalize_split_name


def point_list_to_numpy_array(point_list: List[str]) -> np.ndarray:
    """
    Given a list of points, this function extends the bounding box
    of the points and returns it as a NumPy array.

    Args:
    - point_list: A list of strings representing the points in (x,y) format.

    Returns:
    - A NumPy array of shape (8,) representing the extended bounding box of the points,
      in the order of [xmin, ymin, xmax, ymin, xmax, ymax, xmin, ymax].
    """
    # Extract the x and y coordinates from the list of points
    x_coords = [float(point) for point in point_list[::2]]
    y_coords = [float(point) for point in point_list[1::2]]

    # Find the minimum and maximum x and y coordinates
    xmin = min(x_coords)
    xmax = max(x_coords)
    ymin = min(y_coords)
    ymax = max(y_coords)

    # Return the extended bounding box as a NumPy array
    return np.array([xmin, ymin, xmax, ymin, xmax, ymax, xmin, ymax])


def find_bbox_from_shape(shape):
    """
    Calculate the bounding box coordinates (cx, cy, width, height) from the labelme shape.

    Args:
        shape (dict): Labelme shape dictionary containing the "points" list.

    Returns:
        tuple: A tuple containing the center coordinates (cx, cy) and the width and height of the bounding box.

    Example:
        shape = {
            "label": "rat",
            "points": [
                [523.4615384615385, 196.15384615384613],
                [515.7692307692307, 217.69230769230768],
                ...
            ],
            "group_id": null,
            "shape_type": "polygon",
            "flags": {}
        }

        cx, cy, width, height = find_bbox_from_shape(shape)
    """
    points = shape["points"]
    shape_type = str(shape.get("shape_type") or "polygon").strip().lower()
    if shape_type == "circle" and len(points) >= 2:
        cx = float(points[0][0])
        cy = float(points[0][1])
        radius = math.hypot(float(points[1][0]) - cx, float(points[1][1]) - cy)
        return cx, cy, 2.0 * radius, 2.0 * radius

    # Extract x and y coordinates separately
    x_coords = [point[0] for point in points]
    y_coords = [point[1] for point in points]

    # Calculate minimum and maximum x and y values
    min_x = min(x_coords)
    max_x = max(x_coords)
    min_y = min(y_coords)
    max_y = max(y_coords)

    # Calculate center coordinates (cx, cy)
    cx = (min_x + max_x) / 2
    cy = (min_y + max_y) / 2

    # Calculate width and height
    width = abs(max_x - min_x)
    height = abs(max_y - min_y)

    return cx, cy, width, height


class Labelme2YOLO(Labelme2YoloPoseMixin, Labelme2YoloIOMixin):
    """Class that converts Labelme JSON files to YOLO format.

    Args:
        json_dir (str): The directory that contains the Labelme JSON files.

    Attributes:
        json_file_dir (str): The directory that contains the Labelme JSON files.
        label_to_id_dict (collections.OrderedDict): A dictionary that maps label names to label IDs.

    """

    def __init__(
        self,
        json_dir,
        yolo_dataset_name="YOLO_dataset",
        include_visibility=False,
        pose_schema_path: Optional[str] = None,
        recursive: bool = True,
        export_level: str = "instances",
        output_dir: Optional[Union[str, Path]] = None,
        to_seg: bool = True,
        **_ignored_kwargs,
    ):
        level = str(export_level or "instances").strip().lower()
        if level not in {"instances", "parts", "both"}:
            raise ValueError(
                f"Unsupported export_level={export_level!r}. "
                "Expected 'instances', 'parts', or 'both'."
            )
        self.export_level = level
        self.to_seg = bool(to_seg)
        self.json_file_dir = json_dir
        self.output_dir: Optional[Path] = (
            Path(output_dir).expanduser().resolve() if output_dir else None
        )
        self.recursive = bool(recursive)
        self.yolo_dataset_name = validate_yolo_dataset_name(yolo_dataset_name)
        labels, keypoints = self._scan_labels_and_keypoints(
            self.json_file_dir,
            export_level=self.export_level,
            recursive=self.recursive,
            yolo_dataset_name=self.yolo_dataset_name,
        )
        self.label_to_id_dict = OrderedDict(
            (label, label_id) for label_id, label in enumerate(labels)
        )
        self.annotation_type = "segmentation" if self.to_seg else "detection"
        # e.g. [17, 2] or [17, 3] if visibility is included
        self.kpt_shape = None
        self.include_visibility = include_visibility
        explicit_schema_requested = pose_schema_path is not None
        if pose_schema_path is None:
            base = Path(self.json_file_dir).expanduser()
            for name in ("pose_schema.json", "pose_schema.yaml", "pose_schema.yml"):
                candidate = base / name
                if candidate.exists():
                    pose_schema_path = str(candidate)
                    break

        self.pose_schema_path = pose_schema_path
        self.pose_schema: Optional[PoseSchema] = None
        if pose_schema_path:
            try:
                self.pose_schema = PoseSchema.load(pose_schema_path)
                self.pose_schema.normalize_prefixed_keypoints()
            except Exception as exc:
                if explicit_schema_requested:
                    logger.warning(
                        "Failed loading explicit pose_schema_path=%s: %s",
                        pose_schema_path,
                        exc,
                    )
                self.pose_schema = None

        if self.pose_schema is None:
            try:
                project_path = (
                    Path(self.json_file_dir).expanduser() / DEFAULT_SCHEMA_FILENAME
                )
                if project_path.exists():
                    project_schema, _ = load_behavior_spec(path=project_path)
                    embedded = getattr(project_schema, "pose_schema", None)
                    if isinstance(embedded, dict) and embedded:
                        self.pose_schema = PoseSchema.from_dict(embedded)
                        self.pose_schema.normalize_prefixed_keypoints()
            except Exception:
                self.pose_schema = None

        if self.pose_schema and getattr(self.pose_schema, "instances", None):
            # When LabelMe point labels are prefixed with instance names
            # (e.g. "intruder_nose"), keep the canonical YOLO keypoint list as the
            # base names ("nose") and rely on per-object grouping for instances.
            normalized_keypoints: List[str] = []
            seen: Set[str] = set()
            for kp in keypoints:
                try:
                    _, base = self.pose_schema.strip_instance_prefix(kp)
                except Exception:
                    base = str(kp or "").strip()
                base = self._clean_label(base)
                if base and base not in seen:
                    seen.add(base)
                    normalized_keypoints.append(base)
            keypoints = normalized_keypoints

        if self.pose_schema and self.pose_schema.keypoints:
            # YOLO pose datasets use a single canonical keypoint list shared across all classes.
            # Even when the pose schema represents multiple "instances" (e.g. multi-animal),
            # keypoints remain the base names (nose/left_ear/...) and instance assignment is
            # handled per-object via grouping.
            schema_keypoints = list(self.pose_schema.keypoints)
            merged = list(schema_keypoints)
            for kp in keypoints:
                if kp not in merged:
                    merged.append(kp)
            self.keypoint_labels_order = merged
        else:
            self.keypoint_labels_order = list(keypoints)
        if self.keypoint_labels_order:
            dims = 3 if self.include_visibility else 2
            self.kpt_shape = [len(self.keypoint_labels_order), dims]

    def convert(
        self,
        val_size,
        test_size,
        *,
        seed: int = 0,
        group_by_source: bool = False,
        stop_event: Any = None,
    ):
        """
        Converts a set of JSON files in Labelme format to YOLO format. Splits the dataset
        into train, validation and test sets, and saves the resulting files in the appropriate
        directories.
        """
        if stop_event is not None and stop_event.is_set():
            return
        items = self._discover_items(require_image=True)
        root = Path(self.json_file_dir).expanduser().resolve()
        existing_stems_lower = {item.output_stem.lower() for item in items}
        disk_image_paths: Set[Path] = set()
        disk_frames_by_key: Dict[Tuple[Path, str], Set[int]] = {}
        frame_suffix_re = re.compile(r"^(.*?)(?:[_-]?(?:frame[_-]?)?)(\d+)$", re.I)
        for item in items:
            if item.image_path is not None:
                try:
                    disk_image_paths.add(item.image_path.expanduser().resolve())
                except OSError:
                    logger.debug(
                        "Could not resolve disk image path %s",
                        item.image_path,
                        exc_info=True,
                    )
            m_f = frame_suffix_re.match(item.json_path.stem)
            if m_f:
                raw_prefix = m_f.group(1).rstrip("_- ")
                frame_num = int(m_f.group(2))
                parent_res = item.json_path.parent.resolve()
                disk_frames_by_key.setdefault(
                    (parent_res, raw_prefix.lower()), set()
                ).add(frame_num)
                if not raw_prefix:
                    disk_frames_by_key.setdefault(
                        (parent_res, item.json_path.parent.name.lower()), set()
                    ).add(frame_num)

        suffix_len = len(AnnotationStore.STORE_SUFFIX)
        for store_path in self._iter_annotation_store_paths():
            if stop_event is not None and stop_event.is_set():
                return
            store_dir = store_path.parent.resolve()
            prefix = store_path.name[:-suffix_len] or store_dir.name
            norm_prefix = prefix.rstrip("_- ").lower()
            disk_frames = (
                disk_frames_by_key.get((store_dir, norm_prefix), set())
                | disk_frames_by_key.get((store_dir, store_dir.name.lower()), set())
                | disk_frames_by_key.get((store_dir, ""), set())
            )
            try:
                store_records = AnnotationStore(store_path).iter_records()
            except Exception as exc:
                logger.warning(
                    "Skipping unreadable AnnotationStore %s during YOLO conversion: %s",
                    store_path,
                    exc,
                )
                continue
            for fno in sorted(store_records.keys()):
                try:
                    frame_num = int(fno)
                except (TypeError, ValueError):
                    continue
                if frame_num in disk_frames:
                    continue
                raw_rec = store_records[fno]
                if not isinstance(raw_rec, dict) or "shapes" not in raw_rec:
                    continue
                from annolid.utils.annotation_store_codec import (
                    _record_to_labelme_payload,
                )

                rec = _record_to_labelme_payload(raw_rec)
                synthetic_json = store_dir / f"{prefix}_{frame_num:09d}.json"
                image_path = self._resolve_image_path(rec, json_path=synthetic_json)
                if not image_path and not rec.get("imageData"):
                    continue
                if image_path is not None:
                    try:
                        img_res = image_path.expanduser().resolve()
                    except OSError:
                        img_res = image_path
                    if img_res in disk_image_paths:
                        continue
                    disk_image_paths.add(img_res)
                try:
                    rel = synthetic_json.relative_to(root)
                except Exception:
                    rel = Path(synthetic_json.name)
                base_stem = self._safe_output_stem(rel)
                stem = disambiguate_output_stem(
                    base_stem, rel.as_posix(), existing_stems_lower
                )
                preset_split = None
                for part in reversed(rel.parts[:-1]):
                    split_name = _normalize_split_name(part)
                    if split_name:
                        preset_split = split_name
                        break
                items.append(
                    Labelme2YOLO._LabelmeItem(
                        json_path=synthetic_json,
                        image_path=image_path,
                        output_stem=stem,
                        preset_split=preset_split,
                        payload=rec,
                    )
                )

        if not items:
            return

        # If dataset already has split-like directories (e.g. train*, val*, test*),
        # always respect them and ignore val_size/test_size.
        preset = [
            item for item in items if item.preset_split in ("train", "val", "test")
        ]
        if preset:
            train_items = [i for i in items if i.preset_split == "train"]
            val_items = [i for i in items if i.preset_split == "val"]
            test_items = [i for i in items if i.preset_split == "test"]
            train_items.extend(
                i for i in items if i.preset_split not in ("train", "val", "test")
            )
            # Ensure train split is non-empty when possible.
            if not train_items:
                if val_items:
                    train_items.append(val_items.pop())
                elif test_items:
                    train_items.append(test_items.pop())
        else:
            train_items, val_items, test_items = self.split_jsons(
                [],
                items,
                val_size,
                test_size,
                seed=int(seed),
                group_by_source=bool(group_by_source),
            )

        # Finalize canonical keypoint order and class mapping across ALL inputs
        # before writing any .txt label files so every split shares identical kpt_shape.
        if self.export_level == "instances":
            for item in train_items + val_items + test_items:
                if stop_event is not None and stop_event.is_set():
                    return
                payload = (
                    item.payload
                    if isinstance(item.payload, dict)
                    else load_labelme_json(str(item.json_path))
                )
                if not isinstance(payload, dict):
                    continue
                if is_negative_frame_payload(payload) and not has_non_zone_shapes(
                    payload
                ):
                    continue
                shapes = payload.get("shapes") or []
                if not isinstance(shapes, list):
                    continue
                if not any(
                    isinstance(s, dict)
                    and not is_zone_shape_payload(s)
                    and (s.get("shape_type") or "polygon").lower() == "point"
                    for s in shapes
                ):
                    continue
                img_h = payload.get("imageHeight")
                img_w = payload.get("imageWidth")
                hw = (
                    (int(img_h), int(img_w))
                    if isinstance(img_h, (int, float))
                    and isinstance(img_w, (int, float))
                    and int(img_h) > 0
                    and int(img_w) > 0
                    else None
                )
                default_lbl = self._default_instance_label(item.json_path, payload)
                pre_pose = self._collect_pose_instances(
                    shapes, default_instance_label=default_lbl, image_hw=hw
                )
                if pre_pose:
                    self.annotation_type = "pose"
                    for inst_lbl, inst_data in pre_pose.items():
                        self._update_keypoint_order(inst_data["keypoints"].keys())
                        cls_lbl = inst_data.get("class_label") or inst_lbl
                        if cls_lbl and cls_lbl not in self.label_to_id_dict:
                            self.label_to_id_dict[cls_lbl] = (
                                max(self.label_to_id_dict.values(), default=-1) + 1
                            )

        # Create the train and validation directories if they don't exist already
        self.create_yolo_dataset_dirs()

        # Convert labelme object to yolo format object, and save them to files
        # Also get image from labelme json file and save them under images folder
        for target_dir, split_items in zip(
            ("train/", "val/", "test/"),
            (train_items, val_items, test_items),
        ):
            for item in split_items:
                if stop_event is not None and stop_event.is_set():
                    return
                self.json_to_text(target_dir, item)

        # Save the dataset configuration file
        self.save_data_yaml()

    def get_yolo_objects(self, json_path: Union[str, Path], json_data, img_path):
        """Return a list of YOLO formatted objects from a JSON annotation file and image."""
        raw_h = json_data.get("imageHeight")
        raw_w = json_data.get("imageWidth")
        try:
            image_height = int(float(raw_h)) if raw_h is not None else 0
            image_width = int(float(raw_w)) if raw_w is not None else 0
        except (TypeError, ValueError):
            image_height, image_width = 0, 0
        if (image_height <= 0 or image_width <= 0) and img_path:
            try:
                from annolid.datasets._utils import probe_image_size

                image_width, image_height = probe_image_size(img_path)
            except (OSError, ValueError) as exc:
                logger.debug("Could not inspect image size for %s: %s", img_path, exc)
        if image_height <= 0 or image_width <= 0:
            return []
        shapes = json_data.get("shapes") or []
        if is_negative_frame_payload(json_data) and not has_non_zone_shapes(json_data):
            return []

        json_path = Path(json_path)
        if not json_path.is_absolute():
            json_path = Path(self.json_file_dir) / json_path
        default_label = self._default_instance_label(json_path, json_data)

        pose_instances = (
            self._collect_pose_instances(
                shapes,
                default_instance_label=default_label,
                image_hw=(int(image_height), int(image_width))
                if image_height and image_width
                else None,
            )
            if self.export_level == "instances"
            else {}
        )
        if pose_instances and self.export_level == "instances":
            self.annotation_type = "pose"
            for data in pose_instances.values():
                self._update_keypoint_order(data["keypoints"].keys())

            yolo_objects = []
            for instance_label, data in pose_instances.items():
                class_label = data.get("class_label") or instance_label
                if class_label and class_label not in self.label_to_id_dict:
                    self.label_to_id_dict[class_label] = (
                        max(self.label_to_id_dict.values(), default=-1) + 1
                    )
                label_id = self.label_to_id_dict.get(class_label or default_label, 0)
                bounds = data.get("bounds")
                if bounds is None:
                    # Skip degenerate instances that have neither a region nor any visible keypoint.
                    continue
                bbox = self._bounds_to_cxcywh(bounds, image_width, image_height)
                if bbox[2] <= 0.0 or bbox[3] <= 0.0:
                    continue
                keypoint_values: List[float] = []
                for kp_label in self.keypoint_labels_order:
                    kp = data["keypoints"].get(kp_label)
                    if kp:
                        visibility = kp.get("visibility")
                        if visibility is None:
                            visibility = 2 if kp.get("visible", True) else 1
                        if int(visibility) == int(KeypointVisibility.MISSING):
                            if self.include_visibility:
                                keypoint_values.extend([0.0, 0.0, 0])
                            else:
                                keypoint_values.extend([0.0, 0.0])
                            continue
                        x = (
                            min(max(float(kp["x"]) / float(image_width), 0.0), 1.0)
                            if image_width
                            else 0.0
                        )
                        y = (
                            min(max(float(kp["y"]) / float(image_height), 0.0), 1.0)
                            if image_height
                            else 0.0
                        )
                        if self.include_visibility:
                            keypoint_values.extend([x, y, int(visibility)])
                        else:
                            keypoint_values.extend([x, y])
                    else:
                        if self.include_visibility:
                            keypoint_values.extend([0.0, 0.0, 0])
                        else:
                            keypoint_values.extend([0.0, 0.0])
                yolo_objects.append((label_id, bbox + keypoint_values))
            return yolo_objects

        # In pose datasets (kpt_shape configured), never emit variable-length
        # segmentation polygon rows into pose .txt files on frames lacking keypoints.
        if (
            self.annotation_type == "pose"
            and self.export_level == "instances"
            and self.keypoint_labels_order
        ):
            return []

        target_fmt = "polygon" if bool(getattr(self, "to_seg", True)) else "bbox"
        yolo_objects = []

        def _append_valid_yolo_obj(obj: Tuple[int, List[float]]) -> None:
            _cls_id, coords = obj
            if not coords:
                return
            if target_fmt == "bbox":
                if len(coords) < 4 or coords[2] <= 0.0 or coords[3] <= 0.0:
                    return
            else:
                if len(coords) < 6:
                    return
                pts_norm = [
                    (float(coords[i]), float(coords[i + 1]))
                    for i in range(0, len(coords) - 1, 2)
                ]
                if len({(round(x, 6), round(y, 6)) for x, y in pts_norm}) < 3:
                    return
                if polygon_shoelace_area(pts_norm) <= 1e-9:
                    return
            yolo_objects.append(obj)

        for shape in shapes:
            if not isinstance(shape, dict) or is_zone_shape_payload(shape):
                continue
            shape_type = (shape.get("shape_type") or "polygon").lower()
            if shape_type in {"point", "line", "linestrip"}:
                continue
            is_part = is_body_part_shape_payload(shape)
            if self.export_level == "instances" and is_part:
                continue
            if self.export_level == "parts" and not is_part:
                continue
            raw_lbl = (
                self._clean_label(extract_body_part_label(shape) or shape.get("label"))
                if is_part
                else self._clean_label(shape.get("label"))
            )
            if (
                not raw_lbl
                or raw_lbl.lower() in {"__ignore__", "_background_"}
                or (self.label_to_id_dict and raw_lbl not in self.label_to_id_dict)
            ):
                continue
            if shape_type == "circle":
                raw_pts = shape.get("points") or []
                if (
                    not isinstance(raw_pts, list)
                    or len(raw_pts) < 2
                    or not isinstance(raw_pts[0], (list, tuple))
                    or not isinstance(raw_pts[1], (list, tuple))
                    or len(raw_pts[0]) < 2
                    or len(raw_pts[1]) < 2
                ):
                    continue
                cx = float(raw_pts[0][0])
                cy = float(raw_pts[0][1])
                radius = math.hypot(
                    float(raw_pts[1][0]) - cx, float(raw_pts[1][1]) - cy
                )
                if not math.isfinite(radius) or radius <= 0.0:
                    continue
                if target_fmt == "bbox":
                    _append_valid_yolo_obj(
                        self.circle_shape_to_yolo(shape, image_height, image_width)
                    )
                    continue
                num_vertices = 32
                poly_pts = [
                    [
                        min(
                            max(
                                cx
                                + radius * math.cos(2.0 * math.pi * idx / num_vertices),
                                0.0,
                            ),
                            float(image_width),
                        ),
                        min(
                            max(
                                cy
                                + radius * math.sin(2.0 * math.pi * idx / num_vertices),
                                0.0,
                            ),
                            float(image_height),
                        ),
                    ]
                    for idx in range(num_vertices)
                ]
                poly_shape = dict(shape)
                poly_shape["shape_type"] = "polygon"
                poly_shape["points"] = poly_pts
                _append_valid_yolo_obj(
                    self.scale_points(
                        poly_shape,
                        image_height,
                        image_width,
                        output_fromat=target_fmt,
                    )
                )
            elif shape_type == "mask":
                if shape.get("mask") is None:
                    continue
                from annolid.annotation.masks import mask_to_polygons
                from annolid.utils.annotation_compat import shape_to_mask

                mask_arr = shape_to_mask(
                    (image_height, image_width),
                    shape.get("points") or [],
                    shape_type="mask",
                    mask=shape.get("mask"),
                )
                polys, _ = mask_to_polygons(mask_arr)
                if not polys:
                    continue

                def _flat_poly_area(flat_coords: Sequence[float]) -> float:
                    if len(flat_coords) < 6:
                        return 0.0
                    xs = flat_coords[0::2]
                    ys = flat_coords[1::2]
                    n_v = min(len(xs), len(ys))
                    area2 = 0.0
                    for idx_v in range(n_v):
                        nxt = (idx_v + 1) % n_v
                        area2 += float(xs[idx_v]) * float(ys[nxt]) - float(
                            xs[nxt]
                        ) * float(ys[idx_v])
                    return abs(area2) * 0.5

                largest = max(polys, key=_flat_poly_area)
                poly_pts = [
                    [float(largest[i]), float(largest[i + 1])]
                    for i in range(0, len(largest) - 1, 2)
                ]
                if len(poly_pts) < 3:
                    continue
                poly_shape = dict(shape)
                poly_shape["shape_type"] = "polygon"
                poly_shape["points"] = poly_pts
                _append_valid_yolo_obj(
                    self.scale_points(
                        poly_shape,
                        image_height,
                        image_width,
                        output_fromat=target_fmt,
                    )
                )
            else:
                raw_pts = shape.get("points") or []
                finite_pts: List[Tuple[float, float]] = []
                for pt in raw_pts:
                    if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                        continue
                    try:
                        px, py = float(pt[0]), float(pt[1])
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(px) and math.isfinite(py):
                        finite_pts.append((px, py))
                if shape_type == "rectangle":
                    if len(finite_pts) < 2:
                        continue
                    xs = [p[0] for p in finite_pts]
                    ys = [p[1] for p in finite_pts]
                    if (max(xs) - min(xs)) <= 0.0 or (max(ys) - min(ys)) <= 0.0:
                        continue
                else:
                    uniq = {(round(p[0], 6), round(p[1], 6)) for p in finite_pts}
                    if len(finite_pts) < 3 or len(uniq) < 3:
                        continue
                    if polygon_shoelace_area(finite_pts) <= 1e-6:
                        continue
                clean_shape = dict(shape)
                clean_shape["points"] = [[p[0], p[1]] for p in finite_pts]
                yolo_obj = self.scale_points(
                    clean_shape,
                    image_height,
                    image_width,
                    output_fromat=target_fmt,
                )
                _append_valid_yolo_obj(yolo_obj)
        return yolo_objects

    def json_to_text(self, target_dir, json_name):
        """
        Converts a single JSON file to YOLO label format text file.
        """
        if isinstance(json_name, Labelme2YOLO._LabelmeItem):
            item = json_name
            json_path = str(item.json_path)
            json_data = (
                item.payload
                if isinstance(item.payload, dict)
                else load_labelme_json(json_path)
            )
            output_stem = item.output_stem
            img_src = item.image_path or self._resolve_image_path(
                json_data, json_path=item.json_path
            )
        else:
            output_stem = Path(str(json_name)).stem
            json_path = os.path.join(self.json_file_dir, str(json_name))
            json_data = load_labelme_json(json_path)
            img_src = self._resolve_image_path(json_data, json_path=Path(json_path))

        img_path = self.save_or_copy_image(
            json_data,
            output_stem,
            self.image_folder,
            target_dir,
            json_path=json_path,
            source_image_path=str(img_src) if img_src else None,
        )
        if not img_path or not os.path.exists(img_path):
            logger.debug(
                "Skipping YOLO label write for %s because image could not be materialized",
                json_path,
            )
            return

        yolo_objects = self.get_yolo_objects(Path(json_path), json_data, img_path)
        self.save_yolo_txt_label_file(
            output_stem, self.label_folder, target_dir, yolo_objects
        )

    def scale_points(
        self,
        labelme_shape: dict,
        image_height: int,
        image_width: int,
        output_fromat: str = "polygon",
        include_visibility: bool = None,
        *,
        output_format: Optional[str] = None,
    ):
        """
        Returns the label_id and clamped scaled points of the given shape object in YOLO format.
        """
        eff_format = output_format if output_format is not None else output_fromat
        if include_visibility is None:
            include_visibility = self.include_visibility

        point_list = labelme_shape["points"]
        lookup_label = (
            self._clean_label(
                extract_body_part_label(labelme_shape) or labelme_shape.get("label")
            )
            if is_body_part_shape_payload(labelme_shape)
            else self._clean_label(labelme_shape.get("label"))
        )
        try:
            label_id = self.label_to_id_dict[lookup_label]
        except KeyError:
            label_id = 0

        if eff_format in ("bbox", "pose"):
            xs = [float(p[0]) for p in point_list]
            ys = [float(p[1]) for p in point_list]
            scaled_cxcywh = clamp_bounds_to_cxcywh(
                (min(xs), min(ys), max(xs), max(ys)),
                image_width,
                image_height,
                pad_zero_extent=False,
            )
            if eff_format == "bbox":
                return label_id, scaled_cxcywh
            scaled_points: List[float] = []
            vis = visibility_from_labelme_shape(labelme_shape)
            visibility = (
                int(vis) if vis is not None else int(KeypointVisibility.VISIBLE)
            )
            for point in point_list:
                x = min(max(float(point[0]) / float(image_width), 0.0), 1.0)
                y = min(max(float(point[1]) / float(image_height), 0.0), 1.0)
                if include_visibility:
                    scaled_points.extend([x, y, visibility])
                else:
                    scaled_points.extend([x, y])
            return label_id, scaled_cxcywh + scaled_points

        points = np.zeros(2 * len(point_list), dtype=np.float64)
        points[::2] = [
            min(max(float(point[0]) / float(image_width), 0.0), 1.0)
            for point in point_list
        ]
        points[1::2] = [
            min(max(float(point[1]) / float(image_height), 0.0), 1.0)
            for point in point_list
        ]
        if len(points) == 4:
            points = point_list_to_numpy_array(points)
        return label_id, points.tolist()

    def circle_shape_to_yolo(self, labelme_shape, image_height, image_width):
        """Return ``(label_id, [cx, cy, w, h])`` clamped to ``[0, 1]`` for a circle shape."""
        cx, cy = (
            float(labelme_shape["points"][0][0]),
            float(labelme_shape["points"][0][1]),
        )
        radius = math.hypot(
            cx - float(labelme_shape["points"][1][0]),
            cy - float(labelme_shape["points"][1][1]),
        )
        cx_n, cy_n, w_n, h_n = clamp_bounds_to_cxcywh(
            (cx - radius, cy - radius, cx + radius, cy + radius),
            image_width,
            image_height,
            pad_zero_extent=False,
        )
        yolo_cx = round(float(cx_n), 6)
        yolo_cy = round(float(cy_n), 6)
        yolo_w = round(float(w_n), 6)
        yolo_h = round(float(h_n), 6)

        cleaned_label = self._clean_label(labelme_shape.get("label"))
        label_id = self.label_to_id_dict.get(
            cleaned_label, self.label_to_id_dict.get(labelme_shape["label"], 0)
        )
        return label_id, [yolo_cx, yolo_cy, yolo_w, yolo_h]


__all__ = [
    "Labelme2YOLO",
    "Labelme2YoloIOMixin",
    "Labelme2YoloPoseMixin",
    "find_bbox_from_shape",
    "point_list_to_numpy_array",
]
