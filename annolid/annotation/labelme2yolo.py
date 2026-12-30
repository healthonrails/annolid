# How to use it?
# python annolid/main.py --labelme2yolo /path/to/labelme_json_folder/ --val_size 0.1 --test_size 0.1
# Refer to https://docs.ultralytics.com/datasets/pose/#dataset-yaml-format for more details.
import hashlib
import logging
import math
import os
import re
from pathlib import Path
import numpy as np
import PIL.Image
import shutil
import yaml
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union
from collections import OrderedDict, defaultdict
from annolid.utils.annotation_compat import img_b64_to_arr
from annolid.annotation._labelme_yolo_helpers import (
    clamp_bounds_to_cxcywh,
    disambiguate_output_stem,
    polygon_shoelace_area,
    split_sequence_deterministic,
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
from annolid.tracking.overlap_assignment import (
    OverlappingPointCandidate,
    build_local_polygon_raster,
    resolve_overlapping_point_instances,
)
from annolid.datasets.labelme_collection import (
    is_non_labelme_json,
    normalize_split_name,
)
from annolid.utils.atomic_io import atomic_write_text
from annolid.utils.body_part_shapes import (
    extract_body_part_label,
    is_body_part_shape_payload,
)
from annolid.utils.zone_shapes import is_zone_shape_payload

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


class Labelme2YOLO:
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

    def _dataset_output_dir(self) -> Path:
        if self.output_dir is not None:
            return self.output_dir
        return Path(self.json_file_dir) / self.yolo_dataset_name

    def create_yolo_dataset_dirs(self):
        """
        Create necessary directories for YOLO dataset and delete
        any existing directories with the same name.

        Args:
            None

        Returns:
            None
        """

        dataset_root = self._dataset_output_dir()
        source_root = Path(self.json_file_dir).expanduser().resolve()
        resolved_dataset_root = dataset_root.expanduser().resolve()
        if resolved_dataset_root == source_root or source_root.is_relative_to(
            resolved_dataset_root
        ):
            raise ValueError(
                f"Refusing to create YOLO dataset at {resolved_dataset_root}: "
                f"cannot be the same as or a parent of source directory {source_root}."
            )
        dataset_root.mkdir(parents=True, exist_ok=True)
        # Define label and image directory paths
        self.label_folder = os.path.join(str(dataset_root), "labels/")
        self.image_folder = os.path.join(str(dataset_root), "images/")

        # Define YOLO paths for train, validation, and test directories for both images and labels
        yolo_paths = [
            os.path.join(self.label_folder, "train"),
            os.path.join(self.label_folder, "val"),
            os.path.join(self.label_folder, "test"),
            os.path.join(self.image_folder, "train"),
            os.path.join(self.image_folder, "val"),
            os.path.join(self.image_folder, "test"),
        ]

        # Remove any stale data.yaml so 0-item or cancelled runs never appear valid.
        stale_yaml = dataset_root / "data.yaml"
        if stale_yaml.is_file():
            try:
                stale_yaml.unlink()
            except OSError:
                logger.debug("Could not unlink stale %s", stale_yaml, exc_info=True)

        # Delete existing directories and create new ones
        for yolo_path in yolo_paths:
            if os.path.exists(yolo_path):
                shutil.rmtree(yolo_path)
            os.makedirs(yolo_path)

    def split_jsons(
        self,
        folders,
        json_names,
        val_size,
        test_size,
        *,
        seed: int = 0,
        group_by_source: bool = False,
    ):
        """Splits json files into training, validation, and test sets deterministically."""
        if (
            len(folders) > 0
            and "train" in folders
            and "val" in folders
            and "test" in folders
        ):
            train_folder = os.path.join(self.json_file_dir, "train/")
            train_jsons = [
                train_name + ".json"
                for train_name in sorted(os.listdir(train_folder))
                if os.path.isdir(os.path.join(train_folder, train_name))
            ]

            val_folder = os.path.join(self.json_file_dir, "val/")
            val_jsons = [
                val_name + ".json"
                for val_name in sorted(os.listdir(val_folder))
                if os.path.isdir(os.path.join(val_folder, val_name))
            ]

            test_folder = os.path.join(self.json_file_dir, "test/")
            test_jsons = [
                test_name + ".json"
                for test_name in sorted(os.listdir(test_folder))
                if os.path.isdir(os.path.join(test_folder, test_name))
            ]

            return train_jsons, val_jsons, test_jsons

        root_path = (
            Path(self.json_file_dir).expanduser() if self.json_file_dir else None
        )
        return split_sequence_deterministic(
            json_names,
            val_size=float(val_size or 0.0),
            test_size=float(test_size or 0.0),
            seed=int(seed),
            group_by_source=bool(group_by_source),
            root=root_path,
        )

    @dataclass(frozen=True)
    class _LabelmeItem:
        json_path: Path
        image_path: Optional[Path]
        output_stem: str
        preset_split: Optional[str] = None  # train/val/test or None
        payload: Optional[Dict[str, object]] = field(
            default=None, compare=False, repr=False
        )

    @staticmethod
    def _safe_output_stem(relative_path: Path) -> str:
        raw = relative_path.as_posix()
        if raw.lower().endswith(".json"):
            raw = raw[:-5]
        raw = raw.strip().strip("/")
        if not raw:
            raw = "item"
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw.replace("/", "__"))
        if len(safe) <= 200:
            return safe
        digest = hashlib.sha1(raw.encode("utf-8"), usedforsecurity=False).hexdigest()[
            :10
        ]
        return f"{safe[:180]}_{digest}"

    @staticmethod
    def _resolve_image_path(
        json_data: Dict[str, object], *, json_path: Path
    ) -> Optional[Path]:
        from annolid.datasets.labelme_collection import resolve_image_path

        return resolve_image_path(json_path, payload=json_data)

    def _iter_labelme_json_paths(self) -> Iterable[Path]:
        root = Path(self.json_file_dir).expanduser()
        if not root.exists():
            return []
        ignore_prefixes = {
            self.yolo_dataset_name,
            "YOLO_dataset",
            "YOLO_pose_vis",
            "annolid_logs",
            "logs",
        }

        def should_ignore(path: Path) -> bool:
            try:
                rel_parts = set(path.relative_to(root).parts)
            except Exception:
                rel_parts = set(path.parts)
            for name in ignore_prefixes:
                if name and name in rel_parts:
                    return True
            return False

        paths = root.rglob("*.json") if self.recursive else root.glob("*.json")
        return (
            p
            for p in sorted(paths)
            if p.is_file() and not should_ignore(p) and not is_non_labelme_json(p)
        )

    def _iter_annotation_store_paths(self) -> Iterable[Path]:
        root = Path(self.json_file_dir).expanduser()
        if not root.exists():
            return []
        ignore_prefixes = {
            self.yolo_dataset_name,
            "YOLO_dataset",
            "YOLO_pose_vis",
            "annolid_logs",
            "logs",
        }

        def should_ignore(path: Path) -> bool:
            try:
                rel_parts = set(path.relative_to(root).parts)
            except Exception:
                rel_parts = set(path.parts)
            for name in ignore_prefixes:
                if name and name in rel_parts:
                    return True
            return False

        paths = (
            root.rglob("*_annotations.ndjson")
            if self.recursive
            else root.glob("*_annotations.ndjson")
        )
        return (p for p in sorted(paths) if p.is_file() and not should_ignore(p))

    def _discover_items(self, *, require_image: bool = True) -> List["_LabelmeItem"]:
        root = Path(self.json_file_dir).expanduser().resolve()
        items: List[Labelme2YOLO._LabelmeItem] = []
        used_stems_lower: Set[str] = set()
        for json_path in self._iter_labelme_json_paths():
            try:
                data = load_labelme_json(json_path)
            except Exception:
                continue
            if not isinstance(data, dict):
                continue
            if "shapes" not in data:
                continue
            rel = None
            try:
                rel = json_path.resolve().relative_to(root)
            except Exception:
                rel = Path(json_path.name)
            base_stem = self._safe_output_stem(rel)
            output_stem = disambiguate_output_stem(
                base_stem, rel.as_posix(), used_stems_lower
            )
            image_path = self._resolve_image_path(data, json_path=json_path)
            if require_image and not image_path and not data.get("imageData"):
                continue

            preset_split = None
            for part in reversed(rel.parts[:-1]):
                split_name = _normalize_split_name(part)
                if split_name:
                    preset_split = split_name
                    break

            items.append(
                Labelme2YOLO._LabelmeItem(
                    json_path=json_path,
                    image_path=image_path,
                    output_stem=output_stem,
                    preset_split=preset_split,
                    payload=data,
                )
            )
        return items

    @staticmethod
    def _scan_labels_and_keypoints(
        json_dir: str,
        *,
        export_level: str = "instances",
        recursive: bool = True,
        yolo_dataset_name: str = "YOLO_dataset",
    ) -> Tuple[List[str], List[str]]:
        """Scan annotation directory to collect class and keypoint label order."""
        label_order: List[str] = []
        seen_labels: Set[str] = set()
        keypoint_order: List[str] = []
        seen_keypoints: Set[str] = set()

        if not os.path.isdir(json_dir):
            return label_order, keypoint_order

        root = Path(json_dir).expanduser()
        candidates = sorted(root.rglob("*.json") if recursive else root.glob("*.json"))
        # Match _iter_labelme_json_paths ignore set so source folders named YOLO_* are not skipped.
        ignore_names = {
            yolo_dataset_name,
            "YOLO_dataset",
            "YOLO_pose_vis",
            "annolid_logs",
            "logs",
        }

        def should_ignore(path: Path) -> bool:
            try:
                parts = set(path.relative_to(root).parts)
            except Exception:
                parts = set(path.parts)
            return any(name and name in parts for name in ignore_names)

        scanned_payloads: List[Tuple[Path, dict]] = []
        # Key disk JSON frame overrides by (parent_dir, stem_prefix, frame_num)
        # so multiple *_annotations.ndjson stores in the same directory do not shadow each other.
        disk_frames_by_key: Dict[Tuple[Path, str], Set[int]] = {}
        frame_suffix_re = re.compile(r"^(.*?)(?:[_-]?(?:frame[_-]?)?)(\d+)$", re.I)
        suffix_len = len(AnnotationStore.STORE_SUFFIX)

        for json_path in candidates:
            if (
                not json_path.is_file()
                or should_ignore(json_path)
                or is_non_labelme_json(json_path)
            ):
                continue
            try:
                data = load_labelme_json(str(json_path))
            except Exception:
                continue
            if not isinstance(data, dict) or "shapes" not in data:
                continue
            scanned_payloads.append((json_path, data))
            m_f = frame_suffix_re.match(json_path.stem)
            if m_f:
                raw_prefix = m_f.group(1).rstrip("_- ")
                frame_num = int(m_f.group(2))
                parent_res = json_path.parent.resolve()
                disk_frames_by_key.setdefault(
                    (parent_res, raw_prefix.lower()), set()
                ).add(frame_num)
                if not raw_prefix:
                    disk_frames_by_key.setdefault(
                        (parent_res, json_path.parent.name.lower()), set()
                    ).add(frame_num)

        # Also include AnnotationStore records not overridden by disk JSON files.
        store_candidates = sorted(
            root.rglob("*_annotations.ndjson")
            if recursive
            else root.glob("*_annotations.ndjson")
        )
        for store_path in store_candidates:
            if not store_path.is_file() or should_ignore(store_path):
                continue
            try:
                store = AnnotationStore(store_path)
                store_dir = store_path.parent.resolve()
                prefix = store_path.name[:-suffix_len] or store_dir.name
                norm_prefix = prefix.rstrip("_- ").lower()
                disk_frames = (
                    disk_frames_by_key.get((store_dir, norm_prefix), set())
                    | disk_frames_by_key.get((store_dir, store_dir.name.lower()), set())
                    | disk_frames_by_key.get((store_dir, ""), set())
                )
                for fno, rec in store.iter_records().items():
                    if int(fno) in disk_frames or not isinstance(rec, dict):
                        continue
                    if "shapes" not in rec:
                        continue
                    synthetic_json = store_dir / f"{prefix}_{int(fno):09d}.json"
                    scanned_payloads.append((synthetic_json, rec))
            except Exception:
                continue

        for json_path, data in scanned_payloads:
            shapes = data.get("shapes") or []
            if not has_non_zone_shapes(data):
                continue
            polygon_labels: Set[str] = set()
            default_label = Labelme2YOLO._default_instance_label(Path(json_path), data)
            saw_non_point = False

            for shape in shapes:
                if not isinstance(shape, dict) or is_zone_shape_payload(shape):
                    continue
                shape_type = (shape.get("shape_type") or "polygon").lower()
                if shape_type == "point":
                    continue
                is_part = is_body_part_shape_payload(shape)
                if export_level == "instances" and is_part:
                    continue
                if export_level == "parts" and not is_part:
                    continue
                saw_non_point = True
                if is_part:
                    part_lbl = Labelme2YOLO._clean_label(
                        extract_body_part_label(shape) or shape.get("label")
                    )
                    if part_lbl and part_lbl not in seen_labels:
                        seen_labels.add(part_lbl)
                        label_order.append(part_lbl)
                    continue
                instance_label = Labelme2YOLO._resolve_instance_label(
                    shape, polygon_labels, default_label=default_label
                )
                if instance_label:
                    polygon_labels.add(instance_label)
                class_label = (
                    Labelme2YOLO._clean_label(shape.get("label")) or instance_label
                )
                if class_label and class_label not in seen_labels:
                    seen_labels.add(class_label)
                    label_order.append(class_label)

            if export_level == "parts":
                continue

            candidate_labels = set(polygon_labels)
            if not candidate_labels and default_label:
                candidate_labels.add(default_label)
            if not candidate_labels and label_order:
                candidate_labels.update(label_order)
            for shape in shapes:
                if not isinstance(shape, dict) or is_zone_shape_payload(shape):
                    continue
                shape_type = (shape.get("shape_type") or "polygon").lower()
                if shape_type != "point":
                    continue
                instance_label = Labelme2YOLO._resolve_instance_label(
                    shape, candidate_labels, default_label=default_label
                )
                if instance_label:
                    candidate_labels.add(instance_label)
                # Only treat point-derived instance labels as classes when there are no
                # polygon/box shapes. For multi-animal pose with polygons, points should
                # not introduce new class labels.
                if (
                    (not saw_non_point)
                    and instance_label
                    and instance_label not in seen_labels
                ):
                    seen_labels.add(instance_label)
                    label_order.append(instance_label)
                keypoint_label = Labelme2YOLO._resolve_keypoint_label(
                    shape, instance_label or ""
                )
                if not keypoint_label:
                    keypoint_label = f"kp_{len(keypoint_order)}"
                if keypoint_label and keypoint_label not in seen_keypoints:
                    seen_keypoints.add(keypoint_label)
                    keypoint_order.append(keypoint_label)

            if (
                not polygon_labels
                and default_label
                and default_label not in seen_labels
            ):
                seen_labels.add(default_label)
                label_order.append(default_label)

        return label_order, keypoint_order

    @staticmethod
    def map_label_to_id(json_dir: str) -> OrderedDict:
        """
        Build a stable mapping of class labels to integer IDs.

        Parameters:
            json_dir (str): Directory containing Labelme JSON annotations.

        Returns:
            OrderedDict: Maps class label strings to zero-based IDs.
        """
        label_order, _ = Labelme2YOLO._scan_labels_and_keypoints(json_dir)
        return OrderedDict(
            (label, label_id) for label_id, label in enumerate(label_order)
        )

    @staticmethod
    def _clean_label(value: Optional[str]) -> str:
        """Normalize a label value to a trimmed string.

        LabelMe projects sometimes end up with accidental trailing separators in
        labels (e.g. `intruder_`). Strip common separators from the end while
        preserving internal underscores used by keypoint names (e.g. `tail_base`).
        """
        if value in (None, ""):
            return ""
        text = str(value).strip()
        if not text:
            return ""
        return text.rstrip("_-:|")

    @staticmethod
    def _default_instance_label(json_path: Path, payload: Dict[str, object]) -> str:
        """Determine a fallback instance label based on JSON metadata."""
        flags = payload.get("flags") if isinstance(payload.get("flags"), dict) else {}
        flag_label = Labelme2YOLO._clean_label(
            flags.get("instance_label") if flags else None
        )
        if flag_label:
            return flag_label

        meta_flags = payload.get("annolid_flags_meta")
        if isinstance(meta_flags, dict):
            meta_label = Labelme2YOLO._clean_label(meta_flags.get("instance_label"))
            if meta_label:
                return meta_label

        payload_label = Labelme2YOLO._clean_label(payload.get("instance_label"))
        if payload_label:
            return payload_label

        stem = json_path.stem
        if "_" in stem:
            prefix = Labelme2YOLO._clean_label(stem.split("_", 1)[0])
            if prefix:
                return prefix

        parent = json_path.parent.name
        parent_label = Labelme2YOLO._clean_label(parent)
        if parent_label:
            return parent_label

        return "object"

    @staticmethod
    def _resolve_instance_label(
        shape: Dict[str, object],
        candidate_labels: Optional[Set[str]] = None,
        default_label: Optional[str] = None,
    ) -> str:
        """Infer the instance label for a shape using flags and heuristics."""
        flags = shape.get("flags") or {}
        flag_label = Labelme2YOLO._clean_label(
            flags.get("instance_label") if isinstance(flags, dict) else None
        )
        if flag_label:
            return flag_label
        payload_label = Labelme2YOLO._clean_label(shape.get("instance_label"))
        if payload_label:
            return payload_label

        label = Labelme2YOLO._clean_label(shape.get("label"))
        shape_type = (shape.get("shape_type") or "polygon").lower()

        if shape_type == "point":
            candidates = candidate_labels or set()
            lower_label = label.lower()
            for candidate in sorted(candidates, key=len, reverse=True):
                if lower_label.startswith(candidate.lower()):
                    suffix = label[len(candidate) :]
                    if suffix == "" or suffix[0] in "_-:| ":
                        return candidate
            # Only treat delimiters as instance/keypoint separators when the instance
            # prefix is known. Underscores are common inside keypoint names (e.g.
            # tail_base, left_ear) and should not be split blindly.
            for delimiter in ("_", "-", ":", "|", " "):
                if delimiter not in label:
                    continue
                prefix = label.split(delimiter, 1)[0]
                if not prefix:
                    continue
                if delimiter != "_":
                    return prefix
                if any(prefix.lower() == cand.lower() for cand in candidates):
                    return prefix
                if default_label and prefix.lower() == default_label.lower():
                    return default_label
            if default_label:
                return default_label
            return label
        return label or (default_label or "")

    @staticmethod
    def _resolve_keypoint_label(shape: Dict[str, object], instance_label: str) -> str:
        """Determine the keypoint label, removing the instance prefix when possible."""
        flags = shape.get("flags") or {}
        if isinstance(flags, dict):
            display_label = Labelme2YOLO._clean_label(flags.get("display_label"))
            if display_label:
                return display_label
        payload_label = Labelme2YOLO._clean_label(shape.get("display_label"))
        if payload_label:
            return payload_label

        label = Labelme2YOLO._clean_label(shape.get("label"))
        if instance_label:
            inst_len = len(instance_label)
            if label.lower().startswith(instance_label.lower()) and inst_len < len(
                label
            ):
                suffix = label[inst_len:]
                # Only strip when the instance/keypoint boundary is explicit.
                if suffix and suffix[0] in "_-:| ":
                    suffix = suffix.lstrip("_-:| ")
                    if suffix:
                        return suffix
        return label

    @staticmethod
    def _derive_visibility(shape: Dict[str, object]) -> Optional[int]:
        """Resolve keypoint visibility from flags/description (YOLO v: 0/1/2)."""
        try:
            return visibility_from_labelme_shape(shape)
        except Exception:
            return None

    @staticmethod
    def _yaml_scalar(value: object) -> str:
        """Return a one-line YAML scalar for user-controlled labels and paths."""
        dumped = yaml.safe_dump(
            [str(value)],
            default_flow_style=True,
            sort_keys=False,
            allow_unicode=True,
        ).strip()
        if dumped.startswith("[") and dumped.endswith("]"):
            return dumped[1:-1].strip() or "''"
        return repr(str(value))

    @staticmethod
    def _extend_bounds(
        bounds: Optional[Tuple[float, float, float, float]], x: float, y: float
    ) -> Tuple[float, float, float, float]:
        if bounds is None:
            return float(x), float(y), float(x), float(y)
        min_x, min_y, max_x, max_y = bounds
        return (
            min(min_x, float(x)),
            min(min_y, float(y)),
            max(max_x, float(x)),
            max(max_y, float(y)),
        )

    @dataclass(frozen=True)
    class _PoseRegion:
        instance_key: str
        instance_label: str
        shape_type: str
        polygon: Tuple[Tuple[float, float], ...]
        center: Optional[Tuple[float, float]]
        radius: Optional[float]
        area: float
        centroid: Tuple[float, float]

    @staticmethod
    def _normalize_group_id(value: object) -> Optional[object]:
        if value is None:
            return None
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            if math.isfinite(value) and value.is_integer():
                return int(value)
            return None
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return None
            try:
                return int(text)
            except Exception:
                return text
        return None

    @staticmethod
    def _polygon_area_and_centroid(
        points: Sequence[Sequence[float]],
    ) -> Tuple[float, Tuple[float, float]]:
        if len(points) < 3:
            xs = [float(p[0]) for p in points if len(p) >= 2]
            ys = [float(p[1]) for p in points if len(p) >= 2]
            if not xs or not ys:
                return 0.0, (0.0, 0.0)
            return 0.0, (sum(xs) / len(xs), sum(ys) / len(ys))
        area = 0.0
        cx = 0.0
        cy = 0.0
        n = len(points)
        for i in range(n):
            x0, y0 = float(points[i][0]), float(points[i][1])
            x1, y1 = float(points[(i + 1) % n][0]), float(points[(i + 1) % n][1])
            cross = x0 * y1 - x1 * y0
            area += cross
            cx += (x0 + x1) * cross
            cy += (y0 + y1) * cross
        area *= 0.5
        if abs(area) < 1e-12:
            xs = [float(p[0]) for p in points if len(p) >= 2]
            ys = [float(p[1]) for p in points if len(p) >= 2]
            if not xs or not ys:
                return 0.0, (0.0, 0.0)
            return 0.0, (sum(xs) / len(xs), sum(ys) / len(ys))
        cx /= 6.0 * area
        cy /= 6.0 * area
        return abs(area), (cx, cy)

    @staticmethod
    def _point_in_polygon(
        x: float, y: float, polygon: Sequence[Sequence[float]]
    ) -> bool:
        if len(polygon) < 3:
            return False
        inside = False
        j = len(polygon) - 1
        for i in range(len(polygon)):
            xi, yi = float(polygon[i][0]), float(polygon[i][1])
            xj, yj = float(polygon[j][0]), float(polygon[j][1])
            intersects = ((yi > y) != (yj > y)) and (
                x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi
            )
            if intersects:
                inside = not inside
            j = i
        return inside

    def _resolve_keypoint_label_for_pose(
        self, shape: Dict[str, object], instance_label: str
    ) -> str:
        """Resolve keypoint label and apply pose_schema instance-prefix stripping."""
        kp_label = self._resolve_keypoint_label(shape, instance_label)
        if (
            self.pose_schema
            and getattr(self.pose_schema, "instances", None)
            and kp_label
        ):
            try:
                _inst, base = self.pose_schema.strip_instance_prefix(kp_label)
                cleaned = self._clean_label(base)
                if cleaned:
                    return cleaned
            except (AttributeError, TypeError, ValueError) as exc:
                logger.debug(
                    "Skipping pose_schema prefix strip for %r: %s", kp_label, exc
                )
        return kp_label

    def _region_from_shape(
        self,
        shape: Dict[str, object],
        *,
        instance_key: str,
        instance_label: str,
        image_hw: Optional[Tuple[int, int]] = None,
    ) -> Optional["_PoseRegion"]:
        shape_type = (shape.get("shape_type") or "polygon").lower()
        raw_points = shape.get("points") or []
        if shape_type != "mask" and (
            not isinstance(raw_points, list) or not raw_points
        ):
            return None

        polygon: List[Tuple[float, float]] = []
        center: Optional[Tuple[float, float]] = None
        radius: Optional[float] = None
        centroid: Tuple[float, float] = (0.0, 0.0)
        area = 0.0

        if shape_type == "mask":
            if shape.get("mask") is None:
                return None
            try:
                from annolid.annotation.masks import mask_to_polygons
                from annolid.utils.annotation_compat import shape_to_mask

                if (
                    image_hw is not None
                    and int(image_hw[0]) > 0
                    and int(image_hw[1]) > 0
                ):
                    mask_hw = (int(image_hw[0]), int(image_hw[1]))
                else:
                    xs = [
                        float(p[0])
                        for p in (raw_points if isinstance(raw_points, list) else [])
                        if isinstance(p, (list, tuple)) and len(p) >= 2
                    ]
                    ys = [
                        float(p[1])
                        for p in (raw_points if isinstance(raw_points, list) else [])
                        if isinstance(p, (list, tuple)) and len(p) >= 2
                    ]
                    if not xs or not ys:
                        return None
                    mask_hw = (
                        max(1, int(math.ceil(max(ys))) + 1),
                        max(1, int(math.ceil(max(xs))) + 1),
                    )
                mask_arr = shape_to_mask(
                    mask_hw,
                    raw_points if isinstance(raw_points, list) else [],
                    shape_type="mask",
                    mask=shape.get("mask"),
                )
                polys, _ = mask_to_polygons(mask_arr)
                best_poly: List[Tuple[float, float]] = []
                best_area = -1.0
                for poly_flat in polys:
                    pts = [
                        (float(poly_flat[i]), float(poly_flat[i + 1]))
                        for i in range(0, len(poly_flat) - 1, 2)
                    ]
                    if len(pts) < 3:
                        continue
                    poly_area, _ = self._polygon_area_and_centroid(pts)
                    if poly_area > best_area:
                        best_area = poly_area
                        best_poly = pts
                if len(best_poly) < 3:
                    return None
                polygon = best_poly
            except Exception:
                return None
        elif shape_type == "circle" and len(raw_points) >= 2:
            cx, cy = raw_points[0][:2]
            px, py = raw_points[1][:2]
            center = (float(cx), float(cy))
            radius = float(math.hypot(float(px) - float(cx), float(py) - float(cy)))
            area = math.pi * (radius**2)
            centroid = center
            return self._PoseRegion(
                instance_key=instance_key,
                instance_label=instance_label,
                shape_type=shape_type,
                polygon=tuple(),
                center=center,
                radius=radius,
                area=area,
                centroid=centroid,
            )

        elif shape_type == "rectangle" and len(raw_points) >= 2:
            (x0, y0), (x1, y1) = raw_points[0][:2], raw_points[1][:2]
            x_min = min(float(x0), float(x1))
            x_max = max(float(x0), float(x1))
            y_min = min(float(y0), float(y1))
            y_max = max(float(y0), float(y1))
            polygon = [(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)]
        else:
            for pt in raw_points:
                if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                    continue
                polygon.append((float(pt[0]), float(pt[1])))

        if len(polygon) < 3:
            return None

        area, centroid = self._polygon_area_and_centroid(polygon)
        if area <= 0.0:
            xs = [p[0] for p in polygon]
            ys = [p[1] for p in polygon]
            area = max((max(xs) - min(xs)) * (max(ys) - min(ys)), 0.0)
        return self._PoseRegion(
            instance_key=instance_key,
            instance_label=instance_label,
            shape_type=shape_type,
            polygon=tuple(polygon),
            center=None,
            radius=None,
            area=area,
            centroid=centroid,
        )

    @staticmethod
    def _bounds_to_cxcywh(
        bounds: Optional[Tuple[float, float, float, float]],
        image_width: int,
        image_height: int,
        *,
        pad_zero_extent: bool = True,
    ) -> List[float]:
        return clamp_bounds_to_cxcywh(
            bounds,
            image_width,
            image_height,
            pad_zero_extent=pad_zero_extent,
        )

    def _extend_bounds_from_shape(
        self,
        bounds: Optional[List[float]],
        shape: Dict[str, object],
        shape_type: str,
    ) -> Optional[List[float]]:
        raw_pts = shape.get("points") or []
        if shape_type == "circle" and len(raw_pts) >= 2:
            try:
                cx = float(raw_pts[0][0])
                cy = float(raw_pts[0][1])
                rad = math.hypot(float(raw_pts[1][0]) - cx, float(raw_pts[1][1]) - cy)
                if math.isfinite(cx) and math.isfinite(cy) and math.isfinite(rad):
                    bounds = self._extend_bounds(bounds, cx - rad, cy - rad)
                    bounds = self._extend_bounds(bounds, cx + rad, cy + rad)
            except (TypeError, ValueError, IndexError):
                pass
            return bounds
        for point in raw_pts:
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                continue
            px, py = float(point[0]), float(point[1])
            if math.isfinite(px) and math.isfinite(py):
                bounds = self._extend_bounds(bounds, px, py)
        return bounds

    def _inside_regions_for_point(
        self,
        regions: List["Labelme2YOLO._PoseRegion"],
        x: float,
        y: float,
        candidate_keys: Optional[Set[str]] = None,
    ) -> List["Labelme2YOLO._PoseRegion"]:
        if not regions:
            return []
        candidates = [
            r
            for r in regions
            if candidate_keys is None or r.instance_key in candidate_keys
        ]
        inside: List[Labelme2YOLO._PoseRegion] = []
        for region in candidates:
            if (
                region.shape_type == "circle"
                and region.center
                and region.radius is not None
            ):
                dx = x - region.center[0]
                dy = y - region.center[1]
                if (dx * dx + dy * dy) <= (region.radius * region.radius):
                    inside.append(region)
                continue
            if region.polygon and self._point_in_polygon(x, y, region.polygon):
                inside.append(region)
        return inside

    def _best_region_for_point(
        self,
        regions: List["Labelme2YOLO._PoseRegion"],
        instances: Dict[str, Dict[str, object]],
        x: float,
        y: float,
        candidate_keys: Optional[Set[str]] = None,
        *,
        prefer_missing_keypoint: Optional[str] = None,
    ) -> Optional[str]:
        if not regions:
            return None
        candidates = [
            r
            for r in regions
            if candidate_keys is None or r.instance_key in candidate_keys
        ]
        if not candidates:
            return None

        inside = self._inside_regions_for_point(regions, x, y, candidate_keys)
        pool = inside or candidates
        if prefer_missing_keypoint:
            unowned = [
                r
                for r in pool
                if prefer_missing_keypoint
                not in (
                    instances.get(r.instance_key, {}).get("keypoints") or {}  # type: ignore[union-attr]
                )
            ]
            if unowned:
                pool = unowned
        if inside:
            pool = sorted(
                pool,
                key=lambda r: (
                    float(r.area if r.area is not None else 0.0),
                    (x - r.centroid[0]) ** 2 + (y - r.centroid[1]) ** 2,
                ),
            )
        else:
            pool = sorted(
                pool,
                key=lambda r: (
                    (x - r.centroid[0]) ** 2 + (y - r.centroid[1]) ** 2,
                    float(r.area if r.area is not None else 0.0),
                ),
            )
        return pool[0].instance_key if pool else None

    def _collect_pose_instances(
        self,
        shapes: List[Dict[str, object]],
        default_instance_label: Optional[str] = None,
        image_hw: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, Dict[str, object]]:
        """Group shapes by instance to prepare pose annotations."""
        instances: Dict[str, Dict[str, object]] = {}
        polygon_labels: Set[str] = set()
        regions: List[Labelme2YOLO._PoseRegion] = []
        label_instance_keys: Dict[str, List[str]] = defaultdict(list)
        group_to_instance_keys: Dict[object, List[str]] = defaultdict(list)
        label_group_to_instance_key: Dict[Tuple[str, object], str] = {}
        auto_counter: Dict[str, int] = defaultdict(int)
        explicit_group_id = False
        schema_instances: Set[str] = set()
        if self.pose_schema and getattr(self.pose_schema, "instances", None):
            for inst in self.pose_schema.instances:
                clean = self._clean_label(inst)
                if clean:
                    schema_instances.add(clean)

        def register_instance_key(label: str, key: str) -> None:
            keys = label_instance_keys[label]
            if key not in keys:
                keys.append(key)

        for shape in shapes:
            if not isinstance(shape, dict):
                continue
            if is_zone_shape_payload(shape) or is_body_part_shape_payload(shape):
                continue
            shape_type = (shape.get("shape_type") or "polygon").lower()
            if shape_type == "point":
                continue
            instance_label = self._resolve_instance_label(
                shape, polygon_labels, default_label=default_instance_label
            )
            if not instance_label:
                continue
            polygon_labels.add(instance_label)

            group_id = self._normalize_group_id(shape.get("group_id"))
            if group_id is not None:
                instance_key = f"{instance_label}#{group_id}"
            else:
                idx = auto_counter[instance_label]
                auto_counter[instance_label] += 1
                instance_key = f"{instance_label}@{idx}"
            register_instance_key(instance_label, instance_key)
            if group_id is not None:
                if instance_key not in group_to_instance_keys[group_id]:
                    group_to_instance_keys[group_id].append(instance_key)
                label_group_to_instance_key.setdefault(
                    (instance_label.lower(), group_id), instance_key
                )

            entry = instances.setdefault(
                instance_key,
                {
                    "class_label": self._clean_label(shape.get("label"))
                    or instance_label,
                    "instance_label": instance_label,
                    "bounds": None,
                    "keypoints": {},
                },
            )
            class_label = self._clean_label(shape.get("label")) or entry["class_label"]
            if class_label:
                entry["class_label"] = class_label
                entry["instance_label"] = instance_label

            entry["bounds"] = self._extend_bounds_from_shape(
                entry["bounds"], shape, shape_type
            )

            region = self._region_from_shape(
                shape,
                instance_key=instance_key,
                instance_label=instance_label,
                image_hw=image_hw,
            )
            if region is not None:
                regions.append(region)
                if entry["bounds"] is None and region.polygon:
                    for rx, ry in region.polygon:
                        entry["bounds"] = self._extend_bounds(entry["bounds"], rx, ry)

        def inside_regions_for_point(
            x: float, y: float, candidate_keys: Optional[Set[str]] = None
        ) -> List[Labelme2YOLO._PoseRegion]:
            return self._inside_regions_for_point(regions, x, y, candidate_keys)

        def best_region_for_point(
            x: float,
            y: float,
            candidate_keys: Optional[Set[str]] = None,
            *,
            prefer_missing_keypoint: Optional[str] = None,
        ) -> Optional[str]:
            return self._best_region_for_point(
                regions,
                instances,
                x,
                y,
                candidate_keys,
                prefer_missing_keypoint=prefer_missing_keypoint,
            )

        def commit_point_to_instance(
            shape: Dict[str, object], x: float, y: float, instance_key: str
        ) -> str:
            entry = instances.setdefault(
                instance_key,
                {
                    "class_label": instance_key.split("#", 1)[0].split("@", 1)[0],
                    "instance_label": instance_key.split("#", 1)[0].split("@", 1)[0],
                    "bounds": None,
                    "keypoints": {},
                },
            )

            instance_label = self._clean_label(entry.get("instance_label")) or ""
            keypoint_label = self._resolve_keypoint_label_for_pose(
                shape, instance_label
            )
            if not keypoint_label:
                keypoint_label = f"kp_{len(entry['keypoints'])}"
            visibility = self._derive_visibility(shape)
            if visibility is None:
                visibility = int(KeypointVisibility.VISIBLE)
            if int(visibility) != int(KeypointVisibility.MISSING):
                entry["bounds"] = self._extend_bounds(entry["bounds"], x, y)
            entry["keypoints"][keypoint_label] = {
                "x": 0.0
                if int(visibility) == int(KeypointVisibility.MISSING)
                else float(x),
                "y": 0.0
                if int(visibility) == int(KeypointVisibility.MISSING)
                else float(y),
                "visible": bool(int(visibility) == int(KeypointVisibility.VISIBLE)),
                "visibility": int(visibility),
            }
            return keypoint_label

        candidate_instance_labels = (
            set(label_instance_keys.keys()) | set(polygon_labels) | schema_instances
        )
        deferred_overlap_points: List[
            Tuple[Dict[str, object], float, float, str, List[str]]
        ] = []

        for shape in shapes:
            if not isinstance(shape, dict) or is_zone_shape_payload(shape):
                continue
            shape_type = (shape.get("shape_type") or "polygon").lower()
            if shape_type != "point":
                continue
            points = shape.get("points") or []
            if not points:
                continue
            x, y = float(points[0][0]), float(points[0][1])
            if not (math.isfinite(x) and math.isfinite(y)):
                continue

            flags = shape.get("flags") or {}
            flagged_instance = self._clean_label(
                flags.get("instance_label") if isinstance(flags, dict) else None
            )
            if not flagged_instance:
                flagged_instance = self._clean_label(shape.get("instance_label"))

            hinted_instance = ""
            label_clean = self._clean_label(shape.get("label"))
            for inst in sorted(candidate_instance_labels, key=len, reverse=True):
                if label_clean.lower().startswith(inst.lower()):
                    suffix = label_clean[len(inst) :]
                    if suffix and suffix[0] in "_-:| ":
                        hinted_instance = inst
                        break

            group_id = self._normalize_group_id(shape.get("group_id"))
            instance_key: Optional[str] = None
            if group_id is not None:
                explicit_group_id = True
                preferred_lbl = flagged_instance or hinted_instance
                if preferred_lbl:
                    instance_key = label_group_to_instance_key.get(
                        (preferred_lbl.lower(), group_id)
                    )
                if instance_key is None:
                    matching_keys = group_to_instance_keys.get(group_id) or []
                    if len(matching_keys) == 1:
                        only_key = matching_keys[0]
                        only_lbl = only_key.split("#", 1)[0]
                        # Only reuse the single matching group_id instance if it doesn't
                        # contradict an explicit instance_label flag/prefix.
                        if (
                            not preferred_lbl
                            or only_lbl.lower() == preferred_lbl.lower()
                        ):
                            instance_key = only_key
                    elif len(matching_keys) > 1:
                        instance_key = (
                            best_region_for_point(x, y, set(matching_keys))
                            or matching_keys[0]
                        )
                # Explicit group_id that matches NO existing polygon must create its own
                # grouped instance rather than being hijacked by another animal's polygon!
                if instance_key is None:
                    inferred_label = (
                        preferred_lbl
                        or self._clean_label(default_instance_label)
                        or "object"
                    )
                    instance_key = f"{inferred_label}#{group_id}"
                    register_instance_key(inferred_label, instance_key)
                    if instance_key not in group_to_instance_keys[group_id]:
                        group_to_instance_keys[group_id].append(instance_key)
                    label_group_to_instance_key[(inferred_label.lower(), group_id)] = (
                        instance_key
                    )

            if instance_key is None and flagged_instance:
                keys = label_instance_keys.get(flagged_instance) or []
                if len(keys) == 1:
                    instance_key = keys[0]
                else:
                    candidate_keys = set(keys) if keys else None
                    inside = inside_regions_for_point(x, y, candidate_keys)
                    if len(inside) >= 2:
                        provisional_kp = (
                            self._resolve_keypoint_label_for_pose(
                                shape, flagged_instance
                            )
                            or label_clean
                        )
                        deferred_overlap_points.append(
                            (
                                shape,
                                x,
                                y,
                                provisional_kp,
                                [r.instance_key for r in inside],
                            )
                        )
                        continue
                    instance_key = best_region_for_point(x, y, candidate_keys)
                    if instance_key is None and keys:
                        instance_key = keys[0]

            if instance_key is None:
                candidate_keys = None
                if hinted_instance and hinted_instance in label_instance_keys:
                    if len(label_instance_keys[hinted_instance]) == 1:
                        instance_key = label_instance_keys[hinted_instance][0]
                    else:
                        candidate_keys = set(label_instance_keys[hinted_instance])
                if instance_key is None and regions:
                    inside = inside_regions_for_point(x, y, candidate_keys)
                    if len(inside) >= 2:
                        sample_inst = (
                            hinted_instance
                            or inside[0].instance_label
                            or self._clean_label(default_instance_label)
                            or ""
                        )
                        provisional_kp = (
                            self._resolve_keypoint_label_for_pose(shape, sample_inst)
                            or label_clean
                        )
                        deferred_overlap_points.append(
                            (
                                shape,
                                x,
                                y,
                                provisional_kp,
                                [r.instance_key for r in inside],
                            )
                        )
                        continue
                    instance_key = best_region_for_point(x, y, candidate_keys)

            if instance_key is None:
                # No polygons/regions: fall back to heuristics based on labels/defaults.
                inferred = self._resolve_instance_label(
                    shape,
                    candidate_instance_labels or None,
                    default_label=default_instance_label,
                )
                if inferred:
                    instance_key = inferred
                    if inferred not in label_instance_keys:
                        register_instance_key(inferred, instance_key)

            if instance_key is None:
                continue

            commit_point_to_instance(shape, x, y, instance_key)

        if deferred_overlap_points and regions:
            poly_specs: List[Tuple[str, Sequence[Tuple[float, float]]]] = []
            for r in regions:
                if r.polygon:
                    poly_specs.append((r.instance_key, r.polygon))
                elif r.center and r.radius is not None:
                    circle_poly = [
                        (
                            r.center[0] + r.radius * math.cos(2.0 * math.pi * k / 24.0),
                            r.center[1] + r.radius * math.sin(2.0 * math.pi * k / 24.0),
                        )
                        for k in range(24)
                    ]
                    poly_specs.append((r.instance_key, circle_poly))
            raster_masks, off_x, off_y, r_scale = build_local_polygon_raster(
                poly_specs,
                [(px, py) for _s, px, py, _kp, _c in deferred_overlap_points],
            )
            assigned_scaled: Dict[str, List[Tuple[str, float, float]]] = defaultdict(
                list
            )
            for inst_key, data in instances.items():
                kp_map = data.get("keypoints")
                if isinstance(kp_map, dict):
                    for kp_lbl, kp_info in kp_map.items():
                        if isinstance(kp_info, dict):
                            assigned_scaled[inst_key].append(
                                (
                                    str(kp_lbl),
                                    (float(kp_info["x"]) - off_x) * r_scale,
                                    (float(kp_info["y"]) - off_y) * r_scale,
                                )
                            )
            candidates_for_solver = [
                OverlappingPointCandidate(
                    index=idx,
                    keypoint_label=prov_kp,
                    x=(px - off_x) * r_scale,
                    y=(py - off_y) * r_scale,
                    containing_instances=tuple(containing_keys),
                )
                for idx, (_s, px, py, prov_kp, containing_keys) in enumerate(
                    deferred_overlap_points
                )
            ]
            resolved_map = resolve_overlapping_point_instances(
                polygon_masks=raster_masks,
                assigned_keypoints=assigned_scaled,
                candidates=candidates_for_solver,
            )
            for idx, (shape, px, py, prov_kp, containing_keys) in enumerate(
                deferred_overlap_points
            ):
                chosen_key = resolved_map.get(idx)
                if chosen_key is None:
                    chosen_key = best_region_for_point(
                        px,
                        py,
                        set(containing_keys),
                        prefer_missing_keypoint=prov_kp,
                    )
                if chosen_key is not None:
                    commit_point_to_instance(shape, px, py, chosen_key)

        schema_multi = bool(schema_instances) and len(schema_instances) > 1
        if (
            not polygon_labels
            and len(instances) > 1
            and not explicit_group_id
            and not schema_multi
        ):
            target_label = self._clean_label(default_instance_label) or next(
                iter(instances)
            )
            merged = {
                "class_label": target_label,
                "bounds": None,
                "keypoints": {},
            }
            for data in instances.values():
                merged["class_label"] = (
                    self._clean_label(data.get("class_label")) or merged["class_label"]
                )
                bounds = data.get("bounds")
                if bounds:
                    min_x, min_y, max_x, max_y = bounds
                    merged["bounds"] = self._extend_bounds(
                        merged["bounds"], min_x, min_y
                    )
                    merged["bounds"] = self._extend_bounds(
                        merged["bounds"], max_x, max_y
                    )
                for label, kp in data["keypoints"].items():
                    merged["keypoints"][label] = kp
            if merged["bounds"] is None:
                merged["bounds"] = (0.0, 0.0, 0.0, 0.0)
            instances = {target_label: merged}

        return {label: data for label, data in instances.items() if data["keypoints"]}

    def _update_keypoint_order(self, labels: Iterable[str]) -> None:
        added = False
        for label in labels:
            clean_label = self._clean_label(label)
            if clean_label and clean_label not in self.keypoint_labels_order:
                self.keypoint_labels_order.append(clean_label)
                added = True
        if self.keypoint_labels_order:
            dims = 3 if self.include_visibility else 2
            self.kpt_shape = [len(self.keypoint_labels_order), dims]
        if added:
            # Ensure annotation type is updated for downstream checks
            self.annotation_type = "pose"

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
                rec = store_records[fno]
                if not isinstance(rec, dict) or "shapes" not in rec:
                    continue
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
                            self.label_to_id_dict[cls_lbl] = len(self.label_to_id_dict)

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
                from PIL import Image, ImageOps

                with Image.open(img_path) as im:
                    im_t = ImageOps.exif_transpose(im)
                    image_width, image_height = im_t.size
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
                    self.label_to_id_dict[class_label] = len(self.label_to_id_dict)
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

    @staticmethod
    def save_or_copy_image(
        json_data: dict,
        output_stem: str,
        image_dir_path: str,
        target_dir: str,
        json_path: Optional[str] = None,
        source_image_path: Optional[str] = None,
    ) -> str:
        """Save or copy an image into the target YOLO split directory."""
        output_stem = str(output_stem or "").strip() or "image"
        ext = ".png"
        if source_image_path:
            try:
                src_ext = Path(source_image_path).suffix.lower()
                if src_ext in (
                    ".png",
                    ".jpg",
                    ".jpeg",
                    ".bmp",
                    ".webp",
                    ".tif",
                    ".tiff",
                ):
                    ext = src_ext
            except (TypeError, ValueError, OSError):
                logger.debug(
                    "Ignoring invalid source_image_path suffix for %r",
                    source_image_path,
                    exc_info=True,
                )
        if not source_image_path:
            image_path_field = json_data.get("imagePath")
            if isinstance(image_path_field, str) and image_path_field.strip():
                try:
                    field_ext = Path(image_path_field).suffix.lower()
                    if field_ext in (
                        ".png",
                        ".jpg",
                        ".jpeg",
                        ".bmp",
                        ".webp",
                        ".tif",
                        ".tiff",
                    ):
                        ext = field_ext
                except (TypeError, ValueError, OSError):
                    logger.debug(
                        "Ignoring invalid imagePath suffix for %r",
                        image_path_field,
                        exc_info=True,
                    )
        img_name = f"{output_stem}{ext}"
        img_path = os.path.join(image_dir_path, target_dir, img_name)

        if not os.path.exists(img_path):
            image_data = json_data.get("imageData")
            if image_data:
                img = img_b64_to_arr(image_data)
                pil_img = PIL.Image.fromarray(img)
                if ext in (".jpg", ".jpeg") and pil_img.mode not in ("RGB", "L"):
                    pil_img = pil_img.convert("RGB")
                pil_img.save(img_path)
            else:
                src_img_path = json_data.get("imagePath") or ""
                candidates = []
                if source_image_path:
                    candidates.append(source_image_path)
                if src_img_path:
                    if json_path:
                        candidates.append(
                            os.path.join(os.path.dirname(json_path), src_img_path)
                        )
                    candidates.append(src_img_path)
                chosen = None
                for candidate in candidates:
                    if candidate and os.path.exists(candidate):
                        chosen = candidate
                        break
                if chosen:
                    shutil.copy2(chosen, img_path)
        return img_path

    def save_data_yaml(self):
        """Save the dataset information as a portable YAML file."""
        dataset_root = self._dataset_output_dir()
        dataset_root.mkdir(parents=True, exist_ok=True)
        yaml_path = dataset_root / "data.yaml"

        if self.label_to_id_dict:
            names_section = "names:\n"
            for label, label_id in self.label_to_id_dict.items():
                names_section += f"  {label_id}: {self._yaml_scalar(label)}\n"
        else:
            names_section = "names: {}\n"

        # Portable path "." works even if the dataset folder is moved or renamed.
        path_value = "."
        lines = [
            f"path: {self._yaml_scalar(path_value)}\n",
            "train: images/train\n",
            "val: images/val\n",
            "test: images/test\n",
            "\n",
        ]
        if self.annotation_type == "pose" and self.kpt_shape:
            dims = 3 if self.include_visibility else 2
            lines.append(f"kpt_shape: [{self.kpt_shape[0]}, {dims}]\n")
            if self.keypoint_labels_order:
                lines.append("kpt_labels:\n")
                for idx, name in enumerate(self.keypoint_labels_order):
                    lines.append(f"  {idx}: {self._yaml_scalar(name)}\n")

                lines.append("\n")
                lines.append("kpt_names:\n")
                for class_id in sorted(self.label_to_id_dict.values()):
                    lines.append(f"  {class_id}:\n")
                    for name in self.keypoint_labels_order:
                        lines.append(f"    - {self._yaml_scalar(name)}\n")

            flip_idx = None
            nkpt = len(self.keypoint_labels_order)
            if self.pose_schema:
                cand_flip = self.pose_schema.compute_flip_idx(
                    self.keypoint_labels_order
                )
                if (
                    isinstance(cand_flip, list)
                    and len(cand_flip) == nkpt
                    and len(set(cand_flip)) == nkpt
                    and all(
                        0 <= v < nkpt and cand_flip[cand_flip[i]] == i
                        for i, v in enumerate(cand_flip)
                    )
                ):
                    flip_idx = cand_flip
            if flip_idx:
                lines.append("\n")
                lines.append(f"flip_idx: {flip_idx}\n")
            else:
                lines.append(
                    "#(Optional) if the points are symmetric then need flip_idx, like left-right side of human or face. For example if we assume five keypoints of facial landmark: [left eye, right eye, nose, left mouth, right mouth], and the original index is [0, 1, 2, 3, 4], then flip_idx is [1, 0, 2, 4, 3] (just exchange the left-right index, i.e. 0-1 and 3-4, and do not modify others like nose in this example.)\n"
                )
                lines.append(
                    "#flip_idx: [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]\n"
                )

        lines.append(names_section)
        atomic_write_text(yaml_path, "".join(lines), encoding="utf-8")

    @staticmethod
    def save_yolo_txt_label_file(
        json_name: str,
        label_folder_path: str,
        target_dir: str,
        yolo_objects: List[Tuple[str, List[float]]],
    ) -> None:
        """Atomically save YOLO objects as a text label file in the specified directory."""
        base = str(json_name)
        if base.lower().endswith(".json"):
            base = base[:-5]
        txt_path = Path(label_folder_path) / target_dir / f"{base}.txt"
        lines = [
            f"{label} {' '.join(str(item) for item in points)}\n"
            for label, points in yolo_objects
        ]
        atomic_write_text(txt_path, "".join(lines), encoding="utf-8")
