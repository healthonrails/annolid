"""Label/keypoint scanning, polygon region geometry, and pose instance collection mixin for Labelme2YoloPoseMixin."""

from __future__ import annotations

import logging
import math
import os
import re
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple
from collections import OrderedDict, defaultdict
from annolid.annotation._labelme_yolo_helpers import (
    clamp_bounds_to_cxcywh,
)
from annolid.utils.annotation_store import AnnotationStore, load_labelme_json
from annolid.annotation.keypoint_visibility import (
    KeypointVisibility,
    visibility_from_labelme_shape,
)
from annolid.annotation.negative_frames import (
    has_non_zone_shapes,
)
from annolid.tracking.overlap_assignment import (
    OverlappingPointCandidate,
    build_local_polygon_raster,
    resolve_overlapping_point_instances,
)
from annolid.datasets.labelme_collection import (
    is_non_labelme_json,
    normalize_split_name,
)
from annolid.utils.body_part_shapes import (
    extract_body_part_label,
    is_body_part_shape_payload,
)
from annolid.utils.zone_shapes import is_zone_shape_payload

logger = logging.getLogger(__name__)

_normalize_split_name = normalize_split_name


__all__ = ["Labelme2YoloPoseMixin"]


class Labelme2YoloPoseMixin:
    """Resolve instance/keypoint labels, polygon ownership regions, and YOLO-Pose instances."""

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
            default_label = Labelme2YoloPoseMixin._default_instance_label(
                Path(json_path), data
            )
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
                    part_lbl = Labelme2YoloPoseMixin._clean_label(
                        extract_body_part_label(shape) or shape.get("label")
                    )
                    if part_lbl and part_lbl not in seen_labels:
                        seen_labels.add(part_lbl)
                        label_order.append(part_lbl)
                    continue
                instance_label = Labelme2YoloPoseMixin._resolve_instance_label(
                    shape, polygon_labels, default_label=default_label
                )
                if instance_label:
                    polygon_labels.add(instance_label)
                class_label = (
                    Labelme2YoloPoseMixin._clean_label(shape.get("label"))
                    or instance_label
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
                instance_label = Labelme2YoloPoseMixin._resolve_instance_label(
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
                keypoint_label = Labelme2YoloPoseMixin._resolve_keypoint_label(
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
        label_order, _ = Labelme2YoloPoseMixin._scan_labels_and_keypoints(json_dir)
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
        flag_label = Labelme2YoloPoseMixin._clean_label(
            flags.get("instance_label") if flags else None
        )
        if flag_label:
            return flag_label

        meta_flags = payload.get("annolid_flags_meta")
        if isinstance(meta_flags, dict):
            meta_label = Labelme2YoloPoseMixin._clean_label(
                meta_flags.get("instance_label")
            )
            if meta_label:
                return meta_label

        payload_label = Labelme2YoloPoseMixin._clean_label(
            payload.get("instance_label")
        )
        if payload_label:
            return payload_label

        stem = json_path.stem
        if "_" in stem:
            prefix = Labelme2YoloPoseMixin._clean_label(stem.split("_", 1)[0])
            if prefix:
                return prefix

        parent = json_path.parent.name
        parent_label = Labelme2YoloPoseMixin._clean_label(parent)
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
        flag_label = Labelme2YoloPoseMixin._clean_label(
            flags.get("instance_label") if isinstance(flags, dict) else None
        )
        if flag_label:
            return flag_label
        payload_label = Labelme2YoloPoseMixin._clean_label(shape.get("instance_label"))
        if payload_label:
            return payload_label

        label = Labelme2YoloPoseMixin._clean_label(shape.get("label"))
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
            display_label = Labelme2YoloPoseMixin._clean_label(
                flags.get("display_label")
            )
            if display_label:
                return display_label
        payload_label = Labelme2YoloPoseMixin._clean_label(shape.get("display_label"))
        if payload_label:
            return payload_label

        label = Labelme2YoloPoseMixin._clean_label(shape.get("label"))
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
        regions: List["Labelme2YoloPoseMixin._PoseRegion"],
        x: float,
        y: float,
        candidate_keys: Optional[Set[str]] = None,
    ) -> List["Labelme2YoloPoseMixin._PoseRegion"]:
        if not regions:
            return []
        candidates = [
            r
            for r in regions
            if candidate_keys is None or r.instance_key in candidate_keys
        ]
        inside: List[Labelme2YoloPoseMixin._PoseRegion] = []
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
        regions: List["Labelme2YoloPoseMixin._PoseRegion"],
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
        regions: List[Labelme2YoloPoseMixin._PoseRegion] = []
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
        ) -> List[Labelme2YoloPoseMixin._PoseRegion]:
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
            if (
                not isinstance(points, (list, tuple))
                or not points
                or not isinstance(points[0], (list, tuple))
                or len(points[0]) < 2
            ):
                continue
            try:
                x, y = float(points[0][0]), float(points[0][1])
            except (TypeError, ValueError):
                continue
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
                        if not isinstance(kp_info, dict):
                            continue
                        if int(
                            kp_info.get("visibility", int(KeypointVisibility.VISIBLE))
                        ) == int(KeypointVisibility.MISSING):
                            continue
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
