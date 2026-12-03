"""Behavior analysis, word-token label matching, and zone geometry for Glitter2 export.

Extracted from :mod:`annolid.postprocessing.glitter` to keep label classification,
zone RLE compilation, and per-frame behavior/interaction queries focused and
independently testable.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import functools
import logging
import math
import operator
from pathlib import Path
import re
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import pycocotools.mask as mask_util

from annolid.utils import draw

logger = logging.getLogger(__name__)

DEFAULT_INTERACT_OBJECT_NAMES = frozenset({"leftteaball", "rightteaball"})
_DEFAULT_INTERACT_OBJECT_NAMES = DEFAULT_INTERACT_OBJECT_NAMES

_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_ACRONYM_BOUNDARY_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_LETTER_DIGIT_RE = re.compile(r"([a-zA-Z])(\d)")
_DIGIT_LETTER_RE = re.compile(r"(\d)([a-zA-Z])")

__all__ = [
    "BehaviorAnalyzer",
    "CompiledZone",
    "DEFAULT_INTERACT_OBJECT_NAMES",
    "analyze_tracked_subjects",
    "compile_zone_masks",
    "extend_unique",
    "has_label_token",
    "is_tracked_subject_label",
    "label_in_collection",
    "label_tokens",
    "load_default_keypoint_names",
    "normalize_interaction_class",
    "normalize_label_names",
    "parse_rle_mask",
    "passes_score_threshold",
    "resolve_label_groups",
    "resolve_zone_info",
    "safe_float",
    "safe_int",
    "safe_label_str",
    "shape_to_flat_polygon",
    "unwrap_scalar",
]


def label_tokens(label: str) -> set[str]:
    """Split a label into lowercase alphabetic word tokens (CamelCase/delimiter-aware)."""
    text = str(label or "").strip()
    if not text:
        return set()
    text = _ACRONYM_BOUNDARY_RE.sub(r"\1_\2", text)
    text = _CAMEL_BOUNDARY_RE.sub(r"\1_\2", text)
    text = _LETTER_DIGIT_RE.sub(r"\1_\2", text)
    text = _DIGIT_LETTER_RE.sub(r"\1_\2", text)
    return {tok for tok in re.split(r"[^a-z]+", text.lower()) if tok}


def has_label_token(label: str, token: str) -> bool:
    """Return True when ``token`` appears as a standalone word token in ``label``."""
    return token.lower() in label_tokens(label)


def passes_score_threshold(score: float, threshold: float) -> bool:
    """Return True when a finite score meets threshold or score is unspecified/NaN."""
    return (not math.isfinite(score)) or (score >= threshold)


def normalize_label_names(values: Any) -> list[str]:
    """Normalize label inputs into a stable list of names.

    Accepts both legacy comma-separated strings and iterable inputs.
    """
    if values is None:
        return []

    if isinstance(values, str):
        tokens = re.split(r"[,\s]+", values)
        return [token for token in tokens if token]

    if isinstance(values, (list, tuple, set)):
        normalized: list[str] = []
        for value in values:
            if value is None:
                continue
            value_str = str(value).strip()
            if value_str:
                normalized.extend(normalize_label_names(value_str))
        return normalized

    value_str = str(values).strip()
    return [value_str] if value_str else []


def extend_unique(base_values: list[str], extra_values: Sequence[Any]) -> list[str]:
    """Append names from extra_values to base_values while preserving order."""
    seen = {str(value).lower() for value in base_values}
    for value in extra_values:
        key = str(value).lower()
        if key not in seen:
            base_values.append(value)
            seen.add(key)
    return base_values


def label_in_collection(label: Any, names: Sequence[Any] | set[Any]) -> bool:
    """Case-insensitive exact label check."""
    if label is None:
        return False
    label_str = str(label)
    if label_str in names:
        return True
    return label_str.lower() in {str(name).lower() for name in names}


def load_default_keypoint_names() -> set[str]:
    """Load optional KEYPOINTS entries from keypoints.yaml without altering draw.py API."""
    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "keypoints.yaml"
    if not cfg_path.is_file():
        return set()
    try:
        from annolid.utils.config import get_config

        loaded = get_config(str(cfg_path))
        if isinstance(loaded, dict):
            return set(normalize_label_names(loaded.get("KEYPOINTS", [])))
    except Exception:
        logger.debug("Failed reading KEYPOINTS from %s", cfg_path, exc_info=True)
    return set()


@dataclass(frozen=True)
class CompiledZone:
    """Pre-compiled static zone geometry and RLE mask for fast per-frame queries."""

    label: str
    rle: dict[str, Any]
    binary_mask: np.ndarray
    flat_points: list[float]


def parse_rle_mask(raw_mask: Any) -> Optional[dict[str, Any]]:
    """Safely parse a COCO RLE segmentation mask from a string or dict."""
    if raw_mask is None:
        return None
    if isinstance(raw_mask, dict):
        if "counts" in raw_mask and "size" in raw_mask:
            return raw_mask
        return None
    if isinstance(raw_mask, (float, np.floating)):
        return None
    if isinstance(raw_mask, str):
        text = raw_mask.strip()
        if not text or text.lower() in {"none", "nan", "null"}:
            return None
        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError, TypeError):
            return None
        if isinstance(parsed, dict) and "counts" in parsed and "size" in parsed:
            return parsed
    return None


def safe_float(value: Any) -> Optional[float]:
    """Convert ``value`` to a finite float, or return None."""
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def safe_int(value: Any) -> Optional[int]:
    """Convert ``value`` to an int via ``safe_float``, or return None."""
    numeric = safe_float(value)
    return int(numeric) if numeric is not None else None


def safe_label_str(value: Any) -> Optional[str]:
    """Convert ``value`` to a trimmed non-empty label string, ignoring NaN/blank."""
    if value is None:
        return None
    if isinstance(value, (float, np.floating)) and math.isnan(float(value)):
        return None
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    return text


def unwrap_scalar(value: Any) -> Any:
    """Unwrap single-element/leading-element tuple values emitted by legacy CSV rows."""
    if isinstance(value, tuple) and value:
        return value[0]
    return value


def shape_to_flat_polygon(shape: dict[str, Any]) -> Optional[list[float]]:
    """Convert a LabelMe polygon, rectangle, or circle shape to flattened polygon coords."""
    raw_points = shape.get("points")
    if not isinstance(raw_points, (list, tuple)) or not raw_points:
        return None

    shape_type = str(shape.get("shape_type") or "polygon").strip().lower()
    points: list[list[float]] = []
    for pt in raw_points:
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            return None
        x = safe_float(pt[0])
        y = safe_float(pt[1])
        if x is None or y is None:
            return None
        points.append([x, y])

    if shape_type == "rectangle" and len(points) >= 2:
        x1, y1 = points[0]
        x2, y2 = points[1]
        ring = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    elif shape_type == "circle" and len(points) >= 2:
        cx, cy = points[0]
        px, py = points[1]
        radius = math.hypot(px - cx, py - cy)
        if not math.isfinite(radius) or radius <= 0.0:
            return None
        segs = 64
        ring = [
            [
                cx + radius * math.cos(2.0 * math.pi * idx / segs),
                cy + radius * math.sin(2.0 * math.pi * idx / segs),
            ]
            for idx in range(segs)
        ]
    elif len(points) >= 3:
        ring = points
    else:
        return None

    return functools.reduce(operator.iconcat, ring, [])


def compile_zone_masks(
    zones: Optional[Sequence[dict[str, Any]]],
    height: int,
    width: int,
) -> tuple[list[CompiledZone], Optional[list[float]]]:
    """Pre-compile LabelMe zone shapes into binary masks and RLEs once per video."""
    compiled: list[CompiledZone] = []
    right_zone_box: Optional[list[float]] = None
    if not zones or height <= 0 or width <= 0:
        return compiled, right_zone_box

    for zone_shape in zones:
        if not isinstance(zone_shape, dict):
            continue
        zone_label = safe_label_str(zone_shape.get("label"))
        if not zone_label:
            continue
        flat_points = shape_to_flat_polygon(zone_shape)
        if not flat_points or len(flat_points) < 6:
            continue
        if has_label_token(zone_label, "right"):
            right_zone_box = flat_points
        try:
            rles = mask_util.frPyObjects([flat_points], height, width)
            rle = mask_util.merge(rles)
            binary_mask = mask_util.decode(rle)
            compiled.append(
                CompiledZone(
                    label=zone_label,
                    rle=rle,
                    binary_mask=binary_mask,
                    flat_points=flat_points,
                )
            )
        except Exception:
            logger.debug("Skipping invalid zone shape %r", zone_label, exc_info=True)
            continue

    return compiled, right_zone_box


def resolve_zone_info(
    zone_info: str | Path | None,
) -> tuple[Optional[Path], Optional[str], Optional[str]]:
    """Classify ``zone_info`` as a LabelMe JSON path or raw polygon coordinate string."""
    if zone_info is None:
        return None, None, None

    if isinstance(zone_info, Path):
        if zone_info.suffix.lower() == ".json":
            if zone_info.is_file():
                return zone_info, None, None
            return None, None, f"Zone JSON file not found: {zone_info}"
        text = str(zone_info).strip()
        return None, (text or None), None

    text = str(zone_info).strip()
    if not text:
        return None, None, None

    if text == "zone_info.json":
        for candidate in (Path(text), Path(__file__).parent / text):
            if candidate.is_file():
                return candidate, None, None
        return None, None, None

    if text.lower().endswith(".json"):
        path = Path(text)
        if path.is_file():
            return path, None, None
        return None, None, f"Zone JSON file not found: {path}"

    return None, text, None


def resolve_label_groups(
    subject_names: Any,
    behavior_names: Any,
) -> tuple[
    list[tuple[str, str, tuple[int, int, int]]],
    list[str],
    list[str],
    list[str],
    set[str],
]:
    """Load keypoint connection rules and merge user-provided subjects/behaviors."""
    (
        keypoints_connection_rules,
        animal_names_raw,
        behaviors_raw,
        zones_names_raw,
    ) = draw.get_keypoint_connection_rules()
    animal_names = normalize_label_names(animal_names_raw)
    behaviors = normalize_label_names(behaviors_raw)
    zones_names = normalize_label_names(zones_names_raw)

    if subject_names is not None:
        animal_names = extend_unique(animal_names, normalize_label_names(subject_names))
    if behavior_names is not None:
        behaviors = extend_unique(behaviors, normalize_label_names(behavior_names))

    body_parts: set[str] = set()
    for rule in keypoints_connection_rules or ():
        if isinstance(rule, (list, tuple)) and len(rule) >= 2:
            for kp in rule[:2]:
                kp_name = safe_label_str(kp)
                if kp_name is not None:
                    body_parts.add(kp_name)

    return keypoints_connection_rules, animal_names, behaviors, zones_names, body_parts


def normalize_interaction_class(label: str) -> str:
    """Canonicalize left/right interaction label variants."""
    lowered = label.lower()
    if lowered == "rightinteract" or (
        has_label_token(label, "right") and has_label_token(label, "interact")
    ):
        return "RightInteract"
    if lowered == "leftinteract" or (
        has_label_token(label, "left") and has_label_token(label, "interact")
    ):
        return "LeftInteract"
    return label


def is_tracked_subject_label(
    label: str,
    *,
    explicit_subjects: Sequence[str],
    behaviors: Sequence[str],
    zones_names: Sequence[str],
    pure_keypoints: set[str],
) -> bool:
    """Return True when ``label`` represents a tracked animal/subject rather than a behavior, zone, static object, or pure keypoint."""
    normalized = normalize_interaction_class(label)
    if label_in_collection(label, explicit_subjects) or label_in_collection(
        normalized, explicit_subjects
    ):
        return True

    lowered = normalized.lower()
    if (
        lowered in {"grooming", "object_investigation", "leftinteract", "rightinteract"}
        or has_label_token(normalized, "rearing")
        or label_in_collection(normalized, behaviors)
        or label_in_collection(label, behaviors)
    ):
        return False
    if (
        label_in_collection(normalized, zones_names)
        or label_in_collection(label, zones_names)
        or has_label_token(normalized, "zone")
    ):
        return False
    if (
        has_label_token(normalized, "object") and lowered != "object_investigation"
    ) or (lowered in DEFAULT_INTERACT_OBJECT_NAMES):
        return False
    if lowered == "nose" or has_label_token(normalized, "nose"):
        return False
    if label_in_collection(normalized, pure_keypoints) or label_in_collection(
        label, pure_keypoints
    ):
        return False
    return True


def analyze_tracked_subjects(
    df: pd.DataFrame,
    *,
    explicit_subjects: Sequence[str],
    default_animal_names: Sequence[str],
    behaviors: Sequence[str],
    zones_names: Sequence[str],
    pure_keypoints: set[str],
    score_threshold: float,
) -> tuple[Optional[str], set[str], dict[str, int]]:
    """Inspect tracking rows to identify primary subject and multi-instance-per-frame classes."""
    observed_subjects: list[str] = []
    seen_subjects_lower: set[str] = set()
    frame_class_tids: dict[tuple[int, str], set[int]] = {}
    all_tids_by_class: dict[str, set[int]] = {}

    if (
        isinstance(df, pd.DataFrame)
        and not df.empty
        and "instance_name" in df.columns
        and "frame_number" in df.columns
    ):
        for record in df.to_dict(orient="records"):
            frame_idx = safe_int(unwrap_scalar(record.get("frame_number")))
            if frame_idx is None:
                continue
            raw_label = safe_label_str(unwrap_scalar(record.get("instance_name")))
            if raw_label is None:
                continue
            if "class_score" in record:
                parsed_score = safe_float(unwrap_scalar(record.get("class_score")))
                score = parsed_score if parsed_score is not None else float("nan")
            else:
                score = 1.0
            if not passes_score_threshold(score, score_threshold):
                continue

            x1 = safe_float(unwrap_scalar(record.get("x1")))
            y1 = safe_float(unwrap_scalar(record.get("y1")))
            x2 = safe_float(unwrap_scalar(record.get("x2")))
            y2 = safe_float(unwrap_scalar(record.get("y2")))
            raw_cx = safe_float(unwrap_scalar(record.get("cx")))
            raw_cy = safe_float(unwrap_scalar(record.get("cy")))
            has_bbox = all(v is not None for v in (x1, y1, x2, y2))
            has_center = has_bbox or (raw_cx is not None and raw_cy is not None)
            if not has_center:
                continue

            norm_label = normalize_interaction_class(raw_label)
            if not is_tracked_subject_label(
                norm_label,
                explicit_subjects=explicit_subjects,
                behaviors=behaviors,
                zones_names=zones_names,
                pure_keypoints=pure_keypoints,
            ):
                continue

            key = norm_label.lower()
            if key not in seen_subjects_lower:
                seen_subjects_lower.add(key)
                observed_subjects.append(norm_label)

            tid_int = safe_int(unwrap_scalar(record.get("tracking_id")))
            if tid_int is not None and tid_int >= 0:
                frame_class_tids.setdefault((frame_idx, key), set()).add(tid_int)
                all_tids_by_class.setdefault(key, set()).add(tid_int)

    multi_track_classes: set[str] = {
        cls_key for (_, cls_key), tids in frame_class_tids.items() if len(tids) >= 2
    }
    primary_track_id_by_class: dict[str, int] = {
        cls_key: min(all_tids_by_class[cls_key])
        for cls_key in multi_track_classes
        if all_tids_by_class.get(cls_key)
    }

    primary_subject_label: Optional[str] = None
    if explicit_subjects:
        for candidate in explicit_subjects:
            if candidate.lower() in seen_subjects_lower:
                primary_subject_label = candidate
                break
        if primary_subject_label is None:
            primary_subject_label = explicit_subjects[0]
    elif "centroid" in seen_subjects_lower:
        primary_subject_label = "centroid"
    else:
        for candidate in default_animal_names:
            cand_lower = candidate.lower()
            if cand_lower in DEFAULT_INTERACT_OBJECT_NAMES:
                continue
            if cand_lower in seen_subjects_lower:
                primary_subject_label = candidate
                break
        if primary_subject_label is None:
            for obs in observed_subjects:
                obs_lower = obs.lower()
                if any(tok in obs_lower for tok in ("mouse", "mice", "vole")):
                    primary_subject_label = obs
                    break
        if primary_subject_label is None and observed_subjects:
            primary_subject_label = observed_subjects[0]

    return primary_subject_label, multi_track_classes, primary_track_id_by_class


class BehaviorAnalyzer:
    """Analyzes behaviors such as interactions, freezing, and zones for a tracking dataframe."""

    def __init__(
        self,
        df: pd.DataFrame,
        df_motion: Optional[pd.DataFrame],
        subject_animal_name: str,
        left_interact_object: str,
        right_interact_object: str,
    ):
        self.df = df
        self.df_motion = df_motion
        self.subject_animal_name = subject_animal_name
        self.left_interact_object = left_interact_object
        self.right_interact_object = right_interact_object
        self._records_by_frame: dict[int, list[dict[str, Any]]] = {}
        self._mask_by_frame_instance: dict[tuple[int, str], dict[str, Any]] = {}
        self._freezing_lookup: dict[tuple[int, str], bool] = {}
        self.rebuild_index()

    def rebuild_index(self) -> None:
        """Build frame-indexed lookups for O(1) per-frame access."""
        self._records_by_frame = {}
        self._mask_by_frame_instance = {}
        self._freezing_lookup = {}

        if (
            isinstance(self.df, pd.DataFrame)
            and not self.df.empty
            and "frame_number" in self.df.columns
        ):
            for record in self.df.to_dict(orient="records"):
                frame_idx = safe_int(unwrap_scalar(record.get("frame_number")))
                if frame_idx is None:
                    continue
                self._records_by_frame.setdefault(frame_idx, []).append(record)

                inst = safe_label_str(unwrap_scalar(record.get("instance_name")))
                if (
                    inst is not None
                    and (frame_idx, inst) not in self._mask_by_frame_instance
                ):
                    parsed_mask = parse_rle_mask(record.get("segmentation"))
                    if parsed_mask is not None:
                        self._mask_by_frame_instance[(frame_idx, inst)] = parsed_mask

        if (
            isinstance(self.df_motion, pd.DataFrame)
            and not self.df_motion.empty
            and {"frame_number", "instance_name", "freezing"}.issubset(
                self.df_motion.columns
            )
        ):
            for record in self.df_motion[
                ["frame_number", "instance_name", "freezing"]
            ].to_dict(orient="records"):
                frame_idx = safe_int(record.get("frame_number"))
                inst = safe_label_str(record.get("instance_name"))
                freezing_val = safe_float(record.get("freezing"))
                if frame_idx is None or inst is None or freezing_val is None:
                    continue
                key = (frame_idx, inst)
                if key not in self._freezing_lookup:
                    self._freezing_lookup[key] = freezing_val > 0.0

    def get_bbox(self, frame_number: int) -> list[dict[str, Any]]:
        frame_idx = safe_int(frame_number)
        if frame_idx is None:
            return []
        return self._records_by_frame.get(frame_idx, [])

    def is_freezing(self, frame_number: int, instance_name: str) -> bool:
        frame_idx = safe_int(frame_number)
        inst = safe_label_str(instance_name)
        if frame_idx is None or inst is None:
            return False
        return self._freezing_lookup.get((frame_idx, inst), False)

    @staticmethod
    def animal_in_zone(animal_mask: Any, zone_mask: Any, threshold: float) -> bool:
        if animal_mask is not None and zone_mask is not None:
            try:
                overlap = float(
                    mask_util.iou([animal_mask], [zone_mask], [0]).flatten()[0]
                )
            except Exception:
                logger.debug("Failed computing animal/zone IoU", exc_info=True)
                return False
            return overlap > threshold
        return False

    def keypoint_in_body_mask(
        self,
        frame_number: int,
        keypoint_name: str,
        animal_name: Optional[str] = None,
    ) -> bool:
        if animal_name is None:
            animal_name = self.subject_animal_name

        frame_idx = safe_int(frame_number)
        body_key = safe_label_str(animal_name)
        kp_key = safe_label_str(keypoint_name)
        if frame_idx is None or body_key is None or kp_key is None:
            return False

        body_seg = self._mask_by_frame_instance.get((frame_idx, body_key))
        keypoint_seg = self._mask_by_frame_instance.get((frame_idx, kp_key))
        if body_seg and keypoint_seg:
            try:
                overlap = float(
                    mask_util.iou([body_seg], [keypoint_seg], [0]).flatten()[0]
                )
                return overlap > 0.0
            except Exception:
                logger.debug("Failed computing keypoint/body IoU", exc_info=True)
        return False

    def left_right_interact(
        self,
        fn: int,
        subject_instance: str = "subject_vole",
        left_instance: str = "left_vole",
        right_instance: str = "right_vole",
    ) -> tuple[float, float]:
        frame_idx = safe_int(fn)
        if frame_idx is None:
            return 0.0, 0.0

        subject_seg = self._mask_by_frame_instance.get((frame_idx, subject_instance))
        if not subject_seg:
            return 0.0, 0.0

        left_interact = 0.0
        right_interact = 0.0

        left_seg = self._mask_by_frame_instance.get((frame_idx, left_instance))
        if left_seg:
            try:
                left_interact = float(
                    mask_util.iou([left_seg], [subject_seg], [0]).flatten()[0]
                )
            except Exception:
                logger.debug("Failed computing left interaction IoU", exc_info=True)

        right_seg = self._mask_by_frame_instance.get((frame_idx, right_instance))
        if right_seg:
            try:
                right_interact = float(
                    mask_util.iou([right_seg], [subject_seg], [0]).flatten()[0]
                )
            except Exception:
                logger.debug("Failed computing right interaction IoU", exc_info=True)

        return left_interact, right_interact


# Backward-compatible underscore aliases used by glitter.py and external callers/tests.
_label_tokens = label_tokens
_has_label_token = has_label_token
_passes_score_threshold = passes_score_threshold
_normalize_label_names = normalize_label_names
_extend_unique = extend_unique
_label_in_collection = label_in_collection
_load_default_keypoint_names = load_default_keypoint_names
_resolve_label_groups = resolve_label_groups
_normalize_interaction_class = normalize_interaction_class
_parse_rle_mask = parse_rle_mask
_safe_float = safe_float
_safe_int = safe_int
_safe_label_str = safe_label_str
_unwrap_scalar = unwrap_scalar
_shape_to_flat_polygon = shape_to_flat_polygon
_compile_zone_masks = compile_zone_masks
_resolve_zone_info = resolve_zone_info
_is_tracked_subject_label = is_tracked_subject_label
_analyze_tracked_subjects = analyze_tracked_subjects
