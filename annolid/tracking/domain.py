"""Domain models for combined keypoint and mask tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, Iterable, List, MutableMapping, Optional, Sequence, Tuple

import numpy as np


KEYPOINT_DELIMITER = ""
MASK_SUFFIX = ""

KeypointPayload = Dict[str, object]
MaskPolygon = List[Tuple[float, float]]


@dataclass(slots=True)
class MaskResult:
    """Result returned by Cutie mask propagation for a single instance."""

    instance_label: str
    mask_bitmap: np.ndarray
    polygon: List[Tuple[float, float]]
    confidence: float = 1.0
    is_fallback: bool = False


def normalize_group_id(value: Any) -> Optional[int]:
    """Normalize a LabelMe ``group_id`` into an ``int`` (or ``None`` if invalid)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        if math.isfinite(fv) and fv.is_integer():
            return int(fv)
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.startswith(("+", "-")):
        digits = text[1:]
        if digits.isascii() and digits.isdigit():
            return int(text)
        return None
    if text.isascii() and text.isdigit():
        return int(text)
    return None


def next_group_id(used_gids: Iterable[int], *, start: int = 0) -> int:
    """Return the lowest non-negative integer ``>= start`` not in ``used_gids``."""
    used = {int(g) for g in used_gids}
    candidate = max(0, int(start))
    while candidate in used:
        candidate += 1
    return candidate


def combine_labels(instance_label: str, keypoint_label: str) -> str:
    """Join instance/keypoint names while avoiding redundant duplicates."""

    instance_label = (instance_label or "").strip()
    keypoint_label = (keypoint_label or "").strip()

    if KEYPOINT_DELIMITER:
        if instance_label and keypoint_label:
            return f"{instance_label}{KEYPOINT_DELIMITER}{keypoint_label}"
        return instance_label or keypoint_label

    if not instance_label:
        return keypoint_label
    if not keypoint_label:
        return instance_label
    if instance_label == keypoint_label:
        return keypoint_label
    return f"{instance_label}{keypoint_label}"


@dataclass(slots=True)
class KeypointState:
    """Represents the most recent state of a tracked keypoint."""

    key: str
    instance_label: str
    label: str
    x: float
    y: float
    visible: bool = True
    confidence: float = 1.0
    velocity_x: float = 0.0
    velocity_y: float = 0.0
    misses: int = 0
    quality: float = 1.0
    storage_label_override: Optional[str] = None
    group_id: Optional[int | str] = None

    def to_tracker_payload(self) -> KeypointPayload:
        """Convert to the payload expected by the Dino tracker."""
        return {
            "id": self.key,
            "label": self.storage_label,
            "x": float(self.x),
            "y": float(self.y),
            "visible": bool(self.visible),
            "quality": float(self.quality),
        }

    @property
    def storage_label(self) -> str:
        """Stable label used for JSON serialization to avoid collisions."""
        if self.storage_label_override:
            return str(self.storage_label_override)
        return combine_labels(self.instance_label, self.label)

    def update(
        self,
        *,
        x: float,
        y: float,
        visible: bool = True,
        confidence: Optional[float] = None,
        velocity: Optional[Tuple[float, float]] = None,
        misses: Optional[int] = None,
        quality: Optional[float] = None,
    ) -> None:
        self.x = float(x)
        self.y = float(y)
        self.visible = bool(visible)
        if confidence is not None:
            self.confidence = float(confidence)
        if velocity is not None:
            self.velocity_x = float(velocity[0])
            self.velocity_y = float(velocity[1])
        if misses is not None:
            self.misses = int(misses)
        if quality is not None:
            self.quality = float(quality)


@dataclass(slots=True)
class BodyPartState:
    """Represents a segmented anatomical body part inside a parent InstanceState."""

    part_label: str
    instance_label: str
    polygon: MaskPolygon
    mask_bitmap: Optional[np.ndarray] = None
    confidence: float = 1.0
    area_ratio: Optional[float] = None
    group_id: Optional[int | str] = None
    storage_label_override: Optional[str] = None


@dataclass
class InstanceState:
    """Encapsulates keypoints, mask, and optional intra-instance body parts."""

    label: str
    keypoints: Dict[str, KeypointState] = field(default_factory=dict)
    body_parts: Dict[str, BodyPartState] = field(default_factory=dict)
    mask_bitmap: Optional[np.ndarray] = None
    polygon: Optional[MaskPolygon] = None
    last_updated_frame: Optional[int] = None
    group_id: Optional[int | str] = None
    mask_label_override: Optional[str] = None

    def upsert_keypoint(self, keypoint: KeypointState) -> None:
        self.keypoints[keypoint.key] = keypoint

    def upsert_keypoints(self, keypoints: Sequence[KeypointState]) -> None:
        for kp in keypoints:
            self.upsert_keypoint(kp)

    def upsert_body_part(self, body_part: BodyPartState) -> None:
        self.body_parts[body_part.part_label] = body_part

    def set_mask(
        self, *, bitmap: Optional[np.ndarray], polygon: Optional[MaskPolygon]
    ) -> None:
        self.mask_bitmap = bitmap if bitmap is None else np.asarray(bitmap)
        self.polygon = list(polygon) if polygon is not None else None

    def to_tracker_payload(self) -> List[KeypointPayload]:
        return [kp.to_tracker_payload() for kp in self.keypoints.values()]


@dataclass
class InstanceRegistry:
    """State container for all instances in the current tracking session."""

    instances: MutableMapping[str, InstanceState] = field(default_factory=dict)
    _keypoint_index: Dict[str, Tuple[str, str]] = field(
        default_factory=dict, init=False
    )

    def __post_init__(self) -> None:
        for inst_label, inst in self.instances.items():
            for kp_key in inst.keypoints:
                self._keypoint_index[kp_key] = (inst_label, kp_key)

    def ensure_instance(self, label: str) -> InstanceState:
        if label not in self.instances:
            self.instances[label] = InstanceState(label=label)
        return self.instances[label]

    def register_keypoint(self, keypoint: KeypointState) -> None:
        existing_loc = self._keypoint_index.get(keypoint.key)
        if existing_loc is not None:
            old_inst_label, old_kp_key = existing_loc
            if old_inst_label != keypoint.instance_label:
                old_inst = self.instances.get(old_inst_label)
                if old_inst is not None:
                    old_inst.keypoints.pop(old_kp_key, None)
        instance = self.ensure_instance(keypoint.instance_label)
        instance.upsert_keypoint(keypoint)
        self._keypoint_index[keypoint.key] = (instance.label, keypoint.key)

    def register_keypoints(self, keypoints: Sequence[KeypointState]) -> None:
        for keypoint in keypoints:
            self.register_keypoint(keypoint)

    def get_keypoint(self, key: str) -> Optional[KeypointState]:
        location = self._keypoint_index.get(key)
        if location is not None:
            instance_label, keypoint_key = location
            inst = self.instances.get(instance_label)
            if inst is not None:
                found = inst.keypoints.get(keypoint_key)
                if found is not None:
                    return found
        # Fallback scan if keypoints were inserted directly via InstanceState.upsert_keypoint.
        for inst_label, inst in self.instances.items():
            found = inst.keypoints.get(key)
            if found is not None:
                self._keypoint_index[key] = (inst_label, key)
                return found
        return None

    def keypoint_payload(self) -> List[KeypointPayload]:
        payload: List[KeypointPayload] = []
        for instance in self.instances.values():
            payload.extend(instance.to_tracker_payload())
        return payload

    def apply_tracker_results(
        self, results: Iterable[KeypointPayload], frame_number: Optional[int] = None
    ) -> None:
        for result in results:
            if not isinstance(result, dict) or "id" not in result:
                continue
            key = str(result["id"])
            keypoint = self.get_keypoint(key)
            if keypoint is None:
                continue
            raw_x = result.get("x")
            raw_y = result.get("y")
            new_x = keypoint.x
            new_y = keypoint.y
            if raw_x is not None and raw_y is not None:
                try:
                    fx = float(raw_x)
                    fy = float(raw_y)
                except (TypeError, ValueError):
                    fx, fy = math.nan, math.nan
                if math.isfinite(fx) and math.isfinite(fy):
                    new_x, new_y = fx, fy

            raw_vis = result.get("visible")
            new_vis = keypoint.visible if raw_vis is None else bool(raw_vis)

            velocity = None
            raw_vel = result.get("velocity")
            if raw_vel is not None:
                try:
                    vx, vy = raw_vel
                    fvx, fvy = float(vx), float(vy)
                    if math.isfinite(fvx) and math.isfinite(fvy):
                        velocity = (fvx, fvy)
                except (TypeError, ValueError):
                    velocity = None

            raw_conf = result.get("confidence")
            conf_val: Optional[float] = None
            if raw_conf is not None:
                try:
                    fc = float(raw_conf)
                    if math.isfinite(fc):
                        conf_val = fc
                except (TypeError, ValueError):
                    conf_val = None

            raw_qual = result.get("quality")
            qual_val: Optional[float] = None
            if raw_qual is not None:
                try:
                    fq = float(raw_qual)
                    if math.isfinite(fq):
                        qual_val = fq
                except (TypeError, ValueError):
                    qual_val = None

            raw_misses = result.get("misses")
            misses_val: Optional[int] = None
            if raw_misses is not None:
                try:
                    misses_val = max(0, int(raw_misses))
                except (TypeError, ValueError):
                    misses_val = None

            keypoint.update(
                x=new_x,
                y=new_y,
                visible=new_vis,
                confidence=conf_val,
                velocity=velocity,
                misses=misses_val,
                quality=qual_val,
            )
            instance = self.instances[keypoint.instance_label]
            instance.last_updated_frame = frame_number

    def instances_with_masks(self) -> List[InstanceState]:
        return [
            instance
            for instance in self.instances.values()
            if bool(instance.polygon)
            or (instance.mask_bitmap is not None and bool(np.any(instance.mask_bitmap)))
        ]

    def __iter__(self):  # pragma: no cover - convenience
        return iter(self.instances.values())
