from __future__ import annotations

from enum import IntEnum
import math
from typing import Any, Mapping, MutableMapping, Optional


class KeypointVisibility(IntEnum):
    """YOLO/COCO-style keypoint visibility.

    - 0: not labeled / missing
    - 1: labeled but occluded
    - 2: labeled and visible
    """

    MISSING = 0
    OCCLUDED = 1
    VISIBLE = 2


FLAG_KP_VISIBLE = "kp_visible"
FLAG_KP_VISIBILITY = "kp_visibility"
LEGACY_FLAG_VISIBILITY = "visibility"
LEGACY_FLAG_VISIBLE = "visible"

_STRING_VISIBILITY_TOKENS = {
    "missing": int(KeypointVisibility.MISSING),
    "unlabeled": int(KeypointVisibility.MISSING),
    "not_labeled": int(KeypointVisibility.MISSING),
    "occluded": int(KeypointVisibility.OCCLUDED),
    "false": int(KeypointVisibility.OCCLUDED),
    "no": int(KeypointVisibility.OCCLUDED),
    "hidden": int(KeypointVisibility.OCCLUDED),
    "visible": int(KeypointVisibility.VISIBLE),
    "true": int(KeypointVisibility.VISIBLE),
    "yes": int(KeypointVisibility.VISIBLE),
}


def normalize_visibility(value: object) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(KeypointVisibility.VISIBLE if value else KeypointVisibility.OCCLUDED)

    def _from_number(num: float) -> Optional[int]:
        if not math.isfinite(num):
            return None
        rounded = round(float(num))
        # Only accept integer-like inputs (0/1/2). This prevents floating-point
        # confidences (e.g. 0.54) stored in LabelMe `description` from being
        # misinterpreted as "missing" (0).
        if abs(float(num) - float(rounded)) > 1e-6:
            return None
        v = int(rounded)
        return v if v in (0, 1, 2) else None

    if isinstance(value, int):
        return int(value) if int(value) in (0, 1, 2) else None
    if isinstance(value, float):
        return _from_number(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        token = _STRING_VISIBILITY_TOKENS.get(text.lower())
        if token is not None:
            return token
        try:
            return _from_number(float(text))
        except ValueError:
            return None
    return None


def visibility_from_flags(flags: object) -> Optional[int]:
    if not isinstance(flags, Mapping):
        return None
    for key in (
        FLAG_KP_VISIBILITY,
        LEGACY_FLAG_VISIBILITY,
        FLAG_KP_VISIBLE,
        LEGACY_FLAG_VISIBLE,
    ):
        if key in flags:
            v = normalize_visibility(flags.get(key))
            if v is not None:
                return v
    return None


def visibility_from_labelme_shape(shape: Mapping[str, Any]) -> Optional[int]:
    flags = shape.get("flags")
    v = visibility_from_flags(flags)
    if v is not None:
        return v
    # Some pipelines move non-boolean metadata out of `flags` to keep LabelMe
    # compatible. Accept visibility stored directly on the shape as well.
    v = visibility_from_flags(shape)
    if v is not None:
        return v
    # Legacy: some pipelines stored YOLO visibility in `description`.
    return normalize_visibility(shape.get("description"))


def ensure_flags(flags: object) -> MutableMapping[str, Any]:
    if isinstance(flags, MutableMapping):
        return flags
    if isinstance(flags, Mapping):
        return dict(flags)
    return {}


def set_visibility_flags(flags: MutableMapping[str, Any], visibility: int) -> None:
    v = normalize_visibility(visibility)
    if v is None:
        raise ValueError(f"Unsupported visibility value: {visibility!r}")
    flags[FLAG_KP_VISIBILITY] = int(v)
    flags[FLAG_KP_VISIBLE] = bool(v == KeypointVisibility.VISIBLE)


def keypoint_visibility_from_shape_object(shape: object) -> int:
    flags = ensure_flags(getattr(shape, "flags", None))
    v = visibility_from_flags(flags)
    if v is not None:
        return int(v)
    other = getattr(shape, "other_data", None)
    if isinstance(other, Mapping):
        v = visibility_from_flags(other)
        if v is not None:
            return int(v)
    desc = getattr(shape, "description", None)
    v = normalize_visibility(desc)
    if v is not None:
        return int(v)
    return int(KeypointVisibility.VISIBLE)


def set_keypoint_visibility_on_shape_object(shape: object, visibility: int) -> None:
    flags = ensure_flags(getattr(shape, "flags", None))
    set_visibility_flags(flags, visibility)
    setattr(shape, "flags", dict(flags))
