from __future__ import annotations

import re
from typing import Any, Mapping

_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_ZONE_TOKEN_RE = re.compile(r"(?:^|[^a-z])zones?(?:$|[^a-z])")


def _has_zone_token(text: str) -> bool:
    if not text:
        return False
    split_camel = _CAMEL_BOUNDARY_RE.sub(" ", text).lower()
    return bool(_ZONE_TOKEN_RE.search(split_camel))


def _coerce_flag_bool(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, bool) or (
        type(value).__module__ == "numpy" and type(value).__name__ in ("bool", "bool_")
    ):
        return bool(value)
    if isinstance(value, int):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return False


def _get_shape_attr(shape: Any, key: str, default: Any = None) -> Any:
    if isinstance(shape, Mapping):
        return shape.get(key, default)
    return getattr(shape, key, default)


def is_zone_shape_payload(shape: Any) -> bool:
    """Return True when a LabelMe dict or GUI ``Shape`` semantically represents a zone."""
    if shape is None:
        return False
    if not isinstance(shape, Mapping) and not (
        hasattr(shape, "label") or hasattr(shape, "flags")
    ):
        return False

    raw_flags = _get_shape_attr(shape, "flags")
    flags = raw_flags if isinstance(raw_flags, Mapping) else {}
    raw_other = _get_shape_attr(shape, "other_data")
    if not isinstance(raw_other, Mapping):
        raw_other = _get_shape_attr(shape, "otherData")
    other = raw_other if isinstance(raw_other, Mapping) else {}

    def _first_val(key: str) -> Any:
        for src in (flags, other):
            if key in src and src.get(key) is not None:
                return src.get(key)
        val = _get_shape_attr(shape, key)
        return val

    semantic_type = str(_first_val("semantic_type") or "").strip().lower()
    if semantic_type:
        return semantic_type == "zone"

    shape_category = str(_first_val("shape_category") or "").strip().lower()
    if shape_category:
        return shape_category == "zone"

    if _coerce_flag_bool(flags.get("zone")) or _coerce_flag_bool(other.get("zone")):
        return True

    zone_kind = _first_val("zone_kind")
    if isinstance(zone_kind, str) and zone_kind.strip():
        return True

    zone_label = _first_val("zone_label")
    if isinstance(zone_label, str) and zone_label.strip():
        return True

    label_text = str(_get_shape_attr(shape, "label") or "").strip()
    description_text = str(_get_shape_attr(shape, "description") or "").strip()
    return _has_zone_token(label_text) or _has_zone_token(description_text)
