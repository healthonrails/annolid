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


def is_zone_shape_payload(shape: Mapping[str, Any] | None) -> bool:
    """Return True when a LabelMe-style shape payload semantically represents a zone."""
    if not isinstance(shape, Mapping):
        return False

    flags = shape.get("flags")
    if not isinstance(flags, Mapping):
        flags = {}

    semantic_type = (
        str(flags.get("semantic_type") or shape.get("semantic_type") or "")
        .strip()
        .lower()
    )
    if semantic_type == "zone":
        return True

    shape_category = (
        str(flags.get("shape_category") or shape.get("shape_category") or "")
        .strip()
        .lower()
    )
    if shape_category == "zone":
        return True

    if bool(flags.get("zone")):
        return True

    zone_kind = flags.get("zone_kind") or shape.get("zone_kind")
    if isinstance(zone_kind, str) and zone_kind.strip():
        return True

    zone_label = flags.get("zone_label") or shape.get("zone_label")
    if isinstance(zone_label, str) and zone_label.strip():
        return True

    label_text = str(shape.get("label") or "").strip()
    description_text = str(shape.get("description") or "").strip()
    return _has_zone_token(label_text) or _has_zone_token(description_text)
