"""Canonical LabelMe shape identity parsing for instance & keypoint resolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple

from annolid.annotation.pose_schema import PoseSchema
from annolid.annotation.shape_io import normalize_group_id
from annolid.utils.body_part_shapes import (
    extract_body_part_label,
    extract_body_part_parent_instance,
    is_body_part_shape_payload,
)

INSTANCE_IDENTITY_KEYS: Tuple[str, ...] = (
    "instance_label",
    "parent_instance",
    "instance_name",
)
KEYPOINT_IDENTITY_KEYS: Tuple[str, ...] = (
    "display_label",
    "part_label",
    "body_part",
)


@dataclass(frozen=True)
class ShapeIdentity:
    """Parsed explicit identity fields extracted from a LabelMe shape payload."""

    instance: str
    keypoint: str
    group_id: Optional[int]
    raw_label: str


def _parse_group_id(shape: Mapping[str, Any]) -> Optional[int]:
    return normalize_group_id(shape.get("group_id"))


def _extract_first_field(
    shape: Mapping[str, Any],
    flags: Mapping[str, Any],
    keys: Tuple[str, ...],
) -> str:
    other = shape.get("other_data")
    if not isinstance(other, Mapping):
        other = shape.get("otherData")
    other_map = other if isinstance(other, Mapping) else {}
    for key in keys:
        val = shape.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        fval = flags.get(key)
        if isinstance(fval, str) and fval.strip():
            return fval.strip()
        oval = other_map.get(key)
        if isinstance(oval, str) and oval.strip():
            return oval.strip()
    return ""


def parse_shape_identity(
    shape: Mapping[str, Any],
    *,
    payload_instance: str = "",
    pose_schema: Optional[PoseSchema] = None,
    include_body_part_payload: bool = True,
) -> ShapeIdentity:
    """Extract explicit ``(instance, keypoint, group_id, raw_label)`` from a LabelMe shape.

    Does not invent a fallback instance name (e.g. ``instance_0``); callers that
    require a guaranteed instance name should use :func:`resolve_point_shape_identity`.
    """
    gid = _parse_group_id(shape)
    flags = shape.get("flags") if isinstance(shape.get("flags"), Mapping) else {}
    raw_label = str(shape.get("label") or "").strip()

    explicit_instance = _extract_first_field(shape, flags, INSTANCE_IDENTITY_KEYS)
    explicit_kp = _extract_first_field(shape, flags, KEYPOINT_IDENTITY_KEYS)

    if explicit_instance and explicit_kp:
        return ShapeIdentity(
            instance=explicit_instance,
            keypoint=explicit_kp,
            group_id=gid,
            raw_label=raw_label,
        )

    if pose_schema is not None and raw_label:
        stripped_inst, stripped_kp = pose_schema.strip_instance_prefix(raw_label)
        if stripped_inst and stripped_kp:
            return ShapeIdentity(
                instance=explicit_instance or stripped_inst,
                keypoint=explicit_kp or stripped_kp,
                group_id=gid,
                raw_label=raw_label,
            )
        # When PoseSchema lists canonical keypoints without pre-enumerated
        # instance names (e.g., FastPose multi-animal outputs like
        # ``mouse_1_nose`` or ``track_2_tail_base``), match exact keypoints
        # first and otherwise strip the longest known keypoint suffix.
        known_kps: list[str] = []
        seen_kps: set[str] = set()
        for raw_kp in list(pose_schema.keypoints or ()):
            _kp_inst, base_kp = pose_schema.strip_instance_prefix(str(raw_kp or ""))
            cand = str(base_kp or "").strip()
            if cand and cand.lower() not in seen_kps:
                seen_kps.add(cand.lower())
                known_kps.append(cand)
        if known_kps:
            lower_raw = raw_label.lower()
            exact_kp = next((kp for kp in known_kps if kp.lower() == lower_raw), None)
            if exact_kp is not None:
                return ShapeIdentity(
                    instance=explicit_instance,
                    keypoint=explicit_kp or exact_kp,
                    group_id=gid,
                    raw_label=raw_label,
                )
            for kp in sorted(known_kps, key=len, reverse=True):
                kp_lower = kp.lower()
                if len(lower_raw) <= len(kp_lower) + 1:
                    continue
                if lower_raw.endswith(kp_lower):
                    sep_idx = len(raw_label) - len(kp) - 1
                    if raw_label[sep_idx] in ("_", "-", ":", "|", " "):
                        prefix = raw_label[:sep_idx].strip("_-:| ")
                        if prefix:
                            return ShapeIdentity(
                                instance=explicit_instance or prefix,
                                keypoint=explicit_kp or kp,
                                group_id=gid,
                                raw_label=raw_label,
                            )

    if ":" in raw_label:
        prefix, rest = raw_label.split(":", 1)
        if prefix.strip() and rest.strip():
            return ShapeIdentity(
                instance=explicit_instance or prefix.strip(),
                keypoint=explicit_kp or rest.strip(),
                group_id=gid,
                raw_label=raw_label,
            )

    inst_hint = explicit_instance or str(payload_instance or "").strip()
    if inst_hint and raw_label and not explicit_kp:
        if raw_label.lower().startswith(inst_hint.lower()) and len(raw_label) > len(
            inst_hint
        ):
            suffix = raw_label[len(inst_hint) :]
            if suffix and suffix[0] in ("_", "-", ":", "|", " "):
                trimmed = suffix.lstrip("_-:| ").strip()
                if trimmed:
                    return ShapeIdentity(
                        instance=inst_hint,
                        keypoint=trimmed,
                        group_id=gid,
                        raw_label=raw_label,
                    )

    if include_body_part_payload and is_body_part_shape_payload(shape):
        bp_parent = explicit_instance or extract_body_part_parent_instance(shape)
        bp_part = explicit_kp or extract_body_part_label(shape) or raw_label
        if bp_parent and bp_part:
            return ShapeIdentity(
                instance=bp_parent,
                keypoint=bp_part,
                group_id=gid,
                raw_label=raw_label,
            )

    return ShapeIdentity(
        instance=explicit_instance,
        keypoint=explicit_kp,
        group_id=gid,
        raw_label=raw_label,
    )


def resolve_point_shape_identity(
    shape: Mapping[str, Any],
    *,
    payload_instance: str = "",
    pose_schema: Optional[PoseSchema] = None,
    default_instance: str = "instance_0",
) -> Tuple[str, str, Optional[int]]:
    """Resolve ``(instance_name, keypoint_name, group_id)`` with deterministic fallbacks."""
    identity = parse_shape_identity(
        shape,
        payload_instance=payload_instance,
        pose_schema=pose_schema,
        include_body_part_payload=False,
    )
    if identity.instance and identity.keypoint:
        return identity.instance, identity.keypoint, identity.group_id

    resolved_inst = identity.instance
    if not resolved_inst:
        bp_parent = extract_body_part_parent_instance(shape)
        if bp_parent:
            resolved_inst = bp_parent
    if not resolved_inst and identity.group_id is not None:
        resolved_inst = f"instance_{identity.group_id}"
    if not resolved_inst and payload_instance:
        resolved_inst = str(payload_instance).strip()
    if not resolved_inst:
        resolved_inst = default_instance

    resolved_kp = (
        identity.keypoint or extract_body_part_label(shape) or identity.raw_label
    )
    return resolved_inst, resolved_kp, identity.group_id


def resolve_keypoint_identity(
    shape: Mapping[str, Any],
    pose_schema: Optional[PoseSchema] = None,
) -> Tuple[Optional[str], str]:
    """Resolve ``(optional_instance, canonical_keypoint_name)`` for COCO keypoint export."""
    identity = parse_shape_identity(
        shape,
        payload_instance="",
        pose_schema=pose_schema,
        include_body_part_payload=False,
    )
    return (identity.instance or None), (identity.keypoint or identity.raw_label)


__all__ = [
    "INSTANCE_IDENTITY_KEYS",
    "KEYPOINT_IDENTITY_KEYS",
    "ShapeIdentity",
    "parse_shape_identity",
    "resolve_keypoint_identity",
    "resolve_point_shape_identity",
]
