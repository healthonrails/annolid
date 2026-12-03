"""Pure helpers for grouping and merging partial pose instances on a frame.

Merges two partial pose instances (a *survivor* and a *donor*) into one
complete pose instance while preserving:

- Survivor keypoints on conflict (preferring visible over occluded; filling
  missing or occluded survivor keypoints from donor keypoints),
- Survivor naming convention (``instance:kp``, ``instance_kp``, or bare ``kp``
  with ``group_id`` / metadata),
- Object-identity-based donor removal (never value-equality removal, preventing
  accidental deletion of the survivor when a donor shares identical data),
- All non-point shapes (polygons, zones, boxes) and unrelated pose instances.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Iterable, Sequence

from annolid.annotation.keypoint_visibility import (
    keypoint_visibility_from_shape_object,
)
from annolid.annotation.pose_schema import PoseSchema

logger = logging.getLogger(__name__)

__all__ = [
    "PoseInstanceGroup",
    "PoseInstanceMergeResult",
    "group_pose_instance_shapes",
    "merge_pose_instance_shapes",
]


@dataclass(frozen=True)
class PoseInstanceGroup:
    """Point shapes grouped into a single pose instance on one frame."""

    bucket_key: tuple[str, str | None]
    instance_label: str
    group_id: Any
    shapes: tuple[Any, ...]
    keypoint_map: dict[str, Any]

    @property
    def display_name(self) -> str:
        n_pts = len(self.shapes)
        unit = "pt" if n_pts == 1 else "pts"
        if (
            self.group_id not in (None, "")
            and str(self.group_id) != self.instance_label
        ):
            return f"{self.instance_label} [group {self.group_id}] ({n_pts} {unit})"
        return f"{self.instance_label} ({n_pts} {unit})"


@dataclass(frozen=True)
class PoseInstanceMergeResult:
    """Result of merging a donor pose instance into a survivor pose instance."""

    shapes: list[Any]
    survivor_label: str
    donor_label: str
    adopted_keypoints: tuple[str, ...]
    kept_survivor_keypoints: tuple[str, ...]
    removed_donor_count: int
    adopted_shapes: tuple[Any, ...]


def _known_keypoints_lower(pose_schema: PoseSchema | None) -> dict[str, str]:
    if pose_schema is None:
        return {}
    known: dict[str, str] = {}
    for kp in list(getattr(pose_schema, "keypoints", ()) or ()):
        text = str(kp or "").strip()
        if text:
            known.setdefault(text.lower(), text)
    for raw_a, raw_b in list(getattr(pose_schema, "edges", ()) or ()):
        for raw in (raw_a, raw_b):
            _inst, base = pose_schema.strip_instance_prefix(str(raw or ""))
            if base:
                known.setdefault(base.lower(), base)
    return known


def _resolve_point_shape(
    shape: Any,
    candidate_labels: set[str],
    known_kps_lower: dict[str, str],
    pose_schema: PoseSchema | None,
) -> tuple[tuple[str, str | None], str, str, str] | None:
    """Resolve a point shape to ``(bucket_key, inst_label, kp_label, delimiter)``."""
    if str(getattr(shape, "shape_type", "") or "").lower() != "point":
        return None
    points = getattr(shape, "points", None) or []
    if not points:
        return None

    raw_label = str(getattr(shape, "label", "") or "").strip()
    group_id = getattr(shape, "group_id", None)
    gid_key = str(group_id) if group_id not in (None, "") else None
    sep = (
        getattr(pose_schema, "instance_separator", "_") or "_"
        if pose_schema is not None
        else "_"
    )

    inst_label: str | None = None
    kp_label: str | None = None
    delimiter = ""

    # 1. Explicit metadata.
    for container in (
        getattr(shape, "flags", None),
        getattr(shape, "other_data", None),
    ):
        if not isinstance(container, dict):
            continue
        if not inst_label:
            for key in ("instance_label", "parent_instance", "instance_name"):
                val = container.get(key)
                if isinstance(val, str) and val.strip():
                    inst_label = val.strip()
                    break
        if not kp_label:
            for key in ("display_label", "part_label", "body_part"):
                val = container.get(key)
                if isinstance(val, str) and val.strip():
                    kp_label = known_kps_lower.get(val.strip().lower(), val.strip())
                    break

    # 2. Detect delimiter from raw label when prefixing is used.
    if ":" in raw_label:
        left, right = raw_label.split(":", 1)
        if left.strip() and right.strip():
            inst_label = inst_label or left.strip()
            kp_label = kp_label or known_kps_lower.get(
                right.strip().lower(), right.strip()
            )
            delimiter = ":"

    # 3. Try PoseSchema instance prefix parsing.
    if (not inst_label or not kp_label) and pose_schema is not None:
        try:
            inst_s, base_s = pose_schema.strip_instance_prefix(raw_label)
            if inst_s and base_s:
                inst_label = inst_label or inst_s
                kp_label = kp_label or known_kps_lower.get(base_s.lower(), base_s)
                if not delimiter:
                    delimiter = sep
        except (AttributeError, TypeError, ValueError):
            logger.debug(
                "PoseSchema.strip_instance_prefix failed for label %r",
                raw_label,
                exc_info=True,
            )

    # 4. Candidate non-point labels prefix match.
    lower_raw = raw_label.lower()
    if not inst_label:
        for cand in sorted(candidate_labels, key=len, reverse=True):
            if not cand:
                continue
            if lower_raw.startswith(cand.lower()) and len(raw_label) > len(cand):
                ch = raw_label[len(cand)]
                if ch in ("_", "-", ":", "|", " "):
                    inst_label = cand
                    suffix = raw_label[len(cand) + 1 :].strip()
                    if suffix:
                        kp_label = kp_label or known_kps_lower.get(
                            suffix.lower(), suffix
                        )
                        delimiter = delimiter or ch
                    break

    # 5. Known keypoint suffix match (e.g. "mouse_1_nose").
    if (not inst_label or not kp_label) and known_kps_lower:
        if lower_raw in known_kps_lower:
            kp_label = kp_label or known_kps_lower[lower_raw]
        else:
            for kp_low in sorted(known_kps_lower.keys(), key=len, reverse=True):
                for delim in (sep, "_", "-", ":", "|", " "):
                    token = f"{delim}{kp_low}"
                    if lower_raw.endswith(token) and len(raw_label) > len(token):
                        prefix = raw_label[: -len(token)].strip()
                        if prefix:
                            inst_label = inst_label or prefix
                            kp_label = kp_label or known_kps_lower[kp_low]
                            delimiter = delimiter or delim
                            break
                if inst_label and kp_label:
                    break

    if not inst_label:
        inst_label = str(group_id) if group_id not in (None, "") else "object"
    if not kp_label:
        if (
            raw_label.lower().startswith(inst_label.lower())
            and len(raw_label) > len(inst_label)
            and raw_label[len(inst_label)] in ("_", "-", ":", "|", " ")
        ):
            delimiter = delimiter or raw_label[len(inst_label)]
            kp_label = raw_label[len(inst_label) + 1 :].strip()
        else:
            kp_label = raw_label
    if not kp_label:
        return None

    # Re-detect delimiter if inst_label came from metadata and raw_label is prefixed.
    if (
        not delimiter
        and raw_label.lower().startswith(inst_label.lower())
        and len(raw_label) > len(inst_label)
        and raw_label[len(inst_label)] in ("_", "-", ":", "|", " ")
    ):
        delimiter = raw_label[len(inst_label)]

    kp_canonical = known_kps_lower.get(kp_label.lower(), kp_label)
    bucket_key = (inst_label, gid_key)
    return bucket_key, inst_label, kp_canonical, delimiter


def group_pose_instance_shapes(
    shapes: Sequence[Any],
    *,
    pose_schema: PoseSchema | None = None,
    candidate_labels: Iterable[str] | None = None,
) -> list[PoseInstanceGroup]:
    """Group point shapes on a frame into ordered pose instances."""
    resolved_candidates = {
        str(getattr(s, "label", "") or "").strip()
        for s in shapes
        if str(getattr(s, "shape_type", "") or "").lower() != "point"
    }
    if candidate_labels is not None:
        for lbl in candidate_labels:
            text = str(lbl or "").strip()
            if text:
                resolved_candidates.add(text)
    resolved_candidates.discard("")
    known_kps_lower = _known_keypoints_lower(pose_schema)

    ordered_keys: list[tuple[str, str | None]] = []
    bucket_shapes: dict[tuple[str, str | None], list[Any]] = {}
    bucket_inst_label: dict[tuple[str, str | None], str] = {}
    bucket_group_id: dict[tuple[str, str | None], Any] = {}
    bucket_kp_map: dict[tuple[str, str | None], dict[str, Any]] = {}

    for shape in shapes:
        resolved = _resolve_point_shape(
            shape, resolved_candidates, known_kps_lower, pose_schema
        )
        if resolved is None:
            continue
        bkey, inst_label, kp_label, _delim = resolved
        if bkey not in bucket_shapes:
            ordered_keys.append(bkey)
            bucket_shapes[bkey] = []
            bucket_inst_label[bkey] = inst_label
            bucket_group_id[bkey] = getattr(shape, "group_id", None)
            bucket_kp_map[bkey] = {}
        bucket_shapes[bkey].append(shape)
        existing = bucket_kp_map[bkey].get(kp_label)
        if existing is None or (
            keypoint_visibility_from_shape_object(shape)
            > keypoint_visibility_from_shape_object(existing)
        ):
            bucket_kp_map[bkey][kp_label] = shape

    return [
        PoseInstanceGroup(
            bucket_key=bkey,
            instance_label=bucket_inst_label[bkey],
            group_id=bucket_group_id[bkey],
            shapes=tuple(bucket_shapes[bkey]),
            keypoint_map=dict(bucket_kp_map[bkey]),
        )
        for bkey in ordered_keys
    ]


def _clone_shape(shape: Any) -> Any:
    copy_fn = getattr(shape, "copy", None)
    if callable(copy_fn):
        return copy_fn()
    import copy as _copy

    return _copy.deepcopy(shape)


def _retarget_shape_to_survivor(
    shape: Any,
    *,
    survivor_inst_label: str,
    survivor_group_id: Any,
    keypoint_label: str,
    delimiter: str,
    reference_survivor: Any | None = None,
) -> Any:
    """Return a cloned point shape retargeted to the survivor pose instance."""
    cloned = _clone_shape(shape)
    if delimiter:
        cloned.label = f"{survivor_inst_label}{delimiter}{keypoint_label}"
    else:
        cloned.label = keypoint_label
    cloned.group_id = survivor_group_id

    updated_any_meta = False
    for attr in ("flags", "other_data"):
        container = getattr(cloned, attr, None)
        if isinstance(container, dict):
            updated = dict(container)
            for key in ("instance_label", "parent_instance", "instance_name"):
                if key in updated:
                    updated[key] = survivor_inst_label
                    updated_any_meta = True
            setattr(cloned, attr, updated)

    if (
        not delimiter
        and survivor_group_id in (None, "")
        and survivor_inst_label
        and survivor_inst_label != "object"
        and not updated_any_meta
    ):
        other_data = getattr(cloned, "other_data", None)
        if isinstance(other_data, dict):
            updated = dict(other_data)
            updated["instance_label"] = survivor_inst_label
            setattr(cloned, "other_data", updated)
        else:
            flags = getattr(cloned, "flags", None)
            if isinstance(flags, dict):
                updated = dict(flags)
                updated["instance_label"] = survivor_inst_label
                setattr(cloned, "flags", updated)

    # Copy visual styling from reference survivor when available.
    if reference_survivor is not None:
        for color_attr in (
            "line_color",
            "fill_color",
            "select_line_color",
            "select_fill_color",
            "vertex_fill_color",
            "hvertex_fill_color",
        ):
            if hasattr(reference_survivor, color_attr) and hasattr(cloned, color_attr):
                try:
                    setattr(cloned, color_attr, getattr(reference_survivor, color_attr))
                except (AttributeError, TypeError, ValueError):
                    logger.debug(
                        "Unable to copy shape style attribute %r during pose merge",
                        color_attr,
                        exc_info=True,
                    )
    return cloned


def merge_pose_instance_shapes(
    all_shapes: Sequence[Any],
    survivor_shapes: Iterable[Any],
    donor_shapes: Iterable[Any],
    *,
    pose_schema: PoseSchema | None = None,
) -> PoseInstanceMergeResult:
    """Merge ``donor_shapes`` into ``survivor_shapes`` within ``all_shapes``.

    Uses object identity (``id(shape)``) for all removals so a donor shape can
    never accidentally remove a survivor shape via value equality.
    """
    survivor_list = list(survivor_shapes)
    donor_list = list(donor_shapes)
    if not survivor_list:
        raise ValueError("Survivor pose instance has no point shapes.")
    if not donor_list:
        raise ValueError("Donor pose instance has no point shapes.")

    survivor_ids = {id(s) for s in survivor_list}
    donor_ids = {id(s) for s in donor_list}
    if survivor_ids & donor_ids:
        raise ValueError("Survivor and donor pose instances overlap.")

    candidate_labels = {
        str(getattr(s, "label", "") or "").strip()
        for s in all_shapes
        if str(getattr(s, "shape_type", "") or "").lower() != "point"
    }
    candidate_labels.discard("")
    known_kps_lower = _known_keypoints_lower(pose_schema)

    # Analyze survivor conventions and existing keypoints.
    survivor_inst_label = "object"
    survivor_group_id = getattr(survivor_list[0], "group_id", None)
    survivor_delim = ""
    survivor_kps: dict[str, tuple[Any, int]] = {}
    for s in survivor_list:
        res = _resolve_point_shape(s, candidate_labels, known_kps_lower, pose_schema)
        if res is None:
            continue
        _bkey, inst_label, kp_label, delim = res
        survivor_inst_label = inst_label
        if delim and not survivor_delim:
            survivor_delim = delim
        vis = int(keypoint_visibility_from_shape_object(s))
        existing = survivor_kps.get(kp_label)
        if existing is None or vis > existing[1]:
            survivor_kps[kp_label] = (s, vis)

    # Analyze donor keypoints and decide adopt vs discard.
    donor_inst_label = "object"
    adopted_by_donor_id: dict[int, Any] = {}
    replaced_survivor_ids: set[int] = set()
    adopted_kps: list[str] = []
    kept_kps: list[str] = []
    removed_donor_count = 0

    for d in donor_list:
        res = _resolve_point_shape(d, candidate_labels, known_kps_lower, pose_schema)
        if res is None:
            removed_donor_count += 1
            continue
        _bkey, inst_label, kp_label, _delim = res
        donor_inst_label = inst_label
        donor_vis = int(keypoint_visibility_from_shape_object(d))
        existing = survivor_kps.get(kp_label)

        should_adopt = False
        if existing is None:
            should_adopt = True
        elif donor_vis > existing[1]:
            should_adopt = True
            replaced_survivor_ids.add(id(existing[0]))

        if should_adopt:
            retargeted = _retarget_shape_to_survivor(
                d,
                survivor_inst_label=survivor_inst_label,
                survivor_group_id=survivor_group_id,
                keypoint_label=kp_label,
                delimiter=survivor_delim,
                reference_survivor=survivor_list[0],
            )
            adopted_by_donor_id[id(d)] = retargeted
            survivor_kps[kp_label] = (retargeted, donor_vis)
            adopted_kps.append(kp_label)
        else:
            kept_kps.append(kp_label)
            removed_donor_count += 1

    # Rebuild full shapes list using strict identity checks.
    new_shapes: list[Any] = []
    for s in all_shapes:
        sid = id(s)
        if sid in replaced_survivor_ids:
            continue
        if sid in donor_ids:
            adopted = adopted_by_donor_id.get(sid)
            if adopted is not None:
                new_shapes.append(adopted)
            continue
        new_shapes.append(s)

    return PoseInstanceMergeResult(
        shapes=new_shapes,
        survivor_label=survivor_inst_label,
        donor_label=donor_inst_label,
        adopted_keypoints=tuple(adopted_kps),
        kept_survivor_keypoints=tuple(kept_kps),
        removed_donor_count=removed_donor_count,
        adopted_shapes=tuple(adopted_by_donor_id.values()),
    )
