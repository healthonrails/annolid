from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from qtpy import QtCore, QtGui

from annolid.gui.label_file import LabelFile
from annolid.gui.shape import Shape
from annolid.postprocessing.zone_schema import (
    ZONE_SCHEMA_VERSION,
    normalize_zone_shape,
)
from annolid.utils.shapes import shape_to_dict


ZONE_KIND_OPTIONS: tuple[str, ...] = (
    "chamber",
    "doorway",
    "connector_tube",
    "barrier_edge",
    "interaction_zone",
    "tether",
    "custom",
)

ZONE_PHASE_OPTIONS: tuple[str, ...] = (
    "phase_1",
    "phase_2",
    "open_field",
    "elevated_plus_maze",
    "three_chamber_social",
    "novel_object_recognition",
    "y_maze",
    "morris_water_maze",
    "light_dark_box",
    "social",
    "custom",
)

ZONE_OCCUPANT_ROLE_OPTIONS: tuple[str, ...] = (
    "rover",
    "stim",
    "neutral",
    "unknown",
)

ZONE_ACCESS_STATE_OPTIONS: tuple[str, ...] = (
    "open",
    "blocked",
    "tethered",
    "unknown",
)

_ZONE_KIND_COLORS: dict[str, tuple[str, str]] = {
    "chamber": ("#388E3C", "#A5D6A7"),
    "doorway": ("#F57C00", "#FFE0B2"),
    "connector_tube": ("#00897B", "#B2DFDB"),
    "barrier_edge": ("#1976D2", "#BBDEFB"),
    "interaction_zone": ("#C2185B", "#F8BBD0"),
    "tether": ("#7B1FA2", "#E1BEE7"),
    "custom": ("#546E7A", "#CFD8DC"),
}


def _color_from_hex(value: str, alpha: int) -> QtGui.QColor:
    color = QtGui.QColor(str(value))
    if alpha >= 0:
        color.setAlpha(max(0, min(255, int(alpha))))
    return color


def zone_kind_palette(zone_kind: str) -> tuple[QtGui.QColor, QtGui.QColor]:
    kind = str(zone_kind or "custom").strip().lower()
    stroke_hex, fill_hex = _ZONE_KIND_COLORS.get(kind, _ZONE_KIND_COLORS["custom"])
    return _color_from_hex(stroke_hex, 255), _color_from_hex(fill_hex, 90)


def make_color_swatch_icon(color: QtGui.QColor | None, size: int = 12) -> QtGui.QIcon:
    """Create a theme-safe circular color swatch icon for inventory list items."""
    pixmap = QtGui.QPixmap(size, size)
    pixmap.fill(QtCore.Qt.transparent)
    if color is not None and color.isValid():
        painter = QtGui.QPainter(pixmap)
        try:
            painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
            fill = QtGui.QColor(color)
            fill.setAlpha(210)
            painter.setBrush(QtGui.QBrush(fill))
            painter.setPen(QtGui.QPen(fill.darker(130), 1.0))
            painter.drawEllipse(1, 1, size - 2, size - 2)
        finally:
            painter.end()
    return QtGui.QIcon(pixmap)


def apply_zone_shape_style(
    shape: Shape,
    *,
    zone_kind: str | None = None,
    custom_color: QtGui.QColor | str | None = None,
    clear_custom_color: bool = False,
) -> None:
    """Apply consistent stroke/fill/selection styling to a zone shape.

    Honors a custom ``flags["zone_color"]`` hex string when present so user
    recoloring persists across metadata updates and JSON save/reload.
    """
    flags = dict(getattr(shape, "flags", None) or {})
    if clear_custom_color:
        flags.pop("zone_color", None)
        shape.flags = flags

    resolved_custom: QtGui.QColor | None = None
    if custom_color is not None:
        candidate = QtGui.QColor(custom_color)
        if candidate.isValid():
            resolved_custom = candidate
            flags["zone_color"] = candidate.name(QtGui.QColor.HexRgb)
            shape.flags = flags
    else:
        saved_hex = str(flags.get("zone_color") or "").strip()
        if saved_hex:
            candidate = QtGui.QColor(saved_hex)
            if candidate.isValid():
                resolved_custom = candidate

    if resolved_custom is not None:
        stroke = QtGui.QColor(
            resolved_custom.red(),
            resolved_custom.green(),
            resolved_custom.blue(),
            255,
        )
        fill = QtGui.QColor(
            resolved_custom.red(),
            resolved_custom.green(),
            resolved_custom.blue(),
            85,
        )
    else:
        resolved_kind = str(
            zone_kind
            if zone_kind is not None
            else flags.get("zone_kind") or flags.get("zone_type") or "custom"
        ).strip()
        stroke, fill = zone_kind_palette(resolved_kind)

    shape.fill = True
    shape.line_color = stroke
    shape.fill_color = fill
    shape.select_line_color = QtGui.QColor(255, 255, 255, 255)
    shape.select_fill_color = QtGui.QColor(
        stroke.red(), stroke.green(), stroke.blue(), 160
    )


def _normalize_tags(tags: Any) -> list[str]:
    if tags is None:
        return []
    if isinstance(tags, str):
        raw = [part.strip() for part in tags.split(",")]
        return [tag for tag in raw if tag]
    if isinstance(tags, Sequence):
        out: list[str] = []
        for item in tags:
            text = str(item or "").strip()
            if text and text not in out:
                out.append(text)
        return out
    text = str(tags or "").strip()
    return [text] if text else []


def _shape_flags(shape: Shape | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(shape, Mapping):
        flags = dict(shape.get("flags") or {})
    else:
        flags = dict(getattr(shape, "flags", None) or {})
    return flags


def _shape_points(shape: Shape | Mapping[str, Any]) -> list[list[float]]:
    if isinstance(shape, Mapping):
        points = shape.get("points") or []
        out: list[list[float]] = []
        for point in points:
            if isinstance(point, (list, tuple)) and len(point) >= 2:
                out.append([float(point[0]), float(point[1])])
        return out
    points = []
    for point in getattr(shape, "points", []) or []:
        x = point.x() if hasattr(point, "x") else point[0]
        y = point.y() if hasattr(point, "y") else point[1]
        points.append([float(x), float(y)])
    return points


def normalize_zone_flags(
    shape: Shape | Mapping[str, Any],
    *,
    label: str | None = None,
    zone_kind: str | None = None,
    phase: str | None = None,
    occupant_role: str | None = None,
    access_state: str | None = None,
    tags: Any = None,
    extra_flags: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    flags = _shape_flags(shape)
    if extra_flags:
        flags.update(dict(extra_flags))
    resolved_label = str(
        label if label is not None else getattr(shape, "label", flags.get("label", ""))
    ).strip()
    resolved_zone_kind = str(
        zone_kind
        if zone_kind is not None
        else flags.get("zone_kind") or flags.get("zone_type") or "custom"
    ).strip()
    resolved_phase = str(
        phase if phase is not None else flags.get("phase") or "custom"
    ).strip()
    resolved_role = str(
        occupant_role
        if occupant_role is not None
        else flags.get("occupant_role") or "unknown"
    ).strip()
    resolved_access = str(
        access_state
        if access_state is not None
        else flags.get("access_state") or "unknown"
    ).strip()

    normalized_tags = _normalize_tags(tags if tags is not None else flags.get("tags"))
    flags.update(
        {
            "semantic_type": "zone",
            "shape_category": "zone",
            "zone_kind": resolved_zone_kind or "custom",
            "phase": resolved_phase or "custom",
            "occupant_role": resolved_role or "unknown",
            "access_state": resolved_access or "unknown",
            "schema_version": ZONE_SCHEMA_VERSION,
            "compatibility_mode": "explicit",
        }
    )
    if normalized_tags:
        flags["tags"] = normalized_tags
    else:
        flags.pop("tags", None)
    if resolved_label:
        flags["zone_label"] = resolved_label
    return flags


def shape_to_zone_payload(
    shape: Shape | Mapping[str, Any],
    *,
    label: str | None = None,
    zone_kind: str | None = None,
    phase: str | None = None,
    occupant_role: str | None = None,
    access_state: str | None = None,
    tags: Any = None,
    description: str | None = None,
    extra_flags: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    payload = shape_to_dict(shape) if not isinstance(shape, Mapping) else dict(shape)
    payload["points"] = _shape_points(payload)
    payload["shape_type"] = str(payload.get("shape_type") or "polygon")
    payload["label"] = str(
        label if label is not None else payload.get("label") or ""
    ).strip()
    if description is not None:
        payload["description"] = str(description)
    flags = normalize_zone_flags(
        payload,
        label=payload["label"],
        zone_kind=zone_kind,
        phase=phase,
        occupant_role=occupant_role,
        access_state=access_state,
        tags=tags,
        extra_flags=extra_flags,
    )
    payload["flags"] = flags
    return payload


def zone_payload_to_shape(payload: Mapping[str, Any]) -> Shape:
    shape_type = str(payload.get("shape_type") or "polygon")
    shape = Shape(
        label=str(payload.get("label") or "").strip(),
        shape_type=shape_type,
        flags=dict(payload.get("flags") or {}),
        description=str(payload.get("description") or "").strip(),
        group_id=payload.get("group_id"),
        visible=bool(payload.get("visible", True)),
        locked=bool(payload.get("locked", False)),
    )
    points = payload.get("points") or []
    shape.points = []
    for point in points:
        if isinstance(point, (list, tuple)) and len(point) >= 2:
            shape.points.append(QtCore.QPointF(float(point[0]), float(point[1])))
    raw_point_labels = list(payload.get("point_labels") or [])
    if raw_point_labels:
        normalized_labels = [int(v) for v in raw_point_labels]
        if len(normalized_labels) < len(shape.points):
            normalized_labels.extend([1] * (len(shape.points) - len(normalized_labels)))
        shape.point_labels = normalized_labels[: len(shape.points)]
        shape._has_explicit_point_labels = True
    else:
        shape.point_labels = [1] * len(shape.points)
    if shape_type.strip().lower() not in {"line", "linestrip", "points"}:
        shape.close()
    zone_spec = normalize_zone_shape(payload)
    apply_zone_shape_style(shape, zone_kind=zone_spec.zone_kind)
    shape.other_data = dict(payload.get("other_data") or {})
    return shape


def is_zone_shape(shape: Shape | Mapping[str, Any]) -> bool:
    try:
        payload = (
            shape_to_dict(shape) if not isinstance(shape, Mapping) else dict(shape)
        )
        return bool(normalize_zone_shape(payload).is_zone)
    except Exception:
        return False


def iter_zone_shapes(
    shapes: Sequence[Shape | Mapping[str, Any]],
) -> list[Shape | Mapping[str, Any]]:
    return [shape for shape in shapes if is_zone_shape(shape)]


def zone_file_for_source(source_path: str | Path | None) -> Path | None:
    if source_path is None:
        return None
    source = Path(source_path)
    if not str(source).strip():
        return None
    if source.name in {"", ".", ".."}:
        return None
    stem = source.stem or "zones"
    return source.with_name(f"{stem}_zones.json")


def zone_policy_file_for_zone_path(zone_path: str | Path | None) -> Path | None:
    if zone_path is None:
        return None
    path = Path(zone_path)
    if not str(path).strip() or path.name in {"", ".", ".."}:
        return None
    stem = path.stem or "zones"
    if stem.endswith("_policy"):
        return path
    return path.with_name(f"{stem}_policy.json")


def default_zone_label(zone_kind: str, existing_labels: Sequence[str]) -> str:
    prefix = str(zone_kind or "zone").strip().lower() or "zone"
    taken = {str(label or "").strip().lower() for label in existing_labels}
    index = 1
    while True:
        candidate = f"{prefix}_{index}"
        if candidate.lower() not in taken:
            return candidate
        index += 1


def build_zone_popup_defaults(
    *,
    label: str,
    zone_kind: str,
    phase: str,
    occupant_role: str,
    access_state: str,
    tags: Any = None,
    description: str = "",
) -> dict[str, Any]:
    flags = normalize_zone_flags(
        {},
        label=label,
        zone_kind=zone_kind,
        phase=phase,
        occupant_role=occupant_role,
        access_state=access_state,
        tags=tags,
    )
    return {
        "text": str(label or "").strip(),
        "flags": {
            key: flags[key]
            for key in (
                "semantic_type",
                "shape_category",
                "zone_kind",
                "phase",
                "occupant_role",
                "access_state",
                "schema_version",
                "compatibility_mode",
                "tags",
                "zone_label",
            )
            if key in flags
        },
        "group_id": None,
        "description": str(description or "").strip(),
    }


def write_zone_json(
    filename: str | Path,
    *,
    shapes: Sequence[Shape | Mapping[str, Any]],
    image_path: str,
    image_width: int,
    image_height: int,
    image_data: bytes | None = None,
    caption: str | None = None,
    other_data: Mapping[str, Any] | None = None,
) -> None:
    lf = LabelFile()
    zone_shapes = [shape_to_zone_payload(shape) for shape in shapes]
    lf.save(
        str(filename),
        zone_shapes,
        image_path,
        image_height,
        image_width,
        imageData=image_data,
        otherData=dict(other_data or {}),
        flags={},
        caption=caption,
    )


# Re-export arena layout presets for backwards compatibility.
from annolid.gui.widgets.zone_presets import (  # noqa: E402
    ARENA_LAYOUT_PRESETS,
    available_arena_layout_presets,
    generate_arena_layout_preset,
    generate_chamber_grid_layout,
    generate_elevated_plus_maze_layout,
    generate_light_dark_box_layout,
    generate_morris_water_maze_layout,
    generate_novel_object_layout,
    generate_open_field_layout,
    generate_social_door_layout,
    generate_three_chamber_social_layout,
    generate_y_maze_layout,
    preset_definition_for_key,
)

__all__ = [
    "ARENA_LAYOUT_PRESETS",
    "ZONE_ACCESS_STATE_OPTIONS",
    "ZONE_KIND_OPTIONS",
    "ZONE_OCCUPANT_ROLE_OPTIONS",
    "ZONE_PHASE_OPTIONS",
    "apply_zone_shape_style",
    "available_arena_layout_presets",
    "build_zone_popup_defaults",
    "default_zone_label",
    "generate_arena_layout_preset",
    "generate_chamber_grid_layout",
    "generate_elevated_plus_maze_layout",
    "generate_light_dark_box_layout",
    "generate_morris_water_maze_layout",
    "generate_novel_object_layout",
    "generate_open_field_layout",
    "generate_social_door_layout",
    "generate_three_chamber_social_layout",
    "generate_y_maze_layout",
    "is_zone_shape",
    "iter_zone_shapes",
    "make_color_swatch_icon",
    "normalize_zone_flags",
    "preset_definition_for_key",
    "shape_to_zone_payload",
    "write_zone_json",
    "zone_file_for_source",
    "zone_kind_palette",
    "zone_payload_to_shape",
    "zone_policy_file_for_zone_path",
]
