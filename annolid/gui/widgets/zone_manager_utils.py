from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from qtpy import QtCore, QtGui

from annolid.gui.shape import Shape
from annolid.gui.label_file import LabelFile
from annolid.postprocessing.zone_schema import (
    ZONE_SCHEMA_VERSION,
    build_zone_shape,
    normalize_zone_shape,
)
from annolid.utils.shapes import shape_to_dict


_ZONE_KIND_COLORS: dict[str, tuple[str, str]] = {
    "chamber": ("#388E3C", "#A5D6A7"),
    "doorway": ("#F57C00", "#FFE0B2"),
    "barrier_edge": ("#1976D2", "#BBDEFB"),
    "interaction_zone": ("#C2185B", "#F8BBD0"),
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
    points: list[list[float]] = []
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
    shape = Shape(
        label=str(payload.get("label") or "").strip(),
        shape_type=str(payload.get("shape_type") or "polygon"),
        flags=dict(payload.get("flags") or {}),
        description=str(payload.get("description") or "").strip(),
        group_id=payload.get("group_id"),
        visible=bool(payload.get("visible", True)),
    )
    points = payload.get("points") or []
    shape.points = []
    for point in points:
        if isinstance(point, (list, tuple)) and len(point) >= 2:
            shape.points.append(QtCore.QPointF(float(point[0]), float(point[1])))
    if not shape.points:
        shape.points = []
    zone_spec = normalize_zone_shape(payload)
    stroke, fill = zone_kind_palette(zone_spec.zone_kind)
    shape.line_color = stroke
    shape.fill_color = fill
    shape.select_line_color = QtGui.QColor(255, 255, 255, 255)
    shape.select_fill_color = QtGui.QColor(
        stroke.red(), stroke.green(), stroke.blue(), 160
    )
    shape.fill = True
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


def default_zone_label(zone_kind: str, existing_labels: Sequence[str]) -> str:
    prefix = str(zone_kind or "zone").strip().lower() or "zone"
    taken = set(str(label or "").strip().lower() for label in existing_labels)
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


def _grid_label(row: int, col: int, rows: int, cols: int) -> str:
    position_names = {
        (0, 0): "north_west",
        (0, 1): "north",
        (0, 2): "north_east",
        (1, 0): "west",
        (1, 1): "center",
        (1, 2): "east",
        (2, 0): "south_west",
        (2, 1): "south",
        (2, 2): "south_east",
    }
    if (row, col) in position_names and rows == 3 and cols == 3:
        return f"{position_names[(row, col)]}_chamber"
    return f"chamber_r{row + 1}c{col + 1}"


def generate_chamber_grid_layout(
    image_width: int,
    image_height: int,
    *,
    rows: int = 3,
    cols: int = 3,
    margin_ratio: float = 0.045,
    gap_ratio: float = 0.018,
    phase: str = "custom",
    zone_kind: str = "chamber",
    layout_tag: str = "3x3_chamber",
) -> list[Shape]:
    width = max(1.0, float(image_width))
    height = max(1.0, float(image_height))
    rows = max(1, int(rows))
    cols = max(1, int(cols))
    margin_x = max(0.0, min(width / 3.0, width * float(margin_ratio)))
    margin_y = max(0.0, min(height / 3.0, height * float(margin_ratio)))
    gap_x = max(0.0, width * float(gap_ratio))
    gap_y = max(0.0, height * float(gap_ratio))

    usable_width = max(1.0, width - 2.0 * margin_x - max(0, cols - 1) * gap_x)
    usable_height = max(1.0, height - 2.0 * margin_y - max(0, rows - 1) * gap_y)
    cell_w = usable_width / cols
    cell_h = usable_height / rows

    shapes: list[Shape] = []
    for row in range(rows):
        for col in range(cols):
            x1 = margin_x + col * (cell_w + gap_x)
            y1 = margin_y + row * (cell_h + gap_y)
            x2 = min(width - margin_x, x1 + cell_w)
            y2 = min(height - margin_y, y1 + cell_h)
            label = _grid_label(row, col, rows, cols)
            payload = build_zone_shape(
                label,
                [[x1, y1], [x2, y2]],
                shape_type="rectangle",
                zone_kind=zone_kind,
                phase=phase,
                occupant_role="unknown",
                access_state="open",
                description=f"preset:{layout_tag}",
                extra_flags={
                    "layout_tag": layout_tag,
                    "layout_rows": rows,
                    "layout_cols": cols,
                    "layout_position": {"row": row, "col": col},
                    "tags": [layout_tag, f"row_{row + 1}", f"col_{col + 1}"],
                },
            )
            shapes.append(zone_payload_to_shape(payload))
    return shapes


def _shape_bbox(shape: Shape) -> tuple[float, float, float, float] | None:
    points = _shape_points(shape)
    if len(points) < 2:
        return None
    xs = [float(point[0]) for point in points]
    ys = [float(point[1]) for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def _make_social_zone_shape(
    *,
    label: str,
    edge_bbox: tuple[float, float, float, float],
    boundary: str,
    phase: str,
    layout_tag: str,
    tags: list[str],
    zone_kind: str = "interaction_zone",
    occupant_role: str = "rover",
    access_state: str = "open",
) -> Shape:
    x1, y1, x2, y2 = edge_bbox
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    depth = max(1.0, min(width, height) * 0.18)
    span = max(1.0, min(width, height) * 0.30)
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0

    if boundary == "left":
        sx1 = x1
        sx2 = min(x2, x1 + depth)
        sy1 = max(y1, center_y - span / 2.0)
        sy2 = min(y2, center_y + span / 2.0)
    elif boundary == "right":
        sx1 = max(x1, x2 - depth)
        sx2 = x2
        sy1 = max(y1, center_y - span / 2.0)
        sy2 = min(y2, center_y + span / 2.0)
    elif boundary == "top":
        sx1 = max(x1, center_x - span / 2.0)
        sx2 = min(x2, center_x + span / 2.0)
        sy1 = y1
        sy2 = min(y2, y1 + depth)
    elif boundary == "bottom":
        sx1 = max(x1, center_x - span / 2.0)
        sx2 = min(x2, center_x + span / 2.0)
        sy1 = max(y1, y2 - depth)
        sy2 = y2
    else:
        raise ValueError(f"Unsupported boundary placement: {boundary!r}")

    payload = build_zone_shape(
        label,
        [[sx1, sy1], [sx2, sy2]],
        shape_type="rectangle",
        zone_kind=zone_kind,
        phase=phase,
        occupant_role=occupant_role,
        access_state=access_state,
        description=f"preset:{layout_tag}",
        extra_flags={
            "layout_tag": layout_tag,
            "tags": tags,
        },
    )
    return zone_payload_to_shape(payload)


def generate_social_door_layout(
    image_width: int,
    image_height: int,
    *,
    margin_ratio: float = 0.045,
    gap_ratio: float = 0.018,
    phase: str = "social",
    layout_tag: str = "3x3_social_doors",
) -> list[Shape]:
    chamber_layout = generate_chamber_grid_layout(
        image_width,
        image_height,
        rows=3,
        cols=3,
        margin_ratio=margin_ratio,
        gap_ratio=gap_ratio,
        phase=phase,
        zone_kind="chamber",
        layout_tag="3x3_chamber",
    )
    chamber_map: dict[tuple[int, int], Shape] = {}
    for shape in chamber_layout:
        layout_pos = dict(shape.flags or {}).get("layout_position") or {}
        row = layout_pos.get("row")
        col = layout_pos.get("col")
        if row is None or col is None:
            continue
        chamber_map[(int(row), int(col))] = shape

    corner_to_edges = [
        ((0, 0), [((0, 1), "left"), ((1, 0), "top")], "north_west"),
        ((0, 2), [((0, 1), "right"), ((1, 2), "top")], "north_east"),
        ((2, 0), [((2, 1), "left"), ((1, 0), "bottom")], "south_west"),
        ((2, 2), [((2, 1), "right"), ((1, 2), "bottom")], "south_east"),
    ]
    social_shapes: list[Shape] = []
    for _, edge_specs, corner_name in corner_to_edges:
        for (edge_row, edge_col), boundary in edge_specs:
            edge_shape = chamber_map.get((edge_row, edge_col))
            if edge_shape is None:
                continue
            edge_bbox = _shape_bbox(edge_shape)
            if edge_bbox is None:
                continue
            edge_name = _grid_label(edge_row, edge_col, 3, 3).replace("_chamber", "")
            label = f"{corner_name}_{edge_name}_social_zone"
            tags = [
                layout_tag,
                "social_zone",
                "door_social",
                f"corner_{corner_name}",
                f"adjacent_{edge_name}",
            ]
            social_shapes.append(
                _make_social_zone_shape(
                    label=label,
                    edge_bbox=edge_bbox,
                    boundary=boundary,
                    phase=phase,
                    layout_tag=layout_tag,
                    tags=tags,
                )
            )

    return social_shapes


def _preset_rect_shape(
    label: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    zone_kind: str = "chamber",
    phase: str = "custom",
    occupant_role: str = "unknown",
    access_state: str = "open",
    layout_tag: str,
    tags: list[str],
    extra_flags: Mapping[str, Any] | None = None,
) -> Shape:
    merged_flags: dict[str, Any] = {
        "layout_tag": layout_tag,
        "tags": list(tags),
    }
    if extra_flags:
        merged_flags.update(dict(extra_flags))
    payload = build_zone_shape(
        label,
        [[float(x1), float(y1)], [float(x2), float(y2)]],
        shape_type="rectangle",
        zone_kind=zone_kind,
        phase=phase,
        occupant_role=occupant_role,
        access_state=access_state,
        description=f"preset:{layout_tag}",
        extra_flags=merged_flags,
    )
    return zone_payload_to_shape(payload)


def _preset_poly_shape(
    label: str,
    points: Sequence[Sequence[float]],
    *,
    shape_type: str = "polygon",
    zone_kind: str = "chamber",
    phase: str = "custom",
    occupant_role: str = "unknown",
    access_state: str = "open",
    layout_tag: str,
    tags: list[str],
    extra_flags: Mapping[str, Any] | None = None,
) -> Shape:
    merged_flags: dict[str, Any] = {
        "layout_tag": layout_tag,
        "tags": list(tags),
    }
    if extra_flags:
        merged_flags.update(dict(extra_flags))
    payload = build_zone_shape(
        label,
        [[float(pt[0]), float(pt[1])] for pt in points],
        shape_type=shape_type,
        zone_kind=zone_kind,
        phase=phase,
        occupant_role=occupant_role,
        access_state=access_state,
        description=f"preset:{layout_tag}",
        extra_flags=merged_flags,
    )
    return zone_payload_to_shape(payload)


def generate_open_field_layout(
    image_width: int,
    image_height: int,
    *,
    margin_ratio: float = 0.08,
    layout_tag: str = "open_field",
) -> list[Shape]:
    """Open Field Test layout: outer arena periphery, inner 50%-area center, and 4 corners."""
    import math

    w = max(1.0, float(image_width))
    h = max(1.0, float(image_height))
    mx = w * float(margin_ratio)
    my = h * float(margin_ratio)
    ax1, ay1, ax2, ay2 = mx, my, w - mx, h - my
    aw = max(1.0, ax2 - ax1)
    ah = max(1.0, ay2 - ay1)
    # Center square/rectangle covers ~50% of total arena area (side = 1/sqrt(2))
    side_frac = 1.0 / math.sqrt(2.0)
    cw, ch = aw * side_frac, ah * side_frac
    cx1 = ax1 + (aw - cw) * 0.5
    cy1 = ay1 + (ah - ch) * 0.5
    cx2, cy2 = cx1 + cw, cy1 + ch
    kw, kh = aw * 0.2, ah * 0.2

    return [
        _preset_rect_shape(
            "periphery_zone",
            ax1,
            ay1,
            ax2,
            ay2,
            zone_kind="chamber",
            phase="open_field",
            layout_tag=layout_tag,
            tags=[layout_tag, "periphery", "thigmotaxis"],
        ),
        _preset_rect_shape(
            "center_zone",
            cx1,
            cy1,
            cx2,
            cy2,
            zone_kind="chamber",
            phase="open_field",
            layout_tag=layout_tag,
            tags=[layout_tag, "center"],
        ),
        _preset_rect_shape(
            "nw_corner",
            ax1,
            ay1,
            ax1 + kw,
            ay1 + kh,
            zone_kind="custom",
            phase="open_field",
            layout_tag=layout_tag,
            tags=[layout_tag, "corner", "periphery"],
        ),
        _preset_rect_shape(
            "ne_corner",
            ax2 - kw,
            ay1,
            ax2,
            ay1 + kh,
            zone_kind="custom",
            phase="open_field",
            layout_tag=layout_tag,
            tags=[layout_tag, "corner", "periphery"],
        ),
        _preset_rect_shape(
            "sw_corner",
            ax1,
            ay2 - kh,
            ax1 + kw,
            ay2,
            zone_kind="custom",
            phase="open_field",
            layout_tag=layout_tag,
            tags=[layout_tag, "corner", "periphery"],
        ),
        _preset_rect_shape(
            "se_corner",
            ax2 - kw,
            ay2 - kh,
            ax2,
            ay2,
            zone_kind="custom",
            phase="open_field",
            layout_tag=layout_tag,
            tags=[layout_tag, "corner", "periphery"],
        ),
    ]


def generate_elevated_plus_maze_layout(
    image_width: int,
    image_height: int,
    *,
    layout_tag: str = "elevated_plus_maze",
) -> list[Shape]:
    """Elevated Plus Maze layout: 2 open arms (N/S), 2 closed arms (E/W), and center platform."""
    w = max(1.0, float(image_width))
    h = max(1.0, float(image_height))
    side = min(w, h) * 0.84
    cx, cy = w * 0.5, h * 0.5
    arm_w = side * 0.14
    half_arm = arm_w * 0.5
    half_span = side * 0.5

    return [
        _preset_rect_shape(
            "center_platform",
            cx - half_arm,
            cy - half_arm,
            cx + half_arm,
            cy + half_arm,
            zone_kind="custom",
            phase="elevated_plus_maze",
            layout_tag=layout_tag,
            tags=[layout_tag, "center"],
        ),
        _preset_rect_shape(
            "open_arm_north",
            cx - half_arm,
            cy - half_span,
            cx + half_arm,
            cy - half_arm,
            zone_kind="chamber",
            phase="elevated_plus_maze",
            layout_tag=layout_tag,
            tags=[layout_tag, "open_arm"],
        ),
        _preset_rect_shape(
            "open_arm_south",
            cx - half_arm,
            cy + half_arm,
            cx + half_arm,
            cy + half_span,
            zone_kind="chamber",
            phase="elevated_plus_maze",
            layout_tag=layout_tag,
            tags=[layout_tag, "open_arm"],
        ),
        _preset_rect_shape(
            "closed_arm_west",
            cx - half_span,
            cy - half_arm,
            cx - half_arm,
            cy + half_arm,
            zone_kind="chamber",
            phase="elevated_plus_maze",
            layout_tag=layout_tag,
            tags=[layout_tag, "closed_arm"],
        ),
        _preset_rect_shape(
            "closed_arm_east",
            cx + half_arm,
            cy - half_arm,
            cx + half_span,
            cy + half_arm,
            zone_kind="chamber",
            phase="elevated_plus_maze",
            layout_tag=layout_tag,
            tags=[layout_tag, "closed_arm"],
        ),
    ]


def generate_three_chamber_social_layout(
    image_width: int,
    image_height: int,
    *,
    layout_tag: str = "three_chamber_social",
) -> list[Shape]:
    """Three-Chamber Social Preference layout: 3 chambers, 2 circular cup interaction rings, 2 doors."""
    w = max(1.0, float(image_width))
    h = max(1.0, float(image_height))
    mx, my = w * 0.06, h * 0.12
    ax1, ay1, ax2, ay2 = mx, my, w - mx, h - my
    aw, ah = max(1.0, ax2 - ax1), max(1.0, ay2 - ay1)
    ch_w = aw / 3.0
    cup_r = min(ch_w, ah) * 0.22
    door_w = ch_w * 0.14
    door_h = ah * 0.24
    mid_y = ay1 + ah * 0.5

    return [
        _preset_rect_shape(
            "left_social_chamber",
            ax1,
            ay1,
            ax1 + ch_w,
            ay2,
            zone_kind="chamber",
            phase="three_chamber_social",
            occupant_role="stim",
            layout_tag=layout_tag,
            tags=[layout_tag, "left", "social"],
        ),
        _preset_rect_shape(
            "center_chamber",
            ax1 + ch_w,
            ay1,
            ax1 + 2.0 * ch_w,
            ay2,
            zone_kind="chamber",
            phase="three_chamber_social",
            occupant_role="neutral",
            layout_tag=layout_tag,
            tags=[layout_tag, "center", "neutral"],
        ),
        _preset_rect_shape(
            "right_nonsocial_chamber",
            ax1 + 2.0 * ch_w,
            ay1,
            ax2,
            ay2,
            zone_kind="chamber",
            phase="three_chamber_social",
            occupant_role="stim",
            layout_tag=layout_tag,
            tags=[layout_tag, "right", "nonsocial"],
        ),
        _preset_poly_shape(
            "left_cup_interaction_zone",
            [[ax1 + ch_w * 0.45, mid_y], [ax1 + ch_w * 0.45 + cup_r, mid_y]],
            shape_type="circle",
            zone_kind="interaction_zone",
            phase="three_chamber_social",
            occupant_role="rover",
            layout_tag=layout_tag,
            tags=[layout_tag, "left", "cup", "social_zone"],
        ),
        _preset_poly_shape(
            "right_cup_interaction_zone",
            [[ax2 - ch_w * 0.45, mid_y], [ax2 - ch_w * 0.45 + cup_r, mid_y]],
            shape_type="circle",
            zone_kind="interaction_zone",
            phase="three_chamber_social",
            occupant_role="rover",
            layout_tag=layout_tag,
            tags=[layout_tag, "right", "cup", "social_zone"],
        ),
        _preset_rect_shape(
            "left_doorway",
            ax1 + ch_w - door_w * 0.5,
            mid_y - door_h * 0.5,
            ax1 + ch_w + door_w * 0.5,
            mid_y + door_h * 0.5,
            zone_kind="doorway",
            phase="three_chamber_social",
            occupant_role="neutral",
            layout_tag=layout_tag,
            tags=[layout_tag, "doorway", "neutral"],
        ),
        _preset_rect_shape(
            "right_doorway",
            ax1 + 2.0 * ch_w - door_w * 0.5,
            mid_y - door_h * 0.5,
            ax1 + 2.0 * ch_w + door_w * 0.5,
            mid_y + door_h * 0.5,
            zone_kind="doorway",
            phase="three_chamber_social",
            occupant_role="neutral",
            layout_tag=layout_tag,
            tags=[layout_tag, "doorway", "neutral"],
        ),
    ]


def generate_novel_object_layout(
    image_width: int,
    image_height: int,
    *,
    layout_tag: str = "novel_object_recognition",
) -> list[Shape]:
    """Novel Object Recognition layout: arena + novel/familiar object circles and outer sniff rings."""
    w = max(1.0, float(image_width))
    h = max(1.0, float(image_height))
    mx, my = w * 0.08, h * 0.08
    ax1, ay1, ax2, ay2 = mx, my, w - mx, h - my
    aw, ah = max(1.0, ax2 - ax1), max(1.0, ay2 - ay1)
    obj_r = min(aw, ah) * 0.07
    ring_r = min(aw, ah) * 0.14
    lx, rx = ax1 + aw * 0.30, ax1 + aw * 0.70
    oy = ay1 + ah * 0.45

    return [
        _preset_rect_shape(
            "arena_floor",
            ax1,
            ay1,
            ax2,
            ay2,
            zone_kind="chamber",
            phase="novel_object_recognition",
            layout_tag=layout_tag,
            tags=[layout_tag, "arena"],
        ),
        _preset_poly_shape(
            "familiar_interaction_zone",
            [[lx, oy], [lx + ring_r, oy]],
            shape_type="circle",
            zone_kind="interaction_zone",
            phase="novel_object_recognition",
            layout_tag=layout_tag,
            tags=[layout_tag, "familiar", "interaction"],
        ),
        _preset_poly_shape(
            "novel_interaction_zone",
            [[rx, oy], [rx + ring_r, oy]],
            shape_type="circle",
            zone_kind="interaction_zone",
            phase="novel_object_recognition",
            layout_tag=layout_tag,
            tags=[layout_tag, "novel", "interaction"],
        ),
        _preset_poly_shape(
            "familiar_object",
            [[lx, oy], [lx + obj_r, oy]],
            shape_type="circle",
            zone_kind="barrier_edge",
            phase="novel_object_recognition",
            access_state="blocked",
            layout_tag=layout_tag,
            tags=[layout_tag, "familiar", "object"],
        ),
        _preset_poly_shape(
            "novel_object",
            [[rx, oy], [rx + obj_r, oy]],
            shape_type="circle",
            zone_kind="barrier_edge",
            phase="novel_object_recognition",
            access_state="blocked",
            layout_tag=layout_tag,
            tags=[layout_tag, "novel", "object"],
        ),
    ]


def generate_y_maze_layout(
    image_width: int,
    image_height: int,
    *,
    layout_tag: str = "y_maze",
) -> list[Shape]:
    """Y-Maze layout: 3 radiating arms (120 degrees apart) and triangular center hub."""
    import math

    w = max(1.0, float(image_width))
    h = max(1.0, float(image_height))
    cx, cy = w * 0.5, h * 0.52
    arm_len = min(w, h) * 0.40
    hub_r = min(w, h) * 0.08
    half_w = min(w, h) * 0.065

    angles_deg = [("arm_a", -90.0), ("arm_b", 30.0), ("arm_c", 150.0)]
    shapes: list[Shape] = []
    hub_pts: list[list[float]] = []
    for _, deg in angles_deg:
        rad = math.radians(deg + 60.0)
        hub_pts.append([cx + hub_r * math.cos(rad), cy + hub_r * math.sin(rad)])
    shapes.append(
        _preset_poly_shape(
            "center_hub",
            hub_pts,
            shape_type="polygon",
            zone_kind="custom",
            phase="y_maze",
            layout_tag=layout_tag,
            tags=[layout_tag, "center", "hub"],
        )
    )
    for arm_name, deg in angles_deg:
        rad = math.radians(deg)
        dx, dy = math.cos(rad), math.sin(rad)
        px, py = -dy * half_w, dx * half_w
        sx, sy = cx + dx * hub_r * 0.6, cy + dy * hub_r * 0.6
        ex, ey = cx + dx * arm_len, cy + dy * arm_len
        pts = [
            [sx - px, sy - py],
            [sx + px, sy + py],
            [ex + px, ey + py],
            [ex - px, ey - py],
        ]
        shapes.append(
            _preset_poly_shape(
                arm_name,
                pts,
                shape_type="polygon",
                zone_kind="chamber",
                phase="y_maze",
                layout_tag=layout_tag,
                tags=[layout_tag, "arm"],
            )
        )
    return shapes


def generate_morris_water_maze_layout(
    image_width: int,
    image_height: int,
    *,
    layout_tag: str = "morris_water_maze",
) -> list[Shape]:
    """Morris Water Maze layout: circular pool split into 4 quadrants + target platform circle."""
    import math

    w = max(1.0, float(image_width))
    h = max(1.0, float(image_height))
    cx, cy = w * 0.5, h * 0.5
    radius = min(w, h) * 0.42

    def _wedge(start_deg: float, end_deg: float, steps: int = 16) -> list[list[float]]:
        pts = [[cx, cy]]
        for i in range(steps + 1):
            deg = start_deg + (end_deg - start_deg) * (float(i) / float(steps))
            rad = math.radians(deg)
            pts.append([cx + radius * math.cos(rad), cy + radius * math.sin(rad)])
        return pts

    plat_cx = cx + radius * 0.45
    plat_cy = cy - radius * 0.45
    plat_r = radius * 0.12

    return [
        _preset_poly_shape(
            "target_ne_quadrant",
            _wedge(-90.0, 0.0),
            zone_kind="chamber",
            phase="morris_water_maze",
            layout_tag=layout_tag,
            tags=[layout_tag, "quadrant", "target", "ne"],
        ),
        _preset_poly_shape(
            "se_quadrant",
            _wedge(0.0, 90.0),
            zone_kind="chamber",
            phase="morris_water_maze",
            layout_tag=layout_tag,
            tags=[layout_tag, "quadrant", "se"],
        ),
        _preset_poly_shape(
            "sw_quadrant",
            _wedge(90.0, 180.0),
            zone_kind="chamber",
            phase="morris_water_maze",
            layout_tag=layout_tag,
            tags=[layout_tag, "quadrant", "sw"],
        ),
        _preset_poly_shape(
            "nw_quadrant",
            _wedge(180.0, 270.0),
            zone_kind="chamber",
            phase="morris_water_maze",
            layout_tag=layout_tag,
            tags=[layout_tag, "quadrant", "nw"],
        ),
        _preset_poly_shape(
            "target_platform",
            [[plat_cx, plat_cy], [plat_cx + plat_r, plat_cy]],
            shape_type="circle",
            zone_kind="interaction_zone",
            phase="morris_water_maze",
            layout_tag=layout_tag,
            tags=[layout_tag, "platform", "target"],
        ),
    ]


def generate_light_dark_box_layout(
    image_width: int,
    image_height: int,
    *,
    layout_tag: str = "light_dark_box",
) -> list[Shape]:
    """Light-Dark Box layout: illuminated chamber (2/3), dark chamber (1/3), and transition doorway."""
    w = max(1.0, float(image_width))
    h = max(1.0, float(image_height))
    mx, my = w * 0.08, h * 0.14
    ax1, ay1, ax2, ay2 = mx, my, w - mx, h - my
    aw, ah = max(1.0, ax2 - ax1), max(1.0, ay2 - ay1)
    split_x = ax1 + aw * (2.0 / 3.0)
    door_w = aw * 0.05
    door_h = ah * 0.22
    mid_y = ay1 + ah * 0.5

    return [
        _preset_rect_shape(
            "light_chamber",
            ax1,
            ay1,
            split_x,
            ay2,
            zone_kind="chamber",
            phase="light_dark_box",
            layout_tag=layout_tag,
            tags=[layout_tag, "light"],
        ),
        _preset_rect_shape(
            "dark_chamber",
            split_x,
            ay1,
            ax2,
            ay2,
            zone_kind="chamber",
            phase="light_dark_box",
            layout_tag=layout_tag,
            tags=[layout_tag, "dark"],
        ),
        _preset_rect_shape(
            "transition_doorway",
            split_x - door_w * 0.5,
            mid_y - door_h * 0.5,
            split_x + door_w * 0.5,
            mid_y + door_h * 0.5,
            zone_kind="doorway",
            phase="light_dark_box",
            occupant_role="neutral",
            layout_tag=layout_tag,
            tags=[layout_tag, "doorway", "transition"],
        ),
    ]


ARENA_LAYOUT_PRESETS: tuple[dict[str, str], ...] = (
    {
        "key": "3x3_chamber",
        "title": "3x3 Chamber Layout",
        "description": (
            "Generate nine editable chamber zones in a 3x3 grid covering the loaded frame."
        ),
    },
    {
        "key": "3x3_social_doors",
        "title": "3x3 Social Door Layout",
        "description": (
            "Generate eight editable rover-side social zones around the mesh doors."
        ),
    },
    {
        "key": "open_field",
        "title": "Open Field (OFT)",
        "description": (
            "Outer periphery, inner 50%-area center zone, and four corner zones for thigmotaxis."
        ),
    },
    {
        "key": "elevated_plus_maze",
        "title": "Elevated Plus Maze (EPM)",
        "description": (
            "Two open arms (N/S), two closed arms (E/W), and central platform."
        ),
    },
    {
        "key": "three_chamber_social",
        "title": "Three-Chamber Social",
        "description": (
            "Left, center, and right chambers with circular stimulus cup rings and doorways."
        ),
    },
    {
        "key": "novel_object_recognition",
        "title": "Novel Object Recognition (NOR)",
        "description": (
            "Arena floor with familiar/novel circular objects and concentric interaction rings."
        ),
    },
    {
        "key": "y_maze",
        "title": "Y-Maze (3 Arms)",
        "description": (
            "Three radiating arms (A/B/C) and center hub for spontaneous alternation."
        ),
    },
    {
        "key": "morris_water_maze",
        "title": "Morris Water Maze",
        "description": (
            "Circular pool divided into four quadrants (NE target) plus target platform circle."
        ),
    },
    {
        "key": "light_dark_box",
        "title": "Light-Dark Box",
        "description": (
            "Illuminated light chamber, dark chamber, and connecting transition doorway."
        ),
    },
)


def available_arena_layout_presets() -> list[dict[str, str]]:
    return [dict(preset) for preset in ARENA_LAYOUT_PRESETS]


def generate_arena_layout_preset(
    preset_key: str,
    image_width: int,
    image_height: int,
) -> list[Shape]:
    key = str(preset_key or "").strip().lower()
    if key == "3x3_chamber":
        return generate_chamber_grid_layout(
            image_width,
            image_height,
            rows=3,
            cols=3,
            layout_tag="3x3_chamber",
        )
    if key == "3x3_social_doors":
        return generate_social_door_layout(
            image_width,
            image_height,
            layout_tag="3x3_social_doors",
        )
    if key == "open_field":
        return generate_open_field_layout(image_width, image_height)
    if key == "elevated_plus_maze":
        return generate_elevated_plus_maze_layout(image_width, image_height)
    if key == "three_chamber_social":
        return generate_three_chamber_social_layout(image_width, image_height)
    if key == "novel_object_recognition":
        return generate_novel_object_layout(image_width, image_height)
    if key == "y_maze":
        return generate_y_maze_layout(image_width, image_height)
    if key == "morris_water_maze":
        return generate_morris_water_maze_layout(image_width, image_height)
    if key == "light_dark_box":
        return generate_light_dark_box_layout(image_width, image_height)
    raise ValueError(f"Unsupported arena layout preset: {preset_key!r}")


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
