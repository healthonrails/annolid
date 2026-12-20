"""Editable behavioral-assay arena layout preset generators for Zone Studio."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from annolid.gui.shape import Shape
from annolid.postprocessing.zone_schema import build_zone_shape


def _shape_from_payload(payload: Mapping[str, Any]) -> Shape:
    from annolid.gui.widgets.zone_manager_utils import zone_payload_to_shape

    return zone_payload_to_shape(payload)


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
                    "zone_group": zone_kind,
                    "layout_tag": layout_tag,
                    "layout_rows": rows,
                    "layout_cols": cols,
                    "layout_position": {"row": row, "col": col},
                    "tags": [layout_tag, f"row_{row + 1}", f"col_{col + 1}"],
                },
            )
            shapes.append(_shape_from_payload(payload))
    return shapes


def _shape_bbox(shape: Shape) -> tuple[float, float, float, float] | None:
    points = list(getattr(shape, "points", []) or [])
    if len(points) < 2:
        return None
    xs = [float(pt.x() if hasattr(pt, "x") else pt[0]) for pt in points]
    ys = [float(pt.y() if hasattr(pt, "y") else pt[1]) for pt in points]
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
    return _shape_from_payload(payload)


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
    return _shape_from_payload(payload)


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
    return _shape_from_payload(payload)


def generate_open_field_layout(
    image_width: int,
    image_height: int,
    *,
    margin_ratio: float = 0.08,
    layout_tag: str = "open_field",
) -> list[Shape]:
    """Open Field Test layout: outer arena periphery, inner 50%-area center, and 4 corners."""
    w = max(1.0, float(image_width))
    h = max(1.0, float(image_height))
    mx = w * float(margin_ratio)
    my = h * float(margin_ratio)
    ax1, ay1, ax2, ay2 = mx, my, w - mx, h - my
    aw = max(1.0, ax2 - ax1)
    ah = max(1.0, ay2 - ay1)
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
            extra_flags={"zone_group": "chamber"},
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
            extra_flags={"zone_group": "chamber"},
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
            extra_flags={"zone_group": "chamber"},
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
            extra_flags={"zone_group": "interaction"},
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
            extra_flags={"zone_group": "interaction"},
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


def generate_barnes_maze_layout(
    image_width: int,
    image_height: int,
    *,
    num_holes: int = 12,
    layout_tag: str = "barnes_maze",
) -> list[Shape]:
    """Barnes Maze layout: circular platform split into 4 quadrants + peripheral escape/decoy holes."""
    w = max(1.0, float(image_width))
    h = max(1.0, float(image_height))
    cx, cy = w * 0.5, h * 0.5
    radius = min(w, h) * 0.42
    n_holes = max(4, min(24, int(num_holes)))
    hole_ring_r = radius * 0.84
    hole_r = max(4.0, radius * 0.065)

    def _wedge(start_deg: float, end_deg: float, steps: int = 16) -> list[list[float]]:
        pts = [[cx, cy]]
        for i in range(steps + 1):
            deg = start_deg + (end_deg - start_deg) * (float(i) / float(steps))
            rad = math.radians(deg)
            pts.append([cx + radius * math.cos(rad), cy + radius * math.sin(rad)])
        return pts

    shapes: list[Shape] = [
        _preset_poly_shape(
            "target_ne_quadrant",
            _wedge(-90.0, 0.0),
            zone_kind="chamber",
            phase="barnes_maze",
            layout_tag=layout_tag,
            tags=[layout_tag, "quadrant", "target", "ne"],
        ),
        _preset_poly_shape(
            "se_quadrant",
            _wedge(0.0, 90.0),
            zone_kind="chamber",
            phase="barnes_maze",
            layout_tag=layout_tag,
            tags=[layout_tag, "quadrant", "se"],
        ),
        _preset_poly_shape(
            "sw_quadrant",
            _wedge(90.0, 180.0),
            zone_kind="chamber",
            phase="barnes_maze",
            layout_tag=layout_tag,
            tags=[layout_tag, "quadrant", "sw"],
        ),
        _preset_poly_shape(
            "nw_quadrant",
            _wedge(180.0, 270.0),
            zone_kind="chamber",
            phase="barnes_maze",
            layout_tag=layout_tag,
            tags=[layout_tag, "quadrant", "nw"],
        ),
    ]
    for idx in range(n_holes):
        deg = -45.0 + (360.0 * float(idx) / float(n_holes))
        rad = math.radians(deg)
        hx = cx + hole_ring_r * math.cos(rad)
        hy = cy + hole_ring_r * math.sin(rad)
        is_target = idx == 0
        lbl = "target_escape_hole" if is_target else f"decoy_hole_{idx:02d}"
        tags = (
            [layout_tag, "target", "escape", "hole"]
            if is_target
            else [layout_tag, "decoy", "hole"]
        )
        shapes.append(
            _preset_poly_shape(
                lbl,
                [[hx, hy], [hx + hole_r, hy]],
                shape_type="circle",
                zone_kind="interaction_zone",
                phase="barnes_maze",
                layout_tag=layout_tag,
                tags=tags,
            )
        )
    return shapes


def generate_conditioned_place_preference_layout(
    image_width: int,
    image_height: int,
    *,
    layout_tag: str = "conditioned_place_preference",
) -> list[Shape]:
    """Conditioned / Real-Time Place Preference layout: paired, neutral center, and unpaired chambers."""
    w = max(1.0, float(image_width))
    h = max(1.0, float(image_height))
    mx, my = w * 0.06, h * 0.14
    ax1, ay1, ax2, ay2 = mx, my, w - mx, h - my
    aw, ah = max(1.0, ax2 - ax1), max(1.0, ay2 - ay1)
    side_w = aw * 0.40
    mid_w = aw * 0.20
    door_w = aw * 0.04
    door_h = ah * 0.24
    mid_y = ay1 + ah * 0.5

    return [
        _preset_rect_shape(
            "paired_chamber",
            ax1,
            ay1,
            ax1 + side_w,
            ay2,
            zone_kind="chamber",
            phase="conditioned_place_preference",
            layout_tag=layout_tag,
            tags=[layout_tag, "paired", "conditioned"],
        ),
        _preset_rect_shape(
            "neutral_center",
            ax1 + side_w,
            ay1,
            ax1 + side_w + mid_w,
            ay2,
            zone_kind="passage",
            phase="conditioned_place_preference",
            occupant_role="neutral",
            layout_tag=layout_tag,
            tags=[layout_tag, "neutral", "center"],
        ),
        _preset_rect_shape(
            "unpaired_chamber",
            ax1 + side_w + mid_w,
            ay1,
            ax2,
            ay2,
            zone_kind="chamber",
            phase="conditioned_place_preference",
            layout_tag=layout_tag,
            tags=[layout_tag, "unpaired", "vehicle"],
        ),
        _preset_rect_shape(
            "paired_doorway",
            ax1 + side_w - door_w * 0.5,
            mid_y - door_h * 0.5,
            ax1 + side_w + door_w * 0.5,
            mid_y + door_h * 0.5,
            zone_kind="doorway",
            phase="conditioned_place_preference",
            occupant_role="neutral",
            layout_tag=layout_tag,
            tags=[layout_tag, "doorway", "neutral"],
        ),
        _preset_rect_shape(
            "unpaired_doorway",
            ax1 + side_w + mid_w - door_w * 0.5,
            mid_y - door_h * 0.5,
            ax1 + side_w + mid_w + door_w * 0.5,
            mid_y + door_h * 0.5,
            zone_kind="doorway",
            phase="conditioned_place_preference",
            occupant_role="neutral",
            layout_tag=layout_tag,
            tags=[layout_tag, "doorway", "neutral"],
        ),
    ]


def generate_warm_spot_test_layout(
    image_width: int,
    image_height: int,
    *,
    layout_tag: str = "warm_spot_test",
) -> list[Shape]:
    """Warm Spot Test layout (eLife 103748): 28x20 cm cold arena floor, 2x2 cm warm corner pad, and approach ring."""
    w = max(1.0, float(image_width))
    h = max(1.0, float(image_height))
    mx, my = w * 0.08, h * 0.10
    ax1, ay1, ax2, ay2 = mx, my, w - mx, h - my
    aw, ah = max(1.0, ax2 - ax1), max(1.0, ay2 - ay1)
    # 2x2 cm pad inside 28x20 cm arena -> ~7.1% width x 10% height (min readable 10%x12%)
    pad_w = max(aw * 0.10, min(aw, ah) * 0.11)
    pad_h = max(ah * 0.12, min(aw, ah) * 0.11)
    ring_w = pad_w * 1.9
    ring_h = pad_h * 1.9

    return [
        _preset_rect_shape(
            "cold_arena_floor",
            ax1,
            ay1,
            ax2,
            ay2,
            zone_kind="chamber",
            phase="warm_spot_test",
            layout_tag=layout_tag,
            tags=[layout_tag, "cold", "floor", "arena"],
        ),
        _preset_rect_shape(
            "warm_spot_approach_ring",
            ax2 - ring_w,
            ay1,
            ax2,
            ay1 + ring_h,
            zone_kind="interaction_zone",
            phase="warm_spot_test",
            layout_tag=layout_tag,
            tags=[layout_tag, "approach", "ring"],
        ),
        _preset_rect_shape(
            "warm_spot",
            ax2 - pad_w,
            ay1,
            ax2,
            ay1 + pad_h,
            zone_kind="interaction_zone",
            phase="warm_spot_test",
            layout_tag=layout_tag,
            tags=[layout_tag, "warm", "spot", "heated", "contested"],
        ),
    ]


def generate_tube_test_layout(
    image_width: int,
    image_height: int,
    *,
    layout_tag: str = "tube_test",
) -> list[Shape]:
    """Tube Test dominance corridor layout: left/right exits, left/right tube halves, and centerline."""
    w = max(1.0, float(image_width))
    h = max(1.0, float(image_height))
    mx = w * 0.05
    tube_h = h * 0.22
    ty1 = h * 0.5 - tube_h * 0.5
    ty2 = h * 0.5 + tube_h * 0.5
    span = max(1.0, w - 2.0 * mx)
    exit_w = span * 0.12
    center_w = span * 0.08
    half_w = (span - 2.0 * exit_w - center_w) * 0.5
    x0 = mx
    x1 = x0 + exit_w
    x2 = x1 + half_w
    x3 = x2 + center_w
    x4 = x3 + half_w
    x5 = x4 + exit_w

    return [
        _preset_rect_shape(
            "left_exit",
            x0,
            ty1,
            x1,
            ty2,
            zone_kind="doorway",
            phase="tube_test",
            layout_tag=layout_tag,
            tags=[layout_tag, "left", "exit", "retreat"],
        ),
        _preset_rect_shape(
            "left_tube_half",
            x1,
            ty1,
            x2,
            ty2,
            zone_kind="chamber",
            phase="tube_test",
            layout_tag=layout_tag,
            tags=[layout_tag, "left", "tube"],
        ),
        _preset_rect_shape(
            "center_contact_zone",
            x2,
            ty1,
            x3,
            ty2,
            zone_kind="interaction_zone",
            phase="tube_test",
            layout_tag=layout_tag,
            tags=[layout_tag, "center", "line", "contact"],
        ),
        _preset_rect_shape(
            "right_tube_half",
            x3,
            ty1,
            x4,
            ty2,
            zone_kind="chamber",
            phase="tube_test",
            layout_tag=layout_tag,
            tags=[layout_tag, "right", "tube"],
        ),
        _preset_rect_shape(
            "right_exit",
            x4,
            ty1,
            x5,
            ty2,
            zone_kind="doorway",
            phase="tube_test",
            layout_tag=layout_tag,
            tags=[layout_tag, "right", "exit", "retreat"],
        ),
    ]


def generate_food_pellet_competition_layout(
    image_width: int,
    image_height: int,
    *,
    layout_tag: str = "food_pellet_competition",
) -> list[Shape]:
    """Side-view Food Pellet Competition Test (FPCT, eLife 103748) arena layout."""
    w = max(1.0, float(image_width))
    h = max(1.0, float(image_height))
    mx, my = w * 0.06, h * 0.22
    ax1, ay1, ax2, ay2 = mx, my, w - mx, h - my
    aw, ah = max(1.0, ax2 - ax1), max(1.0, ay2 - ay1)
    gate_w = aw * 0.08
    mid_x = ax1 + aw * 0.5
    block_w = aw * 0.14
    trough_w = aw * 0.08
    trough_h = ah * 0.24

    return [
        _preset_rect_shape(
            "left_entry_gate",
            ax1,
            ay1,
            ax1 + gate_w,
            ay2,
            zone_kind="doorway",
            phase="food_pellet_competition",
            layout_tag=layout_tag,
            tags=[layout_tag, "left", "entry", "gate"],
        ),
        _preset_rect_shape(
            "left_chamber",
            ax1 + gate_w,
            ay1,
            mid_x - block_w * 0.5,
            ay2,
            zone_kind="chamber",
            phase="food_pellet_competition",
            layout_tag=layout_tag,
            tags=[layout_tag, "left", "chamber"],
        ),
        _preset_rect_shape(
            "movable_block_track",
            mid_x - block_w * 0.5,
            ay1,
            mid_x + block_w * 0.5,
            ay2,
            zone_kind="barrier_edge",
            phase="food_pellet_competition",
            layout_tag=layout_tag,
            tags=[layout_tag, "block", "obstacle", "track", "barrier"],
        ),
        _preset_rect_shape(
            "center_food_trough",
            mid_x - trough_w * 0.5,
            ay2 - trough_h,
            mid_x + trough_w * 0.5,
            ay2,
            zone_kind="interaction_zone",
            phase="food_pellet_competition",
            layout_tag=layout_tag,
            tags=[layout_tag, "trough", "pellet", "food", "contested"],
        ),
        _preset_rect_shape(
            "right_chamber",
            mid_x + block_w * 0.5,
            ay1,
            ax2 - gate_w,
            ay2,
            zone_kind="chamber",
            phase="food_pellet_competition",
            layout_tag=layout_tag,
            tags=[layout_tag, "right", "chamber"],
        ),
        _preset_rect_shape(
            "right_entry_gate",
            ax2 - gate_w,
            ay1,
            ax2,
            ay2,
            zone_kind="doorway",
            phase="food_pellet_competition",
            layout_tag=layout_tag,
            tags=[layout_tag, "right", "entry", "gate"],
        ),
    ]


ARENA_LAYOUT_PRESETS: tuple[dict[str, str], ...] = (
    {
        "key": "3x3_chamber",
        "title": "3x3 Chamber Layout",
        "recommended_profile": "phase_1",
        "description": (
            "Generate nine editable chamber zones in a 3x3 grid covering the loaded frame."
        ),
    },
    {
        "key": "3x3_social_doors",
        "title": "3x3 Social Door Layout",
        "recommended_profile": "generic",
        "description": (
            "Generate eight editable rover-side social zones around the mesh doors."
        ),
    },
    {
        "key": "open_field",
        "title": "Open Field (OFT)",
        "recommended_profile": "open_field",
        "description": (
            "Outer periphery, inner 50%-area center zone, and four corner zones for thigmotaxis."
        ),
    },
    {
        "key": "elevated_plus_maze",
        "title": "Elevated Plus Maze (EPM)",
        "recommended_profile": "elevated_plus_maze",
        "description": (
            "Two open arms (N/S), two closed arms (E/W), and central platform."
        ),
    },
    {
        "key": "three_chamber_social",
        "title": "Three-Chamber Social",
        "recommended_profile": "three_chamber_social",
        "description": (
            "Left, center, and right chambers with circular stimulus cup rings and doorways."
        ),
    },
    {
        "key": "novel_object_recognition",
        "title": "Novel Object Recognition (NOR)",
        "recommended_profile": "novel_object_recognition",
        "description": (
            "Arena floor with familiar/novel circular objects and concentric interaction rings."
        ),
    },
    {
        "key": "y_maze",
        "title": "Y-Maze (3 Arms)",
        "recommended_profile": "y_maze",
        "description": (
            "Three radiating arms (A/B/C) and center hub for spontaneous alternation."
        ),
    },
    {
        "key": "morris_water_maze",
        "title": "Morris Water Maze",
        "recommended_profile": "morris_water_maze",
        "description": (
            "Circular pool divided into four quadrants (NE target) plus target platform circle."
        ),
    },
    {
        "key": "light_dark_box",
        "title": "Light-Dark Box",
        "recommended_profile": "light_dark_box",
        "description": (
            "Illuminated light chamber, dark chamber, and connecting transition doorway."
        ),
    },
    {
        "key": "barnes_maze",
        "title": "Barnes Maze (12 Holes)",
        "recommended_profile": "barnes_maze",
        "description": (
            "Circular platform divided into four quadrants with 1 target escape hole and 11 decoy holes."
        ),
    },
    {
        "key": "conditioned_place_preference",
        "title": "Conditioned Place Preference (CPP)",
        "recommended_profile": "conditioned_place_preference",
        "description": (
            "Paired chamber, neutral center transit compartment, unpaired chamber, and two doorways."
        ),
    },
    {
        "key": "warm_spot_test",
        "title": "Warm Spot Test (WST)",
        "recommended_profile": "warm_spot_test",
        "description": (
            "Cold arena floor with a single corner heated pad and concentric approach zone."
        ),
    },
    {
        "key": "tube_test",
        "title": "Tube Test (Dominance)",
        "recommended_profile": "tube_test",
        "description": (
            "Narrow horizontal dominance corridor with left/right halves, center contact line, and exits."
        ),
    },
    {
        "key": "food_pellet_competition",
        "title": "Food Pellet Competition (FPCT)",
        "recommended_profile": "food_pellet_competition",
        "description": (
            "Side-view narrow competition chamber with left/right gates, movable-block track, and central food trough."
        ),
    },
)

_PRESET_GENERATORS = {
    "3x3_chamber": lambda w, h: generate_chamber_grid_layout(
        w, h, rows=3, cols=3, layout_tag="3x3_chamber"
    ),
    "3x3_social_doors": lambda w, h: generate_social_door_layout(
        w, h, layout_tag="3x3_social_doors"
    ),
    "open_field": generate_open_field_layout,
    "elevated_plus_maze": generate_elevated_plus_maze_layout,
    "three_chamber_social": generate_three_chamber_social_layout,
    "novel_object_recognition": generate_novel_object_layout,
    "y_maze": generate_y_maze_layout,
    "morris_water_maze": generate_morris_water_maze_layout,
    "light_dark_box": generate_light_dark_box_layout,
    "barnes_maze": generate_barnes_maze_layout,
    "conditioned_place_preference": generate_conditioned_place_preference_layout,
    "warm_spot_test": generate_warm_spot_test_layout,
    "tube_test": generate_tube_test_layout,
    "food_pellet_competition": generate_food_pellet_competition_layout,
}


def available_arena_layout_presets() -> list[dict[str, str]]:
    return [dict(preset) for preset in ARENA_LAYOUT_PRESETS]


def preset_definition_for_key(preset_key: str) -> dict[str, str] | None:
    key = str(preset_key or "").strip().lower()
    for preset in ARENA_LAYOUT_PRESETS:
        if preset["key"] == key:
            return dict(preset)
    return None


def generate_arena_layout_preset(
    preset_key: str,
    image_width: int,
    image_height: int,
) -> list[Shape]:
    key = str(preset_key or "").strip().lower()
    generator = _PRESET_GENERATORS.get(key)
    if generator is None:
        raise ValueError(f"Unsupported arena layout preset: {preset_key!r}")
    return generator(image_width, image_height)


__all__ = [
    "ARENA_LAYOUT_PRESETS",
    "available_arena_layout_presets",
    "preset_definition_for_key",
    "generate_arena_layout_preset",
    "generate_chamber_grid_layout",
    "generate_social_door_layout",
    "generate_open_field_layout",
    "generate_elevated_plus_maze_layout",
    "generate_three_chamber_social_layout",
    "generate_novel_object_layout",
    "generate_y_maze_layout",
    "generate_morris_water_maze_layout",
    "generate_light_dark_box_layout",
    "generate_barnes_maze_layout",
    "generate_conditioned_place_preference_layout",
    "generate_warm_spot_test_layout",
    "generate_tube_test_layout",
    "generate_food_pellet_competition_layout",
]
