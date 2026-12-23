"""Pure tile cache, affine projection, coordinate mapping, and shape geometry helpers."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
import threading
from typing import Any, Iterable, Sequence

from qtpy import QtCore, QtGui

RASTER_OVERLAY_ARROW_HANDLES = frozenset(
    {"left", "right", "top", "bottom", "nw", "ne", "sw", "se", "rotate"}
)


def opt_float(mapping: dict, key: str, default: float) -> float:
    raw = mapping.get(key)
    return float(default) if raw is None else float(raw)


def opt_int(mapping: dict, key: str, default: int) -> int:
    raw = mapping.get(key)
    return int(default) if raw is None else int(raw)


@dataclass(frozen=True)
class TileKey:
    level: int
    tx: int
    ty: int


class TileCache:
    """Thread-safe bounded LRU cache for raster and label QImage tiles."""

    def __init__(self, max_items: int = 128):
        self.max_items = max(1, int(max_items))
        self._items: OrderedDict[TileKey, QtGui.QImage] = OrderedDict()
        self._lock = threading.RLock()

    def get(self, key: TileKey) -> QtGui.QImage | None:
        with self._lock:
            image = self._items.get(key)
            if image is not None:
                self._items.move_to_end(key)
            return image

    def put(self, key: TileKey, image: QtGui.QImage) -> None:
        with self._lock:
            self._items[key] = image
            self._items.move_to_end(key)
            self.trim(self.max_items)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def trim(self, max_items: int | None = None) -> None:
        limit = self.max_items if max_items is None else max(1, int(max_items))
        with self._lock:
            while len(self._items) > limit:
                self._items.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


def normalize_angle_deg(value: float) -> float:
    angle = float(value)
    while angle > 180.0:
        angle -= 360.0
    while angle <= -180.0:
        angle += 360.0
    return angle


def rotation_angle_deg(*, center: QtCore.QPointF, target: QtCore.QPointF) -> float:
    dx = float(target.x()) - float(center.x())
    dy = float(target.y()) - float(center.y())
    return math.degrees(math.atan2(dy, dx))


def overlay_affine_matrix(
    *, sx: float, sy: float, rotation_deg: float
) -> tuple[float, float, float, float]:
    theta = math.radians(float(rotation_deg))
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    m11 = float(sx) * cos_t
    m12 = float(sx) * sin_t
    m21 = -float(sy) * sin_t
    m22 = float(sy) * cos_t
    return m11, m12, m21, m22


def overlay_level_affine_components(
    *,
    content_size: tuple[int, int],
    level_size: tuple[int, int],
    tx: float = 0.0,
    ty: float = 0.0,
    sx: float = 1.0,
    sy: float = 1.0,
    rotation_deg: float = 0.0,
) -> tuple[float, float, float, float, float, float]:
    """Return `(m11, m12, m21, m22, t_x, t_y)` mapping level pixels -> scene coords."""
    full_w = max(1.0, float(content_size[0] or 0))
    full_h = max(1.0, float(content_size[1] or 0))
    level_w = max(1.0, float(level_size[0] or 0))
    level_h = max(1.0, float(level_size[1] or 0))
    scale_x = (full_w / level_w) * float(sx)
    scale_y = (full_h / level_h) * float(sy)
    m11, m12, m21, m22 = overlay_affine_matrix(
        sx=scale_x, sy=scale_y, rotation_deg=rotation_deg
    )
    center_scene_x = float(tx) + (full_w * float(sx) * 0.5)
    center_scene_y = float(ty) + (full_h * float(sy) * 0.5)
    center_level_x = level_w * 0.5
    center_level_y = level_h * 0.5
    t_x = center_scene_x - ((m11 * center_level_x) + (m21 * center_level_y))
    t_y = center_scene_y - ((m12 * center_level_x) + (m22 * center_level_y))
    return m11, m12, m21, m22, t_x, t_y


def overlay_scene_from_local(
    *,
    content_size: tuple[int, int],
    local_x: float,
    local_y: float,
    tx: float,
    ty: float,
    sx: float,
    sy: float,
    rotation_deg: float,
) -> QtCore.QPointF:
    full_w = max(1.0, float(content_size[0] or 1))
    full_h = max(1.0, float(content_size[1] or 1))
    center_local_x = full_w * 0.5
    center_local_y = full_h * 0.5
    center_scene_x = float(tx) + ((full_w * float(sx)) * 0.5)
    center_scene_y = float(ty) + ((full_h * float(sy)) * 0.5)
    m11, m12, m21, m22 = overlay_affine_matrix(
        sx=float(sx), sy=float(sy), rotation_deg=float(rotation_deg)
    )
    dx = float(local_x) - center_local_x
    dy = float(local_y) - center_local_y
    return QtCore.QPointF(
        center_scene_x + (m11 * dx) + (m21 * dy),
        center_scene_y + (m12 * dx) + (m22 * dy),
    )


def raster_overlay_scene_bounds(
    *,
    content_size: tuple[int, int],
    tx: float,
    ty: float,
    sx: float,
    sy: float,
) -> QtCore.QRectF:
    full_w = max(1.0, float(content_size[0] or 1))
    full_h = max(1.0, float(content_size[1] or 1))
    width = full_w * max(1e-6, float(sx))
    height = full_h * max(1e-6, float(sy))
    return QtCore.QRectF(float(tx), float(ty), width, height)


def raster_overlay_scene_center(
    *,
    content_size: tuple[int, int],
    tx: float,
    ty: float,
    sx: float,
    sy: float,
) -> QtCore.QPointF:
    full_w = max(1.0, float(content_size[0] or 1))
    full_h = max(1.0, float(content_size[1] or 1))
    return QtCore.QPointF(
        float(tx) + ((full_w * max(1e-6, float(sx))) * 0.5),
        float(ty) + ((full_h * max(1e-6, float(sy))) * 0.5),
    )


def raster_overlay_scene_corners(
    *,
    content_size: tuple[int, int],
    tx: float,
    ty: float,
    sx: float,
    sy: float,
    rotation_deg: float,
) -> dict[str, QtCore.QPointF]:
    full_w = max(1.0, float(content_size[0] or 1))
    full_h = max(1.0, float(content_size[1] or 1))
    clamped_sx = max(1e-6, float(sx))
    clamped_sy = max(1e-6, float(sy))
    rot = float(rotation_deg)
    return {
        "nw": overlay_scene_from_local(
            content_size=content_size,
            local_x=0.0,
            local_y=0.0,
            tx=float(tx),
            ty=float(ty),
            sx=clamped_sx,
            sy=clamped_sy,
            rotation_deg=rot,
        ),
        "ne": overlay_scene_from_local(
            content_size=content_size,
            local_x=full_w,
            local_y=0.0,
            tx=float(tx),
            ty=float(ty),
            sx=clamped_sx,
            sy=clamped_sy,
            rotation_deg=rot,
        ),
        "se": overlay_scene_from_local(
            content_size=content_size,
            local_x=full_w,
            local_y=full_h,
            tx=float(tx),
            ty=float(ty),
            sx=clamped_sx,
            sy=clamped_sy,
            rotation_deg=rot,
        ),
        "sw": overlay_scene_from_local(
            content_size=content_size,
            local_x=0.0,
            local_y=full_h,
            tx=float(tx),
            ty=float(ty),
            sx=clamped_sx,
            sy=clamped_sy,
            rotation_deg=rot,
        ),
    }


def raster_overlay_axis_scene_vectors(
    *, sx: float, sy: float, rotation_deg: float
) -> tuple[QtCore.QPointF, QtCore.QPointF]:
    m11, m12, m21, m22 = overlay_affine_matrix(
        sx=max(1e-6, float(sx)),
        sy=max(1e-6, float(sy)),
        rotation_deg=float(rotation_deg),
    )
    return QtCore.QPointF(m11, m12), QtCore.QPointF(m21, m22)


def compute_raster_overlay_arrow_drag_transform(
    *,
    handle: str,
    content_size: tuple[int, int],
    start_pos: QtCore.QPointF,
    scene_pos: QtCore.QPointF,
    start_tx: float,
    start_ty: float,
    start_sx: float,
    start_sy: float,
    start_rotation_deg: float,
    start_angle_deg: float | None = None,
    min_scale: float = 1e-6,
) -> tuple[float, float, float, float, float, float | None] | None:
    """Compute updated `(tx, ty, sx, sy, rotation_deg, start_angle_deg)` for a handle drag."""
    handle_name = str(handle or "").strip().lower()
    if handle_name not in RASTER_OVERLAY_ARROW_HANDLES:
        return None
    full_w = max(1.0, float(content_size[0] or 1))
    full_h = max(1.0, float(content_size[1] or 1))
    tx0 = float(start_tx)
    ty0 = float(start_ty)
    sx0 = max(min_scale, float(start_sx))
    sy0 = max(min_scale, float(start_sy))
    rot0 = float(start_rotation_deg)
    next_tx = tx0
    next_ty = ty0
    next_sx = sx0
    next_sy = sy0
    next_rotation = rot0
    next_start_angle = start_angle_deg

    if handle_name == "rotate":
        center = QtCore.QPointF(
            tx0 + ((full_w * sx0) * 0.5),
            ty0 + ((full_h * sy0) * 0.5),
        )
        if next_start_angle is None:
            next_start_angle = float(
                rotation_angle_deg(center=center, target=start_pos)
            )
        current_angle = rotation_angle_deg(center=center, target=scene_pos)
        delta_angle = normalize_angle_deg(current_angle - float(next_start_angle))
        next_rotation = normalize_angle_deg(rot0 + delta_angle)
        return (
            next_tx,
            next_ty,
            next_sx,
            next_sy,
            next_rotation,
            next_start_angle,
        )

    delta_x = float(scene_pos.x()) - float(start_pos.x())
    delta_y = float(scene_pos.y()) - float(start_pos.y())
    m11, m12, m21, m22 = overlay_affine_matrix(sx=sx0, sy=sy0, rotation_deg=rot0)
    ux_len = max(1e-12, math.hypot(m11, m12))
    uy_len = max(1e-12, math.hypot(m21, m22))
    ux_x = m11 / ux_len
    ux_y = m12 / ux_len
    uy_x = m21 / uy_len
    uy_y = m22 / uy_len
    proj_x = (delta_x * ux_x) + (delta_y * ux_y)
    proj_y = (delta_x * uy_x) + (delta_y * uy_y)
    start_width = full_w * ux_len
    start_height = full_h * uy_len
    if start_width <= 0.0 or start_height <= 0.0:
        return None

    if handle_name == "left":
        next_sx = max(min_scale, sx0 - (proj_x / full_w))
    elif handle_name == "right":
        next_sx = max(min_scale, sx0 + (proj_x / full_w))
    elif handle_name == "top":
        next_sy = max(min_scale, sy0 - (proj_y / full_h))
    elif handle_name == "bottom":
        next_sy = max(min_scale, sy0 + (proj_y / full_h))
    else:
        is_east = handle_name in {"ne", "se"}
        is_south = handle_name in {"sw", "se"}
        ratio_x = 1.0 + ((proj_x / start_width) if is_east else (-proj_x / start_width))
        ratio_y = 1.0 + (
            (proj_y / start_height) if is_south else (-proj_y / start_height)
        )
        ratio = ratio_x if abs(ratio_x - 1.0) >= abs(ratio_y - 1.0) else ratio_y
        ratio = max(min_scale, ratio)
        next_sx = sx0 * ratio
        next_sy = sy0 * ratio

    anchor_map = {
        "left": (full_w, full_h * 0.5),
        "right": (0.0, full_h * 0.5),
        "top": (full_w * 0.5, full_h),
        "bottom": (full_w * 0.5, 0.0),
        "nw": (full_w, full_h),
        "ne": (0.0, full_h),
        "sw": (full_w, 0.0),
        "se": (0.0, 0.0),
    }
    anchor_local_x, anchor_local_y = anchor_map[handle_name]
    anchor_scene = overlay_scene_from_local(
        content_size=content_size,
        local_x=anchor_local_x,
        local_y=anchor_local_y,
        tx=tx0,
        ty=ty0,
        sx=sx0,
        sy=sy0,
        rotation_deg=rot0,
    )
    n11, n12, n21, n22 = overlay_affine_matrix(
        sx=next_sx, sy=next_sy, rotation_deg=rot0
    )
    anchor_dx = anchor_local_x - (full_w * 0.5)
    anchor_dy = anchor_local_y - (full_h * 0.5)
    center_scene_x = float(anchor_scene.x()) - ((n11 * anchor_dx) + (n21 * anchor_dy))
    center_scene_y = float(anchor_scene.y()) - ((n12 * anchor_dx) + (n22 * anchor_dy))
    next_tx = center_scene_x - ((full_w * next_sx) * 0.5)
    next_ty = center_scene_y - ((full_h * next_sy) * 0.5)
    return (
        next_tx,
        next_ty,
        next_sx,
        next_sy,
        next_rotation,
        next_start_angle,
    )


def tile_scene_metrics(
    *,
    content_size: tuple[int, int],
    level_size: tuple[int, int],
    tile_size: int,
    key: TileKey,
    tx: float = 0.0,
    ty: float = 0.0,
    sx: float = 1.0,
    sy: float = 1.0,
    rotation_deg: float = 0.0,
) -> tuple[QtCore.QPointF, QtGui.QTransform]:
    m11, m12, m21, m22, t_x, t_y = overlay_level_affine_components(
        content_size=content_size,
        level_size=level_size,
        tx=tx,
        ty=ty,
        sx=sx,
        sy=sy,
        rotation_deg=rotation_deg,
    )
    tile_origin_x = float(key.tx * tile_size)
    tile_origin_y = float(key.ty * tile_size)
    position = QtCore.QPointF(
        t_x + (m11 * tile_origin_x) + (m21 * tile_origin_y),
        t_y + (m12 * tile_origin_x) + (m22 * tile_origin_y),
    )
    transform = QtGui.QTransform(m11, m12, m21, m22, 0.0, 0.0)
    return position, transform


def visible_tile_keys_for_rect(
    *,
    scene_rect: QtCore.QRectF,
    content_size: tuple[int, int],
    level_size: tuple[int, int],
    tile_size: int,
    level: int = 0,
    tx: float = 0.0,
    ty: float = 0.0,
    sx: float = 1.0,
    sy: float = 1.0,
    rotation_deg: float = 0.0,
) -> list[TileKey]:
    level_w, level_h = int(level_size[0]), int(level_size[1])
    if level_w <= 0 or level_h <= 0:
        return []
    m11, m12, m21, m22, t_x, t_y = overlay_level_affine_components(
        content_size=content_size,
        level_size=(level_w, level_h),
        tx=tx,
        ty=ty,
        sx=max(1e-12, float(sx)),
        sy=max(1e-12, float(sy)),
        rotation_deg=rotation_deg,
    )
    det = (m11 * m22) - (m12 * m21)
    if abs(det) < 1e-12:
        return []
    inv11 = m22 / det
    inv12 = -m12 / det
    inv21 = -m21 / det
    inv22 = m11 / det
    corners = (
        scene_rect.topLeft(),
        scene_rect.topRight(),
        scene_rect.bottomLeft(),
        scene_rect.bottomRight(),
    )
    xs: list[float] = []
    ys: list[float] = []
    for corner in corners:
        qx = float(corner.x()) - t_x
        qy = float(corner.y()) - t_y
        xs.append((inv11 * qx) + (inv21 * qy))
        ys.append((inv12 * qx) + (inv22 * qy))
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    if max_x < 0.0 or max_y < 0.0 or min_x >= float(level_w) or min_y >= float(level_h):
        return []
    max_tx = max(0, (level_w - 1) // tile_size)
    max_ty = max(0, (level_h - 1) // tile_size)
    left = max(0, int(math.floor(min_x / tile_size)))
    top = max(0, int(math.floor(min_y / tile_size)))
    right = min(max_tx, int(math.floor(max_x / tile_size)))
    bottom = min(max_ty, int(math.floor(max_y / tile_size)))
    if right < left or bottom < top:
        return []
    return [
        TileKey(level=level, tx=tx_idx, ty=ty_idx)
        for ty_idx in range(top, bottom + 1)
        for tx_idx in range(left, right + 1)
    ]


def prefetch_tile_keys(
    visible_keys: Iterable[TileKey],
    *,
    level_size: tuple[int, int],
    tile_size: int,
    limit: int = 12,
) -> list[TileKey]:
    level_w, level_h = int(level_size[0]), int(level_size[1])
    if level_w <= 0 or level_h <= 0:
        return []
    max_tx = max(0, (level_w - 1) // tile_size)
    max_ty = max(0, (level_h - 1) // tile_size)
    visible = list(visible_keys)
    visible_set = set(visible)
    queued: list[TileKey] = []
    seen: set[TileKey] = set()
    cap = max(0, int(limit))
    if cap == 0:
        return []
    for key in visible:
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                neighbor = TileKey(
                    level=key.level,
                    tx=max(0, min(max_tx, key.tx + dx)),
                    ty=max(0, min(max_ty, key.ty + dy)),
                )
                if neighbor in visible_set or neighbor in seen:
                    continue
                seen.add(neighbor)
                queued.append(neighbor)
                if len(queued) >= cap:
                    return queued
    return queued


def prioritize_tile_keys(
    keys: Sequence[TileKey],
    *,
    center: QtCore.QPointF,
    content_size: tuple[int, int],
    level_size: tuple[int, int],
    tile_size: int,
    tx: float = 0.0,
    ty: float = 0.0,
    sx: float = 1.0,
    sy: float = 1.0,
    rotation_deg: float = 0.0,
) -> tuple[TileKey, ...]:
    if not keys:
        return ()
    m11, m12, m21, m22, t_x, t_y = overlay_level_affine_components(
        content_size=content_size,
        level_size=level_size,
        tx=tx,
        ty=ty,
        sx=sx,
        sy=sy,
        rotation_deg=rotation_deg,
    )
    half_tile = tile_size * 0.5

    def _distance(tile_key: TileKey) -> float:
        lx = (tile_key.tx * tile_size) + half_tile
        ly = (tile_key.ty * tile_size) + half_tile
        tile_center_x = t_x + (m11 * lx) + (m21 * ly)
        tile_center_y = t_y + (m12 * lx) + (m22 * ly)
        return math.hypot(center.x() - tile_center_x, center.y() - tile_center_y)

    return tuple(sorted(keys, key=_distance))


def select_pyramid_level(
    *,
    level_count: int,
    effective_scale: float,
    level_downsamples: Sequence[float] | None = None,
) -> int:
    levels = max(1, int(level_count))
    if levels <= 1:
        return 0
    scale = float(effective_scale)
    if level_downsamples is None:
        level = 0
        while level + 1 < levels and scale < 0.5:
            level += 1
            scale *= 2.0
        return level

    if not math.isfinite(scale) or scale <= 0.0:
        target_downsample = math.inf
    else:
        target_downsample = 1.0 / scale

    best_level = 0
    best_downsample = -1.0
    for idx in range(min(levels, len(level_downsamples))):
        try:
            ds = float(level_downsamples[idx])
        except (TypeError, ValueError):
            continue
        if not math.isfinite(ds) or ds <= 0.0:
            continue
        if ds <= target_downsample + 1e-9 and ds > best_downsample:
            best_level = idx
            best_downsample = ds
    return best_level


def label_scene_to_level0(
    scene_pos: QtCore.QPointF,
    *,
    content_size: tuple[int, int],
    level0_size: tuple[int, int],
    transform: dict | None = None,
) -> tuple[int, int] | None:
    if not content_size[0] or not content_size[1]:
        return None
    level0_w, level0_h = int(level0_size[0]), int(level0_size[1])
    if level0_w <= 0 or level0_h <= 0:
        return None
    content_w = float(content_size[0])
    content_h = float(content_size[1])
    mapping = transform if isinstance(transform, dict) else {}
    sx = max(1e-6, opt_float(mapping, "sx", 1.0))
    sy = max(1e-6, opt_float(mapping, "sy", 1.0))
    tx = opt_float(mapping, "tx", 0.0)
    ty = opt_float(mapping, "ty", 0.0)
    normalized_x = (float(scene_pos.x()) - tx) / sx
    normalized_y = (float(scene_pos.y()) - ty) / sy
    if (
        normalized_x < 0.0
        or normalized_y < 0.0
        or normalized_x >= content_w
        or normalized_y >= content_h
    ):
        return None
    x = int(math.floor((normalized_x / content_w) * float(level0_w)))
    y = int(math.floor((normalized_y / content_h) * float(level0_h)))
    x = min(max(x, 0), max(0, level0_w - 1))
    y = min(max(y, 0), max(0, level0_h - 1))
    return x, y


def is_editable_shape(shape: Any) -> bool:
    other = dict(getattr(shape, "other_data", {}) or {})
    if not getattr(shape, "visible", True) or not bool(
        other.get("overlay_visible", True)
    ):
        return False
    if bool(other.get("overlay_locked", False)):
        return False
    if hasattr(shape, "is_locked") and shape.is_locked():
        return False
    if str(getattr(shape, "shape_type", "") or "").lower() == "mask":
        return False
    return bool(getattr(shape, "points", []) or [])


def is_selectable_shape(shape: Any) -> bool:
    other = dict(getattr(shape, "other_data", {}) or {})
    if not getattr(shape, "visible", True) or not bool(
        other.get("overlay_visible", True)
    ):
        return False
    if bool(other.get("overlay_locked", False)):
        return False
    if str(getattr(shape, "shape_type", "") or "").lower() == "mask":
        return False
    return bool(getattr(shape, "points", []) or [])


def compute_shape_hit_epsilon(*, content_size: tuple[int, int], scale: float) -> float:
    clamped_scale = max(float(scale), 0.01)
    width, height = content_size
    diagonal = math.hypot(float(width or 0), float(height or 0))
    diagonal_factor = min(
        1.0, max(0.0, (diagonal - 2048.0) / max(1.0, 32768.0 - 2048.0))
    )
    point_pixels = min(12.0, max(6.0, 8.0 + (2.0 * diagonal_factor)))
    return max(4.0, (point_pixels * 0.95) / clamped_scale)


def hit_test_shapes(
    shapes: Iterable[Any],
    scene_pos: QtCore.QPointF,
    *,
    content_size: tuple[int, int],
    scale: float,
) -> tuple[Any, int | None, str | None]:
    epsilon = compute_shape_hit_epsilon(content_size=content_size, scale=scale)
    for shape in reversed(list(shapes or [])):
        if not is_selectable_shape(shape):
            continue
        is_locked = hasattr(shape, "is_locked") and shape.is_locked()
        vertex_index = None
        try:
            vertex_index = shape.nearestVertex(scene_pos, epsilon)
        except (AttributeError, IndexError, RuntimeError, TypeError, ValueError):
            vertex_index = None
        if vertex_index is not None:
            if is_locked:
                return shape, None, "locked_shape"
            return shape, vertex_index, "vertex"
        shape_type = str(getattr(shape, "shape_type", "") or "").lower()
        if shape_type == "point":
            point = shape.points[0]
            distance = QtCore.QLineF(scene_pos, point).length()
            if distance <= epsilon:
                if is_locked:
                    return shape, None, "locked_shape"
                return shape, 0, "shape"
        elif shape_type in {"line", "linestrip"}:
            try:
                edge = shape.nearestEdge(scene_pos, epsilon)
            except (AttributeError, IndexError, RuntimeError, TypeError, ValueError):
                edge = None
            if (
                edge is not None
                and not is_locked
                and bool(getattr(shape, "canAddPoint", lambda: False)())
            ):
                return shape, edge, "edge"
            if edge is not None:
                return shape, None, ("locked_shape" if is_locked else "shape")
        else:
            try:
                edge = shape.nearestEdge(scene_pos, epsilon)
            except (AttributeError, IndexError, RuntimeError, TypeError, ValueError):
                edge = None
            if (
                edge is not None
                and not is_locked
                and bool(getattr(shape, "canAddPoint", lambda: False)())
            ):
                return shape, edge, "edge"
            try:
                contains = bool(shape.containsPoint(scene_pos))
            except (AttributeError, IndexError, RuntimeError, TypeError, ValueError):
                contains = False
            if contains:
                return shape, None, ("locked_shape" if is_locked else "shape")
    return None, None, None


def nearest_shape_vertex(
    shapes: Iterable[Any],
    scene_pos: QtCore.QPointF,
    *,
    epsilon: float,
    scale: float,
    exclude_shape: Any = None,
) -> QtCore.QPointF | None:
    clamped_scale = max(float(scale), 0.01)
    threshold = float(epsilon) / clamped_scale
    best_point: QtCore.QPointF | None = None
    best_distance: float | None = None
    for shape in reversed(list(shapes or [])):
        if shape is exclude_shape:
            continue
        if not is_editable_shape(shape):
            continue
        points = list(getattr(shape, "points", []) or [])
        if not points:
            continue
        try:
            vertex_index = shape.nearestVertex(scene_pos, threshold)
        except (AttributeError, IndexError, RuntimeError, TypeError, ValueError):
            vertex_index = None
        if vertex_index is None:
            continue
        try:
            candidate = QtCore.QPointF(points[int(vertex_index)])
        except (IndexError, TypeError, ValueError):
            continue
        distance = QtCore.QLineF(scene_pos, candidate).length()
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_point = candidate
    return best_point


def clamp_scene_point(
    point: QtCore.QPointF,
    scene_rect: QtCore.QRectF,
    *,
    allow_outside: bool = False,
) -> QtCore.QPointF:
    if allow_outside or scene_rect.isNull():
        return QtCore.QPointF(point)
    return QtCore.QPointF(
        min(max(float(point.x()), scene_rect.left()), scene_rect.right()),
        min(max(float(point.y()), scene_rect.top()), scene_rect.bottom()),
    )


def clamp_move_delta_to_scene(
    shapes: Iterable[Any],
    delta: QtCore.QPointF,
    scene_rect: QtCore.QRectF,
    *,
    allow_outside: bool = False,
) -> QtCore.QPointF | None:
    dx = float(delta.x())
    dy = float(delta.y())
    if not allow_outside:
        left = None
        top = None
        right = None
        bottom = None
        for shape in shapes:
            rect = shape.boundingRect()
            if rect is None:
                continue
            left = rect.left() if left is None else min(left, rect.left())
            top = rect.top() if top is None else min(top, rect.top())
            right = rect.right() if right is None else max(right, rect.right())
            bottom = rect.bottom() if bottom is None else max(bottom, rect.bottom())
        if left is None:
            return None
        if left + dx < scene_rect.left():
            dx += scene_rect.left() - (left + dx)
        if right + dx > scene_rect.right():
            dx -= (right + dx) - scene_rect.right()
        if top + dy < scene_rect.top():
            dy += scene_rect.top() - (top + dy)
        if bottom + dy > scene_rect.bottom():
            dy -= (bottom + dy) - scene_rect.bottom()
    bounded = QtCore.QPointF(dx, dy)
    if abs(bounded.x()) < 1e-8 and abs(bounded.y()) < 1e-8:
        return None
    return bounded


def compute_raster_overlay_handles(
    *,
    corners: dict[str, QtCore.QPointF],
    center: QtCore.QPointF,
    view_scale: float,
) -> dict[str, dict]:
    """Compute resize and rotation handles positioned along true outward edge normals."""
    nw = corners["nw"]
    ne = corners["ne"]
    se = corners["se"]
    sw = corners["sw"]

    def _midpoint(p1: QtCore.QPointF, p2: QtCore.QPointF) -> QtCore.QPointF:
        return QtCore.QPointF(
            (float(p1.x()) + float(p2.x())) * 0.5,
            (float(p1.y()) + float(p2.y())) * 0.5,
        )

    def _unit_vec(
        origin: QtCore.QPointF, target: QtCore.QPointF, fallback: tuple[float, float]
    ) -> tuple[float, float]:
        dx = float(target.x()) - float(origin.x())
        dy = float(target.y()) - float(origin.y())
        norm = math.hypot(dx, dy)
        if norm <= 1e-9:
            return fallback
        return dx / norm, dy / norm

    top_center = _midpoint(nw, ne)
    right_center = _midpoint(ne, se)
    bottom_center = _midpoint(sw, se)
    left_center = _midpoint(nw, sw)

    scale = max(1e-6, float(view_scale or 1.0))
    scene_per_px = 1.0 / scale
    margin = 14.0 * scene_per_px
    size = 16.0 * scene_per_px

    top_ux, top_uy = _unit_vec(center, top_center, (0.0, -1.0))
    right_ux, right_uy = _unit_vec(center, right_center, (1.0, 0.0))

    def _make_handle(
        cx: float, cy: float, cursor: QtCore.Qt.CursorShape, normal: tuple[float, float]
    ) -> dict:
        return {
            "center": QtCore.QPointF(cx, cy),
            "hit": QtCore.QRectF(cx - size, cy - size, size * 2.0, size * 2.0),
            "cursor": cursor,
            "normal": normal,
        }

    diag_offset = margin * 0.7
    rotate_dist = margin + (size * 1.6)
    return {
        "left": _make_handle(
            float(left_center.x()) - (right_ux * margin),
            float(left_center.y()) - (right_uy * margin),
            QtCore.Qt.SizeHorCursor,
            (-right_ux, -right_uy),
        ),
        "right": _make_handle(
            float(right_center.x()) + (right_ux * margin),
            float(right_center.y()) + (right_uy * margin),
            QtCore.Qt.SizeHorCursor,
            (right_ux, right_uy),
        ),
        "top": _make_handle(
            float(top_center.x()) + (top_ux * margin),
            float(top_center.y()) + (top_uy * margin),
            QtCore.Qt.SizeVerCursor,
            (top_ux, top_uy),
        ),
        "bottom": _make_handle(
            float(bottom_center.x()) - (top_ux * margin),
            float(bottom_center.y()) - (top_uy * margin),
            QtCore.Qt.SizeVerCursor,
            (-top_ux, -top_uy),
        ),
        "nw": _make_handle(
            float(nw.x()) + ((-right_ux + top_ux) * diag_offset),
            float(nw.y()) + ((-right_uy + top_uy) * diag_offset),
            QtCore.Qt.SizeFDiagCursor,
            (-right_ux + top_ux, -right_uy + top_uy),
        ),
        "ne": _make_handle(
            float(ne.x()) + ((right_ux + top_ux) * diag_offset),
            float(ne.y()) + ((right_uy + top_uy) * diag_offset),
            QtCore.Qt.SizeBDiagCursor,
            (right_ux + top_ux, right_uy + top_uy),
        ),
        "sw": _make_handle(
            float(sw.x()) + ((-right_ux - top_ux) * diag_offset),
            float(sw.y()) + ((-right_uy - top_uy) * diag_offset),
            QtCore.Qt.SizeBDiagCursor,
            (-right_ux - top_ux, -right_uy - top_uy),
        ),
        "se": _make_handle(
            float(se.x()) + ((right_ux - top_ux) * diag_offset),
            float(se.y()) + ((right_uy - top_uy) * diag_offset),
            QtCore.Qt.SizeFDiagCursor,
            (right_ux - top_ux, right_uy - top_uy),
        ),
        "rotate": _make_handle(
            float(top_center.x()) + (top_ux * rotate_dist),
            float(top_center.y()) + (top_uy * rotate_dist),
            QtCore.Qt.OpenHandCursor,
            (top_ux, top_uy),
        ),
    }


__all__ = [
    "RASTER_OVERLAY_ARROW_HANDLES",
    "TileCache",
    "TileKey",
    "clamp_move_delta_to_scene",
    "clamp_scene_point",
    "compute_raster_overlay_arrow_drag_transform",
    "compute_raster_overlay_handles",
    "compute_shape_hit_epsilon",
    "hit_test_shapes",
    "is_editable_shape",
    "is_selectable_shape",
    "label_scene_to_level0",
    "nearest_shape_vertex",
    "normalize_angle_deg",
    "opt_float",
    "opt_int",
    "overlay_affine_matrix",
    "overlay_level_affine_components",
    "overlay_scene_from_local",
    "prefetch_tile_keys",
    "prioritize_tile_keys",
    "raster_overlay_axis_scene_vectors",
    "raster_overlay_scene_bounds",
    "raster_overlay_scene_center",
    "raster_overlay_scene_corners",
    "rotation_angle_deg",
    "select_pyramid_level",
    "tile_scene_metrics",
    "visible_tile_keys_for_rect",
]
