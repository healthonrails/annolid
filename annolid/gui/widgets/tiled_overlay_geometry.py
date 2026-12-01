"""Pure tile cache, affine projection, and interactive handle geometry helpers."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
import threading

from qtpy import QtCore, QtGui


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
    "TileCache",
    "TileKey",
    "compute_raster_overlay_handles",
    "normalize_angle_deg",
    "overlay_affine_matrix",
    "overlay_level_affine_components",
    "overlay_scene_from_local",
    "tile_scene_metrics",
    "visible_tile_keys_for_rect",
]
