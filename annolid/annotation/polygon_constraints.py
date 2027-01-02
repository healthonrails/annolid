"""Deterministic ownership constraints for generated instance geometry."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from shapely import make_valid, unary_union
from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points

from annolid.utils.body_part_shapes import (
    extract_body_part_parent_instance,
    is_body_part_shape_payload,
)
from annolid.utils.mask_geometry import tight_mask_bbox


# LabelMe polygons have no explicit topology or shared-edge ownership. A small
# clearance makes that ownership unambiguous while remaining well below one
# raster pixel, minimizing its effect when the polygon is rasterized.
DEFAULT_POLYGON_CLEARANCE_PX = 1e-3


@dataclass(frozen=True)
class PolygonConflictResolution:
    """Result of enforcing exclusive ownership across a shape batch."""

    shapes: tuple[object, ...]
    adjusted_shape_indices: tuple[int, ...]
    dropped_shape_indices: tuple[int, ...]


def _normalize_priorities(
    count: int,
    priorities: Sequence[float] | None,
) -> list[float]:
    if priorities is not None:
        try:
            priority_count = len(priorities)
        except TypeError as exc:
            raise ValueError("Polygon priorities must be a sized sequence.") from exc
        if priority_count != count:
            raise ValueError(f"Expected {count} priorities, received {priority_count}.")

    normalized: list[float] = []
    for index in range(count):
        try:
            value = float(priorities[index]) if priorities is not None else 0.0
        except (TypeError, ValueError):
            value = 0.0
        normalized.append(value if math.isfinite(value) else 0.0)
    return normalized


def make_instance_masks_exclusive(
    masks: Sequence[np.ndarray],
    scores: Sequence[float] | None = None,
) -> list[np.ndarray]:
    """Assign every foreground pixel to at most one instance.

    Text-prompt segmentation predicts each detection independently, so two masks
    can claim the same pixels. Higher-confidence instances win those pixels;
    stable input order breaks ties. Returned masks preserve input order and never
    share foreground pixels.
    """

    normalized = [np.asarray(mask).astype(bool) for mask in masks]
    if not normalized:
        return []

    expected_shape = normalized[0].shape
    if len(expected_shape) != 2:
        raise ValueError(f"Instance masks must be 2D, got {expected_shape!r}.")
    for mask in normalized[1:]:
        if mask.shape != expected_shape:
            raise ValueError(
                "Instance masks must share one shape, got "
                f"{expected_shape!r} and {mask.shape!r}."
            )

    normalized_scores = _normalize_priorities(len(normalized), scores)
    priority_order = sorted(
        range(len(normalized)),
        key=lambda index: (-normalized_scores[index], index),
    )
    claimed = np.zeros(expected_shape, dtype=bool)
    exclusive = [np.zeros(expected_shape, dtype=bool) for _ in normalized]
    for index in priority_order:
        mask = normalized[index]
        bbox = tight_mask_bbox(mask)
        if bbox is None:
            continue
        x0, y0, x1, y1 = bbox
        sub_mask = mask[y0:y1, x0:x1]
        sub_claimed = claimed[y0:y1, x0:x1]
        owned = sub_mask & ~sub_claimed
        if np.any(owned):
            exclusive[index][y0:y1, x0:x1] = owned
        sub_claimed |= sub_mask
    return exclusive


def _polygon_from_shape(shape: object) -> tuple[Polygon | None, bool, bool]:
    """Return normalized geometry, whether it is a polygon, and whether it changed."""

    shape_type = str(getattr(shape, "shape_type", "polygon") or "polygon")
    points = getattr(shape, "points", None)
    if shape_type != "polygon":
        return None, False, False
    if not isinstance(points, list) or len(points) < 3:
        return None, True, False

    coordinates: list[tuple[float, float]] = []
    try:
        for point in points:
            if hasattr(point, "x") and hasattr(point, "y"):
                coordinates.append((float(point.x()), float(point.y())))
            else:
                coordinates.append((float(point[0]), float(point[1])))
    except (IndexError, TypeError, ValueError):
        return None, True, False

    if not all(math.isfinite(value) for point in coordinates for value in point):
        return None, True, False
    original = Polygon(coordinates)
    polygon = _largest_polygon(make_valid(original))
    return polygon, True, not original.is_valid


def _largest_polygon(geometry: BaseGeometry) -> Polygon | None:
    """Return the largest polygonal component supported by LabelMe shapes."""

    if geometry.is_empty:
        return None
    if isinstance(geometry, Polygon):
        return geometry if geometry.area > 0 else None
    if isinstance(geometry, MultiPolygon):
        candidates = list(geometry.geoms)
    elif isinstance(geometry, GeometryCollection):
        candidates = [
            part for part in geometry.geoms if isinstance(part, (Polygon, MultiPolygon))
        ]
        candidates = [
            polygon
            for part in candidates
            for polygon in (part.geoms if isinstance(part, MultiPolygon) else [part])
        ]
    else:
        return None
    return max(candidates, key=lambda polygon: polygon.area, default=None)


def _replace_shape_points(shape: object, polygon: Polygon) -> None:
    old_points = getattr(shape, "points")
    coordinates = list(polygon.exterior.coords)[:-1]
    template = old_points[0]

    if hasattr(template, "x") and hasattr(template, "y"):
        point_type = type(template)
        new_points = [point_type(float(x), float(y)) for x, y in coordinates]
    elif isinstance(template, tuple):
        new_points = [(float(x), float(y)) for x, y in coordinates]
    else:
        new_points = [[float(x), float(y)] for x, y in coordinates]

    shape.points = new_points
    if hasattr(shape, "point_labels"):
        shape.point_labels = [1] * len(new_points)
    if hasattr(shape, "shared_vertex_ids"):
        shape.shared_vertex_ids = [""] * len(new_points)
    if hasattr(shape, "shared_edge_ids"):
        shape.shared_edge_ids = [""] * len(new_points)
    if hasattr(shape, "point_shared_ids"):
        shape.point_shared_ids = [None] * len(new_points)


def _open_polygon_interiors(
    polygon: Polygon,
    clearance: float,
) -> Polygon | None:
    """Convert holes to narrow exterior channels for a single-ring format.

    LabelMe polygons serialize one exterior ring and cannot preserve interior
    rings. Clipping a lower-priority polygon around a contained owner can create
    such a ring. Opening each hole to the exterior retains a single valid polygon
    without silently filling the claimed region again during serialization.
    """

    resolved: Polygon | None = polygon
    remaining_holes = len(polygon.interiors)
    while resolved is not None and resolved.interiors:
        if remaining_holes <= 0:  # Defensive guard against invalid topology.
            return None
        exterior_point, interior_point = nearest_points(
            LineString(resolved.exterior.coords),
            LineString(resolved.interiors[0].coords),
        )
        channel = LineString([exterior_point, interior_point]).buffer(
            clearance,
            cap_style="square",
            join_style="mitre",
        )
        resolved = _largest_polygon(make_valid(resolved.difference(channel)))
        remaining_holes -= 1
    return resolved


def _parent_keys_for_shape(shape: object) -> tuple[str, str]:
    label = str(getattr(shape, "label", "") or "").strip()
    flags = getattr(shape, "flags", None)
    other = getattr(shape, "other_data", None)
    inst = str(getattr(shape, "instance_label", "") or "").strip()
    if not inst and isinstance(flags, dict):
        inst = str(flags.get("instance_label") or "").strip()
    if not inst and isinstance(other, dict):
        inst = str(other.get("instance_label") or "").strip()
    gid = getattr(shape, "group_id", None)
    gid_key = "" if gid is None or isinstance(gid, bool) else str(gid).strip()
    return (inst or label), gid_key


def resolve_polygon_shape_conflicts(
    shapes: Sequence[object],
    priorities: Sequence[float] | None = None,
    *,
    clearance_px: float = DEFAULT_POLYGON_CLEARANCE_PX,
) -> PolygonConflictResolution:
    """Make generated polygon shapes geometrically disjoint while respecting parent-part hierarchy.

    Shapes are processed from highest to lowest priority, with stable input order
    breaking ties. Whole-instance polygons compete with peer whole-instance
    polygons, whereas intra-instance body-part polygons (``is_body_part=True``)
    are clipped inside their parent instance polygon (when present in the batch)
    and compete only with sibling body-part polygons of the same parent.
    """

    clearance = float(clearance_px)
    if not math.isfinite(clearance) or clearance <= 0:
        raise ValueError("Polygon clearance must be a finite positive value.")

    shape_list = list(shapes)
    normalized_priorities = _normalize_priorities(len(shape_list), priorities)
    is_part_flags = [is_body_part_shape_payload(shape) for shape in shape_list]

    parent_order = sorted(
        (idx for idx in range(len(shape_list)) if not is_part_flags[idx]),
        key=lambda index: (-normalized_priorities[index], index),
    )
    part_indices = [idx for idx in range(len(shape_list)) if is_part_flags[idx]]
    part_scopes: dict[int, tuple[str, str]] = {}
    for idx in part_indices:
        p_shape = shape_list[idx]
        p_hint = extract_body_part_parent_instance(p_shape)
        p_gid = getattr(p_shape, "group_id", None)
        p_gid_key = (
            "" if p_gid is None or isinstance(p_gid, bool) else str(p_gid).strip()
        )
        part_scopes[idx] = (p_hint, p_gid_key)

    containment_depth: dict[int, int] = {idx: 0 for idx in part_indices}
    if len(part_indices) >= 2:
        part_geoms_by_scope: dict[
            tuple[str, str], dict[int, tuple[Polygon, float]]
        ] = {}
        for idx in part_indices:
            poly, _is_poly, _rep = _polygon_from_shape(shape_list[idx])
            if poly is not None and poly.area > 0:
                part_geoms_by_scope.setdefault(part_scopes[idx], {})[idx] = (
                    poly,
                    float(poly.area),
                )
        for scoped_geoms in part_geoms_by_scope.values():
            if len(scoped_geoms) < 2:
                continue
            for idx_a, (poly_a, area_a) in scoped_geoms.items():
                ax0, ay0, ax1, ay1 = poly_a.bounds
                depth = 0
                for idx_b, (poly_b, area_b) in scoped_geoms.items():
                    if idx_a == idx_b or area_a >= 0.85 * area_b:
                        continue
                    if normalized_priorities[idx_b] > normalized_priorities[idx_a]:
                        continue
                    bx0, by0, bx1, by1 = poly_b.bounds
                    if ax1 < bx0 or ax0 > bx1 or ay1 < by0 or ay0 > by1:
                        continue
                    if float(poly_a.intersection(poly_b).area) >= 0.80 * area_a:
                        depth += 1
                containment_depth[idx_a] = depth

    part_order = sorted(
        part_indices,
        key=lambda index: (
            -normalized_priorities[index],
            -containment_depth.get(index, 0),
            index,
        ),
    )

    accepted_by_index: dict[int, object] = {}
    accepted_polygons: list[tuple[Polygon, tuple[float, float, float, float]]] = []
    parent_by_name_gid: dict[tuple[str, str], Polygon] = {}
    parent_by_name: dict[str, Polygon] = {}
    parent_name_counts: dict[str, int] = {}
    parent_by_gid: dict[str, Polygon] = {}
    neighbor_margin = max(clearance * 8.0, 1.0)
    adjusted: list[int] = []
    dropped: list[int] = []

    for index in parent_order:
        shape = shape_list[index]
        polygon, is_polygon, needs_replacement = _polygon_from_shape(shape)
        if polygon is None:
            if is_polygon:
                dropped.append(index)
            else:
                accepted_by_index[index] = shape
            continue

        resolved = polygon
        if resolved.interiors:
            resolved = _open_polygon_interiors(resolved, clearance)
            needs_replacement = True
            if resolved is None:
                dropped.append(index)
                continue
        if accepted_polygons:
            rx0, ry0, rx1, ry1 = resolved.bounds
            has_collision = any(
                ax0 <= rx1
                and ax1 >= rx0
                and ay0 <= ry1
                and ay1 >= ry0
                and not resolved.disjoint(acc_poly)
                for acc_poly, (ax0, ay0, ax1, ay1) in accepted_polygons
            )
            if has_collision:
                nearby_claimed = [
                    acc_poly
                    for acc_poly, (ax0, ay0, ax1, ay1) in accepted_polygons
                    if ax0 <= rx1 + neighbor_margin
                    and ax1 >= rx0 - neighbor_margin
                    and ay0 <= ry1 + neighbor_margin
                    and ay1 >= ry0 - neighbor_margin
                ]
                local_claimed = (
                    nearby_claimed[0]
                    if len(nearby_claimed) == 1
                    else unary_union(nearby_claimed)
                )
                exclusion = local_claimed.buffer(
                    clearance,
                    quad_segs=1,
                    join_style="mitre",
                )
                resolved = _largest_polygon(make_valid(resolved.difference(exclusion)))
                if resolved is not None and resolved.interiors:
                    resolved = _open_polygon_interiors(resolved, clearance)
                if resolved is None:
                    dropped.append(index)
                    continue
                needs_replacement = True

        if needs_replacement:
            _replace_shape_points(shape, resolved)
            adjusted.append(index)

        accepted_by_index[index] = shape
        accepted_polygons.append((resolved, resolved.bounds))
        pname, pgid = _parent_keys_for_shape(shape)
        if pname and pgid and (pname, pgid) not in parent_by_name_gid:
            parent_by_name_gid[(pname, pgid)] = resolved
        if pname:
            parent_name_counts[pname] = parent_name_counts.get(pname, 0) + 1
            if pname not in parent_by_name:
                parent_by_name[pname] = resolved
        if pgid and pgid not in parent_by_gid:
            parent_by_gid[pgid] = resolved

    if part_order:
        sibling_accepted: dict[
            tuple[str, str], list[tuple[Polygon, tuple[float, float, float, float]]]
        ] = {}
        for index in part_order:
            shape = shape_list[index]
            polygon, is_polygon, needs_replacement = _polygon_from_shape(shape)
            if polygon is None:
                if is_polygon:
                    dropped.append(index)
                else:
                    accepted_by_index[index] = shape
                continue

            resolved = polygon
            parent_hint, gid_key = part_scopes[index]
            parent_poly: Polygon | None = None
            if parent_hint and gid_key:
                parent_poly = parent_by_name_gid.get((parent_hint, gid_key))
            if parent_poly is None and gid_key:
                parent_poly = parent_by_gid.get(gid_key)
            if parent_poly is None and parent_hint:
                # Only fall back to name-only matching when unambiguous.
                if parent_name_counts.get(parent_hint, 0) == 1:
                    parent_poly = parent_by_name.get(parent_hint)

            if parent_hint and gid_key:
                scope_key = (parent_hint, gid_key)
            elif parent_hint:
                scope_key = (parent_hint, "")
            elif gid_key:
                scope_key = ("", gid_key)
            else:
                scope_key = ("__parts__", "")
            if parent_poly is not None and not parent_poly.covers(resolved):
                clipped = _largest_polygon(
                    make_valid(resolved.intersection(parent_poly))
                )
                if clipped is None:
                    dropped.append(index)
                    continue
                resolved = clipped
                needs_replacement = True

            if resolved.interiors:
                resolved = _open_polygon_interiors(resolved, clearance)
                needs_replacement = True
                if resolved is None:
                    dropped.append(index)
                    continue

            scope_polys = sibling_accepted.setdefault(scope_key, [])
            if scope_polys:
                rx0, ry0, rx1, ry1 = resolved.bounds
                has_collision = any(
                    ax0 <= rx1
                    and ax1 >= rx0
                    and ay0 <= ry1
                    and ay1 >= ry0
                    and not resolved.disjoint(acc_poly)
                    for acc_poly, (ax0, ay0, ax1, ay1) in scope_polys
                )
                if has_collision:
                    nearby_claimed = [
                        acc_poly
                        for acc_poly, (ax0, ay0, ax1, ay1) in scope_polys
                        if ax0 <= rx1 + neighbor_margin
                        and ax1 >= rx0 - neighbor_margin
                        and ay0 <= ry1 + neighbor_margin
                        and ay1 >= ry0 - neighbor_margin
                    ]
                    local_claimed = (
                        nearby_claimed[0]
                        if len(nearby_claimed) == 1
                        else unary_union(nearby_claimed)
                    )
                    exclusion = local_claimed.buffer(
                        clearance,
                        quad_segs=1,
                        join_style="mitre",
                    )
                    resolved = _largest_polygon(
                        make_valid(resolved.difference(exclusion))
                    )
                    if resolved is not None and resolved.interiors:
                        resolved = _open_polygon_interiors(resolved, clearance)
                    if resolved is None:
                        dropped.append(index)
                        continue
                    needs_replacement = True

            if needs_replacement:
                _replace_shape_points(shape, resolved)
                adjusted.append(index)

            accepted_by_index[index] = shape
            scope_polys.append((resolved, resolved.bounds))

    return PolygonConflictResolution(
        shapes=tuple(
            accepted_by_index[index]
            for index in range(len(shape_list))
            if index in accepted_by_index
        ),
        adjusted_shape_indices=tuple(sorted(adjusted)),
        dropped_shape_indices=tuple(sorted(dropped)),
    )
