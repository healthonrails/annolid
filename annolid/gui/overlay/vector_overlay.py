from __future__ import annotations

from dataclasses import dataclass, field

import math
from typing import Any

import numpy as np

from annolid.utils.coerce import safe_float, safe_int


@dataclass
class OverlayTransform:
    tx: float = 0.0
    ty: float = 0.0
    sx: float = 1.0
    sy: float = 1.0
    rotation_deg: float = 0.0
    opacity: float = 0.5
    visible: bool = True
    z_order: int = 0


@dataclass
class VectorShape:
    id: str
    kind: str
    points: list[tuple[float, float]]
    label: str | None = None
    stroke: str | None = None
    fill: str | None = None
    text: str | None = None
    locked: bool = False
    source_tag: str | None = None
    layer_name: str | None = None
    source_path: str | None = None


def vector_shape_to_dict(shape: VectorShape) -> dict[str, Any]:
    return {
        "id": str(shape.id or ""),
        "kind": str(shape.kind or ""),
        "points": [(float(x), float(y)) for x, y in list(shape.points or [])],
        "label": str(shape.label or "") or None,
        "stroke": str(shape.stroke or "") or None,
        "fill": str(shape.fill or "") or None,
        "text": str(shape.text or "") or None,
        "locked": bool(shape.locked),
        "source_tag": str(shape.source_tag or "") or None,
        "layer_name": str(shape.layer_name or "") or None,
        "source_path": str(shape.source_path or "") or None,
    }


def vector_shape_from_dict(
    value: dict[str, Any] | VectorShape | None,
) -> VectorShape | None:
    if isinstance(value, VectorShape):
        return value
    if not isinstance(value, dict):
        return None
    data = value
    shape_id = str(data.get("id", "") or "")
    kind = str(data.get("kind", "") or "")
    if not shape_id or not kind:
        return None
    raw_points = data.get("points")
    points: list[tuple[float, float]] = []
    if isinstance(raw_points, (list, tuple)):
        for point in raw_points:
            if isinstance(point, (list, tuple)) and len(point) >= 2:
                px = safe_float(point[0], default=None)
                py = safe_float(point[1], default=None)
                if px is not None and py is not None:
                    points.append((px, py))
    return VectorShape(
        id=shape_id,
        kind=kind,
        points=points,
        label=str(data.get("label", "") or "") or None,
        stroke=str(data.get("stroke", "") or "") or None,
        fill=str(data.get("fill", "") or "") or None,
        text=str(data.get("text", "") or "") or None,
        locked=bool(data.get("locked", False)),
        source_tag=str(data.get("source_tag", "") or "") or None,
        layer_name=str(data.get("layer_name", "") or "") or None,
        source_path=str(data.get("source_path", "") or "") or None,
    )


@dataclass
class OverlayDocument:
    source_path: str
    layer_name: str | None = None
    transform: OverlayTransform = field(default_factory=OverlayTransform)
    shapes: list[VectorShape] = field(default_factory=list)
    source_kind: str = "svg"
    source_shapes: list[VectorShape] = field(default_factory=list)
    landmark_pairs: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class OverlayLandmarkPairState:
    pair_id: str
    overlay_label: str | None = None
    image_label: str | None = None
    overlay_element_id: str | None = None
    image_shape_key: str | None = None


@dataclass
class OverlayRecordModel:
    id: str
    source_path: str
    source_kind: str = "svg"
    shape_count: int = 0
    transform: OverlayTransform = field(default_factory=OverlayTransform)
    metadata: dict[str, Any] = field(default_factory=dict)
    source_shapes: list[VectorShape] = field(default_factory=list)
    editable_shapes: list[VectorShape] = field(default_factory=list)
    landmark_pairs: list[OverlayLandmarkPairState] = field(default_factory=list)


def overlay_transform_to_dict(transform: OverlayTransform) -> dict[str, Any]:
    return {
        "tx": float(transform.tx),
        "ty": float(transform.ty),
        "sx": float(transform.sx),
        "sy": float(transform.sy),
        "rotation_deg": float(transform.rotation_deg),
        "opacity": float(transform.opacity),
        "visible": bool(transform.visible),
        "z_order": int(transform.z_order),
    }


def overlay_transform_from_dict(
    value: dict[str, Any] | None,
    *,
    default: OverlayTransform | None = None,
) -> OverlayTransform:
    base = default or OverlayTransform()
    data = value if isinstance(value, dict) else {}
    tx = safe_float(data.get("tx"), default=base.tx)
    ty = safe_float(data.get("ty"), default=base.ty)
    sx = safe_float(data.get("sx"), default=base.sx)
    sy = safe_float(data.get("sy"), default=base.sy)
    rotation_deg = safe_float(data.get("rotation_deg"), default=base.rotation_deg)
    opacity = safe_float(data.get("opacity"), default=base.opacity)
    z_order = safe_int(data.get("z_order"), default=base.z_order)
    raw_visible = data.get("visible")
    visible = base.visible if raw_visible is None else bool(raw_visible)
    return OverlayTransform(
        tx=float(base.tx if tx is None else tx),
        ty=float(base.ty if ty is None else ty),
        sx=float(base.sx if sx is None else sx),
        sy=float(base.sy if sy is None else sy),
        rotation_deg=float(base.rotation_deg if rotation_deg is None else rotation_deg),
        opacity=max(0.0, min(1.0, float(base.opacity if opacity is None else opacity))),
        visible=visible,
        z_order=int(base.z_order if z_order is None else z_order),
    )


def overlay_landmark_pair_to_dict(
    pair: OverlayLandmarkPairState,
) -> dict[str, Any]:
    return {
        "pair_id": str(pair.pair_id or ""),
        "overlay_label": str(pair.overlay_label or "") or None,
        "image_label": str(pair.image_label or "") or None,
        "overlay_element_id": str(pair.overlay_element_id or "") or None,
        "image_shape_key": str(pair.image_shape_key or "") or None,
    }


def overlay_landmark_pair_from_dict(
    value: dict[str, Any] | None,
) -> OverlayLandmarkPairState | None:
    if not isinstance(value, dict):
        return None
    data = value
    pair_id = str(data.get("pair_id", "") or "")
    if not pair_id:
        return None
    return OverlayLandmarkPairState(
        pair_id=pair_id,
        overlay_label=str(data.get("overlay_label", "") or "") or None,
        image_label=str(data.get("image_label", "") or "") or None,
        overlay_element_id=str(data.get("overlay_element_id", "") or "") or None,
        image_shape_key=str(data.get("image_shape_key", "") or "") or None,
    )


def overlay_record_from_dict(value: dict[str, Any] | None) -> OverlayRecordModel | None:
    if not isinstance(value, dict):
        return None
    data = value
    overlay_id = str(data.get("id", "") or "")
    if not overlay_id:
        return None
    raw_metadata = data.get("metadata")
    metadata = dict(raw_metadata) if isinstance(raw_metadata, dict) else {}
    raw_pairs = data.get("landmark_pairs")
    if not isinstance(raw_pairs, (list, tuple)):
        raw_pairs = metadata.get("landmark_pairs")
    landmark_pairs = (
        [
            pair
            for pair in (overlay_landmark_pair_from_dict(item) for item in raw_pairs)
            if pair is not None
        ]
        if isinstance(raw_pairs, (list, tuple))
        else []
    )
    raw_source = data.get("source_shapes")
    if not isinstance(raw_source, (list, tuple)):
        raw_source = metadata.get("source_shapes")
    source_shapes = (
        [
            shape
            for shape in (vector_shape_from_dict(item) for item in raw_source)
            if shape is not None
        ]
        if isinstance(raw_source, (list, tuple))
        else []
    )
    raw_editable = data.get("editable_shapes")
    editable_shapes = (
        [
            shape
            for shape in (vector_shape_from_dict(item) for item in raw_editable)
            if shape is not None
        ]
        if isinstance(raw_editable, (list, tuple))
        else []
    )
    source_kind = str(data.get("source_kind") or metadata.get("source_kind") or "svg")
    shape_count = safe_int(data.get("shape_count"), default=0)
    return OverlayRecordModel(
        id=overlay_id,
        source_path=str(data.get("source", "") or ""),
        source_kind=source_kind,
        shape_count=max(0, int(shape_count or 0)),
        transform=overlay_transform_from_dict(data.get("transform")),
        metadata=metadata,
        source_shapes=list(source_shapes),
        editable_shapes=list(editable_shapes),
        landmark_pairs=landmark_pairs,
    )


def overlay_record_to_dict(record: OverlayRecordModel) -> dict[str, Any]:
    metadata = dict(record.metadata or {})
    metadata.setdefault("source_kind", str(record.source_kind or "svg"))
    serialized_source = [
        vector_shape_to_dict(shape) for shape in list(record.source_shapes or [])
    ]
    serialized_pairs = [
        overlay_landmark_pair_to_dict(pair)
        for pair in list(record.landmark_pairs or [])
    ]
    metadata["source_shapes"] = serialized_source
    metadata["landmark_pairs"] = serialized_pairs
    return {
        "id": str(record.id or ""),
        "source": str(record.source_path or ""),
        "source_kind": str(record.source_kind or "svg"),
        "shape_count": int(record.shape_count or len(record.editable_shapes or [])),
        "metadata": metadata,
        "transform": overlay_transform_to_dict(record.transform),
        "source_shapes": serialized_source,
        "editable_shapes": [
            vector_shape_to_dict(shape) for shape in list(record.editable_shapes or [])
        ],
        "landmark_pairs": serialized_pairs,
    }


def overlay_transform_to_matrix(transform: OverlayTransform) -> np.ndarray:
    radians = math.radians(float(transform.rotation_deg))
    cos_theta = math.cos(radians)
    sin_theta = math.sin(radians)
    matrix = np.array(
        [
            [transform.sx * cos_theta, -transform.sy * sin_theta, transform.tx],
            [transform.sx * sin_theta, transform.sy * cos_theta, transform.ty],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    return matrix


def points_bounds_center(points: list[tuple[float, float]]) -> tuple[float, float]:
    if not points:
        return (0.0, 0.0)
    xs = [float(x) for x, _ in points]
    ys = [float(y) for _, y in points]
    return ((min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0)


def _rotation_matrix_3x3(angle_deg: float) -> np.ndarray:
    radians = math.radians(float(angle_deg))
    cos_theta = math.cos(radians)
    sin_theta = math.sin(radians)
    return np.array(
        [[cos_theta, -sin_theta, 0.0], [sin_theta, cos_theta, 0.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )


def overlay_delta_matrix(
    current: OverlayTransform,
    target: OverlayTransform,
    *,
    pivot: tuple[float, float] | None = None,
) -> np.ndarray:
    pivot_x, pivot_y = pivot if pivot is not None else (0.0, 0.0)
    vals = (
        float(pivot_x),
        float(pivot_y),
        float(current.tx),
        float(current.ty),
        float(current.sx),
        float(current.sy),
        float(current.rotation_deg),
        float(target.tx),
        float(target.ty),
        float(target.sx),
        float(target.sy),
        float(target.rotation_deg),
    )
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("Overlay transform parameters and pivot must be finite")
    if abs(float(current.sx)) < 1e-8 or abs(float(current.sy)) < 1e-8:
        raise ValueError("Current overlay scale must be non-zero")
    if abs(float(target.sx)) < 1e-8 or abs(float(target.sy)) < 1e-8:
        raise ValueError("Target overlay scale must be non-zero")

    delta_tx = float(target.tx) - float(current.tx)
    delta_ty = float(target.ty) - float(current.ty)
    scale_x = float(target.sx) / float(current.sx)
    scale_y = float(target.sy) / float(current.sy)

    translate_to_origin = np.array(
        [[1.0, 0.0, -float(pivot_x)], [0.0, 1.0, -float(pivot_y)], [0.0, 0.0, 1.0]],
        dtype=float,
    )
    scale_matrix = np.array(
        [[scale_x, 0.0, 0.0], [0.0, scale_y, 0.0], [0.0, 0.0, 1.0]], dtype=float
    )
    # Exact non-commutative delta: M_target * M_current^-1 about pivot =
    # R(theta_target) @ S(sx_t / sx_c, sy_t / sy_c) @ R(-theta_current).
    unrotate_current = _rotation_matrix_3x3(-float(current.rotation_deg))
    rotate_target = _rotation_matrix_3x3(float(target.rotation_deg))
    translate_from_origin = np.array(
        [[1.0, 0.0, float(pivot_x)], [0.0, 1.0, float(pivot_y)], [0.0, 0.0, 1.0]],
        dtype=float,
    )
    translate_delta = np.array(
        [[1.0, 0.0, delta_tx], [0.0, 1.0, delta_ty], [0.0, 0.0, 1.0]], dtype=float
    )
    return (
        translate_delta
        @ translate_from_origin
        @ rotate_target
        @ scale_matrix
        @ unrotate_current
        @ translate_to_origin
    )
