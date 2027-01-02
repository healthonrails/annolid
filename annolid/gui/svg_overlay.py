from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from uuid import uuid4

from qtpy import QtCore

from annolid.gui.overlay import OverlayTransform, VectorShape, overlay_transform_to_dict
from annolid.gui.shape import Shape
from annolid.io.vector.svg_import import (
    ImportedVectorDocument,
    flatten_svg_path,
)
from annolid.io.vector import import_vector_document


@dataclass(frozen=True)
class SvgImportResult:
    shapes: list[Shape]
    metadata: dict[str, object]


def _normalize_shape_labels(shapes: list[Shape]) -> None:
    counts: dict[str, int] = {}
    total: dict[str, int] = {}
    for shape in list(shapes or []):
        label = str(getattr(shape, "label", "") or "").strip() or "shape"
        total[label] = int(total.get(label, 0) or 0) + 1
    used_labels: set[str] = {label for label, count in total.items() if count == 1}
    for shape in list(shapes or []):
        label = str(getattr(shape, "label", "") or "").strip() or "shape"
        if int(total.get(label, 0) or 0) <= 1:
            shape.label = label
            used_labels.add(label)
            continue
        index = int(counts.get(label, 0) or 0) + 1
        candidate = f"{label}_{index}"
        while candidate in used_labels:
            index += 1
            candidate = f"{label}_{index}"
        counts[label] = index
        used_labels.add(candidate)
        shape.label = candidate


def _points_close(p1: tuple[float, float], p2: tuple[float, float]) -> bool:
    return math.isclose(p1[0], p2[0], abs_tol=1e-6) and math.isclose(
        p1[1], p2[1], abs_tol=1e-6
    )


def _looks_like_axis_aligned_rectangle(points: list[tuple[float, float]]) -> bool:
    pts = [(float(x), float(y)) for x, y in list(points or [])]
    if len(pts) < 4:
        return False
    if len(pts) >= 2 and _points_close(pts[0], pts[-1]):
        pts = pts[:-1]
    if len(pts) != 4:
        return False
    xs = sorted({round(x, 6) for x, _ in pts})
    ys = sorted({round(y, 6) for _, y in pts})
    if len(xs) != 2 or len(ys) != 2:
        return False
    corners = {(xs[0], ys[0]), (xs[1], ys[0]), (xs[1], ys[1]), (xs[0], ys[1])}
    normalized = {(round(x, 6), round(y, 6)) for x, y in pts}
    if normalized != corners:
        return False
    # Ensure consecutive vertices follow perimeter edges (rejects self-intersecting bowties).
    for i in range(4):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % 4]
        same_x = math.isclose(x0, x1, abs_tol=1e-5)
        same_y = math.isclose(y0, y1, abs_tol=1e-5)
        if not (same_x ^ same_y):
            return False
    return True


def _bbox_only_overlay(shapes: list[Shape]) -> bool:
    if not shapes:
        return False
    polygon_shapes = [
        s for s in shapes if str(getattr(s, "shape_type", "")).lower() == "polygon"
    ]
    if not polygon_shapes or len(polygon_shapes) != len(shapes):
        return False
    return all(
        _looks_like_axis_aligned_rectangle(
            [
                (float(point.x()), float(point.y()))
                for point in list(getattr(shape, "points", []) or [])
            ]
        )
        for shape in polygon_shapes
    )


def _overlay_other_data(imported, source_path: Path, overlay_id: str) -> dict:
    return {
        "overlay_id": overlay_id,
        "overlay_source": str(source_path),
        "overlay_element": imported.source_tag,
        "overlay_element_id": imported.id,
        "overlay_transform": list(imported.transform or []),
        "overlay_text": imported.text,
        "overlay_layer": imported.layer_name,
        "overlay_stroke": imported.stroke,
        "overlay_fill": imported.fill,
        "overlay_role": "correction",
        "overlay_locked": False,
        "overlay_visible": True,
        "overlay_opacity": 0.5,
        "overlay_z_order": 0,
    }


def _imported_path_to_shape(
    imported, source_path: Path, overlay_id: str
) -> Shape | None:
    points: list[tuple[float, float]] = []
    for raw_pt in list(imported.points or []):
        try:
            fx, fy = float(raw_pt[0]), float(raw_pt[1])
        except (IndexError, TypeError, ValueError):
            continue
        if math.isfinite(fx) and math.isfinite(fy):
            points.append((fx, fy))

    if imported.kind == "text":
        if not points:
            return None
        if not str(imported.text or "").strip():
            return None
        shape = Shape(
            label=imported.label or imported.text or imported.id,
            shape_type="point",
            flags={},
        )
        x, y = points[0]
        shape.points = [QtCore.QPointF(x, y)]
        shape.point_labels = [1]
        shape.shared_vertex_ids = [""]
        shape.shared_edge_ids = []
        shape.other_data = _overlay_other_data(imported, source_path, overlay_id)
        return shape

    if len(points) < 2:
        return None
    if (
        imported.kind == "polygon"
        and len(points) > 2
        and _points_close(points[0], points[-1])
    ):
        points = points[:-1]
    if imported.kind == "polygon" and len(points) >= 3:
        shape_type = "polygon"
    elif len(points) == 2:
        shape_type = "line"
    else:
        shape_type = "linestrip"

    shape = Shape(label=imported.label or imported.id, shape_type=shape_type, flags={})
    # Assign vertices directly so self-touching compound paths / linestrips are
    # never prematurely closed or truncated by interactive Shape.addPoint().
    shape.points = [QtCore.QPointF(x, y) for x, y in points]
    shape.point_labels = [1] * len(shape.points)
    shape.shared_vertex_ids = [""] * len(shape.points)
    if shape_type == "polygon":
        shape.shared_edge_ids = [""] * len(shape.points)
        shape.close()
    else:
        shape.shared_edge_ids = []
    shape.other_data = _overlay_other_data(imported, source_path, overlay_id)
    return shape


def import_svg_shapes(path: str | Path) -> SvgImportResult:
    document: ImportedVectorDocument = import_vector_document(path)
    source_path = Path(document.source_path)
    overlay_id = f"svg_{uuid4().hex}"
    initial_transform = OverlayTransform()
    source_kind = str(getattr(document, "source_kind", "svg") or "svg").lower()

    def _should_render_imported_shape(imported_path) -> bool:
        # For PDF-compatible AI imports, only render region polygons by default.
        # These files often include dense guide lines and text outlines that
        # clutter the overlay and interfere with annotation workflows.
        if source_kind in {"ai", "pdf"}:
            return str(getattr(imported_path, "kind", "") or "").lower() == "polygon"
        return True

    shapes = [
        shape
        for shape in (
            _imported_path_to_shape(imported, source_path, overlay_id)
            for imported in document.shapes
            if _should_render_imported_shape(imported)
        )
        if shape is not None
    ]
    _normalize_shape_labels(shapes)
    metadata = {
        "id": overlay_id,
        "source": document.source_path,
        "source_kind": source_kind,
        "document_width": document.width,
        "document_height": document.height,
        "view_box": document.view_box,
        "page_box": list(document.page_box) if document.page_box else None,
        "art_box": list(document.art_box) if document.art_box else None,
        "shape_count": len(shapes),
        "source_shapes": [
            VectorShape(
                id=str(imported.id or f"shape_{index}"),
                kind=str(imported.kind or "polyline"),
                points=[(float(x), float(y)) for x, y in list(imported.points or [])],
                label=str(imported.label or "") or None,
                stroke=imported.stroke,
                fill=imported.fill,
                text=imported.text,
                locked=True,
                source_tag=imported.source_tag,
                layer_name=imported.layer_name,
                source_path=document.source_path,
            )
            for index, imported in enumerate(document.shapes)
        ],
        "transform": overlay_transform_to_dict(initial_transform),
        "locked_source": True,
        "editable_layer_name": "Corrections",
    }
    if metadata["source_kind"] in {"ai", "pdf"} and _bbox_only_overlay(shapes):
        metadata["bbox_only_overlay"] = True
        metadata["import_warning"] = (
            "Imported overlay appears to contain only rectangular page/image bounds. "
            "This AI/PDF may not include editable vector region paths."
        )
    return SvgImportResult(shapes=shapes, metadata=metadata)


def import_vector_shapes(path: str | Path) -> SvgImportResult:
    return import_svg_shapes(path)


__all__ = [
    "SvgImportResult",
    "flatten_svg_path",
    "import_svg_shapes",
    "import_vector_shapes",
]
