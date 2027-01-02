from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any
from xml.etree import ElementTree as ET

from annolid.utils.atomic_io import atomic_write_text

if TYPE_CHECKING:
    from annolid.gui.overlay import OverlayDocument

_ILLEGAL_XML_10_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")


def _xml_safe_text(value: object) -> str:
    return _ILLEGAL_XML_10_RE.sub("", str(value or ""))


def _finite_points(raw_points: Any) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for pt in list(raw_points or []):
        try:
            x, y = float(pt[0]), float(pt[1])
        except (IndexError, TypeError, ValueError):
            continue
        if math.isfinite(x) and math.isfinite(y):
            pts.append((x, y))
    return pts


def _overlay_transform_to_dict(transform: Any) -> dict[str, Any]:
    def _finite(val: Any, default: float) -> float:
        try:
            f = float(val)
        except (TypeError, ValueError):
            return default
        return f if math.isfinite(f) else default

    return {
        "tx": _finite(transform.tx, 0.0),
        "ty": _finite(transform.ty, 0.0),
        "sx": _finite(transform.sx, 1.0),
        "sy": _finite(transform.sy, 1.0),
        "rotation_deg": _finite(transform.rotation_deg, 0.0),
        "opacity": _finite(transform.opacity, 1.0),
        "visible": bool(transform.visible),
        "z_order": int(transform.z_order),
    }


def _vector_shape_to_dict(shape: Any) -> dict[str, Any]:
    return {
        "id": str(shape.id or ""),
        "kind": str(shape.kind or ""),
        "points": _finite_points(getattr(shape, "points", None)),
        "label": str(shape.label or "") or None,
        "stroke": str(shape.stroke or "") or None,
        "fill": str(shape.fill or "") or None,
        "text": str(shape.text or "") or None,
        "locked": bool(shape.locked),
        "source_tag": str(shape.source_tag or "") or None,
        "layer_name": str(shape.layer_name or "") or None,
        "source_path": str(shape.source_path or "") or None,
    }


def _shape_points_attribute(points: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.6g},{y:.6g}" for x, y in points)


def export_overlay_document_json(document: OverlayDocument, path: str | Path) -> Path:
    resolved = Path(path)
    payload = {
        "source_path": document.source_path,
        "source_kind": document.source_kind,
        "layer_name": document.layer_name,
        "transform": _overlay_transform_to_dict(document.transform),
        "source_shapes": [
            _vector_shape_to_dict(shape) for shape in document.source_shapes
        ],
        "landmark_pairs": list(document.landmark_pairs or []),
        "shapes": [_vector_shape_to_dict(shape) for shape in document.shapes],
    }
    atomic_write_text(resolved, json.dumps(payload, indent=2, allow_nan=False))
    return resolved


def export_overlay_document_labelme(
    document: OverlayDocument, path: str | Path
) -> Path:
    resolved = Path(path)
    shapes = []
    for shape in document.shapes:
        pts = _finite_points(getattr(shape, "points", None))
        if not pts:
            continue
        if shape.kind == "polygon":
            shape_type = "polygon"
        elif shape.kind in {"point", "text"} or len(pts) == 1:
            shape_type = "point"
        elif shape.kind == "polyline" and len(pts) > 2:
            shape_type = "linestrip"
        else:
            shape_type = "line"
        other_data = {}
        if shape.stroke is not None:
            other_data["overlay_stroke"] = shape.stroke
        if shape.fill is not None:
            other_data["overlay_fill"] = shape.fill
        if shape.text is not None:
            other_data["overlay_text"] = shape.text
        if shape.layer_name is not None:
            other_data["overlay_layer"] = shape.layer_name
        if shape.source_tag is not None:
            other_data["overlay_element"] = shape.source_tag
        if shape.source_path is not None:
            other_data["overlay_source"] = shape.source_path
        if bool(getattr(shape, "locked", False)):
            other_data["locked"] = True
        shapes.append(
            {
                "label": shape.label or shape.id,
                "points": [[x, y] for x, y in pts],
                "group_id": None,
                "shape_type": shape_type,
                "flags": {},
                "description": "",
                "mask": None,
                "visible": True,
                **other_data,
            }
        )
    overlay_meta = {
        "source_path": document.source_path,
        "source_kind": document.source_kind,
        "layer_name": document.layer_name,
        "transform": _overlay_transform_to_dict(document.transform),
        "landmark_pairs": list(document.landmark_pairs or []),
    }
    payload = {
        "version": "annolid-overlay-export",
        "flags": {},
        "shapes": shapes,
        "imagePath": "",
        "imageData": None,
        "imageHeight": 0,
        "imageWidth": 0,
        "overlay": overlay_meta,
        "otherData": {
            "overlay": overlay_meta,
        },
    }
    atomic_write_text(resolved, json.dumps(payload, indent=2, allow_nan=False))
    return resolved


def export_overlay_document_svg(document: OverlayDocument, path: str | Path) -> Path:
    resolved = Path(path)
    svg = ET.Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "version": "1.1",
        },
    )
    group = ET.SubElement(
        svg,
        "g",
        {
            "id": _xml_safe_text(document.layer_name or "overlay") or "overlay",
            "data-source-path": _xml_safe_text(document.source_path or ""),
            "data-source-kind": _xml_safe_text(document.source_kind or "svg"),
        },
    )
    transform = _overlay_transform_to_dict(document.transform)
    group.set(
        "data-transform", json.dumps(transform, separators=(",", ":"), allow_nan=False)
    )
    for shape in document.shapes:
        pts = _finite_points(getattr(shape, "points", None))
        if not pts:
            continue
        attrs = {
            "id": _xml_safe_text(shape.id or shape.label or "shape") or "shape",
        }
        if shape.stroke:
            attrs["stroke"] = _xml_safe_text(shape.stroke)
        if shape.fill:
            attrs["fill"] = _xml_safe_text(shape.fill)
        elif shape.kind != "polygon":
            attrs.setdefault("fill", "none")
        if shape.kind == "polygon":
            attrs["points"] = _shape_points_attribute(pts)
            ET.SubElement(group, "polygon", attrs)
        elif shape.kind == "polyline":
            attrs["points"] = _shape_points_attribute(pts)
            attrs.setdefault("fill", "none")
            ET.SubElement(group, "polyline", attrs)
        elif shape.kind == "point":
            x, y = pts[0]
            attrs["cx"] = f"{x:.6g}"
            attrs["cy"] = f"{y:.6g}"
            attrs["r"] = "3"
            ET.SubElement(group, "circle", attrs)
        elif shape.kind == "text":
            x, y = pts[0]
            attrs["x"] = f"{x:.6g}"
            attrs["y"] = f"{y:.6g}"
            node = ET.SubElement(group, "text", attrs)
            node.text = _xml_safe_text(shape.text or shape.label or shape.id)
        else:
            attrs["points"] = _shape_points_attribute(pts)
            attrs.setdefault("fill", "none")
            ET.SubElement(group, "polyline", attrs)
    svg_text = ET.tostring(svg, encoding="unicode", xml_declaration=True)
    atomic_write_text(resolved, svg_text)
    return resolved
