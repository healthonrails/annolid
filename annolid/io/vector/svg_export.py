from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any
from xml.etree import ElementTree as ET

from annolid.utils.atomic_io import atomic_write_text

if TYPE_CHECKING:
    from annolid.gui.overlay import OverlayDocument, VectorShape


def _overlay_transform_to_dict(transform: Any) -> dict[str, Any]:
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


def _vector_shape_to_dict(shape: Any) -> dict[str, Any]:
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


def _shape_points_attribute(shape: VectorShape) -> str:
    return " ".join(f"{float(x):.6g},{float(y):.6g}" for x, y in shape.points)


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
        "shapes": [
            {
                "id": shape.id,
                "kind": shape.kind,
                "points": [(float(x), float(y)) for x, y in shape.points],
                "label": shape.label,
                "stroke": shape.stroke,
                "fill": shape.fill,
                "text": shape.text,
                "locked": bool(shape.locked),
                "source_tag": shape.source_tag,
                "layer_name": shape.layer_name,
                "source_path": shape.source_path,
            }
            for shape in document.shapes
        ],
    }
    atomic_write_text(resolved, json.dumps(payload, indent=2))
    return resolved


def export_overlay_document_labelme(
    document: OverlayDocument, path: str | Path
) -> Path:
    resolved = Path(path)
    shapes = []
    for shape in document.shapes:
        if shape.kind == "polygon":
            shape_type = "polygon"
        elif shape.kind == "point":
            shape_type = "point"
        elif shape.kind == "polyline" and len(shape.points) > 2:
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
                "points": [[float(x), float(y)] for x, y in shape.points],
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
    atomic_write_text(resolved, json.dumps(payload, indent=2))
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
            "id": document.layer_name or "overlay",
            "data-source-path": str(document.source_path or ""),
            "data-source-kind": str(document.source_kind or "svg"),
        },
    )
    transform = _overlay_transform_to_dict(document.transform)
    group.set("data-transform", json.dumps(transform, separators=(",", ":")))
    for shape in document.shapes:
        attrs = {
            "id": str(shape.id or shape.label or "shape"),
        }
        if shape.stroke:
            attrs["stroke"] = str(shape.stroke)
        if shape.fill:
            attrs["fill"] = str(shape.fill)
        elif shape.kind != "polygon":
            attrs.setdefault("fill", "none")
        if shape.kind == "polygon":
            attrs["points"] = _shape_points_attribute(shape)
            ET.SubElement(group, "polygon", attrs)
        elif shape.kind == "polyline":
            attrs["points"] = _shape_points_attribute(shape)
            attrs.setdefault("fill", "none")
            ET.SubElement(group, "polyline", attrs)
        elif shape.kind == "point":
            x, y = shape.points[0] if shape.points else (0.0, 0.0)
            attrs["cx"] = f"{float(x):.6g}"
            attrs["cy"] = f"{float(y):.6g}"
            attrs["r"] = "3"
            ET.SubElement(group, "circle", attrs)
        elif shape.kind == "text":
            x, y = shape.points[0] if shape.points else (0.0, 0.0)
            attrs["x"] = f"{float(x):.6g}"
            attrs["y"] = f"{float(y):.6g}"
            node = ET.SubElement(group, "text", attrs)
            node.text = shape.text or shape.label or shape.id
        else:
            attrs["points"] = _shape_points_attribute(shape)
            attrs.setdefault("fill", "none")
            ET.SubElement(group, "polyline", attrs)
    svg_text = ET.tostring(svg, encoding="unicode", xml_declaration=True)
    atomic_write_text(resolved, svg_text)
    return resolved
