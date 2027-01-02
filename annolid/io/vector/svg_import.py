from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import re
from typing import Iterator
from xml.etree import ElementTree as ET

import numpy as np


_COMMAND_RE = re.compile(
    r"[MmLlHhVvCcQqTtSsAaZz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?"
)
_MATRIX_RE = re.compile(r"([A-Za-z]+)\(([^)]*)\)")
_MAX_SVG_BYTES = 50 * 1024 * 1024
_MAX_SVG_NESTING_DEPTH = 256
_UNSAFE_XML_ENTITY_RE = re.compile(
    r"<!(?:ENTITY|DOCTYPE[^>]*\[)\b|<!DOCTYPE[^>]*\[",
    re.IGNORECASE | re.DOTALL,
)


def _safe_parse_svg_text(text: str) -> ET.Element:
    raw_text = str(text or "")
    if len(raw_text.encode("utf-8", errors="replace")) > _MAX_SVG_BYTES:
        raise ValueError(
            f"SVG input exceeds maximum allowed size ({_MAX_SVG_BYTES} bytes)."
        )
    if _UNSAFE_XML_ENTITY_RE.search(raw_text):
        raise ValueError(
            "Refusing to parse SVG containing XML entity or internal DTD subset declarations."
        )
    return ET.fromstring(raw_text)  # noqa: S314 - bounded and ENTITY/internal DTD rejected above


@dataclass(frozen=True)
class ImportedPath:
    id: str
    label: str | None
    kind: str
    points: list[tuple[float, float]]
    stroke: str | None = None
    fill: str | None = None
    text: str | None = None
    layer_name: str | None = None
    transform: list[float] | None = None
    source_tag: str | None = None


@dataclass(frozen=True)
class ImportedVectorDocument:
    source_path: str
    width: float | None
    height: float | None
    view_box: list[float] | None
    shapes: list[ImportedPath]
    page_box: list[float] | None = None
    art_box: list[float] | None = None
    source_kind: str = "svg"


def _strip_ns(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _parse_float(value: object, default: float = 0.0) -> float:
    if value is None:
        return default
    text = str(value).strip()
    match = re.search(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", text)
    return float(match.group(0)) if match else default


def _parse_style(style: str | None) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for chunk in (style or "").split(";"):
        if ":" not in chunk:
            continue
        key, value = chunk.split(":", 1)
        key = key.strip().lower()
        value = value.strip()
        if key:
            parsed[key] = value
    return parsed


def _resolve_color(element: ET.Element, name: str) -> str | None:
    direct = element.get(name)
    if direct is not None:
        return direct
    return _parse_style(element.get("style")).get(name)


def _is_hidden(element: ET.Element) -> bool:
    style = _parse_style(element.get("style"))
    return (
        str(element.get("display", "")).strip().lower() == "none"
        or str(element.get("visibility", "")).strip().lower() == "hidden"
        or style.get("display", "").lower() == "none"
        or style.get("visibility", "").lower() == "hidden"
    )


def parse_svg_transform(value: str | None) -> np.ndarray:
    if not value:
        return np.eye(3, dtype=float)
    matrix = np.eye(3, dtype=float)
    for name, raw_args in _MATRIX_RE.findall(value):
        args = [
            float(token)
            for token in re.findall(
                r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", raw_args or ""
            )
        ]
        name = name.lower()
        current = np.eye(3, dtype=float)
        if name == "translate":
            current = np.array(
                [
                    [1.0, 0.0, args[0] if args else 0.0],
                    [0.0, 1.0, args[1] if len(args) > 1 else 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=float,
            )
        elif name == "scale":
            sx = args[0] if args else 1.0
            sy = args[1] if len(args) > 1 else sx
            current = np.array(
                [[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=float
            )
        elif name == "rotate":
            angle = math.radians(args[0] if args else 0.0)
            c = math.cos(angle)
            s = math.sin(angle)
            rotation = np.array(
                [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float
            )
            if len(args) >= 3:
                cx, cy = args[1], args[2]
                current = (
                    np.array([[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]])
                    @ rotation
                    @ np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]])
                )
            else:
                current = rotation
        elif name == "skewx" and args:
            current = np.array(
                [
                    [1.0, math.tan(math.radians(args[0])), 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=float,
            )
        elif name == "skewy" and args:
            current = np.array(
                [
                    [1.0, 0.0, 0.0],
                    [math.tan(math.radians(args[0])), 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=float,
            )
        elif name == "matrix" and len(args) == 6:
            a, b, c, d, e, f = args
            current = np.array([[a, c, e], [b, d, f], [0.0, 0.0, 1.0]], dtype=float)
        matrix = matrix @ current
    return matrix


def _sample_arc(
    start: tuple[float, float],
    rx: float,
    ry: float,
    x_rot_deg: float,
    large_arc: int,
    sweep: int,
    end: tuple[float, float],
) -> list[tuple[float, float]]:
    """Sample an SVG elliptical arc (W3C SVG 1.1 F.6.5–F.6.6 endpoint-to-center)."""
    x1, y1 = start
    x2, y2 = end
    if math.hypot(x2 - x1, y2 - y1) <= 1e-12:
        return []
    rx = abs(float(rx))
    ry = abs(float(ry))
    if rx <= 1e-12 or ry <= 1e-12:
        return [end]

    phi = math.radians(float(x_rot_deg) % 360.0)
    cos_p = math.cos(phi)
    sin_p = math.sin(phi)

    dx2 = 0.5 * (x1 - x2)
    dy2 = 0.5 * (y1 - y2)
    x1p = cos_p * dx2 + sin_p * dy2
    y1p = -sin_p * dx2 + cos_p * dy2

    lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
    if lam > 1.0:
        scale = math.sqrt(lam)
        rx *= scale
        ry *= scale

    rx2 = rx * rx
    ry2 = ry * ry
    x1p2 = x1p * x1p
    y1p2 = y1p * y1p
    num = max(0.0, rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2)
    den = rx2 * y1p2 + ry2 * x1p2
    sign = -1.0 if bool(large_arc) == bool(sweep) else 1.0
    coef = sign * math.sqrt(num / den) if den > 1e-18 else 0.0
    cxp = coef * (rx * y1p / ry)
    cyp = coef * -(ry * x1p / rx)

    cx = cos_p * cxp - sin_p * cyp + 0.5 * (x1 + x2)
    cy = sin_p * cxp + cos_p * cyp + 0.5 * (y1 + y2)

    def _vec_angle(ux: float, uy: float, vx: float, vy: float) -> float:
        dot = ux * vx + uy * vy
        cross = ux * vy - uy * vx
        return math.atan2(cross, dot)

    ux = (x1p - cxp) / rx
    uy = (y1p - cyp) / ry
    vx = (-x1p - cxp) / rx
    vy = (-y1p - cyp) / ry
    theta1 = _vec_angle(1.0, 0.0, ux, uy)
    dtheta = _vec_angle(ux, uy, vx, vy)
    if not sweep and dtheta > 0.0:
        dtheta -= 2.0 * math.pi
    elif sweep and dtheta < 0.0:
        dtheta += 2.0 * math.pi

    steps = max(4, min(64, int(math.ceil(abs(dtheta) / (math.pi / 16.0)))))
    samples: list[tuple[float, float]] = []
    for i in range(1, steps):
        theta = theta1 + dtheta * (i / float(steps))
        ct = math.cos(theta)
        st = math.sin(theta)
        px = cx + cos_p * rx * ct - sin_p * ry * st
        py = cy + sin_p * rx * ct + cos_p * ry * st
        samples.append((px, py))
    samples.append(end)
    return samples


def _sample_quadratic(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    *,
    steps: int = 16,
) -> list[tuple[float, float]]:
    samples: list[tuple[float, float]] = []
    for idx in range(1, steps + 1):
        t = idx / steps
        omt = 1.0 - t
        samples.append(
            (
                omt * omt * p0[0] + 2.0 * omt * t * p1[0] + t * t * p2[0],
                omt * omt * p0[1] + 2.0 * omt * t * p1[1] + t * t * p2[1],
            )
        )
    return samples


def _sample_cubic(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    *,
    steps: int = 24,
) -> list[tuple[float, float]]:
    samples: list[tuple[float, float]] = []
    for idx in range(1, steps + 1):
        t = idx / steps
        omt = 1.0 - t
        samples.append(
            (
                omt**3 * p0[0]
                + 3.0 * omt * omt * t * p1[0]
                + 3.0 * omt * t * t * p2[0]
                + t**3 * p3[0],
                omt**3 * p0[1]
                + 3.0 * omt * omt * t * p1[1]
                + 3.0 * omt * t * t * p2[1]
                + t**3 * p3[1],
            )
        )
    return samples


def _token_iter(path_data: str) -> Iterator[str]:
    yield from _COMMAND_RE.findall(path_data or "")


def _point_line_distance(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    px, py = point
    x1, y1 = start
    x2, y2 = end
    dx = x2 - x1
    dy = y2 - y1
    if abs(dx) < 1e-12 and abs(dy) < 1e-12:
        return math.hypot(px - x1, py - y1)
    t = ((px - x1) * dx + (py - y1) * dy) / ((dx * dx) + (dy * dy))
    t = max(0.0, min(1.0, t))
    proj_x = x1 + (t * dx)
    proj_y = y1 + (t * dy)
    return math.hypot(px - proj_x, py - proj_y)


def _simplify_polyline(
    points: list[tuple[float, float]],
    *,
    epsilon: float = 0.75,
) -> list[tuple[float, float]]:
    if len(points) <= 2:
        return list(points)

    closed = len(points) > 2 and points[0] == points[-1]
    work_points = list(points[:-1] if closed else points)
    if len(work_points) <= 2:
        return list(points)

    n = len(work_points)
    keep = [False] * n
    keep[0] = True
    keep[-1] = True
    stack: list[tuple[int, int]] = [(0, n - 1)]
    while stack:
        lo, hi = stack.pop()
        if hi - lo <= 1:
            continue
        start = work_points[lo]
        end = work_points[hi]
        max_distance = -1.0
        split_index = -1
        for index in range(lo + 1, hi):
            distance = _point_line_distance(work_points[index], start, end)
            if distance > max_distance:
                max_distance = distance
                split_index = index
        if max_distance > epsilon and split_index > lo:
            keep[split_index] = True
            stack.append((split_index, hi))
            stack.append((lo, split_index))

    simplified = [pt for pt, flag in zip(work_points, keep) if flag]
    if closed:
        simplified.append(simplified[0])
    return simplified


def flatten_svg_subpaths(
    path_data: str,
    *,
    simplify: bool = True,
) -> list[list[tuple[float, float]]]:
    """Flatten an SVG path ``d`` string into one polyline per ``M``/``m`` subpath."""
    tokens = list(_token_iter(path_data))
    subpaths: list[list[tuple[float, float]]] = []
    current_subpath: list[tuple[float, float]] = []
    idx = 0
    command = None
    prev_op: str | None = None
    prev_cubic_ctrl: tuple[float, float] | None = None
    prev_quad_ctrl: tuple[float, float] | None = None
    current = (0.0, 0.0)
    start = (0.0, 0.0)
    closed_subpath = False

    def _emit_subpath(pts: list[tuple[float, float]]) -> None:
        if pts:
            subpaths.append(_simplify_polyline(pts) if simplify else list(pts))

    def next_float() -> float:
        nonlocal idx
        if idx >= len(tokens):
            raise ValueError(
                f"Truncated SVG path data while parsing command {command!r}"
            )
        tok = tokens[idx]
        if re.fullmatch(r"[A-Za-z]", tok):
            raise ValueError(
                f"Unexpected command token {tok!r} while parsing {command!r} arguments"
            )
        idx += 1
        return float(tok)

    def next_flag() -> int:
        nonlocal idx
        if idx >= len(tokens):
            raise ValueError(
                f"Truncated SVG path data while parsing command {command!r}"
            )
        tok = tokens[idx]
        if tok in {"0", "1"}:
            idx += 1
            return int(tok)
        # Compact SVG arc flags can pack '0'/'1' directly before the next flag
        # or coordinate (e.g. "01", "10", "0120.5") per W3C SVG 1.1 §8.3.9.
        if len(tok) > 1 and tok[0] in {"0", "1"}:
            flag_val = int(tok[0])
            tokens[idx] = tok[1:]
            return flag_val
        raise ValueError(
            f"Invalid SVG arc flag token {tok!r} while parsing command {command!r}"
        )

    while idx < len(tokens):
        token = tokens[idx]
        if re.fullmatch(r"[A-Za-z]", token):
            command = token
            idx += 1
        if command is None:
            raise ValueError("Invalid SVG path data")
        absolute = command.isupper()
        op = command.upper()

        if op == "M":
            if current_subpath:
                _emit_subpath(current_subpath)
                current_subpath = []
            closed_subpath = False
            x = next_float()
            y = next_float()
            current = (x, y) if absolute else (current[0] + x, current[1] + y)
            start = current
            current_subpath.append(current)
            command = "L" if absolute else "l"
            prev_op = "M"
            prev_cubic_ctrl = None
            prev_quad_ctrl = None
        elif op == "Z":
            current = start
            if current_subpath and current_subpath[-1] != start:
                current_subpath.append(start)
            if current_subpath:
                _emit_subpath(current_subpath)
                current_subpath = []
            closed_subpath = True
            command = None
            prev_op = "Z"
            prev_cubic_ctrl = None
            prev_quad_ctrl = None
        else:
            if closed_subpath and not current_subpath:
                current_subpath.append(current)
                closed_subpath = False
            if op == "L":
                x = next_float()
                y = next_float()
                current = (x, y) if absolute else (current[0] + x, current[1] + y)
                current_subpath.append(current)
                prev_cubic_ctrl = None
                prev_quad_ctrl = None
            elif op == "H":
                x = next_float()
                current = (x, current[1]) if absolute else (current[0] + x, current[1])
                current_subpath.append(current)
                prev_cubic_ctrl = None
                prev_quad_ctrl = None
            elif op == "V":
                y = next_float()
                current = (current[0], y) if absolute else (current[0], current[1] + y)
                current_subpath.append(current)
                prev_cubic_ctrl = None
                prev_quad_ctrl = None
            elif op == "Q":
                x1, y1, x, y = next_float(), next_float(), next_float(), next_float()
                control = (x1, y1) if absolute else (current[0] + x1, current[1] + y1)
                end = (x, y) if absolute else (current[0] + x, current[1] + y)
                current_subpath.extend(_sample_quadratic(current, control, end))
                current = end
                prev_quad_ctrl = control
                prev_cubic_ctrl = None
            elif op == "T":
                x, y = next_float(), next_float()
                if prev_op in {"Q", "T"} and prev_quad_ctrl is not None:
                    control = (
                        2.0 * current[0] - prev_quad_ctrl[0],
                        2.0 * current[1] - prev_quad_ctrl[1],
                    )
                else:
                    control = current
                end = (x, y) if absolute else (current[0] + x, current[1] + y)
                current_subpath.extend(_sample_quadratic(current, control, end))
                current = end
                prev_quad_ctrl = control
                prev_cubic_ctrl = None
            elif op == "C":
                x1, y1, x2, y2, x, y = (
                    next_float(),
                    next_float(),
                    next_float(),
                    next_float(),
                    next_float(),
                    next_float(),
                )
                control1 = (x1, y1) if absolute else (current[0] + x1, current[1] + y1)
                control2 = (x2, y2) if absolute else (current[0] + x2, current[1] + y2)
                end = (x, y) if absolute else (current[0] + x, current[1] + y)
                current_subpath.extend(_sample_cubic(current, control1, control2, end))
                current = end
                prev_cubic_ctrl = control2
                prev_quad_ctrl = None
            elif op == "S":
                x2, y2, x, y = next_float(), next_float(), next_float(), next_float()
                if prev_op in {"C", "S"} and prev_cubic_ctrl is not None:
                    control1 = (
                        2.0 * current[0] - prev_cubic_ctrl[0],
                        2.0 * current[1] - prev_cubic_ctrl[1],
                    )
                else:
                    control1 = current
                control2 = (x2, y2) if absolute else (current[0] + x2, current[1] + y2)
                end = (x, y) if absolute else (current[0] + x, current[1] + y)
                current_subpath.extend(_sample_cubic(current, control1, control2, end))
                current = end
                prev_cubic_ctrl = control2
                prev_quad_ctrl = None
            elif op == "A":
                rx, ry, x_rot = next_float(), next_float(), next_float()
                large_arc, sweep = next_flag(), next_flag()
                x, y = next_float(), next_float()
                end = (x, y) if absolute else (current[0] + x, current[1] + y)
                current_subpath.extend(
                    _sample_arc(current, rx, ry, x_rot, large_arc, sweep, end)
                )
                current = end
                prev_cubic_ctrl = None
                prev_quad_ctrl = None
            else:
                raise ValueError(f"Unsupported SVG path command: {command}")
            prev_op = op

    if current_subpath:
        _emit_subpath(current_subpath)
    return subpaths


def flatten_svg_path(path_data: str) -> list[tuple[float, float]]:
    subpaths = flatten_svg_subpaths(path_data)
    if not subpaths:
        return []
    if len(subpaths) == 1:
        return subpaths[0]
    return [pt for subpath in subpaths for pt in subpath]


def _apply_transform(points: list[tuple[float, float]], matrix: np.ndarray):
    if not points:
        return []
    arr = np.asarray(points, dtype=float)
    hom = np.concatenate([arr, np.ones((arr.shape[0], 1), dtype=float)], axis=1)
    out = hom @ matrix.T
    return [(float(x), float(y)) for x, y in out[:, :2]]


def _points_from_element(tag: str, element: ET.Element) -> list[tuple[float, float]]:
    if tag in {"polygon", "polyline"}:
        raw = re.findall(
            r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", element.get("points", "")
        )
        coords = [float(token) for token in raw]
        return [(coords[i], coords[i + 1]) for i in range(0, len(coords) - 1, 2)]
    if tag == "line":
        return [
            (_parse_float(element.get("x1")), _parse_float(element.get("y1"))),
            (_parse_float(element.get("x2")), _parse_float(element.get("y2"))),
        ]
    if tag == "rect":
        x = _parse_float(element.get("x"))
        y = _parse_float(element.get("y"))
        width = _parse_float(element.get("width"))
        height = _parse_float(element.get("height"))
        if width <= 0.0 or height <= 0.0:
            return []
        return [(x, y), (x + width, y), (x + width, y + height), (x, y + height)]
    if tag == "circle":
        cx = _parse_float(element.get("cx"))
        cy = _parse_float(element.get("cy"))
        radius = _parse_float(element.get("r"))
        if radius <= 0.0:
            return []
        return [
            (
                cx + math.cos((2.0 * math.pi * idx) / 32.0) * radius,
                cy + math.sin((2.0 * math.pi * idx) / 32.0) * radius,
            )
            for idx in range(32)
        ]
    if tag == "ellipse":
        cx = _parse_float(element.get("cx"))
        cy = _parse_float(element.get("cy"))
        rx = _parse_float(element.get("rx"))
        ry = _parse_float(element.get("ry"))
        if rx <= 0.0 or ry <= 0.0:
            return []
        return [
            (
                cx + math.cos((2.0 * math.pi * idx) / 32.0) * rx,
                cy + math.sin((2.0 * math.pi * idx) / 32.0) * ry,
            )
            for idx in range(32)
        ]
    if tag == "path":
        return flatten_svg_path(element.get("d", ""))
    return []


def _iter_paths(
    element: ET.Element,
    *,
    parent_transform: np.ndarray,
    parent_layer: str | None,
    items: list[ImportedPath],
) -> None:
    ignored_tags = {
        "defs",
        "clipPath",
        "clippath",
        "mask",
        "pattern",
        "symbol",
        "marker",
        "metadata",
        "namedview",
        "foreignObject",
    }
    stack: list[tuple[ET.Element, np.ndarray, str | None, int]] = [
        (element, parent_transform, parent_layer, 0)
    ]
    while stack:
        node, cur_parent_transform, cur_parent_layer, depth = stack.pop()
        if depth > _MAX_SVG_NESTING_DEPTH:
            raise ValueError(
                f"SVG nesting depth exceeds maximum allowed ({_MAX_SVG_NESTING_DEPTH})."
            )
        if _is_hidden(node):
            continue
        tag = _strip_ns(node.tag)
        if tag in ignored_tags:
            continue
        transform = cur_parent_transform @ parse_svg_transform(node.get("transform"))
        layer_name = cur_parent_layer
        if tag == "g":
            layer_name = (
                node.get("{http://www.inkscape.org/namespaces/inkscape}label")
                or node.get("id")
                or cur_parent_layer
            )
        if tag == "path":
            raw_subpaths = [
                sp
                for sp in flatten_svg_subpaths(node.get("d", ""), simplify=False)
                if len(sp) >= 2
            ]
            base_id = node.get("id")
            multi_subpath = len(raw_subpaths) > 1
            for sub_idx, raw_pts in enumerate(raw_subpaths):
                transformed = _apply_transform(raw_pts, transform)
                points = _simplify_polyline(transformed)
                if len(points) < 2:
                    continue
                is_closed_ring = len(points) >= 4 and points[0] == points[-1]
                kind = "polygon" if is_closed_ring else "polyline"
                if base_id:
                    shape_id = f"{base_id}_{sub_idx + 1}" if multi_subpath else base_id
                else:
                    shape_id = f"shape_{len(items)}"
                items.append(
                    ImportedPath(
                        id=shape_id,
                        label=base_id or layer_name,
                        kind=kind,
                        points=points,
                        stroke=_resolve_color(node, "stroke"),
                        fill=_resolve_color(node, "fill"),
                        layer_name=layer_name,
                        transform=[float(v) for v in transform.reshape(-1)],
                        source_tag=tag,
                    )
                )
        elif tag in {"polygon", "polyline", "line", "rect", "circle", "ellipse"}:
            points = _apply_transform(_points_from_element(tag, node), transform)
            if len(points) >= 2:
                kind = "polyline"
                if tag in {"polygon", "rect", "circle", "ellipse"}:
                    kind = "polygon"
                items.append(
                    ImportedPath(
                        id=node.get("id", f"shape_{len(items)}"),
                        label=node.get("id") or layer_name,
                        kind=kind,
                        points=points,
                        stroke=_resolve_color(node, "stroke"),
                        fill=_resolve_color(node, "fill"),
                        layer_name=layer_name,
                        transform=[float(v) for v in transform.reshape(-1)],
                        source_tag=tag,
                    )
                )
        elif tag == "text":
            x = _parse_float(node.get("x"))
            y = _parse_float(node.get("y"))
            points = _apply_transform([(x, y)], transform)
            if points:
                items.append(
                    ImportedPath(
                        id=node.get("id", f"shape_{len(items)}"),
                        label=node.get("id") or layer_name,
                        kind="text",
                        points=points,
                        text="".join(node.itertext()).strip() or None,
                        stroke=_resolve_color(node, "stroke"),
                        fill=_resolve_color(node, "fill"),
                        layer_name=layer_name,
                        transform=[float(v) for v in transform.reshape(-1)],
                        source_tag=tag,
                    )
                )
        children = list(node)
        for child in reversed(children):
            stack.append((child, transform, layer_name, depth + 1))


def import_svg_document(path: str | Path) -> ImportedVectorDocument:
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"SVG file not found: {resolved}")
    if resolved.stat().st_size > _MAX_SVG_BYTES:
        raise ValueError(
            f"SVG file exceeds maximum allowed size ({_MAX_SVG_BYTES} bytes): {resolved}"
        )
    with resolved.open("rb") as fh:
        raw_bytes = fh.read(_MAX_SVG_BYTES + 1)
    if len(raw_bytes) > _MAX_SVG_BYTES:
        raise ValueError(
            f"SVG file exceeds maximum allowed size ({_MAX_SVG_BYTES} bytes): {resolved}"
        )
    root = _safe_parse_svg_text(raw_bytes.decode("utf-8"))
    return _import_svg_root(root, source_path=str(resolved))


def _import_svg_root(root: ET.Element, *, source_path: str) -> ImportedVectorDocument:
    view_box_raw = root.get("viewBox")
    view_box = None
    if view_box_raw:
        values = [
            float(token)
            for token in re.findall(
                r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", view_box_raw
            )
        ]
        if len(values) == 4:
            view_box = values
    items: list[ImportedPath] = []
    _iter_paths(
        root,
        parent_transform=np.eye(3, dtype=float),
        parent_layer=None,
        items=items,
    )
    return ImportedVectorDocument(
        source_path=str(source_path),
        source_kind="svg",
        width=_parse_float(root.get("width"), default=0.0) or None,
        height=_parse_float(root.get("height"), default=0.0) or None,
        view_box=view_box,
        page_box=None,
        art_box=None,
        shapes=items,
    )


def import_svg_string(
    text: str, *, source_path: str = "<memory>"
) -> ImportedVectorDocument:
    root = _safe_parse_svg_text(text)
    return _import_svg_root(root, source_path=source_path)


def import_svg_paths(path: str | Path) -> list[ImportedPath]:
    return import_svg_document(path).shapes
