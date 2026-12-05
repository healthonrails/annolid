"""Multi-Arena Virtual ROI Splitter ("N arenas under 1 overhead camera").

Splits a single multi-arena tracking CSV or dual-storage LabelMe/AnnotationStore
annotation directory into per-arena tracking CSVs or folders with optional local
coordinate re-zeroing (``x - roi_x1``, ``y - roi_y1``), enabling parallel open-field,
home-cage, or multi-well behavioral workflows without duplicating raw video files.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from annolid.postprocessing._identity_common import (
    compute_shape_geometry,
    load_annotation_frames,
    write_json_atomic,
)
from annolid.postprocessing.zone_schema import load_zone_shapes, zone_shape_bounds
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

__all__ = [
    "MultiArenaError",
    "ArenaROISpec",
    "MultiArenaSplitResult",
    "grid_arena_rois",
    "load_arena_rois_from_zone_json",
    "split_tracking_csv_by_arenas",
    "split_labelme_dir_by_arenas",
]

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class MultiArenaError(ValueError):
    """Raised when multi-arena ROI specifications or inputs are invalid."""


def _sanitize_arena_name(raw: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", str(raw or "").strip()).strip("._-")
    if not cleaned or ".." in cleaned:
        raise MultiArenaError(f"Invalid arena name: {raw!r}")
    return cleaned


@dataclass(frozen=True)
class ArenaROISpec:
    """Axis-aligned arena bounding box in source video pixel coordinates."""

    name: str
    x1: float
    y1: float
    x2: float
    y2: float
    subject_id: str = ""
    group: str = ""

    def __post_init__(self) -> None:
        x_lo, x_hi = sorted((float(self.x1), float(self.x2)))
        y_lo, y_hi = sorted((float(self.y1), float(self.y2)))
        if not all(math.isfinite(v) for v in (x_lo, y_lo, x_hi, y_hi)):
            raise MultiArenaError(f"Arena '{self.name}' coordinates must be finite.")
        if (x_hi - x_lo) <= 0.0 or (y_hi - y_lo) <= 0.0:
            raise MultiArenaError(
                f"Arena '{self.name}' must have positive width and height."
            )
        object.__setattr__(self, "name", _sanitize_arena_name(self.name))
        object.__setattr__(self, "x1", x_lo)
        object.__setattr__(self, "y1", y_lo)
        object.__setattr__(self, "x2", x_hi)
        object.__setattr__(self, "y2", y_hi)

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    def contains_point(self, x: float, y: float) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "x1": round(self.x1, 3),
            "y1": round(self.y1, 3),
            "x2": round(self.x2, 3),
            "y2": round(self.y2, 3),
            "width": round(self.width, 3),
            "height": round(self.height, 3),
            "subject_id": self.subject_id,
            "group": self.group,
        }


@dataclass(frozen=True)
class MultiArenaSplitResult:
    """Outputs and per-arena observation counts from a multi-arena split."""

    source_path: str
    output_dir: str
    rezero_origin: bool
    arena_outputs: Dict[str, str]
    arena_row_counts: Dict[str, int]
    unassigned_count: int
    manifest_path: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "multi_arena_split/v1",
            "source_path": self.source_path,
            "output_dir": self.output_dir,
            "rezero_origin": bool(self.rezero_origin),
            "arena_outputs": dict(self.arena_outputs),
            "arena_row_counts": dict(self.arena_row_counts),
            "unassigned_count": int(self.unassigned_count),
            "manifest_path": self.manifest_path,
        }


def grid_arena_rois(
    image_width: int,
    image_height: int,
    *,
    rows: int = 2,
    cols: int = 2,
    prefix: str = "arena",
) -> List[ArenaROISpec]:
    """Generate a uniform ``rows x cols`` grid of non-overlapping arena ROIs."""
    r_cnt = max(1, int(rows))
    c_cnt = max(1, int(cols))
    w = float(image_width)
    h = float(image_height)
    if w <= 0 or h <= 0:
        raise MultiArenaError("image_width and image_height must be positive.")
    cw = w / float(c_cnt)
    ch = h / float(r_cnt)
    out: List[ArenaROISpec] = []
    idx = 1
    for r in range(r_cnt):
        for c in range(c_cnt):
            out.append(
                ArenaROISpec(
                    name=f"{prefix}_{idx}",
                    x1=c * cw,
                    y1=r * ch,
                    x2=(c + 1) * cw,
                    y2=(r + 1) * ch,
                )
            )
            idx += 1
    return out


def load_arena_rois_from_zone_json(zone_json: Path | str) -> List[ArenaROISpec]:
    """Load arena ROI boxes from an Annolid ``*_zones.json`` or plain JSON list."""
    src = Path(zone_json).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Arena ROI file not found: {src}")
    data = json.loads(src.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("arenas"), list):
        return [
            ArenaROISpec(
                name=str(item["name"]),
                x1=float(item["x1"]),
                y1=float(item["y1"]),
                x2=float(item["x2"]),
                y2=float(item["y2"]),
                subject_id=str(item.get("subject_id") or ""),
                group=str(item.get("group") or ""),
            )
            for item in data["arenas"]
        ]

    specs = load_zone_shapes(data)
    rois: List[ArenaROISpec] = []
    for spec in specs:
        bounds = zone_shape_bounds(spec)
        if bounds is None:
            continue
        flags = dict(spec.flags or {})
        rois.append(
            ArenaROISpec(
                name=spec.display_label or spec.label,
                x1=bounds[0],
                y1=bounds[1],
                x2=bounds[2],
                y2=bounds[3],
                subject_id=str(flags.get("subject_id") or ""),
                group=str(flags.get("group") or ""),
            )
        )
    if not rois:
        raise MultiArenaError(f"No valid arena ROIs found in {src}.")
    return rois


def _resolve_xy_columns(df: pd.DataFrame) -> Tuple[str, str]:
    for xc, yc in (
        ("cx_tracked", "cy_tracked"),
        ("cx_tracking", "cy_tracking"),
        ("cx", "cy"),
        ("x", "y"),
    ):
        if xc in df.columns and yc in df.columns:
            return xc, yc
    raise MultiArenaError(
        "Tracking CSV must contain centroid columns (cx/cy, cx_tracked/cy_tracked, or x/y)."
    )


def split_tracking_csv_by_arenas(
    tracking_csv: Path | str,
    arenas: Sequence[ArenaROISpec],
    output_dir: Path | str,
    *,
    rezero_origin: bool = True,
) -> MultiArenaSplitResult:
    """Split a multi-arena tracking CSV into one local-coordinate CSV per arena ROI."""
    src = Path(tracking_csv).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Tracking CSV not found: {src}")
    if not arenas:
        raise MultiArenaError("At least one ArenaROISpec is required.")

    df = pd.read_csv(src)
    x_col, y_col = _resolve_xy_columns(df)
    xs = pd.to_numeric(df[x_col], errors="coerce").to_numpy(dtype=np.float64)
    ys = pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=np.float64)

    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    assigned = np.full(len(df), -1, dtype=np.int64)
    for a_idx, roi in enumerate(arenas):
        mask = (
            (assigned < 0)
            & np.isfinite(xs)
            & np.isfinite(ys)
            & (xs >= roi.x1)
            & (xs <= roi.x2)
            & (ys >= roi.y1)
            & (ys <= roi.y2)
        )
        assigned[mask] = a_idx

    arena_outputs: Dict[str, str] = {}
    arena_counts: Dict[str, int] = {}
    x_shift_cols = [
        c
        for c in (x_col, "cx", "cx_tracked", "cx_tracking", "x", "x1", "x2")
        if c in df.columns
    ]
    y_shift_cols = [
        c
        for c in (y_col, "cy", "cy_tracked", "cy_tracking", "y", "y1", "y2")
        if c in df.columns
    ]

    for a_idx, roi in enumerate(arenas):
        sub = df.loc[assigned == a_idx].copy()
        if rezero_origin and not sub.empty:
            for xc in set(x_shift_cols):
                sub[xc] = pd.to_numeric(sub[xc], errors="coerce") - roi.x1
            for yc in set(y_shift_cols):
                sub[yc] = pd.to_numeric(sub[yc], errors="coerce") - roi.y1
        if roi.subject_id and "instance_name" in sub.columns and not sub.empty:
            sub["arena_subject_id"] = roi.subject_id
        dst = out_root / f"{roi.name}_tracking.csv"
        atomic_write_text(dst, sub.to_csv(index=False), encoding="utf-8")
        arena_outputs[roi.name] = str(dst)
        arena_counts[roi.name] = int(len(sub))

    unassigned_count = int(np.sum(assigned < 0))
    manifest_path = out_root / "multi_arena_manifest.json"
    result = MultiArenaSplitResult(
        source_path=str(src),
        output_dir=str(out_root),
        rezero_origin=bool(rezero_origin),
        arena_outputs=arena_outputs,
        arena_row_counts=arena_counts,
        unassigned_count=unassigned_count,
        manifest_path=str(manifest_path),
    )
    payload = result.to_dict()
    payload["arenas"] = [r.to_dict() for r in arenas]
    atomic_write_json(manifest_path, payload)
    return result


def split_labelme_dir_by_arenas(
    annotation_dir: Path | str,
    arenas: Sequence[ArenaROISpec],
    output_dir: Path | str,
    *,
    rezero_origin: bool = True,
) -> MultiArenaSplitResult:
    """Split a LabelMe/AnnotationStore folder into per-arena local-coordinate annotation folders."""
    src = Path(annotation_dir).expanduser().resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Annotation directory not found: {src}")
    if not arenas:
        raise MultiArenaError("At least one ArenaROISpec is required.")

    records, _ = load_annotation_frames(src)
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    arena_dirs: Dict[str, Path] = {}
    arena_counts: Dict[str, int] = {}
    for roi in arenas:
        d = out_root / roi.name
        d.mkdir(parents=True, exist_ok=True)
        arena_dirs[roi.name] = d
        arena_counts[roi.name] = 0

    unassigned_count = 0
    for rec in records:
        shapes = rec.payload.get("shapes") or []
        per_arena: Dict[str, List[Dict[str, Any]]] = {r.name: [] for r in arenas}
        for shp in shapes:
            if not isinstance(shp, Mapping):
                continue
            geom = compute_shape_geometry(shp)
            matched_roi: Optional[ArenaROISpec] = None
            for roi in arenas:
                if roi.contains_point(geom.centroid[0], geom.centroid[1]):
                    matched_roi = roi
                    break
            if matched_roi is None:
                unassigned_count += 1
                continue
            shp_copy = copy.deepcopy(dict(shp))
            if rezero_origin and isinstance(shp_copy.get("points"), list):
                shp_copy["points"] = [
                    [float(pt[0]) - matched_roi.x1, float(pt[1]) - matched_roi.y1]
                    for pt in shp_copy["points"]
                    if isinstance(pt, (list, tuple)) and len(pt) >= 2
                ]
            per_arena[matched_roi.name].append(shp_copy)

        for roi in arenas:
            roi_shapes = per_arena[roi.name]
            if not roi_shapes:
                continue
            arena_counts[roi.name] += len(roi_shapes)
            out_payload = copy.deepcopy(rec.payload)
            out_payload["shapes"] = roi_shapes
            if rezero_origin:
                out_payload["imageWidth"] = int(round(roi.width))
                out_payload["imageHeight"] = int(round(roi.height))
            fname = (
                rec.json_path.name
                if rec.json_path
                else f"frame_{rec.frame_number:09d}.json"
            )
            write_json_atomic(arena_dirs[roi.name] / fname, out_payload)

    manifest_path = out_root / "multi_arena_manifest.json"
    result = MultiArenaSplitResult(
        source_path=str(src),
        output_dir=str(out_root),
        rezero_origin=bool(rezero_origin),
        arena_outputs={k: str(v) for k, v in arena_dirs.items()},
        arena_row_counts=arena_counts,
        unassigned_count=unassigned_count,
        manifest_path=str(manifest_path),
    )
    payload = result.to_dict()
    payload["arenas"] = [r.to_dict() for r in arenas]
    atomic_write_json(manifest_path, payload)
    return result
