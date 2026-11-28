from __future__ import annotations

import ast
from collections import deque
from dataclasses import dataclass, field
import functools
import json
import logging
import math
import operator
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any, Callable, Optional, Sequence

import cv2
import numpy as np
import pandas as pd
import pycocotools.mask as mask_util

from annolid.postprocessing.quality_control import TracksResults
from annolid.utils import draw

logger = logging.getLogger(__name__)

DEFAULT_SCORE_THRESHOLD = 0.15
DEFAULT_OVERLAP_THRESHOLD = 0.00001
DEFAULT_FALLBACK_FPS = 30.0
_FFPROBE_TIMEOUT_SECONDS = 30
_FFMPEG_TIMEOUT_SECONDS = 600
_MAX_CONSECUTIVE_READ_FAILURES = 32


@dataclass(frozen=True)
class CompiledZone:
    """Pre-compiled static zone geometry and RLE mask for fast per-frame queries."""

    label: str
    rle: dict[str, Any]
    binary_mask: np.ndarray
    flat_points: list[float]


@dataclass
class GlitterExportResult:
    """Structured result returned by ``tracks2nix``."""

    nix_csv_path: Optional[Path] = None
    tracked_video_path: Optional[Path] = None
    motion_csv_path: Optional[Path] = None
    frames_processed: int = 0
    total_frames: int = 0
    cancelled: bool = False
    warnings: list[str] = field(default_factory=list)


def _parse_rle_mask(raw_mask: Any) -> Optional[dict[str, Any]]:
    """Safely parse a COCO RLE segmentation mask from a string or dict."""
    if raw_mask is None:
        return None
    if isinstance(raw_mask, dict):
        if "counts" in raw_mask and "size" in raw_mask:
            return raw_mask
        return None
    if isinstance(raw_mask, (float, np.floating)):
        return None
    if isinstance(raw_mask, str):
        text = raw_mask.strip()
        if not text or text.lower() in {"none", "nan", "null"}:
            return None
        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError, TypeError):
            return None
        if isinstance(parsed, dict) and "counts" in parsed and "size" in parsed:
            return parsed
    return None


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _safe_int(value: Any) -> Optional[int]:
    numeric = _safe_float(value)
    return int(numeric) if numeric is not None else None


def _safe_label_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, (float, np.floating)) and math.isnan(float(value)):
        return None
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    return text


def _unwrap_scalar(value: Any) -> Any:
    if isinstance(value, tuple) and value:
        return value[0]
    return value


def _atomic_write_dataframe_csv(df: pd.DataFrame, output_path: str | Path) -> Path:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            df.to_csv(handle, index=False)
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
    return target


def _default_tracked_video_path(video_file: str | Path) -> Path:
    src = Path(video_file)
    return src.with_name(f"{src.stem}_tracked.mp4")


def _shape_to_flat_polygon(shape: dict[str, Any]) -> Optional[list[float]]:
    """Convert a LabelMe polygon, rectangle, or circle shape to flattened polygon coords."""
    raw_points = shape.get("points")
    if not isinstance(raw_points, (list, tuple)) or not raw_points:
        return None

    shape_type = str(shape.get("shape_type") or "polygon").strip().lower()
    points: list[list[float]] = []
    for pt in raw_points:
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            return None
        x = _safe_float(pt[0])
        y = _safe_float(pt[1])
        if x is None or y is None:
            return None
        points.append([x, y])

    if shape_type == "rectangle" and len(points) >= 2:
        x1, y1 = points[0]
        x2, y2 = points[1]
        ring = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    elif shape_type == "circle" and len(points) >= 2:
        cx, cy = points[0]
        px, py = points[1]
        radius = math.hypot(px - cx, py - cy)
        if not math.isfinite(radius) or radius <= 0.0:
            return None
        segs = 64
        ring = [
            [
                cx + radius * math.cos(2.0 * math.pi * idx / segs),
                cy + radius * math.sin(2.0 * math.pi * idx / segs),
            ]
            for idx in range(segs)
        ]
    elif len(points) >= 3:
        ring = points
    else:
        return None

    return functools.reduce(operator.iconcat, ring, [])


def _compile_zone_masks(
    zones: Optional[Sequence[dict[str, Any]]],
    height: int,
    width: int,
) -> tuple[list[CompiledZone], Optional[list[float]]]:
    """Pre-compile LabelMe zone shapes into binary masks and RLEs once per video."""
    compiled: list[CompiledZone] = []
    right_zone_box: Optional[list[float]] = None
    if not zones or height <= 0 or width <= 0:
        return compiled, right_zone_box

    for zone_shape in zones:
        if not isinstance(zone_shape, dict):
            continue
        zone_label = _safe_label_str(zone_shape.get("label"))
        if not zone_label:
            continue
        flat_points = _shape_to_flat_polygon(zone_shape)
        if not flat_points or len(flat_points) < 6:
            continue
        if "right" in zone_label.lower():
            right_zone_box = flat_points
        try:
            rles = mask_util.frPyObjects([flat_points], height, width)
            rle = mask_util.merge(rles)
            binary_mask = mask_util.decode(rle)
            compiled.append(
                CompiledZone(
                    label=zone_label,
                    rle=rle,
                    binary_mask=binary_mask,
                    flat_points=flat_points,
                )
            )
        except Exception:
            logger.debug("Skipping invalid zone shape %r", zone_label, exc_info=True)
            continue

    return compiled, right_zone_box


def _resolve_zone_info(
    zone_info: str | Path | None,
) -> tuple[Optional[Path], Optional[str], Optional[str]]:
    """Classify ``zone_info`` as a LabelMe JSON path or raw polygon coordinate string."""
    if zone_info is None:
        return None, None, None

    if isinstance(zone_info, Path):
        if zone_info.suffix.lower() == ".json":
            if zone_info.is_file():
                return zone_info, None, None
            return None, None, f"Zone JSON file not found: {zone_info}"
        text = str(zone_info).strip()
        return None, (text or None), None

    text = str(zone_info).strip()
    if not text:
        return None, None, None

    if text == "zone_info.json":
        for candidate in (Path(text), Path(__file__).parent / text):
            if candidate.is_file():
                return candidate, None, None
        return None, None, None

    if text.lower().endswith(".json"):
        path = Path(text)
        if path.is_file():
            return path, None, None
        return None, None, f"Zone JSON file not found: {path}"

    return None, text, None


def _compute_frame_timestamp(
    cap: cv2.VideoCapture,
    frame_number: int,
    fps: float,
    last_timestamp: Optional[float],
) -> float:
    """Return a finite, strictly monotonic frame timestamp in seconds."""
    pos_msec = _safe_float(cap.get(cv2.CAP_PROP_POS_MSEC))
    ts = (pos_msec / 1000.0) if (pos_msec is not None and pos_msec >= 0.0) else None
    step = (
        1.0 / fps if (math.isfinite(fps) and fps > 0.0) else 1.0 / DEFAULT_FALLBACK_FPS
    )

    if frame_number == 0:
        return ts if ts is not None else 0.0

    if ts is not None and (last_timestamp is None or ts > last_timestamp):
        return ts

    fallback = frame_number * step
    if last_timestamp is not None and fallback <= last_timestamp:
        fallback = last_timestamp + step
    return fallback


class BehaviorAnalyzer:
    """Analyzes behaviors such as interactions, freezing, and zones for a tracking dataframe."""

    def __init__(
        self,
        df: pd.DataFrame,
        df_motion: Optional[pd.DataFrame],
        subject_animal_name: str,
        left_interact_object: str,
        right_interact_object: str,
    ):
        self.df = df
        self.df_motion = df_motion
        self.subject_animal_name = subject_animal_name
        self.left_interact_object = left_interact_object
        self.right_interact_object = right_interact_object
        self._records_by_frame: dict[int, list[dict[str, Any]]] = {}
        self._mask_by_frame_instance: dict[tuple[int, str], dict[str, Any]] = {}
        self._freezing_lookup: dict[tuple[int, str], bool] = {}
        self.rebuild_index()

    def rebuild_index(self) -> None:
        """Build frame-indexed lookups for O(1) per-frame access."""
        self._records_by_frame = {}
        self._mask_by_frame_instance = {}
        self._freezing_lookup = {}

        if (
            isinstance(self.df, pd.DataFrame)
            and not self.df.empty
            and "frame_number" in self.df.columns
        ):
            for record in self.df.to_dict(orient="records"):
                frame_idx = _safe_int(_unwrap_scalar(record.get("frame_number")))
                if frame_idx is None:
                    continue
                self._records_by_frame.setdefault(frame_idx, []).append(record)

                inst = _safe_label_str(_unwrap_scalar(record.get("instance_name")))
                if (
                    inst is not None
                    and (frame_idx, inst) not in self._mask_by_frame_instance
                ):
                    parsed_mask = _parse_rle_mask(record.get("segmentation"))
                    if parsed_mask is not None:
                        self._mask_by_frame_instance[(frame_idx, inst)] = parsed_mask

        if (
            isinstance(self.df_motion, pd.DataFrame)
            and not self.df_motion.empty
            and {"frame_number", "instance_name", "freezing"}.issubset(
                self.df_motion.columns
            )
        ):
            for record in self.df_motion[
                ["frame_number", "instance_name", "freezing"]
            ].to_dict(orient="records"):
                frame_idx = _safe_int(record.get("frame_number"))
                inst = _safe_label_str(record.get("instance_name"))
                freezing_val = _safe_float(record.get("freezing"))
                if frame_idx is None or inst is None or freezing_val is None:
                    continue
                key = (frame_idx, inst)
                if key not in self._freezing_lookup:
                    self._freezing_lookup[key] = freezing_val > 0.0

    def get_bbox(self, frame_number: int) -> list[dict[str, Any]]:
        frame_idx = _safe_int(frame_number)
        if frame_idx is None:
            return []
        return self._records_by_frame.get(frame_idx, [])

    def is_freezing(self, frame_number: int, instance_name: str) -> bool:
        frame_idx = _safe_int(frame_number)
        inst = _safe_label_str(instance_name)
        if frame_idx is None or inst is None:
            return False
        return self._freezing_lookup.get((frame_idx, inst), False)

    @staticmethod
    def animal_in_zone(animal_mask, zone_mask, threshold: float) -> bool:
        if animal_mask is not None and zone_mask is not None:
            try:
                overlap = float(
                    mask_util.iou([animal_mask], [zone_mask], [0]).flatten()[0]
                )
            except Exception:
                logger.debug("Failed computing animal/zone IoU", exc_info=True)
                return False
            return overlap > threshold
        return False

    def keypoint_in_body_mask(
        self,
        frame_number: int,
        keypoint_name: str,
        animal_name: Optional[str] = None,
    ) -> bool:
        if animal_name is None:
            animal_name = self.subject_animal_name

        frame_idx = _safe_int(frame_number)
        body_key = _safe_label_str(animal_name)
        kp_key = _safe_label_str(keypoint_name)
        if frame_idx is None or body_key is None or kp_key is None:
            return False

        body_seg = self._mask_by_frame_instance.get((frame_idx, body_key))
        keypoint_seg = self._mask_by_frame_instance.get((frame_idx, kp_key))
        if body_seg and keypoint_seg:
            try:
                overlap = float(
                    mask_util.iou([body_seg], [keypoint_seg], [0]).flatten()[0]
                )
                return overlap > 0.0
            except Exception:
                logger.debug("Failed computing keypoint/body IoU", exc_info=True)
        return False

    def left_right_interact(
        self,
        fn: int,
        subject_instance: str = "subject_vole",
        left_instance: str = "left_vole",
        right_instance: str = "right_vole",
    ) -> tuple[float, float]:
        frame_idx = _safe_int(fn)
        if frame_idx is None:
            return 0.0, 0.0

        subject_seg = self._mask_by_frame_instance.get((frame_idx, subject_instance))
        if not subject_seg:
            return 0.0, 0.0

        left_interact = 0.0
        right_interact = 0.0

        left_seg = self._mask_by_frame_instance.get((frame_idx, left_instance))
        if left_seg:
            try:
                left_interact = float(
                    mask_util.iou([left_seg], [subject_seg], [0]).flatten()[0]
                )
            except Exception:
                logger.debug("Failed computing left interaction IoU", exc_info=True)

        right_seg = self._mask_by_frame_instance.get((frame_idx, right_instance))
        if right_seg:
            try:
                right_interact = float(
                    mask_util.iou([right_seg], [subject_seg], [0]).flatten()[0]
                )
            except Exception:
                logger.debug("Failed computing right interaction IoU", exc_info=True)

        return left_interact, right_interact


class GlitterNixExporter:
    """Handles accumulating metadata, timestamps, and zone properties for NIX CSV export."""

    def __init__(
        self,
        video_file,
        width,
        height,
        zone_info,
        df,
        *,
        pixels_per_meter: float | int = 0,
    ):
        self.height = int(height)
        self.metadata_dict = {
            "filename": str(video_file),
            "pixels_per_meter": pixels_per_meter,
            "video_width": f"{width}",
            "video_height": f"{height}",
            "saw_all_timestamps": "TRUE",
        }
        self.zone_dict: dict[str, list[Any]] = {}
        self.zone_background_dict: Optional[dict[str, list[Any]]] = None
        self.zone_info = zone_info
        self.timestamps: dict[float, dict[str, Any]] = {}

        polygon_text: Optional[str] = None
        if isinstance(self.zone_info, Path):
            if self.zone_info.suffix.lower() != ".json":
                polygon_text = str(self.zone_info).strip() or None
        elif isinstance(self.zone_info, str):
            stripped = self.zone_info.strip()
            if stripped and not stripped.lower().endswith(".json"):
                polygon_text = stripped

        if polygon_text is not None:
            self.zone_background_dict = {
                "zone:background:property": ["type", "points"],
                "zone:background:value": ["polygon", polygon_text],
            }
            if (
                isinstance(df, pd.DataFrame)
                and not df.empty
                and "instance_name" in df.columns
            ):
                for raw_name in df["instance_name"].dropna().unique():
                    inst_name = _safe_label_str(raw_name)
                    if (
                        inst_name is not None
                        and "object" in inst_name.lower()
                        and inst_name.lower() != "object_investigation"
                    ):
                        self.zone_dict[f"zone:{inst_name}:property"] = [
                            "type",
                            "center",
                            "radius",
                        ]
                        self.zone_dict[f"zone:{inst_name}:value"] = [
                            "circle",
                            "0, 0",
                            0,
                        ]

    def init_frame(self, frame_timestamp: float, frame_number: int) -> None:
        row = self.timestamps.setdefault(frame_timestamp, {})
        row.setdefault("event:Grooming", 0)
        row.setdefault("event:Rearing", 0)
        row.setdefault("event:Object_investigation", 0)
        row.setdefault("event:RightInteract", 0)
        row.setdefault("event:LeftInteract", 0)
        row.setdefault("event:Freezing", 0)
        row.setdefault("pos:animal_center:x", -1)
        row.setdefault("pos:animal_center:y", -1)
        row.setdefault("pos:interact_center:x", -1)
        row.setdefault("pos:interact_center:y", -1)
        row.setdefault("pos:animal_nose:x", -1)
        row.setdefault("pos:animal_nose:y", -1)
        row.setdefault("pos:animal_:x", -1)
        row.setdefault("pos:animal_:y", -1)
        row["frame_number"] = frame_number

    def record_event(
        self, frame_timestamp: float, event_key: str, value: Any = 1
    ) -> None:
        self.timestamps.setdefault(frame_timestamp, {})[event_key] = value

    def record_position(
        self, frame_timestamp: float, pos_type: str, x: int | float, y: int | float
    ) -> None:
        row = self.timestamps.setdefault(frame_timestamp, {})
        row[f"pos:{pos_type}:x"] = x
        row[f"pos:{pos_type}:y"] = y

    def update_zone_object(
        self, obj_class: str, cx: int, cy_glitter: int, radius: int
    ) -> None:
        self.zone_dict[f"zone:{obj_class}:property"] = [
            "type",
            "center",
            "radius",
        ]
        self.zone_dict[f"zone:{obj_class}:value"] = [
            "circle",
            f"{int(cx)}, {int(cy_glitter)}",
            max(0, int(radius)),
        ]

    def add_zone_polygon(
        self,
        zone_label: str,
        flat_points: Sequence[float],
        *,
        height: Optional[int] = None,
    ) -> None:
        """Record a static polygon zone in Glitter2 bottom-left coordinate space."""
        if len(flat_points) < 6 or len(flat_points) % 2 != 0:
            return
        frame_h = self.height if height is None else int(height)
        glitter_coords: list[str] = []
        for idx in range(0, len(flat_points), 2):
            x_val = float(flat_points[idx])
            y_glitter = float(frame_h) - float(flat_points[idx + 1])
            glitter_coords.append(f"{x_val:g}")
            glitter_coords.append(f"{y_glitter:g}")
        self.zone_dict[f"zone:{zone_label}:property"] = ["type", "points"]
        self.zone_dict[f"zone:{zone_label}:value"] = [
            "polygon",
            ", ".join(glitter_coords),
        ]

    def build_dataframe(self) -> pd.DataFrame:
        df_meta = pd.DataFrame.from_dict(self.metadata_dict, orient="index")
        df_meta.reset_index(inplace=True)
        df_meta.columns = ["metadata", "value"]

        if self.timestamps:
            df_res = pd.DataFrame.from_dict(self.timestamps, orient="index")
            df_res.index.rename("timestamps", inplace=True)
            df_res.reset_index(inplace=True)
            for col in df_res.columns:
                if col.startswith("event:"):
                    df_res[col] = (
                        pd.to_numeric(df_res[col], errors="coerce")
                        .fillna(0)
                        .astype("Int64")
                    )
                elif col.startswith("pos:") and (
                    col.endswith(":x") or col.endswith(":y")
                ):
                    numeric = pd.to_numeric(df_res[col], errors="coerce").fillna(-1)
                    if (numeric % 1 == 0).all():
                        df_res[col] = numeric.astype("Int64")
                    else:
                        df_res[col] = numeric
                elif col == "frame_number":
                    df_res[col] = pd.to_numeric(df_res[col], errors="coerce").astype(
                        "Int64"
                    )
        else:
            df_res = pd.DataFrame(columns=["timestamps"])

        frames = [df_meta, df_res]
        if self.zone_background_dict is not None:
            frames.append(pd.DataFrame.from_dict(self.zone_background_dict))
        if self.zone_dict:
            zone_frames = [
                pd.DataFrame({col: values}) for col, values in self.zone_dict.items()
            ]
            frames.extend(zone_frames)

        return pd.concat(frames, axis=1)

    def export(self, out_nix_csv_file: str | Path) -> Path:
        df_res = self.build_dataframe()
        return _atomic_write_dataframe_csv(df_res, out_nix_csv_file)


def validate_nix_csv(csv_path: str | Path) -> dict[str, Any]:
    """Parse and strictly validate an exported Glitter2 NIX CSV file.

    Returns a structured summary dict containing parsed metadata, timestamps,
    event names, position channel names, and zones. Raises ``ValueError`` if
    any Glitter2 NIX CSV contract invariant is violated.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"NIX CSV file not found: {path}")

    df = pd.read_csv(path)
    for required_col in ("metadata", "value", "timestamps"):
        if required_col not in df.columns:
            raise ValueError(f"Missing required NIX CSV column: {required_col!r}")

    metadata: dict[str, Any] = {}
    for _, row in df[["metadata", "value"]].dropna(subset=["metadata"]).iterrows():
        key = str(row["metadata"]).strip()
        if key:
            metadata[key] = row["value"]

    required_meta = (
        "filename",
        "pixels_per_meter",
        "video_width",
        "video_height",
        "saw_all_timestamps",
    )
    missing_meta = [k for k in required_meta if k not in metadata]
    if missing_meta:
        raise ValueError(f"Missing required NIX metadata keys: {missing_meta}")

    width_val = _safe_int(metadata["video_width"])
    height_val = _safe_int(metadata["video_height"])
    if width_val is None or width_val <= 0 or height_val is None or height_val <= 0:
        raise ValueError(
            f"Invalid video dimensions in NIX metadata: {metadata['video_width']}x{metadata['video_height']}"
        )

    ts_series = df["timestamps"].dropna()
    timestamps: list[float] = []
    for raw_ts in ts_series.tolist():
        val = _safe_float(raw_ts)
        if val is None or val < 0.0:
            raise ValueError(f"Invalid timestamp in NIX CSV: {raw_ts!r}")
        if timestamps and val <= timestamps[-1]:
            raise ValueError(
                f"Non-monotonic timestamps in NIX CSV: {val} <= {timestamps[-1]}"
            )
        timestamps.append(val)

    frame_rows = df.loc[ts_series.index]

    event_cols = [c for c in df.columns if c.startswith("event:")]
    for col in event_cols:
        if frame_rows.empty:
            continue
        series = frame_rows[col]
        if series.isna().any():
            raise ValueError(f"Event column {col!r} contains NaN on frame rows")
        for val in series.tolist():
            num = _safe_float(val)
            if num not in {0.0, 1.0}:
                raise ValueError(
                    f"Event column {col!r} contains non-binary value {val!r}"
                )

    pos_x: set[str] = set()
    pos_y: set[str] = set()
    for col in df.columns:
        if not col.startswith("pos:"):
            continue
        parts = col.split(":")
        if len(parts) != 3 or parts[2] not in {"x", "y"} or not parts[1]:
            raise ValueError(f"Malformed position column name: {col!r}")
        if parts[2] == "x":
            pos_x.add(parts[1])
        else:
            pos_y.add(parts[1])
        if not frame_rows.empty and frame_rows[col].isna().any():
            raise ValueError(f"Position column {col!r} contains NaN on frame rows")
    if pos_x != pos_y:
        raise ValueError(
            f"Unpaired position columns: x_only={sorted(pos_x - pos_y)}, y_only={sorted(pos_y - pos_x)}"
        )

    zone_prop_cols: dict[str, str] = {}
    zone_val_cols: dict[str, str] = {}
    for col in df.columns:
        if not col.startswith("zone:"):
            continue
        parts = col.split(":")
        if len(parts) != 3 or parts[2] not in {"property", "value"} or not parts[1]:
            raise ValueError(f"Malformed zone column name: {col!r}")
        if parts[2] == "property":
            zone_prop_cols[parts[1]] = col
        else:
            zone_val_cols[parts[1]] = col

    if set(zone_prop_cols) != set(zone_val_cols):
        raise ValueError(
            f"Unpaired zone columns: prop_only={sorted(set(zone_prop_cols) - set(zone_val_cols))}, "
            f"val_only={sorted(set(zone_val_cols) - set(zone_prop_cols))}"
        )

    zones: dict[str, dict[str, Any]] = {}
    for zone_name in sorted(zone_prop_cols):
        props = df[zone_prop_cols[zone_name]].dropna().tolist()
        vals = df[zone_val_cols[zone_name]].dropna().tolist()
        if len(props) != len(vals):
            raise ValueError(
                f"Zone {zone_name!r} property/value length mismatch: {len(props)} vs {len(vals)}"
            )
        zone_map = {str(k).strip(): v for k, v in zip(props, vals)}
        zone_type = str(zone_map.get("type", "")).strip().lower()
        if zone_type == "polygon":
            raw_pts = str(zone_map.get("points", "")).strip()
            coords = [_safe_float(tok) for tok in raw_pts.split(",") if tok.strip()]
            if (
                len(coords) < 6
                or len(coords) % 2 != 0
                or any(c is None for c in coords)
            ):
                raise ValueError(
                    f"Zone {zone_name!r} has invalid polygon points: {raw_pts!r}"
                )
        elif zone_type == "circle":
            raw_center = str(zone_map.get("center", "")).strip()
            if "[" in raw_center or "]" in raw_center:
                raise ValueError(
                    f"Zone {zone_name!r} circle center should be 'x, y', got {raw_center!r}"
                )
            center_coords = [
                _safe_float(tok) for tok in raw_center.split(",") if tok.strip()
            ]
            if len(center_coords) != 2 or any(c is None for c in center_coords):
                raise ValueError(
                    f"Zone {zone_name!r} has invalid circle center: {raw_center!r}"
                )
            radius_val = _safe_float(zone_map.get("radius"))
            if radius_val is None or radius_val < 0.0:
                raise ValueError(
                    f"Zone {zone_name!r} has invalid circle radius: {zone_map.get('radius')!r}"
                )
        else:
            raise ValueError(f"Zone {zone_name!r} has unsupported type {zone_type!r}")
        zones[zone_name] = zone_map

    return {
        "metadata": metadata,
        "timestamps": timestamps,
        "events": event_cols,
        "positions": sorted(pos_x),
        "zones": zones,
    }


class TrackingVisualizer:
    """Handles drawing bounding boxes, masks, and overlays uniformly."""

    def __init__(
        self,
        out_video_file: Optional[str | Path],
        target_fps: float,
        width: int,
        height: int,
    ):
        self.out_video_file = (
            str(out_video_file) if out_video_file is not None else None
        )
        self.video_writer: Optional[cv2.VideoWriter] = None
        if self.out_video_file is not None:
            fps_safe = (
                float(target_fps)
                if math.isfinite(float(target_fps)) and float(target_fps) > 0
                else DEFAULT_FALLBACK_FPS
            )
            self.video_writer = cv2.VideoWriter(
                self.out_video_file,
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps_safe,
                (width, height),
            )
            if not self.video_writer.isOpened():
                self.video_writer.release()
                self.video_writer = None
                raise RuntimeError(
                    f"Unable to open video writer for output: {self.out_video_file}"
                )
        self.points = [deque(maxlen=30) for _ in range(1000)]

    def draw_compiled_zone_masks(
        self,
        frame: np.ndarray,
        compiled_zones: Sequence[CompiledZone],
    ) -> np.ndarray:
        for zone in compiled_zones:
            frame = draw.draw_binary_masks(frame, [zone.binary_mask], [zone.label])
        return frame

    def draw_zone_masks(self, frame, height, width, zones):
        compiled, right_zone_box = _compile_zone_masks(zones, height, width)
        frame = self.draw_compiled_zone_masks(frame, compiled)
        zone_masks = [(zone.label, zone.rle) for zone in compiled]
        return frame, zone_masks, right_zone_box

    def write_frame(self, frame: np.ndarray) -> None:
        if self.video_writer is not None:
            self.video_writer.write(frame)

    def release(self, *, destroy_windows: bool = False) -> None:
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
        if destroy_windows:
            cv2.destroyAllWindows()


def _normalize_label_names(values):
    """Normalize label inputs into a stable list of names.

    Accepts both legacy comma-separated strings and iterable inputs.
    """
    if values is None:
        return []

    if isinstance(values, str):
        tokens = re.split(r"[,\s]+", values)
        return [token for token in tokens if token]

    if isinstance(values, (list, tuple, set)):
        normalized = []
        for value in values:
            if value is None:
                continue
            value_str = str(value).strip()
            if value_str:
                normalized.extend(_normalize_label_names(value_str))
        return normalized

    value_str = str(values).strip()
    return [value_str] if value_str else []


def _extend_unique(base_values, extra_values):
    """Append names from extra_values to base_values while preserving order."""
    seen = {str(value).lower() for value in base_values}
    for value in extra_values:
        key = str(value).lower()
        if key not in seen:
            base_values.append(value)
            seen.add(key)
    return base_values


def _label_in_collection(label, names):
    """Case-insensitive exact label check."""
    if label is None:
        return False
    label_str = str(label)
    if label_str in names:
        return True
    return label_str.lower() in {str(name).lower() for name in names}


def _probe_sample_aspect_ratio(video_file):
    """Return the source sample aspect ratio as a ``num:den`` string."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return None

    try:
        result = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=sample_aspect_ratio",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video_file),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=_FFPROBE_TIMEOUT_SECONDS,
        )
    except Exception:
        logger.debug(
            "ffprobe failed while reading SAR for %s", video_file, exc_info=True
        )
        return None

    sar = result.stdout.strip()
    if not sar or sar == "N/A":
        return None
    return sar


def _parse_sample_aspect_ratio(sample_aspect_ratio):
    """Parse a SAR string like ``29:18`` and return integer tuple."""
    if not sample_aspect_ratio or sample_aspect_ratio in {"1:1", "N/A"}:
        return None
    try:
        sar_num, sar_den = sample_aspect_ratio.split(":", 1)
        sar_num = int(sar_num)
        sar_den = int(sar_den)
        if sar_num <= 0 or sar_den <= 0:
            return None
        return sar_num, sar_den
    except Exception:
        return None


def _apply_sample_aspect_ratio_to_frame(frame, sample_aspect_ratio):
    """Resize frame for display using SAR and output square pixels."""
    parsed_sar = _parse_sample_aspect_ratio(sample_aspect_ratio)
    if parsed_sar is None:
        return frame

    sar_num, sar_den = parsed_sar
    height, width = frame.shape[:2]
    scaled_width = int(width * sar_num / sar_den)
    # Keep display width even and non-zero for stable rendering.
    scaled_width = max(2, (scaled_width // 2) * 2)
    if scaled_width == width:
        return frame

    return cv2.resize(frame, (scaled_width, height), interpolation=cv2.INTER_LINEAR)


def _finalize_tracked_video(temp_video_file, final_video_file, sample_aspect_ratio):
    """Write a square-pixel tracked video with the source display geometry."""
    temp_video_file = Path(temp_video_file)
    final_video_file = Path(final_video_file)
    final_video_file.parent.mkdir(parents=True, exist_ok=True)

    if not temp_video_file.exists():
        raise FileNotFoundError(f"Tracked video was not written: {temp_video_file}")

    if not sample_aspect_ratio or sample_aspect_ratio in {"1:1", "N/A"}:
        temp_video_file.replace(final_video_file)
        return final_video_file

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        temp_video_file.replace(final_video_file)
        return final_video_file

    parsed_sar = _parse_sample_aspect_ratio(sample_aspect_ratio)
    if parsed_sar is None:
        temp_video_file.replace(final_video_file)
        return final_video_file
    sar_num, sar_den = parsed_sar

    # Bake display aspect into actual pixels so playback stays correct
    # even in players that ignore non-square SAR metadata.
    sar_scale_expr = f"{sar_num}/{sar_den}"
    vf_filter = f"scale=trunc(iw*{sar_scale_expr}/2)*2:ih,setsar=1"

    with tempfile.NamedTemporaryFile(
        suffix=final_video_file.suffix or ".mp4",
        delete=False,
        dir=str(final_video_file.parent),
    ) as tmp_out:
        tmp_out_path = Path(tmp_out.name)

    try:
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(temp_video_file),
                "-vf",
                vf_filter,
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-an",
                str(tmp_out_path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=_FFMPEG_TIMEOUT_SECONDS,
        )
        tmp_out_path.replace(final_video_file)
        temp_video_file.unlink(missing_ok=True)
    except Exception as exc:
        logger.warning(
            "ffmpeg SAR normalization failed for %s (%s); keeping raw OpenCV tracked video.",
            final_video_file,
            exc,
        )
        if tmp_out_path.exists():
            tmp_out_path.unlink(missing_ok=True)
        temp_video_file.replace(final_video_file)
    return final_video_file


def _resolve_label_groups(
    subject_names: Any,
    behavior_names: Any,
) -> tuple[
    list[tuple[str, str, tuple[int, int, int]]],
    list[str],
    list[str],
    list[str],
    set[str],
]:
    """Load keypoint connection rules and merge user-provided subjects/behaviors."""
    (
        keypoints_connection_rules,
        animal_names_raw,
        behaviors_raw,
        zones_names_raw,
    ) = draw.get_keypoint_connection_rules()
    animal_names = _normalize_label_names(animal_names_raw)
    behaviors = _normalize_label_names(behaviors_raw)
    zones_names = _normalize_label_names(zones_names_raw)

    if subject_names is not None:
        animal_names = _extend_unique(
            animal_names, _normalize_label_names(subject_names)
        )
    if behavior_names is not None:
        behaviors = _extend_unique(behaviors, _normalize_label_names(behavior_names))

    body_parts: set[str] = set()
    for rule in keypoints_connection_rules or ():
        if isinstance(rule, (list, tuple)) and len(rule) >= 2:
            for kp in rule[:2]:
                kp_name = _safe_label_str(kp)
                if kp_name is not None:
                    body_parts.add(kp_name)

    return keypoints_connection_rules, animal_names, behaviors, zones_names, body_parts


def _normalize_interaction_class(label: str) -> str:
    lowered = label.lower()
    if "right" in lowered and "interact" in lowered:
        return "RightInteract"
    if "left" in lowered and "interact" in lowered:
        return "LeftInteract"
    return label


def _iter_video_frames(
    cap: cv2.VideoCapture,
    num_frames: int,
):
    """Yield ``(frame_number, frame)`` pairs while keeping frame indices aligned."""
    if num_frames > 0:
        consecutive_failures = 0
        for frame_idx in range(num_frames):
            success, frame = cap.read()
            if success and frame is not None:
                consecutive_failures = 0
                yield frame_idx, frame
                continue
            consecutive_failures += 1
            if consecutive_failures >= _MAX_CONSECUTIVE_READ_FAILURES:
                logger.warning(
                    "Stopping video decode after %d consecutive unreadable frames at frame %d.",
                    consecutive_failures,
                    frame_idx,
                )
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx + 1)
    else:
        frame_idx = 0
        while cap.isOpened():
            success, frame = cap.read()
            if not success or frame is None:
                break
            yield frame_idx, frame
            frame_idx += 1


@dataclass
class _FrameExportContext:
    """Shared immutable/mutable state used while processing video frames."""

    width: int
    height: int
    score_threshold: float
    overlap_threshold: float
    overlay_mask: bool
    render_visuals: bool
    subject_animal_name: str
    left_interact_object: str
    right_interact_object: str
    animal_names: list[str]
    configured_animals: list[str]
    behaviors: list[str]
    zones_names: list[str]
    body_parts: set[str]
    keypoints_connection_rules: list[tuple[str, str, tuple[int, int, int]]]
    compiled_zones: list[CompiledZone]
    right_zone_box: Optional[list[float]]
    analyzer: BehaviorAnalyzer
    exporter: GlitterNixExporter
    visualizer: Optional[TrackingVisualizer]
    counters: dict[str, int] = field(
        default_factory=lambda: {
            "grooming": 0,
            "rearing": 0,
            "object_investigation": 0,
            "left_interact": 0,
            "right_interact": 0,
        }
    )


def _process_video_frame(
    frame: np.ndarray,
    frame_number: int,
    frame_timestamp: float,
    ctx: _FrameExportContext,
) -> np.ndarray:
    """Record NIX events/positions and draw overlays for a single video frame."""
    bbox_info = ctx.analyzer.get_bbox(frame_number)
    left_interact, right_interact = ctx.analyzer.left_right_interact(
        frame_number,
        ctx.subject_animal_name,
        ctx.left_interact_object,
        ctx.right_interact_object,
    )

    ctx.exporter.init_frame(frame_timestamp, frame_number)

    if ctx.render_visuals and ctx.visualizer is not None and ctx.compiled_zones:
        frame = ctx.visualizer.draw_compiled_zone_masks(frame, ctx.compiled_zones)

    parts_locations: dict[str, tuple[int, int, tuple[int, int, int]]] = {}

    for bf in bbox_info:
        _frame_num = _safe_int(_unwrap_scalar(bf.get("frame_number")))
        if _frame_num is None:
            continue

        _class = _safe_label_str(_unwrap_scalar(bf.get("instance_name")))
        if _class is None:
            continue

        if "class_score" in bf:
            parsed_score = _safe_float(_unwrap_scalar(bf.get("class_score")))
            score = parsed_score if parsed_score is not None else float("nan")
        else:
            score = 1.0

        x1 = _safe_float(_unwrap_scalar(bf.get("x1")))
        y1 = _safe_float(_unwrap_scalar(bf.get("y1")))
        x2 = _safe_float(_unwrap_scalar(bf.get("x2")))
        y2 = _safe_float(_unwrap_scalar(bf.get("y2")))
        has_bbox = all(v is not None for v in (x1, y1, x2, y2))

        tid_int = _safe_int(bf.get("tracking_id"))
        tracking_id: int | str = tid_int if tid_int is not None else ""

        parsed_mask = _parse_rle_mask(bf.get("segmentation"))
        bbox = [[x1, y1, x2, y2]] if has_bbox else None

        if (
            parsed_mask is not None
            and not _label_in_collection(_class, ctx.zones_names)
            and score >= ctx.score_threshold
            and _label_in_collection(_class, ctx.animal_names)
        ):
            for zone in ctx.compiled_zones:
                if ctx.analyzer.animal_in_zone(
                    parsed_mask, zone.rle, ctx.overlap_threshold
                ):
                    event = f"{_class}_in_{zone.label}"
                    ctx.exporter.record_event(frame_timestamp, f"event:{event}", 1)
                    if (
                        ctx.render_visuals
                        and ctx.visualizer is not None
                        and bbox is not None
                    ):
                        draw.draw_boxes(
                            frame,
                            bbox,
                            identities=[event],
                            draw_track=False,
                            points=ctx.visualizer.points,
                        )

            if ctx.render_visuals and ctx.overlay_mask:
                try:
                    decoded_mask = mask_util.decode(parsed_mask)[:, :]
                    frame = draw.draw_binary_masks(
                        frame, [decoded_mask], [f"{_class}-{tracking_id}"]
                    )
                except Exception:
                    logger.debug(
                        "Failed decoding binary mask for %s at frame %d",
                        _class,
                        frame_number,
                        exc_info=True,
                    )

        _class = _normalize_interaction_class(_class)

        is_draw = True
        if (
            _class == "RightInteract"
            and ctx.right_zone_box is not None
            and x1 is not None
            and x1 < ctx.right_zone_box[0]
        ):
            is_draw = False

        if not has_bbox or _frame_num != frame_number:
            continue

        assert x1 is not None and y1 is not None and x2 is not None and y2 is not None
        glitter_y1 = ctx.height - y1
        glitter_y2 = ctx.height - y2
        raw_cx = _safe_float(bf.get("cx"))
        raw_cy = _safe_float(bf.get("cy"))
        cx = int(raw_cx) if raw_cx is not None else int((x1 + x2) / 2.0)
        cy = int(raw_cy) if raw_cy is not None else int((y1 + y2) / 2.0)
        cy_glitter = int((glitter_y1 + glitter_y2) / 2.0)
        _, color = draw.get_label_color(_class)

        is_keypoint_in_mask = ctx.analyzer.keypoint_in_body_mask(
            _frame_num, _class, ctx.subject_animal_name
        )
        if is_keypoint_in_mask:
            parts_locations[_class] = (cx, cy, color)

        class_lower = _class.lower()
        interaction_active = False
        if class_lower == "nose" or "nose" in class_lower:
            ctx.exporter.record_position(frame_timestamp, "animal_nose", cx, cy_glitter)
        elif (
            class_lower == "centroid"
            or class_lower.endswith("mouse")
            or class_lower.endswith("vole")
        ):
            ctx.exporter.record_position(
                frame_timestamp, "animal_center", cx, cy_glitter
            )
        elif class_lower == "grooming":
            ctx.exporter.record_event(frame_timestamp, "event:Grooming", 1)
            ctx.exporter.record_position(frame_timestamp, "animal_", cx, cy_glitter)
            ctx.counters["grooming"] += 1
        elif "rearing" in class_lower:
            ctx.exporter.record_event(frame_timestamp, "event:Rearing", 1)
            ctx.exporter.record_position(frame_timestamp, "animal_", cx, cy_glitter)
            ctx.counters["rearing"] += 1
        elif class_lower == "object_investigation":
            ctx.exporter.record_event(frame_timestamp, "event:Object_investigation", 1)
            ctx.exporter.record_position(frame_timestamp, "animal_", cx, cy_glitter)
            ctx.counters["object_investigation"] += 1
        elif _class == "LeftInteract" and left_interact > 0.0:
            interaction_active = True
            ctx.exporter.record_position(
                frame_timestamp, "interact_center", cx, cy_glitter
            )
            if cx > ctx.width / 2.0:
                ctx.exporter.record_event(frame_timestamp, "event:RightInteract", 1)
                ctx.counters["right_interact"] += 1
                _class = "RightInteract"
            else:
                ctx.exporter.record_event(frame_timestamp, "event:LeftInteract", 1)
                ctx.counters["left_interact"] += 1
        elif (
            is_draw
            and _class == "RightInteract"
            and score >= ctx.score_threshold
            and right_interact > 0.0
        ):
            interaction_active = True
            ctx.exporter.record_event(frame_timestamp, "event:RightInteract", 1)
            ctx.exporter.record_position(
                frame_timestamp, "interact_center", cx, cy_glitter
            )
            ctx.counters["right_interact"] += 1
        elif "object" in class_lower and class_lower != "object_investigation":
            radius = int(min(abs(x2 - x1), abs(y2 - y1)) / 2.0)
            ctx.exporter.update_zone_object(_class, cx, cy_glitter, radius)

        freezing = ctx.analyzer.is_freezing(_frame_num, _class)
        if freezing:
            ctx.exporter.record_event(frame_timestamp, "event:Freezing", 1)

        if not ctx.render_visuals or ctx.visualizer is None or bbox is None:
            continue

        if (
            is_draw
            and _label_in_collection(_class, ctx.behaviors)
            and score >= ctx.score_threshold
            and not _label_in_collection(_class, ctx.body_parts)
            and not _label_in_collection(_class, ctx.animal_names)
        ):
            draw_class_lower = _class.lower()
            if draw_class_lower == "grooming":
                label = f"{_class}: {ctx.counters['grooming']} times"
            elif draw_class_lower == "rearing":
                label = f"{_class}: {ctx.counters['rearing']} times"
            elif draw_class_lower == "object_investigation":
                label = f"{_class}: {ctx.counters['object_investigation']} times"
            elif _class == "LeftInteract":
                label = f"{_class}: {ctx.counters['left_interact']} times"
            elif _class == "RightInteract":
                label = f"{_class}: {ctx.counters['right_interact']} times"
            elif "rearing" in draw_class_lower:
                label = "rearing"
            else:
                label = f"{_class}-{tracking_id}-{round(score * 100, 2)}%"

            if _class not in {"LeftInteract", "RightInteract"} or interaction_active:
                draw.draw_boxes(
                    frame,
                    bbox,
                    identities=[label],
                    draw_track=False,
                    points=ctx.visualizer.points,
                )
        elif score >= ctx.score_threshold:
            if (
                is_keypoint_in_mask
                or any(ch.isdigit() for ch in _class)
                or _label_in_collection(_class, ctx.configured_animals)
            ):
                if "zone" not in _class.lower():
                    cv2.circle(frame, (cx, cy), 6, color, -1)
                if (
                    _label_in_collection(_class, ctx.animal_names)
                    and "zone" not in _class.lower()
                ):
                    mask_label = (
                        f"-{_class}{tracking_id if tracking_id != 0 else ''}"
                        if len(bbox_info) < 10
                        else f"-{_class.split('_')[-1]}"
                    )
                    cv2.putText(
                        frame,
                        mask_label,
                        (cx + 3, cy + 3),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        color,
                        2,
                    )

        if freezing:
            draw.draw_boxes(
                frame,
                bbox,
                identities=["freezing"],
                draw_track=False,
                points=ctx.visualizer.points,
            )

        if _label_in_collection(_class, ctx.behaviors) and not _label_in_collection(
            _class, ctx.body_parts
        ):
            cv2.rectangle(frame, (5, 35), (5 + 140, 35 + 35), (0, 0, 0), -1)
            cv2.putText(
                frame,
                f"{_class}",
                (15, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )

        if _label_in_collection(_class, ctx.zones_names):
            draw.draw_boxes(
                frame,
                bbox,
                identities=[_class],
                draw_track=False,
                points=ctx.visualizer.points,
            )

    if ctx.render_visuals:
        draw.draw_keypoint_connections(
            frame, parts_locations, ctx.keypoints_connection_rules
        )
        cv2.putText(
            frame,
            f"Timestamp: {frame_timestamp:.3f}",
            (25, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

    return frame


def tracks2nix(
    video_file=None,
    tracking_results="tracking.csv",
    out_nix_csv_file="my_glitter_format.csv",
    zone_info="zone_info.json",
    overlay_mask=True,
    score_threshold=None,
    motion_threshold=None,
    deep=False,
    pretrained_model=None,
    subject_names=None,
    behavior_names=None,
    overlap_threshold=DEFAULT_OVERLAP_THRESHOLD,
    *,
    out_video_file=None,
    write_video: bool = True,
    show_window: bool = False,
    swap_left_right: bool = True,
    pixels_per_meter: float | int = 0,
    device: Optional[str] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> GlitterExportResult:
    """Convert Annolid tracking results and video into Glitter2 NIX CSV and tracked video.

    Args:
        video_file: Source video file path.
        tracking_results: Tracking results CSV file path.
        out_nix_csv_file: Destination path for the Glitter2 NIX CSV.
        zone_info: Optional LabelMe zone JSON file path or polygon coordinate string.
        overlay_mask: Whether to overlay segmentation masks on the tracked video.
        score_threshold: Confidence threshold in [0.0, 1.0] (default 0.15).
        motion_threshold: Dense optical-flow motion threshold for freezing analysis.
        deep: Whether to run deep deformation optical flow when a model is available.
        pretrained_model: Optional pretrained motion model checkpoint path.
        subject_names: Comma-separated string or iterable of subject instance labels.
        behavior_names: Comma-separated string or iterable of behavior event labels.
        overlap_threshold: Mask IoU threshold for animal-in-zone detection.
        out_video_file: Optional destination path for the annotated video.
        write_video: When False, skip writing the annotated ``*_tracked.mp4`` video.
        show_window: When True, display a live OpenCV preview window (main thread only).
        swap_left_right: Whether to auto-swap ``Left``/``Right`` labels across ``width / 2``.
        progress_callback: Optional ``(done, total, message)`` callback.
        cancel_check: Optional callable returning True to abort cleanly.

    Returns:
        GlitterExportResult describing generated paths, frame counts, and warnings.
    """
    if not video_file:
        raise ValueError("video_file is required.")
    video_path = Path(video_file)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    if not tracking_results:
        raise ValueError("tracking_results CSV path is required.")
    tracking_path = Path(tracking_results)
    if not tracking_path.is_file():
        raise FileNotFoundError(f"Tracking results CSV file not found: {tracking_path}")

    resolved_score_threshold = (
        DEFAULT_SCORE_THRESHOLD if score_threshold is None else float(score_threshold)
    )
    resolved_motion_threshold = (
        float(motion_threshold) if motion_threshold is not None else 0.0
    )
    resolved_overlap_threshold = float(overlap_threshold)

    result = GlitterExportResult()
    logger.info(
        "Exporting Glitter2 NIX CSV (score_threshold=%.3f, motion_threshold=%.3f)",
        resolved_score_threshold,
        resolved_motion_threshold,
    )

    (
        keypoints_connection_rules,
        animal_names,
        behaviors,
        zones_names,
        body_parts,
    ) = _resolve_label_groups(subject_names, behavior_names)

    configured_animals = list(animal_names)
    subject_animal_name = (
        configured_animals[0] if len(configured_animals) > 0 else "subject_vole"
    )
    left_interact_object = (
        configured_animals[1] if len(configured_animals) > 1 else "left_vole"
    )
    right_interact_object = (
        configured_animals[2] if len(configured_animals) > 2 else "right_vole"
    )

    df_motion = None
    if resolved_motion_threshold > 0.0:
        from annolid.postprocessing.freezing_analyzer import FreezingAnalyzer

        fa = FreezingAnalyzer(
            str(video_path),
            str(tracking_path),
            motion_threshold=resolved_motion_threshold,
        )
        use_deep = bool(deep) or (
            pretrained_model is not None and Path(pretrained_model).is_file()
        )
        df_motion = fa.run(
            deep=use_deep,
            pretrained_model=pretrained_model,
            show_window=show_window,
            device=device,
            write_video=write_video,
            progress_callback=progress_callback,
            cancel_check=cancel_check,
        )
        result.motion_csv_path = fa.last_motion_csv_path
        result.warnings.extend(fa.warnings)
        if cancel_check is not None and cancel_check():
            result.cancelled = True
            return result

    df = pd.read_csv(tracking_path).drop(columns=["Unnamed: 0"], errors="ignore")

    zone_json_path, zone_polygon_str, zone_warning = _resolve_zone_info(zone_info)
    if zone_warning:
        logger.warning(zone_warning)
        result.warnings.append(zone_warning)

    zones: Optional[list[dict[str, Any]]] = None
    if zone_json_path is not None:
        try:
            zone_payload = json.loads(zone_json_path.read_text(encoding="utf-8"))
            raw_shapes = (
                zone_payload.get("shapes") if isinstance(zone_payload, dict) else None
            )
            if isinstance(raw_shapes, list):
                zones = raw_shapes
        except Exception as exc:
            warning = f"Failed to parse zone JSON {zone_json_path}: {exc}"
            logger.warning(warning)
            result.warnings.append(warning)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to open video file: {video_path}")

    visualizer: Optional[TrackingVisualizer] = None
    temp_out_video_path: Optional[Path] = None
    resolved_out_video_path: Optional[Path] = None
    source_sample_aspect_ratio: Optional[str] = None
    cancelled = False

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        target_fps = (
            raw_fps
            if math.isfinite(raw_fps) and raw_fps > 0.0
            else DEFAULT_FALLBACK_FPS
        )
        num_frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        result.total_frames = num_frames

        if width <= 0 or height <= 0:
            raise RuntimeError(
                f"Invalid video dimensions ({width}x{height}) for {video_path}"
            )

        if swap_left_right and not df.empty and "instance_name" in df.columns:
            df = df.copy()
            df["instance_name"] = df.apply(
                lambda row: TracksResults.switch_left_right(row, width), axis=1
            )

        if not df.empty and "instance_name" in df.columns:
            for raw_name in df["instance_name"].dropna().unique():
                inst_name = _safe_label_str(raw_name)
                if inst_name is None:
                    continue
                if (
                    not _label_in_collection(inst_name, animal_names)
                    and not _label_in_collection(inst_name, behaviors)
                    and not _label_in_collection(inst_name, zones_names)
                ):
                    animal_names = _extend_unique(animal_names, [inst_name])

        analyzer = BehaviorAnalyzer(
            df,
            df_motion,
            subject_animal_name,
            left_interact_object,
            right_interact_object,
        )

        exporter_zone_arg: str | Path | None = (
            zone_polygon_str if zone_polygon_str is not None else zone_json_path
        )
        exporter = GlitterNixExporter(
            str(video_path),
            width,
            height,
            exporter_zone_arg,
            df,
            pixels_per_meter=pixels_per_meter,
        )
        compiled_zones, right_zone_box = _compile_zone_masks(zones, height, width)
        for zone in compiled_zones:
            exporter.add_zone_polygon(zone.label, zone.flat_points, height=height)

        render_visuals = bool(write_video or show_window)
        if write_video:
            resolved_out_video_path = (
                Path(out_video_file)
                if out_video_file is not None
                else _default_tracked_video_path(video_path)
            )
            resolved_out_video_path.parent.mkdir(parents=True, exist_ok=True)
            temp_out_video_path = resolved_out_video_path.with_name(
                f"{resolved_out_video_path.stem}_opencv_tmp{resolved_out_video_path.suffix or '.mp4'}"
            )
            source_sample_aspect_ratio = _probe_sample_aspect_ratio(str(video_path))
            visualizer = TrackingVisualizer(
                temp_out_video_path, target_fps, width, height
            )
        elif show_window:
            source_sample_aspect_ratio = _probe_sample_aspect_ratio(str(video_path))
            visualizer = TrackingVisualizer(None, target_fps, width, height)

        frame_ctx = _FrameExportContext(
            width=width,
            height=height,
            score_threshold=resolved_score_threshold,
            overlap_threshold=resolved_overlap_threshold,
            overlay_mask=bool(overlay_mask),
            render_visuals=render_visuals,
            subject_animal_name=subject_animal_name,
            left_interact_object=left_interact_object,
            right_interact_object=right_interact_object,
            animal_names=animal_names,
            configured_animals=configured_animals,
            behaviors=behaviors,
            zones_names=zones_names,
            body_parts=body_parts,
            keypoints_connection_rules=keypoints_connection_rules,
            compiled_zones=compiled_zones,
            right_zone_box=right_zone_box,
            analyzer=analyzer,
            exporter=exporter,
            visualizer=visualizer,
        )
        last_timestamp: Optional[float] = None

        for frame_number, frame in _iter_video_frames(cap, num_frames):
            if cancel_check is not None and cancel_check():
                cancelled = True
                break

            frame_timestamp = _compute_frame_timestamp(
                cap, frame_number, target_fps, last_timestamp
            )
            last_timestamp = frame_timestamp

            frame = _process_video_frame(
                frame, frame_number, frame_timestamp, frame_ctx
            )

            if render_visuals:
                if show_window:
                    display_frame = _apply_sample_aspect_ratio_to_frame(
                        frame, source_sample_aspect_ratio
                    )
                    cv2.imshow("Frame", display_frame)
                if write_video and visualizer is not None:
                    visualizer.write_frame(frame)
                if show_window:
                    key = cv2.waitKey(1)
                    if key == 27:
                        break

            result.frames_processed += 1
            if progress_callback is not None:
                progress_callback(
                    result.frames_processed,
                    num_frames,
                    f"Exporting frame {result.frames_processed}/{num_frames or '?'}",
                )
    except Exception:
        if visualizer is not None:
            visualizer.release(destroy_windows=show_window)
            visualizer = None
        if temp_out_video_path is not None:
            temp_out_video_path.unlink(missing_ok=True)
        raise
    finally:
        if visualizer is not None:
            visualizer.release(destroy_windows=show_window)
        cap.release()

    if cancelled:
        if temp_out_video_path is not None:
            temp_out_video_path.unlink(missing_ok=True)
        result.cancelled = True
        return result

    if (
        write_video
        and temp_out_video_path is not None
        and resolved_out_video_path is not None
    ):
        result.tracked_video_path = _finalize_tracked_video(
            temp_out_video_path,
            resolved_out_video_path,
            source_sample_aspect_ratio,
        )

    result.nix_csv_path = exporter.export(out_nix_csv_file)
    return result


__all__ = [
    "BehaviorAnalyzer",
    "CompiledZone",
    "GlitterExportResult",
    "GlitterNixExporter",
    "TrackingVisualizer",
    "tracks2nix",
    "validate_nix_csv",
]
