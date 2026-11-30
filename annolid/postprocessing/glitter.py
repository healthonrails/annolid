from __future__ import annotations

import ast
from collections import deque
import csv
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
_DEFAULT_INTERACT_OBJECT_NAMES = frozenset({"leftteaball", "rightteaball"})
_GLITTER_FIRST_COLUMNS = ("metadata", "value", "timestamps")


def _sanitize_nix_channel_name(name: str) -> str:
    """Sanitize a label into a valid Glitter2 NIX CSV channel name (no colons)."""
    cleaned = str(name).strip().replace(":", "_")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned or "unnamed"


def _passes_score_threshold(score: float, threshold: float) -> bool:
    """Return True when a finite score meets threshold or score is unspecified/NaN."""
    return (not math.isfinite(score)) or (score >= threshold)


def _load_default_keypoint_names() -> set[str]:
    """Load optional KEYPOINTS entries from keypoints.yaml without altering draw.py API."""
    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "keypoints.yaml"
    if not cfg_path.is_file():
        return set()
    try:
        from annolid.utils.config import get_config

        loaded = get_config(str(cfg_path))
        if isinstance(loaded, dict):
            return set(_normalize_label_names(loaded.get("KEYPOINTS", [])))
    except Exception:
        logger.debug("Failed reading KEYPOINTS from %s", cfg_path, exc_info=True)
    return set()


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
        ppm_val = _safe_float(pixels_per_meter)
        if ppm_val is None:
            ppm_clean: float | int = 0
        elif ppm_val.is_integer():
            ppm_clean = int(ppm_val)
        else:
            ppm_clean = ppm_val
        self.metadata_dict = {
            "filename": str(video_file),
            "pixels_per_meter": ppm_clean,
            "video_width": f"{width}",
            "video_height": f"{height}",
            "saw_all_timestamps": "TRUE",
        }
        self.zone_dict: dict[str, list[Any]] = {}
        self.zone_background_dict: Optional[dict[str, list[Any]]] = None
        self.zone_info = zone_info
        self.timestamps: dict[float, dict[str, Any]] = {}
        self._frame_numbers: dict[float, int] = {}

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
                        safe_zone = _sanitize_nix_channel_name(inst_name)
                        self.zone_dict[f"zone:{safe_zone}:property"] = [
                            "type",
                            "center",
                            "radius",
                        ]
                        self.zone_dict[f"zone:{safe_zone}:value"] = [
                            "circle",
                            "0, 0",
                            0,
                        ]

    def init_frame(self, frame_timestamp: float, frame_number: int = 0) -> None:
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
        self._frame_numbers[frame_timestamp] = int(frame_number)

    def record_event(
        self, frame_timestamp: float, event_key: str, value: Any = 1
    ) -> None:
        raw_key = str(event_key).strip()
        if raw_key.startswith("event:"):
            channel = _sanitize_nix_channel_name(raw_key[len("event:") :])
        else:
            channel = _sanitize_nix_channel_name(raw_key)
        self.timestamps.setdefault(frame_timestamp, {})[f"event:{channel}"] = value

    def record_position(
        self, frame_timestamp: float, pos_type: str, x: int | float, y: int | float
    ) -> None:
        channel = _sanitize_nix_channel_name(pos_type)
        row = self.timestamps.setdefault(frame_timestamp, {})
        row[f"pos:{channel}:x"] = x
        row[f"pos:{channel}:y"] = y

    def update_zone_object(self, obj_class: str, cx: int, cy: int, radius: int) -> None:
        """Record a circular object zone.

        Upstream Glitter2 ``_parse_zone`` flips ``center[1] = height - center[1]``
        during CSV import, so top-left image ``(cx, cy)`` aligns with Glitter2's
        bottom-left ``pos`` channels after import.
        """
        safe_zone = _sanitize_nix_channel_name(obj_class)
        self.zone_dict[f"zone:{safe_zone}:property"] = [
            "type",
            "center",
            "radius",
        ]
        self.zone_dict[f"zone:{safe_zone}:value"] = [
            "circle",
            f"{int(cx)}, {int(cy)}",
            max(0, int(radius)),
        ]

    def add_zone_polygon(
        self,
        zone_label: str,
        flat_points: Sequence[float],
        *,
        height: Optional[int] = None,
        zone_y_origin: str = "top_left",
    ) -> None:
        """Record a static polygon zone for Glitter2 CSV export.

        ``zone_y_origin="top_left"`` (default) keeps image coordinates consistent
        with Glitter2's ``_parse_zone`` convention; ``"bottom_left"`` flips Y to
        ``height - y``.
        """
        if zone_y_origin not in {"top_left", "bottom_left"}:
            raise ValueError(
                f"Invalid zone_y_origin {zone_y_origin!r}; expected 'top_left' or 'bottom_left'"
            )
        if len(flat_points) < 6 or len(flat_points) % 2 != 0:
            return
        frame_h = self.height if height is None else int(height)
        glitter_coords: list[str] = []
        for idx in range(0, len(flat_points), 2):
            x_val = float(flat_points[idx])
            y_raw = float(flat_points[idx + 1])
            y_val = float(frame_h) - y_raw if zone_y_origin == "bottom_left" else y_raw
            glitter_coords.append(f"{x_val:g}")
            glitter_coords.append(f"{y_val:g}")
        safe_zone = _sanitize_nix_channel_name(zone_label)
        self.zone_dict[f"zone:{safe_zone}:property"] = ["type", "points"]
        self.zone_dict[f"zone:{safe_zone}:value"] = [
            "polygon",
            ", ".join(glitter_coords),
        ]

    def build_dataframe(self) -> pd.DataFrame:
        df_meta = pd.DataFrame.from_dict(self.metadata_dict, orient="index")
        df_meta.reset_index(inplace=True)
        df_meta.columns = ["metadata", "value"]

        if self.timestamps:
            raw_res = pd.DataFrame.from_dict(self.timestamps, orient="index")
            raw_res.index.rename("timestamps", inplace=True)
            raw_res.reset_index(inplace=True)

            event_cols: list[str] = []
            pos_order: list[str] = []
            pos_seen: set[str] = set()
            for col in raw_res.columns:
                if col == "timestamps":
                    continue
                if col.startswith("event:"):
                    event_cols.append(col)
                elif col.startswith("pos:"):
                    parts = col.split(":")
                    if len(parts) == 3 and parts[2] in {"x", "y"} and parts[1]:
                        if parts[1] not in pos_seen:
                            pos_seen.add(parts[1])
                            pos_order.append(parts[1])

            ordered_data: dict[str, Any] = {"timestamps": raw_res["timestamps"]}
            for col in event_cols:
                ordered_data[col] = (
                    pd.to_numeric(raw_res[col], errors="coerce")
                    .fillna(0)
                    .astype("Int64")
                )
            for pos_name in pos_order:
                for axis in ("x", "y"):
                    col = f"pos:{pos_name}:{axis}"
                    if col in raw_res.columns:
                        numeric = pd.to_numeric(raw_res[col], errors="coerce")
                        numeric = numeric.where(np.isfinite(numeric), -1).fillna(-1)
                    else:
                        numeric = pd.Series(
                            [-1] * len(raw_res), index=raw_res.index, dtype="float64"
                        )
                    if (numeric % 1 == 0).all():
                        ordered_data[col] = numeric.astype("Int64")
                    else:
                        ordered_data[col] = numeric

            df_res = pd.DataFrame(ordered_data)
        else:
            df_res = pd.DataFrame(columns=["timestamps"])

        frames = [df_meta, df_res]
        emitted_zones: set[str] = set()
        if self.zone_background_dict is not None:
            frames.append(pd.DataFrame.from_dict(self.zone_background_dict))
            emitted_zones.add("background")
        if self.zone_dict:
            zone_names: list[str] = []
            for col in self.zone_dict:
                if not col.startswith("zone:"):
                    continue
                parts = col.split(":")
                if len(parts) == 3 and parts[2] in {"property", "value"} and parts[1]:
                    if parts[1] not in emitted_zones and parts[1] not in zone_names:
                        zone_names.append(parts[1])
            for zone_name in zone_names:
                prop_col = f"zone:{zone_name}:property"
                val_col = f"zone:{zone_name}:value"
                if prop_col in self.zone_dict and val_col in self.zone_dict:
                    frames.append(pd.DataFrame({prop_col: self.zone_dict[prop_col]}))
                    frames.append(pd.DataFrame({val_col: self.zone_dict[val_col]}))
                    emitted_zones.add(zone_name)

        return pd.concat(frames, axis=1)

    def export(self, out_nix_csv_file: str | Path) -> Path:
        df_res = self.build_dataframe()
        return _atomic_write_dataframe_csv(df_res, out_nix_csv_file)


def _parse_glitter_csv_columns(
    rows: list[list[str]],
) -> tuple[list[str], list[list[str]]]:
    """Parse CSV rows using Glitter2's contiguous-column contract."""
    if not rows:
        raise ValueError("NIX CSV file is empty")
    header = rows[0]
    done = [False] * len(header)
    data: list[list[str]] = [[] for _ in header]

    for row in rows[1:]:
        for col_idx in range(len(header)):
            value = row[col_idx] if col_idx < len(row) else ""
            col_name = header[col_idx]
            if done[col_idx]:
                if value != "":
                    if col_name.startswith("event:"):
                        raise ValueError(
                            f"Event column {col_name!r} contains NaN on frame rows "
                            f"(value {value!r} appears after an empty cell)"
                        )
                    if col_name.startswith("pos:"):
                        raise ValueError(
                            f"Position column {col_name!r} contains NaN on frame rows "
                            f"(value {value!r} appears after an empty cell)"
                        )
                    raise ValueError(
                        f"Column {col_name!r} contains value {value!r} after an empty cell"
                    )
                continue
            if value == "":
                done[col_idx] = True
                continue
            data[col_idx].append(value)

    return header, data


def validate_nix_csv(csv_path: str | Path) -> dict[str, Any]:
    """Parse and strictly validate an exported Glitter2 NIX CSV file.

    Enforces the exact Glitter2 ``glitter2.storage.imports.csv.read_csv``
    contract (first three column order, contiguous columns with no mid-column
    gaps, no unrecognized columns such as ``frame_number``, strictly adjacent
    paired ``pos:*:x``/``pos:*:y`` and ``zone:*:property``/``zone:*:value``
    columns, matching timestamp lengths, and integer ``0``/``1`` event values).

    Returns a structured summary dict containing parsed metadata, timestamps,
    event names, position channel names, and zones. Raises ``ValueError`` if
    any Glitter2 NIX CSV contract invariant is violated.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"NIX CSV file not found: {path}")

    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))

    header, data = _parse_glitter_csv_columns(rows)

    for required_col in _GLITTER_FIRST_COLUMNS:
        if required_col not in header:
            raise ValueError(f"Missing required NIX CSV column: {required_col!r}")
    if tuple(header[:3]) != _GLITTER_FIRST_COLUMNS:
        raise ValueError(
            f"Expected the first three columns to be {list(_GLITTER_FIRST_COLUMNS)!r}, "
            f"got {header[:3]!r}"
        )

    if len(data[0]) != len(data[1]):
        raise ValueError(
            f"Metadata key/value length mismatch: {len(data[0])} vs {len(data[1])}"
        )

    metadata: dict[str, Any] = {}
    for raw_key, raw_val in zip(data[0], data[1]):
        key = str(raw_key).strip()
        if key:
            metadata[key] = raw_val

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

    if _safe_float(metadata["pixels_per_meter"]) is None:
        raise ValueError(
            f"Invalid pixels_per_meter in NIX metadata: {metadata['pixels_per_meter']!r}"
        )

    timestamps: list[float] = []
    for raw_ts in data[2]:
        val = _safe_float(raw_ts)
        if val is None or val < 0.0:
            raise ValueError(f"Invalid timestamp in NIX CSV: {raw_ts!r}")
        if timestamps and val <= timestamps[-1]:
            raise ValueError(
                f"Non-monotonic timestamps in NIX CSV: {val} <= {timestamps[-1]}"
            )
        timestamps.append(val)

    num_timestamps = len(timestamps)
    event_cols: list[str] = []
    event_raw_series: list[tuple[str, list[str]]] = []
    pos_names: list[str] = []
    pos_seen: set[str] = set()
    zones: dict[str, dict[str, Any]] = {}

    idx = 3
    while idx < len(header):
        col = header[idx]
        if not col:
            if data[idx]:
                raise ValueError(
                    f"Non-empty data found under blank header at column {idx}"
                )
            idx += 1
            continue

        if col.startswith("event:"):
            event_name = col[len("event:") :]
            if not event_name.strip():
                raise ValueError(f"Malformed event column name: {col!r}")
            col_vals = data[idx]
            if len(col_vals) != num_timestamps:
                raise ValueError(
                    f"Event column {col!r} contains NaN on frame rows "
                    f"(expected {num_timestamps} values, got {len(col_vals)})"
                )
            for raw_val in col_vals:
                num = _safe_float(raw_val)
                if num not in {0.0, 1.0}:
                    raise ValueError(
                        f"Event column {col!r} contains non-binary value {raw_val!r}"
                    )
            event_cols.append(col)
            event_raw_series.append((col, col_vals))
            idx += 1
            continue

        if col.startswith("pos:"):
            parts = col.split(":")
            if len(parts) != 3 or parts[2] != "x" or not parts[1]:
                raise ValueError(f"Malformed position column name: {col!r}")
            pos_name = parts[1]
            expected_y = f"pos:{pos_name}:y"
            if idx + 1 >= len(header) or header[idx + 1] != expected_y:
                raise ValueError(
                    f"Unpaired or misordered position columns: expected {col!r} "
                    f"immediately followed by {expected_y!r}"
                )
            x_vals = data[idx]
            y_vals = data[idx + 1]
            if len(x_vals) != num_timestamps:
                raise ValueError(
                    f"Position column {col!r} contains NaN on frame rows "
                    f"(expected {num_timestamps} values, got {len(x_vals)})"
                )
            if len(y_vals) != num_timestamps:
                raise ValueError(
                    f"Position column {expected_y!r} contains NaN on frame rows "
                    f"(expected {num_timestamps} values, got {len(y_vals)})"
                )
            for raw_val in x_vals:
                if _safe_float(raw_val) is None:
                    raise ValueError(
                        f"Position column {col!r} contains non-numeric value {raw_val!r}"
                    )
            for raw_val in y_vals:
                if _safe_float(raw_val) is None:
                    raise ValueError(
                        f"Position column {expected_y!r} contains non-numeric value {raw_val!r}"
                    )
            if pos_name not in pos_seen:
                pos_seen.add(pos_name)
                pos_names.append(pos_name)
            idx += 2
            continue

        if col.startswith("zone:"):
            parts = col.split(":")
            if len(parts) != 3 or parts[2] != "property" or not parts[1]:
                raise ValueError(f"Malformed zone column name: {col!r}")
            zone_name = parts[1]
            expected_val_col = f"zone:{zone_name}:value"
            if idx + 1 >= len(header) or header[idx + 1] != expected_val_col:
                raise ValueError(
                    f"Unpaired or misordered zone columns: expected {col!r} "
                    f"immediately followed by {expected_val_col!r}"
                )
            props = data[idx]
            vals = data[idx + 1]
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
                raise ValueError(
                    f"Zone {zone_name!r} has unsupported type {zone_type!r}"
                )
            zones[zone_name] = zone_map
            idx += 2
            continue

        raise ValueError(f"Unrecognized column type with name {col!r}")

    # Glitter2 parses event columns with np.array(col, dtype=np.uint8), which
    # rejects float strings like "0.0" or "1.0".
    for col, col_vals in event_raw_series:
        for raw_val in col_vals:
            try:
                int_val = int(raw_val.strip())
            except ValueError as exc:
                raise ValueError(
                    f"Event column {col!r} must contain integer 0/1 values for Glitter2 uint8 import, got {raw_val!r}"
                ) from exc
            if int_val not in {0, 1}:
                raise ValueError(
                    f"Event column {col!r} contains non-binary value {raw_val!r}"
                )

    return {
        "metadata": metadata,
        "timestamps": timestamps,
        "events": event_cols,
        "positions": sorted(pos_names),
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
    explicit_subjects: list[str]
    behaviors: list[str]
    zones_names: list[str]
    body_parts: set[str]
    pure_keypoints: set[str]
    primary_subject_label: Optional[str]
    multi_track_classes: set[str]
    primary_track_id_by_class: dict[str, int]
    keypoints_connection_rules: list[tuple[str, str, tuple[int, int, int]]]
    compiled_zones: list[CompiledZone]
    right_zone_box: Optional[list[float]]
    analyzer: BehaviorAnalyzer
    exporter: GlitterNixExporter
    visualizer: Optional[TrackingVisualizer]
    zone_y_origin: str = "top_left"
    swap_left_right: bool = True
    counters: dict[str, int] = field(
        default_factory=lambda: {
            "grooming": 0,
            "rearing": 0,
            "object_investigation": 0,
            "left_interact": 0,
            "right_interact": 0,
        }
    )


def _is_tracked_subject_label(
    label: str,
    *,
    explicit_subjects: Sequence[str],
    behaviors: Sequence[str],
    zones_names: Sequence[str],
    pure_keypoints: set[str],
) -> bool:
    """Return True when ``label`` represents a tracked animal/subject rather than a behavior, zone, static object, or pure keypoint."""
    normalized = _normalize_interaction_class(label)
    if _label_in_collection(label, explicit_subjects) or _label_in_collection(
        normalized, explicit_subjects
    ):
        return True

    lowered = normalized.lower()
    if (
        lowered in {"grooming", "object_investigation", "leftinteract", "rightinteract"}
        or "rearing" in lowered
        or _label_in_collection(normalized, behaviors)
        or _label_in_collection(label, behaviors)
    ):
        return False
    if (
        _label_in_collection(normalized, zones_names)
        or _label_in_collection(label, zones_names)
        or "zone" in lowered
    ):
        return False
    if ("object" in lowered and lowered != "object_investigation") or (
        lowered in _DEFAULT_INTERACT_OBJECT_NAMES
    ):
        return False
    if lowered == "nose" or "nose" in lowered:
        return False
    if _label_in_collection(normalized, pure_keypoints) or _label_in_collection(
        label, pure_keypoints
    ):
        return False
    return True


def _analyze_tracked_subjects(
    df: pd.DataFrame,
    *,
    explicit_subjects: Sequence[str],
    default_animal_names: Sequence[str],
    behaviors: Sequence[str],
    zones_names: Sequence[str],
    pure_keypoints: set[str],
    score_threshold: float,
) -> tuple[Optional[str], set[str], dict[str, int]]:
    """Inspect tracking rows to identify primary subject and multi-instance-per-frame classes."""
    observed_subjects: list[str] = []
    seen_subjects_lower: set[str] = set()
    frame_class_tids: dict[tuple[int, str], set[int]] = {}
    all_tids_by_class: dict[str, set[int]] = {}

    if (
        isinstance(df, pd.DataFrame)
        and not df.empty
        and "instance_name" in df.columns
        and "frame_number" in df.columns
    ):
        for record in df.to_dict(orient="records"):
            frame_idx = _safe_int(_unwrap_scalar(record.get("frame_number")))
            if frame_idx is None:
                continue
            raw_label = _safe_label_str(_unwrap_scalar(record.get("instance_name")))
            if raw_label is None:
                continue
            if "class_score" in record:
                parsed_score = _safe_float(_unwrap_scalar(record.get("class_score")))
                score = parsed_score if parsed_score is not None else float("nan")
            else:
                score = 1.0
            if not _passes_score_threshold(score, score_threshold):
                continue

            x1 = _safe_float(_unwrap_scalar(record.get("x1")))
            y1 = _safe_float(_unwrap_scalar(record.get("y1")))
            x2 = _safe_float(_unwrap_scalar(record.get("x2")))
            y2 = _safe_float(_unwrap_scalar(record.get("y2")))
            raw_cx = _safe_float(_unwrap_scalar(record.get("cx")))
            raw_cy = _safe_float(_unwrap_scalar(record.get("cy")))
            has_bbox = all(v is not None for v in (x1, y1, x2, y2))
            has_center = has_bbox or (raw_cx is not None and raw_cy is not None)
            if not has_center:
                continue

            norm_label = _normalize_interaction_class(raw_label)
            if not _is_tracked_subject_label(
                norm_label,
                explicit_subjects=explicit_subjects,
                behaviors=behaviors,
                zones_names=zones_names,
                pure_keypoints=pure_keypoints,
            ):
                continue

            key = norm_label.lower()
            if key not in seen_subjects_lower:
                seen_subjects_lower.add(key)
                observed_subjects.append(norm_label)

            tid_int = _safe_int(_unwrap_scalar(record.get("tracking_id")))
            if tid_int is not None and tid_int >= 0:
                frame_class_tids.setdefault((frame_idx, key), set()).add(tid_int)
                all_tids_by_class.setdefault(key, set()).add(tid_int)

    multi_track_classes: set[str] = {
        cls_key for (_, cls_key), tids in frame_class_tids.items() if len(tids) >= 2
    }
    primary_track_id_by_class: dict[str, int] = {
        cls_key: min(all_tids_by_class[cls_key])
        for cls_key in multi_track_classes
        if all_tids_by_class.get(cls_key)
    }

    primary_subject_label: Optional[str] = None
    if explicit_subjects:
        for candidate in explicit_subjects:
            if candidate.lower() in seen_subjects_lower:
                primary_subject_label = candidate
                break
        if primary_subject_label is None:
            primary_subject_label = explicit_subjects[0]
    elif "centroid" in seen_subjects_lower:
        primary_subject_label = "centroid"
    else:
        for candidate in default_animal_names:
            cand_lower = candidate.lower()
            if cand_lower in _DEFAULT_INTERACT_OBJECT_NAMES:
                continue
            if cand_lower in seen_subjects_lower:
                primary_subject_label = candidate
                break
        if primary_subject_label is None:
            for obs in observed_subjects:
                obs_lower = obs.lower()
                if any(tok in obs_lower for tok in ("mouse", "mice", "vole")):
                    primary_subject_label = obs
                    break
        if primary_subject_label is None and observed_subjects:
            primary_subject_label = observed_subjects[0]

    return primary_subject_label, multi_track_classes, primary_track_id_by_class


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
    best_pos_scores: dict[str, float] = {}

    def _record_best_position(channel: str, x: int, y: int, rank: float) -> None:
        prev = best_pos_scores.get(channel)
        if prev is None or rank > prev:
            best_pos_scores[channel] = rank
            ctx.exporter.record_position(frame_timestamp, channel, x, y)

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
        passes_score = _passes_score_threshold(score, ctx.score_threshold)
        rank_score = score if math.isfinite(score) else 1.0

        x1 = _safe_float(_unwrap_scalar(bf.get("x1")))
        y1 = _safe_float(_unwrap_scalar(bf.get("y1")))
        x2 = _safe_float(_unwrap_scalar(bf.get("x2")))
        y2 = _safe_float(_unwrap_scalar(bf.get("y2")))
        has_bbox = all(v is not None for v in (x1, y1, x2, y2))

        raw_cx = _safe_float(_unwrap_scalar(bf.get("cx")))
        raw_cy = _safe_float(_unwrap_scalar(bf.get("cy")))
        has_center = has_bbox or (raw_cx is not None and raw_cy is not None)

        tid_int = _safe_int(bf.get("tracking_id"))
        tracking_id: int | str = tid_int if tid_int is not None else ""

        parsed_mask = _parse_rle_mask(bf.get("segmentation"))
        bbox = [[x1, y1, x2, y2]] if has_bbox else None

        cx: Optional[int] = None
        cy: Optional[int] = None
        cy_glitter: Optional[int] = None
        if has_center:
            if raw_cx is not None:
                cx = int(raw_cx)
            else:
                assert x1 is not None and x2 is not None
                cx = int((x1 + x2) / 2.0)
            if raw_cy is not None:
                cy = int(raw_cy)
                cy_glitter = int(ctx.height - raw_cy)
            else:
                assert y1 is not None and y2 is not None
                cy = int((y1 + y2) / 2.0)
                cy_glitter = int(((ctx.height - y1) + (ctx.height - y2)) / 2.0)

        norm_class = _normalize_interaction_class(_class)
        is_subject_label = _is_tracked_subject_label(
            norm_class,
            explicit_subjects=ctx.explicit_subjects,
            behaviors=ctx.behaviors,
            zones_names=ctx.zones_names,
            pure_keypoints=ctx.pure_keypoints,
        )
        zone_subject_name = _class
        if (
            is_subject_label
            and norm_class.lower() in ctx.multi_track_classes
            and tid_int is not None
            and tid_int >= 0
        ):
            zone_subject_name = f"{_class}_{tid_int}"

        if (
            not _label_in_collection(_class, ctx.zones_names)
            and passes_score
            and _label_in_collection(_class, ctx.animal_names)
        ):
            if parsed_mask is not None:
                for zone in ctx.compiled_zones:
                    if ctx.analyzer.animal_in_zone(
                        parsed_mask, zone.rle, ctx.overlap_threshold
                    ):
                        event = f"{zone_subject_name}_in_{zone.label}"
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
            elif (
                is_subject_label
                and cx is not None
                and cy is not None
                and ctx.compiled_zones
            ):
                for zone in ctx.compiled_zones:
                    mask_h, mask_w = zone.binary_mask.shape[:2]
                    if (
                        0 <= cy < mask_h
                        and 0 <= cx < mask_w
                        and zone.binary_mask[cy, cx] > 0
                    ):
                        event = f"{zone_subject_name}_in_{zone.label}"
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

        _class = norm_class

        is_draw = True
        if (
            _class == "RightInteract"
            and ctx.right_zone_box is not None
            and x1 is not None
            and x1 < ctx.right_zone_box[0]
        ):
            is_draw = False

        if not has_center or _frame_num != frame_number:
            continue

        assert cx is not None and cy is not None and cy_glitter is not None
        _, color = draw.get_label_color(_class)

        is_keypoint_in_mask = ctx.analyzer.keypoint_in_body_mask(
            _frame_num, _class, ctx.subject_animal_name
        )
        if is_keypoint_in_mask:
            parts_locations[_class] = (cx, cy, color)

        class_lower = _class.lower()
        interaction_active = False
        is_explicit_subject = _label_in_collection(_class, ctx.explicit_subjects)

        def _record_subject_position() -> None:
            if class_lower in {"centroid", "animal_center"}:
                _record_best_position("animal_center", cx, cy_glitter, rank_score)
                return
            if (
                class_lower in ctx.multi_track_classes
                and tid_int is not None
                and tid_int >= 0
            ):
                pos_channel = _sanitize_nix_channel_name(f"{_class}_{tid_int}")
                is_primary_track = (
                    ctx.primary_track_id_by_class.get(class_lower) == tid_int
                )
            else:
                pos_channel = _sanitize_nix_channel_name(_class)
                is_primary_track = True
            _record_best_position(pos_channel, cx, cy_glitter, rank_score)
            if (
                ctx.primary_subject_label is not None
                and class_lower == ctx.primary_subject_label.lower()
                and is_primary_track
            ):
                _record_best_position("animal_center", cx, cy_glitter, rank_score)

        if passes_score:
            if is_explicit_subject:
                _record_subject_position()
            elif class_lower == "grooming":
                ctx.exporter.record_event(frame_timestamp, "event:Grooming", 1)
                _record_best_position("animal_", cx, cy_glitter, rank_score)
                ctx.counters["grooming"] += 1
            elif "rearing" in class_lower:
                ctx.exporter.record_event(frame_timestamp, "event:Rearing", 1)
                _record_best_position("animal_", cx, cy_glitter, rank_score)
                ctx.counters["rearing"] += 1
            elif class_lower == "object_investigation":
                ctx.exporter.record_event(
                    frame_timestamp, "event:Object_investigation", 1
                )
                _record_best_position("animal_", cx, cy_glitter, rank_score)
                ctx.counters["object_investigation"] += 1
            elif _class == "LeftInteract" and left_interact > 0.0:
                interaction_active = True
                _record_best_position("interact_center", cx, cy_glitter, rank_score)
                if ctx.swap_left_right and cx > ctx.width / 2.0:
                    ctx.exporter.record_event(frame_timestamp, "event:RightInteract", 1)
                    ctx.counters["right_interact"] += 1
                    _class = "RightInteract"
                else:
                    ctx.exporter.record_event(frame_timestamp, "event:LeftInteract", 1)
                    ctx.counters["left_interact"] += 1
            elif is_draw and _class == "RightInteract" and right_interact > 0.0:
                interaction_active = True
                ctx.exporter.record_event(frame_timestamp, "event:RightInteract", 1)
                _record_best_position("interact_center", cx, cy_glitter, rank_score)
                ctx.counters["right_interact"] += 1
            elif _label_in_collection(_class, ctx.behaviors):
                if _class not in {"LeftInteract", "RightInteract"}:
                    ctx.exporter.record_event(frame_timestamp, f"event:{_class}", 1)
            elif _label_in_collection(_class, ctx.zones_names) or "zone" in class_lower:
                pass
            elif "object" in class_lower and class_lower != "object_investigation":
                if has_bbox:
                    assert (
                        x1 is not None
                        and y1 is not None
                        and x2 is not None
                        and y2 is not None
                    )
                    radius = int(min(abs(x2 - x1), abs(y2 - y1)) / 2.0)
                    zone_cy = cy if ctx.zone_y_origin == "top_left" else cy_glitter
                    ctx.exporter.update_zone_object(_class, cx, zone_cy, radius)
            elif class_lower in _DEFAULT_INTERACT_OBJECT_NAMES:
                pass
            elif class_lower == "nose" or "nose" in class_lower:
                _record_best_position("animal_nose", cx, cy_glitter, rank_score)
                if class_lower not in {"nose", "animal_nose"}:
                    _record_best_position(
                        _sanitize_nix_channel_name(_class), cx, cy_glitter, rank_score
                    )
            elif _label_in_collection(_class, ctx.pure_keypoints):
                _record_best_position(
                    _sanitize_nix_channel_name(_class), cx, cy_glitter, rank_score
                )
            else:
                _record_subject_position()

        freezing = ctx.analyzer.is_freezing(_frame_num, _class)
        if freezing:
            ctx.exporter.record_event(frame_timestamp, "event:Freezing", 1)

        if not ctx.render_visuals or ctx.visualizer is None or bbox is None:
            continue

        if (
            is_draw
            and _label_in_collection(_class, ctx.behaviors)
            and passes_score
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
                if math.isfinite(score):
                    label = f"{_class}-{tracking_id}-{round(score * 100, 2)}%"
                else:
                    label = f"{_class}-{tracking_id}"

            if _class not in {"LeftInteract", "RightInteract"} or interaction_active:
                draw.draw_boxes(
                    frame,
                    bbox,
                    identities=[label],
                    draw_track=False,
                    points=ctx.visualizer.points,
                )
        elif passes_score:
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
    zone_y_origin: str = "top_left",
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
    resolved_zone_y_origin = str(zone_y_origin or "top_left").strip().lower()
    if resolved_zone_y_origin not in {"top_left", "bottom_left"}:
        raise ValueError(
            f"Invalid zone_y_origin {zone_y_origin!r}; expected 'top_left' or 'bottom_left'"
        )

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

    explicit_subjects = _normalize_label_names(subject_names)
    configured_animals = list(animal_names)
    default_subject_name = (
        configured_animals[0] if len(configured_animals) > 0 else "subject_vole"
    )
    subject_animal_name = (
        explicit_subjects[0] if len(explicit_subjects) > 0 else default_subject_name
    )
    left_interact_object = (
        explicit_subjects[1]
        if len(explicit_subjects) > 1
        else (configured_animals[1] if len(configured_animals) > 1 else "left_vole")
    )
    right_interact_object = (
        explicit_subjects[2]
        if len(explicit_subjects) > 2
        else (configured_animals[2] if len(configured_animals) > 2 else "right_vole")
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

    df = pd.read_csv(tracking_path, encoding="utf-8-sig")
    df.columns = [str(col).strip() for col in df.columns]
    df = df.drop(columns=["Unnamed: 0"], errors="ignore")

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

        compiled_zones, right_zone_box = _compile_zone_masks(zones, height, width)
        if compiled_zones:
            zones_names = _extend_unique(
                zones_names, [zone.label for zone in compiled_zones]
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

        all_keypoint_names = set(body_parts) | _load_default_keypoint_names()
        non_keypoint_lowers = {name.lower() for name in configured_animals} | {
            name.lower() for name in explicit_subjects
        }
        pure_keypoints = {
            kp for kp in all_keypoint_names if kp.lower() not in non_keypoint_lowers
        }

        (
            primary_subject_label,
            multi_track_classes,
            primary_track_id_by_class,
        ) = _analyze_tracked_subjects(
            df,
            explicit_subjects=explicit_subjects,
            default_animal_names=configured_animals,
            behaviors=behaviors,
            zones_names=zones_names,
            pure_keypoints=pure_keypoints,
            score_threshold=resolved_score_threshold,
        )
        if (
            not explicit_subjects
            and primary_subject_label is not None
            and primary_subject_label.lower() != subject_animal_name.lower()
        ):
            observed_lowers = (
                {
                    lbl.lower()
                    for raw in df["instance_name"].dropna().unique()
                    if (lbl := _safe_label_str(raw)) is not None
                }
                if (not df.empty and "instance_name" in df.columns)
                else set()
            )
            if subject_animal_name.lower() not in observed_lowers:
                subject_animal_name = primary_subject_label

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
            os.path.abspath(str(video_path)),
            width,
            height,
            exporter_zone_arg,
            df,
            pixels_per_meter=pixels_per_meter,
        )
        for zone in compiled_zones:
            exporter.add_zone_polygon(
                zone.label,
                zone.flat_points,
                height=height,
                zone_y_origin=resolved_zone_y_origin,
            )
        if compiled_zones or zone_polygon_str is not None:
            result.warnings.append(
                "Polygon zones were exported for Glitter2 CSV import; note that "
                "upstream Glitter2 (glitter2/storage/imports/csv.py) flips polygon X "
                "coordinates instead of Y when importing CSV polygons. Use Annolid's "
                "precomputed event:<subject>_in_<zone> columns or draw polygon zones "
                "directly in Glitter2 if using unpatched Glitter2."
            )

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
            explicit_subjects=explicit_subjects,
            behaviors=behaviors,
            zones_names=zones_names,
            body_parts=body_parts,
            pure_keypoints=pure_keypoints,
            primary_subject_label=primary_subject_label,
            multi_track_classes=multi_track_classes,
            primary_track_id_by_class=primary_track_id_by_class,
            keypoints_connection_rules=keypoints_connection_rules,
            compiled_zones=compiled_zones,
            right_zone_box=right_zone_box,
            analyzer=analyzer,
            exporter=exporter,
            visualizer=visualizer,
            zone_y_origin=resolved_zone_y_origin,
            swap_left_right=bool(swap_left_right),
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
