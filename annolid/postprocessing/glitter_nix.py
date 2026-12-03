"""Glitter2 NIX CSV exporter, atomic CSV writer, and contract validator.

Extracted from :mod:`annolid.postprocessing.glitter` to isolate Glitter2 NIX
channel serialization and strict import-contract validation.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from annolid.postprocessing.glitter_behavior import (
    has_label_token,
    safe_float,
    safe_int,
    safe_label_str,
)

GLITTER_FIRST_COLUMNS = ("metadata", "value", "timestamps")
_GLITTER_FIRST_COLUMNS = GLITTER_FIRST_COLUMNS

__all__ = [
    "GLITTER_FIRST_COLUMNS",
    "GlitterExportResult",
    "GlitterNixExporter",
    "atomic_write_dataframe_csv",
    "parse_glitter_csv_columns",
    "sanitize_nix_channel_name",
    "validate_nix_csv",
]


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


def sanitize_nix_channel_name(name: str) -> str:
    """Sanitize a label into a valid Glitter2 NIX CSV channel name (no colons)."""
    cleaned = str(name).strip().replace(":", "_")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned or "unnamed"


def atomic_write_dataframe_csv(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Atomically write ``df`` to ``output_path`` via temporary file + ``os.replace``."""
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


class GlitterNixExporter:
    """Handles accumulating metadata, timestamps, and zone properties for NIX CSV export."""

    def __init__(
        self,
        video_file: str | Path,
        width: int,
        height: int,
        zone_info: str | Path | None,
        df: Optional[pd.DataFrame],
        *,
        pixels_per_meter: float | int = 0,
    ):
        self.height = int(height)
        ppm_val = safe_float(pixels_per_meter)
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
                    inst_name = safe_label_str(raw_name)
                    if (
                        inst_name is not None
                        and has_label_token(inst_name, "object")
                        and inst_name.lower() != "object_investigation"
                    ):
                        safe_zone = sanitize_nix_channel_name(inst_name)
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
            channel = sanitize_nix_channel_name(raw_key[len("event:") :])
        else:
            channel = sanitize_nix_channel_name(raw_key)
        self.timestamps.setdefault(frame_timestamp, {})[f"event:{channel}"] = value

    def record_position(
        self, frame_timestamp: float, pos_type: str, x: int | float, y: int | float
    ) -> None:
        channel = sanitize_nix_channel_name(pos_type)
        row = self.timestamps.setdefault(frame_timestamp, {})
        row[f"pos:{channel}:x"] = x
        row[f"pos:{channel}:y"] = y

    def update_zone_object(self, obj_class: str, cx: int, cy: int, radius: int) -> None:
        """Record a circular object zone.

        Upstream Glitter2 ``_parse_zone`` flips ``center[1] = height - center[1]``
        during CSV import, so top-left image ``(cx, cy)`` aligns with Glitter2's
        bottom-left ``pos`` channels after import.
        """
        safe_zone = sanitize_nix_channel_name(obj_class)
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
        safe_zone = sanitize_nix_channel_name(zone_label)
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
        return atomic_write_dataframe_csv(df_res, out_nix_csv_file)


def parse_glitter_csv_columns(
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

    header, data = parse_glitter_csv_columns(rows)

    for required_col in GLITTER_FIRST_COLUMNS:
        if required_col not in header:
            raise ValueError(f"Missing required NIX CSV column: {required_col!r}")
    if tuple(header[:3]) != GLITTER_FIRST_COLUMNS:
        raise ValueError(
            f"Expected the first three columns to be {list(GLITTER_FIRST_COLUMNS)!r}, "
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

    width_val = safe_int(metadata["video_width"])
    height_val = safe_int(metadata["video_height"])
    if width_val is None or width_val <= 0 or height_val is None or height_val <= 0:
        raise ValueError(
            f"Invalid video dimensions in NIX metadata: {metadata['video_width']}x{metadata['video_height']}"
        )

    if safe_float(metadata["pixels_per_meter"]) is None:
        raise ValueError(
            f"Invalid pixels_per_meter in NIX metadata: {metadata['pixels_per_meter']!r}"
        )

    timestamps: list[float] = []
    for raw_ts in data[2]:
        val = safe_float(raw_ts)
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
                num = safe_float(raw_val)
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
                if safe_float(raw_val) is None:
                    raise ValueError(
                        f"Position column {col!r} contains non-numeric value {raw_val!r}"
                    )
            for raw_val in y_vals:
                if safe_float(raw_val) is None:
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
                coords = [safe_float(tok) for tok in raw_pts.split(",") if tok.strip()]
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
                    safe_float(tok) for tok in raw_center.split(",") if tok.strip()
                ]
                if len(center_coords) != 2 or any(c is None for c in center_coords):
                    raise ValueError(
                        f"Zone {zone_name!r} has invalid circle center: {raw_center!r}"
                    )
                radius_val = safe_float(zone_map.get("radius"))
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


# Backward-compatible underscore aliases used by glitter.py and external callers/tests.
_sanitize_nix_channel_name = sanitize_nix_channel_name
_atomic_write_dataframe_csv = atomic_write_dataframe_csv
_parse_glitter_csv_columns = parse_glitter_csv_columns
