from __future__ import annotations

import csv
import io
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


ID_COLUMN_CANDIDATES = (
    "id",
    "region_id",
    "label_id",
    "structure_id",
    "atlas_id",
    "value",
    "index",
)
ACRONYM_COLUMN_CANDIDATES = (
    "acronym",
    "abbreviation",
    "abbr",
    "short_name",
    "label",
)
NAME_COLUMN_CANDIDATES = (
    "name",
    "region_name",
    "full_name",
    "structure_name",
    "annotation",
)


def _normalize_header(value: str) -> str:
    return str(value or "").strip().lower().replace(" ", "_").replace("-", "_")


def _select_column(fieldnames: list[str], candidates: tuple[str, ...]) -> str | None:
    normalized = {_normalize_header(name): name for name in fieldnames if name}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    return None


def _parse_label_id(raw_value: object) -> int | None:
    if raw_value is None:
        return None
    text = str(raw_value).strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        pass
    try:
        as_float = float(text)
    except (ValueError, OverflowError):
        return None
    if math.isfinite(as_float) and as_float.is_integer():
        return int(as_float)
    return None


def load_label_mapping_csv(path: str | Path) -> dict[int, dict[str, Any]]:
    mapping_path = Path(path)
    raw = mapping_path.read_text(encoding="utf-8-sig")
    try:
        dialect = csv.Sniffer().sniff(raw[:4096], delimiters=",\t;")
    except (csv.Error, ValueError):
        dialect = csv.excel
    reader = csv.DictReader(io.StringIO(raw, newline=""), dialect=dialect)
    fieldnames = list(reader.fieldnames or [])
    id_col = _select_column(fieldnames, ID_COLUMN_CANDIDATES)
    acronym_col = _select_column(fieldnames, ACRONYM_COLUMN_CANDIDATES)
    name_col = _select_column(fieldnames, NAME_COLUMN_CANDIDATES)
    if id_col is None:
        raise ValueError("Could not find an id column in the label mapping file.")
    results: dict[int, dict[str, Any]] = {}
    for row in reader:
        label_id = _parse_label_id(row.get(id_col))
        if label_id is None:
            continue
        raw_acronym = row.get(acronym_col) if acronym_col else ""
        raw_name = row.get(name_col) if name_col else ""
        results[label_id] = {
            "id": label_id,
            "acronym": str(raw_acronym or "").strip(),
            "name": str(raw_name or "").strip(),
            "raw": dict(row),
        }
    return results


def label_entry_text(
    label_value: int, mapping: dict[int, dict[str, Any]] | None
) -> str:
    if int(label_value) <= 0:
        return "background"
    record = dict((mapping or {}).get(int(label_value)) or {})
    acronym = str(record.get("acronym", "") or "").strip()
    name = str(record.get("name", "") or "").strip()
    if acronym and name and acronym.lower() != name.lower():
        return f"{label_value}: {acronym} ({name})"
    if name:
        return f"{label_value}: {name}"
    if acronym:
        return f"{label_value}: {acronym}"
    return str(int(label_value))


def label_color_table() -> np.ndarray:
    try:
        import imgviz

        cmap = np.asarray(imgviz.label_colormap(), dtype=np.uint8)
        if cmap.ndim == 2 and cmap.shape[1] >= 3:
            return cmap[:, :3]
    except (AttributeError, ImportError, RuntimeError, TypeError, ValueError):
        logger.debug(
            "imgviz label_colormap unavailable; using deterministic fallback palette",
            exc_info=True,
        )
    indices = np.arange(256, dtype=np.uint32)
    r = (1 + ((indices * 37 + 13) % 254)).astype(np.uint8)
    g = (1 + ((indices * 67 + 29) % 254)).astype(np.uint8)
    b = (1 + ((indices * 97 + 53) % 254)).astype(np.uint8)
    table = np.stack([r, g, b], axis=1)
    table[0] = np.array([0, 0, 0], dtype=np.uint8)
    return table


_LABEL_COLOR_TABLE: np.ndarray | None = None


def _get_label_color_table() -> np.ndarray:
    global _LABEL_COLOR_TABLE
    if _LABEL_COLOR_TABLE is None:
        _LABEL_COLOR_TABLE = label_color_table()
    return _LABEL_COLOR_TABLE


def colorize_label_image(
    labels: np.ndarray,
    *,
    opacity: float = 0.45,
    selected_label: int | None = None,
) -> np.ndarray:
    arr = np.asarray(labels)
    while arr.ndim > 2 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D label image, got shape {arr.shape}")

    rgba = np.zeros((*arr.shape, 4), dtype=np.uint8)
    if np.issubdtype(arr.dtype, np.floating):
        finite = np.isfinite(arr)
        foreground = finite & (arr > 0)
        if not np.any(foreground):
            return rgba
        fg_raw = np.floor(arr[foreground]).astype(np.uint64, copy=False)
        label_for_select: np.ndarray = np.where(finite, arr, 0.0)
    elif arr.dtype == np.uint64:
        foreground = arr > 0
        if not np.any(foreground):
            return rgba
        fg_raw = arr[foreground]
        label_for_select = arr
    else:
        label_values = arr.astype(np.int64, copy=False)
        foreground = label_values > 0
        if not np.any(foreground):
            return rgba
        fg_raw = label_values[foreground].astype(np.uint64, copy=False)
        label_for_select = label_values

    color_table = _get_label_color_table()
    # Reserve color table index 0 for background so multiples of 256 (e.g. 256, 512)
    # never wrap to black in 16-bit/64-bit atlas or instance label images.
    fg_table_len = np.uint64(max(1, len(color_table) - 1))
    fg_indices = (
        1 + np.mod(fg_raw - np.uint64(1), fg_table_len)
        if len(color_table) > 1
        else np.zeros(int(fg_raw.size), dtype=np.intp)
    ).astype(np.intp, copy=False)
    rgba[foreground, :3] = color_table[fg_indices]

    raw_opacity = float(opacity)
    if not math.isfinite(raw_opacity):
        raw_opacity = 0.0
    base_alpha = int(max(0.0, min(1.0, raw_opacity)) * 255.0)
    if base_alpha <= 0:
        return rgba
    selected = int(selected_label) if selected_label is not None else None
    if selected is not None and selected > 0:
        selected_mask = foreground & (label_for_select == selected)
        dimmed_alpha = min(base_alpha, max(18, base_alpha // 4))
        rgba[foreground, 3] = dimmed_alpha
        rgba[selected_mask, 3] = max(base_alpha, 210)
    else:
        rgba[foreground, 3] = base_alpha
    return rgba
