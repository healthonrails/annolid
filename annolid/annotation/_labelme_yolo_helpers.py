"""Pure-Python geometry, stem disambiguation, and deterministic splitting helpers for Labelme2YOLO."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from random import Random
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple, TypeVar

T = TypeVar("T")

_GENERIC_GROUP_NAMES = frozenset(
    {
        "",
        ".",
        "images",
        "labels",
        "annotations",
        "train",
        "val",
        "valid",
        "validation",
        "test",
        "dataset",
        "data",
    }
)
_EXPLICIT_FRAME_RE = re.compile(
    r"(?:^|[_\-.])(?:frame|frm|img|f)[_\-.]?\d+$", re.IGNORECASE
)
_NUMERIC_FRAME_RE = re.compile(r"(?:[_\-.]\d{3,}|\d{4,})$")
_HASH_SUFFIX_RE = re.compile(r"__[0-9a-f]{8,16}$", re.IGNORECASE)


def validate_yolo_dataset_name(name: str) -> str:
    raw = str(name or "").strip()
    if (
        not raw
        or "/" in raw
        or "\\" in raw
        or raw in {".", ".."}
        or ".." in Path(raw).parts
    ):
        raise ValueError(
            f"Invalid yolo_dataset_name (must be a single folder name without path separators): {name!r}"
        )
    return raw


def disambiguate_output_stem(
    base_stem: str,
    rel_key: str,
    used_stems_lower: Set[str],
) -> str:
    """Return a collision-free (case-insensitive) output stem for *rel_key*."""
    stem = str(base_stem or "item").strip() or "item"
    if stem.lower() not in used_stems_lower:
        used_stems_lower.add(stem.lower())
        return stem
    digest = hashlib.sha1(
        str(rel_key).encode("utf-8", errors="ignore"), usedforsecurity=False
    ).hexdigest()[:8]
    candidate = f"{stem}__{digest}"
    idx = 2
    while candidate.lower() in used_stems_lower:
        candidate = f"{stem}__{digest}_{idx}"
        idx += 1
    used_stems_lower.add(candidate.lower())
    return candidate


def clamp_bounds_to_cxcywh(
    bounds: Optional[Tuple[float, float, float, float]],
    image_width: int,
    image_height: int,
    *,
    pad_zero_extent: bool = False,
) -> List[float]:
    """Clamp pixel ``(min_x, min_y, max_x, max_y)`` to image bounds and normalize to ``[cx, cy, w, h]``."""
    if bounds is None or image_width <= 0 or image_height <= 0:
        return [0.0, 0.0, 0.0, 0.0]
    min_x, min_y, max_x, max_y = [float(v) for v in bounds]
    if not all(math.isfinite(v) for v in (min_x, min_y, max_x, max_y)):
        return [0.0, 0.0, 0.0, 0.0]
    w_f = float(image_width)
    h_f = float(image_height)
    x1 = min(w_f, max(0.0, min(min_x, max_x)))
    y1 = min(h_f, max(0.0, min(min_y, max_y)))
    x2 = min(w_f, max(0.0, max(min_x, max_x)))
    y2 = min(h_f, max(0.0, max(min_y, max_y)))

    if pad_zero_extent:
        min_box_px = max(2.0, 0.01 * min(w_f, h_f))
        if (x2 - x1) < 1e-6:
            cx_px = 0.5 * (x1 + x2)
            half = 0.5 * min_box_px
            x1 = max(0.0, min(w_f - min_box_px, cx_px - half))
            x2 = min(w_f, x1 + min_box_px)
        if (y2 - y1) < 1e-6:
            cy_px = 0.5 * (y1 + y2)
            half = 0.5 * min_box_px
            y1 = max(0.0, min(h_f - min_box_px, cy_px - half))
            y2 = min(h_f, y1 + min_box_px)

    width = max(x2 - x1, 0.0)
    height = max(y2 - y1, 0.0)
    cx = x1 + width / 2.0
    cy = y1 + height / 2.0
    return [
        min(1.0, max(0.0, cx / w_f)),
        min(1.0, max(0.0, cy / h_f)),
        min(1.0, max(0.0, width / w_f)),
        min(1.0, max(0.0, height / h_f)),
    ]


def polygon_shoelace_area(points: Sequence[Tuple[float, float]]) -> float:
    if len(points) < 3:
        return 0.0
    area2 = 0.0
    n = len(points)
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        area2 += x1 * y2 - x2 * y1
    return abs(area2) * 0.5


def infer_item_source_group(item: object, root: Optional[Path] = None) -> str:
    """Infer a video/session source group from a ``_LabelmeItem`` or path string."""
    raw_path = getattr(item, "json_path", item)
    try:
        p = Path(str(raw_path))
    except Exception:
        return "default"
    rel = p
    if root is not None:
        try:
            rel = p.resolve().relative_to(root.resolve())
        except (ValueError, OSError):
            rel = p
    for part in rel.parts[:-1]:
        cleaned = part.strip()
        if cleaned and cleaned.lower() not in _GENERIC_GROUP_NAMES:
            return cleaned
    stem = _HASH_SUFFIX_RE.sub("", p.stem.strip()).strip(" _-.")
    stripped = _EXPLICIT_FRAME_RE.sub("", stem).strip(" _-.")
    if stripped == stem:
        stripped = _NUMERIC_FRAME_RE.sub("", stem).strip(" _-.")
    if stripped and stripped.lower() not in _GENERIC_GROUP_NAMES:
        return stripped
    return "default"


def split_sequence_deterministic(
    items: Sequence[T],
    val_size: float,
    test_size: float,
    *,
    seed: int = 0,
    group_by_source: bool = False,
    root: Optional[Path] = None,
) -> Tuple[List[T], List[T], List[T]]:
    """Deterministically split *items* into ``(train, val, test)`` without ever dropping samples.

    Handles ``val_size == 0``, ``test_size == 0``, small ``N``, and optional
    source-group-aware splitting so frames from the same video stay in one split.
    """
    n = len(items)
    if n == 0:
        return [], [], []
    if n == 1:
        return [items[0]], [], []

    val_f = float(val_size or 0.0)
    test_f = float(test_size or 0.0)
    if not math.isfinite(val_f) or not math.isfinite(test_f):
        raise ValueError(
            f"Split fractions must be finite: val_size={val_size!r}, test_size={test_size!r}"
        )
    if val_f < 0.0 or test_f < 0.0 or (val_f + test_f) >= 1.0:
        raise ValueError(
            f"Invalid split fractions: val_size={val_f}, test_size={test_f} (must be >= 0 and sum < 1.0)."
        )
    if val_f <= 1e-8 and test_f <= 1e-8:
        return list(items), [], []

    rng = Random(int(seed))

    if group_by_source:
        grouped: Dict[str, List[int]] = {}
        for idx, item in enumerate(items):
            grp = infer_item_source_group(item, root=root)
            grouped.setdefault(grp, []).append(idx)
        if len(grouped) >= 2:
            group_names = sorted(grouped.keys())
            rng.shuffle(group_names)
            target_val = int(round(n * val_f)) if val_f > 1e-8 else 0
            target_test = int(round(n * test_f)) if test_f > 1e-8 else 0
            val_idxs: List[int] = []
            test_idxs: List[int] = []
            train_idxs: List[int] = []
            for idx_pos, grp in enumerate(group_names):
                members = grouped[grp]
                remaining_groups = len(group_names) - idx_pos - 1
                # Always keep at least one group for train.
                if (
                    target_val > 0
                    and len(val_idxs) < target_val
                    and (len(train_idxs) > 0 or remaining_groups >= 1)
                ):
                    val_idxs.extend(members)
                elif (
                    target_test > 0
                    and len(test_idxs) < target_test
                    and (len(train_idxs) > 0 or remaining_groups >= 1)
                ):
                    test_idxs.extend(members)
                else:
                    train_idxs.extend(members)
            if not train_idxs:
                if val_idxs:
                    train_idxs.append(val_idxs.pop())
                elif test_idxs:
                    train_idxs.append(test_idxs.pop())
            return (
                [items[i] for i in train_idxs],
                [items[i] for i in val_idxs],
                [items[i] for i in test_idxs],
            )

    indices = list(range(n))
    rng.shuffle(indices)

    val_count = int(round(n * val_f)) if val_f > 1e-8 else 0
    test_count = int(round(n * test_f)) if test_f > 1e-8 else 0
    if val_f > 1e-8 and val_count == 0 and n >= 2:
        val_count = 1
    if test_f > 1e-8 and test_count == 0 and (n - val_count) >= 2:
        test_count = 1

    # Always reserve at least 1 training item.
    max_holdout = n - 1
    while (val_count + test_count) > max_holdout:
        if test_count >= val_count and test_count > 0:
            test_count -= 1
        elif val_count > 0:
            val_count -= 1
        else:
            break

    val_idxs = indices[:val_count]
    test_idxs = indices[val_count : val_count + test_count]
    train_idxs = indices[val_count + test_count :]
    return (
        [items[i] for i in train_idxs],
        [items[i] for i in val_idxs],
        [items[i] for i in test_idxs],
    )
