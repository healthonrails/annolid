"""Shared lean utilities for dataset I/O, image probing, path safety, and group splitting.

This module intentionally avoids heavy optional dependencies (``torch``, ``cv2``,
``pandas``, ``scipy``, ``sklearn``) so it remains safe for lean GUI and CLI installs.
"""

from __future__ import annotations

import os
from pathlib import Path
import random
import re
from typing import Dict, List, Optional, Sequence, Tuple

_EXIF_ORIENTATION_TAG = 274
_EXIF_TRANSPOSE_ORIENTATIONS = frozenset({2, 3, 4, 5, 6, 7, 8})
_EXIF_SWAP_DIM_ORIENTATIONS = frozenset({5, 6, 7, 8})
_SAFE_COMPONENT_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def probe_image_size(path: str | Path) -> Tuple[int, int]:
    """Return EXIF-oriented ``(width, height)`` without decoding pixel buffers."""
    from PIL import Image

    with Image.open(path) as img:
        width, height = img.size
        orientation = 1
        try:
            exif = img.getexif()
            if exif:
                orientation = int(exif.get(_EXIF_ORIENTATION_TAG, 1) or 1)
        except Exception:
            orientation = 1
    if orientation in _EXIF_SWAP_DIM_ORIENTATIONS:
        return int(height), int(width)
    return int(width), int(height)


def image_needs_exif_transpose(path: str | Path) -> bool:
    """Return True when the image carries a non-identity EXIF orientation tag."""
    from PIL import Image

    try:
        with Image.open(path) as img:
            exif = img.getexif()
            if not exif:
                return False
            orientation = int(exif.get(_EXIF_ORIENTATION_TAG, 1) or 1)
            return orientation in _EXIF_TRANSPOSE_ORIENTATIONS
    except Exception:
        return False


def sanitize_filename_component(
    value: object,
    *,
    fallback: str = "item",
    max_length: int = 128,
) -> str:
    """Sanitize an untrusted string into a safe single filename component."""
    text = str(value or "").strip().replace("\\", "/").replace("/", "_")
    # Strip any Windows drive-letter prefix (e.g. "C:")
    if len(text) >= 2 and text[1] == ":":
        text = text[2:]
    cleaned = _SAFE_COMPONENT_RE.sub("_", text).strip("._-")
    if not cleaned or cleaned in {".", ".."}:
        cleaned = fallback
    if max_length > 0 and len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip("._-") or fallback
    return cleaned


def validate_relative_path(raw: str, *, label: str = "path") -> Path:
    """Validate that *raw* is a non-empty relative path without traversal or drive letters."""
    text = str(raw or "").strip().replace("\\", "/")
    if not text:
        raise ValueError(f"{label} must be non-empty.")
    if text.startswith("/") or (len(text) >= 2 and text[1] == ":"):
        raise ValueError(f"Unsafe {label} (absolute path not allowed): {raw!r}")
    rel = Path(text)
    if rel.is_absolute() or not rel.parts or any(part == ".." for part in rel.parts):
        raise ValueError(f"Unsafe {label} (path traversal not allowed): {raw!r}")
    return rel


def normalize_allowed_roots(
    roots: Optional[Sequence[Path | str]],
) -> Tuple[Path, ...]:
    """Resolve and deduplicate a sequence of allowed root directories once."""
    if not roots:
        return ()
    resolved_roots: List[Path] = []
    seen: set[Path] = set()
    for root in roots:
        if root is None:
            continue
        p = Path(root).expanduser().resolve()
        if p not in seen:
            seen.add(p)
            resolved_roots.append(p)
    return tuple(resolved_roots)


def is_path_within_roots(path: Path | str, roots: Sequence[Path]) -> bool:
    """Return True if *path* resolves inside at least one root in *roots*."""
    if not roots:
        return True
    try:
        resolved = Path(path).expanduser().resolve()
    except OSError:
        return False
    for root in roots:
        if resolved == root or root in resolved.parents:
            return True
    return False


def is_definitely_labelme_json(path: Path) -> bool:
    """Fast heuristic check to skip full JSON parsing of LabelMe frames during COCO discovery.

    Only returns True when the file clearly contains LabelMe top-level keys
    (``"shapes"`` and ``"imagePath"``/``"imageData"``) and neither the head nor tail
    chunks contain COCO ``"annotations"``/``"categories"`` keys.
    """
    try:
        size = path.stat().st_size
        if size <= 0:
            return False
        chunk = 8192
        with path.open("rb") as fh:
            head = fh.read(chunk)
            tail = b""
            if size > chunk:
                fh.seek(max(0, size - chunk))
                tail = fh.read(chunk)
    except OSError:
        return False

    combined = head + b"\n" + tail
    has_labelme_markers = b'"shapes"' in combined and (
        b'"imagePath"' in combined or b'"imageData"' in combined
    )
    has_coco_markers = (
        b'"annotations"' in combined
        or b'"categories"' in combined
        or b'"images"' in combined
    )
    return has_labelme_markers and not has_coco_markers


def _pick_balanced_subset(
    available: List[str],
    group_sizes: Dict[str, int],
    *,
    target: int,
    max_total_selected: int,
    max_groups_selected: int,
) -> List[str]:
    """Select groups from *available* (already shuffled) approximating *target* without overshoot.

    Guarantees at most *max_groups_selected* groups and at most *max_total_selected*
    items are picked so the remaining ``train`` split is never emptied or inverted.
    """
    if (
        target <= 0
        or max_total_selected <= 0
        or max_groups_selected <= 0
        or not available
    ):
        return []

    chosen: List[str] = []
    remaining = list(available)
    current = 0

    while remaining and len(chosen) < max_groups_selected:
        best_idx: Optional[int] = None
        best_score: Optional[Tuple[int, int]] = None
        current_err = abs(target - current)

        for idx, key in enumerate(remaining):
            size = int(group_sizes[key])
            new_total = current + size
            if new_total > max_total_selected:
                continue
            new_err = abs(target - new_total)
            # When split is still empty, pick the closest valid group so non-zero
            # targets get at least one group when feasible; afterward only add groups
            # that strictly reduce distance to target (no giant-group overshoot).
            if chosen and new_err >= current_err:
                continue
            # Prefer smaller overshoot when errors tie (keep ties in shuffled order).
            overshoot = max(0, new_total - target)
            score = (new_err, overshoot)
            if best_score is None or score < best_score:
                best_score = score
                best_idx = idx

        if best_idx is None:
            break
        key = remaining.pop(best_idx)
        chosen.append(key)
        current += int(group_sizes[key])
        if current >= target:
            break

    return chosen


def balanced_group_split_keys(
    group_sizes: Dict[str, int],
    *,
    val_size: float,
    test_size: float = 0.0,
    seed: int = 0,
) -> Tuple[List[str], List[str], List[str]]:
    """Assign group keys to ``(train_keys, val_keys, test_keys)`` without split inversion.

    Ensures:
    - Each group is assigned atomically to one split (zero group leakage).
    - ``train`` always retains at least one group.
    - Unbalanced group sizes cannot invert e.g. ``val_size=0.1`` into 90% val / 10% train.
    - Equal-sized groups break ties randomly according to *seed*.
    """
    keys = sorted(group_sizes.keys())
    if not keys:
        return [], [], []
    if len(keys) == 1:
        return list(keys), [], []

    total = sum(max(0, int(group_sizes[k])) for k in keys)
    val_ratio = max(0.0, float(val_size))
    test_ratio = max(0.0, float(test_size))
    if val_ratio + test_ratio >= 1.0:
        raise ValueError("val_size + test_size must be < 1.0")

    target_val = max(0, int(round(val_ratio * total))) if val_ratio > 0.0 else 0
    target_test = max(0, int(round(test_ratio * total))) if test_ratio > 0.0 else 0
    if val_ratio > 0.0 and target_val == 0 and total > 1:
        target_val = 1
    if test_ratio > 0.0 and target_test == 0 and total > 2:
        target_test = 1

    rng = random.Random(int(seed))
    shuffled = list(keys)
    rng.shuffle(shuffled)

    min_group_size = min(int(group_sizes[k]) for k in shuffled)
    max_holdout_items = max(0, total - max(1, min_group_size))

    # Reserve at least 1 group for train (and 1 for test if test is requested and len >= 3).
    reserve_for_test = 1 if (target_test > 0 and len(shuffled) >= 3) else 0
    val_keys = _pick_balanced_subset(
        shuffled,
        group_sizes,
        target=target_val,
        max_total_selected=max_holdout_items,
        max_groups_selected=max(0, len(shuffled) - 1 - reserve_for_test),
    )
    val_set = set(val_keys)
    remaining_after_val = [k for k in shuffled if k not in val_set]

    val_items = sum(int(group_sizes[k]) for k in val_keys)
    rem_min_size = (
        min(int(group_sizes[k]) for k in remaining_after_val)
        if remaining_after_val
        else 0
    )
    max_test_items = max(0, total - val_items - max(1, rem_min_size))
    test_keys = _pick_balanced_subset(
        remaining_after_val,
        group_sizes,
        target=target_test,
        max_total_selected=max_test_items,
        max_groups_selected=max(0, len(remaining_after_val) - 1),
    )
    test_set = set(test_keys)
    train_keys = [k for k in shuffled if k not in val_set and k not in test_set]
    return train_keys, val_keys, test_keys


def make_private_tempdir(*, prefix: str, dir: Optional[str | Path] = None) -> Path:
    """Create a temporary directory with restrictive ``0o700`` permissions."""
    import tempfile

    path = Path(
        tempfile.mkdtemp(prefix=prefix, dir=str(dir) if dir is not None else None)
    ).resolve()
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass
    return path


__all__ = [
    "balanced_group_split_keys",
    "image_needs_exif_transpose",
    "is_definitely_labelme_json",
    "is_path_within_roots",
    "make_private_tempdir",
    "normalize_allowed_roots",
    "probe_image_size",
    "sanitize_filename_component",
    "validate_relative_path",
]
