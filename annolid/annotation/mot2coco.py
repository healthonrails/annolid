"""Convert MOT-17 CSV annotations to a deterministic COCO dictionary."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from annolid.datasets._utils import probe_image_size

_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def _parse_mot_row(
    cols: List[str],
) -> Optional[Tuple[str, Optional[int], float, float, float, float]]:
    if len(cols) < 6:
        return None
    frame_tok = cols[0].strip()
    if not frame_tok:
        return None
    try:
        xmin, ymin, w, h = (
            float(cols[2].strip()),
            float(cols[3].strip()),
            float(cols[4].strip()),
            float(cols[5].strip()),
        )
    except ValueError:
        return None
    if not all(math.isfinite(v) for v in (xmin, ymin, w, h)) or w <= 0.0 or h <= 0.0:
        return None
    # Standard MOT-17 column 7 (index 6) is the "considered" / confidence flag:
    # 0 marks ignored regions and should be excluded.
    if len(cols) >= 7:
        raw_conf = cols[6].strip()
        if raw_conf:
            try:
                conf = float(raw_conf)
            except ValueError:
                conf = 1.0
            if math.isfinite(conf) and conf == 0.0:
                return None
    track_id: Optional[int] = None
    raw_tid = cols[1].strip()
    if raw_tid:
        try:
            track_id = int(raw_tid)
        except ValueError:
            track_id = None
    return (frame_tok, track_id, xmin, ymin, w, h)


def _probe_mot_image(
    image_root: Optional[Path], frame_tok: str
) -> Tuple[str, Optional[int], Optional[int]]:
    clean_tok = frame_tok.replace("\\", "/")
    if image_root is None or not image_root.is_dir():
        return clean_tok, None, None
    rel = Path(clean_tok)
    if (
        rel.is_absolute()
        or ".." in rel.parts
        or (len(clean_tok) >= 2 and clean_tok[1] == ":")
    ):
        return rel.name, None, None

    candidates: List[Path] = [image_root / rel]
    if not rel.suffix:
        for ext in _IMAGE_EXTS:
            candidates.append(image_root / f"{clean_tok}{ext}")
        if clean_tok.isdigit():
            padded = f"{int(clean_tok):06d}"
            if padded != clean_tok:
                for ext in _IMAGE_EXTS:
                    candidates.append(image_root / f"{padded}{ext}")

    for cand in candidates:
        try:
            resolved = cand.resolve()
            resolved.relative_to(image_root)
        except (OSError, ValueError):
            continue
        if resolved.is_file():
            probed = probe_image_size(resolved)
            rel_name = resolved.relative_to(image_root).as_posix()
            if probed is not None:
                return rel_name, int(probed[0]), int(probed[1])
            return rel_name, None, None
    return clean_tok, None, None


def _frame_sort_key(name: str) -> Tuple[int, int, str]:
    stripped = name.strip()
    if stripped.isdigit():
        return (0, int(stripped), stripped)
    return (1, 0, stripped)


def mot_to_coco(mot_anno_file, image_dir) -> Dict[str, Any]:
    """Convert a MOT-17 annotation file (with or without a header row) to COCO format.

    Args:
        mot_anno_file (str | Path): Path to the MOT-17 annotation file.
        image_dir (str | Path | None): Path to the directory containing the images.

    Returns:
        dict: A dictionary in the COCO format, containing images, categories, and annotations.
    """
    coco_format: Dict[str, Any] = {"images": [], "categories": [], "annotations": []}
    image_root = Path(image_dir).expanduser().resolve() if image_dir else None

    with open(mot_anno_file, "r", encoding="utf-8") as f:
        anno_data = f.readlines()

    parsed_rows: List[Tuple[str, Optional[int], float, float, float, float]] = []
    for line_idx, raw_line in enumerate(anno_data):
        line = raw_line.strip()
        if not line:
            continue
        cols = line.split(",")
        parsed = _parse_mot_row(cols)
        if parsed is None:
            # Skip non-numeric header row (line 0) or malformed/ignored lines.
            _ = line_idx
            continue
        parsed_rows.append(parsed)

    image_tokens = sorted({row[0] for row in parsed_rows}, key=_frame_sort_key)
    image_token_to_id = {tok: idx + 1 for idx, tok in enumerate(image_tokens)}
    for tok, image_id in image_token_to_id.items():
        file_name, width, height = _probe_mot_image(image_root, tok)
        coco_format["images"].append(
            {
                "id": image_id,
                "file_name": file_name,
                "width": width,
                "height": height,
            }
        )

    coco_format["categories"].append(
        {"id": 1, "name": "person", "supercategory": "person"}
    )

    for idx, (frame_tok, track_id, xmin, ymin, w, h) in enumerate(parsed_rows):
        image_id = image_token_to_id[frame_tok]
        ann: Dict[str, Any] = {
            "id": idx + 1,
            "image_id": image_id,
            "category_id": 1,
            "bbox": [xmin, ymin, w, h],
            "area": w * h,
            "iscrowd": 0,
        }
        if track_id is not None:
            ann["track_id"] = track_id
        coco_format["annotations"].append(ann)

    return coco_format
