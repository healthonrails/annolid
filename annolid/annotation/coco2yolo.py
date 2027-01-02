from __future__ import annotations

import json
import logging
import math
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional, Tuple

import yaml

from annolid.datasets._utils import probe_image_size
from annolid.utils.atomic_io import atomic_write_text, install_file

logger = logging.getLogger(__name__)

_BACKGROUND_CATEGORY_NAMES = frozenset({"background", "_background_"})


def xywh2cxcywh(
    box: Any, img_size: Tuple[float, float]
) -> Optional[Tuple[float, float, float, float]]:
    """Convert a COCO bounding box ``(x, y, w, h)`` to clamped YOLO ``(cx, cy, w, h)``.

    Args:
        box: COCO bounding box ``(x_top_left, y_top_left, width, height)``.
        img_size: ``(img_width, img_height)``.

    Returns:
        Normalized and clamped ``(cx, cy, w, h)`` tuple, or ``None`` if invalid/degenerate.
    """
    img_w = float(img_size[0])
    img_h = float(img_size[1])
    if (
        not math.isfinite(img_w)
        or not math.isfinite(img_h)
        or img_w <= 0.0
        or img_h <= 0.0
    ):
        return None
    if not isinstance(box, (list, tuple)) or len(box) < 4:
        return None
    try:
        bx, by, bw, bh = [float(v) for v in box[:4]]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (bx, by, bw, bh)) or bw <= 0.0 or bh <= 0.0:
        return None

    x1 = min(img_w, max(0.0, bx))
    y1 = min(img_h, max(0.0, by))
    x2 = min(img_w, max(0.0, bx + bw))
    y2 = min(img_h, max(0.0, by + bh))
    if x2 <= x1 or y2 <= y1:
        return None

    cx = ((x1 + x2) / 2.0) / img_w
    cy = ((y1 + y2) / 2.0) / img_h
    nw = (x2 - x1) / img_w
    nh = (y2 - y1) / img_h
    return (cx, cy, nw, nh)


def _validate_coco_image_relpath(file_name: str) -> Path:
    raw = str(file_name or "").strip().replace("\\", "/")
    if not raw or raw.startswith("/") or (len(raw) >= 2 and raw[1] == ":"):
        raise ValueError(f"Unsafe COCO image file_name: {file_name!r}")
    rel = Path(raw)
    if rel.is_absolute() or not rel.parts or any(part == ".." for part in rel.parts):
        raise ValueError(f"Unsafe COCO image file_name: {file_name!r}")
    return rel


def _validate_dataset_type(dataset_type: str) -> str:
    raw = str(dataset_type or "").strip()
    if (
        not raw
        or "/" in raw
        or "\\" in raw
        or raw in {".", ".."}
        or ".." in Path(raw).parts
    ):
        raise ValueError(
            f"Invalid dataset_type (must be a single folder name): {dataset_type!r}"
        )
    return raw


def _extract_segmentation_polygon(seg: Any) -> List[Tuple[float, float]]:
    """Decode COCO polygon list or RLE dict into a single merged contour."""
    from annolid.datasets.coco import _decode_coco_rle_to_polygons, _merge_multi_segment

    segments: List[List[Tuple[float, float]]] = []
    if isinstance(seg, list):
        for poly in seg:
            if not isinstance(poly, (list, tuple)) or len(poly) < 6:
                continue
            pts: List[Tuple[float, float]] = []
            for i in range(0, len(poly) - 1, 2):
                try:
                    px, py = float(poly[i]), float(poly[i + 1])
                except (TypeError, ValueError):
                    pts = []
                    break
                if not (math.isfinite(px) and math.isfinite(py)):
                    pts = []
                    break
                pts.append((px, py))
            if len(pts) >= 3:
                segments.append(pts)
    elif isinstance(seg, dict):
        segments = _decode_coco_rle_to_polygons(seg)

    if not segments:
        return []
    return _merge_multi_segment(segments)


def _polygon_area(pts: List[Tuple[float, float]]) -> float:
    if len(pts) < 3:
        return 0.0
    acc = 0.0
    for idx in range(len(pts)):
        x1, y1 = pts[idx]
        x2, y2 = pts[(idx + 1) % len(pts)]
        acc += x1 * y2 - x2 * y1
    return abs(acc) * 0.5


def _resolve_coco_image_file(
    rel_path: Path,
    *,
    json_parent: Path,
    images_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Resolve a validated relative COCO ``file_name`` inside allowed dataset image roots."""
    candidate_roots: List[Path] = []
    if images_dir is not None:
        candidate_roots.append(images_dir)
    candidate_roots.append(json_parent)
    sibling_images = (json_parent.parent / "images").resolve()
    if sibling_images.is_dir():
        candidate_roots.append(sibling_images)

    seen_roots: set[Path] = set()
    for root in candidate_roots:
        resolved_root = root.resolve()
        if resolved_root in seen_roots:
            continue
        seen_roots.add(resolved_root)
        candidate = (resolved_root / rel_path).resolve()
        try:
            candidate.relative_to(resolved_root)
        except ValueError as exc:
            raise ValueError(
                f"COCO image file_name escapes dataset directory: {rel_path.as_posix()!r}"
            ) from exc
        if candidate.is_file():
            return candidate
    return None


def create_dataset(
    json_file="annotation.json",
    results_dir="yolo_dataset",
    dataset_type="train",
    class_id=None,
    is_segmentation: bool | str | None = False,
    images_dir: str | Path | None = None,
):
    r"""Convert a COCO format JSON annotation split to YOLO detection or segmentation format.

    Output layout::

        <results_dir>/
            data.yaml
            <dataset_type>/
                images/<stem>.<ext>
                labels/<stem>.txt

    Returns:
        list[str]: Ordered list of labeled class names.
    """
    if is_segmentation is None:
        is_segmentation = False
    if isinstance(is_segmentation, bool):
        seg_mode = is_segmentation
        det_mode = not is_segmentation
    else:
        mode_tok = str(is_segmentation).strip().lower()
        if mode_tok in {"seg", "segment", "segmentation", "polygon", "mask"}:
            seg_mode, det_mode = True, False
        elif mode_tok in {"detect", "detection", "bbox", "box"}:
            seg_mode, det_mode = False, True
        else:
            raise ValueError(
                f"Unsupported is_segmentation value {is_segmentation!r}; "
                "expected bool, 'seg'/'segmentation', or 'detect'/'detection'."
            )
    safe_split = _validate_dataset_type(dataset_type)

    results_root = Path(results_dir).expanduser().resolve()
    json_path = Path(json_file).expanduser().resolve()
    img_file_path = json_path.parent
    resolved_images_dir = (
        Path(images_dir).expanduser().resolve() if images_dir is not None else None
    )
    if results_root == img_file_path or results_root in img_file_path.parents:
        raise ValueError(
            f"Refusing to write YOLO dataset into COCO source directory or ancestor: {results_root}"
        )
    if resolved_images_dir is not None and (
        results_root == resolved_images_dir
        or results_root in resolved_images_dir.parents
    ):
        raise ValueError(
            f"Refusing to write YOLO dataset into COCO images directory or ancestor: {results_root}"
        )

    # Validate input COCO JSON before removing any existing split outputs.
    with json_path.open("r", encoding="utf-8") as jf:
        data = json.load(jf)
    if not isinstance(data, dict):
        raise ValueError(f"COCO JSON must contain an object: {json_path}")

    images_path = results_root / safe_split / "images"
    labels_path = results_root / safe_split / "labels"
    for stale_dir in (images_path, labels_path):
        if stale_dir.is_symlink():
            stale_dir.unlink()
        elif stale_dir.is_dir():
            shutil.rmtree(stale_dir)
    images_path.mkdir(parents=True, exist_ok=True)
    labels_path.mkdir(parents=True, exist_ok=True)

    # Load existing data.yaml names BEFORE assigning category indices so multi-split
    # conversions keep class IDs aligned even when splits contain different subsets.
    data_yaml = results_root / "data.yaml"
    existing_payload: Dict[str, Any] = {}
    if data_yaml.is_file():
        try:
            loaded = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_payload = loaded
        except Exception:
            existing_payload = {}

    # Sort categories deterministically by integer ID so train/val splits share class indices.
    raw_cats = [c for c in (data.get("categories") or []) if isinstance(c, dict)]
    raw_cats.sort(key=lambda c: int(c.get("id", 0)))

    categories: List[str] = []
    name_to_idx: Dict[str, int] = {}
    existing_names_raw = existing_payload.get("names")
    if isinstance(existing_names_raw, list) and existing_names_raw:
        for existing_name in existing_names_raw:
            ename = str(existing_name)
            if ename not in name_to_idx:
                name_to_idx[ename] = len(categories)
                categories.append(ename)
    elif isinstance(existing_names_raw, dict) and existing_names_raw:

        def _sort_name_key(item: Tuple[Any, Any]) -> Tuple[int, Any]:
            try:
                return (0, int(item[0]))
            except (TypeError, ValueError):
                return (1, str(item[0]))

        for _k, existing_name in sorted(existing_names_raw.items(), key=_sort_name_key):
            ename = str(existing_name)
            if ename not in name_to_idx:
                name_to_idx[ename] = len(categories)
                categories.append(ename)

    cat_id_to_idx: Dict[int, int] = {}
    excluded_category_ids: set[int] = set()
    for c in raw_cats:
        if "id" not in c:
            continue
        try:
            cid = int(c["id"])
        except (TypeError, ValueError):
            continue
        cname = str(c.get("name") or "")
        if cid == 0 and cname.strip().lower() in _BACKGROUND_CATEGORY_NAMES:
            excluded_category_ids.add(cid)
            continue
        if cid not in cat_id_to_idx:
            if cname in name_to_idx:
                cat_id_to_idx[cid] = name_to_idx[cname]
            else:
                idx_new = len(categories)
                name_to_idx[cname] = idx_new
                cat_id_to_idx[cid] = idx_new
                categories.append(cname)

    # Pre-index annotations by normalized string image_id in O(M) rather than scanning O(N*M).
    ann_by_image: Dict[str, List[Dict[str, Any]]] = {}
    for ann in data.get("annotations") or []:
        if isinstance(ann, dict) and ann.get("image_id") is not None:
            ann_by_image.setdefault(str(ann["image_id"]), []).append(ann)

    images_list = [img for img in (data.get("images") or []) if isinstance(img, dict)]
    stem_counts: Dict[str, int] = {}
    for img in images_list:
        raw_fn = str(img.get("file_name") or "").strip().replace("\\", "/")
        if raw_fn:
            st = Path(raw_fn).stem.lower()
            stem_counts[st] = stem_counts.get(st, 0) + 1
    used_stems_lower: set[str] = set()
    images_root_resolved = images_path.resolve()

    for img in images_list:
        file_name = img.get("file_name")
        if not file_name:
            continue
        img_id = img.get("id")

        rel_path = _validate_coco_image_relpath(str(file_name))
        src_img_path = _resolve_coco_image_file(
            rel_path,
            json_parent=img_file_path,
            images_dir=resolved_images_dir,
        )
        if src_img_path is None:
            logger.warning("Skipping missing COCO image file: %s", file_name)
            continue

        img_width = img.get("width")
        img_height = img.get("height")
        try:
            w_val = float(img_width) if img_width is not None else 0.0
            h_val = float(img_height) if img_height is not None else 0.0
        except (TypeError, ValueError):
            w_val, h_val = 0.0, 0.0
        if not (math.isfinite(w_val) and math.isfinite(h_val)):
            w_val, h_val = 0.0, 0.0
        if w_val <= 0.0 or h_val <= 0.0:
            probed = probe_image_size(src_img_path)
            if probed is None:
                logger.warning(
                    "Skipping COCO image with invalid dimensions: %s", src_img_path
                )
                continue
            w_val, h_val = float(probed[0]), float(probed[1])
        if w_val <= 0.0 or h_val <= 0.0:
            continue

        base_stem = rel_path.stem or f"image_{img_id}"
        if (
            stem_counts.get(base_stem.lower(), 0) == 1
            and base_stem.lower() not in used_stems_lower
        ):
            out_stem = base_stem
        else:
            parent_parts = [
                p for p in rel_path.parent.parts if p not in ("", ".", "..", "/", "\\")
            ]
            parent_prefix = "_".join(parent_parts)
            candidate_stem = (
                f"{parent_prefix}_{base_stem}"
                if parent_prefix
                else f"{base_stem}__{img_id}"
            )
            if candidate_stem.lower() in used_stems_lower:
                candidate_stem = f"{candidate_stem}__{img_id}"
            suffix_idx = 2
            while candidate_stem.lower() in used_stems_lower:
                candidate_stem = f"{base_stem}__{img_id}_{suffix_idx}"
                suffix_idx += 1
            out_stem = candidate_stem
        used_stems_lower.add(out_stem.lower())

        dst_img_path = (images_path / f"{out_stem}{rel_path.suffix}").resolve()
        if not dst_img_path.is_relative_to(images_root_resolved):
            raise ValueError(
                f"Refusing to write image outside output directory: {dst_img_path}"
            )
        install_file(src_img_path, dst_img_path, mode="copy")

        lines: List[str] = []
        for ann in ann_by_image.get(str(img_id), []):
            if ann.get("iscrowd") and det_mode:
                continue
            raw_cat = ann.get("category_id")
            if raw_cat is None:
                continue
            try:
                ann_cat_id = int(raw_cat)
            except (TypeError, ValueError):
                continue
            if class_id is None and ann_cat_id in excluded_category_ids:
                continue
            if class_id is not None:
                target_cls = int(class_id)
            else:
                if ann_cat_id not in cat_id_to_idx:
                    logger.debug(
                        "Skipping COCO annotation with unmapped category_id=%s",
                        ann_cat_id,
                    )
                    continue
                target_cls = cat_id_to_idx[ann_cat_id]

            seg = ann.get("segmentation")
            if seg and seg_mode:
                poly_pts = _extract_segmentation_polygon(seg)
                if len(poly_pts) >= 3:
                    clamped_pts = [
                        (
                            min(1.0, max(0.0, px / w_val)),
                            min(1.0, max(0.0, py / h_val)),
                        )
                        for px, py in poly_pts
                    ]
                    if _polygon_area(clamped_pts) > 1e-9:
                        coords = [f"{nx:.6f} {ny:.6f}" for nx, ny in clamped_pts]
                        lines.append(f"{target_cls} {' '.join(coords)}")
            elif det_mode and ann.get("bbox"):
                box = xywh2cxcywh(ann["bbox"], (w_val, h_val))
                if box is not None:
                    lines.append(
                        f"{target_cls} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}"
                    )

        anno_txt_file = labels_path / f"{out_stem}.txt"
        atomic_write_text(
            anno_txt_file,
            ("\n".join(lines) + ("\n" if lines else "")),
            encoding="utf-8",
        )

    names = list(categories)
    if class_id is not None:
        forced_idx = int(class_id)
        if forced_idx >= len(names):
            while len(names) <= forced_idx:
                names.append(f"class_{len(names)}")

    yaml_payload: Dict[str, Any] = {"path": "."}
    split_key_for_yaml = "val" if safe_split in {"valid", "validation"} else safe_split
    for sp in ("train", "val", "test"):
        if sp == split_key_for_yaml:
            yaml_payload[sp] = f"{safe_split}/images"
        else:
            existing_val = existing_payload.get(sp)
            if (
                isinstance(existing_val, str)
                and existing_val.strip()
                and (results_root / existing_val.strip()).is_dir()
            ):
                yaml_payload[sp] = existing_val.strip()
            elif sp == "val" and (results_root / "valid" / "images").is_dir():
                yaml_payload[sp] = "valid/images"
            elif sp == "val" and (results_root / "validation" / "images").is_dir():
                yaml_payload[sp] = "validation/images"
            elif (results_root / sp / "images").is_dir():
                yaml_payload[sp] = f"{sp}/images"
    # Keep Ultralytics-compatible train/val keys pointing at an existing split when
    # only one split has been materialized so far.
    if "train" not in yaml_payload and "val" in yaml_payload:
        yaml_payload["train"] = yaml_payload["val"]
    if "val" not in yaml_payload and "train" in yaml_payload:
        yaml_payload["val"] = yaml_payload["train"]
    yaml_payload["nc"] = len(names)
    yaml_payload["names"] = names

    atomic_write_text(
        data_yaml,
        yaml.safe_dump(yaml_payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    return names
