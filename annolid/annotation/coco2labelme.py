"""Convert COCO datasets to LabelMe JSON files."""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from annolid.annotation.pose_schema import PoseSchema, dedup_undirected_pairs
from annolid.utils.atomic_io import atomic_write_json


logger = logging.getLogger(__name__)


def _ensure_float(value: object, default: float = 0.0) -> float:
    try:
        val = float(value)
        return val if math.isfinite(val) else float(default)
    except Exception:
        return float(default)


def _bbox_to_rect_points(bbox_xywh: Sequence[object]) -> Optional[List[List[float]]]:
    if len(bbox_xywh) < 4:
        return None
    x = _ensure_float(bbox_xywh[0], default=float("nan"))
    y = _ensure_float(bbox_xywh[1], default=float("nan"))
    w = _ensure_float(bbox_xywh[2], default=float("nan"))
    h = _ensure_float(bbox_xywh[3], default=float("nan"))
    if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0.0 or h <= 0.0:
        return None
    return [[x, y], [x + w, y + h]]


def _segmentation_polygons(segmentation: object) -> List[List[List[float]]]:
    out: List[List[List[float]]] = []
    if (
        isinstance(segmentation, dict)
        and "counts" in segmentation
        and "size" in segmentation
    ):
        try:
            import numpy as np
            import pycocotools.mask as mask_util

            size = segmentation.get("size")
            counts = segmentation.get("counts")
            if isinstance(size, (list, tuple)) and len(size) >= 2:
                h_rle, w_rle = int(size[0]), int(size[1])
                if isinstance(counts, list):
                    rle_obj = mask_util.frPyObjects([segmentation], h_rle, w_rle)[0]
                else:
                    rle_obj = dict(segmentation)
                    if isinstance(counts, str):
                        rle_obj["counts"] = counts.encode("utf-8")
                mask_arr = np.asarray(mask_util.decode(rle_obj), dtype=np.uint8)
                if mask_arr.ndim == 3:
                    mask_arr = mask_arr[:, :, 0]
                import cv2

                binary = (mask_arr > 0).astype(np.uint8)
                contours, _hier = cv2.findContours(
                    binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                for cnt in contours:
                    flat = cnt.reshape(-1, 2)
                    if len(flat) < 3:
                        continue
                    pts = [[_ensure_float(p[0]), _ensure_float(p[1])] for p in flat]
                    if len(pts) >= 3:
                        out.append(pts)
        except (
            ImportError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            RuntimeError,
        ):
            logger.debug("Failed to decode COCO RLE segmentation", exc_info=True)
        return out
    if not isinstance(segmentation, list):
        return out
    for poly in segmentation:
        if not isinstance(poly, list) or len(poly) < 6:
            continue
        pts: List[List[float]] = []
        valid_poly = True
        for i in range(0, len(poly) - 1, 2):
            px = _ensure_float(poly[i], default=float("nan"))
            py = _ensure_float(poly[i + 1], default=float("nan"))
            if not (math.isfinite(px) and math.isfinite(py)):
                valid_poly = False
                break
            pts.append([px, py])
        if valid_poly and len(pts) >= 3:
            out.append(pts)
    return out


def _keypoint_shapes(
    keypoints: object,
    *,
    keypoint_names: Optional[List[str]],
    group_id: Optional[int],
) -> List[Dict[str, object]]:
    if not isinstance(keypoints, list) or len(keypoints) < 3:
        return []
    out: List[Dict[str, object]] = []
    count = len(keypoints) // 3
    for idx in range(count):
        x = _ensure_float(keypoints[idx * 3 + 0], default=float("nan"))
        y = _ensure_float(keypoints[idx * 3 + 1], default=float("nan"))
        v = _ensure_float(keypoints[idx * 3 + 2], default=0.0)
        if not (math.isfinite(v) and v > 0 and math.isfinite(x) and math.isfinite(y)):
            continue
        vis_code = 1 if int(round(v)) == 1 else 2
        label = (
            keypoint_names[idx]
            if keypoint_names and idx < len(keypoint_names)
            else f"kp_{idx}"
        )
        out.append(
            {
                "label": str(label),
                "points": [[float(x), float(y)]],
                "group_id": group_id,
                "shape_type": "point",
                "kp_visibility": vis_code,
                "flags": {
                    "kp_visible": bool(vis_code == 2),
                },
            }
        )
    return out


def _resolve_image_path(
    image_file_name: str,
    *,
    coco_json_path: Path,
    images_dir: Optional[Path],
) -> Path:
    raw = str(image_file_name or "").strip().replace("\\", "/")
    if not raw:
        raise ValueError("COCO image file_name must be non-empty.")

    ann_dir = coco_json_path.resolve().parent
    root_dir = ann_dir.parent
    allowed_roots: List[Path] = []
    if images_dir is not None:
        allowed_roots.append(images_dir.resolve())
    for root in (ann_dir, root_dir):
        if root not in allowed_roots:
            allowed_roots.append(root)

    def _is_within_allowed(path: Path) -> bool:
        resolved = path.resolve()
        return any(resolved.is_relative_to(root) for root in allowed_roots)

    rel = Path(raw)
    is_abs = (
        rel.is_absolute() or raw.startswith("/") or (len(raw) >= 2 and raw[1] == ":")
    )
    if is_abs:
        if not rel.is_absolute():
            raise ValueError(
                f"Unsafe COCO image file_name (absolute path outside allowed roots): {image_file_name!r}"
            )
        resolved_abs = rel.resolve()
        if not _is_within_allowed(resolved_abs):
            raise ValueError(
                f"Unsafe COCO image file_name (absolute path outside allowed roots): {image_file_name!r}"
            )
        return resolved_abs

    if ".." in rel.parts:
        raise ValueError(
            f"Unsafe COCO image file_name (path traversal not allowed): {image_file_name!r}"
        )

    candidates: List[Tuple[Path, Path]] = []
    if images_dir is not None:
        img_root = images_dir.resolve()
        candidates.append((img_root, img_root / rel))
        candidates.append((img_root, img_root / rel.name))

    # Common COCO layouts:
    # - <root>/annotations/train.json + file_name=images/xxx.png
    # - <root>/train/annotations.json + file_name=xxx.png
    candidates.extend(
        [
            (ann_dir, ann_dir / rel),
            (root_dir, root_dir / rel),
            (root_dir, root_dir / "images" / rel),
            (root_dir, root_dir / "images" / rel.name),
            (ann_dir, ann_dir / "images" / rel),
            (ann_dir, ann_dir / "images" / rel.name),
        ]
    )
    for base, candidate in candidates:
        if not (candidate.exists() or candidate.is_symlink()):
            continue
        resolved = candidate.resolve()
        if not resolved.is_relative_to(base):
            raise ValueError(
                f"Unsafe COCO image file_name escapes allowed roots: {image_file_name!r}"
            )
        if resolved.exists():
            return resolved
    # Preserve previous behavior for warning messages while staying confined.
    fallback = (ann_dir / rel).resolve()
    if not _is_within_allowed(fallback):
        raise ValueError(
            f"Unsafe COCO image file_name escapes allowed roots: {image_file_name!r}"
        )
    return fallback


def _sanitize_source_prefix(raw: Optional[str]) -> str:
    text = str(raw or "").strip().replace("\\", "/")
    if not text:
        return ""
    parts = [p for p in text.split("/") if p and p not in {".", ".."}]
    joined = "_".join(parts)
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", joined).strip("._-")
    return cleaned


def _image_target_relative(
    file_name: str, *, image_id: int, source_prefix: Optional[str] = None
) -> Path:
    raw = str(file_name or "").replace("\\", "/")
    # Strip Windows drive-letter prefix (e.g. "C:/foo/bar.png") on POSIX too.
    if len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha():
        raw = raw[2:]
    rel = Path(raw)
    # Keep relative structure when provided by COCO, but strip absolute roots
    # and any parent traversal ('..') segments so writes stay under output_dir.
    if rel.is_absolute():
        rel = Path("images") / rel.name
    safe_parts = [p for p in rel.parts if p not in ("", ".", "..", "/", "\\")]
    rel = Path(*safe_parts) if safe_parts else Path("images") / f"image_{int(image_id)}"
    if not rel.suffix:
        rel = rel.with_suffix(".png")
    # Avoid collisions in flat, duplicated, or multi-source COCO datasets.
    prefix_token = _sanitize_source_prefix(source_prefix)
    if prefix_token:
        return rel.with_name(f"{prefix_token}__{rel.stem}__{int(image_id)}{rel.suffix}")
    return rel.with_name(f"{rel.stem}__{int(image_id)}{rel.suffix}")


def _install_file(src: Path, dst: Path, *, mode: str = "hardlink") -> bool:
    """Install *src* at *dst* without overwriting; return True if newly installed."""
    from annolid.utils.atomic_io import install_file

    existed = dst.exists() or dst.is_symlink()
    install_file(src, dst, mode=mode, overwrite=False)
    return not existed


def _load_coco_components(
    coco_json_path: Path,
) -> tuple[
    List[Dict[str, object]],
    Dict[int, List[Dict[str, object]]],
    Dict[int, Dict[str, object]],
]:
    payload = json.loads(coco_json_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid COCO payload: {coco_json_path}")

    images = payload.get("images")
    annotations = payload.get("annotations")
    categories = payload.get("categories")
    image_list = (
        [img for img in images if isinstance(img, dict)]
        if isinstance(images, list)
        else []
    )
    ann_list = (
        [ann for ann in annotations if isinstance(ann, dict)]
        if isinstance(annotations, list)
        else []
    )
    cat_list = (
        [cat for cat in categories if isinstance(cat, dict)]
        if isinstance(categories, list)
        else []
    )

    categories_by_id: Dict[int, Dict[str, object]] = {}
    for cat in cat_list:
        try:
            cid = int(cat.get("id"))
        except Exception:
            continue
        categories_by_id[cid] = cat

    anns_by_image: Dict[int, List[Dict[str, object]]] = {}
    for ann in ann_list:
        try:
            image_id = int(ann.get("image_id"))
        except Exception:
            continue
        anns_by_image.setdefault(image_id, []).append(ann)
    return image_list, anns_by_image, categories_by_id


def _build_shapes_for_image(
    *,
    image_id: int,
    anns_by_image: Dict[int, List[Dict[str, object]]],
    categories_by_id: Dict[int, Dict[str, object]],
    include_polygons: bool,
    include_keypoints: bool,
    include_bbox_when_missing: bool,
) -> List[Dict[str, object]]:
    shapes: List[Dict[str, object]] = []
    for ann in anns_by_image.get(image_id, []):
        category_id = int(_ensure_float(ann.get("category_id"), default=0))
        category = categories_by_id.get(category_id) or {}
        category_name = str(category.get("name") or f"class_{category_id}")
        keypoint_names = (
            [str(x) for x in category.get("keypoints", [])]
            if isinstance(category.get("keypoints"), list)
            else None
        )
        raw_ann_id = ann.get("id")
        group_id: Optional[int] = None
        if raw_ann_id is not None and not isinstance(raw_ann_id, bool):
            try:
                parsed_gid = int(raw_ann_id)
                group_id = parsed_gid
            except (TypeError, ValueError):
                group_id = None

        extra_meta: Dict[str, object] = {}
        if ann.get("is_body_part"):
            extra_meta["is_body_part"] = True
            if ann.get("parent_instance"):
                extra_meta["parent_instance"] = str(ann["parent_instance"])
        raw_score = ann.get("score")
        if (
            isinstance(raw_score, (int, float))
            and not isinstance(raw_score, bool)
            and math.isfinite(float(raw_score))
        ):
            extra_meta["score"] = float(raw_score)

        segmentation = ann.get("segmentation")
        polygons = _segmentation_polygons(segmentation)
        emitted_polygons = bool(include_polygons and polygons)
        if emitted_polygons:
            for poly in polygons:
                shape_dict: Dict[str, object] = {
                    "label": category_name,
                    "points": poly,
                    "group_id": group_id,
                    "shape_type": "polygon",
                    "flags": {},
                }
                if extra_meta:
                    shape_dict.update(extra_meta)
                shapes.append(shape_dict)

        if include_bbox_when_missing and not emitted_polygons:
            bbox = ann.get("bbox")
            if isinstance(bbox, list):
                rect = _bbox_to_rect_points(bbox)
                if rect is not None:
                    shape_dict = {
                        "label": category_name,
                        "points": rect,
                        "group_id": group_id,
                        "shape_type": "rectangle",
                        "flags": {},
                    }
                    if extra_meta:
                        shape_dict.update(extra_meta)
                    shapes.append(shape_dict)

        if include_keypoints:
            shapes.extend(
                _keypoint_shapes(
                    ann.get("keypoints"),
                    keypoint_names=keypoint_names,
                    group_id=group_id,
                )
            )
    return shapes


def _pose_schema_from_categories(
    categories_by_id: Dict[int, Dict[str, object]],
    *,
    infer_symmetry: bool = True,
) -> Optional[PoseSchema]:
    """Extract a ``PoseSchema`` from COCO category ``keypoints`` and ``skeleton``."""
    keypoints: List[str] = []
    edges: List[Tuple[str, str]] = []
    for cid in sorted(categories_by_id.keys()):
        cat = categories_by_id[cid]
        schema = PoseSchema.from_coco_category(cat, infer_symmetry=False)
        for kp in schema.keypoints:
            if kp not in keypoints:
                keypoints.append(kp)
        edges.extend(schema.edges)
    if not keypoints:
        return None
    clean_edges = dedup_undirected_pairs(edges)
    sym = PoseSchema.infer_symmetry_pairs(keypoints) if infer_symmetry else []
    return PoseSchema(
        version="1.0",
        keypoints=keypoints,
        edges=clean_edges,
        symmetry_pairs=sym,
    )


def extract_pose_schema_from_coco(
    coco_json_path: Path | str,
    *,
    infer_symmetry: bool = True,
) -> Optional[PoseSchema]:
    """Extract an Annolid ``PoseSchema`` from a COCO annotations JSON file."""
    path = Path(coco_json_path).expanduser().resolve()
    _images, _anns, categories_by_id = _load_coco_components(path)
    return _pose_schema_from_categories(categories_by_id, infer_symmetry=infer_symmetry)


def _convert_coco_json(
    coco_json_path: Path | str,
    *,
    output_dir: Path | str,
    images_dir: Optional[Path | str] = None,
    include_polygons: bool = True,
    include_keypoints: bool = True,
    include_bbox_when_missing: bool = True,
    save_json_with_image: bool,
    link_mode: str = "hardlink",
    write_pose_schema: bool = False,
    source_prefix: Optional[str] = None,
) -> Dict[str, int]:
    """Shared COCO->LabelMe converter for both dataset and legacy layouts."""

    coco_json_path = Path(coco_json_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    images_dir_path = (
        Path(images_dir).expanduser().resolve() if images_dir is not None else None
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    image_list, anns_by_image, categories_by_id = _load_coco_components(coco_json_path)

    converted = 0
    missing_images = 0
    shapes_total = 0
    copied_images = 0

    stem_counts: Dict[str, int] = {}
    if not save_json_with_image:
        for image in image_list:
            raw_name = str(image.get("file_name") or "").strip().replace("\\", "/")
            if not raw_name:
                continue
            stem_key = Path(raw_name).stem
            stem_counts[stem_key] = stem_counts.get(stem_key, 0) + 1
    used_out_jsons: set[Path] = set()

    for image in image_list:
        try:
            image_id = int(image.get("id"))
        except Exception:
            continue

        file_name = str(image.get("file_name") or "").strip()
        if not file_name:
            continue
        resolved_image = _resolve_image_path(
            file_name, coco_json_path=coco_json_path, images_dir=images_dir_path
        )
        if not resolved_image.exists():
            missing_images += 1
            logger.warning("Image file missing for COCO record: %s", resolved_image)
            continue

        if save_json_with_image:
            rel_target = _image_target_relative(
                file_name, image_id=image_id, source_prefix=source_prefix
            )
            target_image = (output_dir / rel_target).resolve()
            if not target_image.is_relative_to(output_dir):
                raise ValueError(
                    f"Refusing to write image outside output_dir: {target_image}"
                )
            if _install_file(resolved_image, target_image, mode=link_mode):
                copied_images += 1
        else:
            target_image = resolved_image

        image_width = int(_ensure_float(image.get("width"), default=0))
        image_height = int(_ensure_float(image.get("height"), default=0))
        if image_width <= 0 or image_height <= 0:
            try:
                from annolid.datasets._utils import probe_image_size

                image_width, image_height = probe_image_size(target_image)
            except Exception:
                image_width, image_height = 0, 0
                from PIL import Image as PILImage

                with PILImage.open(target_image) as pil:
                    image_width, image_height = pil.size
            except (ImportError, OSError, ValueError, RuntimeError):
                logger.debug(
                    "Failed to read image dimensions from %s",
                    target_image,
                    exc_info=True,
                )

        shapes = _build_shapes_for_image(
            image_id=image_id,
            anns_by_image=anns_by_image,
            categories_by_id=categories_by_id,
            include_polygons=include_polygons,
            include_keypoints=include_keypoints,
            include_bbox_when_missing=include_bbox_when_missing,
        )
        if save_json_with_image:
            out_json = target_image.with_suffix(".json")
            image_path = target_image.name
        else:
            normalized_rel = Path(file_name.replace("\\", "/"))
            stem = normalized_rel.stem or f"image_{image_id}"
            candidate = output_dir / f"{stem}.json"
            if stem_counts.get(stem, 0) > 1 or candidate in used_out_jsons:
                parent_parts = [
                    p
                    for p in normalized_rel.parent.parts
                    if p not in ("", ".", "..", "/", "\\")
                ]
                prefix = "_".join(parent_parts)
                base_name = f"{prefix}_{stem}" if prefix else stem
                candidate = output_dir / f"{base_name}__{image_id}.json"
                suffix_idx = 2
                while candidate in used_out_jsons:
                    candidate = (
                        output_dir / f"{base_name}__{image_id}_{suffix_idx}.json"
                    )
                    suffix_idx += 1
            out_json = candidate
            used_out_jsons.add(out_json)
            image_path = str(resolved_image)

        labelme_payload = {
            "version": "5.0.1",
            "flags": {},
            "shapes": shapes,
            "imagePath": image_path,
            "imageData": None,
            "imageHeight": image_height,
            "imageWidth": image_width,
        }
        atomic_write_json(out_json, labelme_payload, indent=2)
        converted += 1
        shapes_total += len(shapes)

    pose_schema_written = 0
    if write_pose_schema and include_keypoints:
        schema = _pose_schema_from_categories(categories_by_id)
        if schema is not None:
            schema.save(output_dir / "pose_schema.json")
            pose_schema_written = 1

    result = {
        "images_total": len(image_list),
        "converted_images": int(converted),
        "missing_images": int(missing_images),
        "shapes_total": int(shapes_total),
        "copied_images": int(copied_images),
    }
    if pose_schema_written:
        result["pose_schema_written"] = pose_schema_written
    return result


def convert_coco_json_to_labelme(
    coco_json_path: Path | str,
    *,
    output_dir: Path | str,
    images_dir: Optional[Path | str] = None,
    include_polygons: bool = True,
    include_keypoints: bool = True,
    include_bbox_when_missing: bool = True,
    save_json_with_image: bool = True,
    link_mode: str = "hardlink",
    write_pose_schema: bool = False,
    source_prefix: Optional[str] = None,
) -> Dict[str, int]:
    """Convert one COCO JSON into LabelMe JSON files.

    By default (`save_json_with_image=True`) this creates a LabelMe dataset
    layout where each output image and sidecar JSON live together.
    """
    return _convert_coco_json(
        coco_json_path,
        output_dir=output_dir,
        images_dir=images_dir,
        include_polygons=include_polygons,
        include_keypoints=include_keypoints,
        include_bbox_when_missing=include_bbox_when_missing,
        save_json_with_image=save_json_with_image,
        link_mode=link_mode,
        write_pose_schema=write_pose_schema,
        source_prefix=source_prefix,
    )


def convert_coco_json_to_labelme_dataset(
    coco_json_path: Path | str,
    *,
    output_dir: Path | str,
    images_dir: Optional[Path | str] = None,
    include_polygons: bool = True,
    include_keypoints: bool = True,
    include_bbox_when_missing: bool = True,
    link_mode: str = "hardlink",
    write_pose_schema: bool = False,
    source_prefix: Optional[str] = None,
) -> Dict[str, int]:
    """Convert one COCO JSON into a LabelMe dataset with sidecar JSON next to images."""
    return convert_coco_json_to_labelme(
        coco_json_path,
        output_dir=output_dir,
        images_dir=images_dir,
        include_polygons=include_polygons,
        include_keypoints=include_keypoints,
        include_bbox_when_missing=include_bbox_when_missing,
        save_json_with_image=True,
        link_mode=link_mode,
        write_pose_schema=write_pose_schema,
        source_prefix=source_prefix,
    )


class COCO2Labeme:
    """Backward-compatible wrapper for converting COCO JSON(s) to LabelMe."""

    def __init__(self, annotations: str, images_dir: str) -> None:
        self.annotations = annotations
        self.images_dir = images_dir

    def get_annos(self) -> List[str]:
        return sorted(str(p) for p in Path(self.annotations).glob("*.json"))

    def parse_coco_json(self, json_file: str) -> Dict[str, object]:
        return json.loads(Path(json_file).read_text(encoding="utf-8"))

    def to_labelme(self, json_data: Dict[str, object]) -> None:
        # Preserve legacy API: conversion requires file path context, so prefer convert().
        raise NotImplementedError("Use convert() with on-disk COCO JSON files.")

    def convert(self) -> None:
        for jf in self.get_annos():
            convert_coco_json_to_labelme(
                jf,
                output_dir=self.images_dir,
                images_dir=self.images_dir,
                save_json_with_image=False,
            )
            logger.info("Finished %s.", jf)


def _is_valid_coco_json_candidate(path: Path) -> bool:
    if path.name.lower().startswith("pose_schema") or path.name.lower() in {
        "project.annolid.json",
        "dataset_summary.json",
        "split_manifest.json",
    }:
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    return (
        isinstance(payload, dict)
        and isinstance(payload.get("images"), list)
        and isinstance(payload.get("annotations"), list)
    )


def convert_coco_dir_to_labelme(
    annotations_dir: Path | str,
    *,
    output_dir: Path | str,
    images_dir: Optional[Path | str] = None,
) -> List[Dict[str, int]]:
    """Convert all COCO JSON files in a directory to LabelMe."""
    annotations_dir = Path(annotations_dir).expanduser().resolve()
    results: List[Dict[str, int]] = []
    coco_jsons = [
        p
        for p in sorted(annotations_dir.glob("*.json"))
        if p.is_file() and _is_valid_coco_json_candidate(p)
    ]
    for coco_json in coco_jsons:
        prefix = (
            _sanitize_source_prefix(coco_json.stem) if len(coco_jsons) > 1 else None
        )
        results.append(
            convert_coco_json_to_labelme(
                coco_json,
                output_dir=output_dir,
                images_dir=images_dir,
                save_json_with_image=False,
                source_prefix=prefix,
            )
        )
    return results


def convert_coco_annotations_dir_to_labelme_dataset(
    annotations_dir: Path | str,
    *,
    output_dir: Path | str,
    images_dir: Optional[Path | str] = None,
    recursive: bool = True,
    link_mode: str = "hardlink",
    write_pose_schema: bool = False,
) -> Dict[str, int]:
    """Convert all COCO JSON files under annotations_dir into one LabelMe dataset.

    Output contains images and sidecar LabelMe JSON files together.
    """
    annotations_dir = Path(annotations_dir).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    globber = annotations_dir.rglob if recursive else annotations_dir.glob
    coco_jsons = [
        p
        for p in sorted(globber("*.json"))
        if p.is_file() and _is_valid_coco_json_candidate(p)
    ]

    totals = {
        "json_files_total": len(coco_jsons),
        "images_total": 0,
        "converted_images": 0,
        "missing_images": 0,
        "shapes_total": 0,
        "copied_images": 0,
    }
    merged_keypoints: List[str] = []
    merged_edges: List[Tuple[str, str]] = []
    used_prefixes: set[str] = set()
    for coco_json in coco_jsons:
        try:
            rel_coco = coco_json.resolve().relative_to(annotations_dir)
            base_prefix = _sanitize_source_prefix(str(rel_coco.with_suffix("")))
        except ValueError:
            base_prefix = _sanitize_source_prefix(coco_json.stem)
        if not base_prefix:
            base_prefix = "coco"
        prefix = base_prefix
        suffix_idx = 2
        while prefix in used_prefixes:
            prefix = f"{base_prefix}_{suffix_idx}"
            suffix_idx += 1
        used_prefixes.add(prefix)

        summary = convert_coco_json_to_labelme_dataset(
            coco_json,
            output_dir=output_dir,
            images_dir=images_dir,
            link_mode=link_mode,
            write_pose_schema=False,
            source_prefix=prefix,
        )
        totals["images_total"] += int(summary.get("images_total", 0))
        totals["converted_images"] += int(summary.get("converted_images", 0))
        totals["missing_images"] += int(summary.get("missing_images", 0))
        totals["shapes_total"] += int(summary.get("shapes_total", 0))
        totals["copied_images"] += int(summary.get("copied_images", 0))
        if write_pose_schema:
            extracted = extract_pose_schema_from_coco(coco_json, infer_symmetry=False)
            if extracted is not None:
                for kp in extracted.keypoints:
                    if kp not in merged_keypoints:
                        merged_keypoints.append(kp)
                merged_edges.extend(extracted.edges)

    if write_pose_schema and merged_keypoints:
        schema = PoseSchema(
            version="1.0",
            keypoints=merged_keypoints,
            edges=dedup_undirected_pairs(merged_edges),
            symmetry_pairs=PoseSchema.infer_symmetry_pairs(merged_keypoints),
        )
        schema.save(output_dir / "pose_schema.json")
        totals["pose_schema_written"] = 1
    return totals
