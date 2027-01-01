"""Shared Sim-to-Real dataset export, split, LabelMe, COCO, YOLO, and preview helpers.

Provides deterministic source-group train/val splitting (preventing oversampled
real-frame leakage across splits), safe filename stem sanitization, polygon/bbox
conversion, LabelMe JSON loading/building, Ultralytics YOLO and COCO Keypoints /
COCO-Seg writers, PoseSchema export, and annotated preview generation.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
from typing import Any, Callable, Mapping, Optional, Sequence

import cv2
import numpy as np
import yaml

from annolid.annotation.pose_schema import PoseSchema
from annolid.data.body_part_dataset import write_coco_seg_split
from annolid.utils.logger import logger

from .flybody_render_worker import FLY_PART_ID_TO_NAME
from .models import (
    FLY_KEYPOINT_NAMES,
    MOUSE_FINE_PART_NAMES,
    MOUSE_HIERARCHICAL_PART_NAMES,
    MOUSE_SEMANTIC_PART_NAMES,
    RAT_KEYPOINT_NAMES,
    SimDatasetArtifact,
    SimDatasetConfig,
    get_mouse_pose_schema_spec,
)

__all__ = [
    "FLY_FLIP_IDX",
    "LogCallback",
    "MOUSE_COARSE_ID_TO_NAME",
    "MOUSE_FLIP_IDX",
    "RAT_FLIP_IDX",
    "bbox_from_polygons",
    "build_labelme_json",
    "export_coco_keypoints_dataset",
    "export_coco_seg_dataset",
    "export_yolo_dataset",
    "finalize_generated_dataset",
    "load_real_labelme_records",
    "mask_to_polygons",
    "resolve_species_pose_spec",
    "sanitize_stem_token",
    "split_records_by_source_group",
    "write_pose_schema_files",
    "write_preview_assets",
]

LogCallback = Optional[Callable[[str], None]]

MOUSE_COARSE_ID_TO_NAME: dict[int, str] = {
    1: "head",
    2: "torso",
    3: "limbs",
    4: "tail",
}

MOUSE_FLIP_IDX: list[int] = [0, 2, 1, 3, 4, 5, 6, 8, 7, 10, 9, 11, 12]
FLY_FLIP_IDX: list[int] = [0, 1, 2, 4, 3, 6, 5, 8, 7, 10, 9]
RAT_FLIP_IDX: list[int] = [0, 1, 3, 2, 4, 5, 6, 7, 8, 9, 10, 11, 13, 12, 15, 14]


def _emit(cb: LogCallback, msg: str) -> None:
    if cb is not None:
        try:
            cb(msg)
        except Exception as exc:
            logger.debug("Sim2Real log callback raised: %s", exc, exc_info=True)


def sanitize_stem_token(value: Any, fallback: str = "scene") -> str:
    """Sanitize scenario/behavior/stem tokens so filenames never contain path separators or traversal."""
    raw = str(value or "").strip()
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-")
    if not cleaned or cleaned in {".", ".."}:
        return fallback
    return cleaned


def mask_to_polygons(
    binary_mask: np.ndarray,
    *,
    min_area: float = 14.0,
    max_polygons: int = 3,
    epsilon_frac: float = 0.004,
) -> list[list[list[float]]]:
    """Convert a binary uint8/bool mask into simplified LabelMe/YOLO polygon point lists."""
    mask_u8 = (np.asarray(binary_mask) > 0).astype(np.uint8) * 255
    if int(np.count_nonzero(mask_u8)) < int(min_area):
        return []
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    scored = sorted(
        ((cv2.contourArea(c), c) for c in contours),
        key=lambda item: item[0],
        reverse=True,
    )
    polys: list[list[list[float]]] = []
    for area, contour in scored:
        if area < min_area or len(polys) >= max_polygons:
            continue
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, max(0.8, epsilon_frac * peri), True)
        pts = approx.reshape(-1, 2)
        if len(pts) < 3:
            pts = contour.reshape(-1, 2)
        if len(pts) < 3:
            continue
        polys.append([[round(float(x), 2), round(float(y), 2)] for x, y in pts])
    return polys


def bbox_from_polygons(
    polys: Sequence[Sequence[Sequence[float]]], width: int, height: int
) -> tuple[float, float, float, float] | None:
    """Compute clipped ``(x0, y0, x1, y1)`` bounding box from polygon point sequences."""
    xs = [float(pt[0]) for poly in polys for pt in poly]
    ys = [float(pt[1]) for poly in polys for pt in poly]
    if not xs or not ys:
        return None
    x0 = max(0.0, min(xs))
    y0 = max(0.0, min(ys))
    x1 = min(float(width), max(xs))
    y1 = min(float(height), max(ys))
    if x1 <= x0 + 1.0 or y1 <= y0 + 1.0:
        return None
    return x0, y0, x1, y1


def build_labelme_json(
    *,
    image_filename: str,
    width: int,
    height: int,
    instances: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Build an Annolid/LabelMe-compatible annotation payload from structured instances."""
    shapes: list[dict[str, Any]] = []
    for inst in instances:
        group_id = int(inst["group_id"])
        inst_label = str(inst["label"])
        for poly in inst.get("polygons") or []:
            shapes.append(
                {
                    "label": inst_label,
                    "points": poly,
                    "group_id": group_id,
                    "shape_type": "polygon",
                    "flags": {},
                }
            )
        for part_name, part_polys in (inst.get("parts") or {}).items():
            for poly in part_polys:
                shapes.append(
                    {
                        "label": f"{inst_label}_{part_name}",
                        "points": poly,
                        "group_id": group_id,
                        "shape_type": "polygon",
                        "flags": {
                            "body_part": True,
                            "part_name": str(part_name),
                            "parent_instance": inst_label,
                        },
                    }
                )
        for kp in inst.get("keypoints") or []:
            vis = int(kp.get("v", 2))
            if vis <= 0:
                continue
            kp_name = str(kp["name"])
            shapes.append(
                {
                    "label": f"{inst_label}_{kp_name}",
                    "display_label": kp_name,
                    "instance_label": inst_label,
                    "kp_visibility": vis,
                    "points": [[float(kp["x"]), float(kp["y"])]],
                    "group_id": group_id,
                    "shape_type": "point",
                    "flags": {
                        "kp_visible": vis >= 2,
                        "kp_occluded": vis == 1,
                    },
                }
            )
    return {
        "version": "5.0.1",
        "flags": {},
        "shapes": shapes,
        "imagePath": image_filename,
        "imageData": None,
        "imageHeight": int(height),
        "imageWidth": int(width),
    }


def resolve_species_pose_spec(
    species: str, pose_schema: str = "mouse13"
) -> tuple[list[str], list[int], list[list[int]]]:
    """Return ``(keypoint_names, flip_idx, skeleton_edges)`` for a species and pose schema."""
    sp = str(species or "mouse").strip().lower()
    if sp == "fly":
        kps = list(FLY_KEYPOINT_NAMES)
        edges = [
            [1, 2],
            [2, 3],
            [2, 4],
            [2, 5],
            [2, 6],
            [2, 7],
            [2, 8],
            [2, 9],
            [2, 10],
            [2, 11],
        ]
        return kps, list(FLY_FLIP_IDX), edges
    if sp == "rat":
        kps = list(RAT_KEYPOINT_NAMES)
        edges = [
            [1, 2],
            [2, 3],
            [2, 4],
            [2, 5],
            [5, 6],
            [6, 7],
            [7, 8],
            [8, 9],
            [9, 10],
            [10, 11],
            [11, 12],
            [6, 13],
            [6, 14],
            [9, 15],
            [9, 16],
        ]
        return kps, list(RAT_FLIP_IDX), edges
    spec = get_mouse_pose_schema_spec(pose_schema)
    return list(spec["keypoints"]), list(spec["flip_idx"]), list(spec["skeleton"])


def split_records_by_source_group(
    records: Sequence[Mapping[str, Any]],
    *,
    val_fraction: float,
    seed: int,
) -> tuple[set[int], set[int]]:
    """Deterministically assign source groups to val without leaking oversampled duplicates.

    Returns ``(val_indices, skipped_val_duplicate_indices)`` so only a single canonical
    copy of each validation source group enters ``val`` and zero copies enter ``train``.
    """
    group_order: list[str] = []
    group_to_indices: dict[str, list[int]] = {}
    for idx, rec in enumerate(records):
        gkey = str(rec.get("source_group") or rec.get("image_path") or f"idx_{idx}")
        if gkey not in group_to_indices:
            group_order.append(gkey)
            group_to_indices[gkey] = []
        group_to_indices[gkey].append(idx)

    n_groups = len(group_order)
    rng = np.random.default_rng(int(seed))
    perm = np.arange(n_groups)
    rng.shuffle(perm)
    n_val_groups = (
        max(1, int(round(n_groups * float(np.clip(val_fraction, 0.05, 0.5)))))
        if n_groups >= 2
        else 0
    )
    val_groups = {group_order[i] for i in perm[:n_val_groups].tolist()}
    val_set: set[int] = set()
    skipped_val_duplicates: set[int] = set()
    for gkey in val_groups:
        g_indices = group_to_indices[gkey]
        val_set.add(g_indices[0])
        skipped_val_duplicates.update(g_indices[1:])
    return val_set, skipped_val_duplicates


def export_yolo_dataset(
    records: Sequence[dict[str, Any]],
    *,
    yolo_dir: Path,
    task: str,
    export_level: str,
    species: str,
    pose_schema: str = "mouse13",
    val_fraction: float,
    seed: int,
) -> tuple[Path, list[str], list[str], list[dict[str, Any]], list[dict[str, Any]], str]:
    """Export portable Ultralytics YOLO seg/pose/detect dataset with relative data.yaml."""
    if yolo_dir.exists():
        shutil.rmtree(yolo_dir)
    for split in ("train", "val"):
        (yolo_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (yolo_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    task_norm = str(task or "yolo_seg").strip().lower()
    level_norm = str(export_level or "instances").strip().lower()
    species_cls = (
        "fly" if species == "fly" else ("rat" if species == "rat" else "mouse")
    )
    keypoint_names, flip_idx, _skeleton = resolve_species_pose_spec(
        species, pose_schema
    )

    # Collect deterministic class list.
    class_set: list[str] = []

    def _register_class(name: str) -> int:
        if name not in class_set:
            class_set.append(name)
        return class_set.index(name)

    if task_norm == "yolo_pose":
        _register_class(species_cls)
    elif level_norm == "fine_parts" and species == "mouse":
        for p_name in MOUSE_FINE_PART_NAMES:
            _register_class(p_name)
    elif level_norm == "semantic_parts" and species == "mouse":
        for p_name in MOUSE_SEMANTIC_PART_NAMES:
            _register_class(p_name)
    elif level_norm == "hierarchical_parts" and species == "mouse":
        for p_name in MOUSE_HIERARCHICAL_PART_NAMES:
            _register_class(p_name)
    elif level_norm == "parts":
        part_order = (
            list(FLY_PART_ID_TO_NAME.values())
            if species == "fly"
            else list(MOUSE_COARSE_ID_TO_NAME.values())
        )
        for p_name in part_order:
            _register_class(p_name)
    else:
        _register_class(species_cls)

    val_set, skipped_val_duplicates = split_records_by_source_group(
        records,
        val_fraction=val_fraction,
        seed=seed,
    )

    train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []
    has_semantic_masks = False

    part_levels = {"parts", "fine_parts", "semantic_parts", "hierarchical_parts"}

    for idx, rec in enumerate(records):
        if idx in skipped_val_duplicates:
            continue
        split = "val" if idx in val_set else "train"
        if split == "val":
            val_records.append(rec)
        else:
            train_records.append(rec)

        src_img = Path(rec["image_path"])
        w = int(rec["width"])
        h = int(rec["height"])
        stem = sanitize_stem_token(rec.get("stem"), f"frame_{idx:04d}")
        dst_img = yolo_dir / "images" / split / f"{stem}{src_img.suffix}"
        shutil.copy2(src_img, dst_img)

        sem_src = rec.get("semantic_mask_path")
        if sem_src and Path(str(sem_src)).is_file():
            sem_split_dir = yolo_dir / "semantic_masks" / split
            sem_split_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(str(sem_src)), sem_split_dir / f"{stem}.png")
            has_semantic_masks = True

        label_lines: list[str] = []
        for inst in rec.get("instances") or []:
            if task_norm == "yolo_pose":
                cls_name = species_cls
                cls_id = _register_class(cls_name)
                bbox = bbox_from_polygons(inst.get("polygons") or [], w, h)
                if bbox is None:
                    # Derive bounding box from visible keypoints if polygon is absent (e.g. real keypoint-only labels)
                    vis_kps = [
                        kp
                        for kp in (inst.get("keypoints") or [])
                        if int(kp.get("v", 0)) > 0
                    ]
                    if vis_kps:
                        xs = [float(kp["x"]) for kp in vis_kps]
                        ys = [float(kp["y"]) for kp in vis_kps]
                        pad = max(6.0, 0.02 * min(w, h))
                        x0 = max(0.0, min(xs) - pad)
                        y0 = max(0.0, min(ys) - pad)
                        x1 = min(float(w), max(xs) + pad)
                        y1 = min(float(h), max(ys) + pad)
                        if x1 > x0 + 1.0 and y1 > y0 + 1.0:
                            bbox = (x0, y0, x1, y1)
                if bbox is None:
                    continue
                x0, y0, x1, y1 = bbox
                cx = ((x0 + x1) * 0.5) / float(w)
                cy = ((y0 + y1) * 0.5) / float(h)
                bw = (x1 - x0) / float(w)
                bh = (y1 - y0) / float(h)
                kp_by_name = {str(k["name"]): k for k in (inst.get("keypoints") or [])}
                kp_tokens: list[str] = []
                for kp_name in keypoint_names:
                    kp = kp_by_name.get(kp_name)
                    if kp is None or int(kp.get("v", 0)) <= 0:
                        kp_tokens.extend(["0.000000", "0.000000", "0"])
                    else:
                        kx = float(np.clip(float(kp["x"]) / float(w), 0.0, 1.0))
                        ky = float(np.clip(float(kp["y"]) / float(h), 0.0, 1.0))
                        kv = int(np.clip(int(kp.get("v", 2)), 0, 2))
                        kp_tokens.extend([f"{kx:.6f}", f"{ky:.6f}", str(kv)])
                label_lines.append(
                    f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} "
                    + " ".join(kp_tokens)
                )
            elif task_norm == "yolo_detect":
                if level_norm in part_levels:
                    if level_norm == "hierarchical_parts":
                        bbox = bbox_from_polygons(inst.get("polygons") or [], w, h)
                        if bbox is not None:
                            cls_name = str(inst.get("class_name") or species_cls)
                            cls_id = _register_class(cls_name)
                            x0, y0, x1, y1 = bbox
                            label_lines.append(
                                f"{cls_id} {((x0 + x1) * 0.5) / w:.6f} {((y0 + y1) * 0.5) / h:.6f} "
                                f"{(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"
                            )
                    for part_name, part_polys in (inst.get("parts") or {}).items():
                        bbox = bbox_from_polygons(part_polys, w, h)
                        if bbox is None:
                            continue
                        cls_id = _register_class(str(part_name))
                        x0, y0, x1, y1 = bbox
                        label_lines.append(
                            f"{cls_id} {((x0 + x1) * 0.5) / w:.6f} {((y0 + y1) * 0.5) / h:.6f} "
                            f"{(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"
                        )
                else:
                    bbox = bbox_from_polygons(inst.get("polygons") or [], w, h)
                    if bbox is not None:
                        cls_name = str(inst.get("class_name") or species_cls)
                        cls_id = _register_class(cls_name)
                        x0, y0, x1, y1 = bbox
                        label_lines.append(
                            f"{cls_id} {((x0 + x1) * 0.5) / w:.6f} {((y0 + y1) * 0.5) / h:.6f} "
                            f"{(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"
                        )
            else:
                # Default: yolo_seg (polygon segmentation)
                if level_norm in part_levels:
                    if level_norm == "hierarchical_parts":
                        cls_name = str(inst.get("class_name") or species_cls)
                        cls_id = _register_class(cls_name)
                        for poly in inst.get("polygons") or []:
                            if len(poly) < 3:
                                continue
                            coords = " ".join(
                                f"{float(np.clip(pt[0] / w, 0.0, 1.0)):.6f} "
                                f"{float(np.clip(pt[1] / h, 0.0, 1.0)):.6f}"
                                for pt in poly
                            )
                            label_lines.append(f"{cls_id} {coords}")
                    for part_name, part_polys in (inst.get("parts") or {}).items():
                        cls_id = _register_class(str(part_name))
                        for poly in part_polys:
                            if len(poly) < 3:
                                continue
                            coords = " ".join(
                                f"{float(np.clip(pt[0] / w, 0.0, 1.0)):.6f} "
                                f"{float(np.clip(pt[1] / h, 0.0, 1.0)):.6f}"
                                for pt in poly
                            )
                            label_lines.append(f"{cls_id} {coords}")
                else:
                    cls_name = str(inst.get("class_name") or species_cls)
                    cls_id = _register_class(cls_name)
                    for poly in inst.get("polygons") or []:
                        if len(poly) < 3:
                            continue
                        coords = " ".join(
                            f"{float(np.clip(pt[0] / w, 0.0, 1.0)):.6f} "
                            f"{float(np.clip(pt[1] / h, 0.0, 1.0)):.6f}"
                            for pt in poly
                        )
                        label_lines.append(f"{cls_id} {coords}")

        lbl_path = yolo_dir / "labels" / split / f"{stem}.txt"
        lbl_path.write_text(
            ("\n".join(label_lines) + "\n") if label_lines else "",
            encoding="utf-8",
        )

    data_yaml_payload: dict[str, Any] = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(class_set)},
    }
    if task_norm == "yolo_pose":
        data_yaml_payload["kpt_shape"] = [len(keypoint_names), 3]
        data_yaml_payload["keypoint_names"] = list(keypoint_names)
        data_yaml_payload["flip_idx"] = flip_idx

    data_yaml_path = yolo_dir / "data.yaml"
    data_yaml_path.write_text(
        yaml.safe_dump(data_yaml_payload, sort_keys=False), encoding="utf-8"
    )
    sem_dir_str = str(yolo_dir / "semantic_masks") if has_semantic_masks else ""
    return (
        data_yaml_path,
        class_set,
        keypoint_names,
        train_records,
        val_records,
        sem_dir_str,
    )


def export_coco_keypoints_dataset(
    *,
    train_records: Sequence[dict[str, Any]],
    val_records: Sequence[dict[str, Any]],
    coco_dir: Path,
    species: str,
    pose_schema: str,
) -> tuple[Path, Path]:
    """Export COCO Keypoints layout compatible with both `keypoint_rcnn` and `dino_kpseg`."""
    if coco_dir.exists():
        shutil.rmtree(coco_dir)
    species_cls = (
        "fly" if species == "fly" else ("rat" if species == "rat" else "mouse")
    )
    keypoint_names, flip_idx, skeleton = resolve_species_pose_spec(species, pose_schema)

    categories = [
        {
            "id": 1,
            "name": species_cls,
            "supercategory": "animal",
            "keypoints": list(keypoint_names),
            "skeleton": skeleton,
        }
    ]

    def _write_split(split_name: str, recs: Sequence[dict[str, Any]]) -> Path:
        split_dir = coco_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        images: list[dict[str, Any]] = []
        annotations: list[dict[str, Any]] = []
        ann_id = 1
        for img_idx, rec in enumerate(recs, start=1):
            src_img = Path(rec["image_path"])
            w = int(rec["width"])
            h = int(rec["height"])
            safe_stem = sanitize_stem_token(rec.get("stem"), f"frame_{img_idx:04d}")
            fname = f"{safe_stem}{src_img.suffix}"
            shutil.copy2(src_img, split_dir / fname)
            images.append(
                {
                    "id": img_idx,
                    "file_name": fname,
                    "width": w,
                    "height": h,
                }
            )
            for inst in rec.get("instances") or []:
                kp_by_name = {str(k["name"]): k for k in (inst.get("keypoints") or [])}
                flat_kps: list[float] = []
                num_vis = 0
                vis_xs: list[float] = []
                vis_ys: list[float] = []
                for kp_name in keypoint_names:
                    kp = kp_by_name.get(kp_name)
                    if kp is None or int(kp.get("v", 0)) <= 0:
                        flat_kps.extend([0.0, 0.0, 0])
                    else:
                        kx = round(float(np.clip(float(kp["x"]), 0.0, float(w))), 2)
                        ky = round(float(np.clip(float(kp["y"]), 0.0, float(h))), 2)
                        kv = int(np.clip(int(kp.get("v", 2)), 0, 2))
                        flat_kps.extend([kx, ky, kv])
                        if kv > 0:
                            num_vis += 1
                            vis_xs.append(kx)
                            vis_ys.append(ky)
                bbox = bbox_from_polygons(inst.get("polygons") or [], w, h)
                if bbox is None and vis_xs:
                    pad = max(6.0, 0.02 * min(w, h))
                    bbox = (
                        max(0.0, min(vis_xs) - pad),
                        max(0.0, min(vis_ys) - pad),
                        min(float(w), max(vis_xs) + pad),
                        min(float(h), max(vis_ys) + pad),
                    )
                if bbox is None:
                    continue
                x0, y0, x1, y1 = bbox
                bw = max(1.0, x1 - x0)
                bh = max(1.0, y1 - y0)
                segs = [
                    [float(c) for pt in poly for c in pt]
                    for poly in (inst.get("polygons") or [])
                    if len(poly) >= 3
                ]
                poly_area = 0.0
                for seg in segs:
                    if len(seg) >= 6:
                        pts_arr = np.asarray(seg, dtype=np.float32).reshape(-1, 2)
                        poly_area += abs(float(cv2.contourArea(pts_arr)))
                ann_area = poly_area if poly_area > 0.0 else (bw * bh)
                annotations.append(
                    {
                        "id": ann_id,
                        "image_id": img_idx,
                        "category_id": 1,
                        "bbox": [
                            round(x0, 2),
                            round(y0, 2),
                            round(bw, 2),
                            round(bh, 2),
                        ],
                        "area": round(ann_area, 2),
                        "iscrowd": 0,
                        "segmentation": segs,
                        "keypoints": flat_kps,
                        "num_keypoints": num_vis,
                        "track_id": int(inst.get("group_id") or 1),
                    }
                )
                ann_id += 1
        ann_path = split_dir / "annotations.json"
        payload = {
            "info": {
                "description": f"Annolid Sim-to-Real {species} 3D pose keypoints ({pose_schema})",
                "version": "1.0",
            },
            "licenses": [],
            "categories": categories,
            "images": images,
            "annotations": annotations,
        }
        from annolid.utils.atomic_io import atomic_write_text

        atomic_write_text(
            ann_path, json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        return ann_path

    _write_split("train", train_records)
    _write_split("valid", val_records)

    spec_payload = {
        "format": "coco",
        "path": ".",
        "image_root": ".",
        "train": "train/annotations.json",
        "val": "valid/annotations.json",
        "kpt_shape": [len(keypoint_names), 3],
        "keypoint_names": list(keypoint_names),
        "flip_idx": flip_idx,
    }
    coco_spec_path = coco_dir / "coco_spec.yaml"
    from annolid.utils.atomic_io import atomic_write_text

    atomic_write_text(
        coco_spec_path,
        yaml.safe_dump(spec_payload, sort_keys=False),
        encoding="utf-8",
    )
    return coco_dir, coco_spec_path


def export_coco_seg_dataset(
    *,
    train_records: Sequence[dict[str, Any]],
    val_records: Sequence[dict[str, Any]],
    coco_dir: Path,
    class_names: Sequence[str],
    export_level: str,
    species: str,
) -> Path:
    """Export COCO instance / body-part segmentation JSONs matching YOLO train/val splits."""
    if coco_dir.exists():
        shutil.rmtree(coco_dir)
    level_norm = str(export_level or "instances").strip().lower()
    part_levels = {"parts", "fine_parts", "semantic_parts", "hierarchical_parts"}
    species_cls = (
        "fly" if species == "fly" else ("rat" if species == "rat" else "mouse")
    )
    name_to_cid = {str(name): idx + 1 for idx, name in enumerate(class_names)}

    def _write_split(split_name: str, recs: Sequence[dict[str, Any]]) -> None:
        img_dir = coco_dir / "images" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        images: list[dict[str, Any]] = []
        annotations: list[dict[str, Any]] = []
        ann_id = 1
        for img_idx, rec in enumerate(recs, start=1):
            src_img = Path(rec["image_path"])
            w = int(rec["width"])
            h = int(rec["height"])
            safe_stem = sanitize_stem_token(rec.get("stem"), f"frame_{img_idx:04d}")
            fname = f"{safe_stem}{src_img.suffix}"
            shutil.copy2(src_img, img_dir / fname)
            images.append(
                {
                    "id": img_idx,
                    "file_name": f"images/{split_name}/{fname}",
                    "width": w,
                    "height": h,
                }
            )
            for inst in rec.get("instances") or []:
                entries: list[tuple[str, list[list[float]]]] = []
                if level_norm not in part_levels or level_norm == "hierarchical_parts":
                    cname = str(inst.get("class_name") or species_cls)
                    for poly in inst.get("polygons") or []:
                        entries.append((cname, poly))
                if level_norm in part_levels:
                    for part_name, part_polys in (inst.get("parts") or {}).items():
                        for poly in part_polys:
                            entries.append((str(part_name), poly))
                for cname, poly in entries:
                    if len(poly) < 3 or cname not in name_to_cid:
                        continue
                    bbox = bbox_from_polygons([poly], w, h)
                    if bbox is None:
                        continue
                    x0, y0, x1, y1 = bbox
                    pts_np = np.asarray(poly, dtype=np.float32)
                    area = float(abs(cv2.contourArea(pts_np)))
                    annotations.append(
                        {
                            "id": ann_id,
                            "image_id": img_idx,
                            "category_id": name_to_cid[cname],
                            "bbox": [
                                round(x0, 2),
                                round(y0, 2),
                                round(x1 - x0, 2),
                                round(y1 - y0, 2),
                            ],
                            "area": round(max(1.0, area), 2),
                            "iscrowd": 0,
                            "segmentation": [[float(c) for pt in poly for c in pt]],
                        }
                    )
                    ann_id += 1
        write_coco_seg_split(
            coco_dir / "annotations" / f"{split_name}.json",
            images=images,
            annotations=annotations,
            class_names=class_names,
        )

    _write_split("train", train_records)
    _write_split("val", val_records)
    return coco_dir


def write_pose_schema_files(
    *,
    species: str,
    pose_schema: str,
    target_dirs: Sequence[Path],
) -> str:
    """Write Annolid `pose_schema.json` into dataset directories for GUI/tool interoperability."""
    kp_names, flip_idx, skeleton = resolve_species_pose_spec(species, pose_schema)
    edges = [
        (kp_names[a - 1], kp_names[b - 1])
        for a, b in skeleton
        if 1 <= a <= len(kp_names) and 1 <= b <= len(kp_names)
    ]
    sym_pairs: list[tuple[str, str]] = []
    seen_sym: set[tuple[int, int]] = set()
    for i, j in enumerate(flip_idx):
        if i != j and 0 <= j < len(kp_names):
            key = (min(i, j), max(i, j))
            if key not in seen_sym:
                seen_sym.add(key)
                sym_pairs.append((kp_names[key[0]], kp_names[key[1]]))
    schema = PoseSchema(
        keypoints=list(kp_names),
        edges=edges,
        symmetry_pairs=sym_pairs,
    )
    first_written = ""
    for d in target_dirs:
        if d.exists():
            written = schema.save(d / "pose_schema.json")
            if not first_written:
                first_written = str(written)
    return first_written


def write_preview_assets(
    records: Sequence[dict[str, Any]],
    output_dir: Path,
    *,
    fps: int = 8,
) -> tuple[list[str], str]:
    """Write up to 4 annotated preview PNGs and a short preview MP4 video."""
    preview_dir = output_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    if not records:
        return [], ""

    palette = [
        (72, 180, 255),
        (90, 225, 130),
        (255, 160, 80),
        (225, 110, 255),
        (255, 220, 90),
    ]
    sample_indices = set(
        np.linspace(0, len(records) - 1, num=min(4, len(records)), dtype=int).tolist()
    )
    preview_imgs: list[str] = []
    video_path = preview_dir / "synthetic_preview.mp4"
    first_w = int(records[0]["width"])
    first_h = int(records[0]["height"])
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(max(1, fps)),
        (first_w, first_h),
    )
    writer_ok = bool(writer.isOpened())
    try:
        for idx, rec in enumerate(records):
            bgr = cv2.imread(str(rec["image_path"]), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            overlay = bgr.copy()
            for inst_idx, inst in enumerate(rec.get("instances") or []):
                color = palette[inst_idx % len(palette)]
                for poly in inst.get("polygons") or []:
                    pts = np.asarray(poly, dtype=np.int32).reshape(-1, 1, 2)
                    cv2.fillPoly(overlay, [pts], color)
                    cv2.polylines(bgr, [pts], True, color, 2, cv2.LINE_AA)
                for kp in inst.get("keypoints") or []:
                    if int(kp.get("v", 0)) >= 1:
                        cv2.circle(
                            bgr,
                            (int(round(kp["x"])), int(round(kp["y"]))),
                            3,
                            (255, 255, 255),
                            -1,
                            cv2.LINE_AA,
                        )
            blended = cv2.addWeighted(overlay, 0.28, bgr, 0.72, 0.0)
            cv2.putText(
                blended,
                f"Sim {idx + 1}/{len(records)} | {rec.get('scenario', '')}",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            if blended.shape[1] != first_w or blended.shape[0] != first_h:
                blended = cv2.resize(blended, (first_w, first_h))
            if writer_ok:
                writer.write(blended)
            if idx in sample_indices:
                p_out = preview_dir / f"preview_{len(preview_imgs) + 1:02d}.png"
                cv2.imwrite(str(p_out), blended)
                preview_imgs.append(str(p_out))
    finally:
        writer.release()

    has_video = writer_ok and video_path.is_file() and video_path.stat().st_size > 0
    return preview_imgs, (str(video_path) if has_video else "")


def load_real_labelme_records(
    real_dir: Path, *, species: str, oversample: int = 1
) -> list[dict[str, Any]]:
    """Load optional user-provided real LabelMe JSON+image frames (instances, body parts, and keypoints)."""
    loaded: list[dict[str, Any]] = []
    if not real_dir.is_dir():
        return loaded
    default_cls = (
        "fly" if species == "fly" else ("rat" if species == "rat" else "mouse")
    )
    known_parts = (
        set(MOUSE_COARSE_ID_TO_NAME.values())
        | set(MOUSE_FINE_PART_NAMES)
        | set(MOUSE_SEMANTIC_PART_NAMES)
        | set(FLY_PART_ID_TO_NAME.values())
    )

    from annolid.infrastructure import iter_dual_source_frame_records

    for jf, _fnum, payload, _stat_path in iter_dual_source_frame_records(
        real_dir, recursive=False
    ):
        if not isinstance(payload, dict) or not isinstance(payload.get("shapes"), list):
            continue
        img_name = str(payload.get("imagePath") or "")
        img_path = (jf.parent / Path(img_name).name) if img_name else None
        if img_path is None or not img_path.is_file():
            for ext in (".jpg", ".png", ".jpeg"):
                cand = jf.with_suffix(ext)
                if cand.is_file():
                    img_path = cand
                    break
        if img_path is None or not img_path.is_file():
            continue
        w = int(payload.get("imageWidth") or 0)
        h = int(payload.get("imageHeight") or 0)
        if w <= 0 or h <= 0:
            im = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if im is None:
                continue
            h, w = im.shape[:2]

        by_group: dict[int, dict[str, Any]] = {}

        def _get_inst(
            gid: int,
            label_hint: str,
            _by_group: dict[int, dict[str, Any]] = by_group,
        ) -> dict[str, Any]:
            if gid not in _by_group:
                _by_group[gid] = {
                    "group_id": gid,
                    "label": label_hint or f"{default_cls}_{gid}",
                    "class_name": default_cls,
                    "polygons": [],
                    "parts": {},
                    "keypoints": [],
                }
            return _by_group[gid]

        explicit_gids: list[int] = []
        for sh in payload.get("shapes") or []:
            if isinstance(sh, Mapping) and sh.get("group_id") is not None:
                try:
                    explicit_gids.append(int(sh["group_id"]))
                except (TypeError, ValueError):
                    continue
        next_auto_gid = max(explicit_gids, default=0) + 1
        for sh in payload.get("shapes") or []:
            if not isinstance(sh, Mapping):
                continue
            stype = str(sh.get("shape_type") or "polygon").lower()
            pts = sh.get("points") or []
            flags = sh.get("flags") if isinstance(sh.get("flags"), Mapping) else {}
            raw_lbl = str(sh.get("label") or default_cls).strip()
            raw_gid = sh.get("group_id")
            if raw_gid is not None:
                try:
                    gid = int(raw_gid)
                except (TypeError, ValueError):
                    gid = next_auto_gid
                    next_auto_gid += 1
            else:
                gid = 1 if stype == "point" else next_auto_gid
                if stype != "point":
                    next_auto_gid += 1

            if stype == "point" and len(pts) >= 1 and len(pts[0]) >= 2:
                inst_lbl = str(sh.get("instance_label") or f"{default_cls}_{gid}")
                inst = _get_inst(gid, inst_lbl)
                kp_name = str(sh.get("display_label") or raw_lbl).strip()
                # Strip leading "<instance>_" prefix if display_label wasn't set.
                for pref in (f"{inst_lbl}_", f"{default_cls}_{gid}_"):
                    if kp_name.startswith(pref) and len(kp_name) > len(pref):
                        kp_name = kp_name[len(pref) :]
                        break
                vis = int(
                    sh.get("kp_visibility") or (1 if flags.get("kp_occluded") else 2)
                )
                inst["keypoints"].append(
                    {
                        "name": kp_name,
                        "x": float(pts[0][0]),
                        "y": float(pts[0][1]),
                        "v": vis,
                    }
                )
                continue

            if stype == "polygon" and len(pts) >= 3:
                poly = [[float(p[0]), float(p[1])] for p in pts]
            elif stype == "rectangle" and len(pts) >= 2:
                x0, y0 = float(pts[0][0]), float(pts[0][1])
                x1, y1 = float(pts[1][0]), float(pts[1][1])
                poly = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
            else:
                continue

            is_part = bool(flags.get("body_part")) or (raw_lbl.lower() in known_parts)
            part_name = str(flags.get("part_name") or "").strip().lower()
            if not part_name and is_part:
                part_name = raw_lbl.lower()
                for pref in (f"{default_cls}_{gid}_", f"{default_cls}_"):
                    if (
                        part_name.startswith(pref)
                        and part_name[len(pref) :] in known_parts
                    ):
                        part_name = part_name[len(pref) :]
                        break

            if is_part and part_name:
                parent_lbl = str(flags.get("parent_instance") or f"{default_cls}_{gid}")
                inst = _get_inst(gid, parent_lbl)
                inst["parts"].setdefault(part_name, []).append(poly)
            else:
                cls_name = (
                    default_cls
                    if raw_lbl.startswith(("mouse_", "rat_", "fly_"))
                    else raw_lbl
                )
                inst = _get_inst(gid, raw_lbl)
                inst["label"] = raw_lbl
                inst["class_name"] = cls_name
                inst["polygons"].append(poly)

        instances = [
            inst
            for inst in by_group.values()
            if inst["polygons"] or inst["parts"] or inst["keypoints"]
        ]
        if not instances:
            continue
        safe_jf_stem = sanitize_stem_token(jf.stem, "real")
        for copy_i in range(max(1, int(oversample))):
            loaded.append(
                {
                    "stem": f"real_{safe_jf_stem}_c{copy_i}",
                    "source_group": f"real::{jf.resolve()}",
                    "scenario": "real_labeled",
                    "image_path": str(img_path),
                    "width": w,
                    "height": h,
                    "instances": instances,
                }
            )
    return loaded


def finalize_generated_dataset(
    *,
    records: list[dict[str, Any]],
    config: SimDatasetConfig,
    out_dir: Path,
    labelme_dir: Path,
    renderer: str,
    notes: list[str],
    log_callback: LogCallback,
) -> SimDatasetArtifact:
    """Merge optional real labels, write YOLO/COCO/PoseSchema/preview artifacts, and manifest."""
    if config.real_labeled_dir:
        real_path = Path(config.real_labeled_dir).expanduser().resolve()
        real_recs = load_real_labelme_records(
            real_path,
            species=config.species,
            oversample=int(config.real_oversample_factor),
        )
        if real_recs:
            records = list(records) + real_recs
            notes.append(
                f"Mixed {len(real_recs)} real labeled frame entries (oversample={config.real_oversample_factor}) from {real_path}."
            )

    if not records:
        raise RuntimeError("No synthetic frames were generated.")

    yolo_dir = out_dir / "YOLO_dataset"
    (
        data_yaml_path,
        class_names,
        keypoint_names,
        train_records,
        val_records,
        semantic_masks_dir,
    ) = export_yolo_dataset(
        records,
        yolo_dir=yolo_dir,
        task=config.task,
        export_level=config.export_level,
        species=config.species,
        pose_schema=config.pose_schema,
        val_fraction=float(config.val_fraction),
        seed=int(config.seed),
    )
    train_n = len(train_records)
    val_n = len(val_records)

    # Write Annolid PoseSchema at dataset root and YOLO_dataset root (keeping labelme_dir strictly per-frame JSONs).
    pose_schema_path = write_pose_schema_files(
        species=config.species,
        pose_schema=config.pose_schema,
        target_dirs=[out_dir, yolo_dir],
    )

    coco_dataset_dir = ""
    coco_spec_path = ""
    task_norm = str(config.task or "yolo_seg").strip().lower()
    if task_norm == "yolo_pose" or bool(config.export_coco):
        if task_norm == "yolo_pose":
            c_dir, c_spec = export_coco_keypoints_dataset(
                train_records=train_records,
                val_records=val_records,
                coco_dir=out_dir / "coco_keypoints",
                species=config.species,
                pose_schema=config.pose_schema,
            )
            coco_dataset_dir = str(c_dir)
            coco_spec_path = str(c_spec)
        else:
            c_dir = export_coco_seg_dataset(
                train_records=train_records,
                val_records=val_records,
                coco_dir=out_dir / "coco_seg",
                class_names=class_names,
                export_level=config.export_level,
                species=config.species,
            )
            coco_dataset_dir = str(c_dir)

    # Clean up temporary raw semantic mask staging dir once copied into YOLO_dataset/semantic_masks.
    raw_sem_dir = out_dir / "_semantic_masks_raw"
    if raw_sem_dir.exists():
        shutil.rmtree(raw_sem_dir, ignore_errors=True)

    preview_imgs, preview_vid = write_preview_assets(
        records, out_dir, fps=int(config.fps)
    )

    exported_total = int(train_n) + int(val_n)
    manifest = {
        "schema_version": 1,
        "renderer": renderer,
        "species": config.species,
        "task": config.task,
        "export_level": config.export_level,
        "pose_schema": config.pose_schema,
        "config": config.to_dict(),
        "total_frames": exported_total,
        "train_frames": train_n,
        "val_frames": val_n,
        "class_names": class_names,
        "keypoint_names": keypoint_names,
        "data_yaml": str(data_yaml_path),
        "labelme_dir": str(labelme_dir),
        "coco_dataset_dir": coco_dataset_dir,
        "coco_spec_path": coco_spec_path,
        "pose_schema_path": pose_schema_path,
        "semantic_masks_dir": semantic_masks_dir,
        "preview_images": preview_imgs,
        "preview_video": preview_vid,
        "notes": notes,
    }
    manifest_path = out_dir / "dataset_manifest.json"
    from annolid.utils.atomic_io import atomic_write_text

    atomic_write_text(
        manifest_path, json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    _emit(
        log_callback,
        f"Dataset ready ({renderer}): {exported_total} frames ({train_n} train / {val_n} val), "
        f"classes={class_names}, keypoints={len(keypoint_names)} -> {data_yaml_path}",
    )
    return SimDatasetArtifact(
        dataset_dir=str(out_dir),
        data_yaml_path=str(data_yaml_path),
        labelme_dir=str(labelme_dir),
        manifest_path=str(manifest_path),
        renderer=renderer,
        species=config.species,
        task=config.task,
        export_level=config.export_level,
        total_frames=exported_total,
        train_frames=train_n,
        val_frames=val_n,
        class_names=class_names,
        keypoint_names=keypoint_names,
        coco_dataset_dir=coco_dataset_dir,
        coco_spec_path=coco_spec_path,
        pose_schema_path=pose_schema_path,
        semantic_masks_dir=semantic_masks_dir,
        preview_images=preview_imgs,
        preview_video=preview_vid,
        notes=notes,
    )


# Backward-compatible underscore aliases used by generators.py and existing callers/tests.
_sanitize_stem_token = sanitize_stem_token
_mask_to_polygons = mask_to_polygons
_bbox_from_polygons = bbox_from_polygons
_build_labelme_json = build_labelme_json
_resolve_species_pose_spec = resolve_species_pose_spec
_export_yolo_dataset = export_yolo_dataset
_export_coco_keypoints_dataset = export_coco_keypoints_dataset
_export_coco_seg_dataset = export_coco_seg_dataset
_write_pose_schema_files = write_pose_schema_files
_write_preview_assets = write_preview_assets
_load_real_labelme_records = load_real_labelme_records
_finalize_generated_dataset = finalize_generated_dataset
