"""Dataset specification loaders, label summaries, and COCO-to-YOLO materialization for DinoKPSEG."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps
import yaml

from annolid.annotation.keypoint_visibility import (
    KeypointVisibility,
    visibility_from_labelme_shape,
)
from annolid.segmentation.dino_kpseg.keypoints import infer_flip_idx_from_names
from annolid.tracking.overlap_assignment import (
    OverlappingPointCandidate,
    build_local_polygon_raster,
    containing_instances_for_point,
    find_neighbor_frame_paths,
    match_instance_prefix,
    resolve_overlapping_point_instances,
)

__all__ = [
    "CocoPoseDatasetSpec",
    "LabelMePoseDatasetSpec",
    "LabelMePoseLabelsSummary",
    "YoloPoseDatasetSpec",
    "YoloPoseLabelsSummary",
    "_IMAGE_SUFFIXES",
    "_LABELME_SUFFIX",
    "_extract_labelme_pose_payload",
    "_image_to_label_path",
    "_image_to_labelme_path",
    "_infer_flip_idx_from_names",
    "_install_file",
    "_labelme_iter_pairs_from_dir",
    "_labelme_iter_pairs_from_jsonl",
    "_labelme_iter_pairs_from_list",
    "_labelme_keypoint_instances_dict_from_payload",
    "_labelme_keypoint_instances_from_payload",
    "_labelme_keypoint_instances_with_group_ids_from_payload",
    "_load_coco_payload",
    "_load_kpt_names",
    "_parse_yolo_pose_instance",
    "_parse_yolo_pose_line",
    "_resolve_coco_image_path",
    "_resolve_dataset_path",
    "_resolve_split_images",
    "_resolve_yaml_path",
    "_safe_bool",
    "_safe_float",
    "_safe_float_pair",
    "_safe_int",
    "_yolo_list_images",
    "load_coco_pose_spec",
    "load_labelme_pose_spec",
    "load_yolo_pose_spec",
    "materialize_coco_pose_as_yolo",
    "summarize_labelme_pose_labels",
    "summarize_yolo_pose_labels",
]

_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
_LABELME_SUFFIX = ".json"


def _resolve_yaml_path(value: str, *, yaml_path: Path) -> Path:
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return path
    return (yaml_path.parent / path).resolve()


def _resolve_dataset_path(
    value: str,
    *,
    yaml_path: Path,
    root_path: Optional[Path],
) -> Path:
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return path
    if root_path is not None:
        return (root_path / path).resolve()
    return (yaml_path.parent / path).resolve()


def _yolo_list_images(images_root: Path) -> List[Path]:
    if not images_root.exists():
        return []
    if images_root.is_file():
        if images_root.suffix.lower() in {".txt", ".list"}:
            try:
                lines = images_root.read_text(encoding="utf-8").splitlines()
            except Exception:
                return []
            base = images_root.parent
            out: List[Path] = []
            for line in lines:
                raw = str(line).strip()
                if not raw or raw.startswith("#"):
                    continue
                p = Path(raw).expanduser()
                if not p.is_absolute():
                    p = (base / p).resolve()
                if p.is_file():
                    out.append(p)
            return out
    paths: List[Path] = []
    for candidate in sorted(images_root.rglob("*")):
        if not candidate.is_file():
            continue
        if candidate.suffix.lower() in _IMAGE_SUFFIXES:
            paths.append(candidate)
    return paths


def _resolve_split_images(
    split_value: object,
    *,
    yaml_path: Path,
    root_path: Optional[Path],
) -> List[Path]:
    """Resolve YOLO split value to image paths.

    Supports both scalar and list-valued split entries used by YOLO data.yaml.
    """
    values: List[str] = []
    if isinstance(split_value, (list, tuple)):
        for item in split_value:
            token = str(item or "").strip()
            if token:
                values.append(token)
    else:
        token = str(split_value or "").strip()
        if token:
            values.append(token)

    out: List[Path] = []
    seen: set[str] = set()
    for raw in values:
        split_path = _resolve_dataset_path(
            raw,
            yaml_path=yaml_path,
            root_path=root_path,
        )
        for image_path in _yolo_list_images(split_path):
            key = str(image_path.resolve())
            if key in seen:
                continue
            seen.add(key)
            out.append(image_path)
    return out


def _image_to_label_path(image_path: Path) -> Path:
    parts = list(image_path.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx].lower() == "images":
            parts[idx] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def _image_to_labelme_path(image_path: Path) -> Path:
    """Best-effort mapping from image path -> LabelMe JSON path.

    When `images/` appears in the path, the rightmost segment is swapped for
    `annotations/`. Otherwise, the JSON is assumed to be a sidecar next to the image.
    """
    parts = list(image_path.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx].lower() == "images":
            parts[idx] = "annotations"
            break
    return Path(*parts).with_suffix(_LABELME_SUFFIX)


def _parse_yolo_pose_line(
    tokens: List[str], *, kpt_count: int, dims: int
) -> Optional[np.ndarray]:
    # YOLO pose format: cls x y w h (kpt_count * dims)
    start = 5
    required = start + kpt_count * dims
    if len(tokens) != required:
        return None
    try:
        int(tokens[0])
        bbox_vals = [float(v) for v in tokens[1:start]]
    except ValueError:
        return None
    if not all(math.isfinite(v) for v in bbox_vals):
        return None
    raw = tokens[start:required]
    try:
        values = [float(v) for v in raw]
    except ValueError:
        return None

    arr = np.asarray(values, dtype=np.float32).reshape(kpt_count, dims)
    if not bool(np.isfinite(arr).all()):
        return None
    if dims == 2:
        xy = arr
        # YOLO 2D pose encodes unlabeled/missing keypoints as (0.0, 0.0).
        present = (xy[:, 0] != 0.0) | (xy[:, 1] != 0.0)
        vis = np.where(present, 2.0, 0.0).astype(np.float32).reshape(kpt_count, 1)
        return np.concatenate([xy, vis], axis=1)
    if dims >= 3:
        return arr[:, :3].astype(np.float32, copy=False)
    return None


def _parse_yolo_pose_instance(
    tokens: List[str],
    *,
    kpt_count: int,
    dims: int,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    # YOLO pose format: cls x y w h (kpt_count * dims)
    start = 5
    required = start + kpt_count * dims
    if len(tokens) != required:
        return None
    try:
        int(tokens[0])
        bbox = np.asarray(
            [float(tokens[1]), float(tokens[2]), float(tokens[3]), float(tokens[4])],
            dtype=np.float32,
        )
    except ValueError:
        return None
    if not bool(np.isfinite(bbox).all()):
        return None
    kpts = _parse_yolo_pose_line(tokens, kpt_count=kpt_count, dims=dims)
    if kpts is None:
        return None
    return bbox, kpts


@dataclass(frozen=True)
class YoloPoseLabelsSummary:
    images_total: int
    label_files_found: int
    images_with_pose_instances: int
    pose_instances_total: int
    invalid_lines_total: int
    example_issues: List[str]


def summarize_yolo_pose_labels(
    image_paths: Iterable[Path],
    *,
    kpt_count: int,
    kpt_dims: int,
    max_issues: int = 10,
) -> YoloPoseLabelsSummary:
    """Lightweight integrity check for a YOLO pose dataset."""
    total = 0
    label_found = 0
    images_with_instances = 0
    instances_total = 0
    invalid_lines = 0
    issues: List[str] = []

    for image_path in image_paths:
        total += 1
        label_path = _image_to_label_path(Path(image_path))
        if not label_path.exists():
            if len(issues) < int(max_issues):
                issues.append(f"Missing label file: {label_path}")
            continue
        label_found += 1
        try:
            lines = label_path.read_text(encoding="utf-8").splitlines()
        except Exception:
            if len(issues) < int(max_issues):
                issues.append(f"Unreadable label file: {label_path}")
            continue

        valid_instances = 0
        for line in lines:
            tokens = str(line).strip().split()
            if not tokens:
                continue
            kpts = _parse_yolo_pose_line(
                tokens, kpt_count=int(kpt_count), dims=int(kpt_dims)
            )
            if kpts is None:
                invalid_lines += 1
                continue
            valid_instances += 1
        if valid_instances <= 0:
            if len(issues) < int(max_issues):
                issues.append(f"No pose instances in: {label_path}")
            continue
        images_with_instances += 1
        instances_total += valid_instances

    return YoloPoseLabelsSummary(
        images_total=int(total),
        label_files_found=int(label_found),
        images_with_pose_instances=int(images_with_instances),
        pose_instances_total=int(instances_total),
        invalid_lines_total=int(invalid_lines),
        example_issues=issues,
    )


@dataclass(frozen=True)
class LabelMePoseLabelsSummary:
    images_total: int
    label_files_found: int
    images_with_pose_instances: int
    pose_instances_total: int
    invalid_shapes_total: int
    example_issues: List[str]


def _safe_float_pair(points: object) -> Optional[Tuple[float, float]]:
    if not isinstance(points, (list, tuple)) or not points:
        return None
    pt = points[0]
    if not isinstance(pt, (list, tuple)) or len(pt) < 2:
        return None
    try:
        x, y = float(pt[0]), float(pt[1])
    except Exception:
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return x, y


def _extract_labelme_pose_payload(
    payload: Dict[str, object],
    *,
    keypoint_names: List[str],
    kpt_dims: int,
    image_hw: Tuple[int, int],
    label_path: Optional[Path] = None,
    _allow_neighbor_lookup: bool = True,
) -> Tuple[
    Dict[int, np.ndarray],
    Dict[int, List[Tuple[float, float]]],
    List[Dict[str, object]],
]:
    height, width = int(image_hw[0]), int(image_hw[1])
    if width <= 0 or height <= 0:
        return {}, {}, []

    shapes = payload.get("shapes")
    if not isinstance(shapes, list):
        return {}, {}, []

    name_to_idx = {str(n): int(i) for i, n in enumerate(keypoint_names)}
    name_to_idx_lower = {
        str(n).strip().lower(): (str(n), int(i)) for i, n in enumerate(keypoint_names)
    }

    poly_by_gid: Dict[int, List[Tuple[float, float]]] = {}
    poly_label_by_gid: Dict[int, str] = {}
    label_counts: Counter[str] = Counter()
    used_gids: set[int] = set()

    def _next_gid() -> int:
        cand = max(used_gids) + 1 if used_gids else 0
        while cand in used_gids:
            cand += 1
        return cand

    for shape in shapes:
        if not isinstance(shape, dict):
            continue
        if shape.get("shape_type") != "polygon":
            continue
        pts = shape.get("points")
        if not isinstance(pts, list) or len(pts) < 3:
            continue
        flat: List[Tuple[float, float]] = []
        for pt in pts:
            if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                continue
            try:
                px_f, py_f = float(pt[0]), float(pt[1])
                if math.isfinite(px_f) and math.isfinite(py_f):
                    flat.append((px_f, py_f))
            except Exception:
                continue
        if len(flat) < 3:
            continue

        gid: Optional[int] = None
        gid_raw = shape.get("group_id")
        if gid_raw is not None and not isinstance(gid_raw, bool):
            try:
                gid_cand = int(gid_raw)
                if gid_cand not in used_gids:
                    gid = gid_cand
            except Exception:
                gid = None
        if gid is None:
            gid = _next_gid()
        used_gids.add(int(gid))
        poly_by_gid[int(gid)] = flat

        flags = shape.get("flags") if isinstance(shape.get("flags"), dict) else {}
        raw_poly_lbl = str(
            shape.get("instance_label")
            or flags.get("instance_label")
            or shape.get("label")
            or ""
        ).strip()
        poly_label_by_gid[int(gid)] = raw_poly_lbl
        if raw_poly_lbl:
            label_counts[raw_poly_lbl.lower()] += 1

    unique_label_to_gid: Dict[str, int] = {
        lbl: int(gid)
        for gid, lbl in poly_label_by_gid.items()
        if lbl and label_counts[lbl.lower()] == 1
    }

    raster_masks: List[Tuple[str, np.ndarray]] = []
    off_x, off_y, r_scale = 0.0, 0.0, 1.0
    if poly_by_gid:
        raster_masks, off_x, off_y, r_scale = build_local_polygon_raster(
            [(str(gid), pts) for gid, pts in poly_by_gid.items()],
            image_hw=(height, width),
        )

    instances: Dict[int, np.ndarray] = {}
    assigned_scaled: Dict[str, List[Tuple[str, float, float]]] = defaultdict(list)
    overlap_candidates: List[OverlappingPointCandidate] = []
    deferred_records: List[Tuple[int, int, float, float, int]] = []
    ambiguous_points: List[Dict[str, object]] = []

    def _write_kp(gid: int, kp_idx: int, x_px: float, y_px: float, vis: int) -> None:
        x_norm = float(np.clip(x_px / max(1.0, float(width)), 0.0, 1.0))
        y_norm = float(np.clip(y_px / max(1.0, float(height)), 0.0, 1.0))
        inst = instances.get(gid)
        if inst is None:
            inst = np.zeros((len(keypoint_names), 3), dtype=np.float32)
            instances[gid] = inst
        if inst[kp_idx, 2] <= 0 or float(vis) > float(inst[kp_idx, 2]):
            inst[kp_idx, 0] = x_norm
            inst[kp_idx, 1] = y_norm
            inst[kp_idx, 2] = float(vis)

    for shape in shapes:
        if not isinstance(shape, dict):
            continue
        if shape.get("shape_type") != "point":
            continue
        raw_label = str(shape.get("label") or "").strip()
        flags = shape.get("flags") if isinstance(shape.get("flags"), dict) else {}
        disp_label = str(
            shape.get("display_label") or flags.get("display_label") or ""
        ).strip()
        flag_inst = str(
            shape.get("instance_label") or flags.get("instance_label") or ""
        ).strip()

        matched_prefix_gid: Optional[int] = None
        canon_name: Optional[str] = None
        kp_idx: Optional[int] = None

        if disp_label and disp_label in name_to_idx:
            canon_name = disp_label
            kp_idx = name_to_idx[disp_label]
        elif disp_label and disp_label.lower() in name_to_idx_lower:
            canon_name, kp_idx = name_to_idx_lower[disp_label.lower()]
        elif raw_label in name_to_idx:
            canon_name = raw_label
            kp_idx = name_to_idx[raw_label]
        elif unique_label_to_gid and raw_label:
            prefixed = match_instance_prefix(raw_label, unique_label_to_gid.keys())
            if prefixed is not None:
                matched_inst, remainder = prefixed
                if remainder in name_to_idx:
                    canon_name = remainder
                    kp_idx = name_to_idx[remainder]
                    matched_prefix_gid = int(unique_label_to_gid[matched_inst])
                elif remainder.lower() in name_to_idx_lower:
                    canon_name, kp_idx = name_to_idx_lower[remainder.lower()]
                    matched_prefix_gid = int(unique_label_to_gid[matched_inst])

        if canon_name is None or kp_idx is None:
            continue

        xy = _safe_float_pair(shape.get("points"))
        if xy is None:
            continue
        x_px, y_px = xy

        v = visibility_from_labelme_shape(shape)
        if kpt_dims >= 3:
            vis = int(v) if v is not None else int(KeypointVisibility.VISIBLE)
        else:
            vis = int(KeypointVisibility.VISIBLE)

        resolved_gid: Optional[int] = None
        gid_raw = shape.get("group_id")
        if gid_raw is not None and not isinstance(gid_raw, bool):
            try:
                resolved_gid = int(gid_raw)
            except Exception:
                resolved_gid = None

        if resolved_gid is None and flag_inst:
            for u_lbl, u_gid in unique_label_to_gid.items():
                if u_lbl.lower() == flag_inst.lower():
                    resolved_gid = int(u_gid)
                    break
            if resolved_gid is None and flag_inst.isdigit():
                cand_gid = int(flag_inst)
                if cand_gid in poly_by_gid:
                    resolved_gid = cand_gid

        if resolved_gid is None and matched_prefix_gid is not None:
            resolved_gid = matched_prefix_gid

        sx = (x_px - off_x) * r_scale
        sy = (y_px - off_y) * r_scale

        if resolved_gid is None:
            if not poly_by_gid:
                resolved_gid = 0
            elif len(poly_by_gid) == 1:
                resolved_gid = next(iter(poly_by_gid.keys()))
            else:
                containing = containing_instances_for_point(sx, sy, raster_masks)
                if len(containing) == 1:
                    resolved_gid = int(containing[0])
                elif len(containing) == 0:
                    resolved_gid = min(
                        poly_by_gid.keys(),
                        key=lambda g: math.hypot(
                            x_px
                            - sum(p[0] for p in poly_by_gid[g]) / len(poly_by_gid[g]),
                            y_px
                            - sum(p[1] for p in poly_by_gid[g]) / len(poly_by_gid[g]),
                        ),
                    )
                else:
                    rec_idx = len(overlap_candidates)
                    overlap_candidates.append(
                        OverlappingPointCandidate(
                            index=rec_idx,
                            keypoint_label=canon_name,
                            x=sx,
                            y=sy,
                            containing_instances=tuple(containing),
                        )
                    )
                    deferred_records.append((rec_idx, int(kp_idx), x_px, y_px, vis))
                    continue

        _write_kp(int(resolved_gid), int(kp_idx), x_px, y_px, vis)
        if poly_by_gid and int(resolved_gid) in poly_by_gid:
            assigned_scaled[str(int(resolved_gid))].append((canon_name, sx, sy))

    if overlap_candidates:
        resolved_overlaps = resolve_overlapping_point_instances(
            polygon_masks=raster_masks,
            assigned_keypoints=assigned_scaled,
            candidates=overlap_candidates,
        )
        if (
            len(resolved_overlaps) < len(overlap_candidates)
            and label_path is not None
            and _allow_neighbor_lookup
        ):
            from annolid.utils.annotation_store import load_labelme_json

            for _nf, neighbor_path in find_neighbor_frame_paths(
                Path(label_path), max_neighbors=2
            ):
                try:
                    n_payload = load_labelme_json(neighbor_path)
                except Exception:
                    continue
                if not isinstance(n_payload, dict):
                    continue
                n_insts, _n_polys, _ = _extract_labelme_pose_payload(
                    n_payload,
                    keypoint_names=keypoint_names,
                    kpt_dims=kpt_dims,
                    image_hw=(height, width),
                    label_path=neighbor_path,
                    _allow_neighbor_lookup=False,
                )
                prior_scaled: Dict[str, List[Tuple[str, float, float]]] = {}
                for n_gid, arr in n_insts.items():
                    if str(int(n_gid)) not in {str(int(g)) for g in poly_by_gid.keys()}:
                        continue
                    pts_list: List[Tuple[str, float, float]] = []
                    for k_i, k_name in enumerate(keypoint_names):
                        if arr[k_i, 2] > 0:
                            kx = float(arr[k_i, 0]) * float(width)
                            ky = float(arr[k_i, 1]) * float(height)
                            pts_list.append(
                                (k_name, (kx - off_x) * r_scale, (ky - off_y) * r_scale)
                            )
                    if pts_list:
                        prior_scaled[str(int(n_gid))] = pts_list
                if not prior_scaled:
                    continue
                cand_res = resolve_overlapping_point_instances(
                    polygon_masks=raster_masks,
                    assigned_keypoints=assigned_scaled,
                    candidates=overlap_candidates,
                    prior_keypoints=prior_scaled,
                )
                if len(cand_res) > len(resolved_overlaps):
                    resolved_overlaps = cand_res
                    if len(resolved_overlaps) == len(overlap_candidates):
                        break

        cand_by_idx = {c.index: c for c in overlap_candidates}
        for rec_idx, kp_idx_val, x_px, y_px, vis in deferred_records:
            if rec_idx in resolved_overlaps:
                _write_kp(int(resolved_overlaps[rec_idx]), kp_idx_val, x_px, y_px, vis)
            else:
                cand_obj = cand_by_idx[rec_idx]
                ambiguous_points.append(
                    {
                        "keypoint_label": cand_obj.keypoint_label,
                        "x": float(x_px),
                        "y": float(y_px),
                        "containing_instances": list(cand_obj.containing_instances),
                    }
                )

    return instances, poly_by_gid, ambiguous_points


def _labelme_keypoint_instances_dict_from_payload(
    payload: Dict[str, object],
    *,
    keypoint_names: List[str],
    kpt_dims: int,
    image_hw: Tuple[int, int],
    label_path: Optional[Path] = None,
) -> Dict[int, np.ndarray]:
    """Extract per-instance keypoint arrays from a LabelMe payload."""
    instances, _polys, _ambig = _extract_labelme_pose_payload(
        payload,
        keypoint_names=keypoint_names,
        kpt_dims=kpt_dims,
        image_hw=image_hw,
        label_path=label_path,
    )
    return instances


def _labelme_keypoint_instances_from_payload(
    payload: Dict[str, object],
    *,
    keypoint_names: List[str],
    kpt_dims: int,
    image_hw: Tuple[int, int],
    label_path: Optional[Path] = None,
) -> List[np.ndarray]:
    instances = _labelme_keypoint_instances_dict_from_payload(
        payload,
        keypoint_names=keypoint_names,
        kpt_dims=kpt_dims,
        image_hw=image_hw,
        label_path=label_path,
    )
    return [arr for _, arr in sorted(instances.items(), key=lambda kv: kv[0])]


def _labelme_keypoint_instances_with_group_ids_from_payload(
    payload: Dict[str, object],
    *,
    keypoint_names: List[str],
    kpt_dims: int,
    image_hw: Tuple[int, int],
    label_path: Optional[Path] = None,
) -> List[Tuple[int, np.ndarray]]:
    instances = _labelme_keypoint_instances_dict_from_payload(
        payload,
        keypoint_names=keypoint_names,
        kpt_dims=kpt_dims,
        image_hw=image_hw,
        label_path=label_path,
    )
    return [(gid, arr) for gid, arr in sorted(instances.items(), key=lambda kv: kv[0])]


def summarize_labelme_pose_labels(
    image_paths: Iterable[Path],
    *,
    label_paths: Optional[Iterable[Optional[Path]]] = None,
    keypoint_names: List[str],
    kpt_dims: int,
    max_issues: int = 10,
) -> LabelMePoseLabelsSummary:
    """Lightweight integrity check for a LabelMe pose dataset."""
    total = 0
    label_found = 0
    images_with_instances = 0
    instances_total = 0
    invalid_shapes = 0
    issues: List[str] = []

    label_paths_list = list(label_paths) if label_paths is not None else None

    from annolid.datasets.labelme_collection import resolve_image_path
    from annolid.utils.annotation_store import load_labelme_json

    for idx, image_path in enumerate(image_paths):
        total += 1
        image_path = Path(image_path)
        json_path = None
        if label_paths_list is not None and idx < len(label_paths_list):
            json_path = label_paths_list[idx]
        if json_path is None:
            candidate = _image_to_labelme_path(image_path)
            json_path = candidate if candidate.exists() else None

        if json_path is None or not Path(json_path).exists():
            if len(issues) < int(max_issues):
                issues.append(f"Missing LabelMe JSON for image: {image_path}")
            continue
        label_found += 1

        try:
            payload = load_labelme_json(json_path)
        except Exception:
            if len(issues) < int(max_issues):
                issues.append(f"Unreadable LabelMe JSON: {json_path}")
            continue
        if not isinstance(payload, dict):
            if len(issues) < int(max_issues):
                issues.append(f"Invalid LabelMe JSON payload: {json_path}")
            continue

        h = payload.get("imageHeight")
        w = payload.get("imageWidth")
        try:
            image_hw = (int(h), int(w))
        except Exception:
            image_hw = (0, 0)

        if image_hw[0] <= 0 or image_hw[1] <= 0:
            resolved = resolve_image_path(Path(json_path))
            if resolved and resolved.exists():
                try:
                    with Image.open(resolved) as pil:
                        pil = ImageOps.exif_transpose(pil)
                        w2, h2 = pil.size
                    image_hw = (int(h2), int(w2))
                except Exception:
                    image_hw = (0, 0)

        inst_dict, _poly_map, ambig_pts = _extract_labelme_pose_payload(
            payload,
            keypoint_names=list(keypoint_names),
            kpt_dims=int(kpt_dims),
            image_hw=image_hw,
            label_path=Path(json_path),
        )
        if ambig_pts:
            invalid_shapes += len(ambig_pts)
            if len(issues) < int(max_issues):
                labels_txt = ", ".join(
                    str(item.get("keypoint_label") or "?") for item in ambig_pts[:3]
                )
                issues.append(
                    f"Ambiguous overlapping keypoint(s) ({labels_txt}) in: {json_path}"
                )
        inst = [arr for _, arr in sorted(inst_dict.items(), key=lambda kv: kv[0])]
        if not inst:
            shapes = payload.get("shapes")
            if isinstance(shapes, list):
                invalid_shapes += len(shapes)
            if len(issues) < int(max_issues):
                issues.append(f"No keypoint instances in: {json_path}")
            continue

        valid_instances = 0
        for arr in inst:
            if arr.ndim != 2 or arr.shape[1] < 3:
                invalid_shapes += 1
                continue
            if not bool((arr[:, 2] > 0).any()):
                continue
            valid_instances += 1
        if valid_instances <= 0:
            if len(issues) < int(max_issues):
                issues.append(f"No visible keypoints in: {json_path}")
            continue

        images_with_instances += 1
        instances_total += valid_instances

    return LabelMePoseLabelsSummary(
        images_total=int(total),
        label_files_found=int(label_found),
        images_with_pose_instances=int(images_with_instances),
        pose_instances_total=int(instances_total),
        invalid_shapes_total=int(invalid_shapes),
        example_issues=issues,
    )


def _infer_flip_idx_from_names(
    names: List[str], *, kpt_count: int
) -> Optional[List[int]]:
    # Backwards-compatible wrapper for older imports/tests.
    return infer_flip_idx_from_names(names, kpt_count=int(kpt_count))


@dataclass(frozen=True)
class YoloPoseDatasetSpec:
    root: Path
    train_images: List[Path]
    val_images: List[Path]
    kpt_count: int
    kpt_dims: int
    keypoint_names: Optional[List[str]]
    flip_idx: Optional[List[int]]


def load_yolo_pose_spec(data_yaml: Path) -> YoloPoseDatasetSpec:
    payload = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid YAML: {data_yaml}")

    root = payload.get("path")
    if root:
        root_path = _resolve_yaml_path(str(root), yaml_path=data_yaml)
    else:
        root_path = data_yaml.parent

    train_val: Dict[str, List[Path]] = {}
    for split in ("train", "val"):
        split_value = payload.get(split)
        if not split_value:
            train_val[split] = []
            continue
        train_val[split] = _resolve_split_images(
            split_value,
            yaml_path=data_yaml,
            root_path=root_path,
        )

    kpt_shape = payload.get("kpt_shape") or []
    if not isinstance(kpt_shape, (list, tuple)) or len(kpt_shape) < 2:
        raise ValueError("data.yaml missing kpt_shape for pose dataset")
    kpt_count = int(kpt_shape[0])
    kpt_dims = int(kpt_shape[1])

    keypoint_names = None
    kpt_names = payload.get("kpt_names")
    if isinstance(kpt_names, dict) and kpt_names:
        if 0 in kpt_names:
            names = kpt_names.get(0)
        elif "0" in kpt_names:
            names = kpt_names.get("0")
        else:
            names = next(iter(kpt_names.values()))
        if isinstance(names, list):
            cleaned = [str(k).strip() for k in names if str(k).strip()]
            if cleaned:
                keypoint_names = cleaned

    if keypoint_names is None:
        kpt_labels = payload.get("kpt_labels")
        if isinstance(kpt_labels, dict) and kpt_labels:
            names_by_idx: Dict[int, str] = {}
            for key, value in kpt_labels.items():
                try:
                    idx = int(key)
                except Exception:
                    continue
                label = str(value or "").strip()
                if label:
                    names_by_idx[idx] = label
            if names_by_idx:
                ordered = [names_by_idx.get(i, "") for i in range(kpt_count)]
                if all(ordered):
                    keypoint_names = ordered

    from annolid.yolo.dataset_prep import validate_flip_idx

    flip_idx = None
    raw_flip = payload.get("flip_idx")
    if isinstance(raw_flip, (list, tuple)) and raw_flip:
        flip_idx = validate_flip_idx(raw_flip, kpt_count)
    if flip_idx is None and keypoint_names:
        inferred = _infer_flip_idx_from_names(keypoint_names, kpt_count=kpt_count)
        if inferred is not None:
            flip_idx = inferred

    return YoloPoseDatasetSpec(
        root=root_path,
        train_images=train_val["train"],
        val_images=train_val["val"],
        kpt_count=kpt_count,
        kpt_dims=kpt_dims,
        keypoint_names=keypoint_names,
        flip_idx=flip_idx,
    )


def _safe_int(value: object) -> Optional[int]:
    from annolid.utils.coerce import safe_int as _coerce_safe_int

    return _coerce_safe_int(value, reject_bool=False)


def _safe_float(value: object) -> Optional[float]:
    from annolid.utils.coerce import safe_float as _coerce_safe_float

    return _coerce_safe_float(value, finite_only=False, reject_bool=False)


def _safe_bool(value: object, *, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return bool(default)
    token = str(value).strip().lower()
    if token in {"1", "true", "yes", "y", "on"}:
        return True
    if token in {"0", "false", "no", "n", "off"}:
        return False
    return bool(default)


@dataclass(frozen=True)
class CocoPoseDatasetSpec:
    root: Path
    image_root: Path
    train_ann: Optional[Path]
    val_ann: Optional[Path]
    kpt_count: int
    kpt_dims: int
    keypoint_names: List[str]
    flip_idx: Optional[List[int]]
    category_names: List[str]
    category_id_to_index: Dict[int, int]
    val_split: float
    val_seed: int
    auto_val_split: bool
    test_ann: Optional[Path] = None


def _load_coco_payload(path: Path) -> Dict[str, object]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to read COCO annotation JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid COCO annotation JSON: {path}")
    return payload


def _resolve_coco_image_path(
    file_name: str,
    *,
    root: Path,
    image_root: Path,
    ann_path: Optional[Path] = None,
) -> Optional[Path]:
    from annolid.datasets.coco import _validate_coco_file_name

    rel = _validate_coco_file_name(file_name)
    candidates: List[Tuple[Path, Path]] = []
    if ann_path is not None:
        ann_parent = ann_path.parent
        candidates.append((ann_parent, ann_parent / rel))
    candidates.extend(
        [
            (image_root, image_root / rel),
            (root, root / rel),
            (root / "images", root / "images" / rel),
        ]
    )
    if ann_path is not None:
        ann_parent = ann_path.parent
        candidates.append((ann_parent, ann_parent / rel.name))
    candidates.extend(
        [
            (image_root, image_root / rel.name),
            (root / "images", root / "images" / rel.name),
        ]
    )
    for base, cand in candidates:
        if not cand.exists():
            continue
        resolved = cand.resolve()
        try:
            resolved.relative_to(base.resolve())
        except ValueError as exc:
            raise ValueError(
                f"COCO image file_name escapes dataset root: {file_name!r}"
            ) from exc
        return resolved
    return None


def _install_file(src: Path, dst: Path, *, mode: str = "hardlink") -> None:
    from annolid.utils.atomic_io import install_file

    install_file(src, dst, mode=mode, overwrite=True)


def load_coco_pose_spec(data_yaml: Path) -> CocoPoseDatasetSpec:
    payload = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid YAML: {data_yaml}")

    fmt = str(payload.get("format") or payload.get("type") or "coco").strip().lower()
    if fmt not in {"coco", "coco_pose", "coco_keypoints"}:
        raise ValueError(f"Unsupported COCO spec type/format: {fmt!r}")

    root = payload.get("path")
    root_path = (
        _resolve_yaml_path(str(root), yaml_path=data_yaml) if root else data_yaml.parent
    )

    image_root_val = payload.get("image_root") or payload.get("images") or "."
    image_root = _resolve_dataset_path(
        str(image_root_val),
        yaml_path=data_yaml,
        root_path=root_path,
    )

    train_ann = None
    val_ann = None
    test_ann = None
    if payload.get("train"):
        train_ann = _resolve_dataset_path(
            str(payload.get("train")),
            yaml_path=data_yaml,
            root_path=root_path,
        )
    if payload.get("val"):
        val_ann = _resolve_dataset_path(
            str(payload.get("val")),
            yaml_path=data_yaml,
            root_path=root_path,
        )
    if payload.get("test"):
        test_ann = _resolve_dataset_path(
            str(payload.get("test")),
            yaml_path=data_yaml,
            root_path=root_path,
        )
    if train_ann is None and val_ann is None:
        raise ValueError("COCO spec requires at least one of 'train' or 'val'")

    ann_payload = None
    for candidate in (train_ann, val_ann, test_ann):
        if candidate is not None and candidate.exists():
            ann_payload = _load_coco_payload(candidate)
            break
    if ann_payload is None:
        missing = [str(p) for p in (train_ann, val_ann) if p is not None]
        raise ValueError(f"No readable COCO annotation JSON found: {missing}")

    from annolid.datasets.coco import extract_coco_categories

    cat_list = extract_coco_categories(ann_payload)
    category_names: List[str] = []
    category_id_to_index: Dict[int, int] = {}
    for cat in cat_list:
        if not isinstance(cat, dict):
            continue
        cid = _safe_int(cat.get("id"))
        if cid is None or cid in category_id_to_index:
            continue
        category_id_to_index[cid] = len(category_id_to_index)
        category_names.append(str(cat.get("name") or f"class_{cid}"))
    if not category_names:
        category_names = ["animal"]
        category_id_to_index = {1: 0}

    kpt_shape = payload.get("kpt_shape") or []
    kpt_count = 0
    kpt_dims = 3
    if isinstance(kpt_shape, (list, tuple)) and len(kpt_shape) >= 1:
        kpt_count = int(kpt_shape[0])
        if len(kpt_shape) >= 2:
            kpt_dims = int(kpt_shape[1])

    category_keypoints: List[str] = []
    for cat in cat_list:
        if not isinstance(cat, dict):
            continue
        raw = cat.get("keypoints")
        if isinstance(raw, list):
            category_keypoints = [str(x).strip() for x in raw if str(x).strip()]
            if category_keypoints:
                break

    if kpt_count <= 0 and category_keypoints:
        kpt_count = len(category_keypoints)

    if kpt_count <= 0:
        annotations = ann_payload.get("annotations")
        ann_list = annotations if isinstance(annotations, list) else []
        for ann in ann_list:
            if not isinstance(ann, dict):
                continue
            kpts = ann.get("keypoints")
            if isinstance(kpts, list) and len(kpts) >= 3:
                kpt_count = len(kpts) // 3
                break
    if kpt_count <= 0:
        raise ValueError("Could not infer keypoint count from COCO spec/annotations")

    if kpt_dims not in (2, 3):
        raise ValueError(f"Unsupported kpt_dims: {kpt_dims} (expected 2 or 3)")

    keypoint_names_raw = payload.get("keypoint_names")
    if isinstance(keypoint_names_raw, list):
        keypoint_names = [str(x).strip() for x in keypoint_names_raw if str(x).strip()]
    elif category_keypoints:
        keypoint_names = list(category_keypoints)
    else:
        keypoint_names = [f"kp_{i}" for i in range(int(kpt_count))]

    if len(keypoint_names) != int(kpt_count):
        raise ValueError(
            f"Expected {int(kpt_count)} keypoint names, got {len(keypoint_names)}"
        )

    from annolid.yolo.dataset_prep import validate_flip_idx

    flip_idx = None
    raw_flip = payload.get("flip_idx")
    if isinstance(raw_flip, (list, tuple)) and raw_flip:
        flip_idx = validate_flip_idx(raw_flip, int(kpt_count))
    if flip_idx is None and keypoint_names:
        inferred = _infer_flip_idx_from_names(keypoint_names, kpt_count=int(kpt_count))
        if inferred is not None:
            flip_idx = inferred

    raw_val_split = payload.get("val_split")
    val_split = _safe_float(raw_val_split)
    if val_split is None:
        val_split = 0.1 if val_ann is None else 0.0
    val_split = float(max(0.0, min(0.9, val_split)))

    raw_seed = payload.get("val_seed")
    val_seed = _safe_int(raw_seed)
    if val_seed is None:
        val_seed = 0
    auto_val_split = _safe_bool(payload.get("auto_val_split"), default=True)

    return CocoPoseDatasetSpec(
        root=root_path,
        image_root=image_root,
        train_ann=train_ann,
        val_ann=val_ann,
        kpt_count=int(kpt_count),
        kpt_dims=int(kpt_dims),
        keypoint_names=list(keypoint_names),
        flip_idx=flip_idx,
        category_names=list(category_names),
        category_id_to_index=dict(category_id_to_index),
        val_split=val_split,
        val_seed=int(val_seed),
        auto_val_split=bool(auto_val_split),
        test_ann=test_ann,
    )


def materialize_coco_pose_as_yolo(
    *,
    spec: CocoPoseDatasetSpec,
    output_dir: Path,
    link_mode: str = "hardlink",
) -> Path:
    output_dir = Path(output_dir).expanduser().resolve()
    protected_roots: List[Path] = [
        Path(spec.root).expanduser().resolve(),
        Path(spec.image_root).expanduser().resolve(),
    ]
    for ann_p in (spec.train_ann, spec.val_ann, spec.test_ann):
        if ann_p is not None:
            protected_roots.append(Path(ann_p).expanduser().resolve().parent)
    for prot in protected_roots:
        if output_dir == prot or output_dir in prot.parents:
            raise ValueError(
                f"Refusing to materialize YOLO dataset into COCO source root or ancestor: {output_dir}"
            )
    # Pre-validate annotation JSON payloads before removing an existing output_dir.
    preloaded_anns: Dict[Path, Dict[str, object]] = {}
    for ann_p in (spec.train_ann, spec.val_ann, spec.test_ann):
        if ann_p is not None and Path(ann_p).exists():
            preloaded_anns[Path(ann_p)] = _load_coco_payload(Path(ann_p))

    if output_dir.exists():
        shutil.rmtree(output_dir)
    (output_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
    (output_dir / "images" / "val").mkdir(parents=True, exist_ok=True)
    (output_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (output_dir / "labels" / "val").mkdir(parents=True, exist_ok=True)
    if spec.test_ann is not None:
        (output_dir / "images" / "test").mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / "test").mkdir(parents=True, exist_ok=True)

    def _convert_split(
        split_name: str,
        ann_path: Optional[Path],
        *,
        include_image_ids: Optional[set[int]] = None,
    ) -> int:
        if ann_path is None:
            return 0
        payload = preloaded_anns.get(Path(ann_path)) or _load_coco_payload(ann_path)
        images_raw = payload.get("images")
        ann_raw = payload.get("annotations")
        images_list = images_raw if isinstance(images_raw, list) else []
        ann_list = ann_raw if isinstance(ann_raw, list) else []

        images_by_id: Dict[int, Dict[str, object]] = {}
        for rec in images_list:
            if not isinstance(rec, dict):
                continue
            img_id = _safe_int(rec.get("id"))
            if img_id is None:
                continue
            images_by_id[img_id] = rec

        ann_by_image: Dict[int, List[Dict[str, object]]] = {}
        for rec in ann_list:
            if not isinstance(rec, dict):
                continue
            img_id = _safe_int(rec.get("image_id"))
            if img_id is None:
                continue
            ann_by_image.setdefault(img_id, []).append(rec)

        written = 0
        for image_id in sorted(images_by_id.keys()):
            if include_image_ids is not None and int(image_id) not in include_image_ids:
                continue
            image_rec = images_by_id[image_id]
            file_name = str(image_rec.get("file_name") or "").strip()
            if not file_name:
                continue
            src_image = _resolve_coco_image_path(
                file_name,
                root=spec.root,
                image_root=spec.image_root,
                ann_path=ann_path,
            )
            if src_image is None:
                continue

            width = _safe_int(image_rec.get("width")) or 0
            height = _safe_int(image_rec.get("height")) or 0
            if width <= 0 or height <= 0:
                try:
                    from PIL import ImageOps

                    with Image.open(src_image) as pil:
                        pil_t = ImageOps.exif_transpose(pil)
                        width, height = pil_t.size
                except Exception:
                    continue
            width_f = float(width)
            height_f = float(height)
            if width_f <= 0.0 or height_f <= 0.0:
                continue

            stem = f"{Path(file_name.replace(chr(92), '/')).stem}__{int(image_id)}"
            suffix = src_image.suffix or ".jpg"
            dst_image = output_dir / "images" / split_name / f"{stem}{suffix}"
            _install_file(src_image, dst_image, mode=link_mode)
            dst_label = output_dir / "labels" / split_name / f"{stem}.txt"

            lines: List[str] = []
            for ann in ann_by_image.get(image_id, []):
                if ann.get("iscrowd"):
                    continue
                bbox = ann.get("bbox")
                if not isinstance(bbox, list) or len(bbox) < 4:
                    continue
                try:
                    x, y, bw, bh = [float(v) for v in bbox[:4]]
                except Exception:
                    continue
                if (
                    not all(math.isfinite(v) for v in (x, y, bw, bh))
                    or bw <= 0.0
                    or bh <= 0.0
                ):
                    continue

                x1 = min(width_f, max(0.0, x))
                y1 = min(height_f, max(0.0, y))
                x2 = min(width_f, max(0.0, x + bw))
                y2 = min(height_f, max(0.0, y + bh))
                if x2 <= x1 or y2 <= y1:
                    continue
                cx = ((x1 + x2) / 2.0) / width_f
                cy = ((y1 + y2) / 2.0) / height_f
                nw = max(1e-8, (x2 - x1) / width_f)
                nh = max(1e-8, (y2 - y1) / height_f)

                category_id = _safe_int(ann.get("category_id"))
                if (
                    category_id is not None
                    and category_id not in spec.category_id_to_index
                ):
                    continue
                cls_idx = (
                    int(spec.category_id_to_index[category_id])
                    if category_id is not None
                    else 0
                )

                raw_kpts = ann.get("keypoints")
                if not isinstance(raw_kpts, list) or len(raw_kpts) < (
                    int(spec.kpt_count) * 3
                ):
                    continue

                kp_tokens: List[str] = []
                for i in range(int(spec.kpt_count)):
                    try:
                        x_px = float(raw_kpts[3 * i + 0])
                        y_px = float(raw_kpts[3 * i + 1])
                        v = float(raw_kpts[3 * i + 2])
                    except Exception:
                        x_px, y_px, v = 0.0, 0.0, 0.0

                    if (
                        not (
                            math.isfinite(x_px)
                            and math.isfinite(y_px)
                            and math.isfinite(v)
                        )
                        or v <= 0.0
                    ):
                        if int(spec.kpt_dims) == 2:
                            kp_tokens.extend(["0.000000", "0.000000"])
                        else:
                            kp_tokens.extend(["0.000000", "0.000000", "0"])
                        continue

                    x_n = float(np.clip(x_px / width_f, 0.0, 1.0))
                    y_n = float(np.clip(y_px / height_f, 0.0, 1.0))
                    if int(spec.kpt_dims) == 2:
                        kp_tokens.extend([f"{x_n:.6f}", f"{y_n:.6f}"])
                    else:
                        vis = 1 if v < 1.5 else 2
                        kp_tokens.extend([f"{x_n:.6f}", f"{y_n:.6f}", f"{vis:d}"])

                line = " ".join(
                    [
                        str(int(cls_idx)),
                        f"{cx:.6f}",
                        f"{cy:.6f}",
                        f"{nw:.6f}",
                        f"{nh:.6f}",
                        *kp_tokens,
                    ]
                )
                lines.append(line)

            dst_label.write_text(
                ("\n".join(lines) + ("\n" if lines else "")),
                encoding="utf-8",
            )
            written += 1
        return int(written)

    def _split_train_ids_for_val_from_train(
        ann_path: Path,
        *,
        val_split: float,
        seed: int,
    ) -> Tuple[set[int], set[int]]:
        from annolid.datasets.coco import _split_image_ids_for_val

        return _split_image_ids_for_val(
            ann_path,
            val_split=val_split,
            seed=seed,
            payload=_load_coco_payload(ann_path),
        )

    auto_val_split_used = False
    written_train = 0
    written_val = 0
    if (
        spec.train_ann is not None
        and spec.val_ann is None
        and spec.auto_val_split
        and float(spec.val_split) > 0.0
    ):
        train_ids, val_ids = _split_train_ids_for_val_from_train(
            spec.train_ann,
            val_split=float(spec.val_split),
            seed=int(spec.val_seed),
        )
        written_train = _convert_split(
            "train",
            spec.train_ann,
            include_image_ids=train_ids,
        )
        written_val = _convert_split(
            "val",
            spec.train_ann,
            include_image_ids=val_ids,
        )
        auto_val_split_used = bool(written_val > 0)
    else:
        written_train = _convert_split("train", spec.train_ann)
        written_val = _convert_split("val", spec.val_ann)

    written_test = (
        _convert_split("test", spec.test_ann)
        if spec.test_ann is not None and spec.test_ann.exists()
        else 0
    )

    should_fallback_val = (
        written_val == 0
        and written_train > 0
        and spec.val_ann is None
        and bool(spec.auto_val_split)
        and float(spec.val_split) > 0.0
    )
    val_entry = "images/train" if should_fallback_val else "images/val"
    names = list(spec.category_names or ["animal"])
    yolo_payload: Dict[str, object] = {
        "path": str(output_dir),
        "train": "images/train",
        "val": val_entry,
        "nc": int(max(1, len(names))),
        "names": names,
        "kpt_shape": [int(spec.kpt_count), int(spec.kpt_dims)],
        "kpt_names": {
            int(i): list(spec.keypoint_names) for i in range(int(max(1, len(names))))
        },
    }
    if spec.test_ann is not None or written_test > 0:
        yolo_payload["test"] = "images/test"
        yolo_payload["images_test_count"] = int(written_test)
    if spec.flip_idx:
        yolo_payload["flip_idx"] = [int(x) for x in spec.flip_idx]
    if auto_val_split_used:
        yolo_payload["auto_val_split"] = True
        yolo_payload["val_split"] = float(spec.val_split)
        yolo_payload["val_seed"] = int(spec.val_seed)
        yolo_payload["source_val_missing"] = True
    yolo_payload["images_train_count"] = int(written_train)
    yolo_payload["images_val_count"] = int(written_val)

    from annolid.utils.atomic_io import atomic_write_text

    yolo_yaml = output_dir / "data.yaml"
    atomic_write_text(
        yolo_yaml,
        yaml.safe_dump(yolo_payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return yolo_yaml


@dataclass(frozen=True)
class LabelMePoseDatasetSpec:
    root: Path
    train_images: List[Path]
    val_images: List[Path]
    train_json: List[Optional[Path]]
    val_json: List[Optional[Path]]
    kpt_count: int
    kpt_dims: int
    keypoint_names: List[str]
    flip_idx: Optional[List[int]]


def _load_kpt_names(payload: Dict[str, object], *, kpt_count: int) -> List[str]:
    names: List[str] = []

    raw = payload.get("keypoint_names")
    if isinstance(raw, list):
        names = [str(x).strip() for x in raw if str(x).strip()]

    if not names:
        raw = payload.get("kpt_names")
        if isinstance(raw, list):
            names = [str(x).strip() for x in raw if str(x).strip()]

    if not names:
        raw = payload.get("kpt_names")
        if isinstance(raw, dict) and raw:
            if 0 in raw:
                candidate = raw.get(0)
            elif "0" in raw:
                candidate = raw.get("0")
            else:
                candidate = next(iter(raw.values()))
            if isinstance(candidate, list):
                names = [str(x).strip() for x in candidate if str(x).strip()]

    if not names:
        kpt_labels = payload.get("kpt_labels")
        if isinstance(kpt_labels, dict) and kpt_labels:
            by_idx: Dict[int, str] = {}
            for key, value in kpt_labels.items():
                try:
                    idx = int(key)
                except Exception:
                    continue
                label = str(value or "").strip()
                if label:
                    by_idx[idx] = label
            if by_idx:
                ordered = [by_idx.get(i, "") for i in range(int(kpt_count))]
                if all(ordered):
                    names = ordered

    if len(names) != int(kpt_count):
        raise ValueError(f"Expected {int(kpt_count)} keypoint names, got {len(names)}")
    return names


def _labelme_iter_pairs_from_dir(root: Path) -> Tuple[List[Path], List[Optional[Path]]]:
    from annolid.datasets.labelme_collection import (
        is_non_labelme_json,
        resolve_image_path,
    )
    from annolid.utils.annotation_store import iter_dual_source_frame_paths

    images: List[Path] = []
    jsons: List[Optional[Path]] = []
    for json_path in iter_dual_source_frame_paths(
        Path(root),
        recursive=True,
        exclude_json=is_non_labelme_json,
        canonical_store_only=False,
    ):
        image_path = resolve_image_path(Path(json_path))
        if image_path is None:
            continue
        images.append(Path(image_path).expanduser().resolve())
        jsons.append(Path(json_path).expanduser().resolve())
    return images, jsons


def _labelme_iter_pairs_from_jsonl(
    index_path: Path,
) -> Tuple[List[Path], List[Optional[Path]]]:
    from annolid.datasets.labelme_collection import iter_label_index_records
    from annolid.utils.annotation_store import (
        AnnotationStore,
        iter_annotation_stores_in_dir,
    )

    index_parent = Path(index_path).expanduser().resolve().parent
    latest_by_key: Dict[str, Tuple[Path, Optional[Path]]] = {}
    key_order: List[str] = []
    for rec in iter_label_index_records(Path(index_path)):
        img = rec.get("image_path")
        js = rec.get("json_path")
        if not isinstance(img, str) or not img.strip():
            continue
        raw_img = Path(img.strip()).expanduser()
        img_path = (
            raw_img.resolve()
            if raw_img.is_absolute()
            else (index_parent / raw_img).resolve()
        )
        js_path: Optional[Path] = None
        if isinstance(js, str) and js.strip():
            raw_js = Path(js.strip()).expanduser()
            js_path = (
                raw_js.resolve()
                if raw_js.is_absolute()
                else (index_parent / raw_js).resolve()
            )
        if not img_path.exists():
            continue
        resolved_js: Optional[Path] = None
        if js_path is not None:
            if js_path.exists():
                resolved_js = js_path
            else:
                try:
                    fnum = AnnotationStore.frame_number_from_path(js_path)
                    if fnum is not None:
                        store = AnnotationStore.for_frame_path(js_path)
                        if store.store_path.exists() and store.has_frame_fast(
                            int(fnum)
                        ):
                            resolved_js = js_path
                        elif js_path.parent.is_dir():
                            for extra_store in iter_annotation_stores_in_dir(
                                js_path.parent
                            ):
                                if extra_store == store.store_path:
                                    continue
                                if AnnotationStore(extra_store).has_frame_fast(
                                    int(fnum)
                                ):
                                    resolved_js = js_path
                                    break
                except Exception:
                    resolved_js = None
        dedup_key = str(resolved_js or img_path)
        if dedup_key not in latest_by_key:
            key_order.append(dedup_key)
        latest_by_key[dedup_key] = (img_path, resolved_js)
    images = [latest_by_key[k][0] for k in key_order]
    jsons = [latest_by_key[k][1] for k in key_order]
    return images, jsons


def _labelme_iter_pairs_from_list(
    list_path: Path,
) -> Tuple[List[Path], List[Optional[Path]]]:
    from annolid.datasets.labelme_collection import resolve_image_path

    try:
        lines = Path(list_path).read_text(encoding="utf-8").splitlines()
    except Exception:
        return [], []

    images: List[Path] = []
    jsons: List[Optional[Path]] = []
    base = Path(list_path).parent
    for line in lines:
        raw = str(line).strip()
        if not raw or raw.startswith("#"):
            continue
        p = Path(raw).expanduser()
        if not p.is_absolute():
            p = (base / p).resolve()
        if not p.exists():
            continue
        if p.suffix.lower() == _LABELME_SUFFIX:
            image_path = resolve_image_path(p)
            if image_path is None or not Path(image_path).exists():
                continue
            images.append(Path(image_path).expanduser().resolve())
            jsons.append(Path(p).expanduser().resolve())
            continue
        if p.suffix.lower() in _IMAGE_SUFFIXES:
            images.append(Path(p).expanduser().resolve())
            candidate = _image_to_labelme_path(Path(p))
            jsons.append(candidate if candidate.exists() else None)
            continue
    return images, jsons


def load_labelme_pose_spec(data_yaml: Path) -> LabelMePoseDatasetSpec:
    payload = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid YAML: {data_yaml}")

    fmt = str(payload.get("format") or payload.get("type") or "labelme").strip().lower()
    if fmt not in {"labelme", "labelme_pose", "labelme_dinokpseg"}:
        raise ValueError(f"Unsupported LabelMe spec type/format: {fmt!r}")

    root = payload.get("path")
    if root:
        root_path = _resolve_yaml_path(str(root), yaml_path=data_yaml)
    else:
        root_path = data_yaml.parent

    kpt_shape = payload.get("kpt_shape") or []
    if not isinstance(kpt_shape, (list, tuple)) or len(kpt_shape) < 2:
        raise ValueError("LabelMe spec missing kpt_shape")
    kpt_count = int(kpt_shape[0])
    kpt_dims = int(kpt_shape[1])
    if kpt_dims not in (2, 3):
        raise ValueError(f"Unsupported kpt_dims: {kpt_dims} (expected 2 or 3)")

    keypoint_names = _load_kpt_names(payload, kpt_count=kpt_count)

    from annolid.yolo.dataset_prep import validate_flip_idx

    flip_idx = None
    raw_flip = payload.get("flip_idx")
    if isinstance(raw_flip, (list, tuple)) and raw_flip:
        flip_idx = validate_flip_idx(raw_flip, kpt_count)
    if flip_idx is None and keypoint_names:
        inferred = _infer_flip_idx_from_names(keypoint_names, kpt_count=kpt_count)
        if inferred is not None:
            flip_idx = inferred

    def _load_split(value: object) -> Tuple[List[Path], List[Optional[Path]]]:
        if not value:
            return [], []
        split_path = _resolve_dataset_path(
            str(value),
            yaml_path=data_yaml,
            root_path=root_path,
        )
        if not split_path.exists():
            from annolid.datasets.labelme_collection import DEFAULT_LABEL_INDEX_DIRNAME

            fallback = root_path / DEFAULT_LABEL_INDEX_DIRNAME / Path(value).name
            if fallback.exists():
                split_path = fallback
        if split_path.is_dir():
            return _labelme_iter_pairs_from_dir(split_path)
        if split_path.is_file():
            if split_path.suffix.lower() == ".jsonl":
                return _labelme_iter_pairs_from_jsonl(split_path)
            if split_path.suffix.lower() in {".txt", ".list"}:
                return _labelme_iter_pairs_from_list(split_path)
            if split_path.suffix.lower() == _LABELME_SUFFIX:
                from annolid.datasets.labelme_collection import resolve_image_path

                img_p = resolve_image_path(split_path)
                if img_p is not None and Path(img_p).exists():
                    return [Path(img_p).expanduser().resolve()], [
                        split_path.expanduser().resolve()
                    ]
                return [], []
            return _labelme_iter_pairs_from_list(split_path)
        return [], []

    train_images, train_json = _load_split(payload.get("train"))
    val_images, val_json = _load_split(payload.get("val"))

    return LabelMePoseDatasetSpec(
        root=root_path,
        train_images=train_images,
        val_images=val_images,
        train_json=train_json,
        val_json=val_json,
        kpt_count=kpt_count,
        kpt_dims=kpt_dims,
        keypoint_names=keypoint_names,
        flip_idx=flip_idx,
    )
