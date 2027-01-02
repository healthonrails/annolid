"""Body-part segmentation dataset schema, builders, and format exporters.

Supports converting pixel-exact per-instance body-part ID maps (such as those
produced by Annolid's 3D two-mouse simulation or tracked body-part pipelines)
into three synchronized training formats:

1. **YOLO-Seg hierarchical polygons** (``images/``, ``labels/``, ``data.yaml``):
   parent animal body polygons (``resident``, ``intruder``) plus anatomical
   body-part polygons (``head``, ``snout``, ``ear``, ``torso``, ``tail``) so a
   single-stage instance segmentation model (e.g. ``YOLO11n-seg``) can localize
   both animal identities and body parts.
2. **COCO Instance Segmentation JSON** (``annotations/{train,val}.json``) with
   polygon segmentations, bounding boxes, and areas.
3. **Dense per-instance semantic part maps** (``semantic_masks/{split}/*.png``)
   encoding canonical anatomical part IDs (``0=bg, 1=head, 2=snout, 3=ear,
   4=torso, 5=tail``) alongside parent ``track_id`` masks for temporal VOS
   body-part segmentation models (e.g. Compressed Cutie-BodyPartSeg).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

# Raw 3D fine mesh IDs emitted by Annolid's two_mice.html segmentation pass.
SIM_FINE_ID_TO_NAME: Dict[int, str] = {
    1: "head",
    2: "snout",
    3: "left_ear",
    4: "right_ear",
    5: "neck",
    6: "torso",
    7: "left_forelimb",
    8: "right_forelimb",
    9: "left_hindlimb",
    10: "right_hindlimb",
    11: "tail",
}

# Canonical semantic body-part IDs for pose-oriented mouse body-part segmentation.
# Keeping ears chirality-agnostic (`ear`) avoids mirror confusion during pixel
# segmentation; left/right identity is resolved deterministically from spine heading.
SEMANTIC_PART_NAMES: Tuple[str, ...] = (
    "background",
    "head",
    "snout",
    "ear",
    "torso",
    "tail",
)
SEMANTIC_PART_NAME_TO_ID: Dict[str, int] = {
    name: idx for idx, name in enumerate(SEMANTIC_PART_NAMES)
}

# Hierarchical YOLO-Seg / COCO-Seg class order: whole-animal classes first,
# followed by anatomical body-part classes.
HIERARCHICAL_SEG_CLASSES: Tuple[str, ...] = (
    "resident",
    "intruder",
    "head",
    "snout",
    "ear",
    "torso",
    "tail",
)
HIERARCHICAL_CLASS_TO_ID: Dict[str, int] = {
    name: idx for idx, name in enumerate(HIERARCHICAL_SEG_CLASSES)
}
_KNOWN_BODY_PART_NAMES: frozenset[str] = frozenset(
    set(SEMANTIC_PART_NAMES[1:]) | set(SIM_FINE_ID_TO_NAME.values())
)


def _ensure_2d_mask(mask: np.ndarray, *, name: str) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got shape {arr.shape}.")
    return arr


@dataclass(frozen=True)
class BodyPartPolygonRecord:
    """Single polygon instance in a body-part segmentation dataset."""

    class_id: int
    class_name: str
    points_xy: List[Tuple[float, float]]
    bbox_xywh: Tuple[float, float, float, float]
    area: float
    track_id: int
    is_parent_instance: bool = False


@dataclass
class BodyPartDatasetStats:
    """Summary statistics validating a built body-part segmentation dataset."""

    images_by_split: Dict[str, int] = field(default_factory=dict)
    polygons_by_class: Dict[str, int] = field(default_factory=dict)
    semantic_masks_by_split: Dict[str, int] = field(default_factory=dict)
    empty_label_files: int = 0


def expand_snout_muzzle_mask(
    snout_tip_mask: np.ndarray,
    head_mask: np.ndarray,
    torso_mask: Optional[np.ndarray] = None,
    *,
    radius_ratio: float = 0.42,
    min_radius_px: float = 6.0,
    max_radius_px: float = 14.0,
) -> np.ndarray:
    """Expand a tiny rhinarium tip mask into a segmentable anterior muzzle/snout cap.

    In top-down rodent imagery the anatomical rhinarium mesh can be only 2–4 px
    wide, too small for 512 px instance segmentation or 64x64 ROI semantic
    decoders. This helper defines the snout as the anterior muzzle cap of
    ``head_mask`` centered on the rhinarium tip (or, if the rhinarium is
    occluded, the anterior 22% of ``head_mask`` farthest from ``torso_mask``).
    """
    snout_b = _ensure_2d_mask(snout_tip_mask, name="snout_tip_mask").astype(
        bool, copy=False
    )
    head_b = _ensure_2d_mask(head_mask, name="head_mask").astype(bool, copy=False)
    if snout_b.shape != head_b.shape:
        raise ValueError(
            f"snout_tip_mask shape {snout_b.shape} does not match head_mask shape {head_b.shape}."
        )
    head_or_snout = head_b | snout_b
    h_area = int(np.count_nonzero(head_or_snout))
    if h_area < 6:
        return snout_b

    # Compute effective head diameter to scale muzzle radius cleanly across resolutions
    head_diam = float(np.sqrt(4.0 * float(h_area) / np.pi))
    radius = float(np.clip(radius_ratio * head_diam, min_radius_px, max_radius_px))

    if np.any(snout_b):
        sy, sx = np.nonzero(snout_b)
        tip_cx, tip_cy = float(sx.mean()), float(sy.mean())
        hy, hx = np.nonzero(head_or_snout)
        d2 = (hx.astype(np.float32) - tip_cx) ** 2 + (
            hy.astype(np.float32) - tip_cy
        ) ** 2
        keep = d2 <= (radius * radius)
        out = np.zeros_like(snout_b, dtype=bool)
        out[hy[keep], hx[keep]] = True
        out |= snout_b
        return out

    # Fallback when rhinarium tip is occluded (e.g., head tilted down):
    # anterior 22% of head pixels along torso -> head direction
    if torso_mask is not None:
        torso_b = _ensure_2d_mask(torso_mask, name="torso_mask").astype(
            bool, copy=False
        )
        if torso_b.shape == head_b.shape and int(np.count_nonzero(torso_b)) >= 12:
            ty, tx = np.nonzero(torso_b)
            hy, hx = np.nonzero(head_b)
            fwd = np.array(
                [float(hx.mean() - tx.mean()), float(hy.mean() - ty.mean())],
                dtype=np.float64,
            )
            nrm = float(np.linalg.norm(fwd))
            if nrm > 2.0:
                fwd /= nrm
                proj = hx.astype(np.float64) * fwd[0] + hy.astype(np.float64) * fwd[1]
                thresh = float(np.percentile(proj, 78.0))
                keep = proj >= thresh
                out = np.zeros_like(snout_b, dtype=bool)
                out[hy[keep], hx[keep]] = True
                return out

    return snout_b


def fine_id_map_to_semantic_parts(
    track_map: np.ndarray,
    fine_map: np.ndarray,
    *,
    target_track_id: Optional[int] = None,
    include_limbs_in_torso: bool = True,
    expand_snout_muzzle: bool = True,
) -> np.ndarray:
    """Map raw 3D fine mesh IDs into canonical 6-class semantic part IDs.

    Mapping:
    - ``fine_id == 1`` (head) -> ``1`` (head)
    - ``fine_id == 2`` (snout, optionally expanded to anterior muzzle cap) -> ``2`` (snout)
    - ``fine_id in {3, 4}`` (left_ear, right_ear) -> ``3`` (ear)
    - ``fine_id in {5, 6}`` (neck, torso) + optional limbs ``{7..10}`` -> ``4`` (torso)
    - ``fine_id == 11`` (tail) -> ``5`` (tail)
    """
    track_2d = _ensure_2d_mask(track_map, name="track_map")
    fine_2d = _ensure_2d_mask(fine_map, name="fine_map")
    if track_2d.shape != fine_2d.shape:
        raise ValueError(
            f"track_map shape {track_2d.shape} does not match fine_map shape {fine_2d.shape}."
        )
    sem = np.zeros(fine_2d.shape, dtype=np.uint8)
    track_ids = (
        [int(target_track_id)]
        if target_track_id is not None
        else [int(t) for t in np.unique(track_2d) if int(t) > 0]
    )
    for tid in track_ids:
        fg = track_2d == tid
        if not np.any(fg):
            continue
        head_m = fg & (fine_2d == 1)
        snout_m = fg & (fine_2d == 2)
        ear_m = fg & ((fine_2d == 3) | (fine_2d == 4))
        torso_m = fg & ((fine_2d == 5) | (fine_2d == 6))
        if include_limbs_in_torso:
            torso_m |= fg & (fine_2d >= 7) & (fine_2d <= 10)
        tail_m = fg & (fine_2d == 11)

        if expand_snout_muzzle:
            snout_m = expand_snout_muzzle_mask(snout_m, head_m, torso_m)

        sem[torso_m] = SEMANTIC_PART_NAME_TO_ID["torso"]
        sem[tail_m] = SEMANTIC_PART_NAME_TO_ID["tail"]
        sem[head_m] = SEMANTIC_PART_NAME_TO_ID["head"]
        sem[snout_m & (~ear_m)] = SEMANTIC_PART_NAME_TO_ID["snout"]
        sem[ear_m] = SEMANTIC_PART_NAME_TO_ID["ear"]
    return sem


def mask_to_clean_polygons(
    binary_mask: np.ndarray,
    *,
    min_area_px: float = 12.0,
    approx_epsilon: float = 1.0,
    max_contours: int = 2,
    dilate_px: int = 0,
) -> List[Tuple[List[Tuple[float, float]], Tuple[float, float, float, float], float]]:
    """Extract clean exterior polygons ``[(points_xy, bbox_xywh, area), ...]`` from a binary mask."""
    if int(max_contours) <= 0:
        return []
    mask_2d = _ensure_2d_mask(binary_mask, name="binary_mask")
    mask_u8 = mask_2d.astype(bool, copy=False).astype(np.uint8) * 255
    if dilate_px > 0 and np.any(mask_u8):
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1)
        )
        mask_u8 = cv2.dilate(mask_u8, k)
    if int(np.count_nonzero(mask_u8)) < max(4, int(min_area_px)):
        return []

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    out: List[
        Tuple[List[Tuple[float, float]], Tuple[float, float, float, float], float]
    ] = []
    for cnt in contours:
        raw_area = float(cv2.contourArea(cnt))
        if raw_area < min_area_px:
            continue
        approx = cv2.approxPolyDP(cnt, float(approx_epsilon), True)
        pts_arr = approx if len(approx) >= 3 else cnt
        poly_area = float(cv2.contourArea(pts_arr)) if len(pts_arr) >= 3 else 0.0
        if poly_area < min_area_px and pts_arr is not cnt and len(cnt) >= 3:
            pts_arr = cnt
            poly_area = raw_area
        if len(pts_arr) < 3 or poly_area < min_area_px:
            continue
        pts_xy = [(float(pt[0][0]), float(pt[0][1])) for pt in pts_arr]
        xs = [p[0] for p in pts_xy]
        ys = [p[1] for p in pts_xy]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        if (x1 - x0) < 1.0 or (y1 - y0) < 1.0:
            continue
        out.append((pts_xy, (x0, y0, x1 - x0, y1 - y0), poly_area))
        if len(out) >= int(max_contours):
            break
    return out


def extract_hierarchical_body_part_polygons(
    track_map: np.ndarray,
    fine_map: np.ndarray,
    coarse_map: np.ndarray,
    *,
    track_id_to_parent_class: Optional[Mapping[int, str]] = None,
    include_proximal_tail_only_px: Optional[float] = None,
) -> List[BodyPartPolygonRecord]:
    """Convert `(track_map, fine_map, coarse_map)` into hierarchical YOLO/COCO polygons.

    Emits:
    - Parent animal body mask (`resident`/`intruder`, excluding thin tail so parent boxes
      stay tight around the animal body and match pose detection scale).
    - Per-animal anatomical body parts:
      - `head` (union of skull + snout + ears, giving a robust large head mask even
        when a cranial headstage partially covers the skull!)
      - `snout` (anterior muzzle/nose region, slightly dilated when tiny so it stays
        segmentable at 512px)
      - `ear` (separate left & right pinna polygons, each slightly stabilized)
      - `torso` (neck + torso + limbs trunk)
      - `tail` (tail mask, optionally clipped to proximal segment if requested)
    """
    parent_map = (
        dict(track_id_to_parent_class)
        if track_id_to_parent_class is not None
        else {1: "resident", 2: "intruder"}
    )
    proximal_tail_px: Optional[float] = None
    if include_proximal_tail_only_px is not None:
        raw_px = float(include_proximal_tail_only_px)
        if np.isfinite(raw_px) and raw_px > 0.0:
            proximal_tail_px = raw_px
    records: List[BodyPartPolygonRecord] = []

    unique_tracks = [int(t) for t in np.unique(track_map) if int(t) > 0]
    for tid in unique_tracks:
        parent_name = parent_map.get(tid)
        if parent_name not in HIERARCHICAL_CLASS_TO_ID:
            continue

        # 1. Parent whole-body silhouette (exclude tail coarse_id == 4)
        body_mask = (track_map == tid) & (coarse_map != 4)
        for pts_xy, bbox, area in mask_to_clean_polygons(
            body_mask, min_area_px=40.0, approx_epsilon=1.2, max_contours=1
        ):
            records.append(
                BodyPartPolygonRecord(
                    class_id=HIERARCHICAL_CLASS_TO_ID[parent_name],
                    class_name=parent_name,
                    points_xy=pts_xy,
                    bbox_xywh=bbox,
                    area=area,
                    track_id=tid,
                    is_parent_instance=True,
                )
            )

        fg = track_map == tid

        # 2. Head union (skull + snout + ears) — large robust head target
        head_union = fg & (
            (fine_map == 1) | (fine_map == 2) | (fine_map == 3) | (fine_map == 4)
        )
        for pts_xy, bbox, area in mask_to_clean_polygons(
            head_union, min_area_px=20.0, approx_epsilon=1.0, max_contours=1
        ):
            records.append(
                BodyPartPolygonRecord(
                    class_id=HIERARCHICAL_CLASS_TO_ID["head"],
                    class_name="head",
                    points_xy=pts_xy,
                    bbox_xywh=bbox,
                    area=area,
                    track_id=tid,
                )
            )

        # 3. Snout (anterior muzzle cap anchored on rhinarium) — large enough to segment reliably
        torso_mask = fg & (fine_map >= 5) & (fine_map <= 10)
        snout_mask = expand_snout_muzzle_mask(
            fg & (fine_map == 2),
            fg & (fine_map == 1),
            torso_mask,
        )
        for pts_xy, bbox, area in mask_to_clean_polygons(
            snout_mask,
            min_area_px=12.0,
            approx_epsilon=0.8,
            max_contours=1,
            dilate_px=1,
        ):
            records.append(
                BodyPartPolygonRecord(
                    class_id=HIERARCHICAL_CLASS_TO_ID["snout"],
                    class_name="snout",
                    points_xy=pts_xy,
                    bbox_xywh=bbox,
                    area=area,
                    track_id=tid,
                )
            )

        # 4. Left & right ears individually as chirality-agnostic `ear` polygons
        for ear_fine_id in (3, 4):
            ear_mask = fg & (fine_map == ear_fine_id)
            for pts_xy, bbox, area in mask_to_clean_polygons(
                ear_mask,
                min_area_px=8.0,
                approx_epsilon=0.8,
                max_contours=1,
                dilate_px=1,
            ):
                records.append(
                    BodyPartPolygonRecord(
                        class_id=HIERARCHICAL_CLASS_TO_ID["ear"],
                        class_name="ear",
                        points_xy=pts_xy,
                        bbox_xywh=bbox,
                        area=area,
                        track_id=tid,
                    )
                )

        # 5. Torso (neck + torso + limbs)
        for pts_xy, bbox, area in mask_to_clean_polygons(
            torso_mask, min_area_px=30.0, approx_epsilon=1.1, max_contours=1
        ):
            records.append(
                BodyPartPolygonRecord(
                    class_id=HIERARCHICAL_CLASS_TO_ID["torso"],
                    class_name="torso",
                    points_xy=pts_xy,
                    bbox_xywh=bbox,
                    area=area,
                    track_id=tid,
                )
            )

        # 6. Tail (dilated 1px because mouse tails are thin 3-5px structures)
        tail_mask = fg & (fine_map == 11)
        if proximal_tail_px is not None and np.any(tail_mask) and np.any(torso_mask):
            # Keep tail pixels within `proximal_tail_px` of torso so tail boxes stay compact.
            # Crop distanceTransform to the combined tail+torso bbox (+1px margin) for O(bbox) cost.
            union_ys, union_xs = np.nonzero(tail_mask | torso_mask)
            h_img, w_img = torso_mask.shape[:2]
            y0 = max(0, int(union_ys.min()) - 1)
            y1 = min(h_img, int(union_ys.max()) + 2)
            x0 = max(0, int(union_xs.min()) - 1)
            x1 = min(w_img, int(union_xs.max()) + 2)
            inv_torso_crop = (~torso_mask[y0:y1, x0:x1]).astype(np.uint8)
            dist_crop = cv2.distanceTransform(inv_torso_crop, cv2.DIST_L2, 3)
            cropped_tail = tail_mask[y0:y1, x0:x1] & (dist_crop <= proximal_tail_px)
            tail_mask = np.zeros_like(tail_mask)
            tail_mask[y0:y1, x0:x1] = cropped_tail

        for pts_xy, bbox, area in mask_to_clean_polygons(
            tail_mask, min_area_px=12.0, approx_epsilon=1.0, max_contours=1, dilate_px=1
        ):
            records.append(
                BodyPartPolygonRecord(
                    class_id=HIERARCHICAL_CLASS_TO_ID["tail"],
                    class_name="tail",
                    points_xy=pts_xy,
                    bbox_xywh=bbox,
                    area=area,
                    track_id=tid,
                )
            )

    return records


def format_yolo_seg_lines(
    records: Sequence[BodyPartPolygonRecord],
    *,
    image_width: int,
    image_height: int,
) -> List[str]:
    """Serialize polygon records into normalized Ultralytics YOLO-Seg label lines."""
    if int(image_width) <= 0 or int(image_height) <= 0:
        raise ValueError(
            f"image_width ({image_width}) and image_height ({image_height}) must be positive."
        )
    w = float(image_width)
    h = float(image_height)
    lines: List[str] = []
    for rec in records:
        cid = int(rec.class_id)
        if cid < 0 or len(rec.points_xy) < 3:
            continue
        coords: List[str] = [str(cid)]
        valid = True
        for x, y in rec.points_xy:
            xf = float(x)
            yf = float(y)
            if not (np.isfinite(xf) and np.isfinite(yf)):
                valid = False
                break
            nx = max(0.0, min(1.0, xf / w))
            ny = max(0.0, min(1.0, yf / h))
            coords.append(f"{nx:.6f}")
            coords.append(f"{ny:.6f}")
        if valid:
            lines.append(" ".join(coords))
    return lines


def write_yolo_seg_data_yaml(
    dataset_root: str | Path,
    *,
    class_names: Sequence[str] = HIERARCHICAL_SEG_CLASSES,
) -> Path:
    """Write a clean Ultralytics YOLO-Seg ``data.yaml`` file atomically."""
    import yaml

    from annolid.utils.atomic_io import atomic_write_text

    root = Path(dataset_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    payload = {
        "path": str(root),
        "train": "images/train",
        "val": "images/val",
        "names": {idx: str(name) for idx, name in enumerate(class_names)},
    }
    out_path = root / "data.yaml"
    atomic_write_text(
        out_path,
        yaml.safe_dump(payload, sort_keys=False),
        encoding="utf-8",
    )
    return out_path


def write_coco_seg_split(
    out_json_path: str | Path,
    *,
    images: Sequence[Mapping[str, Any]],
    annotations: Sequence[Mapping[str, Any]],
    class_names: Sequence[str] = HIERARCHICAL_SEG_CLASSES,
    supercategories: Optional[Mapping[str, str]] = None,
) -> Path:
    """Write a standard COCO instance segmentation annotation file atomically."""
    from annolid.utils.atomic_io import atomic_write_json

    out_path = Path(out_json_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    super_override = dict(supercategories or {})

    def _resolve_supercategory(name: str) -> str:
        if name in super_override:
            return str(super_override[name])
        return (
            "body_part"
            if str(name).strip().lower() in _KNOWN_BODY_PART_NAMES
            else "animal"
        )

    payload = {
        "info": {
            "description": "Annolid hierarchical animal body-part segmentation dataset",
            "version": "1.0",
        },
        "licenses": [],
        "categories": [
            {
                "id": idx + 1,
                "name": name,
                "supercategory": _resolve_supercategory(str(name)),
            }
            for idx, name in enumerate(class_names)
        ],
        "images": list(images),
        "annotations": list(annotations),
    }
    atomic_write_json(out_path, payload, indent=2, trailing_newline=True)
    return out_path


def _load_class_names_from_data_yaml(root: Path) -> Dict[int, str]:
    default_map = {idx: name for idx, name in enumerate(HIERARCHICAL_SEG_CLASSES)}
    yaml_path = root / "data.yaml"
    if not yaml_path.is_file():
        return default_map
    try:
        import yaml

        loaded = yaml.safe_load(yaml_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return default_map
    if not isinstance(loaded, Mapping):
        return default_map
    raw_names = loaded.get("names")
    if isinstance(raw_names, Mapping):
        parsed: Dict[int, str] = {}
        for k, v in raw_names.items():
            try:
                parsed[int(k)] = str(v)
            except (TypeError, ValueError):
                continue
        return parsed or default_map
    if isinstance(raw_names, list):
        return {idx: str(v) for idx, v in enumerate(raw_names)} or default_map
    return default_map


def summarize_body_part_dataset(dataset_root: str | Path) -> BodyPartDatasetStats:
    """Audit a YOLO-Seg + semantic-mask body-part dataset directory."""
    from annolid.datasets.labelme_collection import IMAGE_EXTENSIONS

    root = Path(dataset_root)
    stats = BodyPartDatasetStats()
    class_name_map = _load_class_names_from_data_yaml(root)
    image_exts = set(IMAGE_EXTENSIONS)
    splits_to_check = ["train", "val"]
    if (root / "images" / "test").is_dir() or (root / "labels" / "test").is_dir():
        splits_to_check.append("test")
    for split in splits_to_check:
        img_dir = root / "images" / split
        imgs = (
            sorted(
                p
                for p in img_dir.iterdir()
                if p.is_file() and p.suffix.lower() in image_exts
            )
            if img_dir.is_dir()
            else []
        )
        stats.images_by_split[split] = len(imgs)
        sem_dir = root / "semantic_masks" / split
        if sem_dir.is_dir():
            stats.semantic_masks_by_split[split] = len(list(sem_dir.glob("*.png")))
        lbl_dir = root / "labels" / split
        if not lbl_dir.is_dir():
            continue
        for lp in sorted(lbl_dir.glob("*.txt")):
            raw = lp.read_text(encoding="utf-8", errors="replace").strip()
            if not raw:
                stats.empty_label_files += 1
                continue
            for line in raw.splitlines():
                toks = line.split()
                if len(toks) < 7 or (len(toks) - 1) % 2 != 0:
                    continue
                try:
                    cid = int(toks[0])
                except ValueError:
                    continue
                cname = class_name_map.get(cid, f"class_{cid}")
                stats.polygons_by_class[cname] = (
                    stats.polygons_by_class.get(cname, 0) + 1
                )
    return stats


def keypoints_and_mask_to_semantic_parts(
    instance_mask: np.ndarray,
    keypoints_xy: Mapping[str, Sequence[float]],
    *,
    snout_radius_ratio: float = 0.145,
    ear_radius_ratio: float = 0.105,
    tail_max_edt_ratio: float = 0.14,
) -> np.ndarray:
    """Convert sparse 7-keypoint mouse annotations + whole-body mask into 6-class semantic parts.

    Generates dense, strictly parent-contained, chirality-free semantic part masks
    (``0=bg, 1=head, 2=snout, 3=ear, 4=torso, 5=tail``) from standard CalMS21/MARS
    keypoints (``nose``, ``left_ear``, ``right_ear``, ``neck``, ``left_hip``,
    ``right_hip``, ``tail_base``) without requiring hand-drawn part polygons.
    Because both ears collapse into class ``3`` (``ear``), the output is invariant
    to whether input keypoints follow CalMS21 or anatomical left/right conventions.
    """
    fg = _ensure_2d_mask(instance_mask, name="instance_mask").astype(bool, copy=False)
    h, w = fg.shape
    sem = np.zeros((h, w), dtype=np.uint8)
    fg_n = int(np.count_nonzero(fg))
    if fg_n < 16:
        return sem

    def _pt(name: str) -> Optional[np.ndarray]:
        val = keypoints_xy.get(name)
        if val is None or len(val) < 2:
            return None
        try:
            if len(val) >= 3:
                vis = float(val[2])
                if not np.isfinite(vis) or vis <= 0.0:
                    return None
            x, y = float(val[0]), float(val[1])
        except (TypeError, ValueError):
            return None
        if not (np.isfinite(x) and np.isfinite(y)):
            return None
        return np.array([x, y], dtype=np.float64)

    nose = _pt("nose")
    neck = _pt("neck")
    tail_base = _pt("tail_base")
    left_ear = _pt("left_ear")
    right_ear = _pt("right_ear")
    left_hip = _pt("left_hip")
    right_hip = _pt("right_hip")

    if nose is None or tail_base is None:
        return sem

    scale_mask = max(24.0, float(np.sqrt(float(fg_n))))
    body_len = float(np.linalg.norm(nose - tail_base))
    if body_len < 10.0:
        body_len = scale_mask

    if neck is None:
        if left_ear is not None and right_ear is not None:
            ear_mid = 0.5 * (left_ear + right_ear)
            neck = 0.72 * ear_mid + 0.28 * tail_base
        else:
            neck = 0.65 * nose + 0.35 * tail_base

    head_vec = nose - neck
    head_len = float(np.linalg.norm(head_vec))
    if head_len < 3.0:
        head_vec = nose - tail_base
        head_len = float(np.linalg.norm(head_vec))
    has_head_axis = head_len >= 3.0
    u_head = head_vec / head_len if has_head_axis else np.zeros(2, dtype=np.float64)

    torso_vec = neck - tail_base
    torso_len = float(np.linalg.norm(torso_vec))
    if torso_len < 3.0:
        torso_vec = nose - tail_base
        torso_len = max(1e-6, float(np.linalg.norm(torso_vec)))
    u_torso = torso_vec / torso_len

    ys, xs = np.nonzero(fg)
    pts = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=-1)

    # Default every foreground pixel to torso (class 4)
    cls_fg = np.full(fg_n, SEMANTIC_PART_NAME_TO_ID["torso"], dtype=np.uint8)

    # 1. Tail (class 5): narrow posterior pixels extending behind tail_base
    # Crop distanceTransform to foreground bbox (+1px zero pad) for O(bbox) cost.
    y0 = max(0, int(ys.min()))
    y1 = min(h, int(ys.max()) + 1)
    x0 = max(0, int(xs.min()))
    x1 = min(w, int(xs.max()) + 1)
    fg_crop = np.zeros((y1 - y0 + 2, x1 - x0 + 2), dtype=np.uint8)
    fg_crop[1:-1, 1:-1] = fg[y0:y1, x0:x1].astype(np.uint8)
    edt_crop = cv2.distanceTransform(fg_crop, cv2.DIST_L2, 5)[1:-1, 1:-1]
    edt_fg = edt_crop[ys - y0, xs - x0].astype(np.float64)
    post_proj = (pts - tail_base[None, :]) @ (-u_torso)
    # Exclude hip region if hip landmarks are available
    max_tail_r = float(np.clip(tail_max_edt_ratio * body_len, 4.0, 16.0))
    tail_sel = (post_proj > max(4.0, 0.04 * body_len)) & (edt_fg <= max_tail_r)
    if left_hip is not None and right_hip is not None:
        hip_w = float(np.linalg.norm(left_hip - right_hip))
        hip_mid = 0.5 * (left_hip + right_hip)
        d_hip = np.linalg.norm(pts - hip_mid[None, :], axis=-1)
        tail_sel &= d_hip > max(0.35 * hip_w, 0.10 * body_len)
    cls_fg[tail_sel] = SEMANTIC_PART_NAME_TO_ID["tail"]

    # 2. Head (class 1): anterior to neck plane & within cranial radius
    head_proj = (pts - neck[None, :]) @ u_head
    head_center = 0.52 * nose + 0.48 * neck
    d_head = np.linalg.norm(pts - head_center[None, :], axis=-1)
    if has_head_axis:
        head_max_r = max(head_len * 1.15, 0.38 * body_len)
        head_sel = (head_proj > -0.04 * body_len) & (d_head <= head_max_r)
        # Prevent curled rump/tail_base pixels from being swept into head
        d_tb = np.linalg.norm(pts - tail_base[None, :], axis=-1)
        head_sel &= d_head < (d_tb * 1.05 + 4.0)
    else:
        # Extreme curling/rearing where nose, neck, and tail_base nearly coincide:
        # restrict head to a compact cranial disc around nose/neck instead of taking over torso.
        head_max_r = float(np.clip(0.26 * body_len, 8.0, 28.0))
        head_sel = d_head <= head_max_r
    cls_fg[head_sel] = SEMANTIC_PART_NAME_TO_ID["head"]

    # 3. Snout (class 2): anterior muzzle cap centered on nose tip inside head
    r_snout = float(np.clip(snout_radius_ratio * body_len, 5.5, 20.0))
    d_nose = np.linalg.norm(pts - nose[None, :], axis=-1)
    snout_sel = (d_nose <= r_snout) & (head_proj > 0.08 * head_len)
    if left_ear is not None and right_ear is not None:
        ear_mid = 0.5 * (left_ear + right_ear)
        snout_sel &= ((pts - ear_mid[None, :]) @ u_head) > -0.05 * body_len
    if not np.any(snout_sel):
        # Guarantee anterior snout seed even on extreme foreshortening
        snout_sel = d_nose <= max(r_snout, 7.0)
    cls_fg[snout_sel] = SEMANTIC_PART_NAME_TO_ID["snout"]

    # 4. Bilateral chirality-free ears (class 3)
    r_ear = float(np.clip(ear_radius_ratio * body_len, 4.5, 16.0))
    ear_sel = np.zeros(fg_n, dtype=bool)
    for ear_pt in (left_ear, right_ear):
        if ear_pt is None:
            continue
        d_ear = np.linalg.norm(pts - ear_pt[None, :], axis=-1)
        ear_sel |= d_ear <= r_ear
    # Keep snout tip crisp if mouse is tightly foreshortened
    ear_sel &= d_nose > (0.55 * r_snout)
    cls_fg[ear_sel] = SEMANTIC_PART_NAME_TO_ID["ear"]

    sem[ys, xs] = cls_fg
    return sem
