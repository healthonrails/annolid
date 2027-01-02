"""Mask-to-pose body-part synthesis, shape geometry/centroid, and entity-resolution helpers.

Used by ``annolid.annotation.pose_interop.labelme`` and
``annolid.annotation.pose_interop.labelme_coco_csv``. Heavy/optional libraries
(``numpy``, ``PIL``, ``pycocotools``, ``cv2``) are imported lazily inside
functions so lean ``annolid[gui]`` installs import this module cleanly.
"""

from __future__ import annotations

import ast
import json
import logging
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from annolid.annotation.pose_interop.model import (
    PoseDataset,
    PoseFrame,
    PoseInstance,
    dedup_preserve_order,
    is_finite_number,
)
from annolid.annotation.pose_schema import POSE_SCHEMA_PRESETS, PoseSchema
from annolid.annotation.shape_identity import parse_shape_identity
from annolid.utils.body_part_shapes import (
    extract_body_part_label,
    is_anatomical_body_part_label,
    is_body_part_shape_payload,
)
from annolid.utils.zone_shapes import is_zone_shape_payload

logger = logging.getLogger(__name__)

_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

_NON_INSTANCE_PREFIX_TOKENS = frozenset(
    {
        "left",
        "right",
        "l",
        "r",
        "front",
        "back",
        "rear",
        "fore",
        "hind",
        "upper",
        "lower",
        "mid",
        "middle",
        "top",
        "bottom",
        "inner",
        "outer",
        "distal",
        "proximal",
        "anterior",
        "posterior",
        "dorsal",
        "ventral",
        "head",
        "tail",
        "body",
        "spine",
        "neck",
        "ear",
        "eye",
        "paw",
        "leg",
        "arm",
        "wing",
        "fin",
        "hip",
        "shoulder",
        "nose",
        "snout",
        "base",
        "tip",
    }
)

_MOUSE_BODY_PART_ALIASES: Dict[str, str] = {
    "head": "head",
    "skull": "head",
    "snout": "snout",
    "nose": "snout",
    "rostrum": "snout",
    "muzzle": "snout",
    "ear": "ear",
    "ears": "ear",
    "left_ear": "ear",
    "right_ear": "ear",
    "torso": "torso",
    "body": "torso",
    "trunk": "torso",
    "back": "torso",
    "abdomen": "torso",
    "tail": "tail",
    "tail_base": "tail",
    "tail_tip": "tail",
}

_INSECT_BODY_PART_ALIASES: Dict[str, str] = {
    "head": "head",
    "thorax": "thorax",
    "abdomen": "abdomen",
}


def _find_sidecar_image(json_path: Path, payload: Mapping[str, Any]) -> Optional[Path]:
    base_dir = (
        json_path.expanduser().resolve()
        if json_path.is_dir()
        else json_path.parent.expanduser().resolve()
    )
    image_path_raw = payload.get("imagePath")
    if isinstance(image_path_raw, str) and image_path_raw.strip():
        normalized = image_path_raw.strip().replace("\\", "/")
        has_win_drive = len(normalized) >= 2 and normalized[1] == ":"
        if not has_win_drive:
            rel = Path(normalized)
            if not rel.is_absolute():
                try:
                    cand = (base_dir / rel).resolve()
                except OSError:
                    cand = None
                if (
                    cand is not None
                    and cand.is_relative_to(base_dir)
                    and cand.suffix.lower() in _IMAGE_EXTS
                    and cand.is_file()
                ):
                    return cand
        # Fallback to plain basename inside the annotation directory (never escaping base_dir).
        basename = Path(normalized).name
        if basename and basename not in {".", ".."}:
            try:
                local_cand = (base_dir / basename).resolve()
            except OSError:
                local_cand = None
            if (
                local_cand is not None
                and local_cand.is_relative_to(base_dir)
                and local_cand.suffix.lower() in _IMAGE_EXTS
                and local_cand.is_file()
            ):
                return local_cand
    if not json_path.is_dir():
        base = json_path.with_suffix("")
        for ext in _IMAGE_EXTS:
            cand = base.with_suffix(ext)
            try:
                resolved_cand = cand.resolve()
            except OSError:
                continue
            if resolved_cand.is_relative_to(base_dir) and resolved_cand.is_file():
                return resolved_cand
    return None


def _extract_shape_score(shape: Mapping[str, Any]) -> Optional[float]:
    for key in ("score", "class_score", "confidence", "likelihood"):
        val = shape.get(key)
        if is_finite_number(val):
            return float(val)
    return None


def _polygon_centroid(points: Sequence[Any]) -> Optional[Tuple[float, float]]:
    """Compute planar polygon centroid via shoelace formula with vertex-mean fallback."""
    pts: List[Tuple[float, float]] = []
    for pt in points:
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            if is_finite_number(pt[0]) and is_finite_number(pt[1]):
                pts.append((float(pt[0]), float(pt[1])))
    n = len(pts)
    if n == 0:
        return None
    if n == 1:
        return pts[0]
    if n == 2:
        return (0.5 * (pts[0][0] + pts[1][0]), 0.5 * (pts[0][1] + pts[1][1]))

    area2 = 0.0
    cx_num = 0.0
    cy_num = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        cross = x0 * y1 - x1 * y0
        area2 += cross
        cx_num += (x0 + x1) * cross
        cy_num += (y0 + y1) * cross
    if abs(area2) > 1e-9:
        cx = cx_num / (3.0 * area2)
        cy = cy_num / (3.0 * area2)
        if math.isfinite(cx) and math.isfinite(cy):
            return (cx, cy)

    cx = sum(p[0] for p in pts) / float(n)
    cy = sum(p[1] for p in pts) / float(n)
    if math.isfinite(cx) and math.isfinite(cy):
        return (cx, cy)
    return None


def _extract_shape_centroid(
    shape: Mapping[str, Any],
    *,
    img_hw: Optional[Tuple[int, int]] = None,
) -> Optional[Tuple[float, float]]:
    """Extract a 2D ``(x, y)`` centroid from any non-zone LabelMe shape."""
    stype = str(shape.get("shape_type") or "").strip().lower()
    points = shape.get("points")
    pts_list = points if isinstance(points, list) else []

    if stype in ("point", "circle"):
        if pts_list:
            pt0 = pts_list[0]
            if (
                isinstance(pt0, (list, tuple))
                and len(pt0) >= 2
                and is_finite_number(pt0[0])
                and is_finite_number(pt0[1])
            ):
                return (float(pt0[0]), float(pt0[1]))
        return None

    if stype == "rectangle":
        valid: List[Tuple[float, float]] = []
        for pt in pts_list[:2]:
            if (
                isinstance(pt, (list, tuple))
                and len(pt) >= 2
                and is_finite_number(pt[0])
                and is_finite_number(pt[1])
            ):
                valid.append((float(pt[0]), float(pt[1])))
        if len(valid) >= 2:
            return (
                0.5 * (valid[0][0] + valid[1][0]),
                0.5 * (valid[0][1] + valid[1][1]),
            )
        return None

    if stype == "mask" and shape.get("mask") is not None:
        if img_hw is not None and img_hw[0] > 0 and img_hw[1] > 0:
            try:
                import numpy as np
                from annolid.utils.annotation_compat import shape_to_mask

                mask_arr = shape_to_mask(
                    img_hw,
                    pts_list,
                    shape_type="mask",
                    mask=shape.get("mask"),
                )
                ys, xs = np.nonzero(mask_arr)
                if xs.size > 0:
                    return (float(np.mean(xs)), float(np.mean(ys)))
            except (
                ImportError,
                OSError,
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
                RuntimeError,
            ):
                logger.debug(
                    "Failed computing mask centroid; falling back to polygon centroid",
                    exc_info=True,
                )
        return _polygon_centroid(pts_list)

    if stype in ("line", "linestrip"):
        valid_pts = [
            (float(pt[0]), float(pt[1]))
            for pt in pts_list
            if isinstance(pt, (list, tuple))
            and len(pt) >= 2
            and is_finite_number(pt[0])
            and is_finite_number(pt[1])
        ]
        if not valid_pts:
            return None
        return (
            sum(p[0] for p in valid_pts) / float(len(valid_pts)),
            sum(p[1] for p in valid_pts) / float(len(valid_pts)),
        )

    # Polygon or unspecified multi-vertex shape
    if len(pts_list) >= 2:
        return _polygon_centroid(pts_list)
    return None


def _is_directional_or_anatomical_prefix(prefix: str) -> bool:
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", prefix.strip().lower()) if tok]
    if not tokens:
        return True
    return all(tok in _NON_INSTANCE_PREFIX_TOKENS for tok in tokens)


def _infer_underscore_instance_splits(
    raw_names: Sequence[str],
    *,
    schema_obj: Optional[PoseSchema] = None,
) -> Dict[str, Tuple[str, str]]:
    """Infer ``raw_name -> (instance, keypoint)`` when multiple animal prefixes share anatomical suffixes.

    Safely avoids splitting single-animal lateral/directional names such as ``left_ear`` or
    ``front_left_paw``.
    """
    unique_names = dedup_preserve_order(raw_names)
    if len(unique_names) < 2:
        return {}

    schema_kps = (
        {str(k).strip().lower() for k in schema_obj.keypoints if str(k).strip()}
        if schema_obj is not None
        else set()
    )
    candidates: Dict[str, Tuple[str, str]] = {}
    suffix_to_prefixes: Dict[str, set[str]] = {}

    for name in unique_names:
        if ":" in name or "_" not in name:
            continue
        parts = name.split("_")
        # Prefer the longest clean anatomical suffix (e.g. "mouse_1_left_ear" -> ("mouse_1", "left_ear")),
        # requiring the suffix to start with an anatomical/directional token (or exact schema keypoint)
        # rather than an animal/index token such as "1" in "mouse_1_nose".
        best: Optional[Tuple[str, str]] = None
        for split_idx in range(1, len(parts)):
            prefix = "_".join(parts[:split_idx]).strip()
            suffix = "_".join(parts[split_idx:]).strip()
            if not prefix or not suffix:
                continue
            if _is_directional_or_anatomical_prefix(prefix):
                continue
            suffix_low = suffix.lower()
            if suffix_low in schema_kps:
                best = (prefix, suffix)
                break
            first_suffix_tok = parts[split_idx].strip().lower()
            if (
                first_suffix_tok
                and (
                    first_suffix_tok in _NON_INSTANCE_PREFIX_TOKENS
                    or is_anatomical_body_part_label(first_suffix_tok)
                )
                and is_anatomical_body_part_label(suffix)
            ):
                best = (prefix, suffix)
                break
        if best is not None:
            candidates[name] = best
            suffix_to_prefixes.setdefault(best[1].lower(), set()).add(best[0])

    shared_prefixes: set[str] = set()
    for prefixes in suffix_to_prefixes.values():
        if len(prefixes) >= 2:
            shared_prefixes.update(prefixes)

    if len(shared_prefixes) < 2:
        return {}
    return {
        name: pair for name, pair in candidates.items() if pair[0] in shared_prefixes
    }


def _resolve_unprefixed_entity_plan(
    entries: Sequence[Tuple[str, Optional[int]]],
    *,
    schema_obj: Optional[PoseSchema],
    default_instance: str,
    tid_prefix: str,
) -> Dict[Tuple[str, Optional[int]], Tuple[str, str]]:
    """Disambiguate unprefixed ``(raw_name, tid)`` pairs into ``(instance_name, keypoint_name)``.

    Prevents sparse Cartesian products when whole-animal masks/tracks carry distinct
    tracker IDs (``mouse_1``/tid=1, ``mouse_2``/tid=2) or when body-part masks on a
    single animal receive distinct VOS object IDs (``nose``/tid=1, ``tail_base``/tid=2).
    """
    unique_pairs = list(dict.fromkeys(entries))
    if not unique_pairs:
        return {}

    schema_kps = (
        {str(k).strip().lower() for k in schema_obj.keypoints if str(k).strip()}
        if schema_obj is not None
        else set()
    )
    distinct_tids = {tid for _, tid in unique_pairs if tid is not None}

    if len(distinct_tids) <= 1:
        return {
            (raw_name, tid): (default_instance, raw_name)
            for raw_name, tid in unique_pairs
        }

    names_per_tid: Dict[int, set[str]] = {}
    tids_per_name: Dict[str, set[int]] = {}
    for raw_name, tid in unique_pairs:
        if tid is None:
            continue
        names_per_tid.setdefault(tid, set()).add(raw_name)
        tids_per_name.setdefault(raw_name, set()).add(tid)

    # Multi-animal keypoints grouped by shared track_id (e.g. tid=0 has nose+tail, tid=1 has nose+tail).
    if any(len(names) > 1 for names in names_per_tid.values()):
        return {
            (raw_name, tid): (
                f"{tid_prefix}_{tid}" if tid is not None else default_instance,
                raw_name,
            )
            for raw_name, tid in unique_pairs
        }

    # Same class repeated across multiple track IDs (e.g. "mouse" tid=1 and "mouse" tid=2).
    if any(len(tids) > 1 for tids in tids_per_name.values()):
        mapping: Dict[Tuple[str, Optional[int]], Tuple[str, str]] = {}
        for raw_name, tid in unique_pairs:
            if tid is None:
                mapping[(raw_name, tid)] = (raw_name, "centroid")
            elif len(tids_per_name.get(raw_name, ())) > 1:
                mapping[(raw_name, tid)] = (f"{raw_name}_{tid}", "centroid")
            else:
                mapping[(raw_name, tid)] = (raw_name, "centroid")
        return mapping

    # Strict 1-to-1 bijection between track ID and label name:
    # - All anatomical body parts (e.g. Cutie VOS tracking nose=1, ear=2, tail=3) -> single animal
    # - Distinct animal labels (e.g. mouse_1=1, mouse_2=2 or resident=0, intruder=1) -> multi-animal centroids
    unique_names = [raw_name for raw_name, _ in unique_pairs]
    all_body_parts = bool(unique_names) and all(
        (n.lower() in schema_kps) or is_anatomical_body_part_label(n)
        for n in unique_names
    )
    if all_body_parts:
        return {
            (raw_name, tid): (default_instance, raw_name)
            for raw_name, tid in unique_pairs
        }
    return {(raw_name, tid): (raw_name, "centroid") for raw_name, tid in unique_pairs}


def _extract_explicit_shape_identity(
    shape: Mapping[str, Any],
    *,
    payload_instance: str,
    pose_schema: Optional[PoseSchema],
) -> Tuple[str, str, Optional[int], str]:
    """Return ``(explicit_inst, explicit_kp, gid, raw_label)`` without guessing fallback inst."""
    identity = parse_shape_identity(
        shape,
        payload_instance=payload_instance,
        pose_schema=pose_schema,
        include_body_part_payload=True,
    )
    return (
        identity.instance,
        identity.keypoint,
        identity.group_id,
        identity.raw_label,
    )


def _infer_frame_hw(
    payload: Mapping[str, Any],
    source_json_path: Optional[Path],
) -> Tuple[int, int]:
    img_w = payload.get("imageWidth")
    img_h = payload.get("imageHeight")
    if (
        is_finite_number(img_w)
        and is_finite_number(img_h)
        and int(img_w) > 0
        and int(img_h) > 0
    ):
        return int(img_h), int(img_w)
    if source_json_path is not None:
        sidecar = _find_sidecar_image(source_json_path, payload)
        if sidecar is not None:
            try:
                from PIL import Image

                with Image.open(sidecar) as im:
                    if im.width > 0 and im.height > 0:
                        return int(im.height), int(im.width)
            except (ImportError, OSError, ValueError, RuntimeError):
                logger.debug(
                    "Failed reading sidecar image dimensions from %s",
                    sidecar,
                    exc_info=True,
                )
    max_x = 0.0
    max_y = 0.0
    for shape in payload.get("shapes") or []:
        if not isinstance(shape, Mapping):
            continue
        for pt in shape.get("points") or []:
            if (
                isinstance(pt, (list, tuple))
                and len(pt) >= 2
                and is_finite_number(pt[0])
                and is_finite_number(pt[1])
            ):
                max_x = max(max_x, float(pt[0]))
                max_y = max(max_y, float(pt[1]))
    return max(64, int(math.ceil(max_y)) + 16), max(64, int(math.ceil(max_x)) + 16)


def _load_body_part_pose_helpers():
    try:
        import numpy as np
        from annolid.postprocessing.body_part_to_pose import (
            CALMS7_KEYPOINTS,
            INSECT_3TAGMA_KEYPOINTS,
            extract_insect_pose_from_part_masks,
            extract_pose_from_part_masks,
            group_part_detections_to_pose_frame,
        )
    except ImportError as exc:
        raise ImportError(
            "shape_mode='body_parts' requires 'numpy' and 'opencv-python' (cv2). "
            "Install OpenCV or use shape_mode='centroids' / 'auto'."
        ) from exc
    return (
        np,
        CALMS7_KEYPOINTS,
        INSECT_3TAGMA_KEYPOINTS,
        extract_insect_pose_from_part_masks,
        extract_pose_from_part_masks,
        group_part_detections_to_pose_frame,
    )


def _decode_coco_rle_mask(raw_seg: Any) -> Optional[Any]:
    """Safely decode a COCO RLE dict or stringified dict into a 2D float32 mask."""
    if raw_seg is None:
        return None
    rle: Optional[Mapping[str, Any]] = None
    if isinstance(raw_seg, Mapping):
        rle = raw_seg
    elif isinstance(raw_seg, str):
        text = raw_seg.strip()
        if not text or text.lower() in {"none", "nan", "null", "{}"}:
            return None
        try:
            parsed = json.loads(text)
        except Exception:
            try:
                parsed = ast.literal_eval(text)
            except (ValueError, SyntaxError, TypeError):
                return None
        if isinstance(parsed, Mapping):
            rle = parsed
    if not rle or "counts" not in rle or "size" not in rle:
        return None

    try:
        import numpy as np
        import pycocotools.mask as mask_util
    except ImportError as exc:
        raise ImportError(
            "Decoding COCO RLE masks from tracking CSV for shape_mode='body_parts' "
            "requires 'pycocotools' and 'numpy'."
        ) from exc

    rle_payload = dict(rle)
    counts = rle_payload.get("counts")
    size = rle_payload.get("size")
    if isinstance(counts, list) and isinstance(size, (list, tuple)) and len(size) == 2:
        try:
            rle_payload = mask_util.frPyObjects(rle_payload, int(size[0]), int(size[1]))
        except Exception:
            return None
    elif isinstance(counts, str):
        rle_payload["counts"] = counts.encode("utf-8")

    try:
        decoded = mask_util.decode(rle_payload)
    except Exception:
        return None
    arr = np.asarray(decoded, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        return None
    return arr


def _strip_part_query_suffix(label: str) -> str:
    return str(label or "").split("#", 1)[0].strip()


def _solve_body_part_frame_instances(
    *,
    fidx: int,
    rasterized: Sequence[Mapping[str, Any]],
    image_hw: Tuple[int, int],
    insect_mode: bool,
    prev_headings: Dict[str, Any],
    payload_instance: str,
    default_instance: str,
    np_mod: Any,
    extract_insect_fn: Any,
    extract_mouse_fn: Any,
    group_mouse_fn: Any,
) -> Tuple[List[PoseInstance], Dict[str, Any]]:
    """Derive per-frame ``PoseInstance`` skeletons from rasterized part/parent masks."""
    h, w = image_hw
    part_aliases = (
        _INSECT_BODY_PART_ALIASES if insect_mode else _MOUSE_BODY_PART_ALIASES
    )
    has_explicit_parents = any(
        item["explicit_inst"] and item["explicit_kp"] for item in rasterized
    )

    frame_instances: List[PoseInstance] = []
    if has_explicit_parents:
        # Detect whether the same explicit parent name appears with multiple
        # distinct group_ids on overlapping part channels (same-class multi-animal).
        gids_per_parent_chan: Dict[Tuple[str, str], set[Any]] = {}
        for item in rasterized:
            if item["explicit_inst"] and item["explicit_kp"]:
                pname = item["explicit_inst"]
                kp_clean = _strip_part_query_suffix(item["explicit_kp"]).lower()
                p_chan = part_aliases.get(kp_clean)
                if p_chan is not None and item["gid"] is not None:
                    gids_per_parent_chan.setdefault((pname, p_chan), set()).add(
                        item["gid"]
                    )
        split_by_gid_parents = {
            pname
            for (pname, _ch), gids in gids_per_parent_chan.items()
            if len(gids) > 1
        }

        by_parent: Dict[Tuple[str, Any], Dict[str, Any]] = {}
        parent_order: List[Tuple[str, Any]] = []
        for item in rasterized:
            if item["explicit_inst"] and item["explicit_kp"]:
                pname = item["explicit_inst"]
                kp_clean = _strip_part_query_suffix(item["explicit_kp"]).lower()
                p_chan = part_aliases.get(kp_clean)
                pkey: Tuple[str, Any] = (
                    (pname, item["gid"])
                    if pname in split_by_gid_parents
                    else (pname, None)
                )
                if pkey not in by_parent:
                    by_parent[pkey] = {
                        "parent_name": pname,
                        "parent_mask": None,
                        "parts": {},
                        "ears": [],
                        "score": item["score"],
                        "gid": item["gid"],
                    }
                    parent_order.append(pkey)
                bucket = by_parent[pkey]
                if p_chan == "ear" and not insect_mode:
                    bucket["ears"].append(item["mask"])
                elif p_chan is not None:
                    existing_m = bucket["parts"].get(p_chan)
                    bucket["parts"][p_chan] = (
                        item["mask"]
                        if existing_m is None
                        else np_mod.maximum(existing_m, item["mask"])
                    )
        # Attach matching whole-animal parent masks if present.
        for item in rasterized:
            if item["explicit_inst"] and item["explicit_kp"]:
                continue
            pname = item["explicit_inst"] or item["raw_label"]
            pkey = (
                (pname, item["gid"]) if pname in split_by_gid_parents else (pname, None)
            )
            if pkey in by_parent:
                existing_pm = by_parent[pkey]["parent_mask"]
                by_parent[pkey]["parent_mask"] = (
                    item["mask"]
                    if existing_pm is None
                    else np_mod.maximum(existing_pm, item["mask"])
                )
                by_parent[pkey]["score"] = item["score"]

        for idx_p, pkey in enumerate(parent_order):
            bucket = by_parent[pkey]
            pname = str(bucket["parent_name"])
            heading_key = f"{pname}#{bucket['gid']}" if pkey[1] is not None else pname
            if insect_mode:
                kps, heading_u = extract_insect_fn(
                    bucket["parts"],
                    prev_heading_u=prev_headings.get(heading_key),
                )
                skel_name = "insect_3tagma_5kp"
            else:
                kps, heading_u = extract_mouse_fn(
                    bucket["parts"],
                    instance_mask=bucket["parent_mask"],
                    ear_masks=bucket["ears"] or None,
                    prev_heading_u=prev_headings.get(heading_key),
                )
                skel_name = "mouse_calms21_7kp"
            if heading_u is not None:
                prev_headings[heading_key] = heading_u
            if kps:
                frame_instances.append(
                    PoseInstance(
                        instance_name=pname,
                        keypoints=kps,
                        track_id=(
                            bucket["gid"] if bucket["gid"] is not None else idx_p
                        ),
                        skeleton_name=skel_name,
                        score=float(bucket["score"]),
                        is_predicted=True,
                    )
                )
        return frame_instances, prev_headings

    if insect_mode:
        parts: Dict[str, Any] = {}
        for item in rasterized:
            chan = _INSECT_BODY_PART_ALIASES.get(
                _strip_part_query_suffix(item["raw_label"]).lower()
            )
            if chan is not None:
                parts[chan] = (
                    item["mask"]
                    if chan not in parts
                    else np_mod.maximum(parts[chan], item["mask"])
                )
        inst_name = payload_instance or default_instance or "fly"
        kps, heading_u = extract_insect_fn(
            parts,
            prev_heading_u=prev_headings.get(inst_name),
        )
        if heading_u is not None:
            prev_headings[inst_name] = heading_u
        if kps:
            frame_instances.append(
                PoseInstance(
                    instance_name=inst_name,
                    keypoints=kps,
                    track_id=0,
                    skeleton_name="insect_3tagma_5kp",
                    score=1.0,
                    is_predicted=True,
                )
            )
        return frame_instances, prev_headings

    parent_classes: List[str] = []
    detections: List[Dict[str, Any]] = []
    for item in rasterized:
        raw_lbl = _strip_part_query_suffix(item["raw_label"])
        mapped_part = _MOUSE_BODY_PART_ALIASES.get(raw_lbl.lower())
        if mapped_part is not None:
            detections.append(
                {
                    "class_name": mapped_part,
                    "score": float(item["score"]),
                    "mask": item["mask"],
                }
            )
        else:
            if raw_lbl and raw_lbl not in parent_classes:
                parent_classes.append(raw_lbl)
            detections.append(
                {
                    "class_name": raw_lbl or default_instance,
                    "score": float(item["score"]),
                    "mask": item["mask"],
                }
            )

    if parent_classes:
        pose_frame, prev_headings = group_mouse_fn(
            detections,
            frame_index=int(fidx),
            image_hw=(h, w),
            parent_classes=parent_classes,
            prev_headings=prev_headings,
            dedup_parents=False,
        )
        return list(pose_frame.instances), prev_headings

    parts = {}
    ears: List[Any] = []
    for det in detections:
        cname = det["class_name"]
        if cname == "ear":
            ears.append(det["mask"])
        else:
            parts[cname] = (
                det["mask"]
                if cname not in parts
                else np_mod.maximum(parts[cname], det["mask"])
            )
    inst_name = payload_instance or default_instance or "mouse"
    kps, heading_u = extract_mouse_fn(
        parts,
        ear_masks=ears or None,
        prev_heading_u=prev_headings.get(inst_name),
    )
    if heading_u is not None:
        prev_headings[inst_name] = heading_u
    if kps:
        frame_instances.append(
            PoseInstance(
                instance_name=inst_name,
                keypoints=kps,
                track_id=0,
                skeleton_name="mouse_calms21_7kp",
                score=1.0,
                is_predicted=True,
            )
        )
    return frame_instances, prev_headings


def _finalize_body_part_pose_dataset(
    frames: List[PoseFrame],
    *,
    insect_mode: bool,
    source_path: Path,
    source_format: str,
    calms7_keypoints: Sequence[str],
    insect_keypoints: Sequence[str],
) -> PoseDataset:
    if insect_mode:
        kps_order = list(insect_keypoints)
        edges = [
            ("head_tip", "neck_joint"),
            ("neck_joint", "thorax_center"),
            ("thorax_center", "thorax_abdomen_joint"),
            ("thorax_abdomen_joint", "abdomen_tip"),
        ]
        sym_pairs: List[Tuple[str, str]] = []
    else:
        preset = POSE_SCHEMA_PRESETS["Mouse CalMS21 / MARS (7 keypoints)"]
        kps_order = list(calms7_keypoints)
        edges = list(preset["edges"])
        sym_pairs = list(preset["symmetry_pairs"])

    dataset = PoseDataset(
        frames=frames,
        keypoints=kps_order,
        edges=edges,
        symmetry_pairs=sym_pairs,
        instances=[],
        scorer="annolid",
        source_format=source_format,
        metadata={
            "source_path": str(source_path),
            "shape_mode_used": "body_parts",
        },
    )
    dataset.instances = dataset.resolved_instances()
    dataset.multi_animal = dataset.is_multi_animal()
    return dataset


def _build_body_part_pose_dataset(
    ordered_payloads: Sequence[Tuple[int, Mapping[str, Any], Optional[Path], str]],
    *,
    source_path: Path,
    source_format: str,
    pose_schema: Optional[PoseSchema],
    default_instance: str = "mouse",
) -> PoseDataset:
    """Derive canonical pose keypoints from Annolid body-part polygon/mask annotations."""
    (
        np_mod,
        calms7_keypoints,
        insect_keypoints,
        extract_insect_fn,
        extract_mouse_fn,
        group_mouse_fn,
    ) = _load_body_part_pose_helpers()
    from annolid.utils.annotation_compat import shape_to_mask

    # Detect whether any frame contains insect tagmata ("thorax") to select insect vs mouse geometry.
    observed_part_tokens: set[str] = set()
    for item in ordered_payloads:
        payload = item[1]
        for shape in payload.get("shapes") or []:
            if not isinstance(shape, Mapping) or is_zone_shape_payload(shape):
                continue
            part_lbl = extract_body_part_label(shape) or str(shape.get("label") or "")
            tok = _strip_part_query_suffix(part_lbl).lower()
            if tok:
                observed_part_tokens.add(tok)
    insect_mode = "thorax" in observed_part_tokens

    frames: List[PoseFrame] = []
    prev_headings: Dict[str, Any] = {}

    normalized_payloads: List[
        Tuple[int, int, Mapping[str, Any], Optional[Path], str]
    ] = []
    for item in ordered_payloads:
        if len(item) >= 5:
            fidx_i, payload_i, jpath_i, vname_i, vid_i = item[:5]
        else:
            fidx_i, payload_i, jpath_i, vname_i = item[:4]
            vid_i = 0
        normalized_payloads.append(
            (int(vid_i), int(fidx_i), payload_i, jpath_i, str(vname_i))
        )

    for vid, fidx, payload, jpath, vname in sorted(
        normalized_payloads, key=lambda item: (item[0], item[1])
    ):
        shapes = payload.get("shapes")
        if not isinstance(shapes, list) or not shapes:
            continue
        h, w = _infer_frame_hw(payload, jpath)
        src_img = _find_sidecar_image(jpath, payload) if jpath is not None else None
        payload_instance = str(payload.get("instance_label") or "").strip()

        rasterized: List[Dict[str, Any]] = []
        for shape in shapes:
            if not isinstance(shape, Mapping) or is_zone_shape_payload(shape):
                continue
            stype = str(shape.get("shape_type") or "polygon").strip().lower()
            if stype == "point":
                continue
            pts = shape.get("points") or []
            if stype != "mask" and (not isinstance(pts, list) or len(pts) < 2):
                continue
            try:
                mask_bool = shape_to_mask(
                    (h, w),
                    pts,
                    shape_type=stype,
                    mask=shape.get("mask"),
                )
            except Exception:
                continue
            mask_f32 = np_mod.asarray(mask_bool, dtype=np_mod.float32)
            if int(np_mod.count_nonzero(mask_f32 > 0.35)) < 3:
                continue

            explicit_inst, explicit_kp, gid, raw_label = (
                _extract_explicit_shape_identity(
                    shape,
                    payload_instance=payload_instance,
                    pose_schema=pose_schema,
                )
            )
            rasterized.append(
                {
                    "mask": mask_f32,
                    "score": _extract_shape_score(shape) or 1.0,
                    "raw_label": raw_label,
                    "explicit_inst": explicit_inst,
                    "explicit_kp": explicit_kp,
                    "gid": gid,
                    "is_part": is_body_part_shape_payload(shape)
                    or bool(explicit_inst and explicit_kp),
                }
            )

        if not rasterized:
            continue

        frame_instances, prev_headings = _solve_body_part_frame_instances(
            fidx=int(fidx),
            rasterized=rasterized,
            image_hw=(h, w),
            insect_mode=insect_mode,
            prev_headings=prev_headings,
            payload_instance=payload_instance,
            default_instance=default_instance,
            np_mod=np_mod,
            extract_insect_fn=extract_insect_fn,
            extract_mouse_fn=extract_mouse_fn,
            group_mouse_fn=group_mouse_fn,
        )
        if frame_instances:
            frames.append(
                PoseFrame(
                    frame_index=int(fidx),
                    instances=frame_instances,
                    image_path=str(
                        payload.get("imagePath") or (src_img.name if src_img else "")
                    ),
                    image_width=w,
                    image_height=h,
                    video_index=int(vid),
                    video_name=vname,
                    source_json_path=str(jpath)
                    if (jpath is not None and jpath.is_file())
                    else None,
                    source_image_path=str(src_img) if src_img else None,
                )
            )

    return _finalize_body_part_pose_dataset(
        frames,
        insect_mode=insect_mode,
        source_path=source_path,
        source_format=source_format,
        calms7_keypoints=calms7_keypoints,
        insect_keypoints=insect_keypoints,
    )


__all__ = [
    "_IMAGE_EXTS",
    "_INSECT_BODY_PART_ALIASES",
    "_MOUSE_BODY_PART_ALIASES",
    "_NON_INSTANCE_PREFIX_TOKENS",
    "_build_body_part_pose_dataset",
    "_decode_coco_rle_mask",
    "_extract_explicit_shape_identity",
    "_extract_shape_centroid",
    "_extract_shape_score",
    "_finalize_body_part_pose_dataset",
    "_find_sidecar_image",
    "_infer_frame_hw",
    "_infer_underscore_instance_splits",
    "_is_directional_or_anatomical_prefix",
    "_load_body_part_pose_helpers",
    "_polygon_centroid",
    "_resolve_unprefixed_entity_plan",
    "_solve_body_part_frame_instances",
    "_strip_part_query_suffix",
]
