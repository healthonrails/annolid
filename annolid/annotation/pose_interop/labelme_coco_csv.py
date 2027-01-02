"""Tracking CSV and COCO JSON pose readers/writers and shared path/schema helpers.

Used and re-exported by ``annolid.annotation.pose_interop.labelme``. Kept free
of optional ML/scientific/GUI imports at module top level so lean
``annolid[gui]`` installs import cleanly.
"""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from annolid.annotation.keypoint_visibility import KeypointVisibility
from annolid.annotation.pose_interop.labelme_body_parts import (
    _decode_coco_rle_mask,
    _finalize_body_part_pose_dataset,
    _infer_underscore_instance_splits,
    _load_body_part_pose_helpers,
    _resolve_unprefixed_entity_plan,
    _solve_body_part_frame_instances,
    _strip_part_query_suffix,
)
from annolid.annotation.pose_interop.model import (
    PoseDataset,
    PoseFrame,
    PoseInstance,
    PosePoint,
    dedup_pairs,
    dedup_preserve_order,
    is_finite_number,
    normalize_shape_mode,
)
from annolid.annotation.pose_schema import PoseSchema
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text
from annolid.utils.body_part_shapes import split_body_part_csv_instance_name

_FRAME_NUM_RE = re.compile(r"(\d+)$")
_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_output_stem(raw: Optional[str], *, fallback: str) -> str:
    """Sanitize a video/file prefix into a single path-traversal-safe filename stem."""
    text = str(raw or "").strip().replace("\\", "/")
    if text:
        parts = [p for p in text.split("/") if p and p not in {".", ".."}]
        text = parts[-1] if parts else ""
    if text:
        text = text.replace("..", "_")
        text = _SAFE_STEM_RE.sub("_", text).strip("._-")
    if not text or text in {".", ".."}:
        return fallback
    return text


def _extract_frame_index_from_stem(stem: str) -> Optional[int]:
    match = _FRAME_NUM_RE.search(stem)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _discover_pose_schema_for_path(target: Path) -> Optional[PoseSchema]:
    """Auto-discover a sibling or frame-folder ``pose_schema.{json,yaml,yml}``."""
    candidates: List[Path] = []
    if target.is_dir():
        search_dirs = [target, target.parent]
    else:
        stem = target.stem
        for suffix in ("_tracking", "_tracked"):
            if stem.endswith(suffix) and len(stem) > len(suffix):
                stem = stem[: -len(suffix)]
                break
        search_dirs = [target.parent, target.parent / stem]

    for folder in search_dirs:
        if not folder.is_dir():
            continue
        for fname in ("pose_schema.json", "pose_schema.yaml", "pose_schema.yml"):
            candidates.append(folder / fname)

    for candidate in candidates:
        if candidate.is_file():
            try:
                return PoseSchema.load(candidate)
            except Exception:
                continue
    return None


def _resolve_csv_header_column(
    fieldnames: Sequence[str],
    candidates: Sequence[str],
) -> Optional[str]:
    lowered = {str(col).strip().lower(): col for col in fieldnames}
    for cand in candidates:
        hit = lowered.get(cand.lower())
        if hit is not None:
            return hit
    return None


def _read_body_part_pose_from_tracking_csv(
    csv_path: Path,
    *,
    schema_obj: Optional[PoseSchema],
    default_instance: str = "mouse",
) -> PoseDataset:
    """Derive canonical pose keypoints from COCO RLE masks stored in ``*_tracking.csv``."""
    (
        np_mod,
        calms7_keypoints,
        insect_keypoints,
        extract_insect_fn,
        extract_mouse_fn,
        group_mouse_fn,
    ) = _load_body_part_pose_helpers()

    raw_mask_rows: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"Empty tracking CSV: {csv_path}")
        fields = list(reader.fieldnames)
        frame_col = _resolve_csv_header_column(
            fields, ("frame_number", "frame", "frame_idx", "frame_index")
        )
        inst_col = _resolve_csv_header_column(
            fields, ("instance_name", "instance_label", "label")
        )
        seg_col = _resolve_csv_header_column(fields, ("segmentation", "mask", "rle"))
        score_col = _resolve_csv_header_column(
            fields, ("class_score", "score", "confidence", "likelihood")
        )
        tid_col = _resolve_csv_header_column(
            fields, ("tracking_id", "track_id", "group_id")
        )
        if frame_col is None or inst_col is None:
            raise ValueError(
                f"Tracking CSV '{csv_path.name}' must contain frame_number and instance_name columns."
            )
        if seg_col is None:
            raise ValueError(
                f"shape_mode='body_parts' requires a 'segmentation' column with COCO RLE masks "
                f"(or a LabelMe/AnnotationStore directory with polygon/mask shapes): {csv_path.name}"
            )

        for row in reader:
            raw_frame = row.get(frame_col)
            raw_name = str(row.get(inst_col) or "").strip()
            if not raw_name or not is_finite_number(raw_frame):
                continue
            mask_f32 = _decode_coco_rle_mask(row.get(seg_col))
            if mask_f32 is None or int(np_mod.count_nonzero(mask_f32 > 0.35)) < 3:
                continue
            raw_score = row.get(score_col) if score_col else None
            score = float(raw_score) if is_finite_number(raw_score) else 1.0
            raw_tid = row.get(tid_col) if tid_col else None
            tid = int(float(raw_tid)) if is_finite_number(raw_tid) else None
            raw_mask_rows.append(
                {
                    "frame_index": int(float(raw_frame)),
                    "raw_label": raw_name,
                    "mask": mask_f32,
                    "score": score,
                    "gid": tid,
                }
            )

    if not raw_mask_rows:
        raise ValueError(
            f"shape_mode='body_parts' found no decodable COCO RLE masks in '{csv_path.name}'. "
            "Supply a LabelMe/AnnotationStore folder with polygon/mask shapes or a tracking CSV with RLE segmentations."
        )

    unprefixed = [r["raw_label"] for r in raw_mask_rows if ":" not in r["raw_label"]]
    inferred_splits = _infer_underscore_instance_splits(
        unprefixed, schema_obj=schema_obj
    )

    by_frame: Dict[int, List[Dict[str, Any]]] = {}
    observed_tokens: set[str] = set()
    for r in raw_mask_rows:
        raw_name = r["raw_label"]
        explicit_inst = ""
        explicit_kp = ""
        if ":" in raw_name:
            parent, part = split_body_part_csv_instance_name(raw_name)
            if parent and part:
                explicit_inst, explicit_kp = parent, part
        if not explicit_kp and schema_obj is not None:
            stripped_inst, stripped_kp = schema_obj.strip_instance_prefix(raw_name)
            if stripped_inst and stripped_kp:
                explicit_inst, explicit_kp = stripped_inst, stripped_kp
        if not explicit_kp and raw_name in inferred_splits:
            explicit_inst, explicit_kp = inferred_splits[raw_name]

        tok = _strip_part_query_suffix(explicit_kp or raw_name).lower()
        if tok:
            observed_tokens.add(tok)

        by_frame.setdefault(r["frame_index"], []).append(
            {
                "mask": r["mask"],
                "score": r["score"],
                "raw_label": raw_name,
                "explicit_inst": explicit_inst,
                "explicit_kp": explicit_kp,
                "gid": r["gid"],
                "is_part": bool(explicit_inst and explicit_kp),
            }
        )

    insect_mode = "thorax" in observed_tokens
    frames: List[PoseFrame] = []
    prev_headings: Dict[str, Any] = {}
    for fidx in sorted(by_frame.keys()):
        items = by_frame[fidx]
        h, w = int(items[0]["mask"].shape[0]), int(items[0]["mask"].shape[1])
        frame_instances, prev_headings = _solve_body_part_frame_instances(
            fidx=fidx,
            rasterized=items,
            image_hw=(h, w),
            insect_mode=insect_mode,
            prev_headings=prev_headings,
            payload_instance="",
            default_instance=default_instance,
            np_mod=np_mod,
            extract_insect_fn=extract_insect_fn,
            extract_mouse_fn=extract_mouse_fn,
            group_mouse_fn=group_mouse_fn,
        )
        if frame_instances:
            frames.append(
                PoseFrame(
                    frame_index=fidx,
                    instances=frame_instances,
                    image_width=w,
                    image_height=h,
                    video_index=0,
                    video_name=csv_path.stem,
                )
            )

    return _finalize_body_part_pose_dataset(
        frames,
        insect_mode=insect_mode,
        source_path=csv_path,
        source_format="annolid_tracking_csv",
        calms7_keypoints=calms7_keypoints,
        insect_keypoints=insect_keypoints,
    )


def read_pose_from_tracking_csv(
    csv_path: str | Path,
    *,
    pose_schema: Optional[PoseSchema | str | Path] = None,
    default_instance: str = "instance_0",
    shape_mode: str = "auto",
) -> PoseDataset:
    """Read keypoint or object-centroid trajectories from an Annolid ``*_tracking.csv`` or ``*_tracked.csv``."""
    mode = normalize_shape_mode(shape_mode)
    path = Path(csv_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Tracking CSV not found: {path}")

    schema_obj: Optional[PoseSchema]
    if isinstance(pose_schema, PoseSchema):
        schema_obj = pose_schema
    elif isinstance(pose_schema, (str, Path)):
        schema_obj = PoseSchema.load(pose_schema)
    else:
        schema_obj = _discover_pose_schema_for_path(path)

    if mode == "body_parts":
        return _read_body_part_pose_from_tracking_csv(
            path,
            schema_obj=schema_obj,
            default_instance=default_instance,
        )

    raw_rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"Empty tracking CSV: {path}")
        fields = list(reader.fieldnames)
        frame_col = _resolve_csv_header_column(
            fields, ("frame_number", "frame", "frame_idx", "frame_index")
        )
        inst_col = _resolve_csv_header_column(
            fields, ("instance_name", "instance_label", "label")
        )
        cx_col = _resolve_csv_header_column(fields, ("cx", "cx_tracked", "cx_tracking"))
        cy_col = _resolve_csv_header_column(fields, ("cy", "cy_tracked", "cy_tracking"))
        x1_col = _resolve_csv_header_column(fields, ("x1", "xmin", "left"))
        y1_col = _resolve_csv_header_column(fields, ("y1", "ymin", "top"))
        x2_col = _resolve_csv_header_column(fields, ("x2", "xmax", "right"))
        y2_col = _resolve_csv_header_column(fields, ("y2", "ymax", "bottom"))
        score_col = _resolve_csv_header_column(
            fields, ("class_score", "score", "confidence", "likelihood")
        )
        tid_col = _resolve_csv_header_column(
            fields, ("tracking_id", "track_id", "group_id")
        )
        if frame_col is None or inst_col is None:
            raise ValueError(
                f"Tracking CSV '{path.name}' must contain frame_number and instance_name columns."
            )

        for row in reader:
            raw_frame = row.get(frame_col)
            raw_name = str(row.get(inst_col) or "").strip()
            if not raw_name or not is_finite_number(raw_frame):
                continue

            raw_x1 = row.get(x1_col) if x1_col else None
            raw_y1 = row.get(y1_col) if y1_col else None
            raw_x2 = row.get(x2_col) if x2_col else None
            raw_y2 = row.get(y2_col) if y2_col else None
            has_bbox = (
                is_finite_number(raw_x1)
                and is_finite_number(raw_y1)
                and is_finite_number(raw_x2)
                and is_finite_number(raw_y2)
            )
            raw_cx = row.get(cx_col) if cx_col else None
            raw_cy = row.get(cy_col) if cy_col else None
            if is_finite_number(raw_cx) and is_finite_number(raw_cy):
                x_val = float(raw_cx)
                y_val = float(raw_cy)
            elif has_bbox:
                x_val = 0.5 * (float(raw_x1) + float(raw_x2))
                y_val = 0.5 * (float(raw_y1) + float(raw_y2))
            else:
                continue

            is_point_row: Optional[bool] = None
            if has_bbox:
                is_point_row = (
                    abs(float(raw_x2) - float(raw_x1)) <= 1e-6
                    and abs(float(raw_y2) - float(raw_y1)) <= 1e-6
                )

            raw_score = row.get(score_col) if score_col else None
            score = float(raw_score) if is_finite_number(raw_score) else None

            raw_tid = row.get(tid_col) if tid_col else None
            tid: Optional[int] = None
            if is_finite_number(raw_tid):
                tid = int(float(raw_tid))

            raw_rows.append(
                {
                    "frame_index": int(float(raw_frame)),
                    "raw_name": raw_name,
                    "x": x_val,
                    "y": y_val,
                    "score": score,
                    "tid": tid,
                    "is_point_row": is_point_row,
                }
            )

    if not raw_rows:
        return PoseDataset(
            frames=[],
            keypoints=list(schema_obj.keypoints) if schema_obj else [],
            edges=list(schema_obj.edges) if schema_obj else [],
            symmetry_pairs=list(schema_obj.symmetry_pairs) if schema_obj else [],
            instances=list(schema_obj.instances) if schema_obj else [],
            scorer="annolid",
            source_format="annolid_tracking_csv",
            metadata={"source_path": str(path), "shape_mode_used": mode},
        )

    has_point_rows = any(r["is_point_row"] is True for r in raw_rows)
    has_region_rows = any(r["is_point_row"] is False for r in raw_rows)
    if mode == "points":
        filtered_rows = [r for r in raw_rows if r["is_point_row"] is not False]
        effective_mode = "points"
    elif mode == "centroids":
        filtered_rows = [r for r in raw_rows if r["is_point_row"] is not True]
        effective_mode = "centroids"
    elif mode == "all":
        filtered_rows = raw_rows
        effective_mode = "all"
    else:
        # "auto": when a tracking CSV mixes point keypoints and parent bounding polygons,
        # keep the point keypoints cleanly; otherwise preserve all tracked centroids/points.
        if has_point_rows and has_region_rows:
            filtered_rows = [r for r in raw_rows if r["is_point_row"] is True]
            effective_mode = "points"
        else:
            filtered_rows = raw_rows
            effective_mode = "points" if has_point_rows else "centroids"

    # First resolve explicit ":" / PoseSchema / inferred multi-animal prefix splits.
    explicit_pairs: Dict[int, Tuple[str, str]] = {}
    unprefixed_names: List[str] = []
    for idx, r in enumerate(filtered_rows):
        raw_name = r["raw_name"]
        if ":" in raw_name:
            parent, part = split_body_part_csv_instance_name(raw_name)
            if parent and part:
                explicit_pairs[idx] = (parent, part)
                continue
        if schema_obj is not None:
            stripped_inst, stripped_kp = schema_obj.strip_instance_prefix(raw_name)
            if stripped_inst and stripped_kp:
                explicit_pairs[idx] = (stripped_inst, stripped_kp)
                continue
        unprefixed_names.append(raw_name)

    inferred_splits = _infer_underscore_instance_splits(
        unprefixed_names, schema_obj=schema_obj
    )
    for idx, r in enumerate(filtered_rows):
        if idx in explicit_pairs:
            continue
        if r["raw_name"] in inferred_splits:
            explicit_pairs[idx] = inferred_splits[r["raw_name"]]

    known_parents = {inst for inst, _kp in explicit_pairs.values()}
    unprefixed_entries: List[Tuple[str, Optional[int]]] = [
        (r["raw_name"], r["tid"])
        for idx, r in enumerate(filtered_rows)
        if idx not in explicit_pairs and r["raw_name"] not in known_parents
    ]
    entity_plan = _resolve_unprefixed_entity_plan(
        unprefixed_entries,
        schema_obj=schema_obj,
        default_instance=default_instance,
        tid_prefix="track",
    )

    resolved_rows: List[Tuple[Dict[str, Any], str, str]] = []
    tids_by_inst: Dict[str, set[int]] = {}
    tids_by_inst_kp: Dict[Tuple[str, str], set[int]] = {}
    kps_by_inst_tid: Dict[Tuple[str, int], set[str]] = {}
    for idx, r in enumerate(filtered_rows):
        raw_name = r["raw_name"]
        tid = r["tid"]
        if idx in explicit_pairs:
            inst_name, kp_name = explicit_pairs[idx]
        elif raw_name in known_parents:
            inst_name = raw_name
            kp_name = "centroid"
        else:
            inst_name, kp_name = entity_plan.get(
                (raw_name, tid),
                (f"track_{tid}" if tid is not None else default_instance, raw_name),
            )
        if tid is not None:
            tid_int = int(tid)
            tids_by_inst.setdefault(inst_name, set()).add(tid_int)
            tids_by_inst_kp.setdefault((inst_name, kp_name), set()).add(tid_int)
            kps_by_inst_tid.setdefault((inst_name, tid_int), set()).add(kp_name)
        resolved_rows.append((r, inst_name, kp_name))

    # An instance name represents multiple same-class tracks when the same
    # (instance_name, kp_name) repeats across distinct track IDs, or when at
    # least two distinct track IDs each carry multiple keypoints for it.
    # Single-animal disjoint body-part masks stay merged into one animal.
    colliding_inst_names: set[str] = {
        inst for (inst, _kp), tids in tids_by_inst_kp.items() if len(tids) > 1
    }
    multi_kp_tids_by_inst: Dict[str, int] = {}
    for (inst, _tid), kps in kps_by_inst_tid.items():
        if len(kps) > 1:
            multi_kp_tids_by_inst[inst] = multi_kp_tids_by_inst.get(inst, 0) + 1
    for inst, cnt in multi_kp_tids_by_inst.items():
        if cnt > 1:
            colliding_inst_names.add(inst)

    by_frame: Dict[int, Dict[Tuple[str, Optional[int]], PoseInstance]] = {}
    slot_priority: Dict[
        Tuple[int, Tuple[str, Optional[int]], str], Tuple[bool, float]
    ] = {}

    for r, inst_name, kp_name in resolved_rows:
        fidx = r["frame_index"]
        tid = r["tid"]

        keep_tid = inst_name in colliding_inst_names
        merged_part_tids = not keep_tid and len(tids_by_inst.get(inst_name, set())) > 1
        effective_tid = None if merged_part_tids else tid
        inst_key: Tuple[str, Optional[int]] = (
            (inst_name, int(tid) if tid is not None else None)
            if keep_tid
            else (inst_name, None)
        )
        frame_map = by_frame.setdefault(fidx, {})
        inst_obj = frame_map.get(inst_key)
        if inst_obj is None:
            inst_obj = PoseInstance(
                instance_name=inst_name,
                keypoints={},
                track_id=effective_tid,
                is_predicted=True,
            )
            frame_map[inst_key] = inst_obj
        elif inst_obj.track_id is None and effective_tid is not None:
            inst_obj.track_id = effective_tid

        slot = (fidx, inst_key, kp_name)
        new_is_pt = bool(r["is_point_row"] is True)
        new_score = float(r["score"]) if r["score"] is not None else -1.0
        prev = slot_priority.get(slot)
        if prev is not None:
            prev_is_pt, prev_score = prev
            if prev_is_pt and not new_is_pt:
                continue
            if prev_is_pt == new_is_pt and prev_score > new_score:
                continue

        slot_priority[slot] = (new_is_pt, new_score)
        inst_obj.keypoints[kp_name] = PosePoint(
            x=r["x"],
            y=r["y"],
            score=r["score"],
            visibility=int(KeypointVisibility.VISIBLE),
        )

    frames: List[PoseFrame] = []
    for fidx in sorted(by_frame.keys()):
        instances = [inst for inst in by_frame[fidx].values() if inst.keypoints]
        for inst_obj in instances:
            scores = [
                pt.score
                for pt in inst_obj.keypoints.values()
                if pt.score is not None and math.isfinite(pt.score)
            ]
            if scores and inst_obj.score is None:
                inst_obj.score = sum(scores) / len(scores)
        if instances:
            frames.append(
                PoseFrame(
                    frame_index=fidx,
                    instances=instances,
                    video_name=path.stem,
                )
            )

    dataset = PoseDataset(
        frames=frames,
        keypoints=list(schema_obj.keypoints) if schema_obj else [],
        edges=list(schema_obj.edges) if schema_obj else [],
        symmetry_pairs=list(schema_obj.symmetry_pairs) if schema_obj else [],
        instances=list(schema_obj.instances) if schema_obj else [],
        scorer="annolid",
        source_format="annolid_tracking_csv",
        metadata={
            "source_path": str(path),
            "shape_mode_used": effective_mode,
        },
    )
    dataset.keypoints = dataset.resolved_keypoints()
    slots, slot_map = dataset.resolve_instance_slots()
    for frame in dataset.frames:
        for inst in frame.instances:
            if id(inst) in slot_map:
                inst.instance_name = slot_map[id(inst)]
    dataset.instances = slots
    dataset.multi_animal = dataset.is_multi_animal()
    return dataset


def read_pose_from_coco_json(coco_path: str | Path) -> PoseDataset:
    """Read COCO keypoint (or bbox-center fallback) annotations into a ``PoseDataset``."""
    path = Path(coco_path).expanduser().resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid COCO JSON payload: {path}")

    images = {
        int(float(img["id"])): img
        for img in (payload.get("images") or [])
        if isinstance(img, dict) and is_finite_number(img.get("id"))
    }
    categories = {
        int(float(cat["id"])): cat
        for cat in (payload.get("categories") or [])
        if isinstance(cat, dict) and is_finite_number(cat.get("id"))
    }

    all_kp_names: List[str] = []
    all_edges: List[Tuple[str, str]] = []
    for cat in categories.values():
        kps = cat.get("keypoints")
        if isinstance(kps, list) and kps:
            cat_kps = [str(k).strip() for k in kps if str(k).strip()]
            all_kp_names.extend(cat_kps)
            skel = cat.get("skeleton")
            if isinstance(skel, list):
                for pair in skel:
                    if isinstance(pair, (list, tuple)) and len(pair) == 2:
                        try:
                            ia, ib = int(pair[0]) - 1, int(pair[1]) - 1
                        except (TypeError, ValueError):
                            continue
                        if 0 <= ia < len(cat_kps) and 0 <= ib < len(cat_kps):
                            all_edges.append((cat_kps[ia], cat_kps[ib]))

    anns_by_img: Dict[int, List[Dict[str, Any]]] = {}
    for ann in payload.get("annotations") or []:
        if not isinstance(ann, dict) or not is_finite_number(ann.get("image_id")):
            continue
        anns_by_img.setdefault(int(float(ann["image_id"])), []).append(ann)

    frames: List[PoseFrame] = []
    img_ids = sorted(set(images.keys()) | set(anns_by_img.keys()))
    for order_idx, img_id in enumerate(img_ids):
        img_meta = images.get(img_id, {})
        file_name = str(img_meta.get("file_name") or "")
        explicit_fidx = img_meta.get("frame_index")
        if is_finite_number(explicit_fidx):
            frame_idx: Optional[int] = int(float(explicit_fidx))
        else:
            frame_idx = (
                _extract_frame_index_from_stem(Path(file_name).stem)
                if file_name
                else None
            )
        if frame_idx is None:
            frame_idx = int(img_id)

        explicit_vidx = img_meta.get("video_index")
        video_idx = int(float(explicit_vidx)) if is_finite_number(explicit_vidx) else 0

        anns = anns_by_img.get(img_id, [])
        frame_instances: List[PoseInstance] = []
        per_cat_count: Dict[str, int] = {}

        for ann in anns:
            raw_cat_id = ann.get("category_id")
            cat_id = int(float(raw_cat_id)) if is_finite_number(raw_cat_id) else 0
            cat = categories.get(cat_id, {})
            cat_name = str(cat.get("name") or f"class_{cat_id}").strip()
            cat_kps = (
                [str(k).strip() for k in cat.get("keypoints", [])]
                if isinstance(cat.get("keypoints"), list)
                else []
            )
            explicit_inst_name = str(ann.get("instance_name") or "").strip()
            track_id_raw = ann.get("track_id", ann.get("instance_id"))
            if track_id_raw is not None and is_finite_number(track_id_raw):
                tid = int(float(track_id_raw))
                inst_name = explicit_inst_name or f"{cat_name}_{tid}"
            else:
                idx_for_cat = per_cat_count.get(cat_name, 0)
                per_cat_count[cat_name] = idx_for_cat + 1
                tid = idx_for_cat
                inst_name = explicit_inst_name or (
                    f"{cat_name}_{idx_for_cat}" if len(anns) > 1 else cat_name
                )

            raw_kps = ann.get("keypoints")
            kps: Dict[str, PosePoint] = {}
            if isinstance(raw_kps, list) and len(raw_kps) >= 3:
                n_kps = len(raw_kps) // 3
                for k_i in range(n_kps):
                    x = raw_kps[3 * k_i]
                    y = raw_kps[3 * k_i + 1]
                    v = raw_kps[3 * k_i + 2]
                    if not (
                        is_finite_number(x)
                        and is_finite_number(y)
                        and is_finite_number(v)
                    ):
                        continue
                    vf = float(v)
                    if vf <= 0:
                        continue
                    vis_code = (
                        int(KeypointVisibility.OCCLUDED)
                        if int(round(vf)) == 1
                        else int(KeypointVisibility.VISIBLE)
                    )
                    kp_label = cat_kps[k_i] if k_i < len(cat_kps) else f"kp_{k_i}"
                    kps[kp_label] = PosePoint(
                        x=float(x),
                        y=float(y),
                        score=float(ann["score"])
                        if is_finite_number(ann.get("score"))
                        else 1.0,
                        visibility=vis_code,
                    )
            elif isinstance(ann.get("bbox"), list) and len(ann["bbox"]) >= 4:
                bx, by, bw, bh = ann["bbox"][:4]
                if all(is_finite_number(v) for v in (bx, by, bw, bh)):
                    cx = float(bx) + float(bw) / 2.0
                    cy = float(by) + float(bh) / 2.0
                    kps[cat_name] = PosePoint(
                        x=cx,
                        y=cy,
                        score=float(ann["score"])
                        if is_finite_number(ann.get("score"))
                        else 1.0,
                        visibility=int(KeypointVisibility.VISIBLE),
                    )
                    if not explicit_inst_name:
                        inst_name = "centroid"

            if kps:
                frame_instances.append(
                    PoseInstance(
                        instance_name=inst_name,
                        keypoints=kps,
                        track_id=tid,
                        score=float(ann["score"])
                        if is_finite_number(ann.get("score"))
                        else None,
                    )
                )

        if frame_instances:
            frames.append(
                PoseFrame(
                    frame_index=int(frame_idx),
                    instances=frame_instances,
                    image_path=file_name,
                    image_width=int(float(img_meta["width"]))
                    if is_finite_number(img_meta.get("width"))
                    else None,
                    image_height=int(float(img_meta["height"]))
                    if is_finite_number(img_meta.get("height"))
                    else None,
                    video_index=video_idx,
                    video_name=path.stem,
                )
            )

    dataset = PoseDataset(
        frames=frames,
        keypoints=dedup_preserve_order(all_kp_names),
        edges=dedup_pairs(all_edges),
        scorer="coco",
        source_format="coco_json",
        metadata={"source_path": str(path)},
    )
    dataset.keypoints = dataset.resolved_keypoints()
    slots, slot_map = dataset.resolve_instance_slots()
    for frame in dataset.frames:
        for inst in frame.instances:
            if id(inst) in slot_map:
                inst.instance_name = slot_map[id(inst)]
    dataset.instances = slots
    dataset.multi_animal = dataset.is_multi_animal()
    return dataset


def write_pose_to_coco_json(
    dataset: PoseDataset,
    output_path: str | Path,
    *,
    category_name: str = "animal",
    pose_schema_preset: str = "auto",
) -> Dict[str, Any]:
    """Export a ``PoseDataset`` to a COCO Keypoints JSON file."""
    out_path = Path(output_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    schema = dataset.to_pose_schema(preset=pose_schema_preset)
    keypoints = list(schema.keypoints)
    instances_order, slot_map = dataset.resolve_instance_slots()
    kp_to_1based = {name: idx + 1 for idx, name in enumerate(keypoints)}
    skeleton_1based = [
        [kp_to_1based[a], kp_to_1based[b]]
        for a, b in schema.base_edges()
        if a in kp_to_1based and b in kp_to_1based
    ]

    categories = [
        {
            "id": 1,
            "name": str(category_name or "animal").strip() or "animal",
            "supercategory": "animal",
            "keypoints": keypoints,
            "skeleton": skeleton_1based,
        }
    ]
    images: List[Dict[str, Any]] = []
    annotations: List[Dict[str, Any]] = []
    ann_id = 1

    sorted_frames = sorted(
        dataset.frames, key=lambda f: (int(f.video_index), int(f.frame_index))
    )
    for img_idx, frame in enumerate(sorted_frames, start=1):
        fname = (
            str(frame.image_path)
            if frame.image_path
            else f"{_sanitize_output_stem(frame.video_name, fallback='frame')}_{int(frame.frame_index):09d}.png"
        )
        width = int(frame.image_width or 0)
        height = int(frame.image_height or 0)
        images.append(
            {
                "id": img_idx,
                "file_name": fname,
                "width": width,
                "height": height,
                "frame_index": int(frame.frame_index),
                "video_index": int(frame.video_index),
            }
        )
        for inst in frame.instances:
            flat_kps: List[float] = []
            xs: List[float] = []
            ys: List[float] = []
            num_kps = 0
            for kp_name in keypoints:
                pt = inst.keypoints.get(kp_name)
                if pt is not None and pt.is_valid and int(pt.visibility) > 0:
                    vis = (
                        int(KeypointVisibility.OCCLUDED)
                        if int(pt.visibility) == int(KeypointVisibility.OCCLUDED)
                        else int(KeypointVisibility.VISIBLE)
                    )
                    flat_kps.extend([round(float(pt.x), 4), round(float(pt.y), 4), vis])
                    xs.append(float(pt.x))
                    ys.append(float(pt.y))
                    num_kps += 1
                else:
                    flat_kps.extend([0.0, 0.0, 0])

            if num_kps == 0:
                continue

            inst_bbox = getattr(inst, "bbox", None)
            if inst_bbox is not None and len(inst_bbox) == 4:
                bx1, by1, bx2, by2 = [float(v) for v in inst_bbox]
                bw = max(1.0, bx2 - bx1)
                bh = max(1.0, by2 - by1)
                bbox = [round(bx1, 4), round(by1, 4), round(bw, 4), round(bh, 4)]
            else:
                min_x, max_x = min(xs), max(xs)
                min_y, max_y = min(ys), max(ys)
                pad = max(4.0, 0.05 * max(max_x - min_x, max_y - min_y, 1.0))
                bx1 = max(0.0, min_x - pad)
                by1 = max(0.0, min_y - pad)
                bw = max(1.0, (max_x - min_x) + 2.0 * pad)
                bh = max(1.0, (max_y - min_y) + 2.0 * pad)
                bbox = [round(bx1, 4), round(by1, 4), round(bw, 4), round(bh, 4)]

            resolved_inst_name = (
                slot_map.get(id(inst)) or str(inst.instance_name or "").strip()
            )
            ann_record: Dict[str, Any] = {
                "id": ann_id,
                "image_id": img_idx,
                "category_id": 1,
                "keypoints": flat_kps,
                "num_keypoints": int(num_kps),
                "bbox": bbox,
                "area": round(float(bbox[2] * bbox[3]), 4),
                "iscrowd": 0,
                "instance_name": resolved_inst_name,
            }
            if inst.track_id is not None:
                ann_record["track_id"] = int(inst.track_id)
            if inst.score is not None and math.isfinite(float(inst.score)):
                ann_record["score"] = round(float(inst.score), 6)
            annotations.append(ann_record)
            ann_id += 1

    payload = {
        "info": {"description": "Annolid Pose Keypoints Export", "version": "1.0"},
        "licenses": [],
        "categories": categories,
        "images": images,
        "annotations": annotations,
    }
    atomic_write_json(out_path, payload, indent=2)
    return {
        "target_format": "coco_json",
        "output_path": str(out_path),
        "frames_exported": len(images),
        "annotations_exported": len(annotations),
        "keypoints": keypoints,
        "instances": instances_order,
    }


def write_pose_to_tracking_csv(
    dataset: PoseDataset,
    output_csv: str | Path,
    *,
    default_score: float = 1.0,
) -> Dict[str, Any]:
    """Export a ``PoseDataset`` to Annolid's canonical ``*_tracking.csv`` format.

    Enables running Annolid tracking/zone/kinematics/QC post-processing on outputs
    originating from external pose models (DeepLabCut, Lightning Pose, SLEAP, COCO).
    """
    out_path = Path(output_csv).expanduser().resolve()
    keypoints = dataset.resolved_keypoints()
    if not keypoints:
        raise ValueError(
            "Cannot export Annolid tracking CSV: dataset contains no keypoints."
        )

    resolved_slots, slot_map = dataset.resolve_instance_slots()
    instances = resolved_slots or ["instance_0"]
    inst_to_tid = {name: idx for idx, name in enumerate(instances)}
    single_centroid_only = keypoints == ["centroid"]

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "frame_number",
            "x1",
            "y1",
            "x2",
            "y2",
            "cx",
            "cy",
            "instance_name",
            "class_score",
            "segmentation",
            "tracking_id",
        ]
    )

    sorted_frames = sorted(
        dataset.frames, key=lambda f: (int(f.video_index), int(f.frame_index))
    )
    rows_exported = 0
    frames_with_rows = 0

    for frame in sorted_frames:
        fidx = int(frame.frame_index)
        frame_had_row = False
        for inst in frame.instances:
            inst_name = (
                slot_map.get(id(inst))
                or str(inst.instance_name or "").strip()
                or instances[0]
            )
            tid = (
                int(inst.track_id)
                if inst.track_id is not None and int(inst.track_id) >= 0
                else inst_to_tid.get(inst_name, 0)
            )
            for kp_name in keypoints:
                pt = inst.keypoints.get(kp_name)
                if pt is None or not pt.is_valid:
                    continue
                x_val = round(float(pt.x), 4)
                y_val = round(float(pt.y), 4)
                if pt.score is not None and math.isfinite(float(pt.score)):
                    score = round(float(pt.score), 6)
                elif inst.score is not None and math.isfinite(float(inst.score)):
                    score = round(float(inst.score), 6)
                else:
                    score = round(float(default_score), 6)
                csv_name = (
                    inst_name
                    if single_centroid_only and inst_name
                    else (f"{inst_name}:{kp_name}" if inst_name else kp_name)
                )
                writer.writerow(
                    [
                        fidx,
                        x_val,
                        y_val,
                        x_val,
                        y_val,
                        x_val,
                        y_val,
                        csv_name,
                        score,
                        "",
                        tid,
                    ]
                )
                rows_exported += 1
                frame_had_row = True
        if frame_had_row:
            frames_with_rows += 1

    atomic_write_text(out_path, buf.getvalue(), encoding="utf-8")
    return {
        "target_format": "annolid_tracking_csv",
        "output_path": str(out_path),
        "frames_exported": frames_with_rows,
        "rows_exported": rows_exported,
        "multi_animal": dataset.is_multi_animal(),
        "keypoints": keypoints,
        "instances": instances,
    }


__all__ = [
    "_FRAME_NUM_RE",
    "_SAFE_STEM_RE",
    "_discover_pose_schema_for_path",
    "_extract_frame_index_from_stem",
    "_read_body_part_pose_from_tracking_csv",
    "_resolve_csv_header_column",
    "_sanitize_output_stem",
    "read_pose_from_coco_json",
    "read_pose_from_tracking_csv",
    "write_pose_to_coco_json",
    "write_pose_to_tracking_csv",
]
