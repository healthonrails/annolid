"""Bidirectional bridge between Annolid LabelMe / Tracking CSV / COCO and ``PoseDataset``."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from annolid.annotation.keypoint_visibility import (
    KeypointVisibility,
    visibility_from_labelme_shape,
)
from annolid.annotation.pose_interop.labelme_body_parts import (
    _IMAGE_EXTS as _IMAGE_EXTS,
    _INSECT_BODY_PART_ALIASES as _INSECT_BODY_PART_ALIASES,
    _MOUSE_BODY_PART_ALIASES as _MOUSE_BODY_PART_ALIASES,
    _NON_INSTANCE_PREFIX_TOKENS as _NON_INSTANCE_PREFIX_TOKENS,
    _build_body_part_pose_dataset as _build_body_part_pose_dataset,
    _decode_coco_rle_mask as _decode_coco_rle_mask,
    _extract_explicit_shape_identity as _extract_explicit_shape_identity,
    _extract_shape_centroid as _extract_shape_centroid,
    _extract_shape_score as _extract_shape_score,
    _finalize_body_part_pose_dataset as _finalize_body_part_pose_dataset,
    _find_sidecar_image as _find_sidecar_image,
    _infer_frame_hw as _infer_frame_hw,
    _infer_underscore_instance_splits as _infer_underscore_instance_splits,
    _is_directional_or_anatomical_prefix as _is_directional_or_anatomical_prefix,
    _load_body_part_pose_helpers as _load_body_part_pose_helpers,
    _polygon_centroid as _polygon_centroid,
    _resolve_unprefixed_entity_plan as _resolve_unprefixed_entity_plan,
    _solve_body_part_frame_instances as _solve_body_part_frame_instances,
    _strip_part_query_suffix as _strip_part_query_suffix,
)
from annolid.annotation.pose_interop.labelme_coco_csv import (
    _FRAME_NUM_RE as _FRAME_NUM_RE,
    _SAFE_STEM_RE as _SAFE_STEM_RE,
    _discover_pose_schema_for_path as _discover_pose_schema_for_path,
    _extract_frame_index_from_stem as _extract_frame_index_from_stem,
    _read_body_part_pose_from_tracking_csv as _read_body_part_pose_from_tracking_csv,
    _resolve_csv_header_column as _resolve_csv_header_column,
    _sanitize_output_stem as _sanitize_output_stem,
    read_pose_from_coco_json as read_pose_from_coco_json,
    read_pose_from_tracking_csv as read_pose_from_tracking_csv,
    write_pose_to_coco_json as write_pose_to_coco_json,
    write_pose_to_tracking_csv as write_pose_to_tracking_csv,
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
from annolid.annotation.shape_identity import resolve_point_shape_identity
from annolid.utils.annotation_compat import __version__ as LABELME_VERSION
from annolid.utils.annotation_store import AnnotationStore, load_labelme_json
from annolid.utils.annotation_store_codec import _record_to_labelme_payload
from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.zone_shapes import is_zone_shape_payload

logger = logging.getLogger(__name__)

_NON_LABELME_JSON_NAMES = frozenset(
    {
        "pose_schema.json",
        "pose_schema_user.json",
        "project.annolid.json",
        "manifest.json",
        "cohort_manifest.json",
        "vlm_keypoint_draft_session.json",
    }
)


def _is_non_frame_metadata_json(path: Path) -> bool:
    lower = path.name.lower()
    if lower in _NON_LABELME_JSON_NAMES:
        return True
    if lower.startswith("pose_schema") and lower.endswith(".json"):
        return True
    if lower.endswith(("_zones.json", "_tracking_stats.json", "_gap_report.json")):
        return True
    return False


def _resolve_point_instance_and_keypoint(
    shape: Mapping[str, Any],
    *,
    payload_instance: str,
    pose_schema: Optional[PoseSchema],
    default_instance: str = "instance_0",
) -> Tuple[str, str, Optional[int]]:
    """Resolve ``(instance_name, keypoint_name, group_id)`` from a LabelMe point shape."""
    return resolve_point_shape_identity(
        shape,
        payload_instance=payload_instance,
        pose_schema=pose_schema,
        default_instance=default_instance,
    )


def _split_stem_prefix_and_frame(stem: str) -> Tuple[str, Optional[int]]:
    match = _FRAME_NUM_RE.search(stem)
    if not match:
        return "", None
    try:
        fidx = int(match.group(1))
    except ValueError:
        return "", None
    prefix = stem[: match.start()].rstrip("_- ")
    return prefix, fidx


def _parse_labelme_payload_to_frame(
    payload: Mapping[str, Any],
    *,
    frame_index: int,
    pose_schema: Optional[PoseSchema],
    source_json_path: Optional[Path] = None,
    video_name: str = "",
    video_index: int = 0,
    default_instance: str = "instance_0",
) -> PoseFrame:
    shapes = payload.get("shapes")
    if not isinstance(shapes, list):
        shapes = []

    payload_instance = str(payload.get("instance_label") or "").strip()
    if not payload_instance and isinstance(payload.get("annolid_flags_meta"), Mapping):
        payload_instance = str(
            payload["annolid_flags_meta"].get("instance_label") or ""
        ).strip()

    # Group point shapes by (instance_name, group_id) while preserving order
    grouped: Dict[Tuple[str, Optional[int]], PoseInstance] = {}
    instance_order: List[Tuple[str, Optional[int]]] = []

    for shape in shapes:
        if not isinstance(shape, Mapping):
            continue
        if is_zone_shape_payload(shape):
            continue
        if str(shape.get("shape_type") or "").strip().lower() != "point":
            continue
        points = shape.get("points")
        if not isinstance(points, list) or not points:
            continue
        pt0 = points[0]
        if not isinstance(pt0, (list, tuple)) or len(pt0) < 2:
            continue
        if not (is_finite_number(pt0[0]) and is_finite_number(pt0[1])):
            continue

        inst_name, kp_name, gid = _resolve_point_instance_and_keypoint(
            shape,
            payload_instance=payload_instance,
            pose_schema=pose_schema,
            default_instance=default_instance,
        )
        if not kp_name:
            continue

        vis = visibility_from_labelme_shape(shape)
        vis_code = int(vis) if vis is not None else int(KeypointVisibility.VISIBLE)
        if vis_code <= int(KeypointVisibility.MISSING):
            continue

        score = _extract_shape_score(shape)
        flags = shape.get("flags") if isinstance(shape.get("flags"), Mapping) else {}
        is_pred = bool(flags.get("predicted", False))

        key = (inst_name, gid)
        if key not in grouped:
            grouped[key] = PoseInstance(
                instance_name=inst_name,
                keypoints={},
                track_id=gid,
                is_predicted=is_pred,
            )
            instance_order.append(key)
        inst_obj = grouped[key]
        inst_obj.keypoints[kp_name] = PosePoint(
            x=float(pt0[0]),
            y=float(pt0[1]),
            score=score,
            visibility=vis_code,
        )
        if is_pred:
            inst_obj.is_predicted = True

    instances = [grouped[k] for k in instance_order if grouped[k].keypoints]
    for inst_obj in instances:
        scores = [
            pt.score
            for pt in inst_obj.keypoints.values()
            if pt.score is not None and math.isfinite(pt.score)
        ]
        if scores and inst_obj.score is None:
            inst_obj.score = sum(scores) / len(scores)

    img_w = payload.get("imageWidth")
    img_h = payload.get("imageHeight")
    src_img = (
        _find_sidecar_image(source_json_path, payload)
        if source_json_path is not None
        else None
    )

    return PoseFrame(
        frame_index=int(frame_index),
        instances=instances,
        image_path=str(payload.get("imagePath") or (src_img.name if src_img else "")),
        image_width=int(img_w) if is_finite_number(img_w) and int(img_w) > 0 else None,
        image_height=int(img_h) if is_finite_number(img_h) and int(img_h) > 0 else None,
        video_index=int(video_index),
        video_name=video_name,
        source_json_path=str(source_json_path)
        if (source_json_path is not None and source_json_path.is_file())
        else None,
        source_image_path=str(src_img) if src_img else None,
    )


def _has_any_valid_point_shape(
    ordered_payloads: Sequence[Tuple[Any, ...]],
) -> bool:
    for item in ordered_payloads:
        payload = item[1]
        shapes = payload.get("shapes")
        if not isinstance(shapes, list):
            continue
        for shape in shapes:
            if not isinstance(shape, Mapping) or is_zone_shape_payload(shape):
                continue
            if str(shape.get("shape_type") or "").strip().lower() != "point":
                continue
            points = shape.get("points")
            if (
                isinstance(points, list)
                and points
                and isinstance(points[0], (list, tuple))
                and len(points[0]) >= 2
                and is_finite_number(points[0][0])
                and is_finite_number(points[0][1])
            ):
                return True
    return False


def _build_shape_pose_frames(
    ordered_payloads: Sequence[Tuple[Any, ...]],
    *,
    pose_schema: Optional[PoseSchema],
    mode: str,
    default_instance: str = "instance_0",
) -> List[PoseFrame]:
    """Build ``PoseFrame`` list from LabelMe payloads in ``centroids`` or ``all`` mode."""
    raw_obs: List[Dict[str, Any]] = []
    frame_meta: Dict[Tuple[int, int], Dict[str, Any]] = {}

    for item in ordered_payloads:
        if len(item) >= 5:
            fidx, payload, jpath, vname, vid = item[:5]
        else:
            fidx, payload, jpath, vname = item[:4]
            vid = 0
        vid_int = int(vid)
        fidx_int = int(fidx)
        shapes = payload.get("shapes")
        if not isinstance(shapes, list):
            shapes = []

        img_w_raw = payload.get("imageWidth")
        img_h_raw = payload.get("imageHeight")
        img_w = (
            int(img_w_raw)
            if is_finite_number(img_w_raw) and int(img_w_raw) > 0
            else None
        )
        img_h = (
            int(img_h_raw)
            if is_finite_number(img_h_raw) and int(img_h_raw) > 0
            else None
        )
        img_hw = (img_h, img_w) if (img_h and img_w) else None
        src_img = _find_sidecar_image(jpath, payload) if jpath is not None else None
        payload_instance = str(payload.get("instance_label") or "").strip()
        if not payload_instance and isinstance(
            payload.get("annolid_flags_meta"), Mapping
        ):
            payload_instance = str(
                payload["annolid_flags_meta"].get("instance_label") or ""
            ).strip()

        frame_meta[(vid_int, fidx_int)] = {
            "image_path": str(
                payload.get("imagePath") or (src_img.name if src_img else "")
            ),
            "image_width": img_w,
            "image_height": img_h,
            "video_name": vname,
            "source_json_path": str(jpath)
            if (jpath is not None and jpath.is_file())
            else None,
            "source_image_path": str(src_img) if src_img else None,
        }

        for shape in shapes:
            if not isinstance(shape, Mapping) or is_zone_shape_payload(shape):
                continue
            stype = str(shape.get("shape_type") or "").strip().lower()
            is_point = stype == "point"
            if mode == "centroids" and is_point:
                continue
            if mode == "points" and not is_point:
                continue

            xy = _extract_shape_centroid(shape, img_hw=img_hw)
            if xy is None:
                continue

            vis = visibility_from_labelme_shape(shape)
            vis_code = int(vis) if vis is not None else int(KeypointVisibility.VISIBLE)
            if vis_code <= int(KeypointVisibility.MISSING):
                continue

            explicit_inst, explicit_kp, gid, raw_label = (
                _extract_explicit_shape_identity(
                    shape,
                    payload_instance=payload_instance,
                    pose_schema=pose_schema,
                )
            )
            if not (explicit_kp or raw_label):
                continue

            flags = (
                shape.get("flags") if isinstance(shape.get("flags"), Mapping) else {}
            )
            raw_obs.append(
                {
                    "video_index": vid_int,
                    "frame_index": fidx_int,
                    "x": float(xy[0]),
                    "y": float(xy[1]),
                    "score": _extract_shape_score(shape),
                    "visibility": vis_code,
                    "is_predicted": bool(flags.get("predicted", False)),
                    "is_point": is_point,
                    "explicit_inst": explicit_inst,
                    "explicit_kp": explicit_kp,
                    "gid": gid,
                    "raw_label": raw_label,
                    "payload_instance": payload_instance,
                }
            )

    if not raw_obs:
        return []

    # Infer multi-animal prefix splits (e.g. mouse_1_nose / mouse_2_nose) for unprefixed shapes.
    unprefixed_labels = [
        o["raw_label"]
        for o in raw_obs
        if not (o["explicit_inst"] and o["explicit_kp"]) and o["raw_label"]
    ]
    inferred_splits = _infer_underscore_instance_splits(
        unprefixed_labels, schema_obj=pose_schema
    )

    known_parents: set[str] = set()
    for o in raw_obs:
        if o["explicit_inst"] and o["explicit_kp"]:
            known_parents.add(o["explicit_inst"])
        elif o["raw_label"] in inferred_splits:
            known_parents.add(inferred_splits[o["raw_label"]][0])

    # Collect remaining unprefixed entries for dataset-wide entity resolution.
    unprefixed_entries: List[Tuple[str, Optional[int]]] = []
    for o in raw_obs:
        if o["explicit_inst"] and o["explicit_kp"]:
            continue
        if o["raw_label"] in inferred_splits:
            continue
        if o["raw_label"] in known_parents:
            continue
        if o["explicit_inst"] and o["raw_label"] == o["explicit_inst"]:
            continue
        unprefixed_entries.append((o["raw_label"], o["gid"]))

    entity_plan = _resolve_unprefixed_entity_plan(
        unprefixed_entries,
        schema_obj=pose_schema,
        default_instance=default_instance,
        tid_prefix="instance",
    )

    resolved_obs: List[Tuple[Dict[str, Any], str, str]] = []
    gids_by_inst: Dict[str, set[int]] = {}
    gids_by_inst_kp: Dict[Tuple[str, str], set[int]] = {}
    kps_by_inst_gid: Dict[Tuple[str, int], set[str]] = {}
    for o in raw_obs:
        gid = o["gid"]
        raw_label = o["raw_label"]

        if o["explicit_inst"] and o["explicit_kp"]:
            inst_name = o["explicit_inst"]
            kp_name = o["explicit_kp"]
        elif raw_label in inferred_splits:
            inst_name, kp_name = inferred_splits[raw_label]
        elif raw_label in known_parents:
            inst_name = raw_label
            kp_name = "centroid"
        elif o["explicit_inst"] and raw_label == o["explicit_inst"]:
            inst_name = o["explicit_inst"]
            kp_name = "centroid"
        else:
            inst_name, kp_name = entity_plan.get(
                (raw_label, gid),
                (o["payload_instance"] or default_instance, raw_label),
            )
            if inst_name == default_instance and o["payload_instance"]:
                inst_name = o["payload_instance"]

        if gid is not None:
            gid_int = int(gid)
            gids_by_inst.setdefault(inst_name, set()).add(gid_int)
            gids_by_inst_kp.setdefault((inst_name, kp_name), set()).add(gid_int)
            kps_by_inst_gid.setdefault((inst_name, gid_int), set()).add(kp_name)
        resolved_obs.append((o, inst_name, kp_name))

    # An instance name represents multiple same-class tracks when the same
    # (instance_name, kp_name) repeats across distinct group_ids, or when at
    # least two distinct group_ids each carry multiple keypoints for it.
    # Single-animal disjoint body-part masks (e.g. nose=1, left_ear=2, tail=3)
    # do NOT collide on any keypoint and stay merged into one animal.
    colliding_inst_names: set[str] = {
        inst for (inst, _kp), gids in gids_by_inst_kp.items() if len(gids) > 1
    }
    multi_kp_gids_by_inst: Dict[str, int] = {}
    for (inst, _gid), kps in kps_by_inst_gid.items():
        if len(kps) > 1:
            multi_kp_gids_by_inst[inst] = multi_kp_gids_by_inst.get(inst, 0) + 1
    for inst, cnt in multi_kp_gids_by_inst.items():
        if cnt > 1:
            colliding_inst_names.add(inst)

    by_frame: Dict[Tuple[int, int], Dict[Tuple[str, Optional[int]], PoseInstance]] = {}
    order_by_frame: Dict[Tuple[int, int], List[Tuple[str, Optional[int]]]] = {}
    kp_meta_by_slot: Dict[
        Tuple[int, int, str, Optional[int], str], Tuple[bool, float]
    ] = {}

    for o, inst_name, kp_name in resolved_obs:
        vid = o["video_index"]
        fidx = o["frame_index"]
        frame_key = (vid, fidx)
        gid = o["gid"]

        # When multiple observations resolve to the same uniquely-named instance
        # (e.g. parent + parts or single-animal VOS body-part IDs), merge them
        # under one per-frame PoseInstance key. Keep distinct group_ids separate
        # when the same class name has colliding multi-animal tracks.
        keep_gid = inst_name in colliding_inst_names
        merged_part_gids = not keep_gid and len(gids_by_inst.get(inst_name, set())) > 1
        effective_tid = None if merged_part_gids else gid
        key = (inst_name, gid if keep_gid else None)
        fmap = by_frame.setdefault(frame_key, {})
        if key not in fmap:
            fmap[key] = PoseInstance(
                instance_name=inst_name,
                keypoints={},
                track_id=effective_tid,
                is_predicted=bool(o["is_predicted"]),
            )
            order_by_frame.setdefault(frame_key, []).append(key)
        inst_obj = fmap[key]
        if inst_obj.track_id is None and effective_tid is not None:
            inst_obj.track_id = effective_tid

        slot = (vid, fidx, key[0], key[1], kp_name)
        new_score = float(o["score"]) if o["score"] is not None else -1.0
        prev_meta = kp_meta_by_slot.get(slot)
        if prev_meta is not None:
            prev_is_point, prev_score = prev_meta
            # Points take precedence over polygon centroids; otherwise keep higher confidence.
            if prev_is_point and not o["is_point"]:
                continue
            if prev_is_point == o["is_point"] and prev_score > new_score:
                continue

        kp_meta_by_slot[slot] = (bool(o["is_point"]), new_score)
        inst_obj.keypoints[kp_name] = PosePoint(
            x=o["x"],
            y=o["y"],
            score=o["score"],
            visibility=o["visibility"],
        )
        if o["is_predicted"]:
            inst_obj.is_predicted = True

    frames: List[PoseFrame] = []
    for frame_key in sorted(by_frame.keys()):
        vid, fidx = frame_key
        instances = [
            by_frame[frame_key][k]
            for k in order_by_frame.get(frame_key, [])
            if by_frame[frame_key][k].keypoints
        ]
        if not instances:
            continue
        for inst_obj in instances:
            scores = [
                pt.score
                for pt in inst_obj.keypoints.values()
                if pt.score is not None and math.isfinite(pt.score)
            ]
            if scores and inst_obj.score is None:
                inst_obj.score = sum(scores) / len(scores)
        meta = frame_meta[frame_key]
        frames.append(
            PoseFrame(
                frame_index=int(fidx),
                instances=instances,
                image_path=meta["image_path"],
                image_width=meta["image_width"],
                image_height=meta["image_height"],
                video_index=int(vid),
                video_name=meta["video_name"],
                source_json_path=meta["source_json_path"],
                source_image_path=meta["source_image_path"],
            )
        )
    return frames


def read_pose_from_labelme_dir(
    source_dir: str | Path,
    *,
    pose_schema: Optional[PoseSchema | str | Path] = None,
    recursive: bool = False,
    include_annotation_store: bool = True,
    shape_mode: str = "auto",
    default_instance: str = "instance_0",
) -> PoseDataset:
    """Read pose observations from a LabelMe JSON directory (and AnnotationStore).

    Parameters
    ----------
    shape_mode:
        - ``"auto"`` (default): reads ``point`` shapes when present; otherwise
          automatically extracts centroids from non-zone Annolid model shapes
          (polygons, masks, rectangles, circles).
        - ``"points"``: strictly ``point`` shapes only.
        - ``"centroids"``: centroids of non-zone polygon/mask/rectangle/circle shapes.
        - ``"all"``: both ``point`` shapes and non-point shape centroids.
        - ``"body_parts"``: derives canonical 7-keypoint mouse (or 5-keypoint insect)
          pose skeletons from body-part segmentation polygons/masks.
    """
    mode = normalize_shape_mode(shape_mode)
    root = Path(source_dir).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"LabelMe directory not found: {root}")

    schema_obj: Optional[PoseSchema]
    if isinstance(pose_schema, PoseSchema):
        schema_obj = pose_schema
    elif isinstance(pose_schema, (str, Path)):
        schema_obj = PoseSchema.load(pose_schema)
    else:
        schema_obj = _discover_pose_schema_for_path(root)

    if root.is_file() and root.suffix.lower() == ".json":
        payload = load_labelme_json(root)
        fidx = _extract_frame_index_from_stem(root.stem) or 0
        ordered_payloads = [(fidx, payload, root, root.parent.name, 0)]
        if mode == "body_parts":
            return _build_body_part_pose_dataset(
                ordered_payloads,
                source_path=root,
                source_format="labelme_json",
                pose_schema=schema_obj,
                default_instance=default_instance,
            )
        effective_mode = (
            "points"
            if (
                mode == "points"
                or (mode == "auto" and _has_any_valid_point_shape(ordered_payloads))
            )
            else ("all" if mode == "all" else "centroids")
        )
        if effective_mode == "points":
            parsed_frame = _parse_labelme_payload_to_frame(
                payload,
                frame_index=fidx,
                pose_schema=schema_obj,
                source_json_path=root,
                video_name=root.parent.name,
                video_index=0,
                default_instance=default_instance,
            )
            frames = [parsed_frame] if parsed_frame.instances else []
        else:
            frames = _build_shape_pose_frames(
                ordered_payloads,
                pose_schema=schema_obj,
                mode=effective_mode,
                default_instance=default_instance,
            )
        dataset = PoseDataset(
            frames=frames,
            keypoints=list(schema_obj.keypoints) if schema_obj else [],
            edges=list(schema_obj.edges) if schema_obj else [],
            symmetry_pairs=list(schema_obj.symmetry_pairs) if schema_obj else [],
            instances=list(schema_obj.instances) if schema_obj else [],
            scorer="annolid",
            source_format="labelme_json",
            metadata={
                "source_path": str(root),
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

    # Collect per-frame payloads from AnnotationStore(s) first, then override with manual JSONs.
    # Scope by parent directory and (when multiple video prefixes coexist in one directory)
    # by filename prefix so multi-video directories never overwrite each other on frame index.
    store_payloads_by_dir: Dict[
        Path, Dict[int, Tuple[Mapping[str, Any], Optional[Path]]]
    ] = {}
    json_payloads_by_dir_prefix: Dict[
        Path, Dict[str, Dict[int, Tuple[Mapping[str, Any], Optional[Path]]]]
    ] = {}
    ordered_non_numeric: List[Tuple[Path, Mapping[str, Any]]] = []

    if include_annotation_store:
        store_files = sorted(
            root.rglob("*_annotations.ndjson")
            if recursive
            else root.glob("*_annotations.ndjson")
        )
        for store_path in store_files:
            store_dir = store_path.parent.resolve() if recursive else root.resolve()
            bucket = store_payloads_by_dir.setdefault(store_dir, {})
            store = AnnotationStore(store_path)
            for fidx in sorted(store.iter_frames()):
                rec = store.get_frame(fidx)
                if isinstance(rec, Mapping):
                    bucket[int(fidx)] = (
                        _record_to_labelme_payload(dict(rec)),
                        store_path.parent.resolve(),
                    )

    json_iter = root.rglob("*.json") if recursive else root.glob("*.json")
    for json_path in sorted(json_iter):
        if not json_path.is_file() or _is_non_frame_metadata_json(json_path):
            continue
        try:
            payload = load_labelme_json(json_path)
        except Exception:
            continue
        if not isinstance(payload, Mapping) or "shapes" not in payload:
            continue
        stem_prefix, fidx = _split_stem_prefix_and_frame(json_path.stem)
        if fidx is not None:
            dir_key = json_path.parent.resolve() if recursive else root.resolve()
            json_payloads_by_dir_prefix.setdefault(dir_key, {}).setdefault(
                stem_prefix, {}
            )[fidx] = (payload, json_path)
        else:
            ordered_non_numeric.append((json_path, payload))

    # Build merged groups: each group is (group_name, video_index, {fidx: (payload, path)})
    all_dirs = sorted(
        set(store_payloads_by_dir.keys()) | set(json_payloads_by_dir_prefix.keys())
    )
    ordered_payloads: List[Tuple[int, Mapping[str, Any], Optional[Path], str, int]] = []
    if recursive and len(all_dirs) > 1:
        seq_idx = 0
        for dir_key in all_dirs:
            prefix_map = json_payloads_by_dir_prefix.get(dir_key, {})
            store_map = store_payloads_by_dir.get(dir_key, {})
            if len(prefix_map) > 1:
                for pref in sorted(prefix_map.keys()):
                    group_name = pref or dir_key.name
                    for _fidx in sorted(prefix_map[pref].keys()):
                        payload, jpath = prefix_map[pref][_fidx]
                        ordered_payloads.append(
                            (seq_idx, payload, jpath, group_name, 0)
                        )
                        seq_idx += 1
                if store_map:
                    for _fidx in sorted(store_map.keys()):
                        payload, jpath = store_map[_fidx]
                        ordered_payloads.append(
                            (seq_idx, payload, jpath, dir_key.name, 0)
                        )
                        seq_idx += 1
            else:
                merged = dict(store_map)
                if prefix_map:
                    merged.update(next(iter(prefix_map.values())))
                for _fidx in sorted(merged.keys()):
                    payload, jpath = merged[_fidx]
                    ordered_payloads.append((seq_idx, payload, jpath, dir_key.name, 0))
                    seq_idx += 1
        next_idx = seq_idx
    else:
        single_dir = all_dirs[0] if all_dirs else root.resolve()
        prefix_map = json_payloads_by_dir_prefix.get(single_dir, {})
        store_map = store_payloads_by_dir.get(single_dir, {})
        if len(prefix_map) > 1:
            # Flat multi-video directory (e.g. video0_000000005.json & video1_000000005.json)
            vid_cursor = 0
            for pref in sorted(prefix_map.keys()):
                group_name = pref or single_dir.name
                bucket = prefix_map[pref]
                for fidx in sorted(bucket.keys()):
                    payload, jpath = bucket[fidx]
                    ordered_payloads.append(
                        (fidx, payload, jpath, group_name, vid_cursor)
                    )
                vid_cursor += 1
            if store_map:
                for fidx in sorted(store_map.keys()):
                    payload, jpath = store_map[fidx]
                    ordered_payloads.append(
                        (fidx, payload, jpath, single_dir.name, vid_cursor)
                    )
            next_idx = max((item[0] for item in ordered_payloads), default=-1) + 1
        else:
            merged = dict(store_map)
            if prefix_map:
                merged.update(next(iter(prefix_map.values())))
            single_group = single_dir.name if all_dirs else root.name
            for fidx in sorted(merged.keys()):
                payload, jpath = merged[fidx]
                ordered_payloads.append((fidx, payload, jpath, single_group, 0))
            next_idx = (max(merged.keys()) + 1) if merged else 0

    for jpath, payload in ordered_non_numeric:
        ordered_payloads.append((next_idx, payload, jpath, jpath.parent.name, 0))
        next_idx += 1

    if mode == "body_parts":
        return _build_body_part_pose_dataset(
            ordered_payloads,
            source_path=root,
            source_format="labelme_dir",
            pose_schema=schema_obj,
            default_instance=default_instance,
        )

    effective_mode = (
        "points"
        if (
            mode == "points"
            or (mode == "auto" and _has_any_valid_point_shape(ordered_payloads))
        )
        else ("all" if mode == "all" else "centroids")
    )

    if effective_mode == "points":
        frames = []
        for fidx, payload, jpath, vname, vid in ordered_payloads:
            frame = _parse_labelme_payload_to_frame(
                payload,
                frame_index=fidx,
                pose_schema=schema_obj,
                source_json_path=jpath,
                video_name=vname,
                video_index=vid,
                default_instance=default_instance,
            )
            if frame.instances:
                frames.append(frame)
    else:
        frames = _build_shape_pose_frames(
            ordered_payloads,
            pose_schema=schema_obj,
            mode=effective_mode,
            default_instance=default_instance,
        )

    dataset = PoseDataset(
        frames=frames,
        keypoints=list(schema_obj.keypoints) if schema_obj else [],
        edges=list(schema_obj.edges) if schema_obj else [],
        symmetry_pairs=list(schema_obj.symmetry_pairs) if schema_obj else [],
        instances=list(schema_obj.instances) if schema_obj else [],
        scorer="annolid",
        source_format="labelme_dir",
        metadata={
            "source_path": str(root),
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


def build_label_mapper(
    source_names: Sequence[str],
    pose_schema: Optional[PoseSchema],
) -> Dict[str, str]:
    """Map source keypoint names to canonical ``PoseSchema`` names (case-insensitive)."""
    mapper: Dict[str, str] = {}
    if pose_schema is None or not getattr(pose_schema, "keypoints", None):
        return {name: name for name in source_names}
    try:
        pose_schema.normalize_prefixed_keypoints()
    except (AttributeError, TypeError, ValueError, IndexError):
        logger.debug(
            "Failed normalizing prefixed keypoints on pose schema",
            exc_info=True,
        )
    canonical = {
        str(kp).strip().lower(): str(kp).strip() for kp in pose_schema.keypoints
    }
    for name in source_names:
        mapper[name] = canonical.get(str(name).strip().lower(), name)
    return mapper


def build_labelme_point_shape(
    *,
    keypoint_label: str,
    x: float,
    y: float,
    instance_label: Optional[str] = None,
    group_id: Optional[int] = None,
    visibility: int = int(KeypointVisibility.VISIBLE),
    score: Optional[float] = None,
    is_predicted: bool = False,
    prefix_with_instance: bool = False,
    instance_separator: str = "_",
) -> Dict[str, Any]:
    """Construct a LabelMe-safe point shape dict (boolean-only ``flags``)."""
    kp_clean = str(keypoint_label).strip()
    inst_clean = str(instance_label or "").strip()
    sep = str(instance_separator or "_")
    if prefix_with_instance and inst_clean:
        label = f"{inst_clean}{sep}{kp_clean}"
    else:
        label = kp_clean

    vis_int = (
        int(KeypointVisibility.OCCLUDED)
        if int(visibility) == int(KeypointVisibility.OCCLUDED)
        else int(KeypointVisibility.VISIBLE)
    )
    flags: Dict[str, bool] = {
        "kp_visible": bool(vis_int == int(KeypointVisibility.VISIBLE)),
    }
    if is_predicted:
        flags["predicted"] = True

    shape: Dict[str, Any] = {
        "label": label,
        "points": [[float(x), float(y)]],
        "group_id": int(group_id)
        if group_id is not None and int(group_id) >= 0
        else None,
        "shape_type": "point",
        "flags": flags,
        "visible": True,
        "kp_visibility": vis_int,
    }
    if inst_clean:
        shape["instance_label"] = inst_clean
        shape["display_label"] = kp_clean
    if score is not None and math.isfinite(float(score)):
        shape["score"] = round(float(score), 6)
    return shape


def write_pose_to_labelme_dir(
    dataset: PoseDataset,
    out_dir: str | Path,
    *,
    overwrite: bool = True,
    write_pose_schema: bool = True,
    pose_schema_out: Optional[str | Path] = None,
    pose_schema_override: Optional[PoseSchema | str | Path] = None,
    pose_schema_preset: Optional[str] = "auto",
    filename_prefix: Optional[str] = None,
    prefix_labels_with_instance: bool = False,
    instance_separator: str = "_",
    include_occluded: bool = True,
    frame_to_image: Optional[Dict[Tuple[int, int], str]] = None,
    frame_to_wh: Optional[Dict[Tuple[int, int], Tuple[int, int]]] = None,
    prefix_multi_video: bool = True,
) -> Dict[str, Any]:
    """Write a ``PoseDataset`` to LabelMe JSON files (+ optional ``pose_schema.json``)."""
    out_root = Path(out_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    user_schema: Optional[PoseSchema]
    if isinstance(pose_schema_override, PoseSchema):
        user_schema = pose_schema_override
    elif isinstance(pose_schema_override, (str, Path)):
        user_schema = PoseSchema.load(pose_schema_override)
    else:
        user_schema = None

    label_map = build_label_mapper(dataset.resolved_keypoints(), user_schema)
    instances_order, slot_map = dataset.resolve_instance_slots()
    inst_to_gid = {name: idx for idx, name in enumerate(instances_order)}
    is_multi = dataset.is_multi_animal()

    used_video_indices = sorted({int(f.video_index) for f in dataset.frames})
    multi_video = prefix_multi_video and len(used_video_indices) > 1

    written = 0
    skipped = 0
    total_points = 0
    written_files: List[str] = []

    for frame in sorted(dataset.frames, key=lambda f: (f.video_index, f.frame_index)):
        key = (int(frame.video_index), int(frame.frame_index))
        shapes: List[Dict[str, Any]] = []

        for local_idx, inst in enumerate(frame.instances):
            inst_name = slot_map.get(id(inst), str(inst.instance_name or "").strip())
            if inst.track_id is not None and int(inst.track_id) >= 0:
                gid: Optional[int] = int(inst.track_id)
            elif is_multi:
                gid = inst_to_gid.get(inst_name, local_idx)
            else:
                gid = None

            for kp_name, pt in inst.keypoints.items():
                if not pt.is_valid:
                    continue
                if not include_occluded and int(pt.visibility) == int(
                    KeypointVisibility.OCCLUDED
                ):
                    continue
                mapped_kp = label_map.get(kp_name, kp_name)
                shapes.append(
                    build_labelme_point_shape(
                        keypoint_label=mapped_kp,
                        x=pt.x,
                        y=pt.y,
                        instance_label=inst_name or None,
                        group_id=gid,
                        visibility=pt.visibility,
                        score=pt.score,
                        is_predicted=inst.is_predicted,
                        prefix_with_instance=prefix_labels_with_instance,
                        instance_separator=instance_separator,
                    )
                )
                total_points += 1

        if filename_prefix:
            safe_prefix = _sanitize_output_stem(
                filename_prefix, fallback=f"video{int(frame.video_index)}"
            )
            if multi_video:
                vprefix = _sanitize_output_stem(
                    frame.video_name, fallback=f"video{int(frame.video_index)}"
                )
                json_name = f"{safe_prefix}_{vprefix}_{int(frame.frame_index):09d}.json"
            else:
                json_name = f"{safe_prefix}_{int(frame.frame_index):09d}.json"
        elif multi_video:
            vprefix = _sanitize_output_stem(
                frame.video_name, fallback=f"video{int(frame.video_index)}"
            )
            json_name = f"{vprefix}_{int(frame.frame_index):09d}.json"
        else:
            json_name = f"{int(frame.frame_index):09d}.json"

        out_json = (out_root / json_name).resolve()
        if out_json.parent != out_root:
            raise ValueError(
                f"Refusing to write LabelMe JSON outside output directory: {out_json}"
            )
        if out_json.exists() and not overwrite:
            skipped += 1
            continue

        img_rel = (
            frame_to_image.get(key, "")
            if frame_to_image is not None
            else (frame.image_path or "")
        )
        if frame_to_wh is not None and key in frame_to_wh:
            w, h = frame_to_wh[key]
        else:
            w = int(frame.image_width or 0)
            h = int(frame.image_height or 0)

        payload: Dict[str, Any] = {
            "version": LABELME_VERSION,
            "flags": {},
            "shapes": shapes,
            "imagePath": img_rel,
            "imageData": None,
            "imageHeight": int(h),
            "imageWidth": int(w),
        }
        if not is_multi and len(instances_order) == 1:
            payload["instance_label"] = instances_order[0]

        atomic_write_json(out_json, payload, indent=2)
        written += 1
        written_files.append(str(out_json))

    mapped_keypoints = dedup_preserve_order(
        label_map.get(k, k) for k in dataset.resolved_keypoints()
    )
    schema_written: Optional[str] = None
    if write_pose_schema and mapped_keypoints:
        base_schema = dataset.to_pose_schema(
            preset=pose_schema_preset,
            instance_separator=instance_separator,
        )
        mapped_edges = dedup_pairs(
            (label_map.get(a, a), label_map.get(b, b)) for a, b in base_schema.edges
        )
        mapped_sym = dedup_pairs(
            (label_map.get(a, a), label_map.get(b, b))
            for a, b in base_schema.symmetry_pairs
        )
        schema = PoseSchema(
            version=base_schema.version,
            keypoints=mapped_keypoints,
            edges=mapped_edges,
            symmetry_pairs=mapped_sym,
            flip_idx=None,
            instances=list(base_schema.instances),
            instance_separator=base_schema.instance_separator,
        )
        schema_target = (
            Path(pose_schema_out).expanduser()
            if pose_schema_out is not None
            else (out_root / "pose_schema.json")
        )
        if not schema_target.is_absolute():
            schema_target = out_root / schema_target
        schema.save(schema_target)
        schema_written = str(schema_target.resolve())

    if user_schema is not None:
        try:
            user_schema.normalize_prefixed_keypoints()
        except (AttributeError, TypeError, ValueError, IndexError):
            logger.debug(
                "Failed normalizing prefixed keypoints on user pose schema",
                exc_info=True,
            )
        user_schema.save(out_root / "pose_schema_user.json")

    return {
        "output_dir": str(out_root),
        "source_format": dataset.source_format,
        "frames_total": len(dataset.frames),
        "json_written": written,
        "json_skipped_existing": skipped,
        "points_written": total_points,
        "multi_animal": is_multi,
        "keypoints": mapped_keypoints,
        "instances": instances_order,
        "pose_schema": schema_written,
        "warnings": list(dataset.warnings),
    }


__all__ = [
    "LABELME_VERSION",
    "build_label_mapper",
    "build_labelme_point_shape",
    "read_pose_from_coco_json",
    "read_pose_from_labelme_dir",
    "read_pose_from_tracking_csv",
    "write_pose_to_coco_json",
    "write_pose_to_labelme_dir",
    "write_pose_to_tracking_csv",
]
