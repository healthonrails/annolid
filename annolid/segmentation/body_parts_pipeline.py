"""Pure pipeline helpers for video body-part segmentation sweeps and shape merging."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from annolid.segmentation.body_parts_scoring import _TemporalInstanceState
from annolid.utils.body_part_shapes import (
    build_body_part_shape_dict,
    is_body_part_shape_payload,
)
from annolid.utils.zone_shapes import is_zone_shape_payload

__all__ = [
    "build_predicted_part_and_keypoint_shapes",
    "clone_temporal_states",
    "plan_bidirectional_sweeps",
    "preserve_and_merge_existing_shapes",
    "strip_atlas_keypoints_from_payload",
]


def clone_temporal_states(
    states: Mapping[str, _TemporalInstanceState],
) -> Dict[str, _TemporalInstanceState]:
    return {
        key: _TemporalInstanceState(
            pose=state.pose,
            part_labels=state.part_labels,
            work_probs=state.work_probs.copy(),
            u_grid=state.u_grid,
            v_grid=state.v_grid,
        )
        for key, state in states.items()
    }


def strip_atlas_keypoints_from_payload(
    payload: Mapping[str, Any],
) -> Mapping[str, Any]:
    raw_shapes = payload.get("shapes")
    if not isinstance(raw_shapes, list) or not any(
        isinstance(sh, Mapping)
        and str(sh.get("description") or "") == "Mouse3DAtlasKeypoint"
        for sh in raw_shapes
    ):
        return payload
    cleaned = dict(payload)
    cleaned["shapes"] = [
        sh
        for sh in raw_shapes
        if not (
            isinstance(sh, Mapping)
            and str(sh.get("description") or "") == "Mouse3DAtlasKeypoint"
        )
    ]
    return cleaned


def plan_bidirectional_sweeps(
    target_frames: Sequence[int],
    seed_snapshots: Mapping[int, Mapping[str, _TemporalInstanceState]],
    polarity_anchor_frame: Optional[int],
) -> List[Tuple[Optional[int], List[int]]]:
    target_list = list(target_frames)
    target_set = set(target_list)
    in_range_seeds = sorted(f for f in seed_snapshots if f in target_set)
    if in_range_seeds and in_range_seeds[0] > target_list[0]:
        pivot_seed = in_range_seeds[0]
        forward_pass = [f for f in target_list if f >= pivot_seed]
        backward_pass = [f for f in reversed(target_list) if f < pivot_seed]
        return [(pivot_seed, forward_pass), (pivot_seed, backward_pass)]
    if polarity_anchor_frame is not None and polarity_anchor_frame > target_list[0]:
        forward_pass = [f for f in target_list if f >= polarity_anchor_frame]
        backward_pass = [f for f in reversed(target_list) if f < polarity_anchor_frame]
        return [(None, forward_pass), (polarity_anchor_frame, backward_pass)]
    return [(None, target_list)]


def preserve_and_merge_existing_shapes(
    existing_shapes: Sequence[Any],
    *,
    has_png: bool,
    emit_estimated_keypoints: bool,
    s_parts: Mapping[str, Mapping[str, Any]],
    p_gids: Mapping[str, Any],
    split_sources_set: set[str],
    rec_parents_list: Sequence[str],
    resolved_polys: Mapping[str, Any],
    resolved_gids: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    kept_shapes: List[Dict[str, Any]] = []
    for shape in existing_shapes:
        if not isinstance(shape, Mapping):
            continue
        if is_body_part_shape_payload(shape):
            # On manual seed frames, preserve manual seed parts if user drew them;
            # on predicted frames, replace body parts cleanly.
            if has_png and str(shape.get("description") or "") != "InstanceBodyPartSeg":
                kept_shapes.append(dict(shape))
            continue
        if (
            emit_estimated_keypoints
            and str(shape.get("description") or "") == "Mouse3DAtlasKeypoint"
        ):
            continue
        # If a shape on a manual frame was auto-inferred as a nested seed part, keep it
        # promoted with proper body-part metadata so downstream tools treat it cleanly!
        if has_png and s_parts:
            raw_lbl = str(shape.get("label") or "").strip()
            matched_parent = next(
                (
                    p_name
                    for p_name, part_dict in s_parts.items()
                    if raw_lbl in part_dict and raw_lbl != p_name
                ),
                None,
            )
            if (
                matched_parent is not None
                and str(shape.get("shape_type") or "").lower() == "polygon"
            ):
                promoted = dict(shape)
                promoted.update(
                    build_body_part_shape_dict(
                        points=list(shape.get("points") or []),
                        parent_instance=matched_parent,
                        part_label=raw_lbl,
                        group_id=(
                            shape.get("group_id")
                            if shape.get("group_id") is not None
                            else p_gids.get(matched_parent)
                        ),
                        confidence=1.0,
                        mode="manual_seed",
                        description=str(shape.get("description") or "manual_seed"),
                    )
                )
                kept_shapes.append(promoted)
                continue

        shape_copy = dict(shape)
        if (
            not has_png
            and split_sources_set
            and not is_zone_shape_payload(shape_copy)
            and str(shape_copy.get("shape_type") or "polygon").lower() == "polygon"
        ):
            s_inst = str(
                shape_copy.get("instance_label") or shape_copy.get("label") or ""
            ).strip()
            matched_split = s_inst if s_inst in split_sources_set else None
            if matched_split is None and shape_copy.get("group_id") is not None:
                s_gid = str(shape_copy.get("group_id")).strip()
                matched_split = next(
                    (
                        src
                        for src in split_sources_set
                        if p_gids.get(src) is not None
                        and str(p_gids.get(src)).strip() == s_gid
                    ),
                    None,
                )
            if matched_split is not None and resolved_polys.get(matched_split):
                shape_copy["points"] = [
                    [float(x), float(y)] for x, y in resolved_polys[matched_split]
                ]
        kept_shapes.append(shape_copy)

    if not has_png and rec_parents_list:
        for rec_lbl in rec_parents_list:
            rec_poly = resolved_polys.get(rec_lbl)
            if not rec_poly or len(rec_poly) < 3:
                continue
            kept_shapes.append(
                {
                    "label": rec_lbl,
                    "instance_label": rec_lbl,
                    "group_id": resolved_gids.get(rec_lbl),
                    "shape_type": "polygon",
                    "points": [[float(x), float(y)] for x, y in rec_poly],
                    "flags": {"recovered_merged_parent": True},
                    "description": "RecoveredMergedParent",
                }
            )
    return kept_shapes


def build_predicted_part_and_keypoint_shapes(
    preds_by_inst: Mapping[str, Mapping[str, Any]],
    *,
    manual_covered: set[Tuple[Optional[str], Optional[str]]],
    kps_by_inst: Mapping[str, Any],
    qualify_label_with_instance: bool,
    emit_estimated_keypoints: bool,
    resolve_mode_fn: Optional[Callable[[str, Any], str]],
    last_registration_by_instance: Mapping[str, Any],
    part_counts: Dict[str, int],
    reg_dice_values: List[float],
) -> Tuple[List[Dict[str, Any]], int, int, int]:
    new_part_shapes: List[Dict[str, Any]] = []
    instances_delta = 0
    parts_delta = 0
    keypoints_delta = 0

    for inst_lbl, part_preds in preds_by_inst.items():
        if part_preds:
            instances_delta += 1
        for part_lbl, pred in part_preds.items():
            if (inst_lbl, part_lbl) in manual_covered:
                continue
            label_override = (
                f"{inst_lbl}:{part_lbl}" if qualify_label_with_instance else part_lbl
            )
            mode_used = (
                resolve_mode_fn(inst_lbl, kps_by_inst.get(inst_lbl))
                if callable(resolve_mode_fn)
                else "auto"
            )
            part_polys = pred.polygons if pred.polygons else (pred.polygon,)
            for sub_poly in part_polys:
                new_part_shapes.append(
                    build_body_part_shape_dict(
                        points=[[float(x), float(y)] for x, y in sub_poly],
                        parent_instance=inst_lbl,
                        part_label=part_lbl,
                        group_id=pred.group_id,
                        label_override=label_override,
                        confidence=pred.confidence,
                        area_ratio=pred.area_ratio,
                        mode=mode_used,
                    )
                )
            parts_delta += 1
            part_counts[part_lbl] += 1

        reg_res = last_registration_by_instance.get(inst_lbl)
        if reg_res is not None:
            reg_dice_values.append(float(reg_res.metrics.dice_final))
            if emit_estimated_keypoints and part_preds:
                sample_pred = next(iter(part_preds.values()))
                cx0, cy0, cx1, cy1 = sample_pred.crop_bbox
                ch_b = max(1, cy1 - cy0)
                cw_b = max(1, cx1 - cx0)
                wh_b, ww_b = reg_res.work_part_probs.shape[1:]
                inv_sx = float(cw_b) / float(max(1, ww_b))
                inv_sy = float(ch_b) / float(max(1, wh_b))
                kps_emit = dict(reg_res.keypoints_work)
                if not kps_emit:
                    # Fallback: derive canonical 7 mouse keypoints from predicted part masks
                    from annolid.postprocessing.body_part_to_pose import (
                        extract_pose_from_part_masks,
                    )

                    pm_dict = {pl: pr.crop_mask for pl, pr in part_preds.items()}
                    derived_kps, _ = extract_pose_from_part_masks(pm_dict)
                    for kname, kpt in derived_kps.items():
                        kps_emit[kname] = (
                            float(kpt.x) / max(1e-6, inv_sx),
                            float(kpt.y) / max(1e-6, inv_sy),
                        )
                for kname, (kwx, kwy) in kps_emit.items():
                    fx = float(cx0) + float(kwx) * inv_sx
                    fy = float(cy0) + float(kwy) * inv_sy
                    kp_label = (
                        f"{inst_lbl}:{kname}" if qualify_label_with_instance else kname
                    )
                    new_part_shapes.append(
                        {
                            "label": kp_label,
                            "points": [[round(fx, 2), round(fy, 2)]],
                            "group_id": sample_pred.group_id,
                            "shape_type": "point",
                            "flags": {},
                            "visible": True,
                            "description": "Mouse3DAtlasKeypoint",
                            "display_label": kname,
                            "instance_label": inst_lbl,
                            "score": round(float(reg_res.metrics.confidence), 4),
                        }
                    )
                    keypoints_delta += 1

    return new_part_shapes, instances_delta, parts_delta, keypoints_delta
