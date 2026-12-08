"""LabelMe/external export, audit report/decision persistence, and overlay previews."""

from __future__ import annotations

import copy
import csv
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from annolid.annotation.pose_interop.converters import (
    normalize_pose_format,
    read_pose_dataset,
)
from annolid.annotation.pose_interop.labelme import (
    write_pose_to_coco_json,
    write_pose_to_labelme_dir,
    write_pose_to_tracking_csv,
)
from annolid.annotation.pose_interop.model import (
    PoseDataset,
    PoseFrame,
    PoseInstance,
    PosePoint,
    detect_pose_source_format,
)
from annolid.annotation.pose_schema import PoseSchema, find_pose_schema_in_dir
from annolid.postprocessing._cutie_pose_id_geometry import (
    _extract_labelme_pose_records,
    _load_masks_from_source,
)
from annolid.postprocessing._cutie_pose_id_types import (
    AuditDecision,
    CutiePoseIDConfig,
    CutiePoseIDCorrectionResult,
    FrameCorrectionRecord,
    FrameOverlayPreview,
    PoseAssignmentDetail,
    _PoseRecord,
    _utc_now_iso,
)
from annolid.postprocessing._identity_common import (
    coerce_id_like,
    discover_annotation_stores,
    load_annotation_frames,
    normalize_text,
    persist_updated_frames,
    safe_float,
    write_json_atomic,
)
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text


def _rewrite_labelme_point_shape(
    shape: Dict[str, Any],
    *,
    observed_pose_id: str,
    target_mask_id: str,
    target_group_id: Optional[int],
    kp_name: str,
    naming_style: str,
    sep: str,
    preserve_original_metadata: bool,
    decision_source: str,
    chimera_rescued_from: Optional[str] = None,
) -> bool:
    """Update a single copied LabelMe point shape in place; return True if mutated."""
    changed = False
    raw_label = normalize_text(shape.get("label"))

    # Determine desired label text while preserving existing convention unless overridden.
    has_colon_prefix = (
        ":" in raw_label and raw_label.split(":", 1)[0].strip() == observed_pose_id
    )
    delim_prefix_used: Optional[str] = None
    if not has_colon_prefix:
        for delim in (sep, "_", "-", "|", " "):
            pref = f"{observed_pose_id}{delim}"
            if raw_label.startswith(pref) and len(raw_label) > len(pref):
                delim_prefix_used = delim
                break

    if naming_style == "prefixed":
        new_label = f"{target_mask_id}{sep}{kp_name}" if kp_name else target_mask_id
    elif naming_style == "plain":
        new_label = kp_name or raw_label
    else:  # "preserve"
        if has_colon_prefix:
            suffix = raw_label.split(":", 1)[1].strip()
            new_label = f"{target_mask_id}:{suffix}" if suffix else target_mask_id
        elif delim_prefix_used is not None:
            suffix = raw_label[len(observed_pose_id) + len(delim_prefix_used) :]
            new_label = f"{target_mask_id}{delim_prefix_used}{suffix}"
        else:
            new_label = raw_label

    if new_label and new_label != raw_label:
        shape["label"] = new_label
        changed = True

    if normalize_text(shape.get("instance_label")) != target_mask_id:
        shape["instance_label"] = target_mask_id
        changed = True
    if kp_name and normalize_text(shape.get("display_label")) != kp_name:
        shape["display_label"] = kp_name
        changed = True

    for attr in ("parent_instance", "instance_name"):
        if attr in shape and normalize_text(shape.get(attr)) != target_mask_id:
            shape[attr] = target_mask_id
            changed = True

    if target_group_id is not None and shape.get("group_id") != target_group_id:
        shape["group_id"] = int(target_group_id)
        changed = True

    for tid_key in ("track_id", "tracking_id", "instance_id"):
        if tid_key in shape:
            raw_val = shape.get(tid_key)
            replacement = (
                str(target_group_id)
                if target_group_id is not None
                and isinstance(raw_val, int)
                and not isinstance(raw_val, bool)
                else target_mask_id
            )
            coerced = coerce_id_like(raw_val, replacement)
            if raw_val != coerced:
                shape[tid_key] = coerced
                changed = True

    # Keep LabelMe `flags` strictly boolean-safe; store provenance strings outside `flags`.
    if changed and preserve_original_metadata:
        if "original_pose_id" not in shape:
            shape["original_pose_id"] = observed_pose_id
        shape["pose_id_source"] = decision_source
        flags = shape.get("flags")
        if not isinstance(flags, dict):
            flags = {}
            shape["flags"] = flags
        flags["cutie_id_corrected"] = True
        if chimera_rescued_from:
            shape["chimera_rescued_from"] = str(chimera_rescued_from)
            flags["cutie_chimera_rescued"] = True

    return changed


def _resolve_target_group_id(
    mask_id: str,
    *,
    frame_assignments: Sequence[PoseAssignmentDetail],
    explicit_mask_gids: Mapping[str, Optional[int]],
    fallback_mask_gids: Mapping[str, int],
) -> Optional[int]:
    for a in frame_assignments:
        if a.assigned_mask_id == mask_id and a.assigned_group_id is not None:
            return int(a.assigned_group_id)
    if explicit_mask_gids.get(mask_id) is not None:
        return int(explicit_mask_gids[mask_id])  # type: ignore[arg-type]
    if mask_id in fallback_mask_gids:
        return int(fallback_mask_gids[mask_id])
    return None


def _apply_to_labelme_pose_dir(
    pose_dir: Path,
    frame_records_by_num: Mapping[int, FrameCorrectionRecord],
    poses_by_frame: Mapping[int, List[_PoseRecord]],
    *,
    loaded_records: Sequence[Any],
    store_backed: Mapping[Path, Any],
    output_dir: Optional[Path],
    pose_schema: Optional[PoseSchema],
    cfg: CutiePoseIDConfig,
    explicit_mask_gids: Mapping[str, Optional[int]] = (),  # type: ignore[assignment]
    fallback_mask_gids: Mapping[str, int] = (),  # type: ignore[assignment]
) -> Tuple[int, int]:
    """Rewrite pose point shapes in LabelMe JSON / AnnotationStore frames atomically."""
    exp_gids: Mapping[str, Optional[int]] = (
        explicit_mask_gids if isinstance(explicit_mask_gids, Mapping) else {}
    )
    fb_gids: Mapping[str, int] = (
        fallback_mask_gids if isinstance(fallback_mask_gids, Mapping) else {}
    )
    sep = (pose_schema.instance_separator if pose_schema is not None else "_") or "_"
    in_place = output_dir is None or output_dir.resolve() == pose_dir.resolve()
    if output_dir is not None and not in_place:
        output_dir.mkdir(parents=True, exist_ok=True)

    updated_payloads: Dict[Path, Dict[str, Any]] = {}
    total_updated_shapes = 0

    for rec in loaded_records:
        fnum = int(rec.frame_number)
        f_corr = frame_records_by_num.get(fnum)
        f_poses = poses_by_frame.get(fnum)
        if f_corr is None or not f_poses:
            if not in_place and output_dir is not None:
                write_json_atomic(output_dir / rec.json_path.name, rec.payload)
            continue

        orig_shapes = rec.payload.get("shapes")
        if not isinstance(orig_shapes, list):
            continue

        new_shapes = copy.deepcopy(orig_shapes)
        frame_modified = 0

        asgn_by_pose_idx = {a.pose_index: a for a in f_corr.assignments}
        for pose in f_poses:
            asgn = asgn_by_pose_idx.get(pose.pose_index)
            if asgn is None or asgn.assigned_mask_id is None:
                continue
            pose_needs_update = bool(
                asgn.changed
                or (
                    asgn.assigned_group_id is not None
                    and pose.observed_group_id != asgn.assigned_group_id
                )
                or cfg.keypoint_naming_style != "preserve"
            )
            kp_reassignments = asgn.keypoint_reassignments
            if not pose_needs_update and not kp_reassignments:
                continue
            for shape_idx in pose.shape_indices:
                if shape_idx < 0 or shape_idx >= len(new_shapes):
                    continue
                shp = new_shapes[shape_idx]
                if not isinstance(shp, dict):
                    continue
                kp_name = pose.shape_keypoint_names.get(shape_idx, "")
                if kp_name and kp_name in kp_reassignments:
                    target_mid = kp_reassignments[kp_name]
                    target_gid = _resolve_target_group_id(
                        target_mid,
                        frame_assignments=f_corr.assignments,
                        explicit_mask_gids=exp_gids,
                        fallback_mask_gids=fb_gids,
                    )
                    rescued_from = asgn.assigned_mask_id or pose.observed_pose_id
                elif pose_needs_update:
                    target_mid = asgn.assigned_mask_id
                    target_gid = asgn.assigned_group_id
                    rescued_from = None
                else:
                    continue
                if _rewrite_labelme_point_shape(
                    shp,
                    observed_pose_id=pose.observed_pose_id,
                    target_mask_id=target_mid,
                    target_group_id=target_gid,
                    kp_name=kp_name,
                    naming_style=cfg.keypoint_naming_style,
                    sep=sep,
                    preserve_original_metadata=cfg.preserve_original_id_metadata,
                    decision_source=asgn.decision_source,
                    chimera_rescued_from=rescued_from,
                ):
                    frame_modified += 1

        if frame_modified > 0 or not in_place:
            updated_rec = copy.deepcopy(rec.payload)
            updated_rec["shapes"] = new_shapes
            if in_place:
                updated_payloads[rec.json_path] = updated_rec
            elif output_dir is not None:
                write_json_atomic(output_dir / rec.json_path.name, updated_rec)
            total_updated_shapes += frame_modified

    if in_place:
        written_files = persist_updated_frames(updated_payloads, store_backed)
        # Keep any companion AnnotationStore synchronized for modified disk JSON frames too.
        stores = discover_annotation_stores(pose_dir)
        if stores and updated_payloads:
            for store in stores:
                sync_batch: Dict[int, Dict[str, Any]] = {}
                for path, payload in updated_payloads.items():
                    if path in store_backed:
                        continue
                    for rec in loaded_records:
                        if rec.json_path == path:
                            fnum = int(rec.frame_number)
                            if store.has_frame_fast(fnum):
                                existing = store.get_frame(fnum) or {}
                                updated_store_rec = dict(existing)
                                updated_store_rec["frame"] = fnum
                                updated_store_rec["shapes"] = list(
                                    payload.get("shapes") or []
                                )
                                sync_batch[fnum] = updated_store_rec
                            break
                if sync_batch:
                    store.update_frames(sync_batch)
        return written_files, total_updated_shapes

    return len(loaded_records), total_updated_shapes


def _export_corrected_pose_dataset(
    dataset: PoseDataset,
    frame_records_by_num: Mapping[int, FrameCorrectionRecord],
    *,
    output_path: Path,
    output_format: str,
    pose_schema: Optional[PoseSchema],
    video_path: Optional[str | Path] = None,
    scorer: str = "annolid",
    cfg: CutiePoseIDConfig,
    explicit_mask_gids: Mapping[str, Optional[int]] = (),  # type: ignore[assignment]
    fallback_mask_gids: Mapping[str, int] = (),  # type: ignore[assignment]
) -> Tuple[int, int, str]:
    """Apply corrected IDs and rescued chimera keypoints to an external ``PoseDataset``."""
    exp_gids: Mapping[str, Optional[int]] = (
        explicit_mask_gids if isinstance(explicit_mask_gids, Mapping) else {}
    )
    fb_gids: Mapping[str, int] = (
        fallback_mask_gids if isinstance(fallback_mask_gids, Mapping) else {}
    )
    updated_frames: List[PoseFrame] = []
    updated_shapes = 0

    for fr in dataset.frames:
        fnum = int(fr.frame_index)
        f_corr = frame_records_by_num.get(fnum)
        asgn_by_idx = (
            {a.pose_index: a for a in f_corr.assignments} if f_corr is not None else {}
        )
        new_insts: List[PoseInstance] = []
        inst_by_name: Dict[str, PoseInstance] = {}
        rescued_transfers: List[Tuple[str, Optional[int], str, PosePoint, bool]] = []

        for idx, inst in enumerate(fr.instances):
            asgn = asgn_by_idx.get(idx)
            if asgn is not None and asgn.assigned_mask_id is not None:
                new_name = asgn.assigned_mask_id
                new_tid = (
                    asgn.assigned_group_id
                    if asgn.assigned_group_id is not None
                    else inst.track_id
                )
                pose_renamed = (
                    new_name != inst.instance_name or new_tid != inst.track_id
                )
                kept_kps: Dict[str, PosePoint] = {}
                for kp_name, pt in inst.keypoints.items():
                    target_mid = asgn.keypoint_reassignments.get(kp_name)
                    if target_mid and target_mid != new_name:
                        target_gid = _resolve_target_group_id(
                            target_mid,
                            frame_assignments=(
                                f_corr.assignments if f_corr is not None else ()
                            ),
                            explicit_mask_gids=exp_gids,
                            fallback_mask_gids=fb_gids,
                        )
                        rescued_transfers.append(
                            (
                                target_mid,
                                target_gid,
                                kp_name,
                                copy.deepcopy(pt),
                                bool(inst.is_predicted),
                            )
                        )
                        updated_shapes += 1
                    else:
                        kept_kps[kp_name] = copy.deepcopy(pt)
                        if pose_renamed:
                            updated_shapes += 1
                new_inst = PoseInstance(
                    instance_name=new_name,
                    keypoints=kept_kps,
                    track_id=new_tid,
                    skeleton_name=inst.skeleton_name,
                    score=inst.score,
                    is_predicted=inst.is_predicted,
                )
                new_insts.append(new_inst)
                if new_name not in inst_by_name:
                    inst_by_name[new_name] = new_inst
            else:
                copied = copy.deepcopy(inst)
                new_insts.append(copied)
                if copied.instance_name not in inst_by_name:
                    inst_by_name[copied.instance_name] = copied

        # Insert rescued chimera keypoints into their destination instances without clobbering.
        for target_mid, target_gid, kp_name, pt, is_pred in rescued_transfers:
            dest = inst_by_name.get(target_mid)
            if dest is None:
                dest = PoseInstance(
                    instance_name=target_mid,
                    keypoints={},
                    track_id=target_gid,
                    is_predicted=is_pred,
                )
                new_insts.append(dest)
                inst_by_name[target_mid] = dest
            dest.keypoints[kp_name] = pt

        final_insts = [inst for inst in new_insts if inst.keypoints]
        updated_frames.append(
            PoseFrame(
                frame_index=fr.frame_index,
                instances=final_insts,
                image_path=fr.image_path,
                image_width=fr.image_width,
                image_height=fr.image_height,
                video_index=fr.video_index,
                video_name=fr.video_name,
                source_json_path=fr.source_json_path,
                source_image_path=fr.source_image_path,
            )
        )

    corrected_ds = PoseDataset(
        frames=updated_frames,
        keypoints=list(dataset.keypoints),
        edges=list(dataset.edges),
        symmetry_pairs=list(dataset.symmetry_pairs),
        instances=[],
        scorer=dataset.scorer,
        multi_animal=True if dataset.is_multi_animal() else False,
        source_format=dataset.source_format,
        video_paths=dict(dataset.video_paths),
        metadata=dict(dataset.metadata),
    )
    corrected_ds.instances = corrected_ds.resolved_instances()
    corrected_ds.multi_animal = corrected_ds.is_multi_animal()

    fmt = normalize_pose_format(output_format)
    if fmt == "auto":
        suf = output_path.suffix.lower()
        if suf == ".csv":
            fmt = (
                "annolid_tracking_csv"
                if dataset.source_format == "annolid_tracking_csv"
                else "deeplabcut_csv"
            )
        elif suf == ".json":
            fmt = "coco_json"
        elif suf == ".slp":
            fmt = "sleap_slp"
        elif suf in (".h5", ".hdf5"):
            fmt = (
                "sleap_analysis_h5"
                if "sleap" in str(dataset.source_format).lower()
                else "deeplabcut_h5"
            )
        else:
            fmt = "labelme_dir"

    resolved_out = output_path.expanduser().resolve()
    if fmt == "labelme_dir":
        sep = (
            pose_schema.instance_separator if pose_schema is not None else "_"
        ) or "_"
        info = write_pose_to_labelme_dir(
            corrected_ds,
            resolved_out,
            pose_schema_override=pose_schema,
            prefix_labels_with_instance=(cfg.keypoint_naming_style == "prefixed"),
            instance_separator=sep,
        )
        return int(info.get("json_written", 0)), updated_shapes, str(resolved_out)

    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "coco_json":
        write_pose_to_coco_json(corrected_ds, resolved_out)
        return 1, updated_shapes, str(resolved_out)
    if fmt == "annolid_tracking_csv":
        write_pose_to_tracking_csv(corrected_ds, resolved_out)
        return 1, updated_shapes, str(resolved_out)
    if fmt == "deeplabcut_csv":
        from annolid.annotation.pose_interop.deeplabcut import write_dlc_analysis_csv

        write_dlc_analysis_csv(corrected_ds, resolved_out, scorer=scorer)
        return 1, updated_shapes, str(resolved_out)
    if fmt == "deeplabcut_h5":
        from annolid.annotation.pose_interop.deeplabcut import write_dlc_analysis_h5

        write_dlc_analysis_h5(corrected_ds, resolved_out, scorer=scorer)
        return 1, updated_shapes, str(resolved_out)
    if fmt == "sleap_analysis_h5":
        from annolid.annotation.pose_interop.sleap import write_sleap_analysis_h5

        write_sleap_analysis_h5(corrected_ds, resolved_out, video_path=video_path)
        return 1, updated_shapes, str(resolved_out)
    if fmt == "sleap_slp":
        from annolid.annotation.pose_interop.sleap import write_sleap_slp

        write_sleap_slp(corrected_ds, resolved_out, video_path=video_path)
        return 1, updated_shapes, str(resolved_out)

    raise ValueError(f"Unsupported output_format {output_format!r} for pose export.")


def _resolve_optional_pose_schema(
    pose_schema: Optional[PoseSchema | str | Path],
    *search_dirs: Path,
) -> Optional[PoseSchema]:
    if isinstance(pose_schema, PoseSchema):
        return pose_schema
    if pose_schema is not None and str(pose_schema).strip():
        resolved = Path(pose_schema).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"PoseSchema file not found: {resolved}")
        return PoseSchema.load(resolved)
    for d in search_dirs:
        if d.is_dir():
            found = find_pose_schema_in_dir(d, search_parent=True)
            if found is not None:
                try:
                    return PoseSchema.load(found)
                except Exception:
                    continue
    return None


def save_audit_decisions(
    decisions: Sequence[AuditDecision],
    path: str | Path,
    *,
    mask_source: Optional[str | Path] = None,
    pose_source: Optional[str | Path] = None,
) -> Path:
    """Persist human audit decisions atomically to JSON for pause/resume & reproducibility."""
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "schema": "cutie_pose_id_audit_decisions/v1",
        "saved_at_utc": _utc_now_iso(),
        "mask_source": str(Path(mask_source).expanduser().resolve())
        if mask_source
        else None,
        "pose_source": str(Path(pose_source).expanduser().resolve())
        if pose_source
        else None,
        "decisions": [d.validated().to_dict() for d in decisions],
    }
    atomic_write_json(
        target, payload, indent=2, ensure_ascii=False, trailing_newline=True
    )
    return target


def load_audit_decisions(path: str | Path) -> List[AuditDecision]:
    """Load previously saved ``AuditDecision`` entries from JSON."""
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Audit decisions file not found: {src}")
    raw = json.loads(src.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, Mapping) and isinstance(raw.get("decisions"), list):
        items = raw["decisions"]
    else:
        raise ValueError(
            f"Audit decisions file '{src}' must contain a JSON list or an object with a 'decisions' list."
        )
    return [
        AuditDecision.from_dict(item) for item in items if isinstance(item, Mapping)
    ]


def write_cutie_pose_review_csv(
    result: CutiePoseIDCorrectionResult,
    csv_path: str | Path,
) -> Path:
    """Atomically write the prioritized human audit span queue CSV."""
    target = Path(csv_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "rank",
            "span_id",
            "kind",
            "severity",
            "frame_start",
            "frame_end",
            "key_frame",
            "frame_count",
            "primary_issue",
            "issue_codes",
            "min_margin",
            "min_containment",
            "proposed_mapping",
            "recommended_action",
            "summary",
        ]
    )
    for sp in result.audit_spans:
        map_str = "; ".join(f"{k}->{v}" for k, v in sorted(sp.proposed_mapping.items()))
        writer.writerow(
            [
                int(sp.rank),
                sp.span_id,
                sp.kind,
                sp.severity,
                int(sp.frame_start),
                int(sp.frame_end),
                int(sp.key_frame),
                int(sp.frame_count),
                sp.primary_issue,
                ";".join(sp.issue_codes),
                f"{sp.min_margin:.4f}",
                f"{sp.min_containment:.4f}",
                map_str,
                sp.recommended_action,
                sp.summary,
            ]
        )
    atomic_write_text(target, buf.getvalue(), encoding="utf-8")
    return target


def write_cutie_pose_audit_report(
    result: CutiePoseIDCorrectionResult,
    output_dir: str | Path,
    *,
    provenance: Optional[Mapping[str, Any]] = None,
    include_frame_records: bool = False,
) -> Dict[str, str]:
    """Write ``cutie_pose_id_audit_report.json`` and ``cutie_pose_id_review_spans.csv``."""
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    json_path = out_root / "cutie_pose_id_audit_report.json"
    csv_path = out_root / "cutie_pose_id_review_spans.csv"

    payload = result.to_dict(include_frame_records=include_frame_records)
    payload["report_path"] = str(json_path)
    if provenance is not None:
        payload["provenance"] = dict(provenance)
    atomic_write_json(
        json_path, payload, indent=2, ensure_ascii=False, trailing_newline=True
    )
    write_cutie_pose_review_csv(result, csv_path)
    return {"json": str(json_path), "csv": str(csv_path)}


def format_cutie_pose_audit_summary(result: CutiePoseIDCorrectionResult) -> str:
    """Format a concise CLI summary highlighting review-burden reduction."""
    mode = "DRY-RUN AUDIT" if result.dry_run else "APPLIED"
    lines = [
        f"=== Cutie Mask -> Pose ID Auto-Correction ({mode}) ===",
        f"Mask source:  {result.mask_source}",
        f"Pose source:  {result.pose_source}"
        + (" (co-located)" if result.co_located else ""),
        (
            f"Aligned frames: {result.frames_aligned}/{result.total_frames_scanned} | "
            f"Auto-verified: {result.auto_verified_frames} | "
            f"Auto-corrected: {result.auto_corrected_frames} | "
            f"Needs review: {result.needs_review_frames}"
        ),
        (
            f"Auto-handled: {result.auto_handled_pct:.2f}% | "
            f"Review burden: {result.review_burden_pct:.2f}% | "
            f"Audit decisions needed: {result.audit_decisions_needed} "
            f"({result.review_compression_ratio:.1f}x frame compression)"
        ),
        (
            f"Pose instances reassigned: {result.pose_instances_reassigned}/{result.pose_instances_scanned} | "
            f"ID switch bouts corrected: {result.id_switch_bouts_corrected} | "
            f"Chimeras flagged: {result.chimera_instances_flagged}"
            + (
                f" | Chimera keypoints rescued: {result.chimera_keypoints_rescued}"
                if result.chimera_keypoints_rescued > 0
                else ""
            )
        ),
    ]
    if not result.dry_run:
        lines.append(
            f"Written: {result.updated_files} file(s), {result.updated_shapes} keypoint shape(s) -> {result.output_path}"
        )
    if result.needs_review_spans:
        lines.append("Prioritized Audit Spans (Needs Human Review):")
        for sp in result.needs_review_spans[:15]:
            lines.append(
                f"  #{sp.rank} [{sp.frame_start}-{sp.frame_end}] key={sp.key_frame} "
                f"({sp.severity}, {sp.primary_issue}): {sp.summary}"
            )
    elif result.frames_aligned > 0:
        lines.append(
            "No unresolved review spans — all aligned frames auto-handled cleanly."
        )
    if result.switch_bout_spans:
        lines.append(
            f"Auto-Corrected Switch Bouts (optional 1-frame spot-checks): {len(result.switch_bout_spans)}"
        )
        for sp in result.switch_bout_spans[:5]:
            lines.append(
                f"  [{sp.frame_start}-{sp.frame_end}] key={sp.key_frame}: {sp.summary}"
            )
    if result.warnings:
        for w in result.warnings:
            lines.append(f"Warning: {w}")
    return "\n".join(lines)


def load_frame_overlay_preview(
    mask_source: str | Path,
    pose_source: Optional[str | Path],
    frame_number: int,
    *,
    frame_record: Optional[FrameCorrectionRecord] = None,
    pose_schema: Optional[PoseSchema | str | Path] = None,
    pose_format: str = "auto",
) -> FrameOverlayPreview:
    """Load Cutie mask polygons + Before/After pose skeletons for one frame on demand."""
    fnum = int(frame_number)
    mask_root = Path(mask_source).expanduser().resolve()
    pose_root = (
        Path(pose_source).expanduser().resolve()
        if pose_source is not None and str(pose_source).strip()
        else mask_root
    )
    schema_obj = _resolve_optional_pose_schema(
        pose_schema,
        pose_root if pose_root.is_dir() else pose_root.parent,
        mask_root if mask_root.is_dir() else mask_root.parent,
    )

    masks_by_frame, img_sizes, _w = _load_masks_from_source(
        mask_root, start_frame=fnum, end_frame=fnum
    )
    frame_masks = masks_by_frame.get(fnum, [])
    w, h = img_sizes.get(fnum, (0.0, 0.0))

    pose_fmt = normalize_pose_format(pose_format)
    if pose_fmt == "auto":
        pose_fmt = detect_pose_source_format(pose_root)
    is_labelme_pose = pose_root.is_dir() and pose_fmt in ("labelme_dir", "unknown")

    frame_poses: List[_PoseRecord] = []
    edges: Tuple[Tuple[str, str], ...] = (
        tuple((a, b) for a, b in schema_obj.edges) if schema_obj is not None else ()
    )

    if is_labelme_pose:
        recs, _sb = load_annotation_frames(pose_root, start_frame=fnum, end_frame=fnum)
        for rec in recs:
            if int(rec.frame_number) == fnum:
                if w <= 0 or h <= 0:
                    pw = safe_float(rec.payload.get("imageWidth"))
                    ph = safe_float(rec.payload.get("imageHeight"))
                    if pw and ph and pw > 0 and ph > 0:
                        w, h = float(pw), float(ph)
                frame_poses = _extract_labelme_pose_records(
                    rec.payload, pose_schema=schema_obj
                )
                break
    else:
        ds = read_pose_dataset(
            pose_root,
            source_format=pose_fmt,
            pose_schema=schema_obj,
            shape_mode="points",
        )
        if not edges and ds.edges:
            edges = tuple((a, b) for a, b in ds.edges)
        for fr in ds.frames:
            if int(fr.frame_index) == fnum:
                if (w <= 0 or h <= 0) and fr.image_width and fr.image_height:
                    w, h = float(fr.image_width), float(fr.image_height)
                frame_poses = [
                    _PoseRecord(
                        pose_index=idx,
                        observed_pose_id=str(inst.instance_name or f"instance_{idx}"),
                        observed_group_id=inst.track_id,
                        keypoints=dict(inst.keypoints),
                        is_predicted=bool(inst.is_predicted),
                        score=inst.score,
                    )
                    for idx, inst in enumerate(fr.instances)
                    if inst.keypoints
                ]
                break

    mask_entries: List[Tuple[str, Tuple[Tuple[float, float], ...]]] = []
    max_x, max_y = w, h
    for m in frame_masks:
        if m.polygon:
            pts = m.polygon
        else:
            x1, y1, x2, y2 = m.bbox
            pts = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
        mask_entries.append((m.mask_id, pts))
        for px, py in pts:
            max_x = max(max_x, px + 10.0)
            max_y = max(max_y, py + 10.0)

    asgn_by_idx = (
        {a.pose_index: a for a in frame_record.assignments}
        if frame_record is not None
        else {}
    )
    orig_poses: List[
        Tuple[str, Dict[str, Tuple[float, float]], Tuple[Tuple[str, str], ...]]
    ] = []
    corr_pose_order: List[str] = []
    corr_kps_by_id: Dict[str, Dict[str, Tuple[float, float]]] = {}
    rescued_transfers: List[Tuple[str, str, Tuple[float, float], str]] = []
    foreign_pts: List[Tuple[float, float, str, str]] = []
    corrected_foreign_pts: List[Tuple[float, float, str, str]] = []
    rescued_pts: List[Tuple[float, float, str, str, str]] = []

    for pose in frame_poses:
        kp_coords: Dict[str, Tuple[float, float]] = {}
        for kp_name, pt in pose.keypoints.items():
            if pt.is_valid:
                kp_coords[kp_name] = (float(pt.x), float(pt.y))
                max_x = max(max_x, float(pt.x) + 10.0)
                max_y = max(max_y, float(pt.y) + 10.0)
        asgn = asgn_by_idx.get(pose.pose_index)
        corr_id = (
            asgn.assigned_mask_id
            if (asgn is not None and asgn.assigned_mask_id is not None)
            else pose.observed_pose_id
        )
        orig_poses.append((pose.observed_pose_id, kp_coords, edges))

        kp_reassign = asgn.keypoint_reassignments if asgn is not None else {}
        kept_corr: Dict[str, Tuple[float, float]] = {}
        for kp_name, xy in kp_coords.items():
            target_mid = kp_reassign.get(kp_name)
            if target_mid and target_mid != corr_id:
                rescued_transfers.append((target_mid, kp_name, xy, corr_id))
                rescued_pts.append((xy[0], xy[1], kp_name, corr_id, target_mid))
            else:
                kept_corr[kp_name] = xy

        if corr_id not in corr_kps_by_id:
            corr_pose_order.append(corr_id)
            corr_kps_by_id[corr_id] = dict(kept_corr)
        else:
            corr_kps_by_id[corr_id].update(kept_corr)

        if asgn is not None and asgn.foreign_keypoints:
            for fk_name, f_mask_id in asgn.foreign_keypoints.items():
                xy = kp_coords.get(fk_name)
                if xy is not None:
                    foreign_pts.append((xy[0], xy[1], fk_name, f_mask_id))
                    if fk_name not in kp_reassign and f_mask_id != corr_id:
                        corrected_foreign_pts.append((xy[0], xy[1], fk_name, f_mask_id))

    for target_mid, kp_name, xy, _from_id in rescued_transfers:
        if target_mid not in corr_kps_by_id:
            corr_pose_order.append(target_mid)
            corr_kps_by_id[target_mid] = {}
        corr_kps_by_id[target_mid][kp_name] = xy

    corr_poses: List[
        Tuple[str, Dict[str, Tuple[float, float]], Tuple[Tuple[str, str], ...]]
    ] = [
        (pid, corr_kps_by_id[pid], edges)
        for pid in corr_pose_order
        if corr_kps_by_id.get(pid)
    ]

    final_w = max(64.0, max_x if max_x > 0 else 640.0)
    final_h = max(64.0, max_y if max_y > 0 else 480.0)
    return FrameOverlayPreview(
        frame_number=fnum,
        image_size=(float(final_w), float(final_h)),
        masks=tuple(mask_entries),
        original_poses=tuple(orig_poses),
        corrected_poses=tuple(corr_poses),
        foreign_keypoints=tuple(foreign_pts),
        issues=frame_record.issues if frame_record is not None else (),
        edges=edges,
        corrected_foreign_keypoints=tuple(corrected_foreign_pts),
        rescued_keypoints=tuple(rescued_pts),
    )
