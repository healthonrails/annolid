"""Behavior, BORIS, Glitter2, zone, tracking-report, and pose-analytics CLI handlers."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Optional

__all__ = [
    "_cmd_behavior_cohort",
    "_cmd_behavior_irr",
    "_cmd_behavior_qc",
    "_cmd_behavior_search",
    "_cmd_benchmark_pose",
    "_cmd_body_part_ethogram",
    "_cmd_boris_export",
    "_cmd_boris_import",
    "_cmd_eval_pose",
    "_cmd_filter_pose",
    "_cmd_gap_report",
    "_cmd_glitter2_export",
    "_cmd_kinematics",
    "_cmd_pose_kinematics",
    "_cmd_pose_qc",
    "_cmd_render_pose_video",
    "_cmd_repair_tracks",
    "_cmd_segment_body_parts",
    "_cmd_swap_pose",
    "_cmd_time_budget",
    "_cmd_track_qc",
    "_cmd_tracking_stats",
    "_cmd_unified_report",
    "_cmd_zone_analysis",
    "_parse_float_csv",
    "_parse_input_size_arg",
]


def _cmd_time_budget(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.behavior_analytics import (
            run_behavior_time_budget_cli as runner,
        )

    return int(
        runner(
            events_csv=args.events_csv,
            output_csv=getattr(args, "output", None),
            json_out=getattr(args, "json_out", None),
            json_stdout=bool(getattr(args, "json", False)),
            strict=bool(getattr(args, "strict", False)),
            bin_size=getattr(args, "bin_size", None),
            session_duration=getattr(args, "session_duration", None),
            start_time=getattr(args, "start_time", None),
            end_time=getattr(args, "end_time", None),
            exclude_behaviors=getattr(args, "exclude_behaviors", None),
            schema_path=getattr(args, "schema", None),
            bout_profile=getattr(args, "bout_profile", None),
            bout_name=str(getattr(args, "bout_name", "custom_bout") or "custom_bout"),
            bout_behaviors=getattr(args, "bout_behaviors", None),
            bout_initiation_behaviors=getattr(args, "bout_initiation_behaviors", None),
            bout_gap_seconds=getattr(args, "bout_gap_seconds", None),
            cooccurrence_csv=getattr(args, "cooccurrence_csv", None),
            ethogram_svg=getattr(args, "ethogram_svg", None),
            transitions_dot=getattr(args, "transitions_dot", None),
            transitions_svg=getattr(args, "transitions_svg", None),
            external_data_csvs=getattr(args, "external_data", None),
            external_offset_s=float(getattr(args, "external_offset", 0.0) or 0.0),
            external_data_svg=getattr(args, "external_data_svg", None),
        )
    )


def _cmd_behavior_qc(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.behavior_analytics import run_behavior_qc_cli as runner

    return int(
        runner(
            events_csv=args.events_csv,
            schema_path=getattr(args, "schema", None),
            strict=bool(getattr(args, "strict", False)),
            strict_schema=bool(getattr(args, "strict_schema", False)),
            json_stdout=bool(getattr(args, "json", False)),
            out_json=getattr(args, "out", None),
            csv_out=getattr(args, "csv_out", None),
        )
    )


def _cmd_behavior_irr(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.behavior_analytics import run_behavior_irr_cli as runner

    raw_rater_names = getattr(args, "rater_names", None)
    rater_names = (
        [item.strip() for item in str(raw_rater_names).split(",") if item.strip()]
        if raw_rater_names
        else None
    )
    return int(
        runner(
            csv_paths=list(args.events_csvs),
            rater_names=rater_names,
            schema_path=getattr(args, "schema", None),
            bin_seconds=float(args.bin_seconds),
            onset_tolerance_seconds=float(args.onset_tolerance_seconds),
            subject=getattr(args, "subject", None),
            pool_subjects=bool(getattr(args, "pool_subjects", False)),
            session_start=getattr(args, "session_start", None),
            session_end=getattr(args, "session_end", None),
            session_duration=getattr(args, "session_duration", None),
            include_empty_schema_behaviors=bool(
                getattr(args, "include_empty_schema_behaviors", False)
            ),
            min_kappa=getattr(args, "min_kappa", None),
            json_stdout=bool(getattr(args, "json", False)),
            out_json=getattr(args, "out", None),
            csv_out=getattr(args, "csv_out", None),
            disagreements_csv=getattr(args, "disagreements_csv", None),
        )
    )


def _cmd_behavior_cohort(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.behavior_analytics import (
            run_behavior_cohort_cli as runner,
        )

    return int(
        runner(
            manifest_path=getattr(args, "manifest", None),
            events_csvs=list(getattr(args, "events_csvs", None) or ()),
            metadata_csv=getattr(args, "metadata_csv", None),
            schema_path=getattr(args, "schema", None),
            session_duration=getattr(args, "session_duration", None),
            max_transition_gap=getattr(args, "max_transition_gap", None),
            exclude_self_transitions=bool(
                getattr(args, "exclude_self_transitions", False)
            ),
            include_schema_behaviors=bool(
                getattr(args, "include_schema_behaviors", False)
            ),
            analysis_unit=str(getattr(args, "unit", "subject") or "subject"),
            strict=bool(getattr(args, "strict", False)),
            json_stdout=bool(getattr(args, "json", False)),
            out_json=getattr(args, "out", None),
            summary_csv=getattr(args, "summary_csv", None),
            subjects_csv=getattr(args, "subjects_csv", None),
            transitions_csv=getattr(args, "transitions_csv", None),
            comparisons_csv=getattr(args, "comparisons_csv", None),
            transitions_dot=getattr(args, "transitions_dot", None),
            transitions_svg=getattr(args, "transitions_svg", None),
        )
    )


def _cmd_behavior_search(args: argparse.Namespace) -> int:
    from annolid.services.search import run_behavior_search_cli

    raw_behaviors = getattr(args, "behaviors", None)
    behaviors = (
        [item.strip() for item in str(raw_behaviors).split(",") if item.strip()]
        if raw_behaviors
        else None
    )
    raw_threshold = getattr(args, "threshold", None)
    payload, rc = run_behavior_search_cli(
        video_path=str(args.video),
        query=getattr(args, "query", None),
        query_frame=getattr(args, "query_frame", None),
        query_image=getattr(args, "query_image", None),
        behaviors=behaviors,
        backend=str(getattr(args, "backend", "embeddinggemma2_onnx")),
        model_id=getattr(args, "model_id", None),
        quantization=str(getattr(args, "quantization", "q4")),
        matryoshka_dim=getattr(args, "matryoshka_dim", None),
        soft_tokens=getattr(args, "soft_tokens", None),
        stride=int(getattr(args, "stride", 5)),
        max_frames=getattr(args, "max_frames", None),
        clip_frames=int(getattr(args, "clip_frames", 1)),
        batch_size=int(getattr(args, "batch_size", 4)),
        threshold=float(raw_threshold) if raw_threshold is not None else None,
        top_k=int(getattr(args, "top_k", 50)),
        overlay_shapes=bool(getattr(args, "overlay_shapes", False)),
        annotation_dir=getattr(args, "annotation_dir", None),
        index_cache=getattr(args, "index_cache", None),
        auto_disk_cache=bool(getattr(args, "auto_cache", False)),
        out_path=getattr(args, "out", None),
        emit_json=bool(getattr(args, "json", False)),
    )
    if bool(getattr(args, "json", False)):
        print(json.dumps(payload, indent=2))
    elif behaviors:
        frames = payload.get("frames") or []
        print(
            f"Scored {len(frames)} sampled frame(s) against {len(behaviors)} behavior(s) "
            f"(backend={payload.get('backend')})."
        )
        for row in frames[:10]:
            top_list = row.get("behaviors") or []
            summary = ", ".join(
                f"{b['label']}={float(b['similarity']):.3f}" for b in top_list
            )
            print(f"  Frame {int(row['frame_index']):09d}: {summary or '(none)'}")
    else:
        matches = payload.get("matches") or []
        bouts = payload.get("bouts") or []
        score_summary = payload.get("score_summary") or {}
        thr_note = ""
        if score_summary:
            eff_thr = float(score_summary.get("effective_threshold", 0.0))
            thr_mode = str(score_summary.get("threshold_mode") or "fixed")
            thr_note = f", {thr_mode}≥{eff_thr:.3f}"
        print(
            f"Found {len(matches)} match(es) across {len(bouts)} bout(s) "
            f"(mode={payload.get('query_mode')}, backend={payload.get('backend')}{thr_note})."
        )
        if not matches and score_summary and int(score_summary.get("count", 0)) > 0:
            best_f = score_summary.get("best_frame_index")
            max_sim = float(score_summary.get("max_similarity", 0.0))
            min_sim = float(score_summary.get("min_similarity", 0.0))
            med_sim = float(score_summary.get("median_similarity", 0.0))
            best_desc = f"Frame {int(best_f):09d}" if best_f is not None else "n/a"
            print(
                f"  Observed similarity range: {min_sim:.3f}–{max_sim:.3f} "
                f"(median={med_sim:.3f}; best {best_desc} sim={max_sim:.3f})."
            )
        for m in matches[:10]:
            print(
                f"  Frame {int(m['frame_index']):09d} • sim={float(m['similarity']):.3f}"
            )
    return int(rc)


def _cmd_boris_import(args: argparse.Namespace) -> int:
    from annolid.services.behavior_analytics import run_boris_import_cli

    raw_obs = getattr(args, "observations", None)
    obs_filter = (
        [item.strip() for item in str(raw_obs).split(",") if item.strip()]
        if raw_obs
        else None
    )
    return int(
        run_boris_import_cli(
            boris_path=args.boris_file,
            output_dir=args.output_dir,
            observations=obs_filter,
            apply_time_offset=bool(getattr(args, "apply_time_offset", False)),
            group_variable=getattr(args, "group_variable", None),
            json_stdout=bool(getattr(args, "json", False)),
        )
    )


def _cmd_boris_export(args: argparse.Namespace) -> int:
    from annolid.services.behavior_analytics import run_boris_export_cli

    fmt = str(getattr(args, "format", "") or "").strip().lower()
    out_arg = getattr(args, "output", None)
    out_boris = out_arg
    tab_csv = getattr(args, "tabular_csv", None)
    agg_csv = getattr(args, "aggregated_csv", None)
    if out_arg and fmt == "tabular-csv":
        tab_csv = tab_csv or out_arg
        out_boris = None
    elif out_arg and fmt == "aggregated-csv":
        agg_csv = agg_csv or out_arg
        out_boris = None

    return int(
        run_boris_export_cli(
            schema_path=getattr(args, "schema", None),
            events_csvs=list(getattr(args, "events_csvs", None) or ()),
            output_boris=out_boris,
            tabular_csv=tab_csv,
            aggregated_csv=agg_csv,
            project_name=str(
                getattr(args, "project_name", "Annolid Behavioral Project")
                or "Annolid Behavioral Project"
            ),
            json_stdout=bool(getattr(args, "json", False)),
        )
    )


def _cmd_glitter2_export(args: argparse.Namespace) -> int:
    from annolid.services.export import run_glitter2_export_cli

    return int(
        run_glitter2_export_cli(
            video_file=args.video,
            tracking_results=args.tracking_csv,
            output_csv=getattr(args, "output", None),
            out_video_file=getattr(args, "output_video", None),
            zone_info=getattr(args, "zone_info", None),
            overlay_mask=not bool(getattr(args, "no_overlay_mask", False)),
            score_threshold=float(getattr(args, "score_threshold", 0.15)),
            motion_threshold=float(getattr(args, "motion_threshold", 0.0)),
            deep=bool(getattr(args, "deep", False)),
            pretrained_model=getattr(args, "pretrained_model", None),
            subject_names=getattr(args, "subject_names", None),
            behavior_names=getattr(args, "behavior_names", None),
            overlap_threshold=float(getattr(args, "overlap_threshold", 0.00001)),
            write_video=not bool(getattr(args, "no_video", False)),
            swap_left_right=not bool(getattr(args, "no_swap_left_right", False)),
            json_stdout=bool(getattr(args, "json", False)),
        )
    )


def _cmd_kinematics(args: argparse.Namespace) -> int:
    from annolid.services.kinematics_analytics import run_kinematics_cli

    return int(
        run_kinematics_cli(
            source_path=args.source_path,
            fps=getattr(args, "fps", None),
            px_per_cm=getattr(args, "px_per_cm", None),
            calibration_path=getattr(args, "calibration", None),
            smooth_window=int(getattr(args, "smooth_window", 5)),
            freeze_speed_threshold=getattr(args, "freeze_speed_threshold", None),
            min_freeze_duration_s=float(getattr(args, "min_freeze_duration", 0.5)),
            close_contact_distance_px=float(getattr(args, "close_contact_px", 80.0)),
            output_dir=getattr(args, "output_dir", None),
            out_json=getattr(args, "out_json", None),
            events_csv=getattr(args, "events_csv", None),
            include_plots=not bool(getattr(args, "no_plots", False)),
            json_stdout=bool(getattr(args, "json", False)),
        )
    )


def _cmd_zone_analysis(args: argparse.Namespace) -> int:
    from annolid.services.zone_analytics import run_zone_analysis_cli

    return int(
        run_zone_analysis_cli(
            video_path=args.video_path,
            zone_file=getattr(args, "zone_file", None),
            zone_policy_file=getattr(args, "zone_policy", None),
            fps=getattr(args, "fps", None),
            assay_profile=str(getattr(args, "profile", "generic") or "generic"),
            mode=str(getattr(args, "mode", "zone_metrics") or "zone_metrics"),
            anchor_part=getattr(args, "anchor_part", None),
            latency_reference_frame=getattr(args, "latency_reference_frame", None),
            output_dir=getattr(args, "output_dir", None),
            out_json=getattr(args, "out_json", None),
            events_csv=getattr(args, "events_csv", None),
            json_stdout=bool(getattr(args, "json", False)),
        )
    )


def _cmd_body_part_ethogram(args: argparse.Namespace) -> int:
    from annolid.services.kinematics_analytics import run_body_part_ethogram_cli

    return int(
        run_body_part_ethogram_cli(
            annotation_dir=args.annotation_dir,
            fps=float(getattr(args, "fps", 30.0) or 30.0),
            contact_margin_px=float(getattr(args, "contact_margin_px", 6.0)),
            min_bout_frames=int(getattr(args, "min_bout_frames", 1)),
            max_uncertain_frames=int(getattr(args, "max_uncertain_frames", 10)),
            camera_view=str(getattr(args, "camera_view", "auto") or "auto"),
            output_prefix=getattr(args, "output_prefix", None),
            events_csv=getattr(args, "events_csv", None),
            out_json=getattr(args, "out_json", None),
            json_stdout=bool(getattr(args, "json", False)),
        )
    )


def _cmd_gap_report(args: argparse.Namespace) -> int:
    from annolid.services.track_analytics import run_gap_report_cli

    return int(
        run_gap_report_cli(
            source_path=args.source_path,
            fps=getattr(args, "fps", None),
            write_reports=not bool(getattr(args, "no_write_reports", False)),
            out_json=getattr(args, "out_json", None),
            json_stdout=bool(getattr(args, "json", False)),
        )
    )


def _cmd_tracking_stats(args: argparse.Namespace) -> int:
    from annolid.services.track_analytics import run_tracking_stats_cli

    return int(
        run_tracking_stats_cli(
            root_dir=args.root_dir,
            output_dir=getattr(args, "output_dir", None),
            include_plots=not bool(getattr(args, "no_plots", False)),
            out_json=getattr(args, "out_json", None),
            json_stdout=bool(getattr(args, "json", False)),
        )
    )


def _cmd_unified_report(args: argparse.Namespace) -> int:
    from annolid.services.unified_reporting import run_unified_report_cli

    return int(
        run_unified_report_cli(
            source_path=args.source_path,
            output_dir=getattr(args, "output_dir", None),
            events_csv=getattr(args, "events_csv", None),
            zone_file=getattr(args, "zone_file", None),
            calibration_path=getattr(args, "calibration", None),
            schema_path=getattr(args, "schema", None),
            pose_schema_path=getattr(args, "pose_schema", None),
            fps=getattr(args, "fps", None),
            px_per_cm=getattr(args, "px_per_cm", None),
            title=getattr(args, "title", None),
            include_plots=not bool(getattr(args, "no_plots", False)),
            json_stdout=bool(getattr(args, "json", False)),
        )
    )


def _cmd_track_qc(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.track_analytics import run_track_qc_cli as runner

    return int(
        runner(
            input_path=args.input_path,
            schema_path=getattr(args, "schema", None),
            pose_schema_path=getattr(args, "pose_schema", None),
            expected_instances=getattr(args, "expected_instances", None),
            fps=getattr(args, "fps", None),
            max_speed_px_per_frame=getattr(args, "max_speed_px", None),
            speed_mad_z=float(getattr(args, "speed_mad_z", 6.0)),
            min_jump_px=float(getattr(args, "min_jump_px", 25.0)),
            max_area_ratio=float(getattr(args, "max_area_ratio", 2.5)),
            overlap_iou_threshold=float(getattr(args, "overlap_iou", 0.25)),
            close_contact_px=float(getattr(args, "close_contact_px", 80.0)),
            max_edge_stretch_ratio=float(getattr(args, "max_edge_stretch", 2.5)),
            min_score=float(getattr(args, "min_score", 0.35)),
            bout_merge_gap_frames=int(getattr(args, "bout_gap_frames", 5)),
            top_k_review=getattr(args, "top_k", 25),
            strict=bool(getattr(args, "strict", False)),
            json_stdout=bool(getattr(args, "json", False)),
            out_json=getattr(args, "out", None),
            issues_csv=getattr(args, "issues_csv", None),
            review_csv=getattr(args, "review_csv", None),
        )
    )


def _cmd_repair_tracks(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.track_analytics import run_track_repair_cli as runner

    raw_start = getattr(args, "start_frame", None)
    raw_end = getattr(args, "end_frame", None)
    return int(
        runner(
            annotation_dir=args.annotation_dir,
            mode=str(getattr(args, "mode", "temporal") or "temporal"),
            apply_changes=bool(getattr(args, "apply", False)),
            report_path=getattr(args, "report_out", None),
            json_out=getattr(args, "json_out", None),
            json_stdout=bool(getattr(args, "json", False)),
            start_frame=int(raw_start) if raw_start is not None else None,
            end_frame=int(raw_end) if raw_end is not None else None,
            expected_instance_count=getattr(args, "expected_instances", None),
            max_gap_frames=int(getattr(args, "max_gap_frames", 5)),
            max_match_distance=float(getattr(args, "max_match_distance", 80.0)),
            policy_path=getattr(args, "policy", None),
            zone_file=getattr(args, "zones", None),
        )
    )


def _cmd_segment_body_parts(args: argparse.Namespace) -> int:
    from annolid.services.body_part_segmentation import run_body_part_segmentation_cli

    part_full_arg: Optional[bool] = None
    if bool(getattr(args, "partition_full_instance", False)):
        part_full_arg = True
    elif bool(getattr(args, "partial_parts", False)):
        part_full_arg = False

    return int(
        run_body_part_segmentation_cli(
            video_path=args.video_path,
            annotation_dir=getattr(args, "annotation_dir", None),
            mode=str(getattr(args, "mode", "auto") or "auto"),
            feature_backend=str(getattr(args, "backbone", "fast") or "fast"),
            model_name=str(
                getattr(
                    args,
                    "dino_model",
                    "facebook/dinov3-vits16-pretrain-lvd1689m",
                )
            ),
            crop_size=int(getattr(args, "crop_size", 224)),
            crop_padding_ratio=float(getattr(args, "crop_padding", 0.12)),
            num_parts=int(getattr(args, "num_parts", 3)),
            part_names=getattr(args, "parts", None),
            keypoint_granularity=str(
                getattr(args, "keypoint_granularity", "coarse") or "coarse"
            ),
            keypoint_part_map=getattr(args, "keypoint_part_map", None),
            partition_full_instance=part_full_arg,
            share_seed_across_instances=not bool(
                getattr(args, "no_share_seeds", False)
            ),
            max_part_area_growth=float(getattr(args, "max_area_growth", 2.5)),
            min_part_area_px=int(getattr(args, "min_part_area", 6)),
            boundary_refine=not bool(getattr(args, "no_boundary_refine", False)),
            crf_refine=bool(getattr(args, "crf_refine", False)),
            polygon_epsilon=float(getattr(args, "polygon_epsilon", 1.0)),
            split_merged_parent_masks=not bool(
                getattr(args, "no_split_merged_parents", False)
            ),
            recover_missing_merged_instances=not bool(
                getattr(args, "no_recover_merged_instances", False)
            ),
            qualify_label_with_instance=bool(getattr(args, "qualify_labels", False)),
            persist_json=bool(getattr(args, "persist_json", False)),
            device=getattr(args, "device", None),
            pose_schema_path=getattr(args, "pose_schema", None),
            start_frame=int(getattr(args, "start_frame", 0)),
            end_frame=getattr(args, "end_frame", None),
            step=int(getattr(args, "step", 1)),
            export_csv=bool(getattr(args, "export_csv", False)),
            export_ethogram=bool(getattr(args, "export_ethogram", False)),
            camera_view=str(getattr(args, "camera_view", "auto") or "auto"),
            json_stdout=bool(getattr(args, "json", False)),
            out_json=getattr(args, "out", None),
        )
    )


def _parse_float_csv(
    raw: Optional[str], default: tuple[float, ...]
) -> tuple[float, ...]:
    if not raw:
        return default
    vals: list[float] = []
    for tok in str(raw).split(","):
        tok = tok.strip()
        if not tok:
            continue
        vals.append(float(tok))
    return tuple(vals) if vals else default


def _cmd_eval_pose(args: argparse.Namespace) -> int:
    from annolid.postprocessing.pose_evaluation import (
        evaluate_pose_predictions,
        format_pose_eval_table,
        write_pose_eval_report_bundle,
    )

    pck_px = _parse_float_csv(args.pck_px, (2.0, 4.0, 8.0, 16.0))
    pck_norm = _parse_float_csv(args.pck_norm, (0.05, 0.10, 0.20))
    report = evaluate_pose_predictions(
        args.gt_source,
        args.pred_source,
        gt_format=str(args.gt_format or "auto"),
        pred_format=str(args.pred_format or "auto"),
        pose_schema=args.pose_schema,
        pcutoff=float(args.pcutoff),
        pck_thresholds_px=pck_px,
        pck_norm_thresholds=pck_norm,
        oks_sigma=float(args.oks_sigma),
        top_k_worst_frames=int(args.top_k_worst),
    )
    artifacts: dict[str, str] = {}
    if args.output_dir:
        artifacts = write_pose_eval_report_bundle(report, args.output_dir)

    if bool(getattr(args, "json", False)):
        payload = report.to_dict()
        if artifacts:
            payload["artifacts"] = artifacts
        print(json.dumps(payload, indent=2))
    else:
        print(format_pose_eval_table(report))
        if artifacts:
            print(f"\nReport written to: {artifacts.get('html') or args.output_dir}")
    return 0


def _cmd_filter_pose(args: argparse.Namespace) -> int:
    from annolid.postprocessing.pose_filtering import (
        PoseFilterConfig,
        filter_pose_source,
    )

    cfg = PoseFilterConfig(
        min_confidence=args.min_confidence,
        max_jump_px=args.max_jump_px,
        jump_mad_multiplier=args.jump_mad,
        enforce_bone_bounds=bool(args.enforce_bone_bounds),
        max_edge_stretch_ratio=float(args.max_edge_stretch),
        min_edge_shrink_ratio=float(args.min_edge_shrink),
        interpolate=str(args.interpolate or "linear"),
        max_gap_frames=int(args.max_gap),
        method=str(args.method or "savgol"),
        window_length=int(args.window),
        polyorder=int(args.polyorder),
        fps=float(args.fps),
    )
    report = filter_pose_source(
        args.source,
        output_path=args.output,
        config=cfg,
        source_format=str(args.source_format or "auto"),
        target_format=str(args.format or "auto"),
        pose_schema=args.pose_schema,
        video_path=args.video,
        scorer=str(args.scorer or "annolid"),
        in_place=bool(args.in_place),
    )
    if bool(getattr(args, "json", False)):
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(
            f"Filtered {report.frames_processed} frame(s) ({report.method}, interp={report.interpolate}) -> {report.output_path}\n"
            f"  Masked: low_conf={report.masked_low_confidence}, jumps={report.masked_jump_outliers}, bones={report.masked_bone_outliers}\n"
            f"  Interpolated gaps: {report.gaps_interpolated} | Smoothed points: {report.points_smoothed} "
            f"(mean_disp={report.mean_displacement_px:.2f}px, max_disp={report.max_displacement_px:.2f}px)"
        )
    return 0


def _cmd_swap_pose(args: argparse.Namespace) -> int:
    from annolid.postprocessing.pose_filtering import swap_pose_instances_from_frame

    res = swap_pose_instances_from_frame(
        args.source_dir,
        start_frame=int(args.start_frame),
        end_frame=args.end_frame,
        instance_a=str(args.instance_a),
        instance_b=str(args.instance_b),
        pose_schema=args.pose_schema,
        dry_run=bool(args.dry_run),
    )
    if bool(getattr(args, "json", False)):
        print(json.dumps(res.to_dict(), indent=2))
    else:
        mode = "DRY-RUN" if res.dry_run else "APPLIED"
        print(
            f"[{mode}] Swapped '{res.instance_a}' <-> '{res.instance_b}' from frame {res.start_frame} "
            f"(modified {res.frames_modified}/{res.frames_scanned} frames, "
            f"{res.points_swapped} keypoints + {res.polygons_swapped} polygons)."
        )
    return 0


def _cmd_pose_kinematics(args: argparse.Namespace) -> int:
    from annolid.postprocessing.pose_kinematics import (
        analyze_pose_kinematics,
        format_pose_kinematics_table,
        write_pose_kinematics_bundle,
    )

    report = analyze_pose_kinematics(
        args.source,
        source_format=str(args.source_format or "auto"),
        pose_schema=args.pose_schema,
        fps=float(args.fps),
        px_per_cm=args.px_per_cm,
        calibration=args.calibration,
        min_confidence=args.min_confidence,
        close_contact_threshold_px=float(args.close_contact_px),
    )
    artifacts: dict[str, str] = {}
    if args.output_dir:
        artifacts = write_pose_kinematics_bundle(report, args.output_dir)

    if bool(getattr(args, "json", False)):
        payload = report.to_dict()
        if artifacts:
            payload["artifacts"] = artifacts
        print(json.dumps(payload, indent=2))
    else:
        print(format_pose_kinematics_table(report))
        if artifacts:
            print(f"\nKinematics bundle written to: {args.output_dir}")
    return 0


def _cmd_render_pose_video(args: argparse.Namespace) -> int:
    from annolid.postprocessing.pose_video_renderer import (
        PoseVideoRenderConfig,
        render_pose_video,
    )

    cfg = PoseVideoRenderConfig(
        color_mode=str(args.color_mode or "instance"),
        min_confidence=args.min_confidence,
        thickness=int(args.thickness),
        point_radius=int(args.point_radius),
        trail_length=int(args.trail_length),
        trail_node=str(getattr(args, "trail_node", "all") or "all"),
        trail_alpha=float(getattr(args, "trail_alpha", 0.75)),
        trail_alpha_fade=not bool(getattr(args, "no_trail_fade", False)),
        trail_width=getattr(args, "trail_width", None),
        draw_labels=bool(args.draw_labels),
        draw_instance_names=not bool(args.no_instance_names),
        draw_frame_index=not bool(args.no_frame_index),
        include_unlabeled=not bool(getattr(args, "labeled_only", False)),
        max_bone_dist=args.max_bone_dist,
        start_frame=int(args.start_frame),
        end_frame=args.end_frame,
        fps=args.fps,
    )
    res = render_pose_video(
        args.video,
        args.pose_source,
        args.output,
        source_format=str(args.source_format or "auto"),
        pose_schema=args.pose_schema,
        comparison_source=args.comparison,
        config=cfg,
    )
    if bool(getattr(args, "json", False)):
        print(json.dumps(res.to_dict(), indent=2))
    else:
        print(
            f"Rendered {res.frames_rendered} frame(s) ({res.frames_with_pose} with pose, "
            f"mode={res.color_mode}) -> {res.output_video_path}"
        )
    return 0


def _cmd_pose_qc(args: argparse.Namespace) -> int:
    from annolid.postprocessing.pose_label_qc import (
        PoseLabelQCConfig,
        format_pose_label_qc_table,
        run_pose_label_qc,
        write_pose_label_qc_report,
    )

    ordered_chains: list[tuple[str, ...]] = []
    for raw in getattr(args, "chains", None) or []:
        parts = tuple(p.strip() for p in str(raw).split(",") if p.strip())
        if len(parts) >= 3:
            ordered_chains.append(parts)

    cfg = PoseLabelQCConfig(
        user_instances_only=not bool(getattr(args, "include_predicted", False)),
        exclude_occluded_geometry=not bool(getattr(args, "include_occluded", False)),
        detect_lr_flip=not bool(getattr(args, "no_lr_flip", False)),
        detect_chimera=not bool(getattr(args, "no_chimera", False)),
        detect_duplicate_split=not bool(getattr(args, "no_duplicate_split", False)),
        detect_bone_outliers=not bool(getattr(args, "no_bone_outliers", False)),
        detect_pose_extent=not bool(getattr(args, "no_pose_extent", False)),
        detect_chain_order=bool(getattr(args, "chain_order", False) or ordered_chains),
        ordered_chains=tuple(ordered_chains),
        detect_negative_conflicts=not bool(
            getattr(args, "no_negative_conflicts", False)
        ),
    )
    try:
        report = run_pose_label_qc(
            args.source,
            source_format=str(args.source_format or "auto"),
            pose_schema=args.pose_schema,
            config=cfg,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"[annolid-run] {exc}", file=sys.stderr)
        return 2

    artifacts: dict[str, str] = {}
    if args.output_dir:
        artifacts = write_pose_label_qc_report(report, args.output_dir)

    if bool(getattr(args, "json", False)):
        payload = report.to_dict()
        if artifacts:
            payload["artifacts"] = artifacts
        print(json.dumps(payload, indent=2))
    else:
        print(format_pose_label_qc_table(report))
        if artifacts:
            print(f"\nQC report written to: {artifacts.get('json') or args.output_dir}")
    if bool(getattr(args, "strict", False)) and report.flags:
        return 2
    return 0


def _parse_input_size_arg(raw: object) -> Optional[tuple[int, int]]:
    text = str(raw or "256").strip().lower()
    if text in ("auto", ""):
        return None
    if "x" in text:
        parts = text.split("x", 1)
        h = max(64, (int(parts[0]) // 16) * 16)
        w = max(64, (int(parts[1]) // 16) * 16)
        return (h, w)
    sz = max(64, (int(text) // 16) * 16)
    return (sz, sz)


def _cmd_benchmark_pose(args: argparse.Namespace) -> int:
    from annolid.pose.benchmark import (
        RealVideoBenchmarkSpec,
        format_benchmark_markdown,
        run_pose_benchmark,
        run_real_video_benchmark,
    )

    variants = tuple(
        v.strip() for v in str(args.variants or "nano,small").split(",") if v.strip()
    )
    in_size = _parse_input_size_arg(getattr(args, "input_size", "256"))
    video_path = getattr(args, "video", None)
    if video_path:
        vpath = Path(video_path).expanduser().resolve()
        spec = RealVideoBenchmarkSpec(
            name=vpath.stem,
            video_path=str(vpath),
            annotation_source=getattr(args, "annotations", None),
            tracking_csv=getattr(args, "tracking_csv", None),
            input_size=in_size,
            max_samples=int(getattr(args, "max_samples", 480)),
        )
        report = run_real_video_benchmark(
            [spec],
            args.output_dir,
            epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            variants=variants,
            sleap_base_filters=int(getattr(args, "sleap_filters", 24)),
            device=str(args.device or "auto"),
            seed=int(args.seed),
            verbose=not bool(getattr(args, "json", False)),
        )
    else:
        sz_hw = in_size or (256, 256)
        report = run_pose_benchmark(
            args.output_dir,
            preset=str(args.preset or "all"),
            num_frames=int(args.num_frames),
            image_size=sz_hw,
            epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            variants=variants,
            sleap_base_filters=int(getattr(args, "sleap_filters", 24)),
            device=str(args.device or "cpu"),
            seed=int(args.seed),
            verbose=not bool(getattr(args, "json", False)),
        )
    if bool(getattr(args, "json", False)):
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_benchmark_markdown(report))
        print(f"Benchmark artifacts written to: {report.output_dir}")
    return 0
