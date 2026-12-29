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
    "_cmd_benchmark_body_parts",
    "_cmd_benchmark_pose",
    "_cmd_blind",
    "_cmd_body_part_ethogram",
    "_cmd_boris_export",
    "_cmd_boris_import",
    "_cmd_check_timing",
    "_cmd_correct_pose_ids",
    "_cmd_eval_pose",
    "_cmd_export_movement",
    "_cmd_export_nwb",
    "_cmd_filter_pose",
    "_cmd_gap_report",
    "_cmd_glitter2_export",
    "_cmd_keypoint_moseq",
    "_cmd_kinematics",
    "_cmd_pose_kinematics",
    "_cmd_pose_qc",
    "_cmd_quantize_pose",
    "_cmd_render_pose_video",
    "_cmd_repair_tracks",
    "_cmd_segment_body_parts",
    "_cmd_social_hierarchy",
    "_cmd_split_arenas",
    "_cmd_swap_pose",
    "_cmd_time_budget",
    "_cmd_track_qc",
    "_cmd_tracking_stats",
    "_cmd_unified_report",
    "_cmd_verify_bidirectional",
    "_cmd_vlm_keypoint_audit",
    "_cmd_vlm_keypoint_draft",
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
            include_modifiers=bool(getattr(args, "include_modifiers", False)),
            latency_reference=getattr(args, "latency_reference", None),
            latency_targets=getattr(args, "latency_targets", None),
            latency_edge=str(getattr(args, "latency_edge", "start") or "start"),
            latency_max_s=getattr(args, "latency_max", None),
            latency_within_subject=not bool(
                getattr(args, "latency_cross_subject", False)
            ),
            latency_csv=getattr(args, "latency_csv", None),
            schema_path=getattr(args, "schema", None),
            bout_profile=getattr(args, "bout_profile", None),
            bout_name=str(getattr(args, "bout_name", "custom_bout") or "custom_bout"),
            bout_behaviors=getattr(args, "bout_behaviors", None),
            bout_initiation_behaviors=getattr(args, "bout_initiation_behaviors", None),
            bout_gap_seconds=getattr(args, "bout_gap_seconds", None),
            cooccurrence_csv=getattr(args, "cooccurrence_csv", None),
            ethogram_svg=getattr(args, "ethogram_svg", None),
            time_budget_svg=getattr(args, "time_budget_svg", None),
            transitions_dot=getattr(args, "transitions_dot", None),
            transitions_svg=getattr(args, "transitions_svg", None),
            transition_permutations=int(
                getattr(args, "transition_permutations", 0) or 0
            ),
            transitions_sig_csv=getattr(args, "transitions_sig_csv", None),
            xlsx_out=getattr(args, "xlsx_out", None),
            external_data_csvs=getattr(args, "external_data", None),
            external_offset_s=float(getattr(args, "external_offset", 0.0) or 0.0),
            external_data_svg=getattr(args, "external_data_svg", None),
            peth_behavior=getattr(args, "peth_behavior", None),
            peth_align=str(getattr(args, "peth_align", "onset") or "onset"),
            peth_pre_s=float(getattr(args, "peth_pre", 5.0)),
            peth_post_s=float(getattr(args, "peth_post", 10.0)),
            peth_bin_s=float(getattr(args, "peth_bin", 0.1)),
            peth_svg=getattr(args, "peth_svg", None),
            peth_csv=getattr(args, "peth_csv", None),
            peth_permutations=int(getattr(args, "peth_permutations", 200)),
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
            fix_out=getattr(args, "fix_out", None),
            close_unclosed_at=getattr(args, "close_unclosed_at", None),
            shift_seconds=getattr(args, "shift_seconds", None),
            find_field=getattr(args, "find_field", None),
            find_value=getattr(args, "find_value", None),
            replace_value=getattr(args, "replace_value", None),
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
            include_modifiers=bool(getattr(args, "include_modifiers", False)),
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

    raw_two_way = getattr(args, "two_way", None)
    two_way_tuple: Optional[tuple[str, str]] = None
    if raw_two_way:
        parts = [p.strip() for p in str(raw_two_way).split(",") if p.strip()]
        if len(parts) == 2:
            two_way_tuple = (parts[0], parts[1])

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
            transition_permutations=int(
                getattr(args, "transition_permutations", 0) or 0
            ),
            transitions_sig_csv=getattr(args, "transitions_sig_csv", None),
            synthetic_csv=getattr(args, "synthetic_csv", None),
            html_report=getattr(args, "html_report", None),
            markdown_report=getattr(args, "markdown_report", None),
            group_bars_svg=getattr(args, "group_bars_svg", None),
            xlsx_out=getattr(args, "xlsx_out", None),
            repeated_measures_column=getattr(args, "repeated_measures", None),
            two_way_factors=two_way_tuple,
            stats_metric=str(
                getattr(args, "stats_metric", "total_duration_s") or "total_duration_s"
            ),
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
    bin_csv = getattr(args, "binary_table_csv", None)
    seq_out = getattr(args, "sequences_out", None)
    tg_out = getattr(args, "textgrid_out", None)
    srt_out = getattr(args, "srt_out", None)
    sdis_out = getattr(args, "sdis_out", None)
    syn_csv = getattr(args, "synthetic_budget_csv", None)
    if out_arg:
        if fmt == "tabular-csv":
            tab_csv = tab_csv or out_arg
            out_boris = None
        elif fmt == "aggregated-csv":
            agg_csv = agg_csv or out_arg
            out_boris = None
        elif fmt == "binary-table":
            bin_csv = bin_csv or out_arg
            out_boris = None
        elif fmt == "sequences":
            seq_out = seq_out or out_arg
            out_boris = None
        elif fmt == "textgrid":
            tg_out = tg_out or out_arg
            out_boris = None
        elif fmt == "srt":
            srt_out = srt_out or out_arg
            out_boris = None
        elif fmt == "sdis":
            sdis_out = sdis_out or out_arg
            out_boris = None
        elif fmt == "synthetic-budget":
            syn_csv = syn_csv or out_arg
            out_boris = None

    return int(
        run_boris_export_cli(
            schema_path=getattr(args, "schema", None),
            events_csvs=list(getattr(args, "events_csvs", None) or ()),
            output_boris=out_boris,
            tabular_csv=tab_csv,
            aggregated_csv=agg_csv,
            binary_table_csv=bin_csv,
            binary_bin_size=float(getattr(args, "binary_bin_size", 1.0) or 1.0),
            sequences_out=seq_out,
            textgrid_out=tg_out,
            srt_out=srt_out,
            srt_point_duration=float(getattr(args, "srt_point_duration", 1.0) or 1.0),
            sdis_out=sdis_out,
            synthetic_budget_csv=syn_csv,
            synthetic_bin_size=getattr(args, "synthetic_bin_size", None),
            include_modifiers=bool(getattr(args, "include_modifiers", False)),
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
            timestamps_csv=getattr(args, "timestamps_csv", None),
            smooth_window=int(getattr(args, "smooth_window", 5)),
            freeze_speed_threshold=getattr(args, "freeze_speed_threshold", None),
            min_freeze_duration_s=float(getattr(args, "min_freeze_duration", 0.5)),
            close_contact_distance_px=float(getattr(args, "close_contact_px", 80.0)),
            output_dir=getattr(args, "output_dir", None),
            out_json=getattr(args, "out_json", None),
            events_csv=getattr(args, "events_csv", None),
            epochs=getattr(args, "epochs", None),
            video_path=getattr(args, "video_path", None),
            zone_file=getattr(args, "zone_file", None),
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
            min_body_overlap_fraction=getattr(args, "min_body_overlap", None),
            latency_reference_frame=getattr(args, "latency_reference_frame", None),
            output_dir=getattr(args, "output_dir", None),
            out_json=getattr(args, "out_json", None),
            events_csv=getattr(args, "events_csv", None),
            epochs=getattr(args, "epochs", None),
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

    raw_excl = getattr(args, "exclude_behaviors", None)
    excl_list = (
        [x.strip() for x in str(raw_excl).split(",") if x.strip()] if raw_excl else None
    )
    raw_lat_ref = getattr(args, "latency_reference", None)
    lat_refs = (
        [x.strip() for x in str(raw_lat_ref).split(",") if x.strip()]
        if raw_lat_ref
        else None
    )
    raw_lat_tgt = getattr(args, "latency_targets", None)
    lat_tgts = (
        [x.strip() for x in str(raw_lat_tgt).split(",") if x.strip()]
        if raw_lat_tgt
        else None
    )
    return int(
        run_unified_report_cli(
            source_path=args.source_path,
            output_dir=getattr(args, "output_dir", None),
            events_csv=getattr(args, "events_csv", None),
            zone_file=getattr(args, "zone_file", None),
            calibration_path=getattr(args, "calibration", None),
            timestamps_csv=getattr(args, "timestamps_csv", None),
            blinding_manifest=getattr(args, "blinding_manifest", None),
            schema_path=getattr(args, "schema", None),
            pose_schema_path=getattr(args, "pose_schema", None),
            fps=getattr(args, "fps", None),
            px_per_cm=getattr(args, "px_per_cm", None),
            title=getattr(args, "title", None),
            include_plots=not bool(getattr(args, "no_plots", False)),
            exclude_behaviors=excl_list,
            include_modifiers=bool(getattr(args, "include_modifiers", False)),
            behavior_bin_size=getattr(args, "behavior_bin_size", None),
            latency_references=lat_refs,
            latency_targets=lat_tgts,
            transition_permutations=int(getattr(args, "transition_permutations", 200)),
            interactions_csv=getattr(args, "interactions_csv", None),
            rankings_csv=getattr(args, "rankings_csv", None),
            cohort_manifest=getattr(args, "cohort_manifest", None),
            export_xlsx=bool(getattr(args, "xlsx", False)),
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
            atlas_granularity=str(
                getattr(args, "atlas_granularity", "semantic") or "semantic"
            ),
            atlas_tail_mode=str(getattr(args, "atlas_tail_mode", "auto") or "auto"),
            morph_net_checkpoint=getattr(args, "morph_checkpoint", None),
            emit_estimated_keypoints=bool(getattr(args, "emit_keypoints", False)),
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


def _cmd_register_mouse_parts(args: argparse.Namespace) -> int:
    from annolid.services.mouse_body_part_registration import (
        run_register_mouse_parts_cli,
    )

    return int(
        run_register_mouse_parts_cli(
            video_path=args.video_path,
            annotation_dir=getattr(args, "annotation_dir", None),
            method=str(getattr(args, "method", "atlas_3d_syn") or "atlas_3d_syn"),
            camera_view=str(getattr(args, "camera_view", "auto") or "auto"),
            granularity=str(getattr(args, "granularity", "semantic") or "semantic"),
            tail_mode=str(getattr(args, "tail_mode", "auto") or "auto"),
            polarity_override=str(getattr(args, "polarity", "auto") or "auto"),
            work_size=int(getattr(args, "work_size", 96)),
            syn_iters_coarse=int(getattr(args, "syn_iters_coarse", 18)),
            syn_iters_fine=int(getattr(args, "syn_iters_fine", 12)),
            syn_grad_sigma=float(getattr(args, "syn_sigma", 2.6)),
            morph_checkpoint=getattr(args, "morph_checkpoint", None),
            morph_preset=str(getattr(args, "morph_preset", "micro") or "micro"),
            auto_bootstrap=not bool(getattr(args, "no_auto_bootstrap", False)),
            emit_keypoints=bool(getattr(args, "emit_keypoints", False)),
            qualify_labels=bool(getattr(args, "qualify_labels", False)),
            persist_json=bool(getattr(args, "persist_json", False)),
            device=getattr(args, "device", None),
            start_frame=int(getattr(args, "start_frame", 0)),
            end_frame=getattr(args, "end_frame", None),
            step=int(getattr(args, "step", 1)),
            export_csv=bool(getattr(args, "export_csv", False)),
            export_ethogram=bool(getattr(args, "export_ethogram", False)),
            json_stdout=bool(getattr(args, "json", False)),
            out_json=getattr(args, "out", None),
        )
    )


def _cmd_train_mouse_part_net(args: argparse.Namespace) -> int:
    from annolid.services.mouse_body_part_registration import (
        run_train_mouse_part_net_cli,
    )

    return int(
        run_train_mouse_part_net_cli(
            preset=str(getattr(args, "preset", "balanced") or "balanced"),
            granularity=str(getattr(args, "granularity", "semantic") or "semantic"),
            camera_view=str(getattr(args, "camera_view", "top") or "top"),
            no_rgb=bool(getattr(args, "no_rgb", False)),
            num_train_samples=int(getattr(args, "train_samples", 320)),
            num_val_samples=int(getattr(args, "val_samples", 64)),
            epochs=int(getattr(args, "epochs", 18)),
            batch_size=int(getattr(args, "batch_size", 16)),
            learning_rate=float(getattr(args, "lr", 2.5e-3)),
            device=getattr(args, "device", None),
            seed=int(getattr(args, "seed", 42)),
            adapt_video=getattr(args, "adapt_video", None),
            adapt_annotations=getattr(args, "adapt_annotations", None),
            max_adapt_crops=int(getattr(args, "max_adapt_crops", 40)),
            output_checkpoint=getattr(args, "output_checkpoint", None),
            export_onnx=getattr(args, "export_onnx", None),
            json_stdout=bool(getattr(args, "json", False)),
            out_json=getattr(args, "out_json", None),
        )
    )


def _cmd_benchmark_body_parts(args: argparse.Namespace) -> int:
    from annolid.services.mouse_body_part_registration import (
        run_benchmark_body_parts_cli,
    )

    raw_budgets = getattr(args, "budgets", None)
    parsed_budgets: Optional[tuple[int, ...]] = None
    if raw_budgets:
        parsed_budgets = tuple(
            int(tok.strip()) for tok in str(raw_budgets).split(",") if tok.strip()
        )
    return int(
        run_benchmark_body_parts_cli(
            threejs_dir=getattr(args, "threejs_dir", None),
            train_dataset_dir=getattr(args, "train_dataset_dir", None),
            output_dir=str(
                getattr(args, "output_dir", "output/mouse_3d_body_part_paper_benchmark")
                or "output/mouse_3d_body_part_paper_benchmark"
            ),
            device=str(getattr(args, "device", "cpu") or "cpu"),
            seed=int(getattr(args, "seed", 42)),
            quick=bool(getattr(args, "quick", False)),
            budgets=parsed_budgets,
            no_figures=bool(getattr(args, "no_figures", False)),
            json_stdout=bool(getattr(args, "json", False)),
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


def _cmd_correct_pose_ids(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.track_analytics import (
            run_cutie_pose_id_correction_cli as runner,
        )

    return int(
        runner(
            mask_source=args.mask_source,
            pose_source=getattr(args, "pose_source", None),
            pose_format=str(getattr(args, "pose_format", "auto") or "auto"),
            pose_schema=getattr(args, "pose_schema", None),
            output_path=getattr(args, "output_path", None),
            output_format=str(getattr(args, "output_format", "auto") or "auto"),
            video_path=getattr(args, "video", None),
            decisions_path=getattr(args, "decisions", None),
            apply_changes=bool(getattr(args, "apply", False)),
            start_frame=getattr(args, "start_frame", None),
            end_frame=getattr(args, "end_frame", None),
            min_containment=float(getattr(args, "min_containment", 0.50)),
            min_margin=float(getattr(args, "min_margin", 0.25)),
            max_boundary_dist=float(getattr(args, "max_boundary_dist", 40.0)),
            mask_overlap_iou=float(getattr(args, "mask_overlap_iou", 0.20)),
            chimera_fraction=float(getattr(args, "chimera_fraction", 0.25)),
            chimera_min_keypoints=int(getattr(args, "chimera_min_keypoints", 2)),
            auto_rescue_chimeras=bool(getattr(args, "auto_rescue_chimeras", False)),
            stabilize_flicker=not bool(getattr(args, "no_stabilize_flicker", False)),
            flicker_max_frames=int(getattr(args, "flicker_max_frames", 2)),
            check_cutie_health=not bool(getattr(args, "no_cutie_health", False)),
            max_mask_area_ratio=float(getattr(args, "max_mask_area_ratio", 2.5)),
            exclude_occluded=not bool(getattr(args, "include_occluded", False)),
            span_merge_gap=int(getattr(args, "span_gap", 3)),
            naming_style=str(getattr(args, "naming_style", "preserve") or "preserve"),
            flag_missing_pose=bool(getattr(args, "flag_missing_pose", False)),
            report_out=getattr(args, "report_out", None),
            review_csv=getattr(args, "review_csv", None),
            strict=bool(getattr(args, "strict", False)),
            json_stdout=bool(getattr(args, "json", False)),
        )
    )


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


def _collect_calibration_rgbs(source: Path, *, max_samples: int = 32) -> list[Any]:
    """Read up to ``max_samples`` RGB calibration frames from a video, image folder, or image."""
    import cv2

    max_n = max(1, int(max_samples))
    imgs: list[Any] = []
    video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg"}
    img_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

    if source.is_file() and source.suffix.lower() in video_exts:
        cap = cv2.VideoCapture(str(source))
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            step = max(1, total // max_n) if total > max_n else 1
            idx = 0
            while len(imgs) < max_n:
                ret, bgr = cap.read()
                if not ret or bgr is None:
                    break
                if idx % step == 0:
                    imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                idx += 1
        finally:
            cap.release()
    elif source.is_file() and source.suffix.lower() in img_exts:
        bgr = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if bgr is not None:
            imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    elif source.is_dir():
        candidates = sorted(
            p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in img_exts
        )
        step = max(1, len(candidates) // max_n) if len(candidates) > max_n else 1
        for p in candidates[::step][:max_n]:
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is not None:
                imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return imgs


def _cmd_quantize_pose(args: argparse.Namespace) -> int:
    """Quantize a FastPose checkpoint (.pt) or ONNX model (.onnx) via PTQ, CLE, or STE QAT."""
    from annolid.pose.export import (
        export_fastpose_onnx,
        quantize_fastpose_onnx_int8,
    )

    weights = Path(str(args.weights)).expanduser().resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"FastPose weights not found: {weights}")

    qat_epochs = int(getattr(args, "qat_epochs", 0) or 0)
    max_calib = int(getattr(args, "max_calibration_samples", 32) or 32)
    calib_method = str(getattr(args, "calibration_method", "minmax") or "minmax")
    calib_pct = float(getattr(args, "calibration_percentile", 99.9) or 99.9)
    excl_sens = bool(getattr(args, "exclude_sensitive_ops", False))
    excl_heads = bool(getattr(args, "exclude_heads_only", False))
    quantize_heads = bool(getattr(args, "quantize_heads", False))
    preprocess_graph = not bool(getattr(args, "no_preprocess_graph", False))
    act_bits = int(getattr(args, "activation_bits", 8) or 8)
    per_channel = not bool(getattr(args, "per_tensor", False))

    if qat_epochs > 0:
        if weights.suffix.lower() == ".onnx":
            raise ValueError(
                "QAT fine-tuning (--qat-epochs > 0) requires a PyTorch FastPose checkpoint (.pt)."
            )
        if not getattr(args, "data", None):
            raise ValueError(
                "QAT fine-tuning (--qat-epochs > 0) requires --data pointing to a labeled pose dataset."
            )
        from annolid.pose.dataset import load_pose_samples, split_pose_samples
        from annolid.pose.qat import FastPoseQATConfig, finetune_fastpose_qat

        all_samples, _schema = load_pose_samples(
            Path(str(args.data)).expanduser().resolve(),
            pose_schema=getattr(args, "pose_schema", None),
        )
        if not all_samples:
            raise ValueError(f"No valid pose samples found in: {args.data}")
        tr_samples, va_samples = split_pose_samples(
            all_samples, val_fraction=0.2, seed=int(args.seed)
        )
        out_dir = (
            Path(str(args.output)).expanduser().resolve()
            if getattr(args, "output", None)
            else weights.parent / f"{weights.stem}_qat"
        )
        if out_dir.suffix.lower() == ".onnx":
            out_dir = out_dir.parent
        calib_rgbs = (
            _collect_calibration_rgbs(
                Path(str(args.calib_data)).expanduser().resolve(),
                max_samples=max_calib,
            )
            if getattr(args, "calib_data", None)
            else None
        )
        qres = finetune_fastpose_qat(
            weights,
            out_dir,
            train_samples=tr_samples,
            val_samples=va_samples,
            calibration_images_rgb=calib_rgbs,
            config=FastPoseQATConfig(
                epochs=qat_epochs,
                batch_size=int(getattr(args, "batch_size", 8) or 8),
                lr=float(getattr(args, "lr", 6.0e-4) or 6.0e-4),
                device=str(getattr(args, "device", "auto") or "auto"),
                seed=int(getattr(args, "seed", 42) or 42),
                apply_cle=not bool(getattr(args, "no_cle", False)),
                exclude_heads_only_onnx=(True if excl_heads else (not quantize_heads)),
                calibration_method=calib_method,
                calibration_percentile=calib_pct,
                max_calibration_samples=max_calib,
            ),
        )
        summary: dict[str, Any] = {"mode": "cle_qat", **qres.to_dict()}
        if bool(getattr(args, "json", False)):
            print(json.dumps(summary, indent=2))
        else:
            print(
                f"FastPose QAT ({qat_epochs} ep) complete: fused max act "
                f"{qres.max_hidden_act_before:.2f} -> {qres.max_hidden_act_after:.2f} | "
                f"A8W8 ONNX -> {qres.int8_a8w8_onnx_path}"
            )
        return 0

    # Static PTQ (with optional zero-epoch Analytical CLE when input is .pt).
    calib_src_raw = getattr(args, "calib_data", None) or getattr(args, "data", None)
    if not calib_src_raw:
        raise ValueError(
            "Static INT8 quantization requires --calib-data (video, image folder, or image) or --data."
        )
    calib_rgbs = _collect_calibration_rgbs(
        Path(str(calib_src_raw)).expanduser().resolve(), max_samples=max_calib
    )
    if not calib_rgbs:
        raise ValueError(f"No readable calibration images found in: {calib_src_raw}")

    src_onnx = weights
    cle_stats: Optional[dict[str, Any]] = None
    if weights.suffix.lower() != ".onnx":
        export_dir = (
            Path(str(args.output)).expanduser().resolve().parent
            if getattr(args, "output", None)
            else weights.parent
        )
        export_dir.mkdir(parents=True, exist_ok=True)
        if bool(getattr(args, "cle", False)):
            import numpy as np
            import torch

            from annolid.pose.dataset import (
                letterbox_image_and_keypoints,
                normalize_rgb_to_chw,
            )
            from annolid.pose.model import FastPoseConfig, FastPoseNet
            from annolid.pose.qat import apply_cross_layer_equalization
            from annolid.pose.trainer import _atomic_torch_save
            from annolid.utils.safe_torch_load import safe_torch_load

            payload = safe_torch_load(weights, map_location="cpu")
            mcfg = FastPoseConfig.from_dict(payload["config"])
            model = FastPoseNet(mcfg).eval()
            model.load_state_dict(payload["model_state"])
            empty_kps = np.zeros((0, mcfg.num_keypoints, 3), dtype=np.float32)
            xs = [
                normalize_rgb_to_chw(
                    letterbox_image_and_keypoints(img, empty_kps, mcfg.input_size)[0],
                    preprocess_mode=mcfg.preprocess_mode,
                )
                for img in calib_rgbs[:16]
            ]
            cle_stats = apply_cross_layer_equalization(
                model, torch.from_numpy(np.stack(xs, axis=0))
            )
            cle_ckpt = export_dir / f"{weights.stem}_cle.pt"
            _atomic_torch_save({**payload, "model_state": model.state_dict()}, cle_ckpt)
            src_onnx = export_fastpose_onnx(
                cle_ckpt, export_dir / f"{weights.stem}_cle.onnx"
            )
        else:
            src_onnx = export_fastpose_onnx(
                weights, export_dir / f"{weights.stem}.onnx"
            )

    out_onnx = (
        Path(str(args.output)).expanduser().resolve()
        if getattr(args, "output", None)
        else src_onnx.with_name(f"{src_onnx.stem}_int8.onnx")
    )
    if out_onnx.is_dir():
        out_onnx = out_onnx / f"{src_onnx.stem}_int8.onnx"
    q_path = quantize_fastpose_onnx_int8(
        src_onnx,
        out_onnx,
        calibration_images_rgb=calib_rgbs,
        max_calibration_samples=max_calib,
        exclude_sensitive_ops=excl_sens,
        exclude_heads_only=excl_heads,
        per_channel=per_channel,
        activation_bits=act_bits,
        calibration_method=calib_method,
        calibration_percentile=calib_pct,
        preprocess_graph=preprocess_graph,
    )
    summary = {
        "mode": "cle_ptq" if cle_stats is not None else "ptq",
        "source_onnx": str(src_onnx),
        "quantized_onnx": str(q_path),
        "size_mb": round(q_path.stat().st_size / (1024.0 * 1024.0), 3),
        "activation_bits": act_bits,
        "per_channel": per_channel,
        "calibration_method": calib_method,
        "cle_stats": cle_stats,
    }
    if bool(getattr(args, "json", False)):
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"FastPose ONNX quantized (A{act_bits}W8, {calib_method}, "
            f"{summary['size_mb']:.2f} MB) -> {q_path}"
        )
    return 0


def _cmd_check_timing(args: argparse.Namespace) -> int:
    from annolid.core.media.timing import (
        VideoTimingError,
        convert_video_to_cfr,
        inspect_video_timing,
    )

    try:
        report = inspect_video_timing(
            args.video_path,
            max_packets=int(getattr(args, "max_packets", 3000) or 3000),
            probe_decode=bool(getattr(args, "probe_decode", False)),
            decode_max_frames=int(getattr(args, "decode_max_frames", 300) or 300),
        )
        converted_path: Optional[str] = None
        to_cfr = getattr(args, "to_cfr", None)
        if to_cfr:
            dst = convert_video_to_cfr(
                args.video_path,
                to_cfr,
                target_fps=getattr(args, "target_fps", None),
            )
            converted_path = str(dst)
    except (FileNotFoundError, RuntimeError, VideoTimingError, OSError) as exc:
        print(f"[annolid-run] {exc}", file=sys.stderr)
        return 2

    payload = report.to_dict()
    if converted_path is not None:
        payload["cfr_output_path"] = converted_path
    decode_ok = True
    if report.decode_preflight is not None:
        decode_ok = bool(report.decode_preflight.get("ok", True))
    if bool(getattr(args, "json", False)):
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        status = (
            "VFR / TIMING WARNING"
            if report.is_vfr
            else ("DECODE WARNING" if not decode_ok else "OK (CFR)")
        )
        print(f"Timing Check [{status}]: {report.video_path}")
        print(
            f"  Nominal FPS: {report.nominal_fps} | Avg FPS: {report.average_fps} | "
            f"Effective FPS: {report.effective_fps} | Gaps: {len(report.dropped_frame_gaps)}"
        )
        if report.decode_preflight is not None:
            dp = report.decode_preflight
            print(
                f"  Decode Preflight: probed={dp['frames_probed']} failed={dp['failed_reads']} "
                f"seek_ok={dp['random_seek_ok']}"
            )
        for w in report.warnings:
            print(f"  Warning: {w}")
        print(f"  Recommendation: {report.recommendation}")
        if converted_path:
            print(f"  Converted CFR video: {converted_path}")
    if bool(getattr(args, "strict", False)) and (report.is_vfr or not decode_ok):
        return 2
    return 0


def _cmd_blind(args: argparse.Namespace) -> int:
    from annolid.services.blinding import (
        BlindingError,
        create_blinding_session,
        summarize_blinding_status,
        unblind_to_cohort_metadata_csv,
    )

    action = str(getattr(args, "blind_action", "") or "").strip().lower()
    try:
        if action == "create":
            bundle = create_blinding_session(
                list(args.media_paths),
                output_dir=args.output_dir,
                metadata_csv=getattr(args, "metadata_csv", None),
                seed=getattr(args, "seed", None),
                prefix=str(getattr(args, "prefix", "blind") or "blind"),
                key_path=getattr(args, "key_out", None),
                study_name=str(getattr(args, "study_name", "") or ""),
            )
            if bool(getattr(args, "json", False)):
                print(json.dumps(bundle.to_dict(), indent=2, ensure_ascii=False))
            else:
                print(
                    f"Created zero-copy blinded study ({bundle.session_count} sessions, seed={bundle.seed})"
                )
                print(f"  Manifest (annotator): {bundle.manifest_path}")
                print(f"  Key (PI private):     {bundle.key_path}")
            return 0

        if action == "status":
            summary = summarize_blinding_status(args.manifest_path)
            if bool(getattr(args, "json", False)):
                print(json.dumps(summary, indent=2, ensure_ascii=False))
            else:
                counts = summary["status_counts"]
                print(
                    f"Blinded Study '{summary['study_name']}': {summary['total_sessions']} session(s) "
                    f"(completed={counts.get('completed', 0)}, in_progress={counts.get('in_progress', 0)}, "
                    f"pending={counts.get('pending', 0)}, audit_events={summary['audit_events']})"
                )
            return 0

        if action == "unblind":
            dst = unblind_to_cohort_metadata_csv(
                args.key_path, output_csv=args.output_csv
            )
            if bool(getattr(args, "json", False)):
                print(json.dumps({"unblinded_metadata_csv": str(dst)}, indent=2))
            else:
                print(f"Exported unblinded cohort metadata CSV: {dst}")
            return 0

        print(
            "[annolid-run] blind expects subcommand: create, status, or unblind.",
            file=sys.stderr,
        )
        return 2
    except (BlindingError, FileNotFoundError, KeyError, OSError) as exc:
        print(f"[annolid-run] {exc}", file=sys.stderr)
        return 2


def _cmd_verify_bidirectional(args: argparse.Namespace) -> int:
    from annolid.postprocessing.bidirectional_verification import (
        BidirectionalVerificationError,
        compare_bidirectional_tracks,
        format_bidirectional_summary,
    )

    try:
        result = compare_bidirectional_tracks(
            args.forward_dir,
            args.backward_dir,
            iou_threshold=float(getattr(args, "iou_threshold", 0.5)),
            merge_gap_frames=int(getattr(args, "merge_gap_frames", 2)),
            start_frame=getattr(args, "start_frame", None),
            end_frame=getattr(args, "end_frame", None),
            merged_output_dir=getattr(args, "merged_out", None),
            report_path=getattr(args, "out", None),
        )
    except (
        BidirectionalVerificationError,
        FileNotFoundError,
        ValueError,
        OSError,
    ) as exc:
        print(f"[annolid-run] {exc}", file=sys.stderr)
        return 2

    if bool(getattr(args, "json", False)):
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(format_bidirectional_summary(result))
    return 0


def _cmd_social_hierarchy(args: argparse.Namespace) -> int:
    from annolid.behavior.social_hierarchy import (
        SocialHierarchyError,
        analyze_multi_assay_hierarchy_stability,
        analyze_social_hierarchy,
        extract_directed_social_interactions_from_tracking,
        load_assay_rankings_csv,
        load_interactions_csv,
        render_rank_stability_heatmap_svg,
        write_social_hierarchy_report,
    )
    from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

    inter_csv = getattr(args, "interactions_csv", None)
    stab_csv = getattr(args, "stability_csv", None)
    if not inter_csv and not stab_csv:
        print(
            "[annolid-run] Provide interactions_csv and/or --stability-csv.",
            file=sys.stderr,
        )
        return 2

    raw_beh = getattr(args, "behaviors", None)
    beh_list = (
        [b.strip() for b in str(raw_beh).split(",") if b.strip()] if raw_beh else None
    )
    payload: dict[str, object] = {}
    artifacts: dict[str, str] = {}
    report = None
    stab_report = None
    out_dir = getattr(args, "output_dir", None)
    try:
        if inter_csv:
            if bool(getattr(args, "from_tracking", False)):
                interactions = extract_directed_social_interactions_from_tracking(
                    inter_csv,
                    fps=float(getattr(args, "fps", 30.0)),
                    px_per_cm=getattr(args, "px_per_cm", None),
                )
                if beh_list:
                    bset = {b.lower() for b in beh_list}
                    interactions = [
                        ev for ev in interactions if ev.behavior.lower() in bset
                    ]
            else:
                interactions = load_interactions_csv(inter_csv, behaviors=beh_list)
            report = analyze_social_hierarchy(
                interactions,
                initial_elo=float(getattr(args, "initial_elo", 1000.0)),
                k_factor=float(getattr(args, "k_factor", 100.0)),
            )
            payload.update(report.to_dict())
            if out_dir:
                artifacts.update(write_social_hierarchy_report(report, out_dir))

        if stab_csv:
            rankings = load_assay_rankings_csv(stab_csv)
            stab_report = analyze_multi_assay_hierarchy_stability(
                rankings,
                higher_is_more_dominant=bool(
                    getattr(args, "higher_is_more_dominant", False)
                ),
            )
            if report is not None:
                payload["multi_assay_stability"] = stab_report.to_dict()
            else:
                payload.update(stab_report.to_dict())
            if out_dir:
                out_path = Path(out_dir).expanduser().resolve()
                out_path.mkdir(parents=True, exist_ok=True)
                stab_json = out_path / "social_hierarchy_stability.json"
                stab_svg = out_path / "social_hierarchy_stability_heatmap.svg"
                atomic_write_json(stab_json, stab_report.to_dict())
                atomic_write_text(
                    stab_svg,
                    render_rank_stability_heatmap_svg(stab_report),
                    encoding="utf-8",
                )
                artifacts["stability_json"] = str(stab_json)
                artifacts["stability_heatmap_svg"] = str(stab_svg)
    except (SocialHierarchyError, FileNotFoundError, ValueError, OSError) as exc:
        print(f"[annolid-run] {exc}", file=sys.stderr)
        return 2

    if artifacts:
        payload["artifacts"] = artifacts
    if bool(getattr(args, "json", False)):
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        if report is not None:
            t_tri_str = (
                f", t_tri={report.triangle_transitivity:.3f}"
                if report.triangle_transitivity is not None
                else ""
            )
            print(
                f"Social Hierarchy ({report.interaction_count} interactions, {len(report.subjects)} subjects): "
                f"Landau h'={report.landau_h_prime:.3f}, steepness={report.steepness:.3f}"
                f"{t_tri_str}, Elo stability={report.elo_stability:.3f}, reciprocity={report.reciprocity:.3f}"
            )
            for row in report.individuals:
                print(
                    f"  #{row.rank} {row.subject}: NormDS={row.norm_davids_score:.3f}, "
                    f"Elo={row.elo_rating:.1f}, W/L={row.wins}/{row.losses}"
                )
        if stab_report is not None:
            print(
                f"Multi-Assay Rank Stability ({len(stab_report.assays)} assays, {len(stab_report.subjects)} subjects): "
                f"Kendall W={stab_report.kendall_w:.3f} (p={stab_report.kendall_w_p:.4g}), "
                f"mean pairwise consistency={stab_report.mean_pairwise_consistency_pct:.1f}%, "
                f"rank flips={stab_report.total_rank_flips}"
            )
    return 0


def _cmd_split_arenas(args: argparse.Namespace) -> int:
    from annolid.postprocessing.multi_arena import (
        MultiArenaError,
        grid_arena_rois,
        load_arena_rois_from_zone_json,
        split_labelme_dir_by_arenas,
        split_tracking_csv_by_arenas,
    )

    src = Path(args.source_path).expanduser().resolve()
    try:
        if getattr(args, "zones_json", None):
            arenas = load_arena_rois_from_zone_json(args.zones_json)
        elif getattr(args, "grid", None):
            parts = str(args.grid).lower().split("x")
            if len(parts) != 2:
                raise MultiArenaError("--grid must have format ROWSxCOLS (e.g. 2x2).")
            arenas = grid_arena_rois(
                int(args.image_width),
                int(args.image_height),
                rows=int(parts[0]),
                cols=int(parts[1]),
            )
        else:
            raise MultiArenaError("Provide either --zones-json or --grid ROWSxCOLS.")

        rezero = not bool(getattr(args, "keep_global_coords", False))
        if src.is_dir():
            result = split_labelme_dir_by_arenas(
                src, arenas, args.output_dir, rezero_origin=rezero
            )
        else:
            result = split_tracking_csv_by_arenas(
                src, arenas, args.output_dir, rezero_origin=rezero
            )
    except (MultiArenaError, FileNotFoundError, ValueError, OSError) as exc:
        print(f"[annolid-run] {exc}", file=sys.stderr)
        return 2

    if bool(getattr(args, "json", False)):
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(
            f"Split {src.name} into {len(result.arena_outputs)} arena(s) at {result.output_dir} "
            f"(unassigned={result.unassigned_count})"
        )
    return 0


def _cmd_export_movement(args: argparse.Namespace) -> int:
    from annolid.annotation.pose_interop import read_pose_dataset
    from annolid.annotation.pose_interop.nwb_movement import (
        MovementNWBExportError,
        export_pose_to_movement,
    )

    try:
        ds = read_pose_dataset(
            args.source_path,
            shape_mode=str(getattr(args, "shape_mode", "auto") or "auto"),
        )
        out = export_pose_to_movement(
            ds,
            args.output,
            fps=float(getattr(args, "fps", 30.0) or 30.0),
            px_per_cm=getattr(args, "px_per_cm", None),
            calibration=getattr(args, "calibration", None),
            timestamps=getattr(args, "timestamps_csv", None),
            fill_missing_frames=bool(getattr(args, "fill_missing_frames", False)),
        )
    except (
        MovementNWBExportError,
        ImportError,
        FileNotFoundError,
        ValueError,
        OSError,
    ) as exc:
        print(f"[annolid-run] {exc}", file=sys.stderr)
        return 2

    if bool(getattr(args, "json", False)):
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        print(
            f"Exported movement dataset ({out['format']}, shape={out['shape']}): {out['output_path']}"
        )
    return 0


def _cmd_export_nwb(args: argparse.Namespace) -> int:
    from annolid.annotation.pose_interop import read_pose_dataset
    from annolid.annotation.pose_interop.nwb_movement import (
        MovementNWBExportError,
        export_pose_to_nwb,
    )

    try:
        ds = read_pose_dataset(
            args.source_path,
            shape_mode=str(getattr(args, "shape_mode", "auto") or "auto"),
        )
        out = export_pose_to_nwb(
            ds,
            args.output,
            session_description=str(
                getattr(args, "description", "Annolid behavioral tracking session")
                or "Annolid behavioral tracking session"
            ),
            fps=float(getattr(args, "fps", 30.0) or 30.0),
            px_per_cm=getattr(args, "px_per_cm", None),
            calibration=getattr(args, "calibration", None),
            timestamps=getattr(args, "timestamps_csv", None),
            behavior_events_csv=getattr(args, "events_csv", None),
        )
    except (
        MovementNWBExportError,
        ImportError,
        FileNotFoundError,
        ValueError,
        OSError,
    ) as exc:
        print(f"[annolid-run] {exc}", file=sys.stderr)
        return 2

    if bool(getattr(args, "json", False)):
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        print(f"Exported NWB (ndx-pose) archive: {out['output_path']}")
    return 0


def _cmd_study(args: argparse.Namespace) -> int:
    from annolid.services.study_manager import (
        discover_study_sessions,
        filter_study_sessions,
        load_study_manifest,
        refresh_study_status,
        save_study_manifest,
    )

    action = str(getattr(args, "study_action", "") or "").strip().lower()
    try:
        if action == "init":
            arenas = (
                [a.strip() for a in str(args.arenas).split(",") if a.strip()]
                if getattr(args, "arenas", None)
                else None
            )
            manifest = discover_study_sessions(
                args.root_dir,
                study_name=getattr(args, "study_name", None),
                workspace_profile=str(
                    getattr(args, "profile", "behavioral_assay") or "behavioral_assay"
                ),
                recipe_key=str(
                    getattr(args, "recipe", "open_field_maze") or "open_field_maze"
                ),
                arena_ids=arenas,
                recursive=not bool(getattr(args, "no_recursive", False)),
            )
            out_path = save_study_manifest(manifest, args.output)
            payload = manifest.to_dict()
            payload["manifest_path"] = str(out_path)
            if bool(getattr(args, "json", False)):
                print(json.dumps(payload, indent=2, ensure_ascii=False))
            else:
                print(
                    f"Initialized study '{manifest.study_name}' with "
                    f"{len(manifest.sessions)} session(s) -> {out_path}"
                )
            return 0

        if action == "status":
            manifest = load_study_manifest(args.manifest_path)
            if bool(getattr(args, "refresh", False)):
                refresh_study_status(
                    manifest, probe_timing=bool(getattr(args, "probe_timing", False))
                )
                save_study_manifest(manifest, args.manifest_path)
            rows = filter_study_sessions(
                manifest,
                qc_alerts_only=bool(getattr(args, "qc_alerts_only", False)),
                group=getattr(args, "group", None),
                status=getattr(args, "status_filter", None),
            )
            payload = {
                "study_name": manifest.study_name,
                "workspace_profile": manifest.workspace_profile,
                "summary": manifest.summary_counts(),
                "filtered_count": len(rows),
                "sessions": [r.to_dict() for r in rows],
            }
            if bool(getattr(args, "json", False)):
                print(json.dumps(payload, indent=2, ensure_ascii=False))
            else:
                s = manifest.summary_counts()
                print(
                    f"Study '{manifest.study_name}' ({manifest.workspace_profile}): "
                    f"{s['completed']}/{s['total']} completed, "
                    f"{s['tracked']} tracked, {s['qc_alert_sessions']} QC alert(s)"
                )
            return 0

        print("Specify a study subcommand: init | status", file=sys.stderr)
        return 2
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"[annolid-run] {exc}", file=sys.stderr)
        return 2


def _cmd_discover_motifs(args: argparse.Namespace) -> int:
    from annolid.behavior.active_motif_workbench import (
        discover_behavioral_motifs,
        extract_spatiotemporal_features,
        write_motif_discovery_report,
    )

    try:
        table = extract_spatiotemporal_features(
            args.tracking_csv,
            subject=getattr(args, "subject", None),
            fps=float(getattr(args, "fps", 30.0) or 30.0),
            px_per_cm=getattr(args, "px_per_cm", None),
            timestamps=getattr(args, "timestamps_csv", None),
        )
        report = discover_behavioral_motifs(
            table,
            n_motifs=int(getattr(args, "n_motifs", 6) or 6),
            min_bout_frames=int(getattr(args, "min_bout_frames", 2) or 2),
            seed=int(getattr(args, "seed", 42) or 42),
        )
        artifacts = (
            write_motif_discovery_report(report, args.output_dir)
            if getattr(args, "output_dir", None)
            else {}
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"[annolid-run] {exc}", file=sys.stderr)
        return 2

    payload = report.to_dict()
    if artifacts:
        payload["artifacts"] = artifacts
    if bool(getattr(args, "json", False)):
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(
            f"Discovered {report.n_motifs} behavioral motifs for '{report.subject}' "
            f"({len(report.bouts)} bouts, transition entropy={report.transition_entropy_bits:.3f} bits)"
        )
    return 0


def _cmd_sync_led(args: argparse.Namespace) -> int:
    from annolid.behavior.external_data import (
        ExternalDataError,
        extract_sync_led_pulses_from_video,
    )

    try:
        parts = [int(v.strip()) for v in str(args.roi).split(",")]
        if len(parts) != 4:
            raise ValueError("--roi must be x,y,w,h (four comma-separated integers).")
        ext_ttls: Optional[list[float]] = None
        if getattr(args, "ttl_times", None):
            ext_ttls = [
                float(v.strip()) for v in str(args.ttl_times).split(",") if v.strip()
            ]
        report = extract_sync_led_pulses_from_video(
            args.video_path,
            (parts[0], parts[1], parts[2], parts[3]),
            threshold=getattr(args, "threshold", None),
            min_refractory_frames=int(getattr(args, "min_gap_frames", 2) or 2),
            fps_override=getattr(args, "fps", None),
            max_frames=getattr(args, "max_frames", None),
            external_ttl_times_s=ext_ttls,
        )
    except (ExternalDataError, FileNotFoundError, ValueError, OSError) as exc:
        print(f"[annolid-run] {exc}", file=sys.stderr)
        return 2

    if bool(getattr(args, "json", False)):
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(
            f"Detected {len(report.pulse_times_s)} Sync LED pulse(s) "
            f"(threshold={report.threshold_luminance:.1f})"
        )
        if report.clock_fit is not None:
            print(
                f"Clock fit: offset={report.clock_fit.offset_s:.4f}s, "
                f"drift={report.clock_fit.drift_ppm:.1f} ppm, "
                f"RMSE={report.clock_fit.rmse_ms:.2f} ms"
            )
    return 0


def _cmd_usv_coupling(args: argparse.Namespace) -> int:
    from annolid.behavior.usv_coupling import (
        analyze_usv_behavior_coupling,
        export_calls_to_timeline_csv,
        load_usv_calls_auto,
        write_usv_coupling_report,
    )

    try:
        calls = load_usv_calls_auto(args.calls_path)
        report = analyze_usv_behavior_coupling(
            calls,
            args.events_csv,
            session_duration_s=getattr(args, "session_duration", None),
            subject=getattr(args, "subject", None),
        )
        artifacts: dict[str, str] = {}
        if getattr(args, "output_dir", None):
            artifacts = write_usv_coupling_report(report, args.output_dir)
            timeline_csv = export_calls_to_timeline_csv(
                calls, Path(args.output_dir) / "usv_timeline_events.csv"
            )
            artifacts["timeline_csv"] = str(timeline_csv)
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"[annolid-run] {exc}", file=sys.stderr)
        return 2

    payload = report.to_dict()
    if artifacts:
        payload["artifacts"] = artifacts
    if bool(getattr(args, "json", False)):
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(
            f"USV–Behavior Coupling: {report.total_calls} call(s), "
            f"overall rate={report.overall_call_rate_hz:.3f} Hz across {len(report.rows)} behavior(s)"
        )
    return 0


def _cmd_triangulate_3d(args: argparse.Namespace) -> int:
    from annolid.postprocessing.multicam_3d import (
        MultiCamCalibrationError,
        compute_3d_pose_kinematics,
        load_anipose_calibration_toml,
        triangulate_multiview_poses,
        write_3d_triangulation_bundle,
    )

    try:
        calib = load_anipose_calibration_toml(args.calibration_toml)
        raw_obs = json.loads(
            Path(args.observations_json)
            .expanduser()
            .resolve()
            .read_text(encoding="utf-8")
        )
        tracks: dict[int, dict[str, dict[str, tuple[float, float]]]] = {}
        for f_key, kp_map in (raw_obs.get("frames", raw_obs) or {}).items():
            if not isinstance(kp_map, dict):
                continue
            f_int = int(f_key)
            tracks[f_int] = {}
            for kp_name, cam_map in kp_map.items():
                if not isinstance(cam_map, dict):
                    continue
                tracks[f_int][str(kp_name)] = {
                    str(cname): (float(xy[0]), float(xy[1]))
                    for cname, xy in cam_map.items()
                    if isinstance(xy, (list, tuple)) and len(xy) >= 2
                }
        tri = triangulate_multiview_poses(
            tracks,
            calib,
            reproj_threshold_px=float(getattr(args, "reproj_threshold_px", 8.0) or 8.0),
            smooth_window=int(getattr(args, "smooth_window", 1) or 1),
        )
        kin3d = compute_3d_pose_kinematics(
            tri,
            fps=float(getattr(args, "fps", 30.0) or 30.0),
            rearing_z_threshold=float(getattr(args, "rearing_z_threshold", 5.0) or 5.0),
        )
        artifacts = (
            write_3d_triangulation_bundle(tri, kin3d, args.output_dir)
            if getattr(args, "output_dir", None)
            else {}
        )
    except (MultiCamCalibrationError, FileNotFoundError, ValueError, OSError) as exc:
        print(f"[annolid-run] {exc}", file=sys.stderr)
        return 2

    payload = {"triangulation": tri, "kinematics_3d": kin3d}
    if artifacts:
        payload["artifacts"] = artifacts
    if bool(getattr(args, "json", False)):
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(
            f"Triangulated {tri['frames_triangulated']} frame(s) across "
            f"{len(tri['cameras'])} camera(s) (mean reproj error="
            f"{tri['mean_reprojection_error_px']} px, total 3D dist={kin3d['total_distance_3d']})"
        )
    return 0


def _cmd_keypoint_moseq(args: argparse.Namespace) -> int:
    from annolid.services.keypoint_moseq import run_keypoint_moseq_cli

    try:
        return int(
            run_keypoint_moseq_cli(
                action=str(getattr(args, "action", "fit") or "fit"),
                sources=list(getattr(args, "sources", None) or ()),
                index_csv=getattr(args, "index_csv", None),
                output_dir=str(
                    getattr(args, "output_dir", "./kpms_project") or "./kpms_project"
                ),
                checkpoint=getattr(args, "checkpoint", None),
                import_path=getattr(args, "import_path", None),
                pose_schema=getattr(args, "pose_schema", None),
                model_name=str(getattr(args, "model_name", "model_1") or "model_1"),
                engine=str(getattr(args, "engine", "native") or "native"),
                fps=float(getattr(args, "fps", 30.0) or 30.0),
                latent_dim=getattr(args, "latent_dim", None),
                num_states=int(getattr(args, "num_states", 20) or 20),
                kappa=float(getattr(args, "kappa", 1e4)),
                nlags=int(getattr(args, "nlags", 3) or 3),
                ar_iters=int(getattr(args, "ar_iters", 30) or 30),
                full_iters=int(getattr(args, "full_iters", 40) or 40),
                target_duration_ms=float(
                    getattr(args, "target_duration_ms", 400.0) or 400.0
                ),
                min_frequency=float(getattr(args, "min_frequency", 0.005) or 0.005),
                render_grid_movies=bool(getattr(args, "grid_movies", False)),
                events_csv_out=getattr(args, "events_csv_out", None),
                json_stdout=bool(getattr(args, "json", False)),
            )
        )
    except (FileNotFoundError, ValueError, RuntimeError, OSError, ImportError) as exc:
        print(f"[annolid-run] {exc}", file=sys.stderr)
        return 2


def _cmd_vlm_keypoint_draft(
    args: argparse.Namespace,
    *,
    vlm_callable: Optional[Callable[..., Any]] = None,
) -> int:
    from annolid.annotation.pose_schema import PoseSchema, get_pose_schema_preset
    from annolid.services.vlm_keypoint_draft import (
        KeypointDefinition,
        KeypointDraftConfig,
        TargetAnimalSpec,
        VLMModelSpec,
        export_keypoint_draft_dataset,
        load_keypoint_definitions_from_schema,
        run_vlm_keypoint_draft_batch,
    )
    from annolid.utils.llm_settings import load_llm_settings, resolve_llm_config

    try:
        schema_obj: Optional[PoseSchema] = None
        kp_defs: list[KeypointDefinition] = []
        if getattr(args, "pose_schema", None):
            kp_defs, schema_obj = load_keypoint_definitions_from_schema(
                args.pose_schema
            )
        elif getattr(args, "preset", None):
            kp_defs, schema_obj = load_keypoint_definitions_from_schema(
                get_pose_schema_preset(args.preset)
            )

        overrides: dict[str, str] = {}
        for raw_item in list(getattr(args, "keypoint_desc", None) or ()):
            text = str(raw_item or "").strip()
            if not text:
                continue
            if "=" in text:
                k, v = text.split("=", 1)
                if k.strip():
                    overrides[k.strip()] = v.strip()
            else:
                overrides[text] = ""

        if not kp_defs and overrides:
            kp_defs = [
                KeypointDefinition(name=k, description=v) for k, v in overrides.items()
            ]
        elif not kp_defs:
            kp_defs, schema_obj = load_keypoint_definitions_from_schema(
                get_pose_schema_preset("Mouse CalMS21 / MARS (7 keypoints)")
            )
        elif overrides:
            existing_names = {d.name for d in kp_defs}
            kp_defs = [
                KeypointDefinition(
                    name=d.name,
                    description=overrides.get(d.name, d.description),
                )
                for d in kp_defs
            ]
            for k, v in overrides.items():
                if k not in existing_names:
                    kp_defs.append(KeypointDefinition(name=k, description=v))

        targets: list[TargetAnimalSpec] = []
        raw_targets = list(getattr(args, "target_animal", None) or ())
        for idx, raw_t in enumerate(raw_targets):
            t = str(raw_t or "").strip()
            if not t:
                continue
            if "=" in t:
                inst, desc = t.split("=", 1)
                targets.append(
                    TargetAnimalSpec(
                        instance_label=inst.strip() or f"animal_{idx + 1}",
                        description=desc.strip(),
                        group_id=idx if len(raw_targets) > 1 else None,
                    )
                )
            else:
                targets.append(
                    TargetAnimalSpec(
                        instance_label=f"animal_{idx + 1}"
                        if len(raw_targets) > 1
                        else "animal",
                        description=t,
                        group_id=idx if len(raw_targets) > 1 else None,
                    )
                )

        settings = load_llm_settings()
        prov_arg = getattr(args, "provider", None)
        model_arg = getattr(args, "model", None)
        resolved = resolve_llm_config(provider=prov_arg, model=model_arg, persist=False)
        primary = VLMModelSpec(
            provider=str(prov_arg or resolved.provider or "gemini").strip().lower(),
            model=str(model_arg or resolved.model or "gemini-4-neon").strip(),
            reasoning_effort=str(getattr(args, "reasoning_effort", "") or ""),
            coord_scale=str(getattr(args, "coord_scale", "auto") or "auto"),
        )
        verifiers = [
            VLMModelSpec.parse(v, default_provider=primary.provider)
            for v in list(getattr(args, "verifier", None) or ())
            if str(v or "").strip()
        ]

        pricing_overrides: dict[str, tuple[float, float]] = {}
        p_in = getattr(args, "price_input", None)
        p_out = getattr(args, "price_output", None)
        if p_in is not None or p_out is not None:
            pricing_overrides["*"] = (
                max(0.0, float(p_in or 0.0)),
                max(0.0, float(p_out or 0.0)),
            )

        cfg = KeypointDraftConfig(
            keypoints=kp_defs,
            primary_model=primary,
            verifiers=verifiers,
            targets=targets,
            view_context=str(getattr(args, "view_context", "") or ""),
            occlusion_policy=str(
                getattr(args, "occlusion_policy", "estimate_occluded")
                or "estimate_occluded"
            ),
            coord_scale=str(getattr(args, "coord_scale", "auto") or "auto"),
            request_confidence=not bool(getattr(args, "no_confidence", False)),
            confidence_threshold=float(getattr(args, "confidence_threshold", 0.70)),
            disagreement_cutoff=float(getattr(args, "disagreement_cutoff", 0.05)),
            consensus_mode=str(getattr(args, "consensus_mode", "primary") or "primary"),
            crop_from_shapes=bool(getattr(args, "crop_from_shapes", False)),
            preserve_manual_edits=not bool(getattr(args, "overwrite_manual", False)),
            redraft_flagged_only=bool(getattr(args, "redraft_flagged_only", False)),
            prefix_labels_with_instance=(len(targets) > 1),
            pricing_overrides=pricing_overrides,
        )

        session = run_vlm_keypoint_draft_batch(
            args.source_path,
            cfg,
            output_dir=getattr(args, "output_dir", None),
            resume=not bool(getattr(args, "no_resume", False)),
            pilot_limit=getattr(args, "pilot", None),
            sample_frames=int(getattr(args, "sample_frames", 20) or 20),
            min_frame_gap=int(getattr(args, "min_frame_gap", 1) or 1),
            pose_schema=schema_obj,
            settings=settings,
            vlm_callable=vlm_callable,
        )

        export_res: Optional[dict[str, Any]] = None
        if getattr(args, "export_format", None):
            exp_out = getattr(args, "export_out", None) or str(
                Path(session.output_dir) / f"export_{args.export_format}"
            )
            export_res = export_keypoint_draft_dataset(
                session.output_dir,
                exp_out,
                target_format=str(args.export_format),
                pose_schema_path=session.pose_schema_path or None,
            )

        stats = session.summary_stats()
        flagged_queue = session.review_queue(only_flagged=True)
        payload: dict[str, Any] = {
            "output_dir": session.output_dir,
            "pose_schema_path": session.pose_schema_path,
            "summary": stats,
            "flagged_count": len(flagged_queue),
            "flagged_preview": [item.to_dict() for item in flagged_queue[:25]],
        }
        if export_res is not None:
            payload["export"] = export_res

        if getattr(args, "json", False):
            print(json.dumps(payload, indent=2))
        else:
            cost = stats["cost"]
            unknown_note = (
                " [partial: unknown model rate; set --price-input/--price-output or ~/.annolid/vlm_pricing.json]"
                if cost.get("has_unknown_pricing")
                else ""
            )
            print(
                f"VLM Keypoint Draft completed -> {session.output_dir}\n"
                f"  Frames: {stats['frames_completed']}/{stats['frames_total']} "
                f"(failed: {stats['frames_failed']})\n"
                f"  Keypoints: {stats['keypoints_valid']}/{stats['keypoints_total']} valid "
                f"({stats['valid_rate']:.1%}), flagged for review: {stats['keypoints_flagged']}, "
                f"preserved manual: {stats['preserved_manual_keypoints']}\n"
                f"  Est. cost: ${cost['total_cost_usd']:.4f} "
                f"(${cost['cost_per_100_frames_usd']:.2f} / 100 frames){unknown_note}"
            )
            if export_res is not None:
                print(
                    f"  Exported ({export_res.get('target_format')}): "
                    f"{export_res.get('output_path') or export_res.get('project_dir')}"
                )
        return 0
    except (FileNotFoundError, ValueError, RuntimeError, OSError, ImportError) as exc:
        print(f"[annolid-run] {exc}", file=sys.stderr)
        return 2


def _cmd_vlm_keypoint_audit(args: argparse.Namespace) -> int:
    from annolid.annotation.pose_schema import PoseSchema
    from annolid.services.vlm_keypoint_draft import (
        evaluate_vlm_draft_against_reference,
    )
    from annolid.utils.atomic_io import atomic_write_json

    try:
        schema = (
            PoseSchema.load(args.pose_schema)
            if getattr(args, "pose_schema", None)
            else None
        )
        report = evaluate_vlm_draft_against_reference(
            args.draft_dir,
            args.reference_dir,
            pose_schema=schema,
            review_fraction=float(getattr(args, "review_fraction", 0.20)),
            target_calibration_precision=float(getattr(args, "target_precision", 0.95)),
            min_calibration_accepted=int(getattr(args, "min_accepted", 10)),
        )
        if getattr(args, "out_json", None):
            atomic_write_json(Path(args.out_json).expanduser(), report, indent=2)
        if getattr(args, "json", False):
            print(json.dumps(report, indent=2))
        else:
            pck10 = report.get("pck", {}).get("PCK@10%")
            print(
                f"VLM Keypoint Audit: {report['valid_keypoints']}/{report['total_keypoints']} valid "
                f"({report['valid_rate']:.1%}) | PCK@10%={pck10 if pck10 is not None else 'n/a'} | "
                f"Mean error={report['mean_pixel_error']} px | Brier={report['brier_score']}"
            )
            sr = report.get("selective_review") or {}
            if "confidence_gain_vs_random_pp" in sr:
                print(
                    f"  Selective review ({int(sr['review_fraction'] * 100)}%): "
                    f"confidence gain vs random = {sr['confidence_gain_vs_random_pp']:+.2f} pp"
                )
            if "disagreement_gain_vs_random_pp" in sr:
                print(
                    f"  Selective review ({int(sr['review_fraction'] * 100)}%): "
                    f"disagreement gain vs random = {sr['disagreement_gain_vs_random_pp']:+.2f} pp"
                )
        return 0
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"[annolid-run] {exc}", file=sys.stderr)
        return 2


def _parse_crop_arg(raw: Optional[str]) -> Optional[tuple[int, int, int, int]]:
    if not raw or not str(raw).strip():
        return None
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if len(parts) != 4:
        raise ValueError(f"--crop must be 'x,y,width,height', got {raw!r}")
    return (int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]))


def _parse_grid_arg(raw: Optional[str]) -> Optional[tuple[int, int]]:
    if not raw or not str(raw).strip():
        return None
    cleaned = str(raw).strip().lower().replace(",", "x")
    parts = [p.strip() for p in cleaned.split("x") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"--arena-grid must be 'rowsxcols' (e.g. '2x2'), got {raw!r}")
    return (max(1, int(parts[0])), max(1, int(parts[1])))


def _cmd_calibrate_freezing(args: argparse.Namespace) -> int:
    from annolid.services.classic_analysis import run_noise_floor_calibration

    try:
        out = run_noise_floor_calibration(
            args.video_path,
            num_frames=int(getattr(args, "num_frames", 100) or 100),
            sample_pixels=int(getattr(args, "sample_pixels", 10000) or 10000),
            start_frame=int(getattr(args, "start_frame", 0) or 0),
            end_frame=getattr(args, "end_frame", None),
            gaussian_sigma=float(getattr(args, "sigma", 1.0)),
            crop_box=_parse_crop_arg(getattr(args, "crop", None)),
            zone_file=getattr(args, "zone_file", None),
            downsample_scale=float(getattr(args, "downsample", 1.0)),
            percentile=float(getattr(args, "percentile", 99.99)),
            cutoff_multiplier=float(getattr(args, "multiplier", 2.0)),
            output_dir=getattr(args, "output_dir", None),
        )
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"[annolid-run] {exc}", file=sys.stderr)
        return 2

    payload = out["payload"]
    if bool(getattr(args, "json", False)):
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(
            f"Noise Floor Calibration ({payload['frames_sampled']} frames): "
            f"mean={payload['mean_diff']:.3f} | p99.99={payload['p99_99']:.3f} | "
            f"recommended --motion-cutoff={payload['recommended_motion_cutoff']:.2f}"
        )
        for warn in payload.get("warnings") or ():
            print(f"  [warning] {warn}", file=sys.stderr)
    return 0


def _cmd_pixel_freezing(args: argparse.Namespace) -> int:
    from annolid.postprocessing.pixel_freezing import PixelFreezingConfig
    from annolid.services.classic_analysis import run_pixel_freezing_service

    try:
        cfg = PixelFreezingConfig(
            motion_cutoff=float(getattr(args, "motion_cutoff", 10.0)),
            freeze_threshold=float(getattr(args, "freeze_threshold", 200.0)),
            threshold_mode=str(getattr(args, "threshold_mode", "pixels") or "pixels"),
            min_duration_s=getattr(args, "min_duration", 1.0),
            min_duration_frames=getattr(args, "min_duration_frames", None),
            max_gap_frames=int(getattr(args, "max_gap_frames", 0) or 0),
            gaussian_sigma=float(getattr(args, "sigma", 1.0)),
            downsample_scale=float(getattr(args, "downsample", 1.0)),
            crop_box=_parse_crop_arg(getattr(args, "crop", None)),
            start_frame=int(getattr(args, "start_frame", 0) or 0),
            end_frame=getattr(args, "end_frame", None),
            subject_name=str(getattr(args, "subject", "Subject") or "Subject"),
            fps_override=getattr(args, "fps", None),
            check_decode_preflight=bool(getattr(args, "probe_decode", False)),
        )
        raw_beh = getattr(args, "event_behaviors", None)
        beh_filter = (
            [b.strip() for b in str(raw_beh).split(",") if b.strip()]
            if raw_beh
            else None
        )
        out = run_pixel_freezing_service(
            args.source_path,
            config=cfg,
            zone_file=getattr(args, "zone_file", None),
            timestamps_csv=getattr(args, "timestamps_csv", None),
            epochs=getattr(args, "epochs", None),
            epoch_unit=str(getattr(args, "epoch_unit", "seconds") or "seconds"),
            events_csv=getattr(args, "events_csv", None),
            event_behaviors=beh_filter,
            arenas_file=getattr(args, "arenas_file", None),
            arena_grid=_parse_grid_arg(getattr(args, "arena_grid", None)),
            output_dir=getattr(args, "output_dir", None),
            write_qa_video=bool(getattr(args, "qa_video", False)),
            qa_start_frame=getattr(args, "qa_start_frame", None),
            qa_end_frame=getattr(args, "qa_end_frame", None),
        )
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"[annolid-run] {exc}", file=sys.stderr)
        return 2

    payload = out["payload"]
    if bool(getattr(args, "json", False)):
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        mode = out["mode"]
        if mode == "single":
            print(
                f"Pixel Freezing [{payload['subject_name']}]: {payload['freezing_percent']:.2f}% "
                f"({payload['freezing_seconds']:.2f}s / {payload['total_duration_s']:.2f}s) | "
                f"bouts={payload['freezing_bout_count']} | mean_motion={payload['mean_changed_pixels']:.1f} px"
            )
        elif mode == "multi_arena":
            print(f"Multi-Arena Pixel Freezing ({payload['arena_count']} arenas):")
            for name, item in payload["results"].items():
                print(
                    f"  {name}: {item['freezing_percent']:.2f}% ({item['freezing_bout_count']} bouts)"
                )
        else:
            print(
                f"Batch Pixel Freezing: {payload['video_count']} video(s) -> {payload['batch_summary_csv']}"
            )
    return 0


def _cmd_track_bgsub(args: argparse.Namespace) -> int:
    from annolid.services.classic_analysis import run_classic_bgsub_service
    from annolid.tracker.classic_bgsub import ClassicBgSubConfig

    try:
        cfg = ClassicBgSubConfig(
            polarity=str(getattr(args, "polarity", "abs") or "abs"),
            percentile_threshold=float(getattr(args, "percentile", 99.5)),
            peak_fraction=getattr(args, "peak_fraction", None),
            min_pixel_diff=float(getattr(args, "min_pixel_diff", 5.0)),
            keep_largest_component=not bool(
                getattr(args, "no_largest_component", False)
            ),
            use_window=not bool(getattr(args, "no_window", False)),
            window_size=int(getattr(args, "window_size", 100) or 100),
            window_weight=float(getattr(args, "window_weight", 0.9)),
            remove_wire=bool(getattr(args, "remove_wire", False)),
            wire_kernel_size=int(getattr(args, "wire_kernel", 5) or 5),
            crop_box=_parse_crop_arg(getattr(args, "crop", None)),
            downsample_scale=float(getattr(args, "downsample", 1.0)),
            reference_num_frames=int(getattr(args, "reference_frames", 50) or 50),
            reference_video=getattr(args, "reference_video", None),
            start_frame=int(getattr(args, "start_frame", 0) or 0),
            end_frame=getattr(args, "end_frame", None),
            instance_name=str(
                getattr(args, "instance_name", "subject_1") or "subject_1"
            ),
            fps_override=getattr(args, "fps", None),
            check_decode_preflight=bool(getattr(args, "probe_decode", False)),
        )
        raw_beh = getattr(args, "event_behaviors", None)
        beh_filter = (
            [b.strip() for b in str(raw_beh).split(",") if b.strip()]
            if raw_beh
            else None
        )
        out = run_classic_bgsub_service(
            args.source_path,
            config=cfg,
            zone_file=getattr(args, "zone_file", None),
            px_per_cm=getattr(args, "px_per_cm", None),
            calibration_file=getattr(args, "calibration", None),
            timestamps_csv=getattr(args, "timestamps_csv", None),
            epochs=getattr(args, "epochs", None),
            epoch_unit=str(getattr(args, "epoch_unit", "seconds") or "seconds"),
            events_csv=getattr(args, "events_csv", None),
            event_behaviors=beh_filter,
            output_dir=getattr(args, "output_dir", None),
            preview_examples=int(getattr(args, "preview_examples", 0) or 0),
            write_qa_video=bool(getattr(args, "qa_video", False)),
        )
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"[annolid-run] {exc}", file=sys.stderr)
        return 2

    payload = out["payload"]
    if bool(getattr(args, "json", False)):
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        if out["mode"] == "single":
            cm_part = (
                f" ({payload['total_distance_cm']:.2f} cm)"
                if payload.get("total_distance_cm") is not None
                else ""
            )
            print(
                f"Classic BgSub Tracking [{payload['instance_name']}]: {payload['frame_count']} frames | "
                f"distance={payload['total_distance_px']:.1f} px{cm_part}"
            )
        else:
            print(
                f"Batch Classic BgSub: {payload['video_count']} video(s) | "
                f"summary={payload['batch_summary_csv']} | qc={payload['contact_sheet_html']}"
            )
    return 0
