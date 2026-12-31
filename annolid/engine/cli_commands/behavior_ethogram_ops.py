"""Behavior ethogram, BORIS, cohort, study, blinding, and paradigm-discovery CLI handlers."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Optional

__all__ = [
    "_cmd_assay_cohort",
    "_cmd_behavior_cohort",
    "_cmd_behavior_irr",
    "_cmd_behavior_qc",
    "_cmd_behavior_search",
    "_cmd_blind",
    "_cmd_boris_export",
    "_cmd_boris_import",
    "_cmd_discover_morphology_states",
    "_cmd_discover_motifs",
    "_cmd_discover_paradigm",
    "_cmd_export_movement",
    "_cmd_export_nwb",
    "_cmd_glitter2_export",
    "_cmd_keypoint_moseq",
    "_cmd_power_analysis",
    "_cmd_refine_timeline",
    "_cmd_social_hierarchy",
    "_cmd_split_arenas",
    "_cmd_study",
    "_cmd_sync_led",
    "_cmd_time_budget",
    "_cmd_usv_coupling",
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


def _cmd_discover_paradigm(args: argparse.Namespace) -> int:
    from annolid.services.behavior_agent.model_policy import (
        DEFAULT_POLICY,
        PRIVACY_POLICY,
    )
    from annolid.services.behavior_agent.visual_paradigm import (
        discover_visual_paradigm,
    )
    from annolid.services.behavior_agent.vlm_adapters import (
        build_configured_paradigm_vlm_callable,
    )
    from annolid.utils.atomic_io import atomic_write_json

    context: dict[str, Any] = {}
    for key in (
        "prompt",
        "assay",
        "fps",
        "total_frames",
        "manual_label_budget",
        "coat_identical",
        "has_cranial_implant_or_tether",
    ):
        val = getattr(args, key, None)
        if val is not None:
            context[key] = val

    vlm_cb = None
    if bool(getattr(args, "use_vlm", False)):
        policy = (
            PRIVACY_POLICY
            if bool(getattr(args, "privacy_sensitive", False))
            else DEFAULT_POLICY
        )
        try:
            vlm_cb = build_configured_paradigm_vlm_callable(
                provider=getattr(args, "llm_provider", None),
                model=getattr(args, "llm_model", None),
                profile=getattr(args, "llm_profile", None),
                policy=policy,
            )
        except PermissionError as exc:
            print(f"[annolid-run] {exc}", file=sys.stderr)
            return 2

    video_arg = getattr(args, "video", None)
    spec = discover_visual_paradigm(
        Path(video_arg).expanduser().resolve() if video_arg else None,
        context=context,
        max_samples=max(1, int(getattr(args, "max_samples", 6) or 6)),
        vlm_callable=vlm_cb,
    )
    payload = spec.to_dict()
    output_path = getattr(args, "output", None)
    if output_path:
        resolved_out = Path(output_path).expanduser().resolve()
        atomic_write_json(resolved_out, payload, indent=2, ensure_ascii=False)
        payload["written_to"] = str(resolved_out)

    if bool(getattr(args, "json", False)):
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        quadrant = payload.get("routing_plan", {}).get("quadrant", "NA")
        print(
            f"Paradigm: {spec.assay_type} (taxa={spec.domain_taxa}, "
            f"conf={spec.confidence:.2f}, regime={spec.temporal_regime}, "
            f"router={quadrant}, confirm={spec.needs_user_confirmation})"
        )
    return 0


def _cmd_discover_morphology_states(args: argparse.Namespace) -> int:
    from annolid.services.behavior_agent.model_policy import (
        DEFAULT_POLICY,
        PRIVACY_POLICY,
    )
    from annolid.services.behavior_agent.vlm_adapters import (
        build_configured_morphology_vlm_consolidator,
    )
    from annolid.services.morphology_state_discovery import (
        discover_morphology_states_multi,
        load_entity_observations_from_source,
    )
    from annolid.utils.atomic_io import atomic_write_json

    try:
        obs_by_entity = load_entity_observations_from_source(
            args.source_path,
            include_zones=bool(getattr(args, "include_zones", False)),
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"[annolid-run] {exc}", file=sys.stderr)
        return 2

    vlm_cons = None
    if bool(getattr(args, "use_vlm", False)):
        policy = (
            PRIVACY_POLICY
            if bool(getattr(args, "privacy_sensitive", False))
            else DEFAULT_POLICY
        )
        try:
            vlm_cons = build_configured_morphology_vlm_consolidator(
                provider=getattr(args, "llm_provider", None),
                model=getattr(args, "llm_model", None),
                profile=getattr(args, "llm_profile", None),
                policy=policy,
            )
        except PermissionError as exc:
            print(f"[annolid-run] {exc}", file=sys.stderr)
            return 2

    results = discover_morphology_states_multi(
        obs_by_entity,
        max_states=max(1, int(getattr(args, "max_states", 6) or 6)),
        static_null_threshold=float(getattr(args, "static_null_threshold", 0.08)),
        min_silhouette=float(getattr(args, "min_silhouette", 0.22)),
        min_dwell_frames=max(1, int(getattr(args, "min_dwell_frames", 3) or 3)),
        vlm_consolidator=vlm_cons,
    )
    payload: dict[str, Any] = {
        "source_path": str(Path(args.source_path).expanduser().resolve()),
        "entity_count": len(results),
        "entities": {k: v.to_dict() for k, v in results.items()},
    }
    output_path = getattr(args, "output", None)
    if output_path:
        resolved_out = Path(output_path).expanduser().resolve()
        atomic_write_json(resolved_out, payload, indent=2, ensure_ascii=False)
        payload["written_to"] = str(resolved_out)

    if bool(getattr(args, "json", False)):
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        for eid, summary in results.items():
            labels = ", ".join(str(s.get("label")) for s in summary.states)
            print(
                f"{eid}: frames={summary.frame_count}, states={summary.state_count} "
                f"(change={summary.state_change_detected}, via={summary.selection_criterion}): "
                f"[{labels}]"
            )
    return 0


def _cmd_refine_timeline(args: argparse.Namespace) -> int:
    from annolid.domain.behavior_agent import TaskPlan
    from annolid.services.behavior_agent.boundary_refinement import (
        build_ethogram_hierarchy,
        load_behavior_segments_from_file,
        refine_segment_boundaries,
    )
    from annolid.services.behavior_agent.defaults import NDJSONPerceptionAdapter
    from annolid.services.behavior_agent.model_policy import (
        DEFAULT_POLICY,
        PRIVACY_POLICY,
    )
    from annolid.services.behavior_agent.vlm_adapters import (
        build_configured_boundary_vlm_callable,
        build_video_boundary_frame_loader,
    )
    from annolid.utils.atomic_io import atomic_write_json

    try:
        segments = load_behavior_segments_from_file(args.segments_path)
    except (FileNotFoundError, ValueError, json.JSONDecodeError, OSError) as exc:
        print(f"[annolid-run] {exc}", file=sys.stderr)
        return 2

    artifacts = []
    artifacts_arg = getattr(args, "artifacts_ndjson", None)
    if artifacts_arg:
        art_path = Path(artifacts_arg).expanduser().resolve()
        if not art_path.is_file():
            print(
                f"[annolid-run] Artifacts NDJSON not found: {art_path}",
                file=sys.stderr,
            )
            return 2
        artifacts = NDJSONPerceptionAdapter(art_path).run(
            art_path,
            TaskPlan(
                assay_type=str(getattr(args, "assay_type", "unknown") or "unknown")
            ),
        )

    vlm_cb = None
    video_arg = getattr(args, "video", None)
    frame_loader = build_video_boundary_frame_loader(video_arg) if video_arg else None
    if bool(getattr(args, "use_vlm", False)):
        policy = (
            PRIVACY_POLICY
            if bool(getattr(args, "privacy_sensitive", False))
            else DEFAULT_POLICY
        )
        try:
            vlm_cb = build_configured_boundary_vlm_callable(
                provider=getattr(args, "llm_provider", None),
                model=getattr(args, "llm_model", None),
                profile=getattr(args, "llm_profile", None),
                policy=policy,
            )
        except PermissionError as exc:
            print(f"[annolid-run] {exc}", file=sys.stderr)
            return 2

    ref_res = refine_segment_boundaries(
        segments,
        artifacts=artifacts,
        fps=float(getattr(args, "fps", 30.0) or 30.0),
        temporal_regime=str(
            getattr(args, "temporal_regime", "episodic_behavioral")
            or "episodic_behavioral"
        ),
        vlm_boundary_callable=vlm_cb,
        boundary_frame_loader=frame_loader,
    )
    hier_segments, hierarchy = build_ethogram_hierarchy(
        ref_res.segments,
        assay_type=str(getattr(args, "assay_type", "unknown") or "unknown"),
        enforce_protected_contrasts=not bool(
            getattr(args, "allow_protected_merges", False)
        ),
    )
    payload: dict[str, Any] = {
        "adaptive_half_window_frames": ref_res.adaptive_half_window_frames,
        "refined_boundary_count": ref_res.refined_boundary_count,
        "escalated_count": ref_res.escalated_count,
        "segments": [s.to_dict() for s in hier_segments],
        "refinement_records": [r.to_dict() for r in ref_res.records],
        "hierarchy": hierarchy.to_dict(),
    }
    output_path = getattr(args, "output", None)
    if output_path:
        resolved_out = Path(output_path).expanduser().resolve()
        atomic_write_json(resolved_out, payload, indent=2, ensure_ascii=False)
        payload["written_to"] = str(resolved_out)

    if bool(getattr(args, "json", False)):
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(
            f"Refined {len(hier_segments)} segment(s) "
            f"(shifted_boundaries={ref_res.refined_boundary_count}, "
            f"half_win={ref_res.adaptive_half_window_frames}f, "
            f"coarse_categories={len(hierarchy.coarse_frame_totals)}, "
            f"conservation={hierarchy.conservation_verified})"
        )
    return 0


def _cmd_power_analysis(args: argparse.Namespace) -> int:
    from annolid.behavior.power import (
        compute_power_analysis,
        format_power_analysis_markdown,
    )
    from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

    try:
        result = compute_power_analysis(
            test_type=str(getattr(args, "test", "two_sample_t")),
            mode=str(getattr(args, "mode", "sample_size")),
            effect_size=getattr(args, "effect_size", None),
            n_per_group=getattr(args, "n", None),
            power=float(getattr(args, "power", 0.80)),
            alpha=float(getattr(args, "alpha", 0.05)),
            num_groups=int(getattr(args, "groups", 2)),
            allocation_ratio=float(getattr(args, "allocation_ratio", 1.0)),
            two_sided=not bool(getattr(args, "one_sided", False)),
            event_fraction=float(getattr(args, "event_fraction", 0.80)),
        )
    except ValueError as exc:
        print(f"[annolid-run] {exc}", file=sys.stderr)
        return 2

    payload = result.to_dict()
    output_path = getattr(args, "output", None)
    if output_path:
        out = Path(output_path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() == ".json":
            atomic_write_json(out, payload, indent=2)
        else:
            atomic_write_text(
                out, format_power_analysis_markdown(result), encoding="utf-8"
            )
        payload["written_to"] = str(out)

    if bool(getattr(args, "json", False)):
        print(json.dumps(payload, indent=2))
    else:
        print(format_power_analysis_markdown(result), end="")
    return 0


def _cmd_assay_cohort(args: argparse.Namespace) -> int:
    from annolid.behavior.assay_cohort import (
        analyze_assay_cohort,
        load_assay_cohort_manifest,
        render_assay_cohort_markdown,
        write_assay_cohort_bundle,
    )

    try:
        sessions = load_assay_cohort_manifest(args.manifest)
        if not sessions:
            raise ValueError("Manifest contains zero valid sessions.")
        raw_metrics = getattr(args, "metrics", None)
        selected_metrics = (
            [m.strip() for m in str(raw_metrics).split(",") if m.strip()]
            if raw_metrics
            else None
        )
        report = analyze_assay_cohort(
            sessions,
            title=str(getattr(args, "title", None) or "Annolid Assay Cohort Analysis"),
            metrics=selected_metrics,
            seed=int(getattr(args, "seed", 42)),
        )
    except (FileNotFoundError, ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"[annolid-run] {exc}", file=sys.stderr)
        return 2

    written: dict[str, str] = {}
    output_dir = getattr(args, "output_dir", None)
    if output_dir:
        written = write_assay_cohort_bundle(
            report,
            output_dir,
            prefix=str(getattr(args, "prefix", None) or "assay_cohort"),
        )

    payload = report.to_dict()
    if written:
        payload["written_files"] = written

    if bool(getattr(args, "json", False)):
        print(json.dumps(payload, indent=2))
    else:
        print(render_assay_cohort_markdown(report), end="")
        if written:
            print(f"\nBundle written to: {written.get('html', '')}")
    return 0
