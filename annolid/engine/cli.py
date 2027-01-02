"""Top-level ``annolid-run`` CLI entrypoint and compatibility facade."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from annolid.engine.cli_commands import (
    agent_ops as _agent_ops,
    behavior_ops as _behavior_ops,
    parser_builders as _parser_builders,
)
from annolid.engine.cli_commands.agent_ops import (
    _cmd_agent,
    _cmd_agent_behavior,
    _cmd_agent_box_auth_exchange,
    _cmd_agent_box_auth_url,
    _cmd_agent_box_token_refresh,
    _cmd_agent_capabilities,
    _cmd_agent_config_migrate,
    _cmd_agent_meta_learning_history,
    _cmd_agent_meta_learning_maintenance_next_window,
    _cmd_agent_meta_learning_maintenance_run,
    _cmd_agent_meta_learning_maintenance_status,
    _cmd_agent_meta_learning_status,
    _cmd_agent_skill_pool,
    _cmd_agent_skills_import,
    _cmd_agent_tool_pool,
    _cmd_agent_turn_snapshots,
    _cmd_validate_agent_output,
    _find_agent_config_plaintext_secret_paths,
    _find_persisted_secret_keys,
    _is_private_dir_mode,
    _is_private_file_mode,
    _mode_octal,
)
from annolid.engine.cli_commands.behavior_ops import (
    _cmd_assay_cohort,
    _cmd_behavior_search,
    _cmd_benchmark_body_parts,
    _cmd_benchmark_pose,
    _cmd_blind,
    _cmd_body_part_ethogram,
    _cmd_boris_export,
    _cmd_boris_import,
    _cmd_calibrate_freezing,
    _cmd_check_timing,
    _cmd_discover_morphology_states,
    _cmd_discover_motifs,
    _cmd_discover_paradigm,
    _cmd_eval_pose,
    _cmd_export_movement,
    _cmd_export_nwb,
    _cmd_filter_pose,
    _cmd_gap_report,
    _cmd_glitter2_export,
    _cmd_keypoint_moseq,
    _cmd_kinematics,
    _cmd_pixel_freezing,
    _cmd_pose_kinematics,
    _cmd_pose_qc,
    _cmd_power_analysis,
    _cmd_quantize_pose,
    _cmd_refine_timeline,
    _cmd_register_mouse_parts,
    _cmd_render_pose_video,
    _cmd_segment_body_parts,
    _cmd_social_hierarchy,
    _cmd_split_arenas,
    _cmd_study,
    _cmd_swap_pose,
    _cmd_sync_led,
    _cmd_track_bgsub,
    _cmd_tracking_stats,
    _cmd_train_mouse_part_net,
    _cmd_triangulate_3d,
    _cmd_unified_report,
    _cmd_usv_coupling,
    _cmd_verify_bidirectional,
    _cmd_vlm_keypoint_audit,
    _cmd_vlm_keypoint_draft,
    _cmd_zone_analysis,
    _parse_float_csv,
    _parse_input_size_arg,
)
from annolid.engine.cli_commands.motion_ops import _cmd_optical_flow
from annolid.engine.cli_commands.parser_builders import (
    _PLUGIN_HELP_GROUPS,
    _ROOT_COMMAND_GROUPS,
    _AnnolidHelpFormatter,
    _action_option_strings,
    _build_plugin_help_summary,
    _collect_root_command_help,
    _format_root_help,
    _mode_help_epilog,
    _plugin_examples,
    _plugin_help_description,
    _root_help_epilog,
    _summarize_action_help,
)
from annolid.engine.cli_commands.runtime_ops import (
    _cmd_annotations_compact,
    _cmd_annotations_diff,
    _cmd_annotations_materialize,
    _cmd_annotations_merge,
    _cmd_annotations_relabel,
    _cmd_annotations_restore,
    _cmd_annotations_snapshot,
    _cmd_annotations_split,
    _cmd_citations_format,
    _cmd_citations_list,
    _cmd_citations_remove,
    _cmd_citations_upsert,
    _cmd_diagnostics,
    _cmd_digital_twins,
    _cmd_dinov3_models,
    _cmd_doctor,
    _cmd_list_models,
    _cmd_runtime_cli,
    _parse_citation_fields,
)

__all__ = [
    "_AnnolidHelpFormatter",
    "_PLUGIN_HELP_GROUPS",
    "_ROOT_COMMAND_GROUPS",
    "_action_option_strings",
    "_build_plugin_help_summary",
    "_build_root_parser",
    "_cmd_agent",
    "_cmd_agent_acp_bridge",
    "_cmd_agent_behavior",
    "_cmd_agent_box_auth_exchange",
    "_cmd_agent_box_auth_url",
    "_cmd_agent_box_token_refresh",
    "_cmd_agent_capabilities",
    "_cmd_agent_config_migrate",
    "_cmd_agent_cron_add",
    "_cmd_agent_cron_enable",
    "_cmd_agent_cron_list",
    "_cmd_agent_cron_remove",
    "_cmd_agent_cron_run",
    "_cmd_agent_eval",
    "_cmd_agent_eval_build_regression",
    "_cmd_agent_eval_gate",
    "_cmd_agent_feedback_add",
    "_cmd_agent_memory_flush",
    "_cmd_agent_memory_inspect",
    "_cmd_agent_meta_learning_history",
    "_cmd_agent_meta_learning_maintenance_next_window",
    "_cmd_agent_meta_learning_maintenance_run",
    "_cmd_agent_meta_learning_maintenance_status",
    "_cmd_agent_meta_learning_status",
    "_cmd_agent_onboard",
    "_cmd_agent_secrets_audit",
    "_cmd_agent_secrets_migrate",
    "_cmd_agent_secrets_remove",
    "_cmd_agent_secrets_set",
    "_cmd_agent_security_audit",
    "_cmd_agent_security_check",
    "_cmd_agent_skill_pool",
    "_cmd_agent_skills_import",
    "_cmd_agent_skills_inspect",
    "_cmd_agent_skills_refresh",
    "_cmd_agent_skills_shadow",
    "_cmd_agent_status",
    "_cmd_agent_tool_pool",
    "_cmd_agent_turn_snapshots",
    "_cmd_agent_update",
    "_cmd_agent_validate_tools",
    "_cmd_annotations_compact",
    "_cmd_annotations_diff",
    "_cmd_annotations_materialize",
    "_cmd_annotations_merge",
    "_cmd_annotations_relabel",
    "_cmd_annotations_restore",
    "_cmd_annotations_snapshot",
    "_cmd_annotations_split",
    "_cmd_assay_cohort",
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
    "_cmd_calibrate_freezing",
    "_cmd_check_timing",
    "_cmd_citations_format",
    "_cmd_citations_list",
    "_cmd_citations_remove",
    "_cmd_citations_upsert",
    "_cmd_collect_labels",
    "_cmd_correct_pose_ids",
    "_cmd_diagnostics",
    "_cmd_digital_twins",
    "_cmd_dino_kpseg_audit",
    "_cmd_dino_kpseg_embeddings",
    "_cmd_dino_kpseg_precompute",
    "_cmd_dino_kpseg_split",
    "_cmd_dinov3_models",
    "_cmd_discover_morphology_states",
    "_cmd_discover_motifs",
    "_cmd_discover_paradigm",
    "_cmd_doctor",
    "_cmd_eval_pose",
    "_cmd_export_movement",
    "_cmd_export_nwb",
    "_cmd_export_pose",
    "_cmd_extract_frames",
    "_cmd_extract_outliers",
    "_cmd_filter_pose",
    "_cmd_gap_report",
    "_cmd_glitter2_export",
    "_cmd_import_deeplabcut_training_data",
    "_cmd_import_pose",
    "_cmd_index_to_yolo",
    "_cmd_keypoint_moseq",
    "_cmd_kinematics",
    "_cmd_list_models",
    "_cmd_optical_flow",
    "_cmd_pixel_freezing",
    "_cmd_pose_kinematics",
    "_cmd_pose_qc",
    "_cmd_power_analysis",
    "_cmd_quantize_pose",
    "_cmd_refine_timeline",
    "_cmd_register_mouse_parts",
    "_cmd_render_pose_video",
    "_cmd_repair_tracks",
    "_cmd_runtime_cli",
    "_cmd_segment_body_parts",
    "_cmd_social_hierarchy",
    "_cmd_split_arenas",
    "_cmd_study",
    "_cmd_swap_pose",
    "_cmd_sync_led",
    "_cmd_time_budget",
    "_cmd_track_bgsub",
    "_cmd_track_qc",
    "_cmd_tracking_stats",
    "_cmd_train_mouse_part_net",
    "_cmd_triangulate_3d",
    "_cmd_unified_report",
    "_cmd_update_check",
    "_cmd_update_rollback",
    "_cmd_update_run",
    "_cmd_usv_coupling",
    "_cmd_validate_agent_output",
    "_cmd_verify_bidirectional",
    "_cmd_vlm_keypoint_audit",
    "_cmd_vlm_keypoint_draft",
    "_cmd_zone_analysis",
    "_collect_root_command_help",
    "_configure_cli_logging",
    "_dispatch_agent_operator_command",
    "_dispatch_model_subcommand",
    "_dispatch_operator_commands",
    "_find_agent_config_plaintext_secret_paths",
    "_find_persisted_secret_keys",
    "_format_root_help",
    "_is_private_dir_mode",
    "_is_private_file_mode",
    "_mode_help_epilog",
    "_mode_octal",
    "_normalize_help_argv",
    "_parse_citation_fields",
    "_parse_float_csv",
    "_parse_input_size_arg",
    "_plugin_examples",
    "_plugin_help_description",
    "_root_help_epilog",
    "_summarize_action_help",
    "main",
]


# ---------------------------------------------------------------------------
# Service-bound behavior & track analytics wrappers
# ---------------------------------------------------------------------------


def _cmd_time_budget(args: argparse.Namespace) -> int:
    from annolid.services.behavior_analytics import run_behavior_time_budget_cli

    return _behavior_ops._cmd_time_budget(args, runner=run_behavior_time_budget_cli)


def _cmd_behavior_qc(args: argparse.Namespace) -> int:
    from annolid.services.behavior_analytics import run_behavior_qc_cli

    return _behavior_ops._cmd_behavior_qc(args, runner=run_behavior_qc_cli)


def _cmd_behavior_irr(args: argparse.Namespace) -> int:
    from annolid.services.behavior_analytics import run_behavior_irr_cli

    return _behavior_ops._cmd_behavior_irr(args, runner=run_behavior_irr_cli)


def _cmd_behavior_cohort(args: argparse.Namespace) -> int:
    from annolid.services.behavior_analytics import run_behavior_cohort_cli

    return _behavior_ops._cmd_behavior_cohort(args, runner=run_behavior_cohort_cli)


def _cmd_track_qc(args: argparse.Namespace) -> int:
    from annolid.services.track_analytics import run_track_qc_cli

    return _behavior_ops._cmd_track_qc(args, runner=run_track_qc_cli)


def _cmd_repair_tracks(args: argparse.Namespace) -> int:
    from annolid.services.track_analytics import run_track_repair_cli

    return _behavior_ops._cmd_repair_tracks(args, runner=run_track_repair_cli)


def _cmd_correct_pose_ids(args: argparse.Namespace) -> int:
    from annolid.services.track_analytics import run_cutie_pose_id_correction_cli

    return _behavior_ops._cmd_correct_pose_ids(
        args, runner=run_cutie_pose_id_correction_cli
    )


# ---------------------------------------------------------------------------
# Service-bound agent admin / workspace / eval / update / cron wrappers
# ---------------------------------------------------------------------------


def _cmd_agent_validate_tools(args: argparse.Namespace) -> int:
    from annolid.services.agent_tooling import validate_agent_tools

    return _agent_ops._cmd_agent_validate_tools(args, runner=validate_agent_tools)


def _cmd_agent_onboard(args: argparse.Namespace) -> int:
    from annolid.services.agent_cron import onboard_agent_workspace

    return _agent_ops._cmd_agent_onboard(args, runner=onboard_agent_workspace)


def _cmd_agent_status(args: argparse.Namespace) -> int:
    from annolid.services.agent_cron import get_agent_status

    return _agent_ops._cmd_agent_status(args, runner=get_agent_status)


def _cmd_agent_security_check(args: argparse.Namespace) -> int:
    from annolid.services.agent_admin import run_agent_security_check

    return _agent_ops._cmd_agent_security_check(args, runner=run_agent_security_check)


def _cmd_agent_security_audit(args: argparse.Namespace) -> int:
    from annolid.services.agent_admin import run_agent_security_audit

    return _agent_ops._cmd_agent_security_audit(args, runner=run_agent_security_audit)


def _cmd_agent_secrets_audit(args: argparse.Namespace) -> int:
    from annolid.services.agent_admin import audit_agent_secrets

    return _agent_ops._cmd_agent_secrets_audit(args, runner=audit_agent_secrets)


def _cmd_agent_secrets_set(args: argparse.Namespace) -> int:
    from annolid.services.agent_admin import set_agent_secret

    return _agent_ops._cmd_agent_secrets_set(args, runner=set_agent_secret)


def _cmd_agent_secrets_remove(args: argparse.Namespace) -> int:
    from annolid.services.agent_admin import remove_agent_secret

    return _agent_ops._cmd_agent_secrets_remove(args, runner=remove_agent_secret)


def _cmd_agent_secrets_migrate(args: argparse.Namespace) -> int:
    from annolid.services.agent_admin import migrate_agent_secrets

    return _agent_ops._cmd_agent_secrets_migrate(args, runner=migrate_agent_secrets)


def _cmd_agent_update(args: argparse.Namespace) -> int:
    from annolid.services.agent_update import run_legacy_agent_update

    return _agent_ops._cmd_agent_update(args, runner=run_legacy_agent_update)


def _cmd_agent_eval(args: argparse.Namespace) -> int:
    from annolid.services.agent_eval import run_agent_eval

    return _agent_ops._cmd_agent_eval(args, runner=run_agent_eval)


def _cmd_agent_eval_build_regression(args: argparse.Namespace) -> int:
    from annolid.services.agent_eval import build_agent_regression_eval

    return _agent_ops._cmd_agent_eval_build_regression(
        args, runner=build_agent_regression_eval
    )


def _cmd_agent_eval_gate(args: argparse.Namespace) -> int:
    from annolid.services.agent_eval import evaluate_agent_eval_gate

    return _agent_ops._cmd_agent_eval_gate(args, runner=evaluate_agent_eval_gate)


def _cmd_agent_skills_refresh(args: argparse.Namespace) -> int:
    from annolid.services.agent_workspace import refresh_agent_skills

    return _agent_ops._cmd_agent_skills_refresh(args, runner=refresh_agent_skills)


def _cmd_agent_skills_inspect(args: argparse.Namespace) -> int:
    from annolid.services.agent_workspace import inspect_agent_skills

    return _agent_ops._cmd_agent_skills_inspect(args, runner=inspect_agent_skills)


def _cmd_agent_skills_shadow(args: argparse.Namespace) -> int:
    from annolid.services.agent_workspace import shadow_agent_skills

    return _agent_ops._cmd_agent_skills_shadow(args, runner=shadow_agent_skills)


def _cmd_agent_feedback_add(args: argparse.Namespace) -> int:
    from annolid.services.agent_workspace import add_agent_feedback

    return _agent_ops._cmd_agent_feedback_add(args, runner=add_agent_feedback)


def _cmd_agent_memory_flush(args: argparse.Namespace) -> int:
    from annolid.services.agent_workspace import flush_agent_memory

    return _agent_ops._cmd_agent_memory_flush(args, runner=flush_agent_memory)


def _cmd_agent_memory_inspect(args: argparse.Namespace) -> int:
    from annolid.services.agent_workspace import inspect_agent_memory

    return _agent_ops._cmd_agent_memory_inspect(args, runner=inspect_agent_memory)


def _cmd_agent_acp_bridge(args: argparse.Namespace) -> int:
    from annolid.services.agent_bridge import run_agent_acp_bridge

    return _agent_ops._cmd_agent_acp_bridge(args, runner=run_agent_acp_bridge)


def _cmd_update_check(args: argparse.Namespace) -> int:
    from annolid.services.agent_update import check_for_agent_update

    return _agent_ops._cmd_update_check(args, runner=check_for_agent_update)


def _cmd_update_run(args: argparse.Namespace) -> int:
    from annolid.services.agent_update import run_agent_update

    return _agent_ops._cmd_update_run(args, runner=run_agent_update)


def _cmd_update_rollback(args: argparse.Namespace) -> int:
    from annolid.services.agent_update import rollback_agent_update

    return _agent_ops._cmd_update_rollback(args, runner=rollback_agent_update)


def _cmd_agent_cron_list(args: argparse.Namespace) -> int:
    from annolid.services.agent_cron import list_agent_cron_jobs

    return _agent_ops._cmd_agent_cron_list(args, runner=list_agent_cron_jobs)


def _cmd_agent_cron_add(args: argparse.Namespace) -> int:
    from annolid.services.agent_cron import add_agent_cron_job

    return _agent_ops._cmd_agent_cron_add(args, runner=add_agent_cron_job)


def _cmd_agent_cron_remove(args: argparse.Namespace) -> int:
    from annolid.services.agent_cron import remove_agent_cron_job

    return _agent_ops._cmd_agent_cron_remove(args, runner=remove_agent_cron_job)


def _cmd_agent_cron_enable(args: argparse.Namespace) -> int:
    from annolid.services.agent_cron import set_agent_cron_job_enabled

    return _agent_ops._cmd_agent_cron_enable(args, runner=set_agent_cron_job_enabled)


def _cmd_agent_cron_run(args: argparse.Namespace) -> int:
    from annolid.services.agent_cron import run_agent_cron_job

    return _agent_ops._cmd_agent_cron_run(args, runner=run_agent_cron_job)


# ---------------------------------------------------------------------------
# Dataset, frame-sampling, pose-interop, and DINO kpseg data handlers
# ---------------------------------------------------------------------------


def _cmd_collect_labels(args: argparse.Namespace) -> int:
    from annolid.datasets.labelme_collection import (
        DEFAULT_LABEL_INDEX_DIRNAME,
        DEFAULT_LABEL_INDEX_NAME,
        generate_labelme_spec_and_splits,
        index_labelme_dataset,
        normalize_labelme_sources,
        resolve_label_index_path,
    )

    dataset_root = Path(args.dataset_root).expanduser().resolve()
    index_file_default = str(
        Path(DEFAULT_LABEL_INDEX_DIRNAME) / DEFAULT_LABEL_INDEX_NAME
    )
    index_file = resolve_label_index_path(
        Path(getattr(args, "index_file", index_file_default)),
        dataset_root=dataset_root,
    )

    sources, missing_sources = normalize_labelme_sources([Path(p) for p in args.source])
    if missing_sources:
        print(
            "Warning: missing sources:\n" + "\n".join(f"- {p}" for p in missing_sources)
        )
    if not sources:
        print("No existing sources provided.")
        return 1

    summary = index_labelme_dataset(
        sources=sources,
        index_file=index_file,
        recursive=bool(args.recursive),
        include_empty=bool(args.include_empty),
        dedupe=not bool(args.allow_duplicates),
    )
    if bool(args.write_spec):
        raw_names = str(args.keypoint_names or "").strip()
        keypoint_names = [n.strip() for n in raw_names.split(",") if n.strip()] or None
        spec_result = generate_labelme_spec_and_splits(
            sources=sources,
            dataset_root=dataset_root,
            recursive=bool(args.recursive),
            include_empty=bool(args.include_empty),
            split_dir=str(args.split_dir or DEFAULT_LABEL_INDEX_DIRNAME),
            val_size=float(args.val_size),
            test_size=float(args.test_size),
            seed=int(args.seed),
            group_by=str(args.group_by),
            group_regex=(str(args.group_regex) if args.group_regex else None),
            keypoint_names=keypoint_names,
            kpt_dims=int(args.kpt_dims),
            infer_flip_idx=bool(args.infer_flip_idx),
            max_keypoint_files=int(args.max_keypoint_files),
            min_keypoint_count=int(args.min_keypoint_count),
            spec_path=Path(args.spec_path) if args.spec_path else None,
            source="annolid_cli",
        )
        summary.update(
            {
                "spec_path": spec_result.get("spec_path"),
                "split_counts": spec_result.get("split_counts"),
            }
        )
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_index_to_yolo(args: argparse.Namespace) -> int:
    from annolid.services.export import build_yolo_dataset_from_index

    kpt_dims = getattr(args, "kpt_dims", 3)
    include_visibility = (
        False
        if bool(getattr(args, "no_visibility", False))
        else (int(kpt_dims) == 3 if kpt_dims is not None else True)
    )
    pose_schema_arg = getattr(args, "pose_schema", None)
    summary = build_yolo_dataset_from_index(
        index_file=Path(args.index_file),
        output_dir=Path(args.output_dir),
        dataset_name=str(args.dataset_name),
        val_size=float(args.val_size),
        test_size=float(args.test_size),
        link_mode=str(args.link_mode),
        task=str(args.task),
        include_empty=bool(args.include_empty),
        include_visibility=include_visibility,
        pose_schema_path=Path(pose_schema_arg) if pose_schema_arg else None,
        seed=int(getattr(args, "seed", 0) or 0),
        group_by_source=bool(getattr(args, "group_by_source", False)),
        overwrite=not bool(getattr(args, "no_overwrite", False)),
        keep_staging=bool(args.keep_staging),
    )
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_import_deeplabcut_training_data(args: argparse.Namespace) -> int:
    from annolid.datasets.labelme_collection import index_labelme_dataset
    from annolid.domain import DeepLabCutTrainingImportConfig
    from annolid.services.export import import_deeplabcut_dataset

    source_dir = Path(args.source_dir).expanduser().resolve()
    labeled_data = Path(args.labeled_data)
    labeled_data = (
        labeled_data if labeled_data.is_absolute() else (source_dir / labeled_data)
    )

    summary = import_deeplabcut_dataset(
        DeepLabCutTrainingImportConfig(
            source_dir=source_dir,
            labeled_data_root=Path(args.labeled_data),
            instance_label=str(args.instance_label),
            overwrite=bool(args.overwrite),
            recursive=not bool(args.no_recursive),
        ),
        write_pose_schema=bool(args.write_pose_schema),
        pose_schema_out=Path(args.pose_schema_out) if args.pose_schema_out else None,
        pose_schema_preset=str(args.pose_schema_preset),
        instance_separator=str(args.instance_separator or "_"),
    )

    if bool(args.write_index):
        index_file = Path(args.index_file)
        if not index_file.is_absolute():
            index_file = source_dir / index_file
        index_summary = index_labelme_dataset(
            sources=[labeled_data],
            index_file=index_file,
            recursive=not bool(args.no_recursive),
            include_empty=False,
            dedupe=True,
        )
        summary["index_file"] = str(index_file)
        summary["index_summary"] = index_summary

    print(json.dumps(summary, indent=2))
    return 0


def _cmd_import_pose(args: argparse.Namespace) -> int:
    from annolid.datasets.labelme_collection import index_labelme_dataset
    from annolid.services.export import import_pose_dataset

    summary = import_pose_dataset(
        args.source,
        args.output_dir,
        source_format=str(args.format or "auto"),
        video_path=args.video,
        pose_schema_path=args.pose_schema,
        config_path=args.config,
        save_frames=not bool(args.no_save_frames),
        video_index=args.video_index,
        min_likelihood=args.min_likelihood,
        is_multi_animal=args.multi_animal,
        default_instance=str(args.instance_label or "mouse"),
        prefer_user_instances=not bool(args.keep_both_user_and_predicted),
        include_predicted=not bool(args.user_only),
        include_occluded=not bool(args.skip_occluded),
        write_pose_schema=not bool(args.no_pose_schema),
        pose_schema_preset=str(args.pose_schema_preset or "auto"),
        filename_prefix=args.filename_prefix,
        prefix_labels_with_instance=bool(args.prefix_instance_labels),
        instance_separator=str(args.instance_separator or "_"),
        overwrite=not bool(args.no_overwrite),
        recursive=not bool(args.no_recursive),
    )

    if bool(args.write_index):
        out_root = Path(
            summary.get("output_dir")
            or summary.get("labeled_data_root")
            or args.output_dir
        )
        index_file = (
            Path(args.index_file)
            if args.index_file
            else (out_root / "annolid_dataset.jsonl")
        )
        if not index_file.is_absolute():
            index_file = out_root / index_file
        index_summary = index_labelme_dataset(
            sources=[out_root],
            index_file=index_file,
            recursive=not bool(args.no_recursive),
            include_empty=False,
            dedupe=True,
        )
        summary["index_file"] = str(index_file)
        summary["index_summary"] = index_summary

    print(json.dumps(summary, indent=2))
    return 0


def _cmd_export_pose(args: argparse.Namespace) -> int:
    from annolid.services.export import export_pose_dataset

    multi_animal = args.multi_animal
    if bool(getattr(args, "single_animal", False)):
        multi_animal = False

    summary = export_pose_dataset(
        args.source,
        args.output,
        target_format=str(args.format),
        source_format=str(args.source_format or "auto"),
        pose_schema=args.pose_schema,
        video_path=args.video,
        scorer=str(args.scorer or "annolid"),
        multi_animal=multi_animal,
        video_name=args.video_name,
        copy_images=not bool(args.no_copy_images),
        embed_images=bool(args.embed_images),
        write_config_yaml=not bool(args.no_config_yaml),
        recursive=args.recursive,
        shape_mode=str(getattr(args, "shape_mode", "auto") or "auto"),
        fill_missing_frames=bool(getattr(args, "fill_missing_frames", False)),
        total_frames=getattr(args, "total_frames", None),
    )
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_extract_frames(args: argparse.Namespace) -> int:
    from annolid.services.frame_selection import (
        FrameSelectionConfig,
        get_task_profile,
        select_frames_for_labeling,
    )

    task_name = str(getattr(args, "task", None) or "general")
    profile = get_task_profile(task_name)
    feature_backend = str(getattr(args, "features", None) or "auto")

    backend_params: dict[str, object] = {}
    model_name = getattr(args, "model_name", None)
    if model_name:
        backend_params["model_name"] = str(model_name)
        backend_params["model_id"] = str(model_name)

    extract_images = not bool(getattr(args, "no_extract", False))
    min_gap = getattr(args, "min_gap", None)
    raw_max_candidates = getattr(args, "max_candidates", 600)
    raw_algo = getattr(args, "algo", None)
    algo = str(raw_algo) if raw_algo is not None else profile.default_algo
    raw_num_frames = getattr(args, "num_frames", None)
    num_frames = (
        int(raw_num_frames)
        if raw_num_frames is not None
        else int(profile.default_num_frames)
    )
    raw_exclude_labeled = getattr(args, "exclude_labeled", None)
    exclude_labeled = (
        bool(raw_exclude_labeled)
        if raw_exclude_labeled is not None
        else (bool(profile.exclude_labeled) if profile.key != "general" else False)
    )
    raw_include_boundaries = getattr(args, "include_boundaries", None)
    include_boundaries = (
        bool(raw_include_boundaries) if raw_include_boundaries is not None else None
    )
    cfg = FrameSelectionConfig(
        task=profile.key,
        algo=algo,
        num_frames=num_frames,
        feature_backend=feature_backend,
        backend_params=backend_params,
        extract_images=extract_images,
        output_dir=args.output,
        annotation_dir=getattr(args, "annotation_dir", None),
        image_format=str(args.image_format or "png"),
        start_seconds=args.start_seconds,
        end_seconds=args.end_seconds,
        max_candidates=(
            int(raw_max_candidates) if raw_max_candidates is not None else 600
        ),
        min_frame_gap=int(min_gap) if min_gap is not None else None,
        exclude_labeled=exclude_labeled,
        seed_from_labeled=exclude_labeled,
        filter_blur=not bool(getattr(args, "no_filter_blur", False)),
        include_boundaries=include_boundaries,
        query_text=getattr(args, "query_text", None),
        embedding_index_path=getattr(args, "embedding_index", None),
        seed=int(args.seed),
    )
    res = select_frames_for_labeling(args.video, config=cfg)
    if bool(getattr(args, "json", False)):
        print(json.dumps(res.to_dict(), indent=2))
    elif res.extract_images:
        print(
            f"Extracted {len(res.saved_paths)} frame(s) ({res.task}/{res.algo}/{res.feature_backend}) from "
            f"{res.video_path} -> {res.output_dir}"
        )
    else:
        print(
            f"Selected {len(res.selected_items)} frame(s) ({res.task}/{res.algo}/{res.feature_backend}) "
            f"without extracting images -> queue manifest: {res.manifest_path}"
        )
    return 0


def _cmd_extract_outliers(args: argparse.Namespace) -> int:
    from annolid.data.frame_sampling import extract_pose_outlier_frames

    res = extract_pose_outlier_frames(
        args.source,
        args.video,
        args.output,
        source_format=str(args.source_format or "auto"),
        pose_schema=args.pose_schema,
        num_frames=int(args.num_frames),
        min_frame_gap=int(args.min_frame_gap),
        min_confidence=float(args.min_confidence),
        jump_threshold_px=args.jump_threshold,
        jump_mad_multiplier=float(args.jump_mad),
        max_edge_stretch_ratio=float(args.max_edge_stretch),
        min_edge_shrink_ratio=float(args.min_edge_shrink),
        expected_instances=args.expected_instances,
        include_predictions=not bool(args.no_predictions),
    )
    if bool(getattr(args, "json", False)):
        print(json.dumps(res.to_dict(), indent=2))
    else:
        print(
            f"Extracted {res.frames_extracted} outlier frame(s) "
            f"(out of {res.outliers_found} flagged / {res.frames_evaluated} evaluated) "
            f"-> {res.output_dir}"
        )
        print(f"Manifest: {res.manifest_path}")
    return 0


def _cmd_dino_kpseg_embeddings(args: argparse.Namespace) -> int:
    from annolid.segmentation.dino_kpseg.tensorboard_embeddings import main as tb_main

    argv: list[str] = []
    argv.extend(["--data", str(args.data)])
    argv.extend(["--split", str(args.split)])
    if args.weights:
        argv.extend(["--weights", str(args.weights)])
    if args.model_name:
        argv.extend(["--model-name", str(args.model_name)])
    if args.short_side is not None:
        argv.extend(["--short-side", str(int(args.short_side))])
    if args.layers:
        argv.extend(["--layers", str(args.layers)])
    if args.device:
        argv.extend(["--device", str(args.device)])
    argv.extend(["--radius-px", str(float(args.radius_px))])
    argv.extend(["--mask-type", str(args.mask_type)])
    if args.heatmap_sigma is not None:
        argv.extend(["--heatmap-sigma", str(float(args.heatmap_sigma))])
    argv.extend(["--instance-mode", str(args.instance_mode)])
    argv.extend(["--bbox-scale", str(float(args.bbox_scale))])
    if bool(args.no_cache):
        argv.append("--no-cache")
    argv.extend(["--max-images", str(int(args.max_images))])
    argv.extend(["--max-patches", str(int(args.max_patches))])
    argv.extend(["--per-image-per-keypoint", str(int(args.per_image_per_keypoint))])
    argv.extend(["--pos-threshold", str(float(args.pos_threshold))])
    if bool(args.add_negatives):
        argv.append("--add-negatives")
    argv.extend(["--neg-threshold", str(float(args.neg_threshold))])
    argv.extend(["--negatives-per-image", str(int(args.negatives_per_image))])
    argv.extend(["--crop-px", str(int(args.crop_px))])
    argv.extend(["--sprite-border-px", str(int(args.sprite_border_px))])
    argv.extend(["--seed", str(int(args.seed))])
    if args.output:
        argv.extend(["--output", str(args.output)])
    if args.runs_root:
        argv.extend(["--runs-root", str(args.runs_root)])
    if args.run_name:
        argv.extend(["--run-name", str(args.run_name)])
    return int(tb_main(argv))


def _cmd_dino_kpseg_audit(args: argparse.Namespace) -> int:
    from annolid.segmentation.dino_kpseg.dataset_tools import audit_yolo_pose_dataset

    report = audit_yolo_pose_dataset(
        Path(args.data).expanduser().resolve(),
        split=str(args.split),
        max_images=(int(args.max_images) if args.max_images is not None else None),
        seed=int(args.seed),
        instance_mode=str(args.instance_mode),
        bbox_scale=float(args.bbox_scale),
    )
    if args.out:
        from annolid.utils.atomic_io import atomic_write_json

        out_path = Path(args.out).expanduser().resolve()
        atomic_write_json(out_path, report, indent=2)
    else:
        print(json.dumps(report, indent=2))
    return 0


def _cmd_dino_kpseg_split(args: argparse.Namespace) -> int:
    from annolid.segmentation.dino_kpseg.dataset_tools import stratified_split

    summary = stratified_split(
        Path(args.data).expanduser().resolve(),
        output_dir=Path(args.output),
        val_size=float(args.val_size),
        seed=int(args.seed),
        group_by=str(args.group_by),
        group_regex=str(args.group_regex) if args.group_regex else None,
        include_val=bool(args.include_val),
    )
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_dino_kpseg_precompute(args: argparse.Namespace) -> int:
    from annolid.segmentation.dino_kpseg.cli_utils import parse_layers
    from annolid.segmentation.dino_kpseg.dataset_tools import precompute_features

    layers = parse_layers(str(args.layers))
    summary = precompute_features(
        data_yaml=Path(args.data).expanduser().resolve(),
        model_name=str(args.model_name),
        short_side=int(args.short_side),
        layers=layers,
        device=(str(args.device).strip() if args.device else None),
        split=str(args.split),
        instance_mode=str(args.instance_mode),
        bbox_scale=float(args.bbox_scale),
        cache_dir=(
            Path(args.cache_dir).expanduser().resolve() if args.cache_dir else None
        ),
        cache_dtype=str(args.cache_dtype),
    )
    print(json.dumps(summary, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Parser construction, operator/model dispatch, and entrypoint
# ---------------------------------------------------------------------------


def _dispatch_agent_operator_command(argv: list[str]) -> Optional[int]:
    """Dispatch nested ``annolid-run agent <group> <action> ...`` operator commands."""
    return _agent_ops._dispatch_agent_operator_command(
        argv, cli_module=sys.modules[__name__]
    )


def _dispatch_operator_commands(argv: list[str]) -> Optional[int]:
    return _agent_ops._dispatch_operator_commands(
        argv, cli_module=sys.modules[__name__]
    )


def _build_root_parser() -> argparse.ArgumentParser:
    return _parser_builders.build_root_parser(cli_module=sys.modules[__name__])


def _dispatch_model_subcommand(
    *,
    base_args: argparse.Namespace,
    argv: list[str],
) -> int:
    from annolid.engine.registry import get_model

    model_name = str(base_args.model)
    plugin = get_model(model_name)

    mode = base_args._handler
    if mode == "train":
        if not plugin.__class__.supports_train():
            raise SystemExit(f"Model {model_name!r} does not support training.")
        p = argparse.ArgumentParser(
            prog=f"annolid-run train {model_name}",
            epilog=_plugin_examples(plugin, mode="train", model_name=model_name),
            formatter_class=_AnnolidHelpFormatter,
        )
        plugin.add_train_args(p)
        if not any(
            "--run-config" in (getattr(a, "option_strings", ()) or ())
            for a in getattr(p, "_actions", ())
        ):
            p.add_argument(
                "--run-config",
                default=None,
                help="Optional YAML run config file; explicit CLI flags override config values.",
            )
        p.description = _plugin_help_description(
            mode="train",
            model_name=model_name,
            plugin_description=str(getattr(plugin, "description", "") or ""),
            parser=p,
            help_sections=plugin.get_help_sections("train"),
        )
        if base_args.help_model:
            p.print_help()
            return 0
        from annolid.engine.run_config import expand_argv_with_run_config

        resolved_argv = expand_argv_with_run_config(
            parser=p,
            argv=argv,
            model_name=model_name,
            mode="train",
        )
        args = p.parse_args(list(resolved_argv))
        get_caps = getattr(plugin, "get_required_capabilities", None)
        if callable(get_caps):
            from annolid.infrastructure.capabilities import ensure_capability

            for cap_name in get_caps("train"):
                ensure_capability(
                    cap_name,
                    reason=f"annolid-run train {model_name}",
                )
        return int(plugin.train(args))

    if mode == "predict":
        if not plugin.__class__.supports_predict():
            raise SystemExit(f"Model {model_name!r} does not support inference.")
        p = argparse.ArgumentParser(
            prog=f"annolid-run predict {model_name}",
            epilog=_plugin_examples(plugin, mode="predict", model_name=model_name),
            formatter_class=_AnnolidHelpFormatter,
        )
        plugin.add_predict_args(p)
        if not any(
            "--run-config" in (getattr(a, "option_strings", ()) or ())
            for a in getattr(p, "_actions", ())
        ):
            p.add_argument(
                "--run-config",
                default=None,
                help="Optional YAML run config file; explicit CLI flags override config values.",
            )
        p.description = _plugin_help_description(
            mode="predict",
            model_name=model_name,
            plugin_description=str(getattr(plugin, "description", "") or ""),
            parser=p,
            help_sections=plugin.get_help_sections("predict"),
        )
        if base_args.help_model:
            p.print_help()
            return 0
        from annolid.engine.run_config import expand_argv_with_run_config

        resolved_argv = expand_argv_with_run_config(
            parser=p,
            argv=argv,
            model_name=model_name,
            mode="predict",
        )
        args = p.parse_args(list(resolved_argv))
        get_caps = getattr(plugin, "get_required_capabilities", None)
        if callable(get_caps):
            from annolid.infrastructure.capabilities import ensure_capability

            for cap_name in get_caps("predict"):
                ensure_capability(
                    cap_name,
                    reason=f"annolid-run predict {model_name}",
                )
        return int(plugin.predict(args))

    raise SystemExit(f"Unknown mode: {mode}")


def _configure_cli_logging() -> None:
    from annolid.utils.logger import configure_logging

    try:
        configure_logging(enable_file_logging=True)
    except TypeError:
        configure_logging()


def _normalize_help_argv(argv: list[str]) -> list[str]:
    if not argv:
        return argv
    first = str(argv[0] or "").strip().lower()
    if first != "help":
        return argv
    if len(argv) == 1:
        return ["--help"]
    topic = [str(part) for part in argv[1:] if str(part).strip()]
    if not topic:
        return ["--help"]
    if topic[0] in {"annolid-run", "annolid", "cli"}:
        if len(topic) == 1:
            return ["--help"]
        topic = topic[1:]
    if len(topic) >= 2 and topic[0] in {"train", "predict"}:
        return [topic[0], topic[1], "--help-model"]
    return [*topic, "--help"]


def main(argv: Optional[list[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    argv = _normalize_help_argv(argv)
    if (
        len(argv) >= 3
        and argv[0] in {"train", "predict"}
        and not str(argv[1]).startswith("-")
        and any(tok in {"-h", "--help"} for tok in argv[2:])
    ):
        argv = [argv[0], argv[1], "--help-model"]
    if not argv or argv in (["--help"], ["-h"]):
        p = _build_root_parser()
        print(_format_root_help(p), end="")
        return 0
    _configure_cli_logging()
    operator_rc = _dispatch_operator_commands(argv)
    if operator_rc is not None:
        return int(operator_rc)
    p = _build_root_parser()
    args, rest = p.parse_known_args(argv)

    handler = getattr(args, "_handler", None)
    if callable(handler):
        if rest:
            p.error(f"unrecognized arguments: {' '.join(rest)}")
        return int(handler(args))

    if handler not in {"train", "predict"} or not hasattr(args, "model"):
        p.print_help()
        return 2

    return _dispatch_model_subcommand(base_args=args, argv=rest)


if __name__ == "__main__":
    raise SystemExit(main())
