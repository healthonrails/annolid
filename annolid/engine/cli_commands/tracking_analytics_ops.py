"""Trajectory kinematics, zones, track QC/repair, body-part, and timing CLI handlers."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Callable, Optional

__all__ = [
    "_cmd_benchmark_body_parts",
    "_cmd_body_part_ethogram",
    "_cmd_check_timing",
    "_cmd_gap_report",
    "_cmd_kinematics",
    "_cmd_register_mouse_parts",
    "_cmd_repair_tracks",
    "_cmd_segment_body_parts",
    "_cmd_track_qc",
    "_cmd_tracking_stats",
    "_cmd_train_mouse_part_net",
    "_cmd_unified_report",
    "_cmd_verify_bidirectional",
    "_cmd_zone_analysis",
]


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
