"""VLM keypoint drafting/auditing and classic freezing/bgsub CLI handlers."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Optional

__all__ = [
    "_cmd_calibrate_freezing",
    "_cmd_pixel_freezing",
    "_cmd_track_bgsub",
    "_cmd_vlm_keypoint_audit",
    "_cmd_vlm_keypoint_draft",
    "_parse_crop_arg",
    "_parse_grid_arg",
]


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
