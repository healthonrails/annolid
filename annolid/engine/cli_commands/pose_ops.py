"""Pose evaluation, filtering, ID correction, rendering, benchmarking, quantization, and 3D CLI handlers."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Optional

__all__ = [
    "_cmd_benchmark_pose",
    "_cmd_correct_pose_ids",
    "_cmd_eval_pose",
    "_cmd_filter_pose",
    "_cmd_pose_kinematics",
    "_cmd_pose_qc",
    "_cmd_quantize_pose",
    "_cmd_render_pose_video",
    "_cmd_swap_pose",
    "_cmd_triangulate_3d",
    "_collect_calibration_rgbs",
    "_parse_float_csv",
    "_parse_input_size_arg",
]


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
