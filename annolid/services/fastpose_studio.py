"""Framework-agnostic orchestration and reporting service for Annolid FastPose Studio.

Coordinates FastPose dataset/video inspection, model discovery, background-safe
training (with temporal splits, validation evaluation, ONNX export, and QDQ INT8
quantization), batched inference & temporal post-processing, head-to-head
benchmarking, and self-contained HTML5/Markdown/JSON/CSV results reports.

This module keeps all optional ML dependencies (``torch``, ``onnx``,
``onnxruntime``, ``scipy``) strictly lazy-imported so ``annolid[gui]`` and
frozen desktop bundles remain lean.
"""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from annolid.services.fastpose_studio_export import (
    _sample_calibration_rgb as _sample_calibration_rgb,
    export_and_quantize_fastpose_model as export_and_quantize_fastpose_model,
    postprocess_fastpose_predictions as postprocess_fastpose_predictions,
    run_fastpose_studio_benchmark as run_fastpose_studio_benchmark,
)
from annolid.services.fastpose_studio_inspect import (
    _detect_perf_cores as _detect_perf_cores,
    _estimate_median_animal_span_frac as _estimate_median_animal_span_frac,
    _is_image_file as _is_image_file,
    _is_video_file as _is_video_file,
    _parse_input_size as _parse_input_size,
    _sample_native_hw as _sample_native_hw,
    detect_fastpose_hardware_summary as detect_fastpose_hardware_summary,
    discover_fastpose_models as discover_fastpose_models,
    generate_fastpose_demo_dataset as generate_fastpose_demo_dataset,
    inspect_fastpose_checkpoint as inspect_fastpose_checkpoint,
    inspect_fastpose_source as inspect_fastpose_source,
)
from annolid.services.fastpose_studio_models import (
    FASTPOSE_PRESETS as FASTPOSE_PRESETS,
    FastPoseHardwareSummary as FastPoseHardwareSummary,
    FastPoseModelInfo as FastPoseModelInfo,
    FastPoseSourceSummary as FastPoseSourceSummary,
    FastPoseStudioBenchmarkOutcome as FastPoseStudioBenchmarkOutcome,
    FastPoseStudioBenchmarkRequest as FastPoseStudioBenchmarkRequest,
    FastPoseStudioExportOutcome as FastPoseStudioExportOutcome,
    FastPoseStudioInferOutcome as FastPoseStudioInferOutcome,
    FastPoseStudioInferRequest as FastPoseStudioInferRequest,
    FastPoseStudioProcessOutcome as FastPoseStudioProcessOutcome,
    FastPoseStudioProcessRequest as FastPoseStudioProcessRequest,
    FastPoseStudioTrainOutcome as FastPoseStudioTrainOutcome,
    FastPoseStudioTrainRequest as FastPoseStudioTrainRequest,
    _IMAGE_EXTS as _IMAGE_EXTS,
    _VIDEO_EXTS as _VIDEO_EXTS,
)
from annolid.services.fastpose_studio_reports import (
    FastPoseStudioReportOutcome as FastPoseStudioReportOutcome,
    FastPoseStudioReportRequest as FastPoseStudioReportRequest,
    _build_fastpose_html_report as _build_fastpose_html_report,
    _build_fastpose_markdown_report as _build_fastpose_markdown_report,
    _fmt_opt as _fmt_opt,
    _render_benchmark_bar_svg as _render_benchmark_bar_svg,
    _render_per_keypoint_bar_svg as _render_per_keypoint_bar_svg,
    _render_training_curve_svg as _render_training_curve_svg,
    generate_fastpose_results_report as generate_fastpose_results_report,
)
from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.runs import allocate_run_dir, shared_runs_root

logger = logging.getLogger(__name__)

__all__ = [
    "FASTPOSE_PRESETS",
    "FastPoseHardwareSummary",
    "FastPoseModelInfo",
    "FastPoseSourceSummary",
    "FastPoseStudioBenchmarkOutcome",
    "FastPoseStudioBenchmarkRequest",
    "FastPoseStudioExportOutcome",
    "FastPoseStudioInferOutcome",
    "FastPoseStudioInferRequest",
    "FastPoseStudioProcessOutcome",
    "FastPoseStudioProcessRequest",
    "FastPoseStudioReportOutcome",
    "FastPoseStudioReportRequest",
    "FastPoseStudioTrainOutcome",
    "FastPoseStudioTrainRequest",
    "detect_fastpose_hardware_summary",
    "discover_fastpose_models",
    "export_and_quantize_fastpose_model",
    "generate_fastpose_demo_dataset",
    "generate_fastpose_results_report",
    "inspect_fastpose_checkpoint",
    "inspect_fastpose_source",
    "postprocess_fastpose_predictions",
    "run_fastpose_studio_benchmark",
    "run_fastpose_studio_inference",
    "run_fastpose_studio_training",
]


# ---------------------------------------------------------------------------
# Training Orchestration
# ---------------------------------------------------------------------------
def _subset_gt_pose_dataset(
    samples: Sequence[Any],
    schema: Any,
    *,
    multi_animal: bool,
) -> Any:
    from annolid.annotation.keypoint_visibility import KeypointVisibility
    from annolid.annotation.pose_interop.model import (
        PoseDataset,
        PoseFrame,
        PoseInstance,
        PosePoint,
    )

    frames = []
    kp_names = list(schema.keypoints)
    for s in samples:
        insts = []
        kps_arr = s.keypoints_xyv
        for i_idx in range(kps_arr.shape[0]):
            kp_dict = {}
            for ki, kn in enumerate(kp_names):
                vis = float(kps_arr[i_idx, ki, 2])
                if vis > 0.0:
                    kp_dict[kn] = PosePoint(
                        x=float(kps_arr[i_idx, ki, 0]),
                        y=float(kps_arr[i_idx, ki, 1]),
                        visibility=int(KeypointVisibility.VISIBLE),
                        score=1.0,
                    )
            if kp_dict:
                insts.append(
                    PoseInstance(
                        instance_name=f"gt_{i_idx + 1}",
                        keypoints=kp_dict,
                        track_id=i_idx + 1,
                        score=1.0,
                        is_predicted=False,
                    )
                )
        frames.append(
            PoseFrame(
                frame_index=int(s.frame_index),
                instances=insts,
                image_path=s.image_path.name if s.image_path else "",
            )
        )
    return PoseDataset(
        frames=frames,
        keypoints=kp_names,
        edges=list(schema.base_edges()),
        symmetry_pairs=list(schema.symmetry_pairs),
        multi_animal=multi_animal,
        source_format="fastpose_val_gt",
    )


def _build_train_config_from_request(
    request: FastPoseStudioTrainRequest,
    *,
    in_hw: Tuple[int, int],
    inferred_mode: str,
) -> Any:
    """Construct a validated ``FastPoseTrainConfig`` from a studio training request."""
    from annolid.pose.dataset import PoseAugmentConfig
    from annolid.pose.trainer import FastPoseTrainConfig

    aug_cfg = PoseAugmentConfig(
        anisotropic_scale_jitter=float(request.anisotropic_scale_jitter or 0.0),
        local_contrast_prob=float(request.local_contrast_prob or 0.0),
        polarity_invert_prob=float(request.polarity_invert_prob or 0.0),
        bg_washout_prob=float(request.bg_washout_prob or 0.0),
    )
    is_multi = inferred_mode == "multi"
    is_single = inferred_mode == "single"
    raw_stride = int(request.kp_stride) if request.kp_stride is not None else 2
    eff_kp_stride = (
        2 if (is_single and request.predict_scale and raw_stride == 4) else raw_stride
    )
    eff_single_v4 = bool(request.single_v4_loss) and is_single
    eff_compact = bool(request.compact_heads) and is_single
    eff_fuse_s32 = (
        bool(request.fuse_hrnet_s32)
        and str(request.backbone).strip().lower() == "hrnet_w18_small_v2"
    )
    return FastPoseTrainConfig(
        variant=str(request.variant),
        backbone=str(request.backbone),
        pretrained=bool(request.pretrained),
        mode=str(request.mode),
        input_size=in_hw,
        kp_stride=eff_kp_stride,
        use_sppf=bool(request.use_sppf),
        bone_loss_weight=request.bone_loss_weight,
        auto_orient_augment=bool(request.auto_orient_augment),
        epochs=max(1, int(request.epochs)),
        batch_size=max(1, int(request.batch_size)),
        lr=float(request.lr),
        device=str(request.device or "auto"),
        seed=int(request.seed),
        val_fraction=float(request.val_fraction),
        augment=aug_cfg,
        early_stop_patience=max(0, int(request.early_stop_patience)),
        export_onnx=bool(request.export_onnx),
        preprocess_mode=str(request.preprocess_mode or "standard"),
        kp_offset_max=float(request.kp_offset_max),
        predict_scale=bool(request.predict_scale) and is_multi,
        fuse_hrnet_s32=eff_fuse_s32,
        subpixel_mode=str(request.subpixel_mode or "dark"),
        unbiased_gaussian=bool(request.unbiased_gaussian),
        center_mode=str(request.center_mode or "bbox") if is_multi else "bbox",
        scale_normalized_loss=bool(request.scale_normalized_loss) and is_multi,
        oks_weight=float(request.oks_weight or 0.0) if is_multi else 0.0,
        scale_weight=float(request.scale_weight or 0.0) if is_multi else 0.0,
        select_best_on_val=bool(request.select_best_on_val),
        init_weights=str(request.init_weights).strip()
        if request.init_weights
        else None,
        init_mode=str(request.init_mode or "finetune"),
        memory_replay=bool(request.memory_replay),
        replay_threshold=float(request.replay_threshold),
        balanced_group_sampling=bool(request.balanced_group_sampling),
        head_act=(
            str(request.head_act or "silu")
            if is_single or str(request.head_act or "silu").lower() != "relu"
            else "silu"
        ),
        use_repvgg_heads=bool(request.use_repvgg_heads),
        compact_heads=eff_compact,
        single_v4_loss=eff_single_v4,
        adaptive_ema=bool(request.adaptive_ema),
        teacher_weights=str(request.teacher_weights).strip()
        if request.teacher_weights
        else None,
        distill_weight=float(request.distill_weight),
        distill_cwd_weight=float(request.distill_cwd_weight),
        distill_flip_tta=bool(request.distill_flip_tta),
    )


def _maybe_quantize_trained_onnx(
    request: FastPoseStudioTrainRequest,
    *,
    onnx_path: Optional[Path],
    out_dir: Path,
    tr_samples: Sequence[Any],
    va_samples: Sequence[Any],
    cancelled: bool,
    warnings_list: List[str],
) -> Tuple[Optional[float], Optional[Path], Optional[float]]:
    """Optionally quantize freshly exported ONNX FP32 to leaf-head-protected static INT8."""
    fp32_mb: Optional[float] = None
    int8_path: Optional[Path] = None
    int8_mb: Optional[float] = None
    if onnx_path is None or not onnx_path.is_file():
        if request.export_onnx and not cancelled:
            warnings_list.append(
                "ONNX export was skipped or failed (ensure the optional `onnx` package is installed)."
            )
        return fp32_mb, int8_path, int8_mb

    fp32_mb = round(float(onnx_path.stat().st_size) / (1024.0 * 1024.0), 3)
    if not request.quantize_int8 or cancelled:
        return fp32_mb, int8_path, int8_mb

    if (
        str(request.backbone).lower() == "mobilenet_v3_small"
        and not request.exclude_sensitive_int8_ops
    ):
        warnings_list.append(
            "MobileNetV3-Small static PTQ A8W8 degrades SE/Hardswish activations; keeping FP32 ONNX. "
            "Run 12-ep CLE + STE QAT A8W8 in Tab 3 (or `annolid-run quantize-pose --qat-epochs 12`) for 0.57 MB @ 271–306 FPS."
        )
        return fp32_mb, int8_path, int8_mb

    if (
        importlib.util.find_spec("onnx") is None
        or importlib.util.find_spec("onnxruntime") is None
    ):
        warnings_list.append(
            "INT8 quantization skipped (requires both onnx and onnxruntime)."
        )
        return fp32_mb, int8_path, int8_mb

    try:
        import cv2
        from annolid.pose.export import quantize_fastpose_onnx_int8

        if str(request.backbone).lower() == "mobilenet_v3_small":
            warnings_list.append(
                "Note: MobileNetV3-Small QDQ INT8 runs with sensitive SE/Hardswish ops excluded."
            )
        calib_imgs = []
        for pool in (tr_samples[:48], va_samples[:48]):
            for s in pool:
                if s.image_rgb is not None:
                    calib_imgs.append(s.image_rgb)
                elif s.image_path is not None and s.image_path.is_file():
                    bgr = cv2.imread(str(s.image_path), cv2.IMREAD_COLOR)
                    if bgr is not None:
                        calib_imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if calib_imgs:
                break
        if calib_imgs:
            int8_path = quantize_fastpose_onnx_int8(
                onnx_path,
                out_dir / "best_int8.onnx",
                calibration_images_rgb=calib_imgs,
                exclude_sensitive_ops=bool(request.exclude_sensitive_int8_ops),
                exclude_heads_only=bool(
                    request.exclude_heads_only_int8
                    and not request.exclude_sensitive_int8_ops
                ),
            )
            int8_mb = round(float(int8_path.stat().st_size) / (1024.0 * 1024.0), 3)
    except Exception as exc:
        warnings_list.append(f"INT8 quantization skipped: {exc}")
    return fp32_mb, int8_path, int8_mb


def run_fastpose_studio_training(
    request: FastPoseStudioTrainRequest,
    *,
    progress_callback: Optional[Callable[[int, int, Dict[str, float]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> FastPoseStudioTrainOutcome:
    """Run full FastPose Studio training: load -> split -> train -> eval -> export/INT8."""
    from annolid.pose.dataset import (
        infer_pose_metadata,
        load_pose_samples,
        load_video_pose_samples,
        split_pose_samples,
        split_pose_samples_temporal,
    )
    from annolid.pose.trainer import train_fastpose

    src = Path(request.data_source).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Training source not found: {src}")

    if request.output_dir:
        out_dir = Path(request.output_dir).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        run_label = request.run_name or src.stem
        out_dir = allocate_run_dir(
            task="fast_pose",
            model=f"{request.backbone}_{request.variant}",
            runs_root=shared_runs_root(),
            run_name=run_label,
        )

    warnings_list: List[str] = []
    if _is_video_file(src):
        all_samples, schema, _gt = load_video_pose_samples(
            src,
            pose_schema=request.pose_schema,
            max_samples=max(16, int(request.max_video_samples)),
        )
        if not all_samples:
            raise ValueError(f"No valid pose samples found in: {src}")
        tr_samples, va_samples = split_pose_samples_temporal(
            all_samples,
            val_fraction=float(request.val_fraction),
            gap_fraction=float(request.gap_fraction),
        )
    else:
        all_samples, schema = load_pose_samples(
            src,
            pose_schema=request.pose_schema,
            include_negative_frames=True,
        )
        if not all_samples:
            raise ValueError(f"No valid pose samples found in: {src}")
        if request.temporal_split and len(all_samples) >= 12:
            tr_samples, va_samples = split_pose_samples_temporal(
                all_samples,
                val_fraction=float(request.val_fraction),
                gap_fraction=float(request.gap_fraction),
            )
        else:
            tr_samples, va_samples = split_pose_samples(
                all_samples,
                val_fraction=float(request.val_fraction),
                seed=int(request.seed),
            )

    inferred_mode, _kps, _edges, _sym = infer_pose_metadata(
        tr_samples + va_samples, schema, requested_mode=request.mode
    )
    native_hw = _sample_native_hw(tr_samples[:4] or va_samples[:4])
    target_long = (
        384
        if (inferred_mode == "multi" and native_hw and max(native_hw) >= 640)
        else 256
    )
    in_hw = _parse_input_size(
        request.input_size, native_hw=native_hw, target_long_side=target_long
    )

    train_cfg = _build_train_config_from_request(
        request, in_hw=in_hw, inferred_mode=inferred_mode
    )

    res = train_fastpose(
        None,
        out_dir,
        config=train_cfg,
        pose_schema=schema,
        train_samples=tr_samples,
        val_samples=va_samples,
        progress_callback=progress_callback,
        cancel_event=cancel_event,
    )

    fp32_mb, int8_path, int8_mb = _maybe_quantize_trained_onnx(
        request,
        onnx_path=res.onnx_path,
        out_dir=out_dir,
        tr_samples=tr_samples,
        va_samples=va_samples,
        cancelled=bool(res.cancelled),
        warnings_list=warnings_list,
    )

    val_eval_dict: Optional[Dict[str, Any]] = None
    val_fps_b1: Optional[float] = None
    val_fps_b8: Optional[float] = None
    if request.run_val_eval and va_samples and not res.cancelled:
        try:
            from annolid.pose.predictor import FastPosePredictor
            from annolid.postprocessing.pose_evaluation import (
                evaluate_pose_predictions,
            )

            pred = FastPosePredictor(
                res.best_checkpoint,
                backend="torch",
                device=str(request.device or "auto"),
            )
            pred_ds, t_b1 = pred.predict_samples(va_samples, batch_size=1)
            _pred_b8, t_b8 = pred.predict_samples(va_samples, batch_size=8)
            val_fps_b1 = round(float(t_b1["fps"]), 2)
            val_fps_b8 = round(float(t_b8["fps"]), 2)
            gt_val = _subset_gt_pose_dataset(
                va_samples, schema, multi_animal=(res.config.mode == "multi")
            )
            ev = evaluate_pose_predictions(gt_val, pred_ds, pose_schema=schema)
            val_eval_dict = ev.to_dict()
            val_eval_dict["val_fps_b1"] = val_fps_b1
            val_eval_dict["val_fps_b8"] = val_fps_b8
            atomic_write_json(out_dir / "val_evaluation.json", val_eval_dict, indent=2)
        except Exception as exc:
            warnings_list.append(f"Post-training validation eval failed: {exc}")

    return FastPoseStudioTrainOutcome(
        output_dir=str(out_dir),
        best_checkpoint=str(res.best_checkpoint),
        last_checkpoint=str(res.last_checkpoint),
        onnx_path=str(res.onnx_path) if res.onnx_path is not None else None,
        int8_onnx_path=str(int8_path) if int8_path is not None else None,
        pose_schema_path=str(res.pose_schema_path),
        backbone=str(res.config.backbone),
        mode=str(res.config.mode),
        input_size=tuple(res.config.input_size),
        num_parameters=int(res.num_parameters),
        epochs_trained=int(res.epochs_trained),
        best_epoch=int(res.best_epoch),
        best_val_loss=float(res.best_val_loss),
        best_val_rmse_px=res.best_val_rmse_px,
        train_seconds=float(res.train_seconds),
        cancelled=bool(res.cancelled),
        history=tuple(res.history),
        val_eval=val_eval_dict,
        fp32_size_mb=fp32_mb,
        int8_size_mb=int8_mb,
        val_fps_b1=val_fps_b1,
        val_fps_b8=val_fps_b8,
        warnings=tuple(warnings_list),
    )


# ---------------------------------------------------------------------------
# Inference & Post-Processing Orchestration
# ---------------------------------------------------------------------------
def run_fastpose_studio_inference(
    request: FastPoseStudioInferRequest,
    *,
    progress_callback: Optional[Callable[[int, int, Dict[str, float]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> FastPoseStudioInferOutcome:
    """Run FastPose inference on video, image directory, or single image + optional post-processing."""
    from annolid.pose.predictor import FastPosePredictor

    inp = Path(request.input_path).expanduser().resolve()
    if not inp.exists():
        raise FileNotFoundError(f"Inference input not found: {inp}")
    out_dir = Path(request.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    predictor = FastPosePredictor(
        request.weights_path,
        backend=str(request.backend or "auto"),
        device=str(request.device or "auto"),
        ort_provider=str(request.ort_provider or "auto"),
        ort_num_threads=(
            int(request.ort_num_threads)
            if request.ort_num_threads is not None and int(request.ort_num_threads) > 0
            else None
        ),
        score_threshold=float(request.score_threshold),
        center_threshold=float(request.center_threshold),
        pose_rescore_alpha=float(request.pose_rescore_alpha),
        flip_tta=bool(request.flip_tta),
    )

    warnings_list: List[str] = []
    ndjson_path: Optional[str] = None
    tracking_csv_path: Optional[str] = None
    vid_fps = 30.0

    if _is_video_file(inp):
        input_kind = "video"
        summary = predictor.predict_video(
            inp,
            out_dir,
            batch_size=max(1, int(request.batch_size)),
            max_frames=request.max_frames,
            temporal_smooth=bool(request.temporal_smooth),
            confidence_weighted=bool(request.confidence_weighted),
            viterbi_heading=bool(request.viterbi_heading),
            appearance_reid=bool(request.appearance_reid),
            max_animals=request.max_animals,
            save_ndjson=bool(request.save_ndjson),
            save_tracking_csv=bool(request.save_tracking_csv),
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )
        ndjson_path = summary.get("ndjson_path")
        tracking_csv_path = summary.get("tracking_csv_path")
        vid_fps = float(summary.get("video_fps") or 30.0)
    elif inp.is_dir():
        input_kind = "directory"
        summary = predictor.predict_directory(
            inp,
            out_dir,
            batch_size=max(1, int(request.batch_size)),
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )
    elif _is_image_file(inp):
        import cv2

        input_kind = "image"
        t0 = time.perf_counter()
        bgr = cv2.imread(str(inp), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Unable to read image: {inp}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        insts = predictor.predict_batch_rgb([rgb])[0]
        predictor.schema.save(out_dir / "pose_schema.json")
        predictor._write_labelme_frame(
            out_dir / f"{inp.stem}.json",
            image_name=inp.name,
            width=int(rgb.shape[1]),
            height=int(rgb.shape[0]),
            instances=insts,
        )
        elapsed = max(1e-9, time.perf_counter() - t0)
        summary = {
            "frames_processed": 1,
            "cancelled": False,
            "backend": predictor.backend,
            "total_seconds": elapsed,
            "ms_per_frame": 1000.0 * elapsed,
            "fps": 1.0 / elapsed,
        }
        if progress_callback is not None:
            progress_callback(
                1, 1, {"fps": float(summary["fps"]), "elapsed_s": elapsed}
            )
    else:
        raise ValueError(f"Unsupported inference input: {inp}")

    cancelled = bool(summary.get("cancelled", False))
    labeled_video_path: Optional[str] = None
    kinematics_dir: Optional[str] = None
    kinematics_summary: Optional[Dict[str, Any]] = None
    eval_summary: Optional[Dict[str, Any]] = None
    eval_report_html: Optional[str] = None
    schema_arg = request.pose_schema or str(out_dir / "pose_schema.json")

    if not cancelled and request.render_labeled_video and input_kind == "video":
        try:
            from annolid.postprocessing.pose_video_renderer import (
                PoseVideoRenderConfig,
                render_pose_video,
            )

            vid_out = out_dir / f"{inp.stem}_fastpose_labeled.mp4"
            ren_cfg = PoseVideoRenderConfig(
                color_mode=str(request.render_color_mode or "instance"),
                trail_length=max(0, int(request.render_trail_length)),
                end_frame=(
                    int(request.max_frames) - 1
                    if request.max_frames is not None and int(request.max_frames) > 0
                    else None
                ),
            )
            ren = render_pose_video(
                inp, out_dir, vid_out, pose_schema=schema_arg, config=ren_cfg
            )
            labeled_video_path = str(ren.output_video_path)
        except Exception as exc:
            warnings_list.append(f"Labeled video render skipped: {exc}")

    if (
        not cancelled
        and request.compute_kinematics
        and int(summary.get("frames_processed", 0)) > 0
    ):
        try:
            from annolid.postprocessing.pose_kinematics import (
                analyze_pose_kinematics,
                write_pose_kinematics_bundle,
            )

            kin_rep = analyze_pose_kinematics(
                out_dir, pose_schema=schema_arg, fps=vid_fps
            )
            kin_dir = out_dir / "kinematics"
            write_pose_kinematics_bundle(kin_rep, kin_dir)
            kinematics_dir = str(kin_dir)
            kinematics_summary = kin_rep.to_dict()
        except Exception as exc:
            warnings_list.append(f"Kinematics computation skipped: {exc}")

    if not cancelled and request.gt_eval_source:
        try:
            from annolid.postprocessing.pose_evaluation import (
                evaluate_pose_predictions,
                write_pose_eval_report_bundle,
            )

            ev = evaluate_pose_predictions(
                request.gt_eval_source, out_dir, pose_schema=schema_arg
            )
            ev_dir = out_dir / "evaluation"
            artifacts = write_pose_eval_report_bundle(ev, ev_dir)
            eval_summary = ev.to_dict()
            eval_report_html = str(artifacts.get("html") or "")
        except Exception as exc:
            warnings_list.append(f"GT evaluation skipped: {exc}")

    outcome = FastPoseStudioInferOutcome(
        input_path=str(inp),
        input_kind=input_kind,
        output_dir=str(out_dir),
        backend=str(summary.get("backend") or predictor.backend),
        frames_processed=int(summary.get("frames_processed") or 0),
        fps=round(float(summary.get("fps") or 0.0), 2),
        ms_per_frame=round(float(summary.get("ms_per_frame") or 0.0), 3),
        total_seconds=round(float(summary.get("total_seconds") or 0.0), 3),
        cancelled=cancelled,
        ndjson_path=ndjson_path,
        tracking_csv_path=tracking_csv_path,
        labeled_video_path=labeled_video_path,
        kinematics_dir=kinematics_dir,
        kinematics_summary=kinematics_summary,
        eval_summary=eval_summary,
        eval_report_html=eval_report_html,
        warnings=tuple(warnings_list),
    )
    atomic_write_json(out_dir / "inference_summary.json", outcome.to_dict(), indent=2)
    return outcome


# Export/quantize, postprocess, benchmark, inspection, models, and reporting
# helpers live in ``fastpose_studio_{models,inspect,export,reports}.py`` and
# are re-exported above for backward compatibility.
