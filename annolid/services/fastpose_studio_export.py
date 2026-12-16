"""Export/quantization, temporal post-processing, and benchmarking for FastPose Studio.

All optional ML dependencies (``torch``, ``onnx``, ``onnxruntime``, ``cv2``)
are imported lazily inside functions.
"""

from __future__ import annotations

from dataclasses import asdict
import importlib.util
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

from annolid.services.fastpose_studio_inspect import (
    _is_image_file,
    _is_video_file,
    _parse_input_size,
    detect_fastpose_hardware_summary,
    inspect_fastpose_checkpoint,
)
from annolid.services.fastpose_studio_models import (
    FastPoseStudioBenchmarkOutcome,
    FastPoseStudioBenchmarkRequest,
    FastPoseStudioExportOutcome,
    FastPoseStudioProcessOutcome,
    FastPoseStudioProcessRequest,
)

__all__ = [
    "_sample_calibration_rgb",
    "export_and_quantize_fastpose_model",
    "postprocess_fastpose_predictions",
    "run_fastpose_studio_benchmark",
]


# ---------------------------------------------------------------------------
# Standalone Export & Quantize
# ---------------------------------------------------------------------------
def _sample_calibration_rgb(
    calibration_source: Optional[str | Path],
    *,
    input_size: Tuple[int, int],
    max_frames: int = 48,
) -> List[Any]:
    import cv2
    import numpy as np

    imgs: List[Any] = []
    if calibration_source:
        src = Path(calibration_source).expanduser().resolve()
        if _is_video_file(src):
            cap = cv2.VideoCapture(str(src))
            try:
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                step = max(1, total // max(1, max_frames)) if total > 0 else 1
                idx = 0
                while len(imgs) < max_frames:
                    ret, bgr = cap.read()
                    if not ret or bgr is None:
                        break
                    if idx % step == 0:
                        imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    idx += 1
            finally:
                cap.release()
        elif src.is_dir():
            for p in sorted(src.iterdir()):
                if len(imgs) >= max_frames:
                    break
                if _is_image_file(p):
                    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                    if bgr is not None:
                        imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        elif _is_image_file(src):
            bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
            if bgr is not None:
                imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if not imgs:
        rng = np.random.default_rng(42)
        h, w = int(input_size[0]), int(input_size[1])
        imgs = [rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8) for _ in range(8)]
    return imgs


def export_and_quantize_fastpose_model(
    checkpoint_path: str | Path,
    *,
    output_dir: Optional[str | Path] = None,
    quantize_int8: bool = True,
    exclude_sensitive_ops: bool = False,
    exclude_heads_only: Optional[bool] = None,
    activation_bits: int = 8,
    calibration_method: str = "minmax",
    apply_cle: bool = False,
    qat_epochs: int = 0,
    qat_data_source: Optional[str | Path] = None,
    qat_device: str = "auto",
    calibration_source: Optional[str | Path] = None,
    preprocess_graph: bool = True,
    benchmark_speed: bool = True,
) -> FastPoseStudioExportOutcome:
    """Export fused ONNX FP32 and optionally PTQ / A16W8 / Analytical CLE / STE QAT A8W8."""
    from annolid.pose.export import export_fastpose_onnx, quantize_fastpose_onnx_int8
    from annolid.pose.predictor import FastPosePredictor

    ckpt = Path(checkpoint_path).expanduser().resolve()
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    out_dir = Path(output_dir).expanduser().resolve() if output_dir else ckpt.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    info = inspect_fastpose_checkpoint(ckpt)
    warnings_list: List[str] = []

    calib_imgs = _sample_calibration_rgb(
        calibration_source or qat_data_source, input_size=info.input_size, max_frames=32
    )

    int8_path: Optional[Path] = None
    int8_mb: Optional[float] = None
    if int(qat_epochs) > 0:
        if ckpt.suffix.lower() == ".onnx":
            raise ValueError(
                "CLE + STE QAT requires a PyTorch .pt checkpoint (not a pre-exported .onnx)."
            )
        ds_src = qat_data_source or calibration_source
        if not ds_src:
            raise ValueError(
                "CLE + STE QAT requires a labeled pose dataset directory in Calibration/Dataset Source."
            )
        from annolid.pose.dataset import load_pose_samples, split_pose_samples
        from annolid.pose.qat import FastPoseQATConfig, finetune_fastpose_qat

        all_samples, _schema = load_pose_samples(Path(ds_src).expanduser().resolve())
        if not all_samples:
            raise ValueError(f"No valid pose samples found for QAT in: {ds_src}")
        tr_s, va_s = split_pose_samples(all_samples, val_fraction=0.2, seed=42)
        eff_excl_heads_qat = (
            True if exclude_heads_only is None else bool(exclude_heads_only)
        )
        qres = finetune_fastpose_qat(
            ckpt,
            out_dir / f"{ckpt.stem}_cle_qat",
            train_samples=tr_s,
            val_samples=va_s,
            calibration_images_rgb=calib_imgs,
            config=FastPoseQATConfig(
                epochs=int(qat_epochs),
                device=str(qat_device or "auto"),
                apply_cle=True,
                exclude_heads_only_onnx=eff_excl_heads_qat,
                calibration_method=str(calibration_method or "minmax"),
            ),
        )
        onnx_fp32 = qres.fp32_onnx_path or export_fastpose_onnx(
            qres.best_checkpoint, out_dir / f"{ckpt.stem}_qat.onnx"
        )
        int8_path = qres.int8_a8w8_onnx_path
        fp32_mb = round(float(onnx_fp32.stat().st_size) / (1024.0 * 1024.0), 3)
        if int8_path is not None and int8_path.is_file():
            int8_mb = round(float(int8_path.stat().st_size) / (1024.0 * 1024.0), 3)
    else:
        if ckpt.suffix.lower() == ".onnx":
            onnx_fp32 = ckpt
        elif bool(apply_cle):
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

            pl = safe_torch_load(ckpt, map_location="cpu")
            mcfg = FastPoseConfig.from_dict(pl["config"])
            model = FastPoseNet(mcfg).eval()
            model.load_state_dict(pl["model_state"])
            empty_kps = np.zeros((0, mcfg.num_keypoints, 3), dtype=np.float32)
            xs = [
                normalize_rgb_to_chw(
                    letterbox_image_and_keypoints(img, empty_kps, mcfg.input_size)[0],
                    preprocess_mode=mcfg.preprocess_mode,
                )
                for img in calib_imgs[:16]
            ]
            apply_cross_layer_equalization(
                model, torch.from_numpy(np.stack(xs, axis=0))
            )
            cle_ckpt = out_dir / f"{ckpt.stem}_cle.pt"
            _atomic_torch_save({**pl, "model_state": model.state_dict()}, cle_ckpt)
            onnx_fp32 = export_fastpose_onnx(
                cle_ckpt, out_dir / f"{ckpt.stem}_cle.onnx"
            )
        else:
            onnx_fp32 = export_fastpose_onnx(ckpt, out_dir / f"{ckpt.stem}.onnx")
        fp32_mb = round(float(onnx_fp32.stat().st_size) / (1024.0 * 1024.0), 3)

        if quantize_int8:
            if (
                info.backbone == "mobilenet_v3_small"
                and int(activation_bits) == 8
                and not bool(apply_cle)
            ):
                warnings_list.append(
                    "Note: Static PTQ A8W8 degrades MobileNetV3-Small; use CLE + STE QAT A8W8 or A16W8."
                )
            suffix = (
                f"{onnx_fp32.stem}_a{int(activation_bits)}w8.onnx"
                if int(activation_bits) == 16
                else f"{onnx_fp32.stem}_int8.onnx"
            )
            int8_path = quantize_fastpose_onnx_int8(
                onnx_fp32,
                out_dir / suffix,
                calibration_images_rgb=calib_imgs,
                exclude_sensitive_ops=bool(exclude_sensitive_ops),
                exclude_heads_only=bool(exclude_heads_only),
                activation_bits=int(activation_bits),
                calibration_method=str(calibration_method or "minmax"),
                preprocess_graph=bool(preprocess_graph),
            )
            int8_mb = round(float(int8_path.stat().st_size) / (1024.0 * 1024.0), 3)

    fp32_fps: Optional[float] = None
    int8_fps: Optional[float] = None
    if benchmark_speed and importlib.util.find_spec("onnxruntime") is not None:
        probe_imgs = calib_imgs[: min(8, len(calib_imgs))]
        try:
            p_fp32 = FastPosePredictor(
                onnx_fp32, backend="onnx", device="cpu", ort_provider="cpu"
            )
            _ = p_fp32.predict_batch_rgb(probe_imgs[:1])
            t0 = time.perf_counter()
            for img in probe_imgs:
                _ = p_fp32.predict_batch_rgb([img])
            fp32_fps = round(len(probe_imgs) / max(1e-9, time.perf_counter() - t0), 1)
        except Exception as exc:
            warnings_list.append(f"FP32 speed probe failed: {exc}")
        if int8_path is not None and int8_path.is_file():
            try:
                p_i8 = FastPosePredictor(
                    int8_path, backend="onnx", device="cpu", ort_provider="cpu"
                )
                _ = p_i8.predict_batch_rgb(probe_imgs[:1])
                t0 = time.perf_counter()
                for img in probe_imgs:
                    _ = p_i8.predict_batch_rgb([img])
                int8_fps = round(
                    len(probe_imgs) / max(1e-9, time.perf_counter() - t0), 1
                )
            except Exception as exc:
                warnings_list.append(f"INT8 speed probe failed: {exc}")

    return FastPoseStudioExportOutcome(
        checkpoint_path=str(ckpt),
        onnx_path=str(onnx_fp32),
        fp32_size_mb=fp32_mb,
        int8_onnx_path=str(int8_path) if int8_path is not None else None,
        int8_size_mb=int8_mb,
        fp32_cpu_fps=fp32_fps,
        int8_cpu_fps=int8_fps,
        warnings=tuple(warnings_list),
    )


# ---------------------------------------------------------------------------
# Standalone Post-Processing
# ---------------------------------------------------------------------------
def postprocess_fastpose_predictions(
    request: FastPoseStudioProcessRequest,
) -> FastPoseStudioProcessOutcome:
    """Apply temporal tracking/One-Euro/Viterbi OR Savitzky-Golay/bone filtering to pose outputs."""
    from annolid.annotation.pose_interop.converters import read_pose_dataset
    from annolid.annotation.pose_interop.labelme import write_pose_to_labelme_dir

    src = Path(request.pose_source).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Pose source not found: {src}")
    out_dir = Path(request.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    warnings_list: List[str] = []

    if str(request.mode).lower() == "filter":
        from annolid.postprocessing.pose_filtering import (
            PoseFilterConfig,
            filter_pose_source,
        )

        fcfg = PoseFilterConfig(
            min_confidence=float(request.min_confidence),
            max_jump_px=float(request.max_jump_px) if request.max_jump_px > 0 else None,
            enforce_bone_bounds=bool(request.enforce_bone_limits),
            interpolate=str(request.interp_method),
            max_gap_frames=int(request.max_gap),
            method=str(request.smooth_method),
            window_length=int(request.smooth_window),
            fps=float(request.fps or 30.0),
        )
        res = filter_pose_source(
            src, output_path=out_dir, pose_schema=request.pose_schema, config=fcfg
        )
        frames_processed = int(res.frames_processed)
        summary_text = (
            f"Filtered {res.frames_processed} frames "
            f"(masked={res.masked_low_confidence} low-conf, {res.masked_jump_outliers} jumps, "
            f"interpolated={res.gaps_interpolated}, smooth={request.smooth_method})."
        )
    else:
        from annolid.pose.temporal import smooth_pose_dataset_temporal

        ds = read_pose_dataset(src, pose_schema=request.pose_schema)
        sm = smooth_pose_dataset_temporal(
            ds,
            fps=float(request.fps or 30.0),
            link_tracks=bool(request.link_tracks),
            guard_180_flip=bool(request.guard_180_flip),
            viterbi_heading=bool(request.viterbi_heading),
            confidence_weighted=bool(request.confidence_weighted),
        )
        write_pose_to_labelme_dir(
            sm,
            out_dir,
            overwrite=True,
            write_pose_schema=True,
            pose_schema_override=request.pose_schema,
        )
        frames_processed = len(sm.frames)
        summary_text = (
            f"Temporal processed {frames_processed} frames "
            f"(Hungarian={request.link_tracks}, Conf-OneEuro={request.confidence_weighted}, "
            f"Viterbi={request.viterbi_heading})."
        )

    labeled_video_path: Optional[str] = None
    kinematics_dir: Optional[str] = None
    kinematics_summary: Optional[Dict[str, Any]] = None

    if request.render_labeled_video and request.video_path:
        try:
            from annolid.postprocessing.pose_video_renderer import (
                PoseVideoRenderConfig,
                render_pose_video,
            )

            vp = Path(request.video_path).expanduser().resolve()
            ren = render_pose_video(
                vp,
                out_dir,
                out_dir / f"{vp.stem}_processed_pose.mp4",
                pose_schema=request.pose_schema,
                config=PoseVideoRenderConfig(),
            )
            labeled_video_path = str(ren.output_video_path)
        except Exception as exc:
            warnings_list.append(f"Labeled video render skipped: {exc}")

    if request.compute_kinematics and frames_processed > 0:
        try:
            from annolid.postprocessing.pose_kinematics import (
                analyze_pose_kinematics,
                write_pose_kinematics_bundle,
            )

            kin = analyze_pose_kinematics(
                out_dir, pose_schema=request.pose_schema, fps=float(request.fps or 30.0)
            )
            kdir = out_dir / "kinematics"
            write_pose_kinematics_bundle(kin, kdir)
            kinematics_dir = str(kdir)
            kinematics_summary = kin.to_dict()
        except Exception as exc:
            warnings_list.append(f"Kinematics computation skipped: {exc}")

    return FastPoseStudioProcessOutcome(
        output_dir=str(out_dir),
        frames_processed=frames_processed,
        mode=str(request.mode),
        summary_text=summary_text,
        labeled_video_path=labeled_video_path,
        kinematics_dir=kinematics_dir,
        kinematics_summary=kinematics_summary,
        warnings=tuple(warnings_list),
    )


# ---------------------------------------------------------------------------
# Benchmark Runner
# ---------------------------------------------------------------------------
def run_fastpose_studio_benchmark(
    request: FastPoseStudioBenchmarkRequest,
) -> FastPoseStudioBenchmarkOutcome:
    """Run synthetic or video-direct FastPose vs SLEAP benchmark."""
    from annolid.pose.benchmark import (
        RealVideoBenchmarkSpec,
        format_benchmark_markdown,
        run_pose_benchmark,
        run_real_video_benchmark,
    )

    out_dir = Path(request.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = _parse_input_size(request.image_size)
    dev = request.device
    if str(dev).lower() == "auto":
        dev = detect_fastpose_hardware_summary().recommended_device

    if str(request.mode).lower() == "video" and request.video_path:
        vp = Path(request.video_path).expanduser().resolve()
        spec = RealVideoBenchmarkSpec(
            name=vp.stem,
            video_path=str(vp),
            tracking_csv=str(Path(request.tracking_csv).expanduser().resolve())
            if request.tracking_csv
            else None,
            max_samples=max(24, int(request.num_frames)),
            input_size=None if str(request.image_size).lower() == "auto" else hw,
        )
        report = run_real_video_benchmark(
            [spec],
            out_dir,
            epochs=max(1, int(request.epochs)),
            batch_size=max(1, int(request.batch_size)),
            variants=tuple(request.variants or ("nano",)),
            device=dev,
            seed=int(request.seed),
            verbose=False,
        )
    else:
        report = run_pose_benchmark(
            out_dir,
            preset=str(request.preset or "single_mouse"),
            num_frames=max(12, int(request.num_frames)),
            image_size=hw,
            epochs=max(1, int(request.epochs)),
            batch_size=max(1, int(request.batch_size)),
            variants=tuple(request.variants or ("nano",)),
            device=dev,
            seed=int(request.seed),
            verbose=False,
        )

    md = format_benchmark_markdown(report)
    return FastPoseStudioBenchmarkOutcome(
        output_dir=str(out_dir),
        device=str(report.device),
        entries=tuple(asdict(e) for e in report.entries),
        markdown_table=md,
        report_json_path=str(out_dir / "benchmark_report.json"),
        report_csv_path=str(out_dir / "benchmark_report.csv"),
        report_md_path=str(out_dir / "benchmark_report.md"),
    )
