"""Pose processing, rendering, benchmarking, quantization, and 3D triangulation CLI subparsers."""

from __future__ import annotations

from typing import Any, Callable

from annolid.engine.cli_commands.arg_helpers import (
    add_end_frame_argument,
    add_fps_argument,
    add_json_argument,
    add_output_dir_argument,
    add_pose_schema_argument,
    add_start_frame_argument,
)

__all__ = [
    "_register_pose_processing_subparsers",
    "_register_pose_render_bench_3d_subparsers",
]


def _register_pose_processing_subparsers(
    sub: Any, resolve: Callable[[str], Callable[..., Any]]
) -> None:
    eval_pose_p = sub.add_parser(
        "eval-pose",
        help="Evaluate pose predictions vs ground truth (DLC RMSE/p-cutoff, SLEAP percentiles, PCK, OKS mAP, L/R swaps).",
    )
    eval_pose_p.add_argument(
        "gt_source",
        help="Ground-truth pose source (LabelMe dir, SLEAP, DLC, COCO JSON).",
    )
    eval_pose_p.add_argument(
        "pred_source",
        help="Predicted pose source (LabelMe dir, SLEAP, DLC, COCO JSON, Tracking CSV).",
    )
    eval_pose_p.add_argument(
        "--gt-format",
        default="auto",
        help="Ground-truth format hint (default: auto).",
    )
    eval_pose_p.add_argument(
        "--pred-format",
        default="auto",
        help="Prediction format hint (default: auto).",
    )
    add_pose_schema_argument(
        eval_pose_p,
        help="Optional PoseSchema JSON/YAML for canonical keypoints and L/R symmetry pairs.",
    )
    eval_pose_p.add_argument(
        "--pcutoff",
        type=float,
        default=0.6,
        help="Confidence cutoff for DLC-style RMSE@pcutoff (default: 0.6).",
    )
    eval_pose_p.add_argument(
        "--pck-px",
        default="2,4,8,16",
        help="Comma-separated pixel thresholds for PCK (default: 2,4,8,16).",
    )
    eval_pose_p.add_argument(
        "--pck-norm",
        default="0.05,0.1,0.2",
        help="Comma-separated scale-normalized thresholds for PCK (default: 0.05,0.1,0.2).",
    )
    eval_pose_p.add_argument(
        "--oks-sigma",
        type=float,
        default=0.05,
        help="Uniform OKS sigma for arbitrary animal skeletons (default: 0.05).",
    )
    eval_pose_p.add_argument(
        "--top-k-worst",
        type=int,
        default=50,
        help="Number of worst frames to retain in the report (default: 50).",
    )
    eval_pose_p.add_argument(
        "--output-dir",
        "-o",
        default=None,
        help="Optional output directory for JSON, CSV, and HTML+SVG report bundle.",
    )
    add_json_argument(eval_pose_p, help="Emit machine-readable JSON summary.")
    eval_pose_p.set_defaults(_handler=resolve("_cmd_eval_pose"))

    filter_pose_p = sub.add_parser(
        "filter-pose",
        help="Filter, clean outliers, and interpolate gaps in pose trajectories (median, Savitzky-Golay, One-Euro).",
    )
    filter_pose_p.add_argument(
        "source",
        help="Input pose source (LabelMe dir, SLEAP .slp/.h5, DLC CSV/H5, COCO JSON).",
    )
    filter_pose_p.add_argument(
        "--output",
        "-o",
        default=None,
        help="Output path or directory (defaults to <source>_filtered).",
    )
    filter_pose_p.add_argument(
        "--source-format",
        default="auto",
        help="Input format hint (default: auto).",
    )
    filter_pose_p.add_argument(
        "--format",
        default="auto",
        help="Output format (auto, labelme, deeplabcut-csv, deeplabcut-h5, sleap-h5, sleap-slp, coco).",
    )
    add_pose_schema_argument(
        filter_pose_p,
        help="Optional PoseSchema JSON/YAML for anatomical bone-length checks.",
    )
    filter_pose_p.add_argument(
        "--video",
        default=None,
        help="Optional source video path for SLEAP metadata.",
    )
    filter_pose_p.add_argument(
        "--scorer",
        default="annolid",
        help="Scorer name when exporting DLC CSV (default: annolid).",
    )
    filter_pose_p.add_argument(
        "--method",
        choices=("savgol", "median", "one_euro", "moving_average", "none"),
        default="savgol",
        help="Temporal smoothing filter (default: savgol).",
    )
    filter_pose_p.add_argument(
        "--window",
        type=int,
        default=5,
        help="Odd filter window length in frames (default: 5).",
    )
    filter_pose_p.add_argument(
        "--polyorder",
        type=int,
        default=2,
        help="Savitzky-Golay polynomial order (default: 2).",
    )
    filter_pose_p.add_argument(
        "--interpolate",
        choices=("linear", "cubic", "nearest", "none"),
        default="linear",
        help="Gap interpolation strategy (default: linear).",
    )
    filter_pose_p.add_argument(
        "--max-gap",
        type=int,
        default=5,
        help="Maximum gap length in frames to interpolate (default: 5).",
    )
    filter_pose_p.add_argument(
        "--min-confidence",
        type=float,
        default=None,
        help="Mask keypoints below this confidence threshold before interpolation.",
    )
    filter_pose_p.add_argument(
        "--max-jump-px",
        type=float,
        default=None,
        help="Mask single-frame keypoint spikes exceeding this pixel jump.",
    )
    filter_pose_p.add_argument(
        "--jump-mad",
        type=float,
        default=None,
        help="Mask keypoint spikes exceeding median + jump_mad * MAD.",
    )
    filter_pose_p.add_argument(
        "--enforce-bone-bounds",
        action="store_true",
        help="Mask keypoints involved in stretched or collapsed skeleton bones.",
    )
    filter_pose_p.add_argument(
        "--max-edge-stretch",
        type=float,
        default=1.8,
        help="Max bone length ratio vs median (default: 1.8).",
    )
    filter_pose_p.add_argument(
        "--min-edge-shrink",
        type=float,
        default=0.35,
        help="Min bone length ratio vs median (default: 0.35).",
    )
    add_fps_argument(
        filter_pose_p, default=30.0, help="Video FPS for One-Euro filter (default: 30)."
    )
    filter_pose_p.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite a LabelMe source directory in place.",
    )
    add_json_argument(filter_pose_p, help="Emit machine-readable JSON summary.")
    filter_pose_p.set_defaults(_handler=resolve("_cmd_filter_pose"))

    swap_pose_p = sub.add_parser(
        "swap-pose",
        help="Swap two animal identities (all pose keypoints and polygons) from start_frame forward.",
    )
    swap_pose_p.add_argument(
        "source_dir", help="LabelMe / AnnotationStore frame directory."
    )
    swap_pose_p.add_argument(
        "--start-frame",
        type=int,
        required=True,
        help="First frame index (inclusive) to swap identities.",
    )
    add_end_frame_argument(
        swap_pose_p, help="Optional last frame index (inclusive) to swap."
    )
    swap_pose_p.add_argument(
        "--instance-a",
        required=True,
        help="First instance label or group_id to swap.",
    )
    swap_pose_p.add_argument(
        "--instance-b",
        required=True,
        help="Second instance label or group_id to swap.",
    )
    add_pose_schema_argument(
        swap_pose_p, help="Optional PoseSchema JSON/YAML for instance separator."
    )
    swap_pose_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview affected frames and shapes without writing changes.",
    )
    add_json_argument(swap_pose_p, help="Emit machine-readable JSON summary.")
    swap_pose_p.set_defaults(_handler=resolve("_cmd_swap_pose"))

    correct_pose_p = sub.add_parser(
        "correct-pose-ids",
        help="Auto-correct pose instance IDs from Cutie tracked masks and generate a minimal-effort human audit queue (dry-run by default).",
    )
    correct_pose_p.add_argument(
        "mask_source",
        help="Cutie-tracked LabelMe/AnnotationStore directory or *_tracking.csv providing authoritative instance masks.",
    )
    correct_pose_p.add_argument(
        "--pose-source",
        default=None,
        help="Optional separate pose source (LabelMe dir, SLEAP .slp/.h5, DLC CSV/H5, COCO JSON, or tracking CSV). Defaults to mask_source (co-located mode).",
    )
    correct_pose_p.add_argument(
        "--pose-format",
        default="auto",
        help="Optional pose source format hint (default: auto).",
    )
    add_pose_schema_argument(correct_pose_p, help="Optional PoseSchema JSON/YAML file.")
    correct_pose_p.add_argument(
        "-o",
        "--output",
        dest="output_path",
        default=None,
        help="Optional output directory or file for corrected pose outputs (default: in-place for LabelMe when --apply is set).",
    )
    correct_pose_p.add_argument(
        "--output-format",
        default="auto",
        help="Output format when exporting external pose sources (auto, labelme, deeplabcut-csv, deeplabcut-h5, sleap-h5, sleap-slp, coco, tracking-csv).",
    )
    correct_pose_p.add_argument(
        "--video",
        default=None,
        help="Optional source video path (for SLEAP export metadata).",
    )
    correct_pose_p.add_argument(
        "--decisions",
        default=None,
        help="Optional cutie_pose_id_audit_state.json containing human audit decisions (approve, revert, swap, override, rescue_chimera).",
    )
    correct_pose_p.add_argument(
        "--apply",
        action="store_true",
        help="Write corrected pose IDs to disk (defaults to safe non-mutating dry-run audit).",
    )
    add_start_frame_argument(
        correct_pose_p, help="Optional inclusive start frame bound."
    )
    add_end_frame_argument(
        correct_pose_p,
        help="Optional inclusive end frame bound (-1 = end of sequence).",
    )
    correct_pose_p.add_argument(
        "--min-containment",
        type=float,
        default=0.50,
        help="Minimum weighted fraction of visible keypoints inside the matched Cutie mask for auto-verification (default: 0.50).",
    )
    correct_pose_p.add_argument(
        "--min-margin",
        type=float,
        default=0.25,
        help="Minimum assignment affinity margin over runner-up / swap alternative for auto-verification (default: 0.25).",
    )
    correct_pose_p.add_argument(
        "--max-boundary-dist",
        type=float,
        default=40.0,
        help="Maximum keypoint distance (px) outside a Cutie mask contour allowed for matching (default: 40.0).",
    )
    correct_pose_p.add_argument(
        "--mask-overlap-iou",
        type=float,
        default=0.20,
        help="Pairwise Cutie mask overlap IoU threshold for flagging ambiguous close-contact spans (default: 0.20).",
    )
    correct_pose_p.add_argument(
        "--chimera-fraction",
        type=float,
        default=0.25,
        help="Minimum fraction of keypoints exclusively inside a foreign Cutie mask to flag a chimera pose (default: 0.25).",
    )
    correct_pose_p.add_argument(
        "--chimera-min-keypoints",
        type=int,
        default=2,
        help="Minimum number of foreign keypoints required to flag a chimera pose (default: 2).",
    )
    correct_pose_p.add_argument(
        "--auto-rescue-chimeras",
        action="store_true",
        help="Opt-in automatic collision-safe reassignment/swapping of foreign chimera keypoints to their owning Cutie masks (default: flag only).",
    )
    correct_pose_p.add_argument(
        "--no-stabilize-flicker",
        action="store_true",
        help="Disable temporal stabilization of brief low-margin A->B->A ID flickers.",
    )
    correct_pose_p.add_argument(
        "--flicker-max-frames",
        type=int,
        default=2,
        help="Maximum consecutive frames for short low-margin flicker detection/stabilization (default: 2).",
    )
    correct_pose_p.add_argument(
        "--no-cutie-health",
        action="store_true",
        help="Disable Cutie mask health checks (recovery notes, area jumps, mask swap suspects).",
    )
    correct_pose_p.add_argument(
        "--max-mask-area-ratio",
        type=float,
        default=2.5,
        help="Cutie mask area fold-change ratio vs median before flagging cutie_mask_area_jump (default: 2.5).",
    )
    correct_pose_p.add_argument(
        "--include-occluded",
        action="store_true",
        help="Include occluded keypoints (visibility=1) in spatial mask containment scoring.",
    )
    correct_pose_p.add_argument(
        "--span-gap",
        type=int,
        default=3,
        help="Maximum frame gap for merging adjacent risky frames into one AuditSpan (default: 3).",
    )
    correct_pose_p.add_argument(
        "--naming-style",
        choices=("preserve", "prefixed", "plain"),
        default="preserve",
        help="LabelMe keypoint naming style when rewriting IDs (default: preserve).",
    )
    correct_pose_p.add_argument(
        "--flag-missing-pose",
        action="store_true",
        help="Also flag frames where a tracked Cutie mask has no matched pose instance.",
    )
    correct_pose_p.add_argument(
        "--report-out",
        default=None,
        help="Optional JSON path to write the full Cutie pose ID audit report.",
    )
    correct_pose_p.add_argument(
        "--review-csv",
        default=None,
        help="Optional CSV path to write the prioritized human audit span queue.",
    )
    correct_pose_p.add_argument(
        "--strict",
        action="store_true",
        help="Exit with status 2 when unresolved needs_review spans remain.",
    )
    add_json_argument(correct_pose_p, help="Print structured JSON summary to stdout.")
    correct_pose_p.set_defaults(_handler=resolve("_cmd_correct_pose_ids"))

    pose_kin_p = sub.add_parser(
        "pose-kinematics",
        help="Compute calibrated per-keypoint speeds, bone lengths, joint angles, egocentric pose, and dyadic keypoint metrics.",
    )
    pose_kin_p.add_argument(
        "source",
        help="Input pose source (LabelMe dir, SLEAP .slp/.h5, DLC CSV/H5, COCO JSON).",
    )
    pose_kin_p.add_argument(
        "--source-format",
        default="auto",
        help="Input format hint (default: auto).",
    )
    add_pose_schema_argument(
        pose_kin_p,
        help="Optional PoseSchema JSON/YAML for skeleton edges and keypoint order.",
    )
    add_fps_argument(
        pose_kin_p, default=30.0, help="Video frames per second (default: 30)."
    )
    pose_kin_p.add_argument(
        "--px-per-cm",
        type=float,
        default=None,
        help="Optional orthographic spatial scale in pixels per centimeter.",
    )
    pose_kin_p.add_argument(
        "--calibration",
        default=None,
        help="Optional planar perspective calibration JSON file.",
    )
    pose_kin_p.add_argument(
        "--min-confidence",
        type=float,
        default=None,
        help="Ignore keypoints below this confidence score.",
    )
    pose_kin_p.add_argument(
        "--close-contact-px",
        type=float,
        default=35.0,
        help="Close-contact distance threshold in pixels for dyadic keypoint pairs (default: 35).",
    )
    pose_kin_p.add_argument(
        "--output-dir",
        "-o",
        default=None,
        help="Optional output directory for JSON and CSV tables (including egocentric_pose.csv).",
    )
    add_json_argument(pose_kin_p, help="Emit machine-readable JSON summary.")
    pose_kin_p.set_defaults(_handler=resolve("_cmd_pose_kinematics"))


def _register_pose_render_bench_3d_subparsers(
    sub: Any, resolve: Callable[[str], Callable[..., Any]]
) -> None:
    render_pose_p = sub.add_parser(
        "render-pose-video",
        help="Render an offline labeled skeleton video (with color modes, p-cutoff, motion trails, and comparison overlay).",
    )
    render_pose_p.add_argument("video", help="Input video file.")
    render_pose_p.add_argument(
        "pose_source",
        help="Pose annotations or predictions (LabelMe dir, SLEAP, DLC, COCO, Tracking CSV).",
    )
    render_pose_p.add_argument(
        "--output",
        "-o",
        required=True,
        help="Output labeled video path (e.g., labeled_pose.mp4).",
    )
    render_pose_p.add_argument(
        "--source-format",
        default="auto",
        help="Pose format hint (default: auto).",
    )
    add_pose_schema_argument(
        render_pose_p, help="Optional PoseSchema JSON/YAML for skeleton bones."
    )
    render_pose_p.add_argument(
        "--comparison",
        default=None,
        help="Optional secondary pose source (e.g., unfiltered raw predictions) drawn as hollow rings.",
    )
    render_pose_p.add_argument(
        "--color-mode",
        choices=("instance", "bodypart", "confidence"),
        default="instance",
        help="Color scheme for skeletons and keypoints (default: instance).",
    )
    render_pose_p.add_argument(
        "--min-confidence",
        type=float,
        default=None,
        help="Hide keypoints/bones below this confidence score (p-cutoff).",
    )
    render_pose_p.add_argument(
        "--trail-length",
        type=int,
        default=0,
        help="Number of recent frames for fading motion trails (default: 0 = disabled).",
    )
    render_pose_p.add_argument(
        "--trail-node",
        default="all",
        help="Which node to trace for motion trails: 'all', 'centroid', or a keypoint name (default: all).",
    )
    render_pose_p.add_argument(
        "--trail-alpha",
        type=float,
        default=0.75,
        help="Base opacity for motion trails in (0, 1] (default: 0.75).",
    )
    render_pose_p.add_argument(
        "--trail-width",
        type=int,
        default=None,
        help="Optional motion trail stroke width in pixels (defaults to --thickness).",
    )
    render_pose_p.add_argument(
        "--no-trail-fade",
        action="store_true",
        help="Keep constant trail opacity/width instead of fading older segments.",
    )
    render_pose_p.add_argument(
        "--labeled-only",
        action="store_true",
        help="Only export frames that contain at least one pose instance.",
    )
    render_pose_p.add_argument(
        "--draw-labels",
        action="store_true",
        help="Draw keypoint names next to markers.",
    )
    render_pose_p.add_argument(
        "--no-instance-names",
        action="store_true",
        help="Hide animal/instance badges above skeletons.",
    )
    render_pose_p.add_argument(
        "--no-frame-index",
        action="store_true",
        help="Hide frame number and timestamp HUD.",
    )
    render_pose_p.add_argument(
        "--thickness",
        type=int,
        default=2,
        help="Skeleton bone line thickness in pixels (default: 2).",
    )
    render_pose_p.add_argument(
        "--point-radius",
        type=int,
        default=4,
        help="Keypoint marker radius in pixels (default: 4).",
    )
    render_pose_p.add_argument(
        "--max-bone-dist",
        type=float,
        default=None,
        help="Optional max pixel length beyond which bones are skipped.",
    )
    add_start_frame_argument(
        render_pose_p, default=0, help="First frame index to render (default: 0)."
    )
    add_end_frame_argument(
        render_pose_p, help="Optional last frame index (inclusive) to render."
    )
    add_fps_argument(render_pose_p, help="Optional output video FPS override.")
    add_json_argument(render_pose_p, help="Emit machine-readable JSON summary.")
    render_pose_p.set_defaults(_handler=resolve("_cmd_render_pose_video"))

    pose_qc_p = sub.add_parser(
        "pose-qc",
        help="Run Pose Label Quality Control checks (L/R flips, chimeras, duplicate/split instances, bone/extent outliers, chain order, negative conflicts).",
    )
    pose_qc_p.add_argument(
        "source",
        help="Input pose source (LabelMe dir, SLEAP .slp/.h5, DLC CSV/H5, COCO JSON, Tracking CSV).",
    )
    pose_qc_p.add_argument(
        "--source-format",
        default="auto",
        help="Input format hint (default: auto).",
    )
    add_pose_schema_argument(
        pose_qc_p,
        help="Optional PoseSchema JSON/YAML for skeleton edges and symmetry pairs.",
    )
    pose_qc_p.add_argument(
        "--include-predicted",
        action="store_true",
        help="Include predicted instances in QC checks (default inspects user-labeled instances only).",
    )
    pose_qc_p.add_argument(
        "--include-occluded",
        action="store_true",
        help="Include occluded keypoint coordinates in geometric QC checks (excluded by default).",
    )
    pose_qc_p.add_argument(
        "--no-lr-flip",
        action="store_true",
        help="Disable left/right bilateral flip detection.",
    )
    pose_qc_p.add_argument(
        "--no-chimera",
        action="store_true",
        help="Disable chimera (mixed animal parts) detection.",
    )
    pose_qc_p.add_argument(
        "--no-duplicate-split",
        action="store_true",
        help="Disable duplicate / complementary split instance detection.",
    )
    pose_qc_p.add_argument(
        "--no-bone-outliers",
        action="store_true",
        help="Disable stretched/collapsed bone length outlier detection.",
    )
    pose_qc_p.add_argument(
        "--no-pose-extent",
        action="store_true",
        help="Disable unusually large/small animal extent outlier detection.",
    )
    pose_qc_p.add_argument(
        "--chain-order",
        action="store_true",
        help="Enable ordered keypoint chain reversal / self-intersection checks.",
    )
    pose_qc_p.add_argument(
        "--chains",
        action="append",
        default=None,
        help="Comma-separated ordered keypoint chain (e.g. 'nose,neck,spine,tail_base,tail_tip'); may be repeated.",
    )
    pose_qc_p.add_argument(
        "--no-negative-conflicts",
        action="store_true",
        help="Disable negative-frame shape conflict check for LabelMe directories.",
    )
    pose_qc_p.add_argument(
        "--output-dir",
        "-o",
        default=None,
        help="Optional output directory for pose_label_qc.json and pose_label_qc.csv.",
    )
    add_json_argument(pose_qc_p, help="Emit machine-readable JSON summary.")
    pose_qc_p.add_argument(
        "--strict",
        action="store_true",
        help="Return exit code 2 when any pose label QC flags are detected.",
    )
    pose_qc_p.set_defaults(_handler=resolve("_cmd_pose_qc"))

    bench_pose_p = sub.add_parser(
        "benchmark-pose",
        help="Benchmark Annolid FastPose (PyTorch & ONNX Runtime) vs SLEAP-UNet baselines on synthetic or real annotated videos.",
    )
    bench_pose_p.add_argument(
        "--output-dir",
        "-o",
        required=True,
        help="Output directory for trained models and benchmark_report.{md,json,csv}.",
    )
    bench_pose_p.add_argument(
        "--video",
        default=None,
        help="Optional real video path (.mp4/.avi) to benchmark with strict temporal train/val split.",
    )
    bench_pose_p.add_argument(
        "--annotations",
        default=None,
        help="Optional LabelMe JSON directory or *_annotations.ndjson path (auto-discovered beside --video if omitted).",
    )
    bench_pose_p.add_argument(
        "--tracking-csv",
        default=None,
        help="Optional Annolid tracking CSV used for velocity-anchored silhouette heading disambiguation.",
    )
    bench_pose_p.add_argument(
        "--max-samples",
        type=int,
        default=480,
        help="Maximum uniformly sampled frames to load from --video (default: 480).",
    )
    bench_pose_p.add_argument(
        "--preset",
        choices=("single_mouse", "multi_mouse", "all"),
        default="all",
        help="Synthetic benchmark scenario preset when --video is omitted (default: all).",
    )
    bench_pose_p.add_argument(
        "--num-frames",
        type=int,
        default=160,
        help="Synthetic frames generated per scenario (default: 160).",
    )
    bench_pose_p.add_argument(
        "--input-size",
        type=str,
        default="auto",
        help="Model input resolution: 'auto', integer (e.g. '256'), or 'HxW' (e.g. '224x384').",
    )
    bench_pose_p.add_argument(
        "--epochs",
        type=int,
        default=25,
        help="Training epochs per model (default: 25).",
    )
    bench_pose_p.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Training batch size (default: 16).",
    )
    bench_pose_p.add_argument(
        "--variants",
        default="nano,small",
        help="Comma-separated FastPose variants to benchmark (default: nano,small).",
    )
    bench_pose_p.add_argument(
        "--sleap-filters",
        type=int,
        default=24,
        help="Base filter count for SLEAP UNet baseline (default: 24).",
    )
    bench_pose_p.add_argument(
        "--device",
        default="cpu",
        help="Execution device: cpu, cuda, mps, or auto (default: cpu).",
    )
    bench_pose_p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    add_json_argument(bench_pose_p, help="Emit machine-readable JSON summary.")
    bench_pose_p.set_defaults(_handler=resolve("_cmd_benchmark_pose"))

    quant_pose_p = sub.add_parser(
        "quantize-pose",
        help="Quantize a FastPose checkpoint (.pt) or ONNX model (.onnx) via static PTQ, Analytical CLE, or STE QAT A8W8.",
    )
    quant_pose_p.add_argument(
        "weights",
        help="Path to FastPose checkpoint (.pt) or ONNX model (.onnx).",
    )
    quant_pose_p.add_argument(
        "--output",
        "-o",
        default=None,
        help="Output quantized .onnx path (for PTQ) or output directory (for --qat-epochs > 0).",
    )
    quant_pose_p.add_argument(
        "--data",
        default=None,
        help="Labeled pose dataset directory/file (required when --qat-epochs > 0; optional calibration source for PTQ).",
    )
    quant_pose_p.add_argument(
        "--calib-data",
        default=None,
        help="Video (.mp4/.avi), image directory, or image used for INT8 activation calibration.",
    )
    add_pose_schema_argument(
        quant_pose_p, help="Optional PoseSchema JSON/YAML when loading --data for QAT."
    )
    quant_pose_p.add_argument(
        "--qat-epochs",
        type=int,
        default=0,
        help="Run Analytical CLE + STE QAT fine-tuning epochs before A8W8 export (12 recommended for MobileNetV3-Small -> 0.57 MB @ 271–306 FPS; 0 = PTQ only).",
    )
    quant_pose_p.add_argument(
        "--cle",
        action="store_true",
        help="Apply zero-epoch Analytical Cross-Layer Equalization before PTQ when input is .pt.",
    )
    quant_pose_p.add_argument(
        "--no-cle",
        action="store_true",
        help="Disable automatic Analytical CLE pre-step during --qat-epochs > 0.",
    )
    quant_pose_p.add_argument(
        "--activation-bits",
        type=int,
        choices=(8, 16),
        default=8,
        help="Activation quantization bit-width for PTQ: 8 (A8W8) or 16 (A16W8) (default: 8).",
    )
    quant_pose_p.add_argument(
        "--per-tensor",
        action="store_true",
        help="Use per-tensor weight quantization instead of per-channel (default: per-channel).",
    )
    quant_pose_p.add_argument(
        "--calibration-method",
        choices=("minmax", "percentile", "entropy"),
        default="minmax",
        help="Static ONNX Runtime activation calibration algorithm (default: minmax).",
    )
    quant_pose_p.add_argument(
        "--calibration-percentile",
        type=float,
        default=99.9,
        help="Percentile threshold when --calibration-method percentile is selected (default: 99.9).",
    )
    quant_pose_p.add_argument(
        "--exclude-sensitive-ops",
        action="store_true",
        help="Keep HardSwish/HardSigmoid and output heads in FP32 during static PTQ.",
    )
    quant_pose_p.add_argument(
        "--exclude-heads-only",
        action="store_true",
        help="Keep only final output-head nodes in FP32 without mid-graph FP32/INT8 transitions (enabled by default for --qat-epochs > 0).",
    )
    quant_pose_p.add_argument(
        "--quantize-heads",
        action="store_true",
        help="Force quantizing final output-head projections during --qat-epochs > 0 (disables default leaf-head protection).",
    )
    quant_pose_p.add_argument(
        "--no-preprocess-graph",
        action="store_true",
        help="Skip ONNX Runtime quant_pre_process graph optimization before static PTQ.",
    )
    quant_pose_p.add_argument(
        "--max-calibration-samples",
        type=int,
        default=32,
        help="Maximum calibration frames to collect (default: 32).",
    )
    quant_pose_p.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="QAT fine-tuning batch size (default: 8).",
    )
    quant_pose_p.add_argument(
        "--lr",
        type=float,
        default=6.0e-4,
        help="QAT fine-tuning peak learning rate (default: 6e-4).",
    )
    quant_pose_p.add_argument(
        "--device",
        default="auto",
        help="Execution device for QAT: auto, cpu, cuda, or mps (default: auto).",
    )
    quant_pose_p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for QAT (default: 42).",
    )
    add_json_argument(quant_pose_p, help="Emit machine-readable JSON summary.")
    quant_pose_p.set_defaults(_handler=resolve("_cmd_quantize_pose"))

    tri3d_p = sub.add_parser(
        "triangulate-3d",
        help="Triangulate synchronized multi-camera 2D keypoints into 3D poses and 3D kinematics using Anipose calibration.toml.",
    )
    tri3d_p.add_argument(
        "calibration_toml", help="Path to Anipose calibration.toml file."
    )
    tri3d_p.add_argument(
        "observations_json",
        help="JSON mapping frame -> keypoint -> camera_name -> [x, y].",
    )
    add_fps_argument(tri3d_p, default=30.0, help="Synchronized frame rate (Hz).")
    tri3d_p.add_argument(
        "--reproj-threshold-px",
        type=float,
        default=8.0,
        help="RANSAC per-view reprojection outlier threshold in pixels (default: 8.0).",
    )
    tri3d_p.add_argument(
        "--smooth-window",
        type=int,
        default=1,
        help="Optional odd temporal smoothing window (>=3, gap-aware).",
    )
    tri3d_p.add_argument(
        "--rearing-z-threshold",
        type=float,
        default=5.0,
        help="Nose height Z threshold for 3D rearing classification (default: 5.0).",
    )
    add_output_dir_argument(
        tri3d_p,
        help="Optional directory to write triangulated_3d_poses.json and kinematics_3d.json.",
    )
    add_json_argument(tri3d_p, help="Print JSON output.")
    tri3d_p.set_defaults(_handler=resolve("_cmd_triangulate_3d"))
