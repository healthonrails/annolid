"""Body-part segmentation/registration and VLM keypoint drafting CLI subparsers."""

from __future__ import annotations

from typing import Any, Callable

from annolid.engine.cli_commands.arg_helpers import (
    add_end_frame_argument,
    add_json_argument,
    add_out_json_argument,
    add_output_dir_argument,
    add_pose_schema_argument,
    add_start_frame_argument,
)

__all__ = [
    "_register_body_part_subparsers",
    "_register_vlm_keypoint_draft_subparsers",
]


def _register_body_part_subparsers(
    sub: Any, resolve: Callable[[str], Callable[..., Any]]
) -> None:
    seg_parts_p = sub.add_parser(
        "segment-body-parts",
        help="Segment anatomical body parts strictly inside tracked whole-animal instances.",
    )
    seg_parts_p.add_argument(
        "video_path",
        help="Path to the source video file.",
    )
    seg_parts_p.add_argument(
        "--annotations",
        "--result-dir",
        dest="annotation_dir",
        default=None,
        help="Tracked LabelMe JSON / AnnotationStore folder (defaults to <video_stem>/).",
    )
    seg_parts_p.add_argument(
        "--mode",
        choices=(
            "auto",
            "seeded",
            "keypoint_guided",
            "unsupervised",
            "atlas_3d_syn",
            "morph_net",
            "atlas_hybrid",
        ),
        default="auto",
        help="Segmentation strategy: manual seeds, keypoints, unsupervised, 3D mouse atlas SyN, MorphNet, or hybrid.",
    )
    seg_parts_p.add_argument(
        "--backbone",
        choices=("fast", "dino", "hybrid"),
        default="fast",
        help="Crop feature backend: lightweight Lab+gradient ('fast'), DINO patch features ('dino'), or fused ('hybrid').",
    )
    seg_parts_p.add_argument(
        "--dino-model",
        default="facebook/dinov3-vits16-pretrain-lvd1689m",
        help="DINO feature model ID or alias when --backbone is 'dino' or 'hybrid'.",
    )
    seg_parts_p.add_argument(
        "--crop-size",
        type=int,
        default=224,
        help="Maximum working side (px) for tight per-instance ROI crops (default: 224).",
    )
    seg_parts_p.add_argument(
        "--crop-padding",
        type=float,
        default=0.12,
        help="Fractional bounding-box context padding around each tracked instance mask.",
    )
    seg_parts_p.add_argument(
        "--num-parts",
        type=int,
        default=3,
        help="Number of intra-instance body parts in unsupervised mode (default: 3 -> head, torso, tail).",
    )
    seg_parts_p.add_argument(
        "--parts",
        default=None,
        help="Optional comma-separated body-part names for unsupervised mode (e.g. 'head,torso,tail').",
    )
    seg_parts_p.add_argument(
        "--keypoint-granularity",
        choices=("coarse", "fine", "per_keypoint"),
        default="coarse",
        help="Landmark-to-part grouping granularity in keypoint_guided mode.",
    )
    seg_parts_p.add_argument(
        "--keypoint-part-map",
        default=None,
        help="Optional JSON object or 'kp=part,kp2=part2' overrides for keypoint_guided mode.",
    )
    add_pose_schema_argument(
        seg_parts_p,
        help="Optional PoseSchema YAML/JSON path providing intra-part skeleton edges.",
    )
    part_group = seg_parts_p.add_mutually_exclusive_group()
    part_group.add_argument(
        "--partition-full-instance",
        action="store_true",
        help="Force every pixel of each parent instance mask to be assigned to a body part.",
    )
    part_group.add_argument(
        "--partial-parts",
        action="store_true",
        help="Allow unseeded remainder pixels inside the parent instance mask to stay unassigned.",
    )
    seg_parts_p.add_argument(
        "--no-share-seeds",
        action="store_true",
        help="Do not share seeded body-part prototypes onto unseeded animal instances.",
    )
    seg_parts_p.add_argument(
        "--max-area-growth",
        type=float,
        default=2.5,
        help="Maximum part area-ratio growth factor relative to seed area ratio.",
    )
    seg_parts_p.add_argument(
        "--min-part-area",
        type=int,
        default=6,
        help="Minimum connected-component area in pixels for emitted body parts.",
    )
    seg_parts_p.add_argument(
        "--no-boundary-refine",
        action="store_true",
        help="Disable crop-local edge-preserving guided probability filtering.",
    )
    seg_parts_p.add_argument(
        "--crf-refine",
        action="store_true",
        help="Enable additional crop-local CRF / bilateral mask boundary refinement.",
    )
    seg_parts_p.add_argument(
        "--polygon-epsilon",
        type=float,
        default=1.0,
        help="Douglas-Peucker contour approximation epsilon in pixels.",
    )
    seg_parts_p.add_argument(
        "--no-split-merged-parents",
        action="store_true",
        help="Disable automatic geodesic splitting of bloated merged parent masks during close-contact occlusion.",
    )
    seg_parts_p.add_argument(
        "--no-recover-merged-instances",
        action="store_true",
        help="When splitting a merged parent mask, do not emit the missing partner's parent polygon and parts.",
    )
    seg_parts_p.add_argument(
        "--qualify-labels",
        action="store_true",
        help="Write polygon shape labels as '<instance>:<part>' in addition to part metadata.",
    )
    seg_parts_p.add_argument(
        "--persist-json",
        action="store_true",
        help="Write full per-frame LabelMe JSON files alongside AnnotationStore records.",
    )
    seg_parts_p.add_argument(
        "--device",
        default=None,
        help="Optional Torch compute device override (e.g. 'cpu', 'cuda', 'mps').",
    )
    add_start_frame_argument(
        seg_parts_p, default=0, help="First frame index to segment (default: 0)."
    )
    add_end_frame_argument(
        seg_parts_p,
        help="Inclusive last frame index to segment (defaults to end of tracked video).",
    )
    seg_parts_p.add_argument(
        "--step",
        type=int,
        default=1,
        help="Frame stride (default: 1).",
    )
    seg_parts_p.add_argument(
        "--export-csv",
        action="store_true",
        help="Regenerate <result_dir>_tracking.csv including hierarchical '<instance>:<part>' rows.",
    )
    seg_parts_p.add_argument(
        "--export-ethogram",
        action="store_true",
        help="Export part-level kinematics, directed social-contact bouts, and active-learning uncertainty reports.",
    )
    seg_parts_p.add_argument(
        "--camera-view",
        choices=("auto", "top", "oblique", "side", "bottom"),
        default="auto",
        help="Camera viewpoint hint for ethogram posture disentanglement (default: auto).",
    )
    seg_parts_p.add_argument(
        "--atlas-granularity",
        choices=("coarse", "coarse_limbs", "semantic", "fine"),
        default="semantic",
        help="Body-part granularity when using 3D Mouse Atlas SyN / MorphNet modes (default: semantic).",
    )
    seg_parts_p.add_argument(
        "--atlas-tail-mode",
        choices=("auto", "include", "exclude"),
        default="auto",
        help="Tail visibility mode for 3D Mouse Atlas registration (default: auto).",
    )
    seg_parts_p.add_argument(
        "--morph-checkpoint",
        default=None,
        help="Trained MousePartMorphNet .pt checkpoint for --mode morph_net or atlas_hybrid.",
    )
    seg_parts_p.add_argument(
        "--emit-keypoints",
        action="store_true",
        help="Also emit estimated anatomical 2D keypoints derived from the registered 3D mouse atlas / parts.",
    )
    seg_parts_p.add_argument(
        "--out",
        default=None,
        help="Optional JSON path to write the segmentation summary report.",
    )
    add_json_argument(
        seg_parts_p, help="Print structured JSON summary report to stdout."
    )
    seg_parts_p.set_defaults(_handler=resolve("_cmd_segment_body_parts"))

    reg_mouse_p = sub.add_parser(
        "register-mouse-parts",
        help="Estimate mouse body parts inside tracked Cutie instance masks via 3D Mouse Atlas ANTs SyN or MousePartMorphNet.",
    )
    reg_mouse_p.add_argument(
        "video_path",
        help="Path to the source video file.",
    )
    reg_mouse_p.add_argument(
        "--annotations",
        "--result-dir",
        dest="annotation_dir",
        default=None,
        help="Tracked LabelMe JSON / AnnotationStore folder (defaults to <video_stem>/).",
    )
    reg_mouse_p.add_argument(
        "--method",
        choices=("atlas_3d_syn", "morph_net", "atlas_hybrid"),
        default="atlas_3d_syn",
        help="Estimation method: zero-shot 3D Atlas ANTs SyN, trained small MorphNet, or hybrid (default: atlas_3d_syn).",
    )
    reg_mouse_p.add_argument(
        "--camera-view",
        choices=("auto", "top", "oblique", "side", "bottom"),
        default="auto",
        help="Camera viewpoint preset for the 3D mouse model (default: auto).",
    )
    reg_mouse_p.add_argument(
        "--granularity",
        choices=("coarse", "coarse_limbs", "semantic", "fine"),
        default="semantic",
        help="Anatomical part schema (default: semantic -> head, snout, ear, torso, tail).",
    )
    reg_mouse_p.add_argument(
        "--tail-mode",
        choices=("auto", "include", "exclude"),
        default="auto",
        help="How to treat tail visibility in Cutie masks (default: auto).",
    )
    reg_mouse_p.add_argument(
        "--polarity",
        choices=("auto", "keep", "flip"),
        default="auto",
        help="Optional head/tail polarity override (default: auto).",
    )
    reg_mouse_p.add_argument(
        "--work-size",
        type=int,
        default=96,
        help="Square registration grid side in pixels (default: 96).",
    )
    reg_mouse_p.add_argument(
        "--syn-iters-coarse",
        type=int,
        default=18,
        help="ANTs SyN iterations on coarse pyramid level (default: 18).",
    )
    reg_mouse_p.add_argument(
        "--syn-iters-fine",
        type=int,
        default=12,
        help="ANTs SyN iterations on fine pyramid level (default: 12).",
    )
    reg_mouse_p.add_argument(
        "--syn-sigma",
        type=float,
        default=2.6,
        help="Gaussian fluid regularization sigma (px) for SyN updates (default: 2.6).",
    )
    reg_mouse_p.add_argument(
        "--morph-checkpoint",
        default=None,
        help="Path to a trained MousePartMorphNet .pt or .onnx checkpoint (for morph_net or atlas_hybrid).",
    )
    reg_mouse_p.add_argument(
        "--morph-preset",
        choices=("micro", "balanced", "high_detail"),
        default="micro",
        help="Preset used when auto-bootstrapping a default MorphNet checkpoint (default: micro).",
    )
    reg_mouse_p.add_argument(
        "--no-auto-bootstrap",
        action="store_true",
        help="Disable automatic default MorphNet training/caching when --morph-checkpoint is omitted.",
    )
    reg_mouse_p.add_argument(
        "--emit-keypoints",
        action="store_true",
        help="Also emit estimated 2D anatomical mouse keypoints.",
    )
    reg_mouse_p.add_argument(
        "--qualify-labels",
        action="store_true",
        help="Write shape labels as '<instance>:<part>'.",
    )
    reg_mouse_p.add_argument(
        "--persist-json",
        action="store_true",
        help="Write per-frame LabelMe JSON files alongside AnnotationStore.",
    )
    reg_mouse_p.add_argument(
        "--device",
        default=None,
        help="Optional Torch device override ('cpu', 'mps', 'cuda').",
    )
    add_start_frame_argument(reg_mouse_p, default=0)
    add_end_frame_argument(reg_mouse_p)
    reg_mouse_p.add_argument("--step", type=int, default=1)
    reg_mouse_p.add_argument("--export-csv", action="store_true")
    reg_mouse_p.add_argument("--export-ethogram", action="store_true")
    reg_mouse_p.add_argument("--out", default=None)
    add_json_argument(reg_mouse_p)
    reg_mouse_p.set_defaults(_handler=resolve("_cmd_register_mouse_parts"))

    train_morph_p = sub.add_parser(
        "train-mouse-part-net",
        help="Train/optimize a compact MousePartMorphNet (SVF + body-part segmentation) from 3D Mouse Atlas + optional Cutie masks.",
    )
    train_morph_p.add_argument(
        "--preset",
        choices=("micro", "balanced", "high_detail"),
        default="balanced",
        help="Compact architecture preset (default: balanced ~190K params).",
    )
    train_morph_p.add_argument(
        "--granularity",
        choices=("coarse", "coarse_limbs", "semantic", "fine"),
        default="semantic",
        help="Anatomical part schema to predict (default: semantic).",
    )
    train_morph_p.add_argument(
        "--camera-view",
        choices=("auto", "top", "oblique", "side", "bottom"),
        default="top",
        help="Camera viewpoint distribution for 3D atlas synthetic training (default: top).",
    )
    train_morph_p.add_argument(
        "--no-rgb",
        action="store_true",
        help="Train mask-only geometry model (5 input channels: mask, SDF, thickness, coords).",
    )
    train_morph_p.add_argument("--train-samples", type=int, default=320)
    train_morph_p.add_argument("--val-samples", type=int, default=64)
    train_morph_p.add_argument("--epochs", type=int, default=18)
    train_morph_p.add_argument("--batch-size", type=int, default=16)
    train_morph_p.add_argument("--lr", type=float, default=2.5e-3)
    train_morph_p.add_argument("--seed", type=int, default=42)
    train_morph_p.add_argument("--device", default=None)
    train_morph_p.add_argument(
        "--adapt-video",
        default=None,
        help="Optional video with Cutie tracked masks for ANTs SyN self-supervised distillation.",
    )
    train_morph_p.add_argument(
        "--adapt-annotations",
        default=None,
        help="Optional annotation directory for --adapt-video.",
    )
    train_morph_p.add_argument("--max-adapt-crops", type=int, default=40)
    train_morph_p.add_argument(
        "-o",
        "--output",
        dest="output_checkpoint",
        default=None,
        help="Destination .pt checkpoint path (defaults to ~/.annolid/models/mouse_part_morph/...).",
    )
    train_morph_p.add_argument(
        "--export-onnx",
        default=None,
        help="Optional path to also export an ONNX runtime model.",
    )
    add_out_json_argument(train_morph_p)
    add_json_argument(train_morph_p)
    train_morph_p.set_defaults(_handler=resolve("_cmd_train_mouse_part_net"))

    bench_bp_p = sub.add_parser(
        "benchmark-body-parts",
        help="Benchmark 3D Mouse Atlas ANTs SyN+ and MousePartMorphNet v2 against supervised body-part segmentation training.",
    )
    bench_bp_p.add_argument(
        "--threejs-dir",
        default=None,
        help="Path to independent 9-scenario Three.js eval suite (falls back to synthetic cross-view suite if omitted).",
    )
    bench_bp_p.add_argument(
        "--train-dataset-dir",
        default=None,
        help="Path to clip-disjoint dataset_v3_bodyparts train/val split for supervised baselines & fine-tuning.",
    )
    bench_bp_p.add_argument(
        "-o",
        "--output-dir",
        default="output/mouse_3d_body_part_paper_benchmark",
        help="Output directory for JSON/CSV/Markdown/LaTeX tables and PDF/PNG figures.",
    )
    bench_bp_p.add_argument(
        "--device",
        default="cpu",
        help="Device for neural benchmarks ('cpu', 'mps', 'cuda', or 'auto'; default: cpu).",
    )
    bench_bp_p.add_argument("--seed", type=int, default=42)
    bench_bp_p.add_argument(
        "--budgets",
        default=None,
        help="Optional comma-separated labeled training instance counts (e.g. '5,10,25,50,200').",
    )
    bench_bp_p.add_argument(
        "--quick",
        action="store_true",
        help="Run a fast reduced-epoch smoke pass.",
    )
    bench_bp_p.add_argument(
        "--no-figures",
        action="store_true",
        help="Skip matplotlib PDF/PNG figure generation.",
    )
    add_json_argument(bench_bp_p)
    bench_bp_p.set_defaults(_handler=resolve("_cmd_benchmark_body_parts"))


def _register_vlm_keypoint_draft_subparsers(
    sub: Any, resolve: Callable[[str], Callable[..., Any]]
) -> None:
    vlm_kp_p = sub.add_parser(
        "vlm-keypoint-draft",
        help="Draft animal pose keypoints zero-shot using VLMs with confidence & multi-model consensus review (Kawakita 2026).",
    )
    vlm_kp_p.add_argument(
        "source_path",
        help="Path to an image file, image directory, or video file.",
    )
    add_output_dir_argument(
        vlm_kp_p,
        help="Output directory for drafted LabelMe JSONs, pose_schema.json, and resumable session manifest.",
    )
    add_pose_schema_argument(
        vlm_kp_p,
        help="Optional pose_schema.json / .yaml file defining keypoints and plain-language descriptions.",
    )
    vlm_kp_p.add_argument(
        "--preset",
        default=None,
        help="Built-in PoseSchema preset name (e.g. 'Mouse CalMS21 / MARS (7 keypoints)', 'Mouse Mirror-Mouse Dual-View (14 keypoints)', 'Quadruped AP-10K (17 keypoints)').",
    )
    vlm_kp_p.add_argument(
        "--keypoint-desc",
        action="append",
        default=[],
        help="Plain-language keypoint definition in 'name=description' form (repeatable).",
    )
    vlm_kp_p.add_argument(
        "--target-animal",
        action="append",
        default=[],
        help="Target animal specification 'instance=description' or plain description (repeatable for multi-animal scenes).",
    )
    vlm_kp_p.add_argument(
        "--view-context",
        default="",
        help="Optional camera/scene description included in the prompt.",
    )
    vlm_kp_p.add_argument(
        "--provider",
        default=None,
        help="Primary VLM provider (gemini, openai, anthropic, openrouter, ollama, antigravity_cli).",
    )
    vlm_kp_p.add_argument(
        "--model",
        default=None,
        help="Primary VLM model name (e.g. gemini-4-neon).",
    )
    vlm_kp_p.add_argument(
        "--reasoning-effort",
        default="",
        help="Optional reasoning/thinking effort (low, medium, high, xhigh).",
    )
    vlm_kp_p.add_argument(
        "--verifier",
        action="append",
        default=[],
        help="Optional secondary verifier VLM 'provider:model' for disagreement flagging (repeatable).",
    )
    vlm_kp_p.add_argument(
        "--consensus-mode",
        choices=("primary", "median"),
        default="primary",
        help="Coordinate output rule when verifiers are enabled (default: primary).",
    )
    vlm_kp_p.add_argument(
        "--coord-scale",
        choices=("auto", "norm_1000", "pixels"),
        default="auto",
        help="Coordinate scale requested from VLMs (default: auto).",
    )
    vlm_kp_p.add_argument(
        "--occlusion-policy",
        choices=(
            "estimate_occluded",
            "visible_or_out_of_frame",
            "visible_occluded_unknown",
        ),
        default="estimate_occluded",
        help="Hidden-keypoint prompting rule (default: estimate_occluded).",
    )
    vlm_kp_p.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.70,
        help="Flag keypoints with self-reported confidence below this threshold (default: 0.70).",
    )
    vlm_kp_p.add_argument(
        "--disagreement-cutoff",
        type=float,
        default=0.05,
        help="Flag keypoints whose verifier distance / diagonal exceeds this cutoff (default: 0.05).",
    )
    vlm_kp_p.add_argument(
        "--no-confidence",
        action="store_true",
        help="Omit calibrated PCK@10%% confidence instructions from the prompt.",
    )
    vlm_kp_p.add_argument(
        "--crop-from-shapes",
        action="store_true",
        help="Crop around existing polygon/box animal annotations before prompting and project back to full-frame pixels.",
    )
    vlm_kp_p.add_argument(
        "--sample-frames",
        type=int,
        default=20,
        help="Number of frames to sample when source_path is a video (default: 20).",
    )
    vlm_kp_p.add_argument(
        "--min-frame-gap",
        type=int,
        default=1,
        help="Minimum frame spacing when sampling a video (default: 1).",
    )
    vlm_kp_p.add_argument(
        "--pilot",
        type=int,
        default=None,
        help="Cap run to the first N frames for early prompt inspection.",
    )
    vlm_kp_p.add_argument(
        "--no-resume",
        action="store_true",
        help="Start fresh instead of resuming an existing session checkpoint.",
    )
    vlm_kp_p.add_argument(
        "--overwrite-manual",
        action="store_true",
        help="Allow overwriting manually edited/verified keypoints (by default manual edits are preserved).",
    )
    vlm_kp_p.add_argument(
        "--redraft-flagged-only",
        action="store_true",
        help="Only re-draft frames/keypoints previously flagged for review.",
    )
    vlm_kp_p.add_argument(
        "--export-format",
        default=None,
        help="Optional immediate export format (deeplabcut_project, deeplabcut_csv, deeplabcut_h5, sleap_slp, coco_json).",
    )
    vlm_kp_p.add_argument(
        "--export-out",
        default=None,
        help="Destination path for --export-format.",
    )
    vlm_kp_p.add_argument(
        "--price-input",
        type=float,
        default=None,
        help="Optional custom input token price override (USD per 1M input tokens).",
    )
    vlm_kp_p.add_argument(
        "--price-output",
        type=float,
        default=None,
        help="Optional custom output token price override (USD per 1M output tokens).",
    )
    add_json_argument(vlm_kp_p, help="Emit structured JSON summary.")
    vlm_kp_p.set_defaults(_handler=resolve("_cmd_vlm_keypoint_draft"))

    vlm_audit_p = sub.add_parser(
        "vlm-keypoint-audit",
        help="Audit VLM-drafted keypoints against reference human labels (PCK, 5-bin calibration, Brier score, selective-review gain, disagreement cutoff).",
    )
    vlm_audit_p.add_argument(
        "draft_dir",
        help="Directory of VLM-drafted LabelMe JSON files.",
    )
    vlm_audit_p.add_argument(
        "reference_dir",
        help="Directory of reference human-annotated LabelMe JSON files.",
    )
    add_pose_schema_argument(vlm_audit_p, help="Optional pose_schema.json/.yaml.")
    vlm_audit_p.add_argument(
        "--review-fraction",
        type=float,
        default=0.20,
        help="Fraction of predictions reviewed in selective-review gain simulation (default: 0.20).",
    )
    vlm_audit_p.add_argument(
        "--target-precision",
        type=float,
        default=0.95,
        help="Target PCK@10%% precision for calibrating multi-model disagreement cutoff (default: 0.95).",
    )
    vlm_audit_p.add_argument(
        "--min-accepted",
        type=int,
        default=10,
        help="Minimum accepted keypoints required when calibrating disagreement cutoff (default: 10).",
    )
    add_out_json_argument(vlm_audit_p, help="Optional path to save audit JSON report.")
    add_json_argument(vlm_audit_p, help="Print JSON report to stdout.")
    vlm_audit_p.set_defaults(_handler=resolve("_cmd_vlm_keypoint_audit"))
