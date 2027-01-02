"""Dataset collection, pose I/O, frame sampling, and DINO kpseg CLI subparsers."""

from __future__ import annotations

from typing import Any, Callable, Optional

__all__ = [
    "register_data_io_subparsers",
]


def _default_resolve_handler() -> Callable[[str], Callable[..., Any]]:
    from annolid.engine.cli_commands.parser_builders import _make_handler_resolver

    return _make_handler_resolver()


def _register_dataset_collection_subparsers(
    sub: Any,
    resolve: Callable[[str], Callable[..., Any]],
) -> None:
    collect_p = sub.add_parser(
        "collect-labels",
        help="Index LabelMe PNG/JSON pairs by absolute path (no copying).",
    )
    collect_p.add_argument(
        "--source",
        action="append",
        required=True,
        help="Source folder (repeatable) containing per-frame JSON/PNG pairs.",
    )
    collect_p.add_argument(
        "--dataset-root",
        required=True,
        help="Directory that will store the index file.",
    )
    collect_p.add_argument("--recursive", action="store_true", default=True)
    collect_p.add_argument(
        "--no-recursive",
        dest="recursive",
        action="store_false",
        help="Only scan the top-level of each source directory.",
    )
    collect_p.add_argument(
        "--include-empty",
        action="store_true",
        help="Collect JSON files even when they contain no shapes.",
    )
    collect_p.add_argument(
        "--index-file",
        default="logs/label_index/annolid_dataset.jsonl",
        help="Index file path relative to --dataset-root (default: logs/label_index/annolid_dataset.jsonl).",
    )
    collect_p.add_argument(
        "--allow-duplicates",
        action="store_true",
        help="Append even if the image path already exists in the index.",
    )
    collect_p.add_argument(
        "--write-spec",
        action="store_true",
        help="Generate a LabelMe spec.yaml with train/val/test splits.",
    )
    collect_p.add_argument(
        "--spec-path",
        default=None,
        help="Output spec.yaml path (default: <dataset-root>/labelme_spec.yaml).",
    )
    collect_p.add_argument("--val-size", type=float, default=0.1)
    collect_p.add_argument("--test-size", type=float, default=0.0)
    collect_p.add_argument("--seed", type=int, default=0)
    collect_p.add_argument(
        "--group-by",
        choices=("parent", "grandparent", "stem_prefix", "regex", "none"),
        default="parent",
        help="How to group images before splitting (default: parent).",
    )
    collect_p.add_argument("--group-regex", default=None)
    collect_p.add_argument(
        "--split-dir",
        default="logs/label_index",
        help="Directory (relative to dataset root) to store split JSONL files.",
    )
    collect_p.add_argument(
        "--keypoint-names",
        default=None,
        help="Comma-separated keypoint names (overrides inference).",
    )
    collect_p.add_argument(
        "--kpt-dims",
        type=int,
        default=3,
        choices=(2, 3),
        help="Keypoint dims for LabelMe spec (default: 3).",
    )
    collect_p.add_argument(
        "--infer-flip-idx",
        action="store_true",
        help="Infer flip_idx from keypoint names.",
    )
    collect_p.add_argument(
        "--max-keypoint-files",
        type=int,
        default=500,
        help="Max JSON files to scan when inferring keypoint names.",
    )
    collect_p.add_argument(
        "--min-keypoint-count",
        type=int,
        default=1,
        help="Minimum occurrences for inferred keypoint names.",
    )
    collect_p.set_defaults(_handler=resolve("_cmd_collect_labels"))

    yolo_p = sub.add_parser(
        "index-to-yolo",
        help="Convert an Annolid dataset index JSONL into a YOLO dataset.",
    )
    yolo_p.add_argument(
        "--index-file",
        required=True,
        help="Path to annolid_dataset.jsonl (JSONL index).",
    )
    yolo_p.add_argument(
        "--output-dir", required=True, help="Directory to write the YOLO dataset."
    )
    yolo_p.add_argument(
        "--dataset-name", default="YOLO_dataset", help="Output dataset folder name."
    )
    yolo_p.add_argument("--val-size", type=float, default=0.1)
    yolo_p.add_argument("--test-size", type=float, default=0.1)
    yolo_p.add_argument(
        "--link-mode", choices=("hardlink", "copy", "symlink"), default="hardlink"
    )
    yolo_p.add_argument(
        "--task",
        choices=("auto", "detect", "segmentation", "pose"),
        default="auto",
        help="How to handle mixed polygon+point annotations (default: auto).",
    )
    vis_grp = yolo_p.add_mutually_exclusive_group()
    vis_grp.add_argument(
        "--kpt-dims",
        type=int,
        choices=(2, 3),
        default=None,
        help="Keypoint dimensions for pose datasets: 3 includes visibility, 2 omits it (default: 3).",
    )
    vis_grp.add_argument(
        "--no-visibility",
        action="store_true",
        help="Alias for --kpt-dims 2 (omit visibility flags from YOLO pose labels).",
    )
    yolo_p.add_argument(
        "--pose-schema",
        default=None,
        help="Optional PoseSchema JSON/YAML for canonical keypoint ordering.",
    )
    yolo_p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for deterministic train/val/test splitting (default: 0).",
    )
    yolo_p.add_argument(
        "--group-by-source",
        action="store_true",
        help="Keep frames from the same source folder/session together across splits.",
    )
    yolo_p.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Refuse to overwrite an existing non-empty output dataset directory.",
    )
    yolo_p.add_argument(
        "--include-empty",
        action="store_true",
        help="Include JSON records with no shapes.",
    )
    yolo_p.add_argument(
        "--keep-staging", action="store_true", help="Keep temporary staging files."
    )
    yolo_p.set_defaults(_handler=resolve("_cmd_index_to_yolo"))

    imp_p = sub.add_parser(
        "import-deeplabcut-training-data",
        help="Convert DeepLabCut labeled-data (CollectedData_*.csv) into LabelMe JSON next to images, then (optionally) index it.",
    )
    imp_p.add_argument(
        "--source-dir",
        required=True,
        help="Dataset root, e.g. /Users/.../mouse_training_data",
    )
    imp_p.add_argument(
        "--labeled-data",
        default="labeled-data",
        help="labeled-data root relative to --source-dir (default: labeled-data)",
    )
    imp_p.add_argument(
        "--instance-label",
        default="mouse",
        help="Instance label prefix to use for point shapes (default: mouse)",
    )
    imp_p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing per-image LabelMe JSON files.",
    )
    imp_p.add_argument(
        "--no-recursive",
        action="store_true",
        help="Do not search for CollectedData_*.csv recursively under --labeled-data.",
    )
    imp_p.add_argument(
        "--write-pose-schema",
        action="store_true",
        help="Write pose_schema.json derived from DeepLabCut bodyparts.",
    )
    imp_p.add_argument(
        "--pose-schema-out",
        default="labeled-data/pose_schema.json",
        help="Path (relative to --source-dir) for the pose schema (default: labeled-data/pose_schema.json).",
    )
    imp_p.add_argument(
        "--pose-schema-preset",
        default="mouse",
        help="Edge preset to use when building the schema (default: mouse).",
    )
    imp_p.add_argument(
        "--instance-separator",
        default="_",
        help="Separator used for instance prefixes (default: _).",
    )
    imp_p.add_argument(
        "--index-file",
        default="logs/label_index/annolid_dataset.jsonl",
        help="Index file path relative to --source-dir (default: logs/label_index/annolid_dataset.jsonl).",
    )
    imp_p.add_argument(
        "--no-index",
        dest="write_index",
        action="store_false",
        help="Skip writing annolid_dataset.jsonl",
    )
    imp_p.set_defaults(
        write_index=True, _handler=resolve("_cmd_import_deeplabcut_training_data")
    )


def _register_pose_interop_subparsers(
    sub: Any,
    resolve: Callable[[str], Callable[..., Any]],
) -> None:
    import_pose_p = sub.add_parser(
        "import-pose",
        help="Import DeepLabCut (CSV/H5/training), Lightning Pose, SLEAP (.slp/.pkg.slp/.analysis.h5), or COCO pose files into LabelMe JSON + PoseSchema.",
    )
    import_pose_p.add_argument(
        "source",
        help="Input pose file or folder (.csv, .h5, .slp, .pkg.slp, .json, video, or DLC project folder).",
    )
    import_pose_p.add_argument(
        "--output-dir",
        "-o",
        default=None,
        help="Output directory for LabelMe JSON files (defaults to <source_stem>_labelme/).",
    )
    import_pose_p.add_argument(
        "--format",
        default="auto",
        help="Source format: auto, deeplabcut-csv, deeplabcut-h5, deeplabcut-training, lightning-pose, sleap, sleap-slp, sleap-h5, coco (default: auto).",
    )
    import_pose_p.add_argument(
        "--video",
        default=None,
        help="Optional video file path for frame dimensions or frame extraction.",
    )
    import_pose_p.add_argument(
        "--config",
        default=None,
        help="Optional DeepLabCut config.yaml for skeleton edges and bodypart ordering.",
    )
    import_pose_p.add_argument(
        "--pose-schema",
        default=None,
        help="Optional existing PoseSchema JSON/YAML for canonical keypoint name mapping.",
    )
    import_pose_p.add_argument(
        "--pose-schema-preset",
        default="auto",
        help="Skeleton edge inference preset when source has no explicit edges (auto, mouse, none; default: auto).",
    )
    import_pose_p.add_argument(
        "--no-pose-schema",
        action="store_true",
        help="Skip writing pose_schema.json.",
    )
    import_pose_p.add_argument(
        "--no-save-frames",
        action="store_true",
        help="Do not extract embedded SLEAP frames or video frames.",
    )
    import_pose_p.add_argument(
        "--video-index",
        type=int,
        default=None,
        help="Optional single video index to extract from a multi-video SLEAP .slp file.",
    )
    import_pose_p.add_argument(
        "--min-likelihood",
        type=float,
        default=None,
        help="Drop keypoints with likelihood/score below this threshold.",
    )
    import_animal_grp = import_pose_p.add_mutually_exclusive_group()
    import_animal_grp.add_argument(
        "--multi-animal",
        dest="multi_animal",
        action="store_true",
        default=None,
        help="Hint multi-animal layout (auto-detected by default).",
    )
    import_animal_grp.add_argument(
        "--single-animal",
        dest="multi_animal",
        action="store_false",
        help="Force single-animal layout (auto-detected by default).",
    )
    import_pose_p.add_argument(
        "--instance-label",
        default="mouse",
        help="Default instance label for single-animal inputs (default: mouse).",
    )
    import_pose_p.add_argument(
        "--instance-separator",
        default="_",
        help="Instance prefix separator (default: _).",
    )
    import_pose_p.add_argument(
        "--prefix-instance-labels",
        action="store_true",
        help="Prefix point shape labels with '<instance><sep><keypoint>'.",
    )
    import_pose_p.add_argument(
        "--filename-prefix",
        default=None,
        help="Optional filename prefix for output JSON files.",
    )
    sleap_inst_grp = import_pose_p.add_mutually_exclusive_group()
    sleap_inst_grp.add_argument(
        "--user-only",
        action="store_true",
        help="For SLEAP .slp files, import user-labeled instances only (skip predictions).",
    )
    sleap_inst_grp.add_argument(
        "--keep-both-user-and-predicted",
        action="store_true",
        help="For SLEAP .slp files, keep predicted instances alongside user labels on the same frame.",
    )
    import_pose_p.add_argument(
        "--skip-occluded",
        action="store_true",
        help="Drop occluded keypoints (finite coords with visible=False).",
    )
    import_pose_p.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Do not overwrite existing LabelMe JSON files.",
    )
    import_pose_p.add_argument(
        "--no-recursive",
        action="store_true",
        help="Do not recursively scan subfolders for DLC CollectedData files.",
    )
    import_pose_p.add_argument(
        "--write-index",
        action="store_true",
        help="Also write an Annolid dataset JSONL index after importing.",
    )
    import_pose_p.add_argument(
        "--index-file",
        default=None,
        help="Optional index file path when --write-index is set.",
    )
    import_pose_p.set_defaults(_handler=resolve("_cmd_import_pose"))

    export_pose_p = sub.add_parser(
        "export-pose",
        help="Export Annolid LabelMe / AnnotationStore / Tracking CSV / COCO pose or segmentation data to DeepLabCut (CSV/H5/project), Lightning Pose, SimBA, B-SOiD, VAME, Keypoint-MoSeq, movement, SLEAP (.slp / .analysis.h5), COCO, or Annolid tracking CSV.",
    )
    export_pose_p.add_argument(
        "source",
        help="Input LabelMe directory, single LabelMe JSON, Annolid *_tracking.csv / *_tracked.csv, COCO JSON, or pose file.",
    )
    export_pose_p.add_argument(
        "--output",
        "-o",
        required=True,
        help="Output file path (.csv, .h5, .slp, .pkg.slp, .json) or project directory (for deeplabcut-project).",
    )
    export_pose_p.add_argument(
        "--format",
        required=True,
        choices=(
            "deeplabcut-csv",
            "deeplabcut-h5",
            "deeplabcut-project",
            "lightning-pose",
            "simba",
            "bsoid",
            "b-soid",
            "vame",
            "keypoint-moseq",
            "moseq",
            "movement",
            "sleap-h5",
            "sleap-slp",
            "labelme",
            "coco",
            "coco-json",
            "tracking-csv",
            "annolid-tracking-csv",
        ),
        help="Target pose or tracking format.",
    )
    export_pose_p.add_argument(
        "--source-format",
        default="auto",
        help="Input format hint (default: auto).",
    )
    export_pose_p.add_argument(
        "--shape-mode",
        default="auto",
        choices=("auto", "points", "centroids", "all", "body-parts"),
        help=(
            "How to extract coordinates from Annolid LabelMe / AnnotationStore / Tracking CSV inputs: "
            "'auto' uses point keypoints when present and falls back to polygon/mask/bbox centroids, "
            "'points' keeps keypoints only, 'centroids' uses polygon/mask/bbox centroids, "
            "'all' combines both, and 'body-parts' derives canonical 7-kp mouse or 5-kp insect skeletons "
            "from body-part segmentation masks (default: auto)."
        ),
    )
    export_pose_p.add_argument(
        "--pose-schema",
        default=None,
        help="Optional PoseSchema JSON/YAML for keypoint ordering, edges, and symmetry pairs.",
    )
    export_pose_p.add_argument(
        "--video",
        default=None,
        help="Optional source video path (used for SLEAP metadata and frame count when --fill-missing-frames is set).",
    )
    export_pose_p.add_argument(
        "--scorer",
        default="annolid",
        help="Scorer name for DeepLabCut / Lightning Pose exports (default: annolid).",
    )
    export_animal_grp = export_pose_p.add_mutually_exclusive_group()
    export_animal_grp.add_argument(
        "--multi-animal",
        action="store_true",
        default=None,
        help="Force 4-level multi-animal DLC header (auto-detected by default).",
    )
    export_animal_grp.add_argument(
        "--single-animal",
        action="store_true",
        default=False,
        help="Force 3-level single-animal DLC header (flattens multi-animal columns for SimBA / B-SOiD / VAME).",
    )
    export_pose_p.add_argument(
        "--fill-missing-frames",
        action="store_true",
        help="Pad missing frames (0..N-1) with NaN rows for video-aligned DLC / SimBA / B-SOiD / VAME / SLEAP exports.",
    )
    export_pose_p.add_argument(
        "--total-frames",
        type=int,
        default=None,
        help="Optional total frame count when padding missing frames without a --video file.",
    )
    export_pose_p.add_argument(
        "--video-name",
        default=None,
        help="Subfolder name under labeled-data/ for deeplabcut-project export.",
    )
    export_pose_p.add_argument(
        "--no-copy-images",
        action="store_true",
        help="Do not copy sidecar images into labeled-data/ for deeplabcut-project export.",
    )
    export_pose_p.add_argument(
        "--embed-images",
        action="store_true",
        help="Embed sidecar frame images inside SLEAP .pkg.slp export.",
    )
    export_pose_p.add_argument(
        "--no-config-yaml",
        action="store_true",
        help="Skip writing config.yaml for deeplabcut-project export.",
    )
    export_rec_grp = export_pose_p.add_mutually_exclusive_group()
    export_rec_grp.add_argument(
        "--recursive",
        dest="recursive",
        action="store_true",
        default=None,
        help="Recursively scan subdirectories for LabelMe JSON files (auto-detected by default).",
    )
    export_rec_grp.add_argument(
        "--no-recursive",
        dest="recursive",
        action="store_false",
        help="Only inspect the top-level directory for LabelMe JSON files.",
    )
    export_pose_p.set_defaults(_handler=resolve("_cmd_export_pose"))


def _register_frame_extraction_subparsers(
    sub: Any,
    resolve: Callable[[str], Callable[..., Any]],
) -> None:
    extract_frames_p = sub.add_parser(
        "extract-frames",
        help="Select or extract diverse training frames for pose or segmentation using visual or embedding features.",
    )
    extract_frames_p.add_argument("video", help="Source video path.")
    extract_frames_p.add_argument(
        "--output",
        "-o",
        default=None,
        help=(
            "Output directory for extracted frames, or queue manifest JSON/directory "
            "when --no-extract is set."
        ),
    )
    extract_frames_p.add_argument(
        "--task",
        choices=("pose", "segmentation", "general"),
        default="general",
        help="Target labeling task profile (default: general).",
    )
    extract_frames_p.add_argument(
        "--algo",
        choices=(
            "hybrid",
            "kmeans",
            "farthest",
            "uniform",
            "random",
            "flow",
            "keyframes",
        ),
        default=None,
        help="Frame selection algorithm (default: task preset — hybrid for pose/segmentation, kmeans for general).",
    )
    extract_frames_p.add_argument(
        "--features",
        choices=(
            "auto",
            "visual_fg",
            "visual",
            "embeddinggemma2_onnx",
            "dinov3",
            "cached_index",
        ),
        default="auto",
        help="Frame feature/embedding backend for diversity selection (default: auto).",
    )
    extract_frames_p.add_argument(
        "--model-name",
        default=None,
        help="Optional model id for DINOv3 / vision embedding backend.",
    )
    extract_frames_p.add_argument(
        "--query-text",
        default=None,
        help="Optional behavior/visual focus prompt for multimodal backends (e.g. embeddinggemma2_onnx).",
    )
    extract_frames_p.add_argument(
        "--embedding-index",
        default=None,
        help="Optional precomputed VideoFrameEmbeddingIndex .npz file to reuse.",
    )
    extract_frames_p.add_argument(
        "--num-frames",
        type=int,
        default=None,
        help="Number of frames to select/extract (-1 for all frames; default: task preset — 40 pose, 25 segmentation, 50 general).",
    )
    extract_frames_p.add_argument(
        "--min-gap",
        type=int,
        default=None,
        help="Minimum frame gap between selected frames (default: auto).",
    )
    extract_frames_p.add_argument(
        "--max-candidates",
        type=int,
        default=600,
        help="Maximum candidate frames evaluated during feature clustering (default: 600).",
    )
    excl_grp = extract_frames_p.add_mutually_exclusive_group()
    excl_grp.add_argument(
        "--exclude-labeled",
        dest="exclude_labeled",
        action="store_true",
        default=None,
        help="Exclude already-labeled frames (JSON + AnnotationStore) and seed diversity from them.",
    )
    excl_grp.add_argument(
        "--no-exclude-labeled",
        dest="exclude_labeled",
        action="store_false",
        help="Include already-labeled frames in the candidate pool.",
    )
    extract_frames_p.add_argument(
        "--annotation-dir",
        default=None,
        help="Optional annotation directory for --exclude-labeled / queue persistence.",
    )
    extract_frames_p.add_argument(
        "--no-filter-blur",
        action="store_true",
        help="Disable blur/dark-frame quality filtering.",
    )
    bound_grp = extract_frames_p.add_mutually_exclusive_group()
    bound_grp.add_argument(
        "--include-boundaries",
        dest="include_boundaries",
        action="store_true",
        default=None,
        help="Pin a sharp start anchor frame (recommended for VOS/segmentation).",
    )
    bound_grp.add_argument(
        "--no-include-boundaries",
        dest="include_boundaries",
        action="store_false",
        help="Disable start-anchor boundary pinning (overrides segmentation task preset).",
    )
    extract_frames_p.add_argument(
        "--no-extract",
        action="store_true",
        help="Select frames and write queue manifest JSON without extracting PNG/JPG images.",
    )
    extract_frames_p.add_argument(
        "--start-seconds",
        type=float,
        default=None,
        help="Optional clip start time in seconds.",
    )
    extract_frames_p.add_argument(
        "--end-seconds",
        type=float,
        default=None,
        help="Optional clip end time in seconds.",
    )
    extract_frames_p.add_argument(
        "--image-format",
        default="png",
        help="Output image format (default: png).",
    )
    extract_frames_p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for hybrid/kmeans/random sampling.",
    )
    extract_frames_p.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary.",
    )
    extract_frames_p.set_defaults(_handler=resolve("_cmd_extract_frames"))

    extract_outliers_p = sub.add_parser(
        "extract-outliers",
        help="Extract high-risk pose outlier frames + editable LabelMe JSONs for active-learning refinement.",
    )
    extract_outliers_p.add_argument(
        "source",
        help="Pose predictions source (LabelMe dir, SLEAP .slp/.h5, DLC CSV/H5, or tracking CSV).",
    )
    extract_outliers_p.add_argument(
        "--video",
        required=True,
        help="Source video file to extract outlier frames from.",
    )
    extract_outliers_p.add_argument(
        "--output",
        "-o",
        required=True,
        help="Output directory for outlier PNGs, LabelMe JSONs, and manifest.",
    )
    extract_outliers_p.add_argument(
        "--source-format",
        default="auto",
        help="Input pose format hint (default: auto).",
    )
    extract_outliers_p.add_argument(
        "--pose-schema",
        default=None,
        help="Optional PoseSchema JSON/YAML for bone-length anomaly checks.",
    )
    extract_outliers_p.add_argument(
        "--num-frames",
        type=int,
        default=20,
        help="Maximum outlier frames to extract (default: 20).",
    )
    extract_outliers_p.add_argument(
        "--min-frame-gap",
        type=int,
        default=10,
        help="Minimum frame spacing between selected outlier frames (default: 10).",
    )
    extract_outliers_p.add_argument(
        "--min-confidence",
        type=float,
        default=0.6,
        help="Keypoint confidence threshold below which points are flagged (default: 0.6).",
    )
    extract_outliers_p.add_argument(
        "--jump-threshold",
        type=float,
        default=None,
        help="Optional explicit per-frame keypoint jump threshold in pixels.",
    )
    extract_outliers_p.add_argument(
        "--jump-mad",
        type=float,
        default=5.0,
        help="Adaptive MAD multiplier when --jump-threshold is omitted (default: 5.0).",
    )
    extract_outliers_p.add_argument(
        "--max-edge-stretch",
        type=float,
        default=1.8,
        help="Bone stretch ratio threshold vs median length (default: 1.8).",
    )
    extract_outliers_p.add_argument(
        "--min-edge-shrink",
        type=float,
        default=0.35,
        help="Bone collapse ratio threshold vs median length (default: 0.35).",
    )
    extract_outliers_p.add_argument(
        "--expected-instances",
        type=int,
        default=None,
        help="Optional expected animal count per frame.",
    )
    extract_outliers_p.add_argument(
        "--no-predictions",
        action="store_true",
        help="Write empty LabelMe templates instead of seeding with predicted keypoints.",
    )
    extract_outliers_p.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary.",
    )
    extract_outliers_p.set_defaults(_handler=resolve("_cmd_extract_outliers"))


def _register_dino_kpseg_data_subparsers(
    sub: Any,
    resolve: Callable[[str], Callable[..., Any]],
) -> None:
    tb_p = sub.add_parser(
        "dino-kpseg-embeddings",
        help="Write TensorBoard projector embeddings for DinoKPSEG (DINOv3 patch features).",
    )
    tb_p.add_argument("--data", required=True, help="Path to YOLO pose data.yaml")
    tb_p.add_argument("--split", choices=("train", "val"), default="val")
    tb_p.add_argument(
        "--weights",
        default=None,
        help="Optional DinoKPSEG checkpoint (.pt); enables pred overlays and keypoint names.",
    )
    tb_p.add_argument(
        "--model-name", default="facebook/dinov3-vits16-pretrain-lvd1689m"
    )
    tb_p.add_argument("--short-side", type=int, default=768)
    tb_p.add_argument("--layers", type=str, default="-1")
    tb_p.add_argument("--device", default=None)
    tb_p.add_argument("--radius-px", type=float, default=6.0)
    tb_p.add_argument("--mask-type", choices=("disk", "gaussian"), default="gaussian")
    tb_p.add_argument("--heatmap-sigma", type=float, default=None)
    tb_p.add_argument(
        "--instance-mode", choices=("auto", "union", "per_instance"), default="auto"
    )
    tb_p.add_argument("--bbox-scale", type=float, default=1.25)
    tb_p.add_argument("--no-cache", action="store_true")
    tb_p.add_argument("--max-images", type=int, default=64)
    tb_p.add_argument("--max-patches", type=int, default=4000)
    tb_p.add_argument("--per-image-per-keypoint", type=int, default=3)
    tb_p.add_argument("--pos-threshold", type=float, default=0.35)
    tb_p.add_argument("--add-negatives", action="store_true")
    tb_p.add_argument("--neg-threshold", type=float, default=0.02)
    tb_p.add_argument("--negatives-per-image", type=int, default=6)
    tb_p.add_argument("--crop-px", type=int, default=96)
    tb_p.add_argument("--sprite-border-px", type=int, default=3)
    tb_p.add_argument("--seed", type=int, default=0)
    tb_p.add_argument("--output", default=None, help="Run output directory (optional)")
    tb_p.add_argument("--runs-root", default=None, help="Runs root (optional)")
    tb_p.add_argument(
        "--run-name", default=None, help="Optional run name (default: timestamp)"
    )
    tb_p.set_defaults(_handler=resolve("_cmd_dino_kpseg_embeddings"))

    audit_p = sub.add_parser(
        "dino-kpseg-audit",
        help="Audit a YOLO pose dataset for DinoKPSEG and emit a report.",
    )
    audit_p.add_argument("--data", required=True, help="Path to YOLO pose data.yaml")
    audit_p.add_argument("--split", choices=("train", "val", "both"), default="both")
    audit_p.add_argument("--max-images", type=int, default=None)
    audit_p.add_argument("--seed", type=int, default=0)
    audit_p.add_argument(
        "--instance-mode", choices=("auto", "union", "per_instance"), default="auto"
    )
    audit_p.add_argument("--bbox-scale", type=float, default=1.25)
    audit_p.add_argument("--out", default=None, help="Optional output JSON path")
    audit_p.set_defaults(_handler=resolve("_cmd_dino_kpseg_audit"))

    split_p = sub.add_parser(
        "dino-kpseg-split",
        help="Create a stratified train/val split for a YOLO pose dataset.",
    )
    split_p.add_argument("--data", required=True, help="Path to YOLO pose data.yaml")
    split_p.add_argument(
        "--output", required=True, help="Output directory for split lists"
    )
    split_p.add_argument("--val-size", type=float, default=0.1)
    split_p.add_argument("--seed", type=int, default=0)
    split_p.add_argument(
        "--group-by",
        choices=("parent", "grandparent", "stem_prefix", "regex"),
        default="parent",
    )
    split_p.add_argument("--group-regex", default=None)
    split_p.add_argument("--include-val", action="store_true")
    split_p.set_defaults(_handler=resolve("_cmd_dino_kpseg_split"))

    pre_p = sub.add_parser(
        "dino-kpseg-precompute",
        help="Precompute and cache DINOv3 features for a DinoKPSEG dataset.",
    )
    pre_p.add_argument("--data", required=True, help="Path to YOLO pose data.yaml")
    pre_p.add_argument("--model-name", required=True)
    pre_p.add_argument("--short-side", type=int, default=768)
    pre_p.add_argument("--layers", type=str, default="-1")
    pre_p.add_argument("--device", default=None)
    pre_p.add_argument("--split", choices=("train", "val", "both"), default="both")
    pre_p.add_argument(
        "--instance-mode", choices=("auto", "union", "per_instance"), default="auto"
    )
    pre_p.add_argument("--bbox-scale", type=float, default=1.25)
    pre_p.add_argument("--cache-dir", default=None)
    pre_p.add_argument(
        "--cache-dtype", choices=("float16", "float32"), default="float16"
    )
    pre_p.set_defaults(_handler=resolve("_cmd_dino_kpseg_precompute"))


def _register_annotation_ops_subparsers(
    sub: Any,
    resolve: Callable[[str], Callable[..., Any]],
) -> None:
    anno_p = sub.add_parser(
        "annotations",
        help="Compact, diff, materialize, merge, relabel, snapshot, restore, or group-split project annotations.",
    )
    anno_sub = anno_p.add_subparsers(dest="annotations_command", required=True)

    compact_p = anno_sub.add_parser(
        "compact",
        help="Atomically compact superseded frame rows in *_annotations.ndjson stores.",
    )
    compact_p.add_argument(
        "path",
        help="Annotation store file (*_annotations.ndjson) or directory to scan.",
    )
    compact_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview compaction savings without modifying files.",
    )
    compact_p.add_argument(
        "--no-backup",
        action="store_true",
        help="Skip creating a timestamped .bak copy before rewriting.",
    )
    compact_p.add_argument(
        "--no-sort",
        action="store_true",
        help="Keep existing row order instead of sorting by frame number.",
    )
    compact_p.add_argument(
        "--no-recursive",
        action="store_true",
        help="Only inspect the top-level directory.",
    )
    compact_p.add_argument(
        "--salvage-corrupt",
        action="store_true",
        help="Drop corrupt/truncated JSON lines while compacting valid frame records.",
    )
    compact_p.add_argument(
        "--min-redundant-lines",
        type=int,
        default=1,
        help="Minimum redundant rows required before rewriting (default: 1).",
    )
    compact_p.add_argument(
        "--json",
        action="store_true",
        help="Emit compaction results as JSON.",
    )
    compact_p.set_defaults(_handler=resolve("_cmd_annotations_compact"))

    diff_p = anno_sub.add_parser(
        "diff",
        help="Compare two dual-storage annotation/tracking runs (IoU, OKS, divergent frames).",
    )
    diff_p.add_argument(
        "run_a", help="Baseline run directory, JSON file, or NDJSON store."
    )
    diff_p.add_argument(
        "run_b", help="Candidate run directory, JSON file, or NDJSON store."
    )
    diff_p.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5,
        help="Spatial agreement threshold below which a frame is flagged divergent (default: 0.5).",
    )
    diff_p.add_argument(
        "--keypoint-sigma",
        type=float,
        default=10.0,
        help="Gaussian sigma in pixels for point/keypoint OKS similarity (default: 10.0).",
    )
    diff_p.add_argument(
        "--top-k",
        type=int,
        default=25,
        help="Maximum number of top divergent frames to include (default: 25).",
    )
    diff_p.add_argument(
        "--labels",
        default=None,
        help="Optional comma-separated subset of labels to compare.",
    )
    diff_p.add_argument(
        "--bbox-only",
        action="store_true",
        help="Skip polygon mask rasterization and compare bounding-box IoU only.",
    )
    diff_p.add_argument(
        "--review-csv",
        default=None,
        help="Optional path to export top divergent frames as a review-queue CSV.",
    )
    diff_p.add_argument(
        "--report-html",
        default=None,
        help="Optional path to write a self-contained offline HTML diff report.",
    )
    diff_p.add_argument(
        "--output",
        default=None,
        help="Optional path to write full diff report JSON atomically.",
    )
    diff_p.add_argument(
        "--json",
        action="store_true",
        help="Print structured diff JSON to stdout.",
    )
    diff_p.set_defaults(_handler=resolve("_cmd_annotations_diff"))

    mat_p = anno_sub.add_parser(
        "materialize",
        help="Losslessly sync between *_annotations.ndjson stores and per-frame LabelMe .json files.",
    )
    mat_p.add_argument(
        "source",
        help="NDJSON store / results directory (for --to-json) or directory of per-frame .json files (for --to-ndjson).",
    )
    dir_grp = mat_p.add_mutually_exclusive_group()
    dir_grp.add_argument(
        "--to-json",
        dest="direction",
        action="store_const",
        const="to-json",
        help="Materialize NDJSON records into per-frame LabelMe .json files (default).",
    )
    dir_grp.add_argument(
        "--to-ndjson",
        dest="direction",
        action="store_const",
        const="to-ndjson",
        help="Sync per-frame LabelMe .json files into a canonical *_annotations.ndjson store.",
    )
    mat_p.set_defaults(direction="to-json")
    mat_p.add_argument(
        "--output",
        "-o",
        default=None,
        help="Optional destination directory (for --to-json) or target store/directory (for --to-ndjson).",
    )
    mat_p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing destination frame files/records (default: preserve existing seeds).",
    )
    mat_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview how many frames would be written/skipped without modifying files.",
    )
    mat_p.add_argument(
        "--no-backup",
        action="store_true",
        help="Skip creating a timestamped .bak backup before updating an existing NDJSON store.",
    )
    mat_p.add_argument(
        "--json",
        action="store_true",
        help="Emit materialize summary as JSON.",
    )
    mat_p.set_defaults(_handler=resolve("_cmd_annotations_materialize"))

    merge_p = anno_sub.add_parser(
        "merge",
        help="Merge two dual-storage annotation runs with explicit conflict resolution.",
    )
    merge_p.add_argument(
        "run_a", help="First (baseline) run directory or NDJSON store."
    )
    merge_p.add_argument(
        "run_b", help="Second (candidate) run directory or NDJSON store."
    )
    merge_p.add_argument(
        "--output",
        "-o",
        required=True,
        help="Destination directory or *_annotations.ndjson store path.",
    )
    merge_p.add_argument(
        "--strategy",
        choices=("prefer-a", "prefer-b", "union"),
        default="prefer-a",
        help="Conflict resolution strategy for overlapping frames (default: prefer-a).",
    )
    merge_p.add_argument(
        "--format",
        dest="output_format",
        choices=("auto", "ndjson", "json"),
        default="auto",
        help="Output storage format (default: auto -> ndjson).",
    )
    merge_p.add_argument(
        "--labels",
        default=None,
        help="Optional comma-separated subset of labels to include.",
    )
    merge_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview merged frame and conflict counts without writing output.",
    )
    merge_p.add_argument(
        "--no-backup",
        action="store_true",
        help="Skip creating a timestamped .bak copy if the target NDJSON store already exists.",
    )
    merge_p.add_argument(
        "--json",
        action="store_true",
        help="Emit merge summary as JSON.",
    )
    merge_p.set_defaults(_handler=resolve("_cmd_annotations_merge"))

    relabel_p = anno_sub.add_parser(
        "relabel",
        help="Atomically rename a shape label across LabelMe .json and *_annotations.ndjson stores.",
    )
    relabel_p.add_argument(
        "path",
        help="Root directory containing LabelMe .json and/or *_annotations.ndjson stores.",
    )
    relabel_p.add_argument(
        "--from",
        dest="old_label",
        required=True,
        help="Source label to rename (also updates compound '<old>:<part>' labels and parent_instance flags).",
    )
    relabel_p.add_argument(
        "--to",
        dest="new_label",
        required=True,
        help="Target replacement label.",
    )
    relabel_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview matching counts without modifying files.",
    )
    relabel_p.add_argument(
        "--no-backup",
        action="store_true",
        help="Skip creating timestamped .bak backups before modifying files.",
    )
    relabel_scope_grp = relabel_p.add_mutually_exclusive_group()
    relabel_scope_grp.add_argument(
        "--no-json",
        action="store_true",
        help="Skip updating standalone LabelMe .json files.",
    )
    relabel_scope_grp.add_argument(
        "--no-store",
        action="store_true",
        help="Skip updating *_annotations.ndjson stores.",
    )
    relabel_p.add_argument(
        "--json",
        action="store_true",
        help="Emit relabel summary as JSON.",
    )
    relabel_p.set_defaults(_handler=resolve("_cmd_annotations_relabel"))

    snap_p = anno_sub.add_parser(
        "snapshot",
        help="Create a SHA-256 checksummed zip backup of LabelMe .json, *_annotations.ndjson, and project manifests.",
    )
    snap_p.add_argument(
        "source",
        help="Project folder, LabelMe .json file, or *_annotations.ndjson store to snapshot.",
    )
    snap_p.add_argument(
        "--output",
        "-o",
        default=None,
        help="Optional output .zip archive path (defaults to a timestamped zip next to source).",
    )
    snap_p.add_argument(
        "--no-recursive",
        action="store_true",
        help="Only include top-level files in the source directory.",
    )
    snap_p.add_argument(
        "--dry-run",
        action="store_true",
        help="List files and sizes that would be archived without writing the zip.",
    )
    snap_p.add_argument(
        "--json",
        action="store_true",
        help="Emit snapshot summary as JSON.",
    )
    snap_p.set_defaults(_handler=resolve("_cmd_annotations_snapshot"))

    restore_p = anno_sub.add_parser(
        "restore",
        help="Verify SHA-256 checksums and atomically restore an annotation snapshot zip.",
    )
    restore_p.add_argument(
        "archive",
        help="Path to the annotation snapshot .zip archive.",
    )
    restore_p.add_argument(
        "--output",
        "-o",
        required=True,
        help="Destination directory where annotations will be restored.",
    )
    restore_p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing files (default: preserve existing files and skip them).",
    )
    restore_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify archive integrity and preview restored/skipped files without writing.",
    )
    restore_p.add_argument(
        "--no-backup",
        action="store_true",
        help="Skip creating timestamped .bak copies when overwriting existing files.",
    )
    restore_p.add_argument(
        "--json",
        action="store_true",
        help="Emit restore summary as JSON.",
    )
    restore_p.set_defaults(_handler=resolve("_cmd_annotations_restore"))

    split_p = anno_sub.add_parser(
        "split",
        help="Create a reproducible, leakage-free group-aware train/val[/test] dataset split.",
    )
    split_p.add_argument(
        "source",
        help="YOLO data.yaml / dataset folder, COCO annotations.json / folder, or LabelMe directory.",
    )
    split_p.add_argument(
        "--output",
        "-o",
        required=True,
        help="Distinct output directory for the leakage-free split dataset and split_manifest.json.",
    )
    split_p.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Target validation split fraction in (0, 1) (default: 0.2).",
    )
    split_p.add_argument(
        "--test-ratio",
        type=float,
        default=0.0,
        help="Optional test split fraction in [0, 1) (default: 0.0).",
    )
    split_p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for group assignment (default: 42).",
    )
    split_p.add_argument(
        "--link-mode",
        choices=("copy", "hardlink", "symlink"),
        default="copy",
        help="How to materialize files in the output directory (default: copy).",
    )
    split_p.add_argument(
        "--group-regex",
        default=None,
        help="Optional regex (capture group 1 if present) to extract video/session source group from paths/stems.",
    )
    split_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute group assignments and verify zero leakage without writing files.",
    )
    split_p.add_argument(
        "--json",
        action="store_true",
        help="Emit split summary as JSON.",
    )
    split_p.set_defaults(_handler=resolve("_cmd_annotations_split"))


def register_data_io_subparsers(
    sub: Any,
    resolve_handler: Optional[Callable[[str], Callable[..., Any]]] = None,
) -> None:
    """Register dataset collection, conversion, frame sampling, and DINO kpseg data subparsers."""
    resolve = resolve_handler or _default_resolve_handler()
    _register_annotation_ops_subparsers(sub, resolve)
    _register_dataset_collection_subparsers(sub, resolve)
    _register_pose_interop_subparsers(sub, resolve)
    _register_frame_extraction_subparsers(sub, resolve)
    _register_dino_kpseg_data_subparsers(sub, resolve)
