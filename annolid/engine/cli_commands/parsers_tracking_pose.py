"""Tracking QC, kinematics, zone, body-part, and pose analytics CLI subparsers."""

from __future__ import annotations

from typing import Any, Callable, Optional

from annolid.engine.cli_commands.arg_helpers import (
    add_behavior_schema_argument,
    add_end_frame_argument,
    add_fps_argument,
    add_json_argument,
    add_out_json_argument,
    add_output_dir_argument,
    add_pose_schema_argument,
    add_start_frame_argument,
)

__all__ = [
    "register_tracking_pose_subparsers",
]


def _default_resolve_handler() -> Callable[[str], Callable[..., Any]]:
    from annolid.engine.cli_commands.parser_builders import _make_handler_resolver

    return _make_handler_resolver()


def _register_trajectory_export_subparsers(
    sub: Any, resolve: Callable[[str], Callable[..., Any]]
) -> None:
    kinematics_p = sub.add_parser(
        "kinematics",
        help="Compute calibrated trajectory kinematics, freezing bouts, and pairwise inter-animal metrics.",
    )
    kinematics_p.add_argument(
        "source_path",
        help="Path to a tracking CSV (*_tracking.csv / *_tracked.csv) or LabelMe frame JSON directory.",
    )
    add_fps_argument(
        kinematics_p,
        help="Recording frame rate in Hz (inferred from timestamps when omitted).",
    )
    kinematics_p.add_argument(
        "--px-per-cm",
        type=float,
        default=None,
        help="Spatial calibration factor (pixels per centimeter) for physical distance and cm/s velocity.",
    )
    kinematics_p.add_argument(
        "--smooth-window",
        type=int,
        default=5,
        help="Rolling median/mean smoothing window in frames (default: 5).",
    )
    kinematics_p.add_argument(
        "--freeze-speed-threshold",
        type=float,
        default=None,
        help="Speed threshold (px/s) below which an instance is scored as freezing.",
    )
    kinematics_p.add_argument(
        "--min-freeze-duration",
        type=float,
        default=0.5,
        help="Minimum contiguous immobility duration in seconds for a freezing bout (default: 0.5).",
    )
    kinematics_p.add_argument(
        "--close-contact-px",
        type=float,
        default=80.0,
        help="Inter-animal centroid distance threshold (px) for close-contact percentage (default: 80.0).",
    )
    add_output_dir_argument(
        kinematics_p,
        help="Optional directory to write kinematics CSVs, JSON, and plot PNGs/SVGs.",
    )
    kinematics_p.add_argument(
        "--calibration",
        default=None,
        help="Optional planar perspective homography / arena corner calibration JSON file.",
    )
    kinematics_p.add_argument(
        "--timestamps-csv",
        default=None,
        help="Optional per-frame hardware timestamps CSV (Miniscope, Bonsai, FLIR, or generic).",
    )
    add_out_json_argument(
        kinematics_p,
        help="Optional path to write the structured kinematics JSON report.",
    )
    kinematics_p.add_argument(
        "--events-csv",
        default=None,
        help="Optional path to export freezing and high-activity bouts as a Behavior Event CSV.",
    )
    kinematics_p.add_argument(
        "--epochs",
        default=None,
        help="Optional named epochs ('Baseline=0:180,CS1=180:210' or JSON/YAML/CSV path) for epoch summary CSV.",
    )
    kinematics_p.add_argument(
        "--video-path",
        default=None,
        help="Optional source video path to render trajectory-on-median-background and occupancy heatmap PNGs.",
    )
    kinematics_p.add_argument(
        "--zone-file",
        default=None,
        help="Optional *_zones.json file to overlay zone polygons on background trajectory QC visuals.",
    )
    kinematics_p.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip matplotlib PNG plot generation when --output-dir is set.",
    )
    add_json_argument(
        kinematics_p, help="Print structured JSON kinematics report to stdout."
    )
    kinematics_p.set_defaults(_handler=resolve("_cmd_kinematics"))

    bidir_p = sub.add_parser(
        "verify-bidirectional",
        help="Compare forward and reverse VOS tracking passes to isolate identity swaps and quantify review burden.",
    )
    bidir_p.add_argument(
        "forward_dir",
        help="Annotation directory from the forward tracking pass.",
    )
    bidir_p.add_argument(
        "backward_dir",
        help="Annotation directory from the reverse tracking pass.",
    )
    bidir_p.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5,
        help="Minimum same-identity polygon IoU to treat a frame as verified (default: 0.5).",
    )
    bidir_p.add_argument(
        "--merge-gap-frames",
        type=int,
        default=2,
        help="Maximum gap in frames when merging nearby disagreements into a single review span (default: 2).",
    )
    add_start_frame_argument(bidir_p, help="Optional inclusive start frame bound.")
    add_end_frame_argument(bidir_p, help="Optional inclusive end frame bound.")
    bidir_p.add_argument(
        "--merged-out",
        default=None,
        help="Optional output directory for merged annotations stamped with bidirectional_verified flags.",
    )
    bidir_p.add_argument(
        "--out",
        default=None,
        help="Optional JSON path to write the bidirectional verification report.",
    )
    add_json_argument(bidir_p, help="Print structured JSON report to stdout.")
    bidir_p.set_defaults(_handler=resolve("_cmd_verify_bidirectional"))

    split_p = sub.add_parser(
        "split-arenas",
        help="Split a multi-arena tracking CSV or annotation folder into per-arena local-coordinate outputs.",
    )
    split_p.add_argument(
        "source_path",
        help="Tracking CSV (*_tracking.csv) or LabelMe/AnnotationStore folder.",
    )
    split_p.add_argument(
        "-o",
        "--output-dir",
        required=True,
        help="Output directory for per-arena files and multi_arena_manifest.json.",
    )
    split_p.add_argument(
        "--zones-json",
        default=None,
        help="Annolid *_zones.json or arenas JSON defining arena bounding ROIs.",
    )
    split_p.add_argument(
        "--grid",
        default=None,
        help="Uniform grid specification ROWSxCOLS (e.g. 2x2) when --zones-json is omitted.",
    )
    split_p.add_argument(
        "--image-width",
        type=int,
        default=1920,
        help="Source video width in pixels (used with --grid, default: 1920).",
    )
    split_p.add_argument(
        "--image-height",
        type=int,
        default=1080,
        help="Source video height in pixels (used with --grid, default: 1080).",
    )
    split_p.add_argument(
        "--keep-global-coords",
        action="store_true",
        help="Keep original full-frame pixel coordinates instead of re-zeroing to each arena origin.",
    )
    add_json_argument(split_p, help="Print JSON summary.")
    split_p.set_defaults(_handler=resolve("_cmd_split_arenas"))

    mov_p = sub.add_parser(
        "export-movement",
        help="Export pose tracks to Neuroinformatics Unit `movement` NetCDF (.nc) or lean .npz bundle.",
    )
    mov_p.add_argument(
        "source_path",
        help="Pose annotation folder, tracking CSV, DLC, SLEAP, or COCO file.",
    )
    mov_p.add_argument("-o", "--output", required=True, help="Output .nc or .npz path.")
    add_fps_argument(mov_p, default=30.0, help="Frame rate in Hz (default: 30.0).")
    mov_p.add_argument(
        "--px-per-cm",
        type=float,
        default=None,
        help="Uniform spatial calibration (px/cm).",
    )
    mov_p.add_argument(
        "--calibration", default=None, help="Planar homography calibration JSON."
    )
    mov_p.add_argument(
        "--timestamps-csv", default=None, help="Optional hardware frame timestamps CSV."
    )
    mov_p.add_argument(
        "--shape-mode",
        default="auto",
        help="Pose shape mode (auto|points|centroids|all|body-parts).",
    )
    mov_p.add_argument(
        "--fill-missing-frames",
        action="store_true",
        help="Pad unobserved frames with NaN.",
    )
    add_json_argument(mov_p, help="Print JSON summary.")
    mov_p.set_defaults(_handler=resolve("_cmd_export_movement"))

    nwb_p = sub.add_parser(
        "export-nwb",
        help="Export pose tracks and optional behavior ethogram to DANDI-ready NWB (ndx-pose) format.",
    )
    nwb_p.add_argument(
        "source_path",
        help="Pose annotation folder, tracking CSV, DLC, SLEAP, or COCO file.",
    )
    nwb_p.add_argument("-o", "--output", required=True, help="Output .nwb file path.")
    nwb_p.add_argument(
        "--events-csv",
        default=None,
        help="Optional behavior events CSV stored as NWB TimeIntervals.",
    )
    nwb_p.add_argument(
        "--description",
        default="Annolid behavioral tracking session",
        help="NWB session_description.",
    )
    add_fps_argument(nwb_p, default=30.0, help="Frame rate in Hz (default: 30.0).")
    nwb_p.add_argument(
        "--px-per-cm",
        type=float,
        default=None,
        help="Uniform spatial calibration (px/cm).",
    )
    nwb_p.add_argument(
        "--calibration", default=None, help="Planar homography calibration JSON."
    )
    nwb_p.add_argument(
        "--timestamps-csv", default=None, help="Optional hardware frame timestamps CSV."
    )
    nwb_p.add_argument(
        "--shape-mode",
        default="auto",
        help="Pose shape mode (auto|points|centroids|all|body-parts).",
    )
    add_json_argument(nwb_p, help="Print JSON summary.")
    nwb_p.set_defaults(_handler=resolve("_cmd_export_nwb"))


def _register_zone_and_qc_subparsers(
    sub: Any, resolve: Callable[[str], Callable[..., Any]]
) -> None:
    zone_p = sub.add_parser(
        "zone-analysis",
        help="Compute ROI zone occupancy, entries, latencies, place preference, and social proximity summaries.",
    )
    zone_p.add_argument(
        "video_path",
        help="Path to the video file, tracking CSV, or frame annotation directory.",
    )
    zone_p.add_argument(
        "--zone-file",
        default=None,
        help="Optional *_zones.json file defining polygon, rectangle, or circle arena zones.",
    )
    zone_p.add_argument(
        "--zone-policy",
        default=None,
        help="Optional zone correction policy JSON/YAML file.",
    )
    add_fps_argument(zone_p, help="Optional frame rate override (Hz).")
    zone_p.add_argument(
        "--profile",
        default="generic",
        help="Assay profile name (e.g. generic, open_field, elevated_plus_maze, three_chamber_social).",
    )
    zone_p.add_argument(
        "--mode",
        choices=(
            "legacy_csv",
            "zone_metrics",
            "assay_summary",
            "social_summary",
            "zone_corrected_tracked_csv",
        ),
        default="zone_metrics",
        help="Zone export mode (default: zone_metrics).",
    )
    zone_p.add_argument(
        "--anchor-part",
        default=None,
        help="Optional anatomical keypoint anchor (e.g. 'nose') for zone occupancy.",
    )
    zone_p.add_argument(
        "--min-body-overlap",
        type=float,
        default=None,
        help="Optional minimum body bounding-box overlap fraction in (0, 1] required for zone entry (e.g. 0.5 for EPM).",
    )
    zone_p.add_argument(
        "--latency-reference-frame",
        type=int,
        default=None,
        help="Optional reference frame index for first-entry latency calculations.",
    )
    add_output_dir_argument(
        zone_p, help="Optional directory for exported zone CSV and Markdown artifacts."
    )
    add_out_json_argument(
        zone_p, help="Optional path to write the structured zone analysis JSON summary."
    )
    zone_p.add_argument(
        "--events-csv",
        default=None,
        help="Optional path to export contiguous zone visits as a Behavior Event CSV.",
    )
    zone_p.add_argument(
        "--epochs",
        default=None,
        help="Optional named epochs ('Baseline=0:180,CS1=180:210' or JSON/YAML/CSV path) for per-epoch zone CSV.",
    )
    add_json_argument(zone_p, help="Print structured JSON summary to stdout.")
    zone_p.set_defaults(_handler=resolve("_cmd_zone_analysis"))

    bp_ethogram_p = sub.add_parser(
        "body-part-ethogram",
        help="Compute standalone anatomical body-part posture and social-contact ethograms.",
    )
    bp_ethogram_p.add_argument(
        "annotation_dir",
        help="Directory containing LabelMe JSONs or AnnotationStore with body-part polygons.",
    )
    add_fps_argument(
        bp_ethogram_p, default=30.0, help="Frame rate in Hz (default: 30.0)."
    )
    bp_ethogram_p.add_argument(
        "--contact-margin-px",
        type=float,
        default=6.0,
        help="Boundary proximity threshold (px) for directed part-to-part contact bouts (default: 6.0).",
    )
    bp_ethogram_p.add_argument(
        "--min-bout-frames",
        type=int,
        default=1,
        help="Minimum contiguous frames for a contact bout (default: 1).",
    )
    bp_ethogram_p.add_argument(
        "--max-uncertain-frames",
        type=int,
        default=10,
        help="Maximum active-learning uncertain frames to report (default: 10).",
    )
    bp_ethogram_p.add_argument(
        "--camera-view",
        choices=("auto", "top", "oblique", "side", "bottom"),
        default="auto",
        help="Camera viewpoint hint for posture disentanglement (default: auto).",
    )
    bp_ethogram_p.add_argument(
        "--output-prefix",
        default=None,
        help="Optional path prefix for exporting kinematics, bouts, and uncertainty CSVs.",
    )
    bp_ethogram_p.add_argument(
        "--events-csv",
        default=None,
        help="Optional path to export social-contact and posture bouts as a Behavior Event CSV.",
    )
    add_out_json_argument(
        bp_ethogram_p,
        help="Optional path to write the structured body-part ethogram JSON summary.",
    )
    add_json_argument(bp_ethogram_p, help="Print structured JSON summary to stdout.")
    bp_ethogram_p.set_defaults(_handler=resolve("_cmd_body_part_ethogram"))

    gap_report_p = sub.add_parser(
        "gap-report",
        help="Scan a video, tracking CSV, or frame JSON directory for per-instance tracking gaps.",
    )
    gap_report_p.add_argument(
        "source_path",
        help="Path to the video file, tracking CSV, or LabelMe frame JSON directory.",
    )
    add_fps_argument(
        gap_report_p,
        help="Optional frame rate override (Hz) for gap durations in seconds.",
    )
    gap_report_p.add_argument(
        "--no-write-reports",
        action="store_true",
        help="Do not write sibling Markdown and CSV gap report files.",
    )
    add_out_json_argument(
        gap_report_p,
        help="Optional path to write the structured tracking gap JSON report.",
    )
    add_json_argument(gap_report_p, help="Print structured JSON gap report to stdout.")
    gap_report_p.set_defaults(_handler=resolve("_cmd_gap_report"))

    tracking_stats_p = sub.add_parser(
        "tracking-stats",
        help="Aggregate *_tracking_stats.json telemetry across videos into CSVs and summary plots.",
    )
    tracking_stats_p.add_argument(
        "root_dir",
        help="Root directory to recursively scan for *_tracking_stats.json files.",
    )
    add_output_dir_argument(
        tracking_stats_p,
        help="Output directory for CSVs and plots (defaults to <root_dir>/tracking_stats_dashboard).",
    )
    tracking_stats_p.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip matplotlib PNG plot generation.",
    )
    add_out_json_argument(
        tracking_stats_p, help="Optional path to write the tracking stats summary JSON."
    )
    add_json_argument(tracking_stats_p, help="Print structured JSON summary to stdout.")
    tracking_stats_p.set_defaults(_handler=resolve("_cmd_tracking_stats"))

    track_qc_p = sub.add_parser(
        "track-qc",
        help="Audit multi-animal tracks and generate a prioritized active-learning review queue.",
    )
    track_qc_p.add_argument(
        "input_path",
        help="Path to a LabelMe frame JSON directory or Annolid tracking CSV (*_tracking.csv / *_tracked.csv).",
    )
    add_behavior_schema_argument(
        track_qc_p, help="Optional project schema file (project.annolid.json or YAML)."
    )
    add_pose_schema_argument(
        track_qc_p,
        help="Optional PoseSchema JSON/YAML file for anatomical keypoint bone-length checks.",
    )
    track_qc_p.add_argument(
        "--expected-instances",
        type=int,
        default=None,
        help="Expected number of tracked animal instances per frame.",
    )
    add_fps_argument(
        track_qc_p,
        help="Optional recording frame rate (Hz) recorded in report metadata.",
    )
    track_qc_p.add_argument(
        "--max-speed-px",
        type=float,
        default=None,
        help="Explicit centroid velocity threshold (px/frame); defaults to adaptive MAD threshold.",
    )
    track_qc_p.add_argument(
        "--speed-mad-z",
        type=float,
        default=6.0,
        help="Robust MAD z-score multiplier for adaptive velocity spike detection (default: 6.0).",
    )
    track_qc_p.add_argument(
        "--min-jump-px",
        type=float,
        default=25.0,
        help="Minimum displacement floor in pixels for jump and swap checks (default: 25.0).",
    )
    track_qc_p.add_argument(
        "--max-area-ratio",
        type=float,
        default=2.5,
        help="Frame-to-frame mask/bbox area fold-change threshold (default: 2.5).",
    )
    track_qc_p.add_argument(
        "--overlap-iou",
        type=float,
        default=0.25,
        help="Pairwise mask/bbox IoU threshold for close-contact overlap warnings (default: 0.25).",
    )
    track_qc_p.add_argument(
        "--close-contact-px",
        type=float,
        default=80.0,
        help="Centroid proximity threshold (px) for close-contact swap checks (default: 80.0).",
    )
    track_qc_p.add_argument(
        "--max-edge-stretch",
        type=float,
        default=2.5,
        help="Skeleton edge stretch multiplier relative to median bone length (default: 2.5).",
    )
    track_qc_p.add_argument(
        "--min-score",
        type=float,
        default=0.35,
        help="Minimum prediction confidence before flagging low_confidence (default: 0.35).",
    )
    track_qc_p.add_argument(
        "--bout-gap-frames",
        type=int,
        default=5,
        help="Maximum frame gap for merging nearby anomalies into a ReviewBout (default: 5).",
    )
    track_qc_p.add_argument(
        "--top-k",
        type=int,
        default=25,
        help="Maximum number of prioritized ReviewBout windows to emit (default: 25).",
    )
    track_qc_p.add_argument(
        "--strict",
        action="store_true",
        help="Treat warnings as failures (exit code 2).",
    )
    add_json_argument(track_qc_p, help="Print structured JSON report to stdout.")
    track_qc_p.add_argument(
        "--out",
        default=None,
        help="Optional JSON path to write the full track QC report and provenance.",
    )
    track_qc_p.add_argument(
        "--issues-csv",
        default=None,
        help="Optional CSV path to write individual detected tracking anomalies.",
    )
    track_qc_p.add_argument(
        "--review-csv",
        default=None,
        help="Optional CSV path to write the ranked active-learning review queue.",
    )
    track_qc_p.set_defaults(_handler=resolve("_cmd_track_qc"))

    repair_tracks_p = sub.add_parser(
        "repair-tracks",
        help="Audit or repair multi-animal identity switches in LabelMe JSON directories (dry-run by default).",
    )
    repair_tracks_p.add_argument(
        "annotation_dir",
        help="Directory containing per-frame LabelMe JSON annotations.",
    )
    repair_tracks_p.add_argument(
        "--mode",
        choices=("temporal", "governor"),
        default="temporal",
        help="Repair engine: 'temporal' multi-cue continuity or 'governor' zone/evidence policy (default: temporal).",
    )
    repair_tracks_p.add_argument(
        "--apply",
        action="store_true",
        help="Write repaired identities back to frame JSON files (defaults to safe dry-run).",
    )
    add_start_frame_argument(
        repair_tracks_p,
        help="Inclusive start frame for repair (also the reference anchor start in temporal mode; default: 0).",
    )
    add_end_frame_argument(
        repair_tracks_p,
        help="Optional inclusive end frame bound for repair (default: all frames).",
    )
    repair_tracks_p.add_argument(
        "--expected-instances",
        type=int,
        default=None,
        help="Expected number of tracked animal instances in temporal mode.",
    )
    repair_tracks_p.add_argument(
        "--max-gap-frames",
        type=int,
        default=5,
        help="Maximum occlusion gap frames to fill/carry forward in temporal mode (default: 5).",
    )
    repair_tracks_p.add_argument(
        "--max-match-distance",
        type=float,
        default=80.0,
        help="Maximum centroid matching distance in pixels for temporal repair (default: 80.0).",
    )
    repair_tracks_p.add_argument(
        "--policy",
        default=None,
        help="Path to a GovernorPolicy JSON/YAML file (required when --mode governor).",
    )
    repair_tracks_p.add_argument(
        "--zones",
        default=None,
        help="Optional zone shapes JSON file for --mode governor.",
    )
    repair_tracks_p.add_argument(
        "--report-out",
        default=None,
        help="Optional path for the detailed engine audit JSON report.",
    )
    repair_tracks_p.add_argument(
        "--json-out",
        default=None,
        help="Optional path to write the CLI repair summary JSON.",
    )
    add_json_argument(repair_tracks_p, help="Print structured JSON summary to stdout.")
    repair_tracks_p.set_defaults(_handler=resolve("_cmd_repair_tracks"))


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


def _register_classic_bgsub_subparser(
    sub: Any, resolve: Callable[[str], Callable[..., Any]]
) -> None:
    bg_p = sub.add_parser(
        "track-bgsub",
        help="Training-free CPU single-animal background-subtraction tracker with wire removal, exclusion masks, epochs, and batch visual QC.",
    )
    bg_p.add_argument(
        "source_path",
        help="Path to a video file or directory of videos for batch tracking.",
    )
    bg_p.add_argument(
        "--polarity",
        choices=("abs", "dark", "light"),
        default="abs",
        help="Contrast polarity relative to median background (default: abs).",
    )
    bg_p.add_argument(
        "--percentile",
        type=float,
        default=99.5,
        help="Difference percentile cutoff for center-of-mass localization (default: 99.5).",
    )
    bg_p.add_argument(
        "--peak-fraction",
        type=float,
        default=None,
        help="Optional crop-invariant cutoff as fraction of frame peak difference in (0, 1) (e.g. 0.45); overrides --percentile when set.",
    )
    bg_p.add_argument(
        "--min-pixel-diff",
        type=float,
        default=5.0,
        help="Minimum grayscale difference floor to avoid tracking pure noise (default: 5.0).",
    )
    bg_p.add_argument(
        "--no-largest-component",
        action="store_true",
        help="Disable highest-mass connected-component filtering (use global foreground COM).",
    )
    bg_p.add_argument(
        "--remove-wire",
        action="store_true",
        help="Apply morphological opening to suppress overhead fiberoptic/miniscope tethers.",
    )
    bg_p.add_argument(
        "--wire-kernel",
        type=int,
        default=5,
        help="Morphological opening kernel size in px (between wire and body width; default: 5).",
    )
    bg_p.add_argument(
        "--no-window",
        action="store_true",
        help="Disable soft spatial prior-location weighting window.",
    )
    bg_p.add_argument(
        "--window-size",
        type=int,
        default=100,
        help="Prior-location search window width in full-resolution pixels (default: 100).",
    )
    bg_p.add_argument(
        "--window-weight",
        type=float,
        default=0.9,
        help="Soft weighting factor in [0, 1] suppressing detections outside window (default: 0.9).",
    )
    bg_p.add_argument(
        "--downsample",
        type=float,
        default=1.0,
        help="On-the-fly in-memory spatial downsampling factor in (0, 1] (default: 1.0).",
    )
    bg_p.add_argument(
        "--crop",
        default=None,
        help="Optional crop box 'x,y,width,height' in source pixel coordinates.",
    )
    bg_p.add_argument(
        "--reference-frames",
        type=int,
        default=50,
        help="Number of frames sampled to compute median background reference (default: 50).",
    )
    bg_p.add_argument(
        "--reference-video",
        default=None,
        help="Optional empty-arena video file used to compute background reference.",
    )
    bg_p.add_argument(
        "--start-frame",
        type=int,
        default=0,
        help="Starting frame index (0-based, default: 0).",
    )
    bg_p.add_argument(
        "--end-frame",
        type=int,
        default=None,
        help="Optional exclusive ending frame index.",
    )
    bg_p.add_argument(
        "--instance-name",
        default="subject_1",
        help="Instance name written to tracking CSV (default: subject_1).",
    )
    bg_p.add_argument(
        "--zone-file",
        default=None,
        help="Optional *_zones.json containing positive ROIs and/or exclusion_mask polygons.",
    )
    bg_p.add_argument(
        "--px-per-cm",
        type=float,
        default=None,
        help="Optional uniform spatial scale (px/cm) for physical distance.",
    )
    bg_p.add_argument(
        "--calibration",
        default=None,
        help="Optional planar calibration JSON file.",
    )
    bg_p.add_argument(
        "--timestamps-csv",
        default=None,
        help="Optional hardware frame timestamps CSV.",
    )
    add_fps_argument(bg_p, help="Optional FPS override (Hz).")
    bg_p.add_argument(
        "--epochs",
        default=None,
        help="Optional named epochs ('Baseline=0:180,CS1=180:210' or JSON/YAML/CSV path).",
    )
    bg_p.add_argument(
        "--epoch-unit",
        choices=("seconds", "frames"),
        default="seconds",
        help="Default unit for inline epoch specs (default: seconds).",
    )
    bg_p.add_argument(
        "--events-csv",
        default=None,
        help="Optional BORIS/behavior events CSV to derive named cue epochs.",
    )
    bg_p.add_argument(
        "--event-behaviors",
        default=None,
        help="Optional comma-separated behavior names to filter when deriving epochs from --events-csv.",
    )
    bg_p.add_argument(
        "--preview-examples",
        type=int,
        default=0,
        help="Optional count of random frames to save in a side-by-side preview PNG grid.",
    )
    bg_p.add_argument(
        "--qa-video",
        action="store_true",
        help="Export an annotated verification video clip.",
    )
    bg_p.add_argument(
        "--probe-decode",
        action="store_true",
        help="Run fast OpenCV decode/seek readability preflight before tracking.",
    )
    add_output_dir_argument(
        bg_p,
        help="Directory to write tracking CSV, QC visuals, summary JSON, and batch contact sheets.",
    )
    add_json_argument(bg_p, help="Print structured JSON summary to stdout.")
    bg_p.set_defaults(_handler=resolve("_cmd_track_bgsub"))


def register_tracking_pose_subparsers(
    sub: Any,
    resolve_handler: Optional[Callable[[str], Callable[..., Any]]] = None,
) -> None:
    """Register tracking QC, kinematics, zone, body-part, and pose analytics subparsers."""
    resolve = resolve_handler or _default_resolve_handler()
    _register_trajectory_export_subparsers(sub, resolve)
    _register_zone_and_qc_subparsers(sub, resolve)
    _register_body_part_subparsers(sub, resolve)
    _register_pose_processing_subparsers(sub, resolve)
    _register_pose_render_bench_3d_subparsers(sub, resolve)
    _register_vlm_keypoint_draft_subparsers(sub, resolve)
    _register_classic_bgsub_subparser(sub, resolve)
