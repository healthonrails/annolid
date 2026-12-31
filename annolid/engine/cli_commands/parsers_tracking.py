"""Trajectory export, zone/QC, and classical background-subtraction CLI subparsers."""

from __future__ import annotations

from typing import Any, Callable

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
    "_register_classic_bgsub_subparser",
    "_register_trajectory_export_subparsers",
    "_register_zone_and_qc_subparsers",
]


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
