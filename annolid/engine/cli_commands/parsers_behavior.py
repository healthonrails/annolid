"""Behavior analytics, BORIS, Glitter2, and unified report CLI subparsers."""

from __future__ import annotations

from typing import Any, Callable, Optional

__all__ = [
    "register_behavior_subparsers",
]


def _default_resolve_handler() -> Callable[[str], Callable[..., Any]]:
    from annolid.engine.cli_commands.parser_builders import _make_handler_resolver

    return _make_handler_resolver()


def register_behavior_subparsers(
    sub: Any,
    resolve_handler: Optional[Callable[[str], Callable[..., Any]]] = None,
) -> None:
    """Register behavior analytics, BORIS, Glitter2, and unified report subparsers."""
    resolve = resolve_handler or _default_resolve_handler()

    time_budget_p = sub.add_parser(
        "time-budget",
        help="Compute behavior time-budget and bout summaries from an event CSV.",
    )
    time_budget_p.add_argument(
        "events_csv",
        help="Path to a behavior event CSV export.",
    )
    time_budget_p.add_argument(
        "-o",
        "--output",
        "--output-csv",
        dest="output",
        default=None,
        help="Optional CSV path to write the time-budget summary.",
    )
    time_budget_p.add_argument(
        "--json-out",
        default=None,
        help="Optional JSON path to write the structured time-budget report.",
    )
    time_budget_p.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON report to stdout instead of a formatted table.",
    )
    time_budget_p.add_argument(
        "--strict",
        action="store_true",
        help="Fail with exit code 2 if unmatched start/end events are encountered.",
    )
    time_budget_p.add_argument(
        "--bin-size",
        type=float,
        default=None,
        help="Optional bin width (seconds) for a binned secondary time-budget table.",
    )
    time_budget_p.add_argument(
        "--session-duration",
        type=float,
        default=None,
        help="Optional explicit session duration (seconds) for %% of session denominator.",
    )
    time_budget_p.add_argument(
        "--schema",
        default=None,
        help="Optional project schema file (project.annolid.json or YAML).",
    )
    time_budget_p.add_argument(
        "--bout-profile",
        choices=("aggression",),
        default=None,
        help="Optional bout preset (e.g., aggression).",
    )
    time_budget_p.add_argument(
        "--bout-name",
        default="custom_bout",
        help="Name for a custom bout definition (used with --bout-behaviors).",
    )
    time_budget_p.add_argument(
        "--bout-behaviors",
        default=None,
        help="Comma-separated behaviors to group into bouts.",
    )
    time_budget_p.add_argument(
        "--bout-initiation-behaviors",
        default=None,
        help="Comma-separated behaviors counted as bout initiations.",
    )
    time_budget_p.add_argument(
        "--bout-gap-seconds",
        type=float,
        default=None,
        help="Maximum gap (seconds) between intervals within the same bout.",
    )
    time_budget_p.add_argument(
        "--start-time",
        type=float,
        default=None,
        help="Optional analysis window start time (seconds) to clip intervals.",
    )
    time_budget_p.add_argument(
        "--end-time",
        type=float,
        default=None,
        help="Optional analysis window end time (seconds) to clip intervals.",
    )
    time_budget_p.add_argument(
        "--exclude-behaviors",
        default=None,
        help="Comma-separated behaviors (e.g. out_of_sight) subtracted from per-subject session duration.",
    )
    time_budget_p.add_argument(
        "--cooccurrence-csv",
        default=None,
        help="Optional CSV path to write pairwise behavioral co-occurrence statistics.",
    )
    time_budget_p.add_argument(
        "--ethogram-svg",
        default=None,
        help="Optional SVG path to render a multi-subject State/Point ethogram.",
    )
    time_budget_p.add_argument(
        "--transitions-dot",
        default=None,
        help="Optional Graphviz DOT path for sequential behavioral transitions.",
    )
    time_budget_p.add_argument(
        "--transitions-svg",
        default=None,
        help="Optional standalone SVG path for sequential behavioral transitions.",
    )
    time_budget_p.add_argument(
        "--external-data",
        action="append",
        default=None,
        help="Optional external physiological/hardware CSV/TSV file(s) to align against behaviors.",
    )
    time_budget_p.add_argument(
        "--external-offset",
        type=float,
        default=0.0,
        help="Time offset in seconds added to external data timestamps (default: 0.0).",
    )
    time_budget_p.add_argument(
        "--external-data-svg",
        default=None,
        help="Optional SVG path to render synchronized external traces with shaded behavior bouts.",
    )
    time_budget_p.set_defaults(_handler=resolve("_cmd_time_budget"))

    qc_p = sub.add_parser(
        "behavior-qc",
        help="Validate behavior event CSVs for unpaired states and schema exclusions.",
    )
    qc_p.add_argument(
        "events_csv",
        help="Path to a behavior event CSV export.",
    )
    qc_p.add_argument(
        "--schema",
        default=None,
        help="Optional project schema file (project.annolid.json or YAML).",
    )
    qc_p.add_argument(
        "--strict",
        action="store_true",
        help="Treat warnings as failures (exit code 2).",
    )
    qc_p.add_argument(
        "--strict-schema",
        action="store_true",
        help="Treat undeclared behaviors, subjects, or modifiers as errors.",
    )
    qc_p.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON report to stdout.",
    )
    qc_p.add_argument(
        "--out",
        default=None,
        help="Optional JSON path to write the QC report.",
    )
    qc_p.add_argument(
        "--csv-out",
        default=None,
        help="Optional CSV path to write detected QC issues.",
    )
    qc_p.set_defaults(_handler=resolve("_cmd_behavior_qc"))

    irr_p = sub.add_parser(
        "behavior-irr",
        help="Compute Inter-Rater Reliability (Cohen's & Fleiss' kappa) across 2+ CSVs.",
    )
    irr_p.add_argument(
        "events_csvs",
        nargs="+",
        help="Paths to 2 or more behavior event CSV files to compare.",
    )
    irr_p.add_argument(
        "--rater-names",
        default=None,
        help="Optional comma-separated rater labels matching input CSV order.",
    )
    irr_p.add_argument(
        "--schema",
        default=None,
        help="Optional project schema file (project.annolid.json or YAML).",
    )
    irr_p.add_argument(
        "--bin-seconds",
        type=float,
        default=0.1,
        help="Time-unit rasterization bin width in seconds (default: 0.1).",
    )
    irr_p.add_argument(
        "--onset-tolerance-seconds",
        type=float,
        default=0.5,
        help="Maximum timestamp offset (seconds) for matching event onsets (default: 0.5).",
    )
    irr_p.add_argument(
        "--subject",
        default=None,
        help="Optional subject name filter.",
    )
    irr_p.add_argument(
        "--pool-subjects",
        action="store_true",
        help="Pool events across all subjects per behavior.",
    )
    irr_p.add_argument(
        "--session-start",
        type=float,
        default=None,
        help="Explicit evaluation window start time in seconds.",
    )
    irr_p.add_argument(
        "--session-end",
        type=float,
        default=None,
        help="Explicit evaluation window end time in seconds.",
    )
    irr_p.add_argument(
        "--session-duration",
        type=float,
        default=None,
        help="Explicit evaluation window duration in seconds from session start.",
    )
    irr_p.add_argument(
        "--include-empty-schema-behaviors",
        action="store_true",
        help="Include zero-occurrence behaviors from --schema in IRR rows.",
    )
    irr_p.add_argument(
        "--min-kappa",
        type=float,
        default=None,
        help="Optional quality gate: fail with exit code 2 if macro Cohen's kappa is below this threshold.",
    )
    irr_p.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON report to stdout.",
    )
    irr_p.add_argument(
        "--out",
        default=None,
        help="Optional JSON path to write the full IRR report.",
    )
    irr_p.add_argument(
        "--csv-out",
        default=None,
        help="Optional CSV path to write per-behavior IRR metrics.",
    )
    irr_p.add_argument(
        "--disagreements-csv",
        default=None,
        help="Optional CSV path to write contiguous rater disagreement windows for adjudication.",
    )
    irr_p.set_defaults(_handler=resolve("_cmd_behavior_irr"))

    cohort_p = sub.add_parser(
        "behavior-cohort",
        help="Aggregate multi-animal cohort behavior endpoints and Markov transition matrices.",
    )
    cohort_p.add_argument(
        "events_csvs",
        nargs="*",
        help="Optional behavior event CSV files or directories (may be combined with --manifest).",
    )
    cohort_p.add_argument(
        "--manifest",
        default=None,
        help="Optional CSV or JSON cohort manifest mapping recordings to experimental groups.",
    )
    cohort_p.add_argument(
        "--metadata-csv",
        default=None,
        help="Optional metadata CSV to unblind/join experimental group assignments onto recordings.",
    )
    cohort_p.add_argument(
        "--schema",
        default=None,
        help="Optional project schema file (project.annolid.json or YAML).",
    )
    cohort_p.add_argument(
        "--session-duration",
        type=float,
        default=None,
        help="Optional explicit session duration override in seconds for % session and censored latency.",
    )
    cohort_p.add_argument(
        "--max-transition-gap",
        type=float,
        default=None,
        help="Optional maximum inter-event gap (seconds) counted as a Markov transition.",
    )
    cohort_p.add_argument(
        "--exclude-self-transitions",
        action="store_true",
        help="Exclude repeated B->B self-transitions when computing transition probabilities.",
    )
    cohort_p.add_argument(
        "--include-schema-behaviors",
        action="store_true",
        help="Include zero-occurrence behaviors declared in --schema across cohort tables.",
    )
    cohort_p.add_argument(
        "--unit",
        choices=("subject", "recording"),
        default="subject",
        help="Experimental unit for inferential comparisons ('subject' or 'recording' to prevent dyadic pseudoreplication).",
    )
    cohort_p.add_argument(
        "--strict",
        action="store_true",
        help="Fail with exit code 2 if unmatched state start/stop events are encountered.",
    )
    cohort_p.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON cohort report to stdout.",
    )
    cohort_p.add_argument(
        "--out",
        default=None,
        help="Optional JSON path to write the full cohort report and provenance.",
    )
    cohort_p.add_argument(
        "--summary-csv",
        default=None,
        help="Optional CSV path to write group-level mean/SD/SEM/median/IQR summaries.",
    )
    cohort_p.add_argument(
        "--subjects-csv",
        default=None,
        help="Optional CSV path to write tidy per-(recording, subject, behavior) rows.",
    )
    cohort_p.add_argument(
        "--transitions-csv",
        default=None,
        help="Optional CSV path to write first-order Markov transition probabilities and lift.",
    )
    cohort_p.add_argument(
        "--comparisons-csv",
        default=None,
        help="Optional CSV path to write inferential between-group hypothesis test and effect-size rows.",
    )
    cohort_p.add_argument(
        "--transitions-dot",
        default=None,
        help="Optional Graphviz DOT path to export behavioral transition pathways.",
    )
    cohort_p.add_argument(
        "--transitions-svg",
        default=None,
        help="Optional standalone SVG path to render behavioral transition pathways.",
    )
    cohort_p.set_defaults(_handler=resolve("_cmd_behavior_cohort"))

    bsearch_p = sub.add_parser(
        "behavior-search",
        help="Search video frames or clips for behaviors by text or exemplar frame using ONNX EmbeddingGemma 2.",
    )
    bsearch_p.add_argument("video", help="Path to the source video file.")
    bsearch_p.add_argument(
        "--query",
        default=None,
        help="Natural-language behavior description (e.g. 'mouse grooming').",
    )
    bsearch_p.add_argument(
        "--query-frame",
        type=int,
        default=None,
        help="Reference frame index for visual or hybrid frame similarity search.",
    )
    bsearch_p.add_argument(
        "--query-image",
        default=None,
        help="Optional external exemplar image path for visual similarity search.",
    )
    bsearch_p.add_argument(
        "--behaviors",
        default=None,
        help="Comma-separated behavior labels for zero-shot multi-behavior scoring.",
    )
    bsearch_p.add_argument(
        "--backend",
        choices=("embeddinggemma2_onnx", "dinov3", "qwen3vl"),
        default="embeddinggemma2_onnx",
        help="Embedding backend (default: embeddinggemma2_onnx).",
    )
    bsearch_p.add_argument(
        "--model-id",
        default=None,
        help="Optional Hugging Face repo id or local ONNX directory override.",
    )
    bsearch_p.add_argument(
        "--quantization",
        choices=("q4", "quantized", "q4f16", "fp32", "fp16"),
        default="q4",
        help="ONNX EmbeddingGemma 2 quantization preset (default: q4).",
    )
    bsearch_p.add_argument(
        "--matryoshka-dim",
        type=int,
        choices=(128, 256, 512, 768),
        default=None,
        help="Optional Matryoshka truncated embedding dimension (128, 256, 512, or 768).",
    )
    bsearch_p.add_argument(
        "--soft-tokens",
        type=int,
        choices=(70, 140, 280, 560),
        default=None,
        help="ONNX EmbeddingGemma 2 visual soft-token budget per frame (default: 140; 70 is fastest on CPU).",
    )
    bsearch_p.add_argument(
        "--stride",
        type=int,
        default=5,
        help="Sample every Nth frame across the video (default: 5).",
    )
    bsearch_p.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on the number of sampled frames/windows.",
    )
    bsearch_p.add_argument(
        "--clip-frames",
        type=int,
        default=1,
        help="Frames per temporal clip window (1 = single frame, 4/8 = short behavior clip).",
    )
    bsearch_p.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Batch size for single-frame ONNX embedding extraction (default: 4).",
    )
    bsearch_p.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Minimum cosine similarity to keep a match; omit for adaptive auto-threshold.",
    )
    bsearch_p.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Maximum number of top matches to return (default: 50).",
    )
    bsearch_p.add_argument(
        "--overlay-shapes",
        action="store_true",
        help="Overlay existing LabelMe/AnnotationStore shapes before embedding.",
    )
    bsearch_p.add_argument(
        "--annotation-dir",
        default=None,
        help="Optional annotation directory for --overlay-shapes.",
    )
    bsearch_p.add_argument(
        "--index-cache",
        default=None,
        help="Optional .npz file path to save/reuse video frame embeddings across queries.",
    )
    bsearch_p.add_argument(
        "--auto-cache",
        action="store_true",
        help="Automatically save/reuse bounded .npz frame embedding caches under ~/.cache/annolid/embedding_search.",
    )
    bsearch_p.add_argument(
        "--out",
        default=None,
        help="Optional JSON file path to write full search results and bouts.",
    )
    bsearch_p.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON search results to stdout.",
    )
    bsearch_p.set_defaults(_handler=resolve("_cmd_behavior_search"))

    boris_import_p = sub.add_parser(
        "boris-import",
        help="Import a BORIS (.boris) project into Annolid schema, event CSVs, and cohort manifest.",
    )
    boris_import_p.add_argument(
        "boris_file",
        help="Path to a .boris JSON project file.",
    )
    boris_import_p.add_argument(
        "-o",
        "--output-dir",
        required=True,
        help="Target directory for project.annolid.json, <obs>_events.csv, and cohort_manifest.json.",
    )
    boris_import_p.add_argument(
        "--observations",
        default=None,
        help="Optional comma-separated observation IDs to import.",
    )
    boris_import_p.add_argument(
        "--apply-time-offset",
        action="store_true",
        help="Add each observation's BORIS time_offset to event timestamps.",
    )
    boris_import_p.add_argument(
        "--group-variable",
        default=None,
        help="Optional BORIS independent variable name used as experimental group in cohort_manifest.json.",
    )
    boris_import_p.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON import summary to stdout.",
    )
    boris_import_p.set_defaults(_handler=resolve("_cmd_boris_import"))

    boris_export_p = sub.add_parser(
        "boris-export",
        help="Export Annolid schema and event CSVs to BORIS (.boris) and/or BORIS CSV/TSV tables.",
    )
    boris_export_p.add_argument(
        "events_csvs",
        nargs="*",
        help="Zero or more behavior event CSV/TSV files to include as observations.",
    )
    boris_export_p.add_argument(
        "--schema",
        default=None,
        help="Optional project.annolid.json (or YAML) schema file.",
    )
    boris_export_p.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output path (.boris by default, or CSV/TSV when --format is tabular-csv/aggregated-csv).",
    )
    boris_export_p.add_argument(
        "--format",
        choices=("boris", "tabular-csv", "aggregated-csv"),
        default="boris",
        help="Primary format written to -o/--output (default: boris).",
    )
    boris_export_p.add_argument(
        "--tabular-csv",
        default=None,
        help="Optional output path for BORIS Tabular Events CSV/TSV (START/STOP/POINT).",
    )
    boris_export_p.add_argument(
        "--aggregated-csv",
        default=None,
        help="Optional output path for BORIS Aggregated Events CSV/TSV (Start/Stop/Duration).",
    )
    boris_export_p.add_argument(
        "--project-name",
        default="Annolid Behavioral Project",
        help="Project title stored in the exported .boris file.",
    )
    boris_export_p.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON export summary to stdout.",
    )
    boris_export_p.set_defaults(_handler=resolve("_cmd_boris_export"))

    glitter2_export_p = sub.add_parser(
        "glitter2-export",
        help="Export Annolid tracking CSV and video to Glitter2 NIX CSV (and optional annotated video).",
    )
    glitter2_export_p.add_argument(
        "tracking_csv",
        help="Path to the Annolid tracking results CSV file.",
    )
    glitter2_export_p.add_argument(
        "-v",
        "--video",
        required=True,
        help="Path to the corresponding source video file.",
    )
    glitter2_export_p.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output Glitter2 NIX CSV path (defaults to <tracking_stem>_nix.csv).",
    )
    glitter2_export_p.add_argument(
        "--output-video",
        default=None,
        help="Optional output path for the annotated tracked video (defaults to <video_stem>_tracked.mp4).",
    )
    glitter2_export_p.add_argument(
        "--zone-info",
        default=None,
        help="Optional LabelMe zone JSON file path or background polygon coordinates string.",
    )
    glitter2_export_p.add_argument(
        "--score-threshold",
        type=float,
        default=0.15,
        help="Minimum detection score threshold in [0.0, 1.0] (default: 0.15).",
    )
    glitter2_export_p.add_argument(
        "--motion-threshold",
        type=float,
        default=0.0,
        help="Optical-flow motion threshold for freezing analysis (default: 0.0 disables).",
    )
    glitter2_export_p.add_argument(
        "--deep",
        action="store_true",
        help="Use deep deformation flow model when computing motion/freezing.",
    )
    glitter2_export_p.add_argument(
        "--pretrained-model",
        default=None,
        help="Optional pretrained motion model checkpoint (.pt/.pth) for deep flow.",
    )
    glitter2_export_p.add_argument(
        "--subject-names",
        default=None,
        help="Optional comma-separated list of subject names (e.g. mouse_01,mouse_02).",
    )
    glitter2_export_p.add_argument(
        "--behavior-names",
        default=None,
        help="Optional comma-separated list of behavior names (e.g. grooming,rearing).",
    )
    glitter2_export_p.add_argument(
        "--overlap-threshold",
        type=float,
        default=0.00001,
        help="Minimum mask IoU overlap threshold for animal-in-zone events.",
    )
    glitter2_export_p.add_argument(
        "--no-overlay-mask",
        action="store_true",
        help="Disable segmentation mask overlays on the rendered video.",
    )
    glitter2_export_p.add_argument(
        "--no-video",
        action="store_true",
        help="Skip rendering the annotated *_tracked.mp4 video and export NIX CSV only.",
    )
    glitter2_export_p.add_argument(
        "--no-swap-left-right",
        action="store_true",
        help="Disable automatic Left/Right label swapping across the horizontal video midpoint.",
    )
    glitter2_export_p.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON export summary to stdout.",
    )
    glitter2_export_p.set_defaults(_handler=resolve("_cmd_glitter2_export"))

    report_p = sub.add_parser(
        "report",
        help="Generate a unified self-contained HTML5 + inline SVG + Markdown + JSON scientific report.",
    )
    report_p.add_argument(
        "source_path",
        help="Path to a video, tracking CSV, frame JSON directory, or workspace directory.",
    )
    report_p.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for analysis_report.{html,md,json}.",
    )
    report_p.add_argument(
        "--events-csv",
        default=None,
        help="Optional Behavior Event CSV for Time Budget and Ethogram QC sections.",
    )
    report_p.add_argument(
        "--zone-file",
        default=None,
        help="Optional *_zones.json file for Spatial Zone & Place-Preference section.",
    )
    report_p.add_argument(
        "--schema",
        default=None,
        help="Optional project schema file (project.annolid.json or YAML).",
    )
    report_p.add_argument(
        "--pose-schema",
        default=None,
        help="Optional PoseSchema file for anatomical skeleton checks.",
    )
    report_p.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Optional frame rate override in Hz.",
    )
    report_p.add_argument(
        "--px-per-cm",
        type=float,
        default=None,
        help="Optional spatial calibration factor (pixels per cm).",
    )
    report_p.add_argument(
        "--calibration",
        default=None,
        help="Optional planar perspective homography / arena corner calibration JSON file.",
    )
    report_p.add_argument(
        "--title",
        default=None,
        help="Optional custom report title.",
    )
    report_p.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip optional matplotlib PNG plots (deterministic inline SVGs are always included).",
    )
    report_p.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON report manifest to stdout.",
    )
    report_p.set_defaults(_handler=resolve("_cmd_unified_report"))
