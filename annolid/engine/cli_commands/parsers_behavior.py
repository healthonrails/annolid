"""Behavior analytics, BORIS, Glitter2, and unified report CLI subparsers."""

from __future__ import annotations

from typing import Any, Callable, Optional

from annolid.engine.cli_commands.arg_helpers import (
    add_behavior_schema_argument,
    add_fps_argument,
    add_json_argument,
    add_output_dir_argument,
    add_pose_schema_argument,
)

__all__ = [
    "register_behavior_subparsers",
]


def _default_resolve_handler() -> Callable[[str], Callable[..., Any]]:
    from annolid.engine.cli_commands.parser_builders import _make_handler_resolver

    return _make_handler_resolver()


def _register_time_budget_subparser(
    sub: Any, resolve: Callable[[str], Callable[..., Any]]
) -> None:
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
    add_json_argument(
        time_budget_p,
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
    add_behavior_schema_argument(
        time_budget_p,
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
        "--include-modifiers",
        action="store_true",
        help="Stratify time-budget and binned rows by behavior modifiers (BORIS parity).",
    )
    time_budget_p.add_argument(
        "--latency-reference",
        default=None,
        help="Comma-separated reference cue behavior(s) for BORIS cue-to-target latency analysis.",
    )
    time_budget_p.add_argument(
        "--latency-targets",
        default=None,
        help="Optional comma-separated target behavior(s) for cue-to-target latency (defaults to all other behaviors).",
    )
    time_budget_p.add_argument(
        "--latency-edge",
        choices=("start", "end"),
        default="start",
        help="Measure cue-to-target latency from reference behavior 'start' or 'end' (default: start).",
    )
    time_budget_p.add_argument(
        "--latency-max",
        type=float,
        default=None,
        help="Optional maximum latency cutoff (seconds) beyond which a cue is counted as censored.",
    )
    time_budget_p.add_argument(
        "--latency-cross-subject",
        action="store_true",
        help="Match global/cross-subject reference cues against each subject's target behaviors.",
    )
    time_budget_p.add_argument(
        "--latency-csv",
        default=None,
        help="Optional CSV path to write cue-to-target latency summary statistics.",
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
        "--time-budget-svg",
        default=None,
        help="Optional SVG path to render a BORIS-style dual-panel Time Budget duration & occurrences bar chart.",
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
        "--transition-permutations",
        type=int,
        default=0,
        help="Number of Behatrix-style Monte Carlo sequence permutations for transition significance (default: 0 disables).",
    )
    time_budget_p.add_argument(
        "--transitions-sig-csv",
        default=None,
        help="Optional CSV path to write transition permutation significance rows (p-values, z-scores, BH-FDR q).",
    )
    time_budget_p.add_argument(
        "--xlsx-out",
        default=None,
        help="Optional multi-sheet Excel (.xlsx) workbook path containing time budget, latency, co-occurrence, transitions, and events.",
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
    time_budget_p.add_argument(
        "--peth-behavior",
        default=None,
        help="Optional behavior name for event-locked Peri-Event Time Histogram (PETH) over --external-data.",
    )
    time_budget_p.add_argument(
        "--peth-align",
        choices=("onset", "offset"),
        default="onset",
        help="Align PETH to bout onset or offset (default: onset).",
    )
    time_budget_p.add_argument(
        "--peth-pre",
        type=float,
        default=5.0,
        help="Pre-event window in seconds for PETH baseline (default: 5.0).",
    )
    time_budget_p.add_argument(
        "--peth-post",
        type=float,
        default=10.0,
        help="Post-event window in seconds for PETH response (default: 10.0).",
    )
    time_budget_p.add_argument(
        "--peth-bin",
        type=float,
        default=0.1,
        help="PETH bin width in seconds (default: 0.1).",
    )
    time_budget_p.add_argument(
        "--peth-permutations",
        type=int,
        default=200,
        help="Number of circular-shift permutations for PETH 95%% null CI (default: 200; 0 disables).",
    )
    time_budget_p.add_argument(
        "--peth-svg",
        default=None,
        help="Optional SVG path to render the dual-panel PETH heatmap and mean ± SEM trace.",
    )
    time_budget_p.add_argument(
        "--peth-csv",
        default=None,
        help="Optional CSV path to export PETH bin traces and permutation confidence intervals.",
    )
    time_budget_p.set_defaults(_handler=resolve("_cmd_time_budget"))


def _register_behavior_qc_subparser(
    sub: Any, resolve: Callable[[str], Callable[..., Any]]
) -> None:
    qc_p = sub.add_parser(
        "behavior-qc",
        help="Validate behavior event CSVs for unpaired states and schema exclusions.",
    )
    qc_p.add_argument(
        "events_csv",
        help="Path to a behavior event CSV export.",
    )
    add_behavior_schema_argument(
        qc_p, help="Optional project schema file (project.annolid.json or YAML)."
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
    add_json_argument(qc_p, help="Print structured JSON report to stdout.")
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
    qc_p.add_argument(
        "--fix-out",
        default=None,
        help="Optional CSV path to write repaired events (fixes unpaired state bouts and applies optional --shift-seconds / find-replace).",
    )
    qc_p.add_argument(
        "--close-unclosed-at",
        type=float,
        default=None,
        help="Optional timestamp (seconds) at which to close unclosed state starts when --fix-out is set.",
    )
    qc_p.add_argument(
        "--shift-seconds",
        type=float,
        default=None,
        help="Optional time offset (seconds, positive or negative) applied to event timestamps when --fix-out is set.",
    )
    qc_p.add_argument(
        "--find-field",
        choices=("behavior", "subject", "modifier", "comment"),
        default=None,
        help="Optional field for BORIS-style Find & Replace when --fix-out is set.",
    )
    qc_p.add_argument(
        "--find-value",
        default=None,
        help="Value to search for with --find-field and --fix-out.",
    )
    qc_p.add_argument(
        "--replace-value",
        default="",
        help="Replacement value for --find-field / --find-value.",
    )
    qc_p.set_defaults(_handler=resolve("_cmd_behavior_qc"))


def _register_behavior_irr_subparser(
    sub: Any, resolve: Callable[[str], Callable[..., Any]]
) -> None:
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
    add_behavior_schema_argument(
        irr_p, help="Optional project schema file (project.annolid.json or YAML)."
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
        "--include-modifiers",
        action="store_true",
        help="Evaluate IRR agreement on (behavior, modifier) combinations (BORIS v9 parity).",
    )
    irr_p.add_argument(
        "--min-kappa",
        type=float,
        default=None,
        help="Optional quality gate: fail with exit code 2 if macro Cohen's kappa is below this threshold.",
    )
    add_json_argument(irr_p, help="Print structured JSON report to stdout.")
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


def _register_behavior_cohort_subparser(
    sub: Any, resolve: Callable[[str], Callable[..., Any]]
) -> None:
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
    add_behavior_schema_argument(
        cohort_p, help="Optional project schema file (project.annolid.json or YAML)."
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
    add_json_argument(cohort_p, help="Print structured JSON cohort report to stdout.")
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
    cohort_p.add_argument(
        "--transition-permutations",
        type=int,
        default=0,
        help="Number of Behatrix-style Monte Carlo permutations for cohort transition significance (default: 0 disables).",
    )
    cohort_p.add_argument(
        "--transitions-sig-csv",
        default=None,
        help="Optional CSV path to write transition permutation significance results.",
    )
    cohort_p.add_argument(
        "--synthetic-csv",
        default=None,
        help="Optional CSV path to write a BORIS wide Synthetic Time Budget table across cohort recordings.",
    )
    cohort_p.add_argument(
        "--html-report",
        default=None,
        help="Optional HTML5 path to write a self-contained cohort analysis report with inline SVGs.",
    )
    cohort_p.add_argument(
        "--markdown-report",
        default=None,
        help="Optional Markdown path to write a structured cohort summary report.",
    )
    cohort_p.add_argument(
        "--group-bars-svg",
        default=None,
        help="Optional SVG path to render cohort mean ± SEM group comparison bars.",
    )
    cohort_p.add_argument(
        "--xlsx-out",
        default=None,
        help="Optional multi-sheet Excel (.xlsx) workbook path for cohort summaries, comparisons, synthetic budget, and transitions.",
    )
    cohort_p.add_argument(
        "--repeated-measures",
        default=None,
        help="Optional metadata column for within-subject paired t / Wilcoxon (k=2) or Friedman (k>=3) analysis.",
    )
    cohort_p.add_argument(
        "--two-way",
        default=None,
        help="Optional comma-separated two-factor columns (e.g. genotype,sex) for Type-III two-way ANOVA with BH-FDR post-hoc contrasts.",
    )
    cohort_p.add_argument(
        "--stats-metric",
        default="total_duration_s",
        help="CohortSubjectRow metric field for --repeated-measures / --two-way (default: total_duration_s).",
    )
    cohort_p.set_defaults(_handler=resolve("_cmd_behavior_cohort"))


def _register_behavior_search_subparser(
    sub: Any, resolve: Callable[[str], Callable[..., Any]]
) -> None:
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
    add_json_argument(bsearch_p, help="Print structured JSON search results to stdout.")
    bsearch_p.set_defaults(_handler=resolve("_cmd_behavior_search"))


def _register_behavior_analytics_subparsers(
    sub: Any, resolve: Callable[[str], Callable[..., Any]]
) -> None:
    _register_time_budget_subparser(sub, resolve)
    _register_behavior_qc_subparser(sub, resolve)
    _register_behavior_irr_subparser(sub, resolve)
    _register_behavior_cohort_subparser(sub, resolve)
    _register_behavior_search_subparser(sub, resolve)


def _register_boris_glitter_report_subparsers(
    sub: Any, resolve: Callable[[str], Callable[..., Any]]
) -> None:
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
    add_json_argument(
        boris_import_p, help="Print structured JSON import summary to stdout."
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
    add_behavior_schema_argument(
        boris_export_p, help="Optional project.annolid.json (or YAML) schema file."
    )
    boris_export_p.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output path (.boris by default, or CSV/TSV when --format is tabular-csv/aggregated-csv).",
    )
    boris_export_p.add_argument(
        "--format",
        choices=(
            "boris",
            "tabular-csv",
            "aggregated-csv",
            "binary-table",
            "sequences",
            "textgrid",
            "srt",
            "sdis",
            "synthetic-budget",
        ),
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
        "--binary-table-csv",
        default=None,
        help="Optional output path for BORIS Behaviors Binary Table CSV/TSV (0/1 presence per time bin).",
    )
    boris_export_p.add_argument(
        "--binary-bin-size",
        type=float,
        default=1.0,
        help="Time bin width in seconds for --binary-table-csv (default: 1.0).",
    )
    boris_export_p.add_argument(
        "--sequences-out",
        default=None,
        help="Optional output path (.txt or .csv) for Behatrix-compatible behavioral sequences.",
    )
    boris_export_p.add_argument(
        "--textgrid-out",
        default=None,
        help="Optional output path (.TextGrid) for Praat IntervalTier/TextTier export.",
    )
    boris_export_p.add_argument(
        "--srt-out",
        default=None,
        help="Optional output path (.srt) for SubRip video subtitles.",
    )
    boris_export_p.add_argument(
        "--srt-point-duration",
        type=float,
        default=1.0,
        help="Display duration in seconds for point events in --srt-out (default: 1.0).",
    )
    boris_export_p.add_argument(
        "--sdis-out",
        default=None,
        help="Optional output path (.sds) for SDIS / GSEQ sequential analysis.",
    )
    boris_export_p.add_argument(
        "--synthetic-budget-csv",
        default=None,
        help="Optional output path (.csv/.tsv) for BORIS wide Synthetic Time Budget across observations.",
    )
    boris_export_p.add_argument(
        "--synthetic-bin-size",
        type=float,
        default=None,
        help="Optional time bin width (seconds) for binned Synthetic Time Budget.",
    )
    boris_export_p.add_argument(
        "--include-modifiers",
        action="store_true",
        help="Include behavior modifiers in binary table, sequences, SDIS, and synthetic budget exports.",
    )
    boris_export_p.add_argument(
        "--project-name",
        default="Annolid Behavioral Project",
        help="Project title stored in the exported .boris file.",
    )
    add_json_argument(
        boris_export_p, help="Print structured JSON export summary to stdout."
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
    add_json_argument(
        glitter2_export_p, help="Print structured JSON export summary to stdout."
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
    add_output_dir_argument(
        report_p, help="Output directory for analysis_report.{html,md,json}."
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
    add_behavior_schema_argument(
        report_p, help="Optional project schema file (project.annolid.json or YAML)."
    )
    add_pose_schema_argument(
        report_p, help="Optional PoseSchema file for anatomical skeleton checks."
    )
    add_fps_argument(report_p, help="Optional frame rate override in Hz.")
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
        "--timestamps-csv",
        default=None,
        help="Optional per-frame hardware timestamps CSV (Miniscope, Bonsai, FLIR, or generic).",
    )
    report_p.add_argument(
        "--blinding-manifest",
        default=None,
        help="Optional blinding_manifest.json included in the ARRIVE 2.0 Methods & Provenance Card.",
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
        "--exclude-behaviors",
        default=None,
        help="Optional comma-separated behavior codes (e.g. out_of_sight) excluded from time-budget denominators.",
    )
    report_p.add_argument(
        "--include-modifiers",
        action="store_true",
        help="Stratify Section 5 behavior time-budget rows by BORIS modifiers.",
    )
    report_p.add_argument(
        "--behavior-bin-size",
        type=float,
        default=None,
        help="Optional bin width (seconds) for binned time-budget sheets in behavior reports.",
    )
    report_p.add_argument(
        "--latency-reference",
        default=None,
        help="Optional comma-separated cue/reference behavior(s) for Section 5 cue-to-target latency tables.",
    )
    report_p.add_argument(
        "--latency-targets",
        default=None,
        help="Optional comma-separated target behavior(s) for cue-to-target latency.",
    )
    report_p.add_argument(
        "--transition-permutations",
        type=int,
        default=200,
        help="Monte Carlo permutations for Section 5 transition significance (default: 200; 0 disables).",
    )
    report_p.add_argument(
        "--interactions-csv",
        default=None,
        help="Optional directed interactions CSV (winner/loser) to embed Social Hierarchy SVGs and tables.",
    )
    report_p.add_argument(
        "--rankings-csv",
        default=None,
        help="Optional wide/long multi-assay or multi-day rankings CSV to embed the Rank Stability Heatmap SVG.",
    )
    report_p.add_argument(
        "--cohort-manifest",
        default=None,
        help="Optional cohort manifest CSV/JSON to embed group comparisons and Tukey-Kramer/Dunn-Holm post-hoc tables.",
    )
    report_p.add_argument(
        "--xlsx",
        action="store_true",
        help="Also write a multi-sheet analysis_workbook.xlsx in the report output directory.",
    )
    add_json_argument(report_p, help="Print structured JSON report manifest to stdout.")
    report_p.set_defaults(_handler=resolve("_cmd_unified_report"))


def _register_study_blinding_social_subparsers(
    sub: Any, resolve: Callable[[str], Callable[..., Any]]
) -> None:
    timing_p = sub.add_parser(
        "check-timing",
        help="Audit a video for Variable Frame Rate (VFR) drift or dropped frames, with optional CFR export.",
    )
    timing_p.add_argument("video_path", help="Path to the input video file.")
    timing_p.add_argument(
        "--max-packets",
        type=int,
        default=3000,
        help="Maximum video packets to inspect via ffprobe (default: 3000).",
    )
    timing_p.add_argument(
        "--to-cfr",
        default=None,
        help="Optional output video path to transcode atomically to Constant Frame Rate (CFR).",
    )
    timing_p.add_argument(
        "--target-fps",
        type=float,
        default=None,
        help="Optional explicit target FPS when using --to-cfr.",
    )
    timing_p.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 2 if VFR, dropped-frame timing gaps, or decode failures are detected.",
    )
    timing_p.add_argument(
        "--probe-decode",
        action="store_true",
        help="Also run fast OpenCV sequential-decode and random-seek readability preflight.",
    )
    timing_p.add_argument(
        "--decode-max-frames",
        type=int,
        default=300,
        help="Maximum frames probed by --probe-decode (default: 300).",
    )
    add_json_argument(timing_p, help="Print structured JSON timing report to stdout.")
    timing_p.set_defaults(_handler=resolve("_cmd_check_timing"))

    blind_p = sub.add_parser(
        "blind",
        help="Create zero-copy blinded scoring manifests, inspect status, and unblind to cohort metadata CSV.",
    )
    blind_sub = blind_p.add_subparsers(dest="blind_action")

    blind_create = blind_sub.add_parser(
        "create",
        help="Create a randomized zero-copy blinding manifest and restricted 0o600 key.",
    )
    blind_create.add_argument(
        "media_paths",
        nargs="+",
        help="Video or session paths to randomize and mask.",
    )
    blind_create.add_argument(
        "-o",
        "--output-dir",
        required=True,
        help="Output directory for blinding_manifest.json (and default blinding_key.json).",
    )
    blind_create.add_argument(
        "--metadata-csv",
        default=None,
        help="Optional experimental group metadata CSV to store in the private unblinding key.",
    )
    blind_create.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional deterministic integer shuffle seed.",
    )
    blind_create.add_argument(
        "--prefix",
        default="blind",
        help="Blinded alias prefix (default: blind).",
    )
    blind_create.add_argument(
        "--key-out",
        default=None,
        help="Optional separate path to store the private blinding_key.json file.",
    )
    blind_create.add_argument(
        "--study-name",
        default="",
        help="Optional study name recorded in the manifest.",
    )
    add_json_argument(blind_create, help="Print JSON output.")
    blind_create.set_defaults(_handler=resolve("_cmd_blind"))

    blind_status = blind_sub.add_parser(
        "status",
        help="Summarize completion progress and audit events in a blinding_manifest.json file.",
    )
    blind_status.add_argument("manifest_path", help="Path to blinding_manifest.json.")
    add_json_argument(blind_status, help="Print JSON output.")
    blind_status.set_defaults(_handler=resolve("_cmd_blind"))

    blind_unblind = blind_sub.add_parser(
        "unblind",
        help="Export a cohort-compatible metadata CSV from a private blinding_key.json file.",
    )
    blind_unblind.add_argument("key_path", help="Path to blinding_key.json.")
    blind_unblind.add_argument(
        "-o",
        "--output-csv",
        required=True,
        help="Destination CSV path for unblinded cohort metadata.",
    )
    add_json_argument(blind_unblind, help="Print JSON output.")
    blind_unblind.set_defaults(_handler=resolve("_cmd_blind"))
    blind_p.set_defaults(_handler=resolve("_cmd_blind"))

    hier_p = sub.add_parser(
        "social-hierarchy",
        help="Compute Elo ratings, Normalized David's Score, Landau's h', steepness, triangle transitivity, multi-assay rank stability, and SVGs.",
    )
    hier_p.add_argument(
        "interactions_csv",
        nargs="?",
        default=None,
        help="CSV with directed interactions (winner/loser or actor/recipient) or tracking CSV when --from-tracking is set.",
    )
    hier_p.add_argument(
        "--from-tracking",
        action="store_true",
        help="Derive directed chase/displacement/approach interactions directly from a multi-animal tracking CSV.",
    )
    hier_p.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Frame rate used with --from-tracking (default: 30.0).",
    )
    hier_p.add_argument(
        "--px-per-cm",
        type=float,
        default=None,
        help="Optional spatial scale (pixels per cm) used with --from-tracking.",
    )
    hier_p.add_argument(
        "--stability-csv",
        default=None,
        help="Optional wide or long multi-assay/multi-day rankings CSV (e.g. FPCT, Tube Test, WST) for rank concordance and heatmap SVG.",
    )
    hier_p.add_argument(
        "--higher-is-more-dominant",
        action="store_true",
        help="Interpret values in --stability-csv as dominance scores (higher = rank #1) rather than ranks (1 = rank #1).",
    )
    hier_p.add_argument(
        "--behaviors",
        default=None,
        help="Optional comma-separated behavior filter (e.g. chase,attack,push,retreat,displacement).",
    )
    hier_p.add_argument(
        "--initial-elo",
        type=float,
        default=1000.0,
        help="Starting Elo rating for all subjects (default: 1000.0).",
    )
    hier_p.add_argument(
        "--k-factor",
        type=float,
        default=100.0,
        help="Elo rating update K-factor (default: 100.0).",
    )
    add_output_dir_argument(
        hier_p,
        help="Optional directory to write JSON, CSV, Elo SVG, Dominance Network SVG, and Stability Heatmap SVG.",
    )
    add_json_argument(hier_p, help="Print JSON report.")
    hier_p.set_defaults(_handler=resolve("_cmd_social_hierarchy"))

    study_p = sub.add_parser(
        "study",
        help="Initialize or inspect a crash-safe resumable Batch Study Manifest with workspace profiles.",
    )
    study_sub = study_p.add_subparsers(dest="study_action")
    study_init = study_sub.add_parser(
        "init",
        help="Scan a cohort video directory into a resumable study_manifest.json.",
    )
    study_init.add_argument("root_dir", help="Directory containing cohort videos.")
    study_init.add_argument(
        "-o",
        "--output",
        required=True,
        help="Destination JSON path for study_manifest.json.",
    )
    study_init.add_argument("--study-name", default=None, help="Optional study title.")
    study_init.add_argument(
        "--profile",
        default="behavioral_assay",
        help="Workspace profile key (default: behavioral_assay).",
    )
    study_init.add_argument(
        "--recipe",
        default="open_field_maze",
        help="Guided assay recipe key (default: open_field_maze).",
    )
    study_init.add_argument(
        "--arenas",
        default=None,
        help="Optional comma-separated virtual arena IDs per video (e.g. arena_1,arena_2,arena_3,arena_4).",
    )
    study_init.add_argument(
        "--no-recursive",
        action="store_true",
        help="Only scan top-level video files in root_dir.",
    )
    add_json_argument(study_init, help="Print JSON output.")
    study_init.set_defaults(_handler=resolve("_cmd_study"))

    study_status = study_sub.add_parser(
        "status",
        help="Inspect or refresh progress and QC alert counts in a study_manifest.json.",
    )
    study_status.add_argument("manifest_path", help="Path to study_manifest.json.")
    study_status.add_argument(
        "--refresh", action="store_true", help="Rescan disk seeds/tracks/reports."
    )
    study_status.add_argument(
        "--probe-timing",
        action="store_true",
        help="Probe video VFR/dropped-frame timing during --refresh.",
    )
    study_status.add_argument(
        "--qc-alerts-only",
        action="store_true",
        help="Show only sessions with QC or timing warnings.",
    )
    study_status.add_argument("--group", default=None, help="Filter by group name.")
    study_status.add_argument(
        "--status-filter",
        default=None,
        help="Filter by execution status (pending|completed|failed).",
    )
    add_json_argument(study_status, help="Print JSON output.")
    study_status.set_defaults(_handler=resolve("_cmd_study"))
    study_p.set_defaults(_handler=resolve("_cmd_study"))


def _register_motif_sync_moseq_subparsers(
    sub: Any, resolve: Callable[[str], Callable[..., Any]]
) -> None:
    motif_p = sub.add_parser(
        "discover-motifs",
        help="Discover unsupervised behavioral motifs (PCA + k-means++ + Markov transitions) from tracking CSV.",
    )
    motif_p.add_argument("tracking_csv", help="Annolid tracking CSV path.")
    motif_p.add_argument("--subject", default=None, help="Target animal instance name.")
    add_fps_argument(motif_p, default=30.0, help="Recording FPS (default: 30).")
    motif_p.add_argument(
        "--px-per-cm", type=float, default=None, help="Optional scale (px/cm)."
    )
    motif_p.add_argument(
        "--timestamps-csv", default=None, help="Optional hardware timestamps CSV."
    )
    motif_p.add_argument(
        "--n-motifs", type=int, default=6, help="Number of motif clusters (default: 6)."
    )
    motif_p.add_argument(
        "--min-bout-frames",
        type=int,
        default=2,
        help="Minimum contiguous frames per motif bout.",
    )
    motif_p.add_argument(
        "--seed", type=int, default=42, help="Deterministic clustering seed."
    )
    add_output_dir_argument(motif_p, help="Optional output dir for JSON + events CSV.")
    add_json_argument(motif_p, help="Print JSON output.")
    motif_p.set_defaults(_handler=resolve("_cmd_discover_motifs"))

    led_p = sub.add_parser(
        "sync-led",
        help="Detect optical Sync LED pulse onsets from a video ROI and optionally fit TTL clock drift.",
    )
    led_p.add_argument("video_path", help="Video file path.")
    led_p.add_argument("--roi", required=True, help="LED ROI rectangle as x,y,w,h.")
    led_p.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional fixed luminance threshold.",
    )
    led_p.add_argument(
        "--min-gap-frames",
        type=int,
        default=2,
        help="Minimum refractory frames between pulses.",
    )
    add_fps_argument(led_p, help="Optional FPS override.")
    led_p.add_argument(
        "--max-frames", type=int, default=None, help="Optional frame cap."
    )
    led_p.add_argument(
        "--ttl-times",
        default=None,
        help="Optional comma-separated external TTL pulse times (seconds) to fit offset & clock drift.",
    )
    add_json_argument(led_p, help="Print JSON output.")
    led_p.set_defaults(_handler=resolve("_cmd_sync_led"))

    usv_p = sub.add_parser(
        "usv-coupling",
        help="Coupled USV-behavior analysis from DeepSqueak/WhisperSeg call tables and behavior events CSV.",
    )
    usv_p.add_argument(
        "calls_path", help="DeepSqueak CSV/TSV or WhisperSeg JSON/CSV call table."
    )
    usv_p.add_argument("events_csv", help="Annolid/BORIS behavior events CSV.")
    usv_p.add_argument(
        "--session-duration",
        type=float,
        default=None,
        help="Optional session duration (s).",
    )
    usv_p.add_argument("--subject", default=None, help="Optional subject filter.")
    add_output_dir_argument(
        usv_p,
        help="Optional output directory for JSON, SVG chart, and timeline events CSV.",
    )
    add_json_argument(usv_p, help="Print JSON output.")
    usv_p.set_defaults(_handler=resolve("_cmd_usv_coupling"))

    kpms_p = sub.add_parser(
        "keypoint-moseq",
        help="Run Keypoint-MoSeq unsupervised behavioral syllable discovery (PCA, kappa scan, AR-HMM + Student-t SLDS, stats, and KPMS interop).",
    )
    kpms_p.add_argument(
        "sources",
        nargs="*",
        help="Pose source file(s)/folder(s) (LabelMe, SLEAP, DLC CSV/H5, COCO, Tracking CSV).",
    )
    kpms_p.add_argument(
        "--action",
        choices=(
            "fit",
            "pca",
            "kappa-scan",
            "apply",
            "demo",
            "export-kpms",
            "import-kpms",
        ),
        default="fit",
        help="Keypoint-MoSeq workflow action (default: fit).",
    )
    kpms_p.add_argument(
        "--index-csv",
        default=None,
        help="Optional Keypoint-MoSeq index.csv mapping recording names, groups, pose sources, and videos.",
    )
    kpms_p.add_argument(
        "-o",
        "--output-dir",
        default="./kpms_project",
        help="Project/output directory for config.yml, checkpoints, CSVs, SVGs, and HTML report.",
    )
    kpms_p.add_argument(
        "--checkpoint",
        default=None,
        help="Saved checkpoint.json path (required for --action apply).",
    )
    kpms_p.add_argument(
        "--import-path",
        default=None,
        help="Existing external Keypoint-MoSeq project dir, results.h5, or results/*.csv (for --action import-kpms).",
    )
    add_pose_schema_argument(
        kpms_p,
        help="Optional pose_schema.json/.yaml for skeleton edges and bodypart ordering.",
    )
    kpms_p.add_argument(
        "--model-name",
        default="model_1",
        help="Model subfolder name inside the project directory.",
    )
    kpms_p.add_argument(
        "--engine",
        choices=("native", "kpms"),
        default="native",
        help="Modeling backend: built-in pure-NumPy Student-t SLDS ('native') or installed official 'keypoint-moseq' ('kpms').",
    )
    add_fps_argument(kpms_p, default=30.0, help="Recording FPS (default: 30).")
    kpms_p.add_argument(
        "--latent-dim",
        type=int,
        default=None,
        help="PCA latent dimension (default: auto-selected at 90%% cumulative variance).",
    )
    kpms_p.add_argument(
        "--num-states",
        type=int,
        default=20,
        help="Maximum syllable states for Sticky HDP-HMM (default: 20).",
    )
    kpms_p.add_argument(
        "--kappa",
        type=float,
        default=1e4,
        help="Sticky self-transition hyperparameter kappa (default: 1e4).",
    )
    kpms_p.add_argument(
        "--nlags", type=int, default=3, help="Autoregressive lag order (default: 3)."
    )
    kpms_p.add_argument(
        "--ar-iters",
        type=int,
        default=30,
        help="Stage-1 AR-HMM iterations (default: 30).",
    )
    kpms_p.add_argument(
        "--full-iters",
        type=int,
        default=40,
        help="Stage-2 Full SLDS iterations (default: 40).",
    )
    kpms_p.add_argument(
        "--target-duration-ms",
        type=float,
        default=400.0,
        help="Target median syllable duration (ms) for --action kappa-scan (default: 400).",
    )
    kpms_p.add_argument(
        "--min-frequency",
        type=float,
        default=0.005,
        help="Minimum pooled usage frequency cutoff for reporting syllables (default: 0.005).",
    )
    kpms_p.add_argument(
        "--grid-movies",
        action="store_true",
        help="Render per-syllable multi-instance MP4 grid movies when paired videos are available.",
    )
    kpms_p.add_argument(
        "--events-csv-out",
        default=None,
        help="Optional Annolid/BORIS state-events CSV path to export discovered syllables.",
    )
    add_json_argument(kpms_p, help="Print structured JSON output.")
    kpms_p.set_defaults(_handler=resolve("_cmd_keypoint_moseq"))


def _register_classic_freezing_subparsers(
    sub: Any, resolve: Callable[[str], Callable[..., Any]]
) -> None:
    cal_p = sub.add_parser(
        "calibrate-freezing",
        help="Calibrate camera grayscale noise floor (p99.99) from an empty-chamber clip for pixel-change freezing.",
    )
    cal_p.add_argument(
        "video_path",
        help="Path to empty-chamber calibration clip or video with animal-free baseline frames.",
    )
    cal_p.add_argument(
        "--num-frames",
        type=int,
        default=100,
        help="Number of frames to sample for noise calibration (default: 100).",
    )
    cal_p.add_argument(
        "--sample-pixels",
        type=int,
        default=10000,
        help="Random pixels sampled per frame (default: 10000).",
    )
    cal_p.add_argument(
        "--start-frame", type=int, default=0, help="Start frame (default: 0)."
    )
    cal_p.add_argument(
        "--end-frame", type=int, default=None, help="Optional exclusive end frame."
    )
    cal_p.add_argument(
        "--sigma", type=float, default=1.0, help="Gaussian blur sigma (default: 1.0)."
    )
    cal_p.add_argument(
        "--downsample",
        type=float,
        default=1.0,
        help="Spatial downsampling scale in (0, 1] (default: 1.0).",
    )
    cal_p.add_argument(
        "--crop", default=None, help="Optional crop box 'x,y,width,height'."
    )
    cal_p.add_argument(
        "--zone-file",
        default=None,
        help="Optional *_zones.json with exclusion_mask polygons.",
    )
    cal_p.add_argument(
        "--percentile",
        type=float,
        default=99.99,
        help="Noise percentile (default: 99.99).",
    )
    cal_p.add_argument(
        "--multiplier",
        type=float,
        default=2.0,
        help="Multiplier on noise percentile (default: 2.0).",
    )
    add_output_dir_argument(
        cal_p, help="Optional output folder for calibration JSON and SVG histogram."
    )
    add_json_argument(cal_p, help="Print calibration JSON to stdout.")
    cal_p.set_defaults(_handler=resolve("_cmd_calibrate_freezing"))

    fz_p = sub.add_parser(
        "pixel-freezing",
        help="Mask-free CPU pixel-change freezing analysis for fear conditioning (single, multi-arena, or batch folder).",
    )
    fz_p.add_argument(
        "source_path",
        help="Path to a video file or a directory of videos for batch freezing analysis.",
    )
    fz_p.add_argument(
        "--motion-cutoff",
        type=float,
        default=10.0,
        help="Per-pixel grayscale delta cutoff (calibrate via `calibrate-freezing`; default: 10.0).",
    )
    fz_p.add_argument(
        "--freeze-threshold",
        type=float,
        default=200.0,
        help="Motion upper bound for freezing (changed pixel count or fraction; default: 200.0).",
    )
    fz_p.add_argument(
        "--threshold-mode",
        choices=("pixels", "fraction"),
        default="pixels",
        help="Interpret --freeze-threshold as raw pixel count or fraction of active pixels (default: pixels).",
    )
    fz_p.add_argument(
        "--min-duration",
        type=float,
        default=1.0,
        help="Minimum contiguous freezing bout duration in seconds (default: 1.0).",
    )
    fz_p.add_argument(
        "--min-duration-frames",
        type=int,
        default=None,
        help="Explicit minimum freezing duration in frames (overrides --min-duration).",
    )
    fz_p.add_argument(
        "--max-gap-frames",
        type=int,
        default=0,
        help="Optional micro-twitch bridge gap in frames (default: 0).",
    )
    fz_p.add_argument(
        "--sigma", type=float, default=1.0, help="Gaussian blur sigma (default: 1.0)."
    )
    fz_p.add_argument(
        "--downsample",
        type=float,
        default=1.0,
        help="Spatial downsampling scale in (0, 1] (default: 1.0).",
    )
    fz_p.add_argument(
        "--crop",
        default=None,
        help="Optional crop box 'x,y,width,height' to remove overhead tethers.",
    )
    fz_p.add_argument(
        "--start-frame", type=int, default=0, help="Start frame (default: 0)."
    )
    fz_p.add_argument(
        "--end-frame", type=int, default=None, help="Optional exclusive end frame."
    )
    fz_p.add_argument(
        "--subject",
        default="Subject",
        help="Subject label for exports (default: Subject).",
    )
    add_fps_argument(fz_p, help="Optional FPS override (Hz).")
    fz_p.add_argument(
        "--zone-file",
        default=None,
        help="Optional *_zones.json containing exclusion_mask polygons.",
    )
    fz_p.add_argument(
        "--timestamps-csv", default=None, help="Optional hardware frame timestamps CSV."
    )
    fz_p.add_argument(
        "--epochs",
        default=None,
        help="Optional named epochs ('Baseline=0:180,CS1=180:210' or JSON/YAML/CSV path).",
    )
    fz_p.add_argument(
        "--epoch-unit",
        choices=("seconds", "frames"),
        default="seconds",
        help="Default unit for inline epochs (default: seconds).",
    )
    fz_p.add_argument(
        "--events-csv",
        default=None,
        help="Optional BORIS/behavior events CSV to derive cue epochs.",
    )
    fz_p.add_argument(
        "--event-behaviors",
        default=None,
        help="Optional comma-separated behavior filter for --events-csv epochs.",
    )
    fz_p.add_argument(
        "--arenas-file",
        default=None,
        help="Optional multi-arena JSON / *_zones.json for simultaneous multi-chamber freezing.",
    )
    fz_p.add_argument(
        "--arena-grid",
        default=None,
        help="Optional uniform grid 'rowsxcols' (e.g. '2x2') for multi-chamber freezing.",
    )
    fz_p.add_argument(
        "--qa-video",
        action="store_true",
        help="Export stacked raw + binary-delta-mask verification MP4 clip.",
    )
    fz_p.add_argument(
        "--qa-start-frame", type=int, default=None, help="Optional QA clip start frame."
    )
    fz_p.add_argument(
        "--qa-end-frame",
        type=int,
        default=None,
        help="Optional QA clip exclusive end frame.",
    )
    fz_p.add_argument(
        "--probe-decode",
        action="store_true",
        help="Run fast OpenCV decode/seek readability preflight.",
    )
    add_output_dir_argument(
        fz_p,
        help="Directory to write frame CSV, bouts CSV, BORIS events CSV, SVG trace, and JSON.",
    )
    add_json_argument(fz_p, help="Print structured JSON summary to stdout.")
    fz_p.set_defaults(_handler=resolve("_cmd_pixel_freezing"))


def _add_optional_vlm_cli_arguments(parser: Any) -> None:
    parser.add_argument(
        "--use-vlm",
        action="store_true",
        help="Opt in to Annolid's configured VLM/LLM provider for visual refinement or consolidation.",
    )
    parser.add_argument(
        "--llm-provider", default=None, help="Optional LLM/VLM provider override."
    )
    parser.add_argument(
        "--llm-model", default=None, help="Optional LLM/VLM model override."
    )
    parser.add_argument(
        "--llm-profile", default=None, help="Optional LLM/VLM settings profile."
    )
    parser.add_argument(
        "--privacy-sensitive",
        action="store_true",
        help="Block non-local hosted providers when --use-vlm is enabled.",
    )


def _register_paradigm_morphology_refinement_subparsers(
    sub: Any,
    resolve: Callable[[str], Callable[..., Any]],
) -> None:
    paradigm_p = sub.add_parser(
        "discover-paradigm",
        help="Run motion-stratified visual paradigm discovery and Q1-Q4 perception routing.",
    )
    paradigm_p.add_argument(
        "video",
        nargs="?",
        default=None,
        help="Optional video path for motion-stratified keyframe telemetry.",
    )
    paradigm_p.add_argument(
        "--prompt", default=None, help="Optional experiment description."
    )
    paradigm_p.add_argument(
        "--assay", default=None, help="Optional explicit assay hint."
    )
    paradigm_p.add_argument(
        "--fps", type=float, default=None, help="Optional FPS override."
    )
    paradigm_p.add_argument(
        "--total-frames",
        type=int,
        default=None,
        help="Optional frame count metadata when video is unavailable.",
    )
    paradigm_p.add_argument(
        "--max-samples",
        type=int,
        default=6,
        help="Number of motion-stratified keyframes to sample (default: 6).",
    )
    paradigm_p.add_argument(
        "--manual-label-budget",
        type=int,
        default=0,
        help="Optional manual annotation budget forwarded to the Q1-Q4 router.",
    )
    paradigm_p.add_argument("--coat-identical", action="store_true")
    paradigm_p.add_argument("--has-cranial-implant-or-tether", action="store_true")
    _add_optional_vlm_cli_arguments(paradigm_p)
    paradigm_p.add_argument(
        "-o",
        "--output",
        default=None,
        help="Optional output path to save ParadigmSpec JSON.",
    )
    add_json_argument(paradigm_p, help="Print structured JSON output to stdout.")
    paradigm_p.set_defaults(_handler=resolve("_cmd_discover_paradigm"))

    morph_p = sub.add_parser(
        "discover-morphology-states",
        help="Discover temporal morphological/deformation states from tracked polygons or masks.",
    )
    morph_p.add_argument(
        "source_path",
        help="LabelMe JSON directory, *_annotations.ndjson store, or TrackArtifact NDJSON file.",
    )
    morph_p.add_argument(
        "--include-zones",
        action="store_true",
        help="Include static arena zone polygons instead of skipping them.",
    )
    morph_p.add_argument(
        "--max-states",
        type=int,
        default=6,
        help="Maximum candidate morphological states (default: 6).",
    )
    morph_p.add_argument(
        "--static-null-threshold",
        type=float,
        default=0.08,
        help="Dispersion floor below which rigid/static objects stay in 1 uniform state.",
    )
    morph_p.add_argument(
        "--min-silhouette",
        type=float,
        default=0.22,
        help="Minimum Silhouette score required to accept multi-state clustering.",
    )
    morph_p.add_argument(
        "--min-dwell-frames",
        type=int,
        default=3,
        help="Minimum contiguous state duration before hysteresis flicker suppression.",
    )
    _add_optional_vlm_cli_arguments(morph_p)
    morph_p.add_argument(
        "-o",
        "--output",
        default=None,
        help="Optional output path to save morphology state summary JSON.",
    )
    add_json_argument(morph_p, help="Print structured JSON output to stdout.")
    morph_p.set_defaults(_handler=resolve("_cmd_discover_morphology_states"))

    refine_p = sub.add_parser(
        "refine-timeline",
        help="Adaptively refine behavior boundaries and build a lossless ethogram hierarchy.",
    )
    refine_p.add_argument(
        "segments_path",
        help="JSON or NDJSON file containing behavior segments.",
    )
    refine_p.add_argument(
        "--artifacts-ndjson",
        default=None,
        help="Optional TrackArtifact NDJSON file for kinematic step-contrast refinement.",
    )
    refine_p.add_argument(
        "--video",
        default=None,
        help="Optional video file for zoomed VLM transition filmstrips when --use-vlm is enabled.",
    )
    refine_p.add_argument(
        "--assay-type", default="unknown", help="Optional assay type."
    )
    refine_p.add_argument(
        "--fps", type=float, default=30.0, help="Video FPS (default: 30.0)."
    )
    refine_p.add_argument(
        "--temporal-regime",
        choices=("fast_kinematic", "episodic_behavioral", "slow_morphological"),
        default="episodic_behavioral",
        help="Temporal regime controlling adaptive boundary search bounds.",
    )
    refine_p.add_argument(
        "--allow-protected-merges",
        action="store_true",
        help="Disable protected biological contrast guardrails during hierarchy grouping.",
    )
    _add_optional_vlm_cli_arguments(refine_p)
    refine_p.add_argument(
        "-o",
        "--output",
        default=None,
        help="Optional output path to save refined segments and hierarchy JSON.",
    )
    add_json_argument(refine_p, help="Print structured JSON output to stdout.")
    refine_p.set_defaults(_handler=resolve("_cmd_refine_timeline"))


def _register_power_and_assay_cohort_subparsers(
    sub: Any,
    resolve: Callable[[str], Callable[..., Any]],
) -> None:
    power_p = sub.add_parser(
        "power-analysis",
        help="A priori, post-hoc, and sensitivity statistical power & sample-size analysis (ARRIVE 2.0).",
    )
    power_p.add_argument(
        "--test",
        choices=("two_sample_t", "paired_t", "one_way_anova", "logrank"),
        default="two_sample_t",
        help="Statistical test family (default: two_sample_t).",
    )
    power_p.add_argument(
        "--mode",
        choices=("sample_size", "power", "sensitivity"),
        default="sample_size",
        help="Solve for sample_size, achieved power, or minimum detectable effect (sensitivity).",
    )
    power_p.add_argument(
        "--effect-size",
        type=float,
        default=None,
        help="Effect size (Cohen's d, Cohen's f for ANOVA, or Hazard Ratio for logrank).",
    )
    power_p.add_argument(
        "--n",
        type=int,
        default=None,
        help="Sample size per group (required for --mode power or --mode sensitivity).",
    )
    power_p.add_argument(
        "--power",
        type=float,
        default=0.80,
        help="Target statistical power in (0, 1) (default: 0.80).",
    )
    power_p.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance level alpha in (0, 1) (default: 0.05).",
    )
    power_p.add_argument(
        "--groups",
        type=int,
        default=2,
        help="Number of groups for one_way_anova (default: 2).",
    )
    power_p.add_argument(
        "--allocation-ratio",
        type=float,
        default=1.0,
        help="Group 2 / Group 1 allocation ratio for two-group tests (default: 1.0).",
    )
    power_p.add_argument(
        "--event-fraction",
        type=float,
        default=0.80,
        help="Expected fraction of subjects experiencing the event for logrank (default: 0.80).",
    )
    power_p.add_argument(
        "--one-sided",
        action="store_true",
        help="Use a one-sided hypothesis test where applicable.",
    )
    power_p.add_argument(
        "-o",
        "--output",
        default=None,
        help="Optional output path (.json or .md) to save the report atomically.",
    )
    add_json_argument(power_p, help="Print structured JSON output to stdout.")
    power_p.set_defaults(_handler=resolve("_cmd_power_analysis"))

    assay_p = sub.add_parser(
        "assay-cohort",
        help="Cohort statistical aggregation and offline interactive HTML5 report for spatial/kinematic/freezing assays.",
    )
    assay_p.add_argument(
        "manifest",
        help="Path to cohort CSV or JSON manifest listing sessions, groups, and artifact paths or metric columns.",
    )
    assay_p.add_argument(
        "--title",
        default="Annolid Assay Cohort Analysis",
        help="Report title.",
    )
    assay_p.add_argument(
        "--metrics",
        default=None,
        help="Optional comma-separated list of metric names to include.",
    )
    assay_p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for bootstrap confidence intervals (default: 42).",
    )
    assay_p.add_argument(
        "-o",
        "--output-dir",
        default=None,
        help="Optional directory to write JSON, Markdown, CSV, and interactive offline HTML5 report bundle.",
    )
    assay_p.add_argument(
        "--prefix",
        default="assay_cohort",
        help="Output filename prefix when --output-dir is set (default: assay_cohort).",
    )
    add_json_argument(assay_p, help="Print structured JSON output to stdout.")
    assay_p.set_defaults(_handler=resolve("_cmd_assay_cohort"))

    of_p = sub.add_parser(
        "optical-flow",
        help="Compute dense optical flow (Farneback, Torch Farneback, RAFT, or OpenCV DIS) with CSV/NDJSON/video export.",
    )
    of_p.add_argument("video", help="Path to input video file.")
    of_p.add_argument(
        "--backend",
        choices=("farneback", "farneback_torch", "raft", "dis"),
        default="farneback",
        help="Optical flow backend (default: farneback).",
    )
    of_p.add_argument(
        "--dis-preset",
        choices=("ultrafast", "fast", "medium"),
        default=None,
        help="OpenCV DIS preset when --backend dis (default: fast).",
    )
    of_p.add_argument(
        "--csv", default=None, help="Output CSV path for mean flow stats."
    )
    of_p.add_argument(
        "--ndjson",
        default=None,
        help="Output NDJSON path for dense per-frame flow maps.",
    )
    of_p.add_argument(
        "--save-video",
        default=None,
        help="Optional output MP4 path for rendered optical-flow visualization video.",
    )
    of_p.add_argument(
        "--video-mode",
        choices=("blend", "overlay", "side_by_side"),
        default="blend",
        help="Composition mode when --save-video is set (default: blend).",
    )
    of_p.add_argument(
        "--viz",
        choices=("quiver", "hsv", "colorwheel"),
        default="hsv",
        help="Visualization style for --save-video (default: hsv).",
    )
    of_p.add_argument(
        "--legend",
        action="store_true",
        default=False,
        help="Stamp a corner colorwheel/HSV legend on exported video frames.",
    )
    of_p.add_argument(
        "--stride", type=int, default=1, help="Process every Nth frame (default: 1)."
    )
    of_p.add_argument(
        "--start-frame", type=int, default=0, help="Inclusive 0-based start frame."
    )
    of_p.add_argument(
        "--end-frame",
        type=int,
        default=None,
        help="Optional inclusive 0-based end frame (-1 for end of video).",
    )
    of_p.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Optional frame downscale factor in (0, 1] (default: 1.0).",
    )
    of_p.add_argument(
        "--max-dim",
        type=int,
        default=None,
        help="Optional max frame dimension cap before computing flow.",
    )
    of_p.add_argument(
        "--device",
        default=None,
        help="Optional compute device override ('cuda', 'mps', 'cpu').",
    )
    of_p.add_argument(
        "--raft-model",
        choices=("small", "large"),
        default="small",
        help="RAFT model variant when --backend raft (default: small).",
    )
    of_p.add_argument(
        "--raft-iters",
        type=int,
        default=None,
        help="Optional RAFT recurrent refinement updates.",
    )
    of_p.add_argument(
        "--opacity", type=int, default=70, help="Overlay opacity 0-100 (default: 70)."
    )
    of_p.add_argument(
        "--quiver-step", type=int, default=16, help="Quiver grid spacing (default: 16)."
    )
    of_p.add_argument(
        "--quiver-gain",
        type=float,
        default=1.0,
        help="Quiver arrow gain (default: 1.0).",
    )
    of_p.add_argument(
        "--stable-hsv",
        dest="stable_hsv",
        action="store_true",
        default=True,
        help="Stabilize HSV/colorwheel magnitude across frames (default).",
    )
    of_p.add_argument(
        "--no-stable-hsv",
        dest="stable_hsv",
        action="store_false",
        help="Disable stabilized HSV/colorwheel magnitude.",
    )
    of_p.add_argument(
        "--smooth",
        action="store_true",
        default=False,
        help="Spatially smooth flow field.",
    )
    of_p.add_argument(
        "--smooth-kernel",
        type=int,
        default=3,
        help="Gaussian kernel size when smoothing.",
    )
    of_p.add_argument(
        "--no-quantize",
        dest="quantize",
        action="store_false",
        default=True,
        help="Store raw float16 instead of uint16 in NDJSON.",
    )
    add_json_argument(of_p, help="Print structured JSON summary to stdout.")
    of_p.set_defaults(_handler=resolve("_cmd_optical_flow"))


def register_behavior_subparsers(
    sub: Any,
    resolve_handler: Optional[Callable[[str], Callable[..., Any]]] = None,
) -> None:
    """Register behavior analytics, BORIS, Glitter2, and unified report subparsers."""
    resolve = resolve_handler or _default_resolve_handler()
    _register_behavior_analytics_subparsers(sub, resolve)
    _register_boris_glitter_report_subparsers(sub, resolve)
    _register_study_blinding_social_subparsers(sub, resolve)
    _register_motif_sync_moseq_subparsers(sub, resolve)
    _register_classic_freezing_subparsers(sub, resolve)
    _register_paradigm_morphology_refinement_subparsers(sub, resolve)
    _register_power_and_assay_cohort_subparsers(sub, resolve)
