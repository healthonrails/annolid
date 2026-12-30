"""Cohort HTML5/Markdown scientific reports, group comparison SVGs, and stdlib Excel (.xlsx) workbooks.

Pure Python standard-library implementation (zero pandas/matplotlib/openpyxl required)
so lean ``annolid[gui]`` and frozen desktop bundles can generate publication-ready
cohort reports and multi-sheet Excel workbooks.
"""

from __future__ import annotations

from datetime import datetime, timezone
import html
import math
import os
from pathlib import Path
import re
import tempfile
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)
from xml.sax.saxutils import escape as _xml_attr_escape
import zipfile

from annolid.behavior.transitions import (
    TransitionEdge,
    TransitionSignificanceRow,
    render_transitions_svg,
)
from annolid.utils.atomic_io import atomic_write_text

if TYPE_CHECKING:
    from annolid.behavior.cohort import CohortBehaviorReport
    from annolid.behavior.time_budget import (
        BehaviorCooccurrenceRow,
        BehaviorLatencyRow,
        BinnedTimeBudgetRow,
        TimeBudgetRow,
    )

__all__ = [
    "write_xlsx_sheets",
    "write_behavior_excel_workbook",
    "render_cohort_group_bars_svg",
    "write_cohort_group_bars_svg",
    "compose_cohort_markdown_report",
    "compose_cohort_html_report",
    "write_cohort_report_bundle",
]

_GROUP_PALETTE = (
    "#2563eb",
    "#dc2626",
    "#059669",
    "#d97706",
    "#7c3aed",
    "#0891b2",
    "#db2777",
    "#4f46e5",
)

_ILLEGAL_XML_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_INVALID_SHEET_CHARS_RE = re.compile(r'[\[\]:*?/\\"]')


def _clean_xml_text(value: object) -> str:
    return _xml_attr_escape(
        _ILLEGAL_XML_RE.sub("", str(value)),
        {'"': "&quot;", "'": "&apos;"},
    )


def _col_letter(col_idx_1based: int) -> str:
    n = int(col_idx_1based)
    chars: List[str] = []
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr(ord("A") + rem))
    return "".join(reversed(chars))


def _sanitize_sheet_name(name: str, existing: set[str]) -> str:
    cleaned = _ILLEGAL_XML_RE.sub("", str(name or "Sheet")).strip()
    base = _INVALID_SHEET_CHARS_RE.sub("_", cleaned).strip("'")
    if not base:
        base = "Sheet"
    cand = base[:31].strip("'") or "Sheet"
    suffix = 2
    while cand.lower() in existing:
        tail = f"_{suffix}"
        cand = (base[: 31 - len(tail)].strip("'") or "Sheet") + tail
        suffix += 1
    existing.add(cand.lower())
    return cand


def _build_worksheet_xml(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
) -> str:
    row_xml: List[str] = []

    def _cell_xml(
        col_idx: int, row_idx: int, value: Any, *, is_header: bool = False
    ) -> str:
        ref = f"{_col_letter(col_idx)}{row_idx}"
        style_attr = ' s="1"' if is_header else ""
        if value is None or value == "":
            return f'<c r="{ref}"{style_attr}/>'
        if (
            not is_header
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
        ):
            fval = float(value)
            if math.isfinite(fval):
                num_str = str(value) if isinstance(value, int) else f"{fval:.6g}"
                return f'<c r="{ref}"{style_attr}><v>{num_str}</v></c>'
        txt = _clean_xml_text(value)
        return f'<c r="{ref}" t="inlineStr"{style_attr}><is><t>{txt}</t></is></c>'

    if headers:
        cells = "".join(
            _cell_xml(c_idx, 1, h, is_header=True)
            for c_idx, h in enumerate(headers, start=1)
        )
        row_xml.append(f'<row r="1">{cells}</row>')

    start_r = 2 if headers else 1
    for offset, rec in enumerate(rows):
        r_idx = start_r + offset
        cells = "".join(
            _cell_xml(c_idx, r_idx, val) for c_idx, val in enumerate(rec, start=1)
        )
        row_xml.append(f'<row r="{r_idx}">{cells}</row>')

    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<sheetData>" + "".join(row_xml) + "</sheetData>"
        "</worksheet>"
    )


def write_xlsx_sheets(
    output_path: Path | str,
    sheets: Sequence[Tuple[str, Sequence[str], Sequence[Sequence[Any]]]],
) -> Path:
    """Atomically write a valid multi-sheet Excel (``.xlsx``) workbook using only stdlib."""
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    normalized: List[Tuple[str, Sequence[str], Sequence[Sequence[Any]]]] = []
    used_names: set[str] = set()
    for raw_name, headers, rows in sheets:
        normalized.append(
            (_sanitize_sheet_name(raw_name, used_names), list(headers), list(rows))
        )
    if not normalized:
        normalized.append(("Summary", ["Note"], [["No data recorded."]]))

    content_types_sheets = "".join(
        f'<Override PartName="/xl/worksheets/sheet{idx}.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        for idx in range(1, len(normalized) + 1)
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        + content_types_sheets
        + "</Types>"
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        "</Relationships>"
    )
    wb_sheet_nodes = "".join(
        f'<sheet name="{_clean_xml_text(name)}" sheetId="{idx}" r:id="rId{idx}"/>'
        for idx, (name, _h, _r) in enumerate(normalized, start=1)
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f"<sheets>{wb_sheet_nodes}</sheets>"
        "</workbook>"
    )
    wb_rels_nodes = "".join(
        f'<Relationship Id="rId{idx}" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        f'Target="worksheets/sheet{idx}.xml"/>'
        for idx in range(1, len(normalized) + 1)
    )
    styles_rid = len(normalized) + 1
    workbook_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + wb_rels_nodes
        + f'<Relationship Id="rId{styles_rid}" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
        'Target="styles.xml"/>'
        "</Relationships>"
    )
    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="2">'
        '<font><sz val="11"/><name val="Calibri"/></font>'
        '<font><b/><sz val="11"/><name val="Calibri"/></font>'
        "</fonts>"
        '<fills count="2">'
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        "</fills>"
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="2">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/>'
        "</cellXfs>"
        "</styleSheet>"
    )

    fd, tmp_name = tempfile.mkstemp(
        prefix=".annolid_xlsx_", suffix=".xlsx", dir=str(dst.parent)
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(
            tmp_path, mode="w", compression=zipfile.ZIP_DEFLATED
        ) as zf:
            zf.writestr("[Content_Types].xml", content_types.encode("utf-8"))
            zf.writestr("_rels/.rels", root_rels.encode("utf-8"))
            zf.writestr("xl/workbook.xml", workbook_xml.encode("utf-8"))
            zf.writestr("xl/_rels/workbook.xml.rels", workbook_rels.encode("utf-8"))
            zf.writestr("xl/styles.xml", styles_xml.encode("utf-8"))
            for idx, (_name, headers, rows) in enumerate(normalized, start=1):
                sheet_xml = _build_worksheet_xml(headers, rows)
                zf.writestr(f"xl/worksheets/sheet{idx}.xml", sheet_xml.encode("utf-8"))
        os.replace(tmp_path, dst)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return dst


def _build_cohort_synthetic_table(
    report: CohortBehaviorReport,
) -> Tuple[List[str], List[List[Any]]]:
    behaviors = sorted({r.behavior for r in report.subject_rows if r.behavior})
    meta_keys: List[str] = []
    for r in report.subject_rows:
        for k in (r.metadata or {}).keys():
            if k != "group" and k not in meta_keys:
                meta_keys.append(k)

    grouped: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in report.subject_rows:
        key = (r.recording_id, r.subject)
        entry = grouped.setdefault(
            key,
            {"group": r.group, "metadata": dict(r.metadata or {}), "metrics": {}},
        )
        entry["metrics"][r.behavior] = (
            int(r.occurrences),
            round(float(r.total_duration_s), 6),
            round(float(r.percent_of_session), 4),
        )

    headers = ["Observation id", "Subject", "group", *meta_keys]
    for b in behaviors:
        headers.extend(
            [f"{b}: occurrences", f"{b}: total duration (s)", f"{b}: % of session"]
        )
    rows: List[List[Any]] = []
    for (obs_id, subj), info in sorted(grouped.items()):
        rec: List[Any] = [
            obs_id,
            subj,
            info["group"],
            *[info["metadata"].get(k, "") for k in meta_keys],
        ]
        for b in behaviors:
            occ, dur, pct = info["metrics"].get(b, (0, 0.0, 0.0))
            rec.extend([occ, dur, pct])
        rows.append(rec)
    return headers, rows


def _as_report_dict(obj: Any) -> Optional[Mapping[str, Any]]:
    if obj is None:
        return None
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    if isinstance(obj, Mapping):
        return obj
    return None


def _collect_cohort_posthoc_table(
    comparisons: Sequence[Any],
) -> Tuple[List[str], List[List[Any]]]:
    """Flatten Tukey-Kramer & Dunn-Holm post-hoc rows across cohort behaviors."""
    headers = [
        "Behavior",
        "Test",
        "Group A",
        "Group B",
        "Diff",
        "SE",
        "Stat",
        "p (raw)",
        "p (adj)",
        "Effect Size",
        "Significant",
    ]
    rows: List[List[Any]] = []
    for comp in comparisons:
        beh = (
            comp.get("behavior", "")
            if isinstance(comp, Mapping)
            else getattr(comp, "behavior", "")
        )
        for field_name in ("tukey_posthoc", "dunn_posthoc"):
            items = (
                comp.get(field_name) or ()
                if isinstance(comp, Mapping)
                else getattr(comp, field_name, ()) or ()
            )
            for item in items:
                p_adj = float(item.get("p_adj", 1.0))
                eff = item.get("effect_size")
                rows.append(
                    [
                        beh,
                        str(item.get("test", field_name)),
                        str(item.get("group_a", "")),
                        str(item.get("group_b", "")),
                        round(float(item.get("diff", 0.0)), 6),
                        round(float(item.get("se", 0.0)), 6),
                        round(float(item.get("stat", 0.0)), 6),
                        round(float(item.get("p_raw", 1.0)), 6),
                        round(p_adj, 6),
                        round(float(eff), 4) if eff is not None else "",
                        "true" if p_adj < 0.05 else "false",
                    ]
                )
    return headers, rows


def _append_social_hierarchy_excel_sheets(
    sheets: List[Tuple[str, Sequence[str], Sequence[Sequence[Any]]]],
    *,
    social_hierarchy_report: Optional[Any] = None,
    hierarchy_stability_report: Optional[Any] = None,
    confound_audit: Optional[Any] = None,
) -> None:
    """Append Social Hierarchy, Sociomatrix, Rank Stability, and Confound Audit sheets."""
    sh = _as_report_dict(social_hierarchy_report)
    if sh and sh.get("individuals"):
        sh_headers = [
            "Rank",
            "Subject",
            "Elo",
            "Norm David's Score",
            "David's Score",
            "Wins",
            "Losses",
            "Win Rate",
            "Steepness",
            "Landau h'",
            "Triangle Transitivity",
            "Elo Stability",
        ]
        sh_rows = [
            [
                r.get("rank", ""),
                r.get("subject", ""),
                r.get("elo_rating", ""),
                r.get("norm_davids_score", ""),
                r.get("davids_score", ""),
                int(r.get("wins", 0)),
                int(r.get("losses", 0)),
                r.get("win_rate", ""),
                sh.get("steepness", ""),
                sh.get("landau_h_prime", ""),
                sh.get("triangle_transitivity", "")
                if sh.get("triangle_transitivity") is not None
                else "",
                sh.get("elo_stability", ""),
            ]
            for r in (sh.get("individuals") or [])
        ]
        sheets.append(("Social Hierarchy", sh_headers, sh_rows))

        soc = sh.get("sociomatrix")
        subjects = list(sh.get("subjects") or [])
        if isinstance(soc, Mapping) and subjects:
            soc_rows = [
                [
                    subj,
                    *[float((soc.get(subj) or {}).get(col, 0.0)) for col in subjects],
                ]
                for subj in subjects
            ]
            sheets.append(("Sociomatrix", ["Winner \\ Loser", *subjects], soc_rows))

    stab = _as_report_dict(hierarchy_stability_report)
    stab_rows = (
        (stab.get("subjects_detail") or stab.get("subject_rows") or []) if stab else []
    )
    if stab and stab_rows:
        assays = list(stab.get("assays") or [])
        st_headers = [
            "Subject",
            *assays,
            "Mean Rank",
            "Min Rank",
            "Max Rank",
            "Rank Flips",
            "Fully Congruent",
            "Kendall W",
            "Kendall p",
            "Mean Consistency %",
        ]
        st_rows = []
        for sr in stab_rows:
            rba = sr.get("ranks_by_assay") or {}
            st_rows.append(
                [
                    sr.get("subject", ""),
                    *[rba.get(a, "") for a in assays],
                    sr.get("mean_rank", ""),
                    sr.get("min_rank", ""),
                    sr.get("max_rank", ""),
                    int(sr.get("rank_flips", 0)),
                    "true" if sr.get("fully_congruent") else "false",
                    stab.get("kendall_w", ""),
                    stab.get("kendall_w_p", ""),
                    stab.get("mean_pairwise_consistency_pct", ""),
                ]
            )
        sheets.append(("Rank Stability", st_headers, st_rows))

    audit = _as_report_dict(confound_audit)
    if audit:
        sb = audit.get("side_bias") or {}
        tb = audit.get("training_baseline_equivalence") or {}
        op = audit.get("opponent_presence_latency_effect") or {}
        wr = audit.get("weight_rank_correlation") or {}
        au_rows: List[List[Any]] = [
            [
                "Side Bias (Left Wins / Total)",
                f"{sb.get('left_wins', '')}/{sb.get('total_trials', '')}"
                if sb.get("total_trials") is not None
                else "",
                sb.get("p_value", "") if sb.get("p_value") is not None else "",
                "Exact two-sided binomial test",
            ],
            [
                "Training Baseline Diff (Winner - Loser, s)",
                tb.get("winner_minus_loser_mean_s", "")
                if tb.get("winner_minus_loser_mean_s") is not None
                else "",
                tb.get("paired_t_p", "") if tb.get("paired_t_p") is not None else "",
                f"Wilcoxon p={tb.get('wilcoxon_p')}"
                if tb.get("wilcoxon_p") is not None
                else "",
            ],
            [
                "Opponent-Presence Shift (Comp - Solo, s)",
                op.get("competition_minus_training_s", "")
                if op.get("competition_minus_training_s") is not None
                else "",
                op.get("paired_t_p", "") if op.get("paired_t_p") is not None else "",
                f"Wilcoxon p={op.get('wilcoxon_p')}"
                if op.get("wilcoxon_p") is not None
                else "",
            ],
            [
                "Body Weight vs Rank (Spearman rho)",
                wr.get("spearman_rho", "")
                if wr.get("spearman_rho") is not None
                else "",
                wr.get("p_value", "") if wr.get("p_value") is not None else "",
                "; ".join(str(w) for w in (audit.get("warnings") or ())),
            ],
        ]
        sheets.append(
            ("Confound Audit", ["Check", "Estimate", "p-value", "Notes"], au_rows)
        )


def write_behavior_excel_workbook(
    output_path: Path | str,
    *,
    time_budget_rows: Optional[Sequence[TimeBudgetRow]] = None,
    binned_rows: Optional[Sequence[BinnedTimeBudgetRow]] = None,
    latency_rows: Optional[Sequence[BehaviorLatencyRow]] = None,
    cooccurrence_rows: Optional[Sequence[BehaviorCooccurrenceRow]] = None,
    transition_edges: Optional[Sequence[TransitionEdge]] = None,
    transition_significance: Optional[Sequence[TransitionSignificanceRow]] = None,
    synthetic_headers: Optional[Sequence[str]] = None,
    synthetic_rows: Optional[Sequence[Sequence[Any]]] = None,
    cohort_report: Optional[CohortBehaviorReport] = None,
    events_rows: Optional[Sequence[Any]] = None,
    social_hierarchy_report: Optional[Any] = None,
    hierarchy_stability_report: Optional[Any] = None,
    confound_audit: Optional[Any] = None,
) -> Path:
    """Write a BORIS-compatible multi-sheet Excel (``.xlsx``) analysis workbook."""
    sheets: List[Tuple[str, Sequence[str], Sequence[Sequence[Any]]]] = []

    if time_budget_rows:
        include_mods = any(bool(getattr(r, "modifiers", ())) for r in time_budget_rows)
        tb_headers = [
            "Subject",
            "Behavior",
            *(["Modifiers"] if include_mods else []),
            "Occurrences",
            "Total (s)",
            "Mean (s)",
            "SD (s)",
            "Median (s)",
            "Min (s)",
            "Max (s)",
            "% of Session",
            "Rate (/min)",
            "Latency (s)",
            "Mean IEI (s)",
        ]
        tb_data = [
            [
                r.subject,
                r.behavior,
                *(
                    ["|".join(r.modifiers) if r.modifiers else ""]
                    if include_mods
                    else []
                ),
                int(r.occurrences),
                round(float(r.total_duration), 6),
                round(float(r.mean_duration), 6),
                round(float(r.std_duration), 6),
                round(float(r.median_duration), 6),
                round(float(r.min_duration), 6),
                round(float(r.max_duration), 6),
                round(float(r.percent_of_session), 4),
                round(float(r.rate_per_min), 4),
                round(float(r.latency_to_first), 6),
                round(float(r.inter_event_interval_mean), 6)
                if r.inter_event_interval_mean is not None
                else "",
            ]
            for r in time_budget_rows
        ]
        sheets.append(("Time Budget", tb_headers, tb_data))

    if binned_rows:
        include_mods = any(bool(getattr(r, "modifiers", ())) for r in binned_rows)
        bin_headers = [
            "Subject",
            "Behavior",
            *(["Modifiers"] if include_mods else []),
            "Bin Start (s)",
            "Bin End (s)",
            "Occurrences",
            "Duration (s)",
        ]
        bin_data = [
            [
                r.subject,
                r.behavior,
                *(
                    ["|".join(r.modifiers) if r.modifiers else ""]
                    if include_mods
                    else []
                ),
                round(float(r.bin_start), 4),
                round(float(r.bin_end), 4),
                int(r.occurrences),
                round(float(r.duration), 6),
            ]
            for r in binned_rows
        ]
        sheets.append(("Binned Budget", bin_headers, bin_data))

    if latency_rows:
        lat_headers = [
            "Subject",
            "Reference",
            "Target",
            "Cues",
            "Paired",
            "Censored",
            "First (s)",
            "Mean (s)",
            "SD (s)",
            "Median (s)",
            "Min (s)",
            "Max (s)",
        ]
        lat_data = [
            [
                r.subject,
                r.reference_behavior,
                r.target_behavior,
                int(r.reference_count),
                int(r.paired_count),
                int(r.censored_count),
                round(float(r.first_latency), 6) if r.first_latency is not None else "",
                round(float(r.mean_latency), 6) if r.mean_latency is not None else "",
                round(float(r.std_latency), 6) if r.std_latency is not None else "",
                round(float(r.median_latency), 6)
                if r.median_latency is not None
                else "",
                round(float(r.min_latency), 6) if r.min_latency is not None else "",
                round(float(r.max_latency), 6) if r.max_latency is not None else "",
            ]
            for r in latency_rows
        ]
        sheets.append(("Cue Latency", lat_headers, lat_data))

    if cooccurrence_rows:
        co_headers = [
            "Subject A",
            "Behavior A",
            "Subject B",
            "Behavior B",
            "Overlap Bouts",
            "Overlap (s)",
            "% of A",
            "% of B",
            "Jaccard",
        ]
        co_data = [
            [
                r.subject_a,
                r.behavior_a,
                r.subject_b,
                r.behavior_b,
                int(r.overlap_bouts),
                round(float(r.overlap_duration), 6),
                round(float(r.pct_of_a), 4),
                round(float(r.pct_of_b), 4),
                round(float(r.jaccard_index), 6),
            ]
            for r in cooccurrence_rows
        ]
        sheets.append(("Co-occurrence", co_headers, co_data))

    if cohort_report is not None:
        if cohort_report.group_summaries:
            gs_headers = [
                "Group",
                "Behavior",
                "Category",
                "N Units",
                "Responders",
                "Responder Fraction",
                "Mean Duration (s)",
                "SD (s)",
                "SEM (s)",
                "Median Duration (s)",
                "IQR (s)",
                "Mean % Session",
                "Mean Rate (/min)",
                "Mean Latency Censored (s)",
                "Median Latency Censored (s)",
            ]
            gs_data = [
                [
                    g.group,
                    g.behavior,
                    g.category,
                    int(g.n_subjects),
                    int(g.n_responders),
                    round(float(g.responder_fraction), 4),
                    round(float(g.mean_total_duration_s), 6),
                    round(float(g.sd_total_duration_s), 6),
                    round(float(g.sem_total_duration_s), 6),
                    round(float(g.median_total_duration_s), 6),
                    round(float(g.iqr_total_duration_s), 6),
                    round(float(g.mean_percent_of_session), 4),
                    round(float(g.mean_rate_per_min), 4),
                    round(float(g.mean_latency_censored_s), 6),
                    round(float(g.median_latency_censored_s), 6),
                ]
                for g in cohort_report.group_summaries
            ]
            sheets.append(("Group Summary", gs_headers, gs_data))

        if cohort_report.comparisons:
            cmp_headers = [
                "Behavior",
                "Groups",
                "Unit",
                "Parametric Test",
                "p (param)",
                "BH-FDR q (param)",
                "Nonparametric Test",
                "p (nonparam)",
                "BH-FDR q (nonparam)",
                "Hedges g",
                "Cliffs delta",
                "Mean Diff (s)",
                "CI95 Low (s)",
                "CI95 High (s)",
                "Responder p",
                "Log-Rank p",
            ]
            cmp_data = [
                [
                    c.behavior,
                    " vs ".join(c.groups),
                    c.analysis_unit,
                    c.parametric_test,
                    round(float(c.p_parametric), 6),
                    round(float(c.q_parametric_bh), 6),
                    c.nonparametric_test,
                    round(float(c.p_nonparametric), 6),
                    round(float(c.q_nonparametric_bh), 6),
                    round(float(c.hedges_g), 4) if c.hedges_g is not None else "",
                    round(float(c.cliffs_delta), 4)
                    if c.cliffs_delta is not None
                    else "",
                    round(float(c.mean_diff_s), 6) if c.mean_diff_s is not None else "",
                    round(float(c.mean_diff_ci95_low_s), 6)
                    if c.mean_diff_ci95_low_s is not None
                    else "",
                    round(float(c.mean_diff_ci95_high_s), 6)
                    if c.mean_diff_ci95_high_s is not None
                    else "",
                    round(float(c.responder_p_value), 6),
                    round(float(c.logrank_p_value), 6),
                ]
                for c in cohort_report.comparisons
            ]
            sheets.append(("Comparisons", cmp_headers, cmp_data))
            ph_headers, ph_rows = _collect_cohort_posthoc_table(
                cohort_report.comparisons
            )
            if ph_rows:
                sheets.append(("Post-Hoc Comparisons", ph_headers, ph_rows))

        if cohort_report.subject_rows:
            s_hdr, s_rows = _build_cohort_synthetic_table(cohort_report)
            sheets.append(("Synthetic Time Budget", s_hdr, s_rows))

    if synthetic_headers and synthetic_rows is not None and cohort_report is None:
        sheets.append(
            ("Synthetic Time Budget", list(synthetic_headers), list(synthetic_rows))
        )

    eff_transitions = transition_edges or (
        cohort_report.transitions if cohort_report is not None else None
    )
    if eff_transitions:
        tr_headers = [
            "Group",
            "From Behavior",
            "To Behavior",
            "Count",
            "From Total",
            "Probability",
            "Base Rate",
            "Lift",
        ]
        tr_data = [
            [
                e.group,
                e.from_behavior,
                e.to_behavior,
                int(e.count),
                int(e.from_total),
                round(float(e.probability), 6),
                round(float(e.target_base_rate), 6),
                round(float(e.lift), 6),
            ]
            for e in eff_transitions
        ]
        sheets.append(("Transitions", tr_headers, tr_data))

    eff_sig = transition_significance or (
        getattr(cohort_report, "transition_significance", ())
        if cohort_report is not None
        else ()
    )
    if eff_sig:
        sig_headers = [
            "Group",
            "From Behavior",
            "To Behavior",
            "Observed Count",
            "Observed Prob",
            "Expected Mean",
            "Expected SD",
            "Z-Score",
            "p (two-sided)",
            "BH-FDR q",
            "Significant",
            "Direction",
            "Permutations",
        ]
        sig_data = [
            [
                s.group,
                s.from_behavior,
                s.to_behavior,
                int(s.observed_count),
                round(float(s.observed_probability), 6),
                round(float(s.expected_mean_count), 6),
                round(float(s.expected_sd_count), 6),
                round(float(s.z_score), 4),
                round(float(s.p_value_two_sided), 6),
                round(float(s.q_value_bh), 6),
                "true" if s.significant else "false",
                s.direction,
                int(s.n_permutations),
            ]
            for s in eff_sig
        ]
        sheets.append(("Transition Significance", sig_headers, sig_data))

    if events_rows:
        ev_headers = [
            "Recording time",
            "Subject",
            "Behavior",
            "Event",
            "Modifiers",
            "Comment",
        ]
        ev_data: List[List[Any]] = []
        for r in events_rows:
            if hasattr(r, "recording_time"):
                ev_data.append(
                    [
                        round(float(r.recording_time), 6)
                        if r.recording_time is not None
                        else "",
                        r.subject,
                        r.behavior,
                        r.raw_event or r.event_kind or "",
                        "|".join(r.modifiers) if getattr(r, "modifiers", ()) else "",
                        getattr(r, "comment", "") or "",
                    ]
                )
            elif isinstance(r, Mapping):
                ev_data.append(
                    [
                        r.get("Recording time", r.get("recording time", "")),
                        r.get("Subject", r.get("subject", "")),
                        r.get("Behavior", r.get("behavior", "")),
                        r.get("Event", r.get("event", "")),
                        r.get("Modifiers", r.get("modifiers", "")),
                        r.get("Comment", r.get("comment", "")),
                    ]
                )
        if ev_data:
            sheets.append(("Events", ev_headers, ev_data))

    _append_social_hierarchy_excel_sheets(
        sheets,
        social_hierarchy_report=social_hierarchy_report,
        hierarchy_stability_report=hierarchy_stability_report,
        confound_audit=confound_audit,
    )

    return write_xlsx_sheets(output_path, sheets)


def render_cohort_group_bars_svg(
    report: CohortBehaviorReport,
    *,
    metric: str = "total_duration_s",
    title: Optional[str] = None,
    width: int = 920,
) -> str:
    """Render a publication-clean grouped bar chart SVG (mean ± SEM) across cohort groups."""
    groups = list(report.groups)
    behaviors = list(report.behaviors)
    if not groups or not behaviors or not report.group_summaries:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} 140" width="{width}" height="140">'
            f'<rect width="{width}" height="140" fill="#ffffff"/>'
            f'<text x="{width / 2.0:.1f}" y="75" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#64748b">No cohort group summaries to plot.</text>'
            "</svg>"
        )

    metric_norm = str(metric or "total_duration_s").strip().lower()
    if metric_norm == "percent_of_session":
        y_label = "Mean % of Session (± SEM)"
    elif metric_norm == "rate_per_min":
        y_label = "Mean Rate / min (± SEM)"
    else:
        metric_norm = "total_duration_s"
        y_label = "Mean Total Duration (s, ± SEM)"

    lookup: Dict[Tuple[str, str], Tuple[float, float]] = {}
    for row in report.group_summaries:
        if metric_norm == "percent_of_session":
            lookup[(row.group, row.behavior)] = (
                float(row.mean_percent_of_session),
                float(row.sem_percent_of_session),
            )
        elif metric_norm == "rate_per_min":
            lookup[(row.group, row.behavior)] = (
                float(row.mean_rate_per_min),
                float(row.sem_rate_per_min),
            )
        else:
            lookup[(row.group, row.behavior)] = (
                float(row.mean_total_duration_s),
                float(row.sem_total_duration_s),
            )

    sig_by_beh: Dict[str, str] = {}
    for cmp_row in report.comparisons:
        cmp_metric = str(
            getattr(cmp_row, "metric", "total_duration_s") or "total_duration_s"
        )
        if cmp_metric != metric_norm:
            continue
        q_val = float(cmp_row.q_parametric_bh)
        if q_val < 0.001:
            sig_by_beh[cmp_row.behavior] = "***"
        elif q_val < 0.01:
            sig_by_beh[cmp_row.behavior] = "**"
        elif q_val < 0.05:
            sig_by_beh[cmp_row.behavior] = "*"

    max_val = max(
        (m + s for m, s in lookup.values()),
        default=1.0,
    )
    max_val = max(max_val * 1.15, 1e-3)

    left_pad = 72
    right_pad = 24
    top_pad = 64
    bottom_pad = 62
    plot_h = 260
    height = top_pad + plot_h + bottom_pad
    plot_w = max(240, width - left_pad - right_pad)
    chart_title = title or f"Cohort Group Comparison — {y_label}"

    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{width / 2.0:.1f}" y="24" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="15" font-weight="bold" fill="#0f172a">{_clean_xml_text(chart_title)}</text>',
    ]

    # Group legend
    leg_x = float(left_pad)
    for g_idx, grp in enumerate(groups):
        col = _GROUP_PALETTE[g_idx % len(_GROUP_PALETTE)]
        svg.append(
            f'<rect x="{leg_x:.1f}" y="36" width="12" height="12" rx="2" fill="{col}"/>'
            f'<text x="{leg_x + 17:.1f}" y="46" font-family="Helvetica, Arial, sans-serif" font-size="11" fill="#1e293b">{_clean_xml_text(grp)}</text>'
        )
        leg_x += max(72.0, 26.0 + len(grp) * 7.2)

    # Horizontal gridlines & y-axis ticks
    for tick_i in range(5):
        frac = tick_i / 4.0
        yv = top_pad + plot_h * (1.0 - frac)
        val = frac * max_val
        svg.append(
            f'<line x1="{left_pad}" y1="{yv:.1f}" x2="{left_pad + plot_w}" y2="{yv:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
            f'<text x="{left_pad - 8}" y="{yv + 3.5:.1f}" text-anchor="end" font-family="Helvetica, Arial, sans-serif" font-size="10" fill="#475569">{val:.1f}</text>'
        )

    svg.append(
        f'<line x1="{left_pad}" y1="{top_pad}" x2="{left_pad}" y2="{top_pad + plot_h}" stroke="#475569" stroke-width="1"/>'
        f'<line x1="{left_pad}" y1="{top_pad + plot_h}" x2="{left_pad + plot_w}" y2="{top_pad + plot_h}" stroke="#475569" stroke-width="1"/>'
    )

    n_beh = len(behaviors)
    n_grp = len(groups)
    slot_w = plot_w / float(max(1, n_beh))
    cluster_w = slot_w * 0.74
    bar_w = max(8.0, min(42.0, cluster_w / float(max(1, n_grp)) - 3.0))

    for b_idx, beh in enumerate(behaviors):
        center_x = left_pad + (b_idx + 0.5) * slot_w
        total_cluster = n_grp * bar_w + max(0, n_grp - 1) * 3.0
        start_x = center_x - total_cluster / 2.0
        cluster_top_y = float(top_pad + plot_h)

        for g_idx, grp in enumerate(groups):
            m_val, sem_val = lookup.get((grp, beh), (0.0, 0.0))
            bx = start_x + g_idx * (bar_w + 3.0)
            bh = (max(0.0, m_val) / max_val) * plot_h
            by = top_pad + plot_h - bh
            col = _GROUP_PALETTE[g_idx % len(_GROUP_PALETTE)]
            svg.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="2" fill="{col}" fill-opacity="0.86">'
                f"<title>{_clean_xml_text(grp)} · {_clean_xml_text(beh)}: {m_val:.2f} ± {sem_val:.2f}</title></rect>"
            )
            if sem_val > 1e-9:
                eh = (sem_val / max_val) * plot_h
                y_hi = max(float(top_pad), by - eh)
                y_lo = min(float(top_pad + plot_h), by + eh)
                cx_bar = bx + bar_w / 2.0
                svg.append(
                    f'<line x1="{cx_bar:.1f}" y1="{y_hi:.1f}" x2="{cx_bar:.1f}" y2="{y_lo:.1f}" stroke="#0f172a" stroke-width="1.2"/>'
                    f'<line x1="{cx_bar - 3.5:.1f}" y1="{y_hi:.1f}" x2="{cx_bar + 3.5:.1f}" y2="{y_hi:.1f}" stroke="#0f172a" stroke-width="1.2"/>'
                    f'<line x1="{cx_bar - 3.5:.1f}" y1="{y_lo:.1f}" x2="{cx_bar + 3.5:.1f}" y2="{y_lo:.1f}" stroke="#0f172a" stroke-width="1.2"/>'
                )
                cluster_top_y = min(cluster_top_y, y_hi)
            else:
                cluster_top_y = min(cluster_top_y, by)

        stars = sig_by_beh.get(beh, "")
        if stars:
            svg.append(
                f'<text x="{center_x:.1f}" y="{max(top_pad + 10.0, cluster_top_y - 6.0):.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13" font-weight="bold" fill="#dc2626">{stars}</text>'
            )

        lbl = beh if len(beh) <= 16 else beh[:14] + "…"
        svg.append(
            f'<text x="{center_x:.1f}" y="{top_pad + plot_h + 18}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="10.5" fill="#1e293b">{_clean_xml_text(lbl)}</text>'
        )

    svg.append(
        f'<text x="{width / 2.0:.1f}" y="{height - 10}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="10" fill="#64748b">'
        "Error bars show SEM. Stars denote BH-FDR q (* q&lt;0.05, ** q&lt;0.01, *** q&lt;0.001)."
        "</text>"
    )
    svg.append("</svg>")
    return "\n".join(svg)


def write_cohort_group_bars_svg(
    report: CohortBehaviorReport,
    output_path: Path | str,
    **kwargs: Any,
) -> Path:
    dst = Path(output_path)
    atomic_write_text(
        dst, render_cohort_group_bars_svg(report, **kwargs), encoding="utf-8"
    )
    return dst


def _fmt_num(val: Any, digits: int = 3, suffix: str = "") -> str:
    if val is None or val == "":
        return "—"
    try:
        return f"{float(val):.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return str(val)


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    if not rows:
        return "_No rows recorded._\n"
    head = "| " + " | ".join(str(h) for h in headers) + " |"
    sep = "| " + " | ".join("---" for _ in headers) + " |"
    body = [
        "| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |"
        for row in rows
    ]
    return "\n".join([head, sep, *body]) + "\n"


def _html_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    if not rows:
        return '<p class="muted">No rows recorded for this section.</p>'
    th_html = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    tr_html = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return (
        f'<div class="table-wrap"><table><thead><tr>{th_html}</tr></thead>'
        f"<tbody>{tr_html}</tbody></table></div>"
    )


def compose_cohort_markdown_report(
    report: CohortBehaviorReport,
    *,
    title: str = "Annolid Behavioral Cohort Analysis Report",
    transition_significance: Optional[Sequence[TransitionSignificanceRow]] = None,
) -> str:
    """Compose a publication-ready Markdown summary for a behavioral cohort."""
    eff_sig = list(
        transition_significance
        if transition_significance is not None
        else getattr(report, "transition_significance", ())
    )
    lines: List[str] = [
        f"# {title}",
        "",
        f"- **Recordings**: {report.recording_count} | **Subject Units**: {report.subject_unit_count} | **Analysis Unit**: `{report.analysis_unit}`",
        f"- **Groups**: {', '.join(report.groups) if report.groups else '(none)'}",
        f"- **Behaviors**: {', '.join(report.behaviors) if report.behaviors else '(none)'}",
        f"- **Generated (UTC)**: {datetime.now(timezone.utc).isoformat()}",
        "",
    ]

    if report.comparisons:
        lines.append("## 1. Inferential Group Comparisons")
        cmp_rows = [
            [
                c.behavior,
                " vs ".join(c.groups),
                c.parametric_test,
                _fmt_num(c.p_parametric, 4),
                _fmt_num(c.q_parametric_bh, 4),
                _fmt_num(c.p_nonparametric, 4),
                _fmt_num(c.hedges_g, 3),
                _fmt_num(c.cliffs_delta, 3),
                _fmt_num(c.logrank_p_value, 4),
            ]
            for c in report.comparisons
        ]
        lines.append(
            _md_table(
                [
                    "Behavior",
                    "Groups",
                    "Test",
                    "p (param)",
                    "BH-FDR q",
                    "p (nonparam)",
                    "Hedges' g",
                    "Cliff's δ",
                    "Log-Rank p",
                ],
                cmp_rows,
            )
        )
        ph_headers, ph_rows = _collect_cohort_posthoc_table(report.comparisons)
        if ph_rows:
            lines.append("### Pairwise Post-Hoc Comparisons (Tukey-Kramer & Dunn-Holm)")
            lines.append(_md_table(ph_headers, ph_rows))

    if report.group_summaries:
        km_lookup: Dict[Tuple[str, str], Optional[float]] = {}
        for cmp_row in report.comparisons:
            for grp_k, km_v in (cmp_row.km_median_latency_s or {}).items():
                km_lookup[(grp_k, cmp_row.behavior)] = km_v
        lines.append("## 2. Group Summary Statistics")
        gs_rows = [
            [
                g.group,
                g.behavior,
                f"{g.n_responders}/{g.n_subjects}",
                _fmt_num(g.mean_total_duration_s, 2, " s"),
                _fmt_num(g.sem_total_duration_s, 2, " s"),
                _fmt_num(g.median_total_duration_s, 2, " s"),
                _fmt_num(g.mean_percent_of_session, 1, "%"),
                _fmt_num(g.mean_rate_per_min, 2),
                (
                    _fmt_num(km_lookup[(g.group, g.behavior)], 2, " s")
                    if km_lookup.get((g.group, g.behavior)) is not None
                    else (
                        "Not reached"
                        if (g.group, g.behavior) in km_lookup
                        else _fmt_num(g.median_latency_censored_s, 2, " s")
                    )
                ),
            ]
            for g in report.group_summaries
        ]
        lines.append(
            _md_table(
                [
                    "Group",
                    "Behavior",
                    "Responders/N",
                    "Mean Dur",
                    "SEM",
                    "Median Dur",
                    "% Session",
                    "Rate (/min)",
                    "KM Med Latency",
                ],
                gs_rows,
            )
        )

    if report.transitions:
        lines.append("## 3. First-Order Markov Transitions")
        sig_map = {(s.group, s.from_behavior, s.to_behavior): s for s in eff_sig}
        tr_rows = []
        for e in report.transitions[:40]:
            sig = sig_map.get((e.group, e.from_behavior, e.to_behavior))
            tr_rows.append(
                [
                    e.group,
                    e.from_behavior,
                    e.to_behavior,
                    e.count,
                    _fmt_num(e.probability, 3),
                    _fmt_num(e.lift, 2),
                    _fmt_num(sig.p_value_two_sided, 4) if sig is not None else "—",
                    sig.direction if sig is not None else "—",
                ]
            )
        lines.append(
            _md_table(
                [
                    "Group",
                    "From",
                    "To",
                    "Count",
                    "Probability",
                    "Lift",
                    "Perm p",
                    "Direction",
                ],
                tr_rows,
            )
        )

    if report.subject_rows:
        lines.append("## 4. Synthetic Time Budget (Wide Matrix)")
        s_hdr, s_rows = _build_cohort_synthetic_table(report)
        lines.append(_md_table(s_hdr, s_rows[:60]))

    if report.warnings:
        lines.append("## Notes & Warnings")
        for w in report.warnings:
            lines.append(f"- {w}")
        lines.append("")

    return "\n".join(lines)


def compose_cohort_html_report(
    report: CohortBehaviorReport,
    *,
    title: str = "Annolid Behavioral Cohort Analysis Report",
    transition_significance: Optional[Sequence[TransitionSignificanceRow]] = None,
) -> str:
    """Compose a self-contained HTML5 + inline SVG report for a behavioral cohort."""
    eff_sig = list(
        transition_significance
        if transition_significance is not None
        else getattr(report, "transition_significance", ())
    )
    svg_bars = render_cohort_group_bars_svg(report, metric="total_duration_s")
    svg_trans = (
        render_transitions_svg(
            report.transitions,
            significance_rows=eff_sig or None,
        )
        if report.transitions
        else ""
    )

    sig_cmp_count = sum(
        1
        for c in report.comparisons
        if min(float(c.q_parametric_bh), float(c.q_nonparametric_bh)) < 0.05
    )
    sig_tr_count = sum(1 for s in eff_sig if s.significant)

    kpis = [
        ("Recordings", str(report.recording_count)),
        ("Subject Units", str(report.subject_unit_count)),
        ("Experimental Groups", str(len(report.groups))),
        ("Behaviors", str(len(report.behaviors))),
        ("FDR-Sig Comparisons", str(sig_cmp_count)),
        ("Sig Transitions", str(sig_tr_count) if eff_sig else "n/a"),
    ]
    kpi_html = "".join(
        f'<div class="kpi-card"><div class="kpi-label">{html.escape(k)}</div>'
        f'<div class="kpi-value">{html.escape(v)}</div></div>'
        for k, v in kpis
    )

    sections: List[str] = []

    if report.group_summaries:
        km_lookup_html: Dict[Tuple[str, str], Optional[float]] = {}
        for cmp_row in report.comparisons:
            for grp_k, km_v in (cmp_row.km_median_latency_s or {}).items():
                km_lookup_html[(grp_k, cmp_row.behavior)] = km_v
        sec = ["<section><h2>1. Group Comparison Overview</h2>"]
        sec.append(f'<div class="chart-single">{svg_bars}</div>')
        sec.append(
            _html_table(
                [
                    "Group",
                    "Behavior",
                    "Responders/N",
                    "Mean Dur (s)",
                    "SEM (s)",
                    "Median Dur (s)",
                    "% Session",
                    "Rate (/min)",
                    "KM Med Latency (s)",
                ],
                [
                    [
                        g.group,
                        g.behavior,
                        f"{g.n_responders}/{g.n_subjects}",
                        _fmt_num(g.mean_total_duration_s, 2),
                        _fmt_num(g.sem_total_duration_s, 2),
                        _fmt_num(g.median_total_duration_s, 2),
                        _fmt_num(g.mean_percent_of_session, 1, "%"),
                        _fmt_num(g.mean_rate_per_min, 2),
                        (
                            _fmt_num(km_lookup_html[(g.group, g.behavior)], 2)
                            if km_lookup_html.get((g.group, g.behavior)) is not None
                            else (
                                "Not reached"
                                if (g.group, g.behavior) in km_lookup_html
                                else _fmt_num(g.median_latency_censored_s, 2)
                            )
                        ),
                    ]
                    for g in report.group_summaries
                ],
            )
        )
        sec.append("</section>")
        sections.append("".join(sec))

    if report.comparisons:
        sec = ["<section><h2>2. Inferential Statistical Comparisons</h2>"]
        sec.append(
            _html_table(
                [
                    "Behavior",
                    "Groups",
                    "Test",
                    "p (param)",
                    "BH-FDR q",
                    "p (nonparam)",
                    "Hedges' g",
                    "Cliff's δ",
                    "Diff 95% CI (s)",
                    "Log-Rank p",
                ],
                [
                    [
                        c.behavior,
                        " vs ".join(c.groups),
                        c.parametric_test,
                        _fmt_num(c.p_parametric, 4),
                        _fmt_num(c.q_parametric_bh, 4),
                        _fmt_num(c.p_nonparametric, 4),
                        _fmt_num(c.hedges_g, 3),
                        _fmt_num(c.cliffs_delta, 3),
                        (
                            f"[{c.mean_diff_ci95_low_s:.2f}, {c.mean_diff_ci95_high_s:.2f}]"
                            if c.mean_diff_ci95_low_s is not None
                            and c.mean_diff_ci95_high_s is not None
                            else "—"
                        ),
                        _fmt_num(c.logrank_p_value, 4),
                    ]
                    for c in report.comparisons
                ],
            )
        )
        ph_headers, ph_rows = _collect_cohort_posthoc_table(report.comparisons)
        if ph_rows:
            sec.append(
                "<h3>Pairwise Post-Hoc Comparisons (Tukey-Kramer &amp; Dunn-Holm)</h3>"
            )
            sec.append(_html_table(ph_headers, ph_rows))
        sec.append("</section>")
        sections.append("".join(sec))

    if report.transitions:
        sig_map = {(s.group, s.from_behavior, s.to_behavior): s for s in eff_sig}
        sec = ["<section><h2>3. Behavioral Transition Matrix &amp; Flow Diagram</h2>"]
        if svg_trans:
            sec.append(f'<div class="chart-single">{svg_trans}</div>')
        sec.append(
            _html_table(
                [
                    "Group",
                    "From",
                    "To",
                    "Count",
                    "Probability",
                    "Lift",
                    "Perm p",
                    "BH-FDR q",
                    "Direction",
                ],
                [
                    [
                        e.group,
                        e.from_behavior,
                        e.to_behavior,
                        e.count,
                        _fmt_num(e.probability, 3),
                        _fmt_num(e.lift, 2),
                        _fmt_num(
                            sig_map[
                                (e.group, e.from_behavior, e.to_behavior)
                            ].p_value_two_sided,
                            4,
                        )
                        if (e.group, e.from_behavior, e.to_behavior) in sig_map
                        else "—",
                        _fmt_num(
                            sig_map[
                                (e.group, e.from_behavior, e.to_behavior)
                            ].q_value_bh,
                            4,
                        )
                        if (e.group, e.from_behavior, e.to_behavior) in sig_map
                        else "—",
                        sig_map[(e.group, e.from_behavior, e.to_behavior)].direction
                        if (e.group, e.from_behavior, e.to_behavior) in sig_map
                        else "—",
                    ]
                    for e in report.transitions[:50]
                ],
            )
        )
        sec.append("</section>")
        sections.append("".join(sec))

    if report.subject_rows:
        s_hdr, s_rows = _build_cohort_synthetic_table(report)
        sections.append(
            "<section><h2>4. BORIS Synthetic Time Budget (Per-Observation Wide Matrix)</h2>"
            + _html_table(s_hdr, s_rows[:100])
            + "</section>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(title)}</title>
<style>
:root {{
  --bg: #f8fafc; --card: #ffffff; --fg: #0f172a; --muted: #475569; --border: #e2e8f0;
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --bg: #0f172a; --card: #1e293b; --fg: #f1f5f9; --muted: #94a3b8; --border: #334155;
  }}
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; padding: 26px 20px 48px; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--fg); line-height: 1.5; }}
.container {{ max-width: 1180px; margin: 0 auto; }}
header, section {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 20px 24px; margin-bottom: 18px; }}
h1 {{ margin: 0 0 6px; font-size: 1.4rem; }}
h2 {{ margin: 0 0 14px; font-size: 1.12rem; border-bottom: 1px solid var(--border); padding-bottom: 8px; }}
.meta {{ font-size: 0.88rem; color: var(--muted); }}
.kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr)); gap: 12px; margin-bottom: 18px; }}
.kpi-card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }}
.kpi-label {{ font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
.kpi-value {{ font-size: 1.2rem; font-weight: 700; margin-top: 3px; }}
.chart-single {{ margin-bottom: 16px; }}
.chart-single svg {{ width: 100%; height: auto; border: 1px solid var(--border); border-radius: 8px; }}
.table-wrap {{ overflow-x: auto; }}
table {{ width: 100%; border-collapse: collapse; font-size: 0.87rem; }}
th, td {{ text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--border); white-space: nowrap; }}
th {{ font-weight: 600; color: var(--muted); background: rgba(148, 163, 184, 0.08); }}
.muted {{ color: var(--muted); }}
@media print {{ body {{ background: #fff; color: #000; padding: 0; }} section, header, .kpi-card {{ break-inside: avoid; }} }}
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>{html.escape(title)}</h1>
    <div class="meta">Analysis unit: <strong>{html.escape(report.analysis_unit)}</strong> · Groups: {html.escape(", ".join(report.groups) or "none")} · Generated {html.escape(datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))}</div>
  </header>
  <div class="kpi-grid">{kpi_html}</div>
  {"".join(sections)}
</div>
</body>
</html>
"""


def write_cohort_report_bundle(
    report: CohortBehaviorReport,
    output_dir: Path | str,
    *,
    title: str = "Annolid Behavioral Cohort Analysis Report",
    transition_significance: Optional[Sequence[TransitionSignificanceRow]] = None,
    write_xlsx: bool = False,
) -> Dict[str, Path]:
    """Write a complete Cohort report bundle (HTML, Markdown, SVGs, and optional Excel workbook)."""
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    eff_sig = list(
        transition_significance
        if transition_significance is not None
        else getattr(report, "transition_significance", ())
    )

    html_path = out_dir / "cohort_report.html"
    md_path = out_dir / "cohort_report.md"
    bars_svg_path = out_dir / "cohort_group_bars.svg"

    atomic_write_text(
        html_path,
        compose_cohort_html_report(
            report, title=title, transition_significance=eff_sig
        ),
        encoding="utf-8",
    )
    atomic_write_text(
        md_path,
        compose_cohort_markdown_report(
            report, title=title, transition_significance=eff_sig
        ),
        encoding="utf-8",
    )
    write_cohort_group_bars_svg(report, bars_svg_path)

    artifacts: Dict[str, Path] = {
        "html": html_path,
        "markdown": md_path,
        "group_bars_svg": bars_svg_path,
    }
    if report.transitions:
        trans_svg_path = out_dir / "cohort_transitions.svg"
        atomic_write_text(
            trans_svg_path,
            render_transitions_svg(
                report.transitions,
                significance_rows=eff_sig or None,
            ),
            encoding="utf-8",
        )
        artifacts["transitions_svg"] = trans_svg_path

    if write_xlsx:
        xlsx_path = out_dir / "cohort_workbook.xlsx"
        write_behavior_excel_workbook(
            xlsx_path,
            cohort_report=report,
            transition_significance=eff_sig or None,
        )
        artifacts["xlsx"] = xlsx_path

    return artifacts
