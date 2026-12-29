"""Self-contained HTML5 renderer for Annolid's Unified Scientific Analysis Report."""

from __future__ import annotations

import html
import json
from typing import Any, List, Mapping, Optional, Sequence

__all__ = ["_compose_html_report", "_fmt_opt_float", "_html_table"]


def _html_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    if not rows:
        return '<p class="muted">No rows recorded for this section.</p>'
    th_html = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    tr_list: List[str] = []
    for row in rows:
        tds = "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row)
        tr_list.append(f"<tr>{tds}</tr>")
    return (
        '<div class="table-wrap"><table><thead><tr>'
        + th_html
        + "</tr></thead><tbody>"
        + "".join(tr_list)
        + "</tbody></table></div>"
    )


def _fmt_opt_float(value: Any, digits: int = 2, suffix: str = "") -> str:
    if value is None or value == "":
        return "—"
    try:
        return f"{float(value):.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return str(value)


def _render_track_qc_section(
    tqc: Optional[Mapping[str, Any]],
    gaps: Optional[Mapping[str, Any]],
) -> str:
    if not (tqc or gaps):
        return ""
    sec_parts = ["<section><h2>1. Track Quality Control &amp; Gap Coverage</h2>"]
    if tqc:
        inst_rows = [
            [
                r.get("instance", ""),
                r.get("observed_frames", 0),
                r.get("missing_frames", 0),
                f"{float(r.get('coverage_ratio', 0.0)) * 100.0:.1f}%",
                r.get("duplicate_frames", 0),
                _fmt_opt_float(r.get("median_speed_px_per_frame"), 2),
                _fmt_opt_float(r.get("max_speed_px_per_frame"), 2),
            ]
            for r in (tqc.get("instances") or [])
        ]
        sec_parts.append(
            _html_table(
                [
                    "Instance",
                    "Observed Frames",
                    "Missing Frames",
                    "Coverage",
                    "Duplicates",
                    "Median Speed (px/f)",
                    "Max Speed (px/f)",
                ],
                inst_rows,
            )
        )
        rq = (tqc.get("review_queue") or [])[:15]
        if rq:
            sec_parts.append("<h3>Prioritized Manual Review Queue</h3>")
            rq_rows = [
                [
                    b.get("rank", ""),
                    f"{b.get('frame_start', 0)}–{b.get('frame_end', 0)}",
                    _fmt_opt_float(b.get("risk_score"), 2),
                    ", ".join(b.get("instances") or []),
                    ", ".join(b.get("issue_codes") or []),
                    b.get("summary", ""),
                ]
                for b in rq
            ]
            sec_parts.append(
                _html_table(
                    [
                        "Rank",
                        "Frame Span",
                        "Priority Score",
                        "Instances",
                        "Issue Kinds",
                        "Summary",
                    ],
                    rq_rows,
                )
            )
    elif gaps:
        gap_rows = [
            [
                r.get("instance", ""),
                r.get("observed_frames", 0),
                r.get("missing_frames", 0),
                f"{float(r.get('coverage_ratio', 0.0)) * 100.0:.1f}%",
                r.get("gap_count", 0),
                r.get("longest_gap_frames", 0),
            ]
            for r in (gaps.get("instances") or [])
        ]
        sec_parts.append(
            _html_table(
                [
                    "Instance",
                    "Observed",
                    "Missing",
                    "Coverage",
                    "Gaps",
                    "Longest Gap (f)",
                ],
                gap_rows,
            )
        )
    sec_parts.append("</section>")
    return "".join(sec_parts)


def _render_kinematics_section(
    kin: Optional[Mapping[str, Any]],
    *,
    svg_trajectory: str,
    svg_activity: str,
    kinematics_plots: Optional[Mapping[str, Optional[str]]],
) -> str:
    if not kin:
        return ""
    sec_parts = ["<section><h2>2. Calibrated Kinematics &amp; Freezing</h2>"]
    cal_meta = kin.get("calibration")
    if isinstance(cal_meta, Mapping):
        sec_parts.append(
            f'<p class="muted">Spatial Calibration: <strong>{html.escape(str(cal_meta.get("mode", "uniform")))}</strong> '
            f"(~{html.escape(str(cal_meta.get('px_per_cm_nominal', '')))} px/{html.escape(str(cal_meta.get('unit', 'cm')))})</p>"
        )
    if svg_trajectory or svg_activity:
        sec_parts.append(
            f'<div class="chart-grid">{svg_trajectory}{svg_activity}</div>'
        )
    k_rows = [
        [
            r.get("instance", ""),
            _fmt_opt_float(r.get("total_distance_px"), 1, " px"),
            _fmt_opt_float(r.get("total_distance_cm"), 2, " cm"),
            _fmt_opt_float(r.get("mean_speed_px_s"), 2),
            _fmt_opt_float(r.get("mean_speed_cm_s"), 2),
            _fmt_opt_float(r.get("p95_speed_px_s"), 2),
            _fmt_opt_float(r.get("freezing_percent", r.get("freezing_pct")), 1, "%"),
            r.get("freezing_bout_count", r.get("freezing_bouts", 0)),
            _fmt_opt_float(r.get("straightness_index"), 3),
            _fmt_opt_float(r.get("tortuosity"), 2),
        ]
        for r in (kin.get("instances") or [])
    ]
    sec_parts.append(
        _html_table(
            [
                "Instance",
                "Distance (px)",
                "Distance (cm)",
                "Mean Speed (px/s)",
                "Mean Speed (cm/s)",
                "P95 Speed (px/s)",
                "Freezing %",
                "Freeze Bouts",
                "Straightness",
                "Tortuosity",
            ],
            k_rows,
        )
    )
    pw = kin.get("pairwise") or []
    if pw:
        sec_parts.append("<h3>Pairwise Social Proximity &amp; Velocity Coupling</h3>")
        pw_rows = [
            [
                f"{p.get('instance_a', '')} ↔ {p.get('instance_b', '')}",
                p.get("shared_frames", 0),
                _fmt_opt_float(p.get("mean_distance_px"), 1),
                _fmt_opt_float(p.get("min_distance_px"), 1),
                _fmt_opt_float(p.get("mean_distance_cm"), 2),
                _fmt_opt_float(
                    p.get("close_contact_percent", p.get("close_contact_pct")),
                    1,
                    "%",
                ),
                _fmt_opt_float(p.get("velocity_correlation"), 3),
            ]
            for p in pw
        ]
        sec_parts.append(
            _html_table(
                [
                    "Pair",
                    "Shared Frames",
                    "Mean Dist (px)",
                    "Min Dist (px)",
                    "Mean Dist (cm)",
                    "Close Contact %",
                    "Velocity Corr (r)",
                ],
                pw_rows,
            )
        )
    if kinematics_plots:
        plot_specs = (
            ("trace_on_background_plot", "Trajectory on Median Background"),
            ("occupancy_heatmap_plot", "Spatial Occupancy Heatmap"),
            ("trajectory_plot", "Trajectory Plot"),
            ("activity_budget_plot", "Activity Budget Plot"),
            ("speed_plot", "Speed Time Series"),
        )
        embedded_plots = [
            f'<div class="plot-embed"><img src="{html.escape(str(src), quote=True)}" alt="{alt}" /></div>'
            for key, alt in plot_specs
            if (src := kinematics_plots.get(key))
        ]
        if embedded_plots:
            sec_parts.append("".join(embedded_plots))
    sec_parts.append("</section>")
    return "".join(sec_parts)


def _render_zones_section(
    zones: Optional[Mapping[str, Any]],
    *,
    svg_zones: str,
) -> str:
    if not (zones and zones.get("summary_rows")):
        return ""
    sec_parts = ["<section><h2>3. Spatial Zone &amp; Place-Preference Analysis</h2>"]
    if svg_zones:
        sec_parts.append(f'<div class="chart-single">{svg_zones}</div>')
    z_labels = zones.get("zone_labels") or []
    z_rows: List[List[Any]] = []
    for row in zones.get("summary_rows") or []:
        inst = row.get("instance_name") or row.get("instance") or ""
        f_cnt = float(row.get("frame_count") or 0)
        for zl in z_labels:
            occ_pct = row.get(f"pct_time_in_zone__{zl}")
            if (
                occ_pct is None
                and row.get(f"occupancy_frames__{zl}") is not None
                and f_cnt > 0
            ):
                occ_pct = 100.0 * float(row[f"occupancy_frames__{zl}"]) / f_cnt
            entries = row.get(f"entries__{zl}", row.get(f"entry_count__{zl}", "—"))
            time_s = row.get(
                f"time_in_zone_seconds__{zl}", row.get(f"occupancy_seconds__{zl}")
            )
            lat_s = row.get(
                f"first_entry_latency_seconds__{zl}",
                row.get(f"first_entry_seconds__{zl}"),
            )
            z_rows.append(
                [
                    inst,
                    zl,
                    _fmt_opt_float(occ_pct, 1, "%"),
                    entries,
                    _fmt_opt_float(time_s, 2, " s"),
                    _fmt_opt_float(lat_s, 2, " s"),
                    _fmt_opt_float(row.get(f"mean_visit_seconds__{zl}"), 2, " s"),
                    _fmt_opt_float(row.get(f"max_visit_seconds__{zl}"), 2, " s"),
                ]
            )
    sec_parts.append(
        _html_table(
            [
                "Instance",
                "Zone",
                "Occupancy %",
                "Entries",
                "Time in Zone",
                "First Entry Latency",
                "Mean Visit",
                "Max Visit",
            ],
            z_rows,
        )
    )
    sec_parts.append("</section>")
    return "".join(sec_parts)


def _render_body_part_ethogram_section(bp: Optional[Mapping[str, Any]]) -> str:
    if not bp:
        return ""
    bp_summary = bp.get("summary") or {}
    return (
        "<section><h2>4. Body-Part Ethogram Summary</h2>"
        + _html_table(
            ["Metric", "Value"],
            [[k, v] for k, v in sorted(bp_summary.items())],
        )
        + "</section>"
    )


def _render_behavior_section(
    beh: Optional[Mapping[str, Any]],
    bqc: Optional[Mapping[str, Any]],
    *,
    svg_raster: str,
    svg_time_budget: str,
    svg_transitions: str,
) -> str:
    if not (beh or bqc):
        return ""
    sec_parts = [
        "<section><h2>5. Behavior Time Budget, Transitions &amp; Ethogram QC</h2>"
    ]
    if svg_raster:
        sec_parts.append(f'<div class="chart-single">{svg_raster}</div>')
    if svg_time_budget:
        sec_parts.append(f'<div class="chart-single">{svg_time_budget}</div>')
    if beh:
        rows_b = beh.get("rows") or []
        has_mods = any(bool(r.get("modifiers")) for r in rows_b)
        tb_rows = [
            [
                r.get("subject", ""),
                (
                    f"{r.get('behavior', '')} ({'|'.join(r.get('modifiers') or ())})"
                    if has_mods and r.get("modifiers")
                    else r.get("behavior", "")
                ),
                r.get("occurrences", 0),
                _fmt_opt_float(r.get("total_duration"), 2, " s"),
                _fmt_opt_float(r.get("mean_duration"), 2, " s"),
                _fmt_opt_float(r.get("median_duration"), 2, " s"),
                _fmt_opt_float(r.get("rate_per_min"), 2),
                _fmt_opt_float(r.get("latency_to_first"), 2, " s"),
                _fmt_opt_float(r.get("percent_of_session"), 1, "%"),
            ]
            for r in rows_b
        ]
        sec_parts.append(
            _html_table(
                [
                    "Subject",
                    "Behavior",
                    "Occurrences",
                    "Total Duration",
                    "Mean Bout",
                    "Median Bout",
                    "Rate (/min)",
                    "Latency",
                    "% of Session",
                ],
                tb_rows,
            )
        )
        cats_b = beh.get("category_summary") or []
        if cats_b:
            sec_parts.append("<h3>Behavioral Category Summary</h3>")
            sec_parts.append(
                _html_table(
                    ["Category", "Total Duration", "Occurrences"],
                    [
                        [
                            c.get("category", ""),
                            _fmt_opt_float(c.get("total_duration"), 2, " s"),
                            c.get("occurrences", 0),
                        ]
                        for c in cats_b
                    ],
                )
            )
        lat_b = beh.get("latency") or []
        if lat_b:
            sec_parts.append("<h3>Cue-to-Target Latency</h3>")
            sec_parts.append(
                _html_table(
                    [
                        "Subject",
                        "Reference",
                        "Target",
                        "Paired / Cues",
                        "Censored",
                        "First",
                        "Mean",
                        "Median",
                    ],
                    [
                        [
                            lr.get("subject", ""),
                            lr.get("reference_behavior", ""),
                            lr.get("target_behavior", ""),
                            f"{lr.get('paired_count', 0)}/{lr.get('reference_count', 0)}",
                            lr.get("censored_count", 0),
                            _fmt_opt_float(lr.get("first_latency"), 2, " s"),
                            _fmt_opt_float(lr.get("mean_latency"), 2, " s"),
                            _fmt_opt_float(lr.get("median_latency"), 2, " s"),
                        ]
                        for lr in lat_b
                    ],
                )
            )
        co_b = beh.get("cooccurrence") or []
        if co_b:
            sec_parts.append("<h3>Behavioral Co-occurrence</h3>")
            sec_parts.append(
                _html_table(
                    [
                        "Pair",
                        "Overlap Bouts",
                        "Overlap (s)",
                        "% of A",
                        "% of B",
                        "Jaccard",
                    ],
                    [
                        [
                            f"{c.get('subject_a', '')}:{c.get('behavior_a', '')} ∩ {c.get('subject_b', '')}:{c.get('behavior_b', '')}",
                            c.get("overlap_bouts", 0),
                            _fmt_opt_float(c.get("overlap_duration"), 2),
                            _fmt_opt_float(c.get("pct_of_a"), 1, "%"),
                            _fmt_opt_float(c.get("pct_of_b"), 1, "%"),
                            _fmt_opt_float(c.get("jaccard_index"), 3),
                        ]
                        for c in co_b[:25]
                    ],
                )
            )
        tr_b = beh.get("transitions") or []
        if tr_b or svg_transitions:
            sec_parts.append(
                "<h3>Behavioral Transitions &amp; Permutation Significance</h3>"
            )
            if svg_transitions:
                sec_parts.append(f'<div class="chart-single">{svg_transitions}</div>')
            if tr_b:
                sig_by_pair = {
                    (s.get("from_behavior"), s.get("to_behavior")): s
                    for s in (beh.get("transition_significance") or [])
                }
                tr_rows: List[List[Any]] = []
                for t in tr_b[:30]:
                    sig = sig_by_pair.get(
                        (t.get("from_behavior"), t.get("to_behavior")), {}
                    )
                    tr_rows.append(
                        [
                            t.get("from_behavior", ""),
                            t.get("to_behavior", ""),
                            t.get("count", 0),
                            _fmt_opt_float(t.get("probability"), 3),
                            _fmt_opt_float(t.get("lift"), 2),
                            _fmt_opt_float(sig.get("p_value_two_sided"), 4),
                            _fmt_opt_float(sig.get("q_value_bh"), 4),
                            sig.get("direction", "—"),
                        ]
                    )
                sec_parts.append(
                    _html_table(
                        [
                            "From",
                            "To",
                            "Count",
                            "Probability",
                            "Lift",
                            "Perm p",
                            "BH-FDR q",
                            "Direction",
                        ],
                        tr_rows,
                    )
                )
    if bqc and bqc.get("issues"):
        sec_parts.append("<h3>Ethogram QC Alerts</h3>")
        bqc_rows = [
            [
                iss.get("severity", ""),
                iss.get("code", iss.get("kind", "")),
                iss.get("subject", ""),
                iss.get("behavior", ""),
                _fmt_opt_float(iss.get("timestamp", iss.get("time_s")), 3, " s"),
                iss.get("message", ""),
            ]
            for iss in (bqc.get("issues") or [])[:25]
        ]
        sec_parts.append(
            _html_table(
                ["Severity", "Kind", "Subject", "Behavior", "Time", "Message"],
                bqc_rows,
            )
        )
    sec_parts.append("</section>")
    return "".join(sec_parts)


def _render_tracking_stats_section(ts: Optional[Mapping[str, Any]]) -> str:
    if not (ts and ts.get("rows")):
        return ""
    ts_rows = [
        [
            r.get("video_id", ""),
            r.get("manual_frames", 0),
            r.get("manual_segments", 0),
            r.get("abnormal_segment_events", 0),
            r.get("bad_shape_events_total", 0),
            r.get("bad_shape_events_unresolved", 0),
        ]
        for r in (ts.get("rows") or [])[:25]
    ]
    return (
        "<section><h2>6. Tracking Telemetry Overview</h2>"
        + _html_table(
            [
                "Video ID",
                "Manual Frames",
                "Manual Segments",
                "Abnormal Segments",
                "Bad Shapes Total",
                "Unresolved Bad Shapes",
            ],
            ts_rows,
        )
        + "</section>"
    )


def _render_social_hierarchy_section(
    sh: Any,
    *,
    svg_elo: str,
    svg_dominance_network: str,
    stability: Any = None,
    confound_audit: Any = None,
    svg_rank_stability: str = "",
) -> str:
    has_sh = isinstance(sh, Mapping) and bool(sh.get("individuals"))
    stab_rows = (
        (stability.get("subjects_detail") or stability.get("subject_rows") or [])
        if isinstance(stability, Mapping)
        else []
    )
    has_stab = isinstance(stability, Mapping) and bool(stab_rows)
    has_audit = isinstance(confound_audit, Mapping) and bool(confound_audit)
    if not (has_sh or has_stab or has_audit):
        return ""

    sec_parts = ["<section><h2>Social Hierarchy, Stability &amp; Dominance</h2>"]
    if has_sh:
        tri_val = sh.get("triangle_transitivity")
        tri_str = f"{float(tri_val):.3f}" if tri_val is not None else "n/a"
        sec_parts.append(
            f'<p class="meta">Interactions: <strong>{int(sh.get("interaction_count", 0))}</strong>'
            f" · Landau's h': <strong>{_fmt_opt_float(sh.get('landau_h_prime'), 3)}</strong>"
            f" · Steepness: <strong>{_fmt_opt_float(sh.get('steepness'), 3)}</strong>"
            f" · Triangle Transitivity: <strong>{html.escape(tri_str)}</strong>"
            f" · Elo Stability: <strong>{_fmt_opt_float(sh.get('elo_stability'), 3)}</strong>"
            f" · Reciprocity: <strong>{_fmt_opt_float(sh.get('reciprocity'), 3)}</strong></p>"
        )
        if svg_elo or svg_dominance_network:
            sec_parts.append(
                f'<div class="chart-grid">{svg_elo}{svg_dominance_network}</div>'
            )
        sec_parts.append(
            _html_table(
                [
                    "Rank",
                    "Subject",
                    "Elo",
                    "Norm David's Score",
                    "Wins",
                    "Losses",
                    "Win Rate",
                ],
                [
                    [
                        r.get("rank", ""),
                        r.get("subject", ""),
                        r.get("elo_rating", ""),
                        r.get("norm_davids_score", ""),
                        r.get("wins", 0),
                        r.get("losses", 0),
                        _fmt_opt_float(r.get("win_rate"), 3),
                    ]
                    for r in (sh.get("individuals") or [])
                ],
            )
        )

    if has_stab:
        sec_parts.append("<h3>Multi-Assay / Multi-Day Rank Stability</h3>")
        sec_parts.append(
            f'<p class="meta">Kendall\'s W: <strong>{_fmt_opt_float(stability.get("kendall_w"), 3)}</strong>'
            f" (p = {_fmt_opt_float(stability.get('kendall_w_p'), 4)})"
            f" · Mean Pairwise Consistency: <strong>{_fmt_opt_float(stability.get('mean_pairwise_consistency_pct'), 1, '%')}</strong>"
            f" · Total Rank Flips: <strong>{int(stability.get('total_rank_flips', 0))}</strong></p>"
        )
        if svg_rank_stability:
            sec_parts.append(f'<div class="chart-single">{svg_rank_stability}</div>')
        assays = list(stability.get("assays") or [])
        sec_parts.append(
            _html_table(
                ["Subject", *assays, "Mean Rank", "Flips", "Congruent"],
                [
                    [
                        sr.get("subject", ""),
                        *[(sr.get("ranks_by_assay") or {}).get(a, "—") for a in assays],
                        _fmt_opt_float(sr.get("mean_rank"), 2),
                        sr.get("rank_flips", 0),
                        "Yes" if sr.get("fully_congruent") else "No",
                    ]
                    for sr in stab_rows
                ],
            )
        )

    if has_audit:
        sec_parts.append("<h3>Competition Confound Audit</h3>")
        sb = confound_audit.get("side_bias") or {}
        tb = confound_audit.get("training_baseline_equivalence") or {}
        op = confound_audit.get("opponent_presence_latency_effect") or {}
        wr = confound_audit.get("weight_rank_correlation") or {}
        audit_rows = [
            [
                "Side Bias (Left / Total)",
                f"{sb.get('left_wins', '—')}/{sb.get('total_trials', '—')}"
                if sb.get("total_trials") is not None
                else "—",
                _fmt_opt_float(sb.get("p_value"), 4),
                "Exact two-sided binomial",
            ],
            [
                "Pre-Test Baseline Equivalence (s)",
                _fmt_opt_float(tb.get("winner_minus_loser_mean_s"), 3),
                _fmt_opt_float(tb.get("paired_t_p"), 4),
                f"Wilcoxon p = {_fmt_opt_float(tb.get('wilcoxon_p'), 4)}",
            ],
            [
                "Opponent-Presence Latency Shift (s)",
                _fmt_opt_float(op.get("competition_minus_training_s"), 3),
                _fmt_opt_float(op.get("paired_t_p"), 4),
                f"Wilcoxon p = {_fmt_opt_float(op.get('wilcoxon_p'), 4)}",
            ],
            [
                "Body Weight vs. Rank (Spearman ρ)",
                _fmt_opt_float(wr.get("spearman_rho"), 3),
                _fmt_opt_float(wr.get("p_value"), 4),
                "; ".join(str(w) for w in (confound_audit.get("warnings") or ()))
                or "No confound warnings",
            ],
        ]
        sec_parts.append(
            _html_table(["Confound Check", "Estimate", "p-value", "Notes"], audit_rows)
        )

    sec_parts.append("</section>")
    return "".join(sec_parts)


def _render_cohort_section(cohort: Any, *, svg_cohort_bars: str = "") -> str:
    if not isinstance(cohort, Mapping):
        return ""
    comparisons = list(cohort.get("comparisons") or [])
    group_summaries = list(cohort.get("group_summaries") or [])
    if not (comparisons or group_summaries):
        return ""
    sec_parts = ["<section><h2>Cohort Group Comparisons &amp; Post-Hoc Tests</h2>"]
    sec_parts.append(
        f'<p class="meta">Recordings: <strong>{int(cohort.get("recording_count", 0))}</strong>'
        f" · Units: <strong>{int(cohort.get('subject_unit_count', 0))}</strong>"
        f" ({html.escape(str(cohort.get('analysis_unit', 'subject')))})"
        f" · Groups: {html.escape(', '.join(cohort.get('groups') or ()) or 'none')}</p>"
    )
    if svg_cohort_bars:
        sec_parts.append(f'<div class="chart-single">{svg_cohort_bars}</div>')
    if comparisons:
        sec_parts.append("<h3>Omnibus &amp; Pairwise Group Comparisons</h3>")
        sec_parts.append(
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
                    "Log-Rank p",
                ],
                [
                    [
                        c.get("behavior", ""),
                        " vs ".join(c.get("groups") or ()),
                        c.get("parametric_test", ""),
                        _fmt_opt_float(c.get("p_parametric"), 4),
                        _fmt_opt_float(c.get("q_parametric_bh"), 4),
                        _fmt_opt_float(c.get("p_nonparametric"), 4),
                        _fmt_opt_float(c.get("hedges_g"), 3),
                        _fmt_opt_float(c.get("cliffs_delta"), 3),
                        _fmt_opt_float(c.get("logrank_p_value"), 4),
                    ]
                    for c in comparisons
                ],
            )
        )
        from annolid.behavior.cohort_reporting import _collect_cohort_posthoc_table

        ph_headers, ph_rows = _collect_cohort_posthoc_table(comparisons)
        if ph_rows:
            sec_parts.append(
                "<h3>Pairwise Post-Hoc Comparisons (Tukey-Kramer &amp; Dunn-Holm)</h3>"
            )
            sec_parts.append(_html_table(ph_headers, ph_rows))
    sec_parts.append("</section>")
    return "".join(sec_parts)


def _render_usv_section(usv: Any, *, svg_usv: str) -> str:
    if not (isinstance(usv, Mapping) and usv.get("rows")):
        return ""
    sec_parts = ["<section><h2>USV–Behavior Coupling</h2>"]
    if svg_usv:
        sec_parts.append(f'<div class="chart-single">{svg_usv}</div>')
    sec_parts.append(
        _html_table(
            ["Behavior", "Calls", "Rate (Hz)", "Enrichment", "Mean Peak Freq (kHz)"],
            [
                [
                    r.get("behavior", ""),
                    r.get("call_count", 0),
                    r.get("call_rate_hz", 0),
                    r.get("enrichment_ratio", 0),
                    _fmt_opt_float(r.get("mean_peak_freq_khz"), 2, " kHz"),
                ]
                for r in (usv.get("rows") or [])
            ],
        )
    )
    sec_parts.append("</section>")
    return "".join(sec_parts)


def _render_arrive_section(arrive: Any) -> str:
    if not isinstance(arrive, Mapping):
        return ""
    sec_parts = ["<section><h2>ARRIVE 2.0 Methods &amp; Reproducibility Card</h2>"]
    checklist = arrive.get("checklist") or []
    if checklist:
        sec_parts.append(
            _html_table(
                ["ARRIVE 2.0 Item", "Recorded Value"],
                [[c.get("item", ""), c.get("value", "")] for c in checklist],
            )
        )
    prose = str(arrive.get("methods_paragraph") or "").strip()
    if prose:
        sec_parts.append("<h3>Copy-Ready Methods Paragraph</h3>")
        sec_parts.append(
            f'<blockquote style="margin:8px 0;padding:10px 14px;border-left:3px solid var(--accent);'
            f'background:rgba(37,99,235,0.06);border-radius:6px;font-size:0.9rem;">'
            f"{html.escape(prose)}</blockquote>"
        )
    sec_parts.append("</section>")
    return "".join(sec_parts)


_REPORT_CSS = """
:root {
  --bg: #f8fafc;
  --card: #ffffff;
  --fg: #0f172a;
  --muted: #475569;
  --border: #e2e8f0;
  --accent: #2563eb;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0f172a;
    --card: #1e293b;
    --fg: #f1f5f9;
    --muted: #94a3b8;
    --border: #334155;
    --accent: #60a5fa;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0;
  padding: 28px 20px 48px;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  background: var(--bg);
  color: var(--fg);
  line-height: 1.5;
}
.container { max-width: 1160px; margin: 0 auto; }
header {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 22px 26px;
  margin-bottom: 20px;
}
.header-top { display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap; }
h1 { margin: 0; font-size: 1.45rem; }
h2 { margin: 0 0 14px; font-size: 1.15rem; border-bottom: 1px solid var(--border); padding-bottom: 8px; }
h3 { margin: 18px 0 10px; font-size: 0.98rem; color: var(--muted); }
.meta { margin-top: 8px; font-size: 0.88rem; color: var(--muted); }
.badge { padding: 4px 12px; border-radius: 999px; font-weight: 700; font-size: 0.82rem; letter-spacing: 0.04em; }
.badge-pass { background: #dcfce7; color: #166534; }
.badge-warn { background: #fef3c7; color: #92400e; }
.badge-fail { background: #fee2e2; color: #991b1b; }
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(165px, 1fr));
  gap: 12px;
  margin-bottom: 20px;
}
.kpi-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px 16px;
}
.kpi-label { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }
.kpi-value { font-size: 1.2rem; font-weight: 700; margin-top: 4px; }
section {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 20px 24px;
  margin-bottom: 18px;
}
.chart-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; margin-bottom: 16px; }
.chart-single { margin-bottom: 16px; }
.chart-single svg { width: 100%; height: auto; border: 1px solid var(--border); border-radius: 8px; }
.report-svg { width: 100%; height: auto; border: 1px solid var(--border); border-radius: 8px; padding: 6px; background: var(--bg); }
.plot-embed img { max-width: 100%; height: auto; border-radius: 8px; border: 1px solid var(--border); margin-top: 12px; }
.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); white-space: nowrap; }
th { font-weight: 600; color: var(--muted); background: rgba(148, 163, 184, 0.08); }
.muted { color: var(--muted); font-size: 0.9rem; }
details { margin-top: 18px; background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 18px; }
summary { cursor: pointer; font-weight: 600; font-size: 0.9rem; color: var(--muted); }
pre { font-size: 0.8rem; overflow-x: auto; color: var(--muted); }
@media print {
  body { background: #fff; color: #000; padding: 0; }
  section, header, .kpi-card { break-inside: avoid; box-shadow: none; }
}
""".strip()


def _compose_html_report(
    payload: Mapping[str, Any],
    *,
    svg_trajectory: str = "",
    svg_activity: str = "",
    svg_zones: str = "",
    svg_raster: str = "",
    svg_time_budget: str = "",
    svg_transitions: str = "",
    svg_elo: str = "",
    svg_dominance_network: str = "",
    svg_rank_stability: str = "",
    svg_cohort_bars: str = "",
    svg_usv: str = "",
    kinematics_plots: Optional[Mapping[str, Optional[str]]] = None,
) -> str:
    src = payload.get("source") or {}
    sections = payload.get("sections") or {}
    prov = payload.get("provenance") or {}
    status = str(payload.get("overall_status", "PASS")).upper()
    badge_cls = {
        "PASS": "badge-pass",
        "WARN": "badge-warn",
        "FAIL": "badge-fail",
    }.get(status, "badge-pass")

    tqc = sections.get("track_qc")
    gaps = sections.get("gap_report")
    kin = sections.get("kinematics")
    bqc = sections.get("behavior_qc")

    instance_count = len(
        (kin or {}).get("instances")
        or (tqc or {}).get("instances")
        or (gaps or {}).get("instances")
        or []
    )
    qc_issue_total = (
        int((tqc or {}).get("error_count", 0) or 0)
        + int((tqc or {}).get("warning_count", 0) or 0)
        + int((bqc or {}).get("error_count", 0) or 0)
        + int((bqc or {}).get("warning_count", 0) or 0)
    )

    kpis = [
        ("Quality Gate", status),
        ("Total Frames", str(src.get("total_frames") or 0)),
        ("Frame Rate", f"{src['fps']} Hz" if src.get("fps") else "n/a"),
        (
            "Spatial Scale",
            f"{src['px_per_cm']} px/cm" if src.get("px_per_cm") else "Pixels",
        ),
        ("Tracked Instances", str(instance_count)),
        ("QC Alerts", str(qc_issue_total)),
    ]
    kpi_cards_html = "".join(
        f'<div class="kpi-card"><div class="kpi-label">{html.escape(lbl)}</div>'
        f'<div class="kpi-value">{html.escape(val)}</div></div>'
        for lbl, val in kpis
    )

    html_sections = [
        rendered
        for rendered in (
            _render_track_qc_section(tqc, gaps),
            _render_kinematics_section(
                kin,
                svg_trajectory=svg_trajectory,
                svg_activity=svg_activity,
                kinematics_plots=kinematics_plots,
            ),
            _render_zones_section(sections.get("zone_analysis"), svg_zones=svg_zones),
            _render_body_part_ethogram_section(sections.get("body_part_ethogram")),
            _render_behavior_section(
                sections.get("behavior_time_budget"),
                bqc,
                svg_raster=svg_raster,
                svg_time_budget=svg_time_budget,
                svg_transitions=svg_transitions,
            ),
            _render_tracking_stats_section(sections.get("tracking_stats")),
            _render_social_hierarchy_section(
                sections.get("social_hierarchy"),
                svg_elo=svg_elo,
                svg_dominance_network=svg_dominance_network,
                stability=sections.get("hierarchy_stability"),
                confound_audit=sections.get("confound_audit"),
                svg_rank_stability=svg_rank_stability,
            ),
            _render_cohort_section(
                sections.get("cohort_analysis"),
                svg_cohort_bars=svg_cohort_bars,
            ),
            _render_usv_section(sections.get("usv_coupling"), svg_usv=svg_usv),
            _render_arrive_section(payload.get("arrive_provenance")),
        )
        if rendered
    ]

    reasons_html = "; ".join(
        html.escape(r) for r in (payload.get("status_reasons") or [])
    )
    prov_json = html.escape(json.dumps(prov, indent=2, ensure_ascii=False))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(str(payload.get("title", "Annolid Analysis Report")))}</title>
<style>
{_REPORT_CSS}
</style>
</head>
<body>
<div class="container">
  <header>
    <div class="header-top">
      <h1>{html.escape(str(payload.get("title", "Annolid Scientific Analysis Report")))}</h1>
      <span class="badge {badge_cls}">{html.escape(status)}</span>
    </div>
    <div class="meta">
      Source: <code>{html.escape(str(src.get("input_path", "")))}</code><br />
      Status Summary: {reasons_html}
    </div>
  </header>
  <div class="kpi-grid">{kpi_cards_html}</div>
  {"".join(html_sections) if html_sections else '<section><p class="muted">No analyzable tracking or behavior artifacts were discovered at the specified source path.</p></section>'}
  <details>
    <summary>Reproducibility &amp; Provenance Metadata (Annolid {html.escape(str(prov.get("annolid_version", "")))})</summary>
    <pre>{prov_json}</pre>
  </details>
</div>
</body>
</html>
"""
