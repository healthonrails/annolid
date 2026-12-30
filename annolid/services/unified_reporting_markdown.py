"""ARRIVE 2.0 provenance card builder and Markdown report composer for unified reports."""

from __future__ import annotations

import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence

from annolid.services.unified_reporting_html import _fmt_opt_float
from annolid.version import get_version

__all__ = [
    "_compose_markdown_report",
    "_md_table",
    "build_arrive_provenance_card",
]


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


def build_arrive_provenance_card(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Build an ARRIVE 2.0-aligned reproducibility checklist and copyable Methods paragraph."""
    src = payload.get("source") or {}
    sections = payload.get("sections") or {}
    prov = payload.get("provenance") or {}
    kin = sections.get("kinematics") or {}
    tqc = sections.get("track_qc") or {}
    beh = sections.get("behavior_time_budget") or {}
    zones = sections.get("zone_analysis") or {}
    blinding = prov.get("blinding")

    annolid_ver = str(prov.get("annolid_version") or get_version() or "0.0.0")
    py_ver = str(prov.get("python_version") or sys.version.split()[0])
    fps = src.get("fps")
    total_frames = int(src.get("total_frames") or 0)

    cal_info = kin.get("calibration")
    if isinstance(cal_info, Mapping):
        cal_mode = str(cal_info.get("mode") or "uniform")
        cal_ppc = cal_info.get("px_per_cm_nominal")
        cal_rmse = cal_info.get("reprojection_rmse_cm")
        if cal_mode == "homography":
            cal_desc = (
                f"planar perspective homography (~{float(cal_ppc):.2f} px/cm"
                + (
                    f", RMS error {float(cal_rmse) * 10.0:.3f} mm"
                    if cal_rmse is not None
                    else ""
                )
                + ")"
            )
        else:
            cal_desc = f"uniform orthographic scale ({float(cal_ppc):.2f} px/cm)"
    elif src.get("px_per_cm"):
        cal_desc = f"uniform orthographic scale ({float(src['px_per_cm']):.2f} px/cm)"
    else:
        cal_desc = "uncalibrated pixel coordinates"

    timing_diag = kin.get("timing_diagnostics")
    if isinstance(timing_diag, Mapping):
        timing_desc = (
            f"per-frame hardware timestamps ({timing_diag.get('source_format', 'csv')}, "
            f"effective {timing_diag.get('effective_fps')} Hz, "
            f"VFR={bool(timing_diag.get('is_vfr'))}, "
            f"dropped gaps={int(timing_diag.get('dropped_gap_count') or 0)})"
        )
    elif fps:
        timing_desc = f"constant nominal frame rate ({float(fps):.2f} Hz)"
    else:
        timing_desc = "frame index units (FPS unspecified)"

    inst_list = list(tqc.get("instances") or kin.get("instances") or [])
    coverages = [
        float(r.get("coverage_ratio"))
        for r in inst_list
        if r.get("coverage_ratio") is not None
    ]
    mean_cov_pct = (
        round(100.0 * sum(coverages) / len(coverages), 2) if coverages else None
    )
    qc_errors = int(tqc.get("error_count") or 0)
    qc_warnings = int(tqc.get("warning_count") or 0)
    review_bouts = len(tqc.get("review_queue") or [])

    if isinstance(blinding, Mapping) and blinding.get("blinded"):
        blind_desc = (
            f"Zero-copy blinded scoring active (study '{blinding.get('study_name', '')}', "
            f"{blinding.get('total_sessions', 0)} randomized sessions, "
            f"{blinding.get('audit_events', 0)} audit events)"
        )
    else:
        blind_desc = "Not recorded in this report (provide --blinding-manifest for ARRIVE blinding audit)"

    n_behaviors = len(beh.get("rows") or [])
    n_zones = len(zones.get("zone_labels") or [])
    assay_prof = str(zones.get("assay_profile") or "")

    prose_parts = [
        f"Behavioral tracking and analysis were performed in Annolid v{annolid_ver} (Python {py_ver}).",
        f"Recordings ({total_frames} frames) were analyzed using {timing_desc} and {cal_desc}.",
    ]
    if inst_list:
        cov_txt = (
            f" with mean tracking coverage of {mean_cov_pct:.1f}%"
            if mean_cov_pct is not None
            else ""
        )
        prose_parts.append(
            f"Automated track quality control evaluated {len(inst_list)} tracked instance(s){cov_txt} "
            f"({qc_errors} error(s), {qc_warnings} warning(s), {review_bouts} prioritized review span(s))."
        )
    if n_zones > 0:
        prof_txt = f" ({assay_prof} assay profile)" if assay_prof else ""
        prose_parts.append(
            f"Spatial zone analysis evaluated {n_zones} defined region(s){prof_txt}."
        )
    if n_behaviors > 0:
        prose_parts.append(
            f"Ethogram time budgets summarized {n_behaviors} subject-behavior endpoint(s)."
        )
    if isinstance(blinding, Mapping) and blinding.get("blinded"):
        prose_parts.append(
            f"Scoring and review were conducted under zero-copy blinding ({blinding.get('total_sessions', 0)} randomized sessions)."
        )

    bidir = prov.get("bidirectional_verification")
    bidir_pct: Optional[float] = None
    bidir_spans: Optional[int] = None
    if isinstance(bidir, Mapping):
        raw_pct = bidir.get(
            "bidirectional_verified_frame_pct",
            bidir.get("agreement_pct"),
        )
        if raw_pct is not None:
            bidir_pct = round(float(raw_pct), 2)
        raw_spans = bidir.get(
            "human_reviewed_spans", bidir.get("disagreement_span_count")
        )
        if raw_spans is not None:
            bidir_spans = int(raw_spans)
        prose_parts.append(
            f"Bidirectional VOS identity verification confirmed {bidir_pct if bidir_pct is not None else 'n/a'}% "
            f"of frames in agreement ({bidir_spans if bidir_spans is not None else 0} disagreement span(s) triaged)."
        )

    ckpt_map = prov.get("model_checkpoints_sha256")
    ckpt_desc = "None recorded"
    if isinstance(ckpt_map, Mapping) and ckpt_map:
        short_list = [
            f"{k} (sha256:{str(v)[:12]})" for k, v in sorted(ckpt_map.items())
        ]
        ckpt_desc = ", ".join(short_list)
        prose_parts.append(f"Model checkpoints verified via SHA-256: {ckpt_desc}.")

    irr_data = prov.get("irr")
    irr_desc = "Not recorded"
    if isinstance(irr_data, Mapping) and irr_data:
        kappa = irr_data.get(
            "macro_cohens_kappa",
            irr_data.get("cohens_kappa", irr_data.get("kappa")),
        )
        alpha = irr_data.get(
            "macro_krippendorff_alpha",
            irr_data.get("krippendorffs_alpha", irr_data.get("alpha")),
        )
        parts_irr = []
        if kappa is not None:
            parts_irr.append(f"Cohen's kappa={float(kappa):.3f}")
        if alpha is not None:
            parts_irr.append(f"Krippendorff's alpha={float(alpha):.3f}")
        if parts_irr:
            irr_desc = ", ".join(parts_irr)
            prose_parts.append(f"Inter-rater reliability was verified ({irr_desc}).")

    methods_paragraph = " ".join(prose_parts)
    checklist = [
        {
            "item": "Software & Environment",
            "value": f"Annolid v{annolid_ver} · Python {py_ver}",
        },
        {"item": "Model Checkpoints (SHA-256)", "value": ckpt_desc},
        {"item": "Video Timing & Frame Rate", "value": timing_desc},
        {"item": "Spatial Calibration", "value": cal_desc},
        {
            "item": "Tracking Quality Control",
            "value": (
                f"{len(inst_list)} instance(s), mean coverage "
                f"{f'{mean_cov_pct:.1f}%' if mean_cov_pct is not None else 'n/a'}, "
                f"{qc_errors} error(s), {qc_warnings} warning(s)"
            ),
        },
        {"item": "Blinding & Audit Trail", "value": blind_desc},
        {"item": "Inter-Rater Reliability (IRR)", "value": irr_desc},
        {
            "item": "Bidirectional VOS Verification",
            "value": (
                f"{bidir_pct:.2f}% frames agreed, {bidir_spans or 0} review span(s)"
                if bidir_pct is not None
                else "Not run for this report"
            ),
        },
        {
            "item": "Quality Gate",
            "value": str(payload.get("overall_status", "PASS")).upper(),
        },
    ]
    return {
        "schema": "arrive_2_0_provenance/v1",
        "annolid_version": annolid_ver,
        "python_version": py_ver,
        "timing": timing_desc,
        "spatial_calibration": cal_desc,
        "mean_coverage_pct": mean_cov_pct,
        "qc_errors": qc_errors,
        "qc_warnings": qc_warnings,
        "blinding": blinding if isinstance(blinding, Mapping) else None,
        "model_checkpoints_sha256": dict(ckpt_map)
        if isinstance(ckpt_map, Mapping)
        else {},
        "irr": dict(irr_data) if isinstance(irr_data, Mapping) else None,
        "bidirectional_verified_frame_pct": bidir_pct,
        "human_reviewed_spans": bidir_spans,
        "checklist": checklist,
        "methods_paragraph": methods_paragraph,
    }


def _append_track_qc_md_lines(
    lines: List[str],
    tqc: Optional[Mapping[str, Any]],
    gaps: Optional[Mapping[str, Any]],
) -> None:
    if not (tqc or gaps):
        return
    lines.append("## 1. Track Quality Control & Coverage")
    if tqc:
        lines.append(
            f"Errors: **{tqc.get('error_count', 0)}** | Warnings: **{tqc.get('warning_count', 0)}** | Review Queue Bouts: **{len(tqc.get('review_queue') or [])}**\n"
        )
        inst_rows = [
            [
                r.get("instance", ""),
                r.get("observed_frames", 0),
                r.get("missing_frames", 0),
                f"{float(r.get('coverage_ratio', 0.0)) * 100.0:.1f}%",
                _fmt_opt_float(r.get("median_speed_px_per_frame"), 2),
                _fmt_opt_float(r.get("max_speed_px_per_frame"), 2),
            ]
            for r in (tqc.get("instances") or [])
        ]
        lines.append(
            _md_table(
                [
                    "Instance",
                    "Observed Frames",
                    "Missing Frames",
                    "Coverage",
                    "Median Speed (px/f)",
                    "Max Speed (px/f)",
                ],
                inst_rows,
            )
        )
        rq = (tqc.get("review_queue") or [])[:10]
        if rq:
            lines.append("### Prioritized Manual Review Queue")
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
            lines.append(
                _md_table(
                    [
                        "Rank",
                        "Frames",
                        "Score",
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
        lines.append(
            _md_table(
                [
                    "Instance",
                    "Observed",
                    "Missing",
                    "Coverage",
                    "Gaps",
                    "Max Gap (f)",
                ],
                gap_rows,
            )
        )


def _append_kinematics_md_lines(
    lines: List[str],
    kin: Optional[Mapping[str, Any]],
) -> None:
    if not kin:
        return
    lines.append("## 2. Calibrated Kinematics & Freezing")
    cal_meta = kin.get("calibration")
    if isinstance(cal_meta, Mapping):
        lines.append(
            f"Calibration mode: **{cal_meta.get('mode', 'uniform')}** "
            f"(~{cal_meta.get('px_per_cm_nominal', '—')} px/{cal_meta.get('unit', 'cm')})\n"
        )
    k_rows = [
        [
            r.get("instance", ""),
            _fmt_opt_float(r.get("total_distance_px"), 1, " px"),
            _fmt_opt_float(r.get("total_distance_cm"), 2, " cm"),
            _fmt_opt_float(r.get("mean_speed_px_s"), 2),
            _fmt_opt_float(r.get("mean_speed_cm_s"), 2),
            _fmt_opt_float(r.get("freezing_percent", r.get("freezing_pct")), 1, "%"),
            r.get("freezing_bout_count", r.get("freezing_bouts", 0)),
            _fmt_opt_float(r.get("straightness_index"), 3),
        ]
        for r in (kin.get("instances") or [])
    ]
    lines.append(
        _md_table(
            [
                "Instance",
                "Distance (px)",
                "Distance (cm)",
                "Mean Speed (px/s)",
                "Mean Speed (cm/s)",
                "Freezing %",
                "Freeze Bouts",
                "Straightness",
            ],
            k_rows,
        )
    )
    pw = kin.get("pairwise") or []
    if pw:
        lines.append("### Inter-Animal Proximity & Velocity Coupling")
        pw_rows = [
            [
                f"{p.get('instance_a', '')} ↔ {p.get('instance_b', '')}",
                p.get("shared_frames", 0),
                _fmt_opt_float(p.get("mean_distance_px"), 1),
                _fmt_opt_float(p.get("min_distance_px"), 1),
                _fmt_opt_float(
                    p.get("close_contact_percent", p.get("close_contact_pct")),
                    1,
                    "%",
                ),
                _fmt_opt_float(p.get("velocity_correlation"), 3),
            ]
            for p in pw
        ]
        lines.append(
            _md_table(
                [
                    "Pair",
                    "Shared Frames",
                    "Mean Dist (px)",
                    "Min Dist (px)",
                    "Close Contact %",
                    "Velocity Corr (r)",
                ],
                pw_rows,
            )
        )


def _append_zones_md_lines(
    lines: List[str],
    zones: Optional[Mapping[str, Any]],
) -> None:
    if not (zones and zones.get("summary_rows")):
        return
    lines.append("## 3. Spatial Zone & Place-Preference Summary")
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
                ]
            )
    lines.append(
        _md_table(
            [
                "Instance",
                "Zone",
                "Occupancy %",
                "Entries",
                "Time in Zone",
                "First Entry Latency",
                "Mean Visit",
            ],
            z_rows,
        )
    )


def _append_behavior_md_lines(
    lines: List[str],
    beh: Optional[Mapping[str, Any]],
    bqc: Optional[Mapping[str, Any]],
) -> None:
    if not (beh or bqc):
        return
    lines.append("## 5. Behavior Time Budget & Ethogram QC")
    if bqc:
        lines.append(
            f"Ethogram QC Errors: **{bqc.get('error_count', 0)}** | Warnings: **{bqc.get('warning_count', 0)}**\n"
        )
    if not beh:
        return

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
            _fmt_opt_float(r.get("percent_of_session"), 1, "%"),
        ]
        for r in rows_b
    ]
    lines.append(
        _md_table(
            [
                "Subject",
                "Behavior",
                "Occurrences",
                "Total Duration",
                "Mean Bout",
                "Median Bout",
                "Rate (/min)",
                "% Session",
            ],
            tb_rows,
        )
    )
    cats_b = beh.get("category_summary") or []
    if cats_b:
        lines.append("### Behavioral Category Summary")
        lines.append(
            _md_table(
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
        lines.append("### Cue-to-Target Latency")
        lines.append(
            _md_table(
                [
                    "Subject",
                    "Reference",
                    "Target",
                    "Paired/Cues",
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
        lines.append("### Behavioral Co-occurrence")
        lines.append(
            _md_table(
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
    if tr_b:
        sig_by_pair = {
            (s.get("from_behavior"), s.get("to_behavior")): s
            for s in (beh.get("transition_significance") or [])
        }
        lines.append("### Behavioral Transitions & Permutation Significance")
        lines.append(
            _md_table(
                [
                    "From",
                    "To",
                    "Count",
                    "Probability",
                    "Lift",
                    "Perm p",
                    "Direction",
                ],
                [
                    [
                        t.get("from_behavior", ""),
                        t.get("to_behavior", ""),
                        t.get("count", 0),
                        _fmt_opt_float(t.get("probability"), 3),
                        _fmt_opt_float(t.get("lift"), 2),
                        _fmt_opt_float(
                            (
                                sig_by_pair.get(
                                    (
                                        t.get("from_behavior"),
                                        t.get("to_behavior"),
                                    )
                                )
                                or {}
                            ).get("p_value_two_sided"),
                            4,
                        ),
                        (
                            sig_by_pair.get(
                                (t.get("from_behavior"), t.get("to_behavior"))
                            )
                            or {}
                        ).get("direction", "—"),
                    ]
                    for t in tr_b[:30]
                ],
            )
        )


def _append_social_usv_arrive_md_lines(
    lines: List[str],
    sections: Mapping[str, Any],
    arrive: Any,
) -> None:
    ts = sections.get("tracking_stats")
    if ts:
        lines.append("## 6. Tracking Telemetry Summary")
        lines.append(
            f"Videos: **{ts.get('videos_count', 0)}** | Manual Frames: **{ts.get('manual_frames', 0)}** | "
            f"Abnormal Segments: **{ts.get('abnormal_segment_events', 0)}** | Unresolved Bad Shapes: **{ts.get('unresolved_bad_shapes', 0)}**\n"
        )

    sh = sections.get("social_hierarchy")
    if isinstance(sh, Mapping) and sh.get("individuals"):
        lines.append("## Social Hierarchy & Dominance")
        lines.append(
            f"- Interactions: {sh.get('interaction_count', 0)} | "
            f"Landau's h': {sh.get('landau_h_prime', 'n/a')} | "
            f"Steepness: {sh.get('steepness', 'n/a')} | "
            f"Triangle Transitivity: {sh.get('triangle_transitivity', 'n/a')} | "
            f"Elo Stability: {sh.get('elo_stability', 'n/a')} | "
            f"Reciprocity: {sh.get('reciprocity', 'n/a')}"
        )
        lines.append(
            _md_table(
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

    stab = sections.get("hierarchy_stability")
    stab_rows = (
        (stab.get("subjects_detail") or stab.get("subject_rows") or [])
        if isinstance(stab, Mapping)
        else []
    )
    if isinstance(stab, Mapping) and stab_rows:
        lines.append("### Multi-Assay / Multi-Day Rank Stability")
        lines.append(
            f"- Kendall's W: {stab.get('kendall_w', 'n/a')} "
            f"(p = {stab.get('kendall_w_p', 'n/a')}) | "
            f"Mean Pairwise Consistency: {stab.get('mean_pairwise_consistency_pct', 'n/a')}% | "
            f"Total Rank Flips: {stab.get('total_rank_flips', 0)}"
        )
        assays = list(stab.get("assays") or [])
        lines.append(
            _md_table(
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

    audit = sections.get("confound_audit")
    if isinstance(audit, Mapping) and audit:
        sb = audit.get("side_bias") or {}
        tb = audit.get("training_baseline_equivalence") or {}
        op = audit.get("opponent_presence_latency_effect") or {}
        wr = audit.get("weight_rank_correlation") or {}
        lines.append("### Competition Confound Audit")
        lines.append(
            _md_table(
                ["Check", "Estimate", "p-value", "Notes"],
                [
                    [
                        "Side Bias (Left / Total)",
                        f"{sb.get('left_wins', '—')}/{sb.get('total_trials', '—')}"
                        if sb.get("total_trials") is not None
                        else "—",
                        _fmt_opt_float(sb.get("p_value"), 4),
                        "Exact two-sided binomial",
                    ],
                    [
                        "Training Baseline Equivalence (s)",
                        _fmt_opt_float(tb.get("winner_minus_loser_mean_s"), 3),
                        _fmt_opt_float(tb.get("paired_t_p"), 4),
                        f"Wilcoxon p={_fmt_opt_float(tb.get('wilcoxon_p'), 4)}",
                    ],
                    [
                        "Opponent-Presence Latency Shift (s)",
                        _fmt_opt_float(op.get("competition_minus_training_s"), 3),
                        _fmt_opt_float(op.get("paired_t_p"), 4),
                        f"Wilcoxon p={_fmt_opt_float(op.get('wilcoxon_p'), 4)}",
                    ],
                    [
                        "Body Weight vs. Rank (Spearman rho)",
                        _fmt_opt_float(wr.get("spearman_rho"), 3),
                        _fmt_opt_float(wr.get("p_value"), 4),
                        "; ".join(str(w) for w in (audit.get("warnings") or ()))
                        or "No confound warnings",
                    ],
                ],
            )
        )

    cohort = sections.get("cohort_analysis")
    if isinstance(cohort, Mapping) and (
        cohort.get("comparisons") or cohort.get("group_summaries")
    ):
        lines.append("## Cohort Group Comparisons & Post-Hoc Tests")
        comparisons = list(cohort.get("comparisons") or [])
        if comparisons:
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
                lines.append(
                    "### Pairwise Post-Hoc Comparisons (Tukey-Kramer & Dunn-Holm)"
                )
                lines.append(_md_table(ph_headers, ph_rows))

    usv = sections.get("usv_coupling")
    if isinstance(usv, Mapping) and usv.get("rows"):
        lines.append("## USV–Behavior Coupling")
        lines.append(
            f"- Total Calls: {usv.get('total_calls', 0)} | "
            f"Overall Rate: {usv.get('overall_call_rate_hz', 0)} Hz"
        )
        lines.append(
            _md_table(
                [
                    "Behavior",
                    "Calls",
                    "Rate (Hz)",
                    "Enrichment",
                    "Mean Peak Freq (kHz)",
                ],
                [
                    [
                        r.get("behavior", ""),
                        r.get("call_count", 0),
                        r.get("call_rate_hz", 0),
                        r.get("enrichment_ratio", 0),
                        r.get("mean_peak_freq_khz", "—"),
                    ]
                    for r in (usv.get("rows") or [])
                ],
            )
        )

    if isinstance(arrive, Mapping):
        lines.append("## ARRIVE 2.0 Methods & Reproducibility Card")
        checklist = arrive.get("checklist") or []
        if checklist:
            lines.append(
                _md_table(
                    ["ARRIVE 2.0 Item", "Recorded Value"],
                    [[c.get("item", ""), c.get("value", "")] for c in checklist],
                )
            )
        prose = str(arrive.get("methods_paragraph") or "").strip()
        if prose:
            lines.append("### Draft Methods Paragraph")
            lines.append(f"> {prose}")
            lines.append("")


def _compose_markdown_report(payload: Mapping[str, Any]) -> str:
    src = payload.get("source") or {}
    sections = payload.get("sections") or {}
    prov = payload.get("provenance") or {}
    lines: List[str] = [
        f"# {payload.get('title', 'Annolid Scientific Analysis Report')}",
        "",
        f"- **Quality Status**: `{payload.get('overall_status', 'PASS')}` ({'; '.join(payload.get('status_reasons') or [])})",
        f"- **Source**: `{src.get('input_path', '')}`",
        f"- **Total Frames**: {src.get('total_frames', 0)} | **FPS**: {src.get('fps') or 'n/a'} | **Calibration**: {src.get('px_per_cm') or 'uncalibrated (px)'}",
        f"- **Generated (UTC)**: {prov.get('generated_at_utc', '')} (Annolid `{prov.get('annolid_version', '')}`)",
        "",
    ]

    _append_track_qc_md_lines(
        lines, sections.get("track_qc"), sections.get("gap_report")
    )
    _append_kinematics_md_lines(lines, sections.get("kinematics"))
    _append_zones_md_lines(lines, sections.get("zone_analysis"))

    bp = sections.get("body_part_ethogram")
    if bp:
        lines.append("## 4. Body-Part Ethogram Summary")
        bp_summary = bp.get("summary") or {}
        bp_rows = [[k, v] for k, v in sorted(bp_summary.items())]
        lines.append(_md_table(["Metric", "Value"], bp_rows))

    _append_behavior_md_lines(
        lines, sections.get("behavior_time_budget"), sections.get("behavior_qc")
    )
    _append_social_usv_arrive_md_lines(
        lines, sections, payload.get("arrive_provenance")
    )

    notes = payload.get("notes") or []
    if notes:
        lines.append("## Notes")
        for n in notes:
            lines.append(f"- {n}")
        lines.append("")

    return "\n".join(lines)
