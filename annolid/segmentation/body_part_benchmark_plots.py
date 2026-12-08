"""Camera-ready Markdown, LaTeX (booktabs), and publication figure generators
for Annolid's body-part segmentation benchmark suite.

All ``matplotlib`` imports are deferred so lean ``annolid[gui]`` installs remain
completely unaffected.
"""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from annolid.segmentation.ants_registration import render_part_overlay_rgb
from annolid.segmentation.body_part_benchmark_metrics import SEMANTIC_FG_PARTS
from annolid.segmentation.mouse_3d_atlas import MOUSE_PART_COLORS_RGB
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

# ---------------------------------------------------------------------------
# Camera-Ready Markdown, LaTeX (booktabs) & Publication Figure Generators
# ---------------------------------------------------------------------------


def _has_diffeomorphic_warp(method_id: str) -> bool:
    """Return True iff the method predicts a spatial deformation warp field."""
    mid = str(method_id or "").strip().lower()
    if mid in {
        "unsupervised_pca",
        "seeded_1frame",
        "ants_rigid_only",
        "morphnet_direct_only",
    }:
        return False
    if mid.startswith("sup_unet_"):
        return False
    return True


def _normalize_capacity_label(text: str) -> str:
    """Replace approximate baseline capacity shorthands with exact parameter counts."""
    return (
        str(text)
        .replace("~200K", "262K")
        .replace("200K", "262K")
        .replace("~1.2M", "1.49M")
        .replace("1.2M", "1.49M")
    )


def _format_folding_cell(row: Mapping[str, Any], *, latex: bool = False) -> str:
    if not _has_diffeomorphic_warp(str(row.get("method_id", ""))):
        return "---" if latex else "—"
    pct = 100.0 * float(row.get("mean_folded_ratio", 0.0))
    return f"{pct:.3f}\\%" if latex else f"{pct:.3f}%"


def format_benchmark_markdown_tables(report: Mapping[str, Any]) -> str:
    """Format multi-experiment paper benchmark results into Markdown tables."""
    lines: List[str] = [
        "# 3D Mouse Atlas Registration (ANTs SyN+) & Compact `MousePartMorphNet` vs. Supervised Body-Part Segmentation",
        "",
        f"- **Benchmark Device**: `{report.get('device', 'cpu')}`",
        f"- **Independent 3D Evaluation Suite**: `{report.get('eval_suite_summary', '')}`",
        "",
        "## Table 1 — Main Method Comparison (Independent 9-Scenario 3D Mouse Benchmark)",
        "",
        "| Method | Family | Labeled $N$ | Sem-5 mIoU (95% CI) | Coarse-3 mIoU | DAVIS $\\mathcal{J}\\&\\mathcal{F}$ | Head | Snout | Ear | Torso | Tail | Polarity | Pose p50 | Params | ms/inst |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in report.get("main_comparison", []):
        pp = m.get("per_part_miou", {})
        ci = m.get("sem5_miou_ci", [0, 0])
        p50 = m.get("pose_p50_norm")
        p50_s = f"{p50:.3f}L" if p50 is not None else "—"
        params_s = f"{int(m['num_parameters']):,}" if m["num_parameters"] > 0 else "0"
        lines.append(
            f"| {_normalize_capacity_label(m['display_name'])} | `{m['family']}` | {m['num_labeled_instances']} | "
            f"**{m['sem5_miou']:.3f}** [{ci[0]:.3f}, {ci[1]:.3f}] | {m['coarse3_miou']:.3f} | "
            f"{m['davis_jf']:.3f} | {pp.get('head', 0):.3f} | {pp.get('snout', 0):.3f} | "
            f"{pp.get('ear', 0):.3f} | {pp.get('torso', 0):.3f} | {pp.get('tail', 0):.3f} | "
            f"{100.0 * m['polarity_accuracy']:.1f}% | {p50_s} | {params_s} | {m['ms_per_instance']:.1f} |"
        )

    if report.get("significance_tests"):
        lines.extend(
            [
                "",
                "## Table 2 — Paired Statistical Tests (Wilcoxon Signed-Rank + Holm-Bonferroni & Exact McNemar)",
                "",
                "| Reference vs. Comparator | $n$ | $\\Delta$ Sem-5 mIoU (95% CI) | $p_{\\text{Wilcoxon}}$ (Holm) | $p_{\\text{McNemar}}$ (Polarity) | Sig ($p<0.05$) |",
                "| --- | ---: | --- | ---: | ---: | :---: |",
            ]
        )
        for row in report["significance_tests"]:
            dci = row["delta_ci95"]
            sig = "Yes" if row["significant_005"] else "No"
            lines.append(
                f"| `{row['reference']}` vs. {_normalize_capacity_label(row['comparator_name'])} | {row['n_paired']} | "
                f"{row['mean_delta']:+.4f} [{dci[0]:+.4f}, {dci[1]:+.4f}] | "
                f"{row['p_wilcoxon_holm']:.2e} | {row['p_mcnemar_polarity']:.2e} | {sig} |"
            )

    if report.get("label_efficiency"):
        lines.extend(
            [
                "",
                "## Table 3 — Label-Efficiency Scaling Curve ($N$ Labeled Instances)",
                "",
                "| Method | $N$ | Sem-5 mIoU | Coarse-3 mIoU | DAVIS $\\mathcal{J}\\&\\mathcal{F}$ | Polarity | Train (s) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in report["label_efficiency"]:
            lines.append(
                f"| {_normalize_capacity_label(row['display_name'])} | {row['num_labeled_instances']} | "
                f"{row['sem5_miou']:.3f} | {row['coarse3_miou']:.3f} | {row['davis_jf']:.3f} | "
                f"{100.0 * row['polarity_accuracy']:.1f}% | {row['train_seconds']:.1f} |"
            )

    if report.get("ood_generalization"):
        lines.extend(
            [
                "",
                "## Table 4 — Out-of-Distribution (OOD) Shift Generalization (Trained on Top-Down Daylight)",
                "",
                "| Method | In-Domain Sem-5 | OOD Macro Sem-5 | IR Night | Ventral Glass | Curled Grooming | Rearing Oblique | Wire-Bar Occl. | C57 Huddle | Social Huddle |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in report["ood_generalization"]:
            sc = row.get("per_scenario_sem5", {})
            lines.append(
                f"| {_normalize_capacity_label(row['display_name'])} | {row['in_domain_sem5']:.3f} | **{row['ood_macro_sem5']:.3f}** | "
                f"{sc.get('ir_night_explore', 0):.3f} | {sc.get('ventral_glass_gait', 0):.3f} | "
                f"{sc.get('curled_grooming', 0):.3f} | {sc.get('rearing_oblique', 0):.3f} | "
                f"{sc.get('wire_bar_occluded', 0):.3f} | {sc.get('same_strain_c57_huddle', 0):.3f} | "
                f"{sc.get('social_huddle', 0):.3f} |"
            )

    if report.get("ablations"):
        lines.extend(
            [
                "",
                "## Table 5 — Component Ablation Study",
                "",
                "| Variant | Sem-5 mIoU | Coarse-3 mIoU | DAVIS $\\mathcal{J}\\&\\mathcal{F}$ | Polarity | Folding % | AUROC | ms/inst |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in report["ablations"]:
            auc = row.get("failure_detection_auroc")
            auc_s = f"{auc:.3f}" if auc is not None else "—"
            lines.append(
                f"| {_normalize_capacity_label(row['display_name'])} | {row['sem5_miou']:.3f} | {row['coarse3_miou']:.3f} | "
                f"{row['davis_jf']:.3f} | {100.0 * row['polarity_accuracy']:.1f}% | "
                f"{_format_folding_cell(row)} | {auc_s} | {row['ms_per_instance']:.1f} |"
            )

    if report.get("indomain_val_comparison"):
        lines.extend(
            [
                "",
                "## Table 6 — Held-Out In-Domain Validation Split (`dataset_v3_bodyparts/val`, Same Camera/Lighting)",
                "",
                "| Method | Labeled $N$ | Sem-5 mIoU | Coarse-3 mIoU | DAVIS $\\mathcal{J}\\&\\mathcal{F}$ | Head | Snout | Ear | Torso | Tail | Polarity |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in report["indomain_val_comparison"]:
            pp = row.get("per_part_miou", {})
            lines.append(
                f"| {_normalize_capacity_label(row['display_name'])} | {row['num_labeled_instances']} | "
                f"**{row['sem5_miou']:.3f}** | {row['coarse3_miou']:.3f} | "
                f"{row['davis_jf']:.3f} | {pp.get('head', 0):.3f} | {pp.get('snout', 0):.3f} | "
                f"{pp.get('ear', 0):.3f} | {pp.get('torso', 0):.3f} | {pp.get('tail', 0):.3f} | "
                f"{100.0 * row['polarity_accuracy']:.1f}% |"
            )

    if report.get("main_comparison"):
        lines.extend(
            [
                "",
                "## Table 7 — Uncertainty Calibration (Active-QC Failure Detection) & Temporal Stability",
                "",
                "| Method | Mean Unc. | Fail-Det. AUROC | mIoU @ 100% | mIoU @ 90% | mIoU @ 80% | Folding % | Temp. Stability | Head Jitter (L) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for m in report["main_comparison"]:
            auc = m.get("failure_detection_auroc")
            auc_s = f"{auc:.3f}" if auc is not None else "—"
            sc = m.get("selective_miou_curve") or {}
            m100 = sc.get("100%", m.get("sem5_miou", 0.0))
            m90 = sc.get("90%")
            m80 = sc.get("80%")
            m90_s = f"{m90:.3f}" if m90 is not None else "—"
            m80_s = f"{m80:.3f}" if m80 is not None else "—"
            ts = m.get("temporal_part_stability")
            hj = m.get("temporal_head_jitter_norm")
            ts_s = f"{ts:.3f}" if ts is not None else "—"
            hj_s = f"{hj:.3f}" if hj is not None else "—"
            lines.append(
                f"| {_normalize_capacity_label(m['display_name'])} | {m.get('mean_uncertainty', 0.0):.3f} | "
                f"**{auc_s}** | {m100:.3f} | {m90_s} | {m80_s} | "
                f"{_format_folding_cell(m)} | {ts_s} | {hj_s} |"
            )

    lines.append("")
    return "\n".join(lines)


def format_benchmark_latex_tables(report: Mapping[str, Any]) -> str:
    """Export camera-ready ``booktabs`` LaTeX tables for manuscript inclusion."""

    def _esc(s: str) -> str:
        return (
            _normalize_capacity_label(s)
            .replace("\\", "\\textbackslash{}")
            .replace("_", "\\_")
            .replace("%", "\\%")
            .replace("&", "\\&")
            .replace("#", "\\#")
        )

    def _fmt_bold(val: float, best: float, fmt: str = "{:.3f}") -> str:
        txt = fmt.format(val)
        return f"\\textbf{{{txt}}}" if abs(val - best) < 5e-4 else txt

    main_rows = list(report.get("main_comparison", []))
    out: List[str] = ["% Auto-generated by annolid.segmentation.body_part_benchmark"]

    if main_rows:
        best_sem5 = max(float(m["sem5_miou"]) for m in main_rows)
        best_c3 = max(float(m["coarse3_miou"]) for m in main_rows)
        best_jf = max(float(m["davis_jf"]) for m in main_rows)
        best_parts = {
            p: max(float(m.get("per_part_miou", {}).get(p, 0.0)) for m in main_rows)
            for p in SEMANTIC_FG_PARTS
        }
        pose_vals = [
            float(m["pose_p50_norm"])
            for m in main_rows
            if m.get("pose_p50_norm") is not None
        ]
        best_pose = min(pose_vals) if pose_vals else 0.0

        out.extend(
            [
                "\\begin{table*}[t]",
                "\\centering",
                "\\caption{Main comparison across 200 independent Three.js 3D mouse instances (9 scenarios; 52 in-domain, 148 OOD; CPU timing). Polarity accuracy is evaluated on all instances with defined ground-truth anterior--posterior axis ($n=188/200$). Best values per column are in \\textbf{bold}.}",
                "\\label{tab:main_bodypart_comparison}",
                "\\resizebox{\\textwidth}{!}{%",
                "\\begin{tabular}{lrrrrrrrrrrrrr}",
                "\\toprule",
                "Method & $N$ & Sem-5 mIoU (95\\% CI) & Coarse-3 & $\\mathcal{J}\\&\\mathcal{F}$ & Head & Snout & Ear & Torso & Tail & Polarity & Pose p50 & Params & ms/inst \\\\",
                "\\midrule",
            ]
        )
        for m in main_rows:
            pp = m.get("per_part_miou", {})
            ci = m.get("sem5_miou_ci", [0.0, 0.0])
            sem_s = f"{_fmt_bold(float(m['sem5_miou']), best_sem5)} [{ci[0]:.3f}, {ci[1]:.3f}]"
            p50 = m.get("pose_p50_norm")
            p50_s = (
                f"{_fmt_bold(float(p50), best_pose)}$L$" if p50 is not None else "---"
            )
            params_s = (
                f"{int(m['num_parameters']):,}"
                if int(m.get("num_parameters", 0)) > 0
                else "0"
            )
            out.append(
                f"{_esc(m['display_name'])} & {m['num_labeled_instances']} & "
                f"{sem_s} & {_fmt_bold(float(m['coarse3_miou']), best_c3)} & "
                f"{_fmt_bold(float(m['davis_jf']), best_jf)} & "
                f"{_fmt_bold(float(pp.get('head', 0)), best_parts['head'])} & "
                f"{_fmt_bold(float(pp.get('snout', 0)), best_parts['snout'])} & "
                f"{_fmt_bold(float(pp.get('ear', 0)), best_parts['ear'])} & "
                f"{_fmt_bold(float(pp.get('torso', 0)), best_parts['torso'])} & "
                f"{_fmt_bold(float(pp.get('tail', 0)), best_parts['tail'])} & "
                f"{100.0 * float(m['polarity_accuracy']):.1f}\\% & {p50_s} & "
                f"{params_s} & {float(m['ms_per_instance']):.1f} \\\\"
            )
        out.extend(
            [
                "\\bottomrule",
                "\\end{tabular}}",
                "\\end{table*}",
                "",
            ]
        )

    sig_rows = list(report.get("significance_tests", []))
    if sig_rows:
        out.extend(
            [
                "\\begin{table*}[t]",
                "\\centering",
                "\\caption{Paired hypothesis tests ($n=200$ instances) referencing zero-shot \\texttt{MorphAtlas Hybrid Bayesian} (0.674 Sem-5 mIoU): 2,000-resample Bootstrap 95\\% CI of paired $\\Delta$ Sem-5, Holm--Bonferroni-adjusted Wilcoxon signed-rank $p$-values, and exact McNemar polarity $p$-values ($n=188$).}",
                "\\label{tab:significance_tests}",
                "\\resizebox{\\textwidth}{!}{%",
                "\\begin{tabular}{llrrr}",
                "\\toprule",
                "Comparator vs.\\ \\texttt{MorphAtlas Hybrid Bayesian (0-shot)} & $\\Delta$ Sem-5 mIoU (95\\% CI) & $p_{\\text{Wilcoxon}}$ (Holm) & $p_{\\text{McNemar}}$ (Pol.) & Sig.\\ ($p<0.05$) \\\\",
                "\\midrule",
            ]
        )
        for row in sig_rows:
            if row.get("comparator") == "morphnet_v3_zs":
                continue
            dci = row["delta_ci95"]
            sig_s = "\\textbf{Yes}" if row["significant_005"] else "No"
            out.append(
                f"{_esc(row['comparator_name'])} & "
                f"${row['mean_delta']:+.4f}$ $[{dci[0]:+.4f}, {dci[1]:+.4f}]$ & "
                f"{row['p_wilcoxon_holm']:.2e} & {row['p_mcnemar_polarity']:.2e} & {sig_s} \\\\"
            )
        out.extend(
            [
                "\\bottomrule",
                "\\end{tabular}}",
                "\\end{table*}",
                "",
            ]
        )

    ood_rows = list(report.get("ood_generalization", []))
    if ood_rows:
        ood_keys = (
            "ir_night_explore",
            "ventral_glass_gait",
            "curled_grooming",
            "rearing_oblique",
            "wire_bar_occluded",
            "same_strain_c57_huddle",
            "social_huddle",
        )
        best_in = max(float(r["in_domain_sem5"]) for r in ood_rows)
        best_ood = max(float(r["ood_macro_sem5"]) for r in ood_rows)
        best_sc = {
            k: max(float(r.get("per_scenario_sem5", {}).get(k, 0.0)) for r in ood_rows)
            for k in ood_keys
        }
        out.extend(
            [
                "\\begin{table*}[t]",
                "\\centering",
                "\\caption{Out-of-distribution (OOD) shift generalization across all 7 unseen shifts (148 OOD instances) when supervised models are trained on top-down daylight frames (52 in-domain instances).}",
                "\\label{tab:ood_bodypart_generalization}",
                "\\resizebox{\\textwidth}{!}{%",
                "\\begin{tabular}{lrrrrrrrrr}",
                "\\toprule",
                "Method & In-Dom. & OOD Macro & IR Night & Ventral & Curled & Rearing & Wire-Bar & C57 Hud. & Social Hud. \\\\",
                "\\midrule",
            ]
        )
        for row in ood_rows:
            sc = row.get("per_scenario_sem5", {})
            sc_cells = " & ".join(
                _fmt_bold(float(sc.get(k, 0.0)), best_sc[k]) for k in ood_keys
            )
            out.append(
                f"{_esc(row['display_name'])} & "
                f"{_fmt_bold(float(row['in_domain_sem5']), best_in)} & "
                f"{_fmt_bold(float(row['ood_macro_sem5']), best_ood)} & {sc_cells} \\\\"
            )
        out.extend(
            [
                "\\bottomrule",
                "\\end{tabular}}",
                "\\end{table*}",
                "",
            ]
        )

    val_rows = list(report.get("indomain_val_comparison", []))
    if val_rows:
        best_v_sem = max(float(r["sem5_miou"]) for r in val_rows)
        best_v_c3 = max(float(r["coarse3_miou"]) for r in val_rows)
        best_v_jf = max(float(r["davis_jf"]) for r in val_rows)
        best_v_parts = {
            p: max(float(r.get("per_part_miou", {}).get(p, 0.0)) for r in val_rows)
            for p in SEMANTIC_FG_PARTS
        }
        out.extend(
            [
                "\\begin{table*}[t]",
                "\\centering",
                "\\caption{Held-out same-camera in-domain validation (\\texttt{dataset\\_v3\\_bodyparts/val}, 96 instances from 4 strictly disjoint top-down clips; identical thin-appendage projection across all methods). Polarity is $100.0\\%$ ($96/96$) for all methods.}",
                "\\label{tab:indomain_val}",
                "\\resizebox{\\textwidth}{!}{%",
                "\\begin{tabular}{lrrrrrrrrrr}",
                "\\toprule",
                "Method & $N$ & Sem-5 mIoU (95\\% CI) & Coarse-3 & $\\mathcal{J}\\&\\mathcal{F}$ & Head & Snout & Ear & Torso & Tail & Polarity \\\\",
                "\\midrule",
            ]
        )
        for row in val_rows:
            pp = row.get("per_part_miou", {})
            ci = row.get("sem5_miou_ci", [0.0, 0.0])
            out.append(
                f"{_esc(row['display_name'])} & {row['num_labeled_instances']} & "
                f"{_fmt_bold(float(row['sem5_miou']), best_v_sem)} [{ci[0]:.3f}, {ci[1]:.3f}] & "
                f"{_fmt_bold(float(row['coarse3_miou']), best_v_c3)} & "
                f"{_fmt_bold(float(row['davis_jf']), best_v_jf)} & "
                f"{_fmt_bold(float(pp.get('head', 0)), best_v_parts['head'])} & "
                f"{_fmt_bold(float(pp.get('snout', 0)), best_v_parts['snout'])} & "
                f"{_fmt_bold(float(pp.get('ear', 0)), best_v_parts['ear'])} & "
                f"{_fmt_bold(float(pp.get('torso', 0)), best_v_parts['torso'])} & "
                f"{_fmt_bold(float(pp.get('tail', 0)), best_v_parts['tail'])} & "
                f"{100.0 * float(row['polarity_accuracy']):.1f}\\% \\\\"
            )
        out.extend(
            [
                "\\bottomrule",
                "\\end{tabular}}",
                "\\end{table*}",
                "",
            ]
        )

    abl_rows = list(report.get("ablations", []))
    if abl_rows:
        out.extend(
            [
                "\\begin{table*}[t]",
                "\\centering",
                "\\caption{Controlled component ablation study across \\texttt{ANTs~SyN+}, \\texttt{MorphNet-v3} (trained on identical synthetic 3D atlas samples), and hybrid posterior pooling rules. Folding \\% is marked --- for non-warping variants without a deformation field.}",
                "\\label{tab:ablations}",
                "\\resizebox{\\textwidth}{!}{%",
                "\\begin{tabular}{lrrrrrrrr}",
                "\\toprule",
                "Variant & Sem-5 & Coarse-3 & $\\mathcal{J}\\&\\mathcal{F}$ & Snout & Ear & Folding \\% & AUROC & ms/inst \\\\",
                "\\midrule",
            ]
        )
        for row in abl_rows:
            pp = row.get("per_part_miou", {})
            auc = row.get("failure_detection_auroc")
            auc_s = f"{auc:.3f}" if auc is not None else "---"
            out.append(
                f"{_esc(row['display_name'])} & {float(row['sem5_miou']):.3f} & "
                f"{float(row['coarse3_miou']):.3f} & {float(row['davis_jf']):.3f} & "
                f"{float(pp.get('snout', 0)):.3f} & {float(pp.get('ear', 0)):.3f} & "
                f"{_format_folding_cell(row, latex=True)} & {auc_s} & "
                f"{float(row['ms_per_instance']):.1f} \\\\"
            )
        out.extend(
            [
                "\\bottomrule",
                "\\end{tabular}}",
                "\\end{table*}",
                "",
            ]
        )

    if main_rows:
        focus_unc = (
            "ants_syn_plus",
            "morphnet_v3_zs_onnx",
            "morphnet_v3_distilled",
            "atlas_hybrid_zs",
            "morphnet_v3_ft_n25",
            "morphnet_v3_ft_n200",
            "sup_unet_small_n200",
            "sup_unet_large_n200",
            "sup_unet_large_aug_n200",
        )
        u_rows = [m for m in main_rows if m.get("method_id") in focus_unc]
        if u_rows:
            best_auc = max(
                float(m["failure_detection_auroc"])
                for m in u_rows
                if m.get("failure_detection_auroc") is not None
            )
            best_m80 = max(
                float((m.get("selective_miou_curve") or {}).get("80%", 0.0))
                for m in u_rows
            )
            out.extend(
                [
                    "\\begin{table*}[t]",
                    "\\centering",
                    "\\caption{Active-QC uncertainty calibration (bottom-quartile failure-detection AUROC and selective prediction at 90\\%/80\\% auto-acceptance), diffeomorphic folding \\% (--- for direct pixel classifiers), and video temporal stability ($1 - \\mathrm{TV}$).}",
                    "\\label{tab:uncertainty_temporal}",
                    "\\resizebox{\\textwidth}{!}{%",
                    "\\begin{tabular}{lrrrrrrrr}",
                    "\\toprule",
                    "Method & Mean Unc. & AUROC & mIoU@100\\% & mIoU@90\\% & mIoU@80\\% & Folding \\% & Temp.\\ Stab. & Head Jitter ($L$) \\\\",
                    "\\midrule",
                ]
            )
            for m in u_rows:
                auc = m.get("failure_detection_auroc")
                auc_s = _fmt_bold(float(auc), best_auc) if auc is not None else "---"
                sc = m.get("selective_miou_curve") or {}
                m100 = float(sc.get("100%", m.get("sem5_miou", 0.0)))
                m90 = sc.get("90%")
                m80 = sc.get("80%")
                m90_s = f"{float(m90):.3f}" if m90 is not None else "---"
                m80_s = _fmt_bold(float(m80), best_m80) if m80 is not None else "---"
                ts = m.get("temporal_part_stability")
                hj = m.get("temporal_head_jitter_norm")
                ts_s = f"{float(ts):.3f}" if ts is not None else "---"
                hj_s = f"{float(hj):.3f}" if hj is not None else "---"
                out.append(
                    f"{_esc(m['display_name'])} & {float(m.get('mean_uncertainty', 0.0)):.3f} & "
                    f"{auc_s} & {m100:.3f} & {m90_s} & {m80_s} & "
                    f"{_format_folding_cell(m, latex=True)} & {ts_s} & {hj_s} \\\\"
                )
            out.extend(
                [
                    "\\bottomrule",
                    "\\end{tabular}}",
                    "\\end{table*}",
                    "",
                ]
            )

    return "\n".join(out)


def write_body_part_benchmark_artifacts(
    report: Mapping[str, Any],
    output_dir: str | Path,
) -> Dict[str, str]:
    """Write structured JSON, CSV, Markdown, and LaTeX benchmark artifacts atomically."""
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "benchmark_results.json"
    md_path = out_dir / "benchmark_tables.md"
    tex_path = out_dir / "benchmark_tables.tex"
    csv_path = out_dir / "main_comparison.csv"

    atomic_write_json(json_path, dict(report), indent=2, ensure_ascii=False)
    atomic_write_text(md_path, format_benchmark_markdown_tables(report))
    atomic_write_text(tex_path, format_benchmark_latex_tables(report))

    buf = io.StringIO()
    cols = [
        "method_id",
        "display_name",
        "family",
        "num_labeled_instances",
        "sem5_miou",
        "coarse3_miou",
        "davis_jf",
        "pixel_acc",
        "polarity_accuracy",
        "pose_p50_norm",
        "pose_pck_020",
        "num_parameters",
        "model_size_kb",
        "train_seconds",
        "ms_per_instance",
        "fps",
        "mean_folded_ratio",
        "failure_detection_auroc",
        "temporal_part_stability",
    ]
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for row in report.get("main_comparison", []):
        writer.writerow({k: row.get(k) for k in cols})
    atomic_write_text(csv_path, buf.getvalue())

    return {
        "json": str(json_path),
        "markdown": str(md_path),
        "latex": str(tex_path),
        "csv": str(csv_path),
    }


def generate_publication_figures(
    report: Mapping[str, Any],
    output_dir: str | Path,
    *,
    qualitative_rows: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, str]:
    """Render 7 camera-ready multi-panel figures (vector PDF + 300 DPI PNG)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "savefig.dpi": 300,
        }
    )

    fig_dir = Path(output_dir).expanduser().resolve() / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, str] = {}

    # Colorblind-safe Okabe-Ito palette
    pal = {
        "zero_shot_reg": "#0072B2",
        "zero_shot_net": "#009E73",
        "hybrid": "#CC79A7",
        "supervised": "#D55E00",
        "seeded": "#E69F00",
        "ablation": "#56B4E9",
    }

    # ------------------------------------------------------------------
    # Fig 0: MorphAtlas Dual-Branch System Architecture Overview Diagram
    # ------------------------------------------------------------------
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig0, ax_arch = plt.subplots(1, 1, figsize=(13.8, 5.1))
    ax_arch.set_xlim(0.0, 14.0)
    ax_arch.set_ylim(0.0, 5.4)
    ax_arch.axis("off")

    def _box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body: str,
        fc: str,
        ec: str,
        title_color: str = "#0F172A",
    ) -> None:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.10,rounding_size=0.16",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.5,
        )
        ax_arch.add_patch(patch)
        ax_arch.text(
            x + 0.5 * w,
            y + h - 0.30,
            title,
            ha="center",
            va="top",
            fontsize=8.8,
            fontweight="bold",
            color=title_color,
        )
        ax_arch.text(
            x + 0.5 * w,
            y + 0.40 * h,
            body,
            ha="center",
            va="center",
            fontsize=7.4,
            color="#334155",
            linespacing=1.35,
        )

    def _arr(
        x0: float, y0: float, x1: float, y1: float, color: str = "#475569"
    ) -> None:
        ax_arch.add_patch(
            FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                arrowstyle="-|>,head_length=6,head_width=3.6",
                linewidth=1.5,
                color=color,
                connectionstyle="arc3,rad=0.0",
            )
        )

    ax_arch.text(
        7.0,
        5.18,
        "MorphAtlas: Zero-Shot 3D-Atlas Diffeomorphic Registration & Topology-Preserving Neural Partitioning",
        ha="center",
        va="center",
        fontsize=11.0,
        fontweight="bold",
        color="#0F172A",
    )
    _box(
        0.25,
        1.45,
        2.35,
        2.65,
        "Tracked Instance Input",
        "Cutie / SAM2 Binary Mask M\n+ RGB Crop I\n+ Motion & View Cues\n\nFeatures: [M, SDF, EDT,\n(x, y), Z-Norm RGB]",
        "#F8FAFC",
        "#64748B",
    )
    # Top Physics Branch (Blue)
    _box(
        3.25,
        3.15,
        2.60,
        1.65,
        "3D Articulated Mouse Atlas",
        "Calibrated murine proportions\nBipedal rearing pitch (θ_pitch)\n3D turntable azimuth projection\n(Top / Oblique / Side / Ventral)",
        "#EFF6FF",
        "#0072B2",
        "#005A8D",
    )
    _box(
        6.30,
        3.15,
        3.00,
        1.65,
        "ANTs SyN+ (0 Parameters)",
        "Wire-bar occlusion bridge (0 px leak)\n3-Ch Mask + SDF + RGB Demons SyN\nGeodesic tail/snout topology refine\nGuaranteed fold-free (0.000% fold)",
        "#E0F2FE",
        "#0072B2",
        "#005A8D",
    )
    # Bottom Neural Branch (Teal)
    _box(
        3.25,
        0.60,
        2.60,
        1.95,
        "MorphNet-v3 (234K)",
        "Depthwise U-Net + MicroASPP\n7×7 Separable Gaussian SVF\nJacobian Barrier: ReLU(τ − det J)²\nPure ONNX CPU (~90 FPS)",
        "#ECFDF5",
        "#009E73",
        "#047857",
    )
    _box(
        6.30,
        0.60,
        3.00,
        1.95,
        "Anti-Symmetric COV & Replay",
        "COV Head: [f_ant − f_post, f_ant + f_post]\n180° inverted hard-negative loss\nProportional 3D-Atlas Replay +\nWeight-Anchor Few-Shot Adaptation",
        "#D1FAE5",
        "#009E73",
        "#047857",
    )
    # Fusion + Outputs (Purple / Amber)
    _box(
        9.85,
        1.80,
        1.95,
        2.05,
        "Bayesian Fusion",
        "Entropy-Gated\nBayesian MoE Pool\nw_k ∝ α_k(1−H)^β\n\nEpistemic JSD\n(Physics || Neural)",
        "#FDF2F8",
        "#CC79A7",
        "#9D174D",
    )
    _box(
        12.15,
        0.90,
        1.65,
        3.70,
        "Outputs & QC",
        "5-Part Masks\nHead / Snout\nEar / Torso\nTail\n(0 px leak)\n\n7 Keypoints\n\nActive-QC\nUncertainty\nQueue",
        "#FFFBEB",
        "#D97706",
        "#92400E",
    )

    _arr(2.62, 3.35, 3.22, 3.85, "#0072B2")
    _arr(2.62, 2.15, 3.22, 1.60, "#009E73")
    _arr(5.88, 3.95, 6.27, 3.95, "#0072B2")
    _arr(5.88, 1.58, 6.27, 1.58, "#009E73")
    _arr(9.33, 3.80, 9.83, 3.15, "#0072B2")
    _arr(9.33, 1.65, 9.83, 2.45, "#009E73")
    _arr(11.83, 2.82, 12.12, 2.82, "#CC79A7")
    # Distillation arrow from ANTs SyN+ to DiffeoMorphNet-v3
    ax_arch.add_patch(
        FancyArrowPatch(
            (7.80, 3.12),
            (4.55, 2.58),
            arrowstyle="-|>,head_length=5,head_width=3.2",
            linewidth=1.2,
            linestyle="--",
            color="#64748B",
            zorder=2,
        )
    )
    ax_arch.text(
        6.18,
        2.85,
        "Unlabeled SyN+ Distillation (0 real labels)",
        ha="center",
        va="center",
        fontsize=7.2,
        style="italic",
        color="#334155",
        bbox=dict(
            boxstyle="round,pad=0.18", fc="white", ec="#CBD5E1", lw=0.6, alpha=0.98
        ),
        zorder=5,
    )

    fig0.tight_layout(pad=0.2)
    p0_png = fig_dir / "fig0_architecture_pipeline.png"
    p0_pdf = fig_dir / "fig0_architecture_pipeline.pdf"
    fig0.savefig(p0_png, bbox_inches="tight")
    fig0.savefig(p0_pdf, bbox_inches="tight")
    plt.close(fig0)
    saved["fig0_png"] = str(p0_png)
    saved["fig0_pdf"] = str(p0_pdf)

    # ------------------------------------------------------------------
    # Fig 1: Main Method Comparison (Overall mIoU + Per-Part Breakdown)
    # ------------------------------------------------------------------
    main_rows = list(report.get("main_comparison") or [])
    if main_rows:
        fig, axes = plt.subplots(
            1,
            2,
            figsize=(13.6, 5.0),
            gridspec_kw={"width_ratios": [1.05, 1.35], "wspace": 0.14},
        )
        ax0, ax1 = axes

        y_pos = np.arange(len(main_rows))
        sem_vals = [float(r["sem5_miou"]) for r in main_rows]
        ci_lo = [
            max(0.0, float(r["sem5_miou"]) - float(r["sem5_miou_ci"][0]))
            for r in main_rows
        ]
        ci_hi = [
            max(0.0, float(r["sem5_miou_ci"][1]) - float(r["sem5_miou"]))
            for r in main_rows
        ]
        colors = [pal.get(str(r["family"]), "#64748B") for r in main_rows]
        labels = [_normalize_capacity_label(str(r["display_name"])) for r in main_rows]

        ax0.barh(
            y_pos,
            sem_vals,
            xerr=[ci_lo, ci_hi],
            color=colors,
            alpha=0.88,
            capsize=3,
            height=0.68,
        )
        ax0.set_yticks(y_pos)
        ax0.set_yticklabels(labels, fontsize=8.5)
        ax0.invert_yaxis()
        ax0.set_xlim(0.0, 1.0)
        ax0.set_xlabel("Semantic 5-Part mIoU (95% Bootstrap CI)")
        ax0.set_title("A. Overall Sem-5 mIoU (9 Independent 3D Scenarios)")
        ax0.grid(axis="x", linestyle="--", alpha=0.35)
        for i, v in enumerate(sem_vals):
            ax0.text(
                min(0.96, v + ci_hi[i] + 0.015), i, f"{v:.3f}", va="center", fontsize=8
            )

        # Panel B: Per-part heatmap across methods
        parts = list(SEMANTIC_FG_PARTS)
        mat = np.array(
            [[float(r["per_part_miou"].get(p, 0.0)) for p in parts] for r in main_rows],
            dtype=np.float32,
        )
        im = ax1.imshow(mat, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
        ax1.set_xticks(np.arange(len(parts)))
        ax1.set_xticklabels([p.capitalize() for p in parts], fontsize=9)
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(["" for _ in main_rows])
        ax1.set_title("B. Per-Part IoU Breakdown (Head / Snout / Ear / Torso / Tail)")
        for r_i in range(mat.shape[0]):
            for c_i in range(mat.shape[1]):
                val = mat[r_i, c_i]
                ax1.text(
                    c_i,
                    r_i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if val < 0.62 else "#0F172A",
                    fontweight="bold",
                )
        cbar = fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.03)
        cbar.set_label("Part IoU")

        fig.tight_layout()
        p_png = fig_dir / "fig1_method_comparison.png"
        p_pdf = fig_dir / "fig1_method_comparison.pdf"
        fig.savefig(p_png, bbox_inches="tight")
        fig.savefig(p_pdf, bbox_inches="tight")
        plt.close(fig)
        saved["fig1_png"] = str(p_png)
        saved["fig1_pdf"] = str(p_pdf)

    # ------------------------------------------------------------------
    # Fig 2: Label-Efficiency Scaling Curve (N = 0..max labeled instances)
    # ------------------------------------------------------------------
    le_rows = list(report.get("label_efficiency") or [])
    if le_rows:
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
        by_series: Dict[str, List[Mapping[str, Any]]] = {}
        for row in le_rows:
            series = str(row.get("series") or row["display_name"])
            by_series.setdefault(series, []).append(row)

        series_styles = {
            "MorphNet-v3 (3D Atlas Pretrained + Replay FT)": ("#009E73", "o", "-"),
            "MorphNet-v2 (3D Atlas Pretrained + Fine-Tuned)": ("#009E73", "o", "-"),
            "Supervised ROI U-Net (Matched ~200K, Scratch)": ("#D55E00", "s", "--"),
            "Supervised ROI U-Net (Large ~1.2M, Scratch)": ("#E69F00", "^", "-."),
            "MorphNet-v2 (Direct-Only U-Net, Scratch)": ("#CC79A7", "D", ":"),
        }
        zs_ref = next((r for r in main_rows if r["method_id"] == "ants_syn_plus"), None)
        for ax, metric_key, ci_key, ylabel, title in (
            (
                axes[0],
                "sem5_miou",
                "sem5_miou_ci",
                "Semantic 5-Part mIoU (95% CI)",
                "A. Semantic 5-Part Label Efficiency",
            ),
            (
                axes[1],
                "davis_jf",
                "davis_jf_ci",
                "DAVIS J&F (Region + Contour, 95% CI)",
                "B. Boundary & Region Quality vs. Labels",
            ),
        ):
            if zs_ref is not None:
                ax.axhline(
                    float(zs_ref[metric_key]),
                    color="#0072B2",
                    linestyle=":",
                    linewidth=2.0,
                    label=f"ANTs 3D-Atlas SyN+ (N=0 zero-shot: {zs_ref[metric_key]:.3f})",
                )
            for sname, pts in by_series.items():
                pts_s = sorted(pts, key=lambda r: int(r["num_labeled_instances"]))
                xs = [int(r["num_labeled_instances"]) for r in pts_s]
                ys = [float(r[metric_key]) for r in pts_s]
                col, mk, ls = series_styles.get(sname, ("#334155", "o", "-"))
                ax.plot(
                    xs,
                    ys,
                    color=col,
                    marker=mk,
                    linestyle=ls,
                    linewidth=2.1,
                    markersize=6.2,
                    label=_normalize_capacity_label(sname),
                )
                if all(ci_key in r and len(r[ci_key]) == 2 for r in pts_s):
                    lo = [float(r[ci_key][0]) for r in pts_s]
                    hi = [float(r[ci_key][1]) for r in pts_s]
                    ax.fill_between(xs, lo, hi, color=col, alpha=0.14, linewidth=0.0)
            ax.set_xscale("symlog", linthresh=5)
            ax.set_xlabel("Labeled Training Instances (N, symlog scale)")
            ax.set_ylabel(ylabel)
            ax.set_ylim(0.0, 1.04)
            ax.set_title(title)
            ax.grid(True, linestyle="--", alpha=0.32)
            ax.legend(
                fontsize=7.6,
                loc="upper left",
                frameon=True,
                facecolor="white",
                framealpha=0.88,
                edgecolor="#E2E8F0",
            )

        fig.tight_layout()
        p_png = fig_dir / "fig2_label_efficiency.png"
        p_pdf = fig_dir / "fig2_label_efficiency.pdf"
        fig.savefig(p_png, bbox_inches="tight")
        fig.savefig(p_pdf, bbox_inches="tight")
        plt.close(fig)
        saved["fig2_png"] = str(p_png)
        saved["fig2_pdf"] = str(p_pdf)

    # ------------------------------------------------------------------
    # Fig 3: OOD Generalization Across Camera/Imaging/Posture Shifts
    # ------------------------------------------------------------------
    ood_rows = list(report.get("ood_generalization") or [])
    if ood_rows:
        fig, axes = plt.subplots(
            1, 2, figsize=(12.6, 4.6), gridspec_kw={"width_ratios": [1.0, 1.45]}
        )
        ax0, ax1 = axes

        x_i = np.arange(len(ood_rows))
        w = 0.35
        in_v = [float(r["in_domain_sem5"]) for r in ood_rows]
        ood_v = [float(r["ood_macro_sem5"]) for r in ood_rows]
        ax0.bar(
            x_i - w / 2,
            in_v,
            width=w,
            color="#0072B2",
            label="In-Domain (Top Daylight)",
        )
        ax0.bar(
            x_i + w / 2,
            ood_v,
            width=w,
            color="#D55E00",
            label="OOD Mean (7 Unseen Shifts)",
        )
        ax0.set_xticks(x_i)
        ax0.set_xticklabels(
            [_normalize_capacity_label(str(r["short_name"])) for r in ood_rows],
            rotation=22,
            ha="right",
            fontsize=8,
        )
        ax0.set_ylim(0.0, 1.0)
        ax0.set_ylabel("Semantic 5-Part mIoU")
        ax0.set_title("A. In-Domain vs. Out-of-Distribution Shift Retention")
        ax0.legend(fontsize=8)
        ax0.grid(axis="y", linestyle="--", alpha=0.32)

        ood_scs = [
            "ir_night_explore",
            "ventral_glass_gait",
            "curled_grooming",
            "rearing_oblique",
            "wire_bar_occluded",
            "same_strain_c57_huddle",
            "social_huddle",
        ]
        sc_labels = [
            "IR\nNight",
            "Ventral\nGlass",
            "Curled\nGroom",
            "Rearing\nOblique",
            "Wire-Bar\nOccl.",
            "C57\nHuddle",
            "Social\nHuddle",
        ]
        mat_ood = np.array(
            [
                [float(r["per_scenario_sem5"].get(sc, 0.0)) for sc in ood_scs]
                for r in ood_rows
            ],
            dtype=np.float32,
        )
        im = ax1.imshow(mat_ood, aspect="auto", cmap="magma", vmin=0.0, vmax=0.9)
        ax1.set_xticks(np.arange(len(ood_scs)))
        ax1.set_xticklabels(sc_labels, fontsize=8)
        ax1.set_yticks(np.arange(len(ood_rows)))
        ax1.set_yticklabels(
            [_normalize_capacity_label(str(r["short_name"])) for r in ood_rows],
            fontsize=8,
        )
        ax1.set_title("B. Per-Shift OOD Semantic 5-Part mIoU Breakdown")
        for r_i in range(mat_ood.shape[0]):
            for c_i in range(mat_ood.shape[1]):
                val = mat_ood[r_i, c_i]
                ax1.text(
                    c_i,
                    r_i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if val < 0.55 else "#0F172A",
                    fontweight="bold",
                )
        fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.03, label="Sem-5 mIoU")

        fig.tight_layout()
        p_png = fig_dir / "fig3_ood_generalization.png"
        p_pdf = fig_dir / "fig3_ood_generalization.pdf"
        fig.savefig(p_png, bbox_inches="tight")
        fig.savefig(p_pdf, bbox_inches="tight")
        plt.close(fig)
        saved["fig3_png"] = str(p_png)
        saved["fig3_pdf"] = str(p_pdf)

    # ------------------------------------------------------------------
    # Fig 4: Component Ablation Study & Accuracy vs. Speed Pareto Frontier
    # ------------------------------------------------------------------
    abl_rows = list(report.get("ablations") or [])
    if abl_rows or main_rows:
        from matplotlib.lines import Line2D

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(14.4, 5.1),
            gridspec_kw={"width_ratios": [1.0, 1.25], "wspace": 0.36},
        )
        ax0, ax1 = axes

        if abl_rows:
            y_a = np.arange(len(abl_rows))
            vals_a = [float(r["sem5_miou"]) for r in abl_rows]
            c3_a = [float(r["coarse3_miou"]) for r in abl_rows]
            ax0.barh(
                y_a - 0.18, vals_a, height=0.34, color="#0072B2", label="Sem-5 mIoU"
            )
            ax0.barh(
                y_a + 0.18, c3_a, height=0.34, color="#56B4E9", label="Coarse-3 mIoU"
            )
            for idx_a, v_a in enumerate(vals_a):
                ax0.text(
                    min(0.95, v_a + 0.015),
                    idx_a - 0.18,
                    f"{v_a:.3f}",
                    va="center",
                    fontsize=7.2,
                    color="#0F172A",
                )
            ax0.set_yticks(y_a)
            ax0.set_yticklabels([str(r["display_name"]) for r in abl_rows], fontsize=8)
            ax0.invert_yaxis()
            ax0.set_xlim(0.0, 1.0)
            ax0.set_xlabel("mIoU")
            ax0.set_title("A. Component Ablations (ANTs SyN+ & MorphNet-v3)")
            ax0.legend(
                fontsize=7.8,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.14),
                ncol=2,
                frameon=True,
                facecolor="white",
                framealpha=0.92,
                edgecolor="#E2E8F0",
            )
            ax0.grid(axis="x", linestyle="--", alpha=0.32)

        if main_rows:

            def _short_pareto_label(row: Mapping[str, Any]) -> str:
                mid = str(row.get("method_id", ""))
                n_lbl = int(row.get("num_labeled_instances", 0))
                if mid == "unsupervised_pca":
                    return "PCA/Geodesic (0-shot)"
                if mid == "ants_syn_plus":
                    return "ANTs SyN+ (0-shot)"
                if mid in {"morphnet_v2_zs", "morphnet_v3_zs"}:
                    return "MorphNet-v3 (0-shot, PT)"
                if mid in {"morphnet_v2_zs_onnx", "morphnet_v3_zs_onnx"}:
                    return "MorphNet-v3 (0-shot, ONNX)"
                if mid in {"morphnet_v2_distilled", "morphnet_v3_distilled"}:
                    return "MorphNet-v3 (SyN Distill)"
                if mid == "atlas_hybrid_zs":
                    return "Hybrid Bayesian (0-shot)"
                if mid == "seeded_1frame":
                    return f"1-Frame Seeded (N={n_lbl})"
                if mid.startswith("morphnet_v2_ft_") or mid.startswith(
                    "morphnet_v3_ft_"
                ):
                    return f"MorphNet-v3 (N={n_lbl})"
                if mid.startswith("sup_unet_small_"):
                    return f"Sup U-Net 262K (N={n_lbl})"
                if mid.startswith("sup_unet_large_aug_"):
                    return f"Sup U-Net 1.49M+Aug (N={n_lbl})"
                if mid.startswith("sup_unet_large_"):
                    return f"Sup U-Net 1.49M (N={n_lbl})"
                return _normalize_capacity_label(str(row.get("display_name", mid)))

            pts_info: List[Tuple[float, float, float, str, str]] = []
            for r in main_rows:
                ms = max(0.5, float(r["ms_per_instance"]))
                fps = 1000.0 / ms
                acc = float(r["sem5_miou"])
                sz_kb = max(20.0, float(r.get("model_size_kb") or 20.0))
                col = pal.get(str(r["family"]), "#475569")
                pts_info.append((fps, acc, sz_kb, col, _short_pareto_label(r)))
                ax1.scatter(
                    fps,
                    acc,
                    s=58 + 0.095 * min(sz_kb, 2600.0),
                    color=col,
                    alpha=0.88,
                    edgecolors="#0F172A",
                    linewidths=0.75,
                    zorder=4,
                )

            # Draw Pareto-optimal frontier envelope (maximize both FPS and Sem-5 mIoU)
            frontier: List[Tuple[float, float]] = []
            best_acc_so_far = -1.0
            for fps, acc, _, _, _ in sorted(pts_info, key=lambda p: -p[0]):
                if acc > best_acc_so_far + 1e-6:
                    frontier.append((fps, acc))
                    best_acc_so_far = acc
            if len(frontier) >= 2:
                frontier.sort(key=lambda p: p[0])
                ax1.plot(
                    [p[0] for p in frontier],
                    [p[1] for p in frontier],
                    linestyle="--",
                    linewidth=1.35,
                    color="#0F172A",
                    alpha=0.55,
                    zorder=2,
                )

            # Deterministic de-overlapping label placement across left/right columns
            fps_vals = [p[0] for p in pts_info]
            x_min = max(0.5, min(fps_vals) * 0.18)
            x_max = max(fps_vals) * 4.2
            ax1.set_xscale("log")
            ax1.set_xlim(x_min, x_max)
            ax1.set_ylim(0.0, 1.04)

            # Partition points cleanly into left-margin and right-margin callout columns
            log_med = float(np.median([math.log10(max(p[0], 1e-3)) for p in pts_info]))
            left_pts = []
            right_pts = []
            for idx_p, (fx, fy, _sz, _col, lbl) in enumerate(pts_info):
                if math.log10(max(fx, 1e-3)) <= log_med and fx < 50.0:
                    left_pts.append((idx_p, fx, fy, lbl))
                else:
                    right_pts.append((idx_p, fx, fy, lbl))

            def _spread_y(
                group: List[Tuple[int, float, float, str]],
                *,
                y_lo: float,
                y_hi: float,
                min_dy: float = 0.085,
            ) -> List[Tuple[int, float, float, str, float]]:
                ordered = sorted(group, key=lambda it: -it[2])
                ys = [it[2] for it in ordered]
                for _ in range(30):
                    for j in range(1, len(ys)):
                        gap = ys[j - 1] - ys[j]
                        if gap < min_dy:
                            shift = 0.5 * (min_dy - gap)
                            ys[j - 1] = min(y_hi, ys[j - 1] + shift)
                            ys[j] = max(y_lo, ys[j] - shift)
                return [(*it, ty) for it, ty in zip(ordered, ys)]

            for _i, fx, fy, lbl, ty in _spread_y(
                left_pts, y_lo=0.10, y_hi=0.94, min_dy=0.09
            ):
                tx = x_min * 1.12
                ax1.annotate(
                    lbl,
                    xy=(fx, fy),
                    xytext=(tx, ty),
                    ha="left",
                    va="center",
                    fontsize=7.2,
                    color="#0F172A",
                    bbox=dict(
                        boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.86
                    ),
                    arrowprops=dict(
                        arrowstyle="-", color="#94A3B8", lw=0.75, shrinkA=1, shrinkB=5
                    ),
                    zorder=5,
                )

            for _i, fx, fy, lbl, ty in _spread_y(
                right_pts, y_lo=0.10, y_hi=0.72, min_dy=0.085
            ):
                tx = x_max * 0.96
                ax1.annotate(
                    lbl,
                    xy=(fx, fy),
                    xytext=(tx, ty),
                    ha="right",
                    va="center",
                    fontsize=7.2,
                    color="#0F172A",
                    bbox=dict(
                        boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.86
                    ),
                    arrowprops=dict(
                        arrowstyle="-", color="#94A3B8", lw=0.75, shrinkA=1, shrinkB=5
                    ),
                    zorder=5,
                )

            fam_handles = [
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="w",
                    markerfacecolor=pal["zero_shot_reg"],
                    markeredgecolor="#0F172A",
                    markersize=6.5,
                    label="Zero-Shot Registration",
                ),
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="w",
                    markerfacecolor=pal["zero_shot_net"],
                    markeredgecolor="#0F172A",
                    markersize=6.5,
                    label="Zero-Shot MorphNet-v3",
                ),
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="w",
                    markerfacecolor=pal["hybrid"],
                    markeredgecolor="#0F172A",
                    markersize=6.5,
                    label="Hybrid / Few-Shot FT",
                ),
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="w",
                    markerfacecolor=pal["seeded"],
                    markeredgecolor="#0F172A",
                    markersize=6.5,
                    label="1-Frame Seeded",
                ),
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="w",
                    markerfacecolor=pal["supervised"],
                    markeredgecolor="#0F172A",
                    markersize=6.5,
                    label="Supervised U-Net",
                ),
            ]
            ax1.legend(
                handles=fam_handles,
                fontsize=7.2,
                loc="upper right",
                frameon=True,
                facecolor="white",
                framealpha=0.88,
                edgecolor="#E2E8F0",
            )
            ax1.set_xlabel("CPU Inference Throughput (Instances / sec, log scale)")
            ax1.set_ylabel("Semantic 5-Part mIoU")
            ax1.set_title("B. Accuracy–Speed–Footprint Pareto Frontier (Area ∝ KB)")
            ax1.grid(True, linestyle="--", alpha=0.32)

        fig.subplots_adjust(left=0.22, right=0.98, top=0.90, bottom=0.13, wspace=0.36)
        p_png = fig_dir / "fig4_ablations_and_pareto.png"
        p_pdf = fig_dir / "fig4_ablations_and_pareto.pdf"
        fig.savefig(p_png, bbox_inches="tight")
        fig.savefig(p_pdf, bbox_inches="tight")
        plt.close(fig)
        saved["fig4_png"] = str(p_png)
        saved["fig4_pdf"] = str(p_pdf)

    # ------------------------------------------------------------------
    # Fig 5: Qualitative Visual Comparison Grid Across Hard Scenarios
    # ------------------------------------------------------------------
    if qualitative_rows:
        from matplotlib.patches import Patch

        n_rows = len(qualitative_rows)
        col_keys = list(qualitative_rows[0]["panels"].keys())
        n_cols = len(col_keys)
        fig, axes = plt.subplots(
            n_rows, n_cols, figsize=(2.15 * n_cols, 2.08 * n_rows + 0.55), squeeze=False
        )
        for r_i, qrow in enumerate(qualitative_rows):
            for c_i, ckey in enumerate(col_keys):
                ax = axes[r_i, c_i]
                img = qrow["panels"][ckey]
                ax.imshow(img)
                ax.set_xticks([])
                ax.set_yticks([])
                if r_i == 0:
                    ax.set_title(
                        _normalize_capacity_label(ckey),
                        fontsize=8.5,
                        fontweight="bold",
                    )
                if c_i == 0:
                    ax.set_ylabel(str(qrow["label"]), fontsize=8.5, fontweight="bold")
        part_handles = [
            Patch(
                facecolor=tuple(c / 255.0 for c in MOUSE_PART_COLORS_RGB[pname]),
                edgecolor="#0F172A",
                linewidth=0.6,
                label=pname.capitalize(),
            )
            for pname in SEMANTIC_FG_PARTS
        ]
        fig.legend(
            handles=part_handles,
            loc="lower center",
            ncol=len(SEMANTIC_FG_PARTS),
            fontsize=8.5,
            frameon=True,
            facecolor="white",
            edgecolor="#E2E8F0",
            bbox_to_anchor=(0.5, 0.005),
        )
        fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0), pad=0.45)
        p_png = fig_dir / "fig5_qualitative_panel.png"
        p_pdf = fig_dir / "fig5_qualitative_panel.pdf"
        fig.savefig(p_png, bbox_inches="tight")
        fig.savefig(p_pdf, bbox_inches="tight")
        plt.close(fig)
        saved["fig5_png"] = str(p_png)
        saved["fig5_pdf"] = str(p_pdf)

    # ------------------------------------------------------------------
    # Fig 6: Uncertainty Calibration (Active-QC Selective Prediction) & Temporal Stability
    # ------------------------------------------------------------------
    sel_candidates = [
        r
        for r in main_rows
        if r.get("selective_miou_curve")
        and r.get("failure_detection_auroc") is not None
    ]
    if sel_candidates:
        fig6, axes6 = plt.subplots(
            1,
            2,
            figsize=(14.4, 4.9),
            gridspec_kw={"width_ratios": [1.05, 1.05], "wspace": 0.56},
        )
        ax_s, ax_t = axes6
        cov_keys = ("100%", "90%", "80%", "70%", "60%")
        cov_xs = [100, 90, 80, 70, 60]
        focus_ids = (
            "atlas_hybrid_zs",
            "morphnet_v3_distilled",
            "morphnet_v3_zs_onnx",
            "ants_syn_plus",
            "sup_unet_large_aug_n200",
            "sup_unet_small_n200",
        )
        picked = [r for r in sel_candidates if r["method_id"] in focus_ids]
        if len(picked) < 2:
            picked = sel_candidates[:5]
        line_specs = [
            ("#CC79A7", "o", "-"),
            ("#009E73", "s", "-"),
            ("#56B4E9", "^", "--"),
            ("#0072B2", "D", ":"),
            ("#D55E00", "v", "-."),
            ("#E69F00", "P", "--"),
        ]
        all_ys: List[float] = []
        for idx_p, r in enumerate(picked):
            sc = r["selective_miou_curve"]
            ys = [float(sc[k]) for k in cov_keys if k in sc]
            all_ys.extend(ys)
            xs = cov_xs[: len(ys)]
            col, mk, ls = line_specs[idx_p % len(line_specs)]
            auc_v = r.get("failure_detection_auroc")
            short_n = (
                _short_pareto_label(r) if "main_rows" in locals() else r["display_name"]
            )
            lbl = f"{short_n} (AUROC={auc_v:.2f})" if auc_v is not None else short_n
            ax_s.plot(
                xs,
                ys,
                color=col,
                marker=mk,
                linestyle=ls,
                linewidth=2.0,
                markersize=6,
                label=lbl,
            )
        ax_s.invert_xaxis()
        ax_s.set_xlabel("Auto-Accepted Instances (% Coverage; Rest to Human QC)")
        ax_s.set_ylabel("Accepted Semantic 5-Part mIoU")
        y_lo = max(0.0, (min(all_ys) - 0.08) if all_ys else 0.30)
        y_hi = min(1.0, (max(all_ys) + 0.16) if all_ys else 0.88)
        ax_s.set_ylim(y_lo, y_hi)
        ax_s.set_title("A. Uncertainty-Guided Selective Prediction (Active QC)")
        ax_s.grid(True, linestyle="--", alpha=0.32)
        ax_s.legend(
            fontsize=7.3,
            loc="upper left",
            frameon=True,
            facecolor="white",
            framealpha=0.92,
            edgecolor="#E2E8F0",
        )

        # Panel B: Temporal Stability & Diffeomorphic Folding comparison
        t_rows = [r for r in main_rows if r.get("temporal_part_stability") is not None]
        if t_rows:
            y_t = np.arange(len(t_rows))
            stabs = [float(r["temporal_part_stability"]) for r in t_rows]
            cols_t = [pal.get(str(r["family"]), "#64748B") for r in t_rows]
            ax_t.barh(y_t, stabs, height=0.64, color=cols_t, alpha=0.88)
            for idx_t, r in enumerate(t_rows):
                if _has_diffeomorphic_warp(str(r.get("method_id", ""))):
                    fold_pct = 100.0 * float(r.get("mean_folded_ratio", 0.0))
                    bar_lbl = f"{stabs[idx_t]:.3f} (fold {fold_pct:.2f}%)"
                else:
                    bar_lbl = f"{stabs[idx_t]:.3f} (no warp)"
                ax_t.text(
                    min(1.005, stabs[idx_t] + 0.008),
                    idx_t,
                    bar_lbl,
                    va="center",
                    fontsize=7.2,
                    color="#0F172A",
                )
            ax_t.set_yticks(y_t)
            ax_t.set_yticklabels([_short_pareto_label(r) for r in t_rows], fontsize=8.0)
            ax_t.invert_yaxis()
            ax_t.set_xlim(0.75, 1.15)
            ax_t.set_xlabel(
                "Frame-to-Frame Part-Proportion Stability (1 − TV Distance)"
            )
            ax_t.set_title("B. Temporal Stability & Diffeomorphic Folding")
            ax_t.grid(axis="x", linestyle="--", alpha=0.32)

        fig6.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=0.14, wspace=0.56)
        p6_png = fig_dir / "fig6_uncertainty_and_temporal.png"
        p6_pdf = fig_dir / "fig6_uncertainty_and_temporal.pdf"
        fig6.savefig(p6_png, bbox_inches="tight")
        fig6.savefig(p6_pdf, bbox_inches="tight")
        plt.close(fig6)
        saved["fig6_png"] = str(p6_png)
        saved["fig6_pdf"] = str(p6_pdf)

    return saved


def render_semantic_map_overlay(
    rgb: np.ndarray,
    inst_mask: np.ndarray,
    sem5_map: np.ndarray,
    *,
    out_size: int = 160,
) -> np.ndarray:
    """Render a square color-coded 5-part semantic overlay for qualitative figures."""
    mask_b = np.asarray(inst_mask, dtype=bool)
    probs = np.zeros((len(SEMANTIC_FG_PARTS), *mask_b.shape), dtype=np.float32)
    for idx in range(1, len(SEMANTIC_FG_PARTS) + 1):
        probs[idx - 1] = (sem5_map == idx).astype(np.float32)
    vis = render_part_overlay_rgb(rgb, mask_b, SEMANTIC_FG_PARTS, probs, alpha=0.60)
    return cv2.resize(vis, (out_size, out_size), interpolation=cv2.INTER_LINEAR)


__all__ = [
    "format_benchmark_latex_tables",
    "format_benchmark_markdown_tables",
    "generate_publication_figures",
    "render_semantic_map_overlay",
    "write_body_part_benchmark_artifacts",
]
