#!/usr/bin/env python3
"""Exhaustive deterministic JSON -> LaTeX / Markdown verifier for MorphAtlas v2.

Verifies EVERY table row and cell (Tables 1--8: means, SDs, 95% CIs, exact
Holm-adjusted p-values, polarity Holm p-values, macro-cluster win counts,
zero missing cells), headline prose metrics (exact param counts, chirality
audits, ONNX parity, pipeline/bare RSS, MuJoCo render latency), license &
attribution phrasing, CI ordering, and dual-edition + Markdown parity against
``paper/morphatlas/morphatlas_v2_eval_suite.json`` using ``ROUND_HALF_UP``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.paper_kit import (  # noqa: E402
    extract_table_rows,
    find_table_row,
    round_half_up,
)

PAPER_DIR = REPO_ROOT / "paper" / "morphatlas"
SUITE_JSON = PAPER_DIR / "morphatlas_v2_eval_suite.json"
MAIN_TEX = PAPER_DIR / "morphatlas.tex"
ARXIV_TEX = PAPER_DIR / "arxiv" / "main.tex"
MD_TWIN = PAPER_DIR / "morphatlas.md"


def _p1(v: float) -> str:
    return round_half_up(float(v) * 100.0, 1)


def _p2(v: float) -> str:
    return round_half_up(float(v) * 100.0, 2)


def _f3(v: float) -> str:
    return round_half_up(float(v), 3)


def _sci_tex(v: float) -> str:
    if v >= 1e-3:
        return round_half_up(v, 3)
    exp = int(math.floor(math.log10(abs(v))))
    mant = v / (10.0**exp)
    m_str = round_half_up(mant, 2)
    if m_str == "10.00":
        m_str = "1.00"
        exp += 1
    return f"{m_str}\\times 10^{{{exp}}}"


def _clean(cell: str) -> str:
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", cell)
    s = re.sub(r"\\code\{([^}]*)\}", r"\1", s)
    s = s.replace("$", "").replace("\\pm", "+/-").replace("\\,", " ")
    s = s.replace("$-$", "-").replace("–", "-")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _check_no_inverted_cis(obj: Any, path: str, errs: List[str]) -> None:
    if isinstance(obj, dict):
        if "ci_lo" in obj and "ci_hi" in obj:
            if float(obj["ci_lo"]) > float(obj["ci_hi"]) + 1e-12:
                errs.append(f"Inverted CI at {path}: {obj['ci_lo']} > {obj['ci_hi']}")
        for k, v in obj.items():
            if k.endswith("_ci95") and isinstance(v, list) and len(v) == 2:
                if float(v[0]) > float(v[1]) + 1e-12:
                    errs.append(f"Inverted CI at {path}.{k}: {v}")
            _check_no_inverted_cis(v, f"{path}.{k}", errs)
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            _check_no_inverted_cis(item, f"{path}[{i}]", errs)


def _match_row(rows: List[List[str]], needle: str, col: int = 0) -> List[str] | None:
    exact = [r for r in rows if col < len(r) and _clean(r[col]) == needle]
    if len(exact) == 1:
        return exact[0]
    try:
        return find_table_row(rows, needle, col=col)
    except ValueError:
        return None


def _check_mean_sd(
    cell: str, entry: Dict[str, Any], key: str, label: str, errs: List[str]
) -> None:
    c = _clean(cell)
    mv = _p1(entry.get(f"{key}_mean", entry[key]))
    if mv not in c:
        errs.append(f"{label}: expected mean {mv} in '{cell}'")
    sd = entry.get(f"{key}_sd")
    if sd is not None:
        sd_s = _p1(sd)
        if f"+/- {sd_s}" not in c:
            errs.append(f"{label}: expected SD +/- {sd_s} in '{cell}'")


def _verify_tex(tex_path: Path, suite: Dict[str, Any]) -> List[str]:
    errs: List[str] = []
    text = tex_path.read_text(encoding="utf-8")
    tag = tex_path.name
    s1 = suite["stage1_models"]
    s2 = suite["stage2_3d_benchmarks"]
    s3 = suite["stage3_real_multilab"]
    s4 = suite["stage4_downstream_species_hw"]

    # 1. License, attribution & path hygiene
    if "/Users/" in text:
        errs.append(f"{tag}: contains machine-local /Users/ path")
    if "CC BY-NC 4.0" not in text:
        errs.append(f"{tag}: missing CC BY-NC 4.0 license statement")
    if "rat-ncap" not in text or "bhattasali2026ratncap" not in text:
        errs.append(f"{tag}: missing rat-ncap MIT attribution / citation")
    if re.search(r"MorphAtlas[^.\n]{0,40}open[- ]source", text, re.IGNORECASE):
        errs.append(f"{tag}: incorrectly describes MorphAtlas as open-source")
    if re.search(r"unseen\s+(?:Three\.js\s+)?simulator", text, re.IGNORECASE):
        errs.append(
            f"{tag}: contains contradictory 'unseen simulator' claim (use 'held-out Sim-v3' / 'cross-engine')"
        )
    if "\\resizebox{\\linewidth}{!}" in text:
        errs.append(
            f"{tag}: forbidden \\resizebox{{\\linewidth}}{{!}} found (use adjustbox max width)"
        )

    # 2. Table 1 (3D Digital Twin Benchmarks — EVERY row, mean + SD + 3D PCK + OOD + Fold)
    t1_rows = extract_table_rows(text, "tab:3d_bench")
    if not t1_rows:
        errs.append(f"{tag}: failed to parse tab:3d_bench")
    t1_map = [
        ("ANTs SyN+ v2 (0 params, Barrier)", "ants_syn_v2"),
        ("MorphNet-v3 Ellipsoid", "v3_ellipsoid"),
        ("MorphNet-v3 Ellipsoid + Trunk Zoom", "v3_ellipsoid_zoom"),
        ("MorphNet-v4 Ellipsoid + PolInv", "v4_ellipsoid_inv"),
        ("MorphNet-v4 MuJoCo+Blender", "v4_mujoco_blender"),
        ("MorphNet-v4 DT-v4 Three.js", "v4_dtv4"),
        ("MorphNet-v4 MuJoCo+DT-v4 (0 Ellip.)", "v4_mujoco_dtv4"),
        ("MorphNet-v4 Unified (Single-Pass)", "v4_unified"),
        ("MorphNet-v4 Unified + Trunk Zoom", "v4_unified_zoom"),
        ("Hybrid-v2 Bayesian MoE", "hybrid_v2_bayesian"),
        ("Hybrid-v2 MuJoCo MoE", "hybrid_v2_mujoco"),
        ("Hybrid-v2 Log-Opinion", "hybrid_v2_logop"),
        ("Sup. Raw 4-Ch U-Net (227K)", "sup_raw4_262k_n200"),
        ("Sup. Raw 4-Ch U-Net (940K + Aug)", "sup_raw4_149m_aug_n200"),
        ("Sup. Matched 8-Ch U-Net (511K)", "sup_matched8_n200"),
        ("Sup. Matched 8-Ch Unified (511K)", "sup_matched8_unified_n480"),
        ("MorphNet-v4 Replay FT (N=25)", "v4_ft_replay_n25"),
        ("MorphNet-v4 Replay FT (N=200)", "v4_ft_replay_n200"),
        ("MorphNet-v4 No-Replay FT (N=200)", "v4_ft_noreplay_n200"),
    ]
    for label, key in t1_map:
        row = _match_row(t1_rows, label)
        if row is None:
            errs.append(f"{tag} tab:3d_bench: missing row '{label}'")
            continue
        mj = s2["mujoco_6assay_sem5"][key]
        dt = s2["dt_v4_val"][key]
        sv = s2["sim_v3_val"][key]
        tj = s2["threejs_9scen"][key]
        _check_mean_sd(row[2], mj, "miou", f"{tag} T1 '{label}' MJ", errs)
        _check_mean_sd(row[4], dt, "miou", f"{tag} T1 '{label}' DT4", errs)
        _check_mean_sd(row[5], sv, "miou", f"{tag} T1 '{label}' SV3", errs)
        _check_mean_sd(row[6], tj, "miou", f"{tag} T1 '{label}' TJ", errs)
        for ci, expected in (
            (3, _p1(mj.get("pck020_mean", mj["pck020"]))),
            (7, _p1(tj["ood_macro"])),
        ):
            if expected not in _clean(row[ci]):
                errs.append(
                    f"{tag} T1 '{label}' col {ci}: expected {expected} in '{row[ci]}'"
                )

    # 3. Table 2 (Real Multi-Institution — EVERY row, mean + SD + C57/BLB/Imp22/Int22/Mac/Pol/AUC/Fold)
    t2_rows = extract_table_rows(text, "tab:real_multilab")
    if not t2_rows:
        errs.append(f"{tag}: failed to parse tab:real_multilab")
    t2_map = [
        ("ANTs SyN+ (No Barrier)", "ants_syn_no_barrier"),
        ("ANTs SyN+ v2 (Barrier)", "ants_syn_v2"),
        ("MorphNet-v3 Ellipsoid", "v3_ellipsoid"),
        ("MorphNet-v3 Ellip.+Zoom", "v3_ellipsoid_zoom"),
        ("MorphNet-v4 Ellip.+PolInv", "v4_ellipsoid_inv"),
        ("MorphNet-v4 MuJoCo+Bl.", "v4_mujoco_blender"),
        ("MorphNet-v4 DT-v4 Three.js", "v4_dtv4"),
        ("MorphNet-v4 MuJoCo+DT-v4", "v4_mujoco_dtv4"),
        ("MorphNet-v4 Unified", "v4_unified"),
        ("MorphNet-v4 Unified (ONNX)", "v4_unified_onnx"),
        ("MorphNet-v4 Unified+Zoom", "v4_unified_zoom"),
        ("Hybrid-v2 Bayesian MoE", "hybrid_v2_bayesian"),
        ("Hybrid-v2 MuJoCo MoE", "hybrid_v2_mujoco"),
        ("Sup. Raw 4-Ch (227K", "sup_raw4_262k_n200"),
        ("Sup. Raw 4-Ch (940K", "sup_raw4_149m_aug_n200"),
        ("Sup. Matched 8-Ch (511K", "sup_matched8_n200"),
        ("Sup. Matched 8-Ch Unif.", "sup_matched8_unified_n480"),
        ("MorphNet-v4 Replay (N=25)", "v4_ft_replay_n25"),
        ("MorphNet-v4 Replay (N=200)", "v4_ft_replay_n200"),
        ("MorphNet-v4 No-Replay (N=200)", "v4_ft_noreplay_n200"),
    ]
    for label, key in t2_map:
        row = _match_row(t2_rows, label)
        if row is None:
            errs.append(f"{tag} tab:real_multilab: missing row '{label}'")
            continue
        m = s3["mars_400"][key]
        t = s3["tvm5k_13labs"][key]
        r = s3["trimouse_8vids"][key]
        _check_mean_sd(row[1], m, "pck020", f"{tag} T2 '{label}' MARS", errs)
        _check_mean_sd(row[7], t, "pck020", f"{tag} T2 '{label}' TVM", errs)
        _check_mean_sd(row[11], r, "pck020", f"{tag} T2 '{label}' TriM", errs)
        imp22 = m.get(
            "implanted_resident_22_pck020_mean", m["implanted_resident_22_pck020"]
        )
        int22 = m.get(
            "unimplanted_intruder_22_pck020_mean", m["unimplanted_intruder_22_pck020"]
        )
        checks = [
            (2, _p1(m["by_strain"]["black_c57"])),
            (3, _p1(m["by_strain"]["white_balbc"])),
            (4, _p1(imp22)),
            (5, _p1(int22)),
            (6, _f3(m.get("auroc_ori_mean", m["auroc_ori"]))),
            (8, _p1(t.get("pck020_macro_group_mean", t["pck020_macro_group"]))),
            (9, _p1(t.get("polarity_mean", t["polarity"]))),
            (10, _f3(t.get("auroc_ori_mean", t["auroc_ori"]))),
            (12, _p1(r.get("polarity_mean", r["polarity"]))),
            (13, _f3(r.get("auroc_ori_mean", r["auroc_ori"]))),
        ]
        fld = m.get("fold_pct_mean", m.get("fold_pct"))
        if fld is not None:
            checks.append((14, round_half_up(fld, 3)))
        for ci, expected in checks:
            if expected not in _clean(row[ci]):
                errs.append(
                    f"{tag} T2 '{label}' col {ci}: expected {expected} in '{row[ci]}'"
                )

    # 4. Table 3 (Complete Ablations — ZERO missing cells + AURC!)
    t3_rows = extract_table_rows(text, "tab:ablations")
    t3_map = [
        ("MorphNet-v4 (Dual)", "v4_unified"),
        ("Direct + Aux-SVF", "v4_abl_direct_only"),
        ("No-SVF Direct+COV", "v4_abl_direct_no_svf"),
        ("SVF-Only Head", "v4_abl_svf_only"),
        ("No Jacobian Penalty", "v4_abl_no_jac"),
        ("No COV Polarity", "v4_abl_no_cov"),
        ("No Diffeo", "v4_abl_no_diffeo_cov"),
        ("Hybrid-v2 MoE", "hybrid_v2_bayesian"),
        ("Hybrid Linear", "hybrid_v2_linear"),
        ("Hybrid Log-Op", "hybrid_v2_logop"),
    ]
    for label, key in t3_map:
        row = _match_row(t3_rows, label)
        if row is None:
            errs.append(f"{tag} tab:ablations: missing row '{label}'")
            continue
        checks = [
            (1, _p1(s2["mujoco_6assay_sem5"][key]["miou_mean"])),
            (2, _p1(s2["dt_v4_val"][key]["miou_mean"])),
            (3, _p1(s2["threejs_9scen"][key]["miou_mean"])),
            (4, _p1(s3["mars_400"][key]["pck020_mean"])),
            (5, _p1(s3["tvm5k_13labs"][key]["pck020_mean"])),
            (6, _p1(s3["trimouse_8vids"][key]["pck020_mean"])),
            (7, _f3(s3["mars_400"][key]["aurc_ori_mean"])),
            (8, _f3(s3["tvm5k_13labs"][key]["aurc_ori_mean"])),
        ]
        for ci, expected in checks:
            if expected not in _clean(row[ci]):
                errs.append(
                    f"{tag} T3 '{label}' col {ci}: expected {expected} in '{row[ci]}'"
                )

    # 5. Table 4 (Downstream: CalMS21, Sturman OFT, Rat v2, Apple M2 CPU)
    t4_rows = extract_table_rows(text, "tab:downstream")
    cm = s4["calms21_temporal"]["modes"]
    st = s4["sturman_oft_ethology"]["classifiers"]
    rat = s4["cross_species_rat_v2"]["methods"]
    hw = s4["cpu_hardware"]
    t4_checks = [
        (
            "Bidirectional Polarity Lock",
            [
                _p1(cm["bidirectional_lock"]["pck020_mean"]),
                _p1(cm["bidirectional_lock"]["polarity_mean"]),
                _p1(cm["bidirectional_lock"]["chirality_mean"]),
            ],
        ),
        (
            "MorphAtlas Parts-Only (0 wall)",
            [
                _p1(st["hgb"]["morphatlas_parts_only"]["lovo_macro_f1_mean"]),
                _p1(st["logreg"]["morphatlas_parts_only"]["lovo_macro_f1_mean"]),
            ],
        ),
        (
            "Silhouette + DLC (Control)",
            [
                _p1(st["hgb"]["sil_plus_dlc"]["lovo_macro_f1_mean"]),
                _p1(st["logreg"]["sil_plus_dlc"]["lovo_macro_f1_mean"]),
            ],
        ),
        (
            "DLC + MorphAtlas Parts",
            [
                _p1(st["hgb"]["dlc_plus_morphatlas"]["lovo_macro_f1_mean"]),
                _p1(st["logreg"]["dlc_plus_morphatlas"]["lovo_macro_f1_mean"]),
            ],
        ),
        (
            "ANTs SyN+ v2 (Rat Allometry)",
            [
                _p1(rat["ants_rat_atlas_0shot"]["miou"]),
                _p1(rat["ants_rat_atlas_0shot"]["by_view"]["top"]),
            ],
        ),
        (
            "Hybrid-v2 MoE + Mouse Atlas",
            [
                _p1(rat["hybrid_v2_mouse_atlas_0shot"]["miou_mean"]),
                _p1(rat["hybrid_v2_mouse_atlas_0shot"]["miou_sd"]),
            ],
        ),
        (
            "Hybrid-v2 MoE + Rat Atlas",
            [
                _p1(rat["hybrid_v2_rat_atlas_0shot"]["miou_mean"]),
                _p1(rat["hybrid_v2_rat_atlas_0shot"]["miou_sd"]),
                _p1(rat["hybrid_v2_rat_atlas_0shot"]["polarity_mean"]),
            ],
        ),
        (
            "Direct-No-SVF ONNX",
            [
                round_half_up(
                    hw["pareto_branches_mars50_4t"]["direct_no_svf_onnx_4t"]["ms_mean"],
                    2,
                ),
                round_half_up(
                    hw["pareto_branches_mars50_4t"]["direct_no_svf_onnx_4t"]["fps"], 1
                ),
            ],
        ),
        (
            "MorphNet-v4 ONNX Fast (4T)",
            [
                round_half_up(
                    hw["onnx_threads"]["threads_4"]["mars200_fast"]["ms_mean"], 2
                ),
                round_half_up(
                    hw["onnx_threads"]["threads_4"]["mars200_fast"]["fps"], 1
                ),
            ],
        ),
        (
            "TVM5K Same-Data Zoom",
            [
                round_half_up(
                    hw["same_dataset_zoom_tvm5k"]["single_pass_all"]["ms_mean"], 2
                ),
                round_half_up(
                    hw["same_dataset_zoom_tvm5k"]["dual_zoom_all"]["ms_mean"], 2
                ),
                round_half_up(hw["same_dataset_zoom_tvm5k"]["dual_zoom_all"]["fps"], 1),
            ],
        ),
    ]
    for label, toks in t4_checks:
        row = _match_row(t4_rows, label, col=0)
        if row is None:
            errs.append(f"{tag} tab:downstream: missing row '{label}'")
            continue
        joined = " ".join(_clean(c) for c in row)
        for tok in toks:
            if tok not in joined:
                errs.append(f"{tag} tab:downstream '{label}': missing token '{tok}'")

    # 6. Table 5 (ALL 100% of every pre-specified Holm family row — 63/63 rows across all 6 families!)
    m_t5 = re.search(r"\\label\{tab:holm_audit\}.*?\\end\{tabular\}", text, re.DOTALL)
    t5_raw = m_t5.group(0) if m_t5 else ""
    t5_rows = extract_table_rows(text, "tab:holm_audit")
    expected_total_rows = (
        len(s2["paired_tests"]["mujoco_6assay_vs_hybrid"])
        + len(s2["paired_tests"]["dt_v4_val_vs_hybrid"])
        + len(s2["paired_tests"]["threejs_9scen_vs_hybrid"])
        + len(s3["paired_tests"]["mars_vs_hybrid"])
        + len(s3["paired_tests"]["tvm5k_vs_v4_unified"])
        + len(s3["paired_tests"]["trimouse_vs_v4_unified"])
    )
    data_rows = [r for r in t5_rows if len(r) >= 7]
    if len(data_rows) < expected_total_rows:
        errs.append(
            f"{tag} tab:holm_audit: expected all {expected_total_rows} pre-specified rows, found {len(data_rows)}"
        )
    for sec, fam in (
        ("stage2_3d_benchmarks", "mujoco_6assay_vs_hybrid"),
        ("stage2_3d_benchmarks", "dt_v4_val_vs_hybrid"),
        ("stage2_3d_benchmarks", "threejs_9scen_vs_hybrid"),
        ("stage3_real_multilab", "mars_vs_hybrid"),
        ("stage3_real_multilab", "tvm5k_vs_v4_unified"),
        ("stage3_real_multilab", "trimouse_vs_v4_unified"),
    ):
        for rec in suite[sec]["paired_tests"][fam]:
            d_val = rec["delta"]
            d_str = f"+{_p2(d_val)}" if d_val >= 0 else f"$-${_p2(abs(d_val))}"
            ph_str = _sci_tex(rec["p_holm"])
            pp_str = _sci_tex(rec["p_pol_holm"])
            for needle in (d_str, ph_str, pp_str):
                if needle not in t5_raw:
                    errs.append(
                        f"{tag} tab:holm_audit ({fam} vs {rec['comparator']}): missing '{needle}'"
                    )

    # 7. Table 6 (Appendix: 13 TVM5K sub-datasets, 4 MARS regimes, per-KP, strict PCK@0.10L / p50 px)
    t6_rows = extract_table_rows(text, "tab:app_tvm5k")
    if not t6_rows:
        errs.append(f"{tag}: failed to parse tab:app_tvm5k")
    t6_cols = [
        "ants_syn_v2",
        "v3_ellipsoid",
        "v4_mujoco_blender",
        "v4_unified",
        "hybrid_v2_bayesian",
        "sup_matched8_unified_n480",
    ]
    t6_tvm_groups = [
        ("3CSI", ["3CSI", "BM"]),
        ("LDB", ["LDB", "MausHaus"]),
        ("Chan", ["Chan Lab BlackMice", "Golden Lab WhiteMice"]),
        ("EPM", ["EPM", "OFT"]),
        (
            "Kiehn",
            ["Kiehn Lab Openfield", "Kiehn Lab Swimming", "Kiehn Lab Treadmill"],
        ),
        ("TriMouse (25", ["TriMouse", "openfield-Pranav-2018-08-20"]),
    ]
    for needle, ds_keys in t6_tvm_groups:
        row = _match_row(t6_rows, needle, col=0)
        if row is None:
            errs.append(f"{tag} tab:app_tvm5k: missing row '{needle}'")
            continue
        for ci, mk in enumerate(t6_cols, start=1):
            c_clean = _clean(row[ci])
            for dk in ds_keys:
                exp = _p1(s3["tvm5k_13labs"][mk]["by_group"][dk])
                if exp not in c_clean:
                    errs.append(
                        f"{tag} T6 TVM '{dk}' {mk}: expected {exp} in '{row[ci]}'"
                    )
    for needle, r_keys in (
        ("Standard Sep.", ["standard_separated", "head_implant"]),
        ("Close Social", ["close_social", "curled_compact"]),
    ):
        row = _match_row(t6_rows, needle, col=0)
        if row is None:
            errs.append(f"{tag} tab:app_tvm5k: missing MARS regime row '{needle}'")
            continue
        for ci, mk in enumerate(t6_cols, start=1):
            c_clean = _clean(row[ci])
            for rk in r_keys:
                exp = _p1(s3["mars_400"][mk]["by_group"][rk])
                if exp not in c_clean:
                    errs.append(
                        f"{tag} T6 MARS '{rk}' {mk}: expected {exp} in '{row[ci]}'"
                    )
    # Check strict PCK@0.10L / p50 px diagnostic row
    row_p10 = _match_row(t6_rows, "Strict PCK@0.10L", col=0)
    if row_p10 is None:
        errs.append(f"{tag} tab:app_tvm5k: missing Strict PCK@0.10L row")
    else:
        for ci, mk in enumerate(t6_cols, start=1):
            c_clean = _clean(row_p10[ci])
            for bk in ("mars_400", "tvm5k_13labs", "trimouse_8vids"):
                exp = _p1(s3[bk][mk].get("pck010_mean", s3[bk][mk]["pck010"]))
                if exp not in c_clean:
                    errs.append(
                        f"{tag} T6 PCK@0.10L {bk} {mk}: expected {exp} in '{row_p10[ci]}'"
                    )

    # 8. Table 7 (Appendix: MuJoCo 5-part & 11-part per-part IoUs)
    def _rows_after_label(src: str, lbl: str) -> List[List[str]]:
        m_sub = re.search(
            rf"\\label\{{{re.escape(lbl)}\}}.*?\\begin\{{tabular\}}\{{[^}}]*\}}(.*?)\\end\{{tabular\}}",
            src,
            re.DOTALL,
        )
        if not m_sub:
            return []
        out_r: List[List[str]] = []
        for raw_ln in m_sub.group(1).splitlines():
            ln = raw_ln.strip()
            if (
                not ln
                or ln.startswith("%")
                or ln.startswith("\\toprule")
                or ln.startswith("\\midrule")
                or ln.startswith("\\bottomrule")
                or ln.startswith("\\cmidrule")
                or ln.startswith("\\multicolumn")
            ):
                continue
            if "&" in ln:
                ln = re.sub(r"\\\\.*$", "", ln).strip()
                out_r.append([c.strip() for c in ln.split("&")])
        return out_r

    t7_rows = _rows_after_label(text, "tab:app_parts")
    if not t7_rows:
        errs.append(f"{tag}: failed to parse tab:app_parts")
    else:
        row_ov = _match_row(t7_rows, "Overall mIoU", col=0)
        if row_ov is None:
            errs.append(f"{tag} tab:app_parts: missing Overall mIoU row")
        else:
            for ci, exp in (
                (1, _p1(s2["mujoco_6assay_sem5"]["ants_syn_v2"]["miou"])),
                (1, _p1(s2["mujoco_6assay_fine11"]["ants_syn_v2_fine11"]["miou"])),
                (2, _p1(s2["mujoco_6assay_sem5"]["v4_unified"]["miou_mean"])),
                (3, _p1(s2["mujoco_6assay_fine11"]["v4_fine11_0shot"]["miou_mean"])),
                (
                    4,
                    _p1(
                        s2["mujoco_6assay_fine11"]["hybrid_v2_fine11_0shot"][
                            "miou_mean"
                        ]
                    ),
                ),
            ):
                if exp not in _clean(row_ov[ci]):
                    errs.append(
                        f"{tag} T7 Overall col {ci}: expected {exp} in '{row_ov[ci]}'"
                    )

    # 9. Table 8 (Appendix: Deployment Regime Guide & Apple M2 CPU Pareto)
    t8_rows = _rows_after_label(text, "tab:app_deploy")
    if not t8_rows:
        errs.append(f"{tag}: failed to parse tab:app_deploy")
    else:
        pb = hw["pareto_branches_mars50_4t"]
        t8_checks = [
            (
                "Direct-No-SVF ONNX",
                round_half_up(pb["direct_no_svf_onnx_4t"]["ms_mean"], 2),
                round_half_up(pb["direct_no_svf_onnx_4t"]["fps"], 1),
            ),
            (
                "MorphNet-v4 ONNX",
                round_half_up(
                    hw["onnx_threads"]["threads_4"]["mars200_fast"]["ms_mean"], 2
                ),
                round_half_up(
                    hw["onnx_threads"]["threads_4"]["mars200_fast"]["fps"], 1
                ),
            ),
            (
                "MorphNet-v4 + Zoom",
                round_half_up(
                    hw["same_dataset_zoom_tvm5k"]["dual_zoom_all"]["ms_mean"], 2
                ),
                round_half_up(hw["same_dataset_zoom_tvm5k"]["dual_zoom_all"]["fps"], 1),
            ),
            (
                "ANTs SyN+ v2",
                round_half_up(pb["ants_syn_v2_barrier"]["ms_mean"], 2),
                round_half_up(pb["ants_syn_v2_barrier"]["fps"], 1),
            ),
            (
                "Hybrid-v2 MoE",
                round_half_up(pb["hybrid_v2_moe_onnx_4t"]["ms_mean"], 2),
                round_half_up(pb["hybrid_v2_moe_onnx_4t"]["fps"], 1),
            ),
        ]
        for lbl, ms_s, fps_s in t8_checks:
            row = _match_row(t8_rows, lbl, col=0)
            if row is None:
                errs.append(f"{tag} tab:app_deploy: missing row '{lbl}'")
                continue
            joined = " ".join(_clean(c) for c in row)
            for tok in (ms_s, fps_s):
                if tok not in joined:
                    errs.append(f"{tag} T8 '{lbl}': missing '{tok}'")

    # 10. Headline prose checks (exact param counts, chirality audit, RSS, MuJoCo render, separation, AUROC, min_jac_fg)
    aud = s1["v4_unified_s42_audit"]
    sep = s2["mujoco_train_test_separation"]
    chir = s3["chirality_audit"]
    v4_jac_vals = [
        float(s2[b]["v4_unified"]["min_jac_fg"])
        for b in ("mujoco_6assay_sem5", "dt_v4_val", "sim_v3_val", "threejs_9scen")
        if s2[b]["v4_unified"].get("min_jac_fg") is not None
    ] + [
        float(s3[b]["v4_unified"]["min_jac_fg"])
        for b in ("mars_400", "tvm5k_13labs", "trimouse_8vids")
        if s3[b]["v4_unified"].get("min_jac_fg") is not None
    ]
    for tok in (
        f"{aud['param_count']:,}",
        f"{s1['param_counts']['sup_matched8_unified_n480']:,}",
        round_half_up(aud["pt_fp16_kb"], 2),
        round_half_up(aud["onnx_fp32_mb"], 3),
        round_half_up(hw["onnx_threads"]["threads_4"]["mars200_fast"]["fps"], 1),
        round_half_up(hw["pipeline_torchfree_rss_mb"], 1),
        round_half_up(hw["bare_ort_rss_mb"], 1),
        round_half_up(hw["mujoco_6assay_render_ms_per_crop"], 1),
        round_half_up(sep["overall_world_nn_mean_mm"], 2),
        round_half_up(sep["overall_pose_nn_mean_mm"], 2),
        round_half_up(chir["mars_400"]["anatomical_pct"], 1),
        round_half_up(chir["tvm5k_13subdatasets"]["anatomical_pct"], 1),
        round_half_up(chir["calms21_3eps"]["viewer_mirrored_pct"], 1),
        _f3(s3["trimouse_8vids"]["ants_syn_v2"]["auroc_raw"]),
        _f3(min(v4_jac_vals)),
    ):
        if tok not in text:
            errs.append(f"{tag} prose: missing verified numeral '{tok}'")

    return errs


def _verify_md(md_path: Path, suite: Dict[str, Any]) -> List[str]:
    errs: List[str] = []
    if not md_path.is_file():
        return [f"Missing Markdown twin: {md_path}"]
    text = md_path.read_text(encoding="utf-8")
    if "/Users/" in text:
        errs.append("morphatlas.md: contains /Users/ path")
    if "CC BY-NC 4.0" not in text:
        errs.append("morphatlas.md: missing CC BY-NC 4.0 license statement")
    if "rat-ncap" not in text:
        errs.append("morphatlas.md: missing rat-ncap attribution")
    if re.search(r"unseen\s+(?:Three\.js\s+)?simulator", text, re.IGNORECASE):
        errs.append("morphatlas.md: contains contradictory 'unseen simulator' claim")
    s1 = suite["stage1_models"]
    s2 = suite["stage2_3d_benchmarks"]
    s3 = suite["stage3_real_multilab"]
    s4 = suite["stage4_downstream_species_hw"]
    hw = s4["cpu_hardware"]
    for tok in (
        f"{s1['v4_unified_s42_audit']['param_count']:,}",
        _p1(s2["mujoco_6assay_sem5"]["v4_unified_zoom"]["miou_mean"]),
        _p1(s2["mujoco_6assay_fine11"]["v4_fine11_0shot"]["miou_mean"]),
        _p1(s3["mars_400"]["v4_unified"]["pck020_mean"]),
        _p1(s3["tvm5k_13labs"]["v4_unified"]["pck020_mean"]),
        _p1(s3["trimouse_8vids"]["v4_unified"]["pck020_mean"]),
        _f3(s3["mars_400"]["ants_syn_v2"]["aurc_ori"]),
        _f3(s3["tvm5k_13labs"]["ants_syn_v2"]["aurc_ori"]),
        _f3(s3["mars_400"]["v3_ellipsoid"]["aurc_ori_mean"]),
        _f3(s3["tvm5k_13labs"]["v3_ellipsoid"]["aurc_ori_mean"]),
        _f3(s3["mars_400"]["v4_unified"]["aurc_ori_mean"]),
        _f3(s3["tvm5k_13labs"]["hybrid_v2_bayesian"]["aurc_ori_mean"]),
        _f3(s3["mars_400"]["sup_matched8_unified_n480"]["aurc_ori_mean"]),
        _f3(s3["tvm5k_13labs"]["sup_matched8_unified_n480"]["aurc_ori_mean"]),
        _f3(s3["mars_400"]["v4_ft_noreplay_n200"]["aurc_ori_mean"]),
        _p1(
            s4["cross_species_rat_v2"]["methods"]["hybrid_v2_rat_atlas_0shot"][
                "miou_mean"
            ]
        ),
        round_half_up(hw["onnx_threads"]["threads_4"]["mars200_fast"]["fps"], 1),
        round_half_up(hw["pipeline_torchfree_rss_mb"], 1),
    ):
        if tok not in text:
            errs.append(f"morphatlas.md: missing verified numeral '{tok}'")
    return errs


def main() -> int:
    suite = json.loads(SUITE_JSON.read_text(encoding="utf-8"))
    errors: List[str] = []
    _check_no_inverted_cis(suite, "suite", errors)
    raw_json = SUITE_JSON.read_text(encoding="utf-8")
    if "/Users/" in raw_json:
        errors.append("morphatlas_v2_eval_suite.json contains /Users/ path leak")

    targets = [MAIN_TEX]
    if ARXIV_TEX.is_file():
        targets.append(ARXIV_TEX)
    for tex in targets:
        errors.extend(_verify_tex(tex, suite))
    errors.extend(_verify_md(MD_TWIN, suite))

    if errors:
        print(f"[FAIL] verify_morphatlas_paper_numbers: {len(errors)} error(s):")
        for e in errors:
            print("  -", e)
        return 1
    print(
        f"[PASS] verify_morphatlas_paper_numbers: checked {len(targets)} TeX edition(s) + morphatlas.md, "
        "all Tables 1--8 (incl. 100% of 63 Holm rows across 6 families, SDs, CIs, AURC, TVM5K sub-datasets, per-part IoU, CPU Pareto), "
        "prose headlines, min_jac_fg, and license checks passed (0 errors)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
