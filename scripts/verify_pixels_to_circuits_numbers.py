#!/usr/bin/env python3
"""Deterministic JSON -> LaTeX / arXiv / Markdown number verifier for pixels_to_circuits.

Performs strict column-indexed verification of every table cell across Tables 1-7
(including Table 6 causal perturbations, all 95% CIs, Holm-Bonferroni p-values,
roll/pitch/blind ID, MB cluster mean +/- SD, spikes/IQR) plus prose derived ratios,
Wilson/bootstrap CIs, and governance invariants in:
  - paper/pixels_to_circuits/pixels_to_circuits.tex
  - paper/pixels_to_circuits/arxiv/main.tex
  - paper/pixels_to_circuits/pixels_to_circuits.md
  - paper/pixels_to_circuits/arxiv/ARXIV_SUBMISSION.md
against paper/pixels_to_circuits/benchmark_results.json under single-pass ROUND_HALF_UP.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any, List, Mapping

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from paper_kit import extract_table_rows, find_table_row, round_half_up  # noqa: E402

PAPER_DIR = ROOT / "paper" / "pixels_to_circuits"
JSON_PATH = PAPER_DIR / "benchmark_results.json"
TEX_PRIMARY = PAPER_DIR / "pixels_to_circuits.tex"
TEX_ARXIV = PAPER_DIR / "arxiv" / "main.tex"
MD_COMPANION = PAPER_DIR / "pixels_to_circuits.md"
ARXIV_README = PAPER_DIR / "arxiv" / "ARXIV_SUBMISSION.md"


def _find_row(rows: List[List[str]], tokens: List[str]) -> List[str] | None:
    if len(tokens) == 1:
        return find_table_row(rows, tokens[0], col=0)
    for r in rows:
        if len(r) >= len(tokens) and all(tok in r[i] for i, tok in enumerate(tokens)):
            return r
    return None


def _r(val: float, decimals: int = 2) -> str:
    return round_half_up(float(val), decimals)


def _sci_tex(val: float, decimals: int = 2, *, cell: bool = False) -> str:
    """Format a small positive float as TeX scientific notation (or stripped cell format)."""
    v = float(val)
    if v <= 0.0:
        return "0"
    exp = int(math.floor(math.log10(abs(v))))
    mant = v / (10.0**exp)
    m_str = round_half_up(mant, decimals)
    if float(m_str) >= 10.0:
        exp += 1
        m_str = round_half_up(mant / 10.0, decimals)
    sep = "x " if cell else r"\times "
    return rf"{m_str}{sep}10^{{{exp}}}"


def _check_contains(
    text: str, label: str, needle: str, failures: List[str], doc_name: str
) -> None:
    if needle not in text:
        failures.append(f"[{doc_name}] Missing {label}: expected {needle!r}")


def _check_col(
    row: List[str],
    col: int,
    expected: str,
    label: str,
    failures: List[str],
    doc_name: str,
    *,
    exact: bool = False,
) -> None:
    if col >= len(row):
        failures.append(
            f"[{doc_name}] {label}: column {col} out of range (len={len(row)}) in {row!r}"
        )
        return
    cell_val = row[col].strip()
    ok = (cell_val == expected) if exact else (expected in cell_val)
    if not ok:
        failures.append(
            f"[{doc_name}] {label} (col {col}): expected {expected!r}, got {cell_val!r}"
        )


def _verify_tex(tex_path: Path, bundle: Mapping[str, Any], failures: List[str]) -> None:
    doc = tex_path.relative_to(ROOT).as_posix()
    text = tex_path.read_text(encoding="utf-8")
    e1 = bundle["exp1_multiview_lifting"]
    e2 = bundle["exp2_rat_ncap"]
    e3 = bundle["exp3_real2sim_inversion"]
    e4 = bundle["exp4_drosophila_connectome"]
    h1 = e1["holm_bonferroni_p"]
    h3 = e3["holm_bonferroni_p"]
    h4 = e4["holm_bonferroni_p"]

    # ------------------------------------------------------------------
    # Table 1: Multi-view 3D lifting sweep (strict 13-column index check)
    # cols: 0=Cam, 1=sig, 2=DLT, 3=LM, 4=Tmp, 5=SG, 6=1-Euro, 7=Spatial,
    #       8=Rig.+Tmp [CI], 9=All-Edges, 10=R12 Tmp, 11=R12 Rig, 12=Bone CV
    # ------------------------------------------------------------------
    t1_rows = extract_table_rows(text, "tab:exp1_sweep")
    if not t1_rows:
        failures.append(f"[{doc}] Could not extract rows from tab:exp1_sweep")
    else:
        for n_c, sig in ((2, 4.0), (3, 4.0), (4, 0.0), (4, 2.0), (4, 4.0), (4, 8.0)):
            src = next(
                r
                for r in e1["multiview_sweep"]
                if r["n_cams"] == n_c and r["sigma_px"] == sig
            )
            row = _find_row(t1_rows, [str(n_c), str(int(sig))])
            if row is None:
                failures.append(f"[{doc}] tab:exp1_sweep missing row ({n_c}, {sig})")
                continue
            ci_lo = _r(src["mpjpe_rigid_ci95"][0])
            ci_hi = _r(src["mpjpe_rigid_ci95"][1])
            tag = f"tab:exp1_sweep ({n_c}c,{int(sig)}px)"
            for col, lbl, exp, exact in (
                (2, "DLT", _r(src["mpjpe_dlt_mm"]), True),
                (3, "LM", _r(src["mpjpe_gn_mm"]), True),
                (4, "Tmp", _r(src["mpjpe_temp_only_mm"]), True),
                (5, "SG", _r(src["mpjpe_savgol_mm"]), True),
                (6, "1-Euro", _r(src["mpjpe_one_euro_mm"]), True),
                (7, "Spatial", _r(src["mpjpe_rigid_spatial_mm"]), True),
                (
                    8,
                    "Rig.+Tmp [CI]",
                    f"{_r(src['mpjpe_rigid_mm'])} [{ci_lo}, {ci_hi}]",
                    True,
                ),
                (9, "All-Edges", _r(src["mpjpe_all_edges_mm"]), True),
                (10, "R12 Tmp", _r(src["rigid12_temp_only_mm"]), True),
                (11, "R12 Rig", _r(src["rigid12_rigid_pbd_mm"]), True),
                (12, "CV before", _r(src["bone_cv_before_pct"]), False),
                (12, "CV after", _r(src["bone_cv_after_pct"]), False),
            ):
                _check_col(row, col, exp, f"{tag} {lbl}", failures, doc, exact=exact)

    # ------------------------------------------------------------------
    # Table 2: Outliers, 30% dropout, physical depth (column-indexed)
    # ------------------------------------------------------------------
    t2_rows = extract_table_rows(text, "tab:exp1_stress")
    if not t2_rows:
        failures.append(f"[{doc}] Could not extract rows from tab:exp1_stress")
    else:
        for sc_key, match_tok, holm_k in (
            ("severe_1of3_65px", "1-of-3", "exp1_out_severe_1of3_65px_vs_dlt"),
            ("severe_1of4_65px", "1-of-4 (65", "exp1_out_severe_1of4_65px_vs_dlt"),
            (
                "moderate_1of4_25px",
                "Moderate 1-of-4",
                "exp1_out_moderate_1of4_25px_vs_dlt",
            ),
            ("dual_2of4_55px", "Dual 2-of-4", "exp1_out_dual_2of4_55px_vs_dlt"),
        ):
            src = next(r for r in e1["outlier_stress"] if r["scenario"] == sc_key)
            row = _find_row(t2_rows, [match_tok])
            if row is None:
                failures.append(f"[{doc}] tab:exp1_stress missing row {match_tok!r}")
                continue
            ci_lo = _r(src["mpjpe_consensus_rigid_ci95"][0])
            ci_hi = _r(src["mpjpe_consensus_rigid_ci95"][1])
            tag = f"tab:exp1_stress {sc_key}"
            for col, lbl, exp, exact in (
                (1, "DLT", _r(src["mpjpe_dlt_mm"]), True),
                (2, "Huber", _r(src["mpjpe_huber_only_mm"]), True),
                (3, "LOO", _r(src["mpjpe_loo_mm"]), True),
                (4, "MSAC", _r(src["mpjpe_consensus_mm"]), True),
                (5, "+Tmp", _r(src["mpjpe_consensus_temp_mm"]), True),
                (
                    6,
                    "MSAC+PBD [CI]",
                    f"{_r(src['mpjpe_consensus_rigid_mm'])} [{ci_lo}, {ci_hi}]",
                    True,
                ),
                (7, "p_Holm", _sci_tex(h1[holm_k], cell=True), True),
            ):
                _check_col(row, col, exp, f"{tag} {lbl}", failures, doc, exact=exact)

        for n_c, tok, holm_k in (
            (3, "3-Camera", "exp1_occ_3cam_pbd_vs_imp"),
            (4, "4-Camera", "exp1_occ_4cam_pbd_vs_imp"),
        ):
            src = next(r for r in e1["occlusion_dropout"] if r["n_cams"] == n_c)
            row = _find_row(t2_rows, [tok])
            if row is None:
                failures.append(f"[{doc}] tab:exp1_stress missing dropout row {tok!r}")
                continue
            ci_lo = _r(src["mpjpe_imputed_rigid_ci95"][0])
            ci_hi = _r(src["mpjpe_imputed_rigid_ci95"][1])
            tag = f"tab:exp1_stress {tok}"
            for col, lbl, exp, exact in (
                (1, "comp_bef", f"{_r(src['completeness_before_pct'], 1)}%", True),
                (
                    2,
                    "comp_aft",
                    f"{_r(src['completeness_after_imputation_pct'], 1)}%",
                    True,
                ),
                (3, "obs_lm", _r(src["mpjpe_observed_gn_mm"]), True),
                (4, "obs_pbd", _r(src["mpjpe_observed_rigid_mm"]), True),
                (5, "imp_lin", _r(src["mpjpe_imputed_linear_mm"]), True),
                (
                    6,
                    "imp_rig [CI]",
                    f"{_r(src['mpjpe_imputed_rigid_mm'])} [{ci_lo}, {ci_hi}]",
                    True,
                ),
                (7, "p_Holm", _sci_tex(h1[holm_k], cell=True), True),
            ):
                _check_col(row, col, exp, f"{tag} {lbl}", failures, doc, exact=exact)

        for d_key, tok, holm_k in (
            (
                "clean_physical",
                "Clean Physical",
                "exp1_depth_clean_physical_med_vs_near",
            ),
            (
                "noisy_2mm_spiked_8pct",
                "8% Depth Spikes",
                "exp1_depth_noisy_2mm_spiked_8pct_med_vs_near",
            ),
        ):
            src = e1["depth_sampling_ablation"][d_key]
            row = _find_row(t2_rows, [tok])
            if row is None:
                failures.append(f"[{doc}] tab:exp1_stress missing depth row {tok!r}")
                continue
            ci_lo = _r(src["median_patch_ci95"][0])
            ci_hi = _r(src["median_patch_ci95"][1])
            tag = f"tab:exp1_stress {d_key}"
            for col, lbl, exp, exact in (
                (1, "clip", "0.0%", True),
                (2, "nearest", _r(src["nearest_mpjpe_mm"], 2), True),
                (3, "bilinear", _r(src["bilinear_mpjpe_mm"], 2), True),
                (4, "median", _r(src["median_patch_mpjpe_mm"], 2), True),
                (5, "CI", f"[{ci_lo}, {ci_hi}]", False),
                (6, "p_Holm", _sci_tex(h1[holm_k], cell=True), True),
            ):
                _check_col(row, col, exp, f"{tag} {lbl}", failures, doc, exact=exact)

    # ------------------------------------------------------------------
    # Table 3: Matched-speed coupled MuJoCo actuators (strict 6-col check)
    # ------------------------------------------------------------------
    t3_rows = extract_table_rows(text, "tab:exp2_actuators")
    for iface, tok in (
        ("flexor_extensor", "KKT Muscle"),
        ("position_stiffness", "Position+Stiffness"),
        ("position", "Fixed Position"),
        ("torque", "Stiff Torque"),
    ):
        src = next(
            r for r in e2["coupled_mujoco_interfaces"] if r["interface"] == iface
        )
        row = _find_row(t3_rows, [tok])
        if row is None:
            failures.append(f"[{doc}] tab:exp2_actuators missing {tok!r}")
            continue
        ci_lo = _r(src["cost_of_transport_ci95"][0], 2)
        ci_hi = _r(src["cost_of_transport_ci95"][1], 2)
        tag = f"tab:exp2_actuators {iface}"
        for col, lbl, exp in (
            (1, "v", _r(src["mean_speed_mps"], 3)),
            (2, "grf", _r(src["mean_grf_pct_mg"], 1)),
            (3, "absW", _r(src["mean_abs_power_w"], 2)),
            (4, "rmsT", _r(src["rms_torque_nm"] * 1e3, 1)),
            (5, "CoT [CI]", f"{_r(src['cost_of_transport'], 2)} [{ci_lo}, {ci_hi}]"),
        ):
            _check_col(row, col, exp, f"{tag} {lbl}", failures, doc, exact=True)

    # ------------------------------------------------------------------
    # Table 4: Blind spinal ID & 30-trial IK/KKT sweep (strict 6-col check)
    # ------------------------------------------------------------------
    t4_rows = extract_table_rows(text, "tab:exp3_sweep")
    for r6, ik in zip(e3["noise_sweep_6class"], e3["ik_kkt_noise_sweep"]):
        sig_s = _r(r6["sigma_mm"], 0)
        row = _find_row(t4_rows, [sig_s, _r(r6["accuracy_pct"], 1)])
        if row is None:
            failures.append(f"[{doc}] tab:exp3_sweep missing sigma={sig_s}")
            continue
        w_lo = _r(r6["wilson_ci95_pct"][0], 1)
        w_hi = _r(r6["wilson_ci95_pct"][1], 1)
        tag = f"tab:exp3_sweep sig={sig_s}"
        for col, lbl, exp in (
            (0, "sigma", sig_s),
            (1, "acc [CI]", f"{_r(r6['accuracy_pct'], 1)} [{w_lo}, {w_hi}]"),
            (2, "walk", f"{_r(r6['per_class_recall_pct']['intact_walk'], 1)}%"),
            (3, "ik", _r(ik["mean_ik_rmse_mm"], 2)),
            (4, "kkt", _r(ik["kkt_torque_residual_rmse_nm"] * 1e3, 1)),
            (5, "infeas", _r(ik["kkt_infeasible_pct"], 1)),
        ):
            _check_col(row, col, exp, f"{tag} {lbl}", failures, doc, exact=True)

    # ------------------------------------------------------------------
    # Table 5: Unsupported MuJoCo audits (strict 12-col check)
    # cols: 0=Species, 1=Scale, 2=Roll/Pitch, 3=r, 4=RMSE, 5=Ratio, 6=InvErr,
    #       7..11 = 5 blind ID conditions
    # ------------------------------------------------------------------
    t5_rows = extract_table_rows(text, "tab:exp3_mujoco")
    for sp_key, tok in (
        ("rat_359g", "Rat 359.0"),
        ("mouse_25g_dannce_mm", "Mouse 25.7"),
    ):
        a = e3["unsupported_mujoco_audits"][sp_key]
        row = _find_row(t5_rows, [tok])
        if row is None:
            failures.append(f"[{doc}] tab:exp3_mujoco missing {tok!r}")
            continue
        ik = a["ik_2link_audit"]
        iv = a["inverse_dynamics_audit"]
        tag = f"tab:exp3_mujoco {sp_key}"
        for col, lbl, exp, exact in (
            (1, "scale", _r(a["detected_body_scale"], 3), True),
            (2, "roll", _r(a["max_roll_deg_all_regimes"], 1), False),
            (2, "pitch", _r(a["max_pitch_deg_all_regimes"], 1), False),
            (
                3,
                "r",
                f"{_r(ik['mean_signed_r_hip_shoulder'], 3)} / {_r(ik['mean_signed_r_knee_elbow'], 3)}",
                True,
            ),
            (4, "raw_prox", _r(ik["raw_rmse_hip_shoulder_deg"], 2), False),
            (4, "raw_dist", _r(ik["raw_rmse_knee_elbow_deg"], 2), False),
            (5, "ratio", f"{_r(iv['overall_surrogate_to_mujoco_ratio'], 2)}x", True),
            (
                6,
                "inv_err",
                _sci_tex(iv["max_mj_inverse_consistency_err_nm"], 1, cell=True),
                True,
            ),
        ):
            _check_col(row, col, exp, f"{tag} {lbl}", failures, doc, exact=exact)
        for idx, bl_r in enumerate(a["blind_classification_sweep"]):
            _check_col(
                row,
                7 + idx,
                _r(bl_r["accuracy_pct"], 1),
                f"{tag} blind {bl_r['condition']}",
                failures,
                doc,
                exact=True,
            )

    # ------------------------------------------------------------------
    # Table 6: Causal perturbations (strict 11-col check: 5 Rate + 5 LIF)
    # ------------------------------------------------------------------
    t6_rows = extract_table_rows(text, "tab:exp4_causal")
    if not t6_rows:
        failures.append(f"[{doc}] Could not extract rows from tab:exp4_causal")
    else:
        c_rate = next(
            m for m in e4["causal_interventions"] if m["model"] == "rate_56pop"
        )
        c_lif = next(m for m in e4["causal_interventions"] if m["model"] == "lif_1506n")
        for cond_key, row_tok in (
            ("walk_baseline", "Walk Baseline"),
            ("chrimson_mdn", "Chrimson MDN (walk)"),
            ("chrimson_mdn_kir21_pair1", "Chrimson MDN+Kir2.1"),
            ("concurrent_walk_groom_intact", "Walk+Groom (Intact"),
            ("concurrent_walk_groom_kir21_pair1", "Walk+Groom (Kir2.1"),
            ("escape_looming_intact", "Escape Loom (Intact"),
            ("escape_looming_kir21_dnp01", "Escape Loom (Kir2.1"),
            ("chrimson_dnp01", "Chrimson DNp01"),
            ("fraenkel_grounded_fc115", "Fraenkel Ground"),
            ("fraenkel_airborne_fc115", "Fraenkel Air"),
        ):
            row = _find_row(t6_rows, [row_tok])
            if row is None:
                failures.append(f"[{doc}] tab:exp4_causal missing {row_tok!r}")
                continue
            for offset, tag_m, cm in (
                (1, "rate", c_rate[cond_key]),
                (6, "lif", c_lif[cond_key]),
            ):
                tag = f"tab:exp4_causal {cond_key} {tag_m}"
                for col_off, lbl, exp in (
                    (0, "DNp09", _r(cm["DNp09"], 3)),
                    (1, "P1/MDN", f"{_r(cm['Pair1'], 2)}/{_r(cm['MDN'], 2)}"),
                    (2, "Jump", _r(cm["VNC_Jump"], 3)),
                    (3, "DNg02", _r(cm["DNg02"], 3)),
                    (4, "AN_C", _r(cm["AN_Contact"], 3)),
                ):
                    _check_col(
                        row,
                        offset + col_off,
                        exp,
                        f"{tag} {lbl}",
                        failures,
                        doc,
                        exact=True,
                    )

    # ------------------------------------------------------------------
    # Table 7: Multiplicity + Spiking MB (mean +/- SD) + MaleCNS (col-indexed)
    # ------------------------------------------------------------------
    t7_rows = extract_table_rows(text, "tab:exp4_systems")
    for k, tok, holm_k in (
        ("rate_56pop_iid", "56-pop Rate", None),
        ("rate_1506n_iid", "1,506-N Rate (i.i.d.)", "exp4_mult_1506rate_vs_56rate"),
        (
            "rate_1506n_corr",
            "1,506-N Rate (pathway-corr.)",
            "exp4_iid_vs_corr_1506rate",
        ),
        ("lif_1506n_iid", "1,506-N LIF (i.i.d.)", "exp4_1506lif_vs_56rate"),
        (
            "lif_1506n_corr",
            "1,506-N LIF (pathway-corr.)",
            "exp4_iid_vs_corr_1506lif",
        ),
    ):
        src = next(
            r for r in e4["multiplicity_factorial"][k] if abs(r["sigma"] - 0.5) < 1e-6
        )
        row = _find_row(t7_rows, [tok])
        if row is None:
            failures.append(f"[{doc}] tab:exp4_systems missing {tok!r}")
            continue
        ci_lo = _r(src["dev_ci95_pct"][0], 2)
        ci_hi = _r(src["dev_ci95_pct"][1], 2)
        tag = f"tab:exp4_systems {k}"
        _check_col(
            row,
            1,
            f"{_r(src['mean_abs_dev_pct'], 2)}% [{ci_lo}, {ci_hi}]",
            f"{tag} dev [CI]",
            failures,
            doc,
            exact=True,
        )
        _check_col(
            row,
            2,
            f"{_r(src['rate_cv_pct'], 2)}%",
            f"{tag} cv",
            failures,
            doc,
            exact=True,
        )
        _check_col(
            row,
            3,
            f"{_r(src['selectivity_pct'], 1)}%",
            f"{tag} sel",
            failures,
            doc,
            exact=True,
        )
        if holm_k is not None:
            pv = h4[holm_k]
            p_exp = (
                _sci_tex(pv, 2, cell=True)
                if pv < 0.01
                else (_r(pv, 4) if pv < 0.1 else _r(pv, 2))
            )
            _check_col(row, 4, p_exp, f"{tag} p_Holm", failures, doc, exact=False)

    for src in e4["mushroom_body_sparsity_ablation"]:
        pct = int(round(src["active_fraction"] * 100))
        row = _find_row(t7_rows, [f"{pct}% APL"])
        if row is None:
            failures.append(f"[{doc}] tab:exp4_systems missing MB {pct}%")
            continue
        tag = f"tab:exp4_systems MB {pct}%"
        for col, lbl, exp in (
            (
                1,
                "clean_lif +/- sd",
                f"{_r(src['clean_10odor_lif_acc_pct'], 1)}% +/- {_r(src['clean_lif_seed_sd_pct'], 1)}%",
            ),
            (
                2,
                "cln/nsy mbon",
                f"{_r(src['clean_10odor_mbon_acc_pct'], 1)}% / {_r(src['noisy_200probe_mbon_acc_pct'], 2)}%",
            ),
            (3, "rev", f"{_r(src['odor0_reversal_success_pct'], 1)}%"),
            (
                4,
                "unrev_rew +/- sd",
                f"{_r(src['unreversed_4rew_preserved_pct'], 1)}% +/- {_r(src['unreversed_4rew_seed_sd_pct'], 1)}%",
            ),
            (5, "drift", _r(src["unreversed_mean_abs_drift"], 3)),
            (6, "spikes", f"{_r(src['mean_train_kc_spikes'] / 1000.0, 1)}k"),
        ):
            _check_col(row, col, exp, f"{tag} {lbl}", failures, doc, exact=True)

    sc = e4["malecns_scaling"]
    for src in sc["active_fraction_sweep"]:
        pct_s = _r(src["active_fraction_pct"], 1)
        row = _find_row(t7_rows, [f"{pct_s}% Active"])
        if row is None:
            failures.append(f"[{doc}] tab:exp4_systems missing MaleCNS {pct_s}%")
            continue
        tag = f"tab:exp4_systems MaleCNS {pct_s}%"
        for col, lbl, exp, exact in (
            (1, "spikes", f"{src['active_spikes']:,}", True),
            (2, "mod", _r(src["modular78_median_ms"], 2), True),
            (3, "iqr", _r(src["modular78_iqr_ms"], 3), True),
            (4, "perm", _r(src["permuted_identical_median_ms"], 2), True),
            (5, "er", _r(src["er_random_median_ms"], 2), True),
            (6, "red", f"+{_r(src['cache_runtime_reduction_pct'], 1)}%", False),
        ):
            _check_col(row, col, exp, f"{tag} {lbl}", failures, doc, exact=exact)

    # ------------------------------------------------------------------
    # Prose derived ratios, CIs, Holm p-values, hardware & governance
    # ------------------------------------------------------------------
    r44 = next(
        r for r in e1["multiview_sweep"] if r["n_cams"] == 4 and r["sigma_px"] == 4.0
    )
    dn = e1["depth_sampling_ablation"]["noisy_2mm_spiked_8pct"]
    fe = next(
        r
        for r in e2["coupled_mujoco_interfaces"]
        if r["interface"] == "flexor_extensor"
    )
    tq = next(r for r in e2["coupled_mujoco_interfaces"] if r["interface"] == "torque")
    cot_savings_pct = (
        100.0
        * (tq["cost_of_transport"] - fe["cost_of_transport"])
        / tq["cost_of_transport"]
    )
    ik0 = next(r for r in e3["ik_kkt_noise_sweep"] if r["sigma_mm"] == 0.0)
    ik3 = next(r for r in e3["ik_kkt_noise_sweep"] if r["sigma_mm"] == 3.0)
    ik8 = next(r for r in e3["ik_kkt_noise_sweep"] if r["sigma_mm"] == 8.0)
    rat_bl0 = e3["unsupported_mujoco_audits"]["rat_359g"]["blind_classification_sweep"][
        0
    ]
    bell = e3["bellardita_mouse_scaling_ablation"]
    dn0 = e4["blind_dn_identification_sweep"][0]
    m56 = next(
        r
        for r in e4["multiplicity_factorial"]["rate_56pop_iid"]
        if abs(r["sigma"] - 0.5) < 1e-6
    )
    m1506 = next(
        r
        for r in e4["multiplicity_factorial"]["rate_1506n_iid"]
        if abs(r["sigma"] - 0.5) < 1e-6
    )
    mb5, mb20, mb50 = e4["mushroom_body_sparsity_ablation"]

    for lbl, needle in (
        ("Prop 1 exact bound", _r(e1["prop1_exact_lower_bound_mm"], 2)),
        (
            "Bone CV fold reduction (4c 4px)",
            f"{_r(r44['bone_cv_before_pct'] / r44['bone_cv_after_pct'], 1)}\\times",
        ),
        (
            "Wide-angle diverged pct",
            _r(e1["wide_angle_undistortion"]["fixed_point_diverged_pct"], 1),
        ),
        (
            "Heterogeneous unweighted PBD",
            _r(
                e1["heterogeneous_confidence"]["weighted_gn_unweighted_pbd_mm"],
                2,
            ),
        ),
        (
            "Spiked depth fold reduction",
            f"{_r(dn['nearest_mpjpe_mm'] / dn['median_patch_mpjpe_mm'], 1)}\\times",
        ),
        ("Exact CoT savings pct", f"{_r(cot_savings_pct, 1)}\\%"),
        ("Exp 3 Holm IV0", _sci_tex(h3["exp3_iv0_intact_vs_def_3mm"], 2)),
        (
            "Exp 3 KKT 0mm CI",
            f"[{_r(ik0['kkt_residual_ci95_nm'][0] * 1e3, 1)}, {_r(ik0['kkt_residual_ci95_nm'][1] * 1e3, 1)}]",
        ),
        (
            "Exp 3 KKT 3mm CI",
            f"[{_r(ik3['kkt_residual_ci95_nm'][0] * 1e3, 1)}, {_r(ik3['kkt_residual_ci95_nm'][1] * 1e3, 1)}]",
        ),
        (
            "Exp 3 KKT 8mm CI",
            f"[{_r(ik8['kkt_residual_ci95_nm'][0] * 1e3, 1)}, {_r(ik8['kkt_residual_ci95_nm'][1] * 1e3, 1)}]",
        ),
        (
            "Table 5 Wilson CI",
            f"[{_r(rat_bl0['wilson_ci95_pct'][0], 1)}, {_r(rat_bl0['wilson_ci95_pct'][1], 1)}]",
        ),
        (
            "Mouse 26-DOF scale",
            _r(e3["mouse_26dof_zero_shot_audit"]["detected_scale_mean"], 3),
        ),
        (
            "Mouse 26-DOF RMSE",
            _r(e3["mouse_26dof_zero_shot_audit"]["mean_ik_rmse_physical_mm"], 2),
        ),
        ("Bellardita Froude", _r(bell["froude_accuracy_pct"], 1)),
        (
            "Bellardita Froude CI",
            f"[{_r(bell['froude_wilson_ci95_pct'][0], 1)}, {_r(bell['froude_wilson_ci95_pct'][1], 1)}]",
        ),
        (
            "Bellardita calibrated CI",
            f"[{_r(bell['calibrated_wilson_ci95_pct'][0], 1)}, {_r(bell['calibrated_wilson_ci95_pct'][1], 1)}]",
        ),
        ("Bellardita max seed diff", _r(bell["max_inter_seed_diff_mm"], 2)),
        ("Exp 4A blind 6-DN acc", f"{_r(dn0['accuracy_pct'], 1)}\\%"),
        (
            "Exp 4A blind 6-DN Wilson CI",
            f"[{_r(dn0['wilson_ci95_pct'][0], 1)}, {_r(dn0['wilson_ci95_pct'][1], 1)}]",
        ),
        (
            "Multiplicity exact ratio",
            _r(m56["mean_abs_dev_pct"] / m1506["mean_abs_dev_pct"], 2),
        ),
        (
            "MB drift exact ratio",
            f"{_r(mb50['unreversed_mean_abs_drift'] / mb5['unreversed_mean_abs_drift'], 1)}\\times",
        ),
        (
            "MB spikes exact ratio",
            f"{_r(mb50['mean_train_kc_spikes'] / mb5['mean_train_kc_spikes'], 1)}\\times",
        ),
        ("MB 5% silent pct", f"{_r(mb5['clean_lif_silent_pct'], 1)}\\%"),
        ("MB 20% silent pct", f"{_r(mb20['clean_lif_silent_pct'], 1)}\\%"),
        ("MB 50% silent pct", f"{_r(mb50['clean_lif_silent_pct'], 1)}\\%"),
        (
            "MB 50% flipped negative pct",
            f"{_r(mb50['unreversed_4rew_flipped_neg_pct'], 1)}\\%",
        ),
        ("MB Holm p (5v50)", _r(h4["exp4_mb_5pct_vs_50pct_clean_lif"], 4)),
        ("MB Holm p (5v20)", _r(h4["exp4_mb_5pct_vs_20pct_clean_lif"], 4)),
        ("MaleCNS p_Holm 0.1%", _r(h4["exp4_malecns_mod_vs_perm_0.1pct"], 4)),
        ("MaleCNS p_Holm 0.5%", _r(h4["exp4_malecns_mod_vs_perm_0.5pct"], 4)),
        ("MaleCNS p_Holm 1.0%", _r(h4["exp4_malecns_mod_vs_perm_1pct"], 4)),
        ("MaleCNS p_Holm 2.0%", _r(h4["exp4_malecns_mod_vs_perm_2pct"], 4)),
        ("MaleCNS p_Holm 5.0%", _r(h4["exp4_malecns_mod_vs_perm_5pct"], 4)),
        ("MaleCNS live RAM", _r(sc["array_ram_mb"], 2)),
        ("MaleCNS peak RAM", _r(sc["tracemalloc_peak_build_ram_mb"], 2)),
        ("MaleCNS full scan ms", _r(sc["dense_full_scan_1pct_median_ms"], 2)),
        ("MaleCNS speedup", _r(sc["event_driven_speedup_vs_full_scan"], 1)),
        ("License CC BY-NC 4.0", "CC BY-NC 4.0"),
    ):
        _check_contains(text, lbl, needle, failures, doc)

    if "open-source" in text.lower() or "open source" in text.lower():
        failures.append(
            f"[{doc}] Forbidden phrase 'open-source'/'open source' found (license is CC BY-NC 4.0)"
        )


def _verify_md(md_path: Path, bundle: Mapping[str, Any], failures: List[str]) -> None:
    doc = md_path.relative_to(ROOT).as_posix()
    text = md_path.read_text(encoding="utf-8")
    e1 = bundle["exp1_multiview_lifting"]
    e2 = bundle["exp2_rat_ncap"]
    e3 = bundle["exp3_real2sim_inversion"]
    e4 = bundle["exp4_drosophila_connectome"]
    r44 = next(
        r for r in e1["multiview_sweep"] if r["n_cams"] == 4 and r["sigma_px"] == 4.0
    )
    r24 = next(r for r in e1["outlier_stress"] if r["scenario"] == "dual_2of4_55px")
    fe = next(
        r
        for r in e2["coupled_mujoco_interfaces"]
        if r["interface"] == "flexor_extensor"
    )
    tq = next(r for r in e2["coupled_mujoco_interfaces"] if r["interface"] == "torque")
    cot_savings_pct = (
        100.0
        * (tq["cost_of_transport"] - fe["cost_of_transport"])
        / tq["cost_of_transport"]
    )
    r3mm = next(r for r in e3["noise_sweep_6class"] if r["sigma_mm"] == 3.0)
    mouse_bl0 = e3["unsupported_mujoco_audits"]["mouse_25g_dannce_mm"][
        "blind_classification_sweep"
    ][0]
    dn0 = e4["blind_dn_identification_sweep"][0]
    sc = e4["malecns_scaling"]
    s1 = next(
        r
        for r in sc["active_fraction_sweep"]
        if abs(r["active_fraction_pct"] - 1.0) < 1e-6
    )

    for lbl, needle in (
        (
            "Title",
            "From Poses to Circuits: Structural Priors for Bidirectional 3D Biomechanics and Causal Neural Control",
        ),
        ("4c 4px Rigid PBD", _r(r44["mpjpe_rigid_mm"])),
        ("2-of-4 MSAC+PBD", _r(r24["mpjpe_consensus_rigid_mm"])),
        (
            "Depth noisy median",
            _r(
                e1["depth_sampling_ablation"]["noisy_2mm_spiked_8pct"][
                    "median_patch_mpjpe_mm"
                ]
            ),
        ),
        ("FE CoT", _r(fe["cost_of_transport"])),
        ("Exact CoT savings", f"{_r(cot_savings_pct, 1)}%"),
        ("Blind 6-class 3mm", _r(r3mm["accuracy_pct"], 1)),
        ("Mouse MuJoCo blind ID", f"{_r(mouse_bl0['accuracy_pct'], 1)}%"),
        (
            "Bellardita Froude",
            _r(e3["bellardita_mouse_scaling_ablation"]["froude_accuracy_pct"], 1),
        ),
        ("Blind 6-DN acc", f"{_r(dn0['accuracy_pct'], 1)}%"),
        ("MaleCNS RAM", _r(sc["array_ram_mb"])),
        ("MaleCNS peak RAM", _r(sc["tracemalloc_peak_build_ram_mb"])),
        ("MaleCNS 1% ms", _r(s1["modular78_median_ms"])),
        ("License", "CC BY-NC 4.0"),
    ):
        _check_contains(text, lbl, needle, failures, doc)
    if "open-source" in text.lower() or "open source" in text.lower():
        failures.append(f"[{doc}] Forbidden phrase 'open-source' found in companion MD")
    if "---" in text.replace("\n---\n", "\n"):
        failures.append(f"[{doc}] Raw TeX em-dash '---' found in companion MD prose")


def _verify_arxiv_readme(
    readme_path: Path, bundle: Mapping[str, Any], failures: List[str]
) -> None:
    if not readme_path.is_file():
        failures.append(f"Missing arXiv submission README: {readme_path}")
        return
    doc = readme_path.relative_to(ROOT).as_posix()
    text = readme_path.read_text(encoding="utf-8")
    e3 = bundle["exp3_real2sim_inversion"]
    e4 = bundle["exp4_drosophila_connectome"]
    mouse_bl0 = e3["unsupported_mujoco_audits"]["mouse_25g_dannce_mm"][
        "blind_classification_sweep"
    ][0]
    dn0 = e4["blind_dn_identification_sweep"][0]
    s1 = next(
        r
        for r in e4["malecns_scaling"]["active_fraction_sweep"]
        if abs(r["active_fraction_pct"] - 1.0) < 1e-6
    )
    for lbl, needle in (
        ("Mouse MuJoCo blind ID", f"mice ({_r(mouse_bl0['accuracy_pct'], 1)}%)"),
        ("Blind 6-DN acc", f"reaches {_r(dn0['accuracy_pct'], 1)}%"),
        ("MaleCNS 1% ms", f"in {_r(s1['modular78_median_ms'])} ms"),
        ("Figures prefix", "figures/fig1_architecture.pdf"),
        ("License", "CC BY-NC 4.0"),
    ):
        _check_contains(text, lbl, needle, failures, doc)
    if "open-source" in text.lower() or "open source" in text.lower():
        failures.append(f"[{doc}] Forbidden phrase 'open-source' found")


def main() -> int:
    bundle = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    failures: List[str] = []
    _verify_tex(TEX_PRIMARY, bundle, failures)
    if TEX_ARXIV.is_file():
        _verify_tex(TEX_ARXIV, bundle, failures)
    else:
        failures.append(f"Missing synced arXiv edition: {TEX_ARXIV}")
    _verify_md(MD_COMPANION, bundle, failures)
    _verify_arxiv_readme(ARXIV_README, bundle, failures)

    if failures:
        print(
            f"[FAIL] verify_pixels_to_circuits_numbers: {len(failures)} mismatch(es):",
            file=sys.stderr,
        )
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr)
        return 1
    print(
        "[PASS] verify_pixels_to_circuits_numbers: strict column-indexed checks passed for all 7 tables "
        "(incl. Table 6, CIs, MB mean+/-SD, Holm p-values, roll/pitch/blind ID, spikes/IQR), prose ratios, "
        "pixels_to_circuits.md, and arxiv/ARXIV_SUBMISSION.md against benchmark_results.json (ROUND_HALF_UP)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
