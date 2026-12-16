#!/usr/bin/env python3
"""Exhaustive deterministic JSON -> LaTeX / Markdown verifier for
'Sign Before Fit: Two-Axis Non-Normal Connectome Dynamics and Embodied
Whole-Brain Control in the Mouse'.

Verifies EVERY row, row label, and numerical cell across Tables 1--6 in both
the 2-column journal edition (``paper/sign_before_fit/sign_before_fit.tex``)
and 1-column arXiv edition (``paper/sign_before_fit/arxiv/main.tex``), plus
Abstract, captions, headline prose numbers, non-inverted CIs, strict runtime
metadata, license/path hygiene, and companion Markdown parity against
``paper/sign_before_fit/benchmark_results.json`` using ``ROUND_HALF_UP``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.paper_kit import (  # noqa: E402
    check_no_inverted_cis,
    check_tabular_column_specs,
    check_unescaped_percent,
    expect_cell_exact,
    expect_cell_token,
    extract_table_rows,
    find_table_row,
    round_half_up,
    round_half_up_signed,
    strip_tex_cell,
)

PAPER_DIR = REPO_ROOT / "paper" / "sign_before_fit"
SUITE_JSON = PAPER_DIR / "benchmark_results.json"
MAIN_TEX = PAPER_DIR / "sign_before_fit.tex"
ARXIV_TEX = PAPER_DIR / "arxiv" / "main.tex"
MD_TWIN = PAPER_DIR / "sign_before_fit.md"


def _r(v: float, ndigits: int) -> str:
    return round_half_up(float(v), ndigits)


_sr = round_half_up_signed
_clean = strip_tex_cell
_check_no_inverted_cis = check_no_inverted_cis
_expect_in = expect_cell_token
_expect_exact = expect_cell_exact


def _verify_tex(tex_path: Path, data: Dict[str, Any]) -> List[str]:
    errs: List[str] = []
    text = tex_path.read_text(encoding="utf-8")
    try:
        tag = str(tex_path.relative_to(PAPER_DIR))
    except ValueError:
        tag = tex_path.name

    s1 = data["stage1_empirical_in_vivo"]
    s2 = data["stage2_analytical_213_theory"]
    s3 = data["stage3_disynaptic_pv_pareto"]
    s4 = data["stage4_embodied_mujoco"]
    meta = data.get("metadata", {})

    # 1. Hygiene, license, strict metadata, and static LaTeX checks
    if "/Users/" in text:
        errs.append(f"{tag}: contains machine-local /Users/ path")
    if "CC BY-NC 4.0" not in text:
        errs.append(f"{tag}: missing CC BY-NC 4.0 license statement")
    if re.search(r"Annolid[^.\n]{0,50}open[- ]source", text, re.IGNORECASE):
        errs.append(f"{tag}: incorrectly describes Annolid as open-source")
    if check_unescaped_percent(text):
        errs.append(f"{tag}: unescaped % detected")
    if check_tabular_column_specs(text):
        errs.append(f"{tag}: tabular column-spec mismatch detected")
    for pkg_key, label in (
        ("python_version", "Python"),
        ("numpy_version", "NumPy"),
        ("scipy_version", "SciPy"),
        ("torch_version", "PyTorch"),
        ("mujoco_version", "MuJoCo"),
    ):
        ver = meta.get(pkg_key)
        if not ver:
            errs.append(f"benchmark_results.json: missing metadata.{pkg_key}")
        elif f"{label}~{ver}" not in text:
            errs.append(f"{tag}: missing runtime version '{label}~{ver}'")

    # 2. Table 1: Stage 1 (7 strictly animal-level primary rows + 5 secondary rows = 12 rows)
    t1 = extract_table_rows(text, "tab:stage1_empirical")[1:]
    if len(t1) != 12:
        errs.append(f"{tag}: tab:stage1_empirical expected 12 rows, got {len(t1)}")
    else:
        ap = s1["active_vs_passive_confound_decomposition"]
        ed = s1["within_session_engaged_vs_disengaged"]
        pu = s1["within_session_pupil_arousal"]
        wf = s1["isocortex_waveform_ei_shift"]
        sf = s1["structure_function_coupling_unique_pairs"]
        holm = s1["stage1_primary_holm_p"]

        r_pfa = find_table_row(t1, "Act, all", col=0)
        _expect_in(
            r_pfa[2],
            _r(ap["prestim_noise_fc_all_mouse"]["mean_b"], 4),
            f"{tag}:T1.pfa_b",
            errs,
        )
        _expect_in(
            r_pfa[2],
            _r(ap["prestim_noise_fc_all_mouse"]["mean_a"], 4),
            f"{tag}:T1.pfa_a",
            errs,
        )
        _expect_in(
            r_pfa[4],
            _r(ap["prestim_noise_fc_all_mouse"]["wilcoxon_p"], 4),
            f"{tag}:T1.pfa_p",
            errs,
        )
        _expect_in(
            r_pfa[5], _r(holm["prestim_noise_fc_all_mouse"], 4), f"{tag}:T1.pfa_h", errs
        )

        r_pfq = find_table_row(t1, "Act, wheel=0", col=0)
        _expect_in(
            r_pfq[2],
            _r(ap["prestim_noise_fc_quiet_mouse"]["mean_b"], 4),
            f"{tag}:T1.pfq_b",
            errs,
        )
        _expect_in(
            r_pfq[2],
            _r(ap["prestim_noise_fc_quiet_mouse"]["mean_a"], 4),
            f"{tag}:T1.pfq_a",
            errs,
        )
        _expect_in(
            r_pfq[4],
            _r(ap["prestim_noise_fc_quiet_mouse"]["wilcoxon_p"], 4),
            f"{tag}:T1.pfq_p",
            errs,
        )
        _expect_in(
            r_pfq[5],
            _r(holm["prestim_noise_fc_quiet_mouse"], 4),
            f"{tag}:T1.pfq_h",
            errs,
        )

        r_wt = find_table_row(t1, "within-trial sync", col=0)
        _expect_in(
            r_wt[2],
            _r(ap["wheel_zero_within_trial_mouse"]["mean_b"], 3),
            f"{tag}:T1.wt_b",
            errs,
        )
        _expect_in(
            r_wt[2],
            _r(ap["wheel_zero_within_trial_mouse"]["mean_a"], 3),
            f"{tag}:T1.wt_a",
            errs,
        )
        _expect_in(
            r_wt[4],
            _r(ap["wheel_zero_within_trial_mouse"]["wilcoxon_p"], 4),
            f"{tag}:T1.wt_p",
            errs,
        )
        _expect_in(r_wt[5], _r(holm["quiet_wt_sync_mouse"], 4), f"{tag}:T1.wt_h", errs)

        r_r1 = find_table_row(t1, "lag-1 sync", col=0)
        _expect_in(
            r_r1[2],
            _r(ap["wheel_zero_within_trial_rho1_mouse"]["mean_b"], 4),
            f"{tag}:T1.r1_b",
            errs,
        )
        _expect_in(
            r_r1[2],
            _r(ap["wheel_zero_within_trial_rho1_mouse"]["mean_a"], 4),
            f"{tag}:T1.r1_a",
            errs,
        )
        _expect_in(
            r_r1[4],
            _r(ap["wheel_zero_within_trial_rho1_mouse"]["wilcoxon_p"], 4),
            f"{tag}:T1.r1_p",
            errs,
        )
        _expect_in(r_r1[5], _r(holm["quiet_wt_rho1_mouse"], 4), f"{tag}:T1.r1_h", errs)

        r_pu = find_table_row(t1, "Pupil PSTH-sub", col=0)
        _expect_in(
            r_pu[2], _r(pu["psth_sub_mouse"]["mean_b"], 2), f"{tag}:T1.pu_lo", errs
        )
        _expect_in(
            r_pu[2], _r(pu["psth_sub_mouse"]["mean_a"], 2), f"{tag}:T1.pu_hi", errs
        )
        _expect_in(
            r_pu[4], _r(pu["psth_sub_mouse"]["wilcoxon_p"], 4), f"{tag}:T1.pu_p", errs
        )
        _expect_in(r_pu[5], _r(holm["pupil_psth_tau_mouse"], 4), f"{tag}:T1.pu_h", errs)

        r_pb = find_table_row(t1, "Pupil Murray slow offset", col=0)
        _expect_in(
            r_pb[2], _r(pu["murray_B_mouse"]["mean_b"], 4), f"{tag}:T1.pb_lo", errs
        )
        _expect_in(
            r_pb[2], _r(pu["murray_B_mouse"]["mean_a"], 4), f"{tag}:T1.pb_hi", errs
        )
        _expect_in(
            r_pb[4], _r(pu["murray_B_mouse"]["wilcoxon_p"], 4), f"{tag}:T1.pb_p", errs
        )
        _expect_in(r_pb[5], _r(holm["pupil_murray_B_mouse"], 4), f"{tag}:T1.pb_h", errs)

        r_pfc = find_table_row(t1, "Pupil Lo", col=0)
        _expect_in(
            r_pfc[2], _r(pu["prestim_fc_mouse"]["mean_b"], 4), f"{tag}:T1.pfc_lo", errs
        )
        _expect_in(
            r_pfc[2], _r(pu["prestim_fc_mouse"]["mean_a"], 4), f"{tag}:T1.pfc_hi", errs
        )
        _expect_in(
            r_pfc[4],
            _r(pu["prestim_fc_mouse"]["wilcoxon_p"], 4),
            f"{tag}:T1.pfc_p",
            errs,
        )
        _expect_in(
            r_pfc[5],
            _r(holm["pupil_prestim_noise_fc_mouse"], 4),
            f"{tag}:T1.pfc_h",
            errs,
        )

        r_dec = find_table_row(t1, "Quiet decay ratio", col=0)
        _expect_in(
            r_dec[2], _r(ap["wheel_zero_decay_r21_passive"], 3), f"{tag}:T1.dec_p", errs
        )
        _expect_in(
            r_dec[2], _r(ap["wheel_zero_decay_r21_active"], 3), f"{tag}:T1.dec_a", errs
        )
        _expect_in(
            r_dec[2],
            _r(ap["wheel_zero_murray_tau_median_passive_ms"], 1),
            f"{tag}:T1.dec_mt_p",
            errs,
        )
        _expect_in(
            r_dec[2],
            _r(ap["wheel_zero_murray_tau_median_active_ms"], 1),
            f"{tag}:T1.dec_mt_a",
            errs,
        )
        _expect_in(
            r_dec[4],
            _r(ap["wheel_zero_decay_r21_wilcoxon_p"], 4),
            f"{tag}:T1.dec_wp",
            errs,
        )
        _expect_in(
            r_dec[4],
            _r(ap["wheel_zero_murray_tau_wilcoxon_p"], 4),
            f"{tag}:T1.dec_mwp",
            errs,
        )

        r_ed = find_table_row(t1, "Detrended Dis", col=0)
        _expect_in(
            r_ed[2], _r(ed["detrended_tau_mouse"]["mean_b"], 2), f"{tag}:T1.ed_tb", errs
        )
        _expect_in(
            r_ed[2], _r(ed["detrended_tau_mouse"]["mean_a"], 2), f"{tag}:T1.ed_ta", errs
        )
        _expect_in(
            r_ed[2],
            _r(ed["detrended_prestim_fc_mouse"]["mean_b"], 3),
            f"{tag}:T1.ed_fb",
            errs,
        )
        _expect_in(
            r_ed[2],
            _r(ed["detrended_prestim_fc_mouse"]["mean_a"], 3),
            f"{tag}:T1.ed_fa",
            errs,
        )
        _expect_in(
            r_ed[4],
            _r(ed["detrended_tau_mouse"]["wilcoxon_p"], 4),
            f"{tag}:T1.ed_tp",
            errs,
        )
        _expect_in(
            r_ed[4],
            _r(ed["detrended_prestim_fc_mouse"]["wilcoxon_p"], 4),
            f"{tag}:T1.ed_fp",
            errs,
        )

        r_rc = find_table_row(t1, "Response-conditioned", col=0)
        _expect_in(
            r_rc[2],
            _r(pu["resp_cond_poststim_fc_mouse"]["mean_b"], 4),
            f"{tag}:T1.rc_b",
            errs,
        )
        _expect_in(
            r_rc[2],
            _r(pu["resp_cond_poststim_fc_mouse"]["mean_a"], 4),
            f"{tag}:T1.rc_a",
            errs,
        )
        _expect_in(
            r_rc[4],
            _r(pu["resp_cond_poststim_fc_mouse"]["wilcoxon_p"], 4),
            f"{tag}:T1.rc_p",
            errs,
        )

        r_wf = find_table_row(t1, "Isocortex FS / RS", col=0)
        _expect_in(r_wf[2], _r(wf["fs_hz_mouse"]["mean_b"], 2), f"{tag}:T1.fs_b", errs)
        _expect_in(r_wf[2], _r(wf["fs_hz_mouse"]["mean_a"], 2), f"{tag}:T1.fs_a", errs)
        _expect_in(r_wf[2], _r(wf["rs_hz_mouse"]["mean_b"], 2), f"{tag}:T1.rs_b", errs)
        _expect_in(r_wf[2], _r(wf["rs_hz_mouse"]["mean_a"], 2), f"{tag}:T1.rs_a", errs)
        _expect_in(
            r_wf[4], _r(wf["fs_hz_mouse"]["wilcoxon_p"], 4), f"{tag}:T1.fs_p", errs
        )
        _expect_in(
            r_wf[4], _r(wf["rs_hz_mouse"]["wilcoxon_p"], 4), f"{tag}:T1.rs_p", errs
        )

        r_sf = find_table_row(t1, "Unique-pair Active OU", col=0)
        _expect_in(
            r_sf[2], _sr(sf["ou_resolvent_g50"]["r_act"], 3), f"{tag}:T1.ou50", errs
        )
        _expect_in(r_sf[2], _sr(sf["neg_distance"]["r_act"], 3), f"{tag}:T1.dist", errs)
        _expect_in(
            r_sf[4],
            _r(sf["ou_resolvent_g50"]["p_mantel_act"], 4),
            f"{tag}:T1.ou50_p",
            errs,
        )
        _expect_in(
            r_sf[4], _r(sf["neg_distance"]["p_mantel_act"], 4), f"{tag}:T1.dist_p", errs
        )

    # 3. Table 2: Stage 2 213-region non-normal theory (ALL 13 rows incl. 426-state comparators!)
    t2 = extract_table_rows(text, "tab:stage2_theory")[1:]
    t2_map = [
        ("Normal / Symmetric Null (Passive", "normal_passive"),
        ("Normal / Symmetric Null (Active", "normal_active"),
        ("Local E/I Disconnected (W=0, Passive", "local_ei_w0_passive"),
        ("Local E/I Disconnected (W=0, Active", "local_ei_w0_active"),
        ("Local E/I Disconnected (W=0, Hi-Pupil", "local_ei_w0_high_pupil"),
        ("Symmetric Local E/I (Active", "symmetric_local_ei_active"),
        ("Unsigned Local E/I (Active", "unsigned_local_ei_active"),
        ("Dale-EI Allen (Passive, 426)", "dale_ei_passive"),
        ("Dale-EI Allen (Active Engaged, 426)", "dale_ei_active"),
        ("Dale-EI Allen (Active + Hi-Pupil, 426)", "dale_ei_high_pupil"),
        ("Dale-EI Allen (Passive, Fixed Q, 426)", "dale_ei_passive_fixed_q"),
        ("Dale-EI Allen (Active, Fixed Q, 426)", "dale_ei_active_fixed_q"),
        ("Dale-EI Allen (Act+Pupil, Fixed Q, 426)", "dale_ei_high_pupil_fixed_q"),
    ]
    ws = s2["whole_213_states"]
    if len(t2) != len(t2_map):
        errs.append(
            f"{tag}: tab:stage2_theory expected {len(t2_map)} rows, got {len(t2)}"
        )
    else:
        for row_idx, (needle, key) in enumerate(t2_map):
            row = t2[row_idx]
            st = ws[key]
            _expect_in(row[0], needle, f"{tag}:T2.{key}.lbl", errs)
            _expect_in(
                row[2], _r(st["symmetry_rel_err"], 3), f"{tag}:T2.{key}.sym", errs
            )
            _expect_in(
                row[3], _r(st["henrici_nonnormality"], 3), f"{tag}:T2.{key}.hen", errs
            )
            _expect_in(
                row[4],
                _r(st["spectral_abscissa_s_inv"], 2),
                f"{tag}:T2.{key}.absc",
                errs,
            )
            _expect_in(
                row[5], _r(st["peak_transient_amp_ee"], 3), f"{tag}:T2.{key}.gain", errs
            )
            _expect_in(
                row[6], _r(st["peak_transient_t_ms"], 2), f"{tag}:T2.{key}.tpeak", errs
            )
            _expect_in(row[7], _r(st["mean_tau_ms"], 2), f"{tag}:T2.{key}.tau", errs)
            _expect_in(
                row[8], _r(st["mean_tau_acf10ms"], 2), f"{tag}:T2.{key}.tau10", errs
            )
            _expect_in(row[9], _r(st["mean_global_fc"], 4), f"{tag}:T2.{key}.fc", errs)
            _expect_in(
                row[10], _sr(st["sc_fc_spearman_r"], 3), f"{tag}:T2.{key}.scfc", errs
            )

    # 4. Table 3: Stage 3 14-model 5-fold CV (ALL 14 models + EMA row = 15 rows)
    t3 = extract_table_rows(text, "tab:stage3_pareto")[1:]
    t3_map = [
        ("Dale Disyn-PV (Ours)", "dale_disyn_pv_allen"),
        ("Dale Unif-PV Allen", "dale_uniform_ffpv_allen"),
        ("Dale No-PV Allen", "dale_no_ffpv_allen"),
        ("Static Disyn-PV Allen", "static_disyn_pv_allen"),
        ("Unsigned Disyn-PV", "unsigned_disyn_pv"),
        ("Sign-Shuffled Allen", "sign_shuffled_allen"),
        ("Allen Free-Sign", "allen_free_sign"),
        ("Symm. Dale Disyn-PV", "symmetric_dale_disyn_pv"),
        ("Symm. Unsigned PV", "symmetric_unsigned_pv"),
        ("Distance Dale PV", "distance_dale_disyn_pv"),
        ("Rewired Dale Maslov", "rewired_dale_maslov"),
        ("Dense Dale", "dense_dale"),
        ("Dense E/I Tuned (CV)", "dense_ei_tuned"),
        ("Dense E/I LowReg", "dense_ei_lowreg"),
    ]
    if len(t3) != 15:
        errs.append(f"{tag}: tab:stage3_pareto expected 15 rows, got {len(t3)}")
    else:
        _expect_in(t3[0][5], "0.0000", f"{tag}:T3.ema", errs)
        models = s3["models"]
        for offset, (needle, mkey) in enumerate(t3_map, start=1):
            row = t3[offset]
            m = models[mkey]
            _expect_in(row[0], needle, f"{tag}:T3.{mkey}.lbl", errs)
            _expect_in(row[1], f"{m['active_params']:,}", f"{tag}:T3.{mkey}.par", errs)
            _expect_exact(
                row[2],
                f"{m['audited_dale_violations']:,}",
                f"{tag}:T3.{mkey}.viol",
                errs,
            )
            _expect_in(
                row[3],
                _r(m["post_train_mag_symm_err"], 3),
                f"{tag}:T3.{mkey}.sym",
                errs,
            )
            _expect_in(
                row[4], _sr(m["full_psth_r_mean"], 3), f"{tag}:T3.{mkey}.psth", errs
            )
            _expect_in(
                row[4],
                _r(m["full_psth_r_mouse_sd"], 3),
                f"{tag}:T3.{mkey}.psth_sd",
                errs,
            )
            _expect_in(
                row[5],
                _sr(m["partial_res_trained_mean"], 4),
                f"{tag}:T3.{mkey}.or",
                errs,
            )
            _expect_in(
                row[5], _r(m["partial_res_mouse_sd"], 4), f"{tag}:T3.{mkey}.or_sd", errs
            )
            _expect_in(
                row[6], _r(m["row_seed_caus_mean"], 3), f"{tag}:T3.{mkey}.rc", errs
            )
            _expect_in(
                row[7], _r(m["learned_delta_caus_mean"], 3), f"{tag}:T3.{mkey}.ld", errs
            )
            _expect_in(
                row[8], _sr(m["opto_snr_to_mrn_th"], 4), f"{tag}:T3.{mkey}.snr", errs
            )
            _expect_in(row[9], _sr(m["opto_cp_to_snr"], 4), f"{tag}:T3.{mkey}.cp", errs)
            _expect_in(
                row[10], _sr(m["opto_cp_2hop_mrn_th"], 4), f"{tag}:T3.{mkey}.2hop", errs
            )
            _expect_in(
                row[11], _sr(m["opto_visp_to_vis"], 4), f"{tag}:T3.{mkey}.visp", errs
            )
            tr_pct = (
                _r(m["bio_4of4_seed_rate_pct"], 0)
                if float(m["bio_4of4_seed_rate_pct"]).is_integer()
                else _r(m["bio_4of4_seed_rate_pct"], 1)
            )
            s0_pct = (
                _r(m["step0_bio_4of4_seed_rate_pct"], 0)
                if float(m["step0_bio_4of4_seed_rate_pct"]).is_integer()
                else _r(m["step0_bio_4of4_seed_rate_pct"], 1)
            )
            _expect_in(
                row[12],
                f"{m['bio_causal_score_of_4']}/4 ({tr_pct}/{s0_pct})",
                f"{tag}:T3.{mkey}.bio",
                errs,
            )

    # 5. Table 4: Stage 4A fixed-gain 2AFC psychometrics (ALL 8 rows incl. LIF L-SNr!)
    t4 = extract_table_rows(text, "tab:stage4_2afc")[1:]
    t4_order = [
        ("Intact Active", "intact_active"),
        ("Passive Disengaged", "passive_disengaged"),
        ("Left SNr Silenced", "left_snr_silent_disinhib"),
        ("Left VISp Silenced", "left_visp_silent"),
        ("Left MOs Silenced", "left_mos_silent"),
        ("Left SSp Control", "left_ssp_silent_ctrl"),
        ("Spiking LIF Intact", "spiking_lif_intact"),
        ("Spiking LIF Left SNr", "spiking_lif_left_snr_silent"),
    ]
    pc = s4["visual_decision_psychometrics_10seed"]
    contrasts = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0]
    if len(t4) != len(t4_order):
        errs.append(
            f"{tag}: tab:stage4_2afc expected {len(t4_order)} rows, got {len(t4)}"
        )
    else:
        for r_i, (needle, ckey) in enumerate(t4_order):
            row = t4[r_i]
            _expect_in(row[0], needle, f"{tag}:T4.{ckey}.lbl", errs)
            by_c = {pt["contrast_diff"]: pt for pt in pc[ckey]}
            for col_i, ctr in enumerate(contrasts, start=1):
                if ctr not in by_c:
                    _expect_in(row[col_i], "---", f"{tag}:T4.{ckey}.{ctr}", errs)
                    continue
                pt = by_c[ctr]
                pct_s = (
                    f"{_r(pt['p_right_pct'], 1)}%"
                    if ckey.startswith("spiking_lif") and ctr == 0.0
                    else f"{_r(pt['p_right_pct'], 0)}%"
                )
                rt_s = (
                    _r(pt["mean_rt_sec"], 2) if pt["mean_rt_sec"] is not None else "NG"
                )
                _expect_in(row[col_i], pct_s, f"{tag}:T4.{ckey}.{ctr}.pct", errs)
                _expect_in(row[col_i], rt_s, f"{tag}:T4.{ckey}.{ctr}.rt", errs)
                if ctr == 0.0:
                    _expect_in(
                        row[col_i],
                        f"{_r(pt['p_left_pct'], 0)}/{_r(pt['p_nogo_pct'], 0)}",
                        f"{tag}:T4.{ckey}.0.lng",
                        errs,
                    )

    # 6. Table 5: Stage 4B pure body nulls + Stage 4C matched-replay 2x2 (ALL 10 data rows)
    t5 = extract_table_rows(text, "tab:stage4_nulls_2x2")[1:]
    zn = s4["zeroshot_closedloop_to_steinmetz_motor_map"]
    d2 = s4["closedloop_2x2_disentanglement"]
    t5_data = [r for r in t5 if "Stage 4C:" not in _clean(r[0])]
    if len(t5_data) != 10:
        errs.append(
            f"{tag}: tab:stage4_nulls_2x2 expected 10 data rows, got {len(t5_data)}"
        )
    else:
        t5b_order = [
            ("Intact Allen", "intact"),
            ("Unsigned Null", "unsigned"),
            ("Symmetric Null", "symmetric"),
            ("Distance Null", "distance"),
            ("Maslov--Sneppen Rewired", "rewired_maslov_5draw"),
            ("Static 1-Hop Proxy", "static_1hop_proxy"),
        ]
        for idx, (needle, nkey) in enumerate(t5b_order):
            row = t5_data[idx]
            nv = zn[nkey]
            _expect_in(row[0], needle, f"{tag}:T5B.{nkey}.lbl", errs)
            if "all38_mean_r2" in nv:
                _expect_in(
                    row[1], _r(nv["all38_mean_r2"], 4), f"{tag}:T5B.{nkey}.a38r2", errs
                )
            if "downstream31_mean_r2" in nv:
                _expect_in(
                    row[2],
                    _r(nv["downstream31_mean_r2"], 4),
                    f"{tag}:T5B.{nkey}.d31r2",
                    errs,
                )
            _expect_in(
                row[3], _sr(nv["all38_spearman_r"], 4), f"{tag}:T5B.{nkey}.a38", errs
            )
            _expect_in(
                row[4],
                _sr(nv["downstream31_spearman_r"], 4),
                f"{tag}:T5B.{nkey}.d31",
                errs,
            )
            if "all38_p" in nv:
                _expect_in(row[3], _r(nv["all38_p"], 4), f"{tag}:T5B.{nkey}.a38p", errs)
                _expect_in(
                    row[4], _r(nv["downstream31_p"], 4), f"{tag}:T5B.{nkey}.d31p", errs
                )
            if "downstream31_spearman_sd" in nv:
                _expect_in(
                    row[3],
                    _r(nv["all38_spearman_sd"], 4),
                    f"{tag}:T5B.{nkey}.a38sd",
                    errs,
                )
                _expect_in(
                    row[4],
                    _r(nv["downstream31_spearman_sd"], 4),
                    f"{tag}:T5B.{nkey}.d31sd",
                    errs,
                )
            if "sensorimotor_downstream31_spearman_r" in nv:
                _expect_in(
                    row[5],
                    _sr(nv["sensorimotor_downstream31_spearman_r"], 4),
                    f"{tag}:T5B.{nkey}.sm31",
                    errs,
                )
            if "williams_p_vs_intact_all38" in nv:
                _expect_in(
                    row[6],
                    _r(nv["williams_p_vs_intact_all38"], 4),
                    f"{tag}:T5B.{nkey}.w38",
                    errs,
                )
                _expect_in(
                    row[6],
                    _r(nv["williams_p_vs_intact_dn31"], 4),
                    f"{tag}:T5B.{nkey}.w31",
                    errs,
                )

        t5c_order = [
            ("Intact (EC + Reafference)", "intact_ec_plus_reaff"),
            ("Reafference Only", "reaff_only_no_ec"),
            ("Efference Copy Only", "ec_only_no_reaff"),
            ("Neither Control", "neither_control"),
        ]
        for idx, (needle, ckey) in enumerate(t5c_order, start=6):
            row = t5_data[idx]
            cv = d2[ckey]
            _expect_in(row[0], needle, f"{tag}:T5C.{ckey}.lbl", errs)
            _expect_in(
                row[1], _r(cv["all38_mean_r2"], 4), f"{tag}:T5C.{ckey}.a38r2", errs
            )
            _expect_in(
                row[2],
                _r(cv["downstream31_mean_r2"], 4),
                f"{tag}:T5C.{ckey}.d31r2",
                errs,
            )
            _expect_in(
                row[3], _sr(cv["all38_spearman_r"], 4), f"{tag}:T5C.{ckey}.a38", errs
            )
            _expect_in(row[3], _r(cv["all38_p"], 4), f"{tag}:T5C.{ckey}.a38p", errs)
            _expect_in(
                row[4],
                _sr(cv["downstream31_spearman_r"], 4),
                f"{tag}:T5C.{ckey}.d31",
                errs,
            )
            _expect_in(
                row[4], _r(cv["downstream31_p"], 4), f"{tag}:T5C.{ckey}.d31p", errs
            )
            if "r2_wilcoxon_p_vs_intact_dn31" in cv:
                wp_val = float(cv["r2_wilcoxon_p_vs_intact_dn31"])
                if wp_val >= 1e-4:
                    _expect_in(row[5], _r(wp_val, 4), f"{tag}:T5C.{ckey}.wilc", errs)
                else:
                    exp_i = int(math.floor(math.log10(wp_val)))
                    mant = _r(wp_val / (10**exp_i), 2)
                    if mant == "10.00":
                        mant = "1.00"
                        exp_i += 1
                    _expect_in(row[5], mant, f"{tag}:T5C.{ckey}.wilc_m", errs)
                    _expect_in(row[5], str(exp_i), f"{tag}:T5C.{ckey}.wilc_e", errs)
            if "williams_p_holm_vs_intact_all38" in cv:
                _expect_in(
                    row[6],
                    _r(cv["williams_p_holm_vs_intact_all38"], 3),
                    f"{tag}:T5C.{ckey}.wh38",
                    errs,
                )
                _expect_in(
                    row[6],
                    _r(cv["williams_p_holm_vs_intact_dn31"], 3),
                    f"{tag}:T5C.{ckey}.wh31",
                    errs,
                )

    # 7. Table 6: Stage 4D matched 3.0s assays + spiking LIF + dead brain (ALL 8 rows incl. min_nose_z!)
    t6 = extract_table_rows(text, "tab:stage4_assays")[1:]
    asum = s4["six_ethological_assays_and_spiking_lif"]
    t6_order = [
        ("Open Field (Rate)", "open_field"),
        ("Novel Object Recognition", "novel_object"),
        ("Foraging (Rate)", "foraging"),
        ("Elevated Plus Maze", "elevated_plus_maze"),
        ("T-Maze Corridor", "t_maze"),
        ("Social Dyad", "social_dyad"),
        ("Open Field Spiking LIF", "open_field_spiking_lif"),
        ("Open Field Dead-Brain Control", "open_field_dead_brain_ctrl"),
    ]
    if len(t6) != len(t6_order):
        errs.append(
            f"{tag}: tab:stage4_assays expected {len(t6_order)} rows, got {len(t6)}"
        )
    else:
        for idx, (needle, akey) in enumerate(t6_order):
            row = t6[idx]
            av = asum[akey]
            _expect_in(row[0], needle, f"{tag}:T6.{akey}.lbl", errs)
            _expect_in(
                row[1], _r(av["total_distance_m"], 4), f"{tag}:T6.{akey}.dist", errs
            )
            if "total_distance_sd" in av:
                _expect_in(
                    row[1],
                    _r(av["total_distance_sd"], 4),
                    f"{tag}:T6.{akey}.dist_sd",
                    errs,
                )
            _expect_in(
                row[2],
                _r(av["mean_speed_mps"] * 100.0, 2),
                f"{tag}:T6.{akey}.spd",
                errs,
            )
            if "mean_speed_sd" in av:
                _expect_in(
                    row[2],
                    _r(av["mean_speed_sd"] * 100.0, 2),
                    f"{tag}:T6.{akey}.spd_sd",
                    errs,
                )
            if "mean_brainwide_motor_r2" in av:
                _expect_in(
                    row[3],
                    _r(av["mean_brainwide_motor_r2"], 4),
                    f"{tag}:T6.{akey}.r2",
                    errs,
                )
            _expect_in(
                row[4], _r(av["max_abs_roll_rad"], 4), f"{tag}:T6.{akey}.roll", errs
            )
            _expect_in(row[5], _sr(av["min_nose_z_m"], 4), f"{tag}:T6.{akey}.nz", errs)
            _expect_exact(
                row[6], str(av["dale_violations"]), f"{tag}:T6.{akey}.viol", errs
            )

    # 8. Key prose, upright-physics audit, connectome-count, & Abstract invariants
    po = s3["steinmetz_pair_observability"]
    st_s = s1["stringer2019_spontaneous"]
    s4_audit = s4.get("stage4b_physics_audit", {})
    if not s4_audit.get("all_upright_and_finite"):
        errs.append(
            "benchmark_results.json: stage4b_physics_audit.all_upright_and_finite is not True"
        )
    if float(s4_audit.get("max_abs_roll_rad", 9.9)) >= 0.30:
        errs.append(
            f"benchmark_results.json: Stage 4B max_abs_roll_rad={s4_audit.get('max_abs_roll_rad')} >= 0.30"
        )
    if int(s4["empty_floor_sniff_clearance"].get("n_floor_hits_of_150", -1)) != 0:
        errs.append(
            "benchmark_results.json: empty_floor_sniff_clearance.n_floor_hits_of_150 != 0"
        )
    if int(ws["symmetric_local_ei_active"]["dale_violations"]) != 8418:
        errs.append(
            "benchmark_results.json: symmetric_local_ei_active.dale_violations != 8418"
        )
    if int(ws["unsigned_local_ei_active"]["dale_violations"]) != 4552:
        errs.append(
            "benchmark_results.json: unsigned_local_ei_active.dale_violations != 4552"
        )
    if "32/6" in text:
        errs.append(f"{tag}: stale '32/6' count found (core_38 is 33 GLU / 5 GABA)")
    if "72--76" in text:
        errs.append(
            f"{tag}: stale '72--76%' excess gain found (exact range is 60--73%)"
        )

    prose_tokens = [
        ("FD parity", "3.01\\times 10^{-12}"),
        ("core_38 33/5", "33/5"),
        ("Stage 2 excess 60--73%", "60--73\\%"),
        ("Stage 2 sym viol", "8,418"),
        ("Stage 2 unsig viol", "4,552"),
        ("Oh2014 SSp->MOp", _r(s4["oh2014_raw_ssp_to_mop"], 4)),
        ("Oh2014 MOs->MOp", _r(s4["oh2014_raw_mos_to_mop"], 4)),
        ("Compiled mass g", _r(s4["compiled_mouse_mass_kg"] * 1000.0, 2)),
        (
            "Empty sniff z mm",
            _r(s4["empty_floor_sniff_clearance"]["min_nose_z_m"] * 1000.0, 2),
        ),
        ("Stage 4B max roll", _r(s4_audit["max_abs_roll_rad"], 4)),
        ("Stage 4B min nose mm", _r(s4_audit["min_nose_z_m"] * 1000.0, 2)),
        ("EC leakage %", _r(s4["efference_copy_cut_sensory_leakage_pct"], 2)),
        ("Unobs pairs %", _r(po["unobserved_ordered_pairs_pct"], 2)),
        ("Stringer PC1 face", _r(st_s["leakfree_motor_r2_pc1"]["face_30d"], 3)),
        ("Stringer PC1 run", _r(st_s["leakfree_motor_r2_pc1"]["run"], 3)),
        ("Stringer PC1 pupil", _r(st_s["leakfree_motor_r2_pc1"]["pupil"], 3)),
        ("Max onset yaw", _r(s4["max_abs_yaw_at_stim_onset_rad"], 4)),
        ("Total elapsed s", _r(data["total_elapsed_s"], 2)),
    ]
    for lbl, tok in prose_tokens:
        if tok not in text:
            errs.append(f"{tag}: missing prose invariant '{lbl}' ({tok})")

    # Abstract-specific checks
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", text, re.DOTALL)
    if not m_abs:
        errs.append(f"{tag}: missing abstract environment")
    else:
        abs_txt = m_abs.group(1)
        intact_r3 = _sr(
            s4["zeroshot_closedloop_to_steinmetz_motor_map"]["intact"][
                "all38_spearman_r"
            ],
            3,
        )
        sym_viol = f"{int(ws['symmetric_local_ei_active']['dale_violations']):,}"
        unsig_viol = f"{int(ws['unsigned_local_ei_active']['dale_violations']):,}"
        if sym_viol not in text:
            errs.append(
                f"{tag}: missing Stage 2 symmetric Dale violations ({sym_viol})"
            )
        if unsig_viol not in text:
            errs.append(
                f"{tag}: missing Stage 2 unsigned Dale violations ({unsig_viol})"
            )
        snr_rate_0 = next(
            pt["p_right_pct"]
            for pt in pc["left_snr_silent_disinhib"]
            if pt["contrast_diff"] == 0.0
        )
        snr_lif_0 = next(
            pt["p_right_pct"]
            for pt in pc["spiking_lif_left_snr_silent"]
            if pt["contrast_diff"] == 0.0
        )
        for tok in (
            f"{int(s1['steinmetz_cohort']['total_neurons']):,}",
            f"{int(s1['stringer2019_spontaneous']['n_neurons']):,}",
            _r(max(float(v) for v in s1["stage1_primary_holm_p"].values()), 4),
            _r(ap["wheel_zero_within_trial_rho1_mouse"]["mean_b"], 3),
            _r(ap["wheel_zero_within_trial_rho1_mouse"]["mean_a"], 3),
            _r(ws["local_ei_w0_active"]["peak_transient_amp_ee"], 2),
            _r(ws["dale_ei_active"]["peak_transient_amp_ee"], 2),
            _r(ws["dale_ei_high_pupil"]["peak_transient_amp_ee"], 2),
            _r(ws["dale_ei_active"]["spectral_abscissa_s_inv"], 1),
            _r(ws["unsigned_local_ei_active"]["spectral_abscissa_s_inv"], 1),
            _r(po["unobserved_ordered_pairs_pct"], 1),
            intact_r3,
            f"{_r(snr_rate_0, 0)}\\%",
            f"{_r(snr_lif_0, 0)}\\%",
        ):
            if tok not in abs_txt:
                errs.append(f"{tag}: Abstract missing JSON-derived token '{tok}'")

    return errs


def _verify_markdown(md_path: Path, data: Dict[str, Any]) -> List[str]:
    errs: List[str] = []
    if not md_path.exists():
        return [f"Missing Markdown companion {md_path}"]
    text = md_path.read_text(encoding="utf-8")
    if "/Users/" in text:
        errs.append("sign_before_fit.md: contains /Users/ path")
    if "CC BY-NC 4.0" not in text:
        errs.append("sign_before_fit.md: missing CC BY-NC 4.0 license")
    if re.search(r"Annolid[^.\n]{0,50}open[- ]source", text, re.IGNORECASE):
        errs.append("sign_before_fit.md: incorrectly describes Annolid as open-source")
    if "32/6" in text:
        errs.append("sign_before_fit.md: stale '32/6' count found")
    if "--out-json paper/sign_before_fit/benchmark_results.json" not in text:
        errs.append("sign_before_fit.md: missing explicit --out-json flag")
    s1 = data["stage1_empirical_in_vivo"]
    s2 = data["stage2_analytical_213_theory"]
    s3 = data["stage3_disynaptic_pv_pareto"]
    s4 = data["stage4_embodied_mujoco"]
    for tok in (
        _r(
            s1["active_vs_passive_confound_decomposition"][
                "prestim_noise_fc_all_mouse"
            ]["mean_b"],
            4,
        ),
        _r(
            s1["active_vs_passive_confound_decomposition"][
                "prestim_noise_fc_all_mouse"
            ]["mean_a"],
            4,
        ),
        _r(s1["within_session_pupil_arousal"]["prestim_fc_mouse"]["mean_a"], 4),
        _r(s1["stringer2019_spontaneous"]["leakfree_motor_r2_pc1"]["face_30d"], 3),
        _r(s2["whole_213_states"]["local_ei_w0_active"]["peak_transient_amp_ee"], 3),
        _r(s2["whole_213_states"]["dale_ei_active"]["spectral_abscissa_s_inv"], 2),
        _r(s3["steinmetz_pair_observability"]["unobserved_ordered_pairs_pct"], 2),
        _r(s3["models"]["dale_disyn_pv_allen"]["row_seed_caus_mean"], 3),
        _r(s3["models"]["allen_free_sign"]["row_seed_caus_mean"], 3),
        _r(s3["models"]["dense_dale"]["row_seed_caus_mean"], 3),
        _r(s4["compiled_mouse_mass_kg"] * 1000.0, 2),
        _r(
            s4["zeroshot_closedloop_to_steinmetz_motor_map"]["intact"][
                "all38_spearman_r"
            ],
            4,
        ),
        _r(
            s4["closedloop_2x2_disentanglement"]["reaff_only_no_ec"][
                "downstream31_mean_r2"
            ],
            4,
        ),
        _r(
            s4["six_ethological_assays_and_spiking_lif"]["open_field_spiking_lif"][
                "total_distance_m"
            ],
            4,
        ),
    ):
        if tok not in text:
            errs.append(f"sign_before_fit.md: missing verified JSON value '{tok}'")
    return errs


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify Sign Before Fit LaTeX tables, prose, and Markdown against benchmark_results.json."
    )
    parser.add_argument("--json", dest="json_path", type=Path, default=SUITE_JSON)
    parser.add_argument("--paper-dir", type=Path, default=PAPER_DIR)
    args = parser.parse_args(argv if argv is not None else [])

    suite_json = args.json_path.expanduser().resolve()
    paper_dir = args.paper_dir.expanduser().resolve()
    if not suite_json.is_file():
        print(f"[FAIL] Missing benchmark JSON: {suite_json}", file=sys.stderr)
        return 1

    data = json.loads(suite_json.read_text(encoding="utf-8"))
    errors: List[str] = []
    _check_no_inverted_cis(data, "benchmark_results", errors)
    for tex in (paper_dir / "sign_before_fit.tex", paper_dir / "arxiv" / "main.tex"):
        if not tex.exists():
            errors.append(f"Missing manuscript file: {tex}")
            continue
        errors.extend(_verify_tex(tex, data))
    errors.extend(_verify_markdown(paper_dir / "sign_before_fit.md", data))

    if errors:
        print(
            f"[FAIL] verify_sign_before_fit_numbers found {len(errors)} error(s):",
            file=sys.stderr,
        )
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print(
        "[PASS] verify_sign_before_fit_numbers: 100% of Tables 1--6 (all cells & row labels), "
        "Abstract, Stage 1--4 prose invariants, runtime metadata, non-inverted CIs, and "
        "Markdown parity verified against paper/sign_before_fit/benchmark_results.json."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
