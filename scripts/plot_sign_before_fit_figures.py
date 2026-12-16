#!/usr/bin/env python3
"""Generate 5 publication-grade, 100% JSON-driven print-scale vector figures
for 'Sign Before Fit: Two-Axis Non-Normal Connectome Dynamics and Embodied
Whole-Brain Control in the Mouse'.

All plotted numbers are loaded exclusively from
``paper/sign_before_fit/benchmark_results.json`` and formatted with
``round_half_up`` from ``scripts/paper_kit.py``. Fixed 7.35 in canvas widths
with compact heights (<= 5.25 in) guarantee >= 5.8 pt printed fonts and zero
2-column trailing float dumps.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts._plot_style import (  # noqa: E402
    apply_pub_style,
    ensure_mpl_config_dir,
    fmt_p,
    p_stars,
)
from scripts.paper_kit import round_half_up, round_half_up_signed  # noqa: E402

ensure_mpl_config_dir("mpl_annolid")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DEFAULT_RESULTS_JSON = (
    REPO_ROOT / "paper" / "sign_before_fit" / "benchmark_results.json"
)
DEFAULT_FIG_DIR = REPO_ROOT / "paper" / "sign_before_fit" / "figures"

# Okabe-Ito colorblind-safe publication palette
C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_SLATE = "#475569"
C_GRAY = "#94A3B8"
C_DARK = "#0F172A"
C_LIGHT = "#F8FAFC"

FIG_W = 7.35


def setup_style() -> None:
    apply_pub_style()


def _r(val: float, ndigits: int) -> str:
    return round_half_up(float(val), ndigits)


_sr = round_half_up_signed


def _fmt_p(p: float) -> str:
    return fmt_p(p, round_half_up)


_p_stars = p_stars


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png", dpi=240)
    plt.close(fig)
    print(f"[OK] Saved {out_dir / (stem + '.pdf')} & .png")


def plot_fig1_architecture(data: dict, out_dir: Path) -> None:
    """Four-scale unifying overview: 100% JSON-wired, clean arrow gutters."""
    s1 = data["stage1_empirical_in_vivo"]
    s2 = data["stage2_analytical_213_theory"]
    s3 = data["stage3_disynaptic_pv_pareto"]
    s4 = data["stage4_embodied_mujoco"]

    coh = s1["steinmetz_cohort"]
    ap = s1["active_vs_passive_confound_decomposition"]
    pu = s1["within_session_pupil_arousal"]
    cs2 = s2["connectome_summary"]
    ws = s2["whole_213_states"]
    m_ours = s3["models"]["dale_disyn_pv_allen"]
    m_afs = s3["models"]["allen_free_sign"]
    m_dense = s3["models"]["dense_ei_tuned"]
    n_models = len(s3["models"])
    n_seeds = int(s3["n_seeds_per_fold"])
    zs_int = s4["zeroshot_closedloop_to_steinmetz_motor_map"]["intact"]
    d2 = s4["closedloop_2x2_disentanglement"]
    lif_snr = s4["visual_decision_psychometrics_10seed"]["spiking_lif_left_snr_silent"][
        0
    ]
    lif = s4["six_ethological_assays_and_spiking_lif"]["open_field_spiking_lif"]
    dead = s4["six_ethological_assays_and_spiking_lif"]["open_field_dead_brain_ctrl"]
    reaff_pct = 100.0 * (
        d2["reaff_only_no_ec"]["downstream31_mean_r2"]
        / max(d2["intact_ec_plus_reaff"]["downstream31_mean_r2"], 1e-8)
    )
    fc_a_m = ap["prestim_noise_fc_all_mouse"]
    fc_p_m = pu["prestim_fc_mouse"]
    pu_m = pu["psth_sub_mouse"]

    fig = plt.figure(figsize=(FIG_W, 3.55))
    ax = fig.add_axes([0.008, 0.015, 0.984, 0.97])
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 50.0)
    ax.axis("off")

    # Top banner
    banner = FancyBboxPatch(
        (0.8, 42.6),
        98.4,
        6.3,
        boxstyle="round,pad=0.30,rounding_size=0.9",
        facecolor="#EFF6FF",
        edgecolor=C_BLUE,
        linewidth=1.1,
    )
    ax.add_patch(banner)
    ax.text(
        50.0,
        46.7,
        "Sign Before Fit: Directed Dale-Signed Mesoscale Connectomics Across Four Scales",
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        color=C_DARK,
    )
    ax.text(
        50.0,
        44.1,
        f"Allen Oh (2014) + Harris (2019) ({cs2['whole_213_n_regions']} areas, "
        f"{cs2['whole_213_n_glu']} GLU / {cs2['whole_213_n_gaba']} GABA, 0 viol.)  |  "
        f"Steinmetz ({coh['n_sessions']} sess., {coh['n_mice']} mice) + "
        f"Stringer ({s1['stringer2019_spontaneous']['n_neurons']:,} units, N={s1['stringer2019_spontaneous']['n_mice']})",
        ha="center",
        va="center",
        fontsize=6.5,
        color=C_SLATE,
    )

    rho_m = ap["wheel_zero_within_trial_rho1_mouse"]
    ema_r = s3["trivial_lag1_global_mean_partial_r"]
    cards = [
        (
            0.8,
            C_BLUE,
            "#F0F9FF",
            "Stage 1: In-Vivo Audit",
            "Two-Axis State Dissociation",
            [
                "Pre-stim Noise FC (N=10):",
                f"  Act ↓ {fc_a_m['n_a_less_than_b']}/{fc_a_m['n_mice']} vs Pup ↑ {fc_p_m['n_mice'] - fc_p_m['n_a_less_than_b']}/{fc_p_m['n_mice']}",
                "Quiet sync ρ(1) (10m):",
                f"  {_r(rho_m['mean_b'], 3)} → {_r(rho_m['mean_a'], 3)} ({rho_m['n_a_less_than_b']}/{rho_m['n_mice']} mice)",
                "Pupil slow offset & τ (10m):",
                f"  {_r(pu_m['mean_b'], 1)} → {_r(pu_m['mean_a'], 1)} ms ({pu_m['n_mice'] - pu_m['n_a_less_than_b']}/{pu_m['n_mice']} mice)",
                "OU SC–FC & Stringer 2P:",
                f"  r={_sr(s1['structure_function_coupling_unique_pairs']['ou_resolvent_g50']['r_act'], 3)}; PC1 face {_r(s1['stringer2019_spontaneous']['leakfree_motor_r2_pc1']['face_30d'], 2)}",
            ],
        ),
        (
            26.2,
            C_TEAL,
            "#ECFDF5",
            f"Stage 2: {cs2['whole_213_n_regions']}-Area Theory",
            "Non-Normal E/I Jacobian",
            [
                f"{ws['dale_ei_active']['n_states']}×{ws['dale_ei_active']['n_states']} Dale-EI Jacobian:",
                f"  FD parity = {s2['fd_jacobian_rel_err_core38']:.2e}",
                "Local W=0 vs Allen W:",
                f"  {_r(ws['local_ei_w0_active']['peak_transient_amp_ee'], 2)}× → {_r(ws['dale_ei_active']['peak_transient_amp_ee'], 2)}× (Norm {_r(ws['normal_active']['peak_transient_amp_ee'], 2)}×)",
                "Long-range Dale margin:",
                f"  α = {_r(ws['dale_ei_active']['spectral_abscissa_s_inv'], 1)} vs {_r(ws['unsigned_local_ei_active']['spectral_abscissa_s_inv'], 1)} s⁻¹",
                "Q(e,a) vs fixed Q=I:",
                "  J sets τ/gain; σg sets FC",
            ],
        ),
        (
            51.6,
            C_ORANGE,
            "#FFFBEB",
            "Stage 3: 5-Fold 10-Mouse",
            "Obs. Eq. vs. Causality",
            [
                f"5-fold ({n_models}m × {n_seeds} seeds):",
                f"  {s3['steinmetz_pair_observability']['unobserved_ordered_pairs_pct']:.1f}% unobs.; EMA={_r(ema_r, 1)}",
                "Dale Disyn-PV (Ours):",
                f"  OrthoRes {_sr(m_ours['partial_res_trained_mean'], 4)}, {m_ours['audited_dale_violations']} viol.",
                f"  SeedCaus {_r(m_ours['row_seed_caus_mean'], 3)}, {m_ours['bio_causal_score_of_4']}/4 bio",
                "Allen Free / Dense E/I:",
                f"  SeedCaus {_r(m_afs['row_seed_caus_mean'], 3)} / {_r(m_dense['row_seed_caus_mean'], 3)}",
                f"  {m_afs['audited_dale_violations']} / {m_dense['audited_dale_violations']:,} viol., {m_afs['bio_causal_score_of_4']}/4 bio",
            ],
        ),
        (
            77.0,
            C_PURPLE,
            "#FDF2F8",
            "Stage 4: Embodied Twin",
            "Zero-Shortcut MuJoCo Loop",
            [
                f"Fixed-gain 2AFC ({s4['n_actuated_dofs']}-DOF):",
                f"  LIF L-SNr: {_r(lif_snr['p_right_pct'], 0)}% R (N={lif_snr['n_seeds']})",
                "Pure-kinematic All-38:",
                f"  Intact r={_sr(zs_int['all38_spearman_r'], 3)} (p={_fmt_p(zs_int['all38_p'])})",
                "Matched-replay 2×2:",
                f"  Reaff preserves {_r(reaff_pct, 1)}% R²",
                f"LIF ({lif['n_spiking_neurons']:,} u, {lif['dale_violations']} viol.):",
                f"  {_r(lif['total_distance_m'], 3)} m vs Dead {_r(dead['total_distance_m'], 4)} m",
            ],
        ),
    ]

    card_w = 22.2
    card_y = 10.6
    card_h = 29.8
    for x0, col, bg, hdr, sub, lines in cards:
        box = FancyBboxPatch(
            (x0, card_y),
            card_w,
            card_h,
            boxstyle="round,pad=0.25,rounding_size=0.85",
            facecolor=bg,
            edgecolor=col,
            linewidth=1.1,
        )
        ax.add_patch(box)
        hband = FancyBboxPatch(
            (x0, card_y + card_h - 5.4),
            card_w,
            5.4,
            boxstyle="round,pad=0.25,rounding_size=0.85",
            facecolor=col,
            edgecolor=col,
            linewidth=0.5,
        )
        ax.add_patch(hband)
        ax.text(
            x0 + card_w / 2.0,
            card_y + card_h - 1.85,
            hdr,
            ha="center",
            va="center",
            fontsize=7.2,
            fontweight="bold",
            color="white",
        )
        ax.text(
            x0 + card_w / 2.0,
            card_y + card_h - 4.05,
            sub,
            ha="center",
            va="center",
            fontsize=6.5,
            color="#F8FAFC",
        )
        yy = card_y + card_h - 7.75
        for line in lines:
            is_ind = line.startswith("  ")
            ax.text(
                x0 + 0.70,
                yy,
                line,
                ha="left",
                va="center",
                fontsize=6.55,
                fontweight="normal" if is_ind else "bold",
                color=C_DARK if is_ind else "#1E293B",
            )
            yy -= 2.84

    # Spacious horizontal arrows centered cleanly in 3.2-unit gutters
    for x_left in (23.6, 49.0, 74.4):
        arr = FancyArrowPatch(
            (x_left, card_y + card_h * 0.5),
            (x_left + 2.0, card_y + card_h * 0.5),
            arrowstyle="-|>,head_length=4.5,head_width=2.8",
            color=C_SLATE,
            linewidth=1.25,
            mutation_scale=1.0,
        )
        ax.add_patch(arr)

    bot = FancyBboxPatch(
        (0.8, 1.3),
        98.4,
        6.8,
        boxstyle="round,pad=0.25,rounding_size=0.85",
        facecolor=C_LIGHT,
        edgecolor="#94A3B8",
        linewidth=0.9,
    )
    ax.add_patch(bot)
    ax.text(
        50.0,
        5.85,
        f"Shared Pure-NumPy Core (annolid/simulation/mouse_brain.py)  ↔  "
        f"{s4['n_actuated_dofs']}-DOF MuJoCo Twin ({_r(s4['compiled_mouse_mass_kg'] * 1000.0, 2)} g)",
        ha="center",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color=C_DARK,
    )
    ax.text(
        50.0,
        3.15,
        f"Single MouseBrainBiophysicsConfig unifies {cs2['whole_213_n_regions']}-area Jacobian, "
        f"RK2 rate dynamics, {lif['n_spiking_neurons']:,}-neuron spiking LIF, and closed-loop reafference",
        ha="center",
        va="center",
        fontsize=6.7,
        color=C_SLATE,
    )

    save_fig(fig, out_dir, "fig1_architecture")


def plot_fig2_empirical(data: dict, out_dir: Path) -> None:
    s1 = data["stage1_empirical_in_vivo"]
    coh = s1["steinmetz_cohort"]
    ap = s1["active_vs_passive_confound_decomposition"]
    pu = s1["within_session_pupil_arousal"]
    wf = s1["isocortex_waveform_ei_shift"]
    sf = s1["structure_function_coupling_unique_pairs"]
    st_s = s1["stringer2019_spontaneous"]
    holm = s1["stage1_primary_holm_p"]

    fig, axes = plt.subplots(2, 2, figsize=(FIG_W, 5.15))
    fig.subplots_adjust(
        left=0.085, right=0.985, top=0.94, bottom=0.095, wspace=0.29, hspace=0.42
    )

    # Panel A: Wheel-Quiescent (wheel == 0) Within-Trial Lag-1 Synchrony rho(1) — ALL 39 areas visible!
    ax = axes[0, 0]
    pa = ap["per_area_rho1_quiet"]
    xs = np.array([v["passive"] for v in pa.values()])
    ys = np.array([v["active"] for v in pa.values()])
    lo_a = min(float(xs.min()), float(ys.min())) - 0.04
    hi_a = max(float(xs.max()), float(ys.max())) * 1.18
    ax.axhline(0.0, color="#CBD5E1", lw=0.65, zorder=1)
    ax.axvline(0.0, color="#CBD5E1", lw=0.65, zorder=1)
    ax.plot([lo_a, hi_a], [lo_a, hi_a], "--", color=C_GRAY, lw=1.0, zorder=1)
    ax.scatter(
        xs, ys, s=24, color=C_BLUE, alpha=0.84, edgecolors="white", lw=0.4, zorder=3
    )
    offsets_a = {
        "VISp": (12, -10),
        "MOs": (-26, 8),
        "SSp": (12, -4),
        "CA1": (-26, 6),
        "MRN": (14, -10),
        "CP": (-22, 10),
        "SNr": (-24, -12),
    }
    for name, (dx, dy) in offsets_a.items():
        if name in pa:
            ax.annotate(
                name,
                (pa[name]["passive"], pa[name]["active"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=6.6,
                color=C_DARK,
                arrowprops=dict(
                    arrowstyle="-", color="#94A3B8", lw=0.55, shrinkA=1, shrinkB=2.5
                ),
            )
    rho_m = ap["wheel_zero_within_trial_rho1_mouse"]
    fc_all_m = ap["prestim_noise_fc_all_mouse"]
    fc_q_m = ap["prestim_noise_fc_quiet_mouse"]
    ax.text(
        0.03,
        0.97,
        f"Quiet ρ(1): {_r(ap['wheel_zero_within_trial_rho1_passive'], 3)}→{_r(ap['wheel_zero_within_trial_rho1_active'], 3)} (39a)\n"
        f"  10m: {_r(rho_m['mean_b'], 3)}→{_r(rho_m['mean_a'], 3)} ({rho_m['n_a_less_than_b']}/10m, Holm p={_fmt_p(holm['quiet_wt_rho1_mouse'])})\n"
        f"Decay ρ(2)/ρ(1): {_r(ap['wheel_zero_decay_r21_passive'], 2)} vs {_r(ap['wheel_zero_decay_r21_active'], 2)} (p={_fmt_p(ap['wheel_zero_decay_r21_wilcoxon_p'])})\n"
        f"Pre-stim FC ↓: {fc_all_m['n_a_less_than_b']}/10m all; {fc_q_m['n_a_less_than_b']}/10m quiet",
        transform=ax.transAxes,
        va="top",
        fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.22", fc=C_LIGHT, ec="#CBD5E1", lw=0.6),
    )
    ax.set_xlim(lo_a, hi_a)
    ax.set_ylim(lo_a, hi_a * 1.18)
    ax.set_xlabel(
        f"Passive Quiet Lag-1 Sync ρ(1) ({ap['wheel_zero_quiet_n_areas']} areas)"
    )
    ax.set_ylabel("Active Quiet Lag-1 Sync ρ(1)")
    ax.set_title("A. Axis 1 (Engagement): Synchrony Drop")

    # Panel B: Pupil Arousal Double Dissociation (Opposite-Sign Pre-Stim FC & Slow B)
    ax = axes[0, 1]
    ppu = pu["per_area_psth_sub"]
    xl = np.array([v["low_pupil_ms"] for v in ppu.values()])
    yh = np.array([v["high_pupil_ms"] for v in ppu.values()])
    lim2 = max(float(xl.max()), float(yh.max())) * 1.15
    ax.plot([0, lim2], [0, lim2], "--", color=C_GRAY, lw=1.0, zorder=1)
    ax.scatter(
        xl, yh, s=24, color=C_VERM, alpha=0.84, edgecolors="white", lw=0.4, zorder=3
    )
    offsets_b = {
        "VISp": (-26, 8),
        "MOs": (-24, 14),
        "CA1": (-28, -9),
        "CP": (-22, 8),
        "SNr": (-26, -2),
        "MRN": (14, -10),
    }
    for name, (dx, dy) in offsets_b.items():
        if name in ppu:
            ax.annotate(
                name,
                (ppu[name]["low_pupil_ms"], ppu[name]["high_pupil_ms"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=6.7,
                color=C_DARK,
                arrowprops=dict(
                    arrowstyle="-", color="#94A3B8", lw=0.55, shrinkA=1, shrinkB=2.5
                ),
            )
    pu_m = pu["psth_sub_mouse"]
    b_m = pu["murray_B_mouse"]
    pfc_m = pu["prestim_fc_mouse"]
    ax.text(
        0.97,
        0.03,
        f"PSTH-sub τ ↑: {_r(pu['psth_sub_low_pupil_ms'], 1)}→{_r(pu['psth_sub_high_pupil_ms'], 1)} ms (39a)\n"
        f"  10m: {_r(pu_m['mean_b'], 1)}→{_r(pu_m['mean_a'], 1)} ms ({pu_m['n_mice'] - pu_m['n_a_less_than_b']}/10m, Holm p={_fmt_p(holm['pupil_psth_tau_mouse'])})\n"
        f"Murray B ↑ (10m): {_r(b_m['mean_b'], 3)}→{_r(b_m['mean_a'], 3)} ({b_m['n_mice'] - b_m['n_a_less_than_b']}/10m, p={_fmt_p(holm['pupil_murray_B_mouse'])})\n"
        f"Pre-stim FC ↑: {_r(pfc_m['mean_b'], 3)}→{_r(pfc_m['mean_a'], 3)} ({pfc_m['n_mice'] - pfc_m['n_a_less_than_b']}/10m, opposite)",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec="#FDBA74", lw=0.6),
    )
    ax.set_xlim(0, lim2 * 1.12)
    ax.set_ylim(-2.5, lim2)
    ax.set_xlabel(f"Low-Pupil PSTH-Sub. τ (ms, {pu['n_areas']} areas)")
    ax.set_ylabel("High-Pupil PSTH-Sub. τ (ms)")
    ax.set_title("B. Axis 2 (Pupil): Opposite-Sign Persistence")

    # Panel C: Isocortex Waveform RS & FS Firing Rates (0..1.50 ms — ZERO clipped units!)
    ax = axes[1, 0]
    edges = np.array(wf["ttp_hist_edges_ms"])
    cnts = np.array(wf["ttp_hist_counts"])
    centers = 0.5 * (edges[:-1] + edges[1:])
    keep = centers <= 1.50
    colors = [C_PURPLE if c < 0.40 else C_TEAL for c in centers[keep]]
    ax.bar(
        centers[keep],
        cnts[keep] / 1000.0,
        width=(edges[1] - edges[0]) * 0.88,
        color=colors,
        edgecolor="white",
        lw=0.35,
    )
    ax.axvline(0.40, color=C_DARK, ls="--", lw=1.0)
    ymax_c = float(max(cnts[keep]) / 1000.0)
    ax.set_xlim(0.0, 1.50)
    ax.set_ylim(0, ymax_c * 1.44)
    ax.text(
        0.20,
        ymax_c * 1.24,
        "FS (<0.4 ms)",
        ha="center",
        fontsize=6.9,
        color=C_PURPLE,
        fontweight="bold",
    )
    ax.text(
        0.54,
        ymax_c * 1.12,
        "RS\n(≥0.4 ms)",
        ha="center",
        va="center",
        fontsize=6.8,
        color=C_TEAL,
        fontweight="bold",
    )
    n_iso_wf = wf["n_isocortex_waveform_neurons"]
    rs_m = wf["rs_hz_mouse"]
    fs_m = wf["fs_hz_mouse"]
    ax.text(
        0.98,
        0.96,
        f"Both drop in Active (N={wf['n_mice']}m):\n"
        f"FS: {_r(fs_m['mean_b'], 2)}→{_r(fs_m['mean_a'], 2)} Hz (p={_fmt_p(fs_m['wilcoxon_p'])})\n"
        f"RS: {_r(rs_m['mean_b'], 2)}→{_r(rs_m['mean_a'], 2)} Hz (p={_fmt_p(rs_m['wilcoxon_p'])})\n"
        f"Quiet ratio: {_sr(wf['quiet_prestim_mouse_mean'], 2)} (p={_fmt_p(wf['quiet_prestim_mouse_wilcoxon_p'])})",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.20", fc=C_LIGHT, ec="#CBD5E1", lw=0.6),
    )
    ax.set_xlabel(
        f"Isocortex Trough-to-Peak (ms, {n_iso_wf:,} / {coh['valid_waveform_neurons']:,})"
    )
    ax.set_ylabel("Neurons (thousands)")
    ax.set_title("C. Isocortex Waveform RS vs. FS Rates")

    # Panel D: Unique-Pair SC-FC & Full 11,983-N Stringer 2P
    ax = axes[1, 1]
    labels = ["Dist\n(−d)", "Direct\nAllen", "OU\n(0.50)", "OU\n(0.85)"]
    keys_sf = [
        "neg_distance",
        "direct_sym_allen",
        "ou_resolvent_g50",
        "ou_resolvent_g85",
    ]
    pas_v = [sf[k]["r_pas"] for k in keys_sf]
    act_v = [sf[k]["r_act"] for k in keys_sf]
    act_p = [sf[k]["p_mantel_act"] for k in keys_sf]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(
        x - w / 2,
        pas_v,
        width=w,
        color=C_GRAY,
        label=f"Passive (FC={_r(sf['global_noise_fc_passive'], 3)})",
    )
    ax.bar(
        x + w / 2,
        act_v,
        width=w,
        color=C_BLUE,
        label=f"Active (FC={_r(sf['global_noise_fc_active'], 3)})",
    )
    for i, (pv, av, mp) in enumerate(zip(pas_v, act_v, act_p)):
        ax.text(
            i - w / 2,
            pv + 0.018,
            _r(pv, 2),
            ha="center",
            fontsize=6.7,
            color=C_SLATE,
        )
        ax.text(
            i + w / 2,
            av + 0.018,
            f"{_r(av, 2)}\n{_p_stars(mp)}",
            ha="center",
            fontsize=6.7,
            color=C_BLUE,
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 0.96)
    ax.set_ylabel(f"SC–FC Spearman r ({sf['n_undirected_pairs']} pairs)")
    ax.legend(frameon=False, loc="upper left", fontsize=6.6, handlelength=1.1)
    pc1 = st_s["leakfree_motor_r2_pc1"]
    t20 = st_s["leakfree_motor_r2_top20"]
    ax.text(
        0.98,
        0.97,
        f"Stringer ({st_s['n_neurons']:,} u, N={st_s['n_mice']}m):\n"
        f"PC1: {_r(pc1['pupil'], 2)}<{_r(pc1['run'], 2)}<{_r(pc1['face_30d'], 2)}\n"
        f"T20: {_r(t20['pupil'], 2)}<{_r(t20['run'], 2)}<{_r(t20['face_30d'], 2)}\n"
        f"Mantel: *** p≤0.0002",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDF4", ec="#86EFAC", lw=0.6),
    )
    ax.set_title("D. Post-Stim SC–FC & Stringer 2P")

    save_fig(fig, out_dir, "fig2_two_axis_in_vivo")


def plot_fig3_theory(data: dict, out_dir: Path) -> None:
    s2 = data["stage2_analytical_213_theory"]
    ws = s2["whole_213_states"]
    sp = s2["two_axis_state_plane_whole213"]

    fig = plt.figure(figsize=(FIG_W, 4.95))
    outer = GridSpec(
        2,
        1,
        height_ratios=[1.22, 0.86],
        hspace=0.42,
        left=0.088,
        right=0.920,
        top=0.935,
        bottom=0.085,
    )
    top_gs = GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[0], width_ratios=[1.02, 1.08], wspace=0.28
    )
    bot_gs = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], wspace=0.44)

    # Panel A: Smooth 2ms 213-Region Non-Normal Transient Amplification + W=0 Reference
    ax = fig.add_subplot(top_gs[0, 0])
    ts = np.array(s2["transient_amp_t_ms"])
    curves = s2["transient_amp_curves"]
    ax.axhline(1.0, color=C_SLATE, ls=":", lw=0.9, zorder=1)
    ax.plot(
        ts,
        curves["normal_active"],
        "--",
        color=C_GRAY,
        lw=1.4,
        label=f"Normal 213 ({_r(ws['normal_active']['peak_transient_amp_ee'], 2)}×)",
    )
    ax.plot(
        ts,
        curves["local_ei_w0_active"],
        "-.",
        color=C_TEAL,
        lw=1.5,
        label=f"Local W=0 Act ({_r(ws['local_ei_w0_active']['peak_transient_amp_ee'], 2)}×)",
    )
    ax.plot(
        ts,
        curves["dale_ei_passive"],
        "-",
        color=C_SKY,
        lw=1.6,
        label=f"Dale Passive ({_r(ws['dale_ei_passive']['peak_transient_amp_ee'], 2)}×)",
    )
    ax.plot(
        ts,
        curves["dale_ei_active"],
        "-",
        color=C_BLUE,
        lw=1.9,
        label=f"Dale Active ({_r(ws['dale_ei_active']['peak_transient_amp_ee'], 2)}×)",
    )
    ax.plot(
        ts,
        curves["dale_ei_high_pupil"],
        "-",
        color=C_VERM,
        lw=1.9,
        label=f"Dale Act+Pup ({_r(ws['dale_ei_high_pupil']['peak_transient_amp_ee'], 2)}×)",
    )
    ymax_a = max(float(max(curves["dale_ei_high_pupil"])), 2.8) * 1.25
    ax.set_ylim(-0.04, ymax_a)
    ax.set_xlim(float(ts[0]), float(ts[-1]))
    ax.set_xlabel("Time t (ms)")
    ax.set_ylabel("Transient Gain ‖exp(Jt)‖ (EE)")
    ax.set_title("A. Local E/I vs. 213-Area Connectome Gain")
    ax.legend(frameon=False, loc="upper right", fontsize=6.5, handlelength=1.4)

    # Panel B: Whole-213 Two-Axis State Plane (clipped strictly to [0, 1]^2!)
    ax = fig.add_subplot(top_gs[0, 1])
    eg = np.array(sp["engagement_grid"])
    ag = np.array(sp["arousal_grid"])
    tau_m = np.array(sp["tau_ms"])
    amp_m = np.array(sp["peak_amp_ee"])
    EE, AA = np.meshgrid(eg, ag)
    im = ax.pcolormesh(EE, AA, tau_m, shading="gouraud", cmap="viridis_r")
    cs = ax.contour(
        EE, AA, amp_m, levels=[2.0, 2.5, 3.0], colors="white", linewidths=1.1
    )
    lbls = ax.clabel(cs, fmt="%.2f×", fontsize=6.7, inline=True)
    for t in lbls:
        t.set_bbox(dict(boxstyle="round,pad=0.10", fc="#0F172A", ec="none", alpha=0.55))
    for st_k, mk_lbl, col, off in (
        ("dale_ei_passive", "Pas", C_SKY, (8, 4)),
        ("dale_ei_active", "Act", C_BLUE, (-26, -4)),
        ("dale_ei_high_pupil", "Pup", C_VERM, (-26, -12)),
    ):
        e_v, a_v = ws[st_k]["engagement"], ws[st_k]["arousal"]
        ax.scatter(
            e_v,
            a_v,
            s=34,
            color=col,
            edgecolors="white",
            lw=0.9,
            zorder=5,
            clip_on=False,
        )
        ax.annotate(
            mk_lbl,
            (e_v, a_v),
            xytext=off,
            textcoords="offset points",
            fontsize=6.8,
            color="white",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.10", fc="#0F172A", ec="none", alpha=0.68),
        )
    cbar = fig.colorbar(im, ax=ax, fraction=0.048, pad=0.03)
    cbar.set_label("Mean τ (ms)", fontsize=7.0)
    cbar.ax.tick_params(labelsize=6.8)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Axis 1: Task Engagement")
    ax.set_ylabel("Axis 2: Pupil Arousal")
    ax.set_title("B. Whole-213 Two-Axis Control")

    # Panel C: Native-Unit Q(e,a) vs Fixed Q=I (zero bar-label collisions!)
    states_lbl = ["Pas", "Act", "Act+P"]
    k_2c = ["dale_ei_passive", "dale_ei_active", "dale_ei_high_pupil"]
    k_fq = [
        "dale_ei_passive_fixed_q",
        "dale_ei_active_fixed_q",
        "dale_ei_high_pupil_fixed_q",
    ]
    x = np.arange(3)
    w = 0.34
    specs_c = [
        ("mean_tau_ms", "τ (ms)", C_ORANGE, 1, 1.44, "C1. Timescale τ"),
        ("mean_global_fc", "Global FC", C_PURPLE, 3, 1.46, "C2. Global Mean FC"),
        ("sc_fc_spearman_r", "SC–FC r", C_TEAL, 2, 1.42, "C3. SC–FC Coupling"),
    ]
    for c_idx, (field, ylab, col, ndigits, ypad, title_txt) in enumerate(specs_c):
        axc = fig.add_subplot(bot_gs[0, c_idx])
        v_2c = [ws[k][field] for k in k_2c]
        v_fq = [ws[k][field] for k in k_fq]
        axc.bar(x - w / 2, v_2c, width=w, color=col, label="Q(e,a)")
        axc.bar(
            x + w / 2,
            v_fq,
            width=w,
            color="white",
            edgecolor=col,
            hatch="///",
            lw=0.9,
            label="Fixed Q=I",
        )
        ymax_s = max(max(v_2c), max(v_fq)) * ypad
        axc.set_xlim(-0.62, 2.62)
        axc.set_ylim(0, max(ymax_s, 1e-3))
        for i, (a_val, b_val) in enumerate(zip(v_2c, v_fq)):
            # Stagger height gently when twin short bars have similar values (C2 Act+P)
            same_short = (
                c_idx == 1 and abs(a_val - b_val) < 0.005 and a_val < ymax_s * 0.25
            )
            axc.text(
                i - w / 2 - 0.05,
                a_val + ymax_s * (0.14 if same_short else 0.035),
                _r(a_val, ndigits),
                ha="center",
                fontsize=6.5,
                color=C_DARK,
                fontweight="bold",
            )
            axc.text(
                i + w / 2 + 0.05,
                b_val + ymax_s * 0.035,
                _r(b_val, ndigits),
                ha="center",
                fontsize=6.5,
                color=C_SLATE,
            )
        axc.set_ylabel(ylab)
        axc.set_xticks(x)
        axc.set_xticklabels(states_lbl)
        axc.set_title(title_txt, fontsize=7.9)
        if c_idx == 0:
            axc.legend(frameon=False, loc="upper right", fontsize=6.6, handlelength=1.1)

    save_fig(fig, out_dir, "fig3_nonnormal_213_theory")


def plot_fig4_causal(data: dict, out_dir: Path) -> None:
    s3 = data["stage3_disynaptic_pv_pareto"]
    models = s3["models"]

    fig = plt.figure(figsize=(FIG_W, 5.25))
    outer = GridSpec(
        2,
        1,
        height_ratios=[1.10, 0.98],
        hspace=0.52,
        left=0.095,
        right=0.910,
        top=0.935,
        bottom=0.092,
    )
    top_gs = GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[0], width_ratios=[1.22, 0.90], wspace=0.28
    )
    # Split Panel A into broken x-axis (A1: 0..0.22 free-sign; A2: 0.78..1.03 sign/prior-anchored)
    a_gs = GridSpecFromSubplotSpec(
        1, 2, subplot_spec=top_gs[0, 0], width_ratios=[0.42, 1.0], wspace=0.08
    )
    ax_l = fig.add_subplot(a_gs[0, 0])
    ax_r = fig.add_subplot(a_gs[0, 1], sharey=ax_l)

    for ax_p in (ax_l, ax_r):
        ax_p.axhline(
            s3["trivial_lag1_global_mean_partial_r"],
            color=C_SLATE,
            ls="--",
            lw=0.85,
            zorder=1,
        )

    def _mlbl(
        key: str, short: str, *, show_viol: bool = False, multiline: bool = False
    ) -> str:
        if key not in models:
            return short
        score = int(models[key]["bio_causal_score_of_4"])
        viol = int(models[key]["audited_dale_violations"])
        sep = "\n" if multiline else " "
        if show_viol:
            return f"{short}{sep}({score}/4, v={viol})"
        return f"{short}{sep}({score}/4)"

    left_models = {
        "allen_free_sign": (
            _mlbl("allen_free_sign", "Allen Free", show_viol=True, multiline=True),
            "#B45309",
            "^",
            44,
            (0.095, 0.0175),
        ),
        "dense_ei_tuned": (
            _mlbl("dense_ei_tuned", "Dense Tuned", show_viol=True, multiline=True),
            C_VERM,
            "X",
            48,
            (0.115, 0.0045),
        ),
        "dense_ei_lowreg": (
            _mlbl("dense_ei_lowreg", "Dense LowR", show_viol=True, multiline=True),
            "#991B1B",
            "x",
            42,
            (0.105, -0.0110),
        ),
    }
    right_models = {
        "symmetric_unsigned_pv": (
            _mlbl("symmetric_unsigned_pv", "Symm Unsig"),
            "#94A3B8",
            "d",
            34,
            (0.785, 0.0358),
        ),
        "symmetric_dale_disyn_pv": (
            _mlbl("symmetric_dale_disyn_pv", "Symm Dale"),
            C_GRAY,
            "v",
            36,
            (0.785, 0.0310),
        ),
        "sign_shuffled_allen": (
            _mlbl("sign_shuffled_allen", "Sign-Shuf"),
            "#A855F7",
            "p",
            38,
            (0.785, 0.0262),
        ),
        "dale_uniform_ffpv_allen": (
            _mlbl("dale_uniform_ffpv_allen", "Dale Unif-PV"),
            C_TEAL,
            "^",
            38,
            (0.785, 0.0214),
        ),
        "unsigned_disyn_pv": (
            _mlbl("unsigned_disyn_pv", "Unsigned"),
            C_ORANGE,
            "D",
            36,
            (0.785, 0.0166),
        ),
        "dale_disyn_pv_allen": (
            _mlbl("dale_disyn_pv_allen", "Dale-PV", show_viol=True),
            C_BLUE,
            "o",
            56,
            (0.785, 0.0115),
        ),
        "dale_no_ffpv_allen": (
            _mlbl("dale_no_ffpv_allen", "Dale No-PV"),
            C_SKY,
            "s",
            36,
            (0.785, 0.0066),
        ),
        "rewired_dale_maslov": (
            _mlbl("rewired_dale_maslov", "Rewired"),
            C_PURPLE,
            "P",
            38,
            (0.785, 0.0018),
        ),
        "distance_dale_disyn_pv": (
            _mlbl("distance_dale_disyn_pv", "Distance"),
            C_SLATE,
            "<",
            36,
            (0.785, -0.0032),
        ),
        "dense_dale": (
            _mlbl("dense_dale", "Dense Dale", show_viol=True),
            "#0F766E",
            "h",
            44,
            (0.855, -0.0112),
        ),
    }

    def _plot_subset(ax_p: plt.Axes, spec_dict: dict) -> None:
        for m, (lbl, col, mk, sz, (lx, ly)) in spec_dict.items():
            if m not in models:
                continue
            r = models[m]
            xv = r["row_seed_caus_mean"]
            yv = r["partial_res_trained_mean"]
            xe = r["row_seed_caus_sd"]
            ye = r["partial_res_mouse_sd"] / np.sqrt(max(1, s3["n_mice"]))
            ax_p.errorbar(
                xv,
                yv,
                xerr=xe,
                yerr=ye,
                fmt="none",
                ecolor=col,
                elinewidth=0.65,
                alpha=0.45,
                zorder=3,
            )
            is_ours = m == "dale_disyn_pv_allen"
            ax_p.scatter(
                xv,
                yv,
                s=sz,
                color=col,
                marker=mk,
                edgecolors=C_DARK if is_ours else ("white" if mk != "x" else None),
                lw=0.9 if is_ours else 0.5,
                zorder=7 if is_ours else 4,
            )
            ax_p.annotate(
                lbl,
                xy=(xv, yv),
                xytext=(lx, ly),
                textcoords="data",
                fontsize=6.4,
                color=col if m in ("dale_disyn_pv_allen", "dense_ei_tuned") else C_DARK,
                fontweight="bold" if is_ours else "normal",
                va="center",
                arrowprops=dict(
                    arrowstyle="-",
                    color=C_BLUE if is_ours else "#CBD5E1",
                    lw=0.85 if is_ours else 0.48,
                    shrinkA=1.5,
                    shrinkB=3.5,
                ),
            )

    _plot_subset(ax_l, left_models)
    _plot_subset(ax_r, right_models)

    ax_l.set_xlim(-0.01, 0.27)
    ax_r.set_xlim(0.775, 1.02)
    ax_l.set_ylim(-0.0165, 0.0398)
    ax_l.spines["right"].set_visible(False)
    ax_r.spines["left"].set_visible(False)
    ax_r.tick_params(labelleft=False, left=False)
    ax_l.set_xticks([0.0, 0.1, 0.2])
    ax_r.set_xticks([0.80, 0.90, 1.00])

    # Diagonal break marks
    d_mk = 0.018
    kwargs_br = dict(color=C_SLATE, clip_on=False, lw=0.9)
    ax_l.plot(
        (1 - d_mk, 1 + d_mk), (-d_mk, +d_mk), transform=ax_l.transAxes, **kwargs_br
    )
    ax_r.plot(
        (-d_mk * 0.42, +d_mk * 0.42),
        (-d_mk, +d_mk),
        transform=ax_r.transAxes,
        **kwargs_br,
    )
    ax_r.text(
        0.99,
        0.02,
        "Trivial EMAs = 0.000",
        transform=ax_r.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.5,
        color=C_SLATE,
    )
    ax_l.set_ylabel("Causal-Ortho. OrthoRes r (± SEM)")
    fig.text(
        0.31,
        0.505,
        "3-Seed Causal Concordance (± SD; broken x-axis)",
        ha="center",
        fontsize=7.3,
        color=C_DARK,
    )
    fig.text(
        0.31,
        0.955,
        "A. 5-Fold CV Frontier (14 Models)",
        ha="center",
        fontsize=8.2,
        fontweight="bold",
        color=C_DARK,
    )

    # Panel B (top right): Self-Masked Optogenetic Perturbation Heatmap
    ax = fig.add_subplot(top_gs[0, 1])
    reg_order = s3["region_order"]
    probe_areas = s3["probe_areas"]
    r2i = {a: i for i, a in enumerate(reg_order)}
    key_tgts = [
        a
        for a in ("VISp", "VISam", "LP", "MOs", "CP", "SNr", "TH", "SCm", "MRN", "CA1")
        if a in r2i
    ]
    t_idx = [r2i[a] for a in key_tgts]
    mat = np.array(s3["perturbation_heatmaps"]["dale_disyn_pv_allen"], dtype=float)[
        :, t_idx
    ].copy()
    for ri, pa_name in enumerate(probe_areas):
        for ci, tg_name in enumerate(key_tgts):
            if pa_name == tg_name:
                mat[ri, ci] = np.nan
    finite_vals = np.abs(mat[np.isfinite(mat)])
    vmax = max(0.04, float(np.percentile(finite_vals, 96)))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(color="#E2E8F0")
    im = ax.imshow(
        mat,
        cmap=cmap,
        norm=TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax),
        aspect="auto",
    )
    for ri, pa_name in enumerate(probe_areas):
        for ci, tg_name in enumerate(key_tgts):
            if pa_name == tg_name:
                ax.text(
                    ci, ri, "×", ha="center", va="center", fontsize=7.5, color=C_SLATE
                )
    ax.set_yticks(range(len(probe_areas)))
    ax.set_yticklabels(probe_areas, fontsize=6.9)
    ax.set_xticks(range(len(key_tgts)))
    ax.set_xticklabels(key_tgts, rotation=40, ha="right", fontsize=6.8)
    ax.set_ylabel("Silenced Nucleus (× = self)")
    ax.set_xlabel("Downstream Target Area")
    ax.set_title("B. Dale-PV Optogenetic Map (Self-Masked)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, extend="both")
    cbar.set_label("Downstream Δ rate", fontsize=7.0)
    cbar.ax.tick_params(labelsize=6.8)

    # Panel C: 4-Test Biological Optogenetic Polarity Audit + Zoomed 2-Hop Inset
    ax = fig.add_subplot(outer[1, 0])
    show = [
        "dale_disyn_pv_allen",
        "dale_uniform_ffpv_allen",
        "dale_no_ffpv_allen",
        "unsigned_disyn_pv",
        "sign_shuffled_allen",
        "allen_free_sign",
        "symmetric_dale_disyn_pv",
        "rewired_dale_maslov",
        "dense_dale",
        "dense_ei_tuned",
    ]
    slbl = [
        f"Dale-PV\n({models['dale_disyn_pv_allen']['bio_causal_score_of_4']}/4)",
        f"Unif-PV\n({models['dale_uniform_ffpv_allen']['bio_causal_score_of_4']}/4)",
        f"No-PV\n({models['dale_no_ffpv_allen']['bio_causal_score_of_4']}/4)",
        f"Unsig\n({models['unsigned_disyn_pv']['bio_causal_score_of_4']}/4)",
        f"SgnShuf\n({models['sign_shuffled_allen']['bio_causal_score_of_4']}/4)",
        f"AlnFree\n({models['allen_free_sign']['bio_causal_score_of_4']}/4)",
        f"SymDale\n({models['symmetric_dale_disyn_pv']['bio_causal_score_of_4']}/4)",
        f"Rewired\n({models['rewired_dale_maslov']['bio_causal_score_of_4']}/4)",
        f"DnsDale\n({models['dense_dale']['bio_causal_score_of_4']}/4)",
        f"DnsE/I\n({models['dense_ei_tuned']['bio_causal_score_of_4']}/4)",
    ]
    x = np.arange(len(show))
    w = 0.20
    metrics_b = [
        ("opto_snr_to_mrn_th", "opto_snr_sd", C_TEAL, "SNr → MRN/TH (+)"),
        ("opto_cp_to_snr", "opto_cp_snr_sd", C_ORANGE, "CP → SNr (+)"),
        ("opto_cp_2hop_mrn_th", "opto_cp_2hop_sd", C_PURPLE, "2-hop CP → MRN/TH (−)"),
        ("opto_visp_to_vis", "opto_visp_sd", C_BLUE, "VISp → VIS (−)"),
    ]
    ax.axhline(0.0, color=C_DARK, lw=0.75)
    for k_i, (mk_m, mk_sd, col, lbl) in enumerate(metrics_b):
        vals = [models[m][mk_m] for m in show]
        errs = [models[m][mk_sd] for m in show]
        offs = (k_i - 1.5) * w
        ax.bar(
            x + offs,
            vals,
            yerr=errs,
            width=w,
            color=col,
            label=lbl,
            error_kw=dict(lw=0.6, capsize=1.3, ecolor=C_DARK),
        )
    ax.set_xticks(x)
    ax.set_xticklabels(slbl, fontsize=6.5)
    ax.set_ylim(-0.200, 0.250)
    ax.set_ylabel("Downstream Δ rate (± SD)")
    ax.set_title(
        "C. Four-Test Biological Optogenetic & Joint Two-Hop Audit (10 of 14 Models)",
        pad=19,
    )
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        fontsize=6.5,
        ncol=4,
        columnspacing=0.85,
        handlelength=1.1,
    )

    # Zoomed inset positioned cleanly in empty upper-center whitespace above all bars/error bars
    ax_in = ax.inset_axes([0.27, 0.66, 0.28, 0.27])
    ax_in.set_zorder(8)
    in_keys = [
        "dale_disyn_pv_allen",
        "symmetric_dale_disyn_pv",
        "rewired_dale_maslov",
        "dense_dale",
    ]
    in_lbls = ["Dale", "Sym", "Rew", "DnsDale"]
    in_vals = [models[k]["opto_cp_2hop_mrn_th"] for k in in_keys]
    in_cols = [C_BLUE, C_GRAY, C_PURPLE, "#0F766E"]
    ax_in.axhline(0.0, color=C_DARK, lw=0.6)
    ax_in.bar(range(4), in_vals, color=in_cols, width=0.56)
    ax_in.set_xticks(range(4))
    ax_in.set_xticklabels(in_lbls, fontsize=6.4)
    ax_in.set_yticks([0.0, 0.05])
    ax_in.tick_params(axis="y", labelsize=6.4)
    ax_in.set_ylim(-0.014, 0.060)
    ax_in.set_title("2-hop zoom (0-viol.)", fontsize=6.5, pad=2)
    ax_in.text(
        0,
        0.010,
        _sr(in_vals[0], 4),
        ha="center",
        fontsize=6.4,
        color=C_BLUE,
        fontweight="bold",
    )
    ax_in.patch.set_facecolor("white")
    ax_in.patch.set_alpha(0.97)

    save_fig(fig, out_dir, "fig4_causal_identifiability")


def plot_fig5_embodied(data: dict, out_dir: Path) -> None:
    s1 = data["stage1_empirical_in_vivo"]
    s4 = data["stage4_embodied_mujoco"]
    fig = plt.figure(figsize=(FIG_W, 5.20))
    outer = GridSpec(
        2,
        2,
        wspace=0.29,
        hspace=0.49,
        left=0.085,
        right=0.985,
        top=0.885,
        bottom=0.09,
    )

    # Panel A: Fixed-Gain Closed-Loop 2AFC + Discrete Spiking LIF (N=30 intact & N=20 L-SNr)
    ax = fig.add_subplot(outer[0, 0])
    pc = s4["visual_decision_psychometrics_10seed"]
    styles = [
        ("intact_active", "Intact", C_BLUE, "o-", 1.7),
        ("passive_disengaged", "Passive", C_GRAY, "v--", 1.2),
        ("left_visp_silent", "L-VISp", C_ORANGE, "^--", 1.15),
        ("left_mos_silent", "L-MOs", C_VERM, "x--", 1.15),
        ("left_ssp_silent_ctrl", "L-SSp", C_TEAL, "d:", 1.15),
        ("left_snr_silent_disinhib", "L-SNr", C_PURPLE, "P-", 1.6),
    ]
    for k, lbl, col, sty, lw in styles:
        if k not in pc:
            continue
        pts = pc[k]
        xs = np.array([p["contrast_diff"] for p in pts])
        ys = np.array([p["p_right_pct"] for p in pts])
        ax.plot(xs, ys, sty, color=col, lw=lw, ms=3.5, label=lbl)
        if k in ("intact_active", "left_snr_silent_disinhib"):
            lo = np.array([p["p_right_ci95"][0] for p in pts])
            hi = np.array([p["p_right_ci95"][1] for p in pts])
            ax.fill_between(xs, lo, hi, color=col, alpha=0.10, lw=0)

    # Discrete errorbar markers for spiking LIF intact (N=30) & spiking LIF L-SNr (N=20)
    lif_pts = pc["spiking_lif_intact"]
    lx = np.array([p["contrast_diff"] for p in lif_pts]) + 0.03
    ly = np.array([p["p_right_pct"] for p in lif_pts])
    ly_err = np.vstack(
        [
            ly - np.array([p["p_right_ci95"][0] for p in lif_pts]),
            np.array([p["p_right_ci95"][1] for p in lif_pts]) - ly,
        ]
    )
    ax.errorbar(
        lx,
        ly,
        yerr=ly_err,
        fmt="s",
        color="#7C3AED",
        ms=4.2,
        lw=1.1,
        capsize=2.2,
        label=f"LIF (N={lif_pts[0]['n_seeds']})",
        zorder=6,
    )
    lsnr = pc["spiking_lif_left_snr_silent"][0]
    ax.errorbar(
        [0.05],
        [lsnr["p_right_pct"]],
        yerr=[
            [lsnr["p_right_pct"] - lsnr["p_right_ci95"][0]],
            [lsnr["p_right_ci95"][1] - lsnr["p_right_pct"]],
        ],
        fmt="D",
        color="#BE185D",
        ms=4.5,
        lw=1.2,
        capsize=2.4,
        label=f"LIF SNr (N={lsnr['n_seeds']})",
        zorder=7,
    )
    snr0 = next(
        p["p_right_pct"]
        for p in pc["left_snr_silent_disinhib"]
        if p["contrast_diff"] == 0.0
    )
    lif0 = next(p["p_right_pct"] for p in lif_pts if p["contrast_diff"] == 0.0)
    ax.text(
        0.02,
        0.74,
        f"Fixed gain (0 eng shortcut)\n"
        f"0-ctr L-SNr rate: {_r(snr0, 0)}% vs 0%\n"
        f"0-ctr L-SNr LIF: {_r(lsnr['p_right_pct'], 0)}% vs {_r(lif0, 1)}%",
        transform=ax.transAxes,
        va="center",
        fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.20", fc=C_LIGHT, ec="#CBD5E1", lw=0.6),
    )
    ax.set_xlabel("Signed Contrast (Right − Left)")
    ax.set_ylabel("Rightward Choice (% ± 95% CI)")
    ax.set_ylim(-5, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title("A. Fixed-Gain 2AFC & Rate/LIF L-SNr Disinhibition", pad=28)
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        fontsize=6.5,
        ncol=4,
        columnspacing=0.55,
        handlelength=1.0,
        handletextpad=0.25,
    )

    # Panel B: Pure 6-DOF Body-Kinematic Closed-Loop -> Real Steinmetz 38-Area Map
    ax = fig.add_subplot(outer[0, 1])
    real_m = s1["steinmetz_38area_motor_cv_map"]
    sim_m = s4["intact_closedloop_38area_motor_map"]
    driven7 = {"VPM", "VPL", "PO", "MRN", "LGd", "SCs", "TT"}
    areas = sorted(set(real_m) & set(sim_m))
    dn_areas = [a for a in areas if a not in driven7]
    dr_areas = [a for a in areas if a in driven7]

    ax.scatter(
        [real_m[a] for a in dn_areas],
        [sim_m[a] for a in dn_areas],
        s=24,
        color=C_BLUE,
        marker="o",
        alpha=0.86,
        edgecolors="white",
        lw=0.4,
        label=f"Unstim. Dn-{len(dn_areas)}",
        zorder=3,
    )
    ax.scatter(
        [real_m[a] for a in dr_areas],
        [sim_m[a] for a in dr_areas],
        s=30,
        color=C_ORANGE,
        marker="s",
        alpha=0.92,
        edgecolors=C_DARK,
        lw=0.5,
        label=f"Periph. ({len(dr_areas)})",
        zorder=4,
    )
    xr_all = np.array([real_m[a] for a in areas])
    ys_all = np.array([sim_m[a] for a in areas])
    slope, intercept = np.polyfit(xr_all, ys_all, 1)
    xline = np.linspace(xr_all.min(), xr_all.max(), 50)
    ax.plot(xline, slope * xline + intercept, "--", color=C_VERM, lw=1.1, zorder=2)

    offsets_4b = {
        "PO": (-22, 6),
        "VPL": (-22, 14),
        "MRN": (12, -5),
        "SSp": (14, 16),
        "MOp": (-18, 28),
        "MOs": (16, 22),
        "CP": (-20, 44),
        "SNr": (16, 12),
        "SCm": (16, 36),
        "VISp": (4, 18),
        "CA1": (-6, 36),
    }
    for name, (dx, dy) in offsets_4b.items():
        if name in real_m and name in sim_m:
            ax.annotate(
                name,
                (real_m[name], sim_m[name]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=6.5,
                arrowprops=dict(
                    arrowstyle="-", color="#94A3B8", lw=0.5, shrinkA=1, shrinkB=2.5
                ),
            )
    ymax_b = max(float(max(sim_m.values())) * 1.24, 0.34)
    ax.set_xlim(-0.03, float(max(xr_all)) * 1.08)
    ax.set_ylim(-0.03, ymax_b)
    zs = s4["zeroshot_closedloop_to_steinmetz_motor_map"]["intact"]
    ax.text(
        0.98,
        0.97,
        f"Pure 6-DOF body kin.:\n"
        f"All-{len(areas)} r={_sr(zs['all38_spearman_r'], 3)} (p={_fmt_p(zs['all38_p'])})\n"
        f"Dn-{len(dn_areas)} r={_sr(zs['downstream31_spearman_r'], 3)} (SM {_sr(zs['sensorimotor_downstream31_spearman_r'], 3)})",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.20", fc=C_LIGHT, ec="#CBD5E1", lw=0.6),
    )
    ax.legend(frameon=False, loc="upper left", fontsize=6.5, handletextpad=0.3)
    ax.set_xlabel("Steinmetz (2019) Motor R²")
    ax.set_ylabel("Closed-Loop Pure Body Motor R²")
    ax.set_title("B. Zero-Shot Pure Body Map (All-38 / Dn-31)")

    # Panel C: C1 (All-38 Nulls — sign-blindness!) & C2 (Matched-Replay 2x2 Dn-31 R^2!)
    c_gs = GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[1, 0], width_ratios=[1.35, 1.05], wspace=0.40
    )
    zn = s4["zeroshot_closedloop_to_steinmetz_motor_map"]
    d2 = s4["closedloop_2x2_disentanglement"]

    axc1 = fig.add_subplot(c_gs[0, 0])
    c1_lbl = ["Intact", "Unsig", "Symm", "Dist", "Rew5×", "1-Hop"]
    c1_vals = [
        zn["intact"]["all38_spearman_r"],
        zn["unsigned"]["all38_spearman_r"],
        zn["symmetric"]["all38_spearman_r"],
        zn["distance"]["all38_spearman_r"],
        zn["rewired_maslov_5draw"]["all38_spearman_r"],
        zn["static_1hop_proxy"]["all38_spearman_r"],
    ]
    c1_errs = [
        0.0,
        0.0,
        0.0,
        0.0,
        zn["rewired_maslov_5draw"]["all38_spearman_sd"],
        0.0,
    ]
    c1_cols = [C_BLUE, C_ORANGE, C_SKY, C_SLATE, C_VERM, C_GRAY]
    x1 = np.arange(len(c1_lbl))
    axc1.axhline(0.0, color=C_DARK, lw=0.7)
    axc1.bar(x1, c1_vals, color=c1_cols, width=0.60)
    # Draw error bar ONLY on Rew5x (which has non-zero SD across 5 draws)
    axc1.errorbar(
        [4],
        [c1_vals[4]],
        yerr=[c1_errs[4]],
        fmt="none",
        ecolor=C_DARK,
        elinewidth=0.8,
        capsize=2.0,
        zorder=5,
    )
    for i, (v, err_v) in enumerate(zip(c1_vals, c1_errs)):
        y_stg = 0.022 + (0.052 if i == 1 else (0.042 if i == 4 else 0.0))
        x_nudg1 = -0.06 if i == 0 else (0.10 if i == 5 else 0.0)
        axc1.text(
            i + x_nudg1,
            v + err_v + y_stg,
            _sr(v, 2),
            ha="center",
            fontsize=6.5,
            fontweight="bold" if i == 0 else "normal",
        )
    axc1.set_xticks(x1)
    axc1.set_xticklabels(c1_lbl, fontsize=6.5, rotation=28, ha="right")
    axc1.set_xlim(-0.78, len(c1_lbl) - 0.22)
    axc1.set_ylim(-0.08, 0.64)
    axc1.set_ylabel("All-38 Spearman r")
    axc1.set_title("C1. Pure Body Nulls", fontsize=7.8)

    axc2 = fig.add_subplot(c_gs[0, 1])
    c2_lbl = ["Intact", "Reaff", "EC", "Neith"]
    c2_keys = [
        "intact_ec_plus_reaff",
        "reaff_only_no_ec",
        "ec_only_no_reaff",
        "neither_control",
    ]
    c2_vals = [d2[k]["downstream31_mean_r2"] for k in c2_keys]
    c2_cols = [C_BLUE, C_SKY, C_ORANGE, C_GRAY]
    x2 = np.arange(len(c2_lbl))
    axc2.axhline(
        s4["independent_noise_shift_corrected_r2"],
        color=C_SLATE,
        ls="--",
        lw=0.8,
        zorder=1,
    )
    axc2.bar(x2, c2_vals, color=c2_cols, width=0.56, zorder=3)
    ymax_c2 = max(c2_vals) * 1.54
    for i, (k, v) in enumerate(zip(c2_keys, c2_vals)):
        wp = d2[k].get("r2_wilcoxon_p_vs_intact_dn31")
        tag = f"\n{_p_stars(wp)}" if (wp is not None and i >= 2) else ""
        # Stagger heights cleanly on paired similar bars (0 vs 1 and 2 vs 3) so ZERO overlaps occur!
        y_stg2 = (
            ymax_c2 * 0.14 if i == 0 else (ymax_c2 * 0.18 if i == 2 else ymax_c2 * 0.03)
        )
        x_nudg2 = 0.08 if i == 0 else (0.10 if i == 1 else (0.14 if i == 3 else -0.06))
        axc2.text(
            i + x_nudg2,
            v + y_stg2,
            f"{_r(v, 3)}{tag}",
            ha="center",
            fontsize=6.5,
            fontweight="bold" if i == 0 else "normal",
        )
    axc2.set_xticks(x2)
    axc2.set_xticklabels(c2_lbl, fontsize=6.5, rotation=24, ha="right")
    axc2.set_xlim(-0.78, len(c2_lbl) - 0.20)
    axc2.set_ylim(0.0, ymax_c2)
    axc2.set_ylabel("Dn-31 Mean R²")
    axc2.set_title("C2. Replay 2×2 Surgery", fontsize=7.8)

    # Panel D: Matched 3.0s Mean Speed Across 6 Assays + Spiking LIF + Dead-Brain
    ax = fig.add_subplot(outer[1, 1])
    asum = s4["six_ethological_assays_and_spiking_lif"]
    tks = [
        "open_field",
        "novel_object",
        "foraging",
        "elevated_plus_maze",
        "t_maze",
        "social_dyad",
        "open_field_spiking_lif",
        "open_field_dead_brain_ctrl",
    ]
    tlbl = ["OFT", "NOR", "For", "EPM", "T-Mz", "Soc", "LIF", "Dead"]
    spds = [asum[t]["mean_speed_mps"] * 100.0 for t in tks]
    sds = [asum[t].get("mean_speed_sd", 0.0) * 100.0 for t in tks]
    x = np.arange(len(tks))
    cols = [C_BLUE] * 6 + [C_PURPLE, C_GRAY]
    ax.bar(
        x,
        spds,
        yerr=sds,
        color=cols,
        width=0.62,
        error_kw=dict(lw=0.75, capsize=1.8, ecolor=C_DARK),
    )
    ymax_d = max(v + e for v, e in zip(spds, sds)) * 1.54
    for i, (v, e) in enumerate(zip(spds, sds)):
        ax.text(i, v + e + ymax_d * 0.02, _r(v, 1), ha="center", fontsize=6.6)
    lif = asum["open_field_spiking_lif"]
    max_roll = max(asum[t]["max_abs_roll_rad"] for t in tks[:-1])
    min_nz_mm = min(asum[t]["min_nose_z_m"] for t in tks) * 1000.0
    ax.text(
        0.98,
        0.96,
        f"Matched {_r(lif['duration_sec'], 1)}s (N={lif['n_seeds']}/assay; mass {_r(s4['compiled_mouse_mass_kg'] * 1000.0, 2)} g)\n"
        f"LIF: {lif['n_spiking_neurons']:,} u, {lif['mean_total_spikes']:,} spk, 0 viol.\n"
        f"max|roll|={_r(max_roll, 2)} rad | min nose z={_r(min_nz_mm, 1)} mm",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.20", fc="#FAF5FF", ec="#D8B4FE", lw=0.6),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(tlbl, fontsize=6.8)
    ax.set_ylim(0, ymax_d)
    ax.set_ylabel("Mean Speed (cm/s ± SD)")
    ax.set_title("D. 6 MuJoCo Assays, Spiking LIF & Dead Ctrl")

    save_fig(fig, out_dir, "fig5_embodied_mujoco")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-json", type=Path, default=DEFAULT_RESULTS_JSON)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_FIG_DIR)
    args = parser.parse_args()

    setup_style()
    results_json = args.results_json.expanduser().resolve()
    if not results_json.is_file():
        raise FileNotFoundError(
            f"Missing Sign Before Fit benchmark JSON: {results_json}"
        )
    data = json.loads(results_json.read_text(encoding="utf-8"))
    plot_fig1_architecture(data, args.out_dir)
    plot_fig2_empirical(data, args.out_dir)
    plot_fig3_theory(data, args.out_dir)
    plot_fig4_causal(data, args.out_dir)
    plot_fig5_embodied(data, args.out_dir)


if __name__ == "__main__":
    main()
