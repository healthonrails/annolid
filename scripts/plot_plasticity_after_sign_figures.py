#!/usr/bin/env python3
"""Generate 4 publication-grade, 100% JSON-driven figures for 'Plasticity After Sign'.

Reads strictly from:
  - output/plasticity_after_sign/empirical_benchmarks.json
  - output/plasticity_after_sign/study_results.json
  - output/datasets/plasticity_after_sign/zatka_haas_code.zip (utility/ctxOutlines.mat)

Outputs high-resolution PNG (300 DPI) + vector PDF into:
  output/plasticity_after_sign/figures/
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import sys
from typing import Optional, Sequence
import warnings
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts._plot_style import (  # noqa: E402
    apply_pub_style,
    ensure_mpl_config_dir,
    fmt_p,
    save_pdf_png,
)
from scripts.paper_kit import round_half_up, round_half_up_signed  # noqa: E402

ensure_mpl_config_dir("mpl_annolid_plasticity")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
import numpy as np  # noqa: E402
import scipy.io  # noqa: E402

OUT_DIR = REPO_ROOT / "output" / "plasticity_after_sign"
FIG_DIR = OUT_DIR / "figures"
BENCH_PATH = OUT_DIR / "empirical_benchmarks.json"
RES_PATH = OUT_DIR / "study_results.json"
ZH_CODE_ZIP = (
    REPO_ROOT / "output" / "datasets" / "plasticity_after_sign" / "zatka_haas_code.zip"
)

# Print-scale typography (>= 9.2 pt on ~10.6 in canvas -> >= 5.6 pt at 6.5 in arXiv width)
apply_pub_style(
    font_size=9.4,
    title_size=9.8,
    label_size=9.4,
    tick_size=9.2,
    legend_size=9.0,
    dpi=300,
)

C_BLUE = "#1F6FEB"
C_TEAL = "#0E9F6E"
C_ORANGE = "#D97706"
C_RED = "#DC2626"
C_PURPLE = "#7C3AED"
C_SLATE = "#475569"
C_GRAY = "#94A3B8"


def _r(val: float, ndigits: int) -> str:
    return round_half_up(float(val), ndigits)


def _sr(val: float, ndigits: int) -> str:
    return round_half_up_signed(float(val), ndigits)


def _fp(p: float) -> str:
    return fmt_p(p, round_half_up)


def _load_ctx_outlines(
    zh_zip: Path = ZH_CODE_ZIP,
) -> list[tuple[np.ndarray, np.ndarray]]:
    outlines: list[tuple[np.ndarray, np.ndarray]] = []
    if not zh_zip.is_file():
        warnings.warn(
            f"Cortical outline archive missing ({zh_zip}); rendering maps without Allen outlines.",
            stacklevel=2,
        )
        return outlines
    with zipfile.ZipFile(zh_zip) as zf:
        if "utility/ctxOutlines.mat" not in zf.namelist():
            return outlines
        mat = scipy.io.loadmat(io.BytesIO(zf.read("utility/ctxOutlines.mat")))
        coords = mat["coords"].ravel()
        for item in coords:
            # Matches Zatka-Haas Fig3.m: cx = coords(q).x/100 - 5.7; cy = -(coords(q).y/100 - 5.4)
            cx = np.asarray(item["x"], dtype=np.float64).ravel() / 100.0 - 5.7
            cy = -(np.asarray(item["y"], dtype=np.float64).ravel() / 100.0 - 5.4)
            outlines.append((cx, cy))
    return outlines


def _draw_cortex_map(
    ax: plt.Axes,
    c26: np.ndarray,
    vals26: np.ndarray,
    outlines: list[tuple[np.ndarray, np.ndarray]],
    title: str,
    norm: TwoSlopeNorm,
    cmap: str = "RdBu_r",
    show_labels: bool = True,
) -> matplotlib.collections.PathCollection:
    for cx, cy in outlines:
        ax.plot(cx, cy, color="#CBD5E1", lw=0.65, zorder=1)
    ax.axvline(0.0, color="#94A3B8", ls="--", lw=0.7, zorder=1)
    ax.axhline(0.0, color="#94A3B8", ls=":", lw=0.6, zorder=1)
    # Mirror bilateral 26 -> 52 sites cleanly (left hemisphere ML < 0, right hemisphere ML > 0)
    coords52 = np.vstack([c26, np.column_stack([-c26[:, 0], c26[:, 1]])])
    vals52 = np.concatenate([vals26, vals26])
    sizes = 42 + 165 * np.clip(np.abs(vals52) / max(0.05, abs(norm.vmin)), 0.0, 1.0)
    sc = ax.scatter(
        coords52[:, 0],
        coords52[:, 1],
        c=vals52,
        s=sizes,
        cmap=cmap,
        norm=norm,
        edgecolors="#1E293B",
        linewidths=0.55,
        zorder=3,
    )
    if show_labels:
        ax.text(
            -2.5,
            -4.75,
            "VIS",
            fontsize=9.2,
            fontweight="bold",
            color="#1E3A8A",
            ha="center",
        )
        ax.text(
            2.5,
            -4.75,
            "VIS",
            fontsize=9.2,
            fontweight="bold",
            color="#1E3A8A",
            ha="center",
        )
        ax.text(
            -1.45,
            3.35,
            "M2",
            fontsize=9.2,
            fontweight="bold",
            color="#1E3A8A",
            ha="center",
        )
        ax.text(
            1.45,
            3.35,
            "M2",
            fontsize=9.2,
            fontweight="bold",
            color="#1E3A8A",
            ha="center",
        )
        ax.text(-3.55, 0.48, "S1", fontsize=9.2, color="#475569", ha="center")
        ax.text(3.55, 0.48, "S1", fontsize=9.2, color="#475569", ha="center")
    ax.set_xlim(-4.7, 4.7)
    ax.set_ylim(-5.15, 3.95)
    ax.set_aspect("equal")
    ax.set_xlabel("Mediolateral from Bregma (mm)")
    ax.set_title(title, pad=8)
    return sc


def make_fig1(bench: dict, res: dict, outlines: list, fig_dir: Path = FIG_DIR) -> None:
    zh_b = bench["zatka_haas_2021"]
    zh_r = res["experiment_1_zatka_haas_2021"]
    c26 = np.asarray(zh_b["coords_26_ml_ap"], dtype=np.float64)
    emp_eq = np.asarray(zh_b["sym26_eq_dcontra"], dtype=np.float64)
    emp_uni = np.asarray(zh_b["sym26_uni_dcontra"], dtype=np.float64)
    sim_intact_eq = np.asarray(zh_r["dale_d1_d2_intact"]["mean26_eq"], dtype=np.float64)
    sim_intact_uni = np.asarray(
        zh_r["dale_d1_d2_intact"]["mean26_uni"], dtype=np.float64
    )
    sim_rew_uni = np.asarray(
        zh_r["rewired_plus_dale_d1_d2"]["mean26_uni"], dtype=np.float64
    )
    for arr_name, arr in (
        ("c26", c26),
        ("emp_eq", emp_eq),
        ("emp_uni", emp_uni),
        ("sim_intact_eq", sim_intact_eq),
        ("sim_intact_uni", sim_intact_uni),
        ("sim_rew_uni", sim_rew_uni),
    ):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in Fig 1 input {arr_name}")

    n_trials_52 = int(zh_b.get("n_trials_52coord", 47002))
    n_sites = int(c26.shape[0] * 2)
    intact_dv = int(round(float(zh_r["dale_d1_d2_intact"]["dale_violations_mean"])))

    fig = plt.figure(figsize=(10.6, 6.8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.12, 1.0], hspace=0.48, wspace=0.36)

    # Row 1: 3 cortical 52-site spatial maps sharing ONE clean right-side colorbar
    norm_shared = TwoSlopeNorm(vmin=-0.58, vcenter=0.0, vmax=0.15)

    ax1 = fig.add_subplot(gs[0, 0])
    sc1 = _draw_cortex_map(
        ax1,
        c26,
        emp_uni,
        outlines,
        f"A. Real Cortex (Zatka-Haas 2021)\n{n_trials_52:,} trials · {n_sites} sites · ΔP(Contra)",
        norm_shared,
    )
    ax1.set_ylabel("AP from Bregma (mm)")

    ax2 = fig.add_subplot(gs[0, 1])
    c_u = zh_r["dale_d1_d2_intact"]["spatial_26_uni_corr"]
    _draw_cortex_map(
        ax2,
        c26,
        sim_intact_uni,
        outlines,
        f"B. Zero-Shot Dale D1/D2 Twin\nr={_sr(c_u['pearson_r'], 3)} (p={_fp(c_u['pearson_p'])}), {intact_dv} viol.",
        norm_shared,
    )

    ax3 = fig.add_subplot(gs[0, 2])
    c_rw = zh_r["rewired_plus_dale_d1_d2"]["spatial_26_uni_corr"]
    _draw_cortex_map(
        ax3,
        c26,
        sim_rew_uni,
        outlines,
        f"C. Rewired + Same Dale D1/D2\nr={_sr(c_rw['pearson_r'], 3)} (p={_fp(c_rw['pearson_p'])})",
        norm_shared,
    )
    cax = fig.add_axes([0.925, 0.54, 0.015, 0.34])
    cbar = fig.colorbar(sc1, cax=cax)
    cbar.set_label("ΔP(Contra)", fontsize=9.4)

    # Row 2, Col 0: Equal-contrast 26-site zero-shot scatter
    ax4 = fig.add_subplot(gs[1, 0])
    c_eq = zh_r["dale_d1_d2_intact"]["spatial_26_eq_corr"]
    s2reg = zh_b["site2reg_26"]
    colors_26 = [
        C_BLUE if r.startswith("VIS") else (C_RED if r == "MOs" else C_SLATE)
        for r in s2reg
    ]
    ax4.scatter(
        emp_eq, sim_intact_eq, c=colors_26, s=40, alpha=0.9, edgecolors="white", lw=0.5
    )
    m, b = np.polyfit(emp_eq, sim_intact_eq, 1)
    xs = np.linspace(emp_eq.min() - 0.03, emp_eq.max() + 0.03, 50)
    ax4.plot(xs, m * xs + b, color="#0F172A", lw=1.4, ls="--")
    ax4.axhline(0, color="#CBD5E1", lw=0.8)
    ax4.axvline(0, color="#CBD5E1", lw=0.8)
    ax4.set_xlabel("Empirical ΔP(Contra) [Eq]")
    ax4.set_ylabel("Zero-Shot Twin ΔP(Contra)")
    ax4.set_title(
        f"D. {n_sites}-Site Equal-Contrast\nr={_sr(c_eq['pearson_r'], 3)} (p={_fp(c_eq['pearson_p'])}), ρ={_sr(c_eq['spearman_rho'], 3)}"
    )
    # Legend proxies
    for lbl, col in [
        ("VIS*", C_BLUE),
        ("MOs", C_RED),
        ("Other", C_SLATE),
    ]:
        ax4.scatter([], [], c=col, s=34, label=lbl)
    ax4.legend(loc="lower right", fontsize=9.0, handletextpad=0.3)

    # Row 2, Col 1: Unilateral NoGo 26-site scatter
    ax5 = fig.add_subplot(gs[1, 1])
    emp_ng = np.asarray(zh_b["sym26_uni_dnogo"], dtype=np.float64)
    sim_ng = np.asarray(zh_r["dale_d1_d2_intact"]["mean26_nogo"], dtype=np.float64)
    c_ng = zh_r["dale_d1_d2_intact"]["spatial_26_nogo_corr"]
    ax5.scatter(
        emp_ng, sim_ng, c=colors_26, s=40, alpha=0.9, edgecolors="white", lw=0.5
    )
    m2, b2 = np.polyfit(emp_ng, sim_ng, 1)
    xs2 = np.linspace(emp_ng.min() - 0.02, emp_ng.max() + 0.02, 50)
    ax5.plot(xs2, m2 * xs2 + b2, color="#0F172A", lw=1.4, ls="--")
    ax5.axhline(0, color="#CBD5E1", lw=0.8)
    ax5.axvline(0, color="#CBD5E1", lw=0.8)
    ax5.set_xlabel("Empirical ΔP(NoGo Miss)")
    ax5.set_ylabel("Zero-Shot Twin ΔP(NoGo)")
    ax5.set_title(
        f"E. {n_sites}-Site Unilateral Miss\nr={_sr(c_ng['pearson_r'], 3)} (p={_fp(c_ng['pearson_p'])}), ρ={_sr(c_ng['spearman_rho'], 3)}"
    )

    # Row 2, Col 2: Pure unsmoothed 9-connected single-area comparison
    ax6 = fig.add_subplot(gs[1, 2])
    emp_reg = zh_b["region_summary_core38"]
    sim_reg = zh_r["dale_d1_d2_intact"]["mean10_by_region"]
    regs9 = [
        r for r in ("VISp", "VISl", "VISam", "VISa", "RSP", "SSp", "MOp", "MOs", "ACA")
    ]
    xe = np.array([emp_reg[r]["uni_dcontra"] for r in regs9])
    ys = np.array([sim_reg[r]["uni_dcontra"] for r in regs9])
    c9 = zh_r["dale_d1_d2_intact"]["region_9_connected_uni_corr"]
    cols9 = [
        C_BLUE if r.startswith("VIS") else (C_RED if r == "MOs" else C_SLATE)
        for r in regs9
    ]
    ax6.scatter(xe, ys, c=cols9, s=56, edgecolors="white", lw=0.7, zorder=4)
    m3, b3 = np.polyfit(xe, ys, 1)
    xs3 = np.linspace(xe.min() - 0.04, xe.max() + 0.04, 50)
    ax6.plot(xs3, m3 * xs3 + b3, color="#0F172A", lw=1.4, ls="--", zorder=2)
    # Collision-free offsets verified off OLS dashed line and clear of neighbors
    offsets = {
        "VISp": (-0.018, 0.024, "right"),
        "VISl": (0.018, -0.010, "left"),
        "VISam": (-0.026, -0.018, "right"),
        "VISa": (0.018, -0.022, "left"),
        "RSP": (0.018, -0.014, "left"),
        "MOs": (-0.020, 0.016, "right"),
        "ACA": (0.018, -0.036, "left"),
        "SSp": (-0.020, 0.008, "right"),
        "MOp": (-0.020, 0.022, "right"),
    }
    for r, xv, yv in zip(regs9, xe, ys):
        dx, dy, ha = offsets[r]
        ax6.text(
            xv + dx,
            yv + dy,
            r,
            fontsize=9.2,
            fontweight="bold",
            ha=ha,
            color="#0F172A",
            bbox={"fc": "white", "ec": "none", "alpha": 0.80, "pad": 0.4},
            zorder=5,
        )
    ax6.set_xlim(-0.68, 0.14)
    ax6.set_ylim(-0.46, -0.02)
    ax6.set_xlabel("Empirical Region ΔP(Contra)")
    ax6.set_ylabel("Single-Region Twin ΔP(Contra)")
    ax6.set_title(
        f"F. Single-Area Silencing ({len(regs9)} Areas)\nr={_sr(c9['pearson_r'], 3)} (p={_fp(c9['pearson_p'])})"
    )

    fig.suptitle(
        "Plasticity After Sign — Zero-Shot Prediction of 52-Site Cortical Inactivation (Zatka-Haas et al., eLife 2021)",
        fontsize=11.0,
        fontweight="bold",
        y=0.99,
    )
    save_pdf_png(fig, fig_dir, "fig1_zatka_haas_52site_comparison")


def make_fig2(bench: dict, res: dict, fig_dir: Path = FIG_DIR) -> None:
    zh_r = res["experiment_1_zatka_haas_2021"]
    emb = res["experiment_1b_embodied_mujoco_and_lif"]
    conds = [
        ("dale_d1_d2_intact", "Dale D1/D2\n(Intact)"),
        ("untrained_dale_sbf", "Untrained\n(η = 0)"),
        ("rewired_plus_dale_d1_d2", "Rewired +\nDale D1/D2"),
        ("d1_only_no_d2", "D1-Only\n(No D2)"),
        ("free_sign_no_dale", "Free-Sign\n(No Dale)"),
    ]

    fig = plt.figure(figsize=(10.6, 6.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0], hspace=0.46, wspace=0.28)

    # Panel A: 5-Condition Ablation Matrix
    ax1 = fig.add_subplot(gs[0, :])
    x = np.arange(len(conds))
    w = 0.21
    eq_r = [zh_r[k]["spatial_26_eq_corr"]["pearson_r"] for k, _ in conds]
    uni_r = [zh_r[k]["spatial_26_uni_corr"]["pearson_r"] for k, _ in conds]
    acc = [zh_r[k]["active_uni_acc_mean"] for k, _ in conds]
    pas_ng = [zh_r[k]["passive_full_contrast_nogo_mean"] for k, _ in conds]
    dviol = [zh_r[k]["dale_violations_mean"] for k, _ in conds]

    b1 = ax1.bar(x - 1.5 * w, eq_r, w, label="52-Site Eq r", color=C_BLUE)
    b2 = ax1.bar(x - 0.5 * w, uni_r, w, label="52-Site Uni r", color=C_TEAL)
    b3 = ax1.bar(x + 0.5 * w, acc, w, label="Active 2AFC Acc", color=C_ORANGE)
    b4 = ax1.bar(x + 1.5 * w, pas_ng, w, label="Passive NoGo Gate", color=C_PURPLE)

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.02,
                _r(h, 2),
                ha="center",
                va="bottom",
                fontsize=9.0,
            )
    for i, dv in enumerate(dviol):
        txt = "0 Dale viol." if dv < 0.01 else f"{_r(dv, 1)} viol.!"
        bg = "#DCFCE7" if dv < 0.01 else "#FEE2E2"
        fg = "#166534" if dv < 0.01 else "#991B1B"
        ax1.text(
            i,
            1.15,
            txt,
            ha="center",
            va="center",
            fontsize=9.2,
            fontweight="bold",
            color=fg,
            bbox={"boxstyle": "round,pad=0.22", "fc": bg, "ec": fg, "lw": 0.8},
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in conds], fontsize=9.4, fontweight="bold")
    ax1.set_ylim(0.0, 1.28)
    ax1.set_ylabel("Zero-Shot r / Behavioral Rate")
    ax1.set_title(
        "A. Five-Condition Mechanistic Ablation: Anatomy, Plasticity, D2 Gate & Dale's Law",
        pad=26,
    )
    ax1.legend(loc="lower center", ncol=4, fontsize=9.2, bbox_to_anchor=(0.5, 1.01))

    # Panel B: Live 26-DOF MuJoCo 2AFC Verification (fixed_decoder_gain=True)
    ax2 = fig.add_subplot(gs[1, 0])
    mj_cases = [
        ("active_intact", "Active\nIntact", C_TEAL),
        ("active_left_vis_silenced", "Active +\nL-VIS Off", C_RED),
        ("active_left_s1_silenced", "Active +\nL-S1 Ctrl", C_BLUE),
        ("passive_full_contrast_intact", "Passive\nFull Contrast", C_PURPLE),
    ]
    xm = np.arange(len(mj_cases))
    p_r = [emb[k]["p_right"] * 100.0 for k, _, _ in mj_cases]
    p_ng = [emb[k]["p_nogo"] * 100.0 for k, _, _ in mj_cases]
    yaws = [emb[k]["mean_end_yaw_rad"] for k, _, _ in mj_cases]
    ax2.bar(xm - 0.18, p_r, 0.34, label="Right Choice (%)", color=C_BLUE)
    ax2.bar(xm + 0.18, p_ng, 0.34, label="NoGo / Miss (%)", color=C_SLATE)
    for i, (pr_v, png_v, yv) in enumerate(zip(p_r, p_ng, yaws)):
        ax2.text(
            i,
            max(pr_v, png_v) + 4.0,
            f"yaw {_sr(yv, 2)}",
            ha="center",
            fontsize=9.2,
            fontweight="bold",
            color="#0F172A",
        )
    ax2.set_xticks(xm)
    ax2.set_xticklabels([lbl for _, lbl, _ in mj_cases], fontsize=9.2)
    ax2.set_ylim(0, 136)
    ax2.set_ylabel("Live MuJoCo Outcome (%)")
    ax2.set_title(
        "B. Live 26-DOF MuJoCo 2AFC (Fixed Gain)\nL-VIS Silencing & Passive D2 -> NoGo"
    )
    ax2.legend(loc="upper center", ncol=2, fontsize=9.0)

    # Panel C: Timed 50ms Pulses + Spiking LIF D2/SNr Gating Inset
    ax3 = fig.add_subplot(gs[1, 1])
    pulses = zh_r["dale_d1_d2_intact"]["pulse_50ms_bins"]
    t_centers = np.array([25, 75, 125, 175, 225])
    for site, col, mk in [
        ("VIS", C_BLUE, "o"),
        ("M2", C_RED, "s"),
        ("RSP", C_ORANGE, "^"),
        ("S1", C_GRAY, "d"),
    ]:
        ax3.plot(
            t_centers,
            pulses[site],
            marker=mk,
            lw=2.0,
            markersize=5.5,
            color=col,
            label=site,
        )
    ax3.axhline(0.0, color="#CBD5E1", lw=0.8)
    ax3.set_xlabel("50 ms Pulse Center After Onset (ms)")
    ax3.set_ylabel("ΔP(Contra Choice)")
    ax3.set_ylim(-0.23, 0.035)
    ax3.set_title("C. Timed 50 ms Pulses (VIS > M2 > S1)\n& Spiking LIF Cross-Check")
    ax3.legend(loc="lower right", ncol=2, fontsize=9.0, bbox_to_anchor=(1.0, 0.02))

    lif = emb["spiking_lif_crosscheck"]
    d2_pct = (
        float(lif["passive_d2"]) / max(1e-9, float(lif["active_d2"])) - 1.0
    ) * 100.0
    snr_pct = (
        float(lif["passive_snr"]) / max(1e-9, float(lif["active_snr"])) - 1.0
    ) * 100.0
    inset_txt = (
        f"LIF ({lif['total_spikes']:,} spk, {lif['dale_violations']} viol.):\n"
        f"D2: {_r(lif['active_d2'], 2)}→{_r(lif['passive_d2'], 2)} ({_sr(d2_pct, 0)}%)\n"
        f"SNr: {_r(lif['active_snr'], 2)}→{_r(lif['passive_snr'], 2)} ({_sr(snr_pct, 0)}%)"
    )
    ax3.text(
        0.02,
        0.04,
        inset_txt,
        transform=ax3.transAxes,
        fontsize=9.0,
        bbox={
            "boxstyle": "round,pad=0.28",
            "fc": "#F8FAFC",
            "ec": "#64748B",
            "lw": 0.8,
        },
        va="bottom",
        ha="left",
    )

    fig.suptitle(
        "Mechanistic Double Dissociations: Passive BG Motor Gating & Live 26-DOF MuJoCo Verification",
        fontsize=11.0,
        fontweight="bold",
        y=1.01,
    )
    save_pdf_png(fig, fig_dir, "fig2_ablation_and_passive_gating")


def make_fig3(bench: dict, res: dict, fig_dir: Path = FIG_DIR) -> None:
    mk_b = bench["markowitz_2023"]["closed_loop_timecourse"]
    mk_r = res["experiment_2a_markowitz_closed_loop"]

    fig = plt.figure(figsize=(10.8, 4.3))
    gs = fig.add_gridspec(1, 3, wspace=0.34)
    stages = ["Pre", "St1", "St2", "Po1", "Po2"]
    xs = np.arange(5)

    # Panel A: Real Markowitz & Datta (Nature 2023)
    ax1 = fig.add_subplot(gs[0, 0])
    for key, lbl, col, ls in [
        ("snc_learners", "SNc Learners (14)", C_TEAL, "-"),
        ("snc_all", "SNc All (28)", C_BLUE, "--"),
        ("ctrl", "Opsin Ctrl (12)", C_SLATE, ":"),
    ]:
        rows = mk_b[key]
        vals = [
            next(r["ratio"] for r in rows if r["session_number"] == s)
            for s in (0, 1, 2, 3, 4)
        ]
        ax1.plot(xs, vals, marker="o", lw=2.0, ls=ls, color=col, label=lbl)
    ax1.axvspan(0.65, 2.35, color="#CCFBF1", alpha=0.45, zorder=0, label="Opto-DA")
    ax1.axhline(1.0, color="#94A3B8", ls="--", lw=0.8)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(stages)
    ax1.set_ylabel("Target Syllable Count Ratio")
    ax1.set_ylim(0.85, 1.52)
    ax1.set_title("A. Real Mice (Markowitz 2023)\nReward-Free DLS Opto-DA")
    ax1.legend(loc="upper left", fontsize=9.0)

    # Panel B: Live 3D MuJoCo Closed-Loop Opto-DA vs Ctrl & Shuffled
    ax2 = fig.add_subplot(gs[0, 1])
    conds = mk_r["conditions"]
    for key, lbl, col, ls in [
        (
            "dale_d1_d2_opto",
            f"Dale Opto (r={_sr(conds['dale_d1_d2_opto']['timecourse_corr_vs_markowitz']['pearson_r'], 2)})",
            C_TEAL,
            "-",
        ),
        (
            "ctrl_no_da",
            f"Ctrl No-DA (r={_sr(conds['ctrl_no_da']['timecourse_corr_vs_markowitz']['pearson_r'], 2)})",
            C_SLATE,
            "--",
        ),
        (
            "shuffled_opto",
            f"Shuffled (r={_sr(conds['shuffled_opto']['timecourse_corr_vs_markowitz']['pearson_r'], 2)})",
            C_RED,
            ":",
        ),
    ]:
        vals = conds[key]["mean_fold_change"]
        ax2.plot(xs, vals, marker="s", lw=2.0, ls=ls, color=col, label=lbl)
    ax2.axvspan(0.65, 2.35, color="#CCFBF1", alpha=0.45, zorder=0)
    ax2.axhline(1.0, color="#94A3B8", ls="--", lw=0.8)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(stages)
    ax2.set_ylabel("Syllable Usage Fold-Change")
    ax2.set_ylim(0.0, 3.45)
    fids_live = [
        float(conds[k]["mujoco_3d_fidelity"]) * 100.0
        for k in ("dale_d1_d2_opto", "ctrl_no_da", "shuffled_opto")
        if conds[k].get("mujoco_3d_fidelity") is not None
    ]
    fid_str = (
        f"{_r(min(fids_live), 1)}–{_r(max(fids_live), 1)}% 3D Fidelity"
        if fids_live
        else "3D Syllable Fidelity"
    )
    ax2.set_title(f"B. Live 3D MuJoCo Twin\n{fid_str}")
    ax2.legend(loc="upper left", fontsize=9.0)

    # Panel C: Summary comparison bar (Stim vs Post Retention + Dale Violations)
    ax3 = fig.add_subplot(gs[0, 2])
    c_order = [
        ("dale_d1_d2_opto", "Dale\nOpto"),
        ("ctrl_no_da", "Ctrl\nNoDA"),
        ("shuffled_opto", "Shuf\nDA"),
        ("d1_only_no_d2", "D1-\nOnly"),
        ("free_sign_no_dale", "Free-\nSign"),
    ]
    xb = np.arange(len(c_order))
    stim_fc = [conds[k]["stim_mean_fold_change"] for k, _ in c_order]
    post_fc = [conds[k]["post_retention_fold_change"] for k, _ in c_order]
    dvs = [conds[k]["dale_violations_max"] for k, _ in c_order]
    ax3.bar(xb - 0.18, stim_fc, 0.34, label="Stim Mean", color=C_BLUE)
    ax3.bar(xb + 0.18, post_fc, 0.34, label="Post Washout", color=C_ORANGE)
    ax3.axhline(1.0, color="#94A3B8", ls="--", lw=0.8)
    for i, (sf, pf, dv) in enumerate(zip(stim_fc, post_fc, dvs)):
        tag = "0 v." if dv == 0 else f"{dv}v!"
        fg = "#166534" if dv == 0 else "#991B1B"
        ax3.text(
            i,
            max(sf, pf) + 0.14,
            tag,
            ha="center",
            fontsize=9.2,
            fontweight="bold",
            color=fg,
        )
    ax3.set_xticks(xb)
    ax3.set_xticklabels([lbl for _, lbl in c_order], fontsize=9.0)
    ax3.set_ylim(0.0, 3.45)
    ax3.set_ylabel("Fold-Change vs. Pre")
    ax3.set_title("C. Specificity & Dale Audit\n(Rear, Turn-L, Groom)")
    ax3.legend(loc="upper right", fontsize=9.0)

    fig.suptitle(
        "Reward-Free 3D Syllable Restructuring via Closed-Loop DLS Dopamine (Markowitz & Datta, Nature 2023)",
        fontsize=10.8,
        fontweight="bold",
        y=1.02,
    )
    save_pdf_png(fig, fig_dir, "fig3_markowitz_3d_syllable_learning")


def make_fig4(res: dict, fig_dir: Path = FIG_DIR) -> None:
    sp = res["experiment_2b_markowitz_spontaneous_lags"]
    lags = np.asarray(sp["lags"], dtype=int)
    emp_dyn = np.asarray(sp["empirical_dynamic"], dtype=np.float64)
    emp_sta = np.asarray(sp["empirical_static"], dtype=np.float64)
    sim_dale = np.asarray(sp["sim_dynamic_dale"]["r_tm_curve"], dtype=np.float64)
    sim_sta = np.asarray(sp["sim_static_no_plasticity"]["r_tm_curve"], dtype=np.float64)
    sim_fs = np.asarray(sp["sim_free_sign"]["r_tm_curve"], dtype=np.float64)
    sim_mj = np.asarray(
        sp["sim_dynamic_live_mujoco_3d"]["r_tm_curve"], dtype=np.float64
    )

    fig = plt.figure(figsize=(10.8, 4.4))
    gs = fig.add_gridspec(1, 3, wspace=0.36)

    # Panel A: Empirical Markowitz Dynamic vs Static
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axvspan(0.0, 5.2, color="#EFF6FF", alpha=0.65, zorder=0)
    ax1.axhline(0.0, color="#94A3B8", ls="--", lw=0.8)
    ax1.axvline(0.0, color="#64748B", ls=":", lw=0.9)
    ax1.plot(
        lags,
        emp_dyn,
        marker="o",
        lw=2.1,
        color=C_BLUE,
        label="Real Dynamic RL",
    )
    ax1.plot(
        lags,
        emp_sta,
        marker="s",
        lw=1.8,
        ls="--",
        color=C_SLATE,
        label="Real Static RL",
    )
    ax1.set_xticks(lags[::2])
    ax1.set_ylim(-0.23, 0.30)
    ax1.set_xlabel("Window Lag (Future > 0)")
    ax1.set_ylabel("Transition-Matrix Corr. (r_tm)")
    ax1.set_title("A. Real Mice (Markowitz 2023)\nCausal Future Tail")
    ax1.legend(loc="upper left", fontsize=9.0)

    # Panel B: Digital Twin Spontaneous DA Lag Kernels
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axvspan(0.0, 5.2, color="#EFF6FF", alpha=0.65, zorder=0)
    ax2.axhline(0.0, color="#94A3B8", ls="--", lw=0.8)
    ax2.axvline(0.0, color="#64748B", ls=":", lw=0.9)
    r_d = sp["sim_dynamic_dale"]["corr_vs_emp_dynamic"]
    r_mj = sp["sim_dynamic_live_mujoco_3d"]["corr_vs_emp_dynamic"]
    sta_l1 = float(sp["sim_static_no_plasticity"]["lag_plus1"])
    fs_dv = int(sp["sim_free_sign"]["dale_violations_max"])
    fs_lm1 = float(sim_fs[lags == -1][0])
    ax2.plot(
        lags,
        sim_dale,
        marker="o",
        lw=2.2,
        color=C_TEAL,
        label=f"Dale ({_sr(r_d['pearson_r'], 2)})",
    )
    ax2.plot(
        lags,
        sim_mj,
        marker="^",
        lw=1.8,
        ls="-.",
        color=C_BLUE,
        label=f"3D MJ ({_sr(r_mj['pearson_r'], 2)})",
    )
    ax2.plot(
        lags,
        sim_sta,
        marker="s",
        lw=1.7,
        ls="--",
        color=C_SLATE,
        label=f"Static ({_sr(sta_l1, 2)})",
    )
    ax2.plot(
        lags,
        sim_fs,
        marker="x",
        lw=1.7,
        ls=":",
        color=C_RED,
        label=f"Free ({fs_dv}v!)",
    )
    ax2.annotate(
        f"Acausal\n({_sr(fs_lm1, 2)})",
        xy=(-1, fs_lm1),
        xytext=(-4.9, 0.25),
        arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 1.1},
        fontsize=9.0,
        fontweight="bold",
        color=C_RED,
    )
    ax2.set_xticks(lags[::2])
    ax2.set_ylim(-0.24, 0.40)
    ax2.set_xlabel("Window Lag (Future > 0)")
    ax2.set_ylabel("Transition-Matrix Corr. (r_tm)")
    ax2.set_title("B. Twin Spontaneous DLS DA\nDale Protects Causality")
    ax2.legend(
        loc="lower center",
        fontsize=9.0,
        ncol=2,
        columnspacing=0.6,
        handlelength=1.4,
        framealpha=0.92,
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
    )

    # Panel C: Summary bar of Correlation vs Markowitz & Dale Violations
    ax3 = fig.add_subplot(gs[0, 2])
    items = [
        ("sim_dynamic_dale", "Dale\nDyn", C_TEAL),
        ("sim_d1_only", "D1-\nOnly", C_PURPLE),
        ("sim_dynamic_live_mujoco_3d", "3D\nMJ", C_BLUE),
        ("sim_static_no_plasticity", "Stat\nη=0", C_SLATE),
        ("sim_free_sign", "Free\nSign", C_RED),
    ]
    xk = np.arange(len(items))
    rs = [sp[k]["corr_vs_emp_dynamic"]["pearson_r"] for k, _, _ in items]
    l1 = [sp[k]["lag_plus1"] for k, _, _ in items]
    lm1 = [sp[k]["lag_minus1"] for k, _, _ in items]
    dvs = [sp[k]["dale_violations_max"] for k, _, _ in items]
    ax3.bar(
        xk - 0.18,
        rs,
        0.34,
        label="r vs. Real",
        color=[c for _, _, c in items],
    )
    ax3.bar(
        xk + 0.18,
        [a - b for a, b in zip(l1, lm1)],
        0.34,
        label="l+1 − l−1",
        color="#94A3B8",
    )
    for i, (rv, dv) in enumerate(zip(rs, dvs)):
        tag = "0v" if dv == 0 else f"{dv}v!"
        fg = "#166534" if dv == 0 else "#991B1B"
        ax3.text(
            i,
            max(0.0, float(rv)) + 0.035,
            f"{_r(rv, 2)}\n{tag}",
            ha="center",
            fontsize=9.0,
            fontweight="bold",
            color=fg,
        )
    ax3.set_xticks(xk)
    ax3.set_xticklabels([lbl for _, lbl, _ in items], fontsize=9.0)
    ax3.set_ylim(-0.05, 1.24)
    ax3.axhline(0.0, color="#CBD5E1", lw=0.8)
    ax3.set_ylabel("r / Causal Step")
    ax3.set_title("C. Real-vs-Twin & Dale Audit\nZero External Reward")
    ax3.legend(loc="upper right", fontsize=9.0)

    fig.suptitle(
        "Spontaneous DLS Dopamine Causally Restructures Future 3D Syllable Transitions (Zero External Reward)",
        fontsize=10.8,
        fontweight="bold",
        y=1.02,
    )
    save_pdf_png(fig, fig_dir, "fig4_spontaneous_da_causal_lags")


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-json", type=Path, default=BENCH_PATH)
    parser.add_argument("--results-json", type=Path, default=RES_PATH)
    parser.add_argument("--zh-zip", type=Path, default=ZH_CODE_ZIP)
    parser.add_argument("--out-dir", type=Path, default=FIG_DIR)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _parse_args(argv)
    bench_path = args.bench_json.expanduser().resolve()
    res_path = args.results_json.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    if not bench_path.is_file():
        raise FileNotFoundError(f"Missing benchmark JSON: {bench_path}")
    if not res_path.is_file():
        raise FileNotFoundError(f"Missing study results JSON: {res_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    res = json.loads(res_path.read_text(encoding="utf-8"))
    outlines = _load_ctx_outlines(args.zh_zip.expanduser().resolve())
    make_fig1(bench, res, outlines, fig_dir=out_dir)
    make_fig2(bench, res, fig_dir=out_dir)
    make_fig3(bench, res, fig_dir=out_dir)
    make_fig4(res, fig_dir=out_dir)
    for p in sorted(out_dir.glob("*.png")):
        print("Wrote:", p, f"({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
