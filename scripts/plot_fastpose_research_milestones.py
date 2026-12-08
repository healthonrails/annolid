#!/usr/bin/env python3
"""Generate publication-quality Figure 12 (Post-v2.4 Research Milestones) from sanitized JSON."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    data = json.loads(
        (repo / "paper/annolid_fastpose/research_milestones_results.json").read_text(
            encoding="utf-8"
        )
    )
    out_dir = repo / "paper/annolid_fastpose/figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
        }
    )

    teal = "#0d9488"
    teal_light = "#14b8a6"
    slate = "#475569"
    slate_light = "#94a3b8"
    indigo = "#4f46e5"
    coral = "#e11d48"
    amber = "#d97706"

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.55), dpi=300)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel (a): Mask-Free Re-ID & Fisher SNR Gating (CalMS21 4,881f)
    # ------------------------------------------------------------------
    ax = axes[0]
    ma = data["milestone_a_maskfree_reid"]["calms21_mouse083_4881_frames"]
    labels_a = [
        "Motion-Only\n(FP32, 0 masks)",
        "Mask-Free Re-ID\n(FP32, 0 masks)",
        "Mask-Free Re-ID\n(INT8, 0 masks)",
        "Cutie Mask ID\n(INT8, 1 seed)",
    ]
    idf1_vals = [
        ma["motion_only_fp32"]["idf1_pct"],
        ma["maskfree_reid_auto_fp32"]["idf1_pct"],
        ma["maskfree_reid_smooth_filter_int8"]["idf1_pct"],
        98.64,  # Verified from Table 10 / calms21_cutie_pose_id_results.json
    ]
    map_vals = [
        ma["motion_only_fp32"]["global_id_oks_map_010"] * 100.0,
        ma["maskfree_reid_auto_fp32"]["global_id_oks_map_010"] * 100.0,
        ma["maskfree_reid_smooth_filter_int8"]["global_id_oks_map_010"] * 100.0,
        80.3,
    ]
    x_a = np.arange(len(labels_a))
    w = 0.36
    b1 = ax.bar(
        x_a - w / 2,
        idf1_vals,
        width=w,
        color=[slate_light, teal, teal_light, indigo],
        edgecolor="#0f172a",
        linewidth=0.6,
        label="Global MOT IDF1 (%)",
    )
    b2 = ax.bar(
        x_a + w / 2,
        map_vals,
        width=w,
        color=["#cbd5e1", "#99f6e4", "#ccfbf1", "#c7d2fe"],
        edgecolor="#334155",
        linewidth=0.6,
        hatch="//",
        label="OKS mAP ×100 (σ=0.10)",
    )
    for rect, val in zip(b1, idf1_vals):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            val + 1.4,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#0f172a",
        )
    for rect, val in zip(b2, map_vals):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            val + 1.4,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color="#334155",
        )

    ax.set_xticks(x_a)
    ax.set_xticklabels(labels_a, fontsize=7.6)
    ax.set_ylim(0, 130)
    ax.set_ylabel("Score (%)")
    ax.set_title("(a) Mask-Free Pose Re-ID (CalMS21 4,881f)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="upper left",
        fontsize=7.1,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
    )

    # Fisher SNR safety callout cleanly in top-right headroom (zero bar overlap)
    ax.text(
        0.99,
        0.97,
        "Fisher SNR Gate:\nCalMS21 6.25 (ON)\n5-Fish 2.80 (OFF→100%)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.8,
        color="#0f172a",
        bbox=dict(
            boxstyle="round,pad=0.28",
            facecolor="#f0fdfa",
            edgecolor=teal,
            linewidth=0.8,
        ),
    )

    # ------------------------------------------------------------------
    # Panel (b): MobileNetV3-Small Fast A8W8 Rescue (CLE + STE QAT)
    # ------------------------------------------------------------------
    ax = axes[1]
    mc = data["milestone_c_mobilenetv3_cle_qat_a8w8"]["variants"]
    peaks = data["milestone_c_mobilenetv3_cle_qat_a8w8"][
        "fused_equivalent_max_hidden_activation"
    ]

    pts = [
        ("FP32 Baseline (2.10 MB)", mc["fp32_baseline"], slate, "o", 115, (10, -28)),
        ("PTQ A16W8 (1.36 MB)", mc["ptq_a16w8_baseline"], indigo, "s", 100, (10, 12)),
        (
            "PTQ MinMax A8W8\n(collapsed)",
            mc["ptq_minmax_a8w8_baseline"],
            coral,
            "X",
            115,
            (-112, 8),
        ),
        (
            "CLE (0 ep) + PTQ\n(0.79 MB)",
            mc["cle_0ep_ptq_minmax_a8w8_all"],
            amber,
            "D",
            100,
            (-115, -4),
        ),
        ("CLE+QAT FP32 (2.10 MB)", mc["cle_qat_fp32"], "#0284c7", "o", 115, (10, -4)),
        (
            "CLE+QAT A8W8\n(0.79 MB, ALL ops)",
            mc["cle_qat_a8w8_all_minmax"],
            teal,
            "*",
            260,
            (-76, 12),
        ),
    ]

    for lbl, v, col, mk, sz, (dx, dy) in pts:
        fps = v["cpu_fps_batch8"]
        mp = v["oks_map"]
        ax.scatter(
            fps,
            mp,
            s=sz,
            c=col,
            marker=mk,
            edgecolors="#0f172a",
            linewidths=0.8,
            zorder=5,
        )
        ax.annotate(
            f"{lbl}\n{mp:.4f} mAP · {fps:.1f} FPS",
            xy=(fps, mp),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.9,
            fontweight="bold" if col == teal else "normal",
            color="#0f172a",
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor="#f0fdfa" if col == teal else "white",
                edgecolor=col,
                linewidth=0.8 if col == teal else 0.5,
                alpha=0.95,
            ),
            arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.75),
            zorder=6,
        )

    # Trajectory arrows: PTQ collapsed -> CLE 0-ep -> CLE+QAT A8W8
    x0, y0 = (
        mc["ptq_minmax_a8w8_baseline"]["cpu_fps_batch8"],
        mc["ptq_minmax_a8w8_baseline"]["oks_map"],
    )
    x1, y1 = (
        mc["cle_0ep_ptq_minmax_a8w8_all"]["cpu_fps_batch8"],
        mc["cle_0ep_ptq_minmax_a8w8_all"]["oks_map"],
    )
    x2, y2 = (
        mc["cle_qat_a8w8_all_minmax"]["cpu_fps_batch8"],
        mc["cle_qat_a8w8_all_minmax"]["oks_map"],
    )
    ax.annotate(
        "",
        xy=(x1, y1 - 0.004),
        xytext=(x0, y0 + 0.004),
        arrowprops=dict(arrowstyle="->", color=amber, lw=1.3, ls="--"),
        zorder=4,
    )
    ax.annotate(
        "",
        xy=(x2, y2 - 0.006),
        xytext=(x1, y1 + 0.005),
        arrowprops=dict(arrowstyle="->", color=teal, lw=1.6),
        zorder=4,
    )

    ax.set_xlim(36, 106)
    ax.set_ylim(-0.012, 0.136)
    ax.set_xlabel("Pure Apple M2 CPU Throughput (FPS, batch=8)")
    ax.set_ylabel("Caltech MARS Strict OKS mAP (σ=0.05)")
    ax.set_title("(b) MobileNetV3-Small A8W8 Rescue (CLE + QAT)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.text(
        0.03,
        0.04,
        f"Fused peak act.: {peaks['fp32_baseline']:.0f} → {peaks['cle_0ep']:.1f} (CLE) → {peaks['cle_qat_10ep']:.1f} (QAT)",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.9,
        color="#0f172a",
        bbox=dict(
            boxstyle="round,pad=0.25", facecolor="#fffbeb", edgecolor=amber, lw=0.7
        ),
    )

    # ------------------------------------------------------------------
    # Panel (c): 3-Seed Coat-Contrast & Curled Aug vs. 224x384 Resolution
    # ------------------------------------------------------------------
    ax = axes[2]
    mb = data["milestone_b_coat_contrast_and_curled_aug"]
    ms = mb["multiseed_3seeds_summary"]
    ra = mb["resolution_ablation_existing_baselines"]

    conds = [
        "B0 Control\n(3 seeds)",
        "B1 CLAHE\n(3 seeds)",
        "B3 CLAHE+Aug\n(3 seeds)",
        "224×384\n(N=400)",
    ]
    wb_mean = [
        ms["B0_control_standard_ft10"]["white_to_black_rmse_ratio"]["mean"],
        ms["B1_clahe_blend_ft10"]["white_to_black_rmse_ratio"]["mean"],
        ms["B3_clahe_blend_plus_aug_ft10"]["white_to_black_rmse_ratio"]["mean"],
        ra["v22_r18_n400_224"]["white_to_black_rmse_ratio"],
    ]
    wb_std = [
        ms["B0_control_standard_ft10"]["white_to_black_rmse_ratio"]["std"],
        ms["B1_clahe_blend_ft10"]["white_to_black_rmse_ratio"]["std"],
        ms["B3_clahe_blend_plus_aug_ft10"]["white_to_black_rmse_ratio"]["std"],
        0.0,
    ]
    sw_mean = [
        ms["B0_control_standard_ft10"]["curled_swap_rate"]["mean"] * 100.0,
        ms["B1_clahe_blend_ft10"]["curled_swap_rate"]["mean"] * 100.0,
        ms["B3_clahe_blend_plus_aug_ft10"]["curled_swap_rate"]["mean"] * 100.0,
        ra["v22_r18_n400_224"]["curled_swap_rate"] * 100.0,
    ]
    sw_std = [
        ms["B0_control_standard_ft10"]["curled_swap_rate"]["std"] * 100.0,
        ms["B1_clahe_blend_ft10"]["curled_swap_rate"]["std"] * 100.0,
        ms["B3_clahe_blend_plus_aug_ft10"]["curled_swap_rate"]["std"] * 100.0,
        0.0,
    ]

    x_c = np.arange(len(conds))
    wc = 0.36
    ax_r = ax.twinx()

    bars_wb = ax.bar(
        x_c - wc / 2,
        wb_mean,
        yerr=wb_std,
        width=wc,
        capsize=3,
        color=[slate_light, teal_light, teal, indigo],
        edgecolor="#0f172a",
        linewidth=0.6,
        error_kw=dict(ecolor="#0f172a", lw=0.9),
        label="White / Black RMSE Ratio (↓)",
    )
    bars_sw = ax_r.bar(
        x_c + wc / 2,
        sw_mean,
        yerr=sw_std,
        width=wc,
        capsize=3,
        color=["#fda4af", "#fb7185", coral, "#be123c"],
        edgecolor="#0f172a",
        linewidth=0.6,
        alpha=0.88,
        error_kw=dict(ecolor="#0f172a", lw=0.9),
        label="Curled L/R Swap Rate % (↓)",
    )

    for rect, val, sd in zip(bars_wb, wb_mean, wb_std):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            val + sd + 0.025,
            f"{val:.2f}×",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#0f766e",
        )
    for rect, val, sd in zip(bars_sw, sw_mean, sw_std):
        ax_r.text(
            rect.get_x() + rect.get_width() / 2,
            val + sd + 0.25,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#9f1239",
        )

    ax.axvline(2.5, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax.set_xticks(x_c)
    ax.set_xticklabels(conds, fontsize=7.6)
    ax.set_ylim(1.0, 1.92)
    ax_r.set_ylim(6.0, 14.8)
    ax.set_ylabel("White / Black RMSE Ratio (↓)", color="#0f766e")
    ax_r.set_ylabel("Curled-Compact L/R Swap (% ↓)", color="#9f1239")
    ax.tick_params(axis="y", colors="#0f766e")
    ax_r.tick_params(axis="y", colors="#9f1239")
    ax.set_title("(c) 3-Seed Coat-Contrast & Curled Aug (MARS)")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax_r.spines["top"].set_visible(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(
        h1 + h2,
        l1 + l2,
        loc="upper right",
        fontsize=7.0,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
    )

    plt.tight_layout(w_pad=2.0)
    for ext in ("pdf", "png"):
        out_p = out_dir / f"fig12_research_milestones.{ext}"
        fig.savefig(out_p, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved fig12_research_milestones.{pdf,png} ->", out_dir)


if __name__ == "__main__":
    main()
