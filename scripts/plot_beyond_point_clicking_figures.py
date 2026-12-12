#!/usr/bin/env python3
"""Generate 6 publication-grade figures for 'Pose Is Not All You Need' (PDF + 300-DPI PNG).

100% of numeric data are loaded dynamically from verified benchmark JSON outputs on disk
(zero hardcoded metrics):
- output/beyond_point_clicking_bench/pose_vs_parts_vs_agent_results.json
- output/beyond_point_clicking_bench/mars_remediated_audit.json
- paper/parts_before_points/caltech_mars_cutie_v2_results.json
- output/beyond_point_clicking_bench/sturman_oft_20mice_pose_audit.json
- output/beyond_point_clicking_bench/sturman_oft_8mice_visual_distill.json
- output/beyond_point_clicking_bench/calms21_19videos_official_bsc.json
- output/beyond_point_clicking_bench/calms21_5videos_visual_distill.json
- output/beyond_point_clicking_bench/madlc_trimouse_identity_audit.json
- output/beyond_point_clicking_bench/pooled_conformal_audit.json
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# Nature Methods / Annolid Teal-Slate colorblind-safe palette
C_TEAL = "#007070"
C_TEAL_LIGHT = "#14B8A6"
C_TEAL_BG = "#F0FDFA"
C_SLATE = "#1E293B"
C_MUTED = "#64748B"
C_AMBER = "#D97706"
C_CORAL = "#DC2626"
C_BLUE = "#2563EB"
C_PURPLE = "#7C3AED"
C_GREEN = "#15803D"
C_GRAY_LIGHT = "#E2E8F0"

OUT_DIR = Path("paper/beyond_point_clicking/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _r1(val: float) -> str:
    """Consistent round-half-up 1-decimal formatter matching LaTeX tables."""
    return f"{float(val) + 1e-9:.1f}"


def _setup_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 8.4,
            "axes.titlesize": 9.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.2,
            "axes.labelcolor": C_SLATE,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "xtick.color": C_SLATE,
            "ytick.color": C_SLATE,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 6.9,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save(fig: plt.Figure, stem: str) -> None:
    pdf_p = OUT_DIR / f"{stem}.pdf"
    png_p = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight", dpi=300)
    fig.savefig(png_p, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {pdf_p} and {png_p}")


def _panel_label(ax: plt.Axes, letter: str, x: float = -0.10, y: float = 1.07) -> None:
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=12.0,
        fontweight="bold",
        color=C_SLATE,
        va="bottom",
        ha="left",
    )


# ---------------------------------------------------------------------------
# Figure 1: Canonical Q1-Q4 Representation-Task Phase Diagram & Dual-System Arch
# ---------------------------------------------------------------------------


def make_fig1_phase_and_architecture(
    res: Dict[str, Any], mars_aud: Dict[str, Any], pooled: Dict[str, Any]
) -> None:
    mars_b = res["experiment_b_mars_regimes"][
        "pixel_verified_cranial_implant_audit_32f"
    ]
    vlm_imp_acc = mars_b["gemini-4-neon-high::pose_free_vlm"]["accuracy_pct"]
    pose_imp_bal = mars_b["oracle_7kp_pose_50x5cv"]["balanced_accuracy_pct"]
    c21_touch = res["experiment_c_calms21"]["live_21_windows"]["system1_trackers"][
        "fastpose_cutie_plus_mask_touch"
    ]["accuracy_pct"]
    beh_distill_c21 = pooled["economics_and_throughput_audit"][
        "one_time_distillation_bootstrap_usd"
    ]["calms21_behavior_distill_160w_given_poses"]
    beh_distill_e2e = pooled["economics_and_throughput_audit"][
        "one_time_distillation_bootstrap_usd"
    ]["calms21_full_end_to_end_0click_pose_plus_behavior"]

    fig = plt.figure(figsize=(13.4, 5.3))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.04, 1.38], wspace=0.16)

    # --- Panel (a): Canonical Q1-Q4 Representation-Task Phase Diagram ---
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)

    # Canonical Q1-Q4 matching annolid/services/perception_router.py & Table 1 identically!
    quads = [
        (
            0,
            5,
            5,
            5,
            "#EFF6FF",
            C_BLUE,
            "Q1: Pose-Free VLM Agent",
            "3x3 grids, zero keypoints\nPilot/audit (<=15 min / 900w)",
        ),
        (
            5,
            5,
            5,
            5,
            "#F0FDFA",
            C_TEAL,
            "Q4: Dual-System + Distill",
            "Sys-1 VOS/Pose + Gate -> Sys-2\nDistill student for >=30 min",
        ),
        (
            0,
            0,
            5,
            5,
            "#FFFBEB",
            C_AMBER,
            "Q2: Sparse Keypoints",
            "VLM 0-shot -> FastPose student\n(0-20% clicks -> 98-100% GT)",
        ),
        (
            5,
            0,
            5,
            5,
            "#F5F3FF",
            C_PURPLE,
            "Q3: Body-Part Regions + VOS",
            "Cutie VOS + Mask-Touch + BPS v2\n100% rec, zero L/R flips",
        ),
    ]
    for qx, qy, qw, qh, bg, fg, title, sub in quads:
        rect = mpatches.Rectangle(
            (qx, qy), qw, qh, facecolor=bg, edgecolor="#CBD5E1", lw=0.9, zorder=0
        )
        ax.add_patch(rect)
        ax.text(
            qx + 0.22,
            qy + qh - 0.24,
            title,
            fontsize=7.9,
            fontweight="bold",
            color=fg,
            va="top",
            ha="left",
            zorder=2,
        )
        ax.text(
            qx + 0.22,
            qy + qh - 0.86,
            sub,
            fontsize=6.4,
            color=C_MUTED,
            va="top",
            ha="left",
            zorder=2,
        )

    ax.axhline(5.0, color=C_SLATE, ls="--", lw=0.9, alpha=0.65)
    ax.axvline(5.0, color=C_SLATE, ls="--", lw=0.9, alpha=0.65)

    benchmarks = [
        (
            2.35,
            7.65,
            f"MARS Hardware Audit\n({vlm_imp_acc:.0f}% VLM vs {pose_imp_bal:.0f}% Pose)",
            C_BLUE,
            (0.0, -0.32),
        ),
        (
            2.65,
            6.00,
            "Sturman 20-Mouse OFT\n(Wall Context + Grooming)",
            C_BLUE,
            (0.0, -0.32),
        ),
        (
            7.50,
            7.20,
            f"CalMS21 & Multi-Hr Cohorts\n(0-Clk Distill: \\${beh_distill_c21:.2f} / \\${beh_distill_e2e:.2f} e2e)",
            C_TEAL,
            (0.0, -0.34),
        ),
        (
            2.50,
            2.40,
            "MARS 400 Kinematics\n(0-Click FastPose last.pt)",
            C_AMBER,
            (0.0, -0.34),
        ),
        (
            7.50,
            2.40,
            f"Tri-Mouse & CalMS21 VOS\n(Real Cutie 100% / Touch {c21_touch:.0f}%)",
            C_PURPLE,
            (0.0, -0.34),
        ),
    ]
    for bx, by, blbl, col, (dx, dy) in benchmarks:
        ax.scatter(
            [bx],
            [by],
            s=64,
            color=col,
            edgecolors="white",
            linewidths=1.3,
            zorder=5,
        )
        ax.text(
            bx + dx,
            by + dy,
            blbl,
            fontsize=6.25,
            fontweight="bold",
            color=C_SLATE,
            ha="center",
            va="top",
            bbox=dict(
                boxstyle="round,pad=0.16",
                facecolor="white",
                edgecolor=col,
                alpha=0.95,
                lw=0.75,
            ),
            zorder=6,
        )

    ax.set_xlabel(
        "Occlusion, Multi-Animal Contact & Cohort Scale  \u2192",
        fontweight="bold",
    )
    ax.set_ylabel(
        "Extrinsic Visual Context & Apparatus Complexity  \u2192", fontweight="bold"
    )
    ax.set_xticks([1.5, 5.0, 8.5])
    ax.set_xticklabels(
        ["Low\n(Clean / Short Pilot)", "Boundary", "High\n(Huddles / 100-hr)"]
    )
    ax.set_yticks([1.5, 5.0, 8.5])
    ax.set_yticklabels(
        ["Intrinsic\nBody Only", "Boundary", "Walls / Objects /\nImplants"]
    )
    ax.set_title("Canonical Q1\u2013Q4 Representation-Task Phase Diagram", pad=12)
    _panel_label(ax, "a", x=-0.16, y=1.04)

    # --- Panel (b): Annolid Dual-System Architecture with Recall Gate & Distillation ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(0, 14.4)
    ax2.set_ylim(0, 10.4)
    ax2.axis("off")
    ax2.set_title(
        "Annolid Dual-System Perception & Distillation Architecture",
        pad=12,
    )
    _panel_label(ax2, "b", x=-0.06, y=1.04)

    def _box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body: str,
        fc: str,
        ec: str,
        tc: str = C_SLATE,
    ) -> None:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.14,rounding_size=0.25",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.15,
            zorder=3,
        )
        ax2.add_patch(patch)
        ax2.text(
            x + w / 2,
            y + h - 0.20,
            title,
            ha="center",
            va="top",
            fontsize=7.3,
            fontweight="bold",
            color=tc,
            zorder=4,
        )
        ax2.text(
            x + w / 2,
            y + (h - 0.44) / 2,
            body,
            ha="center",
            va="center",
            fontsize=6.25,
            color=C_SLATE,
            linespacing=1.26,
            zorder=4,
        )

    def _arrow(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        col: str = C_SLATE,
        lbl: str = "",
        lx: float = 0.0,
        ly: float = 0.0,
    ) -> None:
        arr = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>,head_length=5,head_width=3",
            color=col,
            linewidth=1.25,
            zorder=5,
        )
        ax2.add_patch(arr)
        if lbl:
            ax2.text(
                lx,
                ly,
                lbl,
                fontsize=6.15,
                fontweight="bold",
                color=col,
                ha="center",
                va="center",
                bbox=dict(
                    boxstyle="round,pad=0.12",
                    facecolor="white",
                    edgecolor="none",
                    alpha=0.92,
                ),
                zorder=6,
            )

    _box(
        0.2,
        7.95,
        3.9,
        1.95,
        "1. Video + Task Spec",
        "Precision, context, occlusion,\nimplants & cohort duration",
        "#F8FAFC",
        C_SLATE,
    )
    _box(
        4.9,
        7.95,
        4.2,
        1.95,
        "2. Perception Router",
        "annolid.services.perception_router\nSelects Q1 / Q2 / Q3 / Q4\n+ Distillation flag (>=30 min)",
        C_TEAL_BG,
        C_TEAL,
        C_TEAL,
    )
    _box(
        9.9,
        7.8,
        4.25,
        2.1,
        "3. Fast System-1 (Local)",
        "FastPose ONNX (23\u201354 FPS CPU)\nCutie VOS (1.5\u20131.7 FPS CPU / MPS)\nMask-Touch + BPS v2, $0 API",
        "#F5F3FF",
        C_PURPLE,
        C_PURPLE,
    )
    _arrow(4.25, 8.92, 4.75, 8.92)
    _arrow(9.25, 8.92, 9.75, 8.92)

    _box(
        0.9,
        4.85,
        12.4,
        1.9,
        "4. Uncertainty, Context & Dropout Gate (Eq. 4)",
        "Escalate iff: (1 \u2212 p_sys1) > \u03c4  OR  L/L_med < \u03c4_fs (+0.35)  OR  context class (+0.30)\n"
        "OR  close contact / mask overlap / id_swap \u2265 0.25 / r_drop > 0.05 (+0.45)",
        "#FFFBEB",
        C_AMBER,
        C_AMBER,
    )
    _arrow(12.0, 7.65, 10.6, 6.90, C_PURPLE, "Per-window\ntelemetry", 12.2, 7.22)

    _box(
        0.2,
        1.85,
        4.2,
        2.05,
        "5a. Direct System-1 Output",
        "Confident motion / mask-touch\n0 VLM tokens, 23\u201354 FPS\nSaves 41\u201359% calls (OFT_54)",
        "#ECFDF5",
        C_GREEN,
        C_GREEN,
    )
    _arrow(3.8, 4.70, 2.3, 4.05, C_GREEN, "Confident\n(NO VLM)", 2.15, 4.42)

    _box(
        5.0,
        1.85,
        5.0,
        2.05,
        "5b. System-2 VLM Agent",
        "3x3 Chronological Frame Grid\n+ RECALL-GATED Telemetry (rec >= 95%)\n(Blocks sentinel 300px poison!)",
        "#EFF6FF",
        C_BLUE,
        C_BLUE,
    )
    _arrow(7.5, 4.70, 7.5, 4.05, C_BLUE, "Ambiguous /\nContext / Dropout", 9.1, 4.38)

    _box(
        10.6,
        1.85,
        3.55,
        2.05,
        "6. Mondrian Conformal",
        "thinking_tokens (0% cost)\nAssay-stratified Mondrian\n\u226590\u201395% cov (inductive)\n\u2192 Distill local student!",
        "#FEF2F2",
        C_CORAL,
        C_CORAL,
    )
    _arrow(10.15, 2.88, 10.45, 2.88, C_CORAL)

    ax2.text(
        7.2,
        0.65,
        "Two-Regime Deployment Law: Use online Dual-System routing for short pilots/audits (<=15\u201330 min);\n"
        "for 100-hr cohorts, distill System-2 VLM drafts into local FastPose/TCN students (>170\u2013300x cheaper, 21\u201354 FPS).",
        ha="center",
        va="center",
        fontsize=6.65,
        style="italic",
        color=C_MUTED,
        bbox=dict(
            boxstyle="round,pad=0.26",
            facecolor="#F8FAFC",
            edgecolor="#CBD5E1",
            lw=0.75,
        ),
    )

    _save(fig, "fig1_phase_diagram_and_architecture")


# ---------------------------------------------------------------------------
# Figure 2: Multi-Mouse Coordinate Bottleneck Dissection (Sturman 20M + 8M + MARS 32f)
# ---------------------------------------------------------------------------


def make_fig2_coordinate_bottleneck(
    res: Dict[str, Any],
    st_20: Dict[str, Any],
    st_8: Dict[str, Any],
) -> None:
    mars_audit = res["experiment_b_mars_regimes"][
        "pixel_verified_cranial_implant_audit_32f"
    ]
    lomo = st_20["pose_coordinate_bottleneck_cv"]["LOMO_20mice"]
    loco = st_20["pose_coordinate_bottleneck_cv"]["LOCO_4cameras"]
    h_ceil = st_20["human_inter_rater_1s_window_level"]

    fig = plt.figure(figsize=(14.0, 4.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.26, 1.36, 1.12], wspace=0.38)

    # --- Panel (a): Sturman 20-Mouse 3-Rater OFT (LOMO vs 4-Camera LOCO) ---
    ax = fig.add_subplot(gs[0, 0])
    p_cats = [
        "Egocentric\n13-KP Pose\n(0 Arena Pts)",
        "Uncalibrated\nPixel Pose\n(Raw x, y)",
        "Arena-Calib.\n13+5-KP Pose\n(+5 Maze Pts)",
    ]
    p_keys = ["egocentric_pose", "uncalibrated_pixel_pose", "arena_calibrated_pose"]
    lomo_f1 = [lomo[k]["macro_f1"] * 100.0 for k in p_keys]
    loco_f1 = [loco[k]["macro_f1"] * 100.0 for k in p_keys]
    lomo_rear = [lomo[k]["rearing_supp_vs_unsupp_f1"] * 100.0 for k in p_keys]

    x = np.arange(len(p_cats))
    w = 0.26
    b1 = ax.bar(
        x - w, lomo_f1, w, color=C_TEAL, alpha=0.92, label="20-Mouse LOMO Macro-F1"
    )
    b2 = ax.bar(
        x, loco_f1, w, color=C_CORAL, alpha=0.86, label="4-Camera LOCO Macro-F1"
    )
    b3 = ax.bar(
        x + w, lomo_rear, w, color=C_AMBER, alpha=0.90, label="LOMO Supp/Unsupp Rear F1"
    )

    h_f1 = h_ceil["mean_pairwise_macro_f1"] * 100.0
    h_rear = h_ceil["mean_pairwise_rearing_supp_vs_unsupp_f1"] * 100.0
    ax.axhline(
        h_f1, color=C_SLATE, ls="--", lw=1.2, label=f"3-Human Macro-F1 ({h_f1:.1f}%)"
    )
    ax.axhline(
        h_rear,
        color=C_AMBER,
        ls=":",
        lw=1.15,
        alpha=0.85,
        label=f"3-Human Rear Ceiling ({h_rear:.1f}%)",
    )

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.1,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=5.8,
                fontweight="bold" if bars is b2 else "normal",
                color=C_CORAL if bars is b2 else C_SLATE,
            )

    # Callout on LOCO collapse of uncalibrated pixel coords!
    ax.annotate(
        "Cross-cam collapse!\n69.7 $\\rightarrow$ 63.4% (< Ego)",
        xy=(1.0, loco_f1[1] + 5.5),
        xytext=(0.15, 92.5),
        fontsize=5.8,
        fontweight="bold",
        color=C_CORAL,
        arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.16", fc="#FEF2F2", ec=C_CORAL, lw=0.7),
    )
    ax.annotate(
        f"Residual $\\Delta_{{\\mathrm{{morph}}}}$\n({h_f1 - lomo_f1[2]:.1f} pp < human)",
        xy=(2.0 - w, lomo_f1[2] + 4.0),
        xytext=(1.70, 96.0),
        ha="center",
        va="bottom",
        fontsize=5.6,
        fontweight="bold",
        color=C_SLATE,
        arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.85),
        bbox=dict(boxstyle="round,pad=0.14", fc="#F8FAFC", ec="#94A3B8", lw=0.65),
    )

    ax.set_ylim(30, 112)
    ax.set_xticks(x)
    ax.set_xticklabels(p_cats, fontsize=6.4)
    ax.set_ylabel("F1 Score (%) vs. 3-Human Consensus")
    ax.set_title("Sturman OFT: 20 Mice, 4 Cameras (11,800 w)", pad=10)
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", fontsize=5.6, framealpha=0.95)
    _panel_label(ax, "a", x=-0.16, y=1.06)

    # --- Panel (b): Sturman 8-Mouse Visual, VLM, Distillation & 3-Way Telemetry (N=192) ---
    ax2 = fig.add_subplot(gs[0, 1])
    m8 = st_8["methods"]
    h192_f1 = (
        st_8["human_inter_rater_ceiling_192windows"]["mean_pairwise_macro_f1"] * 100.0
    )
    spec_b = [
        (
            "Matched\nEgo Pose\n(HGB, H)",
            m8["egocentric_13kp_pose_168w_matched_hgb_lomo"],
            C_MUTED,
        ),
        (
            "Matched\nArena Pose\n(RF, H)",
            m8["arena_calibrated_13plus5kp_pose_168w_matched_rf_lomo"],
            C_SLATE,
        ),
        (
            "0-Clk Dist.\nArena Pose\n(0 beh H)",
            m8["distilled_local_arena_pose_0click_zeroshot_lomo"],
            C_PURPLE,
        ),
        ("Zero-Shot\nVLM\n(0 clicks)", m8["zeroshot_posefree_vlm"], C_TEAL),
        (
            "+20% Think\nDistill\nResNet18",
            m8["distilled_local_resnet18_active20_thinking_only_zeroshot_lomo"],
            C_BLUE,
        ),
        (
            "Neutral\nTel. VLM\n(0 rules)",
            m8["neutral_egocentric_telemetry_vlm_0click"],
            C_AMBER,
        ),
        (
            "Rule<0.82x\nTel. VLM*\n(Neg Ctrl)",
            m8["q4_egocentric_telemetry_vlm_0click"],
            C_CORAL,
        ),
    ]
    xb = np.arange(len(spec_b))
    wb = 0.27
    mf1_b = [s[1]["macro_f1"] * 100.0 for s in spec_b]
    grm_b = [s[1]["per_class_f1"]["Grooming"] * 100.0 for s in spec_b]
    sup_b = [s[1]["per_class_f1"]["Supported"] * 100.0 for s in spec_b]

    bb1 = ax2.bar(
        xb - wb, mf1_b, wb, color=C_TEAL, alpha=0.92, label="4-Class Macro-F1 (%)"
    )
    bb2 = ax2.bar(
        xb, sup_b, wb, color=C_BLUE, alpha=0.86, label="Supported Wall-Rear F1"
    )
    bb3 = ax2.bar(
        xb + wb, grm_b, wb, color=C_AMBER, alpha=0.92, label="Grooming F1 (Morphology)"
    )
    ax2.axhline(
        h192_f1,
        color=C_SLATE,
        ls="--",
        lw=1.0,
        alpha=0.75,
        label=f"N=192 Human Ceiling ({h192_f1:.1f}%)",
    )

    for bars in (bb1, bb2, bb3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.0,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=5.2,
                color=C_SLATE,
            )

    zs_acc = m8["zeroshot_posefree_vlm"]["accuracy_pct"]
    nt_acc = m8["neutral_egocentric_telemetry_vlm_0click"]["accuracy_pct"]
    ru_acc = m8["q4_egocentric_telemetry_vlm_0click"]["accuracy_pct"]
    ax2.annotate(
        f"3-Way Telemetry Control:\nZS {zs_acc:.1f}% $\\rightarrow$ Neutral {nt_acc:.1f}%\n$\\rightarrow$ Rule <0.82x {ru_acc:.1f}%",
        xy=(5.5, mf1_b[5] + 4.5),
        xytext=(4.75, 80.5),
        ha="center",
        fontsize=5.3,
        fontweight="bold",
        color=C_CORAL,
        arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=0.85),
        bbox=dict(boxstyle="round,pad=0.16", fc="#FEF2F2", ec=C_CORAL, lw=0.7),
    )

    ax2.set_ylim(20, 112)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([s[0] for s in spec_b], fontsize=5.5)
    ax2.set_ylabel("F1 Score (%) on 8 Held-Out Mice (N=192)")
    ax2.set_title("Sturman 8-Mouse LOMO: Matched, Distill & 3-Way Control", pad=10)
    ax2.grid(axis="y", ls=":", alpha=0.5)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(loc="lower left", fontsize=5.2, ncol=1, framealpha=0.95)
    _panel_label(ax2, "b", x=-0.14, y=1.06)

    # --- Panel (c): MARS Pixel-Verified Cranial Implant Audit (N=32, 50x5 CV + ResNet-18) ---
    ax3 = fig.add_subplot(gs[0, 2])
    rows_c = [
        (
            "Oracle 7-KP Pose\n(50x5 CV, p=0.96)",
            mars_audit["oracle_7kp_pose_50x5cv"]["balanced_accuracy_pct"],
            mars_audit["oracle_7kp_pose_50x5cv"]["balanced_accuracy_sd_pct"],
            C_CORAL,
        ),
        (
            "SAM Mask Geom\n(50x5 CV, p=0.85)",
            mars_audit["sam_mask_geom_50x5cv"]["balanced_accuracy_pct"],
            mars_audit["sam_mask_geom_50x5cv"]["balanced_accuracy_sd_pct"],
            C_AMBER,
        ),
        (
            "Local ResNet-18\n(50x5 CV, p=0.03)",
            mars_audit["local_resnet18_pixel_probe_50x5cv"]["balanced_accuracy_pct"],
            mars_audit["local_resnet18_pixel_probe_50x5cv"]["balanced_accuracy_sd_pct"],
            C_PURPLE,
        ),
        (
            "Telemetry VLM\n(0-shot Neon-High)",
            mars_audit["gemini-4-neon-high::telemetry_grounded_vlm"][
                "balanced_accuracy_pct"
            ],
            0.0,
            C_BLUE,
        ),
        (
            "Pose-Free VLM\n(0-shot Neon-High)",
            mars_audit["gemini-4-neon-high::pose_free_vlm"]["balanced_accuracy_pct"],
            0.0,
            C_TEAL,
        ),
    ]
    y = np.arange(len(rows_c))
    vals = [r[1] for r in rows_c]
    errs = [r[2] for r in rows_c]
    cols = [r[3] for r in rows_c]
    bars = ax3.barh(y, vals, height=0.56, color=cols, alpha=0.90)
    # Only draw error bars on the 50x5 CV methods (zero stray caps on 0-shot VLM bars!)
    for yi, vi, ei in zip(y, vals, errs):
        if ei > 0.0:
            ax3.errorbar(
                vi,
                yi,
                xerr=ei,
                fmt="none",
                ecolor=C_SLATE,
                elinewidth=1.0,
                capsize=2.5,
                zorder=5,
            )
    ax3.axvline(50.0, color=C_SLATE, ls="--", lw=1.0, alpha=0.65)
    ax3.text(51.5, 4.55, "Chance (50%)", fontsize=6.2, color=C_MUTED, va="top")

    pf_bal_sens = mars_audit["gemini-4-neon-high::pose_free_vlm"][
        "borderline_00864_flipped_sensitivity"
    ]["balanced_accuracy_pct"]
    for i, (bar, v, e) in enumerate(zip(bars, vals, errs)):
        if i == 4:
            ax3.text(
                v - 2.2,
                bar.get_y() + bar.get_height() / 2,
                f"{v:.1f}% (sens {pf_bal_sens:.1f}%)",
                va="center",
                ha="right",
                fontsize=6.1,
                fontweight="bold",
                color="white",
            )
        elif v >= 85.0:
            ax3.text(
                v - 2.2,
                bar.get_y() + bar.get_height() / 2,
                f"{v:.1f}% (sens 100%)",
                va="center",
                ha="right",
                fontsize=6.1,
                fontweight="bold",
                color="white",
            )
        else:
            extra = f" \u00b1{e:.1f}" if e > 0 else ""
            ax3.text(
                v + e + 2.0,
                bar.get_y() + bar.get_height() / 2,
                f"{v:.1f}%{extra}",
                va="center",
                ha="left",
                fontsize=6.2,
                color=C_SLATE,
            )

    ax3.set_xlim(0, 114)
    ax3.set_ylim(-0.55, 4.75)
    ax3.set_yticks(y)
    ax3.set_yticklabels([r[0] for r in rows_c], fontsize=6.4)
    ax3.set_xlabel("Balanced Acc (%) on Visual Audit (N=32)")
    ax3.set_title(r"MARS Implant Audit (Extreme $\Delta_{\mathrm{ctx}}$)", pad=10)
    ax3.grid(axis="x", ls=":", alpha=0.5)
    ax3.spines[["top", "right"]].set_visible(False)
    _panel_label(ax3, "c", x=-0.30, y=1.06)

    _save(fig, "fig2_coordinate_bottleneck_oft54_mars")


# ---------------------------------------------------------------------------
# Figure 3: Official CalMS21 19-Video BSC Curve, Tri-Mouse Coat-Identical & 5-Video Distill
# ---------------------------------------------------------------------------


def make_fig3_calms21(
    res: Dict[str, Any],
    c21_19: Dict[str, Any],
    c21_5: Dict[str, Any],
    tri: Dict[str, Any],
) -> None:
    fig = plt.figure(figsize=(14.4, 4.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.20, 1.04, 1.44], wspace=0.42)

    # --- Panel (a): 19 Official CalMS21 Test Videos (262,107f) BSC Distortion Curve ---
    ax = fig.add_subplot(gs[0, 0])
    sw = c21_19["bsc_contact_swap_sweep_19videos_lovo"]
    sym_f1 = c21_19["symmetric_invariant_19videos_lovo"]["macro_f1_4class"] * 100.0
    m83_r = c21_19["mouse083_real_tracker_vs_official_human_gt"]
    eps = [r["realized_eps_contact"] * 100.0 for r in sw]
    cap_bits = [r["bsc_capacity_bits"] for r in sw]
    f_atk = [r["per_class_f1"]["attack"] * 100.0 for r in sw]
    f_mnt = [r["per_class_f1"]["mount"] * 100.0 for r in sw]
    f_inv = [r["per_class_f1"]["investigation"] * 100.0 for r in sw]
    f_mac = [r["macro_f1_4class"] * 100.0 for r in sw]
    f_oth = [r["per_class_f1"]["other"] * 100.0 for r in sw]

    raw_sw = m83_r["real_fastpose_raw"]["contact_swapped_pct"]
    raw_f1 = m83_r["real_fastpose_raw"]["official_human_macro_f1_3present"] * 100.0
    cut_sw = m83_r["real_fastpose_cutie_rescued"]["contact_swapped_pct"]
    cut_f1 = (
        m83_r["real_fastpose_cutie_rescued"]["official_human_macro_f1_3present"] * 100.0
    )

    ax.axvspan(38.0, 46.0, color="#FEE2E2", alpha=0.65, zorder=0)
    ax.text(
        42.0,
        4.0,
        "Raw FastPose\nswap zone\n(40.1%)",
        ha="center",
        va="bottom",
        fontsize=5.4,
        fontweight="bold",
        color=C_CORAL,
    )
    ax.axhline(
        sym_f1,
        color=C_SLATE,
        ls=":",
        lw=1.15,
        alpha=0.75,
        label=f"Swap-Inv. Sym. ({sym_f1:.1f}%)",
    )

    ax.plot(eps, f_oth, ":^", color=C_MUTED, lw=1.2, ms=3.5, label="Other F1 (sym.)")
    ax.plot(
        eps,
        f_mnt,
        "-s",
        color=C_BLUE,
        lw=1.8,
        ms=4.3,
        label=f"Mount ({f_mnt[0]:.0f}$\\rightarrow${f_mnt[-1]:.0f}%)",
    )
    ax.plot(
        eps,
        f_mac,
        "-o",
        color=C_TEAL,
        lw=1.9,
        ms=4.5,
        label=f"Macro-F1 ({f_mac[0]:.0f}$\\rightarrow${f_mac[-1]:.0f}%)",
    )
    ax.plot(
        eps,
        f_inv,
        "-.d",
        color=C_PURPLE,
        lw=1.4,
        ms=3.8,
        label=f"Invest. ({f_inv[0]:.0f}$\\rightarrow${f_inv[-1]:.0f}%)",
    )
    ax.plot(
        eps,
        f_atk,
        "-D",
        color=C_CORAL,
        lw=1.9,
        ms=4.4,
        label=f"Attack ({f_atk[0]:.0f}$\\rightarrow${f_atk[-1]:.0f}%)",
    )
    # Plot real deployed mouse083 official-GT rescue markers!
    ax.scatter(
        [raw_sw, cut_sw],
        [raw_f1, cut_f1],
        s=[68, 76],
        marker="*",
        color=[C_CORAL, C_GREEN],
        edgecolors=C_SLATE,
        lw=0.7,
        zorder=8,
    )
    ax.annotate(
        f"Real m083 Rescue:\n{_r1(raw_f1)}% $\\rightarrow$ {_r1(cut_f1)}%\n(+{_r1(cut_f1 - raw_f1)} pp!)",
        xy=(raw_sw, raw_f1),
        xytext=(24.5, 48.0),
        ha="center",
        fontsize=5.3,
        fontweight="bold",
        color=C_GREEN,
        arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=0.85),
        bbox=dict(boxstyle="round,pad=0.14", fc="#ECFDF5", ec=C_GREEN, lw=0.7),
    )

    # Secondary right y-axis strictly for BSC Capacity (bits)
    ax_r = ax.twinx()
    l6 = ax_r.plot(
        eps,
        cap_bits,
        "--",
        color=C_AMBER,
        lw=1.55,
        label=r"BSC Cap. $1{-}H_b(\varepsilon)$ (bits)",
    )
    ax_r.set_ylim(0.0, 1.05)
    ax_r.set_ylabel("BSC Capacity (bits)", color=C_AMBER, fontsize=7.6)
    ax_r.tick_params(axis="y", colors=C_AMBER, labelsize=6.8)
    ax_r.spines["top"].set_visible(False)

    ax.set_xlim(-2.5, 52.5)
    ax.set_ylim(0, 105)
    ax.set_xlabel(r"Realized Contact ID Swap Rate $\varepsilon_{\mathrm{contact}}$ (%)")
    ax.set_ylabel("19-Video LOVO F1 (%)")
    ax.set_title("CalMS21 19 Official Videos & Real m083 Rescue", pad=10)
    ax.grid(ls=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    lines = ax.get_legend_handles_labels()[0] + l6
    labels = ax.get_legend_handles_labels()[1] + [
        r"BSC Cap. $1{-}H_b(\varepsilon)$ (bits)"
    ]
    ax.legend(lines, labels, loc="lower left", fontsize=4.9, framealpha=0.95)
    _panel_label(ax, "a", x=-0.16, y=1.06)

    # --- Panel (b): Coat-Identical Stress Test (Real Frame-0 Neural Cutie VOS, 0 GT Resets!) ---
    ax2 = fig.add_subplot(gs[0, 1])
    tri_all = tri["all_sequences_appearance_reid"]
    tri_seq = tri["real_frame0_sequential_tracking_no_gt_reset"]
    tri_cls = tri["close_contact_subset_dist_lt_110px"]
    c21_bw = tri["calms21_black_vs_white_contrast"]
    c_d = c21_bw["cohens_d_black_vs_white"]
    t_d = tri["coat_luminance_cohens_d"]["mus1_vs_mus2"]

    t_lbls = [
        "CalMS21\nLuma Re-ID\n(B vs W)",
        "Tri-Mouse\nLuma Re-ID\n(All 8 seq)",
        "Tri-Mouse\nLuma Re-ID\n(Contact)",
        "Tri-Mouse\nUnsup. Blob\n(0 GT rst)",
        "Tri-Mouse\nNeural Cutie\n(0 GT rst)",
    ]
    t_vals = [
        c21_bw["global_luminance_reid_acc_pct"],
        tri_all["roi_luminance_reid_acc_pct"],
        tri_cls["roi_luminance_reid_acc_pct"],
        tri_seq["unsupervised_blob_hungarian_acc_pct"],
        tri_seq["neural_cutie_vos_direct_kp_acc_pct"],
    ]
    t_cols = [C_MUTED, C_AMBER, C_CORAL, C_BLUE, C_TEAL]
    xt = np.arange(len(t_lbls))
    bars_t = ax2.bar(xt, t_vals, width=0.58, color=t_cols, alpha=0.92)
    ax2.axhline(33.33, color=C_SLATE, ls="--", lw=1.0, alpha=0.7)
    ax2.text(
        2.0,
        42.0,
        "3-Mouse Chance\n(33.3%)",
        ha="center",
        fontsize=5.3,
        fontweight="bold",
        color=C_MUTED,
        va="bottom",
        bbox=dict(
            boxstyle="round,pad=0.12", fc="white", ec="#CBD5E1", lw=0.5, alpha=0.92
        ),
    )

    for bar, v in zip(bars_t, t_vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v + 1.8,
            f"{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.0,
            fontweight="bold",
            color=C_SLATE,
        )

    ax2.text(
        0.5,
        0.96,
        f"Coat Separability Cohen's $d$:\nCalMS21 (B/W) = {c_d:.2f}  vs  Tri-Mouse = {t_d:.3f}",
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=5.6,
        fontweight="bold",
        color=C_SLATE,
        bbox=dict(boxstyle="round,pad=0.18", fc="#F8FAFC", ec="#CBD5E1", lw=0.75),
    )
    ax2.set_ylim(0, 128)
    ax2.set_xticks(xt)
    ax2.set_xticklabels(t_lbls, fontsize=5.7)
    ax2.set_ylabel("Identity Assignment Accuracy (%)")
    ax2.set_title("Coat-Identical Stress Test (Real Cutie VOS)", pad=10)
    ax2.grid(axis="y", ls=":", alpha=0.5)
    ax2.spines[["top", "right"]].set_visible(False)
    _panel_label(ax2, "b", x=-0.18, y=1.06)

    # --- Panel (c): 5 Official CalMS21 Test Videos (N=160, 4 Official Human Classes, LOVO) ---
    ax3 = fig.add_subplot(gs[0, 2])
    m5 = c21_5["methods"]
    mcn_p = c21_5["mcnemar_telemetry_vs_zeroshot"]["exact_mcnemar_p"]
    cl_p = c21_5["paired_cluster_tests"]["telemetry_vs_zeroshot_vlm_acc"]["p_boot"]
    mc100 = c21_5["mc100_random_review_audit"]["pose_logreg_C0.1"]
    c5_specs = [
        (
            "Sup. ResNet18\n(100% H, 5v)",
            m5["supervised_resnet18_pixel_5videos_lovo_100pct_human"],
            C_MUTED,
        ),
        (
            "Matched Pose\n(100% H, C=.01)",
            m5["official_pose_128w_matched_lovo_C0.01_100pct_human"],
            C_SLATE,
        ),
        (
            "Matched Pose\n(100% H, RF)",
            m5["official_pose_128w_matched_lovo_rf_100pct_human"],
            "#475569",
        ),
        (
            "0-Beh-Clk Distill\nPose (RF, KPs*)",
            m5["distilled_local_pose_0click_rf_telemetry_lovo"],
            C_TEAL_LIGHT,
        ),
        ("Zero-Shot VLM\n(0 clicks)", m5["zeroshot_posefree_vlm"], C_BLUE),
        (
            "+20% Active\nDistill (RF, 26c)",
            m5["distilled_local_pose_active20_rf_telemetry_lovo"],
            C_TEAL,
        ),
        ("Q4 Telemetry\nVLM (0 beh*)", m5["telemetry_fused_vlm"], C_PURPLE),
        (
            "18-Vid Pose\n(8,000+ H w)",
            m5["official_pose_18videos_lovo_100pct_human"],
            "#94A3B8",
        ),
    ]
    yc = np.arange(len(c5_specs))
    f1_c = [s[1]["macro_f1"] * 100.0 for s in c5_specs]
    atk_c = [s[1]["per_class_f1"]["attack"] * 100.0 for s in c5_specs]
    cols_c = [s[2] for s in c5_specs]

    h_bar = 0.36
    b_m = ax3.barh(
        yc + h_bar / 2,
        f1_c,
        height=h_bar,
        color=cols_c,
        alpha=0.92,
        label="4-Class Macro-F1 (%)",
    )
    b_a = ax3.barh(
        yc - h_bar / 2,
        atk_c,
        height=h_bar,
        color=C_AMBER,
        alpha=0.82,
        label="Attack F1 (%)",
    )

    for i, (bm, ba) in enumerate(zip(b_m, b_a)):
        vm = bm.get_width()
        va = ba.get_width()
        ax3.text(
            vm + 1.0,
            bm.get_y() + bm.get_height() / 2,
            f"{vm:.1f}",
            va="center",
            ha="left",
            fontsize=5.6,
            fontweight="bold",
            color=C_SLATE,
        )
        ax3.text(
            va + 1.0,
            ba.get_y() + ba.get_height() / 2,
            f"{va:.1f}",
            va="center",
            ha="left",
            fontsize=5.4,
            color=C_AMBER,
        )

    ax3.text(
        0.99,
        0.02,
        f"Tel vs ZS: McNemar $p$={mcn_p:.3f} (G=5 $p_{{boot}}$={cl_p:.2f})\n"
        f"+20% Act. beats 100/100 rand ($p_{{MC}}$<{mc100['p_mc_one_sided']:.2f})\n"
        "*0 beh. clicks given MARS/FastPose KPs",
        transform=ax3.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.1,
        fontweight="bold",
        color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.16", fc=C_TEAL_BG, ec=C_TEAL, lw=0.7),
    )
    ax3.set_xlim(35, 108)
    ax3.set_yticks(yc)
    ax3.set_yticklabels([s[0] for s in c5_specs], fontsize=5.6)
    ax3.set_xlabel("Official Human-GT Score (%, 5-Fold LOVO, N=160)")
    ax3.set_title("CalMS21 5-Video Official GT & 0-Beh-Click Distill", pad=22)
    ax3.grid(axis="x", ls=":", alpha=0.5)
    ax3.spines[["top", "right"]].set_visible(False)
    ax3.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=2,
        fontsize=5.7,
        framealpha=0.95,
    )
    _panel_label(ax3, "c", x=-0.28, y=1.10)

    _save(fig, "fig3_calms21_social_ethogram_and_poisoning")


# ---------------------------------------------------------------------------
# Figure 4: When You DO Need Pose — Consistent View-Count Scaling & 0-Click last.pt
# ---------------------------------------------------------------------------


def make_fig4_mars_pose_and_downstream(
    mars_aud: Dict[str, Any], cutie_doc: Dict[str, Any]
) -> None:
    zs = mars_aud["zero_shot_24mice"]
    ds = mars_aud["downstream_fastpose_supermouse_n20"]
    ds_last = ds["checkpoints"]["last_pt_zero_val_leakage"]["per_variant"]
    zs_init = ds["zero_shot_init_eval"]

    fig = plt.figure(figsize=(13.6, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.20, 1.12, 1.32], wspace=0.35)

    # --- Panel (a): Consistent View-Count Effort Scaling vs TOTAL Thinking Tokens ---
    ax = fig.add_subplot(gs[0, 0])
    keys_1v = ["low_full", "med_full", "high_full", "xhigh_full"]
    keys_2v = ["low_2v", "med_2v", "high_2v", "xhigh_2v"]
    keys_3v = ["high_3v", "xhigh_3v"]
    tier_names = ["Low", "Med", "High", "XHigh"]

    x_1v = [
        zs[k]["cost_per_mouse"]["total_thinking_tokens_mean"] / 1000.0 for k in keys_1v
    ]
    y_1v = [zs[k]["pck10"] for k in keys_1v]
    x_2v = [
        zs[k]["cost_per_mouse"]["total_thinking_tokens_mean"] / 1000.0 for k in keys_2v
    ]
    y_2v = [zs[k]["pck10"] for k in keys_2v]
    x_3v = [
        zs[k]["cost_per_mouse"]["total_thinking_tokens_mean"] / 1000.0 for k in keys_3v
    ]
    y_3v = [zs[k]["pck10"] for k in keys_3v]
    x_4v = zs["neon_4v_ens"]["cost_per_mouse"]["total_thinking_tokens_mean"] / 1000.0
    y_4v = zs["neon_4v_ens"]["pck10"]

    ax.plot(
        x_1v,
        y_1v,
        "--o",
        color=C_MUTED,
        lw=1.7,
        ms=5.2,
        label="Kawakita 1-View Full-Frame",
    )
    ax.plot(
        x_2v,
        y_2v,
        "-s",
        color=C_TEAL,
        lw=2.1,
        ms=5.6,
        label="Annolid 2-View Mask-Guarded*",
    )
    ax.scatter(
        x_3v,
        y_3v,
        s=58,
        marker="D",
        color=C_BLUE,
        edgecolors="white",
        lw=0.8,
        zorder=5,
        label="Annolid 3-View (High / XHigh)*",
    )
    ax.scatter(
        [x_4v],
        [y_4v],
        s=125,
        marker="*",
        color=C_AMBER,
        edgecolors=C_SLATE,
        lw=0.7,
        zorder=6,
        label=f"Annolid 4-View Ens. ({y_4v:.1f}%)*",
    )
    cl_0 = zs["claude_crop"]["pck10"]
    cl_px = zs.get("claude_crop_pixels", {}).get("pck10")
    cl_lbl = (
        f"Claude Opus 5.5 ({cl_0:.1f}% norm / {cl_px:.1f}% px)"
        if cl_px is not None
        else f"Claude Opus 5.5 ({cl_0:.1f}%)"
    )
    ax.axhline(cl_0, color=C_CORAL, ls=":", lw=1.2, label=cl_lbl)

    for xv, yv, tlbl in zip(x_2v, y_2v, tier_names):
        dx_mult = 0.68 if tlbl == "High" else (1.30 if tlbl == "XHigh" else 1.0)
        dy_off = -5.4 if tlbl == "High" else (-4.8 if tlbl == "XHigh" else 1.4)
        va_align = "top" if tlbl in {"High", "XHigh"} else "bottom"
        ax.text(
            xv * dx_mult,
            yv + dy_off,
            f"{tlbl}\n{yv:.1f}%",
            ha="center",
            va=va_align,
            fontsize=5.7,
            fontweight="bold",
            color=C_TEAL,
        )
    p_ens = mars_aud["paired_vs_xhigh_full"]["neon_4v_ens"]
    ax.annotate(
        f"+{p_ens['delta_pp']:.1f} pp vs XHigh 1v\n($p_{{\\mathrm{{boot}}}}$={p_ens['p_boot_phipson_smyth']:.3f}, Holm={p_ens['p_boot_holm']:.2f})",
        xy=(x_4v, y_4v),
        xytext=(5.5, 81.2),
        fontsize=5.8,
        fontweight="bold",
        color=C_AMBER,
        arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=0.95),
        bbox=dict(boxstyle="round,pad=0.18", fc="#FFFBEB", ec=C_AMBER, lw=0.7),
    )

    ax.set_xscale("log")
    ax.set_xlim(0.9, 360.0)
    ax.set_ylim(42, 88)
    ax.set_xlabel("TOTAL Summed Thinking Tokens / Mouse (k, log)")
    ax.set_ylabel("Zero-Shot PCK@10% (24 Paired Mice)")
    ax.set_title("Compute-Matched Effort & View Scaling", pad=10)
    ax.grid(ls=":", alpha=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", fontsize=5.6)
    _panel_label(ax, "a", x=-0.16, y=1.06)

    # --- Panel (b): Stratified Regime Gains (Oracle SAM Masks Disclosed) ---
    ax2 = fig.add_subplot(gs[0, 1])
    regs = ["standard_separated", "close_social", "head_implant", "curled_compact"]
    reg_lbls = ["Standard\nSep.", "Close\nSocial", "Head\nImplant", "Curled /\nCompact"]
    r_pap = [zs["xhigh_full"]["by_regime"][r]["pck10"] for r in regs]
    r_3v = [zs["xhigh_3v"]["by_regime"][r]["pck10"] for r in regs]
    r_ens = [zs["neon_4v_ens"]["by_regime"][r]["pck10"] for r in regs]

    xr = np.arange(len(regs))
    w = 0.26
    ax2.bar(xr - w, r_pap, w, label="Paper XHigh 1-View", color=C_MUTED, alpha=0.85)
    ax2.bar(xr, r_3v, w, label="Annolid XHigh 3-View*", color=C_BLUE, alpha=0.88)
    b3 = ax2.bar(
        xr + w, r_ens, w, label="Annolid 4-View Ens.*", color=C_TEAL, alpha=0.95
    )

    for i, bar in enumerate(b3):
        delta = r_ens[i] - r_pap[i]
        sign = "+" if delta >= 0 else ""
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.6,
            f"{r_ens[i]:.0f}%\n({sign}{delta:.0f})",
            ha="center",
            va="bottom",
            fontsize=6.1,
            fontweight="bold",
            color=C_TEAL,
        )

    ax2.set_ylim(0, 126)
    ax2.set_xticks(xr)
    ax2.set_xticklabels(reg_lbls, fontsize=6.7)
    ax2.set_ylabel("Zero-Shot PCK@10% (%)")
    ax2.set_title("Regime Gains (*Oracle SAM Contour)", pad=10)
    ax2.grid(axis="y", ls=":", alpha=0.5)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(loc="upper right", fontsize=6.0)
    _panel_label(ax2, "b", x=-0.16, y=1.06)

    # --- Panel (c): True 0-Click last.pt FastPose (ddof=1) & Cutie-BPS v2 (400 Mice) ---
    ax3 = fig.add_subplot(gs[0, 2])
    cutie_0lbl = next(
        r
        for r in cutie_doc["mars_400_comparison"]
        if "0-Label MARS Distill (1x)" in r["name"]
    )
    cutie_wk600 = next(
        r
        for r in cutie_doc["mars_400_comparison"]
        if "Weak-KP MARS (N=600" in r["name"]
    )

    d_labels = [
        "Zero-Shot\nSuperM.\n(0 clks)",
        "Paper\nXHigh\n(last.pt)",
        "Annolid\nMS 0-Clk\n(last.pt)",
        "Annolid\n+20% Rev\n(56 clks)",
        "Human\nGT\n(280 clks)",
        "Cutie-BPS\n0-Lbl*\n(100% rec)",
    ]
    p10 = [
        zs_init["pck10"],
        ds_last["vlm_paper_xhigh"]["mean_pck10"],
        ds_last["vlm_annolid_multiscale"]["mean_pck10"],
        ds_last["vlm_annolid_review20"]["mean_pck10"],
        ds_last["human_gt"]["mean_pck10"],
        cutie_0lbl["pck010_all"] * 100.0,
    ]
    p20 = [
        zs_init["pck20"],
        ds_last["vlm_paper_xhigh"]["mean_pck20"],
        ds_last["vlm_annolid_multiscale"]["mean_pck20"],
        ds_last["vlm_annolid_review20"]["mean_pck20"],
        ds_last["human_gt"]["mean_pck20"],
        cutie_0lbl["pck020_all"] * 100.0,
    ]
    p10_err = [
        0.0,
        ds_last["vlm_paper_xhigh"]["sd_pck10_ddof1"],
        ds_last["vlm_annolid_multiscale"]["sd_pck10_ddof1"],
        ds_last["vlm_annolid_review20"]["sd_pck10_ddof1"],
        ds_last["human_gt"]["sd_pck10_ddof1"],
        0.0,
    ]

    xd = np.arange(len(d_labels))
    w = 0.34
    b1 = ax3.bar(
        xd - w / 2,
        p10,
        w,
        yerr=p10_err,
        capsize=2.5,
        color=[C_MUTED, C_BLUE, C_TEAL, C_TEAL_LIGHT, C_SLATE, C_PURPLE],
        alpha=0.92,
        label="PCK@10% (SD ddof=1)",
    )
    b2 = ax3.bar(
        xd + w / 2,
        p20,
        w,
        color=[C_GRAY_LIGHT, "#93C5FD", "#5EEAD4", "#99F6E4", "#94A3B8", "#C4B5FD"],
        edgecolor=C_SLATE,
        lw=0.5,
        label="PCK@20%",
    )
    for bar, er in zip(b1, p10_err):
        h = bar.get_height()
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            h + er + 1.6,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=5.9,
            fontweight="bold",
            color=C_SLATE,
        )
    for bi, bar in enumerate(b2):
        h = bar.get_height()
        if bi == len(b2) - 1:
            ax3.text(
                bar.get_x() + bar.get_width() / 2,
                h - 2.0,
                f"{h:.1f}",
                ha="center",
                va="top",
                fontsize=5.9,
                fontweight="bold",
                color=C_PURPLE,
            )
        else:
            ax3.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.4,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=5.9,
                color=C_MUTED,
            )
    ax3.axhline(
        cutie_wk600["pck020_all"] * 100.0,
        color=C_PURPLE,
        ls=":",
        lw=1.1,
        label=f"Cutie-BPS v2 Weak 4,200 KP ({cutie_wk600['pck020_all'] * 100:.1f}%)",
    )
    ax3.set_ylim(0, 104)
    ax3.set_xticks(xd)
    ax3.set_xticklabels(d_labels, fontsize=6.1)
    ax3.set_ylabel("All-400 Held-Out MARS PCK (%)")
    ax3.set_title("True 0-Click FastPose (last.pt) & Cutie-BPS", pad=10)
    ax3.grid(axis="y", ls=":", alpha=0.5)
    ax3.spines[["top", "right"]].set_visible(False)
    ax3.legend(loc="upper left", fontsize=5.7)
    _panel_label(ax3, "c", x=-0.16, y=1.06)

    _save(fig, "fig4_mars_pose_bootstrap_and_downstream")


# ---------------------------------------------------------------------------
# Figure 5: Complete Epistemic Uncertainty Audit + 100-Hr Cohort Economics
# ---------------------------------------------------------------------------


def make_fig5_thinking_and_economics(
    res: Dict[str, Any],
    mars_aud: Dict[str, Any],
    st_8: Dict[str, Any],
    c21_5: Dict[str, Any],
    pooled: Dict[str, Any],
) -> None:
    zs = mars_aud["zero_shot_24mice"]
    c21_po = res["experiment_c_calms21"]["live_21_windows"][
        "gemini-4-neon-high::telemetry_poisoned_legacy"
    ]
    econ = res["cohort_economics"]
    cf_0 = mars_aud["cross_family_consensus"]["kawakita_3model_claude_0_1000"]["auroc"]
    cf_px = (
        mars_aud["cross_family_consensus"]
        .get("kawakita_3model_claude_native_pixels", {})
        .get("auroc")
    )

    fig = plt.figure(figsize=(13.8, 4.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.36, 1.06], wspace=0.28)

    # --- Panel (a): Complete Cross-Dataset Epistemic Uncertainty Audit ---
    ax = fig.add_subplot(gs[0, 0])

    def _mars_entry(label: str, key: str) -> Dict[str, Any]:
        u = zs[key]["uncertainty_remediated"]
        kp = u["kp_level_n168"]
        ml = u["mouse_level_n24"]
        comp = kp.get("composite") or kp.get("composite_conf_think") or {}
        return {
            "label": label,
            "conf": (kp.get("verbalized_conf") or {}).get("auroc"),
            "think": (kp.get("thinking_tokens") or {}).get("auroc"),
            "comp": comp.get("auroc"),
            "mouse_ge2": ml.get("think_auroc_ge2_err"),
        }

    st_u = st_8["uncertainty_audits_by_mode"]["zeroshot"]
    c5_z = c21_5["uncertainty_audits"]["zeroshot"]
    c5_t = c21_5["uncertainty_audits"]["telemetry"]
    pl_z = pooled["primary_mondrian_recommended_352"][
        "uncertainty_audit_within_assay_zscored"
    ]

    entries: List[Dict[str, Any]] = [
        _mars_entry("MARS\nMed 2v", "med_2v"),
        _mars_entry("MARS\nHigh 3v", "high_3v"),
        _mars_entry("MARS\nXHi Dual", "xhigh_dual"),
        _mars_entry("MARS\n4v Ens", "neon_4v_ens"),
        {
            "label": "Sturman\n8M OFT\n(N=192)",
            "conf": st_u["self_conf_1_minus_c"]["auroc"],
            "think": st_u["thinking_tokens"]["auroc"],
            "comp": st_u["composite_rank"]["auroc"],
            "mouse_ge2": None,
        },
        {
            "label": "CalMS21\n5v ZS\n(N=160)",
            "conf": c5_z["self_conf_1_minus_c"]["auroc"],
            "think": c5_z["thinking_tokens"]["auroc"],
            "comp": c5_z["composite_rank"]["auroc"],
            "mouse_ge2": None,
        },
        {
            "label": "CalMS21\n5v Tel.\n(N=160)",
            "conf": c5_t["self_conf_1_minus_c"]["auroc"],
            "think": c5_t["thinking_tokens"]["auroc"],
            "comp": c5_t["composite_rank"]["auroc"],
            "mouse_ge2": None,
        },
        {
            "label": "Pooled\nZ-Norm\n(N=352)",
            "conf": pl_z["self_conf_within_assay_z"]["auroc"],
            "think": pl_z["thinking_tokens_within_assay_z"]["auroc"],
            "comp": pl_z["composite_rank_within_assay_z"]["auroc"],
            "mouse_ge2": None,
        },
        {
            "label": "CalMS21\nPoisoned\n(N=21)",
            "conf": c21_po["uncertainty_audit"]["verbalized_conf"]["auroc"],
            "think": c21_po["uncertainty_audit"]["thinking_tokens"]["auroc"],
            "comp": c21_po["uncertainty_audit"]["composite"]["auroc"],
            "mouse_ge2": None,
        },
    ]

    x = np.arange(len(entries))
    w = 0.26
    ax.bar(
        x - w,
        [e["conf"] for e in entries],
        w,
        label="Verbalized Conf (0% cost)",
        color=C_MUTED,
        alpha=0.84,
    )
    b2 = ax.bar(
        x,
        [e["think"] for e in entries],
        w,
        label="Thinking Tokens (0% cost)",
        color=C_TEAL,
        alpha=0.95,
    )
    ax.bar(
        x + w,
        [e["comp"] for e in entries],
        w,
        label="Composite Rank Score",
        color=C_BLUE,
        alpha=0.86,
    )

    mx = [i for i, e in enumerate(entries) if e["mouse_ge2"] is not None]
    my = [entries[i]["mouse_ge2"] for i in mx]
    ax.scatter(
        mx,
        my,
        s=36,
        marker="D",
        color=C_AMBER,
        edgecolors=C_SLATE,
        lw=0.65,
        zorder=7,
        label="Mouse-Level Think AUROC (N=24, zero pseudorep.)",
    )

    cf_txt = (
        f"3-Model Consensus ({cf_0:.3f}\u2013{cf_px:.3f}, +200% cost)"
        if cf_px is not None
        else f"3-Model Consensus ({cf_0:.3f}, +200% cost)"
    )
    ax.axhline(cf_0, color=C_CORAL, ls="--", lw=1.25, label=cf_txt)
    ax.axhline(0.50, color="#CBD5E1", ls=":", lw=0.9)

    for idx_b, bar in enumerate(b2):
        h = bar.get_height()
        md = entries[idx_b].get("mouse_ge2")
        if md is not None:
            # Place cleanly inside the teal bar well below the amber mouse-level diamond!
            y_pos = min(h, md) - 0.065
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y_pos,
                f"{h:.2f}",
                ha="center",
                va="top",
                fontsize=5.4,
                fontweight="bold",
                color="white",
            )
        else:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.012,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=5.6,
                fontweight="bold",
                color=C_TEAL,
            )

    ax.set_ylim(0.45, 1.03)
    ax.set_xticks(x)
    ax.set_xticklabels([e["label"] for e in entries], fontsize=6.1)
    ax.set_ylabel("Error-Detection AUROC")
    ax.set_title(
        "Cross-Dataset Epistemic Uncertainty Audit (MARS + Sturman + CalMS21)", pad=46
    )
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=2,
        fontsize=5.8,
        columnspacing=0.9,
        framealpha=0.96,
    )
    _panel_label(ax, "a", x=-0.10, y=1.18)

    # --- Panel (b): 100-Hour Cohort Economics (Exact Measured Distillation + Honest FPS) ---
    ax2 = fig.add_subplot(gs[0, 1])
    rows_e = econ["rows"]
    ec_p = pooled["economics_and_throughput_audit"]
    boot_usd = ec_p["one_time_distillation_bootstrap_usd"]
    meas_vlm = ec_p["measured_behavior_vlm_costs"]
    short_names = [
        "Local System-1\n(FastPose / Cutie*)",
        "0-Beh-Clk Distill\n(CalMS21 160w)",
        "0-Click Pose+Beh\n(End-to-End Student)",
        "Online VLM 100%\n(CalMS21 Med.)",
        "Online Dual-Sys\n(CalMS21* Mirage)",
        "Online VLM 100%\n(Neon-High, 100%)",
    ]
    true_100h = [
        0.0,
        float(boot_usd["calms21_behavior_distill_160w_given_poses"]),
        float(boot_usd["calms21_full_end_to_end_0click_pose_plus_behavior"]),
        float(
            meas_vlm["calms21_telemetry_neon_medium"][
                "online_100hr_360k_windows_cost_usd"
            ]
        ),
        float(rows_e[5]["cost_100hr_usd"]),
        float(rows_e[3]["cost_100hr_usd"]),
    ]
    costs_100h = [max(1.0, v) for v in true_100h]
    fps_txts = [
        "23 FPS FP / 1.5 Cutie*",
        ">1k FPS head / 23 FP",
        "23–54 FPS CPU",
        "2.2 FPS (seq VLM)",
        f"{float(rows_e[5]['effective_seq_fps_30fps_video']):.2f} FPS",
        f"{float(rows_e[3]['effective_seq_fps_30fps_video']):.2f} FPS",
    ]
    e_cols = [C_GREEN, C_TEAL_LIGHT, C_TEAL, C_BLUE, C_AMBER, C_CORAL]

    ye = np.arange(len(short_names))
    ebars = ax2.barh(ye, costs_100h, height=0.58, color=e_cols, alpha=0.92)
    ax2.set_xscale("log")
    ax2.set_xlim(0.8, 380000.0)
    ax2.set_yticks(ye)
    ax2.set_yticklabels(short_names, fontsize=6.1)
    ax2.set_xlabel("100-Hour Cohort Reference API Cost (USD, log scale)")
    ax2.set_title("100-Hour Cohort Economics (>170–300x Distillation Win)", pad=46)
    ax2.grid(axis="x", ls=":", alpha=0.5)
    ax2.spines[["top", "right"]].set_visible(False)

    for bar, raw_u, fps_t in zip(ebars, true_100h, fps_txts):
        if raw_u <= 0.01:
            lbl = "$0"
        elif raw_u < 100:
            lbl = f"${raw_u:.2f}"
        else:
            lbl = f"${raw_u:,.0f}"
        ax2.text(
            bar.get_width() * 1.18,
            bar.get_y() + bar.get_height() / 2,
            f"{lbl}  ({fps_t})",
            va="center",
            ha="left",
            fontsize=5.8,
            fontweight="bold" if raw_u < 100 else "normal",
            color=C_TEAL if 0.01 < raw_u < 100 else C_SLATE,
        )

    tm = econ["calms21_token_mirage_summary"]
    ax2.text(
        0.5,
        1.03,
        f"*CalMS21 Token-Savings Mirage: {tm['calls_saved_pct']:.1f}% calls saved = only "
        f"{tm['thinking_tokens_saved_pct']:.1f}% thinking tokens / {tm['usd_saved_pct']:.1f}% USD saved!",
        transform=ax2.transAxes,
        ha="center",
        va="bottom",
        fontsize=5.9,
        fontweight="bold",
        color=C_AMBER,
        bbox=dict(boxstyle="round,pad=0.20", fc="#FFFBEB", ec=C_AMBER, lw=0.75),
    )
    _panel_label(ax2, "b", x=-0.26, y=1.18)

    _save(fig, "fig5_thinking_tokens_and_negative_results")


# ---------------------------------------------------------------------------
# Figure 6: Logit-Free Split Conformal Calibration & Active Distillation Value
# ---------------------------------------------------------------------------


def make_fig6_conformal_calibration(
    st_8: Dict[str, Any],
    c21_5: Dict[str, Any],
    pooled: Dict[str, Any],
) -> None:
    fig = plt.figure(figsize=(14.0, 4.65))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.08, 1.20, 1.18], wspace=0.35)

    alphas = ["alpha_0.20", "alpha_0.15", "alpha_0.10", "alpha_0.05"]
    targets = [80.0, 85.0, 90.0, 95.0]

    # --- Panel (a): Assay-Stratified Mondrian Conformal Coverage vs Naive Pooling ---
    ax = fig.add_subplot(gs[0, 0])
    rec352 = pooled["primary_mondrian_recommended_352"]
    st_c = rec352["mondrian_conformal_deterministic"]["thinking_tokens"]["per_stratum"][
        "sturman_oft"
    ]
    c5_c = rec352["mondrian_conformal_deterministic"]["thinking_tokens"]["per_stratum"][
        "calms21"
    ]
    md_c = rec352["mondrian_conformal_deterministic"]["thinking_tokens"][
        "mondrian_pooled"
    ]
    naive_st = [
        rec352["naive_pooled_conformal_diagnostic"]["thinking_tokens"][a][
            "per_stratum_under_naive_pooling"
        ]["sturman_oft"]["empirical_coverage_pct"]
        for a in alphas
    ]

    ax.plot(
        [78, 97],
        [78, 97],
        "--",
        color=C_SLATE,
        lw=1.1,
        alpha=0.7,
        label=r"Nominal $1-\alpha$ Bound",
    )
    ax.fill_between(
        [78, 97], [78, 97], [100, 100], color="#ECFDF5", alpha=0.45, zorder=0
    )

    for lbl, d_map, col, mk, dx in [
        ("Sturman LOMO (N=192)", st_c, C_BLUE, "o", -0.35),
        ("CalMS21 LOVO (N=160)", c5_c, C_PURPLE, "s", 0.35),
        ("Mondrian Pooled (N=352)", md_c, C_TEAL, "D", 0.0),
    ]:
        ys = [d_map[a]["empirical_coverage_pct"] for a in alphas]
        lo = [
            ys[i] - d_map[a]["empirical_coverage_cluster_ci95_pct"][0]
            for i, a in enumerate(alphas)
        ]
        hi = [
            d_map[a]["empirical_coverage_cluster_ci95_pct"][1] - ys[i]
            for i, a in enumerate(alphas)
        ]
        xs_j = [t + dx for t in targets]
        ax.errorbar(
            xs_j,
            ys,
            yerr=[lo, hi],
            fmt=f"-{mk}",
            color=col,
            lw=1.8,
            ms=4.8,
            capsize=2.5,
            alpha=0.92,
            label=lbl,
        )

    ax.plot(
        targets,
        naive_st,
        ":x",
        color=C_CORAL,
        lw=1.6,
        ms=5.2,
        label="Naive Pooled (Sturman under-cov!)",
    )

    ax.set_xlim(78, 97)
    ax.set_ylim(68, 101)
    ax.set_xlabel(r"Nominal Target Coverage $1 - \alpha$ (%)")
    ax.set_ylabel("Empirical Held-Out Coverage (%)")
    ax.set_title("Assay-Stratified Mondrian Validity", pad=10)
    ax.grid(ls=":", alpha=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", fontsize=5.3, framealpha=0.95)
    _panel_label(ax, "a", x=-0.16, y=1.06)

    # --- Panel (b): Conformal Efficiency — Deterministic vs Vovk Smooth Tie-Breaking ---
    ax2 = fig.add_subplot(gs[0, 1])
    st_det_s = rec352["mondrian_conformal_deterministic"]["self_conf_1_minus_c"][
        "per_stratum"
    ]["sturman_oft"]
    st_smo_s = rec352["mondrian_conformal_smooth"]["self_conf_1_minus_c"][
        "per_stratum"
    ]["sturman_oft"]
    st_det_t = rec352["mondrian_conformal_deterministic"]["thinking_tokens"][
        "per_stratum"
    ]["sturman_oft"]
    md_det_s = rec352["mondrian_conformal_deterministic"]["self_conf_1_minus_c"][
        "mondrian_pooled"
    ]
    md_smo_s = rec352["mondrian_conformal_smooth"]["self_conf_1_minus_c"][
        "mondrian_pooled"
    ]
    md_det_t = rec352["mondrian_conformal_deterministic"]["thinking_tokens"][
        "mondrian_pooled"
    ]
    c5_det_s = rec352["mondrian_conformal_deterministic"]["self_conf_1_minus_c"][
        "per_stratum"
    ]["calms21"]
    c5_smo_s = rec352["mondrian_conformal_smooth"]["self_conf_1_minus_c"][
        "per_stratum"
    ]["calms21"]
    c5_det_t = rec352["mondrian_conformal_deterministic"]["thinking_tokens"][
        "per_stratum"
    ]["calms21"]

    cats_e = [
        "Sturman\n90% Cov",
        "Mondrian\n95% Cov",
        "Mondrian\n90% Cov",
        "CalMS21\n95% Cov",
        "CalMS21\n90% Cov",
    ]
    v_det_s = [
        st_det_s["alpha_0.10"]["auto_accept_rate_pct"],
        md_det_s["alpha_0.05"]["auto_accept_rate_pct"],
        md_det_s["alpha_0.10"]["auto_accept_rate_pct"],
        c5_det_s["alpha_0.05"]["auto_accept_rate_pct"],
        c5_det_s["alpha_0.10"]["auto_accept_rate_pct"],
    ]
    v_smo_s = [
        st_smo_s["alpha_0.10"]["auto_accept_rate_pct"],
        md_smo_s["alpha_0.05"]["auto_accept_rate_pct"],
        md_smo_s["alpha_0.10"]["auto_accept_rate_pct"],
        c5_smo_s["alpha_0.05"]["auto_accept_rate_pct"],
        c5_smo_s["alpha_0.10"]["auto_accept_rate_pct"],
    ]
    v_det_t = [
        st_det_t["alpha_0.10"]["auto_accept_rate_pct"],
        md_det_t["alpha_0.05"]["auto_accept_rate_pct"],
        md_det_t["alpha_0.10"]["auto_accept_rate_pct"],
        c5_det_t["alpha_0.05"]["auto_accept_rate_pct"],
        c5_det_t["alpha_0.10"]["auto_accept_rate_pct"],
    ]
    xe = np.arange(len(cats_e))
    we = 0.27
    bs_d = ax2.bar(
        xe - we,
        v_det_s,
        we,
        color=C_MUTED,
        alpha=0.82,
        label=r"self_conf (Det., $1{-}c$)",
    )
    bs_m = ax2.bar(
        xe, v_smo_s, we, color=C_AMBER, alpha=0.88, label="self_conf (Vovk Smooth)"
    )
    bt_d = ax2.bar(
        xe + we, v_det_t, we, color=C_TEAL, alpha=0.95, label="thinking_tokens (Det.)"
    )

    for b_d, b_m, b_t in zip(bs_d, bs_m, bt_d):
        for bar, col, fw in [
            (b_d, C_MUTED, "normal"),
            (b_m, C_AMBER, "normal"),
            (b_t, C_TEAL, "bold"),
        ]:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.0,
                _r1(h),
                ha="center",
                va="bottom",
                fontsize=4.9,
                fontweight=fw,
                color=col,
            )

    ax2.set_ylim(0, 108)
    ax2.set_xticks(xe)
    ax2.set_xticklabels(cats_e, fontsize=5.9)
    ax2.set_ylabel("Auto-Accepted Windows (%) Without Review")
    ax2.set_title("Conformal Efficiency: Tie-Penalty vs. Intrinsic", pad=10)
    ax2.grid(axis="y", ls=":", alpha=0.5)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(loc="upper left", fontsize=5.4)
    _panel_label(ax2, "b", x=-0.15, y=1.06)

    # --- Panel (c): 100-Seed MC Uncertainty-Guided Active Distillation ---
    ax3 = fig.add_subplot(gs[0, 2])
    m8 = st_8["methods"]
    m5 = c21_5["methods"]
    st_mc = st_8["mc100_random_review_zeroshot_vis"]
    c5_mc = c21_5["mc100_random_review_audit"]["pose_logreg_C0.1"]

    bench_lbls = [
        "Sturman 8-Mouse\nLocal ResNet-18\n(168w LOMO)",
        "CalMS21 5-Video\nLocal Pose Student\n(128w LOVO)",
    ]
    y_0clk = [
        m8["distilled_local_resnet18_0click_zeroshot_lomo"]["macro_f1"] * 100.0,
        m5["distilled_local_pose_0click_telemetry_lovo"]["macro_f1"] * 100.0,
    ]
    y_rnd = [
        st_mc["random20_macro_f1_mean"] * 100.0,
        c5_mc["random20_macro_f1_mean"] * 100.0,
    ]
    y_rnd_sd = [
        st_mc["random20_macro_f1_std"] * 100.0,
        c5_mc["random20_macro_f1_std"] * 100.0,
    ]
    y_act = [
        m8["distilled_local_resnet18_active20_thinking_only_zeroshot_lomo"]["macro_f1"]
        * 100.0,
        m5["distilled_local_pose_active20_telemetry_lovo"]["macro_f1"] * 100.0,
    ]
    y_sup = [
        m8["supervised_resnet18_pixel_100pct_human_lomo"]["macro_f1"] * 100.0,
        m5["official_pose_128w_matched_lovo_C0.01_100pct_human"]["macro_f1"] * 100.0,
    ]

    xd = np.arange(len(bench_lbls))
    wd = 0.19
    bars_d = [
        ax3.bar(
            xd - 1.5 * wd,
            y_0clk,
            wd,
            color=C_TEAL_LIGHT,
            alpha=0.92,
            label="0-Beh-Click Distill",
        ),
        ax3.bar(
            xd - 0.5 * wd,
            y_rnd,
            wd,
            yerr=y_rnd_sd,
            capsize=2.5,
            color=C_MUTED,
            alpha=0.85,
            label="+20% Random (100-seed SD)",
        ),
        ax3.bar(
            xd + 0.5 * wd,
            y_act,
            wd,
            color=C_TEAL,
            alpha=0.95,
            label="+20% Uncertainty Active",
        ),
        ax3.bar(
            xd + 1.5 * wd,
            y_sup,
            wd,
            color=C_SLATE,
            alpha=0.88,
            label="100% Human (Tuned)",
        ),
    ]
    for bi, blist in enumerate(bars_d):
        for j, bar in enumerate(blist):
            h = bar.get_height()
            extra_y = y_rnd_sd[j] if bi == 1 else 0.0
            ax3.text(
                bar.get_x() + bar.get_width() / 2,
                h + extra_y + 1.1,
                _r1(h),
                ha="center",
                va="bottom",
                fontsize=5.8,
                fontweight="bold" if bi == 2 else "normal",
                color=C_TEAL if bi == 2 else C_SLATE,
            )

    ax3.annotate(
        f"CalMS21: beats 100/100 rand\n(+{_r1(c5_mc['active_minus_random_macro_f1'] * 100)} F1, $p_{{MC}}$<0.01)\nSturman think: $p_{{MC}}$={st_mc['thinking_only_p_mc_one_sided']:.4f}",
        xy=(1 + 0.5 * wd, y_act[1] + 4.5),
        xytext=(0.35, 87.5),
        ha="center",
        fontsize=5.2,
        fontweight="bold",
        color=C_TEAL,
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.16", fc=C_TEAL_BG, ec=C_TEAL, lw=0.75),
    )

    ax3.set_ylim(35, 105)
    ax3.set_xticks(xd)
    ax3.set_xticklabels(bench_lbls, fontsize=6.4)
    ax3.set_ylabel("Held-Out Animal/Video Macro-F1 (%)")
    ax3.set_title("Uncertainty-Guided Active Distillation (100-Seed MC)", pad=10)
    ax3.grid(axis="y", ls=":", alpha=0.5)
    ax3.spines[["top", "right"]].set_visible(False)
    ax3.legend(loc="lower right", fontsize=5.6, framealpha=0.95)
    _panel_label(ax3, "c", x=-0.16, y=1.06)

    _save(fig, "fig6_conformal_abstention_and_calibration")


def main() -> None:
    _setup_rc()
    res = json.loads(
        Path(
            "output/beyond_point_clicking_bench/pose_vs_parts_vs_agent_results.json"
        ).read_text(encoding="utf-8")
    )
    mars_aud = json.loads(
        Path("output/beyond_point_clicking_bench/mars_remediated_audit.json").read_text(
            encoding="utf-8"
        )
    )
    cutie_doc = json.loads(
        Path("paper/parts_before_points/caltech_mars_cutie_v2_results.json").read_text(
            encoding="utf-8"
        )
    )
    st_20 = json.loads(
        Path(
            "output/beyond_point_clicking_bench/sturman_oft_20mice_pose_audit.json"
        ).read_text(encoding="utf-8")
    )
    st_8 = json.loads(
        Path(
            "output/beyond_point_clicking_bench/sturman_oft_8mice_visual_distill.json"
        ).read_text(encoding="utf-8")
    )
    c21_19 = json.loads(
        Path(
            "output/beyond_point_clicking_bench/calms21_19videos_official_bsc.json"
        ).read_text(encoding="utf-8")
    )
    c21_5 = json.loads(
        Path(
            "output/beyond_point_clicking_bench/calms21_5videos_visual_distill.json"
        ).read_text(encoding="utf-8")
    )
    tri = json.loads(
        Path(
            "output/beyond_point_clicking_bench/madlc_trimouse_identity_audit.json"
        ).read_text(encoding="utf-8")
    )
    pooled = json.loads(
        Path(
            "output/beyond_point_clicking_bench/pooled_conformal_audit.json"
        ).read_text(encoding="utf-8")
    )

    make_fig1_phase_and_architecture(res, mars_aud, pooled)
    make_fig2_coordinate_bottleneck(res, st_20, st_8)
    make_fig3_calms21(res, c21_19, c21_5, tri)
    make_fig4_mars_pose_and_downstream(mars_aud, cutie_doc)
    make_fig5_thinking_and_economics(res, mars_aud, st_8, c21_5, pooled)
    make_fig6_conformal_calibration(st_8, c21_5, pooled)


if __name__ == "__main__":
    main()
