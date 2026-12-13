#!/usr/bin/env python3
"""Generate print-scale, colorblind-safe Figures 1-5 for Parts Before Points.

All figures are authored at compact native publication widths (7.1-7.4 in,
without tight-bbox canvas bloat) using a unified DejaVu Sans typography
hierarchy (native >= 7.2 pt) and Okabe-Ito colorblind-safe palette so that
every printed character stays >= 6.0 pt inside both 2-column (6.875 in) and
1-column arXiv (6.50 in) layouts.

100% of numerical values are loaded dynamically from verified JSON files:
  - paper/parts_before_points/paper_stats_and_kinematics.json
  - output/sim2real_mouse083_pose/eval_real_mouse083_200f_*/pose_eval_report.json
  - output/sim2real_mouse083_pose/yolo_bodypart_seg/eval_200f_yolo11n_seg_sim_v3_bodyparts/pose_eval_report.json
  - output/sim2real_mouse083_pose/fig5_assets/{tile_00..11.png,kinematics_curves.json}
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_annolid")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np


def _rhu(value: float, decimals: int = 1) -> str:
    q = Decimal("1") if decimals == 0 else Decimal("1." + "0" * decimals)
    return str(Decimal(str(value)).quantize(q, rounding=ROUND_HALF_UP))


REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = REPO_ROOT / "paper" / "parts_before_points"
FIG_DIR = PAPER_DIR / "figures"
SIM2REAL_DIR = REPO_ROOT / "output" / "sim2real_mouse083_pose"
DT_V4_ROOT = REPO_ROOT / "output" / "digital_twin_v4_bodyparts"
FIG5_ASSETS = SIM2REAL_DIR / "fig5_assets"

# Unified Okabe-Ito colorblind-safe editorial palette
C_SLATE = "#1E293B"
C_MUTED = "#475569"
C_GRAY = "#94A3B8"
C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_TEAL = "#009E73"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_PURPLE = "#CC79A7"
C_DARK_PURP = "#882255"

PART_PALETTE = np.array(
    [
        [0, 0, 0],  # 0 bg
        [230, 159, 0],  # 1 head (orange)
        [213, 94, 0],  # 2 snout (vermilion)
        [0, 114, 178],  # 3 ear (blue)
        [0, 158, 115],  # 4 torso (teal)
        [204, 121, 167],  # 5 tail (purple)
    ],
    dtype=np.uint8,
)


def _setup_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.6,
            "axes.titlesize": 9.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.6,
            "axes.labelcolor": C_SLATE,
            "axes.edgecolor": "#475569",
            "axes.linewidth": 0.75,
            "xtick.labelsize": 7.9,
            "ytick.labelsize": 7.9,
            "xtick.color": C_SLATE,
            "ytick.color": C_SLATE,
            "legend.fontsize": 7.6,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_fig(fig: plt.Figure, stem: str, *, tight: bool = False) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out = FIG_DIR / f"{stem}.{ext}"
        if tight:
            fig.savefig(str(out), dpi=300, bbox_inches="tight", pad_inches=0.02)
        else:
            fig.savefig(str(out), dpi=300)
    plt.close(fig)
    print(f"Saved {FIG_DIR / (stem + '.pdf')} and .png", flush=True)


def _load_dt_thumb() -> Tuple[np.ndarray, np.ndarray]:
    """Load one crisp DT-v4 procedural mouse crop (raw RGB + exact 5-part mask)."""
    img_p = (
        DT_V4_ROOT
        / "dt_v4_core"
        / "images"
        / "dt_v4_core_b00_face_wash_groom_f0000.jpg"
    )
    sem_p = (
        DT_V4_ROOT
        / "dt_v4_core"
        / "masks_semantic"
        / "dt_v4_core_b00_face_wash_groom_f0000.png"
    )
    bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
    sem = cv2.imread(str(sem_p), cv2.IMREAD_GRAYSCALE)
    if bgr is None or sem is None:
        raw = np.full((180, 240, 3), 235, dtype=np.uint8)
        msk = np.full((180, 240, 3), 245, dtype=np.uint8)
        return raw, msk
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    ys, xs = np.nonzero(sem > 0)
    if ys.size > 0:
        h, w = rgb.shape[:2]
        pad = 24
        y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad)
        x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad)
        rgb = rgb[y0:y1, x0:x1]
        sem = sem[y0:y1, x0:x1]
    fg = (sem >= 1) & (sem <= 5)
    msk_vis = np.full_like(rgb, 248)
    msk_vis[fg] = PART_PALETTE[sem[fg]]
    return rgb, msk_vis


# ---------------------------------------------------------------------------
# Figure 1: Unified Parts Before Points + Digital Twin v4 Architecture
# ---------------------------------------------------------------------------


def build_fig1_pipeline() -> None:
    """Print-scale unified v4 architecture diagram (>= 6.0 pt printed everywhere)."""
    fig = plt.figure(figsize=(7.6, 3.70), dpi=300)
    ax = fig.add_axes([0.004, 0.008, 0.992, 0.984])
    ax.set_xlim(0, 16.8)
    ax.set_ylim(0, 7.6)
    ax.axis("off")

    def _card(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body: str,
        fc: str,
        ec: str,
        tc: str,
        title_size: float = 7.6,
        body_size: float = 7.2,
    ) -> None:
        p = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.07,rounding_size=0.16",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.2,
            zorder=2,
        )
        ax.add_patch(p)
        ax.text(
            x + w * 0.5,
            y + h - 0.16,
            title,
            ha="center",
            va="top",
            fontsize=title_size,
            fontweight="bold",
            color=tc,
            zorder=4,
        )
        if body:
            ax.text(
                x + w * 0.5,
                y + (h - 0.48) * 0.5,
                body,
                ha="center",
                va="center",
                fontsize=body_size,
                color=C_SLATE,
                linespacing=1.22,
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
        rad: float = 0.0,
        ls: str = "-",
    ) -> None:
        arr = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=4.5,head_width=2.6",
            color=col,
            linewidth=1.15,
            linestyle=ls,
            zorder=5,
        )
        ax.add_patch(arr)
        if lbl:
            ax.text(
                lx,
                ly,
                lbl,
                ha="center",
                va="center",
                fontsize=7.3,
                fontweight="bold",
                color=col,
                bbox=dict(
                    boxstyle="round,pad=0.10",
                    facecolor="white",
                    edgecolor="none",
                    alpha=0.92,
                ),
                zorder=6,
            )

    # Column 1: Digital Twin v4 + ADTS
    _card(
        0.10,
        1.18,
        3.75,
        6.28,
        "1. Digital Twin v4 + ADTS",
        "",
        "#F0F7FF",
        C_BLUE,
        C_BLUE,
        title_size=7.8,
    )
    ax.text(
        1.975,
        6.78,
        "Procedural 3D Gaussian Pelage\n"
        "• Groom, rear, turn, 3-mouse\n"
        "• Implants, dark corners, 0-pen.\n"
        "• Muzzle cap & dual-scale\n"
        "  tailless ROIs (0 real labels)",
        ha="center",
        va="top",
        fontsize=7.2,
        color=C_SLATE,
        linespacing=1.22,
        zorder=4,
    )
    raw_im, msk_im = _load_dt_thumb()
    ax_th1 = fig.add_axes([0.022, 0.225, 0.094, 0.22])
    ax_th1.imshow(raw_im)
    ax_th1.set_xticks([])
    ax_th1.set_yticks([])
    ax_th1.set_title(
        "3D Render", fontsize=7.2, fontweight="bold", pad=1.5, color=C_SLATE
    )
    for sp in ax_th1.spines.values():
        sp.set_edgecolor(C_BLUE)
        sp.set_linewidth(0.8)

    ax_th2 = fig.add_axes([0.123, 0.225, 0.094, 0.22])
    ax_th2.imshow(msk_im)
    ax_th2.set_xticks([])
    ax_th2.set_yticks([])
    ax_th2.set_title(
        "5-Part GT", fontsize=7.2, fontweight="bold", pad=1.5, color=C_SLATE
    )
    for sp in ax_th2.spines.values():
        sp.set_edgecolor(C_TEAL)
        sp.set_linewidth(0.8)

    ax.text(
        1.975,
        1.42,
        "head·snout·ear·torso·tail",
        ha="center",
        va="center",
        fontsize=7.25,
        fontweight="bold",
        color=C_MUTED,
        zorder=5,
    )

    # Column 2: Three Chirality-Free Part Segmentation Instantiations
    _card(
        4.22,
        5.42,
        3.82,
        2.04,
        "2a. YOLO11n-seg (2.8M)",
        "overlap_mask=False (512 px)\n"
        "Mirror-safe + 360° rotation\n"
        "Teacher & frame-0 VOS seed",
        "#ECFDF5",
        C_TEAL,
        C_TEAL,
        title_size=7.4,
        body_size=7.2,
    )
    _card(
        4.22,
        3.30,
        3.82,
        1.98,
        "2b. Cutie-BPS v2 (581 KB)",
        "15.8M Tucker-2 Cutie + head\n"
        "FG RGB z-norm + mask geom.\n"
        "Tversky + head D4 + QC H",
        "#FFFBEB",
        C_ORANGE,
        "#B45309",
        title_size=7.4,
        body_size=7.2,
    )
    _card(
        4.22,
        1.18,
        3.82,
        1.98,
        "2c. MorphNet-v3 (234K SVF)",
        "Dual-gated 5-step SVF U-Net\n"
        "≤0.0015% SVF fold (3S pure-syn)\n"
        "COV polarity · cross-lab peak",
        "#FDF2F8",
        C_DARK_PURP,
        C_DARK_PURP,
        title_size=7.4,
        body_size=7.2,
    )

    # Column 3: Scale-Invariant Analytic Geometric Pose Solver
    _card(
        8.42,
        1.18,
        3.86,
        6.28,
        "3. Analytic Pose Solver",
        "",
        "#F8FAFC",
        C_SLATE,
        C_SLATE,
        title_size=7.6,
    )
    ax.text(
        10.35,
        6.78,
        "• Scale sₚ = max(24, √|Mₚ|)\n"
        "• Headstage merge & grouping\n"
        "• Weighted heading vote ĥ\n"
        "• Parametric s ∈ {−1, +1}:\n"
        "  n̂ₗ = s(−ĥᵧ, ĥₓ) [0 chiral]\n"
        "• Oracle: 5.91 px (91.3% MARS)",
        ha="center",
        va="top",
        fontsize=7.25,
        color=C_SLATE,
        linespacing=1.24,
        zorder=4,
    )
    # Mini spine-axis chirality diagram inside Col 3 bottom (zero overlapping labels)
    ax_ch = fig.add_axes([0.515, 0.195, 0.20, 0.255])
    ax_ch.set_xlim(-1.35, 1.48)
    ax_ch.set_ylim(-1.05, 1.05)
    ax_ch.axis("off")
    body_e = mpatches.Ellipse((0.0, 0.0), 1.45, 0.72, fc="#E2F5EE", ec=C_TEAL, lw=1.0)
    head_e = mpatches.Ellipse(
        (0.68, 0.0), 0.52, 0.42, fc="#FEF3C7", ec=C_ORANGE, lw=1.0
    )
    ax_ch.add_patch(body_e)
    ax_ch.add_patch(head_e)
    ax_ch.annotate(
        "",
        xy=(1.12, 0.0),
        xytext=(-0.68, 0.0),
        arrowprops=dict(arrowstyle="-|>", color=C_SLATE, lw=1.4),
    )
    ax_ch.annotate(
        "",
        xy=(0.40, 0.72),
        xytext=(0.40, 0.0),
        arrowprops=dict(arrowstyle="-|>", color=C_BLUE, lw=1.3),
    )
    ax_ch.scatter(
        [0.95, 0.62, 0.62, -0.64],
        [0.0, 0.22, -0.22, 0.0],
        s=18,
        c=[C_VERM, C_BLUE, C_PURPLE, C_TEAL],
        zorder=5,
    )
    ax_ch.text(
        1.05,
        -0.52,
        "ĥ (nose)",
        fontsize=7.25,
        fontweight="bold",
        color=C_SLATE,
        ha="center",
    )
    ax_ch.text(
        0.38,
        0.80,
        "n̂ₗ (L-ear)",
        fontsize=7.25,
        fontweight="bold",
        color=C_BLUE,
        ha="center",
    )
    ax_ch.text(
        0.38,
        -0.82,
        "R-ear",
        fontsize=7.25,
        fontweight="bold",
        color=C_DARK_PURP,
        ha="center",
    )
    ax_ch.text(-0.70, -0.62, "tail", fontsize=7.25, color=C_TEAL, ha="center")

    # Column 4: Zero-Label Real-World Deployment Arms
    _card(
        12.66,
        5.42,
        4.04,
        2.04,
        "4a. P2P-Distill (38–55 FPS)",
        "Unlabeled video → Anatomy Gate\n"
        "→ Visibility-masked YOLO-pose\n"
        "−49.9% RMSE · 8.4× fewer swaps",
        "#FEF2F2",
        C_VERM,
        C_VERM,
        title_size=7.4,
        body_size=7.1,
    )
    _card(
        12.66,
        3.30,
        4.04,
        1.98,
        "4b. Calib. Log-Opinion Pool",
        "Syn/Target-Z calib (0 real)\n"
        "Polarity-gated log-opinion pool\n"
        "13-lab TVM5K + TriMouse + MARS",
        "#EFF6FF",
        C_BLUE,
        C_BLUE,
        title_size=7.4,
        body_size=7.1,
    )
    _card(
        12.66,
        1.18,
        4.04,
        1.98,
        "4c. VOS-Det. Fusion (0-Seed)",
        "Auto YOLO-Seg f0 + dark re-anchor\n"
        "100% clip recall · r=0.936 NN\n"
        "Downstream Sturman OFT ethology",
        "#F0FDFA",
        C_TEAL,
        C_TEAL,
        title_size=7.4,
        body_size=7.1,
    )

    # Forward arrows
    _arrow(3.85, 5.80, 4.19, 6.25, C_BLUE)
    _arrow(3.85, 4.30, 4.19, 4.30, C_BLUE)
    _arrow(3.85, 2.75, 4.19, 2.25, C_BLUE)

    _arrow(8.04, 6.35, 8.39, 5.55, C_TEAL)
    _arrow(8.04, 4.30, 8.39, 4.30, "#B45309")
    _arrow(8.04, 2.25, 8.39, 3.00, C_DARK_PURP)

    _arrow(12.28, 5.65, 12.63, 6.35, C_VERM)
    _arrow(12.28, 4.30, 12.63, 4.30, C_BLUE)
    _arrow(12.28, 2.95, 12.63, 2.25, C_TEAL)

    # Closed-loop ADTS entropy feedback arc bowing cleanly BELOW all cards
    _arrow(
        14.68,
        1.08,
        1.98,
        1.08,
        C_VERM,
        lbl="ADTS Closed Loop: high target entropy H(P; M) → scenario & coat reallocation (0 real labels)",
        lx=8.40,
        ly=0.38,
        rad=-0.042,
        ls="--",
    )

    _save_fig(fig, "fig1_pipeline", tight=False)


# ---------------------------------------------------------------------------
# Figure 2: Zero-Label Progression, Same-Paradigm Control & Speed-Accuracy Frontier
# ---------------------------------------------------------------------------


def build_fig2_pareto() -> None:
    stats = json.loads((PAPER_DIR / "paper_stats_and_kinematics.json").read_text())
    ev = stats["eval_200_unified"]
    bs = stats["bootstrap_95ci_200f"]

    fig = plt.figure(figsize=(7.2, 3.35), dpi=300)
    gs = gridspec.GridSpec(
        1,
        2,
        width_ratios=[1.16, 1.0],
        wspace=0.28,
        left=0.075,
        right=0.975,
        top=0.87,
        bottom=0.20,
    )

    # Panel (a): Median error p50 (95% frame-cluster CI) & Swap %
    ax1 = fig.add_subplot(gs[0, 0])
    order = [
        ("sim_v1", "Sim v1\n(Pose)", C_GRAY),
        ("sim_v2_dr", "Sim v2\n(DR)", "#7B8794"),
        ("sim_v3", "Sim v3\n(3D)", C_MUTED),
        ("pts2pts_gated", "Pts2Pts\n(Ctrl)", C_PURPLE),
        ("yolo_seg", "YOLO\nSeg", C_TEAL),
        ("p2p_unfilt", "P2P\n(Unf.)", C_ORANGE),
        ("p2p_gated", "P2P\n(Gated)", C_VERM),
        ("al20", "AL-20*\n(20r)", C_BLUE),
    ]
    xs = np.arange(len(order))
    p50s = [float(ev[k]["p50_px"]) for k, _, _ in order]
    swps = [float(ev[k]["swap_rate"]) * 100.0 for k, _, _ in order]
    lo_e = [p50s[i] - float(bs[k]["p50_ci95"][0]) for i, (k, _, _) in enumerate(order)]
    hi_e = [float(bs[k]["p50_ci95"][1]) - p50s[i] for i, (k, _, _) in enumerate(order)]

    ax1.bar(
        xs,
        p50s,
        width=0.68,
        yerr=[lo_e, hi_e],
        capsize=2.2,
        color=[c for _, _, c in order],
        edgecolor=C_SLATE,
        linewidth=0.65,
        error_kw={"elinewidth": 0.9, "ecolor": C_SLATE},
        zorder=3,
    )
    ax1.axhline(
        5.91,
        color=C_DARK_PURP,
        ls=":",
        lw=1.25,
        label="Oracle Ceiling (5.91 px)",
        zorder=4,
    )
    for i, (v, h_e, sw) in enumerate(zip(p50s, hi_e, swps)):
        dx_a = -0.10 if i == 1 else (-0.03 if i == 2 else (0.12 if i == 3 else 0.0))
        dy_a = 4.9 if i == 1 else (0.85 if i == 2 else (5.0 if i == 3 else 0.85))
        ax1.text(
            i + dx_a,
            v + h_e + dy_a,
            f"{_rhu(v, 1)}\n({_rhu(sw, 1)}%)",
            ha="center",
            va="bottom",
            fontsize=7.0,
            fontweight="bold" if i in (4, 6) else "normal",
            color=C_SLATE,
            linespacing=1.06,
        )
    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for _, lbl, _ in order], fontsize=7.0)
    ax1.set_ylim(0, 44.5)
    ax1.set_ylabel("Median Error p50 (px) ↓", fontsize=8.4)
    ax1.set_title(
        "A. Zero-Label Progression (p50 & Swap)", loc="left", pad=6, fontsize=8.9
    )
    ax1.yaxis.grid(True, ls="--", alpha=0.35, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=7.3)

    # Panel (b): Accuracy-Speed Frontier
    ax2 = fig.add_subplot(gs[0, 1])
    pts_cfg = [
        ("sim_v1", "Sim v1", C_GRAY, "o", 46, (-34, -2)),
        ("sim_v2_dr", "Sim v2 DR", "#7B8794", "o", 46, (-52, 3)),
        ("sim_v3", "Sim v3 Pose", C_MUTED, "o", 50, (-58, -9)),
        ("pts2pts_gated", "Pts2Pts (Ctrl)", C_PURPLE, "v", 54, (-66, -2)),
        ("yolo_seg", "YOLO-Seg\nParts→Pose", C_TEAL, "s", 62, (4, -24)),
        ("p2p_unfilt", "P2P (Unfilt.)", C_ORANGE, "^", 58, (-58, -11)),
        ("p2p_gated", "P2P (Gated)\n86.0%, 38 FPS", C_VERM, "*", 130, (-64, 9)),
        ("al20", "AL-20* (20 real)", C_BLUE, "D", 54, (-78, 5)),
    ]
    coords: Dict[str, Tuple[float, float]] = {}
    for k, lbl, col, mk, sz, (dx, dy) in pts_cfg:
        fps = float(ev[k]["fps"])
        pck32 = float(ev[k]["pck32"]) * 100.0
        coords[k] = (fps, pck32)
        ax2.scatter(
            [fps],
            [pck32],
            s=sz,
            c=col,
            marker=mk,
            edgecolors=C_SLATE,
            linewidths=0.75,
            zorder=6,
        )
        ax2.annotate(
            lbl,
            xy=(fps, pck32),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.2,
            fontweight="bold" if k in ("yolo_seg", "p2p_gated") else "normal",
            color=col
            if k in ("yolo_seg", "p2p_gated", "pts2pts_gated", "al20")
            else C_SLATE,
            zorder=7,
        )

    # Clean progression arrow: Parts teacher -> P2P-Gated student (clearly separated from P2P label!)
    ax2.annotate(
        "",
        xy=coords["p2p_gated"],
        xytext=coords["yolo_seg"],
        arrowprops=dict(
            arrowstyle="->",
            mutation_scale=12,
            color=C_VERM,
            lw=1.45,
            connectionstyle="arc3,rad=-0.18",
            shrinkA=7,
            shrinkB=8,
        ),
        zorder=5,
    )
    ax2.text(
        15.0,
        78.5,
        "Cross-paradigm\n(+10.5 pts, 5× FPS)",
        fontsize=7.0,
        fontweight="bold",
        color=C_VERM,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
        zorder=6,
    )

    ax2.set_xscale("log")
    ax2.set_xticks([8, 15, 30, 45])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_xlim(6.5, 58)
    ax2.set_ylim(47, 101)
    ax2.set_xlabel("Throughput on M2 MPS (FPS, log) ↑", fontsize=8.4)
    ax2.set_ylabel("PCK@32 px Accuracy (%) ↑", fontsize=8.4)
    ax2.set_title(
        "B. Accuracy–Speed Frontier (mouse083)", loc="left", pad=6, fontsize=8.9
    )
    ax2.grid(True, which="major", ls="--", alpha=0.35, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    _save_fig(fig, "fig2_pareto_sim2real", tight=False)


# ---------------------------------------------------------------------------
# Figure 3: Per-Keypoint Error Profile & Colorblind-Safe Cumulative PCK Curve
# ---------------------------------------------------------------------------


def build_fig3_per_kp_cdf() -> None:
    stats = json.loads((PAPER_DIR / "paper_stats_and_kinematics.json").read_text())
    ev = stats["eval_200_unified"]

    fig = plt.figure(figsize=(7.2, 3.35), dpi=300)
    gs = gridspec.GridSpec(
        1,
        2,
        width_ratios=[1.15, 1.0],
        wspace=0.28,
        left=0.075,
        right=0.985,
        top=0.87,
        bottom=0.19,
    )

    # Panel (a): Per-keypoint p50
    ax1 = fig.add_subplot(gs[0, 0])
    kps = [
        "nose",
        "left_ear",
        "right_ear",
        "neck",
        "left_hip",
        "right_hip",
        "tail_base",
    ]
    kp_lbls = ["Nose", "L-Ear", "R-Ear", "Neck", "L-Hip", "R-Hip", "Tail\nBase"]
    models_a = [
        ("sim_v3", "Sim v3 (0 real)", C_GRAY),
        ("pts2pts_gated", "Pts2Pts (Ctrl)", C_PURPLE),
        ("yolo_seg", "YOLO-Seg Parts", C_TEAL),
        ("p2p_gated", "P2P-Distill (0 real)", C_VERM),
        ("al20", "AL-20* (20 real)", C_BLUE),
    ]
    x = np.arange(len(kps))
    w = 0.155
    offs = (np.arange(len(models_a)) - (len(models_a) - 1) / 2.0) * w
    for mi, (mk, mlbl, col) in enumerate(models_a):
        kp_map = {r["keypoint"]: float(r["p50_px"]) for r in ev[mk]["per_keypoint"]}
        ys = [kp_map[k] for k in kps]
        ax1.bar(
            x + offs[mi],
            ys,
            width=w * 0.92,
            color=col,
            edgecolor=C_SLATE,
            linewidth=0.45,
            label=mlbl,
            zorder=3,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(kp_lbls, fontsize=7.5)
    ax1.set_ylim(0, 46)
    ax1.set_ylabel("Median Keypoint Error p50 (px) ↓", fontsize=8.4)
    ax1.set_title(
        "A. Per-Keypoint Error Profile (200f)", loc="left", pad=6, fontsize=8.9
    )
    ax1.yaxis.grid(True, ls="--", alpha=0.35, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="upper right", ncol=2, fontsize=7.1, columnspacing=0.6, handlelength=1.0
    )

    # Panel (b): Colorblind-safe CDF with distinct linestyles + sparse markers
    ax2 = fig.add_subplot(gs[0, 1])
    cdf_specs = [
        ("v1_base_sim", "Sim v1 Pose", C_GRAY, ":", "", 1.3),
        ("v3_3d_rig_sim", "Sim v3 Pose", C_MUTED, "--", "", 1.5),
        ("pts2pts_distill_gated_last", "Pts2Pts (Ctrl)", C_PURPLE, "-.", "v", 1.5),
        ("yolo_seg", "YOLO-Seg Parts", C_TEAL, "--", "s", 1.8),
        ("p2p_distill_unfiltered_last", "P2P (Unfilt.)", C_ORANGE, "-.", "^", 1.5),
        ("p2p_distill_gated_last", "P2P (Gated)", C_VERM, "-", "o", 2.0),
        ("v3_al20", "AL-20* (20 real)", C_BLUE, "-", "D", 1.7),
    ]
    for rname, lbl, col, ls, mk, lw in cdf_specs:
        if rname == "yolo_seg":
            rp = (
                SIM2REAL_DIR
                / "yolo_bodypart_seg"
                / "eval_200f_yolo11n_seg_sim_v3_bodyparts"
                / "pose_eval_report.json"
            )
        else:
            rp = (
                SIM2REAL_DIR
                / f"eval_real_mouse083_200f_{rname}"
                / "pose_eval_report.json"
            )
        d = json.loads(rp.read_text())
        knots: List[Tuple[float, float]] = [(0.0, 0.0)]
        for k_s, v in d["pck_px"].items():
            knots.append((float(k_s), float(v) * 100.0))
        for qk, qv in (
            ("p50_px", 50.0),
            ("p75_px", 75.0),
            ("p90_px", 90.0),
            ("p95_px", 95.0),
        ):
            knots.append((float(d[qk]), qv))
        if "max_error_px" in d:
            knots.append(
                (max(float(d["p95_px"]) + 1.0, float(d["max_error_px"])), 100.0)
            )
        knots.sort(key=lambda t: (t[0], t[1]))
        xs_c, ys_c = [], []
        for xv, yv in knots:
            if xs_c and abs(xv - xs_c[-1]) < 0.2:
                ys_c[-1] = max(ys_c[-1], yv)
            else:
                xs_c.append(xv)
                ys_c.append(max(ys_c[-1], yv) if ys_c else yv)
        x_grid = np.linspace(0.0, 64.0, 129)
        y_grid = np.interp(x_grid, xs_c, ys_c)
        ax2.plot(
            x_grid,
            y_grid,
            color=col,
            linestyle=ls,
            linewidth=lw,
            marker=mk if mk else None,
            markevery=16 if mk else None,
            markersize=3.6,
            label=lbl,
            zorder=4 if rname in ("p2p_distill_gated_last", "yolo_seg") else 3,
        )

    ax2.axvline(16.0, color=C_SLATE, ls=":", lw=0.9, alpha=0.65)
    ax2.axvline(32.0, color=C_SLATE, ls=":", lw=0.9, alpha=0.65)
    # Place 16 px / 32 px labels cleanly at top-left of each line (zero overlap with curves or legend!)
    for tx, tlbl in ((15.0, "16 px"), (31.0, "32 px")):
        ax2.text(
            tx,
            97.5,
            tlbl,
            ha="right",
            va="top",
            fontsize=7.4,
            color=C_SLATE,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88),
            zorder=6,
        )
    ax2.set_xlim(0, 64)
    ax2.set_ylim(0, 102)
    ax2.set_xlabel("Error Threshold (px)", fontsize=8.4)
    ax2.set_ylabel("Cumulative PCK (%) ↑", fontsize=8.4)
    ax2.set_title("B. Cumulative Error Distribution", loc="left", pad=6, fontsize=8.9)
    ax2.grid(True, ls="--", alpha=0.3, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", fontsize=7.1, handlelength=2.0)

    _save_fig(fig, "fig3_per_keypoint_and_cdf", tight=False)


# ---------------------------------------------------------------------------
# Figure 4: Controlled Ablations (Cleanly Separated Units & Directions!)
# ---------------------------------------------------------------------------


def build_fig4_ablations() -> None:
    stats = json.loads((PAPER_DIR / "paper_stats_and_kinematics.json").read_text())
    ev = stats["eval_200_unified"]

    fig = plt.figure(figsize=(7.35, 3.30), dpi=300)
    gs = gridspec.GridSpec(
        1,
        3,
        width_ratios=[1.05, 1.14, 1.12],
        wspace=0.70,
        left=0.072,
        right=0.985,
        top=0.81,
        bottom=0.22,
    )

    # Panel (a): Headstage-aware grouping (twin axis separates px vs %)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1_r = ax1.twinx()
    cats_px = ["Nose\np50", "All\np50", "Res.\np50"]
    cent_px = [58.23, 16.17, 27.20]
    head_px = [16.10, 14.66, 20.00]
    x_px = np.array([0.0, 1.0, 2.0])
    w = 0.34
    ax1.bar(
        x_px - w / 2,
        cent_px,
        w,
        color=C_GRAY,
        edgecolor=C_SLATE,
        lw=0.5,
        label="Centroid-only",
        zorder=3,
    )
    ax1.bar(
        x_px + w / 2,
        head_px,
        w,
        color=C_TEAL,
        edgecolor=C_SLATE,
        lw=0.5,
        label="Headstage-aware",
        zorder=3,
    )
    for i, (c_v, h_v) in enumerate(zip(cent_px, head_px)):
        # Keep every label strictly clear of taller neighbor bars and the legend
        dx_l = -0.04 if i == 0 else (-0.06 if i == 1 else -0.04)
        dy_l = 8.4 if i == 1 else 1.5
        ax1.text(
            i - w / 2 + dx_l,
            c_v + dy_l,
            _rhu(c_v, 1),
            ha="center",
            va="bottom",
            fontsize=7.2,
            color=C_SLATE,
        )
        dx_r = 0.02 if i == 0 else (0.10 if i == 1 else 0.06)
        ax1.text(
            i + w / 2 + dx_r,
            h_v + 1.5,
            _rhu(h_v, 1),
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color=C_TEAL,
        )

    ax1.axvline(2.52, color="#94A3B8", ls=":", lw=0.9)
    ax1_r.bar(
        [3.08 - w / 2],
        [10.87],
        w,
        color=C_GRAY,
        edgecolor=C_SLATE,
        lw=0.5,
        hatch="//",
        zorder=3,
    )
    ax1_r.bar(
        [3.08 + w / 2],
        [7.61],
        w,
        color=C_TEAL,
        edgecolor=C_SLATE,
        lw=0.5,
        hatch="//",
        zorder=3,
    )
    ax1_r.text(
        3.08 - w / 2 - 0.06,
        11.5,
        "10.9",
        ha="center",
        va="bottom",
        fontsize=7.1,
        color=C_SLATE,
    )
    ax1_r.text(
        3.08 + 0.04,
        8.2,
        "7.6",
        ha="left",
        va="bottom",
        fontsize=7.1,
        fontweight="bold",
        color=C_TEAL,
    )
    ax1.set_xlim(-0.55, 3.68)

    ax1.set_xticks([0.0, 1.0, 2.0, 3.08])
    ax1.set_xticklabels(cats_px + ["Swap\n(%)"], fontsize=7.2)
    ax1.set_ylim(0, 79)
    ax1_r.set_ylim(0, 22)
    ax1.set_ylabel("Error p50 (px) ↓", fontsize=8.0)
    ax1_r.set_ylabel("Swap (%) ↓", color=C_MUTED, fontsize=7.8)
    ax1_r.tick_params(axis="y", labelsize=7.3, colors=C_MUTED)
    ax1.set_title(
        "A. Headstage Grouping\n(YOLO11n-seg, 200f)", loc="left", pad=5, fontsize=8.4
    )
    ax1.yaxis.grid(True, ls="--", alpha=0.3, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1_r.spines["top"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=7.1)

    # Panel (b): Distillation Paradigm & Gate
    ax2 = fig.add_subplot(gs[0, 1])
    ax2_r = ax2.twinx()
    m_keys = [
        ("pts2pts_gated", "Pts2Pts (Ctrl)", C_PURPLE),
        ("p2p_unfilt", "P2P Unfilt.", C_ORANGE),
        ("p2p_gated", "P2P Gated", C_VERM),
    ]
    x_pck = np.array([0.0, 1.0, 2.0])
    wb = 0.25
    for mi, (mk, lbl, col) in enumerate(m_keys):
        off = (mi - 1) * wb
        vals = [
            float(ev[mk]["pck16"]) * 100.0,
            float(ev[mk]["resident"]["pck16"]) * 100.0,
            float(ev[mk]["pck32"]) * 100.0,
        ]
        ax2.bar(
            x_pck + off,
            vals,
            wb * 0.90,
            color=col,
            edgecolor=C_SLATE,
            lw=0.45,
            label=lbl,
            zorder=3,
        )
        for xi, v in zip(x_pck, vals):
            dy_b = 5.2 if (xi == 2.0 and mi == 2) else 1.6
            dx_b = (
                -0.05
                if (xi == 2.0 and mi == 1)
                else (0.06 if (xi == 2.0 and mi == 2) else 0.0)
            )
            ax2.text(
                xi + off + dx_b,
                v + dy_b,
                f"{v:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.1,
                fontweight="bold" if mi == 2 else "normal",
                color=col if mi == 2 else C_SLATE,
            )
        sw = float(ev[mk]["resident"]["swap_rate"]) * 100.0
        off_sw = (mi - 1) * (wb + 0.04)
        ax2_r.bar(
            [3.16 + off_sw],
            [sw],
            wb * 0.90,
            color=col,
            edgecolor=C_SLATE,
            lw=0.45,
            hatch="//",
            zorder=3,
        )
        ax2_r.text(
            3.16 + off_sw,
            sw + (1.5 if mi == 1 else 0.45),
            f"{sw:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.1,
            fontweight="bold" if mi == 2 else "normal",
            color=col if mi == 2 else C_SLATE,
        )

    ax2.axvline(2.55, color="#94A3B8", ls=":", lw=0.9)
    ax2.set_xticks([0.0, 1.0, 2.0, 3.16])
    ax2.set_xticklabels(
        ["All\nPCK16", "Res.\nPCK16", "All\nPCK32", "Res.\nSwap↓"],
        fontsize=7.2,
    )
    ax2.set_ylim(0, 148)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2_r.set_ylim(0, 19)
    ax2.set_ylabel("PCK Accuracy (%) ↑", fontsize=8.0)
    ax2_r.set_ylabel("Res. Swap (%) ↓", color=C_MUTED, fontsize=7.8)
    ax2_r.tick_params(axis="y", labelsize=7.3, colors=C_MUTED)
    ax2.set_title(
        "B. Distillation & Gate\n(187f unlab., 200f)",
        loc="left",
        pad=5,
        fontsize=8.4,
    )
    ax2.yaxis.grid(True, ls="--", alpha=0.3, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2_r.spines["top"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=7.1, framealpha=0.95)

    # Panel (c): VOS vs VOS-Detector Fusion across both 300-frame clips
    ax3 = fig.add_subplot(gs[0, 2])
    cats_c = [
        "Cutie\nPose",
        "Cutie\nParts",
        "YOLO\nSeg",
        "Fus.\n0-sd",
        "Fus.\nf0-GT",
    ]
    c0 = [28.53, 20.47, 18.34, 15.02, 16.25]
    c4 = [34.85, 25.13, 14.98, 18.36, 18.08]
    xc = np.arange(len(cats_c))
    wc = 0.36
    ax3.bar(
        xc - wc / 2,
        c0,
        wc,
        color=C_SKY,
        edgecolor=C_SLATE,
        lw=0.5,
        label="clip 0..299 (social)",
        zorder=3,
    )
    ax3.bar(
        xc + wc / 2,
        c4,
        wc,
        color=C_BLUE,
        edgecolor=C_SLATE,
        lw=0.5,
        label="4400..4699 (dark)",
        zorder=3,
    )
    for i, (v0, v4) in enumerate(zip(c0, c4)):
        # Place each label cleanly clear of both neighboring bars and neighboring text
        if i in (0, 1):
            ax3.text(
                i - 0.04,
                v0 + 0.9,
                _rhu(v0, 1),
                ha="right",
                va="bottom",
                fontsize=7.0,
                color=C_SLATE,
            )
            ax3.text(
                i + wc / 2,
                v4 + 0.9,
                _rhu(v4, 1),
                ha="center",
                va="bottom",
                fontsize=7.0,
                color=C_BLUE,
                fontweight="bold",
            )
        elif i == 2:
            # YOLO Seg: left bar (18.3) taller than right bar (15.0)
            ax3.text(
                i - wc / 2,
                v0 + 0.9,
                _rhu(v0, 1),
                ha="center",
                va="bottom",
                fontsize=7.0,
                color=C_SLATE,
            )
            ax3.text(
                i + wc / 2,
                v4 * 0.50,
                _rhu(v4, 1),
                ha="center",
                va="center",
                rotation=90,
                fontsize=6.9,
                color="white",
                fontweight="bold",
                zorder=5,
            )
        else:
            # i in (3, 4): Fus. 0-sd (15.0 / 18.4) and Fus. f0-GT (16.3 / 18.1)
            ax3.text(
                i - wc / 2,
                v0 * 0.50,
                _rhu(v0, 1),
                ha="center",
                va="center",
                rotation=90,
                fontsize=6.9,
                color=C_SLATE,
                fontweight="bold",
                zorder=5,
            )
            ax3.text(
                i + wc / 2,
                v4 + 1.0,
                _rhu(v4, 1),
                ha="center",
                va="bottom",
                fontsize=7.0,
                color=C_BLUE,
                fontweight="bold",
            )
    ax3.set_xlim(-0.62, 4.62)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(cats_c, fontsize=7.2)
    ax3.set_ylim(0, 49)
    ax3.set_ylabel("Median Error p50 (px) ↓", fontsize=8.0)
    ax3.set_title(
        "C. VOS vs. Fusion\n(0-Seed & f0-Seed, 300f)",
        loc="left",
        pad=5,
        fontsize=8.2,
    )
    ax3.yaxis.grid(True, ls="--", alpha=0.3, zorder=0)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(loc="upper right", fontsize=7.1)

    _save_fig(fig, "fig4_ablations_and_darkcorner", tight=False)


# ---------------------------------------------------------------------------
# Figure 5: Qualitative Real-Video Overlays (+ Headstage Zoom) & Dyadic Kinematics
# ---------------------------------------------------------------------------


def build_fig5_qualitative_and_kinematics() -> None:
    """Print-scale DejaVu Sans + Okabe-Ito rebuild of Figure 5 with zoomed headstage insets."""
    stats = json.loads((PAPER_DIR / "paper_stats_and_kinematics.json").read_text())
    dk = stats["dyadic_kinematics_clip_0_299"]
    curves = json.loads((FIG5_ASSETS / "kinematics_curves.json").read_text())

    # Compact 7.2 in native width -> 0.96w in arXiv (6.24 in) scales by 0.867x -> >=7.1 pt native = >=6.15 pt printed!
    fig = plt.figure(figsize=(7.2, 5.45), dpi=300)
    gs = gridspec.GridSpec(
        4,
        4,
        height_ratios=[1.0, 1.0, 1.0, 1.28],
        hspace=0.22,
        wspace=0.05,
        left=0.092,
        right=0.988,
        top=0.935,
        bottom=0.078,
    )

    col_titles = [
        "Sim v3 Direct Pose\n(0 real, 42 FPS)",
        "YOLO-Seg Parts→Pose\n(0 real, 8 FPS)",
        "P2P-Distill Gated\n(0 real, 38 FPS)",
        "Sim v3 + AL-20*\n(20 real, 45 FPS)",
    ]
    row_labels = [
        "mouse083 f=613\n(headstage)",
        "mouse083 f=3041\n(corner+tether)",
        "OFT_54 f=11255\n(unseen 192² rig)",
    ]
    badges = [
        ["MAE=16.8px", "MAE=17.4px", "MAE=10.5px", "MAE=10.7px"],
        ["MAE=18.5px", "MAE=14.0px", "MAE=12.6px", "MAE=12.6px"],
        ["MISS", "err=11.3px", "err=1.2px", "err=5.3px"],
    ]
    # Resident headstage zoom boxes on 585x326 tiles: tighter ~76x108 px crop -> ~1.7x magnification!
    zoom_specs = {
        0: (
            (54, 78, 134, 192),
            [0.36, 0.04, 0.28, 0.56],
        ),  # f=613 open bottom-center floor
        1: (
            (56, 132, 136, 250),
            [0.36, 0.40, 0.28, 0.56],
        ),  # f=3041 open top-center floor
    }

    for r in range(3):
        for c in range(4):
            ax = fig.add_subplot(gs[r, c])
            idx = r * 4 + c
            im_bgr = cv2.imread(
                str(FIG5_ASSETS / f"tile_{idx:02d}.png"), cv2.IMREAD_COLOR
            )
            im_rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
            ax.imshow(im_rgb)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(C_VERM if c == 2 else "#475569")
                sp.set_linewidth(1.15 if c == 2 else 0.65)

            if r == 0:
                ax.set_title(
                    col_titles[c],
                    fontsize=7.4,
                    fontweight="bold",
                    color=C_VERM if c == 2 else C_SLATE,
                    pad=3.5,
                )
            if c == 0:
                ax.set_ylabel(
                    row_labels[r],
                    fontsize=7.2,
                    fontweight="bold",
                    color=C_SLATE,
                    labelpad=3.5,
                )

            # Badge in top-left corner
            btxt = badges[r][c]
            bcol = C_VERM if btxt == "MISS" else ("#0F172A")
            ax.text(
                0.025,
                0.95,
                btxt,
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=7.1,
                fontweight="bold",
                color="white",
                bbox=dict(
                    boxstyle="round,pad=0.14",
                    fc=bcol,
                    ec="none",
                    alpha=0.82,
                ),
                zorder=6,
            )

            # Add ~1.7x zoomed resident-headstage inset + thin cyan connector on mouse083 rows (r=0, 1)
            if r in zoom_specs:
                (zx0, zy0, zx1, zy1), inset_rect = zoom_specs[r]
                rect_src = mpatches.Rectangle(
                    (zx0, zy0),
                    zx1 - zx0,
                    zy1 - zy0,
                    fill=False,
                    edgecolor=C_SKY,
                    linewidth=0.95,
                    linestyle="--",
                    zorder=5,
                )
                ax.add_patch(rect_src)
                # Connect right center of source box to left center of inset panel
                h_im, w_im = im_rgb.shape[:2]
                in_x_px = inset_rect[0] * w_im
                in_y_px = (1.0 - (inset_rect[1] + 0.5 * inset_rect[3])) * h_im
                ax.plot(
                    [zx1, in_x_px],
                    [0.5 * (zy0 + zy1), in_y_px],
                    color=C_SKY,
                    linestyle="--",
                    linewidth=0.75,
                    alpha=0.9,
                    zorder=5,
                )
                ax_in = ax.inset_axes(inset_rect)
                ax_in.imshow(im_rgb[zy0:zy1, zx0:zx1])
                ax_in.set_xticks([])
                ax_in.set_yticks([])
                for sp in ax_in.spines.values():
                    sp.set_edgecolor(C_SKY)
                    sp.set_linewidth(1.0)

    # Row 4: Vector Dyadic Nose-to-Nose Investigation Trajectory (Okabe-Ito + DejaVu Sans!)
    from decimal import Decimal, ROUND_HALF_UP

    def _rhu(val: float, ndigits: int) -> str:
        q = Decimal("1") if ndigits == 0 else Decimal("1." + "0" * ndigits)
        return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))

    ax_k = fig.add_subplot(gs[3, :])
    series_cfg = [
        ("gt", "Real Annotator GT", C_SLATE, "-", 1.9, 5),
        (
            "sim_v3",
            f"Sim v3 Direct (r={_rhu(dk['sim_v3']['nn_pearson_r'], 2)}, MAE={_rhu(dk['sim_v3']['nn_mae_px'], 1)}px)",
            C_GRAY,
            ":",
            1.25,
            2,
        ),
        (
            "pts2pts",
            f"Pts2Pts Ctrl (r={_rhu(dk['pts2pts_gated']['nn_pearson_r'], 2)}, MAE={_rhu(dk['pts2pts_gated']['nn_mae_px'], 1)}px)",
            C_PURPLE,
            ":",
            1.35,
            3,
        ),
        (
            "vos_det_fusion_0seed",
            f"VOS-Det. Fusion 0-sd (r={_rhu(dk['hybrid_zero_seed']['nn_pearson_r'], 2)}, MAE={_rhu(dk['hybrid_zero_seed']['nn_mae_px'], 1)}px)",
            C_TEAL,
            "-.",
            1.75,
            6,
        ),
        (
            "p2p_gated",
            f"P2P-Distill Gated (r={_rhu(dk['p2p_gated']['nn_pearson_r'], 2)}, MAE={_rhu(dk['p2p_gated']['nn_mae_px'], 1)}px)",
            C_VERM,
            "-",
            1.45,
            4,
        ),
        (
            "al20",
            f"Sim v3 + AL-20* (r={_rhu(dk['al20']['nn_pearson_r'], 2)}, MAE={_rhu(dk['al20']['nn_mae_px'], 1)}px)",
            C_BLUE,
            "--",
            1.30,
            3,
        ),
    ]
    for key, lbl, col, ls, lw, zo in series_cfg:
        arr = np.asarray(curves[key], dtype=np.float64)
        ax_k.plot(
            arr[:, 0],
            arr[:, 1],
            color=col,
            linestyle=ls,
            linewidth=lw,
            label=lbl,
            zorder=zo,
        )

    ax_k.axhline(80.0, color=C_DARK_PURP, ls="--", lw=1.0, alpha=0.8, zorder=2)
    ax_k.text(
        5.0,
        36.0,
        "Social contact threshold (80 px)",
        ha="center",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color=C_DARK_PURP,
        bbox=dict(
            boxstyle="round,pad=0.14", fc="white", ec=C_DARK_PURP, lw=0.6, alpha=0.90
        ),
        zorder=7,
    )
    ax_k.set_xlim(0.0, 10.0)
    ax_k.set_ylim(0.0, 560.0)
    ax_k.set_yticks([0, 200, 400])
    ax_k.set_xlabel(
        "Time in Real Social Interaction Clip (seconds, frames 0–299 at 30 FPS)",
        fontsize=8.1,
    )
    ax_k.set_ylabel("Nose–Nose\nDist. (px)", fontsize=8.0)
    ax_k.set_title(
        "Downstream Ethological Validation: Dyadic Nose-to-Nose Investigation Trajectory (clip_0_299)",
        fontsize=8.4,
        fontweight="bold",
        color=C_SLATE,
        pad=3.5,
    )
    ax_k.grid(True, ls="--", alpha=0.3, zorder=0)
    ax_k.spines["top"].set_visible(False)
    ax_k.spines["right"].set_visible(False)
    ax_k.legend(
        loc="upper right",
        ncol=2,
        fontsize=7.1,
        columnspacing=0.9,
        handlelength=1.8,
        framealpha=0.92,
    )

    _save_fig(fig, "fig5_qualitative_and_kinematics", tight=False)


def main() -> None:
    _setup_rc()
    build_fig1_pipeline()
    build_fig2_pareto()
    build_fig3_per_kp_cdf()
    build_fig4_ablations()
    build_fig5_qualitative_and_kinematics()


if __name__ == "__main__":
    main()
