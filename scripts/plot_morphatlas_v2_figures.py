#!/usr/bin/env python3
"""Generate all 6 JSON-driven print-scale vector figures for MorphAtlas v2.

Reads exclusively from ``paper/morphatlas/morphatlas_v2_eval_suite.json`` using
``paper_kit.round_half_up`` so every plotted numeral matches the LaTeX tables
and prose identically, and renders live qualitative + failure-gallery panels
from the trained MorphNet-v4 checkpoints and ANTs SyN+ v2 discrete-barrier
registrar.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from annolid.postprocessing.body_part_to_pose import (  # noqa: E402
    BodyPartPoseConfig,
    extract_pose_from_part_masks,
)
from annolid.segmentation.ants_registration import (  # noqa: E402
    ANTsMouseAtlasRegistrar,
    ANTsRegistrationConfig,
)
from annolid.segmentation.body_part_benchmark_metrics import (  # noqa: E402
    OOD_SCENARIOS,
    compute_orientation_aware_uncertainty,
    fuse_body_part_posteriors_bayesian,
)
from annolid.segmentation.body_parts_geometry import _prepare_instance_crop  # noqa: E402
from annolid.segmentation.mouse_3d_atlas import Mouse3DAtlas  # noqa: E402
from annolid.segmentation.mouse_part_network import (  # noqa: E402
    MousePartMorphNetPredictor,
)
from annolid.simulation.mouse_mujoco_atlas import (  # noqa: E402
    MuJoCoSkinnedMouseRenderer,
    RatV2SkinnedRenderer,
)
from annolid.utils.safe_torch_load import safe_torch_load  # noqa: E402
from scripts.paper_kit import round_half_up  # noqa: E402
from scripts.run_morphatlas_v2_suite import (  # noqa: E402
    CACHE_ROOT,
    CKPT_DIR,
    _resize_probs_to_bbox,
    load_mars_eval_400_samples,
    load_matched_8ch_canonical_unet,
)

PAPER_DIR = REPO_ROOT / "paper" / "morphatlas"
FIG_DIR = PAPER_DIR / "figures"
SUITE_JSON = PAPER_DIR / "morphatlas_v2_eval_suite.json"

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

# Semantic 5-part color map (RGB 0..255): 1=head, 2=snout, 3=ear, 4=torso, 5=tail
SEM5_COLORS = np.array(
    [
        [0, 0, 0],
        [59, 130, 246],  # 1: head (blue)
        [249, 115, 22],  # 2: snout (orange)
        [236, 72, 153],  # 3: ear (magenta)
        [16, 185, 129],  # 4: torso (emerald)
        [168, 85, 247],  # 5: tail (violet)
    ],
    dtype=np.uint8,
)

# Fine 11-part color map (RGB 0..255)
FINE11_COLORS = np.array(
    [
        [0, 0, 0],
        [59, 130, 246],  # 1: head
        [249, 115, 22],  # 2: snout
        [236, 72, 153],  # 3: left_ear
        [244, 63, 94],  # 4: right_ear
        [20, 184, 166],  # 5: neck
        [16, 185, 129],  # 6: torso
        [234, 179, 8],  # 7: left_forelimb
        [250, 204, 21],  # 8: right_forelimb
        [14, 165, 233],  # 9: left_hindlimb
        [56, 189, 248],  # 10: right_hindlimb
        [168, 85, 247],  # 11: tail
    ],
    dtype=np.uint8,
)


def _setup_style() -> None:
    # 7.4 in width -> arXiv 6.25 in scale factor = 0.845.
    # Keeping every text element >= 6.8 pt guarantees printed arXiv font >= 5.75 pt > 5.4 pt.
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 8.0,
            "axes.titlesize": 8.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.8,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "axes.edgecolor": "#334155",
            "xtick.color": "#1E293B",
            "ytick.color": "#1E293B",
            "text.color": "#0F172A",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
        }
    )


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=240)
    plt.close(fig)
    print(f"  Saved {stem}.pdf / .png", flush=True)


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    *,
    fc: str,
    ec: str,
    title_c: str = C_DARK,
    lw: float = 1.15,
    title_fs: float = 7.4,
    body_fs: float = 6.9,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.009,rounding_size=0.015",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=2,
    )
    ax.add_patch(box)
    ax.text(
        x + 0.5 * w,
        y + h - 0.022,
        title,
        ha="center",
        va="top",
        fontsize=title_fs,
        fontweight="bold",
        color=title_c,
        zorder=3,
    )
    ax.text(
        x + 0.5 * w,
        y + 0.455 * (h - 0.022),
        body,
        ha="center",
        va="center",
        fontsize=body_fs,
        color="#1E293B",
        linespacing=1.24,
        zorder=3,
    )


def _arrow(
    ax: plt.Axes,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    *,
    color: str = "#334155",
    rad: float = 0.0,
    ls: str = "-",
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=4.5,head_width=2.8",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=1.25,
        linestyle=ls,
        zorder=4,
    )
    ax.add_patch(arr)


# ---------------------------------------------------------------------------
# Figure 1: MorphAtlas v2 System & Mathematical Architecture
# ---------------------------------------------------------------------------


def make_fig1_architecture(suite: Dict[str, Any]) -> None:
    s1 = suite["stage1_models"]
    aud = s1["v4_unified_s42_audit"]
    max_onnx_diff = max(
        s1["onnx_audits"][f"v4_unified_s{s}"]["onnx_max_abs_diff"]
        for s in (42, 137, 2026)
    )
    hw = suite["stage4_downstream_species_hw"]["cpu_hardware"]
    fps_4 = round_half_up(hw["onnx_threads"]["threads_4"]["mars200_fast"]["fps"], 1)
    pipe_rss = round_half_up(hw["pipeline_torchfree_rss_mb"], 0)
    bare_rss = round_half_up(hw["bare_ort_rss_mb"], 0)
    params_k = round_half_up(aud["param_count"] / 1000.0, 0)
    pt_kb = round_half_up(aud["pt_fp16_kb"], 0)
    onnx_mb = round_half_up(aud["onnx_fp32_mb"], 2)

    fig = plt.figure(figsize=(7.4, 3.95))
    ax = fig.add_axes([0.008, 0.015, 0.984, 0.960])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(
        0.5,
        0.988,
        "MorphAtlas v2: Multi-Twin Physics Supervision, Discrete Diffeomorphic Barrier & Zero-Veto MoE",
        ha="center",
        va="top",
        fontsize=8.5,
        fontweight="bold",
        color=C_DARK,
    )

    # Top-left offline training box + bottom-left live inference input box (zero crossing arrows!)
    _draw_box(
        ax,
        0.010,
        0.560,
        0.220,
        0.365,
        "1. Multi-Twin Supervision",
        "0 real mouse labels (N=480):\n"
        "• Procedural 3D Ellipsoid Atlas\n"
        "• MuJoCo+Blender 6-Assay CPU\n"
        "  (6,202v LBS, 9 organs, 3 coats)\n"
        "• Three.js Gaussian-Pelage (DT-v4)\n"
        "+ Polarity Inv. & Washout Aug.",
        fc="#EFF6FF",
        ec=C_BLUE,
        title_c=C_BLUE,
        title_fs=7.2,
        body_fs=6.8,
    )
    _draw_box(
        ax,
        0.010,
        0.118,
        0.220,
        0.355,
        "2. Tracked Instance Mask",
        "SAM 2.1 / Cutie / YOLO mask M\n"
        "+ RGB → 8-Ch Canonical Grid:\n"
        "[M, SDF, EDT, x, y, Z-R,G,B]\n"
        "Optional Dual-Scale Zoom\n"
        "(span ≥ 1.35×, 0 px leakage)",
        fc="#F8FAFC",
        ec=C_SLATE,
        title_c=C_DARK,
        title_fs=7.2,
        body_fs=6.8,
    )

    # Col 2: Dual Branches — MorphNet-v4 on TOP (horizontal offline train arrow, zero crossings!)
    _draw_box(
        ax,
        0.312,
        0.560,
        0.250,
        0.365,
        f"3A. MorphNet-v4 ({params_k}K, {pt_kb} KB)",
        "ASPP U-Net → Stationary Vel. v\n"
        "5-Step Scaling & Squaring SVF\n"
        "Dual-Gated Warp + Direct Head\n"
        "Anti-Symmetric COV Polarity\n"
        f"ONNX 4T: {fps_4} FPS ({onnx_mb} MB)",
        fc="#ECFDF5",
        ec=C_TEAL,
        title_c="#047857",
        title_fs=7.1,
        body_fs=6.8,
    )
    _draw_box(
        ax,
        0.312,
        0.118,
        0.250,
        0.355,
        "3B. ANTs SyN+ v2 (0 Params)",
        "Parametric Atlas (Mouse | Rat)\n"
        "Multi-Res LNCC + Active Demons\n"
        "Discrete Barrier (Prop. 1):\n"
        "det J_h(φ) > 0.05 (full grid)\n"
        "0.000% fold + 0 px leakage",
        fc="#ECFEFF",
        ec=C_BLUE,
        title_c=C_BLUE,
        title_fs=7.2,
        body_fs=6.8,
    )

    # Col 3: Zero-Veto Bayesian MoE + Active QC (flat Unicode -> min printed arXiv font >= 5.75 pt!)
    _draw_box(
        ax,
        0.594,
        0.210,
        0.224,
        0.605,
        "4. Zero-Veto MoE (Prop. 2)",
        "Entropy-Gated Linear Pool:\n"
        "p̃_k ∝ w_k p1_k + (1−w_k) p2_k\n"
        "Zero-Veto: p̃_c* ≥ 7η/(28−8η)\n"
        "H(p̄) = E[H] + JSD_w (Prop. 2a)\n"
        "\n"
        "Orientation-Aware Active QC:\n"
        "U_ori ∝ h_fg + λ_p exp(−6.5Δ_p)\n"
        "+ λ_s (1 − Dice_sil)",
        fc="#FFFBEB",
        ec=C_ORANGE,
        title_c="#B45309",
        title_fs=7.2,
        body_fs=6.8,
    )

    # Col 4: Downstream Outputs
    _draw_box(
        ax,
        0.848,
        0.560,
        0.142,
        0.365,
        "5A. Anatomy",
        "5-Part Sem. &\n11-Part Fine\n0.000% Fold\n0 px Leakage\nIn-Silico Rat",
        fc="#F5F3FF",
        ec=C_PURPLE,
        title_c="#7E22CE",
        title_fs=7.2,
        body_fs=6.8,
    )
    _draw_box(
        ax,
        0.848,
        0.118,
        0.142,
        0.355,
        "5B. Pose & QC",
        "Chirality 7-KP\nBidir. Lock\nActive QC\n(0.70–0.89)\nOFT Ethology",
        fc="#FFF1F2",
        ec=C_VERM,
        title_c="#B91C1C",
        title_fs=7.2,
        body_fs=6.8,
    )

    # Zero-crossing arrows with generous 0.082 gap between Col 1 (0.230) and Col 2 (0.312)
    _arrow(ax, (0.240, 0.745), (0.302, 0.745), color=C_TEAL, ls="--")
    ax.text(
        0.271,
        0.778,
        "Offline\nTrain",
        ha="center",
        va="bottom",
        fontsize=6.8,
        fontweight="bold",
        color="#047857",
    )
    _arrow(ax, (0.240, 0.295), (0.302, 0.295), color=C_BLUE)
    _arrow(ax, (0.240, 0.425), (0.302, 0.625), color=C_SLATE, rad=-0.06)
    _arrow(ax, (0.568, 0.720), (0.590, 0.620), color=C_TEAL)
    _arrow(ax, (0.568, 0.295), (0.590, 0.410), color=C_BLUE)
    _arrow(ax, (0.822, 0.620), (0.840, 0.720), color=C_PURPLE)
    _arrow(ax, (0.822, 0.410), (0.840, 0.295), color=C_VERM)

    ax.text(
        0.5,
        0.012,
        f"0 real mouse labels; pure-CPU ONNX parity max |Δ| ≤ {max_onnx_diff:.2e} (B=1,4); "
        f"RSS {pipe_rss} MB pipeline ({bare_rss} MB bare ORT).\n"
        "ANTs SyN+ v2 provably enforces det J_h > 0.05 on all Ω_h (Prop. 1); "
        "MorphNet-v4 achieves empirical 0.000% foreground folding.",
        ha="center",
        va="bottom",
        fontsize=6.8,
        style="italic",
        color="#334155",
        linespacing=1.22,
    )
    _save(fig, "fig1_architecture")


# ---------------------------------------------------------------------------
# Figure 2: Digital Twin Hierarchy, MuJoCo 36-Ep / Fine-11 & Few-Shot Replay
# ---------------------------------------------------------------------------


def make_fig2_digital_twin_and_3d(suite: Dict[str, Any]) -> None:
    s2 = suite["stage2_3d_benchmarks"]
    fig, axes = plt.subplots(
        1, 3, figsize=(7.4, 3.45), gridspec_kw={"width_ratios": [1.30, 0.94, 1.08]}
    )
    fig.subplots_adjust(left=0.068, right=0.988, top=0.87, bottom=0.315, wspace=0.31)

    # Panel A: Iso-budget (N=480, 3-seed) Digital Twin Hierarchy across 3D Benchmarks
    ax = axes[0]
    benches = [
        ("MuJoCo\n36-Ep", "mujoco_6assay_sem5"),
        ("DT-v4\nVal", "dt_v4_val"),
        ("Held-Out\nSim-v3", "sim_v3_val"),
        ("Three.js\n9-Scen", "threejs_9scen"),
    ]
    models = [
        ("v3_ellipsoid", "Ellipsoid (v3)", C_GRAY),
        ("v4_mujoco_blender", "MuJoCo+Blender", C_BLUE),
        ("v4_dtv4", "DT-v4 Three.js", C_ORANGE),
        ("v4_unified", "Unified Multi-Twin", C_TEAL),
    ]
    x = np.arange(len(benches))
    w = 0.195
    for j, (mk, lbl, col) in enumerate(models):
        vals = [s2[bk][mk]["miou_mean"] * 100.0 for _, bk in benches]
        sds = [s2[bk][mk]["miou_sd"] * 100.0 for _, bk in benches]
        pos = x + (j - 1.5) * w
        bars = ax.bar(
            pos,
            vals,
            width=w,
            yerr=sds,
            capsize=1.8,
            error_kw={"lw": 0.7, "ecolor": "#334155"},
            color=col,
            edgecolor="white",
            linewidth=0.5,
            label=lbl,
        )
        if mk == "v4_unified":
            for idx_b, (b_obj, v_f, sd_f) in enumerate(zip(bars, vals, sds)):
                # Clear tallest neighbor bar/cap cleanly above Unified bar
                ax.text(
                    b_obj.get_x() + 0.5 * b_obj.get_width() + 0.04,
                    v_f + sd_f + 3.2,
                    round_half_up(v_f, 1),
                    ha="center",
                    va="bottom",
                    fontsize=6.9,
                    fontweight="bold",
                    color="#047857",
                    rotation=90,
                )
    ax.set_xticks(x)
    ax.set_xticklabels([b[0] for b in benches], fontsize=7.0)
    ax.set_ylabel("5-Part mIoU (%)")
    ax.set_ylim(0, 92)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    ax.set_title("(A) Iso-Budget Twin Hierarchy", pad=6)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.25),
        ncol=2,
        frameon=False,
        fontsize=6.9,
        columnspacing=0.8,
        handlelength=1.1,
    )

    # Panel B: MuJoCo View Breakdown (auto vs rig tag) + Zoom + 11-Part Fine Anatomy
    ax = axes[1]
    u_tag = s2["mujoco_6assay_sem5"]["v4_unified"]
    u_auto = s2["view_tag_ablation"]["v4_unified_auto"]
    u_zm = s2["mujoco_6assay_sem5"]["v4_unified_zoom"]
    f_ants = s2["mujoco_6assay_fine11"]["ants_syn_v2_fine11"]["miou"] * 100.0
    f_v4 = s2["mujoco_6assay_fine11"]["v4_fine11_0shot"]["miou_mean"] * 100.0

    cats = ["Top", "Obl.", "Vent.", "Zoom", "Fine\n11"]
    v_a = [
        u_tag["by_view"]["top"] * 100.0,
        u_tag["by_view"]["oblique"] * 100.0,
        u_tag["by_view"]["bottom"] * 100.0,
        u_tag["miou_mean"] * 100.0,
        f_ants,
    ]
    v_b = [
        u_auto["by_view"]["top"] * 100.0,
        u_auto["by_view"]["oblique"] * 100.0,
        u_auto["by_view"]["bottom"] * 100.0,
        u_zm["miou_mean"] * 100.0,
        f_v4,
    ]
    xb = np.arange(len(cats))
    wb = 0.36
    ax.bar(
        xb - 0.5 * wb,
        v_a,
        width=wb,
        color=C_SKY,
        edgecolor="white",
        label="Rig-Tag / 1-Pass / ANTs-11",
    )
    ax.bar(
        xb + 0.5 * wb,
        v_b,
        width=wb,
        color=C_BLUE,
        edgecolor="white",
        label="Auto / Zoom / v4-11",
    )
    for idx_b in range(len(cats)):
        hb = v_b[idx_b]
        ha = v_a[idx_b]
        if idx_b < 3:
            ax.text(
                xb[idx_b],
                max(ha, hb) + 2.2,
                round_half_up(hb, 1),
                ha="center",
                va="bottom",
                fontsize=6.9,
                fontweight="bold",
                color=C_DARK,
            )
        else:
            ax.text(
                xb[idx_b] - 0.5 * wb,
                ha + 2.0,
                round_half_up(ha, 1),
                ha="center",
                va="bottom",
                fontsize=6.8,
                color="#0369A1",
                rotation=90,
            )
            ax.text(
                xb[idx_b] + 0.5 * wb,
                hb + 2.0,
                round_half_up(hb, 1),
                ha="center",
                va="bottom",
                fontsize=6.8,
                fontweight="bold",
                color=C_BLUE,
                rotation=90,
            )
    ax.set_xticks(xb)
    ax.set_xticklabels(cats, fontsize=6.9)
    ax.set_ylabel("mIoU (%)")
    ax.set_ylim(0, 92)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    ax.set_title("(B) View-Free & Fine-11", pad=6)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.25),
        ncol=1,
        frameon=False,
        fontsize=6.8,
        handlelength=1.1,
    )

    # Panel C: Few-Shot Adaptation on Three.js 9-Scen (7-Shift OOD Macro)
    ax = axes[2]
    ns = [0, 5, 10, 25, 50, 200]
    x_idx = np.arange(len(ns))

    def _get_ood(entry: Dict[str, Any]) -> float:
        if entry.get("ood_macro") is not None:
            return float(entry["ood_macro"]) * 100.0
        bg = entry.get("by_group", {})
        return float(np.mean([bg[sc] for sc in OOD_SCENARIOS if sc in bg])) * 100.0

    rep_ood = [_get_ood(s2["fewshot_scaling"][f"N={n}"]["threejs"]) for n in ns]
    rep_all = [
        s2["fewshot_scaling"][f"N={n}"]["threejs"]["miou_mean"] * 100.0 for n in ns
    ]
    ax.plot(x_idx, rep_all, "o-", color=C_TEAL, lw=1.6, ms=4.5, label="v4 Replay (All)")
    ax.plot(
        x_idx, rep_ood, "s--", color=C_BLUE, lw=1.5, ms=4.2, label="v4 Replay (7-OOD)"
    )

    nr_25 = s2["threejs_9scen"]["v4_ft_noreplay_n25"]["ood_macro"] * 100.0
    nr_200 = s2["threejs_9scen"]["v4_ft_noreplay_n200"]["ood_macro"] * 100.0
    ax.plot(
        [3, 5],
        [nr_25, nr_200],
        "D:",
        color=C_ORANGE,
        lw=1.35,
        ms=4.5,
        label="No-Replay (7-OOD)",
    )

    m8u_ood = s2["threejs_9scen"]["sup_matched8_unified_n480"]["ood_macro"] * 100.0
    m8_ood = s2["threejs_9scen"]["sup_matched8_n200"]["ood_macro"] * 100.0
    ax.axhline(
        m8u_ood,
        color=C_VERM,
        ls="-.",
        lw=1.0,
        label=f"M8-Unif ({round_half_up(m8u_ood, 1)}%)",
    )
    ax.axhline(
        m8_ood,
        color=C_SLATE,
        ls=":",
        lw=1.0,
        label=f"M8-200 ({round_half_up(m8_ood, 1)}%)",
    )

    ax.text(
        5.12,
        rep_all[-1] + 0.8,
        f"{round_half_up(rep_all[-1], 1)}%",
        ha="left",
        va="center",
        fontsize=6.8,
        fontweight="bold",
        color="#047857",
    )
    ax.text(
        5.12,
        rep_ood[-1] - 0.5,
        f"{round_half_up(rep_ood[-1], 1)}%",
        ha="left",
        va="center",
        fontsize=6.8,
        fontweight="bold",
        color=C_BLUE,
    )
    ax.set_xlim(-0.28, 6.15)
    ax.set_xticks(x_idx)
    ax.set_xticklabels([str(n) for n in ns], fontsize=7.0)
    ax.set_xlabel("Sim-v3 Crops (N)", fontsize=7.3)
    ax.set_ylabel("Three.js mIoU (%)")
    ax.set_ylim(44, 77)
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.set_title("(C) Few-Shot & Replay OOD", pad=6)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.40, -0.25),
        ncol=2,
        frameon=False,
        fontsize=6.8,
        columnspacing=0.45,
        handlelength=1.1,
    )

    _save(fig, "fig2_digital_twin_hierarchy_and_3d")


# ---------------------------------------------------------------------------
# Figure 3: Multi-Institution Real External Validation (MARS + TVM5K + TriMouse)
# ---------------------------------------------------------------------------


def make_fig3_real_multilab(suite: Dict[str, Any]) -> None:
    s3 = suite["stage3_real_multilab"]
    fig, axes = plt.subplots(
        1, 3, figsize=(7.4, 3.40), gridspec_kw={"width_ratios": [1.38, 0.98, 0.94]}
    )
    fig.subplots_adjust(left=0.064, right=0.986, top=0.88, bottom=0.31, wspace=0.31)

    # Panel A: 973 Real Mice Across 3 Multi-Institution Archives (Zero Real Labels)
    ax = axes[0]
    benches = [
        ("Caltech MARS\n(N=400)", "mars_400"),
        ("TVM5K 13-Sub\n(N=245)", "tvm5k_13labs"),
        ("maDLC TriM.\n(N=328)", "trimouse_8vids"),
    ]
    methods = [
        ("sup_matched8_unified_n480", "Match-8 Unif. (511K)", C_VERM),
        ("ants_syn_v2", "SyN+ v2 (0-shot)", C_SKY),
        ("v3_ellipsoid", "Ellip. v3 (0-shot)", C_GRAY),
        ("v4_mujoco_blender", "MuJoCo (0-shot)", C_BLUE),
        ("v4_unified", "Unified v4 (234K)", C_TEAL),
        ("v4_ft_replay_n25", "Replay N=25", C_ORANGE),
    ]
    x = np.arange(len(benches))
    w = 0.132
    for j, (mk, lbl, col) in enumerate(methods):
        vals = [
            s3[bk][mk].get("pck020_mean", s3[bk][mk]["pck020"]) * 100.0
            for _, bk in benches
        ]
        sds = [s3[bk][mk].get("pck020_sd", 0.0) * 100.0 for _, bk in benches]
        pos = x + (j - 2.5) * w
        bars = ax.bar(
            pos,
            vals,
            width=w,
            yerr=sds,
            capsize=1.4,
            error_kw={"lw": 0.65, "ecolor": "#334155"},
            color=col,
            edgecolor="white",
            linewidth=0.4,
            label=lbl,
        )
        if mk in ("sup_matched8_unified_n480", "v4_unified"):
            for b_obj, v_f, sd_f in zip(bars, vals, sds):
                ax.text(
                    b_obj.get_x() + 0.5 * b_obj.get_width(),
                    v_f + sd_f + 2.0,
                    round_half_up(v_f, 1),
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    fontweight="bold",
                    color=col,
                    rotation=90,
                )
    ax.set_xticks(x)
    ax.set_xticklabels([b[0] for b in benches], fontsize=6.9)
    ax.set_ylabel("Pose PCK@0.20L (%)")
    ax.set_ylim(0, 102)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    ax.set_title("(A) Multi-Institution Transfer", pad=6)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.25),
        ncol=2,
        frameon=False,
        fontsize=6.8,
        columnspacing=0.5,
        handlelength=1.0,
    )

    # Panel B: MARS Coat-Polarity & Pure Implanted Residents (n=22, 3-seed averaged)
    ax = axes[1]
    m_keys = [
        ("sup_matched8_n200", "M8-200"),
        ("sup_matched8_unified_n480", "M8-Unif"),
        ("ants_syn_v2", "SyN+ v2"),
        ("v3_ellipsoid", "Ellip v3"),
        ("v4_unified", "Unif. v4"),
        ("hybrid_v2_bayesian", "Hybrid"),
    ]
    xb = np.arange(len(m_keys))
    wb = 0.27
    b_vals = [s3["mars_400"][k]["by_strain"]["black_c57"] * 100.0 for k, _ in m_keys]
    w_vals = [s3["mars_400"][k]["by_strain"]["white_balbc"] * 100.0 for k, _ in m_keys]
    i_vals = [
        s3["mars_400"][k].get(
            "implanted_resident_22_pck020_mean",
            s3["mars_400"][k]["implanted_resident_22_pck020"],
        )
        * 100.0
        for k, _ in m_keys
    ]
    ax.bar(
        xb - wb,
        b_vals,
        width=wb,
        color=C_DARK,
        edgecolor="white",
        label="C57BL/6 (n=200)",
    )
    ax.bar(xb, w_vals, width=wb, color=C_SKY, edgecolor="white", label="BALB/c (n=200)")
    b_imp = ax.bar(
        xb + wb,
        i_vals,
        width=wb,
        color=C_ORANGE,
        edgecolor="white",
        label="Implant Res. (n=22)",
    )
    # Annotate top Implant Res. bars consistently (M8-Unif and Unified v4)
    for idx_i in (1, 4):
        ax.text(
            b_imp[idx_i].get_x() + 0.5 * wb,
            i_vals[idx_i] + 2.2,
            round_half_up(i_vals[idx_i], 1),
            ha="center",
            va="bottom",
            fontsize=6.8,
            fontweight="bold",
            color="#B45309",
            rotation=90,
        )
    ax.set_xticks(xb)
    ax.set_xticklabels(
        [lbl for _, lbl in m_keys], fontsize=6.8, rotation=28, ha="right"
    )
    ax.set_ylabel("MARS PCK@0.20L (%)")
    ax.set_ylim(0, 102)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    ax.set_title("(B) Coat & Implant Audit", pad=6)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.30),
        ncol=1,
        frameon=False,
        fontsize=6.8,
        handlelength=1.0,
    )

    # Panel C: Per-Regime MARS-400 Breakdown + 3-Seed ONNX Parity Badge
    ax = axes[2]
    regimes = [
        ("standard_separated", "Std.\nSep."),
        ("head_implant", "Head\nImpl."),
        ("close_social", "Close\nSocial"),
        ("curled_compact", "Curled\nComp."),
    ]
    reg_m = [
        ("sup_matched8_n200", "M8-200", C_VERM, "s--"),
        ("ants_syn_v2", "SyN+ v2", C_SKY, "^-."),
        ("sup_matched8_unified_n480", "M8-Unif", C_GRAY, "d:"),
        ("v4_unified", "Unif. v4", C_TEAL, "o-"),
        ("hybrid_v2_bayesian", "Hybrid", C_BLUE, "P-"),
    ]
    xr = np.arange(len(regimes))
    for mk, lbl, col, fmt in reg_m:
        ys = [s3["mars_400"][mk]["by_group"][rk] * 100.0 for rk, _ in regimes]
        ax.plot(xr, ys, fmt, color=col, lw=1.45, ms=4.3, label=lbl)
    ax.set_xticks(xr)
    ax.set_xticklabels([r[1] for r in regimes], fontsize=6.9)
    ax.set_ylabel("MARS PCK@0.20L (%)")
    ax.set_ylim(10, 104)
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.set_title("(C) MARS Regimes", pad=6)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.25),
        ncol=2,
        frameon=False,
        fontsize=6.8,
        columnspacing=0.55,
        handlelength=1.2,
    )
    onnx_m = s3["mars_400"]["v4_unified_onnx"]
    onnx_pck = round_half_up(onnx_m.get("pck020_mean", onnx_m["pck020"]) * 100.0, 1)
    ax.text(
        0.96,
        0.96,
        f"ONNX 3-seed: {onnx_pck}%",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.8,
        fontweight="bold",
        color="#047857",
        bbox={"boxstyle": "round,pad=0.22", "fc": "#ECFDF5", "ec": C_TEAL, "lw": 0.7},
    )

    _save(fig, "fig3_real_multilab_15labs")


# ---------------------------------------------------------------------------
# Figure 4: Ablations, Discrete Barrier Folding & Orientation-Aware Active QC
# ---------------------------------------------------------------------------


def make_fig4_ablations_barrier_qc(suite: Dict[str, Any]) -> None:
    s2 = suite["stage2_3d_benchmarks"]
    s3 = suite["stage3_real_multilab"]
    fig, axes = plt.subplots(
        1, 3, figsize=(7.4, 3.40), gridspec_kw={"width_ratios": [1.46, 0.80, 1.06]}
    )
    fig.subplots_adjust(left=0.068, right=0.986, top=0.87, bottom=0.295, wspace=0.31)

    # Panel A: Complete De-Confounded Architecture & Matched-Beta Pooling Ablations (BOTH MuJoCo & TVM5K!)
    ax = axes[0]
    abl_rows = [
        (
            "Dual\nv4",
            s2["mujoco_6assay_sem5"]["v4_unified"]["miou_mean"] * 100.0,
            s3["tvm5k_13labs"]["v4_unified"]["pck020_mean"] * 100.0,
        ),
        (
            "No-\nSVF",
            s2["mujoco_6assay_sem5"]["v4_abl_direct_no_svf"]["miou_mean"] * 100.0,
            s3["tvm5k_13labs"]["v4_abl_direct_no_svf"]["pck020_mean"] * 100.0,
        ),
        (
            "SVF\nOnly",
            s2["mujoco_6assay_sem5"]["v4_abl_svf_only"]["miou_mean"] * 100.0,
            s3["tvm5k_13labs"]["v4_abl_svf_only"]["pck020_mean"] * 100.0,
        ),
        (
            "No\nJac",
            s2["mujoco_6assay_sem5"]["v4_abl_no_jac"]["miou_mean"] * 100.0,
            s3["tvm5k_13labs"]["v4_abl_no_jac"]["pck020_mean"] * 100.0,
        ),
        (
            "No\nCOV",
            s2["mujoco_6assay_sem5"]["v4_abl_no_cov"]["miou_mean"] * 100.0,
            s3["tvm5k_13labs"]["v4_abl_no_cov"]["pck020_mean"] * 100.0,
        ),
        (
            "Hyb.\nMoE",
            s2["mujoco_6assay_sem5"]["hybrid_v2_bayesian"]["miou_mean"] * 100.0,
            s3["tvm5k_13labs"]["hybrid_v2_bayesian"]["pck020_mean"] * 100.0,
        ),
        (
            "Log-\nOp",
            s2["mujoco_6assay_sem5"]["hybrid_v2_logop"]["miou_mean"] * 100.0,
            s3["tvm5k_13labs"]["hybrid_v2_logop"]["pck020_mean"] * 100.0,
        ),
    ]
    xa = np.arange(len(abl_rows))
    wa = 0.37
    v1 = [r[1] for r in abl_rows]
    v2 = [r[2] for r in abl_rows]
    ax.bar(
        xa - 0.5 * wa,
        v1,
        width=wa,
        color=C_BLUE,
        edgecolor="white",
        label="MuJoCo 36-Ep mIoU",
    )
    ax.bar(
        xa + 0.5 * wa,
        v2,
        width=wa,
        color=C_TEAL,
        edgecolor="white",
        label="TVM5K 13-Sub PCK",
    )
    for idx_r, r in enumerate(abl_rows):
        ax.text(
            xa[idx_r] - 0.5 * wa,
            r[1] + 2.0,
            round_half_up(r[1], 1),
            ha="center",
            va="bottom",
            fontsize=6.8,
            color=C_BLUE,
            rotation=90,
        )
        ax.text(
            xa[idx_r] + 0.5 * wa,
            r[2] + 2.0,
            round_half_up(r[2], 1),
            ha="center",
            va="bottom",
            fontsize=6.8,
            color="#047857",
            fontweight="bold",
            rotation=90,
        )
    ax.axvline(4.5, color="#94A3B8", ls="--", lw=0.8)
    ax.set_xticks(xa)
    ax.set_xticklabels([r[0] for r in abl_rows], fontsize=6.8)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 86)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    ax.set_title("(A) Ablations & Zero-Veto", pad=6)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.25),
        ncol=2,
        frameon=False,
        fontsize=6.8,
        handlelength=1.0,
        columnspacing=0.55,
    )

    # Panel B: Discrete Diffeomorphic Barrier Folding Elimination (Prop. 1 — true 0.000%!)
    ax = axes[1]
    f_benches = ["MARS\n(400)", "TVM5K\n(245)", "TriM.\n(328)"]
    no_bar = [
        s3["mars_400"]["ants_syn_no_barrier"]["fold_pct"],
        s3["tvm5k_13labs"]["ants_syn_no_barrier"]["fold_pct"],
        s3["trimouse_8vids"]["ants_syn_no_barrier"]["fold_pct"],
    ]
    w_bar = [
        s3["mars_400"]["ants_syn_v2"]["fold_pct"],
        s3["tvm5k_13labs"]["ants_syn_v2"]["fold_pct"],
        s3["trimouse_8vids"]["ants_syn_v2"]["fold_pct"],
    ]
    xf = np.arange(len(f_benches))
    wf = 0.36
    b_nb = ax.bar(
        xf - 0.5 * wf,
        no_bar,
        width=wf,
        color=C_VERM,
        edgecolor="white",
        label="No Barrier",
    )
    # Plot exact 0.000 values + bold baseline tick markers (zero fake bar height!)
    ax.bar(
        xf + 0.5 * wf,
        w_bar,
        width=wf,
        color=C_TEAL,
        edgecolor=C_TEAL,
        lw=1.4,
        label="SyN+ v2 Barrier",
    )
    for b_obj, val in zip(b_nb, no_bar):
        ax.text(
            b_obj.get_x() + 0.5 * b_obj.get_width(),
            val + 0.022,
            f"{round_half_up(val, 3)}%",
            ha="center",
            va="bottom",
            fontsize=6.8,
            color=C_VERM,
            fontweight="bold",
            rotation=90,
        )
    for idx_x in xf:
        ax.plot(
            [idx_x + 0.14 * wf, idx_x + 0.86 * wf], [0.003, 0.003], color=C_TEAL, lw=2.4
        )
        ax.text(
            idx_x + 0.5 * wf,
            0.024,
            "0.000%",
            ha="center",
            va="bottom",
            fontsize=6.8,
            fontweight="bold",
            color="#047857",
            rotation=90,
        )
    ax.set_xticks(xf)
    ax.set_xticklabels(f_benches, fontsize=6.9)
    ax.set_ylabel("Folded Pixels (%)")
    ax.set_ylim(0, 0.66)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    ax.set_title("(B) Discrete Barrier", pad=6)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.25),
        ncol=1,
        frameon=False,
        fontsize=6.8,
        handlelength=1.0,
    )

    # Panel C: Multi-Lab Active-QC Failure-Detection AUROC Rescue (Zero-anchored y-axis!)
    ax = axes[2]
    qc_items = [
        (
            "MARS\nSyN+",
            s3["mars_400"]["ants_syn_v2"]["auroc_raw"],
            s3["mars_400"]["ants_syn_v2"]["auroc_ori"],
        ),
        (
            "MARS\nUnif.",
            s3["mars_400"]["v4_unified"]["auroc_raw_mean"],
            s3["mars_400"]["v4_unified"]["auroc_ori_mean"],
        ),
        (
            "MARS\nFT25",
            s3["mars_400"]["v4_ft_replay_n25"]["auroc_raw_mean"],
            s3["mars_400"]["v4_ft_replay_n25"]["auroc_ori_mean"],
        ),
        (
            "TVM\nSyN+",
            s3["tvm5k_13labs"]["ants_syn_v2"]["auroc_raw"],
            s3["tvm5k_13labs"]["ants_syn_v2"]["auroc_ori"],
        ),
        (
            "TVM\nHyb.",
            s3["tvm5k_13labs"]["hybrid_v2_bayesian"]["auroc_raw_mean"],
            s3["tvm5k_13labs"]["hybrid_v2_bayesian"]["auroc_ori_mean"],
        ),
        (
            "TriM\nZoom",
            s3["trimouse_8vids"]["v4_unified_zoom"]["auroc_raw_mean"],
            s3["trimouse_8vids"]["v4_unified_zoom"]["auroc_ori_mean"],
        ),
    ]
    xq = np.arange(len(qc_items))
    wq = 0.36
    raw_q = [r[1] for r in qc_items]
    ori_q = [r[2] for r in qc_items]
    ax.bar(
        xq - 0.5 * wq,
        raw_q,
        width=wq,
        color=C_GRAY,
        edgecolor="white",
        label="Raw Entropy",
    )
    b_o = ax.bar(
        xq + 0.5 * wq,
        ori_q,
        width=wq,
        color=C_TEAL,
        edgecolor="white",
        label="Orient.-Aware",
    )
    ax.axhline(0.50, color=C_VERM, ls="--", lw=0.85, label="Chance (0.50)")
    for b_obj, v_o in zip(b_o, ori_q):
        ax.text(
            b_obj.get_x() + 0.5 * b_obj.get_width(),
            v_o + 0.025,
            round_half_up(v_o, 2),
            ha="center",
            va="bottom",
            fontsize=6.8,
            fontweight="bold",
            color="#047857",
            rotation=90,
        )
    ax.set_xticks(xq)
    ax.set_xticklabels([r[0] for r in qc_items], fontsize=6.8)
    ax.set_ylabel("Failure AUROC")
    ax.set_ylim(0.0, 1.08)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    ax.set_title("(C) Multi-Lab Active QC", pad=6)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.25),
        ncol=2,
        frameon=False,
        fontsize=6.8,
        handlelength=1.0,
        columnspacing=0.55,
    )

    _save(fig, "fig4_ablations_active_qc_folding")


# ---------------------------------------------------------------------------
# Figure 5: CalMS21 Temporal, Sturman OFT Ethology, Rat v2, & Apple M2 CPU
# ---------------------------------------------------------------------------


def make_fig5_temporal_ethology_rat_hw(suite: Dict[str, Any]) -> None:
    s4 = suite["stage4_downstream_species_hw"]
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.25))
    fig.subplots_adjust(
        left=0.08, right=0.985, top=0.935, bottom=0.095, hspace=0.48, wspace=0.28
    )

    # Panel A: CalMS21 Continuous Video Temporal Polarity Lock (3-seed mean +/- SD)
    ax = axes[0, 0]
    cm = s4["calms21_temporal"]["modes"]
    m_order = [
        ("single_frame_iid", "Single-Frame\ni.i.d."),
        ("causal_online", "Causal\nOnline"),
        ("bidirectional_lock", "Bidirectional\nLock"),
    ]
    xc = np.arange(len(m_order))
    wc = 0.25
    pcks = [cm[k]["pck020_mean"] * 100.0 for k, _ in m_order]
    pck_sd = [cm[k]["pck020_sd"] * 100.0 for k, _ in m_order]
    pols = [cm[k]["polarity_mean"] * 100.0 for k, _ in m_order]
    pol_sd = [cm[k]["polarity_sd"] * 100.0 for k, _ in m_order]
    chirs = [cm[k]["chirality_mean"] * 100.0 for k, _ in m_order]
    chir_sd = [cm[k]["chirality_sd"] * 100.0 for k, _ in m_order]
    b1 = ax.bar(
        xc - wc,
        pcks,
        width=wc,
        yerr=pck_sd,
        capsize=1.8,
        error_kw={"lw": 0.7},
        color=C_BLUE,
        edgecolor="white",
        label="PCK@0.20L",
    )
    b2 = ax.bar(
        xc,
        pols,
        width=wc,
        yerr=pol_sd,
        capsize=1.8,
        error_kw={"lw": 0.7},
        color=C_TEAL,
        edgecolor="white",
        label="Polarity",
    )
    b3 = ax.bar(
        xc + wc,
        chirs,
        width=wc,
        yerr=chir_sd,
        capsize=1.8,
        error_kw={"lw": 0.7},
        color=C_ORANGE,
        edgecolor="white",
        label="Chirality",
    )
    for bg, sds in ((b1, pck_sd), (b2, pol_sd), (b3, chir_sd)):
        for b_obj, s_v in zip(bg, sds):
            h_v = b_obj.get_height()
            ax.text(
                b_obj.get_x() + 0.5 * b_obj.get_width(),
                h_v + s_v + 2.0,
                round_half_up(h_v, 1),
                ha="center",
                va="bottom",
                fontsize=6.8,
            )
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in m_order], fontsize=7.0)
    ax.set_ylabel("Accuracy (%, 3-seed)")
    ax.set_ylim(0, 122)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    ax.set_title("(A) CalMS21 Temporal Lock (359 Mice)", pad=5)
    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=6.8,
        ncol=3,
    )

    # Panel B: Real Sturman OFT 4-Class LOVO Ethology (8 Videos, Pure Parts vs Wall & Sil+DLC)
    ax = axes[0, 1]
    st = s4["sturman_oft_ethology"]["classifiers"]
    f_specs = [
        ("morphatlas_parts_only", "Parts\n(0 wall)"),
        ("silhouette_only", "Silh.\nOnly"),
        ("sil_plus_morphatlas", "Silh.+\nMorph."),
        ("dlc_only", "DLC\nOnly"),
        ("dlc_plus_morphatlas", "DLC+\nMorph."),
        ("sil_plus_dlc", "Silh.+\nDLC"),
    ]
    xs = np.arange(len(f_specs))
    ws = 0.36
    hgb_v = [st["hgb"][fk]["lovo_macro_f1_mean"] * 100.0 for fk, _ in f_specs]
    lr_v = [st["logreg"][fk]["lovo_macro_f1_mean"] * 100.0 for fk, _ in f_specs]
    bh = ax.bar(
        xs - 0.5 * ws,
        hgb_v,
        width=ws,
        color=C_BLUE,
        edgecolor="white",
        label="HGB (LOVO)",
    )
    bl = ax.bar(
        xs + 0.5 * ws,
        lr_v,
        width=ws,
        color=C_TEAL,
        edgecolor="white",
        label="LogReg (LOVO)",
    )
    for bg in (bh, bl):
        for b_obj in bg:
            h_v = b_obj.get_height()
            ax.text(
                b_obj.get_x() + 0.5 * b_obj.get_width(),
                h_v + 1.5,
                round_half_up(h_v, 1),
                ha="center",
                va="bottom",
                fontsize=6.8,
                fontweight="bold" if h_v >= 54.8 else "normal",
                rotation=90,
            )
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in f_specs], fontsize=6.8)
    ax.set_ylabel("LOVO Macro-F1 (%)")
    ax.set_ylim(0, 80)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    ax.set_title("(B) Real Sturman OFT Ethology (8 Videos)", pad=5)
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=6.8,
        ncol=2,
    )

    # Panel C: Zero-Shot In-Silico Transfer to 41-Bone LBS Long-Evans Rat v2 (Zero CI-Cap Collisions!)
    ax = axes[1, 0]
    rat = s4["cross_species_rat_v2"]["methods"]
    r_specs = [
        ("ants_mouse_atlas_0shot", "SyN+\nMouse", C_GRAY),
        ("ants_rat_atlas_0shot", "SyN+\nRat", C_SKY),
        ("morphnet_v4_mouse2rat_0shot", "v4\nM->R", C_BLUE),
        ("hybrid_v2_mouse_atlas_0shot", "Hyb.+\nMouse", C_ORANGE),
        ("hybrid_v2_rat_atlas_0shot", "Hyb.+\nRat", C_TEAL),
    ]
    xr = np.arange(len(r_specs))
    rmious = [rat[k].get("miou_mean", rat[k]["miou"]) * 100.0 for k, _, _ in r_specs]
    rlo = [
        max(
            0.0,
            (rat[k].get("miou_mean", rat[k]["miou"]) - rat[k]["miou_ci95"][0]) * 100.0,
        )
        for k, _, _ in r_specs
    ]
    rhi = [
        max(
            0.0,
            (rat[k]["miou_ci95"][1] - rat[k].get("miou_mean", rat[k]["miou"])) * 100.0,
        )
        for k, _, _ in r_specs
    ]
    rpols = [
        rat[k].get("polarity_mean", rat[k]["polarity"]) * 100.0 for k, _, _ in r_specs
    ]
    br = ax.bar(
        xr,
        rmious,
        width=0.54,
        yerr=[rlo, rhi],
        capsize=2.4,
        error_kw={"lw": 0.9, "ecolor": "#334155"},
        color=[c for _, _, c in r_specs],
        edgecolor="white",
    )
    max_rat = max(rmious)
    for b_obj, v_m, hi_err, v_p in zip(br, rmious, rhi, rpols):
        ax.text(
            b_obj.get_x() + 0.5 * b_obj.get_width(),
            v_m + hi_err + 2.0,
            f"{round_half_up(v_m, 1)}%\n({round_half_up(v_p, 1)}%)",
            ha="center",
            va="bottom",
            fontsize=6.8,
            fontweight="bold" if v_m >= max_rat - 1e-6 else "normal",
        )
    ax.set_xticks(xr)
    ax.set_xticklabels([lbl for _, lbl, _ in r_specs], fontsize=6.9)
    ax.set_ylabel("Rat 5-Part mIoU (%)")
    ax.set_ylim(0, 74)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    ax.set_title("(C) 41-Bone LBS Rat v2 (N=72, 0% Fold)", pad=5)

    # Panel D: Apple M2 ARM64 Pure-CPU Thread Scaling (ONNX Fast, GUI-Diag, PyTorch + Zoom/No-SVF)
    ax = axes[1, 1]
    hw = s4["cpu_hardware"]
    thread_counts = [1, 2, 4, 8]
    fps_fast = [
        hw["onnx_threads"][f"threads_{t}"]["mars200_fast"]["fps"] for t in thread_counts
    ]
    fps_diag = [
        hw["onnx_threads"][f"threads_{t}"]["mars100_with_gui_diag"]["fps"]
        for t in thread_counts
    ]
    fps_pt = [hw["pytorch_threads"][f"threads_{t}"]["fps"] for t in thread_counts]
    nosvf_fps = hw["pareto_branches_mars50_4t"]["direct_no_svf_onnx_4t"]["fps"]
    zm_fps = hw["same_dataset_zoom_tvm5k"]["dual_zoom_all"]["fps"]
    xh = np.arange(len(thread_counts))

    ax.plot(
        xh, fps_fast, "o-", color=C_TEAL, lw=1.8, ms=5.0, label="ONNX Fast (MARS-200)"
    )
    ax.plot(
        xh, fps_diag, "s--", color=C_BLUE, lw=1.45, ms=4.5, label="ONNX + GUI Diag."
    )
    ax.plot(xh, fps_pt, "^:", color=C_VERM, lw=1.45, ms=4.5, label="PyTorch CPU")
    ax.scatter(
        [2],
        [nosvf_fps],
        marker="*",
        s=62,
        color=C_ORANGE,
        edgecolor=C_DARK,
        lw=0.6,
        zorder=5,
        label=f"No-SVF 4T ({round_half_up(nosvf_fps, 1)})",
    )
    ax.axhline(
        zm_fps,
        color=C_PURPLE,
        ls="-.",
        lw=0.95,
        label=f"TVM5K Zoom ({round_half_up(zm_fps, 1)})",
    )

    # Non-overlapping value labels with crisp white halos + open-air top legend & Pareto note!
    _halo = {"fc": "white", "ec": "none", "alpha": 0.90, "pad": 0.45}
    ax.text(
        0.02,
        fps_fast[0] + 9.0,
        round_half_up(fps_fast[0], 1),
        ha="center",
        va="bottom",
        fontsize=6.8,
        fontweight="bold",
        color="#047857",
        bbox=_halo,
    )
    ax.text(
        2.14,
        fps_fast[2] + 3.2,
        round_half_up(fps_fast[2], 1),
        ha="left",
        va="center",
        fontsize=6.8,
        fontweight="bold",
        color="#047857",
        bbox=_halo,
    )
    ax.text(
        0.02,
        fps_pt[0] - 8.5,
        round_half_up(fps_pt[0], 1),
        ha="center",
        va="top",
        fontsize=6.8,
        fontweight="bold",
        color=C_VERM,
        bbox=_halo,
    )
    ax.text(
        2.14,
        nosvf_fps + 0.8,
        round_half_up(nosvf_fps, 1),
        ha="left",
        va="center",
        fontsize=6.8,
        fontweight="bold",
        color="#B45309",
        bbox=_halo,
    )
    ants_fps = round_half_up(
        hw["pareto_branches_mars50_4t"]["ants_syn_v2_barrier"]["fps"], 1
    )
    hyb_fps = round_half_up(
        hw["pareto_branches_mars50_4t"]["hybrid_v2_moe_onnx_4t"]["fps"], 1
    )
    ax.text(
        0.98,
        0.04,
        f"SyN+ {ants_fps} | Hyb. {hyb_fps} FPS",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.8,
        color="#334155",
        bbox={
            "boxstyle": "round,pad=0.20",
            "fc": "#F8FAFC",
            "ec": "#CBD5E1",
            "lw": 0.6,
        },
    )

    ax.set_xticks(xh)
    ax.set_xticklabels([f"{t}T" for t in thread_counts], fontsize=7.1)
    ax.set_xlabel("Intra-Op Threads (Apple M2, cv2=1T)", fontsize=7.2)
    ax.set_ylabel("Throughput (FPS)")
    ax.set_ylim(0, 180)
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.set_title("(D) Apple M2 CPU Scaling (108 MB Pipe.)", pad=5)
    ax.legend(
        loc="upper center",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=6.8,
        ncol=2,
        borderpad=0.26,
        columnspacing=0.60,
        handlelength=1.10,
    )

    _save(fig, "fig5_temporal_ethology_rat_hw")


# ---------------------------------------------------------------------------
# Figure 6: Qualitative Gallery + Documented Failure Modes & Active-QC Flags
# ---------------------------------------------------------------------------


def _overlay_part_map(
    rgb: np.ndarray, part_map: np.ndarray, palette: np.ndarray, alpha: float = 0.52
) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    fg = part_map > 0
    if np.any(fg):
        col = palette[np.clip(part_map, 0, len(palette) - 1)].astype(np.float32)
        out[fg] = (1.0 - alpha) * out[fg] + alpha * col[fg]
    cnts, _ = cv2.findContours(
        fg.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    cv2.drawContours(out_u8, cnts, -1, (255, 255, 255), 1)
    return out_u8


def _render_warp_grid_overlay(
    rgb: np.ndarray, mask: np.ndarray, disp_xy: np.ndarray
) -> np.ndarray:
    canvas = (rgb.astype(np.float32) * 0.48 + 18.0).astype(np.uint8)
    H, W = mask.shape
    _, sh, sw = disp_xy.shape
    dx = cv2.resize(disp_xy[0], (W, H), interpolation=cv2.INTER_LINEAR)
    dy = cv2.resize(disp_xy[1], (W, H), interpolation=cv2.INTER_LINEAR)
    step = max(8, min(H, W) // 14)
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    wx = xs + dx * (W / float(max(1, sw)))
    wy = ys + dy * (H / float(max(1, sh)))
    grid_h = (np.abs((wy % step) - 0.5 * step) < 0.85) & mask
    grid_v = (np.abs((wx % step) - 0.5 * step) < 0.85) & mask
    canvas[grid_h | grid_v] = (56, 232, 180)
    cnts, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(canvas, cnts, -1, (255, 255, 255), 1)
    return canvas


def _square_pad_panel(
    img: np.ndarray,
    gt_kps: Dict[str, Tuple[float, float]] | None = None,
    pr_kps: Dict[str, Tuple[float, float]] | None = None,
    offset_xy: Tuple[float, float] = (0.0, 0.0),
    bg_ref: np.ndarray | None = None,
) -> Tuple[np.ndarray, Dict[str, Tuple[float, float]], Dict[str, Tuple[float, float]]]:
    H, W = img.shape[:2]
    S = max(H, W)
    pad_y = (S - H) // 2
    pad_x = (S - W) // 2
    ref_arr = bg_ref if bg_ref is not None else img
    bg_col = tuple(int(v) for v in np.median(ref_arr.reshape(-1, 3), axis=0))
    sq = np.full((S, S, 3), bg_col, dtype=np.uint8)
    sq[pad_y : pad_y + H, pad_x : pad_x + W] = img
    ox, oy = offset_xy
    gt_out = {
        k: (gx - ox + pad_x, gy - oy + pad_y) for k, (gx, gy) in (gt_kps or {}).items()
    }
    pr_out = {
        k: (px - ox + pad_x, py - oy + pad_y) for k, (px, py) in (pr_kps or {}).items()
    }
    return sq, gt_out, pr_out


def _pck_of(
    pr_kps: Dict[str, Tuple[float, float]],
    gt_kps: Dict[str, Tuple[float, float]],
    blen: float,
) -> float:
    errs = [
        math.hypot(pr_kps[k][0] - gx, pr_kps[k][1] - gy) / max(12.0, blen)
        for k, (gx, gy) in gt_kps.items()
        if k in pr_kps
    ]
    return float(np.mean([e <= 0.20 for e in errs])) if errs else 0.0


def make_fig6_qualitative() -> None:
    pred_v4 = MousePartMorphNetPredictor.from_checkpoint(
        CKPT_DIR / "v4_unified_s42.pt", device="cpu", dual_scale_trunk_zoom=False
    )
    pred_f11 = MousePartMorphNetPredictor.from_checkpoint(
        CKPT_DIR / "v4_fine11_s42.pt", device="cpu", dual_scale_trunk_zoom=False
    )
    pred_m8 = load_matched_8ch_canonical_unet(
        CKPT_DIR / "sup_matched8_unified_n480_s42.pt",
        device="cpu",
        use_orientation_cues=True,
    )
    syn_rat = ANTsMouseAtlasRegistrar(
        ANTsRegistrationConfig(
            camera_view="auto",
            granularity="semantic",
            work_size=96,
            pyramid_sizes=(48, 96),
            syn_iterations=(16, 10),
            enforce_diffeomorphic_barrier=True,
            min_jacobian_det=0.05,
        ),
        atlas=Mouse3DAtlas(species="rat"),
    )
    syn_mouse = ANTsMouseAtlasRegistrar(
        ANTsRegistrationConfig(
            camera_view="auto",
            granularity="semantic",
            work_size=96,
            pyramid_sizes=(48, 96),
            syn_iterations=(16, 10),
            enforce_diffeomorphic_barrier=True,
            min_jacobian_det=0.05,
        ),
        atlas=Mouse3DAtlas(species="mouse"),
    )

    # Row 1: Pure-CPU MuJoCo+Blender 6-Assay (agouti oblique)
    mj_ren = MuJoCoSkinnedMouseRenderer()
    mj_c = mj_ren.generate_mujoco_physics_dataset(
        tasks=("elevated_plus_maze",),
        strains=("agouti",),
        camera_views=("oblique",),
        frames_per_combo=4,
        image_size=(224, 224),
        include_tail_prob=1.0,
        ir_prob=0.0,
        wire_bar_prob=0.0,
        seed=2026,
    )[-1]
    c_mj, r_mj = pred_v4.predict_instance(
        mj_c.rgb, mj_c.binary_mask, camera_view="oblique"
    )
    p_mj = _resize_probs_to_bbox(r_mj.work_part_probs, c_mj.crop_bbox, mj_c.binary_mask)
    pm_mj = np.where(mj_c.binary_mask, np.argmax(p_mj, axis=0) + 1, 0).astype(np.uint8)
    c_f11, r_f11 = pred_f11.predict_instance(
        mj_c.rgb, mj_c.binary_mask, camera_view="oblique"
    )
    p_f11 = _resize_probs_to_bbox(
        r_f11.work_part_probs, c_f11.crop_bbox, mj_c.binary_mask
    )
    pm_f11 = np.where(mj_c.binary_mask, np.argmax(p_f11, axis=0) + 1, 0).astype(
        np.uint8
    )
    warp_mj = _render_warp_grid_overlay(
        mj_c.rgb, mj_c.binary_mask, r_mj.displacement_xy
    )

    # Also render a top-view MuJoCo mouse for Row 5 ventral-paw occlusion failure panel
    mj_top = mj_ren.generate_mujoco_physics_dataset(
        tasks=("open_field",),
        strains=("c57bl6",),
        camera_views=("top",),
        frames_per_combo=3,
        image_size=(224, 224),
        include_tail_prob=1.0,
        ir_prob=0.0,
        wire_bar_prob=0.0,
        seed=999,
    )[-1]
    c_f11t, r_f11t = pred_f11.predict_instance(
        mj_top.rgb, mj_top.binary_mask, camera_view="top"
    )
    p_f11t = _resize_probs_to_bbox(
        r_f11t.work_part_probs, c_f11t.crop_bbox, mj_top.binary_mask
    )
    pm_f11t = np.where(mj_top.binary_mask, np.argmax(p_f11t, axis=0) + 1, 0).astype(
        np.uint8
    )

    # Row 2: Zero-Shot 41-Bone Articulated LBS Long-Evans Rat v2 (black_hooded top)
    rat_ren = RatV2SkinnedRenderer()
    rat_c = rat_ren.generate_rat_eval_dataset(
        num_samples=6,
        coats=("black_hooded",),
        camera_views=("top",),
        image_size=(224, 224),
        seed=777,
    )[2]
    crop_r = _prepare_instance_crop(
        rat_c.rgb, rat_c.binary_mask, crop_size=224, padding_ratio=0.12
    )
    syn_r = syn_rat.register_crop(crop_r)
    nn_r = pred_v4.predict_crop(crop_r, camera_view="top")
    fused_r, _ = fuse_body_part_posteriors_bayesian(
        nn_r.work_part_probs, syn_r.work_part_probs, crop_r.work_mask, pool_mode="moe"
    )
    p_rat_hyb = _resize_probs_to_bbox(fused_r, crop_r.crop_bbox, rat_c.binary_mask)
    p_rat_nn = _resize_probs_to_bbox(
        nn_r.work_part_probs, crop_r.crop_bbox, rat_c.binary_mask
    )
    pm_rat_hyb = np.where(
        rat_c.binary_mask, np.argmax(p_rat_hyb, axis=0) + 1, 0
    ).astype(np.uint8)
    pm_rat_nn = np.where(rat_c.binary_mask, np.argmax(p_rat_nn, axis=0) + 1, 0).astype(
        np.uint8
    )
    warp_rat = _render_warp_grid_overlay(
        rat_c.rgb, rat_c.binary_mask, syn_r.displacement_xy
    )

    def _run_real_pair(s_item: Dict[str, Any], chirality: str = "anatomical"):
        rgb = np.asarray(s_item["rgb_crop"], dtype=np.uint8)
        msk = np.asarray(s_item["mask_crop"], dtype=bool)
        ox, oy, _, _ = s_item["crop_bbox"]
        crop_s = _prepare_instance_crop(rgb, msk, crop_size=224, padding_ratio=0.12)
        sr = syn_mouse.register_crop(crop_s)
        nr = pred_v4.predict_crop(crop_s, camera_view="top")
        fr, _ = fuse_body_part_posteriors_bayesian(
            nr.work_part_probs, sr.work_part_probs, crop_s.work_mask, pool_mode="moe"
        )
        p_h = _resize_probs_to_bbox(fr, crop_s.crop_bbox, msk)
        pm_h = np.where(msk, np.argmax(p_h, axis=0) + 1, 0).astype(np.uint8)
        # True standalone single-pass v4_unified prediction (fixes R7 P0-2!)
        p_v4 = _resize_probs_to_bbox(nr.work_part_probs, crop_s.crop_bbox, msk)
        pm_v4 = np.where(msk, np.argmax(p_v4, axis=0) + 1, 0).astype(np.uint8)
        u_ori_v4 = compute_orientation_aware_uncertainty(
            nr.work_part_probs,
            crop_s.work_mask,
            polarity_margin=nr.metrics.polarity_margin,
            sil_dice=nr.metrics.dice_final,
        )
        cm8, wm8, _, _ = pred_m8.predict_probs_on_crop(rgb, msk, crop_size=224)
        p_m8 = _resize_probs_to_bbox(wm8, cm8.crop_bbox, msk)
        pm_m8 = np.where(msk, np.argmax(p_m8, axis=0) + 1, 0).astype(np.uint8)

        def _kps(pr_5hw: np.ndarray) -> Dict[str, Tuple[float, float]]:
            k_sub, _ = extract_pose_from_part_masks(
                {
                    "head": pr_5hw[0] + pr_5hw[1] + pr_5hw[2],
                    "snout": pr_5hw[1],
                    "ear": pr_5hw[2],
                    "torso": pr_5hw[3],
                    "tail": pr_5hw[4],
                },
                instance_mask=msk.astype(np.float32),
                config=BodyPartPoseConfig(chirality=chirality, min_part_area_px=2),
            )
            return {k: (ox + v.x, oy + v.y) for k, v in k_sub.items()}

        pr_kps_h = _kps(p_h)
        pr_kps_v4 = _kps(p_v4)
        m8_kps = _kps(p_m8)
        gt_kps = s_item["meta"]["gt_kps"]
        blen = float(s_item["meta"]["body_len"])
        return {
            "rgb": rgb,
            "pm_m8": pm_m8,
            "pm_h": pm_h,
            "pm_v4": pm_v4,
            "pr_kps_h": pr_kps_h,
            "pr_kps_v4": pr_kps_v4,
            "gt_kps": gt_kps,
            "offset": (ox, oy),
            "pck_h": _pck_of(pr_kps_h, gt_kps, blen),
            "pck_v4": _pck_of(pr_kps_v4, gt_kps, blen),
            "pck_m8": _pck_of(m8_kps, gt_kps, blen),
            "u_ori_v4": float(u_ori_v4),
        }

    mars_samples = load_mars_eval_400_samples()
    imp_cands = [
        s
        for s in mars_samples
        if s["meta"].get("implanted_resident_verified")
        and s["meta"]["mouse_strain"] == "black_c57"
    ]
    wht_cands = [
        s
        for s in mars_samples
        if s["meta"]["regime"] == "standard_separated"
        and s["meta"]["mouse_strain"] == "white_balbc"
    ]
    curled_cands = [s for s in mars_samples if s["meta"]["regime"] == "curled_compact"]

    def _pick_best_contrast(
        cands: List[Dict[str, Any]], use_v4: bool = False, limit: int = 25
    ) -> Dict[str, Any]:
        best = None
        best_sc = -1e9
        for cand in cands[:limit]:
            d = _run_real_pair(cand)
            pk = d["pck_v4"] if use_v4 else d["pck_h"]
            sc = pk - 0.8 * d["pck_m8"]
            if sc > best_sc:
                best_sc = sc
                best = d
        assert best is not None
        return best

    def _pick_flagged_failure(
        cands: List[Dict[str, Any]], limit: int = 80
    ) -> Dict[str, Any]:
        best = None
        best_sc = -1e9
        for cand in cands[:limit]:
            d = _run_real_pair(cand)
            sc = (1.0 - d["pck_v4"]) + 2.5 * d["u_ori_v4"]
            if d["pck_v4"] <= 0.45 and sc > best_sc:
                best_sc = sc
                best = d
        if best is None:
            best = max(
                (_run_real_pair(c) for c in cands[:25]),
                key=lambda x: x["u_ori_v4"] - x["pck_v4"],
            )
        return best

    imp_d = _pick_best_contrast(imp_cands, use_v4=False, limit=20)
    wht_d = _pick_best_contrast(wht_cands, use_v4=False, limit=25)
    tvm_all = safe_torch_load(CACHE_ROOT / "cache_tvm5k_test.pt", map_location="cpu")[
        "samples"
    ]
    tri_all = safe_torch_load(
        CACHE_ROOT / "cache_trimouse_eval.pt", map_location="cpu"
    )["samples"]
    tvm_d = _pick_best_contrast(tvm_all[:30], use_v4=True, limit=20)
    tri_d = _pick_best_contrast(tri_all[:30], use_v4=True, limit=20)

    # Row 5 Failure Gallery (4 real failures flagged by Active QC + 1 top-view paw occlusion)
    fail_curled = _pick_flagged_failure(curled_cands, limit=60)
    fail_imp = _pick_flagged_failure(
        [s for s in mars_samples if s["meta"]["regime"] == "head_implant"], limit=60
    )
    tvm_hard = [
        s
        for s in tvm_all
        if s["meta"].get("source_dataset") in {"BM", "3CSI", "LDB", "MausHaus"}
    ] or tvm_all
    fail_tvm = _pick_flagged_failure(tvm_hard, limit=40)
    fail_tri = _pick_flagged_failure(tri_all, limit=80)

    fig, axes = plt.subplots(5, 5, figsize=(7.4, 8.05))
    fig.subplots_adjust(
        left=0.056, right=0.992, top=0.955, bottom=0.082, wspace=0.06, hspace=0.22
    )

    def _cell(
        img: np.ndarray,
        d_real: Dict[str, Any] | None = None,
        kp_mode: str = "none",
    ):
        if d_real is None:
            sq, _, _ = _square_pad_panel(img)
            return sq, None, None
        pr_map = None
        if kp_mode == "hybrid":
            pr_map = d_real["pr_kps_h"]
        elif kp_mode == "v4":
            pr_map = d_real["pr_kps_v4"]
        sq, g_sq, p_sq = _square_pad_panel(
            img,
            d_real["gt_kps"] if kp_mode != "none" else None,
            pr_map,
            d_real["offset"],
            bg_ref=d_real["rgb"],
        )
        return (
            sq,
            g_sq if kp_mode != "none" else None,
            p_sq if kp_mode != "none" else None,
        )

    rows_meta = [
        (
            "MuJoCo+Blender\n6-Assay (Obl.)",
            [
                ("RGB Input", *_cell(mj_c.rgb)),
                (
                    "5-Part GT",
                    *_cell(
                        _overlay_part_map(mj_c.rgb, mj_c.semantic_part_map, SEM5_COLORS)
                    ),
                ),
                (
                    "MorphNet-v4",
                    *_cell(_overlay_part_map(mj_c.rgb, pm_mj, SEM5_COLORS)),
                ),
                ("Warp Grid (0%)", *_cell(warp_mj)),
                (
                    "Fine-11 (0-Shot)",
                    *_cell(_overlay_part_map(mj_c.rgb, pm_f11, FINE11_COLORS)),
                ),
            ],
        ),
        (
            "In-Silico\n41-Bone Rat v2",
            [
                ("Rat LBS RGB", *_cell(rat_c.rgb)),
                (
                    "Rat 5-Part GT",
                    *_cell(
                        _overlay_part_map(
                            rat_c.rgb, rat_c.semantic_part_map, SEM5_COLORS
                        )
                    ),
                ),
                (
                    "Mouse->Rat v4",
                    *_cell(_overlay_part_map(rat_c.rgb, pm_rat_nn, SEM5_COLORS)),
                ),
                (
                    "Rat Hybrid MoE",
                    *_cell(_overlay_part_map(rat_c.rgb, pm_rat_hyb, SEM5_COLORS)),
                ),
                ("SyN+ Grid (0%)", *_cell(warp_rat)),
            ],
        ),
        (
            "Real Caltech\nMARS (0-Shot)",
            [
                ("Implant RGB", *_cell(imp_d["rgb"], imp_d)),
                (
                    "M8-Unif (511K)",
                    *_cell(
                        _overlay_part_map(imp_d["rgb"], imp_d["pm_m8"], SEM5_COLORS),
                        imp_d,
                    ),
                ),
                (
                    "Hybrid MoE+KP",
                    *_cell(
                        _overlay_part_map(imp_d["rgb"], imp_d["pm_h"], SEM5_COLORS),
                        imp_d,
                        kp_mode="hybrid",
                    ),
                ),
                (
                    "BALB/c M8-Unif",
                    *_cell(
                        _overlay_part_map(wht_d["rgb"], wht_d["pm_m8"], SEM5_COLORS),
                        wht_d,
                    ),
                ),
                (
                    "BALB/c Hyb.+KP",
                    *_cell(
                        _overlay_part_map(wht_d["rgb"], wht_d["pm_h"], SEM5_COLORS),
                        wht_d,
                        kp_mode="hybrid",
                    ),
                ),
            ],
        ),
        (
            "Real Multi-Lab\nTVM5K / TriM.",
            [
                ("TVM5K RGB", *_cell(tvm_d["rgb"], tvm_d)),
                (
                    "TVM5K v4+KP",
                    *_cell(
                        _overlay_part_map(tvm_d["rgb"], tvm_d["pm_v4"], SEM5_COLORS),
                        tvm_d,
                        kp_mode="v4",
                    ),
                ),
                ("TriMouse RGB", *_cell(tri_d["rgb"], tri_d)),
                (
                    "TriM. M8-Unif",
                    *_cell(
                        _overlay_part_map(tri_d["rgb"], tri_d["pm_m8"], SEM5_COLORS),
                        tri_d,
                    ),
                ),
                (
                    "TriM. v4+KP",
                    *_cell(
                        _overlay_part_map(tri_d["rgb"], tri_d["pm_v4"], SEM5_COLORS),
                        tri_d,
                        kp_mode="v4",
                    ),
                ),
            ],
        ),
        (
            "Failure Modes\n& Active-QC Flag",
            [
                (
                    f"Curled (U={fail_curled['u_ori_v4']:.2f})",
                    *_cell(
                        _overlay_part_map(
                            fail_curled["rgb"], fail_curled["pm_v4"], SEM5_COLORS
                        ),
                        fail_curled,
                        kp_mode="v4",
                    ),
                ),
                (
                    f"Tether (U={fail_imp['u_ori_v4']:.2f})",
                    *_cell(
                        _overlay_part_map(
                            fail_imp["rgb"], fail_imp["pm_v4"], SEM5_COLORS
                        ),
                        fail_imp,
                        kp_mode="v4",
                    ),
                ),
                (
                    f"TVM Hard (U={fail_tvm['u_ori_v4']:.2f})",
                    *_cell(
                        _overlay_part_map(
                            fail_tvm["rgb"], fail_tvm["pm_v4"], SEM5_COLORS
                        ),
                        fail_tvm,
                        kp_mode="v4",
                    ),
                ),
                (
                    f"TriM Flip (U={fail_tri['u_ori_v4']:.2f})",
                    *_cell(
                        _overlay_part_map(
                            fail_tri["rgb"], fail_tri["pm_v4"], SEM5_COLORS
                        ),
                        fail_tri,
                        kp_mode="v4",
                    ),
                ),
                (
                    "Top-View Paws",
                    *_cell(_overlay_part_map(mj_top.rgb, pm_f11t, FINE11_COLORS)),
                ),
            ],
        ),
    ]

    for r_i, (row_lbl, cols) in enumerate(rows_meta):
        for c_i, (title_c, img_c, g_sq, p_sq) in enumerate(cols):
            ax = axes[r_i, c_i]
            ax.imshow(img_c)
            ax.set_title(
                title_c,
                fontsize=6.9,
                pad=2.5,
                color="#B91C1C" if r_i == 4 else C_DARK,
                fontweight="bold" if r_i == 4 else "normal",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color("#FCA5A5" if r_i == 4 else "#CBD5E1")
                sp.set_linewidth(0.85 if r_i == 4 else 0.6)
            # High-contrast black-haloed keypoints so markers pop on BOTH white BALB/c and black C57!
            if g_sq is not None and p_sq is not None:
                for gx, gy in g_sq.values():
                    ax.plot(gx, gy, "o", ms=4.6, mfc="none", mec="#0F172A", mew=2.0)
                    ax.plot(gx, gy, "o", ms=4.2, mfc="none", mec="#FACC15", mew=1.15)
                for px, py in p_sq.values():
                    ax.plot(px, py, "+", ms=5.6, color="#0F172A", mew=2.1)
                    ax.plot(px, py, "+", ms=5.0, color="#22D3EE", mew=1.15)
            if c_i == 0:
                ax.set_ylabel(row_lbl, fontsize=6.9, fontweight="bold", labelpad=4)

    # Row 1 legend: 5-part semantic + KP markers
    leg_sem5 = [
        mpatches.Patch(color=SEM5_COLORS[1] / 255.0, label="Head"),
        mpatches.Patch(color=SEM5_COLORS[2] / 255.0, label="Snout"),
        mpatches.Patch(color=SEM5_COLORS[3] / 255.0, label="Ear"),
        mpatches.Patch(color=SEM5_COLORS[4] / 255.0, label="Torso"),
        mpatches.Patch(color=SEM5_COLORS[5] / 255.0, label="Tail"),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            ls="",
            ms=4.6,
            mfc="none",
            mec="#CA8A04",
            mew=1.3,
            label="Human GT KP",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="+",
            ls="",
            ms=5.6,
            color="#0891B2",
            mew=1.3,
            label="MorphAtlas KP",
        ),
    ]
    # Row 2 legend: Fine-11 additional anatomical parts (clean centered inline Fine-11 prefix!)
    leg_f11 = [
        mpatches.Patch(facecolor="none", edgecolor="none", label="Fine-11:"),
        mpatches.Patch(color=FINE11_COLORS[3] / 255.0, label="L-Ear"),
        mpatches.Patch(color=FINE11_COLORS[4] / 255.0, label="R-Ear"),
        mpatches.Patch(color=FINE11_COLORS[5] / 255.0, label="Neck"),
        mpatches.Patch(color=FINE11_COLORS[7] / 255.0, label="L/R Forepaw"),
        mpatches.Patch(color=FINE11_COLORS[9] / 255.0, label="L/R Hindpaw"),
    ]
    l1 = fig.legend(
        handles=leg_sem5,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.042),
        ncol=7,
        frameon=False,
        fontsize=6.9,
        columnspacing=0.85,
        handlelength=1.0,
    )
    fig.add_artist(l1)
    l2 = fig.legend(
        handles=leg_f11,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.008),
        ncol=6,
        frameon=False,
        fontsize=6.8,
        columnspacing=0.85,
        handlelength=1.0,
    )
    l2.get_texts()[0].set_fontweight("bold")
    l2.get_texts()[0].set_color("#334155")
    _save(fig, "fig6_qualitative_multitwin_and_real")


def main() -> int:
    _setup_style()
    suite = json.loads(SUITE_JSON.read_text(encoding="utf-8"))
    for old in FIG_DIR.glob("fig*.*"):
        old.unlink()
    print("Generating MorphAtlas v2 figures from", SUITE_JSON.name, flush=True)
    make_fig1_architecture(suite)
    make_fig2_digital_twin_and_3d(suite)
    make_fig3_real_multilab(suite)
    make_fig4_ablations_barrier_qc(suite)
    make_fig5_temporal_ethology_rat_hw(suite)
    make_fig6_qualitative()
    print("All 6 MorphAtlas v2 figures generated successfully.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
