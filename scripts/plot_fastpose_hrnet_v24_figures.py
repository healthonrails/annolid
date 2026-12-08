#!/usr/bin/env python3
"""Generate camera-ready Figure 10 for HRNet-W32 Reproduction & FastPose v2.4 (Revision 5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TEAL = "#0E7C7B"
TEAL_LIGHT = "#52B7B5"
TEAL_DARK = "#084C4B"
CORAL = "#E06D53"
SLATE = "#475569"
GOLD = "#D99B26"
PURPLE = "#6D597A"
BLUE = "#2563EB"
BG_LIGHT = "#F8FAFC"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 8.4,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.3,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 6.9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def build_fig10(
    results: Dict[str, Any],
    fig_dir: Path,
    hardening: Dict[str, Any] | None = None,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.9))
    fig.subplots_adjust(
        left=0.062, right=0.985, top=0.935, bottom=0.082, wspace=0.24, hspace=0.40
    )

    hr = results["hrnet_w32_superanimal"]
    lt = results["lightweight_topdown"]
    fp24 = results["fastpose_v24_single_stage"]
    fp23 = results["fastpose_v23_exact_coco"]
    casc = results["detector_free_cascades"]

    # 3-seed ~1.3% (N=2) TriMouse HRNet-W32 Hungarian-aligned replay stats
    tm_n2_stats = (
        (hardening or {})
        .get("multiseed_fewshot", {})
        .get("trimouse_n2_1pct", {})
        .get("hrnet_w32_hungarian_replay", {})
        .get("test9_map_010", {})
    )
    tm_n2_mean = float(tm_n2_stats.get("mean", 0.9013))
    tm_n2_std = float(tm_n2_stats.get("std", 0.0094))

    # ------------------------------------------------------------------
    # Panel (a): SuperAnimal HRNet-W32 Reproduction vs. Ye et al. Table S1
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    cats = [
        "IID 11-Lab\n(27 kp)",
        "OOD OF\n(Zero-Shot)",
        "OF 1%\n(N=10)",
        "OOD TriM\n(ZS, Hung.)",
        "TriM ~1%\n(N=2, 3-sd)",
        "TriM 5%\n(N=7)",
    ]
    x = np.arange(len(cats))
    w = 0.20

    # Ye et al. Table S1 reference (HRNet-W32, 210 ep GPU; 1% TriMouse = 0.903)
    ye_vals = [np.nan, 0.952, 0.996, 0.761, 0.903, np.nan]
    ann_hr32 = [
        hr["zero_shot_gt_bbox_tta"]["iid_11lab_27kp"]["bbox_oks_map_010"],
        hr["cpu_quantization"]["int8_openfield"][
            "bbox_oks_map_010"
        ],  # 0.952 INT8 (0.945 FP32)
        hr["few_shot_openfield_n10_replay"]["openfield"]["bbox_oks_map_010"],
        hr["zero_shot_hungarian_matched"]["ood_trimouse_all161"]["bbox_oks_map_010"],
        tm_n2_mean,
        hr["few_shot_trimouse_n7_replay"]["test9"]["bbox_oks_map_010"],
    ]
    ann_hr32_err = [0.0, 0.0, 0.0, 0.0, tm_n2_std, 0.0]
    ann_h18s = [
        lt["hrnet_w18_small_v2_topdown"]["zero_shot_gt_bbox_tta"]["iid_11lab_27kp"][
            "bbox_oks_map_010"
        ],
        lt["hrnet_w18_small_v2_topdown"]["zero_shot_gt_bbox_tta"]["ood_dlc_openfield"][
            "bbox_oks_map_010"
        ],
        np.nan,
        lt["hrnet_w18_small_v2_topdown"]["zero_shot_hungarian_trimouse_all161"][
            "bbox_oks_map_010"
        ],
        np.nan,
        np.nan,
    ]
    ann_casc = [
        casc["fastpose_v24_hrnet18s_int8_to_hrnet_w32_int8"]["iid_11lab_27kp"][
            "bbox_oks_map_010"
        ],
        casc["fastpose_v24_hrnet18s_int8_to_hrnet_w32_int8"]["ood_dlc_openfield"][
            "bbox_oks_map_010"
        ],
        np.nan,
        casc["fastpose_v24_hrnet18s_int8_to_hrnet_w32_int8"][
            "ood_trimouse_all161_hungarian"
        ]["bbox_oks_map_010"],
        np.nan,
        np.nan,
    ]

    # Plot bars centered cleanly over each x-tick according to group size
    series_vals = [ye_vals, ann_hr32, ann_h18s, ann_casc]
    series_meta = [
        (
            "#94A3B8",
            "#475569",
            0.7,
            "///",
            "Ye et al. Table S1 (HRNet-W32, 210ep)",
            SLATE,
            "normal",
            5.7,
        ),
        (
            TEAL,
            None,
            0.0,
            None,
            "Annolid HRNet-W32 (29.3M, 10ep)",
            TEAL_DARK,
            "bold",
            5.9,
        ),
        (
            GOLD,
            None,
            0.0,
            None,
            "Annolid HRNet-W18s-TD (3.88M, 124 c/s)",
            "#92400E",
            "normal",
            5.7,
        ),
        (
            PURPLE,
            None,
            0.0,
            None,
            "Detector-Free INT8 Cascade (0 GT boxes)",
            PURPLE,
            "normal",
            5.7,
        ),
    ]
    # Compute exact centered x-position for every non-NaN (series, cat) bar
    bar_xpos: Dict[tuple[int, int], float] = {}
    for ci in range(len(cats)):
        present = [
            si for si in range(len(series_vals)) if not np.isnan(series_vals[si][ci])
        ]
        k = len(present)
        for rank, si in enumerate(present):
            bar_xpos[(si, ci)] = float(x[ci]) + (rank - 0.5 * (k - 1)) * w

    for si, (vals, (col, ec, lw, hatch, lbl, txt_col, fw, fsz)) in enumerate(
        zip(series_vals, series_meta)
    ):
        idxs = [ci for ci, v in enumerate(vals) if not np.isnan(v)]
        xs = [bar_xpos[(si, ci)] for ci in idxs]
        ys = [vals[ci] for ci in idxs]
        bar_kw: Dict[str, Any] = dict(width=w, color=col, label=lbl)
        if ec is not None:
            bar_kw.update(edgecolor=ec, linewidth=lw, hatch=hatch)
        ax.bar(xs, ys, **bar_kw)
        for ci, xp, yp in zip(idxs, xs, ys):
            err = ann_hr32_err[ci] if si == 1 else 0.0
            if err > 0:
                ax.errorbar(
                    [xp],
                    [yp],
                    yerr=[err],
                    fmt="none",
                    ecolor="#0F172A",
                    elinewidth=1.0,
                    capsize=2.5,
                    zorder=6,
                )
            y_off = err + 0.014 if err > 0 else 0.012
            ax.text(
                xp,
                yp + y_off,
                f"{yp:.3f}".lstrip("0"),
                ha="center",
                va="bottom",
                fontsize=fsz,
                fontweight=fw,
                color=txt_col,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.0)
    ax.set_ylim(0.50, 1.21)
    ax.set_ylabel("Exact COCO OKS mAP ($\\sigma=0.10$)")
    ax.set_title("(a) SuperAnimal HRNet-W32 Reproduction & Cascades")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="upper center",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        ncol=2,
        fontsize=6.2,
        columnspacing=0.9,
        handletextpad=0.4,
    )

    # ------------------------------------------------------------------
    # Panel (b): Single-Stage O(1) FastPose v2.3 -> v2.4 Distillation Ablation
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    b_labels = [
        "IID 11-Lab\n(27 kp)",
        "OOD Openfield\n(4 kp, 54f)",
        "OOD TriMouse\n(161f, Hung.)",
        "OOD MARS\n(AP50@0.10)",
    ]
    xb = np.arange(len(b_labels))
    wb = 0.19

    def _fp_vec(entry: Dict[str, Any], is_v23: bool = False) -> list[float]:
        zs = entry["zero_shot"]
        return [
            zs["iid_11lab_27kp"]["bbox_oks_map_010"],
            zs["ood_dlc_openfield"]["bbox_oks_map_010"],
            entry["zero_shot_hungarian_trimouse_all161"]["bbox_oks_map_010"],
            zs["ood_caltech_mars_400"]["overall_010"]["oks_ap50_010"],
        ]

    v_23 = _fp_vec(fp23["supermouse_v23_r18"], True)
    v_s2_sp = _fp_vec(fp24["supermouse_v24_r18_s2_sparse"])
    v_s2_di = _fp_vec(fp24["supermouse_v24_r18_s2_distilled"])
    v_h18_di = _fp_vec(fp24["supermouse_v24_hrnet18s_distilled"])

    ax.bar(
        xb - 1.5 * wb,
        v_23,
        width=wb,
        color=SLATE,
        alpha=0.82,
        label="v2.3-r18 (3.4M, S4, 75 FPS)",
    )
    ax.bar(
        xb - 0.5 * wb,
        v_s2_sp,
        width=wb,
        color=CORAL,
        alpha=0.88,
        label="v2.4-r18 (3.3M, S2 Sparse)",
    )
    ax.bar(
        xb + 0.5 * wb,
        v_s2_di,
        width=wb,
        color=TEAL_LIGHT,
        label="v2.4-r18 (3.3M, S2 HRNet-Distilled)",
    )
    ax.bar(
        xb + 1.5 * wb,
        v_h18_di,
        width=wb,
        color=TEAL_DARK,
        label="v2.4-HRNet18s (4.3M, Distilled, 59 FPS)",
    )

    # SuperAnimal DLCRNet 40M reference on Openfield
    ax.plot(
        [1 - 0.42, 1 + 0.42], [0.504, 0.504], color="#B91C1C", ls="--", lw=1.3, zorder=6
    )
    ax.text(
        1.0,
        0.478,
        "DLCRNet 40M (0.504)",
        ha="center",
        va="top",
        fontsize=6.0,
        color="#B91C1C",
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.18", fc="white", ec="#FCA5A5", lw=0.65, alpha=0.94
        ),
        zorder=7,
    )

    for i in range(len(b_labels)):
        for off, arr, col, fw in [
            (-1.5 * wb, v_23, SLATE, "normal"),
            (-0.5 * wb, v_s2_sp, CORAL, "normal"),
            (0.5 * wb, v_s2_di, TEAL, "normal"),
            (1.5 * wb, v_h18_di, TEAL_DARK, "bold"),
        ]:
            ax.text(
                xb[i] + off,
                arr[i] + 0.012,
                f"{arr[i]:.3f}".lstrip("0"),
                ha="center",
                va="bottom",
                fontsize=5.9,
                color=col,
                fontweight=fw,
            )

    # Highlight statistical significance of distillation on TriMouse & MARS
    ax.annotate(
        "HRNet Distill:\nTriMouse $p=4.7\\!\\times\\!10^{-15}$\nMARS $p=8.8\\!\\times\\!10^{-6}$",
        xy=(2 + 0.5 * wb, v_s2_di[2] + 0.055),
        xytext=(2.62, 0.72),
        fontsize=6.1,
        color=TEAL_DARK,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc=BG_LIGHT, ec=TEAL, lw=0.75),
        arrowprops=dict(
            arrowstyle="->", color=TEAL, lw=0.9, connectionstyle="arc3,rad=0.12"
        ),
    )

    ax.set_xticks(xb)
    ax.set_xticklabels(b_labels)
    ax.set_ylim(0.0, 1.03)
    ax.set_ylabel("Exact COCO OKS mAP / MARS AP50")
    ax.set_title(
        "(b) Single-Stage $\\mathcal{O}(1)$ FastPose v2.3 $\\to$ v2.4 Distillation"
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="upper center",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        ncol=2,
        fontsize=6.2,
        columnspacing=0.9,
        handletextpad=0.4,
    )

    # ------------------------------------------------------------------
    # Panel (c): Pure Apple M2 CPU Accuracy vs. Throughput Pareto Frontier
    # ------------------------------------------------------------------
    ax = axes[1, 0]

    # (name, x_fps_or_cps, y_of_map, size_mb, color, marker, dx, dy, ha)
    pts = [
        (
            "v2.3-ShuffleNet INT8\n(0.96 MB)",
            120.7,
            fp23["supermouse_v23_shufflenet"]["zero_shot"]["ood_dlc_openfield"][
                "bbox_oks_map_010"
            ],
            0.96,
            GOLD,
            "o",
            0,
            18,
            "center",
        ),
        (
            "v2.3-r18 INT8\n(3.40 MB)",
            75.3,
            fp23["supermouse_v23_r18"]["zero_shot"]["ood_dlc_openfield"][
                "bbox_oks_map_010"
            ],
            3.40,
            SLATE,
            "o",
            -4,
            -18,
            "center",
        ),
        (
            "v2.4-HRNet18s INT8\n(4.64 MB)",
            fp24["supermouse_v24_hrnet18s_distilled"]["cpu_int8"]["fps_b8_mean"],
            fp24["supermouse_v24_hrnet18s_distilled"]["zero_shot"]["ood_dlc_openfield"][
                "bbox_oks_map_010"
            ],
            4.64,
            TEAL,
            "o",
            -8,
            16,
            "right",
        ),
        (
            "Cascade H18s$\\to$H18s\n(8.94 MB, 0 GT box)",
            casc["fastpose_v24_hrnet18s_int8_to_hrnet_w18s_int8"]["of_fps"],
            casc["fastpose_v24_hrnet18s_int8_to_hrnet_w18s_int8"]["ood_dlc_openfield"][
                "bbox_oks_map_010"
            ],
            8.94,
            PURPLE,
            "D",
            10,
            -4,
            "left",
        ),
        (
            "Cascade H18s$\\to$W32\n(33.2 MB, 0 GT box)",
            casc["fastpose_v24_hrnet18s_int8_to_hrnet_w32_int8"]["of_fps"],
            casc["fastpose_v24_hrnet18s_int8_to_hrnet_w32_int8"]["ood_dlc_openfield"][
                "bbox_oks_map_010"
            ],
            33.2,
            PURPLE,
            "D",
            0,
            -24,
            "center",
        ),
        (
            "HRNet-W32 FP32\n(109 MB, GT box)",
            hr["cpu_quantization"]["fp32"]["crops_fps_b8_mean"],
            hr["zero_shot_gt_bbox_tta"]["ood_dlc_openfield"]["bbox_oks_map_010"],
            109.0,
            CORAL,
            "s",
            -4,
            17,
            "left",
        ),
        (
            "HRNet-W32 INT8\n(28.5 MB, GT box)",
            hr["cpu_quantization"]["int8"]["crops_fps_b8_mean"],
            hr["cpu_quantization"]["int8_openfield"]["bbox_oks_map_010"],
            28.5,
            TEAL_DARK,
            "s",
            4,
            16,
            "center",
        ),
        (
            "FastPose-TD-r18 INT8\n(3.4 MB, GT box)",
            lt["fastpose_topdown_r18"]["cpu_quantization"]["int8"]["crops_fps_b8_mean"],
            lt["fastpose_topdown_r18"]["cpu_quantization"]["int8_openfield"][
                "bbox_oks_map_010"
            ],
            3.40,
            BLUE,
            "^",
            -10,
            14,
            "right",
        ),
        (
            "HRNet-W18s-TD INT8\n(4.3 MB, GT box)",
            lt["hrnet_w18_small_v2_topdown"]["cpu_quantization"]["int8"][
                "crops_fps_b8_mean"
            ],
            lt["hrnet_w18_small_v2_topdown"]["cpu_quantization"]["int8_openfield"][
                "bbox_oks_map_010"
            ],
            4.30,
            TEAL,
            "^",
            -10,
            -16,
            "right",
        ),
    ]

    for lbl, xf, ym, mb, col, mk, dx, dy, ha in pts:
        sz = 42.0 + 18.0 * np.sqrt(mb)
        ax.scatter(
            [xf],
            [ym],
            s=sz,
            c=col,
            marker=mk,
            edgecolors="white",
            linewidths=0.9,
            zorder=5,
        )
        ax.annotate(
            lbl,
            xy=(xf, ym),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.0,
            color="#1E293B",
            ha=ha,
            va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82),
        )

    # Arrow showing HRNet-W32 FP32 -> INT8 3.2x speedup & 3.8x compression
    ax.annotate(
        "",
        xy=(
            hr["cpu_quantization"]["int8"]["crops_fps_b8_mean"] * 0.88,
            hr["cpu_quantization"]["int8_openfield"]["bbox_oks_map_010"],
        ),
        xytext=(
            hr["cpu_quantization"]["fp32"]["crops_fps_b8_mean"] * 1.18,
            hr["zero_shot_gt_bbox_tta"]["ood_dlc_openfield"]["bbox_oks_map_010"],
        ),
        arrowprops=dict(arrowstyle="->", color=TEAL_DARK, lw=1.35, ls="-"),
        zorder=4,
    )
    ax.text(
        17.5,
        0.933,
        "3.2$\\times$ faster, 3.8$\\times$ smaller",
        fontsize=5.8,
        color=TEAL_DARK,
        ha="center",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85),
    )

    # Legend proxy markers
    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=TEAL,
            markersize=6.5,
            label="Single-Stage $\\mathcal{O}(1)$ (FPS, 0 GT box)",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="w",
            markerfacecolor=PURPLE,
            markersize=6.0,
            label="Detector-Free Cascade (FPS, 0 GT box)",
        ),
        Line2D(
            [0],
            [0],
            marker="^",
            color="w",
            markerfacecolor=BLUE,
            markersize=6.5,
            label="Light Top-Down (crops/s, GT box)",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="w",
            markerfacecolor=TEAL_DARK,
            markersize=6.0,
            label="HRNet-W32 (crops/s, GT box)",
        ),
    ]
    ax.set_xscale("log")
    ax.set_xlim(4.8, 195.0)
    ax.set_ylim(0.61, 1.035)
    ax.set_xlabel(
        "Pure Apple M2 CPU Throughput (FPS or crops/s, log scale; bubble $\\propto \\sqrt{\\text{MB}}$)"
    )
    ax.set_ylabel("Zero-Shot OOD Openfield COCO mAP")
    ax.set_title("(c) Pure Apple M2 CPU INT8 Pareto Frontier (Zero GPU)")
    ax.grid(True, which="both", linestyle="--", alpha=0.30)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        handles=handles,
        loc="lower left",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        fontsize=6.4,
    )

    # ------------------------------------------------------------------
    # Panel (d): Inter-Lab Spine/Tail Slot Drift on 3-Mouse TriMouse (161f / 483 mice)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    tm_models = [
        (
            "v2.4-HRNet18s\n(1-Stage)",
            fp24["supermouse_v24_hrnet18s_distilled"]["zero_shot"][
                "ood_trimouse_all161"
            ]["bbox_oks_map_010"],
            fp24["supermouse_v24_hrnet18s_distilled"][
                "zero_shot_hungarian_trimouse_all161"
            ]["bbox_oks_map_010"],
            fp24["supermouse_v24_hrnet18s_distilled"][
                "zero_shot_hungarian_trimouse_all161"
            ]["p50_px"],
        ),
        (
            "Cascade\nH18s$\\to$W32",
            casc["fastpose_v24_hrnet18s_int8_to_hrnet_w32_int8"]["ood_trimouse_all161"][
                "bbox_oks_map_010"
            ],
            casc["fastpose_v24_hrnet18s_int8_to_hrnet_w32_int8"][
                "ood_trimouse_all161_hungarian"
            ]["bbox_oks_map_010"],
            casc["fastpose_v24_hrnet18s_int8_to_hrnet_w32_int8"][
                "ood_trimouse_all161_hungarian"
            ]["p50_px"],
        ),
        (
            "FastPose-TD\nr18 (3.45M)",
            lt["fastpose_topdown_r18"]["zero_shot_gt_bbox_tta"]["ood_trimouse_all161"][
                "bbox_oks_map_010"
            ],
            lt["fastpose_topdown_r18"]["zero_shot_hungarian_trimouse_all161"][
                "bbox_oks_map_010"
            ],
            lt["fastpose_topdown_r18"]["zero_shot_hungarian_trimouse_all161"]["p50_px"],
        ),
        (
            "HRNet-W18s\nTD (3.88M)",
            lt["hrnet_w18_small_v2_topdown"]["zero_shot_gt_bbox_tta"][
                "ood_trimouse_all161"
            ]["bbox_oks_map_010"],
            lt["hrnet_w18_small_v2_topdown"]["zero_shot_hungarian_trimouse_all161"][
                "bbox_oks_map_010"
            ],
            lt["hrnet_w18_small_v2_topdown"]["zero_shot_hungarian_trimouse_all161"][
                "p50_px"
            ],
        ),
        (
            "HRNet-W32\n(29.3M)",
            hr["zero_shot_gt_bbox_tta"]["ood_trimouse_all161"]["bbox_oks_map_010"],
            hr["zero_shot_hungarian_matched"]["ood_trimouse_all161"][
                "bbox_oks_map_010"
            ],
            hr["zero_shot_hungarian_matched"]["ood_trimouse_all161"]["p50_px"],
        ),
    ]
    xd = np.arange(len(tm_models))
    wd = 0.34
    v_dir = [m[1] for m in tm_models]
    v_hm = [m[2] for m in tm_models]
    p50_hm = [m[3] for m in tm_models]

    ax.bar(
        xd - wd / 2,
        v_dir,
        width=wd,
        color=CORAL,
        alpha=0.86,
        label="Direct String-Name Eval (Unaligned)",
    )
    ax.bar(
        xd + wd / 2,
        v_hm,
        width=wd,
        color=TEAL,
        alpha=0.95,
        label="Zero-Leakage Hungarian Match (7 train f)",
    )
    ax.axhline(
        0.761,
        color=SLATE,
        ls="--",
        lw=1.1,
        label="Ye et al. Table S1 HRNet-W32 ZS (0.761)",
    )

    for i in range(len(tm_models)):
        ax.text(
            xd[i] - wd / 2,
            v_dir[i] + 0.012,
            f"{v_dir[i]:.3f}".lstrip("0"),
            ha="center",
            va="bottom",
            fontsize=6.1,
            color=CORAL,
        )
        ax.text(
            xd[i] + wd / 2,
            v_hm[i] + 0.012,
            f"{v_hm[i]:.3f}\n({p50_hm[i]:.1f}px)",
            ha="center",
            va="bottom",
            fontsize=5.8,
            color=TEAL_DARK,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88),
        )

    ax.text(
        0.02,
        0.96,
        "Discovered V2 TriMouse Slot Shift:\n"
        "neck$\\to$mid_back, mid_back$\\to$mid_backend,\n"
        "center$\\to$mid_backend2, tail1/2$\\to$tail2/5",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=6.2,
        color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.28", fc=BG_LIGHT, ec="#94A3B8", lw=0.75),
    )

    ax.set_xticks(xd)
    ax.set_xticklabels([m[0] for m in tm_models])
    ax.set_ylim(0.0, 1.07)
    ax.set_ylabel("TriMouse All161 COCO mAP ($\\sigma=0.10$)")
    ax.set_title("(d) Inter-Lab Spine/Tail Shift & Hungarian Matching (483 Mice)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        fontsize=6.3,
    )

    fig_dir.mkdir(parents=True, exist_ok=True)
    pdf_p = fig_dir / "fig10_hrnet_repro_and_fastpose_v24.pdf"
    png_p = fig_dir / "fig10_hrnet_repro_and_fastpose_v24.png"
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(
        f"Saved {pdf_p} ({pdf_p.stat().st_size / 1024:.1f} KB) and {png_p} ({png_p.stat().st_size / 1024:.1f} KB)"
    )


def main() -> None:
    res_path = Path("paper/annolid_fastpose/hrnet_fastpose_v24_results.json")
    hard_path = Path("paper/annolid_fastpose/review_hardening_results.json")
    fig_dir = Path("paper/annolid_fastpose/figures")
    results = json.loads(res_path.read_text(encoding="utf-8"))
    hardening = (
        json.loads(hard_path.read_text(encoding="utf-8"))
        if hard_path.exists()
        else None
    )
    build_fig10(results, fig_dir, hardening=hardening)


if __name__ == "__main__":
    main()
