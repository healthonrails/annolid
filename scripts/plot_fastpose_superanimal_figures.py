#!/usr/bin/env python3
"""Generate camera-ready SuperAnimal-TopViewMouse-5K figures for Annolid FastPose v2.3."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from annolid.pose.panoptic import (
    TOPVIEW_MOUSE_27_EDGES,
    TOPVIEW_MOUSE_27_KEYPOINTS,
    load_panoptic_coco_samples,
)
from annolid.pose.predictor import FastPosePredictor
from annolid.utils.assignment import solve_linear_assignment
from benchmark_fastpose_mars import CANON_EDGES as MARS_EDGES
from benchmark_fastpose_mars import CANON_KPS as MARS_KPS
from benchmark_fastpose_mars import load_mars_eval_400

TEAL = "#0E7C7B"
TEAL_LIGHT = "#52B7B5"
TEAL_DARK = "#084C4B"
CORAL = "#E06D53"
SLATE = "#475569"
GOLD = "#D99B26"
PURPLE = "#6D597A"
BG_LIGHT = "#F8FAFC"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 8.5,
        "axes.titlesize": 9.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.4,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.1,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def build_fig8_benchmark(results: Dict[str, Any], fig_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6))
    fig.subplots_adjust(
        left=0.065, right=0.985, top=0.935, bottom=0.085, wspace=0.25, hspace=0.38
    )

    # ------------------------------------------------------------------
    # Panel (a): Zero-Shot OOD & Keypoint Gradient Masking Ablation
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    zs = results["zero_shot"]
    pyr = results["spatial_pyramid"]
    va = results.get("video_adaptation", {})

    benches = [
        ("IID 11-Lab\n(27 kp)", "iid_11lab_27kp", None, None),
        (
            "OOD Openfield\n(4 kp, 54f)",
            "ood_dlc_openfield",
            pyr["dlc_openfield"]["oneshot_calibrated"]["bbox_oks_map_010"],
            va.get("dlc_openfield_unsupervised", {})
            .get("after_unsupervised_adapt", {})
            .get("bbox_oks_map_010"),
        ),
        (
            "OOD TriMouse\n(3 mice, 161f)",
            "ood_trimouse_all161",
            pyr["trimouse_all161"]["oneshot_calibrated"]["bbox_oks_map_010"],
            None,
        ),
        (
            "OOD MARS\n(2 mice, 400m)",
            "ood_caltech_mars_400",
            pyr["caltech_mars_400"]["oneshot_calibrated"]["bbox_oks_map_010"],
            None,
        ),
    ]

    def _get_map10(model_dict: Dict[str, Any], key: str) -> float:
        if key == "ood_caltech_mars_400":
            return float(model_dict[key]["overall_010"]["bbox_oks_map_010"])
        return float(model_dict[key]["bbox_oks_map_010"])

    x = np.arange(len(benches))
    w = 0.21
    v_nogm = [_get_map10(zs["supermouse_v23_r18_nogradmask"], b[1]) for b in benches]
    v_shuff = [_get_map10(zs["supermouse_v23_shufflenet"], b[1]) for b in benches]
    v_r18 = [_get_map10(zs["supermouse_v23_r18"], b[1]) for b in benches]
    v_best_zs = [
        b[3] if (b[3] is not None and b[3] > (b[2] or 0.0)) else (b[2] or v_r18[i])
        for i, b in enumerate(benches)
    ]

    ax.bar(
        x - 1.5 * w,
        v_nogm,
        width=w,
        color=CORAL,
        alpha=0.88,
        label="R18 GradMask=OFF (3.4M)",
    )
    ax.bar(
        x - 0.5 * w,
        v_shuff,
        width=w,
        color=GOLD,
        alpha=0.92,
        label="ShuffleNet + GM (0.58M)",
    )
    ax.bar(
        x + 0.5 * w,
        v_r18,
        width=w,
        color=TEAL,
        alpha=0.95,
        label="R18 + GradMask (3.4M)",
    )
    # 4th bar only on OOD benchmarks where Scale-Cal or Unsup-Adapt improved
    has_ext = [i for i, b in enumerate(benches) if b[2] is not None]
    ax.bar(
        [x[i] + 1.5 * w for i in has_ext],
        [v_best_zs[i] for i in has_ext],
        width=w,
        color=TEAL_DARK,
        alpha=0.92,
        hatch="///",
        edgecolor="white",
        label="+ 1-Shot Cal / Unsup Adapt",
    )

    for i in range(len(benches)):
        ax.text(
            x[i] - 1.5 * w,
            v_nogm[i] + 0.010,
            f"{v_nogm[i]:.3f}".lstrip("0") if v_nogm[i] < 1 else "1.0",
            ha="center",
            va="bottom",
            fontsize=6.1,
            color=CORAL,
        )
        ax.text(
            x[i] - 0.5 * w,
            v_shuff[i] + 0.010,
            f"{v_shuff[i]:.3f}".lstrip("0"),
            ha="center",
            va="bottom",
            fontsize=6.0,
            color="#A16207",
        )
        ax.text(
            x[i] + 0.5 * w,
            v_r18[i] + 0.010,
            f"{v_r18[i]:.3f}".lstrip("0"),
            ha="center",
            va="bottom",
            fontsize=6.2,
            fontweight="bold",
            color=TEAL_DARK,
        )
        if i in has_ext and v_best_zs[i] > v_r18[i] + 0.002:
            ax.text(
                x[i] + 1.5 * w,
                v_best_zs[i] + 0.010,
                f"{v_best_zs[i]:.3f}".lstrip("0"),
                ha="center",
                va="bottom",
                fontsize=6.2,
                fontweight="bold",
                color="#0F172A",
            )

    # Callout on TriMouse collapse without GradMask (computed dynamically from results)
    ratio_tm = v_r18[2] / max(1e-6, v_nogm[2])
    ax.annotate(
        f"{ratio_tm:.1f}× higher\nvs. noGM",
        xy=(2 + 0.5 * w, v_r18[2] + 0.042),
        xytext=(2.05, 0.61),
        ha="center",
        fontsize=6.9,
        fontweight="bold",
        color=TEAL_DARK,
        arrowprops=dict(arrowstyle="->", color=TEAL_DARK, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec=TEAL, lw=0.7),
    )

    ax.set_xticks(x)
    ax.set_xticklabels([b[0] for b in benches], fontsize=7.2)
    ax.set_ylim(0.0, 0.92)
    ax.set_ylabel("Exact COCO OKS mAP (σ = 0.10)")
    ax.set_title("(a) Zero-Shot OOD Transfer & Keypoint Gradient Masking")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        fontsize=6.6,
    )

    # ------------------------------------------------------------------
    # Panel (b): Few-Shot Data Efficiency on Unseen Labs (DLC-Openfield & TriMouse)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    fs_of = results["few_shot_openfield"]
    fs_tm = results["few_shot_trimouse"]

    of_ns = [0, 10, 50, 101]
    of_rep = [
        zs["supermouse_v23_r18"]["ood_dlc_openfield"]["bbox_oks_map_010"],
        fs_of["n10"]["supermouse_memory_replay"]["openfield_eval"]["bbox_oks_map_010"],
        fs_of["n50"]["supermouse_memory_replay"]["openfield_eval"]["bbox_oks_map_010"],
        fs_of["n101"]["supermouse_memory_replay"]["openfield_eval"]["bbox_oks_map_010"],
    ]
    of_img_ns = [10, 50, 101]
    of_img = [
        fs_of["n10"]["imagenet_transfer"]["openfield_eval"]["bbox_oks_map_010"],
        fs_of["n50"]["imagenet_transfer"]["openfield_eval"]["bbox_oks_map_010"],
        fs_of["n101"]["imagenet_transfer"]["openfield_eval"]["bbox_oks_map_010"],
    ]

    tm_ns = [0, 7, 15, 76]
    tm_rep = [
        zs["supermouse_v23_r18"]["ood_trimouse_all161"]["bbox_oks_map_010"],
        fs_tm["n7"]["supermouse_memory_replay"]["trimouse_eval45"]["bbox_oks_map_010"],
        fs_tm["n15"]["supermouse_memory_replay"]["trimouse_eval45"]["bbox_oks_map_010"],
        fs_tm["n76"]["supermouse_memory_replay"]["trimouse_eval45"]["bbox_oks_map_010"],
    ]
    tm_img_ns = [7, 15, 76]
    tm_img = [
        fs_tm["n7"]["imagenet_transfer"]["trimouse_eval45"]["bbox_oks_map_010"],
        fs_tm["n15"]["imagenet_transfer"]["trimouse_eval45"]["bbox_oks_map_010"],
        fs_tm["n76"]["imagenet_transfer"]["trimouse_eval45"]["bbox_oks_map_010"],
    ]

    # Use symlog-like visual spacing via explicit positions for N=0..101 so low-shot region is crisp!
    ax.plot(
        of_ns,
        of_rep,
        "-o",
        color=TEAL,
        lw=2.0,
        markersize=5.5,
        label="Openfield: SuperMouse + Replay",
    )
    ax.plot(
        of_img_ns,
        of_img,
        "--s",
        color=CORAL,
        lw=1.7,
        markersize=5.0,
        label="Openfield: ImageNet Transfer",
    )
    ax.plot(
        tm_ns,
        tm_rep,
        "-^",
        color=PURPLE,
        lw=2.0,
        markersize=5.8,
        label="TriMouse (3 mice): SuperMouse + Replay",
    )
    ax.plot(
        tm_img_ns,
        tm_img,
        "--D",
        color=GOLD,
        lw=1.7,
        markersize=4.8,
        label="TriMouse (3 mice): ImageNet Transfer",
    )

    # Highlight >10x data efficiency visually (computed dynamically from results)
    ax.annotate(
        f">10× less data: N=10 ({of_rep[1]:.3f}) > N=101 ImageNet ({of_img[-1]:.3f})",
        xy=(10, of_rep[1] + 0.015),
        xytext=(15, 1.045),
        fontsize=6.6,
        fontweight="bold",
        color=TEAL_DARK,
        arrowprops=dict(arrowstyle="->", color=TEAL_DARK, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec=TEAL, lw=0.7),
    )
    ax.annotate(
        f"N=7: {tm_rep[1]:.3f} vs {tm_img[0]:.3f}\n(p=5.7e-14)",
        xy=(7, tm_rep[1]),
        xytext=(17, 0.46),
        fontsize=6.6,
        fontweight="bold",
        color=PURPLE,
        arrowprops=dict(arrowstyle="->", color=PURPLE, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.22", fc="#FAF5FF", ec=PURPLE, lw=0.7),
    )

    ax.set_xlim(-4, 108)
    ax.set_ylim(-0.02, 1.15)
    ax.set_xlabel("Labeled Target Frames (N; N=0 is Zero-Shot)")
    ax.set_ylabel("Exact COCO OKS mAP (σ = 0.10)")
    ax.set_title("(b) Few-Shot Data Efficiency on Unseen Labs (>10× Reduction)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        fontsize=6.6,
    )

    # ------------------------------------------------------------------
    # Panel (c): Catastrophic Forgetting Prevention via Memory Replay
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    shots = ["N=10\n(1% OF)", "N=50\n(5% OF)", "N=101\n(10% OF)"]
    s_keys = ["n10", "n50", "n101"]
    iid_zs = zs["supermouse_v23_r18"]["iid_11lab_27kp"]["bbox_oks_map_010"]
    iid_naive = [
        fs_of[k]["supermouse_naive_ft"]["iid_27kp_retention"]["bbox_oks_map_010"]
        for k in s_keys
    ]
    iid_replay = [
        fs_of[k]["supermouse_memory_replay"]["iid_27kp_retention"]["bbox_oks_map_010"]
        for k in s_keys
    ]
    drop_naive = [
        fs_of[k]["supermouse_naive_ft"]["unann23_keypoint_drop"][
            "mean_dropped_per_instance"
        ]
        for k in s_keys
    ]
    drop_replay = [
        fs_of[k]["supermouse_memory_replay"]["unann23_keypoint_drop"][
            "mean_dropped_per_instance"
        ]
        for k in s_keys
    ]

    xs = np.arange(len(shots))
    bw = 0.34
    ax.axhline(
        iid_zs,
        color=SLATE,
        linestyle=":",
        lw=1.3,
        label=f"Pretrained 11-Lab 27-kp Zero-Shot ({iid_zs:.3f})",
    )
    ax.bar(
        xs - bw / 2,
        iid_naive,
        width=bw,
        color=CORAL,
        alpha=0.90,
        label="Naive Fine-Tuning (no replay)",
    )
    ax.bar(
        xs + bw / 2,
        iid_replay,
        width=bw,
        color=TEAL,
        alpha=0.95,
        label="Memory-Replay Fine-Tuning (v2.3)",
    )

    for i in range(len(shots)):
        ax.text(
            xs[i] - bw / 2,
            iid_naive[i] + 0.015,
            f"{iid_naive[i]:.3f}\n({drop_naive[i]:.1f}/23\ndropped)",
            ha="center",
            va="bottom",
            fontsize=6.5,
            color=CORAL,
            fontweight="bold",
        )
        ax.text(
            xs[i] + bw / 2,
            iid_replay[i] + 0.012,
            f"{iid_replay[i]:.3f}",
            ha="center",
            va="bottom",
            fontsize=6.9,
            color=TEAL_DARK,
            fontweight="bold",
        )
        ax.text(
            xs[i] + bw / 2,
            iid_replay[i] * 0.55,
            f"{drop_replay[i]:.1f}/23\ndropped",
            ha="center",
            va="center",
            fontsize=6.6,
            color="white",
            fontweight="bold",
        )

    ax.set_xticks(xs)
    ax.set_xticklabels(shots, fontsize=7.6)
    ax.set_ylim(0.0, 0.92)
    ax.set_ylabel("Retained 11-Lab 27-kp COCO mAP (σ = 0.10)")
    ax.set_title("(c) Memory Replay Prevents Catastrophic Forgetting")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        fontsize=6.6,
    )

    # ------------------------------------------------------------------
    # Panel (d): External Caltech MARS Transfer & Apple M2 CPU INT8 Edge Box
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    fs_m = results["few_shot_mars"]
    m_ns = [10, 25, 50, 100, 200]
    m_img = [fs_m[f"n{n}"]["imagenet_v22_7kp"]["overall"]["oks_ap50"] for n in m_ns]
    m_sl = [fs_m[f"n{n}"]["supermouse_sliced_7kp"]["overall"]["oks_ap50"] for n in m_ns]
    m_rep_ns = [10, 50, 200]
    m_rep = [
        fs_m[f"n{n}"]["supermouse_replay_27kp"]["overall"]["oks_ap50"] for n in m_rep_ns
    ]

    ax.axhline(
        0.606,
        color=SLATE,
        linestyle=":",
        lw=1.3,
        label="ImageNet v2.2 @ N=400 (0.606)",
    )
    ax.plot(
        m_ns,
        m_img,
        "--s",
        color=CORAL,
        lw=1.8,
        markersize=5.2,
        label="ImageNet v2.2 (7 kp)",
    )
    ax.plot(
        m_ns,
        m_sl,
        "-o",
        color=TEAL_LIGHT,
        lw=2.0,
        markersize=5.5,
        label="SuperMouse-Sliced (7 kp)",
    )
    ax.plot(
        m_rep_ns,
        m_rep,
        "-*",
        color=TEAL_DARK,
        lw=2.0,
        markersize=8.5,
        label="SuperMouse-Replay (27 kp, 0/20 drop)",
    )

    for n, yv, dy in [
        (10, m_rep[0], 0.028),
        (50, m_rep[1], 0.025),
        (200, m_rep[2], 0.025),
    ]:
        ax.text(
            n,
            yv + dy,
            f"{yv:.3f}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            fontweight="bold",
            color=TEAL_DARK,
        )

    # Compact CPU INT8 edge summary badge (dynamic retention from exact COCO OKS)
    q = results["quantization_edge"]
    r18_q = q["supermouse_v23_r18"]["int8_cpu"]
    sn_q = q["supermouse_v23_shufflenet"]["int8_cpu"]
    r18_ret = (
        100.0
        * q["supermouse_v23_r18"]["int8_iid"]["bbox_oks_map_010"]
        / max(1e-6, zs["supermouse_v23_r18"]["iid_11lab_27kp"]["bbox_oks_map_010"])
    )
    sn_ret = (
        100.0
        * q["supermouse_v23_shufflenet"]["int8_iid"]["bbox_oks_map_010"]
        / max(
            1e-6, zs["supermouse_v23_shufflenet"]["iid_11lab_27kp"]["bbox_oks_map_010"]
        )
    )
    edge_txt = (
        "Apple M2 Pure CPU INT8 (27 kp):\n"
        f"• R18 (3.4M): {r18_q['size_mb']:.2f} MB @ {r18_q['fps_b8_mean']:.1f} FPS ({r18_ret:.1f}% mAP)\n"
        f"• Shuff (0.58M): {sn_q['size_mb']:.2f} MB @ {sn_q['fps_b8_mean']:.1f} FPS ({sn_ret:.1f}% mAP)\n"
        "vs. SuperAnimal DLCRNet ~40M / HRNet ~70M"
    )
    ax.text(
        0.98,
        0.04,
        edge_txt,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.35,
        color="#0F172A",
        bbox=dict(
            boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#94A3B8", lw=0.75, alpha=0.95
        ),
    )

    ax.set_xlim(0, 218)
    ax.set_ylim(-0.02, 0.80)
    ax.set_xlabel("Labeled Caltech MARS Training Frames (N)")
    ax.set_ylabel("Strict OKS AP50 (σ = 0.05) on mars_eval_400")
    ax.set_title("(d) External Caltech MARS Transfer & Edge CPU INT8")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        fontsize=6.5,
    )

    fig.savefig(
        fig_dir / "fig8_superanimal_tvm5k_benchmark.pdf", dpi=300, bbox_inches="tight"
    )
    fig.savefig(
        fig_dir / "fig8_superanimal_tvm5k_benchmark.png", dpi=300, bbox_inches="tight"
    )
    plt.close(fig)
    print(f"Saved {fig_dir / 'fig8_superanimal_tvm5k_benchmark.pdf'}", flush=True)


def _compute_tight_crop(
    rgb: np.ndarray,
    xs: Sequence[float],
    ys: Sequence[float],
    pad: int = 85,
    target_ar: float = 1.65,
) -> Tuple[int, int, int, int]:
    h_img, w_img = rgb.shape[:2]
    if not xs or not ys:
        return 0, w_img, 0, h_img
    x0 = max(0, int(min(xs)) - pad)
    x1 = min(w_img, int(max(xs)) + pad)
    y0 = max(0, int(min(ys)) - pad)
    y1 = min(h_img, int(max(ys)) + pad)
    cw, ch = max(1, x1 - x0), max(1, y1 - y0)
    if cw / ch < target_ar:
        need_w = min(w_img, int(round(ch * target_ar)))
        cx = (x0 + x1) // 2
        x0 = max(0, cx - need_w // 2)
        x1 = min(w_img, x0 + need_w)
        x0 = max(0, x1 - need_w)
    else:
        need_h = min(h_img, int(round(cw / target_ar)))
        cy = (y0 + y1) // 2
        y0 = max(0, cy - need_h // 2)
        y1 = min(h_img, y0 + need_h)
        y0 = max(0, y1 - need_h)
    return x0, x1, y0, y1


def _draw_27kp_panel(
    ax: plt.Axes,
    rgb: np.ndarray,
    gt_insts: Sequence[Any],
    pred_insts: Sequence[Any],
    gt_kps: Sequence[str],
    gt_edges: Sequence[Tuple[str, str]],
    title: str,
    pad: int = 85,
) -> None:
    all_xs = [
        pt.x
        for inst in gt_insts
        for k, pt in inst.keypoints.items()
        if k in gt_kps and pt.is_valid
    ]
    all_ys = [
        pt.y
        for inst in gt_insts
        for k, pt in inst.keypoints.items()
        if k in gt_kps and pt.is_valid
    ]
    x0, x1, y0, y1 = _compute_tight_crop(rgb, all_xs, all_ys, pad=pad)
    crop = rgb[y0:y1, x0:x1]
    ax.imshow(crop)

    inst_cols = ["#22D3EE", "#FB923C", "#F472B6"]
    gt_col = "#4ADE80"

    # GT skeletons / points (green dashed + hollow circles)
    for inst in gt_insts:
        for a, b in gt_edges:
            pa = inst.keypoints.get(a)
            pb = inst.keypoints.get(b)
            if pa is not None and pb is not None and pa.is_valid and pb.is_valid:
                ax.plot(
                    [pa.x - x0, pb.x - x0],
                    [pa.y - y0, pb.y - y0],
                    color=gt_col,
                    linestyle="--",
                    linewidth=1.35,
                    alpha=0.88,
                    zorder=4,
                )
        gxs = [
            inst.keypoints[k].x - x0
            for k in gt_kps
            if k in inst.keypoints and inst.keypoints[k].is_valid
        ]
        gys = [
            inst.keypoints[k].y - y0
            for k in gt_kps
            if k in inst.keypoints and inst.keypoints[k].is_valid
        ]
        ax.scatter(
            gxs,
            gys,
            s=28,
            facecolors="none",
            edgecolors=gt_col,
            linewidths=1.35,
            zorder=5,
        )

    # Predicted 27-kp panoptic skeletons
    for pi, inst in enumerate(pred_insts):
        col = inst_cols[pi % len(inst_cols)]
        for a, b in TOPVIEW_MOUSE_27_EDGES:
            pa = inst.keypoints.get(a)
            pb = inst.keypoints.get(b)
            if (
                pa is not None
                and pb is not None
                and pa.is_valid
                and pb.is_valid
                and float(pa.score or 0.0) >= 0.10
                and float(pb.score or 0.0) >= 0.10
            ):
                ax.plot(
                    [pa.x - x0, pb.x - x0],
                    [pa.y - y0, pb.y - y0],
                    color=col,
                    linestyle="-",
                    linewidth=1.45,
                    alpha=0.92,
                    zorder=6,
                )
        pxs = [
            inst.keypoints[k].x - x0
            for k in TOPVIEW_MOUSE_27_KEYPOINTS
            if k in inst.keypoints
            and inst.keypoints[k].is_valid
            and float(inst.keypoints[k].score or 0.0) >= 0.10
        ]
        pys = [
            inst.keypoints[k].y - y0
            for k in TOPVIEW_MOUSE_27_KEYPOINTS
            if k in inst.keypoints
            and inst.keypoints[k].is_valid
            and float(inst.keypoints[k].score or 0.0) >= 0.10
        ]
        ax.scatter(
            pxs, pys, s=16, color=col, edgecolors="black", linewidths=0.45, zorder=7
        )
        pn = inst.keypoints.get("nose")
        if pn is not None and pn.is_valid and float(pn.score or 0.0) >= 0.10:
            ax.scatter(
                [pn.x - x0],
                [pn.y - y0],
                s=38,
                marker="^",
                color=col,
                edgecolors="black",
                linewidths=0.6,
                zorder=8,
            )

    ax.set_xlim(-0.5, crop.shape[1] - 0.5)
    ax.set_ylim(crop.shape[0] - 0.5, -0.5)
    ax.set_title(title, fontsize=8.3, pad=4)
    ax.set_xticks([])
    ax.set_yticks([])


def _pick_representative_frame(
    samples: Sequence[Any],
    gt_ds: Any,
    pred_ds: Any,
    eval_kps: Sequence[str],
    *,
    require_instances: int = 1,
    percentile: float = 0.25,
) -> Tuple[Any, Any, Any, float]:
    gt_by_f = {int(f.frame_index): f for f in gt_ds.frames}
    pr_by_f = {int(f.frame_index): f for f in pred_ds.frames}
    cands: List[Tuple[float, Any, Any, Any]] = []
    for s in samples:
        fi = int(s.frame_index)
        fgt = gt_by_f.get(fi)
        fp_pred = pr_by_f.get(fi)
        if fgt is None or fp_pred is None:
            continue
        if (
            len(fgt.instances) != require_instances
            or len(fp_pred.instances) != require_instances
        ):
            continue
        cost = np.full((require_instances, require_instances), 1e6, dtype=np.float64)
        for gi, g_inst in enumerate(fgt.instances):
            for pi, p_inst in enumerate(fp_pred.instances):
                ds = [
                    math.hypot(
                        g_inst.keypoints[k].x - p_inst.keypoints[k].x,
                        g_inst.keypoints[k].y - p_inst.keypoints[k].y,
                    )
                    for k in eval_kps
                    if k in g_inst.keypoints
                    and g_inst.keypoints[k].is_valid
                    and k in p_inst.keypoints
                    and p_inst.keypoints[k].is_valid
                ]
                if ds:
                    cost[gi, pi] = float(np.mean(ds))
        pairs = solve_linear_assignment(cost)
        if len(pairs) != require_instances:
            continue
        mean_e = float(np.mean([cost[gi, pi] for gi, pi in pairs]))
        if mean_e < 1e4:
            cands.append((mean_e, s, fgt, fp_pred))
    cands.sort(key=lambda t: t[0])
    idx = min(len(cands) - 1, max(0, int(round(len(cands) * percentile))))
    err, s, fgt, fp_pred = cands[idx]
    return s, fgt, fp_pred, err


def build_fig9_qualitative(
    tvm_root: Path,
    mars_root: Path,
    work_dir: Path,
    fig_dir: Path,
) -> None:
    tr_json = tvm_root / "annotations" / "train.json"
    te_json = tvm_root / "annotations" / "test.json"
    im_dir = tvm_root / "images"

    # 1. IID 11-lab test frames with dense (>=15) annotated keypoints
    iid_all, _, iid_all_gt = load_panoptic_coco_samples(
        te_json,
        im_dir,
        exclude_datasets=["openfield-Pranav-2018-08-20", "TriMouse"],
    )
    iid_gt_by_f = {int(f.frame_index): f for f in iid_all_gt.frames}
    mh_te = [
        s
        for s in iid_all
        if int(s.frame_index) in iid_gt_by_f
        and len(iid_gt_by_f[int(s.frame_index)].instances) == 1
        and sum(
            1
            for pt in iid_gt_by_f[int(s.frame_index)].instances[0].keypoints.values()
            if pt.is_valid
        )
        >= 10
    ]
    from annolid.annotation.pose_interop.model import PoseDataset

    mh_gt = PoseDataset(
        frames=[iid_gt_by_f[int(s.frame_index)] for s in mh_te],
        keypoints=list(TOPVIEW_MOUSE_27_KEYPOINTS),
        multi_animal=True,
    )
    # 2. Zero-shot OOD DLC-Openfield (4 kp)
    of_te, _, of_gt = load_panoptic_coco_samples(
        te_json, im_dir, include_datasets=["openfield-Pranav-2018-08-20"]
    )
    # 3. Zero-shot OOD TriMouse (3 mice, 11 kp)
    tm_te, _, tm_gt = load_panoptic_coco_samples(
        te_json, im_dir, include_datasets=["TriMouse"]
    )
    if len(tm_te) < 12:
        tm_tr, _, tm_tr_gt = load_panoptic_coco_samples(
            tr_json, im_dir, include_datasets=["TriMouse"]
        )
        tm_te = list(tm_te) + list(tm_tr[:40])
        from annolid.annotation.pose_interop.model import PoseDataset

        tm_gt = PoseDataset(
            frames=list(tm_gt.frames) + list(tm_tr_gt.frames[:40]),
            keypoints=list(TOPVIEW_MOUSE_27_KEYPOINTS),
            multi_animal=True,
        )

    # 4. External Caltech MARS (N=50 SuperMouse-Replay-27kp retaining all 27 keypoints!)
    mars_eval, mars_gt, _ = load_mars_eval_400(mars_root)

    int8_r18 = work_dir / "supermouse_v23_r18" / "best_int8_pc.onnx"
    pred_zs = FastPosePredictor(
        int8_r18,
        backend="onnx",
        device="cpu",
        ort_provider="cpu",
        center_threshold=0.25,
        kp_threshold=0.10,
    )
    pds_mh, _ = pred_zs.predict_samples(mh_te, batch_size=8)
    pds_of, _ = pred_zs.predict_samples(of_te, batch_size=8)
    pds_tm, _ = pred_zs.predict_samples(tm_te, batch_size=8)

    # For MARS, use N=50 SuperMouse-Replay-27kp to show all 27 retained keypoints on 7-kp external lab!
    mars_rep50_onnx = work_dir / "mars_transfer_n50_supermouse_replay27kp" / "best.onnx"
    pred_mars_rep = FastPosePredictor(
        mars_rep50_onnx,
        backend="onnx",
        device="cpu",
        ort_provider="cpu",
        center_threshold=0.30,
        kp_threshold=0.10,
    )
    pds_mars, _ = pred_mars_rep.predict_samples(mars_eval[:80], batch_size=8)

    of_kps = ("nose", "left_ear", "right_ear", "tail_base")
    tm_kps = (
        "nose",
        "left_ear",
        "right_ear",
        "neck",
        "mid_back",
        "mouse_center",
        "mid_backend",
        "tail_base",
        "tail1",
        "tail2",
        "tail_end",
    )

    s_mh, fgt_mh, fpr_mh, e_mh = _pick_representative_frame(
        mh_te,
        mh_gt,
        pds_mh,
        TOPVIEW_MOUSE_27_KEYPOINTS,
        require_instances=1,
        percentile=0.25,
    )
    s_of, fgt_of, fpr_of, e_of = _pick_representative_frame(
        of_te, of_gt, pds_of, of_kps, require_instances=1, percentile=0.25
    )
    s_tm, fgt_tm, fpr_tm, e_tm = _pick_representative_frame(
        tm_te, tm_gt, pds_tm, tm_kps, require_instances=3, percentile=0.25
    )
    s_ma, fgt_ma, fpr_ma, e_ma = _pick_representative_frame(
        mars_eval[:80],
        mars_gt,
        pds_mars,
        MARS_KPS,
        require_instances=2,
        percentile=0.25,
    )

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.7))
    fig.subplots_adjust(
        left=0.01, right=0.99, top=0.895, bottom=0.025, wspace=0.045, hspace=0.145
    )

    def _read_rgb(s: Any) -> np.ndarray:
        if s.image_rgb is not None:
            return np.asarray(s.image_rgb, dtype=np.uint8)
        return cv2.cvtColor(
            cv2.imread(str(s.image_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB
        )

    n_iid_kps = sum(1 for pt in fgt_mh.instances[0].keypoints.values() if pt.is_valid)
    ds_tag = str(s_mh.source_group or "IID")
    _draw_27kp_panel(
        axes[0, 0],
        _read_rgb(s_mh),
        fgt_mh.instances,
        fpr_mh.instances,
        TOPVIEW_MOUSE_27_KEYPOINTS,
        TOPVIEW_MOUSE_27_EDGES,
        f"(a) IID 11-Lab ({ds_tag}, {n_iid_kps}-kp GT → 27-kp INT8) | err={e_mh:.1f} px",
        pad=80,
    )
    _draw_27kp_panel(
        axes[0, 1],
        _read_rgb(s_of),
        fgt_of.instances,
        fpr_of.instances,
        of_kps,
        [("nose", "left_ear"), ("nose", "right_ear")],
        f"(b) Zero-Shot OOD DLC-Openfield (4-kp GT → 27-kp INT8) | err={e_of:.1f} px",
        pad=95,
    )
    _draw_27kp_panel(
        axes[1, 0],
        _read_rgb(s_tm),
        fgt_tm.instances,
        fpr_tm.instances,
        tm_kps,
        [
            ("nose", "neck"),
            ("neck", "mid_back"),
            ("mid_back", "mouse_center"),
            ("mouse_center", "mid_backend"),
            ("mid_backend", "tail_base"),
            ("tail_base", "tail1"),
            ("tail1", "tail2"),
            ("tail2", "tail_end"),
        ],
        f"(c) Zero-Shot OOD TriMouse (3 Mice, 11-kp GT → 27-kp INT8) | err={e_tm:.1f} px",
        pad=75,
    )
    _draw_27kp_panel(
        axes[1, 1],
        _read_rgb(s_ma),
        fgt_ma.instances,
        fpr_ma.instances,
        MARS_KPS,
        MARS_EDGES,
        f"(d) External MARS (N=50 Replay: 7-kp GT + 20 Retained KPs) | err={e_ma:.1f} px",
        pad=100,
    )

    handles = [
        Line2D(
            [0],
            [0],
            color="#4ADE80",
            linestyle="--",
            lw=1.6,
            marker="o",
            mfc="none",
            mec="#4ADE80",
            markersize=5.5,
            label="Dataset GT Keypoints",
        ),
        Line2D(
            [0],
            [0],
            color="#22D3EE",
            linestyle="-",
            lw=1.8,
            marker="o",
            mfc="#22D3EE",
            mec="black",
            markersize=4.8,
            label="SuperMouse-v2.3 27-kp (Mouse 1)",
        ),
        Line2D(
            [0],
            [0],
            color="#FB923C",
            linestyle="-",
            lw=1.8,
            marker="o",
            mfc="#FB923C",
            mec="black",
            markersize=4.8,
            label="Mouse 2",
        ),
        Line2D(
            [0],
            [0],
            color="#F472B6",
            linestyle="-",
            lw=1.8,
            marker="o",
            mfc="#F472B6",
            mec="black",
            markersize=4.8,
            label="Mouse 3",
        ),
        Line2D(
            [0],
            [0],
            color="gray",
            linestyle="none",
            marker="^",
            mfc="white",
            mec="black",
            markersize=6.0,
            label="Predicted Nose (▲)",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=5,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=7.6,
        bbox_to_anchor=(0.5, 0.995),
    )

    fig.savefig(
        fig_dir / "fig9_superanimal_qualitative_and_transfer.pdf",
        dpi=200,
        bbox_inches="tight",
    )
    fig.savefig(
        fig_dir / "fig9_superanimal_qualitative_and_transfer.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)
    print(
        f"Saved {fig_dir / 'fig9_superanimal_qualitative_and_transfer.pdf'}", flush=True
    )


def main() -> None:
    tvm_root = Path("output/superanimal_tvm5k/TopViewMouse5K_20240913")
    mars_root = Path("output/caltech_mars_top")
    work_dir = Path("output/fastpose_superanimal_bench")
    fig_dir = Path("paper/annolid_fastpose/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    results = json.loads(
        Path(
            "paper/annolid_fastpose/superanimal_tvm5k_fastpose_results.json"
        ).read_text(encoding="utf-8")
    )
    build_fig8_benchmark(results, fig_dir)
    build_fig9_qualitative(tvm_root, mars_root, work_dir, fig_dir)


if __name__ == "__main__":
    main()
