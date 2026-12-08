#!/usr/bin/env python3
"""Generate camera-ready Figure 11 for the Annolid FastPose paper:
De-confounded full-session 4,881-frame CalMS21 (mouse083) MOT/IDF1 ablations,
priority-queue human audit triage curve, identical-coat Cutie-swap stress test,
and real qualitative frames.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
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
EMERALD = "#15803D"
CRIMSON = "#DC2626"
BG_LIGHT = "#F8FAFC"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.9,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 6.9,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 6.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _resize_thumb(rgb: np.ndarray, max_w: int = 520) -> np.ndarray:
    h, w = rgb.shape[:2]
    if w <= max_w:
        return rgb
    new_h = max(1, int(round(h * (max_w / float(w)))))
    return cv2.resize(rgb, (max_w, new_h), interpolation=cv2.INTER_AREA)


def _load_rgb_crop(path: Path, *, crop_header_px: int = 86) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Missing qualitative image: {path}")
    if crop_header_px > 0 and bgr.shape[0] > crop_header_px + 40:
        bgr = bgr[crop_header_px:-10, 12:-12]
    return _resize_thumb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def _extract_mp4_frame_rgb(
    mp4_path: Path, frame_idx: int, *, crop_header_px: int = 86
) -> np.ndarray:
    cap = cv2.VideoCapture(str(mp4_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, bgr = cap.read()
    cap.release()
    if not ok or bgr is None:
        raise RuntimeError(f"Failed to read frame {frame_idx} from {mp4_path}")
    if crop_header_px > 0 and bgr.shape[0] > crop_header_px + 40:
        bgr = bgr[crop_header_px:-10, 12:-12]
    return _resize_thumb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def build_fig11(results: Dict[str, Any], assets_dir: Path, fig_dir: Path) -> None:
    fig = plt.figure(figsize=(12.4, 8.4))
    outer = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        left=0.058,
        right=0.938,
        top=0.945,
        bottom=0.078,
        wspace=0.28,
        hspace=0.38,
    )

    stages = results["stages"]
    stage_keys = [
        "raw_fastpose_fp32",
        "motion_only",
        "motion_only_plus_filter_pose",
        "cutie_id_standard",
        "cutie_id_plus_filter_pose",
        "int8_cutie_id_plus_filter_pose",
    ]
    stage_labels = [
        "Raw FP32\n(4 IDs)",
        "Motion-Only\n(18 IDs)",
        "Motion+\nfilter-pose\n(18 IDs)",
        "Cutie ID\n(2+G)",
        "Cutie+\nfilter-pose\n(2 IDs)",
        "INT8+Cutie\n+filter\n(54.5 FPS)",
    ]
    bar_colors = [CRIMSON, GOLD, "#EAB308", BLUE, TEAL, TEAL_DARK]

    # ------------------------------------------------------------------
    # Panel (a): De-confounded Global IDF1 & Exact COCO OKS mAP
    # ------------------------------------------------------------------
    ax = fig.add_subplot(outer[0, 0])
    x = np.arange(len(stage_keys))
    idf1 = [stages[k]["idf1_pct"] for k in stage_keys]
    oks_map = [stages[k]["global_id_oks_map_010"] * 100.0 for k in stage_keys]

    w = 0.37
    b1 = ax.bar(
        x - w / 2.0,
        idf1,
        width=w,
        color=bar_colors,
        edgecolor="#1E293B",
        linewidth=0.6,
        alpha=0.92,
        label="Global 1-to-1 IDF1 (% ↑)",
    )
    b2 = ax.bar(
        x + w / 2.0,
        oks_map,
        width=w,
        color=bar_colors,
        edgecolor="#1E293B",
        linewidth=0.6,
        alpha=0.45,
        hatch="///",
        label="ID-Consistent COCO OKS mAP ×100 (σ=0.10 ↑)",
    )
    ax.set_ylabel("Global MOT IDF1 / COCO OKS mAP ×100 (↑)", color=SLATE)
    ax.set_ylim(0, 122)
    ax.set_xticks(x)
    ax.set_xticklabels(stage_labels)
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)

    for b, v in zip(b1, idf1):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            v + 1.8,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.5,
            fontweight="bold",
            color="#0F172A",
        )
    for b, v in zip(b2, oks_map):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            v + 1.8,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.2,
            color=SLATE,
        )

    ax.annotate(
        "+51.1 pts IDF1 & 2× OKS mAP\nvs. Motion + filter-pose\n(18 fragments → 2 tracks)",
        xy=(3.82, idf1[4] + 10.5),
        xytext=(1.32, 78.0),
        ha="center",
        fontsize=6.6,
        fontweight="bold",
        color=TEAL_DARK,
        bbox=dict(
            boxstyle="round,pad=0.25", facecolor="#F0FDFA", edgecolor=TEAL, lw=0.8
        ),
        arrowprops=dict(arrowstyle="->", color=TEAL_DARK, lw=1.2),
    )
    ax.set_title("(a) De-Confounded Global MOT IDF1 & COCO OKS mAP (4,881 Frames)")
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor=BG_LIGHT,
        edgecolor="#CBD5E1",
        fontsize=6.4,
    )

    # ------------------------------------------------------------------
    # Panel (b): Jump Spikes (>45 px) & Trajectory Jitter Across Isolated Stages
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(outer[0, 1])
    spikes = [stages[k]["jump_spikes_gt45px"] for k in stage_keys]
    jitter = [stages[k]["mean_jitter_accel_px"] for k in stage_keys]
    idsw = [stages[k]["clear_mot_idsw"] for k in stage_keys]

    stage_labels_b = [
        f"Raw FP32\n({idsw[0]} IDSW)",
        f"Motion-Only\n({idsw[1]} IDSW)",
        f"Motion+filt\n({idsw[2]} IDSW)",
        f"Cutie ID\n({idsw[3]} IDSW)",
        f"Cutie+filt\n({idsw[4]} IDSW)",
        f"INT8+Cutie\n({idsw[5]} IDSW)",
    ]
    b_sp = ax_b.bar(
        x - 0.16,
        spikes,
        width=0.34,
        color=bar_colors,
        edgecolor="#1E293B",
        linewidth=0.6,
        alpha=0.90,
        label="Jump Spikes >45 px (↓)",
    )
    ax_b.set_ylabel("Jump Spikes >45 px (log scale ↓)", color=SLATE)
    ax_b.set_yscale("log")
    ax_b.set_ylim(20, 32000)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(stage_labels_b)
    ax_b.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax_b.set_axisbelow(True)
    for b, v in zip(b_sp, spikes):
        ax_b.text(
            b.get_x() + b.get_width() / 2.0,
            v * 1.16,
            f"{v:,}",
            ha="center",
            va="bottom",
            fontsize=6.6,
            fontweight="bold",
            color="#0F172A",
        )

    ax_b2 = ax_b.twinx()
    ax_b2.plot(
        x + 0.18,
        jitter,
        "D-",
        color=PURPLE,
        linewidth=1.7,
        markersize=4.8,
        label="Mean Jitter Accel (px/f² ↓)",
    )
    ax_b2.set_ylabel("Mean Jitter Accel (px/f² ↓)", color=PURPLE)
    ax_b2.set_ylim(-5, 102)
    ax_b2.tick_params(axis="y", colors=PURPLE)
    for idx_j, (xi, jit) in enumerate(zip(x + 0.18, jitter)):
        if idx_j == 0:
            ax_b2.text(
                xi + 0.10,
                jit,
                f"{jit:.1f}",
                ha="left",
                va="center",
                fontsize=6.5,
                color=PURPLE,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85),
            )
        else:
            ax_b2.text(
                xi,
                jit + 4.0,
                f"{jit:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.4,
                color=PURPLE,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85),
            )

    ax_b.annotate(
        "INT8 (3.33 MB, 54.5 FPS CPU):\n8 IDSW (-99.3%), 18.5 px RMSE",
        xy=(5 - 0.16, spikes[5] * 2.1),
        xytext=(3.45, 5200),
        ha="center",
        fontsize=6.6,
        fontweight="bold",
        color=TEAL_DARK,
        bbox=dict(
            boxstyle="round,pad=0.25", facecolor="#F0FDFA", edgecolor=TEAL, lw=0.8
        ),
        arrowprops=dict(arrowstyle="->", color=TEAL_DARK, lw=1.2),
    )

    ax_b.set_title("(b) Outlier Suppression, Jitter & CLEAR-MOT ID Switches (↓)")
    l1, lb1 = ax_b.get_legend_handles_labels()
    l2, lb2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(
        l1 + l2,
        lb1 + lb2,
        loc="upper right",
        frameon=True,
        facecolor=BG_LIGHT,
        edgecolor="#CBD5E1",
        fontsize=6.3,
    )

    # ------------------------------------------------------------------
    # Panel (c): Priority-Queue Human Audit Triage Curve & Swap Stress Test
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(outer[1, 0])
    curve = results["human_audit_triage_curve"]["curve"]
    ks = [pt["k_spans_audited"] for pt in curve]
    id_rec = [pt["id_error_capture_recall_pct"] for pt in curve]
    chim_rec = [pt["gt_chimera_capture_recall_pct"] for pt in curve]
    pre_idsw = [pt["pre_filter_clear_idsw"] for pt in curve]

    ax_c.plot(
        ks,
        id_rec,
        "-o",
        color=TEAL,
        linewidth=2.0,
        markersize=5.5,
        label="Residual ID-Error Capture Recall (% ↑)",
    )
    ax_c.plot(
        ks,
        chim_rec,
        "--s",
        color=BLUE,
        linewidth=1.8,
        markersize=5.0,
        label="GT-Chimera Frame Capture Recall (% ↑)",
    )
    ax_c.set_xlabel(
        "Top-K Priority-Ranked Audit Spans Reviewed (of 75; 65.1× Compression)"
    )
    ax_c.set_ylabel("Queue Capture Recall (% ↑)", color=SLATE)
    ax_c.set_xlim(-2, 79)
    ax_c.set_ylim(-4, 114)
    ax_c.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax_c.set_axisbelow(True)

    for k_v, r_id, r_ch in zip(ks, id_rec, chim_rec):
        if k_v == 5:
            ax_c.text(
                k_v - 1.5,
                r_id + 2.5,
                f"{r_id:.1f}%",
                ha="right",
                va="bottom",
                fontsize=6.4,
                fontweight="bold",
                color=TEAL_DARK,
            )
        elif k_v == 15:
            ax_c.text(
                k_v,
                r_id + 3.5,
                f"{r_id:.1f}%",
                ha="center",
                va="bottom",
                fontsize=6.6,
                fontweight="bold",
                color=TEAL_DARK,
            )
            ax_c.text(
                k_v + 1.5,
                r_ch - 3.0,
                f"{r_ch:.1f}%",
                ha="left",
                va="top",
                fontsize=6.4,
                color=BLUE,
                fontweight="bold",
            )
        elif k_v == 25:
            ax_c.text(
                k_v + 1.2,
                r_ch - 3.5,
                f"{r_ch:.1f}%",
                ha="left",
                va="top",
                fontsize=6.4,
                color=BLUE,
                fontweight="bold",
            )
        elif k_v == 75:
            ax_c.text(
                k_v - 1.2,
                r_id - 3.5,
                f"{r_id:.1f}%",
                ha="right",
                va="top",
                fontsize=6.5,
                fontweight="bold",
                color=TEAL_DARK,
            )
            ax_c.text(
                k_v - 1.2,
                r_ch + 3.0,
                f"{r_ch:.1f}%",
                ha="right",
                va="bottom",
                fontsize=6.5,
                color=BLUE,
                fontweight="bold",
            )

    ax_c2 = ax_c.twinx()
    ax_c2.plot(
        ks,
        pre_idsw,
        ":^",
        color=CRIMSON,
        linewidth=1.8,
        markersize=5.5,
        label="Residual CLEAR-MOT IDSW (↓)",
    )
    ax_c2.set_ylabel("Residual CLEAR-MOT IDSW (↓)", color=CRIMSON)
    ax_c2.set_ylim(-1.5, 26)
    ax_c2.tick_params(axis="y", colors=CRIMSON)
    for k_v, sw_v in zip(ks, pre_idsw):
        if k_v in (0, 5, 15):
            ax_c2.text(
                k_v + 1.4,
                sw_v + 0.9,
                f"{sw_v}",
                ha="left",
                va="bottom",
                fontsize=6.6,
                fontweight="bold",
                color=CRIMSON,
            )

    stress = results["identical_coat_cutie_swap_stress_test"]
    stress_txt = (
        "Controlled Identical-Coat Cutie-Swap Stress Test (120f):\n"
        f"• cutie_mask_swap_suspect flags exact f={stress['detected_key_frame']} ({stress['review_compression_ratio']:.0f}× compr.)\n"
        f"• 1-click Swap-Forward: IDF1 {stress['before_human_click']['idf1_pct']:.0f}% → "
        f"{stress['after_one_click_swap_forward']['idf1_pct']:.0f}% (IDSW {stress['before_human_click']['clear_mot_idsw']} → 0)"
    )
    ax_c.text(
        0.98,
        0.22,
        stress_txt,
        transform=ax_c.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.1,
        color="#0F172A",
        bbox=dict(
            boxstyle="round,pad=0.30",
            facecolor="#FFFBEB",
            edgecolor=GOLD,
            lw=0.85,
            alpha=0.96,
        ),
    )

    ax_c.set_title("(c) Human-in-the-Loop Audit Queue Recall & Swap-Forward Recovery")
    lc1, lbc1 = ax_c.get_legend_handles_labels()
    lc2, lbc2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(
        lc1 + lc2,
        lbc1 + lbc2,
        loc="center right",
        bbox_to_anchor=(0.98, 0.56),
        frameon=True,
        facecolor=BG_LIGHT,
        edgecolor="#CBD5E1",
        fontsize=6.1,
    )

    # ------------------------------------------------------------------
    # Panel (d): 2x2 Qualitative Real CalMS21 mouse083 Grid
    # ------------------------------------------------------------------
    sub = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=outer[1, 1], wspace=0.06, hspace=0.22
    )
    f2260_raw = cv2.VideoCapture(str(assets_dir / "clip_step4_outlier_cleanup.mp4"))
    f2260_raw.set(cv2.CAP_PROP_POS_FRAMES, 24)
    _, f2260_bgr = f2260_raw.read()
    f2260_raw.release()
    f2260_rgb = cv2.cvtColor(f2260_bgr, cv2.COLOR_BGR2RGB)
    lp = f2260_rgb[144:340, 210:515]
    rp = f2260_rgb[144:340, 844:1149]
    sep = np.full((lp.shape[0], 6, 3), 255, dtype=np.uint8)
    d4_rgb = _resize_thumb(np.concatenate([lp, sep, rp], axis=1))

    q_items: List[tuple[str, np.ndarray, str]] = [
        (
            "d1. Cutie RLE Alignment (f0260)",
            _load_rgb_crop(assets_dir / "card_1_rle_alignment.png", crop_header_px=96),
            TEAL,
        ),
        (
            "d2. Chimera Rescued (f2702: 4 kps)",
            _extract_mp4_frame_rgb(
                assets_dir / "card_2_real_chimera_rescue.mp4", 46, crop_header_px=96
            ),
            EMERALD,
        ),
        (
            "d3. Collision Guard (f2261: held)",
            _load_rgb_crop(
                assets_dir / "card_3_collision_guard.png", crop_header_px=96
            ),
            GOLD,
        ),
        (
            "d4. filter-pose Fix (f2260: Raw | Clean)",
            d4_rgb,
            BLUE,
        ),
    ]
    for idx, (title, img_rgb, border_col) in enumerate(q_items):
        r, c = divmod(idx, 2)
        ax_q = fig.add_subplot(sub[r, c])
        ax_q.imshow(img_rgb)
        ax_q.set_title(title, fontsize=7.3, fontweight="bold", color="#0F172A", pad=3)
        ax_q.set_xticks([])
        ax_q.set_yticks([])
        for sp in ax_q.spines.values():
            sp.set_edgecolor(border_col)
            sp.set_linewidth(1.3)

    fig_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = fig_dir / "fig11_cutie_pose_id_calms21.pdf"
    out_png = fig_dir / "fig11_cutie_pose_id_calms21.png"
    fig.savefig(out_pdf, facecolor="white", dpi=220)
    fig.savefig(out_png, facecolor="white", dpi=300)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    res_path = (
        repo / "paper" / "annolid_fastpose" / "calms21_cutie_pose_id_results.json"
    )
    assets_dir = (
        repo / "output" / "videos" / "calms21_fastpose_cutie_pose_id_demo" / "assets"
    )
    fig_dir = repo / "paper" / "annolid_fastpose" / "figures"
    results = json.loads(res_path.read_text(encoding="utf-8"))
    build_fig11(results, assets_dir, fig_dir)


if __name__ == "__main__":
    main()
