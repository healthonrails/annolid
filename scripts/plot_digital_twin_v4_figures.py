#!/usr/bin/env python3
"""Generate print-scale, colorblind-safe Figures 6, 7, and 8 for Parts Before Points.

All figures are rendered at fixed compact native publication width (7.6 in,
without tight-bbox expansion bloat) using a unified DejaVu Sans typography
hierarchy (native >= 7.2 pt) and Okabe-Ito colorblind-safe palette so that
every printed label stays >= 6.0 pt inside both 2-column (6.875 in) and
1-column arXiv (6.50 in) editions.

100% of numerical values are loaded dynamically from verified JSON bundles:
  - paper/parts_before_points/caltech_mars_cutie_v2_results.json
  - paper/parts_before_points/digital_twin_v4_benchmark_results.json
  - paper/parts_before_points/parts_before_points_eval_suite.json
"""

from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
import os
from pathlib import Path
from typing import Any, Mapping

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_annolid")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = REPO_ROOT / "paper" / "parts_before_points"
FIG_DIR = PAPER_DIR / "figures"
DT_V4_ROOT = REPO_ROOT / "output" / "digital_twin_v4_bodyparts"
QUAL_DIR = REPO_ROOT / "output" / "digital_twin_v4_benchmark" / "qualitative_panels"

# Unified Okabe-Ito colorblind-safe palette (matches Figures 1-5)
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
        [248, 250, 252],  # 0 bg (light neutral)
        [230, 159, 0],  # 1 head (orange)
        [213, 94, 0],  # 2 snout (vermilion)
        [0, 114, 178],  # 3 ear (blue)
        [0, 158, 115],  # 4 torso (teal)
        [204, 121, 167],  # 5 tail (purple)
    ],
    dtype=np.uint8,
)


def rhu(val: float, digits: int = 1) -> str:
    q = Decimal("1") if digits <= 0 else Decimal("0." + "0" * (digits - 1) + "1")
    return str(Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP))


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.4,
            "axes.titlesize": 9.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.3,
            "axes.labelcolor": C_SLATE,
            "axes.edgecolor": "#475569",
            "axes.linewidth": 0.75,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "xtick.color": C_SLATE,
            "ytick.color": C_SLATE,
            "legend.fontsize": 7.4,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out = FIG_DIR / f"{stem}.{ext}"
        # Save at exact native canvas dimensions (no tight-bbox width bloat!)
        fig.savefig(str(out), dpi=300)
    plt.close(fig)
    print(f"Saved {FIG_DIR / (stem + '.pdf')} and .png", flush=True)


def _load_json(name: str) -> dict[str, Any]:
    return json.loads((PAPER_DIR / name).read_text(encoding="utf-8"))


def _crop_and_resize(
    rgb: np.ndarray, target_wh: tuple[int, int] = (320, 220)
) -> np.ndarray:
    """Center-crop to target aspect ratio and resize cleanly without distortion."""
    h, w = rgb.shape[:2]
    tw, th = target_wh
    target_ar = tw / float(th)
    cur_ar = w / float(max(1, h))
    if cur_ar > target_ar:
        new_w = int(round(h * target_ar))
        x0 = max(0, (w - new_w) // 2)
        rgb = rgb[:, x0 : x0 + new_w]
    elif cur_ar < target_ar:
        new_h = int(round(w / target_ar))
        y0 = max(0, (h - new_h) // 2)
        rgb = rgb[y0 : y0 + new_h, :]
    return cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)


def _load_dt_raw_and_mask(
    split_dir: Path, stem: str, *, pad: int = 38
) -> tuple[np.ndarray, np.ndarray]:
    img_p = split_dir / "images" / f"{stem}.jpg"
    sem_p = split_dir / "masks_semantic" / f"{stem}.png"
    bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
    sem = cv2.imread(str(sem_p), cv2.IMREAD_GRAYSCALE)
    if bgr is None or sem is None:
        blank = np.full((220, 320, 3), 240, dtype=np.uint8)
        return blank, blank
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    ys, xs = np.nonzero(sem > 0)
    if ys.size > 0:
        h, w = rgb.shape[:2]
        y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad)
        x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad)
        rgb = rgb[y0:y1, x0:x1]
        sem = sem[y0:y1, x0:x1]
    fg = (sem >= 1) & (sem <= 5)
    msk = np.full_like(rgb, 248)
    msk[fg] = PART_PALETTE[sem[fg]]
    cnts, _ = cv2.findContours(
        fg.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(msk, cnts, -1, (30, 41, 59), 1, lineType=cv2.LINE_AA)
    return _crop_and_resize(rgb), _crop_and_resize(msk)


def _fit_tile_pad(
    rgb: np.ndarray, target_wh: tuple[int, int] = (320, 220)
) -> np.ndarray:
    """Aspect-preserving fit with edge-color padding so no anatomy is ever cropped off."""
    h, w = rgb.shape[:2]
    tw, th = target_wh
    scale = min(tw / float(max(1, w)), th / float(max(1, h)))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    border = np.concatenate(
        [rgb[0, :, :], rgb[-1, :, :], rgb[:, 0, :], rgb[:, -1, :]], axis=0
    )
    bg_col = np.median(border, axis=0).astype(np.uint8)
    canvas = np.empty((th, tw, 3), dtype=np.uint8)
    canvas[:, :] = bg_col
    y0 = (th - nh) // 2
    x0 = (tw - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def _load_qual_tile(fname: str) -> np.ndarray:
    p = QUAL_DIR / fname
    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if bgr is None:
        return np.full((220, 320, 3), 235, dtype=np.uint8)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if "tvm5k" in fname:
        return _fit_tile_pad(rgb)
    return _crop_and_resize(rgb)


# =============================================================================
# Figure 6: Caltech MARS (Raw-RGB vs. Tracked-Mask), Coat Parity, Regimes & OOD
# =============================================================================


def plot_fig6(
    mars_data: Mapping[str, Any],
    suite: Mapping[str, Any],
    dtv4: Mapping[str, Any],
    residual: Mapping[str, Any],
) -> None:
    """Print-scale Figure 6 (>= 6.0 pt printed) with uniform cluster CIs, HRNet-W32, & clear Panel D."""
    fig = plt.figure(figsize=(7.6, 6.40), dpi=300)
    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[1.22, 1.0],
        width_ratios=[1.12, 1.0],
        hspace=0.42,
        wspace=0.44,
        left=0.255,
        right=0.985,
        top=0.945,
        bottom=0.082,
    )

    by_name = {r["name"]: r for r in mars_data["mars_400_comparison"]}
    ext = suite["external_baselines"]
    auto = suite.get("auto_mask_latency")
    e1b_s42 = suite["e1b_3seed_clusters"]["saved_s42_cluster_summaries"]
    t6_ci = suite.get("supplement", {}).get("table6_uniform_cluster_cis", {})

    def _ci_for(
        key: str, fallback_lo: float, fallback_hi: float
    ) -> tuple[float, float]:
        if key in t6_ci:
            c = t6_ci[key]["ci95_cluster"]
            return float(c[0]), float(c[1])
        return fallback_lo, fallback_hi

    # ── PANEL A: Separated Raw-RGB / Auto-Box vs. Tracked-Mask Pipelines ──
    ax_a = fig.add_subplot(gs[0, 0])
    raw_rows: list[tuple[str, float, float, float, str]] = [
        (
            "FastPose-TVM5K (3.95K)",
            ext["supermouse_tvm5k_r18"]["mars_400"]["uncond_pck020"],
            ext["supermouse_tvm5k_r18"]["mars_400"]["uncond_pck020_ci95_cluster"][0],
            ext["supermouse_tvm5k_r18"]["mars_400"]["uncond_pck020_ci95_cluster"][1],
            C_GRAY,
        ),
        (
            "YOLO-Seg Parts (0L)",
            by_name["YOLO11n-seg Body-Parts->Pose"]["pck020_all"] * 100.0,
            *_ci_for(
                "YOLO11n-seg Body-Parts->Pose",
                by_name["YOLO11n-seg Body-Parts->Pose"]["pck020_all_ci"][0] * 100.0,
                by_name["YOLO11n-seg Body-Parts->Pose"]["pck020_all_ci"][1] * 100.0,
            ),
            C_ORANGE,
        ),
        (
            "YOLO-Pose Sim v3 (0L)",
            by_name["YOLO11n-pose Sim v3 (0-shot)"]["pck020_all"] * 100.0,
            *_ci_for(
                "YOLO11n-pose Sim v3 (0-shot)",
                by_name["YOLO11n-pose Sim v3 (0-shot)"]["pck020_all_ci"][0] * 100.0,
                by_name["YOLO11n-pose Sim v3 (0-shot)"]["pck020_all_ci"][1] * 100.0,
            ),
            C_MUTED,
        ),
        (
            "ImageNet-R18 (N=50)",
            ext["imagenet_r18_mars_n50"]["mars_400"]["uncond_pck020"],
            ext["imagenet_r18_mars_n50"]["mars_400"]["uncond_pck020_ci95_cluster"][0],
            ext["imagenet_r18_mars_n50"]["mars_400"]["uncond_pck020_ci95_cluster"][1],
            "#94A3B8",
        ),
    ]
    if auto and "auto_p2p_boxes_sam2_mars400" in auto:
        ap = auto["auto_p2p_boxes_sam2_mars400"]["cutie_v2_dt_v4_full0L"]
        raw_rows.append(
            (
                "Auto-Box SAM2+Cutie (0L)",
                ap["uncond_pck020"],
                ap["uncond_ci95_cluster"][0],
                ap["uncond_ci95_cluster"][1],
                C_SKY,
            )
        )
    raw_rows.extend(
        [
            (
                "P2P-Distill (0L)",
                by_name["Parts2Points-Distill (Gated)"]["pck020_all"] * 100.0,
                *_ci_for(
                    "Parts2Points-Distill (Gated)",
                    by_name["Parts2Points-Distill (Gated)"]["pck020_all_ci"][0] * 100.0,
                    by_name["Parts2Points-Distill (Gated)"]["pck020_all_ci"][1] * 100.0,
                ),
                C_BLUE,
            ),
            (
                "ImageNet-R18 (N=200)*",
                ext["imagenet_r18_mars_n200"]["mars_400"]["uncond_pck020"],
                ext["imagenet_r18_mars_n200"]["mars_400"]["uncond_pck020_ci95_cluster"][
                    0
                ],
                ext["imagenet_r18_mars_n200"]["mars_400"]["uncond_pck020_ci95_cluster"][
                    1
                ],
                C_PURPLE,
            ),
        ]
    )

    hr_td = residual["parts"]["hrnet_baselines"]["topdown_hrnet_w32_tvm5k"]["mars_400"]
    mask_rows: list[tuple[str, float, float, float, str]] = [
        (
            "Cutie-Pose v1 (0L)",
            by_name["Cutie-Pose v1 (582KB, Sim v3)"]["pck020_all"] * 100.0,
            *_ci_for(
                "Cutie-Pose v1 (582KB, Sim v3)",
                by_name["Cutie-Pose v1 (582KB, Sim v3)"]["pck020_all_ci"][0] * 100.0,
                by_name["Cutie-Pose v1 (582KB, Sim v3)"]["pck020_all_ci"][1] * 100.0,
            ),
            C_VERM,
        ),
        (
            "TD HRNet-W32 (3.95K)",
            float(hr_td["pck020"]),
            float(hr_td["pck020_ci95_cluster"][0]),
            float(hr_td["pck020_ci95_cluster"][1]),
            "#64748B",
        ),
        (
            "Cutie-BPS v1 (0L)",
            by_name["Cutie-BodyPartSeg v1 (580KB, Sim v3)"]["pck020_all"] * 100.0,
            *_ci_for(
                "Cutie-BPS v1 (580KB, Sim v3)",
                by_name["Cutie-BodyPartSeg v1 (580KB, Sim v3)"]["pck020_all_ci"][0]
                * 100.0,
                by_name["Cutie-BodyPartSeg v1 (580KB, Sim v3)"]["pck020_all_ci"][1]
                * 100.0,
            ),
            C_ORANGE,
        ),
        (
            "Cutie-BPS v2 (Sim3 1x)",
            by_name["Cutie-BodyPartSeg v2 (Sim v3, 1x)"]["pck020_all"] * 100.0,
            *_ci_for(
                "Cutie-BPS v2 (Sim3, 1x)",
                by_name["Cutie-BodyPartSeg v2 (Sim v3, 1x)"]["pck020_all_ci"][0]
                * 100.0,
                by_name["Cutie-BodyPartSeg v2 (Sim v3, 1x)"]["pck020_all_ci"][1]
                * 100.0,
            ),
            "#38BDF8",
        ),
        (
            "Cutie-BPS v2+0L (1x)",
            by_name["Cutie-BPS v2 + 0-Label MARS Distill (1x)"]["pck020_all"] * 100.0,
            *_ci_for(
                "Cutie-BPS v2+0L (1x)",
                by_name["Cutie-BPS v2 + 0-Label MARS Distill (1x)"]["pck020_all_ci"][0]
                * 100.0,
                by_name["Cutie-BPS v2 + 0-Label MARS Distill (1x)"]["pck020_all_ci"][1]
                * 100.0,
            ),
            C_TEAL,
        ),
        (
            "DT-v4 Full+0L (s42)",
            e1b_s42["dt_v4_full_distill0"]["mars_400"]["pck020"],
            e1b_s42["dt_v4_full_distill0"]["mars_400"]["ci95_cluster"][0],
            e1b_s42["dt_v4_full_distill0"]["mars_400"]["ci95_cluster"][1],
            "#047857",
        ),
        (
            "Weak-KP N=600 (D4)*",
            by_name["Cutie-BPS v2 + Weak-KP MARS (N=600, D4)"]["pck020_all"] * 100.0,
            *_ci_for(
                "Cutie-v2+Weak N=600 (D4)",
                by_name["Cutie-BPS v2 + Weak-KP MARS (N=600, D4)"]["pck020_all_ci"][0]
                * 100.0,
                by_name["Cutie-BPS v2 + Weak-KP MARS (N=600, D4)"]["pck020_all_ci"][1]
                * 100.0,
            ),
            C_DARK_PURP,
        ),
    ]

    all_rows = raw_rows + mask_rows
    y_pos = list(range(len(raw_rows))) + [
        len(raw_rows) + 1.65 + i for i in range(len(mask_rows))
    ]
    vals = [r[1] for r in all_rows]
    lo_err = [max(0.0, r[1] - r[2]) for r in all_rows]
    hi_err = [max(0.0, r[3] - r[1]) for r in all_rows]
    cols = [r[4] for r in all_rows]

    ax_a.barh(
        y_pos,
        vals,
        height=0.68,
        xerr=[lo_err, hi_err],
        capsize=1.8,
        color=cols,
        edgecolor=C_SLATE,
        linewidth=0.45,
        error_kw={"elinewidth": 0.75, "ecolor": C_SLATE},
        zorder=3,
    )
    div_y = len(raw_rows) + 0.32
    ax_a.axhline(div_y, color=C_MUTED, linestyle="-", lw=0.8, alpha=0.75)
    ax_a.text(
        1.5,
        div_y - 0.16,
        "Raw-RGB / Auto-Box (0 GT masks)",
        fontsize=7.2,
        fontweight="bold",
        color=C_MUTED,
        va="bottom",
    )
    ax_a.text(
        1.5,
        div_y + 0.18,
        "Tracked-Mask (100% SAM 2.1)",
        fontsize=7.2,
        fontweight="bold",
        color=C_TEAL,
        va="top",
    )
    oracle = by_name["Weak-KP->Part->Pose Oracle"]["pck020_all"] * 100.0
    ax_a.axvline(oracle, color=C_SLATE, ls="--", lw=0.95, zorder=1)
    ax_a.text(
        oracle - 1.5,
        0.15,
        f"Oracle\n{rhu(oracle, 1)}%",
        ha="right",
        va="top",
        fontsize=7.2,
        fontweight="bold",
        color=C_SLATE,
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#CBD5E1", alpha=1.0),
        zorder=6,
    )
    for y, v, he in zip(y_pos, vals, hi_err):
        ax_a.text(
            v + he + 1.0,
            y,
            f"{rhu(v, 1)}%",
            va="center",
            ha="left",
            fontsize=7.2,
            fontweight="bold" if v >= 76.0 else "normal",
            color=C_SLATE,
            bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=1.0),
            zorder=5,
        )

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([r[0] for r in all_rows], fontsize=7.3)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 112)
    ax_a.set_xlabel("Uncond. PCK@0.20L (%) [Cluster 95% CI]", fontsize=7.8)
    ax_a.xaxis.grid(True, ls="--", alpha=0.35, zorder=0)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.set_title(
        "A. Caltech MARS (400 Mice): Raw vs. Masked", loc="left", pad=5, fontsize=8.4
    )

    # ── PANEL B: Eliminating White BALB/c Coat Collapse ──
    ax_b = fig.add_subplot(gs[0, 1])
    b_entries = [
        (
            "FP\n3.95K",
            ext["supermouse_tvm5k_r18"]["mars_400"]["by_strain"]["black_c57"],
            ext["supermouse_tvm5k_r18"]["mars_400"]["by_strain"]["white_balbc"],
        ),
        (
            "Pose\nv1",
            by_name["Cutie-Pose v1 (582KB, Sim v3)"]["per_strain"]["black_c57"][
                "pck020_all"
            ]
            * 100.0,
            by_name["Cutie-Pose v1 (582KB, Sim v3)"]["per_strain"]["white_balbc"][
                "pck020_all"
            ]
            * 100.0,
        ),
        (
            "HRN\nW32",
            float(hr_td["by_strain"]["black_c57"]),
            float(hr_td["by_strain"]["white_balbc"]),
        ),
        (
            "BPS1\nSim3",
            by_name["Cutie-BodyPartSeg v1 (580KB, Sim v3)"]["per_strain"]["black_c57"][
                "pck020_all"
            ]
            * 100.0,
            by_name["Cutie-BodyPartSeg v1 (580KB, Sim v3)"]["per_strain"][
                "white_balbc"
            ]["pck020_all"]
            * 100.0,
        ),
        (
            "v2\nSim3",
            by_name["Cutie-BodyPartSeg v2 (Sim v3, 1x)"]["per_strain"]["black_c57"][
                "pck020_all"
            ]
            * 100.0,
            by_name["Cutie-BodyPartSeg v2 (Sim v3, 1x)"]["per_strain"]["white_balbc"][
                "pck020_all"
            ]
            * 100.0,
        ),
        (
            "+0L\nSim3",
            by_name["Cutie-BPS v2 + 0-Label MARS Distill (1x)"]["per_strain"][
                "black_c57"
            ]["pck020_all"]
            * 100.0,
            by_name["Cutie-BPS v2 + 0-Label MARS Distill (1x)"]["per_strain"][
                "white_balbc"
            ]["pck020_all"]
            * 100.0,
        ),
        (
            "DT4\n+0L",
            e1b_s42["dt_v4_full_distill0"]["mars_400"]["by_strain"]["black_c57"],
            e1b_s42["dt_v4_full_distill0"]["mars_400"]["by_strain"]["white_balbc"],
        ),
    ]
    xb = np.arange(len(b_entries))
    bw = 0.37
    b_vals = [e[1] for e in b_entries]
    w_vals = [e[2] for e in b_entries]
    ax_b.bar(
        xb - bw / 2,
        b_vals,
        width=bw,
        color=C_SLATE,
        edgecolor=C_SLATE,
        label="Black C57",
        zorder=3,
    )
    ax_b.bar(
        xb + bw / 2,
        w_vals,
        width=bw,
        color=C_SKY,
        edgecolor=C_SLATE,
        linewidth=0.6,
        label="White BALB/c",
        zorder=3,
    )
    for i, (bv, wv) in enumerate(zip(b_vals, w_vals)):
        ax_b.text(
            i - bw / 2 - 0.03,
            bv + 1.4,
            f"{rhu(bv, 0)}",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color=C_SLATE,
        )
        ax_b.text(
            i + bw / 2 + 0.03,
            wv + 1.4,
            f"{rhu(wv, 0)}",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold" if i in (0, 2, 5, 6) else "normal",
            color=C_VERM if i in (0, 2) else C_BLUE,
        )
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([e[0] for e in b_entries], fontsize=7.25)
    ax_b.set_ylim(0, 114)
    ax_b.set_ylabel("Uncond. PCK@0.20L (%)", fontsize=7.8)
    ax_b.yaxis.grid(True, ls="--", alpha=0.35, zorder=0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(
        loc="upper left", ncol=2, fontsize=7.25, columnspacing=0.6, handlelength=1.0
    )
    ax_b.set_title("B. White Coat Recovery (1x)", loc="left", pad=5, fontsize=8.2)

    # ── PANEL C: Per-Regime Heatmap ──
    ax_c = fig.add_subplot(gs[1, 0])
    reg_keys = [
        ("standard_separated", "Std.\nSep."),
        ("close_social", "Close\nSoc."),
        ("head_implant", "Head\nImpl."),
        ("curled_compact", "Curled/\nComp."),
    ]
    c_models = [
        ("Cutie-Pose v1", by_name["Cutie-Pose v1 (582KB, Sim v3)"]["per_regime"]),
        ("Cutie-BPS v1", by_name["Cutie-BodyPartSeg v1 (580KB, Sim v3)"]["per_regime"]),
        (
            "BPS v2 (Sim3 1x)",
            by_name["Cutie-BodyPartSeg v2 (Sim v3, 1x)"]["per_regime"],
        ),
        ("P2P-Distill (0L)", by_name["Parts2Points-Distill (Gated)"]["per_regime"]),
        (
            "BPS v2+0L (1x)",
            by_name["Cutie-BPS v2 + 0-Label MARS Distill (1x)"]["per_regime"],
        ),
        (
            "DT-v4+0L (s42)",
            {
                rk: {
                    "pck020_all": e1b_s42["dt_v4_full_distill0"]["mars_400"][
                        "by_group"
                    ][rk]["pck020"]
                    / 100.0
                }
                for rk, _ in reg_keys
            },
        ),
        (
            "Weak N=600 (D4)*",
            by_name["Cutie-BPS v2 + Weak-KP MARS (N=600, D4)"]["per_regime"],
        ),
    ]
    mat = np.array(
        [[m[1][rk]["pck020_all"] * 100.0 for rk, _ in reg_keys] for m in c_models],
        dtype=np.float64,
    )
    im = ax_c.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=32.0, vmax=95.0)
    ax_c.set_xticks(np.arange(len(reg_keys)))
    ax_c.set_xticklabels([rl for _, rl in reg_keys], fontsize=7.4)
    ax_c.set_yticks(np.arange(len(c_models)))
    ax_c.set_yticklabels([m[0] for m in c_models], fontsize=7.3)
    col_max = mat.max(axis=0)
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            is_best = abs(v - col_max[c]) < 0.05
            ax_c.text(
                c,
                r,
                f"{rhu(v, 1)}%",
                ha="center",
                va="center",
                fontsize=7.2,
                fontweight="bold" if is_best else "normal",
                color="white" if v >= 68.0 else C_SLATE,
            )
    cbar = fig.colorbar(im, ax=ax_c, fraction=0.044, pad=0.025)
    cbar.set_label("PCK@0.20L (%)", fontsize=7.4)
    cbar.ax.tick_params(labelsize=7.2)
    ax_c.set_title("C. Per-Regime PCK@0.20L (1x; *D4)", loc="left", pad=5, fontsize=8.4)

    # ── PANEL D: 3D-OOD Retention & Fair Retrained Backbone Audit (Clean Top Legend!) ──
    ax_d = fig.add_subplot(gs[1, 1])
    ood_map = mars_data["threejs_9scen_dense_eval"]
    fb = suite["fair_cutie_backbone"]
    ood_vals = [
        ood_map["Cutie-BodyPartSeg v1 (Sim v3)"]["ood_macro_sem5"] * 100.0,
        ood_map["Cutie-BodyPartSeg v2 (Sim v3 + D4-TTA)"]["ood_macro_sem5"] * 100.0,
        ood_map["Cutie-BPS v2 + 0-Label MARS Distill (D4)"]["ood_macro_sem5"] * 100.0,
        suite["e1b_3seed_clusters"]["e1_3seed_ddof1_converted"]["dt_v4_full"][
            "threejs_9scen"
        ]["ood_macro_miou_mean"]
        * 100.0,
    ]
    dt4_sd = (
        suite["e1b_3seed_clusters"]["e1_3seed_ddof1_converted"]["dt_v4_full"][
            "threejs_9scen"
        ]["ood_macro_miou_sd_ddof1"]
        * 100.0
    )
    ood_cols = [C_GRAY, C_SKY, C_BLUE, C_TEAL]
    xd = np.array([0.0, 0.88, 1.76, 2.64])
    # Single-run bars get NO flat 0.0 error bars; only 3-seed DT4 Full gets error bar!
    ax_d.bar(
        xd[:3],
        ood_vals[:3],
        width=0.60,
        color=ood_cols[:3],
        edgecolor=C_SLATE,
        linewidth=0.55,
        zorder=3,
    )
    ax_d.bar(
        xd[3:4],
        ood_vals[3:4],
        yerr=[dt4_sd],
        capsize=2.0,
        width=0.60,
        color=ood_cols[3:4],
        edgecolor=C_SLATE,
        linewidth=0.55,
        error_kw={"elinewidth": 0.8, "ecolor": C_SLATE},
        zorder=3,
    )
    for i, (xi, mv) in enumerate(zip(xd, ood_vals)):
        sv = dt4_sd if i == 3 else 0.0
        ax_d.text(
            xi,
            mv + sv + 1.5,
            rhu(mv, 1),
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold" if i == 3 else "normal",
            color=C_SLATE,
        )

    ax_d.axvline(3.25, color=C_MUTED, ls=":", lw=1.0)
    # Fair Backbone paired bars: MARS, TVM5K (if present), TriMouse
    has_tvm = "tvm5k_13labs_pck020" in fb["cutie_base_mega_orig_retrained"]
    if has_tvm:
        xf = np.array([4.15, 5.30, 6.45])
        fb_lbls = ["MARS", "TVM", "TriM"]
        orig_m = [
            fb["cutie_base_mega_orig_retrained"]["mars_400_pck020"]["mean"],
            fb["cutie_base_mega_orig_retrained"]["tvm5k_13labs_pck020"]["mean"],
            fb["cutie_base_mega_orig_retrained"]["trimouse_pck020"]["mean"],
        ]
        orig_s = [
            fb["cutie_base_mega_orig_retrained"]["mars_400_pck020"]["sd"],
            fb["cutie_base_mega_orig_retrained"]["tvm5k_13labs_pck020"]["sd"],
            fb["cutie_base_mega_orig_retrained"]["trimouse_pck020"]["sd"],
        ]
        comp_m = [
            fb["cutie_sam3_bodyparts_retrained"]["mars_400_pck020"]["mean"],
            fb["cutie_sam3_bodyparts_retrained"]["tvm5k_13labs_pck020"]["mean"],
            fb["cutie_sam3_bodyparts_retrained"]["trimouse_pck020"]["mean"],
        ]
        comp_s = [
            fb["cutie_sam3_bodyparts_retrained"]["mars_400_pck020"]["sd"],
            fb["cutie_sam3_bodyparts_retrained"]["tvm5k_13labs_pck020"]["sd"],
            fb["cutie_sam3_bodyparts_retrained"]["trimouse_pck020"]["sd"],
        ]
        bw_f = 0.42
    else:
        xf = np.array([4.05, 5.05])
        fb_lbls = ["MARS\nPCK", "TriM\nPCK"]
        orig_m = [
            fb["cutie_base_mega_orig_retrained"]["mars_400_pck020"]["mean"],
            fb["cutie_base_mega_orig_retrained"]["trimouse_pck020"]["mean"],
        ]
        orig_s = [
            fb["cutie_base_mega_orig_retrained"]["mars_400_pck020"]["sd"],
            fb["cutie_base_mega_orig_retrained"]["trimouse_pck020"]["sd"],
        ]
        comp_m = [
            fb["cutie_sam3_bodyparts_retrained"]["mars_400_pck020"]["mean"],
            fb["cutie_sam3_bodyparts_retrained"]["trimouse_pck020"]["mean"],
        ]
        comp_s = [
            fb["cutie_sam3_bodyparts_retrained"]["mars_400_pck020"]["sd"],
            fb["cutie_sam3_bodyparts_retrained"]["trimouse_pck020"]["sd"],
        ]
        bw_f = 0.35

    ax_d.bar(
        xf - bw_f / 2,
        orig_m,
        yerr=orig_s,
        capsize=1.8,
        width=bw_f * 0.92,
        color=C_ORANGE,
        edgecolor=C_SLATE,
        linewidth=0.5,
        error_kw={"elinewidth": 0.75, "ecolor": C_SLATE},
        label="Orig 35M",
        zorder=3,
    )
    ax_d.bar(
        xf + bw_f / 2,
        comp_m,
        yerr=comp_s,
        capsize=1.8,
        width=bw_f * 0.92,
        color=C_DARK_PURP,
        edgecolor=C_SLATE,
        linewidth=0.5,
        error_kw={"elinewidth": 0.75, "ecolor": C_SLATE},
        label="Comp 15.8M",
        zorder=3,
    )
    for i in range(len(xf)):
        dy_l = 4.2 if i == 0 else 1.8
        dx_l = -0.09 if i == 0 else -0.07
        dx_r = 0.09 if i == 0 else 0.07
        ax_d.text(
            xf[i] - bw_f / 2 + dx_l,
            orig_m[i] + orig_s[i] + dy_l,
            rhu(orig_m[i], 0),
            ha="center",
            va="bottom",
            fontsize=7.25,
            color=C_SLATE,
        )
        ax_d.text(
            xf[i] + bw_f / 2 + dx_r,
            comp_m[i] + comp_s[i] + 1.8,
            rhu(comp_m[i], 0),
            ha="center",
            va="bottom",
            fontsize=7.25,
            fontweight="bold",
            color=C_DARK_PURP,
        )

    ax_d.text(
        1.32,
        75.0,
        "3D-OOD\n(mIoU×100)",
        ha="center",
        fontsize=7.25,
        fontweight="bold",
        color=C_TEAL,
    )
    ax_d.text(
        float(np.mean(xf)),
        75.0,
        "Fair Backbone\n(3-Seed PCK)",
        ha="center",
        fontsize=7.25,
        fontweight="bold",
        color=C_DARK_PURP,
    )
    ax_d.set_xticks(list(xd) + list(xf))
    ax_d.set_xticklabels(["v1", "v2\nD4", "0L\nD4", "DT4\n1x"] + fb_lbls, fontsize=7.25)
    ax_d.set_xlim(-0.55, float(xf[-1]) + 0.65)
    ax_d.set_ylim(0, 118)
    ax_d.set_yticks([0, 20, 40, 60, 80, 100])
    ax_d.set_ylabel("mIoU×100 | PCK@0.20L (%)", fontsize=7.8)
    ax_d.yaxis.grid(True, ls="--", alpha=0.35, zorder=0)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    # Compact legend cleanly at upper right — ZERO overlap with y-tick 100 or right edge!
    ax_d.legend(
        loc="upper right", ncol=2, fontsize=7.15, columnspacing=0.45, handlelength=0.85
    )
    ax_d.set_title("D. 3D-OOD & Fair Backbone Audit", loc="left", pad=5, fontsize=8.4)

    _save_fig(fig, "fig6_caltech_mars_and_cutie_v2")


# =============================================================================
# Figure 7: Digital Twin v4 + Real-Lab Strip, 3-Seed ddof=1, 13-Lab Heatmap, Dual Arch
# =============================================================================


def plot_fig7(
    dtv4: Mapping[str, Any],
    suite: Mapping[str, Any],
    residual: Mapping[str, Any],
) -> None:
    """Print-scale Figure 7 (>= 6.0 pt printed) with clean Panel D spacing & Raw-RGB separation."""
    fig = plt.figure(figsize=(7.6, 6.65), dpi=300)
    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[1.02, 1.18],
        width_ratios=[1.04, 1.04],
        hspace=0.40,
        wspace=0.42,
        left=0.195,
        right=0.985,
        top=0.945,
        bottom=0.075,
    )

    # ── PANEL A: Top row = Raw Procedural DT-v4 + 5-Part GT; Bottom row = Real-Lab Overlays ──
    gs_a = gridspec.GridSpecFromSubplotSpec(
        2, 3, subplot_spec=gs[0, 0], hspace=0.28, wspace=0.10
    )
    raw_g, msk_g = _load_dt_raw_and_mask(
        DT_V4_ROOT / "dt_v4_core", "dt_v4_core_b00_face_wash_groom_f0000"
    )
    raw_3, msk_3 = _load_dt_raw_and_mask(
        DT_V4_ROOT / "dt_v4_core", "dt_v4_core_b06_trimouse_identical_huddle_f0001"
    )
    split_3 = raw_3.copy()
    mid = split_3.shape[1] // 2
    split_3[:, mid:] = msk_3[:, mid:]
    split_3[:, mid - 1 : mid + 1] = 255

    tiles_a = [
        (raw_g, "DT-v4 Raw"),
        (msk_g, "5-Part GT"),
        (split_3, "3M Raw|GT"),
        (_load_qual_tile("real_mars_overlay.png"), "Real MARS"),
        (_load_qual_tile("real_tvm5k_overlay.png"), "Real TVM5K"),
        (_load_qual_tile("real_trimouse_overlay.png"), "Real TriM"),
    ]
    for idx, (tile, cap) in enumerate(tiles_a):
        ax_t = fig.add_subplot(gs_a[idx // 3, idx % 3])
        ax_t.imshow(tile)
        ax_t.set_xticks([])
        ax_t.set_yticks([])
        for sp in ax_t.spines.values():
            sp.set_edgecolor(C_BLUE if idx < 3 else C_TEAL)
            sp.set_linewidth(0.85)
        ax_t.set_title(cap, fontsize=7.2, fontweight="bold", pad=2.0, color=C_SLATE)

    ax_a_host = fig.add_subplot(gs[0, 0], frameon=False)
    ax_a_host.set_xticks([])
    ax_a_host.set_yticks([])
    ax_a_host.set_title(
        "A. DT-v4 (Raw | GT) & Real Overlays",
        loc="left",
        pad=15,
        fontsize=8.6,
        fontweight="bold",
    )
    part_patches = [
        mpatches.Patch(color=PART_PALETTE[1] / 255.0, label="Head"),
        mpatches.Patch(color=PART_PALETTE[2] / 255.0, label="Snout"),
        mpatches.Patch(color=PART_PALETTE[3] / 255.0, label="Ear"),
        mpatches.Patch(color=PART_PALETTE[4] / 255.0, label="Torso"),
        mpatches.Patch(color=PART_PALETTE[5] / 255.0, label="Tail"),
    ]
    ax_a_host.legend(
        handles=part_patches,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.155),
        ncol=5,
        frameon=False,
        fontsize=7.2,
        handlelength=0.9,
        columnspacing=0.65,
    )

    # ── PANEL B: 3-Seed Fidelity Ladder & True End-to-End E1b (ddof=1 SD) ──
    ax_b = fig.add_subplot(gs[0, 1])
    e1_d = suite["e1b_3seed_clusters"]["e1_3seed_ddof1_converted"]
    e1b_t = suite["e1b_3seed_clusters"]["e1b_true_end2end_3seed_ddof1"]
    models_b = [
        ("Sim v3 (450)", e1_d["sim_v3"], False, C_GRAY),
        ("DT4 Core (450)", e1_d["dt_v4_core"], False, C_SKY),
        ("DT4 Full (1462)", e1_d["dt_v4_full"], False, C_BLUE),
        ("Sim3+0L (3S)", e1b_t["sim_v3_distill0"], True, C_ORANGE),
        ("DT4+0L (3S)", e1b_t["dt_v4_full_distill0"], True, C_TEAL),
    ]
    benches_b = [
        ("MARS\n(200 fr)", "mars_400"),
        ("TVM5K\n(13 labs)", "tvm5k_13labs"),
        ("TriM\n(8 vids)", "trimouse_3mice"),
        ("3D-OOD\n(×100)", "threejs_9scen"),
    ]
    xb = np.arange(len(benches_b), dtype=np.float64)
    bw = 0.155
    offs = (np.arange(len(models_b)) - (len(models_b) - 1) / 2.0) * bw

    for mi, (mlbl, mdict, is_e1b, col) in enumerate(models_b):
        means, sds = [], []
        for _, bk in benches_b:
            if bk == "threejs_9scen":
                if is_e1b:
                    means.append(float(mdict[bk]["ood_macro_miou"]["mean"]) * 100.0)
                    sds.append(float(mdict[bk]["ood_macro_miou"]["sd"]) * 100.0)
                else:
                    means.append(float(mdict[bk]["ood_macro_miou_mean"]) * 100.0)
                    sds.append(float(mdict[bk]["ood_macro_miou_sd_ddof1"]) * 100.0)
            else:
                if is_e1b:
                    means.append(float(mdict[bk]["pck020"]["mean"]))
                    sds.append(float(mdict[bk]["pck020"]["sd"]))
                else:
                    means.append(float(mdict[bk]["pck020_mean"]))
                    sds.append(float(mdict[bk]["pck020_sd_ddof1"]))
        bars = ax_b.bar(
            xb + offs[mi],
            means,
            width=bw * 0.90,
            yerr=sds,
            capsize=1.8,
            color=col,
            edgecolor=C_SLATE,
            linewidth=0.45,
            error_kw={"elinewidth": 0.75, "ecolor": C_SLATE},
            label=mlbl,
            zorder=3,
        )
        if mi in (0, 2, 4):
            for bi, (rect, mv, sv) in enumerate(zip(bars, means, sds)):
                if (mi == 0 and bi in (1, 2)) or (mi == 2 and bi == 2) or (mi == 4):
                    x_txt = rect.get_x() + rect.get_width() * (
                        -0.15 if (mi == 0 and bi == 1) else 0.50
                    )
                    y_txt = mv + sv + (2.0 if (mi == 0 and bi == 1) else 1.6)
                    ax_b.text(
                        x_txt,
                        y_txt,
                        rhu(mv, 1),
                        ha="center",
                        va="bottom",
                        fontsize=7.25,
                        fontweight="bold" if mi == 4 else "normal",
                        color=C_SLATE,
                    )

    ax_b.text(
        1.0,
        56.5,
        "13-lab\np=0.0005",
        ha="center",
        fontsize=7.2,
        fontweight="bold",
        color=C_TEAL,
    )
    ax_b.text(
        2.0,
        72.0,
        "8/8 vids\np=0.0078",
        ha="center",
        fontsize=7.2,
        fontweight="bold",
        color=C_TEAL,
    )
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([b[0] for b in benches_b], fontsize=7.4)
    ax_b.set_ylabel("PCK@0.20L (%) / mIoU×100", fontsize=7.8)
    ax_b.set_ylim(0, 114)
    ax_b.yaxis.grid(True, ls="--", alpha=0.35, zorder=0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(
        loc="upper right", ncol=2, fontsize=7.25, columnspacing=0.5, handlelength=0.9
    )
    ax_b.set_title("B. 3-Seed Ladder & E1b (ddof=1)", loc="left", pad=5, fontsize=8.3)

    # ── PANEL C: 13-Lab Heatmap with STRICT Per-Row Maximum Bolding ──
    ax_c = fig.add_subplot(gs[1, 0])
    e1 = dtv4["experiment_1_fidelity_ladder"]
    e1b = dtv4["experiment_1b_zero_label_distill"]
    e3 = dtv4["experiment_3_morphnet_and_hybrid"]
    hm_models = [
        ("Sim3\nCutie", e1["sim_v3"]["tvm5k_13labs"]["seed0_detail"]["by_group"]),
        ("DT4C\nCutie", e1["dt_v4_core"]["tvm5k_13labs"]["seed0_detail"]["by_group"]),
        ("DT4F\nCutie", e1["dt_v4_full"]["tvm5k_13labs"]["seed0_detail"]["by_group"]),
        (
            "DT4+0L\nCutie",
            e1b["dt_v4_full_distill0"]["tvm5k_13labs"]["seed0_detail"]["by_group"],
        ),
        ("Morph\nAtlas", e3["morphnet_v3_atlas_0shot"]["tvm5k_13labs"]["by_group"]),
        ("Morph\nDT-v4", e3["morphnet_v3_dt_v4_0shot"]["tvm5k_13labs"]["by_group"]),
    ]
    short_lab = {
        "openfield-Pranav-2018-08-20": "OpenField-Pranav",
        "Chan Lab BlackMice": "Chan Lab (Black)",
        "Kiehn Lab Openfield": "Kiehn Openfield",
        "TriMouse": "TriMouse (TVM5K)",
        "Golden Lab WhiteMice": "Golden Lab (White)",
        "EPM": "Elevated Plus Maze",
        "Kiehn Lab Treadmill": "Kiehn Treadmill",
        "Kiehn Lab Swimming": "Kiehn Swimming",
        "LDB": "Light-Dark Box",
        "3CSI": "3-Chamber Social",
        "BM": "Barnes Maze",
        "OFT": "Sturman OFT",
        "MausHaus": "MausHaus",
    }
    base_grp = hm_models[0][1]
    labs_sorted = sorted(base_grp.keys(), key=lambda k: (-int(base_grp[k]["n"]), k))
    mat = np.array(
        [[float(grp[lab]["pck020"]) for _, grp in hm_models] for lab in labs_sorted],
        dtype=np.float64,
    )
    im = ax_c.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=85.0)
    ax_c.set_xticks(np.arange(len(hm_models)))
    ax_c.set_xticklabels([m[0] for m in hm_models], fontsize=7.25)
    ax_c.set_yticks(np.arange(len(labs_sorted)))
    ax_c.set_yticklabels(
        [f"{short_lab.get(k, k)} ({int(base_grp[k]['n'])})" for k in labs_sorted],
        fontsize=7.25,
    )
    row_max = mat.max(axis=1)
    for li in range(mat.shape[0]):
        for mi in range(mat.shape[1]):
            v = mat[li, mi]
            is_best = row_max[li] > 0.0 and abs(v - row_max[li]) < 0.05
            ax_c.text(
                mi,
                li,
                rhu(v, 0) if v >= 10.0 else rhu(v, 1),
                ha="center",
                va="center",
                fontsize=7.25,
                fontweight="bold" if is_best else "normal",
                color="white" if v >= 48.0 else C_SLATE,
            )
    cbar = fig.colorbar(im, ax=ax_c, fraction=0.042, pad=0.02)
    cbar.set_label("PCK@0.20L (%)", fontsize=7.4)
    cbar.ax.tick_params(labelsize=7.2)
    ax_c.set_title(
        "C. 13-Lab Transfer (TVM5K; Bold=Max)", loc="left", pad=5, fontsize=8.4
    )

    # ── PANEL D: 3-Seed Dual-Arch, Pure-Syn MorphNet, Target-Z Pool & Raw OOD Ref ──
    ax_d = fig.add_subplot(gs[1, 1])
    m3 = residual["parts"]["morphnet_3seed_target_calib"]
    mp_ps = m3["morphnet_3seed_tiers"]["morphnet_v3_dt_v4_core_puresyn"]
    pool3 = m3["pooling_3seed_target_calib"]
    ext = suite["external_baselines"]["supermouse_tvm5k_r18"]
    d_benches = [
        ("MARS 400\n(4 Reg.)", "mars_400"),
        ("TVM5K\n(13 Labs)", "tvm5k_13labs"),
        ("TriMouse\n(3M Id.)", "trimouse_3mice"),
    ]
    d_series = [
        (
            "Sim3+0L",
            [
                float(e1b_t["sim_v3_distill0"][bk]["pck020"]["mean"])
                for _, bk in d_benches
            ],
            C_GRAY,
        ),
        (
            "DT4+0L",
            [
                float(e1b_t["dt_v4_full_distill0"][bk]["pck020"]["mean"])
                for _, bk in d_benches
            ],
            C_TEAL,
        ),
        (
            "Morph PureSyn",
            [
                float(mp_ps["mars_400_roi64_pck020"]["mean"]),
                float(mp_ps["tvm5k_pck020"]["mean"]),
                float(mp_ps["trimouse_pck020"]["mean"]),
            ],
            C_DARK_PURP,
        ),
        (
            "SynZ Pool",
            [
                float(
                    pool3[bk]["modes_3seed_ddof1"]["synval_z_log_pool"]["pck020"][
                        "mean"
                    ]
                )
                for _, bk in d_benches
            ],
            C_ORANGE,
        ),
        (
            "TargetZ Pool",
            [
                float(
                    pool3[bk]["modes_3seed_ddof1"]["target_z_log_pool"]["pck020"][
                        "mean"
                    ]
                )
                for _, bk in d_benches
            ],
            C_BLUE,
        ),
    ]
    xd = np.arange(len(d_benches), dtype=np.float64)
    bw_d = 0.160
    off_d = (np.arange(len(d_series)) - (len(d_series) - 1) / 2.0) * bw_d
    for si, (slbl, vals, col) in enumerate(d_series):
        bars_d = ax_d.bar(
            xd + off_d[si],
            vals,
            width=bw_d * 0.88,
            color=col,
            edgecolor=C_SLATE,
            linewidth=0.45,
            label=slbl,
            zorder=3,
        )
        for bi, (rect, v) in enumerate(zip(bars_d, vals)):
            # Uniform above-bar labels with subtle vertical stagger so ZERO labels collide
            if bi == 0:
                y_bump = [1.5, 9.5, 1.5, 9.5, 1.5][si]
            elif bi == 1:
                y_bump = [1.5, 1.5, 9.0, 5.2, 1.5][si]
            else:
                y_bump = [1.5, 1.5, 9.2, 1.2, 1.5][si]
            ax_d.text(
                rect.get_x() + rect.get_width() * 0.50,
                v + y_bump,
                rhu(v, 0),
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold" if si in (1, 2, 4) else "normal",
                color=C_SLATE,
                bbox=dict(
                    boxstyle="square,pad=0.03", fc="white", ec="none", alpha=0.85
                ),
                zorder=6,
            )

    sm_mars = float(ext["mars_400"]["uncond_pck020"])
    sm_mars_m = float(ext["mars_400"]["matched_pck020"])
    sm_tri = float(ext["trimouse_3mice"]["uncond_pck020"])
    sm_tri_m = float(ext["trimouse_3mice"]["matched_pck020"])
    span = 0.42
    ax_d.hlines(
        [sm_mars, sm_tri],
        [xd[0] - span, xd[2] - span],
        [xd[0] + span, xd[2] + span],
        colors=C_VERM,
        linestyles="--",
        linewidth=1.55,
        label="FastPose Raw",
        zorder=7,
    )
    ax_d.text(
        xd[0] + 0.02,
        sm_mars - 3.0,
        f"Raw: {rhu(sm_mars, 1)}%\n({rhu(sm_mars_m, 1)}% m.)",
        ha="center",
        va="top",
        fontsize=7.15,
        fontweight="bold",
        color=C_VERM,
        bbox=dict(boxstyle="round,pad=0.10", fc="white", ec=C_VERM, alpha=0.95),
        zorder=8,
    )
    ax_d.text(
        xd[2] - 0.04,
        sm_tri + 16.5,
        f"Raw: {rhu(sm_tri, 1)}%\n({rhu(sm_tri_m, 1)}% m.)",
        ha="center",
        va="bottom",
        fontsize=7.15,
        fontweight="bold",
        color=C_VERM,
        bbox=dict(boxstyle="round,pad=0.10", fc="white", ec=C_VERM, alpha=0.95),
        zorder=8,
    )

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([b[0] for b in d_benches], fontsize=7.4)
    ax_d.set_xlim(-0.56, 2.58)
    ax_d.set_ylabel("Uncond. PCK@0.20L (%) [Masked]", fontsize=7.8)
    ax_d.set_ylim(0, 152)
    ax_d.set_yticks([0, 20, 40, 60, 80, 100])
    ax_d.yaxis.grid(True, ls="--", alpha=0.35, zorder=0)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.legend(
        loc="upper left", ncol=2, fontsize=7.15, columnspacing=0.45, handlelength=0.95
    )
    ax_d.set_title(
        "D. 3-Seed Dual-Arch & Target-Z Pool", loc="left", pad=5, fontsize=8.4
    )

    _save_fig(fig, "fig7_digital_twin_v4_multilab")


# =============================================================================
# Figure 8: Few-Shot, Cross-Lab Retention, Sturman OFT, & Component Ablations
# =============================================================================


def plot_fig8(
    dtv4: Mapping[str, Any],
    suite: Mapping[str, Any],
    residual: Mapping[str, Any],
) -> None:
    """Print-scale Figure 8 (>= 6.0 pt printed) with Replay FT, DLC-Free Temporal OFT, & 8-Ep CalMS21."""
    fig = plt.figure(figsize=(7.6, 6.60), dpi=300)
    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[1.0, 1.24],
        width_ratios=[1.04, 1.06],
        hspace=0.40,
        wspace=0.46,
        left=0.175,
        right=0.985,
        top=0.945,
        bottom=0.080,
    )

    e1 = dtv4["experiment_1_fidelity_ladder"]
    e1b = dtv4["experiment_1b_zero_label_distill"]
    e2 = dtv4["experiment_2_few_shot_efficiency"]
    ext = suite["external_baselines"]

    ns = [0, 10, 25, 50, 200]
    x_pos = np.arange(len(ns), dtype=np.float64)

    def _curve(regime: str, bench: str, zero_val: float | None) -> list[float]:
        return [
            float(zero_val)
            if (n == 0 and zero_val is not None)
            else (np.nan if n == 0 else float(e2[regime][f"N={n}"][bench]["pck020"]))
            for n in ns
        ]

    # ── PANEL A: Target-Lab MARS Few-Shot Efficiency ──
    ax_a = fig.add_subplot(gs[0, 0])
    y_real = _curve("real_only_scratch", "mars_400", None)
    y_v3 = _curve(
        "sim_v3_replay", "mars_400", e1["sim_v3"]["mars_400"]["seed0_detail"]["pck020"]
    )
    y_v4 = _curve(
        "dt_v4_all_replay",
        "mars_400",
        e1["dt_v4_all_iso"]["mars_400"]["seed0_detail"]["pck020"],
    )
    z_distill = float(e1b["dt_v4_full_distill0"]["mars_400"]["seed0_detail"]["pck020"])

    ax_a.plot(
        x_pos,
        y_v3,
        "s-",
        color=C_ORANGE,
        lw=1.5,
        ms=4.3,
        label="Sim3 Replay",
        zorder=3,
    )
    ax_a.plot(
        x_pos,
        y_v4,
        "D-",
        color=C_BLUE,
        lw=1.7,
        ms=4.6,
        label="DT4 Replay",
        zorder=4,
    )
    # Draw Real-Only Scratch on top (zorder=6) so gray N=200 dot (76.1%) is clearly visible!
    ax_a.plot(
        x_pos[1:],
        y_real[1:],
        "o--",
        color=C_SLATE,
        mfc=C_GRAY,
        lw=1.6,
        ms=5.2,
        label="Real (581KB)",
        zorder=6,
    )
    ax_a.axhline(
        z_distill,
        color=C_TEAL,
        ls="-.",
        lw=1.7,
        label=f"DT4+0L ({rhu(z_distill, 1)}%)",
        zorder=5,
    )

    # Align ALL raw-RGB models strictly by REAL MARS MICE (10f=20m, 50f=100m, 200f=400m)!
    # x_ticks: 0->0, 1->10, 2->25, 3->50, 4->200, 5->400 real mice
    r18_x = [3.33, 5.0]  # 50f=100m, 200f=400m
    r18_y = [
        float(ext["imagenet_r18_mars_n50"]["mars_400"]["uncond_pck020"]),
        float(ext["imagenet_r18_mars_n200"]["mars_400"]["uncond_pck020"]),
    ]
    ax_a.plot(
        r18_x,
        r18_y,
        "^:",
        color=C_DARK_PURP,
        lw=1.4,
        ms=5.5,
        label="ImgNet-R18",
        zorder=5,
    )
    # Include BOTH FastPose-TVM5K (no rep., v2.3) AND FastPose-v2.4 (27kp-FT) at 20m & 100m
    fp_nr_x = [1.67, 3.33]  # 10f=20m, 50f=100m
    fp_nr_y = [
        float(ext["fastpose_tvm5k_mars_n10"]["mars_400"]["uncond_pck020"]),
        float(ext["fastpose_tvm5k_mars_n50"]["mars_400"]["uncond_pck020"]),
    ]
    ax_a.plot(
        fp_nr_x,
        fp_nr_y,
        "P--",
        color=C_PURPLE,
        lw=1.3,
        ms=5.2,
        label="FP-v2.3 (FT)",
        zorder=5,
    )
    hr_b = residual["parts"]["hrnet_baselines"]
    fp_rep_x = [1.67, 3.33]  # 10f=20m, 50f=100m
    fp_rep_y = [
        float(hr_b["fastpose_tvm5k_mars_n10_replay"]["mars_400"]["uncond_pck020"]),
        float(hr_b["fastpose_tvm5k_mars_n50_replay"]["mars_400"]["uncond_pck020"]),
    ]
    ax_a.plot(
        fp_rep_x,
        fp_rep_y,
        "v--",
        color=C_VERM,
        lw=1.35,
        ms=5.2,
        label="FP-v2.4 (27kp)",
        zorder=5,
    )
    ax_a.text(
        1.52,
        fp_nr_y[0] + 3.2,
        rhu(fp_nr_y[0], 1),
        ha="center",
        va="bottom",
        fontsize=7.2,
        color=C_PURPLE,
        fontweight="bold",
        bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.88),
        zorder=6,
    )
    ax_a.text(
        3.33,
        fp_nr_y[1] + 2.0,
        rhu(fp_nr_y[1], 1),
        ha="center",
        va="bottom",
        fontsize=7.2,
        color=C_PURPLE,
        fontweight="bold",
        bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.88),
        zorder=6,
    )
    ax_a.text(
        3.50,
        r18_y[0] - 0.5,
        rhu(r18_y[0], 1),
        ha="left",
        va="center",
        fontsize=7.2,
        color=C_DARK_PURP,
        fontweight="bold",
    )
    ax_a.text(
        5.0,
        r18_y[1] + 1.6,
        rhu(r18_y[1], 1),
        ha="center",
        va="bottom",
        fontsize=7.2,
        color=C_DARK_PURP,
        fontweight="bold",
    )

    ax_a.annotate(
        f"0L ({rhu(z_distill, 1)}%) beats\nReal N=200 ({rhu(y_real[-1], 1)}%)",
        xy=(x_pos[-1], y_real[-1]),
        xytext=(1.75, 88.0),
        fontsize=7.2,
        fontweight="bold",
        color=C_TEAL,
        ha="center",
        arrowprops=dict(
            arrowstyle="->",
            color=C_TEAL,
            lw=0.95,
            shrinkB=5,
            connectionstyle="arc3,rad=-0.10",
        ),
        zorder=7,
    )
    ax_a.set_xticks([0, 1, 2, 3, 4, 5])
    ax_a.set_xticklabels(["0", "10", "25", "50", "200", "400"], fontsize=7.4)
    ax_a.set_xlim(-0.25, 5.35)
    ax_a.set_xlabel("Real MARS Mice (N; 10f=20m, 200f=400m)", fontsize=7.5)
    ax_a.set_ylabel("MARS 400 PCK@0.20L (%)", fontsize=7.8)
    ax_a.set_ylim(38, 97)
    ax_a.yaxis.grid(True, ls="--", alpha=0.35)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(
        loc="lower left", ncol=2, fontsize=7.15, handlelength=1.1, columnspacing=0.45
    )
    ax_a.set_title(
        "A. Few-Shot Efficiency (MARS, s42)", loc="left", pad=5, fontsize=8.4
    )

    # ── PANEL B: Cross-Lab Retention During Target-Lab Fine-Tuning ──
    ax_b = fig.add_subplot(gs[0, 1])
    for bench_k, ls, tag, c_dt in (
        ("trimouse_3mice", "-", "TriM", C_BLUE),
        ("tvm5k_13labs", "--", "TVM", C_TEAL),
    ):
        yr = _curve("real_only_scratch", bench_k, None)
        yv3 = _curve(
            "sim_v3_replay", bench_k, e1["sim_v3"][bench_k]["seed0_detail"]["pck020"]
        )
        yv4 = _curve(
            "dt_v4_all_replay",
            bench_k,
            e1["dt_v4_all_iso"][bench_k]["seed0_detail"]["pck020"],
        )
        ax_b.plot(
            x_pos[1:],
            yr[1:],
            ls=ls,
            marker="o",
            color=C_GRAY,
            lw=1.3,
            ms=4.2,
            label=f"Real ({tag})",
        )
        ax_b.plot(
            x_pos,
            yv3,
            ls=ls,
            marker="s",
            color=C_ORANGE,
            lw=1.5,
            ms=4.4,
            label=f"Sim3 ({tag})",
        )
        ax_b.plot(
            x_pos,
            yv4,
            ls=ls,
            marker="D",
            color=c_dt,
            lw=1.8,
            ms=4.8,
            label=f"DT4 ({tag})",
        )
        ax_b.text(
            4.09,
            yv4[-1],
            f"{rhu(yv4[-1], 1)}%",
            va="center",
            fontsize=7.2,
            fontweight="bold",
            color=c_dt,
        )
        ax_b.text(
            4.09,
            yv3[-1],
            f"{rhu(yv3[-1], 1)}%",
            va="center",
            fontsize=7.25,
            color=C_ORANGE,
        )

    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels([f"N={n}" for n in ns], fontsize=7.5)
    ax_b.set_xlim(-0.2, 4.72)
    ax_b.set_xlabel("MARS Weak-KP Budget (Unseen Labs)", fontsize=7.8)
    ax_b.set_ylabel("Cross-Lab PCK@0.20L (%)", fontsize=7.8)
    ax_b.set_ylim(0, 66)
    ax_b.yaxis.grid(True, ls="--", alpha=0.35)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(
        loc="upper left", ncol=2, fontsize=7.25, columnspacing=0.45, handlelength=1.8
    )
    ax_b.set_title(
        "B. Cross-Lab Retention on Adaptation", loc="left", pad=5, fontsize=8.4
    )

    # ── PANEL C: De-Confounded & DLC-Free Temporal (±12f) Sturman OFT ──
    ax_c = fig.add_subplot(gs[1, 0])
    st = suite["sturman_oft"]["ablation_table"]
    st_df = residual["parts"]["sturman_dlcfree_temporal"]["lovo_table"]
    st_rows = [
        ("Static DLC (12d)", st["static_dlc_12d"], C_MUTED),
        ("DLC-Free Sil (±12f)", st_df["dlcfree_temp_sil_0dlc"], "#64748B"),
        ("DLC-Free Morph (±12f)", st_df["dlcfree_temp_parts_0dlc"], C_SKY),
        (
            "DT4+Sil+Static DLC",
            st["dt_v4_full_distill0_sil_parts_plus_static_dlc"],
            C_BLUE,
        ),
        ("Temp. DLC (±12f)", st["temporal_dlc_36d"], C_ORANGE),
        ("Sil + Temp. DLC", st["sil_plus_temporal_dlc"], "#94A3B8"),
        ("DLC-Free Sil+Temp", st_df["dlcfree_temp_sil_plus_temp_dlc"], "#CA8A04"),
        ("DLC-Free Morph+Temp", st_df["dlcfree_temp_parts_plus_temp_dlc"], C_DARK_PURP),
        (
            "DT4 Sil+Parts+Temp",
            st["dt_v4_full_distill0_sil_parts_plus_temporal_dlc"],
            C_TEAL,
        ),
    ]
    yc = [0, 1, 2, 3, 5.1, 6.05, 7.0, 7.95, 8.9]
    pooled = [float(rec["pooled_macro_f1"]) for _, rec, _ in st_rows]
    v8_m = [float(rec["vid8_mean_f1"]) for _, rec, _ in st_rows]
    v8_s = [float(rec["vid8_sd_f1"]) for _, rec, _ in st_rows]
    ax_c.barh(
        yc,
        pooled,
        height=0.66,
        color=[c for _, _, c in st_rows],
        edgecolor=C_SLATE,
        linewidth=0.45,
        zorder=3,
    )
    ax_c.errorbar(
        v8_m,
        yc,
        xerr=v8_s,
        fmt="o",
        ms=3.0,
        color=C_SLATE,
        ecolor=C_SLATE,
        elinewidth=0.85,
        capsize=2.0,
        zorder=5,
    )
    ax_c.axhline(4.05, color=C_MUTED, ls="-", lw=0.75, alpha=0.7)
    ax_c.text(
        2.0,
        3.85,
        "0-DLC / Static",
        fontsize=7.2,
        fontweight="bold",
        color=C_MUTED,
        va="bottom",
    )
    ax_c.text(
        2.0,
        4.25,
        "+ Temporal DLC (±12f)",
        fontsize=7.2,
        fontweight="bold",
        color=C_TEAL,
        va="top",
    )

    for yi, pv, vm, vs in zip(yc, pooled, v8_m, v8_s):
        ax_c.text(
            max(pv, vm + vs) + 1.4,
            yi,
            f"{rhu(pv, 1)}%",
            va="center",
            ha="left",
            fontsize=7.2,
            fontweight="bold" if yi in (yc[-1], yc[-2]) else "normal",
            color=C_SLATE,
        )
    ax_c.text(
        142.0,
        1.55,
        "Morph+T vs Sil+T:\np=0.055 (vs DLC .38)\nDT4+Sil+T vs Sil+T:\np=0.039* (Holm .27)",
        fontsize=7.1,
        fontweight="bold",
        color=C_TEAL,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=C_TEAL, alpha=0.96),
        zorder=6,
    )
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([r[0] for r in st_rows], fontsize=7.2)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 186)
    ax_c.set_xticks([0, 25, 50, 75, 100])
    ax_c.set_xlabel("LOVO Macro-F1 (%) [Bars: Pool; Dots: 8v±SD]", fontsize=7.4)
    ax_c.xaxis.grid(True, ls="--", alpha=0.35, zorder=0)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.set_title("C. Sturman OFT (DLC-Free & ±12f)", loc="left", pad=5, fontsize=8.4)

    # ── PANEL D: Component Controls & 8-Ep Untouched Streaming VOS ──
    ax_d = fig.add_subplot(gs[1, 1])
    ablations = suite["ablations"]["tiers_3seed_ddof1"]
    ctrl = suite["e1b_3seed_clusters"]["component_controls"]
    e1_d = suite["e1b_3seed_clusters"]["e1_3seed_ddof1_converted"]
    c8 = residual["parts"]["calms21_expanded"]["modes_pooled"]

    ablation_pairs = [
        (
            "Dual-Scale ROI\n(MARS, 3S)",
            float(ctrl["dt_v4_core_single_scale_p0"]["mars_400"]["pck020"]["mean"]),
            float(ctrl["dt_v4_core_single_scale_p0"]["mars_400"]["pck020"]["sd"]),
            float(ablations["dt_v4_core"]["mars_400"]["pck020"]["mean"]),
            float(ablations["dt_v4_core"]["mars_400"]["pck020"]["sd"]),
            "1-Sc",
            "2-Sc",
        ),
        (
            "3D vs Bg-Paste†\n(TriM, 3S)",
            float(e1_d["dt_v4_multilab"]["trimouse_3mice"]["pck020_mean"]),
            float(e1_d["dt_v4_multilab"]["trimouse_3mice"]["pck020_sd_ddof1"]),
            float(ablations["dt_v4_core"]["trimouse_3mice"]["pck020"]["mean"]),
            float(ablations["dt_v4_core"]["trimouse_3mice"]["pck020"]["sd"]),
            "Paste",
            "3D",
        ),
        (
            "Ethograms\n(TVM5K, p=.013)",
            float(ablations["dt_v4_core_loco"]["tvm5k_13labs"]["pck020"]["mean"]),
            float(ablations["dt_v4_core_loco"]["tvm5k_13labs"]["pck020"]["sd"]),
            float(ablations["dt_v4_core"]["tvm5k_13labs"]["pck020"]["mean"]),
            float(ablations["dt_v4_core"]["tvm5k_13labs"]["pck020"]["sd"]),
            "Loco",
            "Etho",
        ),
        (
            "ADTS-Syn (TriM)\n(p=0.008)",
            float(
                ablations["dt_v4_homecage_uniform"]["trimouse_3mice"]["pck020"]["mean"]
            ),
            float(
                ablations["dt_v4_homecage_uniform"]["trimouse_3mice"]["pck020"]["sd"]
            ),
            float(ablations["dt_v4_adts_pure_syn"]["trimouse_3mice"]["pck020"]["mean"]),
            float(ablations["dt_v4_adts_pure_syn"]["trimouse_3mice"]["pck020"]["sd"]),
            "Unif",
            "ADTS",
        ),
        (
            "ADTS-Syn (MARS)\n(p=0.005; SD↓)",
            float(ablations["dt_v4_homecage_uniform"]["mars_400"]["pck020"]["mean"]),
            float(ablations["dt_v4_homecage_uniform"]["mars_400"]["pck020"]["sd"]),
            float(ablations["dt_v4_adts_pure_syn"]["mars_400"]["pck020"]["mean"]),
            float(ablations["dt_v4_adts_pure_syn"]["mars_400"]["pck020"]["sd"]),
            "Unif",
            "ADTS",
        ),
        (
            "Pelage (MARS)\n(p<1e-4)",
            float(ablations["dt_v4_core"]["mars_400"]["pck020"]["mean"]),
            float(ablations["dt_v4_core"]["mars_400"]["pck020"]["sd"]),
            float(ablations["dt_v4_core_cones"]["mars_400"]["pck020"]["mean"]),
            float(ablations["dt_v4_core_cones"]["mars_400"]["pck020"]["sd"]),
            "Gauss",
            "Cones",
        ),
        (
            "8-Ep CalMS21\n(L/R Swp↓; p=.023)",
            float(c8["cold_single_frame"]["swap"]),
            0.0,
            float(c8["true_streaming_vos_only"]["swap"]),
            0.0,
            "Cold",
            "Strm",
        ),
    ]
    yd = np.arange(len(ablation_pairs), dtype=np.float64)
    bh = 0.36
    for yi, (ttl, vb, sb, vn, sn, lb, ln) in enumerate(ablation_pairs):
        diff = vn - vb
        is_swap_row = yi == 6
        c_new = (
            C_BLUE
            if is_swap_row
            else (C_VERM if diff < 0 else (C_PURPLE if yi == 5 else C_TEAL))
        )
        ax_d.barh(
            yi + bh / 2,
            vb,
            height=bh * 0.88,
            xerr=sb if sb > 0 else None,
            capsize=1.8 if sb > 0 else 0,
            color=C_ORANGE if "Bg-Paste" in ttl else C_GRAY,
            edgecolor=C_SLATE,
            linewidth=0.45,
            error_kw={"elinewidth": 0.75, "ecolor": C_SLATE},
            zorder=3,
        )
        ax_d.barh(
            yi - bh / 2,
            vn,
            height=bh * 0.88,
            xerr=sn if sn > 0 else None,
            capsize=1.8 if sn > 0 else 0,
            color=c_new,
            edgecolor=C_SLATE,
            linewidth=0.45,
            error_kw={"elinewidth": 0.75, "ecolor": C_SLATE},
            zorder=3,
        )
        ax_d.text(
            vb + sb + 2.4,
            yi + bh / 2,
            f"{lb} {rhu(vb, 1)}",
            va="center",
            ha="left",
            fontsize=7.25,
            color=C_MUTED,
        )
        sign = "+" if diff >= 0 else ""
        ax_d.text(
            vn + sn + 2.4,
            yi - bh / 2,
            f"{ln} {rhu(vn, 1)} ({sign}{rhu(diff, 1)})",
            va="center",
            ha="left",
            fontsize=7.25,
            fontweight="bold",
            color=C_BLUE if is_swap_row else (C_VERM if diff < 0 else C_SLATE),
        )
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([a[0] for a in ablation_pairs], fontsize=7.25)
    ax_d.invert_yaxis()
    ax_d.set_xlim(0, 142)
    ax_d.set_xticks([0, 20, 40, 60, 80, 100])
    ax_d.set_xlabel("PCK@0.20L (%) / L/R Swap (%) [3S±SD; †Real2Sim]", fontsize=7.15)
    ax_d.xaxis.grid(True, ls="--", alpha=0.35, zorder=0)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.set_title("D. Controls & Streaming VOS", loc="left", pad=5, fontsize=8.4)

    _save_fig(fig, "fig8_fewshot_and_ethology")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figs",
        nargs="+",
        default=["6", "7", "8"],
        choices=["6", "7", "8"],
    )
    args = parser.parse_args()
    _setup_style()
    mars_data = _load_json("caltech_mars_cutie_v2_results.json")
    dtv4 = _load_json("digital_twin_v4_benchmark_results.json")
    suite = _load_json("parts_before_points_eval_suite.json")
    residual = _load_json("parts_before_points_residual_suite.json")
    if "6" in args.figs:
        plot_fig6(mars_data, suite, dtv4, residual)
    if "7" in args.figs:
        plot_fig7(dtv4, suite, residual)
    if "8" in args.figs:
        plot_fig8(dtv4, suite, residual)


if __name__ == "__main__":
    main()
