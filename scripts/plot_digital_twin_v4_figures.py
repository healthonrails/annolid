#!/usr/bin/env python3
"""Generate 100% JSON-driven vector publication figures for Digital Twin v4 & Multi-Lab Transfer.

Reads verified results exclusively from
``paper/parts_before_points/digital_twin_v4_benchmark_results.json`` (falling back to
``output/digital_twin_v4_benchmark/digital_twin_v4_benchmark_results.json``) and writes:
  - ``paper/parts_before_points/figures/fig7_digital_twin_v4_multilab.{pdf,png}``
  - ``paper/parts_before_points/figures/fig8_fewshot_and_ethology.{pdf,png}``
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import json
import logging
from pathlib import Path
from typing import Any, Mapping

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = REPO_ROOT / "paper" / "parts_before_points"
FIG_DIR = PAPER_DIR / "figures"
DT_V4_ROOT = REPO_ROOT / "output" / "digital_twin_v4_bodyparts"

JSON_CANDIDATES = (
    PAPER_DIR / "digital_twin_v4_benchmark_results.json",
    REPO_ROOT
    / "output"
    / "digital_twin_v4_benchmark"
    / "digital_twin_v4_benchmark_results.json",
)

# Colorblind-safe Okabe-Ito / Nature editorial palette
C_SLATE = "#4C566A"
C_GRAY = "#8C96A5"
C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_TEAL = "#009E73"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_PURPLE = "#882255"

PART_PALETTE = np.array(
    [
        [0, 0, 0],  # 0 background
        [235, 130, 35],  # 1 head (amber)
        [250, 225, 65],  # 2 snout (yellow)
        [185, 65, 200],  # 3 ear (magenta)
        [55, 175, 105],  # 4 torso (green)
        [45, 140, 240],  # 5 tail (sky blue)
    ],
    dtype=np.uint8,
)


logger = logging.getLogger(__name__)


def rhu(val: float, digits: int = 1) -> str:
    """Consistent round-half-up formatting matching LaTeX tables."""
    q = Decimal("1") if digits <= 0 else Decimal("0." + "0" * (digits - 1) + "1")
    return str(Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP))


def rhu_diff(a: float, b: float, digits: int = 1) -> tuple[Decimal, str]:
    """Exact Decimal subtraction + round-half-up (avoids float drift e.g. 68.80 - 68.25)."""
    q = Decimal("1") if digits <= 0 else Decimal("0." + "0" * (digits - 1) + "1")
    diff = Decimal(str(float(a))) - Decimal(str(float(b)))
    return diff, str(diff.quantize(q, rounding=ROUND_HALF_UP))


def load_results() -> dict[str, Any]:
    for p in JSON_CANDIDATES:
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    raise FileNotFoundError(
        f"Benchmark results JSON not found in {[str(p) for p in JSON_CANDIDATES]}"
    )


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.8,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.75,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.6,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _make_dt_showcase_tile(
    split_dir: Path, stem: str, *, alpha: float = 0.42
) -> np.ndarray:
    img_p = split_dir / "images" / f"{stem}.jpg"
    sem_p = split_dir / "masks_semantic" / f"{stem}.png"
    bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
    if bgr is None:
        logger.warning("Showcase tile missing: %s (rendering gray placeholder)", img_p)
        return np.full((240, 320, 3), 235, dtype=np.uint8)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    sem = cv2.imread(str(sem_p), cv2.IMREAD_GRAYSCALE)
    if sem is not None and sem.shape[:2] == rgb.shape[:2]:
        fg = (sem >= 1) & (sem <= 5)
        # Blend only right half of the tile so raw photorealistic render & mask overlay
        # are both directly visible! Wait: full subtle alpha overlay with crisp edge contour
        # reads much cleaner at small print sizes.
        ov = rgb.copy()
        ov[fg] = np.clip(
            (1.0 - alpha) * rgb[fg].astype(np.float32)
            + alpha * PART_PALETTE[sem[fg]].astype(np.float32),
            0,
            255,
        ).astype(np.uint8)
        # Subtle white boundary contour around foreground mice
        cnts, _ = cv2.findContours(
            fg.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(ov, cnts, -1, (255, 255, 255), 1, lineType=cv2.LINE_AA)
        rgb = ov
    return cv2.resize(rgb, (360, 270), interpolation=cv2.INTER_AREA)


def _fmt_pval(p: float) -> str:
    if p <= 0.0:
        return "p<1e-300"
    if p < 1e-3:
        exp = int(np.floor(np.log10(max(p, 1e-300))))
        mant = round(p / (10.0**exp), 1)
        if mant >= 10.0:
            mant = 1.0
            exp += 1
        return f"p={mant:.1f}e{exp}"
    return f"p={p:.3f}"


def plot_fig7(data: Mapping[str, Any]) -> None:
    """Figure 7: Digital Twin v4 Showcase, 3-Seed Multi-Lab Ladder, 13-Lab Heatmap, & Dual Arch."""
    fig = plt.figure(figsize=(14.4, 9.0), dpi=300)
    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[1.02, 1.14],
        width_ratios=[1.04, 1.06],
        hspace=0.35,
        wspace=0.25,
        left=0.125,
        right=0.985,
        top=0.945,
        bottom=0.075,
    )

    # ── PANEL A: Digital Twin v4 Photorealistic Synthesis + Pixel-Exact 5-Part Masks ──
    gs_a = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=gs[0, 0], hspace=0.14, wspace=0.06
    )
    showcase = [
        (
            DT_V4_ROOT / "dt_v4_adts_mars",
            "dt_v4_adts_mars_b00_curled_groom_f0000",
            "ADTS Real-MARS BALB/c Groom",
        ),
        (
            DT_V4_ROOT / "dt_v4_core",
            "dt_v4_core_b04_wall_rear_explore_f0001",
            "Oblique Wall Rearing (DT-v4)",
        ),
        (
            DT_V4_ROOT / "dt_v4_core",
            "dt_v4_core_b06_trimouse_identical_huddle_f0001",
            "3 Identical C57 Mice (0 px ov.)",
        ),
        (
            DT_V4_ROOT / "dt_v4_val",
            "dt_v4_val_b04_social_huddle_f0000",
            "OOD Wire-Grid Cage Occluder",
        ),
    ]
    for idx, (sdir, stem, caption) in enumerate(showcase):
        ax_t = fig.add_subplot(gs_a[idx // 2, idx % 2])
        tile = _make_dt_showcase_tile(sdir, stem, alpha=0.40)
        ax_t.imshow(tile)
        ax_t.set_xticks([])
        ax_t.set_yticks([])
        for sp in ax_t.spines.values():
            sp.set_edgecolor("#CCCCCC")
            sp.set_linewidth(0.7)
        ax_t.set_title(caption, fontsize=7.6, fontweight="bold", pad=2.5)

    # Add panel A title and 5-part color swatch legend above gs_a
    ax_a_host = fig.add_subplot(gs[0, 0], frameon=False)
    ax_a_host.set_xticks([])
    ax_a_host.set_yticks([])
    ax_a_host.set_title(
        "A. Digital Twin v4: Photorealistic Gaussian Fur & Exact 5-Part Masks",
        loc="left",
        pad=16.5,
        fontsize=9.6,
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
        bbox_to_anchor=(0.5, -0.105),
        ncol=5,
        frameon=False,
        fontsize=7.3,
        handlelength=1.1,
        columnspacing=0.9,
    )

    # ── PANEL B: 3-Seed Fidelity Ladder & Zero-Label Distillation across 4 Benchmarks ──
    ax_b = fig.add_subplot(gs[0, 1])
    e1 = data["experiment_1_fidelity_ladder"]
    e1b = data["experiment_1b_zero_label_distill"]
    iso_n = int(data.get("iso_budget_train_instances", 450))
    full_n = int(data.get("full_pool_train_instances", 1462))
    models_b = [
        (f"Sim v3\n(N={iso_n})", e1["sim_v3"], C_GRAY),
        (f"DT-v4 Core\n(N={iso_n})", e1["dt_v4_core"], C_SKY),
        (f"DT-v4 ADTS\n(N={iso_n})", e1["dt_v4_adts_mars"], C_ORANGE),
        (f"DT-v4 Full\n(N={full_n})", e1["dt_v4_full"], C_BLUE),
        ("Sim v3\n+0-Lbl", e1b["sim_v3_distill0"], C_SLATE),
        ("DT-v4 Full\n+0-Lbl", e1b["dt_v4_full_distill0"], C_TEAL),
    ]
    benches_b = [
        ("MARS 400\n(PCK@0.2L)", "mars_400", "pck020", 1.0),
        ("TVM5K 13 Labs\n(PCK@0.2L)", "tvm5k_13labs", "pck020", 1.0),
        ("TriMouse 3M\n(PCK@0.2L)", "trimouse_3mice", "pck020", 1.0),
        ("3D-OOD 9Sc\n(mIoU x100)", "threejs_9scen", "ood_macro_miou", 100.0),
    ]
    x = np.arange(len(benches_b), dtype=np.float64)
    n_m = len(models_b)
    bw = 0.128
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * bw

    for mi, (mlabel, mdict, col) in enumerate(models_b):
        means, sds = [], []
        for _, bk, mk, mult in benches_b:
            means.append(float(mdict[bk][mk]["mean"]) * mult)
            sds.append(float(mdict[bk][mk]["sd"]) * mult)
        bars = ax_b.bar(
            x + offsets[mi],
            means,
            width=bw * 0.92,
            yerr=sds,
            capsize=1.8,
            color=col,
            edgecolor="#222222",
            linewidth=0.45,
            error_kw={"elinewidth": 0.75, "ecolor": "#222222"},
            label=mlabel.replace("\n", " "),
            zorder=3,
        )
        # Annotate Sim v3 baseline vs best DT-v4 bars cleanly
        if mi in (0, 3, 4, 5):
            for bi, (rect, mv, sv) in enumerate(zip(bars, means, sds)):
                if (
                    (mi == 0 and bi in (1, 2))
                    or (mi == 3 and bi in (2, 3))
                    or (mi == 5)
                ):
                    ax_b.text(
                        rect.get_x() + rect.get_width() / 2.0,
                        mv + sv + 1.3,
                        rhu(mv, 1),
                        ha="center",
                        va="bottom",
                        fontsize=6.5,
                        fontweight="bold" if mi == 5 else "normal",
                        color="#111111",
                    )

    ax_b.set_xticks(x)
    ax_b.set_xticklabels([b[0] for b in benches_b], fontsize=7.9)
    ax_b.set_ylabel("Accuracy (%) / mIoU × 100")
    ax_b.set_ylim(0, 96)
    ax_b.yaxis.grid(True, linestyle="--", alpha=0.35, zorder=0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.set_title(
        "B. 3-Seed Fidelity Ladder & Zero-Label Adaptation (Mean ± SD, 0 Labels)",
        loc="left",
        pad=7,
        fontsize=9.6,
    )
    ax_b.legend(
        loc="upper right",
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=6.8,
        columnspacing=0.8,
        handlelength=1.1,
    )

    # ── PANEL C: Per-Lab Heatmap across ALL 13 Real Neuroscience Labs (TVM5K) ──
    ax_c = fig.add_subplot(gs[1, 0])
    e3 = data["experiment_3_morphnet_and_hybrid"]
    hm_models = [
        ("Sim v3\n(Cutie)", e1["sim_v3"]["tvm5k_13labs"]["seed0_detail"]["by_group"]),
        (
            "DT-v4 Core\n(Cutie)",
            e1["dt_v4_core"]["tvm5k_13labs"]["seed0_detail"]["by_group"],
        ),
        (
            "DT-v4 Full\n(Cutie)",
            e1["dt_v4_full"]["tvm5k_13labs"]["seed0_detail"]["by_group"],
        ),
        (
            "DT-v4+0Lbl\n(Cutie)",
            e1b["dt_v4_full_distill0"]["tvm5k_13labs"]["seed0_detail"]["by_group"],
        ),
        (
            "MorphNet\nAtlas 0-sh",
            e3["morphnet_v3_atlas_0shot"]["tvm5k_13labs"]["by_group"],
        ),
        (
            "MorphNet\nDT-v4 0-sh",
            e3["morphnet_v3_dt_v4_0shot"]["tvm5k_13labs"]["by_group"],
        ),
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
    mat = np.zeros((len(labs_sorted), len(hm_models)), dtype=np.float64)
    for li, lab in enumerate(labs_sorted):
        for mi, (_, grp) in enumerate(hm_models):
            mat[li, mi] = float(grp[lab]["pck020"])

    im = ax_c.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=85.0)
    ax_c.set_xticks(np.arange(len(hm_models)))
    ax_c.set_xticklabels([m[0] for m in hm_models], fontsize=7.2)
    ax_c.set_yticks(np.arange(len(labs_sorted)))
    ax_c.set_yticklabels(
        [f"{short_lab.get(k, k)} (n={int(base_grp[k]['n'])})" for k in labs_sorted],
        fontsize=7.1,
    )
    for li in range(mat.shape[0]):
        for mi in range(mat.shape[1]):
            v = mat[li, mi]
            txt_c = "white" if v >= 48.0 else "#1A1A1A"
            ax_c.text(
                mi,
                li,
                rhu(v, 1),
                ha="center",
                va="center",
                fontsize=6.5,
                fontweight="bold" if mi == mat.shape[1] - 1 else "normal",
                color=txt_c,
            )
    cbar = fig.colorbar(im, ax=ax_c, fraction=0.038, pad=0.02)
    cbar.set_label("PCK@0.20L (%)", fontsize=7.5)
    cbar.ax.tick_params(labelsize=7.0)
    tvm_n = int(e1["sim_v3"]["tvm5k_13labs"]["seed0_detail"]["n"])
    ax_c.set_title(
        f"C. Zero-Label Transfer Across All 13 Labs (TVM5K, n={tvm_n}, seed 42)",
        loc="left",
        pad=7,
        fontsize=9.6,
    )

    # ── PANEL D: Dual-Architecture Transfer & Active-QC Min-Entropy Router ──
    ax_d = fig.add_subplot(gs[1, 1])
    st_cutie = data["statistical_tests"]
    st_e3 = e3["paired_stat_tests"]
    d_benches = [
        ("MARS 400\n(4 Regimes)", "mars_400"),
        ("TVM5K\n(13 Unseen Labs)", "tvm5k_13labs"),
        ("TriMouse\n(3 Identical Mice)", "trimouse_3mice"),
    ]
    d_series = [
        (
            "Cutie-v2 (Sim v3 + 0-Lbl)",
            [
                float(e1b["sim_v3_distill0"][bk]["seed0_detail"]["pck020"])
                for _, bk in d_benches
            ],
            C_GRAY,
        ),
        (
            "Cutie-v2 (DT-v4 Full + 0-Lbl)",
            [
                float(e1b["dt_v4_full_distill0"][bk]["seed0_detail"]["pck020"])
                for _, bk in d_benches
            ],
            C_TEAL,
        ),
        (
            "MorphNet-v3 (Atlas 0-Shot)",
            [float(e3["morphnet_v3_atlas_0shot"][bk]["pck020"]) for _, bk in d_benches],
            C_ORANGE,
        ),
        (
            "MorphNet-v3 (DT-v4 0-Shot, 0% fold)",
            [float(e3["morphnet_v3_dt_v4_0shot"][bk]["pck020"]) for _, bk in d_benches],
            C_PURPLE,
        ),
        (
            "Active-QC Min-Entropy Router",
            [
                float(e3["hybrid_min_entropy_router_0label"][bk]["pck020"])
                for _, bk in d_benches
            ],
            C_BLUE,
        ),
    ]
    xd = np.arange(len(d_benches), dtype=np.float64)
    bw_d = 0.155
    off_d = (np.arange(len(d_series)) - (len(d_series) - 1) / 2.0) * bw_d
    for si, (slbl, vals, col) in enumerate(d_series):
        bars_d = ax_d.bar(
            xd + off_d[si],
            vals,
            width=bw_d * 0.90,
            color=col,
            edgecolor="#222222",
            linewidth=0.5,
            label=slbl,
            zorder=3,
        )
        for rect, v in zip(bars_d, vals):
            ax_d.text(
                rect.get_x() + rect.get_width() / 2.0,
                v + 1.2,
                rhu(v, 1),
                ha="center",
                va="bottom",
                fontsize=6.6,
                fontweight="bold" if si in (1, 3, 4) else "normal",
            )

    # Add crisp significance brackets for MorphNet Atlas -> DT-v4 on TVM5K & TriMouse
    for bi, (_, bk) in enumerate(d_benches):
        if bk in ("tvm5k_13labs", "trimouse_3mice"):
            pval = float(st_e3[bk]["morphnet_dt_v4_vs_atlas"]["p_wilcoxon"])
            y_top = max(d_series[2][1][bi], d_series[3][1][bi]) + 7.2
            x1 = xd[bi] + off_d[2]
            x2 = xd[bi] + off_d[3]
            ax_d.plot(
                [x1, x1, x2, x2],
                [y_top - 1.5, y_top, y_top, y_top - 1.5],
                color="#222222",
                lw=0.8,
            )
            ax_d.text(
                0.5 * (x1 + x2),
                y_top + 0.8,
                _fmt_pval(pval),
                ha="center",
                va="bottom",
                fontsize=6.5,
                color=C_PURPLE,
                fontweight="bold",
            )
    # Also note Cutie DT-v4 vs Sim v3 Holm-Wilcoxon p on TriMouse (seed 42)
    p_cutie_tm = next(
        float(r["p_wilcoxon_holm"])
        for r in st_cutie["trimouse_3mice"]
        if r["comparison"] == "dt_v4_full_distill0 vs sim_v3_distill0"
    )
    tm_diff_dec, tm_diff_str = rhu_diff(d_series[1][1][2], d_series[0][1][2], 1)
    tm_sign = "+" if tm_diff_dec >= 0 else ""
    ax_d.annotate(
        f"{tm_sign}{tm_diff_str} pts\n({_fmt_pval(p_cutie_tm)})",
        xy=(xd[2] + off_d[1], d_series[1][1][2] + 5.5),
        xytext=(xd[2] + off_d[0] - 0.04, 62.0),
        fontsize=6.6,
        color=C_TEAL,
        fontweight="bold",
        ha="center",
        arrowprops={"arrowstyle": "->", "color": C_TEAL, "lw": 0.8},
    )

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([b[0] for b in d_benches], fontsize=8.0)
    ax_d.set_ylabel("Unconditional PCK@0.20L (%)")
    ax_d.set_ylim(0, 102)
    ax_d.yaxis.grid(True, linestyle="--", alpha=0.35, zorder=0)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.set_title(
        "D. Dual-Architecture Transfer & Active-QC Routing (0 Labels, seed 42)",
        loc="left",
        pad=7,
        fontsize=9.6,
    )
    ax_d.legend(
        loc="upper left",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=6.7,
        columnspacing=0.8,
        handlelength=1.1,
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out = FIG_DIR / f"fig7_digital_twin_v4_multilab.{ext}"
        fig.savefig(str(out), dpi=300)
        print(f"Saved {out}")
    plt.close(fig)


def plot_fig8(data: Mapping[str, Any]) -> None:
    """Figure 8: Few-Shot Label Efficiency, Cross-Lab Retention, Sturman Ethology, & Boundaries."""
    fig = plt.figure(figsize=(14.2, 8.1), dpi=300)
    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[1.0, 1.08],
        width_ratios=[1.02, 1.02],
        hspace=0.38,
        wspace=0.32,
        left=0.065,
        right=0.985,
        top=0.94,
        bottom=0.08,
    )

    e1 = data["experiment_1_fidelity_ladder"]
    e1b = data["experiment_1b_zero_label_distill"]
    e2 = data["experiment_2_few_shot_efficiency"]
    e4 = data["experiment_4_temporal_polarity_lock"]
    e5 = data["experiment_5_sturman_oft_ethology"]

    ns = [0, 10, 25, 50, 200]
    x_pos = np.arange(len(ns), dtype=np.float64)

    def _curve(regime: str, bench: str, zero_val: float | None) -> list[float]:
        out = []
        for n in ns:
            if n == 0:
                out.append(float(zero_val) if zero_val is not None else np.nan)
            else:
                out.append(float(e2[regime][f"N={n}"][bench]["pck020"]))
        return out

    # ── PANEL A: Target-Lab MARS Few-Shot Label Efficiency ──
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
        x_pos[1:],
        y_real[1:],
        "o--",
        color=C_GRAY,
        lw=1.8,
        ms=5.5,
        label="Real-Only Scratch (Weak-KP)",
    )
    ax_a.plot(
        x_pos,
        y_v3,
        "s-",
        color=C_ORANGE,
        lw=1.8,
        ms=5.5,
        label="Sim v3 + Weak-KP Replay",
    )
    ax_a.plot(
        x_pos,
        y_v4,
        "D-",
        color=C_BLUE,
        lw=2.0,
        ms=5.8,
        label="DT-v4 All + Weak-KP Replay",
    )
    ax_a.axhline(
        z_distill,
        color=C_TEAL,
        linestyle="-.",
        lw=2.0,
        label=f"DT-v4 Full + 0-Lbl Distill (N=0: {rhu(z_distill, 1)}%)",
    )
    for idx_pt, (xi, yr, y4) in enumerate(zip(x_pos[1:], y_real[1:], y_v4[1:])):
        if idx_pt == 3:
            ax_a.text(
                xi + 0.08,
                yr + 0.3,
                rhu(yr, 1),
                ha="left",
                va="center",
                fontsize=7.0,
                color="#555555",
            )
            ax_a.text(
                xi,
                y4 - 2.0,
                rhu(y4, 1),
                ha="center",
                va="top",
                fontsize=7.1,
                color=C_BLUE,
                fontweight="bold",
            )
        elif idx_pt == 1:
            ax_a.text(
                xi,
                yr - 2.1,
                rhu(yr, 1),
                ha="center",
                va="top",
                fontsize=7.0,
                color="#555555",
            )
            ax_a.text(
                xi,
                y4 - 1.9,
                rhu(y4, 1),
                ha="center",
                va="top",
                fontsize=7.1,
                color=C_BLUE,
                fontweight="bold",
            )
        else:
            ax_a.text(
                xi,
                yr - 2.1,
                rhu(yr, 1),
                ha="center",
                va="top",
                fontsize=7.0,
                color="#555555",
            )
            ax_a.text(
                xi,
                y4 + 1.3,
                rhu(y4, 1),
                ha="center",
                va="bottom",
                fontsize=7.1,
                color=C_BLUE,
                fontweight="bold",
            )
    ax_a.annotate(
        f"0-Label DT-v4 ({rhu(z_distill, 1)}%)\nbeats N=200 Real-Only ({rhu(y_real[-1], 1)}%)",
        xy=(x_pos[-1] - 0.04, z_distill + 0.1),
        xytext=(1.55, 81.4),
        fontsize=7.3,
        fontweight="bold",
        color=C_TEAL,
        arrowprops={"arrowstyle": "->", "color": C_TEAL, "lw": 0.9},
    )
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels([f"N={n}" for n in ns])
    ax_a.set_xlim(-0.25, 4.45)
    ax_a.set_xlabel("Manual Real Weak-KP Instances (0 Dense Polygons)")
    ax_a.set_ylabel("Caltech MARS 400 PCK@0.20L (%)")
    ax_a.set_ylim(54, 86.5)
    ax_a.yaxis.grid(True, linestyle="--", alpha=0.35)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.set_title(
        "A. Target-Lab Few-Shot Label Efficiency (Caltech MARS, seed 42)",
        loc="left",
        pad=7,
        fontsize=9.6,
    )
    ax_a.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=7.1,
    )

    # ── PANEL B: Cross-Lab Retention Under Target-Lab Adaptation ──
    ax_b = fig.add_subplot(gs[0, 1])
    for bench_k, ls, tag in (
        ("trimouse_3mice", "-", "TriMouse 3M"),
        ("tvm5k_13labs", "--", "TVM5K 13 Labs"),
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
            linestyle=ls,
            marker="o",
            color=C_GRAY,
            lw=1.4,
            ms=4.5,
            alpha=0.9,
            label=f"Real-Only ({tag})",
        )
        ax_b.plot(
            x_pos,
            yv3,
            linestyle=ls,
            marker="s",
            color=C_ORANGE,
            lw=1.6,
            ms=4.8,
            label=f"Sim v3 ({tag})",
        )
        ax_b.plot(
            x_pos,
            yv4,
            linestyle=ls,
            marker="D",
            color=C_BLUE if bench_k == "trimouse_3mice" else C_TEAL,
            lw=2.0,
            ms=5.2,
            label=f"DT-v4 ({tag})",
        )
        # Direct end-point annotations at N=200
        c_end = C_BLUE if bench_k == "trimouse_3mice" else C_TEAL
        ax_b.text(
            x_pos[-1] + 0.08,
            yv4[-1],
            f"{rhu(yv4[-1], 1)}%",
            va="center",
            fontsize=7.2,
            fontweight="bold",
            color=c_end,
        )
        ax_b.text(
            x_pos[-1] + 0.08,
            yv3[-1],
            f"{rhu(yv3[-1], 1)}%",
            va="center",
            fontsize=6.8,
            color=C_ORANGE,
        )

    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels([f"N={n}" for n in ns])
    ax_b.set_xlim(-0.2, 4.55)
    ax_b.set_xlabel("MARS Weak-KP Training Budget (Evaluated Zero-Shot on Unseen Labs)")
    ax_b.set_ylabel("Unseen Cross-Lab PCK@0.20L (%)")
    ax_b.set_ylim(0, 58)
    ax_b.yaxis.grid(True, linestyle="--", alpha=0.35)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.set_title(
        "B. Cross-Lab Retention During Target-Lab Fine-Tuning (seed 42)",
        loc="left",
        pad=7,
        fontsize=9.6,
    )
    ax_b.legend(
        loc="upper left",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=6.7,
        columnspacing=0.8,
    )

    # ── PANEL C: Sturman OFT 8-Video Leave-One-Video-Out Downstream Ethology ──
    ax_c = fig.add_subplot(gs[1, 0])
    e5_v3 = e5["sim_v3"]
    e5_v4 = e5["dt_v4_all_iso"]
    e5_fu = e5["dt_v4_full_distill0"]
    beh_cols = ["Macro-F1", "Grooming", "Unsupported", "Supported", "Exploring"]

    def _eth_vals(entry: Mapping[str, Any]) -> list[float]:
        return [
            float(entry["macro_f1"]),
            float(entry["per_class_f1"]["Grooming"]),
            float(entry["per_class_f1"]["Unsupported"]),
            float(entry["per_class_f1"]["Supported"]),
            float(entry["per_class_f1"]["Exploring"]),
        ]

    eth_series = [
        ("Silhouette-Only (0 OFT)", _eth_vals(e5_v4["silhouette_only"]), C_GRAY),
        (
            "Sim v3 Parts (0 OFT)",
            _eth_vals(e5_v3["dt_v4_body_parts_zeroshot"]),
            C_ORANGE,
        ),
        (
            "DT-v4 All Parts (0 OFT)",
            _eth_vals(e5_v4["dt_v4_body_parts_zeroshot"]),
            C_BLUE,
        ),
        ("Supervised DLC KPs", _eth_vals(e5_v4["supervised_dlc_keypoints"]), C_SLATE),
        (
            "DT-v4 Full+0L + DLC Fusion",
            _eth_vals(e5_fu["fusion_parts_plus_dlc"]),
            C_TEAL,
        ),
    ]
    xc = np.arange(len(beh_cols), dtype=np.float64)
    bw_c = 0.155
    off_c = (np.arange(len(eth_series)) - (len(eth_series) - 1) / 2.0) * bw_c
    for si, (slbl, vals, col) in enumerate(eth_series):
        bars_c = ax_c.bar(
            xc + off_c[si],
            vals,
            width=bw_c * 0.90,
            color=col,
            edgecolor="#222222",
            linewidth=0.45,
            label=slbl,
            zorder=3,
        )
        for bi, (rect, v) in enumerate(zip(bars_c, vals)):
            if si in (2, 3, 4) or (bi == 0 and si == 0):
                y_off = 1.1
                if bi == 1 and si == 3:
                    y_off = 6.2
                ax_c.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    v + y_off,
                    rhu(v, 1),
                    ha="center",
                    va="bottom",
                    fontsize=6.0,
                    fontweight="bold" if si in (2, 4) else "normal",
                )

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(beh_cols, fontsize=8.0)
    ax_c.set_ylabel("8-Video LOVO F1 Score (%)")
    ax_c.set_ylim(0, 95)
    ax_c.yaxis.grid(True, linestyle="--", alpha=0.35, zorder=0)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    e5_vids = int(e5_v4["n_videos"])
    e5_frames = int(e5_v4["n_frames"])
    ax_c.set_title(
        f"C. Downstream Ethology: Sturman OFT ({e5_vids} Videos, {e5_frames} Consensus Frames)",
        loc="left",
        pad=7,
        fontsize=9.6,
    )
    ax_c.legend(
        loc="upper right",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=6.7,
        columnspacing=0.8,
    )

    # ── PANEL D: Controlled Ablations, Negative Controls & Temporal Boundary ──
    ax_d = fig.add_subplot(gs[1, 1])
    iso_n = int(data.get("iso_budget_train_instances", 450))
    e4_n = int(e4["sim_v3"]["n_instances"])
    ablation_pairs = [
        (
            f"ADTS vs Generic\n(MARS 400, N={iso_n})",
            float(e1["dt_v4_core"]["mars_400"]["pck020"]["mean"]),
            float(e1["dt_v4_adts_mars"]["mars_400"]["pck020"]["mean"]),
            "DT-v4 Core",
            "DT-v4 ADTS",
        ),
        (
            "Naive Bg-Paste\n(TriMouse, Neg. Ctrl)",
            float(e1["dt_v4_multilab"]["trimouse_3mice"]["pck020"]["mean"]),
            float(e1["dt_v4_core"]["trimouse_3mice"]["pck020"]["mean"]),
            "Bg-Paste MultiLab",
            "Native 3D Core",
        ),
        (
            f"CalMS21 Mounting\n(PCK@0.2L, {e4_n} inst)",
            float(e4["sim_v3"]["single_frame_all"]["pck020"]),
            float(e4["dt_v4_full"]["single_frame_all"]["pck020"]),
            "Sim v3",
            "DT-v4 Full",
        ),
        (
            "CalMS21 Mounting\n(DT-v4 Full+0L Pol.)",
            float(e4["dt_v4_full_distill0"]["single_frame_all"]["polarity"]),
            float(e4["dt_v4_full_distill0"]["temporal_lock_all"]["polarity"]),
            "Single-Frame",
            "+Temp. Lock",
        ),
    ]
    yd = np.arange(len(ablation_pairs), dtype=np.float64)
    bh = 0.34
    for yi, (title_a, v_base, v_new, lbl_b, lbl_n) in enumerate(ablation_pairs):
        ax_d.barh(
            yi + bh / 2.0,
            v_base,
            height=bh * 0.90,
            color=C_ORANGE if "Neg" in title_a else C_GRAY,
            edgecolor="#222222",
            linewidth=0.5,
            zorder=3,
        )
        ax_d.barh(
            yi - bh / 2.0,
            v_new,
            height=bh * 0.90,
            color=C_TEAL if yi != 3 else C_BLUE,
            edgecolor="#222222",
            linewidth=0.5,
            zorder=3,
        )
        ax_d.text(
            v_base + 1.1,
            yi + bh / 2.0,
            f"{lbl_b}: {rhu(v_base, 1)}%",
            va="center",
            ha="left",
            fontsize=7.0,
            color="#333333",
        )
        delta_dec, delta_str = rhu_diff(v_new, v_base, 1)
        sign = "+" if delta_dec >= 0 else ""
        ax_d.text(
            v_new + 1.1,
            yi - bh / 2.0,
            f"{lbl_n}: {rhu(v_new, 1)}% ({sign}{delta_str})",
            va="center",
            ha="left",
            fontsize=7.1,
            fontweight="bold",
            color="#111111",
        )

    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([a[0] for a in ablation_pairs], fontsize=7.6)
    ax_d.invert_yaxis()
    ax_d.set_xlabel("Score (%)")
    ax_d.set_xlim(0, 114)
    ax_d.xaxis.grid(True, linestyle="--", alpha=0.35, zorder=0)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.set_title(
        "D. Ablations, Negative Control (Bg-Paste), & Prolonged-Mounting Boundary",
        loc="left",
        pad=7,
        fontsize=9.6,
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out = FIG_DIR / f"fig8_fewshot_and_ethology.{ext}"
        fig.savefig(str(out), dpi=300)
        print(f"Saved {out}")
    plt.close(fig)


def main() -> None:
    _setup_style()
    data = load_results()
    plot_fig7(data)
    plot_fig8(data)


if __name__ == "__main__":
    main()
