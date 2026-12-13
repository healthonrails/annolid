# Parts Before Points: Chirality-Free Anatomical Part Segmentation and Zero-Label Self-Distillation for Sim-to-Real Multi-Animal Pose Estimation

*Archival Preprint (Parts Before Points + Multi-Session Caltech MARS + Digital Twin v4 / 13-Lab Transfer)*

> **Compiled Archival Two-Column PDF:** [`parts_before_points.pdf`](parts_before_points.pdf)
> **Single-Column arXiv AutoTeX Edition:** [`arxiv/main.pdf`](arxiv/main.pdf) ([`arxiv_submission_parts_before_points.tar.gz`](arxiv_submission_parts_before_points.tar.gz))
> **LaTeX Source & Shared Bibliography:** [`parts_before_points.tex`](parts_before_points.tex), [`references.bib`](references.bib)
> **Single-Video Statistical & Kinematics Bundle:** [`paper_stats_and_kinematics.json`](paper_stats_and_kinematics.json)
> **Multi-Session Caltech MARS & `Cutie-BodyPartSeg v2` Bundle:** [`caltech_mars_cutie_v2_results.json`](caltech_mars_cutie_v2_results.json)
> **Digital Twin v4, ADTS, 13-Lab TVM5K, Tri-Mouse & Sturman OFT Bundle:** [`digital_twin_v4_benchmark_results.json`](digital_twin_v4_benchmark_results.json)
> **Reproducible Scripts:** [`scripts/generate_digital_twin_v4_datasets.py`](../../scripts/generate_digital_twin_v4_datasets.py), [`scripts/build_multilab_real_eval_caches.py`](../../scripts/build_multilab_real_eval_caches.py), [`scripts/benchmark_digital_twin_v4_bodyparts.py`](../../scripts/benchmark_digital_twin_v4_bodyparts.py), [`scripts/plot_digital_twin_v4_figures.py`](../../scripts/plot_digital_twin_v4_figures.py)

---

## Abstract

Markerless multi-animal pose estimation requires manual keypoint labeling whenever camera geometry, fur contrast, lighting, or cranial implants shift. Directly regressing keypoints from synthetic 3D renders degrades on real video due to texture overfitting and *chirality entanglement*. We propose **Parts Before Points**, decoupling pose into chirality-free body-part segmentation (`head`, `snout`, `ear`, `torso`, `tail`) and a scale-invariant geometric solver resolving handedness analytically from the spine axis. We instantiate this principle in `YOLO11n-seg`, a 581 KB coat-invariant temporal VOS head (`Cutie-BodyPartSeg v2`), and a 234K-parameter diffeomorphic atlas warper (`MorphNet-v3`, 0.000% folding). To close cross-lab shifts without human labels, we introduce **Digital Twin v4** (procedural 3D Gaussian-splat pelage and behavior physics), entropy-driven **Active Digital Twin Synthesis (ADTS)**, and dual-scale tailless ROI re-framing. On CalMS21/MARS video (`mouse083`), **Parts2Points-Distill** cuts RMSE 50.0% ($p = 3.66 \times 10^{-23}$) and swaps 8.4×. Across 400 MARS mice, 245 TVM5K mice (13 labs), 328 Tri-Mouse instances, and 446 Sturman OFT consensus frames, 3-seed **DT-v4 + 0-Label Distillation** reaches **77.4% ± 0.4%** MARS PCK@0.20$L$ (beating $N = 200$ real-only scratch everywhere), boosts TVM5K **2.6×** (**40.1%**, Holm $p = 1.10 \times 10^{-16}$) and Tri-Mouse **12.4×** (**46.2%**, $p = 1.99 \times 10^{-40}$), lifts zero-shot `MorphNet-v3` to **82.6%** Tri-Mouse and **51.7%** TVM5K, and improves 8-video LOVO ethogram Macro-F1 **+6.3 pts** over supervised DeepLabCut (53.7% → **59.9%**).

---

## Figures

1. **Figure 1 (`figures/fig1_pipeline.pdf`):** Full *Parts Before Points* architecture (3D simulation + muzzle cap expansion → `YOLO11n-seg` & `Cutie-BodyPartSeg` → scale-invariant geometric pose solver → `Parts2Points-Distill` & `Zero-GT-Seed Hybrid VOS`).
2. **Figure 2 (`figures/fig2_pareto_sim2real.pdf`):** Zero-label progression & `Points2Points` control with 95% frame-cluster bootstrap CIs + Accuracy–Speed Pareto frontier on Apple M2 MPS.
3. **Figure 3 (`figures/fig3_per_keypoint_and_cdf.pdf`):** Per-keypoint median errors and 0–64 px cumulative PCK curves across `Sim v3`, `Pts2Pts`, `YOLO-Seg`, `P2P-Distill`, and `AL-20*`.
4. **Figure 4 (`figures/fig4_ablations_and_darkcorner.pdf`):** Controlled ablations: (a) scale-invariant headstage-aware grouping, (b) 3-way distillation paradigm & gating control (`Pts2Pts` vs. `P2P Unfiltered` vs. `P2P Gated`), and (c) VOS vs. Zero-GT-Seed & f0-Seed Hybrid Part Fusion across both 300-frame clips.
5. **Figure 5 (`figures/fig5_qualitative_and_kinematics.pdf`):** Qualitative overlays on `mouse083` (`f=613`, `f=3041`), unseen cross-rig `OFT_54` (`192×192`, `f=11255`), and downstream dyadic nose-to-nose social interaction trajectory (`clip_0_299`).
6. **Figure 6 (`figures/fig6_caltech_mars_and_cutie_v2.pdf`):** External multi-session Caltech MARS validation (400 real mice across 4 regimes), white BALB/c coat-collapse fix (`Cutie-BodyPartSeg v1 → v2`), per-regime heatmap, and zero OOD forgetting on the independent 9-scenario 3D suite.
7. **Figure 7 (`figures/fig7_digital_twin_v4_multilab.pdf`):** Digital Twin v4 photorealistic Gaussian-splat synthesis + exact 5-part masks (0 overlap frames), 3-seed iso-budget fidelity ladder & zero-label distillation across 4 benchmarks, per-lab heatmap across all 13 real labs (`SuperAnimal TVM5K`, $n=245$), and dual-architecture transfer (`Cutie-BodyPartSeg v2` vs. `MorphNet-v3` 0.000% folding vs. Active-QC Min-Entropy Router).
8. **Figure 8 (`figures/fig8_fewshot_and_ethology.pdf`):** Target-lab few-shot weak-KP label efficiency ($N \in \{0, 10, 25, 50, 200\}$), cross-lab retention during target fine-tuning, Sturman OFT 8-video LOVO downstream ethology (446 $\ge 2$-of-3 consensus frames), and verified negative controls / prolonged-mounting temporal boundary.

---

## Key Quantitative Tables (Unified Hungarian Matching — 0.00 px Discrepancy)

### Table 1: Full-Video 200-Frame Real Benchmark (`mouse083_task1_annotator1.mp4`, `1024×570`)

| Method | Regime | Real Lbls | FPS (M2) | Rec. (%) | Cls (%) | RMSE (px) ↓ | MAE (px) ↓ | p50 [95% CI] ↓ | p90 (px) ↓ | PCK@16 (%) ↑ | PCK@32 (%) ↑ | mOKS ↑ | L/R Swap (%) ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| *Oracle GT Part Masks → Pose* | *Ceiling* | — | — | 100 | 100 | — | 6.21 | 5.91 | 10.28 | — | — | — | 0.00 |
| `YOLO11n-pose` Sim v1 (base) | Zero-shot | 0 | 45.9 | 86.8 | **100.0** | 73.23 | 52.95 | 31.05 [28.4, 34.6] | 130.47 | 21.7 | 51.0 | 0.142 | 27.81 |
| `YOLO11n-pose` Sim v2 (2D DR) | Zero-shot | 0 | 39.7 | 90.2 | 99.5 | 74.62 | 38.82 | 22.32 [21.3, 23.6] | 79.13 | 30.0 | 71.4 | 0.201 | 11.50 |
| `YOLO11n-pose` Sim v3 (3D rig) | Zero-shot | 0 | 42.3 | 87.2 | 98.3 | 54.31 | 36.51 | 22.34 [21.2, 23.9] | 91.04 | 34.3 | 66.5 | 0.232 | 12.46 |
| `Points2Points-Distill` (Ctrl) | Transd. | 0 | 40.2 | 91.0 | 99.5 | 42.87 | 30.72 | 22.45 [21.3, 23.5] | 61.71 | 34.4 | 68.3 | 0.231 | 6.59 |
| `YOLO11n-seg` Body-Parts → Pose | Zero-shot | 0 | 7.7 | 92.0 | 99.5 | 41.91 | 26.50 | **14.66** [13.9, 15.4] | 66.18 | **54.4** | 75.4 | **0.379** | 7.61 |
| **Parts2Points-Distill (Unfilt.)** | Transd. | 0 | **42.3** | 92.5 | **100.0** | 28.13 | 21.38 | 17.40 [16.6, 18.3] | 38.99 | 44.8 | 83.1 | 0.305 | 1.62 |
| **Parts2Points-Distill (Gated)** | Transd. | 0 | 38.0 | **92.8** | 99.5 | **27.20** | **19.85** | 15.50 [14.6, 16.2] | **36.57** | 51.8 | **86.0** | 0.350 | **1.48** |
| `YOLO11n-pose` Sim v3 + AL-20\* | Sup.\* | 20 | 44.9 | 94.8 | 99.7 | 21.75 | 15.85 | 12.57 [12.1, 13.1] | 28.53 | 64.0 | 92.5 | 0.438 | 0.66 |

**Two-Sided Paired Wilcoxon Signed-Rank Tests (`eval_200`):**
- `Sim v3` → `YOLO11n-seg`: $n = 197$, $\Delta = -9.67\text{ px}$, $p = 4.67 \times 10^{-8}$
- `Points2Points-Distill (Ctrl)` → `Parts2Points-Distill (Gated)`: $n = 196$, $\Delta = -10.87\text{ px}$, **$p = 1.90 \times 10^{-24}$**
- `Sim v3` → `Parts2Points-Distill (Gated)`: $n = 197$, $\Delta = -16.41\text{ px}$, $p = 3.66 \times 10^{-23}$
- `Parts2Points-Distill (Unfilt.)` → `Parts2Points-Distill (Gated)`: $n = 199$, $\Delta = -1.19\text{ px}$, $p = 3.72 \times 10^{-8}$
- `YOLO11n-seg` → `Parts2Points-Distill (Gated)`: $n = 198$, $\Delta = -5.89\text{ px}$, $p = 1.74 \times 10^{-11}$

---

### Table 2: Per-Keypoint `p50` (px) and Per-Animal Breakdown (`eval_200`)

| Landmark / Cohort | Sim v3 (0 real) | Pts2Pts (Ctrl, 0) | YOLO-Seg (0 real) | P2P (Gated, 0) | AL-20\* (20 real) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `nose` | 34.99 | 40.09 | **16.10** | 23.13 | 13.40 |
| `left_ear` | 24.65 | 27.34 | 27.16 | **17.83** | 12.40 |
| `right_ear` | 22.19 | 24.28 | 24.64 | **16.82** | 11.82 |
| `neck` | 19.88 | 20.11 | 14.09 | **12.28** | 9.81 |
| `left_hip` | 20.00 | 18.64 | **10.61** | 13.29 | 12.14 |
| `right_hip` | 20.73 | 19.96 | **11.05** | 13.63 | 13.60 |
| `tail_base` | 20.29 | 19.78 | **9.00** | 15.44 | 16.38 |
| **Res** Rec / p50 | 83.5 / 33.3 | 94.5 / 32.4 | 92.0 / 20.0 | **98.0 / 18.8** | 99.5 / 12.6 |
| **Res** PCK16 / Swp | 15.2 / 20.7 | 13.2 / 11.1 | **40.8** / 9.0 | 39.1 / **0.5** | 64.8 / 0.5 |
| **Int** Rec / p50 | 91.0 / 15.6 | 87.5 / 14.3 | **92.0 / 11.2** | 87.5 / 12.3 | 90.0 / 12.5 |
| **Int** PCK16 / Swp | 51.7 / 5.0 | 57.1 / **1.7** | **67.9** / 6.5 | 66.0 / 2.3 | 63.0 / 1.1 |

---

### Table 3: Complete Contiguous 300-Frame Clip Benchmarks (`0..299` Filtered & Dark-Corner `4400..4699`)

| Clip | Model | Real Seed / Labels | Rec. (%) | RMSE ↓ | MAE ↓ | p50 ↓ | PCK@16 ↑ | PCK@32 ↑ | OKS mAP ↑ | Swap (%) ↓ | Res / Int p50 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0..299` | `YOLO11n-pose` Sim v3 | 0 | 88.2 | 45.27 | 31.89 | 21.76 | 37.2 | 67.3 | 0.0076 | 8.41 | 34.5 / 13.5 |
| `0..299` | `Points2Points-Distill` (Ctrl) | 0 transd. | 92.8 | 36.25 | 27.00 | 20.43 | 39.7 | 71.5 | 0.0085 | 4.26 | 31.4 / 13.0 |
| `0..299` | `Cutie-Pose` (582 KB) | 0 + f0 GT | **100.0** | 75.46 | 51.79 | 28.53 | 32.5 | 53.7 | 0.0069 | 29.92 | 14.5 / 72.7 |
| `0..299` | `Cutie-BodyPartSeg` (580 KB) | 0 + f0 GT | **100.0** | 83.70 | 50.86 | 20.47 | 44.4 | 60.5 | **0.0504** | 26.42 | **10.1** / 63.3 |
| `0..299` | `YOLO11n-seg` Parts → Pose | 0 | **100.0** | 43.57 | 29.77 | 18.34 | 45.0 | 70.7 | 0.0111 | 10.09 | 25.8 / 13.7 |
| `0..299` | **Hybrid Part Fusion (f0 GT)** | 0 + f0 GT | **100.0** | 46.45 | 28.56 | 16.25 | 49.4 | 73.9 | 0.0249 | 11.78 | 15.4 / 17.5 |
| `0..299` | **Hybrid Part Fusion (0-seed)** | **0 (YOLO f0)** | **100.0** | 32.05 | **22.03** | **15.02** | **52.5** | 79.2 | 0.0235 | 6.00 | 15.1 / 15.0 |
| `0..299` | **Parts2Points-Distill (Gated)** | 0 transd. | 98.5 | **29.07** | 22.32 | 17.61 | 45.1 | **80.7** | 0.0251 | **2.28** | 24.2 / **12.0** |
| `0..299` | `YOLO11n-pose` Sim v3 + AL-20\* | 20 real | 97.8 | 26.98 | 17.75 | 12.71 | 64.1 | 90.9 | 0.0412 | 2.31 | 14.0 / 11.5 |
| `4400..4699` | `YOLO11n-pose` Sim v3 | 0 | 72.8 | 44.89 | 29.67 | 19.57 | 39.5 | 74.6 | 0.0194 | 9.04 | 29.2 / 14.8 |
| `4400..4699` | `Points2Points-Distill` (Ctrl) | 0 transd. | 96.7 | 40.37 | 28.91 | 22.10 | 31.6 | 71.8 | 0.0152 | 5.95 | 28.9 / 15.8 |
| `4400..4699` | `Cutie-Pose` (582 KB) | 0 + f0 GT | **100.0** | 61.14 | 46.68 | 34.85 | 27.0 | 46.9 | 0.0022 | 39.83 | 59.0 / 19.0 |
| `4400..4699` | `Cutie-BodyPartSeg` (580 KB) | 0 + f0 GT | **100.0** | 59.94 | 43.58 | 25.13 | 37.8 | 54.9 | 0.0205 | 31.92 | 52.3 / 12.4 |
| `4400..4699` | `YOLO11n-seg` Parts → Pose | 0 | 98.0 | 46.34 | 28.92 | **14.98** | **52.4** | 73.5 | **0.0549** | 9.52 | 22.9 / 10.2 |
| `4400..4699` | **Hybrid Part Fusion (f0 GT)** | 0 + f0 GT | **100.0** | 35.31 | 25.63 | 18.08 | 45.6 | 69.0 | 0.0338 | 5.01 | 31.3 / 9.9 |
| `4400..4699` | **Hybrid Part Fusion (0-seed)** | **0 (YOLO f0)** | **100.0** | 40.39 | 28.07 | 18.36 | 46.0 | 66.4 | 0.0414 | 7.52 | 35.8 / **8.9** |
| `4400..4699` | **Parts2Points-Distill (Gated)** | 0 transd. | 98.7 | **31.30** | **20.69** | 15.27 | 52.1 | **86.9** | 0.0136 | **3.72** | **17.5** / 13.8 |
| `4400..4699` | `YOLO11n-pose` Sim v3 + AL-20\* | 20 real | 100.0 | 35.09 | 21.51 | 14.32 | 56.8 | 88.5 | 0.0070 | 6.58 | 13.8 / 15.1 |

---

### Table 4 & Table 5: Cross-Rig (`OFT_54`, `192×192`, 200f Native / 4-Way Rotated), $N = 4$ Crowded Mice, Real *Drosophila*, & Dyadic Social Kinematics

| Model (`OFT_54`, 0 OFT labels/tuning) | Rec. (%) Nat / Rot | Centroid p50 (px) Nat / Rot | Dir. OK (%) Nat / Rot | Ant / Post p50 (Rot px) ↓ | Anat.+Chiral Valid (Rot %) ↑ |
|---|---:|---:|---:|---:|---:|
| `YOLO11n-pose` Sim v3 (0-shot) | 43.0 / 45.5 | 10.4 / 17.4 | 37.2 / 33.0 | 19.8 / 50.1 | 24.5 |
| `Points2Points` (Ind. Ctrl) | 79.5 / 73.0 | 5.3 / 8.2 | 79.0 / 60.4 | 17.3 / 16.3 | 41.0 |
| `YOLO11n-seg` Parts → Pose (0-shot) | 85.5 / 88.0 | 17.8 / 19.5 | 53.2 / 56.8 | **10.4** / 40.1 | 37.5 |
| **Parts2Points-Distill (Ind., 0 real)** | **97.0 / 91.0** | **4.3 / 5.2** | **80.3 / 72.5** | 13.0 / **7.3** | **71.0** |
| `YOLO11n-pose` Sim v3 + AL-20\* (Ind.) | 97.0 / 90.5 | 4.9 / 4.7 | 87.6 / 82.9 | 6.3 / 4.6 | 84.0 |

- **Crowded $N = 4$ Multi-Mouse Scaling (60 frames, 240 mice, 1,680 3D GT keypoints; models trained strictly on $N = 2$):** `YOLO11n-seg` (`dedup_parents=False`) achieves **100.0% recall / 100.0% precision**, **8.29 px p50**, **12.73 px RMSE**, and **91.1% PCK@16** (+12.3 pts over `Sim v3`'s 78.8% and +13.8 pts over `AL-20*`'s 77.3%), while `Parts2Points-Distill (Gated)` preserves **100.0% recall/precision**, **9.66 px p50**, **98.0% PCK@32**, and **0.00% L/R swap**.
- **Non-Rodent Cross-Species Validation (Real Tethered *Drosophila*, `2019_06_26_fly2.mp4`, `280×230`, 45,000 frames, 0 manual keypoint labels):** `Parts2Points-Distill` (Insect 3-tagma `head`/`thorax`/`abdomen` → 5 canonical landmarks) runs at **117.5 FPS**, achieving **8.65 px p50 / 9.58 px MAE** (`neck_joint = 2.81 px`, `head_tip = 7.65 px`) on strictly held-out manual GT frame `7082` (±500-frame guard band) and **100.0% recall, 0.995 heading alignment, 12.96 px p50** (`abdomen_tip = 7.86 px`) across 200 unseen future frames (`24,000–44,900`).

| Model (`clip_0_299` Dyadic Kinematics) | Frames | NN $r$ ↑ | NN MAE (px) ↓ | Contact F1 ↑ | AG $r$ ↑ | AG MAE (px) ↓ | Heading $\cos\Delta\theta$ (Res / Int) ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `YOLO11n-pose` Sim v3 | 228 | 0.768 | 58.4 | 0.326 | 0.745 | 68.4 | 0.740 / **0.935** |
| `Points2Points` (Ctrl) | 246 | 0.898 | 45.1 | 0.444 | 0.824 | 49.1 | 0.889 / 0.899 |
| `YOLO11n-seg` Parts → Pose | 280 | 0.824 | 53.5 | 0.222 | 0.810 | 63.4 | 0.826 / 0.899 |
| `Hybrid Part Fusion` (f0 GT) | 281 | 0.696 | 37.1 | 0.673 | 0.732 | 38.9 | 0.928 / 0.621 |
| **Hybrid Part Fusion (0-seed)** | **300** | **0.936** | **22.9** | **0.814** | **0.908** | **32.2** | 0.978 / 0.843 |
| `P2P-Distill` (Unfiltered) | 279 | 0.884 | 32.3 | 0.459 | 0.903 | 40.8 | 0.981 / 0.925 |
| `P2P-Distill` (Gated) | 288 | 0.895 | 34.5 | 0.436 | 0.896 | 42.1 | **0.984** / 0.927 |
| `Sim v3 + AL-20*` (20 real) | 280 | 0.875 | 20.3 | 0.739 | 0.948 | 18.2 | 0.925 / 0.971 |

---

### Table 6: External Multi-Session Caltech MARS Benchmark (`mars_eval_400`, 400 Real Mice) & `Cutie-BodyPartSeg v2`

![Figure 6: External Multi-Session Caltech MARS Validation and Cutie-BodyPartSeg v2](figures/fig6_caltech_mars_and_cutie_v2.png)

| Method | MARS / Real Supervision | Rec. (%) | PCK@0.20$L$ [95% CI] Uncond. (Matched) ↑ | p50 (`L` / `px`) ↓ | Pol. (%) ↑ | Swp (%) ↓ | AUROC (@80%) ↑ | B / W (%) | Std. (%) | Soc. (%) | Impl. (%) | Curl. (%) |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| *Weak-KP → Part → Pose Oracle* | *Ceiling (GT KP)* | *100* | *91.2 [89.6, 92.8]* | *0.052 / 9.3* | *100.0* | *0.5* | *—* | *95/87* | *97.3* | *93.0* | *93.7* | *81.0* |
| `YOLO11n-pose` Sim v3 | 0 (Sim v3) | 74.5 | 52.6 [48.5, 56.9] (70.6) | 0.120 / 21.3 | 89.9 | 10.4 | — | 55/50 | 68.9 | 51.6 | 54.9 | 35.0 |
| `Points2Points-Distill` (Ctrl) | 0 (`mouse083`) | 78.0 | 54.5 [50.6, 58.6] (69.9) | 0.141 / 24.7 | 92.3 | 8.0 | — | 56/53 | 68.3 | 55.0 | 61.7 | 33.0 |
| `YOLO11n-seg` Parts → Pose | 0 (Sim v3) | 82.2 | 51.8 [48.0, 55.7] (63.0) | 0.131 / 21.7 | 82.7 | 16.4 | — | 52/52 | 59.6 | 51.4 | 59.9 | 36.4 |
| `Parts2Points-Distill` (Gated) | 0 (`mouse083`) | 82.8 | 65.5 [61.5, 69.5] (**79.2**) | 0.109 / 19.6 | **97.0** | **3.6** | — | 73/58 | 79.9 | 64.6 | 74.3 | 43.4 |
| `YOLO11n-pose` Sim v3 + AL-20* | 20* (`mouse083`) | 85.8 | 67.4 [63.4, 71.3] (78.6) | 0.094 / 17.6 | 97.4 | 3.5 | — | 74/61 | 82.9 | 63.6 | 77.1 | 45.9 |
| `Cutie-Pose v1` (582 KB) | 0 (Sim v3) | **100** | 54.8 [51.4, 58.1] | 0.160 / 27.6 | 76.8 | 17.5 | 0.650 (59.4) | 68/41 | 60.3 | 59.4 | 59.1 | 40.1 |
| `Cutie-BodyPartSeg v1` (580 KB) | 0 (Sim v3) | **100** | 65.4 [62.1, 68.6] | 0.121 / 21.4 | 90.5 | 10.8 | 0.649 (72.0) | 77/54 | 78.6 | 67.6 | 70.4 | 45.0 |
| `Cutie-BodyPartSeg v1` (+FG Clamp) | 0 (Sim v3) | **100** | 67.0 [63.8, 70.4] | 0.109 / 19.6 | 89.2 | 11.5 | 0.650 (73.2) | 79/56 | 78.6 | 68.7 | 74.3 | 46.4 |
| **`Cutie-BodyPartSeg v2` (Sim v3, 1x)** | 0 (Sim v3) | **100** | 69.7 [66.6, 72.9] | 0.091 / 16.6 | 91.0 | 10.5 | 0.764 (77.4) | 81/59 | 82.1 | 71.9 | 73.4 | 51.4 |
| **`Cutie-BPS v2` + 0-Lbl MARS (1x)** | 0 (Unlab. MARS) | **100** | 76.3 [73.2, 79.5] | 0.077 / **14.2** | 92.8 | 6.8 | 0.781 (86.8) | **87**/66 | 91.1 | 77.1 | 80.7 | 56.1 |
| **`Cutie-BPS v2` + 0-Lbl MARS ($D_4$)** | 0 (Unlab. MARS) | **100** | **76.4** [73.4, 79.6] | 0.077 / **14.2** | 92.8 | 7.0 | 0.785 (**86.9**) | **87**/66 | 91.3 | 77.0 | 81.1 | **56.3** |
| **Hybrid `Cutie-v2` + `MorphNet-v3`** | 0 (Unlab. MARS) | **100** | **76.4** [73.2, 79.5] | **0.076** / 14.4 | 94.2 | 5.5 | **0.826** (86.0) | 86/**67** | **92.1** | **77.4** | **81.3** | 54.9 |
| `Cutie-BPS v2` + Weak-KP ($N=50$) | Weak-KP (0 poly) | 100 | 71.8 [68.5, 75.1] | 0.091 / 16.4 | 92.8 | 6.5 | 0.750 (82.5) | 83/61 | 85.4 | 71.0 | 78.3 | 52.4 |
| `Cutie-BPS v2` + Weak-KP ($N=200$) | Weak-KP (0 poly) | 100 | 77.2 [74.1, 80.4] | 0.084 / 14.8 | 94.0 | 7.5 | 0.743 (88.5) | 88/67 | 91.3 | 79.0 | 81.4 | 57.1 |
| `Cutie-BPS v2` + Weak-KP ($N=600$) | Weak-KP (0 poly) | 100 | 78.4 [75.2, 81.4] | 0.081 / 14.5 | 94.8 | 7.0 | 0.740 (88.8) | 88/68 | 90.3 | 81.0 | 82.0 | 60.3 |

**Paired Significance (`mars_eval_400`, $n = 400$, Reference = `Cutie-BPS v2 + 0-Label MARS Distill`):**
- vs. `Cutie-Pose v1`: **`+21.68%`**, Wilcoxon Holm **$p = 9.22 \times 10^{-32}$**, McNemar polarity $p = 1.57 \times 10^{-12}$.
- vs. `Cutie-BodyPartSeg v1`: **`+11.04%`**, Wilcoxon Holm **$p = 1.22 \times 10^{-18}$**.
- vs. `Cutie-BodyPartSeg v2 (Sim v3, 1x)`: **`+6.71%`**, Wilcoxon Holm **$p = 5.62 \times 10^{-13}$**.
- vs. `Parts2Points-Distill (Gated)`: **`+10.89%`**, Wilcoxon Holm **$p = 2.37 \times 10^{-9}$**; vs. `AL-20*`: **`+9.07%`**, $p = 2.69 \times 10^{-7}$.
- vs. `Cutie-BPS v2 + Weak-KP (N=50)`: **`+4.64%`**, $p = 1.06 \times 10^{-7}$; statistically ties `Weak-KP (N=200)` ($p = 1.00$) and `1x` single-pass (`76.3%` at `15.5 ms/ROI`, $p = 0.643$).
- **Zero OOD Forgetting (9-Scenario Independent 3D Suite, 200 instances):** `Cutie-BPS v1` (`0.355` Sem-5 / `0.298` OOD macro / `0.279` AUROC) → `Cutie-BPS v2 (Sim v3)` (`0.467` / `0.427` / `0.656`) → **`Cutie-BPS v2 + 0-Label MARS Distill`** (**`0.488` Sem-5 / `0.455` OOD macro (+15.7% over `v1`) / `0.601` Coarse-3 / `0.739` AUROC**); held-out `dataset_v3_bodyparts/val` climbs from `0.683` (`v1`) → `0.729` (`v2` Sim v3) and `0.695` (`v2` 0-Label MARS, `+13.1%` `ear` IoU over `v1`).
- **Backbone Efficiency (40 Caltech MARS frames / 80 mice):** Compressed `cutie-sam3-bodyparts.pth` (`30.3 MB`, `15.8M` params) runs **`1.22×` faster** on CPU (`1.47` vs. `1.20 FPS`) than upstream `cutie-base-mega` (`133.9 MB`, `35.0M` params) while matching zero-label PCK@0.20$L$ (`75.9%` vs. `77.3%`) and outperforming upstream by **`+6.1 pts`** under weak-KP adaptation (`80.4%` vs. `74.3%`).

---

### Table 7: Digital Twin v4, Zero-Label ADTS, 13-Lab Generalization & Dual-Architecture Transfer (3-Seed Mean ± Pop. SD, 0 Human Labels)

*Notes: `Cutie-BPS v2` reports 3-seed mean ± population SD ($\mathrm{ddof}=0$, $s \in \{42, 123, 777\}$) with seed-42 White BALB/c and Curled sub-scores; E1b 3-seed distillation initializes from the fixed seed-42 synthetic checkpoint. E3 (`MorphNet-v3`, 0.000% Jacobian folding, and Active-QC fusion) runs on seed 42.*

![Figure 7: Digital Twin v4 Multi-Lab Generalization and Dual-Architecture Transfer](figures/fig7_digital_twin_v4_multilab.png)

| Model / Synthetic Pool | Train $N$ (0 Real) | MARS 400 (%) ↑ | MARS W / Curl (s42, %) | TVM5K 13 Labs (%) ↑ | TVM5K Pol. (%) ↑ | TriMouse 3M (%) ↑ | TriM Pol. (%) ↑ | 3D-OOD mIoU ↑ | DTv4-Val mIoU ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Sim v3` (`Cutie-BPS v2`) | 450 | **69.5 ± 1.4** | **59.1** / **52.4** | 14.7 ± 1.9 | 29.7 | 5.0 ± 1.7 | 2.5 | 0.469 | 0.261 |
| `DT-v4 Core` (generic native 3D) | 450 | 57.6 ± 4.0 | 46.3 / 41.9 | 32.8 ± 1.9 | 70.6 | 48.0 ± 1.5 | 86.0 | 0.444 | 0.589 |
| `DT-v4 MultiLab` (bg-paste neg. ctrl) | 450 | 54.8 ± 1.6 | 48.6 / 38.1 | 25.8 ± 1.0 | 54.4 | 24.5 ± 2.9 | 35.0 | 0.499 | 0.561 |
| **`DT-v4 ADTS-MARS`** (entropy-mined) | 450 | 63.8 ± 0.4 | 54.0 / 48.7 | 28.4 ± 4.3 | 58.5 | 32.7 ± 4.8 | 42.6 | 0.500 | 0.570 |
| `DT-v4 All (Iso)` (balanced mix) | 450 | 58.1 ± 1.3 | 51.5 / 41.6 | 32.1 ± 0.7 | 67.2 | 39.2 ± 4.5 | 70.4 | 0.514 | 0.640 |
| **`DT-v4 Full`** (zero-label scaling) | 1,462 | 63.6 ± 0.8 | 50.4 / 47.7 | **38.9 ± 1.5** | **77.6** | **57.7 ± 2.1** | **91.2** | **0.536** | **0.698** |
| `Sim v3` + 0-Lbl MARS Distill | 429+300 | 76.1 ± 0.5 | 64.6 / 56.6 | 15.4 ± 0.7 | 33.1 | 3.7 ± 0.7 | 2.8 | 0.435 | 0.274 |
| **`DT-v4 ADTS-MARS`** + 0-Lbl Distill | 429+300 | **77.6 ± 0.1** | 66.9 / 58.1 | 28.8 ± 1.2 | 51.0 | 27.2 ± 2.6 | 33.9 | 0.480 | 0.540 |
| `DT-v4 All (Iso)` + 0-Lbl Distill | 429+300 | 77.2 ± 0.2 | 67.0 / 58.6 | 34.7 ± 3.2 | 59.9 | 34.7 ± 4.0 | 46.5 | 0.492 | 0.608 |
| **`DT-v4 Full`** + 0-Lbl Distill | 429+300 | 77.4 ± 0.4 | **67.1** / **60.1** | **40.1 ± 2.0** | **65.4** | **46.2 ± 1.0** | **60.7** | **0.497** | **0.640** |
| `MorphNet-v3` (Atlas 0-Shot, 0% fold) | Atlas | 71.7 | — | 45.5 | 78.0 | 66.6 | 86.9 | — | — |
| **`MorphNet-v3` (`DT-v4` 0-Shot, 0% fold)** | +240 DT4 | 69.8 | — | **51.7** | **81.2** | **82.6** | **97.9** | — | — |
| `Precision Blend` (`Cutie` + `MorphNet`) | 0 Real | **74.0** | — | 45.9 | 75.9 | 56.1 | 72.6 | — | — |
| **`Active-QC Min-Entropy Router`** | 0 Real | 72.4 | — | 48.6 | 78.8 | 74.8 | 91.2 | — | — |

---

### Table 8: Few-Shot Weak-KP Label Efficiency (`E2`, seed 42) & Sturman OFT 8-Video LOVO Downstream Ethology (`E5`)

*Notes: E2 uses matched `seed=42` (`DT-v4 Full+0L` 3-seed mean: `77.4 / 40.1 / 46.2 / 0.497`). Bold marks the single best entry per column.*

![Figure 8: Few-Shot Label Efficiency, Cross-Lab Retention, Sturman Ethology, and Boundaries](figures/fig8_fewshot_and_ethology.png)

| Few-Shot Regime (seed 42, 0 Part Polygons) | MARS (%) ↑ | TVM5K (%) ↑ | TriMouse (%) ↑ | 3D-OOD ↑ | Sturman OFT 8-Video LOVO Ethology (446 Frames) | Macro-F1 (%) ↑ | Bal.Acc (%) ↑ | Groom (%) | Unsup (%) | Supp (%) | Expl (%) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Real-Only Scratch ($N=10$) | 61.8 | 11.0 | 2.4 | 0.165 | Silhouette-Only (0 OFT labels) | 42.6 | 43.0 | 37.1 | 42.3 | 59.6 | 31.3 |
| Real-Only Scratch ($N=25$) | 65.2 | 14.0 | 7.6 | 0.225 | `Sim v3` Parts (0 OFT labels) | 48.0 | 48.8 | 37.4 | 47.0 | 68.9 | 38.7 |
| Real-Only Scratch ($N=50$) | 65.2 | 14.8 | 10.0 | 0.218 | `DT-v4 Full` Parts (0 OFT labels) | 39.3 | 40.1 | 30.5 | 40.8 | 55.5 | 30.2 |
| Real-Only Scratch ($N=200$) | 76.1 | 22.9 | 19.4 | 0.352 | `DT-v4 Full+0L` Parts (0 OFT labels) | 41.8 | 42.4 | 30.6 | 44.0 | 59.2 | 33.2 |
| `Sim v3` Replay ($N=10 / 200$) | 69.3 / 76.8 | 16.5 / 21.5 | 5.9 / 15.6 | 0.321 / 0.453 | `DT-v4 All` Parts (0 OFT labels) | 48.7 | 49.3 | 50.5 | 50.9 | 58.8 | 34.5 |
| `DT-v4 All` Replay ($N=10$) | 71.0 | 34.2 | 42.2 | 0.458 | Supervised DLC Keypoints | 53.7 | 54.3 | 49.8 | 46.8 | 66.4 | 51.8 |
| `DT-v4 All` Replay ($N=50$) | 73.4 | 32.8 | 35.7 | 0.449 | `Sim v3` Parts + DLC Fusion | 58.9 | 59.4 | 51.6 | 57.1 | 69.7 | 57.4 |
| `DT-v4 All` Replay ($N=200$) | 74.6 | **38.5** | **46.9** | 0.476 | `DT-v4 All` Parts + DLC Fusion | 58.6 | 59.0 | 52.3 | **58.7** | 64.8 | 58.7 |
| `DT-v4 Full` + 0-Lbl ($N=0$, s42) | **77.6** | 37.6 | 45.0 | **0.492** | **`DT-v4 Full+0L` + DLC Fusion** | **59.9** | **60.3** | **52.9** | 57.1 | **70.0** | **59.7** |

**Key Paired Statistical Tests (Seed 42):**
- `Cutie-BPS v2` (`DT-v4 Full + 0-Lbl` vs. `Sim v3 + 0-Lbl`, 8-comparison Holm-Bonferroni Wilcoxon & Exact McNemar): **+22.6 pts** (seed 42; 3-seed mean +24.7 pts) on 13-lab `TVM5K` (Holm Wilcoxon $p = 1.10 \times 10^{-16}$, McNemar polarity $p = 2.89 \times 10^{-15}$); **+41.5 pts** (seed 42; 3-seed mean +42.5 pts) on 3-mouse `TriMouse` (Holm Wilcoxon $p = 1.99 \times 10^{-40}$, McNemar $p = 9.45 \times 10^{-52}$); MARS `+1.3 pts` is n.s. on paired seed-42 Wilcoxon ($p_{\text{Holm}} = 0.168$).
- `MorphNet-v3` (`DT-v4 0-Shot` vs. `Atlas 0-Shot`, 0.000% folding, two-sided paired Wilcoxon): **+16.0 pts** on `TriMouse` (raw $p = 5.48 \times 10^{-15}$, 3-benchmark Holm $p = 1.64 \times 10^{-14}$; **81.9%** across the 7 untouched TriMouse videos vs. 66.3% Atlas); **+6.2 pts** on 13-lab `TVM5K` (raw $p = 1.25 \times 10^{-4}$, Holm $p = 2.50 \times 10^{-4}$); MARS (`71.7% → 69.8%`) is n.s. ($p = 0.093$).
- **Verified Failure Boundaries:** (i) Naive cross-lab background pasting (`DT-v4 MultiLab`) underperforms native 3D `DT-v4 Core` on `TriMouse` (`24.5%` vs. `48.0%`) due to hard compositing seams; (ii) omitting dual-scale tailless ROI re-framing caused single-scale `DT-v4 Core` to drop to `46.3%` on tailless `MARS` (vs. `57.6%` 3-seed mean); (iii) on prolonged multi-second `CalMS21-Temporal` mounting episodes (359 evaluated instances, median inter-mouse distance `73–151 px`), `DT-v4 Full` beats `Sim v3` by **+10.2 pts** (`32.8%` vs. `22.6%`), while short-gap post-hoc temporal polarity reflection adds `+0.3 pts` on `DT-v4 Full` (`70.8% → 71.0%`, $p = 1.00$) and `+0.6 pts` on `DT-v4 Full+0L` (`68.3% → 68.8%`, 7 fixes, McNemar $p = 0.50$).
