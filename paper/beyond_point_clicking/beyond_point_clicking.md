# Pose Is Not All You Need

**Task-Adaptive Perception Routing and Conformal Distillation for Animal Behavior**

*Chen Yang — Dept. of Psychology, Cornell University, Ithaca, NY 14853 (`cy384@cornell.edu`) — December 2026*
*Companion PDF:* [beyond_point_clicking.pdf](beyond_point_clicking.pdf) | *LaTeX source:* [beyond_point_clicking.tex](beyond_point_clicking.tex)

---

## Abstract

Computational ethology has converged on a default workflow: annotate keypoints, train a pose estimator, and infer behavior from coordinates. As vision–language models (VLMs) automate keypoint drafting and video reasoning, a foundational question comes into focus: **when should we estimate pose at all, and when do sparse coordinates discard the biological signal?** We develop an information-theoretic and $\mathcal{V}$-information framework—the Q1–Q4 Representation-Task Phase Diagram—implemented in Annolid via dual-system routing, offline distillation, and Mondrian conformal calibration (`annolid/services/perception_router.py`, `annolid/services/vlm_benchmark_kit.py`). Across four public benchmarks ($44+$ animals, $>560{,}000$ frames: Sturman OFT, CalMS21, coat-identical maDLC Tri-Mouse, and MARS), we establish four enduring findings: (i) sparse landmarks incur arena ($\Delta_{\text{arena}}$) and morphological ($\Delta_{\text{morph}}$) bottlenecks, yielding cross-camera collapse (`69.7% → 63.4%`), non-significant grooming bout correlation ($r=0.30$), and chance implant detection (`45.0%` vs. `100.0%` zero-shot VLM); (ii) real Cutie segmentation rescues `+35.1 pp` human-GT F1 on `mouse083` and achieves `100.0%` zero-reset identity on coat-identical Tri-Mouse (luminance Re-ID: `28.7%`); (iii) distilling recall-gated VLM labels with `+20%` active review beats `100/100` random draws ($p_{\text{MC}}<0.01$) and matches `100%`-human pose across four classifiers at `>170–300×` lower 100-hour cost; and (iv) Mondrian calibration on `thinking_tokens` achieves `90.6%–95.5%` coverage (`352` windows) without logits while documenting five negative results.

---

## 1. Canonical Q1–Q4 Representation-Task Phase Diagram

![Figure 1: Canonical Q1–Q4 Phase Diagram & Dual-System Conformal Distillation Architecture](figures/fig1_phase_diagram_and_architecture.png)

| Quadrant (Paradigm) | Representation | Extrinsic Context | ID Stability | Component Throughput | Optimal Role in Lab Workflows |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Q1: Pose-Free VLM Agent** | $3\times 3$ contact sheets (or zoomed dyad) | Full pixel scene | Visual role ID | `0.6–2.2 FPS` (seq. VLM) | Short pilot audits (`<=15 min / 900w`), apparatus/implant screening, rapid prototyping |
| **Q2: Sparse Keypoints (VLM-Bootstrapped)** | $K$ 2D landmarks (`FastPose`) | None ($\Delta_{\text{ctx}}$ loss) | Fragile in contact | `23–54 FPS` CPU (`80+` MPS) | Sub-cm gait, velocity, and head-angle kinematics on clean/separated rigs (`0–20%` clicks) |
| **Q3: Body-Part Regions + VOS** | Dense masks (`Cutie` + `BPS v2`) | Silhouette / contact | `98.6%` IDF1; `100%` real VOS | `Cutie` `1.5–1.7 FPS` CPU (GPU/MPS real-time); head `15.5 ms` | Coat-identical conspecifics (Tri-Mouse), tethered subjects, local mask-touch huddle recovery at `\$0` |
| **Q4: Dual-System + Conformal Distill** | Sys-1 VOS/Pose + gated Sys-2 → Student | Full on escalated bouts | `98.6%` IDF1 + recall gate | `1.0–1.5 FPS` online; **`21–54 FPS` / `>1k` head** | Multi-hour cohorts (`>=30 min / 1,800w`): recall-gated VLM → active review → local student |

---

## 2. Experiment 1: Multi-Mouse Coordinate Bottleneck Dissection (Sturman 20-Mouse OFT & MARS)

![Figure 2: Multi-Mouse Coordinate Bottleneck on Sturman OFT and MARS](figures/fig2_coordinate_bottleneck_oft54_mars.png)

### Table 3A. All 20 Sturman Mice (`11,800` 1-s Windows, `4` Cameras `CAM01–04`; 3-Rater Ceiling = `82.1%` M-F1 / `90.4%` Rear)
- **20-Mouse Biological Endpoints (LOMO):** Arena calibration lifts per-mouse `Supported` time-budget correlation $r: 0.605 \to 0.858$ (bout-count $r: 0.566 \to 0.861$, $\rho=0.933$) and `Unsupported` time-budget $r: 0.744 \to 0.860$ (bout-count $r: 0.522 \to 0.716$), whereas `Grooming` bout-count correlation stalls at non-significant **$r = 0.302$ ($p = 0.196$)** even with all 18 keypoints!
- **Camera-Clustered `G = 4` LOCO:** Arena-Calibrated beats Egocentric on `4/4` cameras (`+5.13 pp`, `95% CI [+3.74, +6.45]`, exact sign-flip floor `p = 0.125`) and beats Uncalibrated Pixel Pose on `4/4` cameras (`+8.29 pp`, `95% CI [+4.03, +13.40]`).

| Pose Representation (Split) | Macro-F1 | Cond. Rear F1 | Unfiltered Rear F1 | Supported | Unsupported | Grooming |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Egocentric 13-KP (20m LOMO) | `65.3%` | `76.0%` | `61.4%` | `72.8%` | `50.1%` | `50.3%` |
| Uncalibrated Pixel 13-KP (20m LOMO) | `69.7%` | `81.4%` | `68.0%` | `80.7%` | `55.3%` | `52.5%` |
| **Uncalibrated Pixel 13-KP (4-Cam LOCO)** | **`63.4%`** | `73.0%` | `62.5%` | `71.6%` | `53.3%` | `38.4%` |
| **Arena-Calibrated 13+5-KP (20m LOMO)** | **`72.0%`** | **`87.5%`** | **`72.9%`** | `87.3%` | `58.4%` | **`52.3%`** |
| Arena-Calibrated 13+5-KP (4-Cam LOCO) | `70.8%` | `84.2%` | `74.8%` | **`88.3%`** | **`61.3%`** | `41.4%` |

### Table 3B. 8 Video Mice (`N = 192` Windows, `95.3%` Unanimous 3/3 → `96.9%` Human Ceiling; Strict 8-Fold LOMO)

| Method (Labels / Classifier) | Acc | Macro-F1 | Cond. Rear F1 | Supported | Unsupported | Grooming |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Matched Ego Pose (`168w` H, LR / HGB) | `64.1 / 59.9%` | `64.5 / 59.6%` | `71.8 / 59.2%` | `69.6 / 58.3%` | `54.4 / 44.9%` | `71.3 / 76.3%` |
| Matched Arena Pose (`168w` H, LR / RF) | `69.8 / 72.9%` | `69.7 / 72.9%` | `81.1 / 80.4%` | `84.0 / 89.6%` | `59.0 / 54.7%` | `72.5 / 81.2%` |
| 19-Mouse Ego Pose (`11,210w` H, HGB) | `73.4%` | `73.0%` | `77.0%` | `82.4%` | `60.0%` | `73.4%` |
| **19-Mouse Arena Pose (`11,210w`+5pt, HGB)** | **`77.6%`** | **`77.3%`** | **`87.6%`** | **`91.8%`** | **`71.0%`** | `70.9%` |
| Supervised Local ResNet-18 (`168w` H, LR) | `64.6%` | `64.5%` | `75.3%` | `78.0%` | `52.6%` | `73.1%` |
| **Zero-Shot VLM (`neon-medium`, 0 clicks)** | `60.9%` | `60.8%` | `62.1%` | `70.7%` | `40.5%` | `74.8%` |
| **0-Click Distill Arena Pose (0 beh. H)\*** | **`68.2%`** | **`67.6%`** | `66.5%` | `72.1%` | `51.8%` | `76.8%` |
| 0-Click Distill ResNet-18 (0 H, LR) | `52.6%` | `52.3%` | `52.8%` | `53.7%` | `36.6%` | `72.7%` |
| **+20% Think-Only Active Distill (`34` H)** | `60.4%` | `60.1%` | `66.6%` | `73.7%` | `42.3%` | `71.4%` |
| +20% Random (`100`-seed MC, `34` H) | `56.2 ± 2.2%` | `56.1 ± 2.2%` | — | — | — | — |
| Neutral Ego Telemetry VLM (`0` rules) | `57.3%` | `56.5%` | `52.0%` | `65.7%` | `31.9%` | `72.1%` |
| Rule `<0.82x` Telemetry VLM (Neg. Ctrl) | `55.7%` | `55.0%` | `50.6%` | `66.7%` | `29.0%` | `68.3%` |

- **3-Way Telemetry Forensics:** Overhead `Unsupported` rears have median $L_w/L_{\text{med}}=0.992\times$ (`91.7% >= 0.82x`, `62.5% >= 0.95x`). Neutral raw scalars broke `20/20` (`100%`) flipped windows into `Other` (`-3.6 pp`), and the `<0.82x` rule broke `24/26` into `Other` (`-5.2 pp`).
- **MARS Cranial Implant Audit (`N = 32`, 50×5 CV):** Oracle 7-KP Pose `45.0% ± 3.8%` ($p=0.964$), SAM 2.1 Mask `44.5% ± 5.1%` ($p=0.845$), Local ResNet-18 `74.6% ± 6.9%` ($p=0.031$), Zero-Shot Pose-Free VLM **`100.0%`** (`97.8%` balanced / `96.9%` raw under borderline `MARS_top_00864` flip).

---

## 3. Experiment 2: Official CalMS21 BSC, Real Coat-Identical Cutie VOS & Social Distillation

![Figure 3: Official CalMS21 19-Video BSC Curve, Real Frame-0 Cutie VOS on Tri-Mouse & 5-Video Official-GT Distillation](figures/fig3_calms21_social_ethogram_and_poisoning.png)

- **19 Official CalMS21 Videos (`262,107` Frames) & Real Deployed `mouse083` Official-GT Rescue:**
  - Directed 19-fold LOVO drops `0.8825 → 0.7442` (`attack 0.790 → 0.600`, `mount 0.930 → 0.748`) under $\epsilon_{\text{contact}} \in [0, 0.471]$, while a swap-invariant symmetric-only baseline retains **`0.8698`** for undirected presence.
  - On real deployed `mouse083` trajectories scored directly against **official CalMS21 human labels**: Clean MARS GT **`0.9001`** → real `fastpose_raw` (`40.1%` contact swaps) collapses to **`0.3429`** (`Mount 0.000`) → real `fastpose_cutie_rescued` (`0.32%` swaps) recovers **`+35.1 pp` to `0.6935`** (`Invest 0.736`, `Mount 0.417`), with residual `7.4%` tight-mount dropouts solved at `\$0` by Cutie `5 px` mask-touch (`99.90%` recall).
- **Real Frame-0-Seeded Neural Cutie VOS on Coat-Identical `maDLC Tri-Mouse` (`0` GT Resets!):**
  - Coat luminance Cohen's $d$ plunges $402\times$ from `6.03` (CalMS21 B/W, `99.6%` global / `98.4%` contact luminance Re-ID) to **`0.015`** (`mus1` vs `mus2`), collapsing Tri-Mouse luminance Re-ID to **`47.8%`** overall and **`28.7%`** during close contact (below `33.3%` chance!).
  - Across `3` contiguous dense clips (`47` propagated frames / `141` assignments, `87` close-contact, **zero per-frame GT resets**): Unsupervised foreground-blob + Hungarian stalls at **`46.1%` (`11` IDSW)**, whereas **real Frame-0 neural Cutie VOS (`1.74 FPS` CPU)** achieves **`100.0%` (`141/141`) direct keypoint-in-mask accuracy, `0` IDSW, and `0.849` close-contact IoU** (matching the `100.0%` Oracle GT-Centroid upper bound with zero per-frame keypoints!).

### Table 4. Official CalMS21 5-Video Human-GT Distillation (`N = 160`, Strict 5-Fold LOVO)

| Method (Behavior Labels / Head) | Acc | Macro-F1 | Attack | Invest | Mount | Other |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 18-Vid Official Pose (`8,000+`w H, HGB) | **`86.9%`** | **`86.7%`** | **`81.2%`** | **`83.2%`** | **`87.2%`** | **`95.2%`** |
| Matched Pose (`128w` H, LR `C=0.1 / 0.01`) | `73.8 / 76.2%` | `74.1 / 76.6%` | `60.8 / 70.1%` | `75.6 / 72.3%` | `66.7 / 72.1%` | `93.3 / 91.9%` |
| Matched Pose (`128w` H, HGB / RF) | `71.9 / 78.1%` | `72.3 / 78.1%` | `56.8 / 67.5%` | `64.3 / 72.9%` | `78.5 / 79.5%` | `89.5 / 92.5%` |
| Sup. Local ResNet-18 (Full / Pair-Crop+Flow) | `57.5 / 41.2%` | `57.4 / 39.9%` | `51.3 / 20.7%` | `48.8 / 36.4%` | `61.2 / 37.4%` | `68.3 / 65.1%` |
| Zero-Shot VLM (`0` clicks, `0` pose) | `76.9%` | `76.2%` | `62.1%` | `69.4%` | `79.5%` | `93.8%` |
| **Q4 Telemetry VLM (`0` beh. clicks\*)** | **`85.0%`** | **`84.9%`** | `81.2%` | `80.9%` | `84.6%` | `92.9%` |
| **0-Beh-Clk Distill Pose (HGB / RF)\*** | `79.4 / 80.0%` | `79.3 / 80.1%` | `75.4 / 74.3%` | `75.3 / 72.5%` | `75.3 / 81.0%` | `91.4 / 92.5%` |
| +20% Random (`100`-seed MC, LR `C=0.1`) | `74.3 ± 2.0%` | `74.2 ± 2.0%` | — | — | — | — |
| **+20% Active Pose (LR `C=0.1 / 0.01`, `26` H)** | `80.0 / 76.9%` | `80.3 / 77.3%` | `76.1 / 72.0%` | `78.6 / 75.6%` | `72.9 / 69.7%` | `93.3 / 91.9%` |
| **+20% Active Pose (HGB / RF, `26` H)** | `80.0 / 82.5%` | `80.0 / 82.5%` | `73.7 / 75.3%` | `75.6 / 78.6%` | `79.5 / 82.5%` | `91.1 / 93.7%` |

- **Inference & `N=64` Cross-Model / Zoomed-Dyad Ablations:** Telemetry vs. Zero-Shot achieves window-level exact McNemar $p=0.0192$ (`20` vs `7`) and video-clustered $G=5$ $95\%$ CI `[-2.1, +20.8] pp` ($p_{\text{boot}}=0.215$, sign-flip $p=0.375$). Active20 beats `100/100` random draws at $C=0.1$ ($p_{\text{MC}}=0.0099$) and `99/100` at $C=0.01$ ($p_{\text{MC}}=0.0198$). On paired $N=32$ slices: **pose-free zoomed dyad grids** leap zero-shot CalMS21 `attack` F1 **`+19.0 pp` (`0.667 → 0.857`)** and `mount` **`+9.1 pp` (`0.842 → 0.933`)**; **`gemini-4-neon-low`** cuts thinking tokens `2.2–3.1×` (`59.4%` Sturman, `90.6%` CalMS21); and **`claude-opus-5-5-high`** reaches `81.2%` (`0.933` `attack` F1, `7.6 s`) with `0` thinking tokens → smooth `self_conf` fallback (`AUROC = 0.853`).

---

## 4. Experiment 3: Zero-Click MARS Pose Bootstrapping & Body-Part Regions

![Figure 4: MARS Compute-Matched Effort Scaling & True 0-Click last.pt FastPose](figures/fig4_mars_pose_bootstrap_and_downstream.png)

- On $24$ paired MARS mice ($168$ kps), Annolid multi-view fusion peaks at **`79.2%` PCK@10%** (`81.0%` `close_social`, `\$2.21`/mouse) vs. `72.0%–74.4%` single-view Gemini Neon and `46.4%–48.8%` (`70.2%–71.4%` PCK@20) Claude Opus 5.5 (`med_2v` achieves lowest mean error `17.13 px`).
- On $N=20$ independent **100% mask-free** training frames distilled into deterministic zero-val-leakage (`last.pt`) `FastPose-SuperMouse` across **all 400 held-out mice**, 0-click Annolid recovers **`98.1%` of Human-GT PCK@10% and `99.9%` of PCK@20%** (`70.4%` vs. `70.4%`; `74.7%` conditional on `94.2%` detected instances vs. `76.3%` oracle-mask `Cutie-BPS v2`).

---

## 5. Assay-Stratified Mondrian Conformal Calibration, Honest Economics & Five Negative Results

![Figure 5: De-Confounded Cross-Dataset Uncertainty Audit & Honest 100-Hour Cohort Economics](figures/fig5_thinking_tokens_and_negative_results.png)

![Figure 6: Assay-Stratified Mondrian Conformal Calibration, Tie-Breaking Decomposition & 100-Seed MC Active Distillation](figures/fig6_conformal_abstention_and_calibration.png)

### Table 7. Assay-Stratified Mondrian Conformal Calibration (`N = 352`, 13 Unseen Subjects, Zero Softmax Logits)

| Benchmark ($N, G$) | Signal (AUROC) | $1-\alpha$ | Emp. Cov (Min-Assay) | Auto-Acc (Det / Vovk Smooth) | On-Acc | Mean Set Size |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Sturman OFT (`192, 8` mice) | `self_conf` (`0.712`) | `90%` | `93.2%` | `31.8% / 46.1%` | `78.7%` | `3.05` |
| Sturman OFT (`192, 8` mice) | **`thinking_tokens` (`0.733`)** | `90%` | **`91.2%`** | **`47.4%` / `48.3%`** | **`81.3%`** | **`2.58`** |
| CalMS21 Tel. (`160, 5` vids) | `self_conf` (`0.841`) | `95%` / `90%` | `94.4%` / `91.3%` | `76.3/78.8%` · `87.5/89.2%` | `92.6%` / `90.0%` | `1.71` / `1.38` |
| CalMS21 Tel. (`160, 5` vids) | **`thinking_tokens` (`0.854`)** | `95%` / `90%` | **`95.6%` / `90.0%`** | **`77.5%` / `91.3%`** | **`94.4%`** / `89.0%` | **`1.68` / `1.26`** |
| Mondrian 352 (`352, 13` grp) | `self_conf` (`0.739` z-norm) | `95%` / `90%` | `95.2 (94.4)%` · `92.3 (91.3)%` | `46.0/49.0%` · `57.1/65.7%` | `89.5%` / `86.6%` | `2.62` / `2.29` |
| **Mondrian 352 (`352, 13` grp)** | **`thinking_tokens` (`0.746` z)** | `95%` / `90%` | **`95.5 (95.3)%` · `90.6 (90.0)%`** | **`50.3%` · `67.3%`** | **`91.0%`** / `86.1%` | **`2.49` / `1.98`** |
| *Naive Pooled (Diagnostic)* | `thinking_tokens` (`0.809` raw) | `90%` | `90.1%` (**Sturman `85.9%`, `-4.1 pp`**) | `67.9%` | `85.4%` | `1.96` |

### Table 8. Honest Cohort Economics & Component-Separated Throughput

| Deployment Strategy | Batch / 1-hr USD | 100-hr Agent-CLI | 100-hr Stateless Direct API | Component Throughput |
| :--- | :---: | :---: | :---: | :--- |
| Local System-1 (`FastPose` / `Cutie`\*) | **`\$0.00`** | **`\$0`** | **`\$0`** | `23 FPS` FP / `1.5 FPS` Cutie CPU\* |
| **0-Beh-Click Distill (CalMS21 `160w`)** | **`\$3.65`** | **`\$4`** | **`\$3`** | `>1k FPS` head / `23 FPS` FP |
| **0-Click Pose-Free Distill (Sturman `192w`)** | `\$7.69` | **`\$8`** | **`\$5`** | `21.4 FPS` ResNet-18 CPU |
| **End-to-End 0-Click Pose+Beh Student** | `\$48.45` | **`\$48`** | **`\$47`** | `23–54 FPS` CPU |
| Online Fast-Tier (`neon-low`, C21 / ST) | `\$110 / \$188` | `\$11.0k / \$18.8k` | `\$3.5k / \$4.2k` | `2.1–2.3 FPS` seq. VLM |
| Online Medium 100% (C21 / ST) | `\$82 / \$144` | `\$8.2k / \$14.4k` | `\$5.9k / \$8.6k` | `1.3–2.2 FPS` seq. VLM |
| Online Dual-System (`CalMS21` Mirage) | `\$146.51` | `\$14,651` | — | `0.95 FPS` seq. VLM |
| Online High 100% (`neon-high`) | `\$315.36` | `\$31,536` | — | `0.61 FPS` seq. VLM |

*\*Pure CPU Cutie VOS runs at `1.47–1.74 FPS`; enable MPS/CUDA GPU for real-time multi-animal VOS.*

### Table 9. Five Documented Negative Results & Verified Engineering Cures

| Negative Result | Scope | Observed Failure Mode | Verified Cure in Annolid |
| :--- | :---: | :--- | :--- |
| **1. Exterior 0–1000 Ruler Borders** | $N=1$ | Degraded median error `+87%` (`4.7 → 8.8 px`) and inflated thinking tokens `+71%`. | Strictly full-bleed crops (`0 px` margin) + `2×` cubic upscale & LAB CLAHE (`prepare_fullbleed_crop`). |
| **2. Visual Overlay Self-Refinement** | $N=8/24$ | Redrawing draft dots dropped PCK@10% (`76.2% → 75.0%`) and crashed confidence AUROC (`0.781 → 0.671`). | Fuse independent multi-scale views via mask-guarded consensus. |
| **3. Uncropped `xhigh` Over-Thinking Flip** | $N=1$ | Burned `145,368` thinking tokens into a `143.4 px` polarity flip (`0%` PCK). | `1 px` target contour + full-bleed crop solved same mouse at `85.7%` PCK@10% (`7.4 px`). |
| **4. Sentinel Dropout Telemetry Poisoning** | $N=21$ | Default `300 px` sentinel distances dropped VLM accuracy `90.5% → 76.2%` (`Huddle 66.7%`, `AUROC=0.850`). | **Recall-Gated Telemetry** (`recall >= 0.95`) restored `90.5%` accuracy (`92.3%` Huddle F1). |
| **5. Non-Separable Overhead Scalar Telemetry** | $N=192$ (3-way) | Overhead rearing median $L_w/L_{\text{med}}=0.992\times$ (`91.7% >= 0.82x`): even **neutral raw scalars** dropped acc `60.9% → 57.3%` (`20/20` shifted to `Other`); `<0.82x` rule dropped it further to `55.7%` (`24/26` to `Other`). | **Telemetry Grounding Criterion:** inject only recall-gated, empirically separable kinematics; never hardcode uncalibrated cross-camera ratios. |

---

## Reproducing All Experiments & Figures

```bash
# 1. Sturman 20-mouse 3-rater OFT pose bottleneck (LOMO + camera-G4 LOCO + 20-mouse endpoints)
.venv/bin/python scripts/benchmark_sturman_oft_20mice_pose.py

# 2. Sturman 8-mouse matched models, 3-way telemetry ablation & 100-seed MC distillation
.venv/bin/python scripts/benchmark_sturman_oft_multimouse_visual_and_distill.py --prepare --evaluate

# 3. Official CalMS21 19-video BSC + real mouse083 official-GT rescue + 5-video distillation
.venv/bin/python scripts/benchmark_calms21_19videos_bsc.py
.venv/bin/python scripts/benchmark_calms21_5videos_visual_and_distill.py --prepare --prepare-paircrop --evaluate

# 4. Real Frame-0 neural Cutie VOS on coat-identical maDLC Tri-Mouse (0 GT resets)
.venv/bin/python scripts/benchmark_madlc_trimouse.py

# 5. Cross-model / fast-tier / zoomed-CalMS21 ablation + Mondrian conformal & economics audit
.venv/bin/python scripts/benchmark_cross_model_and_zoom_ablation.py --prepare --evaluate
.venv/bin/python scripts/benchmark_pooled_conformal_audit.py

# 6. Regenerate all 6 JSON-driven figures + compile PDF
.venv/bin/python scripts/plot_beyond_point_clicking_figures.py
cd paper/beyond_point_clicking && pdflatex beyond_point_clicking.tex && pdflatex beyond_point_clicking.tex
```
