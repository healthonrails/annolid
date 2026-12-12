# Beyond Point-Clicking: When Should We Estimate Pose at All?
### Task-Adaptive Representation Routing Across Keypoints, Body-Part Regions, and Multimodal Reasoning Agents for Animal Behavior

**Annolid Research & Engineering Team** — December 2026
*System:* Annolid Perception Router, VLM Keypoint Draft, Cutie-BodyPartSeg v2 & FastPose (`annolid.services`, `annolid.core.agent`)

---

## Abstract

Computational ethology often assumes a fixed two-stage workflow: project video into sparse 2D keypoints, then classify behavior from coordinates. Recent vision-language models (VLMs) automate keypoint clicking (Kawakita, 2026), raising a deeper question: *when should we estimate pose at all, and when do sparse keypoints erase the biological signal?* We formulate a structured information-theoretic and $\mathcal{V}$-information framework—the canonical **Q1–Q4 Representation-Task Phase Diagram**—and implement it as an open-source **Dual-System Uncertainty-Gated Perception Router** in Annolid. Across three real neuroscience recordings (`OFT_54` open-field ethograms, $400$-mouse **Caltech MARS**, and a $4{,}881$-frame **CalMS21** dyadic social session), we establish five findings:

1. **Coordinate Bottleneck & $\mathcal{V}$-Information (`OFT_54` & MARS):** On `OFT_54` ($N=32$ windows / $19$ contiguous bouts, leak-free bout-grouped 4-fold CV vs. `gemini-4-neon-xhigh` teacher labels), body-bbox kinematics (`50.0%` Acc, `25.5%` Macro-F1, `0.0%` rearing) and COCO RLE mask geometry (`53.1%`, `16.7%` rearing) collapse on wall-contact rearing—as does a supervised frozen local `ResNet-18` pixel probe (`50.0%`, `25.0%` rearing) under small $N$. Zero-shot `gemini-4-neon-high` reaches `65.6%–68.8%` (`75.0%` rearing), and zero-leakage nested bout-CV Dual-System routing saves `50.0%` of calls (`62.1%` thinking tokens) at `71.9%` accuracy (`75.0%` at `40.6%` calls / `53.2%` thinking tokens saved). On MARS ($N=32$ visually audited frames), oracle human 7-KP pose (`45.0% ± 3.8%` balanced accuracy, 1,000-shuffle permutation $p=0.964$) sits at chance on cranial implant detection, whereas a supervised local `ResNet-18` pixel probe breaks the Data Processing Inequality (`74.6% ± 6.9%` balanced acc / `82.1%` acc, `AUROC=0.849`, $p=0.031$, `40.5 ms/frame`) and zero-shot VLM reaches `100.0%` (`96.9%` under borderline `MARS_top_00864.jpg` sensitivity).
2. **$\text{BSC}(\epsilon_{\text{contact}})$ Attenuation, Local Mask-Touch Victory & Closed-Loop Recall Gate (`CalMS21`):** Across $4{,}881$ frames, unrescued `FastPose` (even under optimal global role alignment, `71.2%` dual ID accuracy) suffers contact-concentrated identity swaps ($\epsilon_{\text{AG}}=0.451$) that attenuate resident-intruder initiator asymmetry **$9.0\times$** (`+0.787 → -0.087`, matching our exact theorem $\mathbb{E}[\hat{\mathcal{A}}] = (1 - 2\epsilon_{\text{contact}})\mathcal{A}^{\star} = 0.077$). Anchoring to 1-seed Cutie VOS plus a 3-line $5\,\text{px}$ Cutie RLE mask-touch fallback restores `+0.818` asymmetry, jumps $4{,}881$-frame huddle F1 from `40.0% → 77.7%` (`81.4%` Macro-F1 with `filter_pose`), and achieves **`100.0%` accuracy and `100.0%` Huddle F1 on all 21 real social windows at `\$0` API cost**—while our **Recall-Gated Telemetry Law** cures sentinel $300\,\text{px}$ dropout poisoning in closed-loop validation (`76.2% → 90.5%`, Huddle F1 `66.7% → 92.3%`).
3. **True Zero-Click Downstream `FastPose` (`last.pt`) & >300× Cohort Distillation Economics:** Verified zero-human-validation-leakage `last.pt` `FastPose-SuperMouse` models (`12/12` runs peaked at epoch 45) trained from 20 mask-free VLM frames recover `98.1%` of human-GT PCK@10% (`46.6% ± 1.1%` vs. `47.5% ± 1.6%`, `ddof=1`) and `99.9%` of human-GT PCK@20% (`70.4%` vs. `70.4%`) across all 400 held-out MARS mice at **`\$44.80` total**—**>300× cheaper** and **35–88× faster** than continuous online VLM routing (`\$13.2k–\$31.5k` / `0.6–1.6 FPS` on 100-hr cohorts), which suffers the **Call-Savings vs. Token-Savings Mirage** (`23.8%` calls saved = only `2.6%` thinking tokens / `6.0%` USD saved on CalMS21).
4. **Non-Pseudoreplicated Epistemic Uncertainty (`thinking_tokens`):** Internal reasoning tokens achieve `0.79–0.91` keypoint AUROC, `0.83–0.93` non-pseudoreplicated mouse-level AUROC ($N=24$, $\rho=0.71\text{–}0.84$), `0.65–0.79` within-regime AUROC, and `0.850` cross-modal contradiction AUROC at zero extra API cost.

---

## 1. Theoretical Foundation

Let $\mathbf{V}$ be a behavioral video clip, $B$ a biological target, $\mathbf{P}^{\star}$ the noise-free $K$-keypoint trajectory, and $\hat{\mathbf{P}} = f_{\text{pose}}(\mathbf{V})$ its estimated pose. By Shannon's Data Processing Inequality (Cover & Thomas, 2006):

$$I(B;\mathbf{V}) - I(B;\hat{\mathbf{P}}) = \underbrace{I(B;\mathbf{V} \mid \mathbf{P}^{\star})}_{\Delta_{\text{ctx}} + \Delta_{\text{occ}}} + \underbrace{\bigl[I(B;\mathbf{P}^{\star}) - I(B;\hat{\mathbf{P}})\bigr]}_{\Delta_{\text{est}}\text{ (ID swaps \& dropouts)}}.$$

Symmetrically, $3\times 3$ VLM temporal subsampling $\mathbf{G}_w = g_{3\times 3}(\mathbf{V}_w)$ obeys $I(B;\mathbf{G}_w) \le I(B;\mathbf{V}_w)$. Under Predictive $\mathcal{V}$-Information $I_{\mathcal{V}}(X \to B) = H_{\mathcal{V}}(B) - H_{\mathcal{V}}(B \mid X)$ (Xu et al., 2020), frontier VLMs provide high zero-shot $I_{\mathcal{V}_{\text{VLM}}, N=0}$ on low-$N$ context tasks, while distilling VLM teacher labels into local `FastPose`/`Cutie`/`TCN` students recovers high usable information at $23\text{–}54\,\text{FPS}$ and zero marginal API cost (Madras et al., 2018; Mozannar & Sontag, 2020).

---

## 2. Canonical Q1–Q4 Phase Diagram & Dual-System Router

![Canonical Q1-Q4 Phase Diagram and Annolid Dual-System Architecture](figures/fig1_phase_diagram_and_architecture.png)

| Quadrant (Paradigm) | Representation | Extrinsic Context | ID Stability | Effective Throughput | Optimal Lab Workflow |
| --- | --- | --- | --- | --- | --- |
| **Q1: Pose-Free VLM Agent** | `3×3` frame grids | Full pixel scene | Visual role ID | `0.6–1.6 FPS` (seq. VLM) | Short pilot ethograms (`<30 min`), hardware self-auditing, zero-click prototyping |
| **Q2: Sparse Keypoints** | `K` 2D landmarks (`FastPose`) | None ($\Delta_{\text{ctx}}$ loss) | Fragile in contact | `54–161 FPS` (local CPU) | Sub-cm gait, velocity, head-angle kinematics on clean/separated rigs (`0–20%` clicks) |
| **Q3: Body-Part Regions + VOS** | Dense masks (`Cutie` + `BPS v2`) | Silhouette / contact | `98.6%` IDF1, `99.9%` rec | `23 FPS` (`Cutie+FP`); `15.5 ms/ROI` head | Coat-identical dyads, tethered/implanted subjects, local mask-touch huddle rescue at `\$0` |
| **Q4: Dual-System + Offline Distill** | Sys-1 VOS/Pose + gated Sys-2 → Student | Full on escalated bouts | `98.6%` IDF1 + recall gate | `1.0–1.5 FPS` online; **`54 FPS` distilled** | Multi-hour assays needing *both* kinematics and scene semantics (`>=30 min` → distill) |

Annolid's escalation gate (`annolid/services/perception_router.py`, `route_segments_dual_system`):

$$s(w) = (1 - p_{\text{sys1}}) + \alpha_{\text{fs}}\mathbb{I}\!\left[\frac{L_w}{L_{\text{med}}} < \tau_{\text{fs}}\right] + \alpha_{\text{ctx}}\mathbb{I}[\hat{y}_{\text{sys1}} \in \mathcal{C}_{\text{ctx}}] + \alpha_{\text{soc}}\mathbb{I}[d_w < \tau_d \lor m_{\text{ov}} > \tau_{\text{ov}} \lor r_{\text{drop}} > \tau_{\text{drop}}].$$

**Recall-Gated Telemetry Law:** Inside `build_telemetry_grounded_behavior_prompt`, whenever `detection_recall < 0.95`, inter-animal pose distances are strictly suppressed and replaced with an explicit occlusion warning.

### Methods, Ground-Truth Provenance & Oracle Disclosures
- **`OFT_54`:** $32$ real $1\,\text{s}$ grids ($19$ contiguous bouts, $1$ mouse, $192\times 192$ egocentric crop); labels come from Annolid's `gemini-4-neon-xhigh` teacher pipeline (not independent human ethologists). Evaluated strictly with bout-grouped 4-fold `StratifiedGroupKFold` and nested bout-CV threshold calibration.
- **Caltech MARS (`DOI: 10.22002/D1.2011`):** Official human 7-KP consensus. Official MARS contains *no* `head_implant` or `regime` column; `mars_eval_400/manifest.json` used Annolid's internal `frame_idx >= 10000` heuristic. Our 32-frame visual implant audit was conducted by a single inspector (reporting borderline `MARS_top_00864.jpg` sensitivity both ways). Exp 3A (`SAM-Contour`, 2/3/4-View) and `Cutie-BPS v2` use GT-seeded SAM 2.1 oracle masks; Exp 3B (`FastPose` $N=20$) is **100% mask-free** and evaluated via zero-val-leakage `last.pt`.
- **CalMS21 `mouse083`:** $4{,}881$ real frames with official human-annotated keypoints evaluated under controlled pose-derived dyadic social-interaction rules to isolate identity-swap attenuation and dropout failure.
- **Reference API Pricing:** Mapped from exact measured token telemetry to Gemini Pro-tier (`\$1.25/M` uncached in, `\$0.3125/M` cached in, `\$10.00/M` out+thinking) and Claude Opus-tier (`\$15/\$1.5/\$75`).

---

## 3. Experiment 1: Proof of the Coordinate Bottleneck

![Coordinate Bottleneck on OFT_54 and Caltech MARS](figures/fig2_coordinate_bottleneck_oft54_mars.png)

### Experiment 1A: `OFT_54` Open-Field Ethogram ($N=32$ Windows / $19$ Bouts)

| Method | Calls Saved | Think Saved | Acc (95% Wilson CI) | Macro-F1 | Sup/Unsup Rearing |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sys-1 Bbox Kinematics (Seg 4-f CV) | `100%` | `100%` | `56.3%` `[39.3, 71.8]` | `40.2%` | `25.0%` |
| Sys-1 Bbox Kinematics (Bout 4-f CV) | `100%` | `100%` | `50.0%` `[33.6, 66.4]` | `25.5%` | `0.0%` |
| Sys-1 COCO RLE Mask (Bout 4-f CV) | `100%` | `100%` | `53.1%` `[36.5, 69.1]` | `36.1%` | `16.7%` |
| Local ResNet-18 Pixel Probe (Bout CV, `196 ms`) | `100%` | `100%` | `50.0%` `[33.6, 66.4]` | `29.1%` | `25.0%` |
| Pose-Free VLM (`gemini-4-neon-medium`) | `0%` | `0%` | `62.5%` `[45.3, 77.1]` | `61.5%` | `66.7%` |
| Pose-Free VLM (`gemini-4-neon-high`) | `0%` | `0%` | `65.6%` `[48.3, 79.6]` | `65.8%` | **`75.0%`** |
| Telemetry-Grounded VLM (`neon-high`) | `0%` | `0%` | `68.8%` `[51.4, 82.1]` | `67.3%` | **`75.0%`** |
| **Dual-System PF (Nested Bout-CV)** | **`50.0%`** | **`62.1%`** | `71.9%` `[54.6, 84.4]` | `67.2%` | `58.3%` |
| **Dual-System TG (Nested Bout-CV)** | **`50.0%`** | `42.8%` | `71.9%` `[54.6, 84.4]` | `66.5%` | `58.3%` |
| **Dual-System PF (60% Cap)** | `40.6%` | `53.2%` | **`75.0%`** `[57.9, 86.7]` | **`71.5%`** | `66.7%` |

*(Exact McNemar vs. 100% VLM: $p = 0.375\text{–}0.688$, reflecting $N=32$ power; favorable cost-accuracy frontier.)*

### Experiment 1B: Caltech MARS Cranial Implant Audit ($N=32$ Frames, $50\times 5$ Repeated CV)
- **Oracle 7-KP Pose ($50\times 5$ CV):** `45.0% ± 3.8%` balanced accuracy, 1,000-shuffle permutation **$p = 0.964$** (chance).
- **SAM 2.1 Mask Geometry ($50\times 5$ CV):** `44.5% ± 5.1%` balanced accuracy ($p = 0.845$); combined KP + Mask: `46.4% ± 4.7%` ($p = 0.838$).
- **Annolid Internal `idx >= 10000` Heuristic:** `43.8%` accuracy (`[28.2, 60.7]`), `53.6%` balanced accuracy (`18/32` internal-heuristic errors exposed).
- **Supervised Local `ResNet-18` Pixel Probe ($50\times 5$ CV, `40.5 ms/frame`):** **`82.1% ± 5.4%` accuracy, `74.6% ± 6.9%` balanced accuracy, `AUROC = 0.849` (perm. $p = 0.031$)** — proving pixel access breaks DPI at 25 FPS when labeled examples exist.
- **Zero-Shot Pose-Free VLM (`gemini-4-neon-high`):** **`100.0%` (`32/32`, `[89.3, 100.0]`, McNemar $p=0.0005$ vs. pose)**; conservative borderline sensitivity (`MARS_top_00864.jpg` flipped): **`96.9%` (`31/32`, `[84.3, 99.5]`)** for Pose-Free and **`100.0%` (`32/32`)** for Telemetry-Grounded (up from `96.9%`).

---

## 4. Experiment 2: CalMS21 $\text{BSC}(\epsilon_{\text{contact}})$ Attenuation, Local Mask-Touch Victory & Closed-Loop Recall Gate

![CalMS21 4,881-Frame Ladder, 21 Windows, and Contradiction Alarm](figures/fig3_calms21_social_ethogram_and_poisoning.png)

Modeling identity swaps during directed contact as a Binary Symmetric Channel $\text{BSC}(\epsilon_{\text{contact}})$ yields the exact closed-form attenuation theorem:

$$\mathbb{E}\!\left[\hat{\mathcal{A}}_{\text{init}}\right] = (1 - 2\epsilon_{\text{contact}})\,\mathcal{A}_{\text{init}}^{\star}.$$

On `mouse083` (`4,881` frames, $\mathcal{A}^{\star} = +0.787$), raw `FastPose` under optimal global ID alignment ($\epsilon_{\text{global}} = 0.288$) experiences $\epsilon_{\text{AG}}^{\text{GT}} = 0.451$, predicting $|\hat{\mathcal{A}}| = 0.077$ vs. observed $|\hat{\mathcal{A}}| = 0.087$ (**$9.0\times$ collapse**!).

### A. Full $4{,}881$-Frame Local Tracker Ladder (6 Pose-Derived States)

| Tracker / Method | Acc | Macro-F1 | Huddle F1 | $\mathcal{A}_{\text{init}}$ ($\epsilon_{\text{AG}}$) |
| --- | ---: | ---: | ---: | ---: |
| Raw `FastPose` (Optimal Global ID) | `75.7%` | `57.6%` | `39.7%` | `-0.087` (`0.451`) |
| `FastPose` + 3-Line Luminance Re-ID | `81.7%` | `72.8%` | `39.7%` | `+0.824` (`0.000`) |
| `FastPose` + Motion Tracklets (`18` fragments) | `82.2%` | `73.7%` | `40.8%` | `+0.827` (`0.000`) |
| `FastPose` + Cutie VOS Rescued | `81.8%` | `72.7%` | `40.0%` | `+0.818` (`0.000`) |
| `FastPose` + Cutie + `filter_pose` | `83.6%` | `75.5%` | `47.2%` | `+0.812` (`0.000`) |
| **`FastPose` + Cutie + `5 px` Mask-Touch** | `88.6%` | `80.1%` | **`77.7%`** | `+0.818` (`0.000`) |
| **`FastPose` + Cutie Cleaned + `5 px` Touch** | **`89.2%`** | **`81.4%`** | `77.4%` | **`+0.812`** (`0.000`) |

### B. $21$ Real $1\,\text{s}$ Dyadic Social Windows (`6` Huddle, `6` Res-AG, `3` N2N, `6` Sep)

| Method | Cost/Win | Acc (95% Wilson CI) | Macro-F1 | Huddle F1 |
| --- | ---: | ---: | ---: | ---: |
| Raw `FastPose` (Opt. ID) | `\$0` | `71.4%` `[50.0, 86.2]` | `71.5%` | `28.6%` |
| Luminance Re-ID / Motion / Cutie Pose | `\$0` | `76.2%` `[54.9, 89.4]` | `74.8%` | `28.6%` |
| Telemetry VLM (Poisoned Legacy, `300 px`) | `\$0.056` | `76.2%` `[54.9, 89.4]` | `71.5%` | `66.7%` |
| **Recall-Gated Clean Telemetry VLM (Fixed!)** | `\$0.039` | `90.5%` `[71.1, 97.4]` | `88.9%` | `92.3%` |
| Pose-Free VLM (`gemini-4-neon-high`) | `\$0.043` | `90.5%` `[71.1, 97.4]` | `88.9%` | `92.3%` |
| **Cutie + `5 px` RLE Mask-Touch** | **`\$0`** | **`100.0%`** `[84.5, 100.0]` | **`100.0%`** | **`100.0%`** |

---

## 5. Experiment 3: Caltech MARS Zero-Shot, True 0-Click `last.pt` `FastPose` & `Cutie-BPS v2`

![MARS Effort Scaling, Regime Gains, and True 0-Click Downstream FastPose](figures/fig4_mars_pose_bootstrap_and_downstream.png)

### Experiment 3A: Zero-Shot Scaling (`24` Paired Mice / `168` KPs; Exact TOTAL Compute per Mouse)

| Condition / Method | Model(s) | Calls | **PCK@10 (95% CI)** | PCK@20 | Med px | Mean px | Close Soc. | Total Think | Wall s | Ref USD |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Claude Opus 5.5 (`0–1000` Crop)* | `opus-5-5-high` | 1 | `48.8%` `[33.9, 62.5]` | `71.4%` | `17.27` | `34.32` | `52.4%` | `0` | `17.6` | `\$0.60` |
| Claude Opus 5.5 (Native Pixels)* | `opus-5-5-high` | 1 | `46.4%` `[31.0, 60.7]` | `69.6%` | `20.74` | `35.31` | `61.9%` | `0` | `19.8` | `\$0.61` |
| Kawakita Full-Frame (1-View) | `neon-low` | 1 | `66.1%` `[51.8, 78.6]` | `84.5%` | `10.95` | `18.29` | `64.3%` | `1,398` | `20.7` | `\$0.06` |
| Annolid Multi-Scale (2-View)* | `neon-low` | 2 | `70.8%` `[56.0, 83.9]` | `85.1%` | `10.55` | `17.74` | `64.3%` | `3,159` | `43.8` | `\$0.11` |
| Kawakita Full-Frame (1-View) | `neon-medium` | 1 | `68.5%` `[54.2, 81.6]` | `84.5%` | `10.77` | `18.24` | `64.3%` | `5,967` | `54.8` | `\$0.10` |
| Annolid Multi-Scale (2-View)* | `neon-medium` | 2 | `73.8%` `[61.3, 85.1]` | `85.7%` | `10.60` | `17.13` | `73.8%` | `14,870` | `128.2` | `\$0.21` |
| Kawakita Full-Frame (1-View) | `neon-high` | 1 | `74.4%` `[57.7, 88.7]` | **`86.9%`** | `10.99` | `18.65` | `66.7%` | `27,320` | `208.7` | `\$0.30` |
| Annolid Mask-Guarded 2-View* | `neon-high` | 2 | `74.4%` `[57.1, 88.1]` | `85.7%` | `10.43` | `21.99` | `78.6%` | `61,560` | `473.3` | `\$0.67` |
| Annolid Mask-Guarded 3-View* | `neon-high` | 3 | `76.8%` `[62.5, 89.3]` | `86.3%` | `9.65` | **`17.32`** | `78.6%` | `87,072` | `691.9` | `\$0.95` |
| Kawakita Full-Frame (1-View) | `neon-xhigh` | 1 | `72.0%` `[56.6, 85.1]` | `82.1%` | `11.72` | `26.06` | `57.1%` | `69,806` | `521.1` | `\$0.73` |
| Annolid SAM-Contour Crop* | `neon-xhigh` | 1 | `72.6%` `[60.7, 83.3]` | `85.1%` | `10.20` | `18.39` | `69.1%` | `78,490` | `582.8` | `\$0.82` |
| Annolid Dual-Context (1-Call)* | `neon-xhigh` | 1 | `70.8%` `[57.1, 83.3]` | `83.3%` | `9.58` | `19.53` | `61.9%` | `65,532` | `483.2` | `\$0.68` |
| Annolid Mask-Guarded 2-View* | `neon-xhigh` | 2 | `75.6%` `[63.1, 87.5]` | `85.1%` | **`9.54`** | `17.89` | `73.8%` | `148,297` | `1,103.9` | `\$1.55` |
| Annolid Mask-Guarded 3-View* | `neon-xhigh` | 3 | `76.2%` `[64.9, 86.9]` | **`86.9%`** | `9.78` | `17.60` | `73.8%` | `213,829` | `1,587.1` | `\$2.23` |
| **Annolid XHigh+High 4-View*** | `xhigh+high` | 4 | **`79.2%`** `[67.9, 89.3]` | `85.7%` | `9.58` | `17.57` | **`81.0%`** | `209,857` | `1,577.2` | `\$2.22` |

*\*GT-keypoint-seeded SAM 2.1 oracle contours. `neon_4v_ens` vs. `xhigh_full`: `+7.14 pp` (`95% CI [+0.60, +17.26]`, unadjusted `p_boot = 0.050`, `p_Holm = 0.349`, exact $2^{12}$ sign-flip `p = 0.156`); vs. strongest 1-call `high_full`: `+4.76 pp` (`p_boot = 0.291`); leave-one-mouse-out excluding `MARS_top_08295_black`: `+3.11 pp` (`p_boot = 0.084`).*

### Experiment 3B: All `400` Held-Out MARS Mice (`2,800` KPs) — True 0-Click `last.pt` (`ddof=1`)

| Model (Eval: All `400` Mice) | Human Clicks | Recall | PCK@10 (±SD) | PCK@20 | Med px |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero-Shot `SuperMouse` | 0 | `59.2%` | `23.6%` | `34.2%` | `27.11` |
| Kawakita `XHigh` → FastPose (`last.pt`) | 0 | `94.4%` | `45.7 ± 1.0%` | `69.7%` | `18.77` |
| **Annolid Mask-Free MS → FastPose (`last.pt`)** | **0** | `94.2%` | `46.6 ± 1.1%` | `70.4%` | `18.40` |
| **Annolid MS + 20% Review → FastPose (`last.pt`)** | 56 | `94.4%` | `47.0 ± 1.4%` | **`70.8%`** | `18.29` |
| Human GT Oracle → FastPose (`last.pt`) | 280 | `95.0%` | `47.5 ± 1.6%` | `70.4%` | `18.21` |
| `Cutie-BPS v2` (Sim v3, `1x`)* | 0 | `100%` | `49.3%` | `69.7%` | `16.56` |
| `Cutie-BPS v2` (0-Label Distill, `1x` / `15.5 ms/ROI`)* | 0 | `100%` | **`56.6%`** | `76.3%` | **`14.24`** |
| `Cutie-BPS v2` (0-Label Distill, `D4-TTA` / `118.4 ms/ROI`)* | 0 | `100%` | `56.8%` | `76.4%` | `14.24` |
| `Cutie-BPS v2` (Weak `4,200` KP / `N=600`, `D4`)* | `4,200` | `100%` | `56.4%` | **`78.4%`** | `14.55` |

---

## 6. Epistemic Uncertainty, Cohort Economics & Four Negative Results

![Complete Epistemic Uncertainty Audit and 100-Hour Cohort Economics](figures/fig5_thinking_tokens_and_negative_results.png)

### Complete Epistemic Uncertainty Audit (Zero Selective Omission)

| Condition | Conf AUROC | Think AUROC | Composite | Mouse $\rho$ (AUROC $\ge 2$ miss) | Within-Regime | $\Delta_{\text{think}-\text{conf}}$ ($p$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MARS `low_full` | `0.812` | `0.792` | `0.826` | `0.78` (`0.93`) | `0.725` | `-0.021` (`0.51`) |
| MARS `med_2v` | `0.808` | `0.848` | `0.839` | **`0.84`** (`0.83`) | `0.737` | `+0.040` (`0.43`) |
| MARS `high_full` | `0.863` | `0.890` | **`0.900`** | `0.83` (`0.93`) | `0.672` | `+0.027` (`0.55`) |
| MARS `high_3v` | `0.826` | **`0.907`** | `0.861` | `0.81` (`0.89`) | **`0.788`** | `+0.081` (`0.05`) |
| MARS `xhigh_dual` | `0.819` | `0.872` | `0.865` | `0.72` (`0.92`) | `0.700` | `+0.052` (`0.50`) |
| MARS `neon_4v_ens` | `0.821` | `0.857` | `0.830` | `0.78` (`0.86`) | `0.777` | `+0.036` (`0.52`) |
| MARS `claude` (`output_tokens`) | `0.803` | `0.675` | — | `0.78` (`0.92`, conf) | `0.770` (conf) | `-0.128` (`0.001`) |
| MARS 3-Model (`0–1000` / `pixels`) | — | `0.627 / 0.633` | — | — | — | — |
| `OFT_54` `med PF` | `0.892` | `0.863` | `0.890` | — | — | `-0.029` (`0.61`) |
| `OFT_54` `high PF` | **`0.905`** | `0.831` | `0.875` | — | — | `-0.074` (`0.21`) |
| `OFT_54` `high TG` | `0.830` | `0.836` | `0.839` | — | — | `+0.007` (`0.89`) |
| `CalMS21` Poisoned TG | `0.806` | **`0.850`** | `0.850` | — | — | `+0.044` (`0.72`) |
| `CalMS21` Fixed Recall-Gated TG | `0.737` | `0.658` | `0.684` | — | — | `-0.079` (`0.71`) |

### Real-World 1-Hour & 100-Hour Cohort Economics (30 FPS, 1-s Windows)

| Deployment Strategy | 1-hr USD | 100-hr USD | Effective Seq. FPS | 100-hr Wall Time (8w) |
| --- | ---: | ---: | ---: | ---: |
| Local System-1 (`Cutie + FastPose + Touch`) | **`\$0.00`** | **`\$0`** | `23.0` | `16.3 hr` |
| **One-Time VLM Bootstrap (`20f`) → Local Student** | `\$44.80` | **`\$45`** | **`54.0`** | **`7.0 hr`** |
| Online Dual-System (`OFT_54` 50% Cap) | `\$131.88` | `\$13,188` | `1.52` | `246.3 hr` |
| Online Dual-System (`CalMS21` Token-Mirage) | `\$146.51` | `\$14,651` | `0.95` | `393.0 hr` |
| Online VLM 100% (`neon-medium`) | `\$164.88` | `\$16,488` | `1.59` | `235.5 hr` |
| Online VLM 100% (`neon-high`) | `\$315.36` | `\$31,536` | `0.61` | `616.2 hr` |

*Call-Savings vs. Token-Savings Mirage:* On CalMS21, saving `23.8%` of VLM API calls saved only `2.6%` of thinking tokens (`6.0%` USD, `7.9%` wall time) because hard escalated windows consume $5\text{–}30\times$ more reasoning tokens than easy skipped windows.

### Four Documented Negative Results & Verified Cures
1. **Exterior `0–1000` Ruler Borders (`N=1` case study):** `+87%` median error (`4.7 → 8.8 px`) and `+71%` thinking tokens (`40.6k → 69.4k`) on `MARS_top_00035_black`. *Cure:* strictly full-bleed `0 px`-margin crops (`prepare_fullbleed_crop`).
2. **Visual Overlay Self-Refinement (`N=8/24` mice):** `-1.19 pp` PCK@10% (`76.2% → 75.0%`) and AUROC drop (`0.781 → 0.671`) via confirmation bias. *Cure:* fuse independent multi-scale views.
3. **Uncropped `xhigh` Over-Thinking Polarity Collapse (`N=1` case study):** `145,368` thinking tokens (`1,078 s`) → `143.4 px` flip (`0%` PCK) on `MARS_top_08295_black`. *Cure:* `1 px` SAM contour + full-bleed crop (`85.7%` PCK, `7.4 px`).
4. **Sentinel Dropout Telemetry Poisoning (`N=21` windows):** Default `300 px` dropout distances cut CalMS21 VLM `90.5% → 76.2%` (spiking `thinking_tokens`, `AUROC=0.850`). *Cure:* **Recall-Gated Telemetry** (`recall >= 0.95`) restored `90.5%` accuracy (`92.3%` Huddle F1) in closed-loop validation.

---

## 7. Five Enduring Research Questions
- **Q1 — Task-Minimal Sufficiency Beyond Fixed Skeletons:** Combine chirality-free body-part regions with low-dimensional affordance channels (wall proximity, tether state, mask-contact graphs) under $\mathcal{V}$-information bottlenecks.
- **Q2 — Compute-Calibrated Conformal Ethograms:** Use `thinking_tokens` inside Adaptive Conformal Inference (Gibbs & Candès, 2021) for distribution-free error bars on bout durations and transition matrices.
- **Q3 — Effect-Size-First Multi-Animal Benchmarks:** Pair PCK with biological effect-size distortion ($|\hat{\mathcal{A}} - \mathcal{A}^{\star}|$) and $\text{BSC}(\epsilon_{\text{contact}})$ tolerance bounds.
- **Q4 — Active Closed-Loop Ethology & Continuous Teacher-Student Distillation:** Distill escalated System-2 judgments automatically into local `FastPose`/`Cutie`/`TCN` students and use perception uncertainty as an experimental control trigger.
- **Q5 — Multi-Rater Self-Auditing Scientific Benchmarks:** Combine multi-rater domain experts with zero-shot multimodal auditing agents to eliminate heuristic metadata drift before training models.

---

## Code & Reproducibility
All production modules (`annolid/services/perception_router.py`, `annolid/services/vlm_benchmark_kit.py`, `annolid/services/vlm_keypoint_draft*.py`, `annolid/core/agent/tools/perception_router.py`), deterministic audit scripts (`scripts/benchmark_pose_vs_parts_vs_agent.py`, `scripts/recompute_mars_remediation.py`), JSON-driven figure script (`scripts/plot_beyond_point_clicking_figures.py`), and workspace skill (`.agents/skills/vlm-research-bench/SKILL.md`) are released open-source in Annolid.
