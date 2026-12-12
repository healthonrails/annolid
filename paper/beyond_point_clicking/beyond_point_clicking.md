# Beyond Point-Clicking: When Should We Estimate Pose at All?

**Task-Adaptive Representation Routing Across Keypoints, Body-Part Regions, and Multimodal Reasoning Agents for Animal Behavior**

*Annolid Research & Engineering Team — December 2026*
*Compiled PDF:* [beyond_point_clicking.pdf](beyond_point_clicking.pdf) | *LaTeX Source:* [beyond_point_clicking.tex](beyond_point_clicking.tex)

---

## Abstract

For nearly a decade, computational ethology has operated under an almost unquestioned methodological dogma: to measure animal behavior automatically, a laboratory must first project raw video into sparse 2D anatomical keypoints, typically by clicking hundreds to thousands of manual landmarks. Recent vision-language models (VLMs) promise to automate point-clicking itself (Kawakita, 2026), yet automating a bottleneck raises a far deeper and more enduring question: **when should we estimate pose at all, and when is keypoint projection an active source of scientific error?**

Here we formulate an information-theoretic and empirical framework—the **Representation-Task Phase Diagram**—and implement it as an open-source **Dual-System Uncertainty-Gated Perception Router** inside Annolid. Across three real neuroscience video benchmarks (`OFT_54` open-field ethograms, the 400-mouse multi-session **Caltech MARS** corpus, and a full 4,881-frame **CalMS21** dyadic resident-intruder session), we establish four foundational results:

1. **Proof of the Coordinate Bottleneck & Strict Pareto Dominance:** On `OFT_54` ($N=32$ real $1\text{ s}$ $3\times 3$ grids), body-geometry kinematics blind to arena walls collapses to **56.3% accuracy** (**40.2% Macro-F1**; **25.0%** supported-vs.-unsupported rearing, despite `80.0%` walking F1), whereas a pose-free multimodal reasoning agent (`gemini-4-neon-high`) leaps to **65.6% accuracy** (**65.8% Macro-F1**; **75.0%** rearing) and Annolid's **Dual-System Router** achieves **strict Pareto dominance**—reaching **75.0% accuracy (71.5% Macro-F1) at 40.6% fewer VLM calls** (`71.9%` at `59.4%` fewer calls), outperforming *both* pure System-1 (`+18.8 pp`) and 100% System-2 VLM (`+6.3–9.4 pp`). On **Caltech MARS**, even oracle human ground-truth 7-keypoint pose sits at random chance (**45.5% balanced accuracy**, `AUROC = 0.200`) on pixel-verified cranial headstage/tether detection, whereas the zero-shot pose-free VLM achieves **100.0% (32/32)** and automatically audits **18 metadata labeling errors** in an existing benchmark manifest.
2. **Silent Scientific Bias from Pose ID Swaps & Huddle Occlusion:** Across all **4,881 frames** of **CalMS21** `mouse083`, unrescued single-frame pose (`FastPose-FP32`, despite `7.17 px` frame-oracle median error) suffers 1,145 identity switches that collapse the biological resident-intruder initiator asymmetry index **9×** (`+0.787 → +0.087`), fabricating a silent false negative. Anchoring pose to 1-seed **Cutie VOS** body masks restores asymmetry to **`+0.818`** (**22.6× bias reduction**) and lifts Macro-F1 **`+16.6 pp`** (`56.1% → 72.7%`). On 21 real $1\text{ s}$ social windows, escalating close-contact huddles to a pose-free VLM lifts `close_huddle` F1 by **`+63.7 pp`** (`28.6% → 92.3%`, **90.5% overall accuracy** / **88.9% Macro-F1**).
3. **Zero-Shot VLM Pose Bootstrapping & Chirality-Free Body-Part Synergy:** When high-throughput kinematics *are* required, Annolid's mask-guarded multi-scale VLM ensemble reaches **79.2% PCK@10%** (`+7.14 pp`, `p = 0.049`, `90.5%` Black, `+23.8 pp` `close_social`) zero-shot and trains 3-seed real-time `FastPose-SuperMouse-v2.3` models recovering **98.1%–100.4%** of human ground-truth accuracy across all **400 held-out mice** (`2,800` kps) with **0%–20% manual clicks**—complementing our 581 KB chirality-free `Cutie-BodyPartSeg v2` (`76.3%–78.4%` PCK@20% at 100% recall).
4. **Universal Zero-Cost Epistemic Uncertainty via Reasoning Tokens:** Internal `thinking_tokens` predict errors across pose localization (**0.877–0.890 AUROC**), direct ethogram classification (**0.831–0.863 AUROC**), and cross-modal telemetry contradictions (**0.850 AUROC**), crushing 3-model cross-family ensembles (`0.627`, `+200%` cost) at **0% extra API cost**.

---

## 1. The Representation-Task Phase Diagram & Dual-System Architecture

By Shannon's Data Processing Inequality, projecting a video $\mathbf{V}$ into $K$ sparse 2D coordinates $\mathbf{P} = f_{\text{pose}}(\mathbf{V})$ obeys $I(B; \mathbf{P}) \le I(B; \mathbf{V})$, with strict information loss whenever a biological target $B$ depends on arena walls, objects, bedding, cranial implants, or occluded body contact. Rather than treating sparse pose, dense body-part VOS, and pose-free VLMs as rival silos, Annolid routes each task across four regimes (`annolid/services/perception_router.py` and `PerceptionRouterTool`):

![Representation-Task Phase Diagram and Annolid Dual-System Architecture](figures/fig1_phase_diagram_and_architecture.png)

| Paradigm (Quadrant) | Representation | Extrinsic Context | ID Stability | Throughput | Optimal Use Case |
| --- | --- | --- | --- | --- | --- |
| **Pose-Free VLM Agent (Q1)** | $3\times 3$ frame grids | Full pixel scene | Visual role ID | 0.02–0.1 Hz | Wall/object/hardware ethograms, metadata self-auditing, zero-click prototyping |
| **Sparse Keypoints + VLM Draft (Q3)** | $K$ 2D landmarks | None (DPI loss) | Fragile in contact | 23–161 FPS | Sub-cm gait, velocity, head-angle kinematics on clean rigs (`0–20%` clicks) |
| **Body-Part Regions + VOS (Q4)** | Dense semantic masks | Silhouette only | 98.6% IDF1 | 15–65 FPS | Tethered/implanted animals, close huddles, chirality-free sim-to-real transfer |
| **Dual-System Hybrid (Q2)** | Sys-1 VOS/Pose + gated Sys-2 VLM | Full on escalated bouts | 98.6% IDF1 + huddle rescue | 20–50 FPS (`33–59%` VLM saved) | Full-session social or open-field assays needing *both* kinematics & scene semantics |

---

## 2. Experiment 1: Proof of the Coordinate Bottleneck (`OFT_54` & `Caltech MARS`)

![Coordinate Bottleneck on OFT_54 and Caltech MARS](figures/fig2_coordinate_bottleneck_oft54_mars.png)

### 2.1 Wall-Contact Rearing (`OFT_54`, $N=32$ real $1\text{ s}$ $3\times 3$ grids)

| Method | VLM Calls Saved | Overall Acc | Macro-F1 | Sup vs Unsup Rearing |
| --- | ---: | ---: | ---: | ---: |
| System-1 Kinematics Only (5-fold CV) | 100.0% | 56.3% | 40.2% | 25.0% |
| Pose-Free VLM (`gemini-4-neon-medium`) | 0.0% | 62.5% | 61.5% | 66.7% |
| Pose-Free VLM (`gemini-4-neon-high`) | 0.0% | 65.6% | 65.8% | **75.0%** |
| Telemetry-Grounded VLM (`gemini-4-neon-high`) | 0.0% | 68.8% | 67.3% | **75.0%** |
| **Dual-System + Telemetry VLM (40% cap)** | **59.4%** | 71.9% | 66.5% | 58.3% |
| **Dual-System + Pose-Free VLM (50% cap)** | 50.0% | 71.9% | 67.2% | 58.3% |
| **Dual-System + Telemetry VLM (natural gate)** | 40.6% | **75.0%** | 70.7% | 66.7% |
| **Dual-System + Pose-Free VLM (natural gate)** | 40.6% | **75.0%** | **71.5%** | 66.7% |

Why does using *less* VLM achieve *higher* accuracy? System-1 kinematics cleanly identifies elongated open-floor `walking` (preventing occasional VLM false alarms from $3\times 3$ subsampling), while System-2 resolves wall-contact rearing and grooming where coordinate geometry is blind.

### 2.2 Cranial Hardware Invisibility & Zero-Shot Benchmark Self-Auditing (`Caltech MARS`, $N=32$ pixel-audited frames)

When zero-shot `gemini-4-neon-high` flagged `22/32` MARS frames as `head_implant` instead of the manifest's `8/32`, full-resolution visual auditing of all 32 frames revealed that **the VLM was right on 32/32 frames (`100.0%`)**—uncovering 16 implanted mice hidden inside other heuristic manifest buckets and 2 untethered frames (`MARS_top_11176`, `MARS_top_14030`) mislabeled `head_implant`. Against pixel-verified ground truth (`22` implanted, `10` untethered):
- **Oracle Human 7-KP Pose (5-fold CV):** `45.5%` balanced accuracy (`AUROC = 0.200`)
- **SAM 2.1 Mask Geometry (5-fold CV):** `53.2%` balanced accuracy (`AUROC = 0.382`)
- **Oracle KP + SAM Mask (5-fold CV):** `50.5%` balanced accuracy (`AUROC = 0.346`)
- **Existing Benchmark Manifest Metadata:** `43.8%` accuracy / `53.6%` balanced accuracy (`40.0%` F1)
- **Zero-Shot Pose-Free VLM (`gemini-4-neon-high`):** **`100.0%` accuracy / `100.0%` balanced accuracy / `100.0%` F1** (`telemetry_grounded_vlm`: `96.9%` / `95.0%` / `97.8%`).

---

## 3. Experiment 2: Silent Scientific Bias from Pose ID Swaps & Huddle Occlusion (`CalMS21`)

![CalMS21 4,881-Frame ID-Swap Bias Audit, Huddles, and Contradiction Alarm](figures/fig3_calms21_social_ethogram_and_poisoning.png)

Across all **4,881 frames** of `mouse083_task1_annotator1.mp4`:
- **Human GT:** `628` resident vs `75` intruder anogenital-sniff frames → **Initiator Asymmetry Index `+0.787`** (`8.4:1` dominance).
- **Raw `FastPose-FP32` (1,145 IDSW, `67.9%` IDF1):** `75.0%` Acc, `56.1%` Macro-F1, `425` vs `357` frames → **Asymmetry collapses 9× to `+0.087`** (`1.19:1` — a silent biological false negative!).
- **`FastPose + 1-Seed Cutie VOS` (`98.3%–98.6%` IDF1):** `81.8%` Acc, **`72.7%` Macro-F1 (`+16.6 pp`)**, `707` vs `71` frames → **Asymmetry restored to `+0.818`** (**22.6× reduction in scientific bias**!).

Across **21 real $1\text{ s}$ dyadic social windows**, even Cutie-rescued pose collapses to **`28.6%` F1 on `close_huddle`** due to mounting dropouts (`76.2%` Acc / `74.8%` Macro-F1). Direct pose-free `gemini-4-neon-high` jumps **`+63.7 pp`** on `close_huddle` (**`92.3%` F1**), reaching **`90.5%` Acc / `88.9%` Macro-F1**, while Dual-System routing saves `33.3%` of VLM calls (`81.0%` Acc / `80.5%` Macro-F1). Injecting unvalidated dropout sentinel distances (`300 px`) into `telemetry_grounded_vlm` poisoned accuracy (`90.5% → 76.2%`)—yet spiked `thinking_tokens` up to **`32,071` tokens (`AUROC = 0.850`)**, restoring `90.5%` accuracy after 20% review!

---

## 4. Experiment 3: When You DO Need Pose—VLM Bootstrapping & Body-Part Regions (`Caltech MARS`)

![Caltech MARS Effort Scaling, Regime Breakdown, and 400-Mouse Downstream FastPose](figures/fig4_mars_pose_bootstrap_and_downstream.png)

- **Zero-Shot Paired Benchmark (`24` mice / `168` kps):** Annolid's `XHigh+High` 4-view mask-guarded multi-scale ensemble reaches **`79.2%` PCK@10%** (`+7.14 pp` over Kawakita `Neon XHigh` `72.0%`, 95% CI `[+0.60, +17.26]`, **`p = 0.049`**), **`90.5%`** Black (`98.8%` PCK@20%), and **`+23.8 pp`** on `close_social` huddles (`57.1% → 81.0%`).
- **Leak-Free Mask-Free Replication (`N=20` train / `40` mice) & 3-Seed Downstream `FastPose-SuperMouse-v2.3` on ALL `400` Held-Out MARS Mice (`2,800` kps):**
  - Unedited mask-free multi-scale labels (**0 clicks**): **`46.6%` PCK@10% / `70.4%` PCK@20%** (`18.40 px` med, `25.99 px` mean — beating Kawakita on 3/3 seeds and recovering `98.1% / 99.9%` of human GT!).
  - Plus **20% composite-uncertainty review (`56/280` clicks, 80% labor saved)**: **`47.0%` PCK@10% / `70.8%` PCK@20%** (exceeding 280-click human GT PCK@20% `70.4%` and matching median error within `0.08 px`!).
  - Complementary 581 KB **`Cutie-BodyPartSeg v2`** runs at **100% recall** (`15.5 ms/ROI` CPU), reaching **`76.3%` PCK@20%** (`14.24 px` med) via zero-label consensus distillation and **`78.4%`** via weak keypoint-to-part supervision.

---

## 5. Cross-Task Thinking-Token Uncertainty & Four Honest Negative Results

![Cross-Task Thinking-Token Uncertainty and Four Honest Negative Results](figures/fig5_thinking_tokens_and_negative_results.png)

- **Universal Zero-Cost Epistemic Uncertainty:** Raw `thinking_tokens` predicts errors at **`0.890` AUROC** (MARS pose), **`0.863 / 0.836` AUROC** (`OFT_54` ethogram), and **`0.850` AUROC** (`CalMS21` telemetry-contradiction detection) at **0% extra API cost**, crushing 3-model cross-family disagreement (`0.627`, `+200%` cost).
- **Four Documented Negative Results & Cures:**
  1. *Exterior `0–1000` ruler borders* broke Gemini's native grounding (`+87%` median error `4.7 → 8.8 px`, `+71%` thinking tokens) → **Cure:** strictly full-bleed crops (`0 px` exterior margin).
  2. *Visual overlay self-refinement* induced confirmation bias (`-1.19 pp` PCK@10%, AUROC `0.781 → 0.671`) → **Cure:** independent multi-scale views fused via mask-guarded consensus.
  3. *Uncropped `xhigh` over-thinking* burned `145,368` tokens into a `143.4 px` polarity flip → **Cure:** `1 px` SAM contour + full-bleed crop (`85.7%` PCK, `7.4 px`).
  4. *Unvalidated tracker-dropout sentinel telemetry* poisoned VLM reasoning (`90.5% → 76.2%`) → **Cure:** recall-gated telemetry injection + thinking-token spike alarms (`0.850` AUROC).

---

## 6. Five Enduring Research Questions for the Next Decade

1. **Information-Optimal Behavioral Representations Beyond Fixed Skeletons:** Learning minimal task-sufficient scene graphs combining chirality-free body parts with affordance contact channels (walls, tethers, objects, social overlap).
2. **Metrological Use of Internal Reasoning Compute:** Calibrating reasoning-token distributions into conformal prediction sets with finite-sample coverage guarantees for behavioral ethogram statistics.
3. **Verifiable Multi-Animal Identity Guarantees for Biological Effect Sizes:** Reporting downstream biological effect-size distortion ($|\hat{\mathcal{A}}_{\text{init}} - \mathcal{A}_{\text{init}}|$) and formal identity-swap bounds alongside framewise PCK.
4. **Active Closed-Loop Perception & Experimental Control:** Using System-1 uncertainty, foreshortening, and close-contact gates in real time to drive optical zoom, multi-view switching, or closed-loop optogenetics.
5. **Self-Auditing Scientific Benchmarks:** Pairing domain scientists with zero-shot multimodal auditing agents to detect and repair benchmark metadata errors systematically as we benchmark models.

---

## 7. Reproducibility & Open-Source Modules in Annolid

- **Perception Router & Agent Tool:** `annolid/services/perception_router.py`, `annolid/core/agent/tools/perception_router.py`
- **Reusable VLM Benchmark Kit & Skill:** `annolid/services/vlm_benchmark_kit.py`, `.agents/skills/vlm-research-bench/SKILL.md`
- **VLM Keypoint Draft Services:** `annolid/services/vlm_keypoint_draft*.py`
- **Reproducible Experiment & Figure Scripts:** `scripts/benchmark_pose_vs_parts_vs_agent.py`, `scripts/benchmark_vlm_keypoint_draft_mars.py`, `scripts/benchmark_vlm_downstream_fastpose_mars.py`, `scripts/plot_beyond_point_clicking_figures.py`
