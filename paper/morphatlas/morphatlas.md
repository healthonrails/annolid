# MorphAtlas: Zero-Shot 3D-Atlas Diffeomorphic Registration and Topology-Preserving Neural Partitioning of Tracked Animal Instance Masks

**Annolid Research Team** · *Behavioral Neuroscience & Computational Anatomy Benchmark Study*

> **Compiled PDF (13 pages):** [`morphatlas.pdf`](morphatlas.pdf) | **LaTeX Source:** [`morphatlas.tex`](morphatlas.tex) | **Bibliography:** [`references.bib`](references.bib) | **3D/Sim2Real Metrics:** [`benchmark_results.json`](benchmark_results.json) | **Real-Lab Caltech MARS Metrics:** [`caltech_mars_benchmark_results.json`](caltech_mars_benchmark_results.json)

---

## Abstract

**Background.** Modern video object segmentation trackers (e.g., Cutie, SAM 2) routinely yield pixel-accurate whole-animal instance masks in laboratory rodent assays, yet quantifying fine-grained behavioral motifs—such as nose-to-anogenital investigation, bipedal rearing, ear pinning, and social huddling—requires partitioning each tracked silhouette into anatomically consistent body parts (`head`, `snout`, `ear`, `torso`, `tail`). Training dedicated supervised body-part segmentation models demands hundreds of manual per-part annotations per camera rig and degrades sharply under unseen illumination (infrared night vision), viewpoints (ventral glass, oblique rearing), occlusions (cage wire bars), and multi-animal contact.

**Methods.** We introduce **MorphAtlas**, a unified physics–neural framework that lifts single-mask instance tracking into structured anatomical part segmentation with **zero manual part labels**. MorphAtlas couples two complementary branches:
1. **`ANTs SyN+`** (0 learned parameters): a zero-shot 3D-to-2D symmetric diffeomorphic registrar that fits an articulated, rearing-capable 3D Mouse Atlas to each Cutie mask via multi-island wire-bar occlusion bridging (with strict parent-mask containment), zero-bloat thin-appendage mask projection paired with Voronoi foreground probability completion, true 3D upright bipedal rearing projection (`nose - spine_mid` heading alignment without 2D camera roll), 3-channel Mask + Signed Distance Field (SDF) + RGB dermal-saliency Demons updates, and geodesic tail/snout topology refinement (**`0.000%`** Jacobian folding).
2. **`MorphNet-v3`** (implemented as `MousePartMorphNet`, `234,070` parameters; `647 KB` `.pt` checkpoint / `1.74 MB` FP32 `.onnx`): a compact depthwise-separable U-Net with a multi-dilation `_MicroASPP` bottleneck that embeds **separable $7\times 7$ Gaussian fluid velocity regularization** directly inside a differentiable Stationary Velocity Field (SVF) Lie-algebra integrator, trained with an explicit **Jacobian Positivity Barrier loss** ($\operatorname{ReLU}(\tau - \det J_\phi)^2$) reducing neural warp folding from `1.058%` (unregularized v2 ablation) to **`0.000%`**, and an **Anti-Symmetric Canonical Orientation Verification (COV) head** trained on $180^\circ$-inverted hard negatives with 4-way orientation disambiguation on near-degenerate PCA silhouettes (e.g., curled or rearing mice). We further introduce **Zero-Veto Entropy-Gated Bayesian Mixture-of-Experts (MoE) Fusion**, which resolves the geometric zero-veto of log-opinion pooling on fine appendages while exposing mixture predictive entropy for active quality control, and **Proportional 3D-Atlas Replay with Weight-Anchor Regularization** for few-shot adaptation without viewpoint forgetting.

**Results.** To prevent *inverse crime* and verify cross-laboratory real-video transfer, we evaluate across an **independent 3D skeletal-mesh testbed** (9 scenarios, 100 frames, 200 instances: 52 top-down daylight in-domain + 148 unseen OOD shifts spanning IR night, ventral glass, curled grooming, oblique rearing, wire-bar occlusion, C57 huddle, and social huddle), a clip-disjoint sim-to-real validation split (`dataset_v3_bodyparts/val`, 96 instances), and an **independent real-laboratory external benchmark of 400 human-annotated Caltech MARS mice** (200 monochrome top-down frames spanning standard, close social huddle, head-mounted fiberoptic implant, and curled/compact regimes; zero Caltech training labels; single-frame i.i.d. SAM 2.1 masks) against standard supervised ROI U-Nets (Matched `262K`, Large `1.49M`, and `1.49M` + Domain Augmentation, given identical thin-appendage mask processing) trained on the clip-disjoint sim-to-real top-down dataset ($N \in \{5, 10, 25, 50, 200\}$). With **zero real labels ($N=0$)**, standalone `MorphNet-v3` runs at **`11.1 ms/instance` (~90 FPS on Apple Silicon ARM64 CPU via pure ONNX Runtime, zero PyTorch dependency, `6.58e-5` FP32 parity)** with **`0.000%` Jacobian folding** and achieves **`0.642` Sem-5 mIoU**—already surpassing all three $N=200$ scratch supervised U-Nets (`0.621–0.638`)—and climbs to **`0.664`** after unlabeled `ANTs SyN+` distillation. Fusing both branches in **`MorphAtlas Hybrid Bayesian` ($N=0$)** reaches **`0.674` Sem-5 mIoU** (`0.821` Coarse-3, `0.675` DAVIS $\mathcal{J}\&\mathcal{F}$, **`100.0%` polarity**, **`0.030L` 7-keypoint pose p50**, **`0.000%` folding**, `0 px` containment leakage, and **`0.669` OOD macro**—including **`0.381`** on `Rearing Oblique` vs. `0.145–0.248` for 200-label U-Nets), statistically outperforming all three $N=200$ supervised U-Nets (paired Wilcoxon Holm-adjusted $p \le 7.14 \times 10^{-5}$; polarity exact McNemar $p \le 0.0156$ vs. Matched/Large). Across all main methods, its fused predictive entropy achieves the **highest failure-detection AUROC (`0.860`)**, lifting zero-shot accepted Sem-5 mIoU from `0.674` to **`0.714`** when routing 20% of flagged instances to human QC (with fixed `0.55/0.45` linear pooling providing a strong zero-hyperparameter ablation at `0.675` / `AUROC 0.868`). Across $N \in \{0, 5, 10, 25, 50, 200\}$, proportional-replay `MorphNet-v3` improves strictly monotonically in Coarse-3 (`0.791 → 0.851`) and climbs steadily without forgetting in Sem-5 (`0.642 → 0.676 → 0.668 → 0.684 → 0.685 → 0.687`, **`0.019L` pose p50**, **`0.000%` folding**), and **also ranks #1 on held-out same-camera validation** (`dataset_v3_bodyparts/val`, 96 instances, **`0.777` Sem-5**, `100.0%` polarity vs. `0.749–0.775` for scratch U-Nets). Finally, on the **400-mouse real-laboratory Caltech MARS external benchmark**, all three $N=200$ cross-lab supervised U-Nets collapse to near-chance polarity (`39.2%–53.8%`, `22.2%–38.5%` PCK@0.20$L$, `0.463–0.546` AUROC), whereas zero-shot MorphAtlas reaches **`71.8%–73.0%` PCK@0.20$L$** (**`0.101L–0.103L` p50**, **`87.5%–88.5%` polarity**, **`0.847–0.859` Active-QC AUROC**; Wilcoxon Holm $p \le 1.80 \times 10^{-36}$, McNemar $p \le 2.60 \times 10^{-27}$) and cross-lab proportional-replay `MorphNet-v3` ($N=25$) reaches **`73.6%`** (**`0.090L`**, **`91.3%`** on standard separated mice, **`0.000%` folding** vs. `3.843%` for the unregularized `MorphNet-v2` ablation).

**Conclusions.** Explicit 3D anatomical priors, thin-structure-preserving geometry, fold-free diffeomorphic warps, and zero-veto linear/Bayesian MoE fusion eliminate the traditional tradeoff between zero-shot OOD robustness and high-label in-domain precision—statistically outperforming 200-label supervised U-Nets across unseen 3D domain shifts and independent real-laboratory Caltech MARS mice (`+34.5%` to `+50.8%` PCK@0.20$L$) while providing calibrated uncertainty for practical neuroscience workflows.

---

## 1. Introduction

Automated quantification of animal behavior has progressed rapidly along two largely separate tracks. **Keypoint pose estimators** such as DeepLabCut [1], SLEAP [2], and pretrained foundation pose models such as SuperAnimal [3] localize sparse anatomical landmarks with high precision, while multi-camera 3D volumetric networks such as DANNCE [4] recover 3D skeletons from calibrated arrays. However, sparse landmark models omit dense volumetric body regions needed for contact-surface analysis and can suffer identity swaps during tight social huddles. Conversely, **memory-based video object segmentation (VOS)** models such as Cutie [7] and SAM 2 [8] track whole-animal binary instance masks across hours of single-camera video from a single user click—maintaining identity cleanly through rapid motion and occlusions—but reduce each animal to an undifferentiated foreground blob lacking anterior–posterior polarity or fine anatomical boundaries.

Bridging these paradigms poses a concrete, high-impact question for computational ethology:

> *Given a tracked whole-animal instance mask $M_t \subset \Omega$ and its local image crop $I_t$, can we partition $M_t$ into fine-grained, topologically valid anatomical body parts (`head`, `snout`, `ear`, `torso`, `tail`) without per-assay manual part annotations—and how do 3D-atlas diffeomorphic registration and compact atlas-pretrained neural warpers compare against standard supervised body-part segmentation training across zero-shot, few-shot, in-domain, and out-of-distribution (OOD) regimes?*

Existing naive heuristics—such as PCA-axis splitting or geodesic skeleton binning—fail catastrophically under curled grooming, foreshortened oblique rearing, wire-bar occlusions, or occluded tails (`0.111` Sem-5 mIoU and `21.3%` polarity accuracy in our benchmark). Meanwhile, training a supervised U-Net [9] on top-down daytime labels memorizes camera-specific silhouettes and texture shortcuts: when deployed on an infrared (IR) dark-cycle rig, a ventral glass gait arena, or an oblique home-cage camera capturing bipedal rearing, supervised accuracy collapses—even with strong photometric augmentation (`0.145–0.248` Sem-5 on oblique rearing).

Drawing inspiration from **computational neuroanatomy**—specifically symmetric diffeomorphic brain atlas registration (ANTs SyN [10]) and probabilistic diffeomorphic neural registration (VoxelMorph [11, 12])—we treat body-part partitioning as a **3D-to-2D anatomical atlas alignment problem**. Because every laboratory mouse shares a conserved skeletal and soft-tissue topology, a single articulated 3D murine template projected under perspective camera geometry provides a physically grounded, annotation-free anatomical prior across arbitrary viewpoints and imaging modalities.

![Figure 1: MorphAtlas Dual-Branch System Architecture](figures/fig0_architecture_pipeline.png)
*Figure 1. Overview of the **MorphAtlas** dual-branch framework. A tracked Cutie/SAM 2 instance mask and RGB crop feed two complementary branches: (top, blue) zero-parameter **ANTs SyN+** fitting an articulated 3D Mouse Atlas with occlusion bridging, true 3D rearing projection, 3-channel Demons SyN, and geodesic topology refinement (`0.000%` folding); (bottom, teal) compact 234K-parameter **MorphNet-v3** featuring separable $7\times 7$ Gaussian fluid SVF smoothing, a Jacobian Positivity Barrier, and an anti-symmetric Canonical Orientation Verification (COV) head (~90 FPS CPU ONNX). **Zero-Veto Entropy-Gated Bayesian MoE Fusion** merges both posteriors while exposing mixture predictive entropy for Active-QC review.*

### Summary of Scientific Contributions

1. **Articulated 3D Mouse Atlas & Zero-Parameter `ANTs SyN+` Registrar**: We introduce a calibrated 3D murine anatomical atlas supporting upright bipedal rearing (`body_pitch_deg`) and gravity-consistent 3D turntable azimuth projection for oblique/side cameras without 2D camera roll, coupled with a zero-parameter symmetric diffeomorphic registrar featuring wire-bar occlusion-island bridging (`0 px` containment leakage), zero-bloat thin-appendage downsampling + Voronoi foreground probability completion, 3-channel Mask+SDF+RGB dermal-saliency Demons updates, and geodesic tail/snout topology refinement (`100.0%` polarity, **`0.000%` folding**).
2. **Topology-Preserving `MorphNet-v3` with Anti-Symmetric COV Head**: We eliminate neural Jacobian folding (`1.058% → 0.000%` on the 3D suite and **`3.843% → 0.000%`** on real Caltech MARS mice relative to the unregularized v2 ablation) by embedding **separable $7\times 7$ Gaussian fluid velocity smoothing** inside the ONNX-exportable graph and training with an explicit **Jacobian Positivity Barrier loss**, running at **`11.1–11.9 ms/inst` (~84–90 FPS on Apple Silicon ARM64 CPU via pure ONNX Runtime, `6.58e-5` FP32 parity, `647 KB` `.pt` / `1.74 MB` FP32 `.onnx`)**. To resolve $180^\circ$ ambiguity on isolated tailless frames and degenerate PCA axes on near-circular/rearing silhouettes, we introduce a lightweight **Anti-Symmetric COV head** (`[f_ant − f_post, f_ant + f_post]`) with COV-gated temporal self-correction and 4-way canonical orientation search, reaching **`100.0%` polarity** across both the 9-scenario 3D suite and all 96 held-out single-frame validation crops and **`88.5%`** (#1 overall) on single-frame tailless real Caltech MARS mice.
3. **Proportional 3D-Atlas Replay & Weight-Anchor Few-Shot Adaptation**: We diagnose catastrophic multi-view forgetting when fine-tuning atlas-pretrained networks on single-view lab datasets and eliminate it via proportional multi-view 3D-atlas replay combined with elastic parameter anchoring, scaling strictly monotonically in Coarse-3 (`0.791 → 0.851`) and steadily in Sem-5 (`0.642 → 0.687`, `0.019L` pose p50) while ranking **#1 on held-out same-camera validation (`0.777`)** and **#1 on independent cross-lab real-mouse transfer (`73.6%` Caltech MARS PCK@0.20$L$ at $N=25$)**.
4. **Zero-Veto Linear / Bayesian MoE Fusion & Multi-Tier Benchmark**: We diagnose and eliminate the geometric zero-veto of log-opinion pooling on fine appendages (`ear`, `snout`, `tail`), lifting zero-shot Hybrid accuracy from `0.642` (Log-Opinion) to **`0.674`** (Bayesian MoE, `#1` fine anterior `snout 0.601` & `ear 0.376`, `AUROC 0.860`) and `0.675` (fixed `0.55/0.45` linear blend, `AUROC 0.868`), validate externally on **400 human-annotated real Caltech MARS mice [22]** (`71.8%–73.0%` zero-shot PCK@0.20$L$, `AUROC 0.853–0.859`), and release the complete reproducible benchmark suite (`annolid-run benchmark-body-parts`).

---

## 2. Related Work

- **Markerless Pose Estimation & Foundation Trackers.** DeepLabCut [1], SLEAP [2], and MARS [22] popularized supervised 2D keypoint tracking and automated social behavior analysis for neuroscience, while CalMS21 [13] standardized multi-agent social interaction benchmarks. Pretrained pose foundation models such as SuperAnimal [3] dramatically reduce manual keypoint labeling across species, and multi-view 3D volumetric networks such as DANNCE [4] recover 3D kinematics when calibrated multi-camera rigs are available. MorphAtlas addresses the complementary single-camera dense mask regime: lifting tracked VOS silhouettes (Cutie [7], SAM 2 [8]) into mutually exclusive, zero-leakage volumetric body-part masks and 7 derived CalMS21 keypoints without manual part datasets or multi-camera calibration.
- **3D Parametric Animal Models & Synthetic Priors.** Parametric 3D animal meshes such as SMAL [6] and the CT-derived virtual mouse of Bolaños et al. [5] demonstrated that 3D synthetic murine renderings can train 2D/3D pose models without manual labels. Rather than relying solely on offline RGB domain translation, MorphAtlas embeds an analytical articulated 3D Mouse Atlas directly at inference time (inside zero-parameter `ANTs SyN+`) and as a differentiable warped template prior + replay distribution inside `MorphNet-v3`, and validates strictly on an *independent* Three.js skeletal mesh to avoid inverse crime.
- **Diffeomorphic Registration, Small-Part Segmentation & Calibration.** Classical Symmetric Normalization (ANTs SyN [10]) and DARTEL scaling-and-squaring [14] optimize diffeomorphisms without topology-destroying foldings ($\det J_\phi > 0$). Learning-based successors (VoxelMorph [11, 12]) amortize registration into a single CNN pass. MorphAtlas adapts these medical-imaging principles to articulated 2D projections of 3D animals—combining multi-dilation ASPP context [15], recall-weighted Tversky loss [16], continual weight anchoring [17], and calibrated opinion pooling [18, 19] for Active QC.

---

## 3. Methodology

Given a video frame $I \in \mathbb{R}^{H \times W \times 3}$ and a tracked binary instance mask $M \in \{0,1\}^{H \times W}$, our goal is to infer a dense anatomical probability distribution $P(k \mid x)$ over $K=5$ foreground semantic classes (`head`, `snout`, `ear`, `torso`, `tail`) satisfying **strict parent-mask containment** ($P(k \mid x) = 0\;\forall x \notin M$), **complete foreground support** ($\sum_{k=1}^K P(k \mid x) = 1\;\forall x \in M$), and **mutual exclusion** ($\arg\max_k P(k \mid x) + 1$ assigns each pixel inside $M$ to exactly one part).

### 3.1 Articulated 3D Mouse Atlas & Gravity-Consistent 3D Rearing Projection

We represent the canonical murine body $\mathcal{A}(\boldsymbol{\theta})$ as an articulated 3D collection of anatomical ellipsoids and a multi-segment spline tail parameterized by pose vector
$$\boldsymbol{\theta} = (\psi_{\text{yaw}}, \phi_{\text{elev}}, \alpha_{\text{az}}, \theta_{\text{pitch}}, \kappa_{\text{spine}}, \alpha_{\text{arch}}, \gamma_{\text{head}}, \rho_{\text{tail}}, \kappa_{\text{tail}}, s, t_x, t_y),$$
where $\theta_{\text{pitch}} \in [0^\circ, 72^\circ]$ models upright bipedal rearing around the hind-pelvis pivot, $\alpha_{\text{az}}$ rotates the animal on a 3D world-vertical turntable, $\kappa_{\text{spine}}$ controls lateral C-curl, and $\rho_{\text{tail}} \in [0, 1.1]$ handles visible vs. occluded tails.

**Gravity-Consistent 3D Turntable & Rearing Kinematics.** Two projective failures occur in oblique/side cameras ($|\phi_{\text{elev}}| < 70^\circ$): (1) rotating a left-facing animal ($\cos\psi_{\text{yaw}} < 0$) via an in-plane 2D roll inverts dorsal $+Y$ downward; we instead apply a 3D vertical turntable flip $R_y(\pi)$ prior to projection. (2) Combining a large rearing pitch $\theta_{\text{pitch}} \approx 60^\circ$ with an in-plane 2D roll $\psi_{\text{yaw}} = -90^\circ$ double-rotates the body sideways. True bipedal rearing keeps $\psi_{\text{yaw}} = 0^\circ$ (zero 2D camera roll) while varying $\theta_{\text{pitch}}$ and turntable azimuth $\alpha_{\text{az}} \in [-55^\circ, +55^\circ]$, and evaluates all 2D pose priors against the exact 3D-projected heading vector $\hat{\mathbf{h}} = \operatorname{normalize}(\mathbf{p}_{\text{nose}} - \mathbf{p}_{\text{spine\_mid}})$.

### 3.2 Zero-Bloat Thin-Appendage Projection & Zero-Hole Probability Completion

Real murine silhouettes frequently span $300 \times 140$ px while containing $2\text{–}3$ px thin tails. Standard nearest-neighbor downsampling onto a $64\times 64$ working canvas erases thin distal tails, while naive low-threshold Gaussian blurring bloats thick torso boundaries; moreover, masking probabilities to the downsampled grid prior to bilinear upsampling leaves zero-sum probability vectors `[0, 0, 0, 0, 0]` on distal tail pixels, causing `argmax + 1` to silently label tails as class `1` (`head`). We solve both boundaries cleanly across **all** benchmarked engines (including scratch supervised U-Nets):
1. **Zero-Bloat Thin-Appendage Downsampling**: Thick body regions use the exact $0.50$ bilinear iso-contour (`0.0 px` edge bloat), while sub-resolution protruding strands (distance-transform radius $\le 1.1 s$ outside the dilated trunk core when scale $s > 2.05$) are preserved via Nyquist Gaussian pre-filtering ($\sigma = 0.42 s$) and thresholded at $0.15$.
2. **Voronoi Foreground Probability Completion**: Continuous square probabilities are bilinearly upsampled to native crop resolution *before* parent-mask clamping, and any residual zero-sum pixels inside $M$ inherit their nearest valid foreground distribution via exact Euclidean Voronoi propagation (`cv2.distanceTransformWithLabels`), guaranteeing $\sum_k P(k \mid x) = 1.0$ on 100% of foreground pixels.

### 3.3 Branch A: Zero-Parameter `ANTs SyN+` Diffeomorphic Registration

`ANTs SyN+` registers the 3D Mouse Atlas directly to the crop without any learned parameters:
1. **Multi-Island Occlusion Bridging.** Connects cage wire-bar fragments along minimum Euclidean bridges into a working silhouette $\tilde{M}$ while strictly clamping final posteriors back to $M$ (`0 px` leakage).
2. **Coarse-to-Fine Articulated 3D Pose Search.** Evaluates horizontal, curved, huddled, and true 3D upright rearing hypotheses ($\psi_{\text{yaw}}=0^\circ, \theta_{\text{pitch}}=60^\circ, \alpha_{\text{az}} \in \{-55^\circ, -15^\circ, +15^\circ, +55^\circ\}$), locking $\rho_{\text{tail}} = 0$ on compact tailless silhouettes ($\text{solidity} \ge 0.80$, no elongated protruding tail of span $\ge 0.20 L$) to eliminate phantom tails.
3. **3-Channel Appearance-Guided SyN.** Optimizes bidirectional diffeomorphisms $\phi_1, \phi_2$ over $\mathbf{F}(x) = [\tilde{M}(x),\; w_{\text{sdf}}\operatorname{SDF}(\tilde{M})(x),\; w_{\text{rgb}}S_{\text{dermal}}(I)(x)]$ via multi-resolution symmetric Demons + LNCC updates with Gaussian fluid smoothing and scaling-and-squaring [14], achieving **`0.000%` folding** across all 200 test instances.
4. **Geodesic Anatomy Topology Refinement.** Locks elongated posterior narrow branches (span $\ge 0.20 L$) to `tail`, removes residual tail bleed on tailless fits, and aligns the anterior `snout` tip.

### 3.4 Branch B: Topology-Preserving `MorphNet-v3`

`MorphNet-v3` (`234,070` parameters in the `balanced` preset; `647 KB` `.pt`, `1.74 MB` FP32 `.onnx`) maps an 8-channel canonicalized $64\times 64$ input $[M,\; \operatorname{SDF}(M),\; \operatorname{EDT}(M),\; g_x,\; g_y,\; \tilde{I}_R,\; \tilde{I}_G,\; \tilde{I}_B]$ (with foreground z-score normalized RGB for coat-color invariance) through a 4-stage depthwise-separable U-Net with Squeeze-and-Excitation blocks and a `_MicroASPP` bottleneck [15] into three coupled heads:
- **Fluid-Smoothed Diffeomorphic SVF Head**: Passes raw velocity predictions through **two fixed separable $7\times 7$ Gaussian depthwise convolutions ($\sigma = 2.0$, effective $\sigma_{\text{eff}} \approx 2.83$ px, registered FP32 buffers, ONNX-native)** prior to 5-step differentiable scaling-and-squaring $\phi = \exp(v)$ warping the canonical 3D atlas prior $P_{\text{warp}} = P_{\text{atlas}} \circ \phi$.
- **Spatially Gated Direct Head**: Fuses sharp RGB-aware direct logits with the warped 3D-atlas log-prior via a learned spatial gate $G \in (0, 1)$, $\mathbf{z}_{\text{fused}} = \mathbf{z}_{\text{direct}} + G \log \operatorname{clip}(P_{\text{warp}}, 10^{-4}, 1)$.
- **Anti-Symmetric Canonical Orientation Verification (COV) Head**: Splits bottleneck feature map $b \in \mathbb{R}^{C \times H_b \times W_b}$ along width via `torch.chunk(b, 2, dim=-1)` into posterior (left) and anterior (right) halves to form $z_{\text{cov}} = \operatorname{MLP}([f_{\text{ant}} - f_{\text{post}},\; f_{\text{ant}} + f_{\text{post}}])$, whose leading term flips sign identically under $180^\circ$ rotation (with $0.35\times$ encoder gradient scaling). At inference, whenever COV confidence drops below $0.72$ (even with a temporal prior) it triggers dual orientation verification, and whenever PCA eigenvalues are near-degenerate ($\text{aspect ratio} < 1.38$ or huddled/rearing), it evaluates **4 orthogonal canonical angles** $\{\theta, \theta + 180^\circ, \theta + 90^\circ, \theta - 90^\circ\}$ so circular silhouettes are never trapped sideways.

**Composite Objective & Proportional 3D-Atlas Replay.** Training optimizes $3\times 3$ boundary-weighted CE, foreground Soft Dice, recall-weighted Tversky [16] ($\alpha=0.35, \beta=0.65$), VoxelMorph silhouette alignment, pixel-scaled velocity smoothness, an explicit **Jacobian Positivity Barrier**:
$$\mathcal{L}_{\text{jac}}(\phi) = \mathbb{E}\!\left[\operatorname{ReLU}(0.20 - \det J_\phi)^2\right] + 0.01\,\mathbb{E}\!\left[(\det J_\phi - 1)^2\right],$$
and contrastive $180^\circ$ hard-negative COV loss via fast encoder-only passes on $x^\pi = \operatorname{Rot}_{180}(x)$:
$$\mathcal{L}_{\text{cov}} = \frac{1}{2}\Big[\operatorname{BCE}(z_{\text{cov}}(x), 1) + \operatorname{BCE}(z_{\text{cov}}(x^\pi), 0)\Big] + \frac{1}{2}\operatorname{Softplus}\!\big(-(z_{\text{cov}}(x) - z_{\text{cov}}(x^\pi))\big).$$
For few-shot lab adaptation on $N$ labeled instances, we mix $N_{\text{replay}} = \max(32, \lfloor 0.40 N \rfloor)$ multi-view 3D-atlas samples alongside an elastic parameter anchor $\lambda_{\text{anchor}}\sum_i \|\theta_i - \theta_{0,i}\|_2^2$ ($\lambda_{\text{anchor}} = 1.0\times 10^{-3}$) [17] and clean+augmented copies ($\ge 2\times$). Exported FP32 ONNX (`1.74 MB`) reproduces PyTorch outputs within **`6.58e-5`** max absolute difference at **`11.1 ms/inst` (~90 FPS CPU)**.

### 3.5 Zero-Veto Entropy-Gated Bayesian MoE Fusion & Active-QC Uncertainty

Pure geometric log-opinion pooling ($\propto P_{\text{nn}}^w P_{\text{syn}}^{1-w}$) acts as a conjunctive veto: if `ANTs SyN+` assigns near-zero probability to a displaced tiny `ear` or `tail` pixel, $\log P_{\text{syn}}$ suppresses sharp `MorphNet-v3` detections. We resolve this via **Zero-Veto Entropy-Gated Bayesian Mixture-of-Experts (Linear Opinion Pool) Fusion** [19]. With normalized pixel entropy $\bar{H}(P)(x) \in [0, 1]$, confidence $c(x) = (1 - \bar{H}(x))^{0.45} + 0.10$, and part priors $\boldsymbol{\alpha} = (0.58, 0.64, 0.70, 0.52, 0.50)$, the bounded adaptive weight is
$$w_k(x) = \operatorname{clip}\!\left(\frac{\alpha_k c_{\text{nn}}(x)}{\alpha_k c_{\text{nn}}(x) + (1 - \alpha_k)c_{\text{syn}}(x)},\; 0.35,\; 0.75\right),$$
$$P_{\text{fuse}}(k \mid x) \propto w_k(x)\,P_{\text{nn}}(k \mid x) + \big(1 - w_k(x)\big)\,P_{\text{syn}}(k \mid x).$$
We score per-instance Active-QC uncertainty via the foreground mean normalized predictive entropy:
$$U(M) = \frac{1}{|M|}\sum_{x \in M} \bar{H}\!\big(P_{\text{fuse}}(\cdot \mid x)\big) \in [0, 1].$$
For a class-uniform linear opinion pool ($w_k \equiv w$), the Jensen identity yields the exact decomposition $\bar{H}(P_{\text{fuse}}) = \mathbb{E}_w[\bar{H}(P_i)] + \operatorname{JSD}_w(P_{\text{nn}}\,\|\,P_{\text{syn}}) / \log K$, summing within-branch aleatoric entropy and weighted physics-vs-neural epistemic Jensen–Shannon Divergence; under our mild per-class priors $\alpha_k \in [0.50, 0.70]$, $U(M)$ closely preserves this decomposition while weighting tiny anterior landmarks (`snout`, `ear`) toward `MorphNet-v3`.

---

## 4. Zero-Inverse-Crime Experimental Protocol & Fairness

To eliminate *inverse crime* and verify real-world cross-laboratory transfer, we evaluate across **three distinct datasets**:
1. **Independent 9-Scenario 3D Skeletal-Mesh Testbed** (`output/two_mice_body_part_eval/`): 100 frames, **200 animal instances** rendered from an independent Three.js articulated 3D skeletal mouse mesh across **2 in-domain daylight top-down scenarios** (`arena_explore`: 24, `calms_resident_intruder`: 28 → **52 in-domain**) and **7 unseen OOD shift scenarios** (`ir_night_explore`: 20, `ventral_glass_gait`: 20, `curled_grooming`: 20, `rearing_oblique`: 20, `wire_bar_occluded`: 20, `same_strain_c57_huddle`: 20, `social_huddle`: 28 → **148 OOD**).
2. **Clip-Disjoint Sim-to-Real Top-Down Training & Held-Out In-Domain Validation Pool** (`output/sim2real_mouse083_pose/dataset_v3_bodyparts/`): `20` training clips (`1,920` instances, deterministically sampled to a `240`-instance training pool) and `4` strictly disjoint validation clips (`384` instances, deterministically sampled to `96` held-out validation instances; zero clip overlap). Temporal tracking state automatically resets across scenario boundaries and non-contiguous/shuffled frame jumps.
3. **Independent Real-Laboratory External Benchmark (Caltech MARS Top-View [22], DOI `10.22002/D1.2011`)**: `200` stratified real monochrome $1024 \times 570$ resident–intruder frames (**`400` real mouse instances**: `200` Black C57BL/6 resident + `200` White BALB/c intruder, fixed `seed=42`) drawn from the 15,000-frame, 5-worker human-annotated Caltech MARS pose dataset across 4 regimes of 100 mice each: *Standard Separated* (inter-mouse distance $\ge 180$ px, body length $\ge 145$ px), *Close Social Huddle* (distance $< 125$ px), *Head Implant / Cable* (from MARS's 5,000-frame microendoscope/fiberoptic partition), and *Curled / Compact* (minimum body length $< 115$ px). Whole-animal binary masks are extracted zero-leakage via batched `SAM 2.1 Base` [8] prompted solely by a coarse padded box + one unlabeled centroid click per mouse + one negative click on the partner mouse with mutual-exclusion overlap resolution (`0 px` max inter-mouse overlap, `96.3%` 8 px coverage of all 2,800 human keypoints). Critically, SAM 2.1 frequently omits thin 3–4 px tails on speckled bedding, creating a realistic tailless single-frame stress test. Every model is evaluated strictly single-frame i.i.d. (temporal state reset before every instance, zero Caltech MARS training images) against the 7 human-annotated CalMS21 keypoints using anatomical chirality (`chirality="anatomical"`).

**Baselines, Disclosures & Compute.** We compare against: (i) **Unsupervised PCA/Geodesic (0-shot)**; (ii) **Annolid 1-Frame Seeded Propagation** ($N=18$ manual seeds = 2 mice × 9 scenarios, evaluated on those scenarios including the seed frame); and (iii) **Standard Supervised ROI U-Nets trained from scratch** (receiving the exact same area-preserving thin-appendage downsampling and Voronoi completion for strict fairness) across $N \in \{5, 10, 25, 50, 200\}$ at **Matched `262K`** (`262,118` params, `512 KB`), **Large `1.49M`** (`1,492,462` params, `2,915 KB`), and **Large `1.49M` + Photometric/IR Domain Augmentation** (`1,492,462` params). All 3D-atlas methods receive the static rig-level camera-view tag (`top`, `oblique`, or `bottom`), whereas scratch U-Nets train strictly on top-down crops. Training uses fixed `seed=42`, `batch_size=16`, AdamW, `256` synthetic train / `48` val examples (`18` epochs) for zero-shot `MorphNet-v3`, and `16` epochs for all few-shot `MorphNet-v3` and supervised U-Net runs. All CPU timings were measured on **Apple Silicon ARM64 CPU** (macOS, Python 3.13, PyTorch 2.10.0, ONNX Runtime 1.24.1; full benchmark wall-clock `3,018.8 s`).

**Statistical Rigor & Metric Definitions.** We report Sem-5 mIoU, Coarse-3 mIoU, DAVIS $\mathcal{J}\&\mathcal{F}$ [20], per-part IoUs, Polarity Accuracy (%) evaluated on all instances with well-defined ground-truth anterior–posterior separation (**$n=188/200$** in the 9-scenario suite; **$n=96/96$** in held-out val), 7-keypoint Pose p50 ($L$) [13], Containment Violations, Jacobian Folding (%) marked `—` for non-warping pixel classifiers, Active-QC Failure-Detection AUROC [18] (exact Mann–Whitney U for bottom-quartile failures), Frame-to-Frame Part Stability ($1-\mathrm{TV}$), and CPU throughput (`ms/inst`), with 2,000-resample Bootstrap 95% CIs, paired Wilcoxon + Holm–Bonferroni tests [21] ($n=200$), and exact McNemar polarity tests ($n=188$).

---

## 5. Experimental Results

### 5.1 Experiment 1 — Main 9-Scenario Independent 3D Comparison & Hypothesis Tests

![Figure 2: Main Method Comparison and Per-Part IoU Breakdown](figures/fig1_method_comparison.png)
*Figure 2. Head-to-head accuracy across all 200 independent Three.js 3D instances (9 scenarios). Left: Sem-5 mIoU with 95% bootstrap confidence intervals. Right: Per-part IoU heatmap across `head`, `snout`, `ear`, `torso`, and `tail`.*

#### Table 1 — Main Method Comparison (200 Independent 3D Instances, Apple Silicon ARM64 CPU)

| Method | Family | Labeled $N$ | Sem-5 mIoU (95% CI) | Coarse-3 mIoU | DAVIS $\mathcal{J}\&\mathcal{F}$ | Head | Snout | Ear | Torso | Tail | Polarity ($n=188$) | Pose p50 | Params | ms/inst |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unsupervised PCA/Geodesic (0-shot) | `zero_shot_reg` | 0 | 0.111 [0.107, 0.116] | 0.191 | 0.114 | 0.082 | 0.000 | 0.000 | 0.454 | 0.020 | 21.3% | 0.640L | 0 | 31.2 |
| ANTs 3D-Atlas SyN+ (Ours, 0-shot) | `zero_shot_reg` | 0 | 0.523 [0.502, 0.544] | 0.741 | 0.528 | 0.579 | 0.319 | 0.213 | 0.905 | 0.617 | **100.0%** | 0.045L | 0 | 98.4 |
| MorphNet-v3 (0-shot Syn, PT) | `zero_shot_net` | 0 | 0.642 [0.621, 0.662] | 0.791 | 0.644 | 0.616 | 0.568 | 0.347 | 0.881 | 0.804 | **100.0%** | 0.031L | 234,070 | 23.9 |
| **MorphNet-v3 (0-shot, ONNX)** | `zero_shot_net` | **0** | 0.642 [0.621, 0.662] | 0.791 | 0.644 | 0.616 | 0.568 | 0.347 | 0.881 | 0.804 | **100.0%** | 0.030L | 234,070 | 11.1 |
| MorphNet-v3 (0-shot + Unlabeled SyN+ Distill) | `zero_shot_net` | 0 | 0.664 [0.643, 0.684] | 0.812 | 0.663 | 0.653 | 0.597 | 0.360 | 0.903 | 0.816 | **100.0%** | 0.027L | 234,070 | 20.6 |
| **MorphAtlas Hybrid Bayesian (0-shot, Ours)** | `hybrid` | **0** | 0.674 [0.654, 0.692] | 0.821 | 0.675 | 0.678 | 0.601 | 0.376 | 0.917 | 0.818 | **100.0%** | 0.030L | 234,070 | 116.7 |
| Annolid 1-Frame Seeded Prop. | `seeded` | 18 | 0.570 [0.552, 0.588] | 0.796 | 0.580 | 0.521 | 0.326 | 0.292 | 0.890 | 0.853 | **100.0%** | 0.031L | 0 | 35.7 |
| Supervised ROI U-Net (Matched 262K, $N$=25) | `supervised` | 25 | 0.538 [0.518, 0.555] | 0.766 | 0.539 | 0.571 | 0.456 | 0.000 | 0.901 | 0.761 | 95.7% | 0.047L | 262,118 | 8.7 |
| **MorphNet-v3 (Atlas+Replay, $N$=25)** | `hybrid` | **25** | 0.684 [0.662, 0.704] | 0.842 | 0.686 | **0.737** | 0.557 | **0.378** | 0.929 | 0.824 | **100.0%** | 0.023L | 234,070 | 27.9 |
| Supervised ROI U-Net (Matched 262K, $N$=200) | `supervised` | 200 | 0.638 [0.615, 0.660] | 0.790 | 0.649 | 0.593 | **0.610** | 0.279 | 0.901 | 0.808 | 96.3% | 0.030L | 262,118 | **8.1** |
| Supervised ROI U-Net (Large 1.49M, $N$=200) | `supervised` | 200 | 0.621 [0.594, 0.645] | 0.799 | 0.631 | 0.588 | 0.493 | 0.279 | 0.906 | 0.840 | 95.7% | 0.032L | 1,492,462 | 12.1 |
| Supervised ROI U-Net (1.49M + Domain Aug, $N$=200) | `supervised` | 200 | 0.627 [0.606, 0.647] | 0.814 | 0.635 | 0.581 | 0.540 | 0.255 | 0.906 | **0.872** | 98.4% | 0.029L | 1,492,462 | 13.3 |
| **MorphNet-v3 (Atlas+Replay, $N$=200)** | `hybrid` | **200** | **0.687** [0.667, 0.705] | **0.851** | **0.688** | 0.732 | 0.585 | 0.359 | **0.937** | 0.824 | **100.0%** | **0.019L** | 234,070 | 20.3 |

#### Table 2 — Paired Statistical Tests ($n = 200$, Reference = Zero-Shot `MorphAtlas Hybrid Bayesian`)

| Comparator vs. `MorphAtlas Hybrid Bayesian (0-shot)` | $\Delta$ Sem-5 mIoU (95% CI) | $p_{\text{Wilcoxon}}$ (Holm) | $p_{\text{McNemar}}$ (Polarity, $n=188$) | Significant ($p < 0.05$) |
| --- | --- | ---: | ---: | :---: |
| Unsupervised PCA/Geodesic (0-shot) | `+0.5628` [+0.5411, +0.5825] | `1.72e-33` | `5.61e-45` | **Yes** |
| ANTs 3D-Atlas SyN+ (Ours, 0-shot) | `+0.1511` [+0.1286, +0.1730] | `1.48e-25` | `1.00e+00` | **Yes** |
| MorphNet-v3 (0-shot, ONNX) | `+0.0316` [+0.0221, +0.0409] | `4.14e-08` | `1.00e+00` | **Yes** |
| MorphNet-v3 (0-shot + Unlabeled SyN+ Distill) | `+0.0097` [+0.0022, +0.0169] | `9.94e-02` | `1.00e+00` | No (ties at 5.7× speed) |
| Annolid 1-Frame Seeded Prop. ($N=18$) | `+0.1039` [+0.0849, +0.1217] | `2.91e-19` | `1.00e+00` | **Yes** |
| Supervised ROI U-Net (Matched 262K, $N=25$) | `+0.1363` [+0.1215, +0.1500] | `5.67e-28` | `7.81e-03` | **Yes** |
| MorphNet-v3 (Atlas+Replay, $N=25$) | `-0.0102` [-0.0220, +0.0006] | `1.97e-01` | `1.00e+00` | No (few-shot refinement) |
| Supervised ROI U-Net (Matched 262K, $N=200$) | `+0.0358` [+0.0180, +0.0521] | **`7.14e-05`** | **`1.56e-02`** | **Yes** |
| Supervised ROI U-Net (Large 1.49M, $N=200$) | `+0.0528` [+0.0356, +0.0701] | **`3.45e-08`** | **`7.81e-03`** | **Yes** |
| Supervised ROI U-Net (1.49M + Domain Aug, $N=200$) | `+0.0466` [+0.0324, +0.0599] | **`6.02e-09`** | `2.50e-01` | **Yes** |
| MorphNet-v3 (Atlas+Replay, $N=200$) | `-0.0128` [-0.0239, -0.0019] | `1.97e-01` | `1.00e+00` | No (few-shot refinement) |

**Key Observations.**
- **Zero-shot decisively surpasses 200-label supervised U-Nets**: Without a single manual label, `MorphAtlas Hybrid Bayesian` (`0.674`, `0.821` Coarse-3, `0.030L` pose p50, `0.000%` folding) statistically beats all three $N=200$ supervised baselines (`0.621–0.638`, all $p_{\text{Holm}} \le 7.14 \times 10^{-5}$), achieving `100.0%` polarity and `0 px` containment leakage.
- **Even standalone zero-shot ONNX beats 200-label U-Nets**: `MorphNet-v3 (0-shot, ONNX)` achieves **`0.642`** Sem-5 (`6.58e-5` FP32 parity) at **`11.1 ms/inst` (~90 FPS CPU, zero PyTorch)** with `0.000%` folding; unlabeled `ANTs SyN+` distillation lifts it to **`0.664`** (`0.027L` pose p50).
- **Low-label small-part collapse**: At $N=25$, `Supervised ROI U-Net (Matched 262K)` suffers complete `ear` collapse (`0.000` Ear IoU), whereas `MorphNet-v3 (N=25)` achieves **`0.378` Ear IoU** (#1 across all 13 main methods).

---

### 5.2 Experiment 2 — Label-Efficiency Scaling Without Viewpoint Forgetting

![Figure 3: Label-Efficiency Scaling Curve (N = 0 to 200)](figures/fig2_label_efficiency.png)
*Figure 3. Label-efficiency scaling across $N \in \{0, 5, 10, 25, 50, 200\}$ labeled instances (symlog x-axis, shaded 95% bootstrap CIs). Proportional-replay `MorphNet-v3` remains strictly above scratch supervised U-Nets across the entire curve.*

#### Table 3 — Label-Efficiency Scaling Across Annotation Budgets ($N$)

| Budget $N$ | `MorphNet-v3` Sem-5 (95% CI) | `MorphNet-v3` Coarse-3 | `Sup U-Net` (262K, Scratch) | `Sup U-Net` (1.49M, Scratch) | Sem-5 Gain vs. Best Scratch | `MorphNet-v3` Folding |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **0** | **0.642** [0.621, 0.662] (`0.664` SyN Distill) | 0.791 | — | — | Zero-shot | **0.000%** |
| **5** | **0.676** [0.653, 0.697] | 0.815 | 0.333 | 0.400 | **+0.276 (+27.6%)** | **0.000%** |
| **10** | **0.668** [0.646, 0.688] | 0.825 | 0.490 | 0.539 | **+0.129 (+12.9%)** | **0.000%** |
| **25** | **0.684** [0.662, 0.704] | 0.842 | 0.538 | 0.552 | **+0.132 (+13.2%)** | **0.000%** |
| **50** | **0.685** [0.666, 0.704] | 0.843 | 0.552 | 0.525 | **+0.133 (+13.3%)** | **0.000%** |
| **200** | **0.687** [0.668, 0.705] | **0.851** | 0.638 | 0.621 | **+0.049 (+4.9%)** | **0.000%** |

Proportional 3D-atlas replay ($N_{\text{replay}} = \max(32, \lfloor 0.40 N \rfloor)$) plus elastic weight anchoring ($\lambda_{\text{anchor}} = 1.0\times 10^{-3}$) eliminates catastrophic viewpoint forgetting: `MorphNet-v3` improves **strictly monotonically in Coarse-3** (`0.791 → 0.815 → 0.825 → 0.842 → 0.843 → 0.851`) and climbs steadily in Sem-5 to **`0.687`** overall (**`0.019L`** 7-keypoint pose p50—sub-2% body-length error) at $N=200$, with the minor `N=5 → 10` Sem-5 fluctuation (`0.676 → 0.668`) well within overlapping 95% CIs, while maintaining **`0.000%` folding** and `100.0%` polarity throughout.

---

### 5.3 Experiment 3 — 7-Shift Out-of-Distribution Generalization & Held-Out Same-Camera Validation

![Figure 4: Out-of-Distribution Generalization Across 7 Unseen Shifts](figures/fig3_ood_generalization.png)
*Figure 4. Left: In-domain top-down daylight (52 instances) vs. 7-shift OOD macro retention (148 instances). Right: Complete 7-shift Sem-5 mIoU heatmap across IR night vision, ventral glass gait, curled grooming, oblique bipedal rearing, wire-bar occlusion, same-strain C57 huddling, and social huddling.*

#### Table 4 — 7-Shift OOD Generalization (Supervised Models Trained on Top-Down Daylight)

| Method | In-Domain (52) | **OOD Macro (148)** | IR Night | Ventral Glass | Curled Grooming | Rearing Oblique | Wire-Bar Occl. | C57 Huddle | Social Huddle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ANTs 3D-Atlas SyN+ (0-shot) | 0.611 | 0.498 | 0.610 | 0.614 | 0.561 | 0.298 | 0.612 | 0.402 | 0.387 |
| MorphNet-v3 (0-shot Syn, PT) | 0.653 | 0.634 | 0.718 | 0.603 | 0.633 | 0.323 | 0.665 | 0.748 | 0.751 |
| **MorphAtlas Hybrid Bayesian (0-shot)** | 0.677 | **0.669** | 0.742 | 0.673 | **0.640** | **0.381** | **0.727** | 0.746 | 0.774 |
| Supervised ROI U-Net (262K, $N=25$) | 0.577 | 0.524 | 0.623 | 0.582 | 0.635 | 0.169 | 0.551 | 0.571 | 0.539 |
| **MorphNet-v3 (Atlas+Replay, $N=25$)** | 0.724 | 0.665 | **0.768** | 0.681 | 0.631 | 0.328 | 0.692 | 0.776 | **0.782** |
| Supervised ROI U-Net (Large 1.49M, $N=200$) | 0.699 | 0.591 | 0.745 | 0.684 | 0.596 | 0.145 | 0.661 | 0.635 | 0.670 |
| Supervised ROI U-Net (1.49M+Aug, $N=200$) | 0.686 | 0.603 | 0.726 | **0.695** | 0.583 | 0.248 | 0.651 | 0.627 | 0.692 |
| **MorphNet-v3 (Atlas+Replay, $N=200$)** | **0.740** | 0.662 | 0.716 | 0.654 | 0.635 | 0.353 | 0.701 | **0.790** | **0.782** |

#### Table 5 — Held-Out Same-Camera Validation (`dataset_v3_bodyparts/val`, 96 Instances from 4 Disjoint Top-Down Clips)

| Method | Labeled $N$ | Sem-5 mIoU (95% CI) | Coarse-3 mIoU | DAVIS $\mathcal{J}\&\mathcal{F}$ | Head | Snout | Ear | Torso | Tail | Polarity ($n=96$) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ANTs 3D-Atlas SyN+ (0-shot) | 0 | 0.584 [0.563, 0.606] | 0.784 | 0.633 | 0.419 | 0.545 | 0.217 | 0.887 | 0.849 | **100.0%** |
| MorphNet-v3 (0-shot, w/ COV Head) | 0 | 0.535 [0.522, 0.548] | 0.698 | 0.580 | 0.259 | 0.611 | 0.141 | 0.770 | 0.894 | **100.0%** |
| **MorphNet-v3 (Atlas+Replay, $N=200$)** | **200** | **0.777** [0.766, 0.789] | 0.910 | 0.825 | **0.697** | 0.739 | **0.562** | **0.970** | 0.918 | **100.0%** |
| Supervised U-Net 262K ($N=200$) | 200 | 0.773 [0.759, 0.785] | **0.918** | 0.825 | 0.691 | 0.727 | 0.526 | 0.967 | **0.954** | **100.0%** |
| Supervised U-Net 1.49M ($N=200$) | 200 | 0.775 [0.762, 0.787] | 0.913 | **0.828** | 0.690 | **0.773** | 0.497 | 0.966 | 0.948 | **100.0%** |
| Supervised U-Net 1.49M+Aug ($N=200$) | 200 | 0.749 [0.731, 0.766] | 0.906 | 0.794 | 0.647 | 0.709 | 0.487 | 0.964 | 0.936 | **100.0%** |

**Closing Both OOD and In-Domain Gaps.**
Two decisive findings emerge from Tables 4 and 5:
1. **Geometric Shift Resilience**: Adding IR/photometric domain augmentation to a `1.49M`-parameter U-Net still drops `8.3%` from in-domain (`0.686`) to OOD (`0.603`) and achieves only `0.248` on `Rearing Oblique`. Zero-shot `MorphAtlas Hybrid Bayesian` achieves **`0.669`** OOD macro (#1 overall) and **`0.381`** on `Rearing Oblique` (`2.6×` higher than `Sup 1.49M` at `0.145`), while `MorphNet-v3 (N=200)` achieves **`0.740`** in-domain and **`0.662`** OOD (`0.790` on C57 Huddle and `0.782` on Social Huddle).
2. **In-Domain Leadership Under Fair Apples-to-Apples Preprocessing**: Fixing thin-tail downsampling erasure, Voronoi foreground completion, and non-contiguous temporal resets lifted *every* method on `dataset_v3_bodyparts/val`—including all three scratch U-Nets (`0.749–0.775`). Under this strictly fair pipeline, `MorphNet-v3 (Atlas+Replay, N=200)` reaches **`0.777` Sem-5** (**#1 overall**, #1 on `head` `0.697`, #1 on `ear` `0.562`, #1 on `torso` `0.970`, `100.0%` polarity), while both zero-shot models achieve **`100.0%` single-frame polarity (`96/96`)**.

---

### 5.4 Experiment 4 — Component Ablations & Accuracy–Speed–Footprint Pareto Frontier

![Figure 5: Component Ablation Study and Pareto Frontier](figures/fig4_ablations_and_pareto.png)
*Figure 5. Left: Controlled component ablations across `ANTs SyN+`, `MorphNet-v3` (trained on identical synthetic 3D atlas samples), and hybrid pooling strategies. Right: Accuracy vs. CPU throughput (log scale) and model footprint (marker area $\propto$ KB) with the Pareto-optimal dashed frontier.*

#### Table 6 — Controlled Component Ablation Study (200 Independent 3D Instances)

| Variant | Sem-5 mIoU | Coarse-3 mIoU | DAVIS $\mathcal{J}\&\mathcal{F}$ | Snout | Ear | Folding % | AUROC | ms/inst |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ANTs 3D-Atlas Rigid Only (no SyN) | 0.470 | 0.699 | 0.473 | 0.213 | 0.182 | — | 0.381 | 72.4 |
| ANTs 3D-Atlas SyN (Mask+SDF only) | 0.517 | 0.729 | 0.522 | 0.322 | 0.204 | 0.000% | 0.666 | 88.2 |
| ANTs SyN (+ Occlusion Bridge) | 0.521 | 0.732 | 0.526 | 0.326 | 0.213 | 0.000% | 0.701 | 89.7 |
| ANTs SyN (+ Bridge + RGB Saliency) | 0.522 | 0.732 | 0.526 | 0.326 | 0.218 | 0.000% | 0.669 | 100.1 |
| **ANTs 3D-Atlas SyN+ (Full, 0-shot)** | **0.523** | **0.741** | **0.528** | 0.319 | 0.213 | **0.000%** | 0.697 | 98.4 |
| MorphNet Ablation: v2 (No Gauss-SVF / Jac / COV) | 0.613 | 0.787 | 0.619 | 0.510 | 0.295 | 1.058% | 0.802 | 23.6 |
| MorphNet-v3 Ablation: Pure Diffeo SVF Only | 0.502 | 0.733 | 0.523 | 0.387 | 0.106 | **0.000%** | 0.840 | 24.2 |
| MorphNet-v3 Ablation: Direct Head Only (no SVF) | 0.591 | 0.805 | 0.593 | 0.402 | 0.268 | — | 0.790 | 20.4 |
| **MorphNet-v3 (Full Dual-Gated, 0-shot)** | **0.642** | 0.791 | **0.644** | 0.568 | 0.347 | **0.000%** | 0.699 | 23.9 |
| **MorphNet-v3 (0-shot + Unlabeled SyN+ Distill)** | **0.664** | **0.812** | **0.663** | 0.597 | 0.360 | **0.000%** | 0.787 | 20.6 |
| Hybrid Ablation: Log-Opinion Pool (0-shot) | 0.642 | 0.787 | 0.644 | 0.588 | 0.333 | 0.000% | 0.806 | 118.1 |
| Hybrid Ablation: Linear Blend (0.55/0.45, 0-shot) | **0.675** | **0.827** | **0.675** | 0.594 | 0.370 | 0.000% | **0.868** | 115.4 |
| **MorphAtlas Hybrid Bayesian MoE (0-shot, Ours)** | 0.674 | 0.821 | **0.675** | **0.601** | **0.376** | **0.000%** | 0.860 | 116.7 |

*Note: Folding % is marked `—` for non-warping variants without a spatial deformation field.*

**Controlled Ablation Findings:**
1. Every `ANTs SyN+` stage improves accuracy monotonically (`0.470 → 0.517 → 0.521 → 0.522 → 0.523`, Coarse-3 `0.699 → 0.741`) with **`0.000%` folding**.
2. On identical synthetic training data, **Dual-Gated `MorphNet-v3` (`0.642`, `0.000%` fold)** strictly beats **Pure Diffeo SVF (`0.502`, `+14.0%`)**, **Direct Head Only (`0.591`, `+5.1%`)**, and **v2 without Gauss-SVF/Jac/COV (`0.613`, `1.058%` fold → `+2.9%` and zero folding)**—confirming genuine synergy between the diffeomorphic 3D-atlas warp and the RGB-aware direct head.
3. **Zero-Veto Linear Opinion Pooling vs. Entropy-Gated Bayesian MoE**: Replacing geometric `Log-Opinion Pool` (`0.642`, `Ear 0.333`, `Tail 0.724`, `AUROC 0.806`) with linear opinion pooling + mixture predictive entropy drives the core leap (`+3.2%–3.3%` Sem-5 and `+0.054–0.062` AUROC). Our ablation transparently shows an informative tradeoff within linear pooling: fixed `0.55/0.45` linear pooling provides a remarkably strong zero-hyperparameter baseline (`0.675` Sem-5, `Tail 0.837`, `AUROC 0.868`), while part-aware entropy-gated Bayesian MoE (`0.674` Sem-5, `AUROC 0.860`) shifts accuracy onto tiny anterior landmarks (**`Snout 0.601` vs. `0.594`**, **`Ear 0.376` vs. `0.370`**, `Head 0.678` vs. `0.677`).

---

### 5.5 Experiment 5 — Uncertainty-Guided Active QC & Temporal Stability

![Figure 6: Uncertainty-Guided Selective Prediction and Temporal Stability](figures/fig6_uncertainty_and_temporal.png)
*Figure 6. Left: Risk–coverage selective prediction curves showing accepted Sem-5 mIoU when routing the top 10%–40% most uncertain instances to human QC (with Failure-Detection AUROC in legend). Right: Frame-to-frame part-proportion stability ($1 - \mathrm{TV}$ distance) paired with diffeomorphic folding rates (`no warp` for direct pixel classifiers).*

#### Table 7 — Active-QC Uncertainty Calibration & Video Temporal Stability

| Method | Mean Unc. | Fail-Det. AUROC | mIoU @ 100% | mIoU @ 90% | mIoU @ 80% | Folding % | Temp. Stability | Head Jitter ($L$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ANTs 3D-Atlas SyN+ (0-shot) | 0.087 | 0.697 | 0.523 | 0.533 | 0.546 | **0.000%** | 0.949 | 0.028 |
| MorphNet-v3 (0-shot, ONNX) | 0.109 | 0.699 | 0.642 | 0.659 | 0.667 | **0.000%** | 0.976 | **0.017** |
| MorphNet-v3 (0-shot + SyN Distill) | 0.084 | 0.787 | 0.664 | 0.682 | 0.702 | **0.000%** | 0.980 | 0.018 |
| **MorphAtlas Hybrid Bayesian (0-shot)** | 0.110 | **0.860** | 0.674 | 0.698 | 0.714 | **0.000%** | 0.972 | 0.020 |
| MorphNet-v3 (Atlas+Replay, $N=25$) | 0.068 | 0.722 | 0.684 | **0.711** | 0.720 | **0.000%** | 0.982 | 0.018 |
| **MorphNet-v3 (Atlas+Replay, $N=200$)** | 0.060 | 0.778 | **0.687** | 0.710 | **0.726** | **0.000%** | 0.982 | 0.018 |
| Supervised U-Net (262K, $N=200$) | 0.130 | 0.840 | 0.638 | 0.690 | 0.698 | — | 0.986 | 0.019 |
| Supervised U-Net (1.49M, $N=200$) | 0.085 | 0.811 | 0.621 | 0.674 | 0.673 | — | 0.986 | 0.023 |
| Supervised U-Net (1.49M+Aug, $N=200$) | 0.109 | 0.679 | 0.627 | 0.670 | 0.671 | — | **0.987** | 0.019 |

Across all main methods, zero-shot **`MorphAtlas Hybrid Bayesian`** leads Active-QC failure-detection AUROC (**`0.860`**, ahead of all supervised U-Nets `0.679–0.840`). Routing just the top 20% highest-uncertainty frames to human QC raises zero-shot Hybrid accuracy from `0.674` to **`0.714`**, zero-shot distilled `MorphNet-v3` from `0.664` to **`0.702`**, and `MorphNet-v3 (N=200)` to **`0.726`**, with `0.000%` folding and tight temporal stability (`0.972–0.982`, head jitter `0.017–0.020 L/frame`).

---

### 5.6 Experiment 6 — Qualitative Visual Comparison Across Six Challenging Regimes

![Figure 7: Qualitative 6-Scenario Visual Comparison Grid](figures/fig5_qualitative_panel.png)
*Figure 7. Qualitative 5-part segmentation across six diverse test regimes (`Arena Top`, `Curled`, `Rearing`, `IR Night`, `Wire-Bar`, `Ventral`). Column 4 visualizes the smooth, fold-free `ANTs SyN+` diffeomorphic grid colored by $\det J_\phi$.*

Inspecting Figure 7 highlights the physical gains of MorphAtlas:
- **Rearing Oblique (Row 3)**: `Sup 1.49M+Aug (N=200)` (Col 7) wraps an orange `ear` halo around the entire bottom rump and back. Zero-shot `ANTs SyN+` (Col 3) and zero-shot `Hybrid Bayes` (Col 6) cleanly localize the elevated head, snout, ear, and upright torso with **zero phantom tail**.
- **Wire-Bar Occlusion (Row 5)**: `ANTs SyN+`'s occlusion bridge smoothly spans vertical cage bars (Col 4) while enforcing strict zero-leakage clamping inside the visible Cutie mask segments; `Hybrid Bayes` (Col 6) eliminates the posterior tail artifact visible in standalone zero-shot `MorphNet-v3` (Col 5).
- **Ventral & IR Night (Rows 4 & 6)**: Both zero-shot `Hybrid Bayes` and `MorphNet-v3 (N=200)` cleanly delineate bilateral ears, anterior snout, head, torso, and tapering tail under inverted ventral views and monochrome IR lighting.

---

### 5.7 Experiment 7 — External Real-Laboratory Validation on Caltech MARS ($N = 400$ Mice)

To directly test whether MorphAtlas's zero-shot and proportional-replay advantages hold on unseen real-world neuroscience video—without synthetic rendering or same-lab training data—we evaluate all 13 models on the 400-instance Caltech MARS benchmark [22] (Table 8, Figures 8–9) in strictly single-frame i.i.d. mode with zero Caltech MARS training labels.

![Figure 8: Independent Real-Laboratory External Validation on Caltech MARS (400 Mice)](figures/fig7_caltech_mars_benchmark.png)
*Figure 8. Independent real-laboratory external validation on 400 human-annotated Caltech MARS mice [22]: (A) overall 7-keypoint PCK@0.20$L$ (95% Bootstrap CI) and median pose error; (B) per-regime heatmap across Standard, Close Social, Head Implant, and Curled/Compact; (C) real-lab Active-QC selective prediction; and (D) strain/coat generalization across Black C57BL/6 vs. White BALB/c mice on monochrome bedding.*

![Figure 9: Qualitative Real-Laboratory Predictions Across Four Caltech MARS Regimes](figures/fig8_caltech_mars_qualitative.png)
*Figure 9. Qualitative real-laboratory predictions across all 4 Caltech MARS regimes comparing zero-shot `ANTs SyN+`, pure CPU ONNX `MorphNet-v3`, zero-shot `Hybrid Bayesian`, cross-lab `Sup 1.49M+Aug (N=200)`, and cross-lab `MorphNet-v3 (N=25)` against 5-worker human 7-keypoint annotations (yellow dots; predicted keypoints as cyan/magenta crosses).*

#### Table 8 — External Real-Laboratory Validation on Caltech MARS Top-View ($N = 400$ Real Mice, Single-Frame i.i.d.)

| Method | PCK@0.20$L$ (95% CI) | PCK@0.10$L$ | Pose p50 (`L` / `px`) | Pol. | Chir. | Fold % | AUROC | Std. | Soc. | Impl. | Curl. | CPU ms (FPS) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unsupervised PCA/Geodesic (0-shot) | 5.4% [3.8, 7.0] | 2.6% | 0.617L (109.5) | 13.5% | 12.5% | — | — | 4.6% | 4.7% | 6.9% | 5.4% | 26.1 (38.3) |
| ANTs 3D-Atlas SyN+ (Ours, 0-shot) | 66.2% [62.9, 69.5] | 42.2% | 0.125L (23.0) | 86.0% | **86.8%** | 0.140% | 0.780 | 76.6% | 67.7% | 70.9% | 49.7% | 69.1 (14.5) |
| **MorphNet-v3 (0-shot, ONNX)** | 71.8% [68.3, 75.1] | 49.7% | 0.103L (19.1) | **88.5%** | 83.0% | **0.000%** | 0.847 | 89.3% | 72.7% | 78.1% | 46.9% | **11.9 (83.7)** |
| MorphNet-v3 (0-shot + SyN+ Distill) | 69.1% [65.4, 72.8] | 47.0% | 0.110L (19.8) | 84.8% | 81.2% | **0.000%** | 0.818 | 86.4% | 69.6% | 72.9% | 47.4% | 40.8 (24.5) |
| **MorphAtlas Hybrid Bayesian (0-shot)** | 72.5% [69.0, 75.9] | 52.1% | 0.102L (18.5) | 87.5% | 84.5% | 0.140% | 0.853 | 88.0% | 75.1% | 78.0% | 48.7% | 82.7 (12.1) |
| **MorphAtlas Hybrid Linear (0.55/0.45, 0-shot)** | 73.0% [69.5, 76.5] | 52.3% | 0.101L (18.4) | 87.8% | 85.5% | 0.140% | **0.859** | 88.0% | 75.3% | 78.6% | **50.1%** | 80.4 (12.4) |
| **MorphNet-v3 (X-Lab `mouse083`, $N=25$)** | **73.6%** [70.1, 77.0] | **54.5%** | **0.090L** (17.4) | 88.0% | 85.8% | **0.000%** | 0.825 | **91.3%** | **76.0%** | **79.9%** | 47.4% | 41.1 (24.3) |
| MorphNet-v3 (X-Lab `mouse083`, $N=200$) | 72.5% [68.9, 75.8] | 53.6% | 0.094L (17.0) | 87.5% | 84.5% | **0.000%** | 0.804 | 88.9% | 73.4% | 78.6% | 49.0% | 41.5 (24.1) |
| Supervised U-Net 262K (X-Lab, $N=200$) | 32.5% [29.3, 35.9] | 17.5% | 0.344L (52.8) | 51.7% | 57.5% | — | 0.545 | 36.6% | 35.4% | 32.6% | 25.4% | 44.3 (22.6) |
| Supervised U-Net 1.49M (X-Lab, $N=200$) | 22.2% [18.9, 25.6] | 10.6% | 0.633L (86.9) | 39.2% | 39.2% | — | 0.463 | 25.4% | 23.0% | 24.6% | 15.9% | 48.4 (20.7) |
| Supervised U-Net 1.49M+Aug (X-Lab, $N=200$) | 38.5% [34.9, 42.1] | 22.6% | 0.348L (46.2) | 53.8% | 57.2% | — | 0.546 | 50.0% | 38.4% | 39.4% | 26.1% | 48.1 (20.8) |
| MorphNet-v3 Ablation: Direct Only (no SVF) | 69.8% [65.9, 73.3] | 48.7% | 0.106L (19.3) | 84.8% | 81.0% | — | 0.774 | 84.6% | 70.9% | 74.4% | 49.1% | 41.1 (24.4) |
| MorphNet-v2 Ablation (No Gauss/Jac/COV) | 65.1% [61.3, 68.8] | 46.9% | 0.114L (20.8) | 81.8% | 74.2% | 3.843% | 0.785 | 80.1% | 67.4% | 65.4% | 47.3% | 40.6 (24.6) |

*Note: All 13 methods achieved `0 px` containment leakage across all 400 real Caltech MARS mice; cross-lab (`X-Lab`) checkpoints were trained solely on `mouse083` (`dataset_v3_bodyparts`) with zero Caltech MARS images.*

**Key Real-Laboratory Findings:**
- **Catastrophic Cross-Lab Collapse of Supervised U-Nets vs. Zero-Shot MorphAtlas**: Although all three $N=200$ scratch supervised ROI U-Nets achieved `0.749–0.775` Sem-5 on same-camera `mouse083` validation (Table 5), transferring them to unseen real monochrome Caltech MARS footage causes severe collapse (`Sup 1.49M`: **`22.2%`** PCK@0.20$L$, `0.633L` / `86.9 px` p50, **`39.2%`** polarity, `0.463` AUROC; `Sup 262K`: **`32.5%`**; `Sup 1.49M+Aug`: **`38.5%`**, `53.8%` polarity, `0.546` AUROC). Conversely, with **zero real labels from any lab**, pure CPU ONNX `MorphNet-v3` runs at **`11.9 ms/inst` (`83.7 FPS`)** with **`0.000%` folding** and reaches **`71.8%`** PCK@0.20$L$ (**`89.3%`** on *Standard Separated*, `0.103L` / `19.1 px` p50, **`88.5%`** #1 overall polarity, `0.847` AUROC). Dual-branch fusion lifts *Close Social* (`72.7% → 75.3%`) and *Curled/Compact* (`46.9% → 50.1%`), reaching **`72.5%`** (`Hybrid Bayesian`, `0.853` AUROC) and **`73.0%`** (`Hybrid Linear`, `0.101L` / `18.4 px`, **`0.859`** #1 Active-QC AUROC)—outperforming all three $N=200$ cross-lab U-Nets by **`+34.5%` to `+50.8%` PCK@0.20$L$** (paired Wilcoxon Holm $p \le 1.80 \times 10^{-36}$; exact McNemar polarity $p \le 2.60 \times 10^{-27}$).
- **Real-Lab Confirmation of Ablations, Cross-Lab Replay & Active QC**:
  1. *MorphNet-v3 regularization is decisive on real silhouettes*: Removing Gaussian SVF, Jacobian barrier, and Anti-Symmetric COV (`MorphNet-v2` ablation) causes neural folding to spike to **`3.843%`** (vs. **`0.000%`** across all 400 real mice for every `MorphNet-v3` variant) while significantly degrading PCK@0.20$L$ (`-7.93%`, Wilcoxon Holm $p = 7.71 \times 10^{-7}$), polarity (`87.8% → 81.8%`, McNemar $p = 7.17 \times 10^{-4}$), and *Head Implant* robustness (`78.6% → 65.4%`).
  2. *Proportional 3D-atlas replay transfers cleanly across labs*: Fine-tuning `MorphNet-v3` on `mouse083` ($N=25$) reaches the highest overall Caltech MARS accuracy (**`73.6%`** PCK@0.20$L$, **`0.090L`** p50, **`91.3%`** on *Standard*, **`0.000%`** folding) without overfitting to `mouse083`.
  3. *Real-lab Active-QC calibration*: Routing the top 20% highest-entropy instances to human review raises auto-accepted PCK@0.20$L$ from `73.0% → 82.6%` (`Hybrid Linear`, `0.088L` p50) and `71.8% → 82.5%` (`MorphNet-v3 ONNX`, `0.089L` p50), whereas cross-lab U-Net entropy fails (`38.5% → 43.1%`, `AUROC 0.546`).
- **Honest Real-Lab Diagnostics**: (i) ragged real SAM 2.1 mask boundaries induce small local folding (`0.140%`) in `ANTs SyN+`, whereas `MorphNet-v3` maintains strict **`0.000%`** folding; (ii) all methods score higher on Black C57BL/6 residents (`80.0%–83.0%`) than White BALB/c intruders (`63.5%–65.6%`) because white fur blends into bright speckled bedding and exhibits more compact defensive postures; and (iii) tailless single-frame *Curled / Compact* silhouettes (`<115 px` body length) remain the hardest regime (`46.9%–50.1%`), underscoring the value of temporal propagation in continuous video runs.

---

## 6. Discussion, Limitations & Practical Lab Deployment Guide

**Why Does 3D-Atlas Diffeomorphic Alignment Beat Supervised U-Nets Across Both Shift and Fixed-Rig Regimes?**
By constraining inference onto the physically realizable manifold of articulated 3D murine postures, fold-free spatial warps ($\det J_\phi > 0$), anti-symmetric orientation verification, and thin-structure-preserving geometry, MorphAtlas avoids rig-specific shortcuts while retaining sufficient capacity (`234K` params) to match and exceed `1.49M`-parameter scratch U-Nets even on fixed-camera in-domain validation when adapted with proportional 3D-atlas replay (`0.777` vs. `0.749–0.775`).

**Limitations & Future Directions.**
1. **Monocular Rearing & Compact Single-Frame Occlusion**: Extreme $>50\%$ vertical self-occlusion during `Rearing Oblique` (`0.381` peak vs. `0.145–0.248` for 200-label U-Nets) and tailless single-frame *Curled/Compact* real mice (`46.9%–50.1%` PCK@0.20$L$ on Caltech MARS) represent inherent monocular depth/ambiguity ceilings where temporal tracking and multi-camera 3D triangulation [4] directly help.
2. **Dense Real-Video Pixel Part Polygons & Bright-Coat Contrast**: While Section 5.7 validates external cross-lab transfer against 5-worker human 7-keypoint annotations on 400 real Caltech MARS mice, dense hand-labeled pixel-level body-part polygons across multi-view real rigs remain valuable future community data, and improving local contrast normalization for white mice on bright speckled bedding (currently `63.5%–65.6%` vs. `80.0%–83.0%` on C57BL/6) plus boundary-smooth regularization to remove `ANTs SyN+`'s `0.140%` real-mask folding are clear next steps.
3. **Single Training Seed & Static Rig-View Tag**: All neural models were trained with one deterministic seed (`seed=42`) while instance-level uncertainty is quantified via 2,000-resample Bootstrap CIs and paired tests ($n=200$ 3D, $n=400$ MARS); reporting multi-seed training variance and replacing the static rig-view tag with a learned viewpoint classifier are direct future extensions.
4. **Species Generality**: Extending `mouse_3d_atlas.py` to rats, larval zebrafish, or flies requires only swapping parametric 3D anatomical proportions without altering `ANTs SyN+`, `MorphNet-v3`, or posterior fusion.

> [!TIP]
> **Evidence-Based Deployment Guide for Neuroscience Labs**
> | Lab Scenario | Recommended Mode | Verified Performance |
> | --- | --- | --- |
> | **Zero-shot, peak OOD accuracy & Active QC** | `atlas_hybrid` (`MorphAtlas Hybrid Bayesian MoE`; or `0.55/0.45` linear blend for zero fusion hyperparameters) | **`0.674`** Sem-5 (`0.669` OOD), `0.821` Coarse-3, **`AUROC 0.860`** 3D / `0.853` MARS (`72.5%` MARS); linear blend: `0.675` / **`73.0%`** MARS / **`AUROC 0.868` (3D) & `0.859` (MARS)** (`82.6% @ 80%`) |
> | **Zero-shot real-time CPU batch processing (~84–90 FPS, zero PyTorch)** | `morph_net` (`1.74 MB` FP32 `.onnx` via ONNX Runtime, optional SyN Distill) | **`0.642–0.664`** Sem-5, **`71.8%`** MARS (`89.3%` Std), **`0.000%` folding** (3D & real mice), **`11.1–11.9 ms/inst`** |
> | **Zero model weights / strict physics-only interpretability** | `atlas_3d_syn` (`ANTs SyN+`) | `0.523` Sem-5 (`0.584` val), `66.2%` MARS (**`86.8%`** chirality), 0 params |
> | **Small annotation budget ($N = 5\text{–}25$ labeled frames)** | `MorphNet-v3` with Proportional 3D-Atlas Replay | **`0.668–0.684`** Sem-5 (`+13–28%` over scratch U-Nets), **`73.6%`** #1 cross-lab MARS ($N=25$, `0.090L`), `0.000%` fold |
> | **Large dataset ($N \ge 200$, both fixed-rig & cross-rig robustness)** | `MorphNet-v3` with Proportional 3D-Atlas Replay | **`0.777`** in-domain val (#1 overall) + **`0.687`** 9-scenario (`0.662` OOD, **`0.019L`** pose p50) + **`72.5%`** cross-lab MARS |

---

## 7. Reproducibility & Code Availability

All code, GUI studio tooling (`3D Mouse Body-Part Studio`), CLI commands, unit tests, and benchmark runners are integrated into Annolid:
- Core algorithms: [mouse_3d_atlas.py](../../annolid/segmentation/mouse_3d_atlas.py), [ants_registration.py](../../annolid/segmentation/ants_registration.py), [mouse_part_network.py](../../annolid/segmentation/mouse_part_network.py), [mouse_part_network_training.py](../../annolid/segmentation/mouse_part_network_training.py), [body_part_benchmark.py](../../annolid/segmentation/body_part_benchmark.py)
- One-command reproduction:
  ```bash
  annolid-run benchmark-body-parts \
    --threejs-dir output/two_mice_body_part_eval \
    --train-dataset-dir output/sim2real_mouse083_pose/dataset_v3_bodyparts \
    --device cpu --seed 42 -o output/mouse_3d_body_part_paper_benchmark
  ```
- Manuscript & benchmark artifacts: [`benchmark_results.json`](benchmark_results.json), [`caltech_mars_benchmark_results.json`](caltech_mars_benchmark_results.json), [`morphatlas.tex`](morphatlas.tex), [`references.bib`](references.bib), and compiled 13-page PDF [`morphatlas.pdf`](morphatlas.pdf).

---

## References

1. Mathis, A., Mamidanna, P., Cury, K. M., Abe, T., Murthy, V. N., Mathis, M. W., & Bethge, M. (2018). DeepLabCut: markerless pose estimation of user-defined body parts with deep learning. *Nature Neuroscience*, 21(9), 1281–1289.
2. Pereira, T. D., Tabris, N., Matsliah, A., et al. (2022). SLEAP: A deep learning system for multi-animal pose tracking. *Nature Methods*, 19(4), 486–495.
3. Ye, S., Filippova, A., Lauer, J., Schneider, S., Vidal, M., Qiu, T., Mathis, A., & Mathis, M. W. (2024). SuperAnimal pretrained pose estimation models for behavioral analysis. *Nature Communications*, 15, 5165.
4. Dunn, T. W., Marshall, J. D., Severson, K. S., et al. (2021). Geometric deep learning enables 3D kinematic profiling across species and environments. *Nature Methods*, 18(5), 564–573.
5. Bolaños, L. A., Xiao, D., Ford, N. L., LeDue, J. M., Gupta, P. K., Doebeli, C., Hu, H., Rhodin, H., & Murphy, T. H. (2021). A three-dimensional virtual mouse generates synthetic training data for behavioral analysis. *Nature Methods*, 18(4), 378–381.
6. Zuffi, S., Kanazawa, A., Jacobs, D. W., & Black, M. J. (2017). 3D Menagerie: Modeling the 3D Shape and Pose of Animals. *Proc. IEEE CVPR*, 5524–5532.
7. Cheng, H. K., Oh, S. W., Price, B., Lee, J.-Y., & Schwing, A. G. (2024). Putting the Object Back into Video Object Segmentation. *Proc. IEEE/CVF CVPR*, 3151–3161 (Cutie).
8. Ravi, N., Gabeur, V., Hu, Y.-T., et al. (2025). SAM 2: Segment Anything in Images and Videos. *ICLR 2025*.
9. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. *MICCAI*, 234–241.
10. Avants, B. B., Epstein, C. L., Grossman, M., & Gee, J. C. (2008). Symmetric diffeomorphic image registration with cross-correlation: evaluating automated labeling of elderly and neurodegenerative brain. *Medical Image Analysis*, 12(1), 26–41.
11. Balakrishnan, G., Zhao, A., Sabuncu, M. R., Guttag, J., & Dalca, A. V. (2019). VoxelMorph: A Learning Framework for Deformable Medical Image Registration. *IEEE Trans. Medical Imaging*, 38(8), 1788–1800.
12. Dalca, A. V., Balakrishnan, G., Guttag, J., & Sabuncu, M. R. (2019). Unsupervised Learning of Probabilistic Diffeomorphic Registration for Images and Surfaces. *Medical Image Analysis*, 57, 226–236.
13. Sun, J. J., Karigo, T., Chakraborty, D., et al. (2021). The Multi-Agent Behavior Dataset: Mouse Dyadic Social Interactions. *NeurIPS 2021 Track on Datasets and Benchmarks* (CalMS21).
14. Ashburner, J. (2007). A fast diffeomorphic image registration algorithm. *NeuroImage*, 38(1), 95–113.
15. Chen, L.-C., Papandreou, G., Kokkinos, I., Murphy, K., & Yuille, A. L. (2018). DeepLab: Semantic Image Segmentation with Deep Convolutional Nets, Atrous Convolution, and Fully Connected CRFs. *IEEE TPAMI*, 40(4), 834–848.
16. Salehi, S. S. M., Erdogmus, D., & Gholipour, A. (2017). Tversky Loss Function for Image Segmentation Using 3D Fully Convolutional Deep Networks. *MLMI / MICCAI*, 379–387.
17. Kirkpatrick, J., Pascanu, R., Rabinowitz, N., et al. (2017). Overcoming catastrophic forgetting in neural networks. *PNAS*, 114(13), 3521–3526.
18. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *ICML*, 1321–1330.
19. Genest, C., & Zidek, J. V. (1986). Combining Probability Distributions: A Critique and an Annotated Bibliography. *Statistical Science*, 1(1), 114–135.
20. Pont-Tuset, J., Perazzi, F., Caelles, S., Arbeláez, P., Sorkine-Hornung, A., & Van Gool, L. (2017). The 2017 DAVIS Challenge on Video Object Segmentation. *arXiv:1704.00675*.
21. Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
22. Segalin, C., Williams, J., Karigo, T., Hui, M., Zelikowsky, M., Sun, J. J., Perona, P., Anderson, D. J., & Kennedy, A. (2021). The Mouse Action Recognition System (MARS) software pipeline for automated analysis of social behaviors in mice. *eLife*, 10, e63720. doi:10.7554/eLife.63720.
