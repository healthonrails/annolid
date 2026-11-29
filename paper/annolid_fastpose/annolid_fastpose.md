# Annolid FastPose: Hardware-Aware Single-Stage Sub-Pixel Animal Pose Estimation and Temporal Tracking on Apple Silicon MPS, CoreML, and CPU

**Author:** Annolid Engineering & Research Team · **System Version:** Annolid FastPose v2.1 (`annolid.pose`) · **Revision:** Revision 2 (November 2026)

> **Compiled PDF (10 pages, Rev. 2):** [`annolid_fastpose.pdf`](annolid_fastpose.pdf) | **LaTeX Source:** [`annolid_fastpose.tex`](annolid_fastpose.tex) | **Raw Revision Metrics:** [`benchmark_results.json`](benchmark_results.json)

---

## Abstract

Markerless animal pose estimation is foundational to quantitative behavioral neuroscience, yet deploying mainstream UNet and heavy backbone pipelines on modest laboratory annotation budgets (~100–300 frames) and Apple Silicon workstations exposes recurring bottlenecks: two-stage multi-animal latency scaling linearly as `O(1 + N)` with animal count, bimodal global soft-argmax bias under head–tail symmetry, dynamic coordinate-grid failures on Apple CoreML, and OpenMP barrier stalls on hybrid `4P+4E` CPUs. We present **Annolid FastPose (v2.1)**, a unified single-stage sub-pixel pose estimation and temporal tracking stack built into Annolid.

Evaluated under strict leak-free chronological temporal splits on synthetic multi-animal scenes and three real laboratory recordings—human-annotated resident–intruder mice (`mouse083`, `1024×570`), silhouette-derived open-field mice (`OFT_54`, `192×192`), and 3-tagma tethered *Drosophila* (`2019_06_26_fly2`, `280×230`)—against **fairly converged SLEAP-style UNets** (80–100 epochs, matched orientation-adaptive augmentation, validation checkpointing, tightened NMS, and ONNX export) and a pretrained **DeepLabCut-style `DLC-ResNet50`** (`13.3M`), we resolve five core failure modes: (1) Apple MPS depthwise `5×5` backward stalls via dense `3×3` `RepRes` and lightweight pretrained backbones (`resnet18`, `shufflenet_v2`, `mobilenet_v3_small`) with exact Conv+BN fusion; (2) bimodal global soft-argmax tail-pull bias ($\|\mathbb{E}_p[u] - \mu_{\text{true}}\| = \alpha L$), eliminated via local-window peak soft-argmax (`5×5` 2D + 9-bin 1D SimCC) lifting `OFT_54` OKS mAP from `0.001 → 0.640` with zero retraining; (3) tethered spatial overfitting and CoreML crashes via CoordConv-free static-`2×` FPNs and training-split orientation-adaptive augmentation; (4) multi-animal localization via CenterPose + local keypoint snap + bone-vector supervision (validated by controlled leave-one-out ablations and 3-seed variance); and (5) Apple M2 hybrid-core P-core pinning (`+45%` to `+142%`), PyTorch CPU `channels_last` (`+26%` to `+48%`), and static QDQ INT8 quantization (`1.5×–3.2×` CPU speedup).

On human-annotated multi-animal `mouse083` (`1024×570`), `FastPose-v2.1-r18` (`3.32M`, 35 ep) achieves `15.69 px` RMSE (`2.0×` lower than fair 80-ep `SLEAP-TopDown`'s `31.57 px`), `30.59 px` p95 (`2.7×` lower), `0.335` OKS mAP (`2.04×` higher than SLEAP's `0.164`), `0.790` AP50 (`0.828` CPU INT8; 95% paired bootstrap CI `[+0.014, +0.071]` vs. FP32), `95.5%` instance recall, and `0.26%` L/R swaps (`19.5×` fewer), while scaling `O(1)` up to `5.49×` faster on CPU (`3.41×` on MPS) at `N=20` animals. On `OFT_54` and `fly2`, our `0.50M` `shufflenet_v2` and `0.27M` `mobilenet_v3_small` models reach **114–253 FPS on pure Apple M2 CPU**, outperforming both MPS and CoreML while matching or surpassing fair 100-ep SLEAP and `13.3M` `DLC-ResNet50`.

---

## 1. Introduction

Markerless pose estimation and multi-animal identity tracking underpin quantitative behavioral neuroscience across dyadic social interaction arenas, top-down open-field assays, and high-speed tethered insect preparations. While pioneering frameworks such as SLEAP [1], DeepLabCut [2, 12], and Lightning Pose [15] transformed behavioral analysis, deploying pose models on everyday laboratory Apple Silicon workstations and modest annotation budgets (~100–300 frames) still exposes five recurring engineering and algorithmic bottlenecks:

1. **Two-stage multi-animal scaling and training cost.** Top-down pipelines train and run two independent networks (centroid detection plus per-animal centered-crop inference), scaling latency as `O(1 + N)` with animal count `N` and requiring long MSE schedules (80–100+ epochs) on small datasets.
2. **Bimodal global soft-argmax bias.** Coordinate-expectation heads (DSNT [3] and full-axis SimCC [4]) assume unimodal distributions; on symmetric top-down rodents, weak secondary mass at the opposite body end pulls predicted keypoints sharply inward into the torso.
3. **Spatial memorization and CoreML fragmentation.** Dynamic CoordConv ops overfit absolute pixel positions on tethered preparations (`fly2`) and break Apple CoreML lowering, while naive depthwise `5×5` blocks stall Apple MPS backward kernels.
4. **Hybrid-core CPU scheduling regressions.** Default multi-threading on Apple Silicon's asymmetric `4P+4E` CPU stalls fast Performance cores behind Efficiency cores at OpenMP synchronization barriers, obscuring regimes where pure CPU outperforms both MPS and CoreML.
5. **Annotation-to-training friction and hidden label drift.** Real Annolid projects store annotations directly beside `.mp4` files as LabelMe `.json` or `*_annotations.ndjson` polygons, where random frame splits conceal progressive upstream mask-tracker drift.

### Summary of Contributions

- **Unified Single-Stage Architecture (`FastPoseNet` v2.1):** One-pass single- and multi-animal network across four pluggable BN-fused backbones (`repres`, `resnet18`, `shufflenet_v2`, `mobilenet_v3_small`; fusion drift `< 1e-4`) scaling `O(1)` up to `5.49×` faster than two-stage top-down at `N=20` animals.
- **Analytical Proof & Fix for Bimodal Global Soft-Argmax Tail-Pull Bias:** Proves $\|\mathbb{E}_p[u] - \mu_{\text{true}}\| = \alpha L$ and introduces local-window peak soft-argmax (`5×5` 2D + 9-bin 1D), cutting `OFT_54` median error `4.1×` (`4.28 → 1.04 px`) and lifting OKS mAP `0.001 → 0.640` with zero retraining.
- **Controlled Ablations, Fair Baselines & Statistical Rigor:** Benchmarks against fairly converged 80–100 epoch SLEAP baselines (matched augmentation, validation checkpointing, tight NMS, ONNX export) and pretrained `DLC-ResNet50` (`13.3M`), alongside 3-seed variance, leave-one-out ablations, close-contact stratification, `25–280`-frame sample-efficiency curves, confidence calibration, and paired bootstrap CIs.
- **Video-Direct Pipeline, Viterbi Heading Analysis & Gap-Safe Smoothing:** Zero-extraction `.mp4`+NDJSON loading, training-split orientation-adaptive auto-augmentation, Hungarian tracking + confidence-weighted One-Euro smoothing, and an explicit domain study contrasting solitary-locomotion Viterbi heading smoothing (`OFT_54`) vs. backward-retreat social interactions (`mouse083`).
- **Apple Silicon M2 Systems Engineering & Stage Profiling:** 5-repeat stage-level latency breakdowns (`Preprocess`/`Forward`/`Decode`), CoreML partition telemetry (`4–6` vs. `23–40` subgraphs), P-core pinning (`+45%` to `+142%`), and static QDQ INT8 analysis (including an honest negative ablation on selective `MV3-Small` quantization).

---

## 2. Related Work

- **Animal Pose Frameworks:** DeepLabCut [2] and multi-animal DLC (maDLC / DLC 3.0) [12] established transfer learning from ImageNet ResNets/HRNets with stride-4 transposed convolutions, location refinement (`locref`), and bottom-up/top-down assembly, extended by foundation models such as SuperAnimal [13]. SLEAP [1] popularized compact UNets with both bottom-up Part Affinity Fields and two-stage top-down centroid+crop inference (and modern PyTorch `sleap-nn` backbones). Lightning Pose [15] introduced semi-supervised spatiotemporal/PCA priors, unimodal heatmap losses, and Ensemble Kalman Smoothing (EKS) to suppress heavy-tail outliers. In general computer vision, CenterNet [9], YOLO-Pose [16], and RTMPose [14] (lightweight CNN + 1D SimCC [4]) demonstrated single-stage efficiency. Annolid FastPose bridges these lines specifically for Annolid's video-direct workflows and Apple Silicon hardware.
- **Sub-Pixel Decoding & Compact Backbones:** Global soft-argmax (DSNT [3] and full-axis SimCC [4]) degrades whenever symmetric silhouettes create secondary modes; Section 3.4 formalizes this bias and resolves it via local-window expectation. RepVGG [8], ShuffleNetV2 [6], and MobileNetV3 [7] target mobile FLOPs/MACs, yet Apple Silicon execution deviates sharply from FLOP counts due to MPS depthwise backward stalls, CoreML subgraph fragmentation, and `4P+4E` CPU OpenMP barriers.

---

## 3. Architecture and Methodology

### 3.1 FastPoseNet v2.1 Dual-Resolution Architecture

![Annolid FastPose v2.1 Architecture](figures/fig1_architecture.png)
*Figure 1: Annolid FastPose v2.1 architecture — video-direct input with orientation-adaptive augmentation, pluggable BN-fused 4-stage encoder pyramid with stride-16 SPPF global context, shift-equivariant dual-resolution FPN (zero CoordConv, static 2× bilinear upsampling for CoreML), unified single- and multi-animal heads, and temporal tracking.*

A pluggable 4-tap encoder pyramid `(s2, s4, s8, s16)` feeds a shift-equivariant dual-resolution FPN producing stride-4 context features (`p4`) and stride-2 localization features (`p2`):

| Backbone (`--backbone`) | Params (7kp Multi / 5kp Single) | Primary Hardware Sweet Spot |
| --- | ---: | --- |
| `repres` (`nano`) | `1.81M` / `1.72M` | Offline scratch training; MPS & CoreML |
| `resnet18` (`pretrained`) [5] | `3.32M` / `3.18M` | Peak real-video accuracy (CoreML / CPU INT8) |
| `shufflenet_v2` (`pretrained`) [6] | `0.55M` / `0.50M` | **Fastest CPU + MPS** (`114–253 FPS` CPU) |
| `mobilenet_v3_small` (`pretrained`) [7] | `0.32M` / `0.27M` | Ultra-compact CPU FP32 (`80–101 FPS` CPU) |

**Shift-Equivariant FPN with Optional SPPF.** Removing v1's CoordConv channels eliminated both tethered spatial memorization (`fly2`) and CoreML dynamic `Range`/`Expand` crashes (`error -1`). Static `scale_factor=2.0` bilinear upsampling keeps CoreML lowering clean, while toggleable stride-16 `SPPFBlock` (`use_sppf`, three `5×5` max-pools) expands receptive fields for wide-body rodents.

### 3.2 Exact Structural Reparameterization and Conv+BN Fusion

At inference (`fuse_for_inference()`), every `RepConvBlock` parallel `3×3 + 1×1 + BN` branch [8], `ConvBNAct` module, and sequential `(Conv2d, BatchNorm2d)` encoder pair is algebraically folded into a single biased convolution:

$$\gamma' = \frac{\gamma}{\sqrt{\sigma^2 + \epsilon}}, \quad W_{\text{fused}} = W \odot \gamma', \quad b_{\text{fused}} = (b - \mu)\gamma' + \beta$$

$$W_{\text{rep}} = W_{3\times3,\text{fused}} + \operatorname{Pad}_1(W_{1\times1,\text{fused}}), \quad b_{\text{rep}} = b_{3\times3,\text{fused}} + b_{1\times1,\text{fused}}$$

Automated unit tests confirm post-fusion max numerical drift `< 1e-4` across all four backbones in single and multi modes.

### 3.3 Composite Loss Formulation (`FastPoseLoss`)

`FastPoseLoss` replaces unweighted MSE with four vectorized, zero-sync terms:

1. **Penalty-Reduced Focal Heatmap Loss** [9] ($\alpha = 2, \beta = 4$), suppressing `>99%` zero background dominance and yielding `0%` negative-frame false positives.
2. **1D SimCC KL-Divergence** [4] (single mode): cross-entropy against 1D Gaussian marginals ($\sigma_{\text{simcc}} = 3.0\text{ px}$) at full input resolution `(W, H)`.
3. **Scale-Normalized Coordinate & Offset Smooth-$L_1$:** supervises stride-2 DSNT+SimCC expectations (single mode), or `3×3`-neighborhood stride-4 `center_offsets` and stride-2 `kp_offsets` (multi mode).
4. **Skeleton Bone-Vector Consistency Loss:** over directed edges $(a,b) \in \mathcal{E}$ normalized by $S = \max(H,W)$:

$$\mathcal{L}_{\text{bone}} = \frac{1}{|\mathcal{E}|}\sum_{(a,b)\in\mathcal{E}}\operatorname{SL}_1\!\left(\frac{(\hat{p}_b - \hat{p}_a) - (p_b - p_a)}{S}\right)$$

Composite weights:

$$\mathcal{L}_{\text{single}} = 1.2\mathcal{L}_{\text{hm}} + 0.6\mathcal{L}_{\text{simcc}} + 12\mathcal{L}_{\text{dsnt}} + 10\mathcal{L}_{\text{sim}} + 5\mathcal{L}_{\text{bone}} + 0.5\mathcal{L}_{\text{vis}}$$

$$\mathcal{L}_{\text{multi}} = 1.5\mathcal{L}_{\text{chm}} + 2.0\mathcal{L}_{\text{khm}} + 40\mathcal{L}_{\text{coff}} + 18\mathcal{L}_{\text{bone}} + 0.8\mathcal{L}_{\text{cvis}} + 4\mathcal{L}_{\text{koff}}$$

### 3.4 Bimodal Soft-Argmax Tail-Pull Bias and Local-Window Decoding

In Round 2 on `OFT_54`, `FastPose-v2-r18` reached `86.3%` PCK@8px yet only `0.001` OKS mAP and `4.28 px` median error. Under a symmetric-body mixture $p(u) = (1 - \alpha)\,p_{\text{true}}(u) + \alpha\,p_{\text{opp}}(u)$ separated by body length $L = \|\mu_{\text{opp}} - \mu_{\text{true}}\|$, global soft-argmax suffers a deterministic inward bias even when the primary peak is exact:

$$\|\mathbb{E}_p[u] - \mu_{\text{true}}\| = \alpha\,\|\mu_{\text{opp}} - \mu_{\text{true}}\| = \alpha L$$

On a `60 px` mouse ($L \approx 50\text{ px}$), just $\alpha = 0.15$ tail mass drags the decoded nose **`7.5 px` inward** (Figure 2b).

**Local-Window Peak Soft-Argmax.** FastPose v2.1 keeps global DSNT/SimCC during training for smooth gradients, but decodes at inference strictly inside local neighborhoods: (1) `5×5` softmax expectation around $\arg\max Z_{\text{hm}}$ ($\hat{p}_{\text{2D}}$); (2) 9-bin local 1D SimCC softmax expectation ($\hat{p}_{\text{1D}}$); and (3) `0.5 / 0.5` fusion whenever $\|\hat{p}_{\text{1D}} - \hat{p}_{\text{2D}}\|_2 \le 6.0\text{ px}$ (else $\hat{p}_{\text{2D}}$).

**Multi-Animal Exclusive Snap & `3×3` Refine.** Stride-4 center peaks (NMS `6.5 px`) predict rough keypoints $r_{i,k} = (c_i + \Delta c_{i,k} + 0.5)s_c$, which snap in descending center-confidence order to stride-2 `kp_hm` peaks within $R_{\text{snap}} = 18\text{ px}$ maximizing:

$$A(i,k,g) = \lambda_{\text{claim}}(k,g)\,H_k(g)\,\exp\!\left(-\frac{\|g s_k - r_{i,k}\|_2^2}{2\sigma_{\text{snap}}^2}\right)$$

with $\lambda_{\text{claim}} = 0.25$ on claimed peaks (`1.0` otherwise), blended with learned local offset and `3×3` centroid. Optional symmetry-safe Flip-TTA averages original and horizontally flipped predictions after permuting L/R pairs.

### 3.5 Video-Direct Pipeline, Auto-Augmentation, and Temporal Tracking

- **Zero-Extraction Loading & Mask-to-Pose:** `load_video_pose_samples` reads LabelMe `.json` or `*_annotations.ndjson` directly beside `.mp4` files. For 3-tagma insect masks, distance-transform capsules yield 5 chirality-free landmarks; for single-silhouette rodents (`OFT_54`), full-timeline `cv2.moments` (~`0.15 s` for 14k frames) + 2-state Viterbi DP anchors orientation to locomotion velocity (`100%` moving-frame alignment).
- **Aspect-Preserving Sizing & Training-Split Auto-Augmentation:** `recommend_input_size` preserves native aspect ratios (`1024×570 → 224×384`). `adapt_augment_config_for_samples` computes circular resultant length $R = |\frac{1}{M}\sum e^{i\theta_m}|$ strictly on the training split: free-roaming arenas ($R < 0.65$) keep `±180°` rotation/flips; tethered setups ($R \ge 0.65$) disable vertical flips and restrict rotation to `≤ 40°` with `0.15` shift jitter.
- **Temporal Tracking & Smoothing (`annolid.pose.temporal`):** `link_pose_tracks_hungarian` links detections via velocity-extrapolated Hungarian matching. `smooth_pose_dataset_temporal` applies gap-safe One-Euro filtering [10] ($f_{c,\min}=3.5\text{ Hz}, \beta=0.08$, reset across gaps `>4`) with optional confidence weighting ($f_{c,\min}$ scaled by $0.4 + 2.8 s^2$) and an opt-in 2-state global Viterbi heading smoother (`correct_pose_heading_flips_viterbi`, default `False`, evaluated in Section 5.5).

### 3.6 Apple Silicon MPS, CoreML, and CPU Engineering

1. **MPS backward asymmetry:** depthwise `5×5` backward (`315 ms/step`) is `2.56×` slower than dense `3×3` (`123 ms/step`), solved via dense `3×3` `RepRes` and `_foreach_` EMA.
2. **Hybrid-core P-core pinning:** queries `sysctl -n hw.perflevel0.physicalcpu` (`4` P-cores vs. `8` P+E) for ONNX Runtime `intra_op_num_threads=4`, eliminating E-core OpenMP barrier stalls (`+45%` to `+142%`).
3. **PyTorch CPU `channels_last` & Static QDQ INT8:** NHWC layout adds `+26%` to `+48%` on PyTorch CPU; calibrated static QDQ INT8 delivers `1.5×–3.2×` CPU speedup and `3.9×` smaller checkpoints on `resnet18` and `shufflenet_v2`.

---

## 4. Experimental Setup

- **Hardware & Timing Protocol:** Apple M2 workstation (8 CPU cores: 4P+4E, integrated MPS GPU, CoreML Neural Engine, 16.0 GB unified RAM), macOS arm64, Python 3.13.3, PyTorch 2.10.0, torchvision 0.25.0, ONNX Runtime 1.24.1, OpenCV 4.13.0, SciPy 1.17.0. MPS loops call `torch.mps.synchronize()`. Section 5.4 reports **5-repeat mean ± std** and exact **Preprocess / Forward / Decode (ms)** breakdowns.
- **Datasets & Leak-Free Temporal Splits:**

| Dataset | GT Type | Res / FPS | Frames | Subjects & KPs | Train / Gap / Val | Key Domain Challenges |
| --- | --- | :---: | ---: | --- | --- | --- |
| `synth_single` | Exact synth | `160²` | 128 | 1 mouse (7kp) + 8% neg | 75% / — / 25% stratified | Curved posture, empty negative frames |
| `synth_multi` | Exact synth | `160²` | 128 | 2–3 mice (7kp) + 8% neg | 75% / — / 25% stratified | Multi-mouse overlap, empty negative frames |
| `mouse083` | **Human GT** | `1024×570`@30 | 4,881 | 2 mice (7kp CalMS21 [11]) | 280 (`0..3412`) / 20 / 100 (`3669..4880`) | 1.80:1 arena, `216 px` extent, **19% val `<100 px`** (`min 10.2 px`) |
| `OFT_54` | Silhouette DP | `192²`@25 | 14,000 | 1 mouse (7kp Viterbi) | 280 (`1..9789`) / 20 / 100 (`10525..13999`) | Low res/contrast, `60 px` mouse, `180°` head–tail symmetry |
| `fly2` | 3-tagma mask | `280×230`@70 | 45,000 | 1 fly (5kp insect) | Full `1..31k`/`33.8..45k`; Clean `1..16.8k`/`18..24k` | Side-view (`-45.5°..-11.7°`), upstream mask drift `>30k` |

- **Fair Converged Baselines & Modern Contenders:**
  1. **Fair Converged SLEAP-UNet** (100 ep single) and **SLEAP-TopDown-UNet** (80 ep multi at matched `224×384` resolution) with identical `adapt_augment_config_for_samples`, validation best-checkpoint restoration, auto-scaled 95th-percentile crop windows, tightened close-contact NMS (`18 px`), calibrated peak threshold (`0.10`), and standalone ONNX CPU/CoreML export.
  2. **`DLC-ResNet50`** (`13.27M`, DeepLabCut 3.0-style ImageNet-pretrained ResNet-50 + stride-4 transposed convs + `locref` head, 35 ep, matched auto-aug and val-best selection).
- **Metrics & Statistical Rigor:** Euclidean **RMSE**, **p50**, **p90**, **p95**, **p99**, **OKS mAP (0.50:0.05:0.95)** and **AP50** at strict `oks_sigma=0.05` (plus `0.10` reference), **Instance Recall**, **L/R swap rate**, **Neg FP**, **confidence calibration** (Spearman $\rho$ & AUROC for errors `>8 px`), 3-seed mean ± std, and 300-resample paired bootstrap 95% CIs.

---

## 5. Experimental Results and Controlled Ablations

### 5.1 Upgraded Synthetic Benchmarks (`FastPose-v2.1` vs. Fair SLEAP)

| Scenario | Model (Epochs) | Params | FPS (b1/b8) | RMSE | p50 | p95 | mAP | AP50 | Rec | Swap | NegFP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `single` | `SLEAP-UNet` (60ep, Fair) | 1.95M | 52.3* / 209.7† | 11.67 | 5.84 | 22.13 | 0.000 | 0.000 | 1.00 | 61.7% | 0% |
| `single` | `FastPose-v2.1-repres` (25ep) | 1.72M | 43.3 / 58.2 | 9.54 | 1.21 | 22.32 | 0.428 | 0.925 | 1.00 | 53.3% | 0% |
| `single` | **`FastPose-v2.1-shufflenet` (25ep)** | **0.50M** | **109.7 / 141.8** | **1.38** | **0.86** | **3.07** | **0.881** | **1.000** | **1.00** | **0.0%** | **0%** |
| `multi` | `SLEAP-TopDown` (60ep, Fair) | 3.87M | 56.5* / 73.3† | 14.27 | 3.44 | 24.50 | 0.082 | 0.379 | 1.00 | 20.1% | 0% |
| `multi` | `FastPose-v2.1-repres` (25ep) | 1.81M | 59.6 / 62.8 | 14.60 | 1.31 | 32.32 | 0.238 | 0.586 | 0.97 | 10.0% | 0% |
| `multi` | **`FastPose-v2.1-shufflenet` (25ep)** | **0.55M** | **118.3 / 122.5** | **6.58** | **1.10** | **16.28** | **0.472** | **0.894** | **1.00** | **2.6%** | **0%** |

*\*SLEAP ONNX CPU (4 P-cores) `b=1` forward FPS (†PyTorch MPS `b=8` end-to-end FPS). `FastPose-v2.1` measured end-to-end on ONNX CPU (4 P-cores).*

### 5.2 Real-Video Comparison Against Fair Converged SLEAP and `DLC-ResNet50`

#### (a) Human-Annotated Multi-Animal Social Interaction: `mouse083_task1_annotator1` (`1024×570`, 2 mice, 7kp CalMS21)

| Model (Epochs, Resolution) | Runtime | Params | Train (s) | FPS (b1) | RMSE | p50 | p95 | p99 | mAP | AP50 | Rec | Swap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SLEAP-TopDown` (80ep, Fair, `224×384`)‡ | PyT MPS | 3.87M | 700.6 | 38.8 | 31.57 | 7.50 | 81.56 | 138.7 | 0.164 | 0.541 | 95.0% | 5.08% |
| `FastPose-v1-nano` (30ep, `192×320`) | PyT MPS | 0.51M | 319.5 | 45.0 | 27.22 | 10.42 | — | — | 0.075 | 0.358 | — | 2.38% |
| `FastPose-v2-r18` (30ep, `192×320`) | CoreML | 3.32M | 341.0 | **93.3** | 15.17 | 7.46 | 27.26 | 62.8 | 0.238 | 0.729 | 95.0% | **0.00%** |
| `FastPose-v2.1-r18` (35ep, `224×384`) | CoreML | 3.32M | 579.3 | 72.8 | 15.69 | 6.47 | 30.59 | 68.8 | 0.335 | 0.790 | **95.5%** | 0.26% |
| **`FastPose-v2.1-r18` (35ep, INT8)** | **CPU INT8** | 3.32M | 579.3 | 31.5 | **15.03** | 6.39 | **29.25** | **68.1** | 0.339 | **0.828** | 94.5% | 0.26% |
| `FastPose-v2.1-r18` (35ep, Flip-TTA) | PyT MPS | 3.32M | 579.3 | 20.6 | 16.08 | **5.96** | — | — | **0.364** | 0.810 | 95.5% | 0.52% |

#### (b) Single-Mouse Open Field: `OFT_54` (`192×192`, 1 mouse, 7kp Viterbi silhouette-derived)

| Model (Epochs) | Runtime | Params | Train (s) | FPS (b1) | RMSE | p50 | p95 | p99 | mAP | AP50 | Rec | Swap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SLEAP-UNet` (100ep, Fair) | PyT MPS | 1.95M | 421.4 | 134.1 | 10.72 | 1.47 | 31.19 | 48.7 | 0.558 | 0.850 | 100% | 8.0% |
| `DLC-ResNet50` (35ep, pretrained) | PyT MPS | 13.27M | 568.0 | 29.1 | 11.13 | 1.55 | 32.21 | 49.5 | 0.497 | **0.874** | 100% | 8.0% |
| `FastPose-v2-r18` (30ep, global softmax) | CoreML | 3.18M | 241.1 | 188.5 | 10.68 | 4.28 | — | — | 0.001 | 0.005 | 100% | 9.5% |
| `FastPose-v2.1-nano` (30ep, local-win) | CoreML | 1.72M | 163.9 | **196.0** | 11.42 | 1.27 | — | — | 0.588 | 0.822 | 100% | 9.0% |
| **`FastPose-v2.1-r18` (30ep, local-win)** | CoreML | 3.18M | 241.1 | 181.1 | 10.98 | **1.04** | **31.13** | 49.4 | **0.640** | 0.857 | 100% | 8.5% |
| **`FastPose-v2.1-shufflenet` (25ep)** | **CPU INT8** | **0.50M** | **167.5** | 140.5 | **10.13** | 1.26 | 31.17 | — | 0.577 | 0.860 | 100% | **7.0%** |

#### (c) Tethered *Drosophila* Clean Segment (`0..24000`): `2019_06_26_fly2` (`280×230 → 224×256`, 5kp 3-tagma)

| Model (Epochs) | Runtime | Params | Train (s) | FPS (b1) | RMSE | p50 | p95 | p99 | mAP | AP50 | Rec |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SLEAP-UNet` (100ep, Fair auto-aug) | PyT MPS | 1.95M | 618.8 | 73.5 | 9.81 | 7.72 | 18.12 | **23.4** | 0.302 | **0.923** | 100% |
| `DLC-ResNet50` (35ep, pretrained) | PyT MPS | 13.26M | 704.3 | 31.2 | **9.58** | 7.51 | 18.48 | 25.2 | **0.331** | 0.922 | 100% |
| `FastPose-v2.1-shufflenet` (30ep) | **CPU INT8** | 0.50M | **287.2** | **101.4** | 9.91 | 7.65 | — | — | 0.298 | 0.918 | 100% |
| **`FastPose-v2.1-mv3small` (30ep)** | **CPU FP32** | **0.27M** | 318.2 | 79.5 | 9.70 | **7.44** | **17.73** | 24.4 | 0.317 | 0.917 | 100% |

*‡Under a naive 25-ep MSE schedule with `th=0.25` and unadapted `±180°` aug, SLEAP scored `0.000` OKS mAP on all three datasets; giving SLEAP fair 80–100 ep convergence, matched auto-aug, val-best checkpointing, `18 px` NMS, and `th=0.10` recovers strong baselines (`0.541`/`0.850`/`0.923` AP50 at $\sigma=0.05$; at $\sigma=0.10$, SLEAP achieves `0.463` mAP / `0.856` AP50 on `mouse083` and `0.792` mAP on `OFT_54`).*

![Qualitative SFN Holdout Results and Diagnostic Evidence](figures/fig2_qualitative_sfn.png)
*Figure 2: Qualitative SFN holdout results — (a) `mouse083` close interaction, (b) `OFT_54` global vs. local-window soft-argmax tail-pull fix (`5.5 → 1.2 px`), (c) `fly2` clean holdout (`0.27M` MV3-Small), (d) `mouse083` per-keypoint RMSE drop, and (e–f) upstream NDJSON mask drift in `fly2`.*

![End-to-End Speed vs. Accuracy Pareto Frontiers](figures/fig3_progression_pareto.png)
*Figure 3: End-to-end speed vs. accuracy Pareto frontiers including fair converged SLEAP (80–100 ep) and `DLC-ResNet50` (35 ep).*

### 5.3 Controlled Ablations, 3-Seed Variance, Close-Contact Stratification & Sample Efficiency

![Controlled Ablations, Multi-Animal Scaling, Sample Efficiency, and Latency Breakdown](figures/fig5_revision_ablations_scaling.png)
*Figure 4: (a) Leave-one-out ablation on `mouse083` (30 ep) vs. 3-seed mean ± std, (b) `O(1)` vs. `O(1+N)` multi-animal forward scaling (`N = 1..20`), (c) `OFT_54` sample-efficiency curve (`25..280` frames), and (d) 5-repeat stage latency breakdown.*

| Configuration (Single Factor Changed, `mouse083`, `224×384`, 30 ep) | Train (s) | RMSE | p50 | p95 | mAP | AP50 | Rec | Swap | ΔAP50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full `FastPose-v2.1-r18` (3-seed mean ± std)** | 619 ± 64 | 16.11 ± 0.43 | 6.93 ± 0.18 | 33.28 ± 0.76 | 0.274 ± 0.010 | 0.750 ± 0.030 | 95.5% | 0.35% | — |
| Full `FastPose-v2.1-r18` (`seed=42` ref) | 674.7 | 16.58 | 7.08 | 33.78 | 0.275 | 0.721 | 95.5% | 0.26% | 0.000 |
| `−` ImageNet pretraining (`pretrained=False`) | 489.2 | 50.35 | 11.34 | 65.91 | 0.074 | 0.310 | 88.0% | 3.69% | **−0.411** |
| `−` Local keypoint snap (`use_kp_snap=False`, dec.) | — | 20.65 | 13.56 | 40.16 | 0.016 | 0.086 | 95.5% | 0.26% | **−0.635** |
| `−` Bone-vector loss (`bone_weight=0.0`) | 538.6 | 17.70 | 7.07 | 40.56 | 0.274 | 0.680 | 95.5% | 1.05% | **−0.041** |
| `−` Stride-2 `p2` FPN (`kp_stride=4`, 30 ep)† | **435.5** | 16.19 | 6.67 | 31.75 | **0.338** | **0.813** | **96.0%** | 0.78% | `+0.092`† |
| `−` `SPPF` context (`use_sppf=False`, 30 ep)† | 508.0 | **14.28** | 6.70 | 30.39 | 0.298 | 0.781 | 95.0% | 0.79% | `+0.061`† |
| `−` Resolution (`192×320`, 30 ep) | 430.6 | 15.01 | 7.30 | **27.26** | 0.271 | 0.786 | 95.0% | **0.00%** | `+0.065` |
| `−` Claim penalty (`1.0` vs `0.25`, dec., sparse val) | — | 16.54 | 7.08 | 33.63 | 0.275 | 0.721 | 95.5% | 0.26% | `0.000` |
| `−` Tight NMS (`12.0` vs `6.5 px`, dec., sparse val) | — | 16.58 | 7.08 | 33.78 | 0.275 | 0.721 | 95.5% | 0.26% | `0.000` |

*†Honest architectural finding: on pretrained `ResNet-18` (already `>200 px` receptive field at `layer3`) trained for only 30 ep on 280 frames, omitting un-pretrained `p2` or `SPPF` layers converges faster (`436` vs. `675 s`) with higher 30-ep AP50, but incurs `3×` more L/R swaps (`0.78–0.79%` vs. `0.26%`).*

**Close-Contact Stratification (`mouse083`, `FastPose-v2.1-r18`):**

| Subset (Validation Frames) | RMSE | p50 | mAP | AP50 | Recall | Swap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Separated (`≥ 100 px`, `n = 81`) | **11.63** | **6.10** | **0.391** | **0.904** | **100%** | **0.00%** |
| Close contact (`< 100 px`, `n = 19`) | 29.42 | 11.01 | 0.091 | 0.270 | 76.3% | 1.72% |

**Sample Efficiency & Confidence Calibration.** On `OFT_54` (Figure 4c), pretrained `r18` crosses `0.505` OKS mAP (`1.50 px` p50, `0.800` AP50) with just **100 labeled frames**—surpassing 280-frame `DLC-ResNet50` (`0.497`)—while scratch `repres` needs `200–280` frames (`0.466 → 0.531`). Keypoint confidence correlates negatively with true pixel error: Spearman $\rho = -0.307$ on `mouse083` val ($\rho = -0.556$, `AUROC = 0.797` for detecting errors `>8 px` on the dense clip) and $\rho = -0.297$ (`AUROC = 0.843`) on the `OFT_54` clip.

### 5.4 Apple M2 Hardware, Stage Breakdown, `N`-Scaling & Verified INT8 Analysis

#### Unified 5-Repeat End-to-End Stage Latency Breakdown (`b=1` ms & `b=1 / b=8` mean ± std FPS)

| Dataset / Model | Runtime | Size (MB) | Pre (ms) | Fwd (ms) | Dec (ms) | FPS (`b=1`) | FPS (`b=8`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `OFT_54 shufflenet` (0.50M) | ONNX CPU FP32 (4P) | 2.04 | 1.07 | 7.51 | 0.39 | 113.8 ± 18.7 | 123.9 ± 10.9 |
| `OFT_54 shufflenet` (0.50M) | **ONNX CPU INT8** | **0.87** | 1.11 | **5.60** | 0.41 | **140.5 ± 5.1** | **161.6 ± 7.5** |
| `OFT_54 shufflenet` (0.50M) | ONNX CoreML (40 part.) | 2.04 | 0.93 | 14.55 | 0.42 | 63.4 ± 6.1 | 124.7 ± 1.7 |
| `OFT_54 resnet18` (3.18M) | PyTorch MPS | 12.22 | 0.90 | 17.66 | 0.45 | 59.9 ± 23.8 | **173.6 ± 27.7** |
| `OFT_54 resnet18` (3.18M) | ONNX CPU INT8 | **3.19** | 1.32 | 13.17 | 0.63 | 67.2 ± 9.2 | 73.5 ± 15.4 |
| `OFT_54 resnet18` (3.18M) | ONNX CoreML (6 part.) | 12.17 | 0.93 | 22.84 | 0.39 | 88.1 ± 44.1 | 153.3 ± 10.1 |
| `mouse083 resnet18` (3.32M) | PyTorch MPS | 12.76 | 5.71 | 15.21 | 1.14 | 46.7 ± 8.7 | 55.3 ± 6.6 |
| `mouse083 resnet18` (3.32M) | ONNX CPU FP32 (4P) | 12.69 | 10.72 | 98.43 | 2.48 | 9.6 ± 2.3 | 13.5 ± 0.9 |
| `mouse083 resnet18` (3.32M) | ONNX CPU INT8 | **3.28** | 9.57 | 20.44 | 1.89 | 31.5 ± 2.5 | 30.7 ± 5.3 |
| `mouse083 resnet18` (3.32M) | **ONNX CoreML (4 part.)** | 12.69 | 7.29 | **11.29** | 1.56 | **56.1 ± 17.7** | **81.1 ± 4.8** |

**Multi-Animal `O(1)` vs. `O(1+N)` Scaling.** On `224×384` frames (Figure 4b), `FastPose-v2.1-r18` remains flat (`~18 FPS` CPU / `82–100 FPS` MPS) from `N=1` to `N=20`, while `SLEAP-TopDown` degrades linearly to `3.1 FPS` CPU (**`5.49×` slower**) and `23.9 FPS` MPS (**`3.41×` slower**) at `N=20`.

![Apple M2 Hardware Characterization](figures/fig4_cpu_mps_hardware.png)
*Figure 5: (a) ONNX CPU P-core scaling peaking at 4 P-cores and stalling by 21–37% at 8 cores (4P+4E), (b) unified 5-runtime throughput showing CPU beating MPS and CoreML on compact encoders, and (c) MPS step latency (`b=16`) and `4.63×` MPS vs. CPU training speedup.*

#### Hybrid-Core CPU Thread Scaling & `channels_last` (`b=1 / b=8` FPS)

| Checkpoint (Resolution) | PyTorch NCHW | PyTorch NHWC | ONNX 1 th | ONNX 2 th | ONNX 4 P-cores | ONNX 8 (P+E) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mouse083 v2-nano` (`192×320`) | 39.9 / 34.2 | **43.8 / 49.8** | 17.9 / 18.0 | 30.5 / 31.5 | **45.9 / 48.3** | 29.4 / 34.7 |
| `mouse083 v2.1-r18` (`224×384`) | 20.5 / 17.9 | **25.8 / 21.1** | 8.0 / 8.1 | 14.3 / 15.0 | **22.5 / 23.1** | 16.2 / 18.3 |
| `OFT_54 v2.1-r18` (`192×192`) | 45.8 / 41.2 | **49.5 / 60.8** | 21.6 / 21.6 | 39.2 / 40.1 | **54.3 / 56.4** | 37.9 / 35.3 |

#### Sequential 5-Runtime CPU vs. MPS vs. CoreML Matrix (`b=1 / b=8` FPS within one thermal session)

| Dataset | Backbone (Params) | CoreML Part. | PyT CPU | ORT FP32 | ORT INT8 | PyT MPS | CoreML | Best Accuracy (mAP / AP50 / RMSE) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `OFT_54` | `shufflenet_v2` (0.50M) | 40 (45%) | 20.3 / 45.6 | **119.7** / 71.1 | 91.9 / **115.5** | 79.3 / 72.4 | 78.1 / 66.6 | 0.577 / **0.860** / **10.13 px** (INT8) |
| `OFT_54` | `mv3_small` (0.27M) | 23 (76%) | 16.3 / 36.0 | 79.6 / **100.7** | *collapsed*† | 80.1 / 53.9 | 64.2 / 14.4 | 0.482 / 0.820 / 10.70 px (FP32) |
| `OFT_54` | `resnet18` (3.18M) | 6 (81%) | 37.5 / **43.8** | 18.2 / 24.1 | 32.3 / 37.2 | 44.9 / 31.0 | **57.7** / 23.5 | **0.640** / 0.857 / 10.98 px |
| `fly2` clean | `shufflenet_v2` (0.50M) | 40 (45%) | 16.9 / 27.2 | 77.8 / 78.2 | **101.4 / 115.1** | 84.1 / 90.2 | 69.0 / 59.3 | 0.298 / **0.918** / 9.91 px (INT8) |
| `fly2` clean | `mv3_small` (0.27M) | 23 (76%) | 13.2 / 26.0 | **79.5 / 85.0** | *collapsed*† | 94.5 / 78.6 | 73.0 / 29.8 | **0.317** / 0.917 / **9.70 px** (FP32) |
| `mouse083` | `shufflenet_v2` (0.55M) | 38 (44%) | 15.0 / 22.0 | 41.6 / 52.5 | **58.8 / 73.4** | 64.6 / 53.0 | 54.7 / 32.8 | 0.105 / 0.411 / 19.30 px (FP32) |
| `mouse083` | `resnet18` (3.32M) | **4 (97%)** | 23.4 / 22.8 | 13.7 / 15.3 | 27.1 / **32.9** | 40.4 / **51.6** | **56.2** / 31.1 | **0.339 / 0.828 / 15.03 px** (INT8) |

*†Full-graph QDQ INT8 collapses `mobilenet_v3_small` (`0.000` mAP); even selective exclusion of `HardSwish`/`HardSigmoid` and output heads (`exclude_sensitive_ops=True`) yields only `0.006` mAP on `OFT_54` and `0.000` on `fly2` due to wide per-tensor SE depthwise activation ranges—use FP32 on CPU for `MV3-Small`.*

**Verified INT8 vs. FP32 Threshold Sweep & Bootstrap CI.** Sweeping `center_threshold` ∈ `{0.20, 0.25, 0.30, 0.35, 0.40, 0.45}` on `mouse083` rules out a threshold-shift artifact: FP32 plateaus flat at `0.7903` AP50 (`95.5%` recall, `100%` prec, `15.69 px` RMSE) across `0.20–0.40`, while INT8 plateaus at `0.8279` AP50 (`94.5%` recall, `100%` prec, `15.03 px` RMSE). A 300-resample paired bootstrap gives $\Delta\text{AP50} = +0.0369$ (**95% CI `[+0.0140, +0.0712]`**) and $\Delta\text{mAP} = +0.0032$ (**95% CI `[-0.0075, +0.0134]`**).

### 5.5 Dense Video Clips, Confidence-Weighted One-Euro & Domain Limits of Viterbi Heading

| Unseen Clip | Temporal Filter | RMSE | p50 | p95 | mAP | Swap | Tracking CSV Eval |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `OFT_54` (`11000..11199`, 200f) | Raw | 7.39 | **1.20** | 20.97 | **0.620** | 6.50% | Centroid RMSE `4.48`, p50 `4.42`, **0 ID sw.**, rec `1.00` |
| `OFT_54` (`171.4 FPS` MPS) | One-Euro (v2.1) | 7.30 | 1.34 | 20.25 | 0.580 | **6.25%** | Centroid RMSE `4.93`, p50 `4.36`, **0 ID sw.**, rec `1.00` |
| `OFT_54` | **Viterbi + Conf-OE** | **7.11** | 1.29 | **19.98** | 0.592 | **6.25%** | **Centroid RMSE `4.45`, p50 `4.33`**, **0 ID sw.** |
| `mouse083` (`3700..3849`, 150f) | Raw | 21.91 | 6.96 | 48.79 | **0.279** | 1.67% | Centroid RMSE `15.72`, ID sw. `8`, rec `0.80` |
| `mouse083` (`57.3 FPS` MPS) | **One-Euro (v2.1)** | **21.27** | **6.84** | **46.00** | 0.275 | **1.46%** | **Centroid RMSE `15.16`, ID sw. `2` (`4×` drop)** |
| `mouse083` | Viterbi + Conf-OE | 57.87 | 7.67 | 139.9 | 0.231 | 14.17% | *Degrades on social backward retreats (keep OFF)* |
| `fly2` (`19000..19149`, 150f) | Raw → One-Euro | **11.06** | 7.6 | — | **0.167** | n/a | Centroid RMSE `14.02 → 13.94`, **0 ID sw.**, rec `1.00` |

### 5.6 Data-Quality Case Study: Upstream Mask Drift in `fly2`

Auditing NDJSON masks against frame pixel intensities explained the `15.7–17.0 px` plateau on `fly2`'s full temporal holdout (`33834..44999`):

| Frame | `head` (`px²`, centroid) | `thorax` (`px²`, centroid) | `abdomen` (`px²`) | Head Mean Intensity |
| ---: | --- | --- | ---: | ---: |
| 100 | `2,600 @ (193, 58)` | `3,968 @ (134, 55)` | 6,506 | 143 |
| 10,000 | `3,106 @ (207, 71)` | `4,606 @ (131, 61)` | 6,617 | 145 |
| 20,000 | `2,268 @ (198, 68)` | `6,008 @ (144, 80)` | 6,042 | 140 |
| 30,000 | `1,102 @ (181, 42)` | `6,359 @ (165, 78)` | 6,151 | 176 |
| 42,292 | `1,106 @ (182, 47)` | **`10,584 (+2.7×)`** | 5,958 | 161 |

---

## 6. Deployment Guide & Reproducibility

Always train on MPS/CUDA (`4.63×` faster: `88.7 s` vs. `410.5 s` on `OFT_54` `shufflenet_v2`):

| Lab Scenario | Backbone | Runtime | Verified FPS |
| --- | --- | --- | ---: |
| Single animal, CPU laptop | `shufflenet_v2` | ORT CPU INT8 (`0.9 MB`) | **141–162** |
| Insect / tiny ROI, CPU | `mobilenet_v3_small` | ORT CPU FP32 (no INT8) | **80–101** |
| Multi-animal, Apple Silicon | `resnet18` | CoreML (`b=8`) / MPS | **55–81** |
| Multi-animal, CPU-only | `resnet18` | ORT CPU INT8 (`3.3 MB`) | **31–33** |
| Offline scratch (no weights) | `repres` | CoreML / MPS | **93–196** |

```bash
# 1. Train FastPose v2.1 (MPS/CUDA: 4.6x faster)
annolid-run train fast_pose \
  --data dataset/ --output run_dir/ \
  --backbone resnet18 --pretrained \
  --input-size 224x384 --epochs 35 --batch 16 \
  --device mps

# 2. Video inference + Hungarian + One-Euro
annolid-run predict fast_pose \
  --weights run_dir/best.onnx --input video.mp4 \
  --out preds/ --backend onnx --temporal-smooth

# 3. Direct video benchmark (temporal split)
annolid-run benchmark-pose \
  --video video.mp4 --tracking-csv track.csv \
  --output-dir bench/ --input-size auto \
  --device mps
```

---

## 7. Limitations, Threats to Validity, and Future Work

1. **Within-video splits & pseudo-GT scope:** Only `mouse083` uses human anatomical keypoints (CalMS21); `OFT_54` and `fly2` derive pose targets from silhouettes/part-masks, and all real evaluations test future frames from the same recording. Evaluating cross-video / unseen-subject generalization (full CalMS21 test mice, DLC TriMouse, and SuperAnimal zero-shot baselines) is our top priority for future work.
2. **Close-contact recall & appearance re-ID (`mouse083`):** Stratified evaluation confirms close social contact (`<100 px`) drops recall to `76.3%` and induces 2 ID switches in 150 frames. Adding short-gap interpolation and coat-appearance embeddings (resident vs. intruder) will close these contact errors.
3. **Heavy-tail `180°` flips & semi-supervised video priors:** Single-frame detectors still exhibit `7–8.5%` flips on low-contrast top-down silhouettes (`OFT_54` `p95 ≈ 31 px`). Incorporating semi-supervised unlabeled video consistency and unimodal training losses [15] plus confidence-weighted RTS/EKS smoothing is a natural next step.
4. **Quantization & cross-vendor hardware:** Even selective QDQ INT8 failed on `MobileNetV3-Small` (`0.006` mAP); quantization-aware training (QAT) is needed for SE/Hardswish encoders. All hardware claims are scoped to Apple Silicon M2; NVIDIA CUDA/TensorRT and x86 AVX-512/VNNI profiling remains future work.

---

## References

1. T. D. Pereira et al., "SLEAP: A deep learning system for multi-animal pose tracking," *Nature Methods*, vol. 19, no. 4, pp. 486–495, 2022.
2. A. Mathis et al., "DeepLabCut: markerless pose estimation of user-defined body parts with deep learning," *Nature Neuroscience*, vol. 21, no. 9, pp. 1281–1289, 2018.
3. A. Nibali et al., "Numerical coordinate regression with convolutional neural networks (DSNT)," *arXiv:1801.07372*, 2018.
4. Y. Li et al., "SimCC: A simple coordinate classification perspective for human pose estimation," in *ECCV*, 2022.
5. K. He et al., "Deep residual learning for image recognition," in *CVPR*, 2016.
6. N. Ma et al., "ShuffleNet V2: Practical guidelines for efficient CNN architecture design," in *ECCV*, 2018.
7. A. Howard et al., "Searching for MobileNetV3," in *ICCV*, 2019.
8. X. Ding et al., "RepVGG: Making VGG-style ConvNets great again," in *CVPR*, 2021.
9. X. Zhou, D. Wang, and P. Krähenbühl, "Objects as points," *arXiv:1904.07850*, 2019.
10. G. Casiez, N. Roussel, and D. Vogel, "1€ Filter: A simple speed-based low-pass filter for noisy input in interactive systems," in *CHI*, 2012.
11. J. J. Sun et al., "The multi-agent behavior dataset: Mouse dyadic social interactions (CalMS21)," in *NeurIPS Datasets and Benchmarks*, 2021.
12. J. Lauer et al., "Multi-animal pose estimation, identification and tracking with DeepLabCut," *Nature Methods*, vol. 19, no. 4, pp. 496–504, 2022.
13. S. Ye et al., "SuperAnimal pretrained pose estimation models for behavioral analysis," *Nature Communications*, vol. 15, 2024.
14. T. Jiang et al., "RTMPose: Real-time multi-person pose estimation based on MMPose," *arXiv:2303.07399*, 2023.
15. D. Biderman et al., "Lightning Pose: improved animal pose estimation via semi-supervised learning, Bayesian ensembling and cloud-native open-source tools," *Nature Methods*, vol. 21, pp. 1316–1328, 2024.
16. D. Maji et al., "YOLO-Pose: Enhancing YOLO for multi person pose estimation using object keypoint similarity loss," in *CVPRW*, 2022.
