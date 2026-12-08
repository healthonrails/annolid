# Annolid FastPose: Hardware-Aware Single-Stage Sub-Pixel Animal Pose Estimation and Temporal Tracking on Apple Silicon MPS, CoreML, and CPU

**Author:** Annolid Engineering & Research Team · **System Version:** Annolid FastPose v2.4 + Top-Down HRNet-W32 (`annolid.pose`) · **Revision:** Revision 5 (December 2026)

> **Compiled PDF (20 pages, Rev. 5):** [`annolid_fastpose.pdf`](annolid_fastpose.pdf) | **LaTeX Source:** [`annolid_fastpose.tex`](annolid_fastpose.tex) | **Within-Video Metrics:** [`benchmark_results.json`](benchmark_results.json) | **Caltech MARS Metrics:** [`caltech_mars_fastpose_results.json`](caltech_mars_fastpose_results.json) | **SuperAnimal v2.3 Metrics:** [`superanimal_tvm5k_fastpose_results.json`](superanimal_tvm5k_fastpose_results.json) | **HRNet-W32 & FastPose v2.4 Metrics:** [`hrnet_fastpose_v24_results.json`](hrnet_fastpose_v24_results.json)

---

## Abstract

Markerless animal pose estimation is foundational to quantitative behavioral neuroscience, yet deploying mainstream UNet, heavy two-stage, or `40M–70M` foundation-model pipelines on modest laboratory annotation budgets (~10–400 frames) and Apple Silicon workstations exposes recurring bottlenecks: two-stage multi-animal latency scaling linearly as `O(1 + N)`, bimodal global soft-argmax bias under head–tail symmetry, close-contact peak merging during social huddles, heterogeneous cross-lab keypoint vocabularies causing catastrophic forgetting during transfer, dynamic coordinate-grid failures on Apple CoreML, and OpenMP barrier stalls on hybrid `4P+4E` CPUs. We present **Annolid FastPose (v2.4)** together with a refactored, BN-fused **Top-Down `HRNet-W32` / Cascade engine** (`annolid.pose.hrnet`) built into Annolid.

Evaluated under strict leak-free splits on synthetic scenes, three within-video laboratory recordings (`mouse083`, `OFT_54`, `fly2`), the external **15,000-frame multi-session Caltech MARS** benchmark (`mars_eval_400`: 200 frames / 400 mice across 4 regimes), and the **13-lab panoptic SuperAnimal-TopViewMouse-5K** benchmark (Ye et al., *Nature Communications* 2024; 5,377 images / 5,737 mice, 27-kp vocabulary, official leave-one-out holdouts `DLC-Openfield` and 3-mouse `TriMouse`), we resolve eight core failure modes across single-stage and top-down pose estimation: (1) Apple MPS depthwise stalls, 27-kp sparse bone-vector bottlenecks, and an empirical MPS `fp32` vs. `fp16`/`bf16` autocast slowdown (`25%–45%` faster in `fp32`); (2) bimodal soft-argmax tail-pull bias ($\|\mathbb{E}_p[u] - \mu_{\text{true}}\| = \alpha L$), fixed via local-window soft-argmax (`0.001 → 0.640` `OFT_54` mAP); (3) tethered overfitting and CoreML crashes via CoordConv-free static-`2×` FPNs; (4) close-contact localization via v2.2 adaptive targets, Voronoi saddle carving, Hungarian snapping, and Pose-OKS NMS; (5) a PyTorch CPU `channels_last` max-pool bug (`9.6×` mAP recovery) and two DinoKPSEG HRNet spatial-slicing/scheduler bugs; (6) hybrid P-core pinning, per-channel QDQ INT8, and `A16W8` quantization rescuing `MobileNetV3-Small` (`0.0% → 101.6%`); (7) v2.3 panoptic gradient masking, memory replay, 1-shot scale calibration, and L2-SP test-time self-distillation; and (8) **v2.4 Native HRNet Backbones, SuperAnimal `HRNet-W32` Reproduction, Cross-Architecture Distillation & Detector-Free Cascades**.

Under exact `pycocotools` COCO OKS ($\sigma = 0.10$), our refactored **Annolid `HRNet-W32`** (`29.31M`, 10 ep on Apple M2 MPS vs. Ye et al.'s 210 ep GPU) achieves **`0.963` IID 11-lab mAP** (`p50 = 3.21 px`), reproduces Ye et al. Table S1 on unseen `DLC-Openfield` (**`0.945` FP32 / `0.952` pure-CPU INT8** vs. `0.952`; **`0.992`** after 1% `N=10` memory replay), and—once zero-leakage Hungarian keypoint matching resolves a 6-landmark spine/tail shift discovered in the V2 `TriMouse` corpus—achieves **`0.831` Test9 / `0.891` All161** zero-shot (`p50 = 4.94 px`, beating `0.761`) and **`0.935` Test9 / `0.977` Eval45** after 5% (`N=7`) Hungarian-aligned replay (beating `0.903`), while compressing to **`28.5 MB` INT8 @ `28.4 crops/s`** (`3.2×` CPU speedup). Compact **`HRNet-W18-Small-v2` Top-Down** (`3.88M`, **`4.30 MB` @ `123.8 crops/s`** CPU INT8) matches `HRNet-W32` on `Openfield` (`0.949`) and beats it by **`+9.0 pts` AP50** on unseen external `Caltech MARS` (`0.569` vs. `0.479`). Distilling `HRNet-W32` across `61.6%` of missing 11-lab slots (`40,554/65,889`) into single-stage `O(1)` **`FastPose-v2.4-HRNet18s`** (`4.30M`, **`4.64 MB` INT8 @ `58.5 FPS`** pure CPU) lifts IID mAP `+12.6 pts` (`0.680 → 0.806`), `Openfield` to **`0.707`** (`+20.3 pts` above `40M` `DLCRNet`), and cuts `TriMouse`/`MARS` RMSE by `-36%` to `-49%` (`p = 4.7e-15`). Pairing it as a detector-free pure-CPU INT8 cascade (replacing SuperAnimal's `41M` Faster R-CNN) reaches **`0.926–0.938` IID, `0.908–0.929` `Openfield`, and `0.694–0.705` Hungarian `TriMouse` mAP** (`p50 = 4.92 px`) with **zero GPU and zero ground-truth bounding boxes** in just `8.94–33.2 MB` at `7.0–14.6 FPS`.

---

## 1. Introduction

Markerless pose estimation and multi-animal identity tracking underpin quantitative behavioral neuroscience across dyadic social interaction arenas, top-down open-field assays, and high-speed tethered insect preparations. While pioneering frameworks such as SLEAP [1], DeepLabCut [2, 12], and Lightning Pose [15] transformed behavioral analysis, deploying pose models on everyday laboratory Apple Silicon workstations and modest annotation budgets (~100–300 frames) still exposes five recurring engineering and algorithmic bottlenecks:

1. **Two-stage multi-animal scaling and training cost.** Top-down pipelines train and run two independent networks (centroid detection plus per-animal centered-crop inference), scaling latency as `O(1 + N)` with animal count `N` and requiring long MSE schedules (80–100+ epochs) on small datasets.
2. **Bimodal global soft-argmax bias.** Coordinate-expectation heads (DSNT [3] and full-axis SimCC [4]) assume unimodal distributions; on symmetric top-down rodents, weak secondary mass at the opposite body end pulls predicted keypoints sharply inward into the torso.
3. **Spatial memorization and CoreML fragmentation.** Dynamic CoordConv ops overfit absolute pixel positions on tethered preparations (`fly2`) and break Apple CoreML lowering, while naive depthwise `5×5` blocks stall Apple MPS backward kernels.
4. **Hybrid-core CPU scheduling regressions.** Default multi-threading on Apple Silicon's asymmetric `4P+4E` CPU stalls fast Performance cores behind Efficiency cores at OpenMP synchronization barriers, obscuring regimes where pure CPU outperforms both MPS and CoreML.
5. **Annotation-to-training friction and hidden label drift.** Real Annolid projects store annotations directly beside `.mp4` files as LabelMe `.json` or `*_annotations.ndjson` polygons, where random frame splits conceal progressive upstream mask-tracker drift.

### Summary of Contributions

- **Unified Single-Stage Architecture (`FastPoseNet` v2.3):** One-pass single- and multi-animal network across four pluggable BN-fused backbones (`repres`, `resnet18`, `shufflenet_v2`, `mobilenet_v3_small`; fusion drift `< 1e-4`) scaling `O(1)` up to `5.49×` faster than two-stage top-down at `N=20`, with sparse active-cell MPS bone-vector loss (`62–100 ms/step` faster on 27-kp skeletons).
- **Panoptic Pretraining, Memory-Replay Fine-Tuning & Zero-Label Adaptation (v2.3):** Introduces `annolid.pose.panoptic` implementing exact three-state keypoint gradient masking, frozen-teacher memory-replay continual fine-tuning (`0.0/23` unannotated drop vs. `19.8/23` naive FT), automatic per-keypoint head-channel slicing, two-stage Hungarian vocabulary matching, one-shot `O(1)` scale auto-calibration (`4.8×–5.0×` faster than 3-scale spatial pyramids), and L2-SP-anchored test-time self-distillation (`-45.7%` `DLC-Openfield` and `-63.2%` Caltech MARS RMSE with zero target labels).
- **Close-Contact Multi-Animal Training & Decoding (v2.2):** Adaptive inter-instance Gaussian targets with Voronoi center-valley carving, `3×3` nearest-owner `kp_offsets` supervision, tightened Smooth-$L_1$ ($\beta = 0.012$), gamma exposure jitter, linear-affinity Hungarian bipartite keypoint snapping, Pose-OKS duplicate NMS, and a PyTorch CPU `channels_last` max-pool bugfix (`9.6×` CPU mAP recovery).
- **Analytical Proof & Fix for Bimodal Global Soft-Argmax Tail-Pull Bias:** Proves $\|\mathbb{E}_p[u] - \mu_{\text{true}}\| = \alpha L$ and introduces local-window peak soft-argmax (`5×5` 2D + 9-bin 1D), lifting `OFT_54` mAP `0.001 → 0.640` with zero retraining.
- **14-Lab External Human-GT Benchmarks & Edge Deployment:** Evaluates across within-video recordings, 15,000-frame multi-session Caltech MARS [17], and 13-lab **SuperAnimal-TopViewMouse-5K** [13] (official leave-one-out `DLC-Openfield` & 3-mouse `TriMouse`), yielding `3.40 MB` (`75.3 FPS`) and `0.96 MB` (`120.7 FPS`) 27-keypoint foundation models on pure Apple M2 CPU alongside `A16W8` quantization rescue for `MobileNetV3-Small`.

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
| `mobilenet_v3_small` (`pretrained`) [7] | `0.32M` / `0.27M` | Ultra-compact CPU FP32 / A16W8 (`80–101 FPS` CPU) |
| `hrnet_w18_small_v2` (`pretrained`, v2.4) [19] | `4.30M` (27kp) | **Peak 1-stage panoptic** (`58.5 FPS` CPU INT8) |
| `hrnet_w32` (`pretrained`, v2.4) [19] | `29.31M` (TD) | **Peak Top-Down / Teacher** (`28.4 crops/s` INT8) |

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

$$\mathcal{L}_{\text{multi}} = 1.5\mathcal{L}_{\text{chm}} + 2.5\mathcal{L}_{\text{khm}} + 40\mathcal{L}_{\text{coff}} + 18\mathcal{L}_{\text{bone}} + 0.8\mathcal{L}_{\text{cvis}} + 5\mathcal{L}_{\text{koff}}$$

FastPose v2.2 tightens the scale-normalized `center_offsets` Smooth-$L_1$ transition from $\beta = 0.03$ to $\beta = 0.012$, supervises `kp_offsets` across a nearest-owner `3×3` neighborhood around each keypoint cell, adapts close-contact center/keypoint Gaussian sigmas ($\sigma_i \in [0.75, 1.6]$, $\sigma_{k,i} \in [0.85, 1.45]$) with Voronoi center-valley carving ($0.25\times$ attenuation on midpoint saddle cells), and applies non-linear gamma jitter ($\gamma = e^u, u \sim \mathcal{U}[-0.25, 0.25]$) for monochrome infrared exposure robustness.

### 3.4 Bimodal Soft-Argmax Tail-Pull Bias and Local-Window Decoding

In Round 2 on `OFT_54`, `FastPose-v2-r18` reached `86.3%` PCK@8px yet only `0.001` OKS mAP and `4.28 px` median error. Under a symmetric-body mixture $p(u) = (1 - \alpha)\,p_{\text{true}}(u) + \alpha\,p_{\text{opp}}(u)$ separated by body length $L = \|\mu_{\text{opp}} - \mu_{\text{true}}\|$, global soft-argmax suffers a deterministic inward bias even when the primary peak is exact:

$$\|\mathbb{E}_p[u] - \mu_{\text{true}}\| = \alpha\,\|\mu_{\text{opp}} - \mu_{\text{true}}\| = \alpha L$$

On a `60 px` mouse ($L \approx 50\text{ px}$), just $\alpha = 0.15$ tail mass drags the decoded nose **`7.5 px` inward** (Figure 2b).

**Local-Window Peak Soft-Argmax.** FastPose v2.1 keeps global DSNT/SimCC during training for smooth gradients, but decodes at inference strictly inside local neighborhoods: (1) `5×5` softmax expectation around $\arg\max Z_{\text{hm}}$ ($\hat{p}_{\text{2D}}$); (2) 9-bin local 1D SimCC softmax expectation ($\hat{p}_{\text{1D}}$); and (3) `0.5 / 0.5` fusion whenever $\|\hat{p}_{\text{1D}} - \hat{p}_{\text{2D}}\|_2 \le 6.0\text{ px}$ (else $\hat{p}_{\text{2D}}$).

**Multi-Animal Linear-Affinity Hungarian Snap & Pose-OKS NMS (v2.2).** Stride-4 center proposals (pre-NMS `4.5 px`) predict rough keypoints $r_{i,k} = (c_i + \Delta c_{i,k} + 0.5)s_c$ and affinity scores $A(i,k,g) = H_k(g)\exp(-\|g s_k - r_{i,k}\|_2^2 / 2\sigma_{\text{snap}}^2)$ to stride-2 `kp_hm` peaks within $R_{\text{snap}} = 18\text{ px}$. FastPose v2.2 replaces v2.1's greedy sequential claiming with a globally optimal per-keypoint rectangular Hungarian assignment (`solve_linear_assignment`) maximizing $\sum_i A(i,k,g_i)$ with $0$-affinity unmatched slots and minimum affinity floor $\max(0.05, 0.25\,\tau_{\text{kp}})$, followed by occlusion-safe soft sharing ($\lambda_{\text{claim}} = 0.25$ within $0.65 R_{\text{snap}}$), power-sharpened ($H_k^2$) `3×3` local centroid + offset blending, and **Pose-OKS duplicate NMS** ($\text{OKS} \ge 0.70$). Both `decode_multi_animal` and `_decode_multi_np` share one C-contiguous implementation, eliminating a silent v2.1 PyTorch CPU `channels_last` NHWC stride bug in `_max_pool_3x3_np`. Optional symmetry-safe Flip-TTA averages original and horizontally flipped predictions after permuting L/R pairs.

### 3.5 Video-Direct Pipeline, Auto-Augmentation, and Temporal Tracking

- **Zero-Extraction Loading & Mask-to-Pose:** `load_video_pose_samples` reads LabelMe `.json` or `*_annotations.ndjson` directly beside `.mp4` files. For 3-tagma insect masks, distance-transform capsules yield 5 chirality-free landmarks; for single-silhouette rodents (`OFT_54`), full-timeline `cv2.moments` (~`0.15 s` for 14k frames) + 2-state Viterbi DP anchors orientation to locomotion velocity (`100%` moving-frame alignment).
- **Aspect-Preserving Sizing & Training-Split Auto-Augmentation:** `recommend_input_size` preserves native aspect ratios (`1024×570 → 224×384`). `adapt_augment_config_for_samples` computes circular resultant length $R = |\frac{1}{M}\sum e^{i\theta_m}|$ strictly on the training split: free-roaming arenas ($R < 0.65$) keep `±180°` rotation/flips; tethered setups ($R \ge 0.65$) disable vertical flips and restrict rotation to `≤ 40°` with `0.15` shift jitter.
- **Temporal Tracking & Smoothing (`annolid.pose.temporal`):** `link_pose_tracks_hungarian` links detections via velocity-extrapolated Hungarian matching. `smooth_pose_dataset_temporal` applies gap-safe One-Euro filtering [10] ($f_{c,\min}=3.5\text{ Hz}, \beta=0.08$, reset across gaps `>4`) with optional confidence weighting ($f_{c,\min}$ scaled by $0.4 + 2.8 s^2$) and an opt-in 2-state global Viterbi heading smoother (`correct_pose_heading_flips_viterbi`, default `False`, evaluated in Section 5.5).

### 3.6 Panoptic Pretraining, Continual Replay & Test-Time Self-Distillation (`FastPose v2.3`)

Building on the SuperAnimal paradigm [13] while preserving single-pass `O(1)` edge deployment, `annolid.pose.panoptic` introduces six mechanisms:

1. **Three-State Keypoint Gradient Masking & Core-Body Centers:** Heterogeneous multi-lab datasets distinguish *undefined* keypoints (`v = -1`) from *defined-but-occluded* (`v = 0`) and *annotated* (`v = 2`). Per-sample `defined_mask` zeroes gradients strictly on undefined channels across `penalty_reduced_focal_loss`, `center_kp_vis`, and `center_offsets` while preserving negative-background supervision on occluded landmarks. `center_keypoint_indices` computes animal centers exclusively from 21 head/torso landmarks (excluding `tail1..tail_end`), and inverse-frequency group sampling ($w_g \propto n_g^{-0.5}$) balances labs.
2. **Sparse Active-Cell MPS Bone-Vector Optimization:** Gathering strictly active center cells ($N_{\text{act}} \ll B H W$) eliminates dense 5D non-contiguous MPS overhead on 27-kp / 29-edge skeletons (`62–100 ms/step` faster, bit-exact gradients).
3. **Memory-Replay Continual Fine-Tuning & Keypoint-Channel Slicing:** `--memory-replay` fills undefined channels above $\tau_{\text{replay}} = 0.55$ using frozen zero-shot teacher predictions (auto-freezing BatchNorm stats for `N < 64`), whereas `load_fastpose_init_weights(..., init_mode="finetune")` slices exact canonical per-keypoint head channels into compact target schemas (e.g. 7-kp Caltech MARS).
4. **Two-Stage Hungarian Keypoint Vocabulary Matching:** `match_keypoint_vocabulary` matches instances per frame and globally aligns anonymous target keypoints against the 27-kp panoptic vocabulary.
5. **One-Shot `O(1)` Scale Auto-Calibration vs. Spatial Pyramids:** `calibrate_optimal_scale` probes `≤16` unlabeled frames once and locks the single scale $s^* \in \{0.75, 1.0, 1.25\}$ maximizing mean confident keypoint score, avoiding the `3×` overhead of per-frame multi-scale spatial pyramids.
6. **L2-SP-Anchored Test-Time Self-Distillation (`adapt_fastpose_to_video`):** Extracts frozen pseudo-labels using a scale-calibrated Flip-TTA teacher, auto-recovers `center_keypoint_indices`, masks sub-threshold keypoints, freezes BatchNorm running stats, and briefly adapts with L2-SP parameter anchoring [18] ($\mathcal{L}_{\text{pose}} + \tfrac{\lambda}{2}\sum_p \|p - p_0\|_2^2$, $\lambda = 0.05$)—distilling multi-scale Flip-TTA accuracy into a single-pass `1.0×` ONNX student.

### 3.7 Refactored `HRNet-W32`, Cross-Architecture Distillation & Detector-Free Cascades (`FastPose v2.4`)

Auditing Annolid's prior DinoKPSEG HRNet code (`annolid/segmentation/dino_kpseg/`) resolved two latent bugs: (1) asymmetric bottom-right slicing (`[:, :, :H, :W]`) on odd feature grids, replaced with center-preserving `F.interpolate(..., mode="bilinear", align_corners=False)`; and (2) fixed `MultiStepLR` milestones `[170, 200]` that never decayed LR on shorter schedules, updated to scale proportionally while keeping exact `[170, 200]` at 210 epochs.

`FastPose v2.4` adds four capabilities unifying HRNet [19] and FastPose:
1. **Native BN-Fused `_HRNetEncoder` in `FastPoseNet`:** Wraps `timm`'s `hrnet_w32` (`29.31M`) and `hrnet_w18_small_v2` (`3.86M`), exposing `(s2, s4, s8, s16)` + `forward_stage4()` with recursive `Conv2d+BatchNorm2d` folding (post-fusion relative drift `< 1e-4`).
2. **First-Class Top-Down Engine (`annolid.pose.hrnet`):** `TopDownPoseNet` (`hrnet_w32`, multi-scale `hrnet_w18_small_v2`, `resnet18`, `shufflenet_v2`) with UDP unbiased affine crops, exact three-state gradient-masked MSE, DARK quadratic Taylor decoding [20], Flip-TTA, Hungarian-aligned memory replay (`keypoint_map`), and per-channel QDQ INT8 ONNX export.
3. **Cross-Architecture `HRNet-W32 → FastPose` Panoptic Distillation (`distill_panoptic_samples_from_topdown`):** Fills `40,554 / 65,889` (`61.6%`) of undefined (`v = -1`) 11-lab training slots using the Flip-TTA `HRNet-W32` teacher in `200.1 s` while preserving human GT bit-exact—giving single-stage `O(1)` students dense 27-kp supervision with zero test-time latency cost.
4. **Detector-Free Pure-CPU Cascades (`CascadePosePredictor`):** Replaces SuperAnimal's `41M` Faster R-CNN with a `3.34–4.64 MB` INT8 `FastPose-v2.4` detector feeding tight boxes into INT8 `FastPose-TopDown-r18`, `HRNet-W18-Small-v2`, or `HRNet-W32` refiners (zero GT boxes, zero GPU).

### 3.7 Apple Silicon MPS, CoreML, and CPU Engineering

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
| `mouse083` | **Human GT** | `1024×570`@30 | 4,881 | 2 mice (7kp CalMS21 [11]) | 280 (`0..3412`) / 20 / 100 (`3669..4880`) | Single video, `216 px` extent, **19% val `<100 px`** (`min 10.2 px`) |
| `caltech_mars` | **Multi-Sess. GT** | `1024×570` | 15,000 | 2 mice (7kp MARS [17]) | 100–400 (+48 val) / `±15` / 200 (`mars_eval_400`) | Multi-session monochrome IR, black+white strains, **4 regimes (400 mice)**: separated, close social (`min 7.8 px`), head implant + cable, curled |
| `superanimal_tvm5k` | **13-Lab Panoptic** | Mixed (`640–1280`) | 5,377 | 1–3 mice (27kp [13]) | 11-lab LOO: 3,950 tr / 200 IID; OOD: `Openfield` (54f) & `TriMouse` (161f / 483m) | Heterogeneous 4–25 kp lab vocabularies (`-1/0/2` vis), cross-lab scale & annotator shifts, 3-mouse social arenas |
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

### 5.6 External Multi-Session Caltech MARS Benchmark (`FastPose v2.2`)

To address Revision 2's within-video scope, we evaluated **FastPose v2.2** on the 15,000-frame multi-session **Caltech MARS Top-View** human-GT corpus [17] (`DOI: 10.22002/D1.2011`) using the standardized 200-frame / 400-mouse `mars_eval_400` test set (50 frames each of `standard_separated`, `close_social` [`min 7.8 px`], `head_implant` with cranial fiberoptic cables, and `curled_compact`; 200 black C57BL/6 + 200 white BALB/c mice). All training frames (`N ∈ {100, 200, 400}`) and 48 internal validation frames are sampled strictly outside a `±15`-frame guard band around every test index (`scripts/benchmark_fastpose_mars.py`, raw JSON in [`caltech_mars_fastpose_results.json`](caltech_mars_fastpose_results.json)):

| Model (`N_train`, Resolution) | Runtime / Quant | Size | FPS (b1/b8) | RMSE | p50 | PCK12 | mAP | AP50 | Rec | Swap | AUROC | Soc. RMSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SLEAP-TopDown` (`200`, `192×320`, 40ep) | PyT CPU (`8.7M`) | 33.2 MB | 12.5 / 13.9 | 86.02 | 39.18 | 13.9% | 0.000 | 0.000 | 69.0% | 46.8% | — | 93.16 |
| `FastPose-v2.2-repres` (`200`, scratch) | ORT FP32 (`1.8M`) | 6.85 MB | 31.2 / 33.6 | 68.80 | 35.29 | 21.7% | 0.008 | 0.034 | 86.0% | 15.8% | 0.612 | 61.33 |
| `FastPose-v2.2-mv3small` (`200`, pt) | ORT FP32 (`0.5M`) | 2.10 MB | 31.3 / 32.5 | 32.76 | 15.88 | 39.1% | 0.080 | 0.281 | 95.8% | 6.27% | 0.622 | 39.66 |
| `FastPose-v2.2-mv3small` (`200`, A8W8) | ORT INT8 (pt/pc) | 0.79 MB | 59.1 / 55.7 | 171.2 | 58.38 | — | 0.003 | 0.015 | 16.0% | — | — | *collapsed* |
| **`FastPose-v2.2-mv3small` (`200`, A16W8)** | **ORT A16W8 (pc)** | **1.37 MB** | 30.4 / 32.2 | 33.34 | 16.10 | — | **0.081** | 0.274 | 96.3% | — | — | *101.6% ret.* |
| `FastPose-v2.2-shufflenet` (`200`, pt) | ORT INT8 (`0.8M`) | **1.17 MB** | 60.4 / 66.9 | 32.81 | 15.33 | 41.9%* | 0.102 | 0.332 | 95.5% | 6.96%* | 0.646* | 42.77* |
| `FastPose-v2.1-r18` (`200`, `192×320`) | ORT FP32 (`3.3M`) | 12.69 MB | 30.0 / 30.8 | 26.28 | 12.25 | 49.2% | 0.165 | 0.506 | 96.5% | 4.27% | 0.650 | 30.93 |
| `FastPose-v2.2-r18` (`200`, `192×320`) | ORT FP32 (`3.3M`) | 12.69 MB | 28.3 / 29.1 | 25.56 | 10.78 | 53.3% | 0.184 | 0.502 | 96.5% | 4.27% | 0.737 | 28.79 |
| **`FastPose-v2.2-r18` (`200`, INT8)** | **ORT INT8 (pc)** | 3.33 MB | **61.2 / 65.4** | 25.45 | 10.76 | — | 0.191 | 0.516 | 96.8% | — | — | — |
| `FastPose-v2.2-r18` (`200`, Flip-TTA) | ORT FP32 TTA | 12.69 MB | — | 25.17 | 10.38 | — | 0.212 | 0.549 | 96.5% | 5.05% | — | — |
| `FastPose-v2.2-r18` (`100`, `192×320`) | ORT FP32 (`3.3M`) | 12.69 MB | 21.0 / 22.3 | 36.11 | 17.60 | 33.7% | 0.051 | 0.210 | 94.8% | 8.05% | — | 38.06 |
| `FastPose-v2.2-r18` (`400`, `192×320`) | ORT FP32 (`3.3M`) | 12.69 MB | 16.9 / 17.8 | 23.77 | 9.23 | **60.5%** | 0.262 | 0.606 | 97.5% | 4.36% | **0.812** | 24.48 |
| **`FastPose-v2.2-r18` (`400`, `192×320`)** | **ORT INT8 (pc)** | 3.33 MB | 38.2 / 41.4 | 24.37 | 9.15 | — | 0.268 | **0.623** | **97.8%** | — | — | — |
| **`FastPose-v2.2-r18` (`400`, Flip-TTA)** | ORT FP32 TTA | 12.69 MB | — | 22.97 | **8.70** | — | **0.282** | **0.626** | 97.0% | — | — | — |
| **`FastPose-v2.2-r18` (`400`, `224×384`)** | **ORT INT8 (pc)** | 3.33 MB | 39.8 / 42.7 | **22.87** | 9.46 | 58.6%* | 0.258 | 0.593 | 96.8% | **3.75%*** | 0.756* | **23.51*** |

*\*FP32 value reported alongside INT8 summary. At relaxed $\sigma=0.10$, `FastPose-v2.2-r18` (`N=400`, `192×320`) achieves **0.570 OKS mAP / 0.834 AP50** (**0.582 / 0.861** with Flip-TTA).*

![External Multi-Session Caltech MARS Benchmark](figures/fig6_caltech_mars_benchmark.png)
*Figure 6: External multi-session Caltech MARS benchmark (`mars_eval_400`, 200 frames / 400 mice) — (a) model comparison & sample scaling, (b) 4-regime median error & black/white strain gap, (c) `A16W8` quantization rescue for `MobileNetV3-Small` and per-channel INT8 retention, and (d) Active-QC outlier detection ROC curves.*

![Qualitative Multi-Session Caltech MARS Predictions](figures/fig7_mars_qualitative_fastpose.png)
*Figure 7: Representative held-out Caltech MARS frames from all four regimes comparing human GT (green dashed) against single-pass `FastPose-v2.2-r18` (`N=400`, `3.33 MB` CPU INT8) predictions.*

Key verified takeaways:
1. **Controlled v2.2 vs. v2.1 gains (`p = 0.0084`):** At `N=200`, v2.2 cuts paired per-frame error `-0.847 px` (`95% CI [-1.467, -0.292]`), median error `-12.0%` (`12.25 → 10.78 px`), and `close_social` RMSE `-2.14 px` (`30.93 → 28.79 px`), lifts strict OKS mAP `+11.2%` (`0.165 → 0.184`; `0.191` INT8), beats greedy snapping by `+2.81 pts` AP50 on `<100 px` huddles at `224×384`, and boosts Active-QC outlier detection from `AUROC = 0.650` to **`0.737` (`N=200`) and `0.812` (`N=400`, $\rho = -0.559$)**.
2. **Pretrained single-stage vs. scratch multi-session collapse:** ImageNet-pretrained `FastPose-v2.2-r18` beats fair 40-ep `SLEAP-TopDown` by `-46.24 px` (`p = 1.48e-33`) in `4.3×` less training time, reaching **`100%` recall, `0.0%` swaps, `6.93 px` p50, and `0.932` AP50** on `standard_separated` (`N=400`) and **`0.775` AP50** on `head_implant` (`224×384`).
3. **`A16W8` rescues `MobileNetV3-Small` & per-channel INT8 parity:** Legacy A8W8 collapses `MV3-Small` (`0.000`–`0.003` mAP), whereas **v2.2 `A16W8`** (`1.37 MB`) restores **`101.6%` of FP32 mAP (`0.081` vs. `0.080`, `96.3%` recall)**. On `ResNet-18` (`224×384`), per-channel INT8 (`3.33 MB`) is statistically equivalent to FP32 (`p = 0.151`) at `2.3×` CPU speedup.
4. **Critical PyTorch CPU `channels_last` bugfix:** Enforcing C-contiguity before `_max_pool_3x3_np` fixed a silent v2.1 NHWC stride bug that slashed PyTorch CPU multi-animal mAP `9.6×`, restoring exact PyTorch CPU vs. ONNX FP32 parity (`25.558 px` RMSE, `0.1836` mAP).
5. **Coat-strain & curled-posture error taxonomy:** White BALB/c mice on bright monochrome bedding incur `~1.5×` higher RMSE than black C57BL/6 mice (`28.37` vs. `18.25 px` at `N=400`), and `curled_compact` retains the highest swap rate (`9.7–11.7%`).

### 5.7 Panoptic Pretraining, Zero-Shot OOD & Continual Few-Shot Transfer on SuperAnimal-TopViewMouse-5K (`FastPose v2.3`)

We benchmarked **FastPose v2.3** on **SuperAnimal-TopViewMouse-5K** (V2, `DOI: 10.5281/zenodo.13757509`) [13] strictly following its official leave-one-out protocol: pretraining on 11 lab datasets (`3,950` train / `200` IID test frames, 27-kp vocabulary, `192×256`, `kp_stride=4`, 10 ep, balanced group sampling, Apple M2 MPS) while holding out `DLC-Openfield` (54 test frames, 4 kp), 3-mouse `TriMouse` (161 OOD frames / 483 unseen mice, 11 kp), and external `Caltech MARS` (`mars_eval_400`: 200 frames / 400 unseen mice, 7 kp). Full sanitized JSON in [`superanimal_tvm5k_fastpose_results.json`](superanimal_tvm5k_fastpose_results.json) (`scripts/benchmark_fastpose_superanimal.py`).

#### Zero-Shot OOD Transfer, Keypoint Gradient Masking, Scale Calibration & Edge INT8 (`σ = 0.10` BBox OKS)

| Model / Method (All 27-kp) | Params | Size | CPU FPS (b1/b8) | IID p50 / mAP | OF RMSE / mAP / Drop23 | TriMouse RMSE / mAP / Rec | MARS RMSE / AP50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SuperAnimal DLCRNet` [13] (ref) | ~40.0M | ~160 MB | GPU | — | — / 0.504† / — | — | — |
| `SuperMouse-r18` (`GradMask=OFF`) | 3.40M | 12.98 MB | 27.6 / 28.7 | **6.80** / **0.610** | 54.27 / 0.365 / 12.56 | 67.27 / 0.033 / 83.4% | 257.3 / 0.231 |
| `SuperMouse-shufflenet` (`GM=ON`) | **0.58M** | 2.33 MB | 83.5 / 89.5 | 9.99 / 0.439 | 38.90 / 0.479 / 0.05 | 34.52 / 0.160 / 84.3% | 143.1 / 0.268 |
| **`SuperMouse-shufflenet` (INT8)** | **0.58M** | **0.96 MB** | **107.9 / 120.7** | 10.04 / 0.436 | 41.63 / 0.464 / — | 37.06 / 0.157 / 84.1% | 148.9 / 0.259 |
| `SuperMouse-r18` (`GradMask=ON`) | 3.40M | 12.98 MB | 27.6 / 28.7 | 6.86 / 0.589 | 30.79 / 0.502 / 0.34 | 43.26 / **0.228** / 88.0% | 225.7 / 0.313 |
| **`SuperMouse-r18` (INT8 pc)** | 3.40M | 3.40 MB | 70.4 / 75.3 | 6.91 / 0.588 | 31.07 / 0.499 / — | 39.25 / 0.224 / 87.2% | 228.5 / 0.308 |
| `+ 3-Scale Spatial Pyramid` | 3.40M | 12.98 MB | — / 16.5* | — | 29.99 / 0.534 / — | 63.44 / 0.224 / **92.3%** | 228.0 / 0.374 |
| **`+ 1-Shot Scale Calib (s*)`** | 3.40M | 12.98 MB | — / **82.7*** | — | 23.07 / 0.562 / — | 43.26 / **0.228** / 88.0% | 156.2 / 0.379 |
| **`+ Unsup. Self-Distill (0 labels)`** | 3.40M | 12.98 MB | 27.6 / 28.7 | — | **16.73** / **0.575** / **0.00** | — | **83.1 / 0.448** |

*†Published bottom-up `DLCRNet` zero-shot `DLC-Openfield` mAP [13]; `Faster R-CNN + HRNet-w32` uses ~70M parameters. \*Experiment C batched `b=8` FPS (`50.4` baseline vs. `16.5` 3-scale pyramid vs. `82.7` at `s* = 0.75`).*

![SuperAnimal-TopViewMouse-5K Benchmark](figures/fig8_superanimal_tvm5k_benchmark.png)
*Figure 8: SuperAnimal-TopViewMouse-5K panoptic pretraining, continual memory replay, and external Caltech MARS transfer — (a) zero-shot OOD transfer & keypoint gradient masking ablation (`6.9×` TriMouse gain), (b) unseen-lab few-shot efficiency (`>10×` less data), (c) catastrophic forgetting elimination (`0.0/23` drop vs. `19.8/23`), and (d) external MARS transfer (`N=200` surpasses Rev. 3 `N=400` ImageNet) plus Apple M2 pure-CPU INT8 edge speed.*

#### Continual Few-Shot Transfer & Catastrophic Forgetting Across Three Unseen Labs

| Unseen Lab (Eval Split) | Method | `N_train` | RMSE | p50 | mAP | AP50 | Unann. Drop | IID 27-kp mAP / Stat |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `DLC-Openfield` (54f, 4kp, $\sigma=0.10$) | ImageNet Transfer | 10 (1%) | 94.56 | 64.98 | 0.003 | 0.012 | 1.12 / 23 | 0.000 |
| | SuperMouse Naive FT | 10 (1%) | 12.57 | **4.56** | 0.822 | 0.958 | 11.69 / 23 | 0.121 (*forgets 51%*) |
| | **SuperMouse + Replay** | **10 (1%)** | **10.40** | 5.29 | **0.833** | **1.000** | **0.00 / 23** | **0.528** (`p = 1.7e-10`) |
| | ImageNet Transfer | 50 (5%) | 61.59 | 8.76 | 0.290 | 0.404 | 1.46 / 23 | 0.002 |
| | SuperMouse Naive FT | 50 (5%) | **6.35** | **3.87** | **0.920** | **1.000** | 17.51 / 23 | 0.065 (*forgets 76%*) |
| | **SuperMouse + Replay** | 50 (5%) | 6.83 | 4.60 | 0.903 | **1.000** | **0.00 / 23** | **0.537** (`p = 1.8e-7`) |
| | ImageNet Transfer | 101 (10%) | 21.87 | 4.55 | 0.793 | 0.934 | 1.63 / 23 | 0.003 |
| | SuperMouse Naive FT | 101 (10%) | **5.17** | **4.12** | **0.968** | **1.000** | 19.78 / 23 | 0.098 (*forgets 86%*) |
| | **SuperMouse + Replay** | 101 (10%) | 6.11 | 4.34 | 0.934 | **1.000** | **0.00 / 23** | **0.499** (`p = 0.105`) |
| `TriMouse` (3 mice, Eval45, $\sigma=0.10$) | ImageNet Transfer | 7 (5%) | 68.31 | 47.49 | 0.004 | 0.039 | 2.28 / 16 | Test9 mAP `0.005` |
| | **SuperMouse + Replay** | **7 (5%)** | **23.15** | **8.35** | **0.587** | **0.980** | **1.10 / 16** | **Test9 `0.614`** (`p = 5.7e-14`) |
| | ImageNet Transfer | 15 (10%) | 64.83 | 19.98 | 0.060 | 0.392 | 1.07 / 16 | Test9 mAP `0.053` |
| | **SuperMouse + Replay** | **15 (10%)** | **20.62** | **6.31** | **0.671** | **0.990** | **0.10 / 16** | **Test9 `0.677`** (`p = 5.7e-14`) |
| | ImageNet Transfer | 76 (50%) | 20.17 | **3.87** | **0.767** | 0.990 | 1.08 / 16 | Test9 mAP `0.769` |
| | **SuperMouse + Replay** | 76 (50%) | **18.43** | 4.80 | 0.762 | **0.990** | **0.00 / 16** | **Test9 `0.770`** (`p = 0.647`) |
| `Caltech MARS` (400m, 7kp, $\sigma=0.05$) | ImageNet v2.2 (7kp) | 10 | 78.60 | 70.88 | 0.000 | 0.000 | n/a | Swaps `49.8%`, Rec `80.0%` |
| | **SuperMouse-Sliced (7kp)** | 10 | **48.23** | **14.50** | **0.098** | 0.319 | n/a | Swaps **`5.34%`** (`p = 5.3e-33`) |
| | **SuperMouse-Replay (27kp)** | 10 | 50.71 | 15.21 | 0.096 | **0.328** | **0.02 / 20** | Rec **`93.5%`**, AP50₀.₁₀ `0.726` |
| | ImageNet v2.2 (7kp) | 50 | 46.31 | 18.90 | 0.035 | 0.147 | n/a | Swaps `12.1%`, Rec `87.8%` |
| | SuperMouse-Sliced (7kp) | 50 | **26.62** | 12.33 | 0.152 | 0.470 | n/a | Swaps **`3.73%`** (`p = 1.5e-25`) |
| | **SuperMouse-Replay (27kp)** | 50 | 28.09 | **12.16** | **0.168** | **0.503** | **0.00 / 20** | AP50₀.₁₀ **`0.822`** (`≈ N=200` ImgNet) |
| | ImageNet v2.2 (7kp) | 200 | 25.55 | 10.16 | 0.228 | 0.552 | n/a | Swaps `4.02%`, Rec `96.5%` |
| | SuperMouse-Sliced (7kp) | 200 | **23.53** | **9.98** | 0.242 | 0.607 | n/a | Swaps `3.44%` (`p = 5.6e-4`) |
| | **SuperMouse-Replay (27kp)** | **200** | 24.05 | 10.01 | **0.257** | **0.618** | **0.00 / 20** | **Swaps `2.76%`**, AP50₀.₁₀ **`0.847`**‡ |

*‡At `N=200`, `SuperMouse-Replay (27kp)` surpasses Revision 3's `N=400` ImageNet `FastPose-v2.2-r18` (`0.606` AP50, `0.570` mAP₀.₁₀, `4.36%` swaps) using `2×` fewer frames while retaining all 27 panoptic keypoints.*

![Qualitative 27-Keypoint Panoptic Predictions](figures/fig9_superanimal_qualitative_and_transfer.png)
*Figure 9: Representative 25th-percentile 27-keypoint predictions from `SuperMouse-v2.3-r18` (`3.40 MB` CPU INT8 & `N=50` Replay) across IID `EPM` (`5.9 px`), zero-shot `DLC-Openfield` (`8.1 px`), zero-shot 3-mouse `TriMouse` (`20.0 px`), and external `Caltech MARS` (`11.6 px`, retaining all 20 unannotated keypoints).*

Key verified takeaways:
1. **Keypoint gradient masking prevents massive OOD collapse:** `GradMask=ON` delivers **`6.9×` higher zero-shot `TriMouse` BBox mAP** (`0.228` vs. `0.033`, `p = 1.79e-11`), cuts `DLC-Openfield` RMSE `-43.3%` (`p = 1.20e-5`) and unannotated-keypoint drops `37×` (`12.56 → 0.34/23`), matching SuperAnimal's `~40M` `DLCRNet` (`0.502` vs. `0.504`) at `12×` fewer parameters.
2. **One-shot `O(1)` scale calibration beats 3-scale pyramids at `5×` speed:** Selecting $s^* = 0.75$ cuts `DLC-Openfield` RMSE `-25.1%` (`23.07 px`, `0.562` mAP, `82.7 FPS` = `5.0×` faster than pyramid) and cuts `Caltech MARS` RMSE `-65.6 px` (`p = 7.50e-13`, `75.1 FPS` = `4.8×` faster), while safely keeping $s^* = 1.00$ on `TriMouse` huddles.
3. **`>10×` few-shot efficiency & zero forgetting:** `N=10` `SuperMouse + Replay` beats `N=101` ImageNet on `Openfield` (`0.833` vs. `0.793` mAP, `0.00/23` drop vs. `19.78/23` naive FT); `N=7` beats ImageNet `0.587` vs. `0.004` on 3-mouse `TriMouse` (`p = 5.68e-14`); and `N=200` surpasses Rev. 3 `N=400` ImageNet on external `Caltech MARS` (`0.618` vs. `0.606` AP50, `2.76%` swaps).
4. **Zero-label test-time self-distillation (Experiment E):** Distilling the calibrated (`s* = 0.75`) Flip-TTA teacher with center-index alignment and L2-SP anchoring (`λ = 0.05`, `37–39 s` CPU) cuts `Openfield` RMSE **`-45.7%` (`30.79 → 16.73 px`, `0.575` mAP, `0.00/23` drop)**, cuts `Caltech MARS` RMSE **`-63.2%` (`225.7 → 83.1 px`, `p = 6.08e-25`, swaps `21.9% → 6.0%`)** (trading recall `67.5% → 51.8%` on washed-out white BALB/c mice for `100%` precision), and cuts `arena_explore.mp4` jitter `-18.1%` and convex-hull area CV **`2.74×` (`0.1556 → 0.0567`)**.
5. **Cross-lab annotator drift in automated vocabulary matching:** Two-stage Hungarian matching recovers `2/4` `Openfield`, `5/11` `TriMouse`, and `4/7` `MARS` exact labels (every shift is to an adjacent anatomical landmark such as `ear → eye`/`ear_tip` or neighboring spine node), confirming cross-lab labeling bias and why brief replay fine-tuning (`N=10–50`) excels.
6. **Sub-megabyte edge foundation models:** Per-channel QDQ INT8 runs `SuperMouse-v2.3-r18` (`3.40 MB`) at **`70.4 / 75.3 FPS`** (`99.9%` IID mAP retention) and `SuperMouse-v2.3-shufflenet` (`0.96 MB`) at **`107.9 / 120.7 FPS`** (`99.3%` retention) on pure Apple M2 CPU.

### 5.8 Top-Down `HRNet-W32` SuperAnimal Reproduction, Cross-Architecture Distillation & Detector-Free Cascades (`FastPose v2.4`)

We evaluated our refactored `HRNet-W32` engine and `FastPose v2.4` upgrades via `scripts/benchmark_hrnet_and_fastpose_v24.py` (full JSON in [`hrnet_fastpose_v24_results.json`](hrnet_fastpose_v24_results.json)). **Exact COCO OKS Alignment Note:** Auditing `scripts/benchmark_fastpose_superanimal.py` exposed a `2×` denominator typo in Revision 4's `bbox_oks_map_010` helper (`4 * area * σ²` instead of official `pycocotools` `2 * area * (2σ)² = 8 * area * σ²`). Fixing it via `annolid.domain.pose_metrics.oks_from_squared_error` and re-scoring cached `FastPose v2.3` checkpoints places every method below on the exact `pycocotools` / Ye et al. Table S1 metric:

| Paradigm / Model | Params | Size (MB) | CPU Speed (b8) | IID p50 / mAP | OF RMSE / mAP | TriMouse (161f) Dir / Hung (p50) | MARS AP50 / RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Ye et al. Table S1* `DLCRNet` / `HRNet-W32` (210ep GPU) | 40 / 29.3M | ~160 / 112 | GPU | — | 14.3 / 4.88 · 0.504 / **0.952** | `0.761` (Test9 ZS, 9.01 px) | — |
| *Ye et al. Table S1* `HRNet-W32` Replay (1% OF / 1% TriM) | 29.3M | ~112 | GPU | — | 2.38 / **0.996** | `0.903` (Replay, 5.85 px) | — |
| **Annolid `HRNet-W32` (10ep MPS, FP32)** | 29.31M | 109.0 | 8.9 c/s | **3.21 / 0.963** | 9.87 / 0.945 | 0.595 / **0.891**† (**4.94 px**) | 0.479 / 59.98 |
| **Annolid `HRNet-W32` (INT8 pc)** | 29.31M | 28.5 | 28.4 c/s | — | **8.95 / 0.952** | — | — |
| ↳ `+ 1% (N=10) OF / 5% (N=7) TriM Replay` | 29.31M | 109.0 | — | IID27 `0.928` | **6.06 / 0.992** | **0.935** Test9 / **0.977** Eval45 (3.6 px) | — |
| `FastPose-TopDown-r18` (12ep, INT8) | **3.45M** | **3.40** | 120.4 c/s | 3.50 / 0.947 | 10.28 / **0.952** | 0.520 / 0.805 (5.49 px) | 0.438 / 64.39 |
| **`HRNet-W18-Small-v2` TD (10ep, INT8)** | 3.88M | 4.30 | **123.8 c/s** | 3.53 / 0.945 | 9.97 / 0.949 | 0.588 / 0.862 (5.25 px) | **0.569 / 56.03** |
| `FastPose-v2.3-shufflenet` (1-Stage S4, INT8) | **0.58M** | **0.96** | **120.7 FPS** | 9.99 / 0.541 | 38.90 / 0.678 | 0.362 / 0.543 (10.95 px) | 0.268 / **143.1** |
| `FastPose-v2.3-r18` (1-Stage S4, INT8) | 3.40M | 3.40 | 75.3 FPS | 6.86 / 0.680 | 30.79 / 0.682 | 0.437 / **0.624** (8.97 px) | 0.313 / 225.7 |
| `FastPose-v2.4-r18` (1-Stage S2, Sparse GT) | 3.33M | 3.34 | 56.1 FPS | **6.05** / 0.714 | 54.04 / 0.601 | 0.379 / 0.524 (11.45 px) | 0.185 / 258.4 |
| `FastPose-v2.4-r18` (1-Stage S2, **HRNet Distilled**) | 3.33M | 3.34 | 58.3 FPS | 6.30 / 0.711 | 43.49 / 0.684 | 0.438 / 0.591 (8.11 px) | 0.302 / 209.3 |
| **`FastPose-v2.4-HRNet18s` (1-Stage, Distilled, INT8)** | 4.30M | 4.64 | 58.5 FPS | 6.18 / **0.806** | **28.17 / 0.707** | **0.438** / 0.606 (**7.33 px**) | **0.352** / 146.9 |
| `Cascade: FP-v2.4-r18 INT8 → FP-TD-r18 INT8` | 6.78M | **6.74** | **17.1 FPS** | 3.66 / 0.914 | 37.76 / 0.864 | 0.455 / 0.676 (5.30 px) | 0.407 / 183.4 |
| `Cascade: FP-v2.4-r18 INT8 → HRNet-W18s INT8` | 7.21M | 7.64 | 15.6 FPS | 3.73 / 0.919 | 39.26 / 0.874 | 0.480 / 0.704 (5.28 px) | 0.438 / 179.0 |
| **`Cascade: FP-v2.4-H18s INT8 → HRNet-W18s INT8`** | 8.18M | 8.94 | 14.6 FPS | 3.68 / 0.926 | 20.88 / 0.908 | 0.475 / 0.694 (5.40 px) | **0.446 / 155.4** |
| **`Cascade: FP-v2.4-H18s INT8 → HRNet-W32 INT8`** | 33.61M | 33.19 | 7.0 FPS | **3.27 / 0.938** | **17.74 / 0.929** | **0.478 / 0.705** (**4.92 px**) | **0.446** / 156.7 |

*†On official 9-frame `TriMouse Test9`, Annolid `HRNet-W32` reaches `0.584` direct / **`0.831` zero-leakage Hungarian** mAP (`p50 = 4.98 px`, beating Ye et al.'s `0.761`).*

![HRNet-W32 Reproduction, FastPose v2.4 Distillation & Pure-CPU Pareto Frontier](figures/fig10_hrnet_repro_and_fastpose_v24.png)
*Figure 10: (a) Exact `pycocotools` COCO OKS mAP (`σ=0.10`) comparing Ye et al. Table S1 against Annolid `HRNet-W32`, compact `HRNet-W18-Small-v2` Top-Down (`123.8 c/s` INT8), and detector-free pure-CPU cascades; (b) controlled single-stage `FastPose v2.3 → v2.4` distillation ablation; (c) pure Apple M2 CPU INT8 accuracy-vs-throughput Pareto frontier (zero GPU); (d) inter-lab V2 `TriMouse` spine/tail slot shift & zero-leakage Hungarian matching proof across all 483 mice.*

Key verified takeaways:
1. **SuperAnimal `HRNet-W32` reproduction in 10 epochs + MPS `fp32` speed rule:** On Apple M2 MPS, `fp32` trains **`25%–45%` faster than `fp16`/`bf16` autocast** due to BatchNorm cast barriers (`1,860` vs. `2,502–2,700 ms/step`). In 10 epochs, Annolid `HRNet-W32` reaches **`0.963` IID mAP (`p50 = 3.21 px`)**, reproduces Ye et al. Table S1 on `DLC-Openfield` (**`0.945` FP32 / `0.952` INT8** vs. `0.952`; **`0.992`** after 1% `N=10` replay in `77 s`), and compresses `3.8×` to **`28.5 MB` INT8 @ `28.4 crops/s`** (`3.2×` CPU speedup, `100.7%` retention).
2. **V2 `TriMouse` spine/tail slot shift & Hungarian-aligned replay:** Per-lab auditing proved V2 `TriMouse` shifts six spine/tail labels posteriorly (`neck→mid_back`, `mid_back→mid_backend`, `mouse_center→mid_backend2`, `mid_backend→mid_backend3`, `tail1→tail2`, `tail2→tail5`). Zero-leakage Hungarian matching on 7 train frames lifts `HRNet-W32` from `0.595 → 0.891` All161 (`0.831` Test9, `p50 18.05 → 4.94 px`, beating `0.761`), and initializing 5% (`N=7`) replay with that `keypoint_map` lifts `TriMouse` replay from `0.772` to **`0.935` Test9 / `0.977` Eval45** (`p50 = 3.60 px`, beating `0.903` in `96 s`).
3. **Lightweight Top-Down outperforms `HRNet-W32` on external `Caltech MARS` at `4.4×` CPU speed:** `HRNet-W18-Small-v2` Top-Down (`3.88M`, `4.30 MB` INT8 @ `123.8 c/s`) matches `HRNet-W32` on `Openfield` (`0.949`) and surpasses it by **`+9.0 pts` AP50** on unseen `Caltech MARS` (`0.569` vs. `0.479`, `56.03` vs. `59.98 px` RMSE).
4. **Cross-arch distillation cures stride-2 sparsity & lifts single-stage `FastPose v2.4`:** `HRNet-W32` distillation (`61.6%` missing slots filled, zero extra inference cost) reverses stride-2 OOD overfitting (`TriMouse p = 4.72e-15`, `MARS p = 8.83e-6`), and combining it with native 4-branch `hrnet_w18_small_v2` (`4.64 MB` INT8 @ `58.5 FPS` pure CPU) lifts single-stage IID **`0.680 → 0.806` (`+12.6 pts`)**, `Openfield` to **`0.707`** (`+20.3 pts` above `40M` `DLCRNet`), and cuts `TriMouse`/`MARS` RMSE by `-36%` to `-49%`.
5. **Detector-free pure-CPU INT8 cascades replace `41M` Faster R-CNN:** `FastPose-v2.4-H18s INT8 → HRNet-W18s INT8` (`8.94 MB @ 14.6 FPS` pure CPU) reaches **`0.926` IID, `0.908` `Openfield`, `0.694` Hungarian `TriMouse`, and `0.446` MARS AP50**; upgrading to `HRNet-W32 INT8` (`33.2 MB @ 7.0 FPS` pure CPU) reaches **`0.938` IID (`p50 = 3.27 px`), `0.929` `Openfield`, and `0.705` Hungarian `TriMouse` (`p50 = 4.92 px`)** with zero GT boxes and zero GPU.

### 5.9 Data-Quality Case Study: Upstream Mask Drift in `fly2`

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
| Single animal, CPU laptop | `shufflenet_v2` | ORT INT8 pc (`0.9 MB`) | **141–162** |
| Insect / tiny ROI, CPU | `mobilenet_v3_small` | FP32 or **A16W8** (`1.4 MB`) | **80–101** |
| Multi-animal, Apple Silicon | `resnet18` | CoreML (`b=8`) / MPS | **55–81** |
| Multi-animal, CPU-only | `resnet18` | ORT INT8 pc (`3.3 MB`) | **38–65** |
| **Panoptic 27-kp, CPU edge** | `v2.3-shufflenet` | **ORT INT8 (`0.96 MB`)** | **108–121 FPS** |
| **Panoptic 1-stage, peak** | `v2.4-hrnet18s` | **ORT INT8 (`4.64 MB`)** | **54–59 FPS** |
| **Detector-free cascade, CPU** | `FP-H18s → TD-H18s` | **ORT INT8 (`8.94 MB`)** | **14.6 FPS** |
| **Top-Down fast refiner** | `HRNet-W18s TD` | **ORT INT8 (`4.30 MB`)** | **123.8 c/s** |
| **Top-Down peak teacher** | `HRNet-W32 TD` | **ORT INT8 (`28.5 MB`)** | **28.4 c/s** |

```bash
# 1. Continual few-shot fine-tuning with memory replay (v2.3)
annolid-run train fast_pose \
  --data dataset/ --output run_dir/ \
  --init-weights supermouse_v23_r18/best.pt \
  --init-mode finetune --memory-replay \
  --replay-threshold 0.55 --epochs 25 --device mps

# 2. Video inference (1-shot scale cal or spatial pyramid)
annolid-run predict fast_pose \
  --weights run_dir/best_int8_pc.onnx --input video.mp4 \
  --out preds/ --backend onnx --temporal-smooth \
  --spatial-pyramid 0.75,1.0,1.25

# 3. Direct video benchmark (temporal split)
annolid-run benchmark-pose \
  --video video.mp4 --tracking-csv track.csv \
  --output-dir bench/ --input-size auto \
  --device mps
```

---

## 7. Limitations, Threats to Validity, and Future Work

1. **Cross-species scope & multi-view generalization:** Revision 4 resolves Revision 3's top-view foundation-model limitation by benchmarking 13-lab `SuperAnimal-TopViewMouse-5K` (including 3-mouse `TriMouse` and zero-shot/few-shot transfer onto external `Caltech MARS`). Extending panoptic pretraining to side-view quadrupeds (`SuperAnimal-Quadruped-80K`, 39 kp) and multi-species insect/avian corpora while replacing silhouette-derived `OFT_54`/`fly2` targets with human labels remains future work.
2. **Extreme close contact, white-coat contrast, and unsupervised recall trade-off:** While v2.2/v2.3 panoptic transfer cuts `Caltech MARS` swaps to `2.76%` at `N=200`, zero-label self-distillation on washed-out white BALB/c mice trades recall (`67.5% → 51.8%`) for precision (`100%`) until `N ≥ 10` target labels are added, and curled postures retain the highest swap rate. Coat-contrast normalization, short-gap temporal interpolation, and appearance re-ID embeddings are our next priority.
3. **Cross-lab anatomical definition drift & heavy-tail flips:** Experiment B shows that identically named keypoints (`left_ear`, `neck`) drift to adjacent landmarks across labs, bounding pure zero-shot precision without `N=10–50` replay frames. Incorporating semi-supervised unlabeled video consistency [15] and confidence-weighted RTS/EKS smoothing is a natural next step.
4. **Quantization speed vs. range & cross-vendor hardware:** While `A16W8` rescues `MobileNetV3-Small` (`101.6%` mAP retention at `1.37 MB`), it runs at FP32 speed on ARM64 CPU; QAT is still needed for fast A8W8 on SE/Hardswish encoders, and profiling beyond Apple Silicon M2 (NVIDIA TensorRT, x86 AVX-512/VNNI) remains future work.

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
13. S. Ye et al., "SuperAnimal pretrained pose estimation models for behavioral analysis," *Nature Communications*, vol. 15, art. 5165, 2024 (`arXiv:2203.07436`; TopViewMouse-5K V2 DOI: `10.5281/zenodo.13757509`).
14. T. Jiang et al., "RTMPose: Real-time multi-person pose estimation based on MMPose," *arXiv:2303.07399*, 2023.
15. D. Biderman et al., "Lightning Pose: improved animal pose estimation via semi-supervised learning, Bayesian ensembling and cloud-native open-source tools," *Nature Methods*, vol. 21, pp. 1316–1328, 2024.
16. D. Maji et al., "YOLO-Pose: Enhancing YOLO for multi person pose estimation using object keypoint similarity loss," in *CVPRW*, 2022.
17. C. Segalin et al., "The Mouse Action Recognition System (MARS) software pipeline for automated analysis of social behaviors in mice," *eLife*, vol. 10, e63720, 2021 (top-view dataset DOI: 10.22002/D1.2011).
18. X. Li, Y. Grandvalet, and F. Davoine, "Explicit inductive bias for transfer learning with convolutional networks," in *ICML*, 2018.
19. J. Wang et al., "Deep high-resolution representation learning for visual recognition," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 43, no. 10, pp. 3349–3364, 2021.
20. F. Zhang et al., "Distribution-aware coordinate representation for human pose estimation (DARK)," in *CVPR*, 2020.
