# Annolid FastPose: Hardware-Aware Single-Stage Sub-Pixel Animal Pose Estimation and Temporal Tracking on Apple Silicon MPS, CoreML, and CPU

**Author:** Annolid Engineering & Research Team · **System:** Annolid FastPose + Top-Down HRNet-W32 + Cutie Pose ID Audit (`annolid.pose`, `annolid.postprocessing`) · **Date:** December 2026

> **Compiled PDF:** [`annolid_fastpose.pdf`](annolid_fastpose.pdf) | **LaTeX Source:** [`annolid_fastpose.tex`](annolid_fastpose.tex) | **Within-Video Metrics:** [`benchmark_results.json`](benchmark_results.json) | **Caltech MARS Metrics:** [`caltech_mars_fastpose_results.json`](caltech_mars_fastpose_results.json) | **SuperAnimal Metrics:** [`superanimal_tvm5k_fastpose_results.json`](superanimal_tvm5k_fastpose_results.json) | **HRNet-W32 & Cascade Metrics:** [`hrnet_fastpose_v24_results.json`](hrnet_fastpose_v24_results.json) | **CalMS21 Cutie Pose ID Metrics:** [`calms21_cutie_pose_id_results.json`](calms21_cutie_pose_id_results.json) | **Review Hardening Metrics:** [`review_hardening_results.json`](review_hardening_results.json)

---

## Abstract

Markerless animal pose estimation and multi-animal identity tracking are foundational to quantitative behavioral neuroscience, yet deploying mainstream UNet, heavy two-stage, or `40M–70M` foundation pipelines on modest laboratory annotation budgets (`10–400` frames) and Apple Silicon workstations exposes recurring bottlenecks: `O(1 + N)` multi-animal scaling, bimodal global soft-argmax tail-pull bias, close-contact peak merging, cross-lab vocabulary forgetting, hybrid `4P+4E` CPU OpenMP stalls, and motion-only social track fragmentation. We present **Annolid FastPose** alongside a unified BN-fused **Top-Down `HRNet-W32` / Cascade engine** (`annolid.pose.hrnet`) and a **Cutie mask-guided pose identity auditing and cleaning framework** (`annolid.postprocessing`).

Evaluated under leak-free splits across synthetic scenes, three laboratory recordings (`mouse083`, `OFT_54`, `fly2`), the `15,000`-frame multi-session **Caltech MARS** corpus, and the 13-lab panoptic **SuperAnimal-TopViewMouse-5K** benchmark under exact `pycocotools` COCO OKS ($\sigma = 0.10$), our system integrates local-window soft-argmax decoding (`0.001 → 0.640` `OFT_54` mAP), adaptive Voronoi close-contact targets with Hungarian snapping, Apple Silicon P-core pinning and `A16W8`/INT8 quantization (`0.96–4.64 MB`, `58.5–161.6 FPS` pure CPU), and three-state gradient-masked panoptic pretraining with zero-forgetting memory replay. Our 10-epoch Apple M2 `HRNet-W32` reproduces SuperAnimal Table S1 (**`0.952`** INT8 `DLC-Openfield`; **`0.891`** zero-leakage Hungarian `TriMouse`; **`0.935–0.992`** few-shot replay), cross-architecture distillation lifts single-stage `FastPose-v2.4-HRNet18s` (`4.64 MB` INT8, `58.5 FPS` CPU) to **`0.806` IID and `0.707` `Openfield` mAP**, and detector-free pure-CPU INT8 cascades reach **`0.908–0.929` `Openfield`** with zero GPU or ground-truth boxes. Finally, anchoring full-session `4,881`-frame CalMS21 `mouse083` predictions (**`54.5 FPS` pure-CPU INT8**) to pure-NumPy **Cutie COCO RLE masks** (`7.5 s` scan) lifts global MOT IDF1 from **`47.6%`** (`Motion-Only + filter-pose`, 18 fragments) to **`98.6%`** (`2` semantic tracks, `8` CLEAR-MOT IDSW, `0.803` OKS mAP, `18.47 px` RMSE), while priority-ranked span triage captures `87.5%` of residual ID errors within the top 15 spans (`65.1×` compression) and recovers `100%` IDF1 in one `Swap forward` click on controlled identical-coat mask swaps.

---

## 1. Introduction

Markerless pose estimation and multi-animal identity tracking underpin quantitative behavioral neuroscience across dyadic social interaction arenas, top-down open-field assays, and high-speed tethered insect preparations. While pioneering frameworks such as SLEAP [1], DeepLabCut [2, 12], and Lightning Pose [15] transformed behavioral analysis, deploying pose models on everyday laboratory Apple Silicon workstations and modest annotation budgets (~100–300 frames) still exposes five recurring engineering and algorithmic bottlenecks:

1. **Two-stage multi-animal scaling and training cost.** Top-down pipelines train and run two independent networks (centroid detection plus per-animal centered-crop inference), scaling latency as `O(1 + N)` with animal count `N` and requiring long MSE schedules (80–100+ epochs) on small datasets.
2. **Bimodal global soft-argmax bias.** Coordinate-expectation heads (DSNT [3] and full-axis SimCC [4]) assume unimodal distributions; on symmetric top-down rodents, weak secondary mass at the opposite body end pulls predicted keypoints sharply inward into the torso.
3. **Spatial memorization and CoreML fragmentation.** Dynamic CoordConv ops overfit absolute pixel positions on tethered preparations (`fly2`) and break Apple CoreML lowering, while naive depthwise `5×5` blocks stall Apple MPS backward kernels.
4. **Hybrid-core CPU scheduling regressions.** Default multi-threading on Apple Silicon's asymmetric `4P+4E` CPU stalls fast Performance cores behind Efficiency cores at OpenMP synchronization barriers, obscuring regimes where pure CPU outperforms both MPS and CoreML.
5. **Annotation-to-training friction and hidden label drift.** Real Annolid projects store annotations directly beside `.mp4` files as LabelMe `.json` or `*_annotations.ndjson` polygons, where random frame splits conceal progressive upstream mask-tracker drift.

### Summary of Contributions

- **Unified Single-Stage Architecture (`FastPoseNet`):** One-pass single- and multi-animal network across six pluggable BN-fused backbones (`repres`, `resnet18`, `shufflenet_v2`, `mobilenet_v3_small`, plus native 4-branch `hrnet_w18_small_v2` and `hrnet_w32`; fusion drift `< 5e-4`) scaling `O(1)` up to `5.49×` faster than two-stage top-down at `N=20`, with sparse active-cell MPS bone-vector loss (`62–100 ms/step` faster on 27-kp skeletons).
- **Refactored `HRNet-W32` Engine, SuperAnimal Reproduction & Detector-Free Cascades (`annolid.pose.hrnet`):** Fixes two latent HRNet bugs in Annolid's DinoKPSEG wrapper (asymmetric bottom-right slicing and unscaled `MultiStepLR` milestones), implements a first-class BN-fused `TopDownPoseNet` (`hrnet_w32`, `hrnet_w18_small_v2`, `resnet18`, `shufflenet_v2`) with UDP affine crops, DARK Taylor decoding [20], Flip-TTA, Hungarian-aligned memory replay, and QDQ INT8 CPU export—reproducing Ye et al. Table S1 (`0.952` `Openfield`, `0.891` Hungarian `TriMouse`, `0.901 ± 0.009` to `0.992` few-shot replay) and replacing `41M` Faster R-CNN with `8.94–33.2 MB` pure-CPU INT8 cascades (`0.908–0.929` `Openfield`, zero GT boxes).
- **Cross-Architecture `HRNet-W32 → FastPose` Panoptic Distillation:** Fills `61.6%` (`40,554/65,889`) of undefined 11-lab panoptic slots with Flip-TTA `HRNet-W32` pseudo-labels while preserving human GT bit-for-bit, curing stride-2 OOD sparsity overfitting (`TriMouse p = 4.7e-15`, `MARS p = 8.8e-6`) and lifting single-pass `FastPose-v2.4-HRNet18s` (`4.64 MB` INT8 @ `58.5 FPS` pure CPU) to `0.806` IID and `0.707` `Openfield` mAP with zero test-time latency cost.
- **Panoptic Pretraining, Memory-Replay Fine-Tuning & Zero-Label Adaptation:** Implements exact three-state keypoint gradient masking, frozen-teacher memory-replay continual fine-tuning (`0.0/23` unannotated drop vs. `19.8/23` naive FT), automatic per-keypoint head-channel slicing, two-stage Hungarian vocabulary matching, one-shot `O(1)` scale auto-calibration (`4.8×–5.0×` faster than 3-scale spatial pyramids), and L2-SP-anchored test-time self-distillation (`-45.7%` `DLC-Openfield` and `-63.2%` Caltech MARS RMSE with zero target labels).
- **Close-Contact Multi-Animal Training, Local-Window Soft-Argmax & Apple Silicon Engineering:** Proves and eliminates bimodal global soft-argmax tail-pull bias (`0.001 → 0.640` `OFT_54` mAP; verified on human-GT `DLC-Openfield`), adds adaptive close-contact targets, Voronoi saddle carving, Hungarian snapping, Pose-OKS NMS, P-core CPU pinning, `A16W8` quantization rescue for `MobileNetV3-Small` (`101.6%` retention), and 14-lab human-GT benchmarking.
- **Cutie Mask-Guided Pose ID Auto-Correction, Orphan-Guarded Chimera Rescue & Post-ID Cleaning (`annolid.postprocessing`):** Bridges FastPose's rapid single-stage keypoint inference with Cutie VOS [21] whole-animal mask memory via pure-NumPy tight-cropped COCO RLE geometry, multi-cue Hungarian alignment with pairwise swap margins, ranked `AuditSpan` triage (`65.1×` compression, `87.5%` residual ID-error capture in the top 15 spans), collision- and orphan-guarded chimera rescue (`0` silent overwrites, `0` orphan stubs), dynamic `PoseSchema.keypoints` suffix resolution, and post-ID `filter-pose` cleaning (raising global MOT IDF1 [26] from `47.6%` to `98.3%–98.6%` at `54.5 FPS` pure-CPU INT8).

---

## 2. Related Work

- **Animal Pose Frameworks:** DeepLabCut [2] and multi-animal DLC (maDLC / DLC 3.0) [12] established transfer learning from ImageNet ResNets/HRNets with stride-4 transposed convolutions, location refinement (`locref`), and bottom-up/top-down assembly, extended by foundation models such as SuperAnimal [13]. SLEAP [1] popularized compact UNets with both bottom-up Part Affinity Fields and two-stage top-down centroid+crop inference (and modern PyTorch `sleap-nn` backbones). Lightning Pose [15] introduced semi-supervised spatiotemporal/PCA priors, unimodal heatmap losses, and Ensemble Kalman Smoothing (EKS) to suppress heavy-tail outliers. In general computer vision, CenterNet [9], YOLO-Pose [16], and RTMPose [14] (lightweight CNN + 1D SimCC [4]) demonstrated single-stage efficiency. Annolid FastPose bridges these lines specifically for Annolid's video-direct workflows and Apple Silicon hardware.
- **Sub-Pixel Decoding & Compact Backbones:** Global soft-argmax (DSNT [3] and full-axis SimCC [4]) degrades whenever symmetric silhouettes create secondary modes; Section 3.4 formalizes this bias and resolves it via local-window expectation. RepVGG [8], ShuffleNetV2 [6], and MobileNetV3 [7] target mobile FLOPs/MACs, yet Apple Silicon execution deviates sharply from FLOP counts due to MPS depthwise backward stalls, CoreML subgraph fragmentation, and `4P+4E` CPU OpenMP barriers.
- **Multi-Animal Visual Identity Tracking & Mask–Pose Fusion:** Motion-only pose linkers (Hungarian centroid/keypoint matching in SLEAP [1], maDLC [12], and AlphaTracker [24]) fragment across occlusions and close social huddles because keypoints alone discard long-term visual appearance. Visual identity trackers address this via whole-animal convolutional re-identification (`idtracker.ai` [22], `TRex` [23]), appearance-guided detection-plus-pose pipelines (`MARS` [17], `AlphaTracker` [24]), or modern memory-bank video object segmentation (`Cutie` [21], `SAM 2` [25]). Rather than retraining an end-to-end appearance re-ID network per session, Annolid decouples fast single-stage pose estimation from long-horizon VOS mask memory: exact pure-NumPy RLE mask geometry anchors pose tracks, isolates close-contact chimeras, and routes only low-margin or suspect frames into a priority-ranked human audit queue evaluated under standard multi-object tracking IDF1 [26].

---

## 3. Architecture and Methodology

### 3.1 FastPoseNet Dual-Resolution Architecture

![Annolid FastPose Architecture](figures/fig1_architecture.png)
*Figure 1: Annolid FastPose architecture — video-direct input with orientation-adaptive augmentation, pluggable BN-fused 4-stage encoder pyramid with stride-16 SPPF global context, shift-equivariant dual-resolution FPN (zero CoordConv, static 2× bilinear upsampling for CoreML), unified single- and multi-animal heads, and temporal tracking.*

A pluggable 4-tap encoder pyramid `(s2, s4, s8, s16)` feeds a shift-equivariant dual-resolution FPN producing stride-4 context features (`p4`) and stride-2 localization features (`p2`):

| Backbone (`--backbone`) | Params (7kp Multi / 5kp Single) | Primary Hardware Sweet Spot |
| --- | ---: | --- |
| `repres` (`nano`) | `1.81M` / `1.72M` | Offline scratch training; MPS & CoreML |
| `resnet18` (`pretrained`) [5] | `3.32M` / `3.18M` | Peak real-video accuracy (CoreML / CPU INT8) |
| `shufflenet_v2` (`pretrained`) [6] | `0.55M` / `0.50M` | **Fastest CPU + MPS** (`114–253 FPS` CPU) |
| `mobilenet_v3_small` (`pretrained`) [7] | `0.32M` / `0.27M` | Ultra-compact CPU FP32 / A16W8 (`80–101 FPS` CPU) |
| `hrnet_w18_small_v2` (`pretrained`) [19] | `4.30M` (27kp) | **Peak 1-stage panoptic** (`58.5 FPS` CPU INT8) |
| `hrnet_w32` (`pretrained`, TD) [19] | `29.31M` (TD) | **Peak Top-Down / Teacher** (`28.4 crops/s` INT8) |

**Shift-Equivariant FPN with Optional SPPF.** Removing v1's CoordConv channels eliminated both tethered spatial memorization (`fly2`) and CoreML dynamic `Range`/`Expand` crashes (`error -1`). Static `scale_factor=2.0` bilinear upsampling keeps CoreML lowering clean, while toggleable stride-16 `SPPFBlock` (`use_sppf`, three `5×5` max-pools) expands receptive fields for wide-body rodents.

### 3.2 Exact Structural Reparameterization and Conv+BN Fusion

At inference (`fuse_for_inference()`), every `RepConvBlock` parallel `3×3 + 1×1 + BN` branch [8], `ConvBNAct` module, and sequential `(Conv2d, BatchNorm2d)` encoder pair is algebraically folded into a single biased convolution:

$$\gamma' = \frac{\gamma}{\sqrt{\sigma^2 + \epsilon}}, \quad W_{\text{fused}} = W \odot \gamma', \quad b_{\text{fused}} = (b - \mu)\gamma' + \beta$$

$$W_{\text{rep}} = W_{3\times3,\text{fused}} + \operatorname{Pad}_1(W_{1\times1,\text{fused}}), \quad b_{\text{rep}} = b_{3\times3,\text{fused}} + b_{1\times1,\text{fused}}$$

Automated unit tests confirm post-fusion max numerical drift `< 1e-4` across all six backbones (compact and HRNet encoders) in single and multi modes.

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

FastPose tightens the scale-normalized `center_offsets` Smooth-$L_1$ transition from $\beta = 0.03$ to $\beta = 0.012$, supervises `kp_offsets` across a nearest-owner `3×3` neighborhood around each keypoint cell, adapts close-contact center/keypoint Gaussian sigmas ($\sigma_i \in [0.75, 1.6]$, $\sigma_{k,i} \in [0.85, 1.45]$) with Voronoi center-valley carving ($0.25\times$ attenuation on midpoint saddle cells), and applies non-linear gamma jitter ($\gamma = e^u, u \sim \mathcal{U}[-0.25, 0.25]$) for monochrome infrared exposure robustness.

### 3.4 Bimodal Soft-Argmax Tail-Pull Bias and Local-Window Decoding

With global soft-argmax decoding on `OFT_54`, `FastPose-v2-r18` reached `86.3%` PCK@8px yet only `0.001` OKS mAP and `4.28 px` median error. Under a symmetric-body mixture $p(u) = (1 - \alpha)\,p_{\text{true}}(u) + \alpha\,p_{\text{opp}}(u)$ separated by body length $L = \|\mu_{\text{opp}} - \mu_{\text{true}}\|$, global soft-argmax suffers a deterministic inward bias even when the primary peak is exact:

$$\|\mathbb{E}_p[u] - \mu_{\text{true}}\| = \alpha\,\|\mu_{\text{opp}} - \mu_{\text{true}}\| = \alpha L$$

On a `60 px` mouse ($L \approx 50\text{ px}$), just $\alpha = 0.15$ tail mass drags the decoded nose **`7.5 px` inward** (Supplementary Figure S1b).

**Local-Window Peak Soft-Argmax.** FastPose keeps global DSNT/SimCC during training for smooth gradients, but decodes at inference strictly inside local neighborhoods: (1) `5×5` softmax expectation around $\arg\max Z_{\text{hm}}$ ($\hat{p}_{\text{2D}}$); (2) 9-bin local 1D SimCC softmax expectation ($\hat{p}_{\text{1D}}$); and (3) `0.5 / 0.5` fusion whenever $\|\hat{p}_{\text{1D}} - \hat{p}_{\text{2D}}\|_2 \le 6.0\text{ px}$ (else $\hat{p}_{\text{2D}}$).

**Multi-Animal Linear-Affinity Hungarian Snap & Pose-OKS NMS.** Stride-4 center proposals (pre-NMS `4.5 px`) predict rough keypoints $r_{i,k} = (c_i + \Delta c_{i,k} + 0.5)s_c$ and affinity scores $A(i,k,g) = H_k(g)\exp(-\|g s_k - r_{i,k}\|_2^2 / 2\sigma_{\text{snap}}^2)$ to stride-2 `kp_hm` peaks within $R_{\text{snap}} = 18\text{ px}$. Replacing greedy sequential claiming with a globally optimal per-keypoint rectangular Hungarian assignment (`solve_linear_assignment`) maximizes $\sum_i A(i,k,g_i)$ with $0$-affinity unmatched slots and minimum affinity floor $\max(0.05, 0.25\,\tau_{\text{kp}})$, followed by occlusion-safe soft sharing ($\lambda_{\text{claim}} = 0.25$ within $0.65 R_{\text{snap}}$), power-sharpened ($H_k^2$) `3×3` local centroid + offset blending, and **Pose-OKS duplicate NMS** ($\text{OKS} \ge 0.70$). Both `decode_multi_animal` and `_decode_multi_np` share one C-contiguous implementation, eliminating an earlier PyTorch CPU `channels_last` NHWC stride bug in `_max_pool_3x3_np`. Optional symmetry-safe Flip-TTA averages original and horizontally flipped predictions after permuting L/R pairs.

### 3.5 Video-Direct Pipeline, Auto-Augmentation, and Temporal Tracking

- **Zero-Extraction Loading & Mask-to-Pose:** `load_video_pose_samples` reads LabelMe `.json` or `*_annotations.ndjson` directly beside `.mp4` files. For 3-tagma insect masks, distance-transform capsules yield 5 chirality-free landmarks; for single-silhouette rodents (`OFT_54`), full-timeline `cv2.moments` (~`0.15 s` for 14k frames) + 2-state Viterbi DP anchors orientation to locomotion velocity (`100%` moving-frame alignment).
- **Aspect-Preserving Sizing & Training-Split Auto-Augmentation:** `recommend_input_size` preserves native aspect ratios (`1024×570 → 224×384`). `adapt_augment_config_for_samples` computes circular resultant length $R = |\frac{1}{M}\sum e^{i\theta_m}|$ strictly on the training split: free-roaming arenas ($R < 0.65$) keep `±180°` rotation/flips; tethered setups ($R \ge 0.65$) disable vertical flips and restrict rotation to `≤ 40°` with `0.15` shift jitter.
- **Temporal Tracking & Smoothing (`annolid.pose.temporal`):** `link_pose_tracks_hungarian` links detections via velocity-extrapolated Hungarian matching. `smooth_pose_dataset_temporal` applies gap-safe One-Euro filtering [10] ($f_{c,\min}=3.5\text{ Hz}, \beta=0.08$, reset across gaps `>4`) with optional confidence weighting ($f_{c,\min}$ scaled by $0.4 + 2.8 s^2$) and an opt-in 2-state global Viterbi heading smoother (`correct_pose_heading_flips_viterbi`, default `False`, evaluated in Supplementary Section S3.1).

### 3.6 Panoptic Pretraining, Continual Replay & Test-Time Self-Distillation

Building on the SuperAnimal paradigm [13] while preserving single-pass `O(1)` edge deployment, `annolid.pose.panoptic` introduces six mechanisms:

1. **Three-State Keypoint Gradient Masking & Core-Body Centers:** Heterogeneous multi-lab datasets distinguish *undefined* keypoints (`v = -1`) from *defined-but-occluded* (`v = 0`) and *annotated* (`v = 2`). Per-sample `defined_mask` zeroes gradients strictly on undefined channels across `penalty_reduced_focal_loss`, `center_kp_vis`, and `center_offsets` while preserving negative-background supervision on occluded landmarks. `center_keypoint_indices` computes animal centers exclusively from 21 head/torso landmarks (excluding `tail1..tail_end`), and inverse-frequency group sampling ($w_g \propto n_g^{-0.5}$) balances labs.
2. **Sparse Active-Cell MPS Bone-Vector Optimization:** Gathering strictly active center cells ($N_{\text{act}} \ll B H W$) eliminates dense 5D non-contiguous MPS overhead on 27-kp / 29-edge skeletons (`62–100 ms/step` faster, bit-exact gradients).
3. **Memory-Replay Continual Fine-Tuning & Keypoint-Channel Slicing:** `--memory-replay` fills undefined channels above $\tau_{\text{replay}} = 0.55$ using frozen zero-shot teacher predictions (auto-freezing BatchNorm stats for `N < 64`), whereas `load_fastpose_init_weights(..., init_mode="finetune")` slices exact canonical per-keypoint head channels into compact target schemas (e.g. 7-kp Caltech MARS).
4. **Two-Stage Hungarian Keypoint Vocabulary Matching:** `match_keypoint_vocabulary` matches instances per frame and globally aligns anonymous target keypoints against the 27-kp panoptic vocabulary.
5. **One-Shot `O(1)` Scale Auto-Calibration vs. Spatial Pyramids:** `calibrate_optimal_scale` probes `≤16` unlabeled frames once and locks the single scale $s^* \in \{0.75, 1.0, 1.25\}$ maximizing mean confident keypoint score, avoiding the `3×` overhead of per-frame multi-scale spatial pyramids.
6. **L2-SP-Anchored Test-Time Self-Distillation (`adapt_fastpose_to_video`):** Extracts frozen pseudo-labels using a scale-calibrated Flip-TTA teacher, auto-recovers `center_keypoint_indices`, masks sub-threshold keypoints, freezes BatchNorm running stats, and briefly adapts with L2-SP parameter anchoring [18] ($\mathcal{L}_{\text{pose}} + \tfrac{\lambda}{2}\sum_p \|p - p_0\|_2^2$, $\lambda = 0.05$)—distilling multi-scale Flip-TTA accuracy into a single-pass `1.0×` ONNX student.

### 3.7 Refactored `HRNet-W32`, Cross-Architecture Distillation & Detector-Free Cascades

Auditing Annolid's prior DinoKPSEG HRNet code (`annolid/segmentation/dino_kpseg/`) resolved two latent bugs: (1) asymmetric bottom-right slicing (`[:, :, :H, :W]`) on odd feature grids, replaced with center-preserving `F.interpolate(..., mode="bilinear", align_corners=False)`; and (2) fixed `MultiStepLR` milestones `[170, 200]` that never decayed LR on shorter schedules, updated to scale proportionally while keeping exact `[170, 200]` at 210 epochs.

Annolid FastPose adds four capabilities unifying HRNet [19] and FastPose:
1. **Native BN-Fused `_HRNetEncoder` in `FastPoseNet`:** Wraps `timm`'s `hrnet_w32` (`29.31M`) and `hrnet_w18_small_v2` (`3.86M`), exposing `(s2, s4, s8, s16)` + `forward_stage4()` with recursive `Conv2d+BatchNorm2d` folding (post-fusion relative drift `< 1e-4`).
2. **First-Class Top-Down Engine (`annolid.pose.hrnet`):** `TopDownPoseNet` (`hrnet_w32`, multi-scale `hrnet_w18_small_v2`, `resnet18`, `shufflenet_v2`) with UDP unbiased affine crops, exact three-state gradient-masked MSE, DARK quadratic Taylor decoding [20], Flip-TTA, Hungarian-aligned memory replay (`keypoint_map`), and per-channel QDQ INT8 ONNX export.
3. **Cross-Architecture `HRNet-W32 → FastPose` Panoptic Distillation (`distill_panoptic_samples_from_topdown`):** Fills `40,554 / 65,889` (`61.6%`) of undefined (`v = -1`) 11-lab training slots using the Flip-TTA `HRNet-W32` teacher in `200.1 s` while preserving human GT bit-exact—giving single-stage `O(1)` students dense 27-kp supervision with zero test-time latency cost.
4. **Detector-Free Pure-CPU Cascades (`CascadePosePredictor`):** Replaces SuperAnimal's `41M` Faster R-CNN with a `3.34–4.64 MB` INT8 `FastPose-v2.4` detector feeding tight boxes into INT8 `FastPose-TopDown-r18`, `HRNet-W18-Small-v2`, or `HRNet-W32` refiners (zero GT boxes, zero GPU).

### 3.8 Cutie Mask-Guided Pose ID Auto-Correction, Orphan-Guarded Chimera Rescue & Post-ID Cleaning

Even when single-stage FastPose localizes keypoints to `<8 px` median error, pose-only motion linkers (`--temporal-smooth`) lack long-term visual appearance memory and shatter continuous social tracks into many anonymous fragments (`track_1..track_K`) across close-contact mounts, occlusions, and crossings. Conversely, video object segmentation trackers such as **Cutie VOS** [21] maintain long-term sensory/object memory over whole-animal instance masks (`resident`, `intruder`). To bridge both strengths cleanly without requiring GPU inference or `pycocotools`, `annolid.postprocessing.cutie_pose_id_correction` implements four deterministic stages:

1. **Pure-NumPy Exact Mask Geometry & Dynamic FastPose Identity Resolution:** Supports LabelMe polygons, `AnnotationStore` NDJSON sidecars, LabelMe `shape_type == "mask"` raster bitmaps, and `*_tracking.csv` compressed/uncompressed COCO RLE segmentations decoded in $O(\#\text{runs})$ into tight foreground crops (preventing false bounding-box overlap alarms on concave curled postures). Because multi-animal FastPose emits dynamically prefixed labels (`mouse_1_nose`, `track_12_tail_base`) alongside a `pose_schema.json` with empty `instances=[]`, `parse_shape_identity()` (`annolid/annotation/shape_identity.py`) checks exact schema keypoint matches first (leaving base names like `left_ear` intact) and otherwise strips the longest known keypoint suffix—preventing double-prefixed outputs (`resident_mouse_1_nose`) and preserving canonical keypoint names for collision checks and downstream bone-length bounds.
2. **Four-Cue Global Hungarian Alignment & Pairwise Swap Margins:** For every frame containing Cutie masks and pose instances, each pose–mask pair $(p, m)$ is scored over visible (non-occluded by default) confidence-weighted keypoints $w_k \in [0.25, 1.0]$:
   $$A_{\text{mask}}(p, m) = 0.50\,f_{\text{in}}(p, m) + 0.15\,f_{\text{excl}}(p, m) + 0.25\,f_{\text{prox}}(p, m) + 0.10\,f_{\text{cent}}(p, m)$$
   combining weighted in-mask containment ($f_{\text{in}}$), exclusive in-mask containment ($f_{\text{excl}}$, ignoring shared overlap pixels), smooth contour-distance proximity ($f_{\text{prox}}$), and centroid proximity ($f_{\text{cent}}$). Global linear assignment (`solve_linear_assignment`) gates distant false-positive ghost detections (`>40 px` from all masks as `pose_unmatched`), then computes each pose's effective margin as the minimum of its local runner-up gap and global pairwise swap margin.
3. **Minimal-Effort Confidence Tiering & Collision-/Orphan-Guarded Chimera Rescue:** Frames are partitioned into `auto_verified` (0 human effort), `auto_corrected` (high-confidence switch bouts summarized as 1-frame spot-checks), and `needs_review` (chimera poses with $\ge 2$ and $\ge 25\%$ keypoints exclusively inside a foreign mask, ambiguous mask overlaps, low margins, rapid flickers, or Cutie mask health anomalies including `cutie_mask_swap_suspect` and `cutie_mask_area_jump`), merging adjacent risky frames (`gap <= 3`) into a priority-ranked queue of `AuditSpan`s for CLI (`annolid-run correct-pose-ids`) or desktop GUI triage (`CutiePoseIDAuditDialog`, with live video-backdrop overlays, single-key `A/S/R/O/C/K/N` decisions, and forward-propagated `Swap forward`). Opt-in (`--auto-rescue-chimeras`, `default=False`) or 1-click GUI (`C`) **Chimera Keypoint Rescue** resolves missing-on-target transfers, mutual swaps, and multi-animal cycles, re-scoring post-rescue containment and margins while enforcing two hard safety invariants: (a) never overwriting an existing valid in-mask keypoint on the target animal, and (b) never transferring keypoints onto an *unmatched* Cutie mask with no detected pose (preventing spurious 2-kp orphan stubs); both blocked cases raise `chimera_rescue_collision` for human audit.
4. **Correct Ordering — Identity Lock Before `filter-pose` Cleaning:** Smoothing trajectories *before* identity repair smears keypoints across animals during swaps. Locking semantic IDs with Cutie masks first, pruning unmatched ghost detections, and then applying `annolid-run filter-pose` (confidence gating, velocity-jump + MAD spike rejection, anatomical bone-length bounds, bounded linear gap interpolation, and Savitzky-Golay smoothing) eliminates residual detector spikes without cross-animal bleed.

### 3.9 Apple Silicon MPS, CoreML, and CPU Engineering

1. **MPS backward asymmetry:** depthwise `5×5` backward (`315 ms/step`) is `2.56×` slower than dense `3×3` (`123 ms/step`), solved via dense `3×3` `RepRes` and `_foreach_` EMA.
2. **Hybrid-core P-core pinning:** queries `sysctl -n hw.perflevel0.physicalcpu` (`4` P-cores vs. `8` P+E) for ONNX Runtime `intra_op_num_threads=4`, eliminating E-core OpenMP barrier stalls (`+45%` to `+142%`).
3. **PyTorch CPU `channels_last` & Static QDQ INT8:** NHWC layout adds `+26%` to `+48%` on PyTorch CPU; calibrated static QDQ INT8 delivers `1.5×–3.2×` CPU speedup and `3.9×` smaller checkpoints on `resnet18` and `shufflenet_v2`.

---

## 4. Experimental Setup

- **Hardware & Timing Protocol:** Apple M2 workstation (8 CPU cores: 4P+4E, integrated MPS GPU, CoreML Neural Engine, 16.0 GB unified RAM), macOS arm64, Python 3.13.3, PyTorch 2.10.0, torchvision 0.25.0, ONNX Runtime 1.24.1, OpenCV 4.13.0, SciPy 1.17.0. MPS loops call `torch.mps.synchronize()`. Section 5.2 and Supplementary Section S2 report **5-repeat mean ± std** and exact **Preprocess / Forward / Decode (ms)** breakdowns.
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
- **Metrics & Statistical Rigor:** All pose models are scored identically via `evaluate_pose_predictions` and exact `pycocotools` COCO OKS (`annolid.domain.pose_metrics.oks_from_squared_error`, $\exp(-d^2/(2\,\text{area}\,(2\sigma)^2))$): Euclidean **RMSE**, **p50**, **p90**, **p95**, **p99**, **OKS mAP (0.50:0.05:0.95)** and **AP50** at strict `oks_sigma=0.05` (within-video and Caltech MARS) and standard mouse `0.10` (SuperAnimal-TopViewMouse-5K and full-session CalMS21), **Instance Recall**, **L/R swap rate**, **Neg FP**, **confidence calibration** (Spearman $\rho$ & outlier AUROC), 3-seed mean ± std, and 300-resample paired bootstrap 95% CIs. Full-session multi-animal tracking (Section 5.6) is evaluated under standard global 1-to-1 MOT **IDF1** [26], **MOTA**, **CLEAR-MOT IDSW** (counting both fragment splits and swaps), and **Longest Continuous Track Coverage**.
- **Checkpoint Naming Convention:** Throughout experimental tables and reproducible CLI commands, archived model configurations retain their repository release tags (`v1`/`v2`/`v2.1` baseline and local-window release; `v2.2` adaptive close-contact + Hungarian snap + `A16W8`; `v2.3` stride-4 panoptic `SuperMouse`; `v2.4` HRNet-backed and distilled panoptic models) so every reported row maps directly to the sanitized JSON artifacts under `paper/annolid_fastpose/`.

---

## 5. Experimental Results and Controlled Ablations

### 5.1 Real-Video Benchmarks vs. Fair Baselines & Human-GT Soft-Argmax Verification

*(See Supplementary Section S1 / Table S1 for synthetic benchmarks where `0.50M` `FastPose-v2.1-shufflenet` achieves `8.5×` lower single-animal RMSE and `5.7×` higher multi-animal mAP than fair 60-ep SLEAP with `0%` negative-frame FP, and Supplementary Figure S1 for qualitative holdout visualizations.)*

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

*‡Under a naive 25-ep MSE schedule with `th=0.25` and unadapted `±180°` aug, SLEAP scored `0.000` OKS mAP on all three datasets; giving SLEAP fair 80–100 ep convergence, matched auto-aug, val-best checkpointing, `18 px` NMS, and `th=0.10` recovers strong baselines (`0.541`/`0.850`/`0.923` AP50 at $\sigma=0.05$; at $\sigma=0.10$, SLEAP achieves `0.463` mAP / `0.856` AP50 on `mouse083` and `0.792` mAP on `OFT_54`). See Supplementary Table S2 for 5-repeat stage profiling and Supplementary Section S3.2 / Table S6 for `fly2` upstream NDJSON mask drift forensics.*

**Human-GT Local-Window vs. Global Soft-Argmax Verification (`DLC-Openfield`).** Because `OFT_54` uses silhouette-derived targets, we independently validated the exact same zero-retraining decoding fix across five decoders on **human-annotated `DLC-Openfield`** (54 official test frames, single-animal `FastPose-v2.1-shufflenet`, `N=100`, 30 ep; full breakdown in Supplementary Table S7): Focal-BCE 2D global soft-argmax collapses to **`0.145` COCO OKS mAP** (`p50 = 25.28 px`, `RMSE = 30.22 px`, strict $\sigma=0.05$ mAP `0.001`) and v1 blended global soft-argmax reaches only `0.555` (`p50 = 15.30 px`), whereas local-window peak soft-argmax on the identical checkpoint jumps to **`0.785` COCO OKS mAP** (`+0.640` vs. 2D global, `p = 1.72e-10`; `+0.230` vs. v1 blend, `p = 2.03e-8`; best `p50 = 7.92 px` and `66.7%` PCK@10 vs. `8.66 px` hard argmax, `p = 4.65e-5`).

![End-to-End Speed vs. Accuracy Pareto Frontiers](figures/fig3_progression_pareto.png)
*Figure 2: End-to-end speed vs. accuracy Pareto frontiers including fair converged SLEAP (80–100 ep) and `DLC-ResNet50` (35 ep).*

### 5.2 Controlled Ablations, Scaling, Sample Efficiency & Apple Silicon Findings

![Controlled Ablations, Multi-Animal Scaling, Sample Efficiency, and Latency Breakdown](figures/fig4_ablations_scaling.png)
*Figure 3: (a) Leave-one-out ablation on `mouse083` (30 ep) vs. 3-seed mean ± std, (b) `O(1)` vs. `O(1+N)` multi-animal forward scaling (`N = 1..20`), (c) `OFT_54` sample-efficiency curve (`25..280` frames), and (d) 5-repeat stage latency breakdown.*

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

*†Architectural guidance: on pretrained `ResNet-18` (already `>200 px` receptive field at `layer3`) trained for only 30 ep on 280 frames, omitting un-pretrained `p2` or `SPPF` layers converges faster (`436` vs. `675 s`) with higher 30-ep AP50 (`0.813`/`0.781`) at a mild chirality trade-off (`0.78–0.79%` vs. `0.26%` L/R swaps). We therefore recommend `kp_stride=4` without `SPPF` as the default for small-budget pretrained fine-tuning (`N ≤ 280`), reserving `kp_stride=2` + `SPPF` for scratch compact encoders or densely distilled panoptic pretraining.*

**Close-Contact Stratification (`mouse083`, `FastPose-v2.1-r18`):**

| Subset (Validation Frames) | RMSE | p50 | mAP | AP50 | Recall | Swap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Separated (`≥ 100 px`, `n = 81`) | **11.63** | **6.10** | **0.391** | **0.904** | **100%** | **0.00%** |
| Close contact (`< 100 px`, `n = 19`) | 29.42 | 11.01 | 0.091 | 0.270 | 76.3% | 1.72% |

**Sample Efficiency & Confidence Calibration.** On `OFT_54` (Figure 3c), pretrained `r18` crosses `0.505` OKS mAP (`1.50 px` p50, `0.800` AP50) with just **100 labeled frames**—surpassing 280-frame `DLC-ResNet50` (`0.497`)—while scratch `repres` needs `200–280` frames (`0.466 → 0.531`). Keypoint confidence correlates negatively with true pixel error: Spearman $\rho = -0.307$ on `mouse083` val ($\rho = -0.556$, `AUROC = 0.797` for detecting errors `>8 px` on the dense clip) and $\rho = -0.297$ (`AUROC = 0.843`) on the `OFT_54` clip.

**Apple Silicon Hardware, `O(1)` `N`-Scaling & Verified INT8 Summary.** Full 5-repeat stage-latency, hybrid-core thread-scaling, and 5-runtime matrices are provided in Supplementary Section S2 (Supplementary Figure S4 and Tables S2–S4); four systems findings govern deployment: (1) **Multi-animal scaling** (Figure 3b): as animal count grows (`N=1→20` at `224×384`), `FastPose-v2.1-r18` remains `O(1)` (`~18 FPS` CPU / `82–100 FPS` MPS) while `SLEAP-TopDown` degrades linearly to `3.1 FPS` CPU (**`5.49×` slower**) and `23.9 FPS` MPS (**`3.41×` slower**) at `N=20`; (2) **CoreML variance vs. preprocessing floor** (Figure 3d, Table S2): CoreML `b=1` exhibits thermal variance (`mouse083 r18`: `56.1 ± 17.7 FPS`), whereas batched `b=8` (`81.1 ± 4.8 FPS`) and `0.87 MB` **ONNX CPU INT8** (`140.5 ± 5.1 FPS` on `OFT_54 shufflenet`) are deterministic, and `1024×570` OpenCV RGB letterboxing takes `5.7–9.6 ms` (`30–36%` of end-to-end time); (3) **P-core pinning & graph fragmentation** (Tables S3–S4): ONNX CPU peaks at 4 P-cores and regresses `21–37%` on 8 cores (`4P+4E`), while CoreML fragments `ChannelShuffle`/`Hardswish` into 23–40 subgraphs (`44–76%` accelerated) vs. 4–6 partitions on `ResNet-18` (`81–97%`); and (4) **Verified INT8 parity**: sweeping `center_threshold ∈ [0.20, 0.45]` on `mouse083` confirms INT8 (`0.8279` AP50) matches FP32 (`0.7903` AP50; 300-resample paired bootstrap $\Delta\text{AP50} = +0.0369$, 95% CI `[+0.0140, +0.0712]`; $\Delta\text{mAP} = +0.0032$, 95% CI `[-0.0075, +0.0134]`) at `3.9×` smaller size (`3.28 MB`) and `3×` CPU speed. Short-clip temporal filtering (Supplementary Section S3.1, Table S5) confirms gap-safe One-Euro improves social tracking (`4×` fewer ID switches on `mouse083` clip), while velocity-anchored Viterbi heading aids solitary open-field locomotion (`7.39 → 7.11 px`) but degrades on social backward retreats (`21.91 → 57.87 px`) and defaults `False`.

### 5.3 External Multi-Session Caltech MARS Benchmark

To evaluate cross-session generalization beyond single-video splits, we benchmarked Annolid FastPose on the 15,000-frame multi-session **Caltech MARS Top-View** human-GT corpus [17] (`DOI: 10.22002/D1.2011`) using the standardized 200-frame / 400-mouse `mars_eval_400` test set (50 frames each of `standard_separated`, `close_social` [`min 7.8 px`], `head_implant` with cranial fiberoptic cables, and `curled_compact`; 200 black C57BL/6 + 200 white BALB/c mice). All training frames (`N ∈ {100, 200, 400}`) and 48 internal validation frames are sampled strictly outside a `±15`-frame guard band around every test index (`scripts/benchmark_fastpose_mars.py`, raw JSON in [`caltech_mars_fastpose_results.json`](caltech_mars_fastpose_results.json); qualitative panels in Supplementary Figure S2):

| Model (`N_train`, Resolution) | Runtime / Quant | Size | FPS (b1/b8) | RMSE | p50 | PCK12 | mAP | AP50 | Rec | Swap | AUROC | Soc. RMSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `UNet-TopDown` (scratch, `200`, 40ep)† | PyT CPU (`8.7M`) | 33.2 MB | 12.5 / 13.9 | 86.02 | 39.18 | 13.9% | 0.000 | 0.000 | 69.0% | 46.8% | — | 93.16 |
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

*†Scratch SLEAP-style UNet top-down baseline (no ImageNet pretraining, 40 ep matched compute at `192×320`); modern pretrained `sleap-nn` backbones can leverage ImageNet initialization similarly to FastPose. \*FP32 value reported alongside INT8 summary. At relaxed $\sigma=0.10$, `FastPose-v2.2-r18` (`N=400`, `192×320`) achieves **0.570 OKS mAP / 0.834 AP50** (**0.582 / 0.861** with Flip-TTA).*

![External Multi-Session Caltech MARS Benchmark](figures/fig6_caltech_mars_benchmark.png)
*Figure 4: External multi-session Caltech MARS benchmark (`mars_eval_400`, 200 frames / 400 mice) — (a) model comparison & sample scaling (including 40-ep scratch `UNet-TopDown`), (b) 4-regime median error & black/white strain gap, (c) `A16W8` quantization rescue for `MobileNetV3-Small` and per-channel INT8 retention, and (d) Active-QC outlier detection ROC curves.*

Key verified takeaways:
1. **Controlled v2.2 vs. v2.1 gains (`p = 0.0084`):** At `N=200`, v2.2 cuts paired per-frame error `-0.847 px` (`95% CI [-1.467, -0.292]`), median error `-12.0%` (`12.25 → 10.78 px`), and `close_social` RMSE `-2.14 px` (`30.93 → 28.79 px`), lifts strict OKS mAP `+11.2%` (`0.165 → 0.184`; `0.191` INT8), beats greedy snapping by `+2.81 pts` AP50 on `<100 px` huddles at `224×384`, and boosts Active-QC outlier detection from `AUROC = 0.650` to **`0.737` (`N=200`) and `0.812` (`N=400`, $\rho = -0.559$)**.
2. **Pretrained single-stage vs. scratch multi-session collapse:** ImageNet-pretrained `FastPose-v2.2-r18` beats scratch 40-ep `UNet-TopDown` (SLEAP-style, no ImageNet pretraining) by `-46.24 px` (`p = 1.48e-33`) in `4.3×` less training time—demonstrating the necessity of pretrained visual backbones on low-budget multi-session recordings—and reaches **`100%` recall, `0.0%` swaps, `6.93 px` p50, and `0.932` AP50** on `standard_separated` (`N=400`) and **`0.775` AP50** on `head_implant` (`224×384`).
3. **`A16W8` rescues `MobileNetV3-Small` & per-channel INT8 parity:** Legacy A8W8 collapses `MV3-Small` (`0.000`–`0.003` mAP), whereas **v2.2 `A16W8`** (`1.37 MB`) restores **`101.6%` of FP32 mAP (`0.081` vs. `0.080`, `96.3%` recall)**. On `ResNet-18` (`224×384`), per-channel INT8 (`3.33 MB`) is statistically equivalent to FP32 (`p = 0.151`) at `2.3×` CPU speedup.
4. **Critical PyTorch CPU `channels_last` bugfix:** Enforcing C-contiguity before `_max_pool_3x3_np` fixed a silent v2.1 NHWC stride bug that slashed PyTorch CPU multi-animal mAP `9.6×`, restoring exact PyTorch CPU vs. ONNX FP32 parity (`25.558 px` RMSE, `0.1836` mAP).
5. **Coat-strain & curled-posture error taxonomy:** White BALB/c mice on bright monochrome bedding incur `~1.5×` higher RMSE than black C57BL/6 mice (`28.37` vs. `18.25 px` at `N=400`), and `curled_compact` retains the highest swap rate (`9.7–11.7%`).

### 5.4 Panoptic Pretraining, Zero-Shot OOD & Continual Few-Shot Transfer on SuperAnimal-TopViewMouse-5K

We benchmarked Annolid FastPose on **SuperAnimal-TopViewMouse-5K** (V2, `DOI: 10.5281/zenodo.13757509`) [13] strictly following its official leave-one-out protocol: pretraining on 11 lab datasets (`3,950` train / `200` IID test frames, 27-kp vocabulary, `192×256`, `kp_stride=4`, 10 ep, balanced group sampling, Apple M2 MPS) while holding out `DLC-Openfield` (54 test frames, 4 kp), 3-mouse `TriMouse` (161 OOD frames / 483 unseen mice, 11 kp), and external `Caltech MARS` (`mars_eval_400`: 200 frames / 400 unseen mice, 7 kp). Full sanitized JSON in [`superanimal_tvm5k_fastpose_results.json`](superanimal_tvm5k_fastpose_results.json) (`scripts/benchmark_fastpose_superanimal.py`; qualitative panels in Supplementary Figure S3).

#### Zero-Shot OOD Transfer, Keypoint Gradient Masking, Scale Calibration & Edge INT8 (Exact `pycocotools` COCO OKS, `σ = 0.10`)

| Model / Method (All 27-kp) | Params | Size | CPU FPS (b1/b8) | IID p50 / mAP | OF RMSE / mAP / Drop23 | TriMouse RMSE / mAP / Rec | MARS RMSE / AP50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SuperAnimal DLCRNet` [13] (ref) | ~40.0M | ~160 MB | GPU | — | 14.3 / 0.504† / — | — | — |
| `SuperMouse-r18` (`GradMask=OFF`) | 3.40M | 12.98 MB | 27.6 / 28.7 | **6.80** / **0.710** | 54.27 / 0.526 / 12.56 | 67.27 / 0.101 / 83.4% | 257.3 / 0.231 |
| `SuperMouse-shufflenet` (`GM=ON`) | **0.58M** | 2.33 MB | 83.5 / 89.5 | 9.99 / 0.541 | 38.90 / 0.678 / 0.05 | **34.52** / 0.362 / 84.3% | 143.1 / 0.268 |
| **`SuperMouse-shufflenet` (INT8)** | **0.58M** | **0.96 MB** | **107.9 / 120.7** | 9.89 / 0.539 | 41.63 / 0.661 / — | 37.06 / 0.361 / 84.1% | 143.9 / 0.270 |
| `SuperMouse-r18` (`GradMask=ON`) | 3.40M | 12.98 MB | 27.6 / 28.7 | 6.86 / 0.680 | 30.79 / 0.682 / 0.34 | 43.26 / **0.437** / 88.0% | 225.7 / 0.313 |
| **`SuperMouse-r18` (INT8 pc)** | 3.40M | 3.40 MB | 70.4 / 75.3 | 6.78 / 0.687 | 31.07 / 0.678 / — | 39.24 / 0.434 / 87.8% | 223.6 / 0.284 |
| `+ 3-Scale Spatial Pyramid` | 3.40M | 12.98 MB | — / 16.5* | — | 29.99 / 0.727 / — | 63.44 / 0.444 / **92.3%** | 228.0 / 0.391 |
| **`+ 1-Shot Scale Calib (s*)`** | 3.40M | 12.98 MB | — / **82.7*** | — | 23.07 / 0.753 / — | 43.26 / 0.437 / 88.0% | 156.2 / 0.399 |
| **`+ Unsup. Self-Distill (0 labels)`** | 3.40M | 12.98 MB | 27.6 / 28.7 | — | **16.73** / **0.767** / **0.00** | — | **83.1 / 0.448** |

*†Published bottom-up `DLCRNet` zero-shot `DLC-Openfield` mAP [13]; `Faster R-CNN + HRNet-W32` uses ~70M parameters. \*Experiment C batched `b=8` FPS (`50.4` baseline vs. `16.5` 3-scale pyramid vs. `82.7` at `s* = 0.75`).*

![SuperAnimal-TopViewMouse-5K Benchmark](figures/fig8_superanimal_tvm5k_benchmark.png)
*Figure 5: SuperAnimal-TopViewMouse-5K panoptic pretraining, continual memory replay, and external Caltech MARS transfer (exact `pycocotools` COCO OKS) — (a) zero-shot OOD transfer & keypoint gradient masking ablation (`4.3×` TriMouse gain; `0.767` Openfield with zero labels), (b) unseen-lab few-shot efficiency (`>10×` less data: `N=10` `0.935` > `N=101` ImageNet `0.862`), (c) catastrophic forgetting elimination (`0.0/23` drop and `0.60–0.62` IID mAP vs. `19.8/23`), and (d) external MARS transfer (`N=200` surpasses `N=400` ImageNet) plus Apple M2 pure-CPU INT8 edge speed.*

#### Continual Few-Shot Transfer & Catastrophic Forgetting Across Three Unseen Labs (Exact `pycocotools` COCO OKS)

| Unseen Lab (Eval Split) | Method | `N_train` | RMSE | p50 | mAP | AP50 | Unann. Drop | IID 27-kp mAP / Stat |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `DLC-Openfield` (54f, 4kp, $\sigma=0.10$) | ImageNet Transfer | 10 (1%) | 94.56 | 64.98 | 0.006 | 0.023 | 1.12 / 23 | 0.002 |
| | SuperMouse Naive FT | 10 (1%) | 12.57 | **4.56** | 0.898 | 0.958 | 11.69 / 23 | 0.188 (*forgets 51%*) |
| | **SuperMouse + Replay** | **10 (1%)** | **10.40** | 5.29 | **0.935** | **1.000** | **0.00 / 23** | **0.619** (`p = 1.7e-10`) |
| | ImageNet Transfer | 50 (5%) | 61.59 | 8.76 | 0.331 | 0.434 | 1.46 / 23 | 0.012 |
| | SuperMouse Naive FT | 50 (5%) | **6.35** | **3.87** | **0.984** | **1.000** | 17.51 / 23 | 0.093 (*forgets 76%*) |
| | **SuperMouse + Replay** | 50 (5%) | 6.83 | 4.60 | 0.983 | **1.000** | **0.00 / 23** | **0.622** (`p = 1.8e-7`) |
| | ImageNet Transfer | 101 (10%) | 21.87 | 4.55 | 0.862 | 0.934 | 1.63 / 23 | 0.016 |
| | SuperMouse Naive FT | 101 (10%) | **5.17** | **4.12** | 0.993 | **1.000** | 19.78 / 23 | 0.141 (*forgets 86%*) |
| | **SuperMouse + Replay** | 101 (10%) | 6.11 | 4.34 | **0.995** | **1.000** | **0.00 / 23** | **0.598** (`p = 0.105`) |
| `TriMouse` (3 mice, Eval45, $\sigma=0.10$) | ImageNet Transfer | 7 (5%) | 68.31 | 47.49 | 0.020 | 0.134 | 2.28 / 16 | Test9 mAP `0.025` |
| | **SuperMouse + Replay** | **7 (5%)** | **23.15** | **8.35** | **0.723** | **0.980** | **1.10 / 16** | **Test9 `0.738`** (`p = 5.7e-14`) |
| | ImageNet Transfer | 15 (10%) | 64.83 | 19.98 | 0.126 | 0.595 | 1.07 / 16 | Test9 mAP `0.109` |
| | **SuperMouse + Replay** | **15 (10%)** | **20.62** | **6.31** | **0.774** | **0.990** | **0.10 / 16** | **Test9 `0.767`** (`p = 5.7e-14`) |
| | ImageNet Transfer | 76 (50%) | 20.17 | **3.87** | 0.820 | **1.000** | 1.08 / 16 | Test9 mAP `0.816` |
| | **SuperMouse + Replay** | 76 (50%) | **18.43** | 4.80 | **0.821** | 0.990 | **0.00 / 16** | **Test9 `0.818`** (`p = 0.647`) |
| `Caltech MARS` (400m, 7kp, $\sigma=0.05$) | ImageNet v2.2 (7kp) | 10 | 78.60 | 70.88 | 0.000 | 0.000 | n/a | Swaps `49.8%`, Rec `80.0%` |
| | **SuperMouse-Sliced (7kp)** | 10 | **48.23** | **14.50** | **0.098** | 0.319 | n/a | Swaps **`5.34%`** (`p = 5.3e-33`) |
| | **SuperMouse-Replay (27kp)** | 10 | 50.71 | 15.21 | 0.096 | **0.328** | **0.02 / 20** | Rec **`93.5%`**, AP50₀.₁₀ `0.726` |
| | ImageNet v2.2 (7kp) | 50 | 46.31 | 18.89 | 0.035 | 0.147 | n/a | Swaps `12.1%`, Rec `87.8%` |
| | SuperMouse-Sliced (7kp) | 50 | **26.62** | 12.33 | 0.152 | 0.470 | n/a | Swaps **`3.73%`** (`p = 1.5e-25`) |
| | **SuperMouse-Replay (27kp)** | 50 | 28.09 | **12.15** | **0.168** | **0.503** | **0.00 / 20** | AP50₀.₁₀ **`0.822`** (`≈ N=200` ImgNet) |
| | ImageNet v2.2 (7kp) | 200 | 25.55 | 10.16 | 0.228 | 0.552 | n/a | Swaps `4.02%`, Rec `96.5%` |
| | SuperMouse-Sliced (7kp) | 200 | **23.53** | **9.98** | 0.242 | 0.607 | n/a | Swaps `3.44%` (`p = 5.6e-4`) |
| | **SuperMouse-Replay (27kp)** | **200** | 24.05 | 10.01 | **0.257** | **0.618** | **0.00 / 20** | **Swaps `2.76%`**, AP50₀.₁₀ **`0.847`**‡ |

*‡At `N=200`, `SuperMouse-Replay (27kp)` surpasses `N=400` ImageNet `FastPose-v2.2-r18` (`0.606` AP50, `0.570` mAP₀.₁₀, `4.36%` swaps; Section 5.3) using `2×` fewer frames while retaining all 27 panoptic keypoints.*

Key verified takeaways:
1. **Keypoint gradient masking prevents massive OOD collapse:** `GradMask=ON` delivers **`4.3×` higher zero-shot `TriMouse` COCO mAP** (`0.437` vs. `0.101`, `p = 1.79e-11`), cuts `DLC-Openfield` RMSE `-43.3%` (`p = 1.20e-5`) and unannotated-keypoint drops `37×` (`12.56 → 0.34/23`), surpassing SuperAnimal's `~40M` `DLCRNet` by **`+17.8 pts`** (`0.682` vs. `0.504`) at `12×` fewer parameters.
2. **One-shot `O(1)` scale calibration beats 3-scale pyramids at `5×` speed:** Selecting $s^* = 0.75$ cuts `DLC-Openfield` RMSE `-25.1%` (`23.07 px`, `0.753` mAP, `82.7 FPS` = `5.0×` faster than pyramid) and cuts `Caltech MARS` RMSE `-65.6 px` (`p = 7.50e-13`, `75.1 FPS` = `4.8×` faster), while safely keeping $s^* = 1.00$ on `TriMouse` huddles.
3. **`>10×` few-shot efficiency, 3-seed resampling variance & zero forgetting:** `N=10` `SuperMouse + Replay` beats `N=101` ImageNet on `Openfield` (`0.935` vs. `0.862` mAP, `0.00/23` drop and `0.619` IID mAP vs. `19.78/23` drop / `0.093–0.188` IID for naive FT). Repeating the full frame-sampling and training pipeline across **3 independent seeds (`42, 43, 44`; Supplementary Table S8)** confirms tight stability across all three unseen laboratories: **`0.891 ± 0.049` mAP** vs. `0.006 ± 0.002` ImageNet on `Openfield N=10`; **`0.746 ± 0.020` Eval45 / `0.761 ± 0.021` Test9** vs. `0.046 ± 0.031` on `TriMouse N=7` and **`0.709 ± 0.018` / `0.720 ± 0.030`** even at `N=2` (`~1.3%`); and **`0.349 ± 0.027` strict AP50 / `0.736 ± 0.022` AP50₀.₁₀** (`SuperMouse-Sliced`: `0.360 ± 0.037` / `0.744 ± 0.016`) vs. `0.000 ± 0.000` strict AP50 for ImageNet on external `Caltech MARS` (`N=10`). Scaling `Caltech MARS` to `N=200` surpasses `N=400` ImageNet (`0.618` vs. `0.606` AP50, `2.76%` swaps).
4. **Zero-label test-time self-distillation (Experiment E):** Distilling the calibrated (`s* = 0.75`) Flip-TTA teacher with center-index alignment and L2-SP anchoring (`λ = 0.05`, `37–39 s` CPU) cuts `Openfield` RMSE **`-45.7%` (`30.79 → 16.73 px`, `0.767` mAP, `+26.3 pts` above `DLCRNet`, `0.00/23` drop)**, cuts `Caltech MARS` RMSE **`-63.2%` (`225.7 → 83.1 px`, `p = 6.08e-25`, swaps `21.9% → 6.0%`)** (trading recall `67.5% → 51.8%` on washed-out white BALB/c mice for `100%` precision), and cuts `arena_explore.mp4` jitter `-18.1%` and convex-hull area CV **`2.74×` (`0.1556 → 0.0567`)**.
5. **Cross-lab annotator drift in automated vocabulary matching:** Two-stage Hungarian matching recovers `2/4` `Openfield`, `5/11` `TriMouse`, and `4/7` `MARS` exact labels (every shift is to an adjacent anatomical landmark such as `ear → eye`/`ear_tip` or neighboring spine node), confirming cross-lab labeling bias and why brief replay fine-tuning (`N=10–50`) excels.
6. **Sub-megabyte edge foundation models:** Per-channel QDQ INT8 runs `SuperMouse-v2.3-r18` (`3.40 MB`) at **`70.4 / 75.3 FPS`** (`101.0%` IID mAP retention: `0.687` vs. `0.680`) and `SuperMouse-v2.3-shufflenet` (`0.96 MB`) at **`107.9 / 120.7 FPS`** (`99.6%` retention: `0.539` vs. `0.541`) on pure Apple M2 CPU.

### 5.5 Top-Down `HRNet-W32` SuperAnimal Reproduction, Cross-Architecture Distillation & Detector-Free Cascades

We benchmarked our refactored `HRNet-W32` engine and HRNet/distillation upgrades directly against Ye et al. [13] (Table S1) on the identical exact `pycocotools` COCO OKS ($\sigma = 0.10$) metric via `scripts/benchmark_hrnet_and_fastpose_v24.py` (full JSON in [`hrnet_fastpose_v24_results.json`](hrnet_fastpose_v24_results.json)):

| Paradigm / Model | Params | Size (MB) | CPU Speed (b8) | IID p50 / mAP | OF RMSE / mAP | TriMouse (161f) Dir / Hung (p50) | MARS AP50 / RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Ye et al. Table S1* `DLCRNet` / `HRNet-W32` (210ep GPU) | 40 / 29.3M | ~160 / 112 | GPU | — | 14.3 / 4.88 · 0.504 / **0.952** | `0.761` (Test9 ZS, 9.01 px) | — |
| *Ye et al. Table S1* `HRNet-W32` Replay (1% OF / few-shot TriM)‡ | 29.3M | ~112 | GPU | — | 2.38 / **0.996** | `0.903` (Replay, 5.85 px) | — |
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

*†On official 9-frame `TriMouse Test9`, Annolid `HRNet-W32` reaches `0.584` direct / **`0.831` zero-leakage Hungarian** mAP (`p50 = 4.98 px`, beating Ye et al.'s `0.761`). ‡Ye et al. Table S1 reports few-shot replay at 1% `Openfield` (`N≈10`) and 1% `TriMouse` (`0.903`); across 3 independent random draws (`seeds 42, 43, 44`), Annolid `HRNet-W32` Hungarian-aligned replay reaches **`0.901 ± 0.009` Test9 / `0.948 ± 0.001` Eval45** (`p50 = 3.91 ± 0.20 px`) at exact `~1.3%` (**`N=2` frames, 6 mice**)—matching Ye et al.'s `0.903`—and climbs to `0.935` Test9 / `0.977` Eval45 at 5% (`N=7`, `96.0 s`), alongside `0.992` on 1% (`N=10`) `Openfield` (`77.0 s`).*

![HRNet-W32 Reproduction, FastPose v2.4 Distillation & Pure-CPU Pareto Frontier](figures/fig10_hrnet_repro_and_fastpose_v24.png)
*Figure 6: (a) Exact `pycocotools` COCO OKS mAP (`σ=0.10`) comparing Ye et al. Table S1 against Annolid `HRNet-W32` (including apples-to-apples 3-seed `~1%` `TriMouse` `N=2` replay `0.901 ± 0.009` vs. `0.903` and `5%` `N=7` `0.935`), compact `HRNet-W18-Small-v2` Top-Down (`123.8 c/s` INT8), and detector-free pure-CPU cascades; (b) controlled single-stage `FastPose v2.3 → v2.4` distillation ablation; (c) pure Apple M2 CPU INT8 accuracy-vs-throughput Pareto frontier (zero GPU); (d) inter-lab V2 `TriMouse` spine/tail slot shift & zero-leakage Hungarian matching proof across all 483 mice.*

Key verified takeaways:
1. **SuperAnimal `HRNet-W32` reproduction in 10 epochs + MPS `fp32` speed rule:** On Apple M2 MPS, `fp32` trains **`25%–45%` faster than `fp16`/`bf16` autocast** due to BatchNorm cast barriers (`1,860` vs. `2,502–2,700 ms/step`). In 10 epochs, Annolid `HRNet-W32` reaches **`0.963` IID mAP (`p50 = 3.21 px`)**, reproduces Ye et al. Table S1 on `DLC-Openfield` (**`0.945` FP32 / `0.952` INT8** vs. `0.952`; **`0.992`** after 1% `N=10` replay in `77 s`), and compresses `3.8×` to **`28.5 MB` INT8 @ `28.4 crops/s`** (`3.2×` CPU speedup, `100.7%` retention).
2. **V2 `TriMouse` spine/tail slot shift & 1%–5% Hungarian-aligned replay:** Per-lab auditing proved V2 `TriMouse` shifts six spine/tail labels posteriorly (`neck→mid_back`, `mid_back→mid_backend`, `mouse_center→mid_backend2`, `mid_backend→mid_backend3`, `tail1→tail2`, `tail2→tail5`). Zero-leakage Hungarian matching on 7 train frames lifts `HRNet-W32` from `0.595 → 0.891` All161 (`0.831` Test9, `p50 18.05 → 4.94 px`, beating `0.761`). Initializing replay with that `keypoint_map` prevents unlearning those six channels: at exact **`~1.3%` (`N=2` frames, 6 mice)** across 3 independent draws (`seeds 42, 43, 44`; Supplementary Table S8), `HRNet-W32` reaches **`0.901 ± 0.009` Test9 / `0.948 ± 0.001` Eval45** (`p50 = 3.91 ± 0.20 px`, `RMSE 14.36 ± 1.54 px`)—statistically matching Ye et al.'s `0.903` at the 1% budget—and at 5% (`N=7`) lifts replay from `0.772` (unaligned) to **`0.935` Test9 / `0.977` Eval45** (`p50 = 3.60 px` in `96 s`).
3. **Lightweight Top-Down outperforms `HRNet-W32` on external `Caltech MARS` at `4.4×` CPU speed:** `HRNet-W18-Small-v2` Top-Down (`3.88M`, `4.30 MB` INT8 @ `123.8 c/s`) matches `HRNet-W32` on `Openfield` (`0.949`) and surpasses it by **`+9.0 pts` AP50** on unseen `Caltech MARS` (`0.569` vs. `0.479`, `56.03` vs. `59.98 px` RMSE).
4. **Cross-arch distillation cures stride-2 sparsity & lifts single-stage `FastPose v2.4`:** `HRNet-W32` distillation (`61.6%` missing slots filled, zero extra inference cost) reverses stride-2 OOD overfitting (`TriMouse p = 4.72e-15`, `MARS p = 8.83e-6`), and combining it with native 4-branch `hrnet_w18_small_v2` (`4.64 MB` INT8 @ `58.5 FPS` pure CPU) lifts single-stage IID **`0.680 → 0.806` (`+12.6 pts`)**, `Openfield` to **`0.707`** (`+20.3 pts` above `40M` `DLCRNet`), and cuts `TriMouse`/`MARS` RMSE by `-36%` to `-49%`.
5. **Detector-free pure-CPU INT8 cascades replace `41M` Faster R-CNN:** `FastPose-v2.4-H18s INT8 → HRNet-W18s INT8` (`8.94 MB @ 14.6 FPS` pure CPU) reaches **`0.926` IID, `0.908` `Openfield`, `0.694` Hungarian `TriMouse`, and `0.446` MARS AP50**; upgrading to `HRNet-W32 INT8` (`33.2 MB @ 7.0 FPS` pure CPU) reaches **`0.938` IID (`p50 = 3.27 px`), `0.929` `Openfield`, and `0.705` Hungarian `TriMouse` (`p50 = 4.92 px`)** with zero GT boxes and zero GPU.

### 5.6 Full-Session Cutie Mask-Guided Identity Correction, Audit Triage & Pose Cleaning on CalMS21 (`mouse083`)

To test end-to-end multi-animal identity continuity beyond 150-frame clips (Supplementary Section S3.1), we performed a **cross-corpus zero-shot evaluation within the Caltech top-view IR resident–intruder rig**: running `FastPose-v2.2-r18` (`224×384`, 7-kp trained strictly on 400 Caltech MARS frames [17]) in both FP32 (`12.69 MB`, `211.2 s`, **`23.1 FPS`**) and per-channel QDQ INT8 (`3.33 MB`, `89.6 s`, **`54.5 FPS`**, `1.8×` real-time on pure Apple M2 CPU) across all **`4,881` frames (`162.7 s`, `9,762` GT instances)** of unseen CalMS21 `mouse083_task1_annotator1.mp4` [11]. Upstream Cutie VOS [21] masks were seeded from **1 single initial frame** (`Frame 0000`: `resident`, `intruder`) and propagated across all `4,881` frames (`resident`: `4,881f`, `intruder`: `4,876f` with a 5-frame mounting occlusion dropout at `3361–3366`); pure-NumPy COCO RLE auditing scans all `4,881` frames in `7.5 s` CPU. Reproducible script in `scripts/benchmark_calms21_cutie_pose_id.py`; full metrics in [`calms21_cutie_pose_id_results.json`](calms21_cutie_pose_id_results.json) (legacy CalMS21 ear/hip handedness aligned canonically to MARS anatomical left/right).

| Isolated Pipeline Stage (`mouse083`, 4,881 Frames, 9,762 GT Inst.) | IDs | Global IDF1 (↑) | CLEAR-MOT IDSW (↓) | Longest Cov. (↑) | Global RMSE / p50 (px ↓) | Global COCO OKS mAP (σ=0.10 ↑) | Jump Spikes >45 px (↓) | Mean Jitter (px/f² ↓) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1a. Raw FastPose FP32 (unlinked, `23.1 FPS` CPU)** | 4 | 67.88% | 1,145 | 66.7% | 163.40 / 11.87 | 0.431 | 8,864 | 80.81 |
| **1b. Raw FastPose INT8 (`3.33 MB`, `54.5 FPS` CPU)** | 4 | 67.68% | 1,197 | 66.9% | 164.23 / 11.75 | 0.436 | 9,169 | 83.55 |
| **2. Motion-Only (`--temporal-smooth`, Hung.+1€)**\* | 18 | 47.55% | 29 | 46.7% | 17.16\* / 7.29 | 0.405 | 607 | 7.46 |
| **3. Motion-Only + `filter-pose` (*isolated non-Cutie control*)**\* | 18 | 47.56% | 31 | 46.9% | 16.66\* / 7.34 | 0.407 | **48** | **3.74** |
| **3b. Mask-Free Re-ID (`--appearance-reid`, FP32, 0 masks)** | 7 | 97.44% | 46 | 95.7% | 19.44 / 7.12 | 0.796 | 1,168 | 10.60 |
| **3c. Mask-Free Re-ID + `filter-pose` (FP32, 0 masks)** | 7 | 97.30% | 37 | 96.1% | 18.15 / 7.23 | 0.798 | 70 | 3.76 |
| **3d. Mask-Free Re-ID + `filter-pose` (INT8, 0 masks)** | 8 | 96.47% | 80 | 95.9% | **17.95** / 7.19 | **0.805** | 82 | 3.83 |
| **4. Cutie Mask ID Auto-Correction (standard pure-NumPy RLE)** | 2+G | 97.66% | 33 | 95.9% | 19.90 / 7.15 | 0.796 | 1,276 | 10.87 |
| **5. Cutie ID + Ghost Prune + `filter-pose` (no auto rescue)** | **2** | 98.32% | 12 | 96.8% | **18.40** / 7.10 | 0.796 | 98 | 4.58 |
| **6. Cutie ID + Auto Chimera Rescue + Ghost Prune + `filter-pose`**† | **2** | 98.32% | 12 | 96.8% | 18.47 / 7.10 | 0.797 | 100 | 4.58 |
| **7. INT8 End-to-End: INT8 (`54.5 FPS`) + Cutie ID + `filter-pose`** | **2** | **98.64%** | **8** | **97.3%** | 18.47 / **7.07** | **0.803** | 115 | 4.70 |

*\*Under strict global 1-to-1 MOT assignment [26], Motion-Only's 18 fragments (`track_1..18`; `track_2` breaks at Frame `287`, `<10 s`) leave `>52%` of instances unmatched (IDF1 `47.55–47.56%`, OKS mAP `0.405–0.407`); its RMSE reflects only the `46.7%` matched subset (per-fragment post-hoc oracle RMSE across all 18 fragments is `19.77 px` raw / `19.17 px` filtered). †Orphan-guarded `--auto-rescue-chimeras` spawns `0` orphan stubs (`9,413` instances unchanged), rescues `92` reciprocal keypoints across `43` matched frames, and slightly raises OKS mAP (`0.7957 → 0.7974`) and PCK@16/32 (`80.23/93.49% → 80.28/93.53%`) at `+0.07 px` RMSE—supporting its conservative `default=False` opt-in design.*

![Full-Session CalMS21 Cutie Mask-Guided Pose ID Correction, MOT/IDF1 Ablations, and Audit Triage](figures/fig11_cutie_pose_id_calms21.png)
*Figure 7: De-confounded full-session 4,881-frame CalMS21 (`mouse083`) benchmark — (a) global 1-to-1 MOT IDF1 and exact COCO OKS mAP (`σ = 0.10`) across six isolated stages (`+51.1 pts` IDF1 and `2×` OKS mAP over `Motion-Only + filter-pose`); (b) jump spikes `>45 px`, jitter acceleration, and CLEAR-MOT IDSW (`1,145 → 8` on `54.5 FPS` pure-CPU INT8); (c) human-in-the-loop priority-queue capture recall (`87.5%` residual ID errors in top 15 spans cutting IDSW `20 → 2`; `92.9%` GT chimeras across 75 spans) plus controlled 120-frame identical-coat Cutie-swap stress test (`50% → 100%` IDF1 in 1 `Swap forward` click); and (d) real `mouse083` qualitative frames (`f0260`, `f2702`, `f2261`, `f2260`).*

Key verified findings:
1. **Standard MOT IDF1 exposes motion-only fragmentation (even with `filter-pose`):** While `Motion-Only + filter-pose` eliminates jump spikes (`607 → 48`) and jitter (`7.46 → 3.74 px/f²`), shattering 2 mice into `18` anonymous fragments caps global 1-to-1 **IDF1 at `47.56%`**, longest continuous coverage at **`46.9%`**, and global COCO OKS mAP at **`0.407`**. Anchoring to exact Cutie RLE masks lifts IDF1 by **`+50.1` to `+51.1 pts` (`97.66% → 98.64%`)** and doubles global OKS mAP (`0.407 → 0.796–0.803`).
2. **Pure-CPU INT8 end-to-end runs `1.8×` real-time with best MOT fidelity:** Running our `3.33 MB` per-channel INT8 model across all `4,881` frames takes `89.6 s` (**`54.5 FPS` pure Apple M2 CPU**, `2.36×` faster than FP32) and—paired with Cutie RLE locking (`7.5 s`) and `filter-pose`—achieves our highest full-session tracking quality: **`98.64%` IDF1, `97.31%` MOTA, `8` CLEAR-MOT IDSW (`-99.3%` vs. raw), `97.3%` continuous coverage, `7.07 px` p50, and `0.803` COCO OKS mAP**.
3. **Orphan-guarded chimera rescue isolation:** Requiring `target_mid ∈ assigned_mask_ids` in `_plan_frame_chimera_rescue` eliminates 16–19 spurious 2-kp orphan stubs on unmatched masks (which previously worsened `32/33` keypoints against GT). On `mouse083`, orphan-guarded `--auto-rescue-chimeras` cleanly swaps `92` reciprocal keypoints across `43` matched frames (e.g., Frame `2702`) while strictly holding `316` collision/unmatched frames via `chimera_rescue_collision`. Comparing Rows 5 and 6 isolates its exact marginal trade-off (`+0.17 pts` OKS mAP at `+0.07 px` RMSE), confirming why `auto_rescue_chimeras=False` is the right default alongside 1-click GUI review (`C`).
4. **Priority-queue triage recall (`87.5%` ID errors in top 15 spans):** Auditing motion-linked poses against Cutie masks handles **`86.5%`** (`4,223/4,881` frames) automatically and compresses all `658` risky frames into **`75` ranked spans (`65.1×` compression)**. Across all 4,881 frames, only `8` frames carry a residual Cutie ID mismatch, and **`7/8` (`87.5%`) sit inside just the top 15 priority-ranked spans** (`<1 min` human review, cutting pre-filter CLEAR-MOT IDSW `20 → 2`, `-99.8%` vs. raw `1,145`, and lifting semantic ID accuracy to `99.99%`); the 75 spans also capture **`92.9%` (`52/56`) of all ground-truth chimera frames**.
5. **Mask-free Voronoi pose-corridor Re-ID with Fisher SNR gating (`--appearance-reid`, zero masks / zero seed frames):** When upstream Cutie masks are unavailable, attaching a 24-dim interior skeleton-corridor appearance descriptor with Voronoi partner exclusion (`0.83 ms/frame` CPU, `1.01 s` full-session link) plus dormant gallery re-association lifts full-session `mouse083` IDF1 from **`47.55% → 97.44%`** (`+49.89 pts`; `97.30%` FP32 / `96.47%` INT8 after `filter-pose`, `0.798–0.805` OKS mAP). Gating appearance weight via **Fisher between-vs-within SNR** (`0.515` vs. `0.195` p90, SNR `6.25` on `mouse083`, vs. `0.288` vs. `0.251` p90, SNR `2.80` under uneven tank lighting on `fish.mp4`) automatically disables appearance on visually identical animals—preventing tank-glare swaps (`79.0% → 100.0%` IDF1, `72 → 0` IDSW on 5 zebrafish; `100.0%` IDF1, `0` IDSW on `same_strain_c57_huddle`). Cutie VOS remains superior for identical-coat occlusions, ghost elimination (`2` vs. `7–8` IDs), chimera rescue, and lowest IDSW (`8–12` vs. `37–80`).
6. **Identical-appearance multi-animal stress tests (5 real zebrafish, C57BL/6 huddle, dropout/overlap swaps & multi-part RLE):** Because `mouse083` pairs distinct coat colors (black vs. white), Cutie masks never permanently swap. We hardened `_evaluate_cutie_mask_health` with a dropout-resilient and velocity-extrapolated post-overlap swap detector (`swap_occlusion_max_gap_frames=12`, verified at **`0` false-positive swap alarms** across all 4,881 `mouse083` frames, 164 real 5-fish frames, and clean pass-through crossings) and evaluated four identical-appearance benchmarks (full matrix in Supplementary Table S9): (i) on a **real 164-frame, 5-animal visually identical zebrafish Cutie VOS recording** (`820` instances, `fish_0..fish_4`), Cutie anchoring unscrambles randomized poses from **`21.8% → 100.0%` IDF1** (`659 → 0` IDSW, `0` false alarms), and on the real `fish_2 ↔ fish_4` swap (`f=45..64`), `cutie_mask_swap_suspect` pinpoints exact `[45, 65]` with **3+-animal conflict scoping** (`['fish_2', 'fish_4']`, `82.0×` compression) so 2 scoped `Swap forward` clicks restore **`95.1% → 100.0%` IDF1** (`22.35 → 0.00 px`); (ii) on a 120-frame crossing swap at `f=60`, 1 click restores **`50.0% → 100.0%` IDF1** (`120×` compression); (iii) on 3D `same_strain_c57_huddle` (identical black C57BL/6 mice, 13 kp), Cutie + chimera rescue lifts **`70.0% → 100.0%` IDF1** (`140.50 → 2.67 px`, `8` kps rescued, `2` collisions held) and recovers a mid-huddle mask swap at exact `f=5` (**`50.0% → 100.0%` IDF1**) in 1 click; and (iv) on `social_huddle`'s multi-part COCO RLE stream (`mouse_2:head/torso`), whole-animal filtering cleanly ignores sub-part clutter (`100.0%` IDF1, `0` IDSW, `0` false alarms).

---

## 6. Deployment Guide & Reproducibility

Always train on MPS/CUDA (`4.63×` faster: `88.7 s` vs. `410.5 s` on `OFT_54` `shufflenet_v2`):

| Lab Scenario | Backbone | Runtime | Verified FPS |
| --- | --- | --- | ---: |
| Single animal, CPU laptop | `shufflenet_v2` | ORT INT8 pc (`0.9 MB`) | **141–162** |
| Insect / tiny ROI, CPU | `mobilenet_v3_small` | **CLE+QAT A8W8 (`0.79 MB`)** / A16W8 (`1.36 MB`) | **90.5 FPS** |
| Multi-animal, Apple Silicon | `resnet18` | CoreML (`b=8`) / MPS | **55–81** |
| Multi-animal, CPU-only | `resnet18` | ORT INT8 pc (`3.3 MB`) | **38–65** |
| **Panoptic 27-kp, CPU edge** | `v2.3-shufflenet` | **ORT INT8 (`0.96 MB`)** | **108–121 FPS** |
| **Panoptic 1-stage, peak** | `v2.4-hrnet18s` | **ORT INT8 (`4.64 MB`)** | **54–59 FPS** |
| **Detector-free cascade, CPU** | `FP-H18s → TD-H18s` | **ORT INT8 (`8.94 MB`)** | **14.6 FPS** |
| **Top-Down fast refiner** | `HRNet-W18s TD` | **ORT INT8 (`4.30 MB`)** | **123.8 c/s** |
| **Top-Down peak teacher** | `HRNet-W32 TD` | **ORT INT8 (`28.5 MB`)** | **28.4 c/s** |

```bash
# 1. Single-stage FastPose v2.4 with HRNet-W18-Small-v2
annolid-run train fast_pose \
  --data dataset/ --output run_h18s/ \
  --backbone hrnet_w18_small_v2 --pretrained \
  --epochs 25 --device mps

# 2. Continual few-shot fine-tuning with memory replay
annolid-run train fast_pose \
  --data dataset/ --output run_replay/ \
  --init-weights supermouse_v24_hrnet18s/best.pt \
  --init-mode finetune --memory-replay \
  --replay-threshold 0.55 --epochs 25 --device mps

# 3. Mask-free appearance Re-ID video tracking (zero Cutie masks)
annolid-run predict fast_pose \
  --weights ./fastpose_r18/best_int8.onnx --input ./video.mp4 \
  --out ./preds_reid --temporal-smooth --appearance-reid --max-animals 2

# 4. CLE + STE QAT A8W8 rescue for MobileNetV3-Small (0.79 MB, 90.5 FPS CPU)
annolid-run quantize-pose ./fastpose_mv3/best.pt \
  --data ./dataset --qat-epochs 10 --output ./fastpose_mv3_qat

# 5. Full-session multi-animal Cutie Mask Pose ID + filter-pose cleaning
annolid-run correct-pose-ids ./cutie_masks_tracking.csv \
  --pose-source ./fastpose_raw --pose-schema ./fastpose_raw/pose_schema.json \
  --naming-style prefixed --apply \
  --output ./fastpose_cutie_corrected --report-out ./cutie_audit.json

annolid-run filter-pose ./fastpose_cutie_corrected \
  --pose-schema ./fastpose_raw/pose_schema.json \
  --min-confidence 0.25 --max-jump-px 55 --jump-mad 4.5 \
  --enforce-bone-bounds --interpolate linear --max-gap 5 \
  --method savgol --window 5 --polyorder 2 --output ./fastpose_cleaned
```

---

## 7. Limitations, Threats to Validity, and Future Work

1. **Cross-species scope & training budget:** Our 10-epoch Apple M2 MPS `HRNet-W32` reproduces SuperAnimal Table S1 (`0.952` `Openfield`, `0.891` Hungarian `TriMouse`, `0.901 ± 0.009` 3-seed 1% `TriMouse` replay, `0.992` 1% `Openfield` replay), though full 210-epoch multi-GPU schedules remain helpful to further narrow raw RMSE on crowded multi-mouse crops. We verified 3-seed resampling variance across `mouse083` and all three unseen laboratories (`Openfield` `N=10`, `TriMouse` `N ∈ {2, 7}`, and external `Caltech MARS` `N=10`); extending panoptic benchmarks to side-view quadrupeds (`SuperAnimal-Quadruped-80K`, 39 kp) remains future work.
2. **Cascade Stage-1 recall ceiling, identical-coat occlusions & bright-coat silhouette washout:** Detector-free cascades inherit Stage-1 recall (`98.2%` `Openfield`, `79.7%` `TriMouse`, `62.5%–74.8%` unseen `MARS`). While mask-free Voronoi appearance Re-ID with Fisher SNR gating (`--appearance-reid`) now closes most of the motion-only gap on visually distinct coats (`47.55% → 97.44%` IDF1 at `0.83 ms/frame` CPU, zero masks) and safely falls back to `100%` IDF1 / `0` IDSW on identical C57BL/6 mice and unevenly lit 5-zebrafish tanks, Cutie VOS mask anchoring (`98.64%` IDF1, `8` IDSW) remains essential for visually identical animals across occlusions, ghost pruning, and chimera rescue (`316` collision-guarded frames on `mouse083`). Likewise, a 3-seed factorial ablation on external `Caltech MARS` (Supplementary Table S11) confirms that opt-in `clahe_blend` (`0.35 ms/frame`) + chirality-preserving anisotropic curled-posture augmentation reduces `curled_compact` swaps (`11.41% → 9.72%`, 3/3 seeds) and narrows the white-to-black RMSE ratio (`1.575 → 1.462`, matching `224×384` resolution at `1.442`), yet cannot fully eliminate bright-coat tail RMSE without higher spatial resolution or multi-frame temporal pose context.
3. **Cross-lab anatomical slot drift & stride-2 small-sample trade-off:** Section 5.5 proves that identically named spine/tail keypoints shift by 1–2 landmarks across laboratories, making automatic Hungarian `keypoint_map` alignment essential before zero-shot evaluation or few-shot replay. Furthermore, `kp_stride=2` single-stage models require dense distilled supervision and trail `kp_stride=4` on small fine-tuning budgets (`N ≤ 280`).
4. **Cross-vendor hardware profiling:** Profiling `MobileNetV3-Small` isolated the root cause of static PTQ `A8W8` collapse (`0.0025` mAP) to extreme stem/SE activation outliers (`123.98` peak vs. `7.36` p99). Applying zero-epoch Analytical Cross-Layer Equalization (`CLE`, collapsing fused peak activation `123.98 → 21.64`) followed by 10-epoch STE QAT with FP32 teacher distillation (`annolid-run quantize-pose --qat-epochs 10`, Supplementary Table S10) rescues full `A8W8` INT8 to **`0.1021` strict MARS mAP (`40.8×` above PTQ, `88.2%` of matched QAT FP32, `127.8%` of original FP32)** at **`0.79 MB` (`2.66×` smaller) and `90.5 FPS` pure Apple M2 CPU (`1.83×` FP32, `2.05×` `A16W8`)**. Profiling beyond Apple Silicon M2 (NVIDIA TensorRT, x86 AVX-512/VNNI) remains future work.

---

## 8. Code, Data Availability & Ethics

- **Code & Reproducibility:** All models, exporters, QAT utilities (`annolid/pose/qat.py`), Cutie Pose ID auditing/GUI tools, unit tests, and benchmark scripts (`scripts/benchmark_fastpose_mars.py`, `scripts/benchmark_fastpose_superanimal.py`, `scripts/benchmark_hrnet_and_fastpose_v24.py`, `scripts/benchmark_calms21_cutie_pose_id.py`, `scripts/benchmark_fastpose_review_hardening.py`, `scripts/benchmark_fastpose_research_milestones.py`) are open-source in Annolid (`annolid/pose/`, `annolid/postprocessing/`) alongside sanitized JSON logs under `paper/annolid_fastpose/` (including [`review_hardening_results.json`](review_hardening_results.json) and [`research_milestones_results.json`](research_milestones_results.json)).
- **Ethics & Dataset Provenance:** No new live-animal experiments were performed for this work. All real recordings derive from previously published, ethically approved open behavioral datasets: CalMS21 [11], Caltech MARS Top-View [17] (`DOI: 10.22002/D1.2011`), SuperAnimal-TopViewMouse-5K V2 [13] (`DOI: 10.5281/zenodo.13757509`), and open Annolid laboratory demonstration recordings (`OFT_54`, `2019_06_26_fly2`).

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
17. C. Segalin et al., "The Mouse Action Recognition System (MARS) software pipeline for automated analysis of social behaviors in mice," *eLife*, vol. 10, e63720, 2021 (top-view dataset DOI: `10.22002/D1.2011`).
18. X. Li, Y. Grandvalet, and F. Davoine, "Explicit inductive bias for transfer learning with convolutional networks," in *ICML*, 2018.
19. J. Wang et al., "Deep high-resolution representation learning for visual recognition," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 43, no. 10, pp. 3349–3364, 2021.
20. F. Zhang et al., "Distribution-aware coordinate representation for human pose estimation (DARK)," in *CVPR*, 2020.
21. H. K. Cheng, S. W. Oh, B. Price, J.-Y. Lee, and A. Schwing, "Putting the object back into video object segmentation," in *CVPR*, 2024.
22. F. Romero-Ferrero, M. G. Bergomi, R. C. Hinz, F. J. H. Heras, and G. G. de Polavieja, "idtracker.ai: tracking all individuals in small or large collectives of unmarked animals," *Nature Methods*, vol. 16, pp. 179–182, 2019.
23. T. Walter and I. D. Couzin, "TRex, a fast multi-animal tracking system with markerless identification, and 2D estimation of posture and visual fields," *eLife*, vol. 10, e64000, 2021.
24. Z. Chen et al., "AlphaTracker: a multi-animal tracking and behavioral analysis tool," *Frontiers in Behavioral Neuroscience*, vol. 17, 1111908, 2023.
25. N. Ravi et al., "SAM 2: Segment Anything in Images and Videos," *arXiv:2408.00714*, 2024.
26. E. Ristani, F. Solera, R. Zou, R. Cucchiara, and C. Tomasi, "Performance measures and a data set for multi-target, multi-camera tracking," in *ECCV Workshops*, pp. 17–35, 2016.

---

# Supplementary Information

## S1. Synthetic Benchmarks and Qualitative Visualizations

### Table S1: Upgraded Synthetic Benchmark (`FastPose-v2.1` vs. Fair Converged SLEAP)

| Scenario | Model (Epochs) | Params | FPS (b1/b8) | RMSE | p50 | p95 | mAP | AP50 | Rec | Swap | NegFP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `single` | `SLEAP-UNet` (60ep, Fair) | 1.95M | 52.3* / 209.7† | 11.67 | 5.84 | 22.13 | 0.000 | 0.000 | 1.00 | 61.7% | 0% |
| `single` | `FastPose-v2.1-repres` (25ep) | 1.72M | 43.3 / 58.2 | 9.54 | 1.21 | 22.32 | 0.428 | 0.925 | 1.00 | 53.3% | 0% |
| `single` | **`FastPose-v2.1-shufflenet` (25ep)** | **0.50M** | **109.7 / 141.8** | **1.38** | **0.86** | **3.07** | **0.881** | **1.000** | **1.00** | **0.0%** | **0%** |
| `multi` | `SLEAP-TopDown` (60ep, Fair) | 3.87M | 56.5* / 73.3† | 14.27 | 3.44 | 24.50 | 0.082 | 0.379 | 1.00 | 20.1% | 0% |
| `multi` | `FastPose-v2.1-repres` (25ep) | 1.81M | 59.6 / 62.8 | 14.60 | 1.31 | 32.32 | 0.238 | 0.586 | 0.97 | 10.0% | 0% |
| `multi` | **`FastPose-v2.1-shufflenet` (25ep)** | **0.55M** | **118.3 / 122.5** | **6.58** | **1.10** | **16.28** | **0.472** | **0.894** | **1.00** | **2.6%** | **0%** |

*\*SLEAP ONNX CPU (4 P-cores) `b=1` forward FPS (†PyTorch MPS `b=8` end-to-end FPS). `FastPose-v2.1` measured end-to-end on ONNX CPU (4 P-cores).*

![Qualitative SFN Holdout Results and Diagnostic Evidence](figures/fig2_qualitative_sfn.png)
*Figure S1: Qualitative laboratory holdout results — (a) `mouse083` close interaction, (b) `OFT_54` global vs. local-window soft-argmax tail-pull fix (`5.5 → 1.2 px`), (c) `fly2` clean holdout (`0.27M` MV3-Small), (d) `mouse083` per-keypoint RMSE drop, and (e–f) upstream NDJSON mask drift in `fly2`.*

![Qualitative Multi-Session Caltech MARS Predictions](figures/fig7_mars_qualitative_fastpose.png)
*Figure S2: Representative held-out Caltech MARS frames from all four regimes comparing human GT (green dashed) against single-pass `FastPose-v2.2-r18` (`N=400`, `3.33 MB` CPU INT8) predictions.*

![Qualitative 27-Keypoint Panoptic Predictions](figures/fig9_superanimal_qualitative_and_transfer.png)
*Figure S3: Representative 25th-percentile 27-keypoint predictions from `SuperMouse-v2.3-r18` (`3.40 MB` CPU INT8 & `N=50` Replay) across IID `EPM` (`5.9 px`), zero-shot `DLC-Openfield` (`8.1 px`), zero-shot 3-mouse `TriMouse` (`20.0 px`), and external `Caltech MARS` (`11.6 px`, retaining all 20 unannotated keypoints).*

## S2. Extended Apple Silicon M2 Hardware Profiling

![Apple M2 Hardware Characterization](figures/fig5_cpu_mps_hardware.png)
*Figure S4: (a) ONNX CPU P-core scaling peaking at 4 P-cores and stalling by 21–37% at 8 cores (4P+4E), (b) unified 5-runtime throughput showing CPU beating MPS and CoreML on compact encoders, and (c) MPS step latency (`b=16`) and `4.63×` MPS vs. CPU training speedup.*

### Table S2: Unified 5-Repeat End-to-End Stage Latency Breakdown (`b=1` ms & `b=1 / b=8` mean ± std FPS)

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

### Table S3: Hybrid-Core CPU Thread Scaling & `channels_last` (`b=1 / b=8` FPS)

| Checkpoint (Resolution) | PyTorch NCHW | PyTorch NHWC | ONNX 1 th | ONNX 2 th | ONNX 4 P-cores | ONNX 8 (P+E) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mouse083 v2-nano` (`192×320`) | 39.9 / 34.2 | **43.8 / 49.8** | 17.9 / 18.0 | 30.5 / 31.5 | **45.9 / 48.3** | 29.4 / 34.7 |
| `mouse083 v2.1-r18` (`224×384`) | 20.5 / 17.9 | **25.8 / 21.1** | 8.0 / 8.1 | 14.3 / 15.0 | **22.5 / 23.1** | 16.2 / 18.3 |
| `OFT_54 v2.1-r18` (`192×192`) | 45.8 / 41.2 | **49.5 / 60.8** | 21.6 / 21.6 | 39.2 / 40.1 | **54.3 / 56.4** | 37.9 / 35.3 |

### Table S4: Sequential 5-Runtime CPU vs. MPS vs. CoreML Matrix (`b=1 / b=8` FPS within one thermal session)

| Dataset | Backbone (Params) | CoreML Part. | PyT CPU | ORT FP32 | ORT INT8 | PyT MPS | CoreML | Best Accuracy (mAP / AP50 / RMSE) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `OFT_54` | `shufflenet_v2` (0.50M) | 40 (45%) | 20.3 / 45.6 | **119.7** / 71.1 | 91.9 / **115.5** | 79.3 / 72.4 | 78.1 / 66.6 | 0.577 / **0.860** / **10.13 px** (INT8) |
| `OFT_54` | `mv3_small` (0.27M) | 23 (76%) | 16.3 / 36.0 | 79.6 / **100.7** | *collapsed*† | 80.1 / 53.9 | 64.2 / 14.4 | 0.482 / 0.820 / 10.70 px (FP32) |
| `OFT_54` | `resnet18` (3.18M) | 6 (81%) | 37.5 / **43.8** | 18.2 / 24.1 | 32.3 / 37.2 | 44.9 / 31.0 | **57.7** / 23.5 | **0.640** / 0.857 / 10.98 px |
| `fly2` clean | `shufflenet_v2` (0.50M) | 40 (45%) | 16.9 / 27.2 | 77.8 / 78.2 | **101.4 / 115.1** | 84.1 / 90.2 | 69.0 / 59.3 | 0.298 / **0.918** / 9.91 px (INT8) |
| `fly2` clean | `mv3_small` (0.27M) | 23 (76%) | 13.2 / 26.0 | **79.5 / 85.0** | *collapsed*† | 94.5 / 78.6 | 73.0 / 29.8 | **0.317** / 0.917 / **9.70 px** (FP32) |
| `mouse083` | `shufflenet_v2` (0.55M) | 38 (44%) | 15.0 / 22.0 | 41.6 / 52.5 | **58.8 / 73.4** | 64.6 / 53.0 | 54.7 / 32.8 | 0.105 / 0.411 / 19.30 px (FP32) |
| `mouse083` | `resnet18` (3.32M) | **4 (97%)** | 23.4 / 22.8 | 13.7 / 15.3 | 27.1 / **32.9** | 40.4 / **51.6** | **56.2** / 31.1 | **0.339 / 0.828 / 15.03 px** (INT8) |

*†Full-graph QDQ INT8 collapses `mobilenet_v3_small` (`0.000` mAP); even selective exclusion of `HardSwish`/`HardSigmoid` and output heads (`exclude_sensitive_ops=True`) yields only `0.006` mAP on `OFT_54` and `0.000` on `fly2` due to wide per-tensor SE depthwise activation ranges—use FP32 or `A16W8` (Section 5.3) on CPU for `MV3-Small`.*

## S3. Short-Clip Temporal Filtering and Upstream Mask Drift Forensics

### S3.1 Dense Contiguous Clips & Domain Limits of Viterbi Heading (Table S5)

| Unseen Clip | Temporal Filter | RMSE | p50 | p95 | mAP | Swap | Tracking CSV Eval |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `OFT_54` (`11000..11199`, 200f) | Raw | 7.39 | **1.20** | 20.97 | **0.620** | 6.50% | Centroid RMSE `4.48`, p50 `4.42`, **0 ID sw.**, rec `1.00` |
| `OFT_54` (`171.4 FPS` MPS) | One-Euro | 7.30 | 1.34 | 20.25 | 0.580 | **6.25%** | Centroid RMSE `4.93`, p50 `4.36`, **0 ID sw.**, rec `1.00` |
| `OFT_54` | **Viterbi + Conf-OE** | **7.11** | 1.29 | **19.98** | 0.592 | **6.25%** | **Centroid RMSE `4.45`, p50 `4.33`**, **0 ID sw.** |
| `mouse083` (`3700..3849`, 150f) | Raw | 21.91 | 6.96 | 48.79 | **0.279** | 1.67% | Centroid RMSE `15.72`, ID sw. `8`, rec `0.80` |
| `mouse083` (`57.3 FPS` MPS) | **One-Euro** | **21.27** | **6.84** | **46.00** | 0.275 | **1.46%** | **Centroid RMSE `15.16`, ID sw. `2` (`4×` drop)** |
| `mouse083` | Viterbi + Conf-OE | 57.87 | 7.67 | 139.9 | 0.231 | 14.17% | *Degrades on social backward retreats (keep OFF)* |
| `fly2` (`19000..19149`, 150f) | Raw → One-Euro | **11.06** | 7.6 | — | **0.167** | n/a | Centroid RMSE `14.02 → 13.94`, **0 ID sw.**, rec `1.00` |

### S3.2 Upstream Mask Drift Forensics in `2019_06_26_fly2` (Table S6)

Auditing NDJSON masks against frame pixel intensities (Figure S1e–f) explained the `15.7–17.0 px` plateau on `fly2`'s full temporal holdout (`33834..44999`):

| Frame | `head` (`px²`, centroid) | `thorax` (`px²`, centroid) | `abdomen` (`px²`) | Head Mean Intensity |
| ---: | --- | --- | ---: | ---: |
| 100 | `2,600 @ (193, 58)` | `3,968 @ (134, 55)` | 6,506 | 143 |
| 10,000 | `3,106 @ (207, 71)` | `4,606 @ (131, 61)` | 6,617 | 145 |
| 20,000 | `2,268 @ (198, 68)` | `6,008 @ (144, 80)` | 6,042 | 140 |
| 30,000 | `1,102 @ (181, 42)` | `6,359 @ (165, 78)` | 6,151 | 176 |
| 42,292 | `1,106 @ (182, 47)` | **`10,584 (+2.7×)`** | 5,958 | 161 |

## S4. Peer-Review Hardening Verification Tables

Full sanitized JSON logs: [`review_hardening_results.json`](review_hardening_results.json) and [`calms21_cutie_pose_id_results.json`](calms21_cutie_pose_id_results.json) (`scripts/benchmark_fastpose_review_hardening.py`).

### Table S7: Human-Annotated `DLC-Openfield` 5-Decoder Soft-Argmax Verification (Zero Retraining, Identical Weights)

| Inference Decoder (Identical Checkpoint, `N=100`, 54 Test Frames) | RMSE | p50 | p90 | PCK@10 | mAP ($\sigma=0.05$) | COCO mAP ($\sigma=0.10$)\* | Local vs. Row Paired Δpx (95% CI, Wilcoxon `p`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Global Soft-Argmax (2D heatmap only) | 30.22 | 25.28 | 40.60 | 7.9% | 0.001 | 0.145 | `-14.49` (`[-16.56, -12.60]`, `p = 1.72e-10`) |
| Global Soft-Argmax (v1 2D+1D blend) | 20.50 | 15.30 | 30.35 | 24.5% | 0.008 | 0.555 | `-4.90` (`[-6.03, -3.77]`, `p = 2.03e-8`) |
| Hard Argmax (2D discrete peak) | 19.34 | 8.66 | 22.71 | 57.9% | 0.073 | 0.777 | `-0.58` (`[-0.82, -0.36]`, `p = 4.65e-5`) |
| Global Soft-Argmax (1D SimCC only)† | **16.33** | 8.47 | 24.67 | 60.2% | **0.084** | **0.813** | *Lower tail RMSE; coarser p50/PCK@10* |
| **Local-Window Soft-Argmax (FastPose)** | 18.72 | **7.92** | **22.65** | **66.7%** | 0.081 | 0.785 | **Reference (best p50, p90, PCK@10)** |

*\*Exact `pycocotools` COCO OKS with ground-truth bounding-box area ($\sigma=0.10$); under tighter keypoint-hull area ($\sigma=0.10$), mAP rises identically from `0.032` (2D global) and `0.197` (v1 blend) to `0.574` (local-window) and `0.586` (SimCC-only). †1D SimCC KL-divergence yields sharper unimodal marginals than 2D Focal-BCE heatmaps, isolating 2D global soft-argmax as the primary driver of inward pull while local-window 2D+1D fusion achieves the highest sub-pixel precision (`p50`, `p90`, `PCK@10`).*

### Table S8: 3-Seed Random Frame-Draw & Optimization Variance (`seeds = 42, 43, 44`) Across All Three Unseen Labs

| Unseen Laboratory & Budget | Method | RMSE (px) | p50 (px) | Primary mAP\* | Secondary Metric | Unann. Drop | Stability / Retention Note |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `DLC-Openfield` (`N=10`, 1%) | ImageNet Transfer | `91.22 ± 6.15` | `63.43 ± 3.11` | `0.006 ± 0.002` | — | `2.17 ± 0.98 / 23` | IID mAP `0.001 ± 0.001` |
| | **SuperMouse + Replay** | **`22.87 ± 11.06`** | **`5.62 ± 0.57`** | **`0.891 ± 0.049`** | — | **`0.08 ± 0.13 / 23`** | **IID mAP `0.611 ± 0.017`** |
| `TriMouse` (`N=7`, 5%, 3 mice) | ImageNet Transfer | `67.10 ± 1.20` | `43.33 ± 3.62` | `0.046 ± 0.031` | Test9 `0.055 ± 0.033` | — | Eval45 mAP (col. 5) |
| | **SuperMouse + Replay** | **`22.10 ± 1.05`** | **`7.83 ± 0.48`** | **`0.746 ± 0.020`** | **Test9 `0.761 ± 0.021`** | — | Consistent across all 3 draws |
| `TriMouse` (`N=2`, ~1.3%, 6m) | ImageNet Transfer | `79.59 ± 6.05` | `49.35 ± 2.82` | `0.017 ± 0.012` | Test9 `0.019 ± 0.013` | — | Eval45 mAP (col. 5) |
| | SuperMouse + Replay | `34.58 ± 20.07` | `8.53 ± 0.45` | `0.709 ± 0.018` | Test9 `0.720 ± 0.030` | — | 1-stage `O(1)` from 2 frames |
| | **`HRNet-W32` Hung. Replay** | **`14.36 ± 1.54`** | **`3.91 ± 0.20`** | **`0.948 ± 0.001`** | **Test9 `0.901 ± 0.009`** | — | **Matches Ye et al. `0.903` (1%)** |
| `Caltech MARS` (`N=10`, 400m) | ImageNet v2.2 (7kp) | `84.25 ± 8.80` | `69.66 ± 1.06` | `0.000 ± 0.000` | AP50₀.₁₀ `0.002 ± 0.001` | n/a | Swaps `48.25 ± 2.39%` |
| | **SuperMouse-Sliced (7kp)** | **`38.72 ± 8.30`** | **`14.00 ± 0.43`** | **`0.360 ± 0.037`** | **AP50₀.₁₀ `0.744 ± 0.016`** | n/a | **Swaps `5.44 ± 0.23%`** |
| | **SuperMouse-Replay (27kp)** | `43.02 ± 8.27` | `14.72 ± 0.57` | `0.349 ± 0.027` | AP50₀.₁₀ `0.736 ± 0.022` | **`0.01 ± 0.01 / 20`** | Swaps `5.55 ± 1.11%`; 27kp intact |

*\*Primary column reports COCO OKS mAP ($\sigma=0.10$) on `DLC-Openfield` and `TriMouse` (Eval45), and strict AP50 ($\sigma=0.05$) on external `Caltech MARS` (strict mAP₀.₀₅: `0.000 ± 0.000` ImageNet vs. `0.108 ± 0.009` `SuperMouse-Sliced` and `0.099 ± 0.013` `SuperMouse-Replay`).*

### Table S9: Identical-Appearance Multi-Animal & Mixed-Part COCO RLE Stress Tests

| Stress-Test Scenario (Frames / Inst.) | Before IDF1 | After IDF1 | CLEAR-MOT IDSW | RMSE (px) | Spans | Clicks | Audit / Detection Verification |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Real 5-Zebrafish Clean Cutie (164f / 820) | 21.8% | **100.0%** | `659 → 0` | `329.93 → 0.00` | 2 | 0 | Unscrambles 5 identical fish; **0 false swaps** |
| Real 5-Zebrafish `fish_2 ↔ fish_4` (164f / 820) | 95.1% | **100.0%** | `4 → 0` | `22.35 → 0.00` | 2 | 2 | Pinpoints `[45, 65]`, scoped `['fish_2', 'fish_4']` (`82.0×` comp.) |
| 120f Crossing Injected Mask Swap (120f / 240) | 50.0% | **100.0%** | `2 → 0` | `83.72 → 0.00` | 1 | 1 | Pinpoints exact `f=60` (`120×` compression) |
| 3D `same_strain_c57_huddle` Swap+Chim. (10f) | 70.0% | **100.0%** | `2 → 0` | `140.50 → 2.67` | 1 | 0 | 8 chimera kps rescued; 2 boundary collisions held |
| 3D `same_strain_c57_huddle` Mask Swap (10f) | 50.0% | **100.0%** | `2 → 0` | `228.60 → 0.00` | 1 | 1 | Pinpoints exact mid-huddle swap `f=5` |
| `social_huddle` Mixed-Part COCO RLE (14f) | 100.0% | **100.0%** | **0** | **0.00** | **0** | 0 | Filters duplicate `mouse_2:head/torso`; 0 false alarms |

## S5. Post-v2.4 Research Milestones: CLE+QAT `A8W8` Rescue & 3-Seed Coat-Contrast Ablation

Full sanitized JSON log: [`research_milestones_results.json`](research_milestones_results.json) (`scripts/benchmark_fastpose_research_milestones.py`, `scripts/plot_fastpose_research_milestones.py`).

![Post-v2.4 Research Milestones: Mask-Free Re-ID, MobileNetV3-Small CLE+QAT A8W8 Rescue, and 3-Seed Coat-Contrast Ablation](figures/fig12_research_milestones.png)
*Figure S5: Post-v2.4 technical research milestones — (a) full-session 4,881-frame CalMS21 mask-free Voronoi pose-corridor Re-ID (`47.55% → 97.44%` IDF1, zero masks) with Fisher SNR safety gating (`100%` IDF1 on 5-zebrafish tank glare); (b) `MobileNetV3-Small` fast `A8W8` rescue via zero-epoch Analytical `CLE` (`123.98 → 21.64` fused peak) + 10-epoch STE QAT (`0.0025 → 0.1021` strict mAP at `0.79 MB` and `90.5 FPS` pure CPU); and (c) 3-seed coat-contrast & curled-posture augmentation ablation vs. `224×384` resolution on external `Caltech MARS`.*

### Table S10: `MobileNetV3-Small` Fast `A8W8` INT8 Rescue via Analytical `CLE` + STE QAT (`Caltech MARS` `mars_eval_400`, `N=200`, `192×320`)

| `MobileNetV3-Small` Variant (`192×320`) | Size | CPU `b=8` | CPU `b=1` | Strict mAP | Retention (Orig / QAT FP32) | AP50 | RMSE (px) | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 Baseline (25 ep, peak act `123.98`) | 2.10 MB | 49.4 FPS | 46.8 FPS | 0.0799 | 100.0% / 69.1% | 0.2805 | 32.76 | 95.8% |
| PTQ MinMax `A8W8` (collapsed) | **0.79 MB** | **95.3 FPS** | **86.8 FPS** | 0.0025 | 3.1% / 2.2% | 0.0145 | 171.15 | 16.0% |
| PTQ Percentile-99.9 `A8W8` (all ops) | **0.79 MB** | 92.8 FPS | 85.8 FPS | 0.0041 | 5.1% / 3.5% | 0.0258 | 111.98 | 58.0% |
| PTQ `A16W8` (paper workaround) | 1.36 MB | 44.1 FPS | 43.1 FPS | 0.0812 | 101.6% / 70.2% | 0.2740 | 33.34 | 96.3% |
| Analytical `CLE` (0 ep, peak `21.64`) + PTQ `A8W8` | **0.79 MB** | 89.3 FPS | 84.4 FPS | 0.0302 | 37.8% / 26.1% | 0.1068 | 65.51 | 87.8% |
| `CLE` + STE QAT FP32 (10 ep, peak `23.58`) | 2.10 MB | 47.9 FPS | 45.8 FPS | **0.1157** | **144.8%** / 100.0% | **0.3706** | **29.46** | **96.8%** |
| **`CLE` + STE QAT `A8W8` (ALL ops, MinMax)** | **0.79 MB** | **90.5 FPS** | **83.2 FPS** | **0.1021** | **127.8% / 88.2%** | **0.3427** | 31.59 | 96.5% |
| `CLE` + STE QAT `A8W8` (excl. heads, MinMax) | **0.79 MB** | 88.1 FPS | 81.0 FPS | 0.0985 | 123.3% / 85.1% | 0.3416 | **30.83** | 96.5% |

### Table S11: 3-Seed Coat-Contrast (`clahe_blend`) & Curled-Posture Augmentation vs. Input Resolution (`Caltech MARS` `mars_eval_400`)

| Condition (`ResNet-18`, External MARS) | Strict mAP | AP50 | RMSE (px) | p50 (px) | Black RMSE | White RMSE | W/B Ratio | Curled Swap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0` Control Standard (3 seeds, `192×320`) | `0.232 ± 0.011` | `0.569 ± 0.019` | `24.97 ± 1.08` | `9.99 ± 0.18` | **`18.93 ± 0.18`** | `29.80 ± 2.12` | `1.575 ± 0.122` | `11.41 ± 0.84%` |
| `B1` `clahe_blend` (`0.35 ms/f`, 3 seeds) | **`0.233 ± 0.010`** | **`0.571 ± 0.012`** | `25.60 ± 0.49` | **`9.90 ± 0.15`** | `19.57 ± 0.49` | `29.61 ± 1.59` | `1.513 ± 0.082` | `11.11 ± 1.08%` |
| `B3` `clahe_blend` + Curled Aug (3 seeds) | `0.218 ± 0.011` | `0.550 ± 0.023` | **`24.70 ± 0.69`** | `10.20 ± 0.25` | `19.78 ± 0.73` | **`28.89 ± 0.69`** | **`1.462 ± 0.050`** | **`9.72 ± 1.59%`** |
| `v22_r18_n400_192` (`N=400`, `192×320`) | **0.2619** | **0.6062** | 23.77 | 9.65 | **18.25** | 28.37 | 1.555 | 11.73% |
| `v22_r18_n400_224` (`N=400`, `224×384`) | 0.2549 | 0.5927 | **22.94** | **9.46** | 18.56 | **26.75** | **1.442** | **9.69%** |
