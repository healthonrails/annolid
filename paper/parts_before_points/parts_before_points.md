# Parts Before Points: Chirality-Free Anatomical Part Segmentation, Digital Twin Synthesis, and Zero-Label Self-Distillation for Cross-Laboratory Multi-Animal Pose Estimation

**Chen Yang**
Department of Psychology, Cornell University (`cy384@cornell.edu`)

---

## Abstract

Markerless multi-animal pose estimation degrades whenever camera geometry, fur contrast, lighting, or cranial implants shift. Directly regressing keypoints from synthetic 3D renders suffers texture overfitting and *chirality entanglement*. We present **Parts Before Points**, decoupling pose into chirality-free body-part segmentation (`head`, `snout`, `ear`, `torso`, `tail`) and an analytic spine-axis chirality solver. We instantiate this in `YOLO11n-seg`, a 581 KB coat-invariant VOS head (`Cutie-BodyPartSeg v2`), and a 234K velocity-field-regularized dual-gated U-Net (`MorphNet-v3`), trained via procedural **Digital Twin v4** (`DT-v4`) with dual-scale tailless ROI framing and entropy-driven **Active Digital Twin Synthesis (ADTS)**. On CalMS21/MARS video (`mouse083`), **Parts2Points-Distill** (38–55 FPS) cuts RMSE 49.9% (Holm $p=2.20\times 10^{-22}$) and swaps 8.4×, breaking confirmation bias ($p=1.33\times 10^{-23}$). Across 400 MARS mice, raw-RGB **Parts2Points-Distill** (65.5% uncond.) and auto-box SAM 2.1 (61.3%) outperform a 3,950-image `FastPose-TVM5K` ResNet-18 (33.1%); on tracked silhouettes across MARS, 13 real labs (`TVM5K`, $n=245$), and 8 `Tri-Mouse` videos ($n=328$), 3-seed **DT-v4 + 0-Label Distillation** reaches **77.4% ± 0.1%** MARS ($p=6.4\times 10^{-5}$), lifts `TVM5K` 2.6× (**40.6%**, 13-lab $p=0.0005$) and `Tri-Mouse` 8.8× (**46.2%**, 8/8 videos, $p=0.0078$), transfers to `MorphNet-v3` (**82.6%** Tri-Mouse, **51.7%** TVM5K), and suggestively raises temporal DeepLabCut ethology Macro-F1 from 67.7% (68.6% silhouette+DLC) to **71.4%** (unadjusted $p=0.039$ vs. silhouette+DLC; $p=0.078$ vs. DLC).

---

## Key Verified Results Summary

*Canonical formatted manuscripts:* [parts_before_points.tex](parts_before_points.tex) (2-column journal edition) and [arxiv/main.tex](arxiv/main.tex) (classic 1-column arXiv AutoTeX edition), backed by verified JSON bundles [paper_stats_and_kinematics.json](paper_stats_and_kinematics.json), [caltech_mars_cutie_v2_results.json](caltech_mars_cutie_v2_results.json), [digital_twin_v4_benchmark_results.json](digital_twin_v4_benchmark_results.json), and [parts_before_points_eval_suite.json](parts_before_points_eval_suite.json).

### 1. Single-Rig Sim-to-Real & Causal Confirmation-Bias Control (`mouse083`, Raw RGB)
- **Zero-shot `YOLO11n-seg` Parts → Pose** vs. direct `YOLO11n-pose` Sim v3: median error drops **34.4%** (`22.34 → 14.66 px`, 7-test Holm $p=1.11\times 10^{-7}$), PCK@16 rises **+20.1 pts** (`34.3% → 54.4%`), mean OKS rises `0.232 → 0.379`, and L/R swaps drop **39%** (`12.46% → 7.61%`).
- **Same-paradigm control (`Points2Points-Distill`)** stalls (`p50` `22.34 → 22.45 px`, PCK@16 `34.4%`, nose `34.99 → 40.09 px`).
- **Cross-paradigm `Parts2Points-Distill` (Gated, 38–55 FPS)** cuts RMSE **49.9%** (`54.31 → 27.20 px`, Holm $p=2.20\times 10^{-22}$), beats `Points2Points-Distill` (Holm $p=1.33\times 10^{-23}$) and its own teacher ($p=6.95\times 10^{-11}$), cuts swaps **8.4×** (`12.46% → 1.48%`, resident `0.51%`), and closes **83.3%** of the RMSE gap and **93.1%** of the swap gap to 20-real-label `AL-20*`.
- **Zero-GT-Seed VOS-Detector Fusion** achieves 100% recall on `clip_0_299` (`15.02 px` p50, dyadic nose-to-nose $r=0.936$, Contact F1 `0.814`) with zero manual frame-0 seeds; `P2P-Distill` transfers inductively to unseen `OFT_54` (`91.0%` rotated recall, `71.0%` validity).

### 2. Multi-Session Caltech MARS (`mars_eval_400`), External Baselines, Auto-Masks & Fair Backbone Control
- **Raw-RGB / Auto-Detected (0 GT masks):**
  - Lightweight in-house `FastPose-TVM5K R18` (3.40M params, 192×256, 10 epochs, 3,950 real TVM5K LOO images; distinct from official DeepLabCut SuperAnimal weights) zero-shot on MARS: `33.1%` uncond (`54.9%` matched @ `60.3%` recall; Black `59.9%` vs. White `6.3%` coat collapse). Adding real MARS fine-tuning lifts `FastPose-TVM5K` to `75.1%` uncond (`79.2%` matched) at `N=10` frames and `79.9%` (`83.8%` matched) at `N=50` frames.
  - `ImageNet-R18` fine-tuned on real MARS frames: `N=10` `19.1%`, `N=50` (100 mice) `60.3%`, `N=200` (400 mice) `81.5%`.
  - Auto-box `P2P-Box → SAM 2.1 → Cutie-BPS v2` (0 real labels, 0 GT boxes): `61.3%` uncond (`74.7%` matched, `92.1%` polarity).
  - Standalone `Parts2Points-Distill` (0 MARS labels, 42.8/54.7 FPS): **`65.5%`** uncond (**`79.2%`** matched, **`97.0%`** polarity, `3.6%` swap).
  - Root cause of zero-shot `YOLO11n-seg` reversal (`63.0%` matched vs. `70.6%` direct pose): full-frame 512 px `YOLO11n-seg` achieves `81.5–92.5%` torso and `70.5–72.5%` head recall, but only `14.0%` (black) / `38.5%` (white) snout and `5.0–10.5%` tail recall across MARS sessions.
- **Tracked-Mask Pipelines (100% SAM 2.1 recall):** `Cutie-Pose v1` `54.8%` → `Cutie-BPS v1` `65.4%` → `Cutie-BPS v2 (Sim v3, 1x)` `69.7%` → `Cutie-BPS v2 + 0L MARS (1x)` `76.3%` → **`DT-v4 Full + 0L (s42)` `77.6%`** (White BALB/c `67.1%`, Curled `60.1%`, AUROC `0.832`).
- **Fair Retrained Backbone Audit (3 seeds, `N=450` `DT-v4 Core`, exact `.npz` masks):** Untouched upstream `cutie-base-mega.orig.pth` (35.0M, 133.9 MB, zero part pretraining) achieves **`58.8 ± 2.6%`** MARS, `30.6 ± 6.4%` TVM5K, `47.5 ± 5.7%` Tri-Mouse, and `0.592` DTv4-Val mIoU vs. 4.43× smaller compressed `cutie-sam3-bodyparts.pth` (15.8M, 30.3 MB: `57.4 ± 4.6%`, `32.3 ± 1.8%`, `48.3 ± 1.8%`, `0.588`), ruling out backbone-pretraining leakage while delivering `1.27×` faster CPU streaming (`385.9 ms` vs. `490.3 ms`).
- **Full End-to-End Latency (`1024×570`, 2 mice/frame, Apple M2):** `P2P-Distill` `42.8 FPS` (CPU) / `54.7 FPS` (MPS); `Streaming VOS` `2.42 FPS` (`413.0 ms`, CPU; `464.5 ms` / `2.15 FPS` including `51.5 ms` ROI-crop/warp glue) / `3.97 FPS` (`251.8 ms`, MPS); `Cold Auto-Detect E2E` `0.54 FPS` (CPU) / `0.74 FPS` (MPS) single-step (`0.45 / 0.63 FPS` with 2× cold Cutie encode+decode); `MorphNet-v3` `60.8 ms` (2 ROIs, CPU).

### 3. Multi-Laboratory Transfer (`TVM5K` 13 Labs & `maDLC Tri-Mouse` 8 Videos), `MorphNet-v3`, & Calibrated Pooling
- **True end-to-end 3-seed E1b (`ddof=1`, independent seeds `42/123/777`):** `DT-v4 Full + 0-Label Distillation` achieves **`77.4 ± 0.1%`** MARS (3-seed cluster $p=6.4\times 10^{-5}$, Holm `0.00045` vs. `Sim v3+0L` `75.6 ± 0.4%`), **`40.6 ± 3.0%`** across all 13 `TVM5K` labs (**2.6×** `Sim v3+0L` `15.6%`; 12/13 labs, 0 losses, cluster $p=0.00049$, Holm $p=0.0034$), and **`46.2 ± 1.3%`** across 8 `Tri-Mouse` videos (**8.8×** `Sim v3+0L` `5.2%`; 8/8 videos $p=0.0078$; 7-untouched instance-pooled `45.6 ± 1.0%` vs. `5.1 ± 1.6%`, 7/7 videos $p=0.0156$).
- **SVF-Regularized Dual-Gated `MorphNet-v3` (234K params):** Exact winning-orientation unrotated forward-difference Jacobian audit confirms $\le 0.0008\%$ SVF warp folding (`0.0000%` on MARS/Tri-Mouse, $\min J_f \ge +0.036$) with foreground fusion gate $\bar{g}=0.032\text{--}0.052$. Zero-shot `DT-v4` adaptation lifts tracked-mask `MorphNet-v3` to **`82.6%`** Tri-Mouse (`81.9%` on 7 untouched videos) and **`51.7%`** 13-lab TVM5K.
- **Calibrated Polarity-Gated Log-Opinion Pooling** (fit purely on synthetic `dt_v4_val`, 0 real labels, commensurable QC score $H(P_{\text{pool}};M)+\mathbb{I}[\text{disagree}]$) eliminates linear-blend Tri-Mouse collapse (**`56.1% → 75.9%`**, +19.8 pts, polarity `72.6% → 92.4%`, swap `25.9% → 7.0%`, pooled QC AUROC `0.829` MARS / `0.716` TVM5K / `0.568` Tri-Mouse).

### 4. De-Confounded Temporal Ethology (`Sturman OFT`), Pure-Synthetic Ablations, & True Streaming VOS
- **De-confounded Sturman OFT (8-video LOVO, 446 consensus frames, uniform `fp32`):**
  - Static single-frame regime: `Static DLC` `53.7%`, `Sil + Static DLC` `56.7%`, `Sim v3 + Sil + Static DLC` `59.6%`, `DT-v4 Full+0L + Sil + Static DLC` `59.9%` (8-video $p=0.31$ vs. `Sil+DLC`, $p=1.00$ vs. `Sim v3`).
  - Continuous-window temporal regime ($\pm 12$ frames = $\pm 0.48\text{ s}$ from full DLC CSVs): `Temporal DLC` `67.7%` (8/8 over static, $p=0.0078$), `Sil + Temp. DLC` `68.6%`, `DT-v4 Parts-Only + Temp. DLC` **`70.0%`** (retaining ROI width & DLC wall distance), **`DT-v4 Full+0L Sil+Parts + Temp. DLC` `71.4%`** (8-video `71.0 ± 5.4%`, 6-untouched `70.6%`, Grooming `72.4%`, Supported `81.6%`; exploratory paired 8-video Wilcoxon unadjusted $p=0.039$ vs. `Sil + Temp. DLC`, Holm $p=0.273$; $p=0.078$ vs. `Temp. DLC`; 6 untouched videos $p=0.156$), and **`DT-v4 All (Iso) Sil+Parts + Temp. DLC` `72.8%`** (6-untouched `71.9%`, $p=0.078$, $p_6=0.156$).
- **De-confounded pure-synthetic `DT-v4` ablations (`N=450`, 3 seeds, `ddof=1`, 0 real videos):**
  - Dual-scale tailless ROI framing: **`+16.7 pts` MARS** (`40.9% → 57.6%`), `+5.6 pts` TVM5K (`27.3% → 32.8%`), and `+0.150` 3D-OOD mIoU (`0.294 → 0.444`).
  - Articulated ethogram physics vs. locomotion-only: **`+5.3 pts` pooled / `+4.4 pts` lab-macro TVM5K** (12/13 labs, $p=0.0134$).
  - Pure-synthetic `ADTS` vs. matched `Home-Cage Uniform`: decomposes prior `+6.2 pt` `ADTS-MARS` gain into `+3.3 pts` home-cage arena match + `+2.9 pts` Real2Sim photometry/bg, while pure-synthetic `ADTS` cuts 3-seed MARS variance **3.2×** (`1.56% → 0.49%`) and boosts Tri-Mouse **`+5.8 pts`** (`33.6% → 39.5%`, 8/8 videos, $p=0.0078$) with a `-2.7 pt` MARS trade-off (`60.9% → 58.2%`).
  - Pelage geometry trade-off: bristle `cones` boost monochrome MARS `+7.3 pts` (`64.9%` vs. `57.6%`, $p<10^{-4}$) and 3D-OOD (`0.499` vs. `0.444`), while smooth `gaussian` pelage tightens backlit Tri-Mouse (`48.0 ± 1.8%` vs. `44.1 ± 6.9%`).
  - Balanced 50/50 validation split: `0.00 pt` change on both `Sim v3` and `DT-v4 Core`.
- **True Streaming VOS on `CalMS21-Temporal` (359 mounting instances, `0/359` mask fallbacks):** Persistent `InferenceCore` + warped `prev_part_probs` lifts pooled PCK `31.5% → 36.6%` (untouched `mouse080/084`: `28.2% → 28.4%` PCK, polarity `57.7% → 74.9%`, swaps `40.2% → 20.9%`), boosts overall polarity `68.3% → 83.3%`, raises curled PCK `13.3% → 20.8%` (curled polarity `89.5%`), and slashes curled swaps **6.5×** (`27.3% → 4.2%`).

---

## Governance & Availability

- **Code Availability:** Annolid repository at `https://github.com/healthonrails/annolid` under `CC BY-NC 4.0` (`annolid/sim2real/`, `annolid/postprocessing/body_part_to_pose.py`, `annolid/segmentation/cutie_vos/`, `annolid/segmentation/mouse_part_network.py`, `scripts/generate_digital_twin_v4_datasets.py`, `scripts/generate_dt_v4_ablation_splits.py`, `scripts/benchmark_digital_twin_v4_bodyparts.py`, `scripts/run_parts_before_points_eval_suite.py`); a pinned release tag and pre-trained weights will be archived on Zenodo upon publication.
- **Data Availability:** Public open neuroscience archives (Caltech MARS DOI `10.22002/D1.2011`, CalMS21 `CC BY-NC-SA 4.0`, SuperAnimal TopViewMouse-5K V2 DOI `10.5281/zenodo.13757509`, maDLC Tri-Mouse `LGPL-3.0`, Sturman et al. OFT, and Annolid tethered *Drosophila* `2019_06_26_fly2.mp4`) plus deterministic synthetic generators.
- **Animal Ethics:** Zero new animal experiments; exclusively public datasets and 3D computer-graphics simulations.
- **Funding & Competing Interests:** Department of Psychology, Cornell University; no external grant funding; no competing interests.
