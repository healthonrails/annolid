# MorphAtlas: Diffeomorphic 3D-Atlas Registration and Physics-Grounded Neural Morphing for Animal Anatomy

**Author:** Chen Yang, Computational Physiology Laboratory, Department of Psychology, Cornell University (`cy384@cornell.edu`)

**Editions & Artifacts:**
- 2-column journal manuscript: [morphatlas.tex](morphatlas.tex) / [morphatlas.pdf](morphatlas.pdf)
- 1-column arXiv preprint: [arxiv/main.tex](arxiv/main.tex) / [arxiv/main.pdf](arxiv/main.pdf)
- Clean-room arXiv AutoTeX package: [arxiv_submission_morphatlas.tar.gz](arxiv_submission_morphatlas.tar.gz)
- Bibliography: [references.bib](references.bib)
- Canonical evaluation suite JSON: [morphatlas_v2_eval_suite.json](morphatlas_v2_eval_suite.json)
- Quality & peer-review history: [paper_quality_history.json](paper_quality_history.json)

---

## Abstract

Dense anatomical segmentation inside tracked animal silhouettes enables mask-contained pose estimation, occlusion reasoning, and cross-laboratory transfer without manual keypoint labeling, yet unconstrained pixel classifiers fold anatomically, flip head-tail polarity under coat-contrast shifts, and degrade across laboratories. We present **MorphAtlas v2**, a unified diffeomorphic framework inside Annolid combining:
1. **ANTs SyN+ v2** — a zero-parameter symmetric diffeomorphic 3D-atlas registrar equipped with a discrete Jacobian barrier (Proposition 1) provably enforcing $\det J_h(\phi) > 0.05$ across the entire grid (0.000% folding) and 0 px mask containment leakage (+0.19 ms overhead).
2. **MorphNet-v4** — a 234,070-parameter neural stationary velocity-field (SVF) network (646.97 KB FP16 `.pt`, 1.118 MB stripped FP32 `.onnx`) trained exclusively on 480 pure-synthetic crops uniting procedural ellipsoids, a pure-CPU 26-DOF MuJoCo+Blender 6-assay mouse twin (6,202 vertices, 12,400 faces, 9 organs, 78.0 ms/crop, zero OpenGL), and procedural Three.js Gaussian-pelage (`DT-v4`) scenes with coat-polarity inversion.
3. **Zero-Veto Bayesian MoE & Orientation-Aware Active QC** — entropy-gated linear opinion pooling (Proposition 2, sharp bound $\tilde{p}_{c^*} \ge 7\eta/(28-8\eta) > \eta/4$) paired with orientation-aware Active QC ($U_{\text{ori}}$).

With zero real mouse labels, cross-engine MuJoCo+Blender lifts held-out Three.js `Sim-v3` mIoU by +10.9 points (51.3% to 62.2%), while Unified MorphNet-v4 reaches 70.3% on held-out `Sim-v3` (+19.0 points over Ellipsoid), attains **68.7%** mIoU / **78.3%** 3D PCK across 36 independent randomized MuJoCo episodes (31.72 mm world / 9.64 mm pose train-test separation), reaches **31.5%** zero-shot 11-part fine mIoU, and transfers zero-shot across 973 real mice from three multi-institution archives: **71.4%** PCK@0.20L on Caltech MARS-400 (74.2% on 22 verified implanted residents; 63.4% on paired white intruders; pure MuJoCo+Blender reaches 71.9% MARS / 80.1% Tri-Mouse), **51.7%** across 13 sub-datasets of SuperAnimal TopViewMouse-5K (+9.3 points over an exact 1-to-1 iso-data 511,446-parameter 8-channel canonical U-Net), and **77.9%** across 8-video maDLC Tri-Mouse (+9.1 over iso-data 511K U-Net). Orientation-aware Active QC raises multi-lab failure AUROC to 0.70–0.89 across archives (cutting Risk–Coverage AURC by up to 51%), *in-silico* mouse-to-rat transfer on an articulated 41-bone LBS Long-Evans Rat v2 twin reaches **53.3%** mIoU (98.6% polarity, 0.000% fold), and pure-CPU Apple M2 ONNX runs at **98.7 FPS** (10.13 ms, 107.5 MB torch-free pipeline / 60.1 MB bare ORT RSS; 113.7 FPS warp-free `Direct-No-SVF` at 0.945 MB).

---

## Key Quantitative Results (Single Pure-CPU Cohort, 3-Seed Mean ± SD, 0 Real Training Labels)

### 1. 3D Digital Twin Benchmarks (616 Instances Across 36 Independent MuJoCo Episodes & Three.js Suites)

| Method | Sim-v3 Labels | MuJoCo 36-Ep mIoU (%) | MuJoCo 3D PCK (%) | DT-v4 Val (%) | Held-Out Sim-v3 (%) | Three.js All (%) | Three.js 7-OOD (%) | Fold (%) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ANTs SyN+ v2 (0 params, Barrier) | 0 | 49.8 ± 0.0 | 72.7 | 46.5 ± 0.0 | 57.0 ± 0.0 | 51.4 ± 0.0 | 48.7 | **0.000** |
| MorphNet-v3 Ellipsoid | 0 | 50.6 ± 0.8 | 72.6 | 46.1 ± 0.4 | 51.3 ± 1.0 | 65.0 ± 0.6 | 64.1 | **0.000** |
| MorphNet-v4 MuJoCo+Blender | 0 | **69.5 ± 1.4** | 76.1 | 48.8 ± 1.1 | 62.2 ± 2.2 | 55.8 ± 0.5 | 53.5 | **0.000** |
| MorphNet-v4 DT-v4 Three.js | 0 | 54.3 ± 0.8 | 76.0 | **64.8 ± 2.2** | 69.4 ± 2.8 | **66.3 ± 1.8** | 64.2 | **0.000** |
| MorphNet-v4 MuJoCo+DT-v4 (0 Ellip.) | 0 | 67.1 ± 0.4 | 75.8 | 58.4 ± 2.3 | 68.5 ± 3.4 | 62.0 ± 2.8 | 60.1 | **0.000** |
| **MorphNet-v4 Unified (Single-Pass)** | 0 | 65.9 ± 1.6 | 76.2 | 55.9 ± 0.6 | 70.3 ± 0.6 | 62.0 ± 1.8 | 59.4 | **0.000** |
| **MorphNet-v4 Unified + Trunk Zoom** | 0 | 68.7 ± 1.6 | **78.3** | 57.4 ± 0.8 | **70.5 ± 0.7** | 61.8 ± 2.2 | 59.2 | **0.000** |
| Hybrid-v2 Bayesian MoE ($\beta=0.45$) | 0 | 64.4 ± 1.6 | 75.2 | 53.4 ± 0.6 | 68.9 ± 1.3 | 62.5 ± 1.3 | 60.0 | **0.000** |
| Hybrid-v2 Log-Opinion ($\beta=0.45$) | 0 | 61.2 ± 1.7 | 74.8 | 51.4 ± 0.5 | 66.6 ± 1.3 | 60.0 ± 1.4 | 57.4 | **0.000** |
| Sup. Matched 8-Ch Unified (511K) | 0* | 64.2 ± 1.0 | 73.2 | 55.0 ± 1.9 | 69.3 ± 1.1 | 61.7 ± 0.7 | 59.4 | N/A |
| MorphNet-v4 Replay FT ($N=200$) | 200 | 58.5 ± 1.2 | 75.6 | **63.1 ± 1.3** | 77.6 ± 1.1 | **68.4 ± 2.0** | **65.9** | **0.000** |
| MorphNet-v4 No-Replay FT ($N=200$) | 200 | 59.8 ± 0.2 | 74.4 | 61.4 ± 2.1 | **78.5 ± 0.3** | 66.3 ± 1.8 | 63.4 | **0.000** |

### 2. Multi-Institution Real External Validation (973 Real Mice, 0 Real Labels)

| Method | MARS-400 PCK (%) | C57 / BALB | Imp22 / Int22 | TVM5K 13-Sub PCK (%) | TVM Macro | Tri-Mouse PCK (%) | MARS / TVM AURC ($\downarrow$) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ANTs SyN+ v2 (Barrier) | 63.6 ± 0.0 | 69.1 / 58.2 | 59.7 / **66.9** | 44.4 ± 0.0 | 37.2 | 74.3 ± 0.0 | 0.254 / 0.392 |
| MorphNet-v3 Ellipsoid | 68.8 ± 2.4 | 76.3 / 61.3 | 67.8 / 58.0 | 46.1 ± 2.1 | 41.3 | 71.5 ± 1.8 | 0.134 / 0.480 |
| MorphNet-v4 MuJoCo+Blender | **71.9 ± 1.3** | **79.6** / **64.3** | 74.0 / 59.7 | 50.5 ± 1.6 | 42.7 | **80.1 ± 1.7** | 0.132 / 0.398 |
| **MorphNet-v4 Unified (234K)** | 71.4 ± 0.6 | 79.1 / 63.6 | 74.2 / 63.4 | **51.7 ± 2.0** | **44.3** | 77.9 ± 1.7 | 0.132 / 0.384 |
| No-SVF Direct+COV (Warp-Free) | 71.3 ± 1.4 | 79.5 / 63.0 | 71.0 / 59.3 | 51.8 ± 0.4 | 43.1 | 80.7 ± 1.6 | 0.167 / 0.472 |
| Hybrid-v2 Bayesian MoE | 70.5 ± 0.4 | 78.1 / 62.9 | 73.2 / 62.8 | 47.9 ± 2.4 | 39.6 | 75.8 ± 1.6 | 0.150 / **0.358** |
| Sup. Matched 8-Ch Unified (511K) | 71.1 ± 0.7 | 80.4 / 61.7 | **77.1** / 48.3 | 42.4 ± 1.1 | 40.6 | 68.8 ± 1.8 | **0.131** / 0.532 |
| MorphNet-v4 Replay ($N=25$) | 70.8 ± 2.7 | 79.6 / 62.1 | 76.0 / 60.0 | **53.5 ± 1.9** | 44.9 | 81.2 ± 2.3 | 0.114 / 0.371 |
| MorphNet-v4 No-Replay ($N=200$) | **72.0 ± 2.2** | **80.6** / **63.4** | 75.1 / **64.1** | 52.1 ± 0.7 | **45.5** | **84.3 ± 1.7** | **0.102** / 0.384 |

### 3. Downstream Ethology, *In-Silico* 41-Bone LBS Rat v2 & Apple M2 CPU Profiling

- **CalMS21 Continuous Video (3 episodes, 359 mice, 3 seeds):** Bidirectional polarity lock lifts PCK from 33.5% to 34.8% and polarity from 69.2% to 74.2% (82.6% chirality; directional across 18 blocks, $p=0.671/0.107$).
- **Sturman OFT Real Ethology (8 videos, 446 frames, static single-frame posture geometry, 4 classes: `Exploring`, `Grooming`, `Supported`, `Unsupported`):** Pure zero-shot anatomical parts (0 wall) reach 28.2% HGB / 32.4% LR LOVO Macro-F1; adding wall distance lifts `Supported` rearing (+33.6 pp HGB to 43.4% LOVO). Atop DLC, both `Silh.+DLC` (56.5% vs 50.8% DLC, $p_{\text{Holm}}=0.031$) and `DLC+MorphAtlas` (55.5% vs 50.8% DLC, $p_{\text{Holm}}=0.031$, winning 8/8 videos; LR 54.7% / pooled 55.6%) deliver statistically significant HGB gains, with `DLC+MorphAtlas` leading `Unsupported` rearing across both classifiers (50.2% HGB / 44.9% LR vs 45.4% / 34.6% DLC).
- ***In-Silico* 41-Bone LBS Long-Evans Rat v2 (`rat-ncap/rat-ncap`, MIT License; Bhattasali et al., 2026):** 6-scalar allometry lifts ANTs SyN+ v2 from 44.7% to 47.3% ($p_{\text{Holm}}=0.041$, top view 56.8%); mouse-trained MorphNet-v4 reaches 52.4%; `Hybrid-v2 MoE + Rat Atlas` reaches **53.3 ± 0.6%** (top view 58.5%, ventral 58.6%, 98.6% polarity, 0.000% fold; vs `Hybrid+Mouse` 52.7%).
- **Apple M2 Pure-CPU Edge Profiling (4P+4E, `cv2=1T`, ORT 1.24.1):** `MorphNet-v4` ONNX (1.118 MB) peaks at **98.7 FPS** (10.13 ms mean, p95 12.78 ms; 86.2 FPS with GUI diagnostics; 1.90× vs PyTorch 1T 52.0 FPS, 2.78× vs PyTorch 4T 35.5 FPS) within **107.5 MB** complete torch-free pipeline RSS (60.1 MB bare ORT; zero PyTorch or SciPy imports). Warp-free `Direct-No-SVF` ONNX (0.945 MB, parity $\max|\Delta|=1.62\times 10^{-5}$) reaches **113.7 FPS** (8.80 ms). Same-dataset TVM5K-245 Zoom runs at 74.1 FPS vs 106.1 FPS single-pass (29.4% trigger rate).

---

## Licensing & Attribution

- **MorphAtlas v2 & Annolid:** Released under the **Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)** (`https://creativecommons.org/licenses/by-nc/4.0/`).
- **Rat v2 Mesh & Long-Evans UV Coat Textures:** Derived from `rat-ncap/rat-ncap` (`https://github.com/rat-ncap/rat-ncap`, MIT License; Bhattasali, Cui, Pinto, and Lindsay, 2026, `arXiv:2611.23364`).
- **External Validation Archives:** Caltech MARS (`doi:10.22002/D1.2011`), SuperAnimal TopViewMouse-5K V2 (`doi:10.5281/zenodo.13757509`), maDLC Tri-Mouse (`doi:10.5281/zenodo.5851157`), CalMS21 (`doi:10.22002/D1.1991`, CC BY-NC-SA 4.0), and Sturman OFT (`doi:10.5281/zenodo.3608658`).
