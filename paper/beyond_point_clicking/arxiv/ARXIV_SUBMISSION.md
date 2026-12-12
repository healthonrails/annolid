# arXiv Submission Package: Pose Is Not All You Need

Ready-to-upload arXiv AutoTeX source bundle for:

- **Title:** `Pose Is Not All You Need: Task-Adaptive Perception Routing and Conformal Distillation for Animal Behavior`
- **Author:** `Chen Yang`
- **Affiliation:** `Dept. of Psychology, Cornell University, Ithaca, NY 14853`
- **Email:** `cy384@cornell.edu`
- **Upload Tarball:** `../arxiv_submission_pose_is_not_all_you_need.tar.gz`

## Recommended arXiv Metadata Fields

- **Primary Category:** `cs.CV` (Computer Vision and Pattern Recognition)
- **Cross-List Categories:** `q-bio.NC` (Neurons and Cognition), `cs.AI` (Artificial Intelligence), `stat.ML` (Machine Learning)
- **Comments:** `21 pages, 6 figures, 9 tables. Code and benchmark kit open-source in Annolid (https://github.com/healthonrails/annolid).`
- **License:** `CC BY 4.0` (recommended) or arXiv perpetual non-exclusive license.

### Plain-Text Abstract (Copy-Paste into arXiv Web Form)

```text
Computational ethology has converged on a default workflow: annotate keypoints, train a pose estimator, and infer behavior from coordinates. As vision-language models (VLMs) automate keypoint drafting and video reasoning, a foundational question comes into focus: when should we estimate pose at all, and when do sparse coordinates discard the biological signal? We develop an information-theoretic and V-information framework--the Q1-Q4 Representation-Task Phase Diagram--implemented in Annolid via dual-system routing, offline distillation, and Mondrian conformal calibration. Across four public benchmarks (44+ animals, >560,000 frames: Sturman OFT, CalMS21, coat-identical maDLC Tri-Mouse, and MARS), we establish four enduring findings: (i) sparse landmarks incur arena and morphological bottlenecks, yielding cross-camera collapse (69.7% to 63.4%), non-significant grooming bout correlation (r=0.30), and chance implant detection (45.0% vs. 100.0% zero-shot VLM); (ii) real Cutie segmentation rescues +35.1 pp human-GT F1 on mouse083 and achieves 100.0% zero-reset identity on coat-identical Tri-Mouse (luminance Re-ID: 28.7%); (iii) distilling recall-gated VLM labels with +20% active review beats 100/100 random draws (p_MC < 0.01) and matches 100%-human pose across four classifiers at >170-300x lower 100-hour cost; and (iv) Mondrian calibration on thinking_tokens achieves 90.6%-95.5% coverage (352 windows) without logits while documenting five negative results.
```

## Contents of `arxiv_submission_pose_is_not_all_you_need.tar.gz`

Only files required by arXiv AutoTeX are packaged (no compiled `main.pdf`, no `.aux`/`.log`, no `.png` duplicates, no macOS `._*` AppleDouble files):

1. `main.tex` (starts with `\pdfoutput=1`, 100% pure ASCII LaTeX)
2. `arxiv.sty` (self-contained single-column NeurIPS/arXiv style using standard TeXLive packages only)
3. `references.bib` (complete 35-entry verified BibTeX database)
4. `main.bbl` (pre-compiled BibTeX bibliography for direct arXiv `pdflatex` processing)
5. `figures/fig1_...pdf` through `figures/fig6_...pdf` (6 vector PDF figures)

## Local Rebuild & Clean-Room Verification

```bash
cd paper/beyond_point_clicking/arxiv
make all
make clean
```
