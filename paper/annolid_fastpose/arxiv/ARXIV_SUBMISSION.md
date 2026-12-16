# arXiv Submission Checklist: FastPose: Scale- and Polarity-Invariant Single-Stage Animal Pose Estimation and Identity Auditing

- **Title:** `FastPose: Scale- and Polarity-Invariant Single-Stage Animal Pose Estimation and Identity Auditing`
- **Author:** `Chen Yang`
- **Affiliation:** `Department of Psychology, Cornell University`
- **Email:** `cy384@cornell.edu`
- **Primary Category:** `cs.CV` (Computer Vision and Pattern Recognition)
- **Cross-List Categories:** `q-bio.NC` (Neurons and Cognition), `cs.AI` (Artificial Intelligence), `stat.ML` (Machine Learning)
- **Comments:** `31 pages, 7 figures, 8 tables (including statistical appendix). Code and reproducible benchmark scripts available at https://github.com/healthonrails/annolid (CC BY-NC 4.0).`
- **Recommended arXiv License:** `arXiv.org perpetual, non-exclusive license to distribute` or `Creative Commons Attribution-NonCommercial-ShareAlike 4.0 (CC BY-NC-SA 4.0)` *(note: the Annolid software repository is licensed under CC BY-NC 4.0; do not select CC BY 4.0 or CC0 if preserving non-commercial alignment between manuscript assets and repository).*
- **TeX Engine:** `pdfLaTeX` (standard TeXLive; zero shell-escape, zero external downloads, self-contained `arxiv.sty`, `main.tex`, `references.bib`, `main.bbl`, and vector `figures/fig1`--`fig7.pdf`).
- **Pre-Upload Clean-Room Verification:**
  1. Build tarball via `.venv/bin/python scripts/paper_kit.py package-arxiv paper/annolid_fastpose/arxiv --output paper/annolid_fastpose/arxiv_submission_annolid_fastpose.tar.gz`.
  2. Confirm `0` LaTeX warnings, `0` BibTeX warnings, `0` overfull hboxes, `0` unembedded/Type-3 fonts, and `0` numeric drift via `.venv/bin/python scripts/verify_fastpose_paper_numbers.py`.
  3. Confirm tarball contains no `.aux`/`.log`/`.out`/`.fls` artifacts, no `.png` duplicates, and no machine-local paths (`/Users/...`).
