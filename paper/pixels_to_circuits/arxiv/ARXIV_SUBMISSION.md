# arXiv Submission Packet: From Poses to Circuits

## Metadata (Copy-Paste Ready)

- **Title:** `From Poses to Circuits: Structural Priors for Bidirectional 3D Biomechanics and Causal Neural Control`
- **Author:** `Chen Yang`
- **Affiliation:** `Department of Psychology, Cornell University, Ithaca, NY 14853`
- **Email:** `cy384@cornell.edu`
- **Primary Category:** `cs.CV` (Computer Vision and Pattern Recognition)
- **Cross-List Categories:** `q-bio.NC` (Neurons and Cognition), `cs.AI` (Artificial Intelligence), `stat.ML` (Machine Learning)
- **License:** `CC BY-NC 4.0` (select arXiv non-exclusive license to distribute; code/data license is CC BY-NC 4.0 at `https://github.com/healthonrails/annolid`)
- **Comments:** `20 pages, 5 figures, 7 tables; pure-NumPy implementation, reproducible benchmark driver, and JSON verification suite available at https://github.com/healthonrails/annolid (CC BY-NC 4.0).`

## Abstract (Plain Text for arXiv Web Form)

Linking markerless animal pose tracking to mechanistic neural-circuit hypotheses remains fragmented across heavy simulator stacks and black-box embeddings. We introduce a deterministic pure-NumPy framework inside Annolid showing that four structural priors -- rigid skeletal geometry, exact antagonistic spring-muscle mechanics, shared spectral-Hilbert phase inference, and sparse modular connectomics -- close the bidirectional loop between 3D kinematics and causal neural control on a single CPU. Across N=24 multi-view trajectories, damped Newton undistortion, two-view minimal-subset consensus, and confidence-weighted rigid position-based dynamics lower 4-camera 4 px error from 4.07 to 2.61 mm (p_Holm = 2.50e-6), cut 2-of-4 outlier error from 5.50 to 2.12 mm, and reduce spiked MuJoCo ray-cast depth error from 23.44 to 0.85 mm. In rodents, a coupled spinal phase ODE reproduces all five V0d/V0v/V3 genetic gait phenotypes and yields 96.1% 6-class blind circuit ID at 3 mm noise, transferring zero-shot to unsupported MuJoCo rats (100.0%) and millimeter-unit mice (100.0%). In Drosophila, a 0-Dale-violation connectome (56 types, 1,506 spiking neurons) reaches 99.2% blind 6-descending-neuron ID, validates 5% spiking Kenyon-cell memory across 10 seeds, and runs 166,691-neuron MaleCNS-scale full-LIF substeps in 1.55 ms using 136.69 MB live RAM. All benchmarks are simulated, establishing a foundation for prospective in-vivo and electron-microscopy deployment.

## Package Contents (`arxiv_submission_pixels_to_circuits.tar.gz`)

- `main.tex` (1-column arXiv AutoTeX source with `\pdfoutput=1`, synced deterministically from `../pixels_to_circuits.tex`)
- `arxiv.sty` (self-contained 1-column arXiv style sheet with `flafter` and strict widow/club control)
- `main.bbl` (pre-compiled Natbib bibliography for zero-BibTeX AutoTeX stability)
- `references.bib` (46 verified BibTeX entries)
- `figures/fig1_architecture.pdf`
- `figures/fig2_multiview_3d_lifting.pdf`
- `figures/fig3_rat_ncap_biomechanics.pdf`
- `figures/fig4_real2sim_inversion.pdf`
- `figures/fig5_drosophila_connectome.pdf`

## Clean-Room Verification Checklist

1. Sync 1-column arXiv edition from 2-column primary:
   ```bash
   .venv/bin/python scripts/paper_kit.py sync-arxiv \
     paper/pixels_to_circuits/pixels_to_circuits.tex \
     paper/pixels_to_circuits/arxiv/main.tex
   ```
2. Verify every table cell (column-indexed), CI, p-value, and headline metric against `benchmark_results.json`:
   ```bash
   .venv/bin/python scripts/verify_pixels_to_circuits_numbers.py
   ```
3. Audit figures (`min-printed-pt 5.4`, zero warnings), citations, prose/math, and dual-edition clean builds:
   ```bash
   .venv/bin/python scripts/paper_kit.py audit-figures paper/pixels_to_circuits/figures --min-printed-pt 5.4
   .venv/bin/python scripts/paper_kit.py audit paper/pixels_to_circuits/pixels_to_circuits.tex --compile --require-ascii
   .venv/bin/python scripts/paper_kit.py audit paper/pixels_to_circuits/arxiv/main.tex --compile --require-ascii
   ```
4. Build and clean-room compile-test the arXiv submission tarball:
   ```bash
   .venv/bin/python scripts/paper_kit.py package-arxiv paper/pixels_to_circuits/arxiv \
     --output paper/pixels_to_circuits/arxiv_submission_pixels_to_circuits.tar.gz
   ```
