# Scholarly Writing Style, Mathematical Hygiene & Production Standards

Reusable style, statistical reporting, visual design, and governance contract distilled from top-venue peer review of Annolid manuscripts.

---

## 1. Voice, Cadence & Claim Calibration

1. **Understated, empirical authority:** Let exact effect sizes, 95% cluster CIs, Holm-adjusted p-values, and negative controls carry persuasion.
2. **Zero promotional fluff (enforced by `paper_kit.py audit-prose-math --strict-tone`):**
   - `0` exclamation marks (`!`) in prose.
   - `0` ALL-CAPS shouting emphasis (`BOTH`, `ZERO`, `STILL`, `NEVER`, `ONLY`, `AND`).
   - `0` hype terms (`groundbreaking`, `game-changing`, `revolutionary`, `crushes`, `dramatically outperforms`, `seamlessly`, `effortlessly`).
3. **Calibrated statistical language:**
   - Reserve *"significantly improves"* strictly for comparisons surviving pre-specified multiple-testing adjustment (`p_Holm < 0.05`) on independent clusters.
   - Use *"suggestively improves"* / *"exploratory additive lift"* whenever an effect is significant only unadjusted (`p < 0.05`, `p_Holm >= 0.05`) or underpowered on untouched subsets, and report ALL three numbers (`p_unadj`, `p_Holm`, untouched-subset `p`).
   - State exact failure bounds and negative trade-offs right beside headline wins (e.g., residual coat gaps, OOD entropy routing skew, negative ablation deltas).
4. **Pleasant, readable narrative flow (enforced via `paper_kit.py audit-readability --strict`):**
   - **Lead with the takeaway:** Open each Results paragraph with one plain-English sentence stating the scientific finding before presenting supporting metrics, confidence intervals, and p-values.
   - **Break walls of text:** Keep narrative paragraphs under `240` words (target median `60–110` words) and individual sentences under `75` words (target median `20–30` words). Split multi-clause `(i)...; (ii)...; (iii)...` marathons (`>3` semicolons) into crisp consecutive sentences.
   - **Eliminate telegraphic lab-note shorthand in body prose:** Keep compact abbreviations (`uncond.`, `Temp.`, `0-Lbl`, `w/`) inside tight table cells only; spell out natural English (`unconditional`, `temporal`, `zero-label`, `from X to Y` instead of bare `X -> Y` arrows) in prose.
   - **Preserve every verified number:** Polishing cadence must never drop a p-value, CI, Holm adjustment, protocol qualifier, or `\eqref{...}` reference; verify afterward with `audit-prose-math`, `audit-readability --strict --check-title-parity`, and the paper's JSON→LaTeX verifier.

---

## 2. Mandatory Protocol & Provenance Boundaries

State these boundaries explicitly in the Introduction and enforce them visually in every table and figure:
1. **Input / Detection Regime:** Always separate *Raw-RGB / Auto-Detected* pipelines (0 GT boxes/masks; report **unconditional AND matched accuracy @ recall %**) from *Tracked-Mask / Oracle-Mask* pipelines (100% mask recall). Never put both on the same unsegmented bar chart without a divider or explicit reference line.
2. **Training Data Provenance:** Account explicitly for every split: *100% pure-synthetic* (zero real pixels/photometry) vs. *Real2Sim* (unlabeled real backgrounds/photometry, marked `0*`) vs. *zero-label transductive* vs. *weakly/fully supervised*. Always report metrics on strictly **untouched** videos/labs excluding any Real2Sim-touched sources.
3. **Baseline Provenance Honesty:** Never name an in-house lightweight baseline after an official external foundation model (e.g., use `FastPose-TVM5K R18 (3.4M, 192x256, 10 epochs)` and explicitly distinguish it from official DeepLabCut HRNet/DLCRNet `SuperAnimal` weights).

---

## 3. Statistical, Rounding & Mathematical Hygiene

1. **Cluster-level inference:** Resample and pair by the true independent experimental unit — whole video frames (for multi-animal frames), whole laboratories (for multi-lab suites), or whole videos/animals (for temporal ethology) — NEVER treat correlated mice or consecutive frames as independent i.i.d. observations.
2. **Uniform CI & estimator discipline:**
   - Every row in a comparison table must use the **identical** bootstrap CI unit (e.g., 200-frame cluster block-bootstrap across all rows of Table 6).
   - Every subset column (e.g., `7unt`) must use the **identical** estimator (e.g., instance-pooled across all blocks — never mix macro-video and instance-pooled in the same column).
   - Use unbiased sample SD (`ddof=1`) for all multi-seed summaries (`3+` independent end-to-end seeds, including downstream distillation).
3. **Strict `ROUND_HALF_UP` policy everywhere:**
   - Never rely on Python `f"{x:.1f}"` (banker's round-half-to-even drifts `22.95 -> 22.9`, `31.65 -> 31.6`, `81.55 -> 81.5`).
   - Always format tables, prose, Markdown summaries, and Matplotlib figure labels with `round_half_up()` from `scripts/paper_kit.py` (backed by `decimal.Decimal(..., rounding=ROUND_HALF_UP)`).
4. **Equation & symbol hygiene:**
   - Every symbol defined at first use; never overload the same letter for two quantities in the same paragraph (e.g., use `\alpha_i` for instance weights when `w_s` is scenario weight).
   - Distinguish raw logits `\mathbf{Z}` from probabilities `\mathbf{P}=\mathrm{softmax}(\mathbf{Z})`, and pixelwise spatial gates from scalar loss weights.
   - Use consistent log notation (`\ln` vs. `\log`) across coupled equations, and keep uncertainty/routing scores strictly commensurable (same scale/units).
   - Use `\eqref{...}` and `\ref{...}` everywhere; verify zero duplicate labels, undefined refs, or unreferenced math labels via `paper_kit.py audit-prose-math`.

---

## 4. Print-Scale Vector Figure & LaTeX Production Rules

1. **Unified Typography & Colorblind-Safe Palette:**
   - Use **DejaVu Sans** (or matching sans-serif) + **Okabe-Ito** colorblind-safe palette across ALL figures — zero legacy font mixing (e.g., Times New Roman in one figure and DejaVu Sans in others).
   - Build figures at compact fixed native widths (`7.2–7.6 in`, `tight=False`, avoiding `bbox_inches="tight"` bloat) with native fonts `>= 7.0 pt` so printed fonts stay `>= 5.8–6.0 pt` at `0.96\textwidth` (2-col) and `0.96\linewidth` (1-col arXiv).
   - Cap percentage axis ticks strictly at `<= 100` (even when `ylim`/`xlim` extends to `120–135` for legend/label headroom).
   - Check every generated figure visually via `read_file` AND programmatically via `paper_kit.py audit-figures`.
2. **LaTeX Footguns Caught Automatically by `paper_kit.py audit-title-style`:**
   - Always use `\\` (never single `\`) for line breaks inside `\author{...}`.
   - Use `\date{}` (never volatile `\date{\today}`) for deterministic, timeless builds.
   - Escape every literal `%` as `\%` in prose and tables.
   - Match every row's `&`-separated cell count (accounting for `\multicolumn`) to the `tabular` column spec.
   - Use `\nolinkurl{long_underscore_identifier}` instead of `\texttt{...}` on long snake_case paths/splits to avoid `Overfull \hbox`.
   - Zero `/Users/...`, `file:///Users/...`, `TODO`/`FIXME`, or internal peer-review filenames in any `.tex`, `.md`, `.bib`, or `.tar.gz`.

---

## 5. Mandatory Governance & Reproducibility Block (§ Discussion / Conclusion)

Every submission must include concise, verified paragraphs for:
1. **Code Availability:** Exact repository URL, **exact license matching repo `LICENSE`** (e.g., `CC BY-NC 4.0`, NOT vague "open-source" if non-commercial), key module/script paths (verified to exist on disk), and archival plan (pinned tag + Zenodo weight DOI upon publication).
2. **Data Availability:** Exact archive names, DOIs, and licenses for every public dataset used, plus deterministic generator scripts/seeds for synthetic data.
3. **Animal / Human Ethics:** Explicit statement confirming zero new live experiments (or institutional approval protocol) when using public archives and simulations.
4. **Broader Impact:** Concrete benefit + residual bias/failure risk + mitigation (e.g., Active-QC auditing).
5. **Funding and Competing Interests:** Institutional affiliation, explicit grant funding statement (e.g., *"No external grant funding was received for this work."*), and conflict-of-interest disclosure.
