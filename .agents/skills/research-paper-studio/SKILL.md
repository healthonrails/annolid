---
name: research-paper-studio
description: >-
  End-to-end publication pipeline for Annolid research manuscripts: 100% JSON-driven
  vector figures with visual PNG inspection, dual-edition LaTeX authoring (2-column
  journal style + classic single-column arXiv AutoTeX template), 6-expert parallel
  adversarial peer review and fact-check remediation, and one-command clean-room
  arXiv .tar.gz packaging via scripts/paper_kit.py. Use whenever drafting, reviewing,
  upgrading figures for, or packaging a research paper for journal or arXiv submission.
---

# Research Paper Studio (Publication, Peer Review & arXiv Pipeline)

## Overview

Distills Annolid's end-to-end scientific publishing workflow into a fast, repeatable pipeline so future manuscripts reach top-journal (*Nature Methods*, *Nature Machine Intelligence*, NeurIPS, CVPR) and arXiv AutoTeX standards without manual LaTeX debugging, rounding drift, or silent methodological gaps.

## Dependencies

- **`vlm-research-bench`** — Use for cached VLM/agent experiments, conformal UQ, matched-classifier distillation, and statistical helpers in `annolid/services/vlm_benchmark_kit.py`.
- **CLI helper** — `scripts/paper_kit.py` (stdlib-only + `pdflatex`, `bibtex`, `pdftoppm`, `PIL`) and shared arXiv style `.agents/skills/research-paper-studio/templates/arxiv.sty`.

## Quick Start

```bash
# 1. Scaffold a new arXiv submission package from the shared template
.venv/bin/python scripts/paper_kit.py init-arxiv paper/<slug>/arxiv \
  --title "Your Iconic Title" \
  --subtitle "Concise Technical Subtitle" \
  --author "Chen Yang" \
  --affiliation "Dept. of Psychology, Cornell University, Ithaca, NY 14853" \
  --email "cy384@cornell.edu" \
  --figures-dir paper/<slug>/figures

# 2. Audit TeX hygiene, Abstract length, 100% BibTeX coverage, ASCII purity & compile
.venv/bin/python scripts/paper_kit.py audit paper/<slug>/arxiv/main.tex \
  --max-abstract-words 200 --require-ascii --compile

# 3. Audit citations, scholarly prose/math rigor & edition parity
.venv/bin/python scripts/paper_kit.py audit-citations paper/<slug>/arxiv/references.bib \
  --output /tmp/citation_checklist.json
.venv/bin/python scripts/paper_kit.py audit-prose-math paper/<slug>/arxiv/main.tex \
  --require-proofs --strict-tone
.venv/bin/python scripts/paper_kit.py check-sync \
  paper/<slug>/<slug>.tex paper/<slug>/arxiv/main.tex

# 4. Render multi-page PNG contact sheets for visual inspection via read_file
.venv/bin/python scripts/paper_kit.py render-sheets paper/<slug>/arxiv/main.pdf \
  --out-dir /tmp/paper_audit_sheets

# 5. Compile BibTeX, package upload .tar.gz, and run clean-room arXiv AutoTeX check
.venv/bin/python scripts/paper_kit.py package-arxiv paper/<slug>/arxiv \
  --output paper/<slug>/arxiv_submission_<slug>.tar.gz
```

## Utility Scripts (`scripts/paper_kit.py`)

| Subcommand | Purpose | Key Flags |
| :--- | :--- | :--- |
| `audit <tex_path>` | Checks Abstract word limit & 0 citations, BibTeX/bibitem completeness (0 missing, 0 uncited), non-ASCII bytes, `/Users/` path leaks, and optional clean `pdflatex` compile (0 warnings, 0 overfull `\hbox`). | `--max-abstract-words 200`, `--require-ascii`, `--compile`, `--output report.json` |
| `audit-citations <bib_or_tex>` | Parses BibTeX entries, catches internal repo `@techreport`s, unverified Annolid co-authors (against `README.md`), multi-year ranges, and initial-only author lists; exports search queries for 100% external verification. | `--output checklist.json` |
| `audit-prose-math <tex_path>` | Audits scholarly tone (0 exclamation marks, 0 ALL-CAPS shouting, hype warnings) and mathematical hygiene (duplicate labels, undefined `\ref`/`\eqref`, unreferenced eq/theorem labels, and theorem-to-proof parity). | `--require-proofs`, `--strict-tone`, `--output report.json` |
| `check-sync <tex_a> <tex_b>` | Verifies cited-key, defined-bib-key, Abstract length, equation-label, theorem/proof count, and PDF `hyperref` metadata parity across 2-column journal and 1-column arXiv editions. | `--output sync.json` |
| `render-sheets <pdf_path>` | Renders PDF pages via `pdftoppm` into `2x2` PNG contact sheets (`sheet_01.png`, ...) for rapid visual inspection via `read_file`. | `--out-dir /tmp/...`, `--dpi 130`, `--cols 2`, `--rows 2` |
| `init-arxiv <target_dir>` | Copies `templates/arxiv.sty`, generates `\pdfoutput=1` `main.tex`, `references.bib`, `Makefile`, `ARXIV_SUBMISSION.md`, and copies vector `*.pdf` figures only (never PNGs). | `--title`, `--subtitle`, `--author`, `--affiliation`, `--email`, `--figures-dir` |
| `package-arxiv <arxiv_dir>` | Runs `pdflatex` + `bibtex` + `pdflatex` (x3), builds a `COPYFILE_DISABLE=1` `.tar.gz` containing ONLY `.tex/.sty/.bib/.bbl/figures/*.pdf`, and runs an isolated clean-room `pdflatex`-only AutoTeX simulation. | `--output <tar.gz>`, `--tex-file main.tex`, `--skip-cleanroom`, `--report-json` |

## Five-Phase End-to-End Paper Workflow

### Phase 1: Single-Source-of-Truth Experiment Audit
Before writing prose or plots, verify every benchmark JSON on disk under `output/<bench_slug>/`:
1. **Zero circularity**: evaluate against real human ground truth (never teacher-as-GT except explicitly labeled pilot sanity checks).
2. **Biological endpoints**: pair frame/window Macro-F1 with domain endpoints (per-animal time budgets, bout-count correlations, directional asymmetry, natural-prevalence Bayes precision).
3. **Matched comparisons**: evaluate distilled vs. supervised students with identical classifier families (`LogReg`, `HGB`, `RF`) and report `100`-seed MC random-review baselines (`monte_carlo_active_review_pvalue`).
4. **Negative results table**: document 3–5 intuitive methods that failed under controlled ablations alongside verified engineering cures.

### Phase 2: 100% JSON-Driven Vector Figures & Visual Audit
1. Load **every plotted number directly from benchmark JSONs** (zero hardcoded metric literals in plotting scripts).
2. Use consistent **round-half-up** formatting (`round_half_up` from `annolid.services.vlm_benchmark_kit`) so labels match LaTeX tables to 0.1 pp.
3. Escape literal currency `$` as `\$` in matplotlib labels (two unescaped `$` trigger mathtext!), use secondary y-axes when plotting mixed units (e.g., F1 `%` vs. channel capacity `bits`), and save both vector `.pdf` (for LaTeX/arXiv) and 300-DPI `.png` (for Markdown & visual inspection).
4. **Mandatory visual check**: inspect EVERY generated PNG via `read_file` before compiling LaTeX — check label overlaps, legend clearance, clipped markers, and stray error caps.

### Phase 3: Dual-Edition Manuscript Authoring
Maintain two synchronized editions inside `paper/<slug>/`:
1. **Journal 2-Column Edition** (`<slug>.tex`, `<slug>.pdf`, `<slug>.md`): concise `<=200`-word citation-free Abstract, crisp `booktabs` tables, aligned equations that fit cleanly inside column width (`0` overfull `\hbox`), balanced final page (avoid sparse trailing bibliography pages).
2. **arXiv 1-Column Edition** (`arxiv/main.tex`, `arxiv/arxiv.sty`, `arxiv/references.bib`, `arxiv/main.bbl`):
   - `\pdfoutput=1` on Line 1, `\documentclass[10pt]{article}` (standard `article` sizes only — never `10.5pt`).
   - 100% pure ASCII LaTeX (`---`/`--` instead of UTF-8 em/en dashes; `{\"a}`/`{\~n}` accents in `.bib`).
   - Remove 2-column `\resizebox{\columnwidth}{!}` stretches on narrow tables so fonts stay uniform and readable.
   - Include `references.bib` AND pre-compiled `main.bbl` (arXiv AutoTeX runs `pdflatex` without `bibtex`).

### Phase 4: 6-Expert Parallel Adversarial Peer Review & Remediation Loop
Spawn **6 read-only `research` subagents in parallel** (`invoke_subagent(..., TypeName="research")`), instructing each to cross-check manuscript claims directly against raw benchmark JSONs and production Python modules:
1. **Domain Scientist** (e.g., Behavioral Neuroscientist): biological validity, inter-rater ceilings, ethological endpoints, rare-class prevalence, camera/rig generalization.
2. **Computer Vision & Tracking Expert**: pose/VOS/pixel baselines, oracle-mask disclosures, Frame-0 vs. reset tracking fairness, coordinate/resolution ablations.
3. **Multimodal VLM & ML Expert**: prompt neutrality, cross-model/tier comparisons, matched classifier families, teacher-vs.-student fairness.
4. **Biostatistician & Conformal UQ Expert**: cluster-matched CIs (`LOMO`/`LOCO`/`LOVO`), finite-sample conformal proofs, inductive rank leakage, tie-breaking, domain confounding.
5. **Information Theory & Systems Economics Expert**: formal derivations (DPI, $\mathcal{V}$-info, BSC), component-separated CPU/GPU throughput, stateless API vs. harness costs.
6. **Senior Journal Editor & Fact-Check Auditor**: line-by-line JSON-to-table/figure number reconciliation, Abstract word limit & 0 citations, bibliography completeness, layout aesthetics.

Consolidate all 6 reports into an artifact (`peer_review_<slug>.md`), fix every verified root issue in code/experiments/figures/text, and re-run `scripts/paper_kit.py audit --compile`.

### Phase 4B: Mandatory 100% External Citation Verification (Zero-Hallucination Gate)
NEVER publish a bibliography drafted from parametric memory — LLMs frequently drop or swap middle/tail co-authors, cite arXiv preprints that later published at ICLR/COLM/NeurIPS, or invent fake `@techreport` entries for internal repo directories:
1. Run `.venv/bin/python scripts/paper_kit.py audit-citations <references.bib> --output /tmp/citation_checklist.json` to catch internal repo `@techreport`s, unverified Annolid co-authors, multi-year placeholders, and initial-only author lists, and generate exact search queries.
2. Verify **every single entry** (full author list including middle/tail authors, exact title, published venue vs. arXiv preprint, volume/issue/pages, year) via `search_web` (arXiv, PubMed/NIH, Nature, eLife, CVF, PMLR, OpenReview, Google Scholar) or the `citation-checker` skill.
3. **Canonical Annolid citations**: always copy official Annolid BibTeX from repository `README.md` (`yang2024annolid` = Chen Yang & Thomas A. Cleland, `arXiv:2403.18690`; `yang2023automated` = Chen Yang, Jeremy Forest, Matthew Einhorn, Thomas A. Cleland, `arXiv:2312.07723`). Reference repository modules/notes (`paper/annolid_fastpose/`, `paper/parts_before_points/`, etc.) in prose or Code & Reproducibility rather than as standalone `@techreport` entries.
4. Run `.venv/bin/python scripts/paper_kit.py check-sync <journal.tex> <arxiv/main.tex>` to confirm zero citation, math/proof, or metadata drift between editions.

### Phase 4C: Mathematical Rigor & Timeless Senior-Professor Prose Pass
Before final compilation, elevate the manuscript from working draft to archival, decade-proof scholarship:
1. **Formalize core derivations**: promote headline theoretical claims into `amsthm` environments (`theorem`, `proposition`, `lemma`, `corollary`, `definition`, `remark` — pre-configured in `.agents/skills/research-paper-studio/templates/arxiv.sty`), each paired with a concise, self-contained `proof`.
2. **Separate identities from assumptions**: distinguish unconditional algebraic/chain-rule identities from structural hypotheses (e.g., Markov sufficiency $B \to \mathbf{P}^{\star} \to \hat{\mathbf{P}}$, lossless bijection, exchangeability, memoryless channel noise, or population vs. finite-sample $\mathcal{V}$-information). State empirical caveats (such as cluster/group temporal correlation under LOMO/LOVO splits) explicitly alongside the theorem.
3. **Zero undefined symbols & exact cross-references**: define every symbol at first appearance; match subscripts identically across theorems, proofs, tables, and figures; cite equations and propositions via `\eqref{...}` and `\ref{...}` rather than hardcoded numbers.
4. **Measured, understated scholarly cadence**: remove all exclamation marks (`!`), ALL-CAPS shouting emphasis (`BOTH`, `ZERO`, `STILL`, `AND`), and promotional hype (`groundbreaking`, `revolutionary`, `crushes`). Let exact effect sizes, CIs, negative results, and explicit boundaries carry the authority.
5. **Run the automated gate on BOTH editions**:
   ```bash
   .venv/bin/python scripts/paper_kit.py audit-prose-math paper/<slug>/arxiv/main.tex --require-proofs --strict-tone
   .venv/bin/python scripts/paper_kit.py audit-prose-math paper/<slug>/<slug>.tex --require-proofs --strict-tone
   .venv/bin/python scripts/paper_kit.py check-sync paper/<slug>/<slug>.tex paper/<slug>/arxiv/main.tex
   ```

### Phase 5: Clean-Room arXiv Packaging & Visual Proofing
1. Run `scripts/paper_kit.py package-arxiv` — confirms `COPYFILE_DISABLE=1` tarball excludes `main.pdf`, `.png`, `.aux`, `.log`, `.md`, and `._*`, and passes an isolated `pdflatex`-only AutoTeX simulation with `0` warnings and `0` overfull lines.
2. Run `scripts/paper_kit.py render-sheets` on the clean-room PDF and visually inspect Page 1 (title banner, author block, Abstract), equations/tables, and the final bibliography page via `read_file`.
3. Clean up all `/tmp/...` audit artifacts before committing, and keep raw datasets/caches in gitignored `output/` (never exceed 6 MB per tracked file).

## Common Mistakes

- **Putting compiled `main.pdf` or `.png` duplicates inside the arXiv `.tar.gz`**: arXiv rejects archives containing compiled PDFs alongside `.tex` sources and penalizes oversized raster duplicates. Always package via `scripts/paper_kit.py package-arxiv`.
- **Omitting `main.bbl` when using BibTeX**: arXiv AutoTeX does not run `bibtex` automatically; include `main.bbl` matching the exact basename of `main.tex`.
- **Unchecked `\headheight` or long `\code{path/to/file}` lines**: causes `fancyhdr` warnings or `Overfull \hbox` margin protrusions — always verify zero warnings via `paper_kit.py audit --compile`.
- **Banker's rounding vs. round-half-up drift**: Python `f"{x:.1f}"` uses round-to-even (`90.65 -> 90.6`) while manual edits round half-up (`90.7`), creating apparent editor discrepancies across tables and figures. Always use `round_half_up`.
- **Unverified parametric-memory citations**: middle/tail co-authors, preprint-to-conference promotions (e.g., SAM 2 -> ICLR 2025, ThoughtTerminator -> COLM 2025), and internal GitHub notes disguised as `@techreport` are the #1 source of embarrassing bibliography errors. Always run `paper_kit.py audit-citations` + `check-sync` and verify 100% of entries externally before submission.
