---
name: research-paper-studio
description: >-
  End-to-end reusable publication pipeline for Annolid research manuscripts:
  paper innovation and title architecture, scholarly writing style and statistical
  rigor, 100% JSON-driven print-scale vector figures, dual-edition LaTeX authoring
  and deterministic sync (2-column journal + 1-column arXiv AutoTeX), 6-to-8-expert
  parallel adversarial peer review and 3-round revision convergence, longitudinal
  across-time quality/regression testing via scripts/paper_kit.py, and clean-room
  arXiv .tar.gz packaging. Use whenever framing, titling, drafting, reviewing,
  revising, verifying, or packaging a research paper.
---

# Research Paper Studio (Reusable Publication, Peer Review & Longitudinal QA Pipeline)

## Overview

Distills Annolid's complete scientific publishing lifecycle into modular, repeatable workflows and stdlib-only CLI gates (`scripts/paper_kit.py`) so manuscripts reach top-journal (*Nature Methods*, *Nature Machine Intelligence*, NeurIPS, CVPR, MICCAI) and arXiv AutoTeX standards — and remain **deterministically regression-testable across time** via `paper_quality_history.json` and `tests/test_paper_kit.py`.

## Modular Reusable Workflow Playbooks (Load On Demand)

1. **[Innovation & Title Architecture](workflows/innovation_and_title.md)** — Unifying scientific principle extraction, causal control & pure-synthetic de-confounding design, memorable anti-hype title blueprint, and `<=200`-word citation-free Abstract formula.
2. **[Writing Style, Math Hygiene & Governance](workflows/writing_style_and_rigor.md)** — Understated scholarly cadence, raw-vs.-masked & pure-syn-vs.-Real2Sim protocol separation, cluster-level inference, `ROUND_HALF_UP` discipline, Okabe-Ito/DejaVu Sans print-scale figure rules, and exact `LICENSE`/DOI/Zenodo/ethics governance blocks.
3. **[Multi-Expert Peer Review & Closed-Loop Revision](workflows/peer_review_and_revision.md)** — Configurable 6-to-8-expert parallel adversarial review panel, P0/P1/P2 severity rubric, anti-rubber-stamping prompts, and 3-round convergence protocol (Baseline → Re-Review → Final Sign-Off).
4. **[Longitudinal Across-Time Testing](workflows/longitudinal_testing.md)** — Tracking automated gates and multi-expert review scores across revisions in `paper_quality_history.json`, catching regressions via `paper_kit.py snapshot`, building paper-specific JSON→LaTeX verifiers on shared `paper_kit` primitives, and locking flagship papers into `tests/test_paper_kit.py`.

## Dependencies

- **`vlm-research-bench`** — Cached VLM/agent experiments, conformal UQ, matched-classifier distillation, and statistical helpers in `annolid/services/vlm_benchmark_kit.py`.
- **CLI & shared Python library** — `scripts/paper_kit.py` (stdlib-only + optional `pdflatex`, `bibtex`, `pdftoppm`, `PIL`, `fitz`/PyMuPDF) and shared arXiv template `.agents/skills/research-paper-studio/templates/arxiv.sty`.

## Quick Start

```bash
# 1. Scaffold a new arXiv submission package (emits \\date{} and \\\\ in \\author)
.venv/bin/python scripts/paper_kit.py init-arxiv paper/<slug>/arxiv \
  --title "Iconic Principle: Concrete Mechanism for Target Scientific Problem" \
  --author "Chen Yang" \
  --affiliation "Department of Psychology, Cornell University" \
  --email "cy384@cornell.edu" \
  --figures-dir paper/<slug>/figures

# 2. Deterministically sync 2-column journal body, .bib, and PDF figures -> 1-col arXiv
.venv/bin/python scripts/paper_kit.py sync-arxiv \
  paper/<slug>/<slug>.tex paper/<slug>/arxiv/main.tex

# 3. Run the complete audit gate suite (compile, citations, tone/math, title/style, readability, figures, sync)
.venv/bin/python scripts/paper_kit.py audit paper/<slug>/<slug>.tex --max-abstract-words 200 --require-ascii --compile
.venv/bin/python scripts/paper_kit.py audit paper/<slug>/arxiv/main.tex --max-abstract-words 200 --require-ascii --compile
.venv/bin/python scripts/paper_kit.py audit-citations paper/<slug>/references.bib
.venv/bin/python scripts/paper_kit.py audit-prose-math paper/<slug>/<slug>.tex --strict-tone
.venv/bin/python scripts/paper_kit.py audit-title-style paper/<slug>/<slug>.tex --strict-title --require-governance
.venv/bin/python scripts/paper_kit.py audit-readability paper/<slug>/<slug>.tex --strict --check-title-parity
.venv/bin/python scripts/paper_kit.py audit-figures paper/<slug>/figures --arxiv-figures-dir paper/<slug>/arxiv/figures
.venv/bin/python scripts/paper_kit.py check-sync paper/<slug>/<slug>.tex paper/<slug>/arxiv/main.tex

# Optional: atomically update the title across journal, arXiv, checklist, and companion Markdown
.venv/bin/python scripts/paper_kit.py set-title paper/<slug> \
  --title "Iconic Principle: Concrete Mechanism for Target Problem" \
  --short-title "Iconic Principle: Concrete Mechanism" \
  --journal-break-before "for"

# 4. Longitudinal across-time testing: record review round & snapshot without regressions
.venv/bin/python scripts/paper_kit.py record-review paper/<slug> \
  --round-id round_1_baseline --scores-json '{"expert1": 7.5, "expert2": 8.0}' --decision "Minor Revision" --p0-open 0
.venv/bin/python scripts/paper_kit.py snapshot paper/<slug> --label v1 --require-ascii-primary --record

# 5. Render contact sheets for visual proofing and build clean-room verified arXiv tarball
.venv/bin/python scripts/paper_kit.py render-sheets paper/<slug>/arxiv/main.pdf --out-dir /tmp/paper_audit_sheets
.venv/bin/python scripts/paper_kit.py package-arxiv paper/<slug>/arxiv \
  --output paper/<slug>/arxiv_submission_<slug>.tar.gz
```

## Utility Subcommands (`scripts/paper_kit.py`)

| Subcommand | Purpose | Key Flags |
| :--- | :--- | :--- |
| `audit <tex_path>` | Checks Abstract word limit & 0 citations, BibTeX completeness (`0` missing/uncited), ASCII purity, `/Users/` leaks, and optional `pdflatex` compile (`0` warnings/overfulls). | `--max-abstract-words 200`, `--require-ascii`, `--compile` |
| `audit-citations <bib_or_tex>` | Parses BibTeX entries, catches internal repo `@techreport`s, unverified Annolid co-authors, multi-year ranges, and initial-only author lists; exports search queries. | `--output checklist.json` |
| `audit-prose-math <tex_path>` | Checks scholarly tone (`0` `!`, `0` ALL-CAPS shouting, hype warnings) and math hygiene (duplicate labels, undefined refs, unreferenced eq/thm labels, theorem-to-proof parity). | `--require-proofs`, `--strict-tone` |
| `audit-title-style <tex_path>` | Checks title length/hype, single-`\` `\author` line-break bug, volatile `\date{\today}`, unescaped `%`, `tabular` column specs, governance sections, and scratch/path leaks in `.tex` + companion `.md`. | `--strict-title`, `--allow-today`, `--require-governance`, `--forbidden-term` |
| `set-title <paper_dir>` | Atomically updates the title and `<=64`-char running header across journal `.tex`, `arxiv/main.tex`, `arxiv/ARXIV_SUBMISSION.md`, and companion `<slug>.md`, then verifies title parity and style gates. | `--title`, `--short-title`, `--journal-break-before` |
| `audit-readability <tex_path>` | Audits narrative prose readability: flags wall-of-text paragraphs (`>240w`), marathon sentences (`>75w`), semicolon piles (`>3`), telegraphic shorthand (`uncond.`, `Temp.`, `0-Lbl`), and cross-file title parity. | `--max-paragraph-words`, `--max-sentence-words`, `--strict`, `--check-title-parity` |
| `audit-figures <figures_dir>` | Checks PDF figure sizes (`<=6 MB`), SHA-256 parity vs. `arxiv/figures/`, and print-scale minimum/median font sizes (when PyMuPDF is installed). | `--arxiv-figures-dir`, `--max-file-mb 6.0`, `--min-printed-pt 5.4` |
| `check-sync <tex_a> <tex_b>` | Verifies cited-key, bib-key, Abstract word count, equation-label, theorem/proof count, and PDF `hyperref` metadata parity across both editions. | `--output sync.json` |
| `sync-arxiv <journal> <arxiv>` | Deterministically syncs `\begin{abstract}...\end{document}`, `references.bib`, and `figures/*.pdf` from 2-column journal `.tex` into 1-column `arxiv/main.tex` and runs `check-sync`. | `--no-copy-bib`, `--no-copy-figures` |
| `snapshot <paper_dir>` | Runs all 8 automated gates on a paper directory, checks against `paper_quality_history.json` for regressions across time, and optionally appends a new timestamped snapshot. | `--label`, `--record`, `--compile`, `--require-ascii-primary`, `--require-proofs`, `--forbidden-term` |
| `record-review <paper_dir>` | Appends a structured multi-expert review round (`scores`, `panel_mean`, `p0/p1/p2_open`, `decision`) to `paper_quality_history.json` and checks monotonic score/P0 progression. | `--round-id`, `--scores-json`, `--decision`, `--p0-open` |
| `render-sheets <pdf_path>` | Renders PDF pages via `pdftoppm` into `2x2` PNG contact sheets for rapid visual inspection via `read_file`. | `--out-dir /tmp/...`, `--dpi 130` |
| `init-arxiv <target_dir>` | Scaffolds clean `arxiv.sty`, `\pdfoutput=1` `main.tex` (with `\date{}` and `\\` author breaks), `references.bib`, slug-named `Makefile`, `ARXIV_SUBMISSION.md`, and PDF figures only. | `--title`, `--subtitle`, `--author`, `--affiliation`, `--email`, `--figures-dir` |
| `package-arxiv <arxiv_dir>` | Compiles `main.tex` + BibTeX, builds a `COPYFILE_DISABLE=1` `.tar.gz` (strictly `.tex/.sty/.bib/.bbl/figures/*.pdf`), and runs an isolated `pdflatex`-only AutoTeX clean-room check. | `--output <tar.gz>`, `--skip-cleanroom` |

## Shared Python Helpers in `scripts/paper_kit.py`

Paper-specific deterministic JSON→LaTeX verifiers (such as `scripts/verify_paper_numbers.py`) should import directly from `scripts/paper_kit.py` rather than re-implementing parsing or rounding:
- `round_half_up(value, ndigits)` & `round_half_up_no_lead_zero(value, ndigits)`
- `strip_tex_cell(cell)`, `extract_table_rows(tex, label)`, `find_table_row(rows, needle, col=0)`
- `check_tabular_column_specs(tex)`, `check_unescaped_percent(tex)`

## Six-Stage End-to-End Publication Lifecycle

1. **Stage 1 — Innovation & Experimental Audit:** Identify the structural failure mode, formulate a unifying transferable principle, run causal/de-confounded/backbone-provenance controls, and lock single-source-of-truth JSON outputs (see [innovation_and_title.md](workflows/innovation_and_title.md)).
2. **Stage 2 — 100% JSON-Driven Print-Scale Vector Figures:** Load every plotted value from JSON, format with `round_half_up`, use DejaVu Sans + Okabe-Ito at compact fixed canvas widths (`7.2–7.6 in`), cap `%` ticks at `<=100`, visually inspect EVERY PNG via `read_file`, and verify via `paper_kit.py audit-figures` (see [writing_style_and_rigor.md](workflows/writing_style_and_rigor.md)).
3. **Stage 3 — Dual-Edition Authoring, Title & Sync:** Craft an anti-hype title (`8–22` words) and `<=200`-word citation-free Abstract, author the 2-column journal `.tex` with explicit protocol boundaries and Governance block, then sync to 1-column `arxiv/main.tex` via `paper_kit.py sync-arxiv`.
4. **Stage 4 — 6-to-8-Expert Adversarial Review & 3-Round Revision Loop:** Launch parallel read-only specialist reviewers auditing code, JSONs, figures, and PDFs; close P0→P1→P2 defects in batches; verify 100% external citations (`audit-citations` + web verification) and mathematical/tone rigor (`audit-prose-math --strict-tone`) (see [peer_review_and_revision.md](workflows/peer_review_and_revision.md)).
5. **Stage 5 — Longitudinal Across-Time Testing:** Write a paper-specific JSON→LaTeX verifier on `paper_kit` primitives, record review rounds + baseline snapshot in `paper/<slug>/paper_quality_history.json`, and lock the manuscript into `tests/test_paper_kit.py` (see [longitudinal_testing.md](workflows/longitudinal_testing.md)).
6. **Stage 6 — Clean-Room arXiv Packaging & Visual Proofing:** Run `paper_kit.py package-arxiv` + `render-sheets`, inspect Page 1 and key figure/table pages via `read_file`, and clean `/tmp/...` before committing.

## Common Mistakes Prevented Automatically

- **Volatile `\date{\today}` or single-backslash `\` inside `\author`:** Caught by `audit-title-style` and fixed at the root in `init-arxiv` and `sync-arxiv`.
- **Unescaped `%` or `tabular` column-spec mismatches:** Caught statically by `audit-title-style` before LaTeX even runs.
- **Banker's rounding drift (`f"{x:.1f}"` vs. `ROUND_HALF_UP`):** Eliminated via shared `paper_kit.round_half_up` + paper-specific JSON→LaTeX verifiers.
- **Stale `arxiv/figures/*.pdf` or `>6 MB` binaries:** Caught by `audit-figures` SHA-256 + file-size checks.
- **Internal peer-review filenames or `/Users/` path leaks in `.md`/`.tex`:** Caught by `audit-title-style` and `snapshot`.
- **Silent regressions across revisions over time:** Caught by `paper_kit.py snapshot` against `paper_quality_history.json` + continuous `pytest` tests in `tests/test_paper_kit.py`.
