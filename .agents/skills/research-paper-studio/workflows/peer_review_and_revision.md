# Multi-Expert Adversarial Peer Review & Closed-Loop Revision Protocol

Reusable 3-round adversarial review and remediation workflow proven to lift manuscripts from draft (`~5.4/10`) to unanimous `8/8` camera-ready acceptance (`~8.4–9.1/10`).

---

## 1. Configurable 6-to-8-Expert Adversarial Panel

Spawn **6 to 8 read-only `research` subagents in parallel** (`invoke_subagent(..., TypeName="research")`). Each reviewer inspects the raw `.tex`, compiled `.pdf`, rendered figure `.png`s, benchmark `.json` files, AND production Python source code — never trusting prose summaries at face value.

| Slot | Expert Role (Venue Lens) | Mandatory Audit Surface |
| :---: | --- | --- |
| **1** | **Domain Scientist** (*Nature Methods* / *eLife*) | Biological endpoints, real-world clinical/ethological validity, feature leakage, untouched-cohort transfer, failure regimes. |
| **2** | **Computer Vision / ML Area Chair** (*CVPR* / *ICCV* / *NeurIPS*) | Baseline fairness & provenance, raw-vs.-oracle protocol separation, few-shot/pretrained comparisons, table transcription accuracy. |
| **3** | **Systems / Architecture / Compression Specialist** (*NeurIPS* / *TPAMI*) | Backbone/pretraining controls, end-to-end latency (including glue & cold starts), parameter vs. precision compression accounting, streaming fallbacks. |
| **4** | **Theory / Geometry / Calibration Reviewer** (*MICCAI* / *TMI* / *ICLR*) | Exact math proofs/equations, symbol hygiene, Jacobian/equivariance/conformal code-vs.-math audits, uncertainty calibration commensurability. |
| **5** | **Simulation / Data / Benchmark Reviewer** (*SIGGRAPH* / *NeurIPS D&B*) | Pure-synthetic vs. Real2Sim split accounting, de-confounded single-axis ablations, simulator artifact honesty, negative results. |
| **6** | **Biostatistics & Reproducibility Auditor** | Cluster-matched bootstrap CIs, paired cluster Wilcoxon + Holm sensitivity, `ddof=1` multi-seed SDs, consistent estimators, `ROUND_HALF_UP` table checks. |
| **7** | **Visual Design & LaTeX Production Editor** | Direct visual inspection of ALL PNG/PDF figures (collisions, font sizes, capped ticks, colorblind safety), Page-1 layout, `tabular` specs, `0` warnings/`0` overfulls, clean-room arXiv tarball. |
| **8** | **Editor-in-Chief, Citations & Governance Meta-Reviewer** | 100% external BibTeX verification (authors/accents/venues), Abstract `<=200w`, dual-edition parity, zero internal/path leaks, exact `LICENSE`/DOI/ethics/funding compliance. |

*(For smaller or non-simulation papers, drop Slot 5 and/or merge Slots 3 & 4 into a focused 6-expert panel.)*

---

## 2. Anti-Rubber-Stamping Reviewer Prompt Standard

Every parallel reviewer prompt MUST enforce:
1. **Source-truth verification:** *"Cross-check every claimed number, equation, p-value, and architecture detail directly against the JSON outputs and Python code. Cite exact `file:line` evidence for every finding."*
2. **Severity classification:**
   - **P0 (Desk-Reject / Blocking):** Numerical/code bug, data or pretraining leakage, broken LaTeX/Page-1 crash, unverified/fabricated citation, unfair baseline mislabeling, missing protocol separation.
   - **P1 (Major Revision):** Missing causal control or ablation, inconsistent CI/estimator across table blocks, visual label collision or unreadable print font, overstated statistical significance, missing governance disclosures.
   - **P2 (Minor / Camera-Ready Polish):** `0.1`-pt `ROUND_HALF_UP` tie, table bolding slip, minor wording/symbol polish, axis tick cap (`<=100%`), stale helper metadata.
3. **Objective scoring calibration:** Ask for an honest `/10` score (5 = Major Revision, 6–7 = Borderline/Weak Accept, 8+ = Accept, 9+ = Strong Accept / Oral) and explicit condition for raising the score.

---

## 3. Three-Round Convergence & Closed-Loop Revision Protocol

### Round 1 — Full Adversarial Diagnosis (Baseline → Remediation Plan)
1. Launch all 6–8 reviewers in parallel on the current draft.
2. Consolidate findings into a deduplicated artifact `peer_review_<slug>.md` ranked strictly `P0 → P1 → P2`.
3. Record Round 1 in `paper/<slug>/paper_quality_history.json` via `scripts/paper_kit.py record-review`.
4. **Execute batched root-cause remediation (in priority order):**
   - **Batch A (Code & Experiments):** Fix root code/loader/audit bugs, run missing causal controls / multi-seed / cluster-CI evaluations, save atomically to a clean-named canonical JSON bundle (`paper/<slug>/<slug>_eval_suite.json` — never `remediation_v2.json` or `run_9of10.py`!).
   - **Batch B (Figures):** Rebuild 100% JSON-driven vector PDFs/PNGs at compact print scale; inspect EVERY PNG via `read_file`; verify via `paper_kit.py audit-figures`.
   - **Batch C (Manuscript, Bib & Deterministic Verifier):** Update canonical 2-col `.tex`, sync 1-col `arxiv/main.tex` via `paper_kit.py sync-arxiv`, update `<slug>.md` (relative links only), write/run a paper-specific JSON→LaTeX verifier importing `paper_kit` helpers (`round_half_up`, `extract_table_rows`, `find_table_row`), and pass ALL `paper_kit.py` gates.

### Round 2 — Independent Adversarial Re-Review (Zero-Retraining Errata Hunt)
1. Re-spawn the same 6–8 specialist roles, giving each their Round-1 defect list and asking them to audit the *new* code, JSONs, figures, and compiled PDFs for subtle transcription errors, loader bugs, math/unit mixing, or layout slips.
2. Record Round 2 in `paper_quality_history.json`.
3. Fix every verified P0/P1 erratum in one clean batch, re-run the deterministic JSON→LaTeX verifier, recompile both editions, visually re-inspect modified pages/figures, and run `AGENTS.md` §6 code validation (`ruff` + targeted `pytest` + `lean_install`).

### Round 3 — Final Sign-Off & Camera-Ready Polish
1. Spawn the final sign-off panel with strict `RESOLVED` / `UNRESOLVED` checklists per Round-2 defect (`file:line` evidence required).
2. Close any final P2 camera-ready micro-polishes caught in Round 3 (e.g., figure label nudges, table bolding, single `.x5` ties, `<=100%` tick caps, companion `.md` sync).
3. Re-run the full verification chain (`verify_paper_numbers.py` → `paper_kit.py sync-arxiv` → `audit --compile` on both editions → `audit-citations` → `audit-prose-math --strict-tone` → `audit-title-style` → `audit-figures` → `package-arxiv` → `snapshot --record`).
4. Record Round 3 in `paper_quality_history.json` and save the final progression scorecard artifact (`eight_expert_re_review_<slug>.md`).
